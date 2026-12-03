import argparse
import random
import numpy as np
import os
import torch
from torch.utils.data import DataLoader
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import ReduceLROnPlateau

from model import YOLO
from utils import *
from test import test
from dataset import YOLODataset, yolo_collate_fn


def set_all_seeds(seed: int = 42):
    """设置所有随机种子"""
    print(f"设置随机种子: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


parser = argparse.ArgumentParser(description='QAT 量化感知训练')
parser.add_argument('--bits', type=int, required=True, choices=[4, 6, 8],
                    help='量化位宽')
parser.add_argument('--percentile', type=float, default=99.9,
                    help='量化百分位 (默认 99.9)')
parser.add_argument('--pretrained', type=str, default='weight/best_model.pt',
                    help='预训练权重路径 (默认 weight/best_model.pt)')
parser.add_argument('--save_path', type=str, default=None,
                    help='保存路径 (默认 weight/best_{bits}bit_model.pt)')
parser.add_argument('--loss_record', type=str, default=None,
                    help='loss记录文件 (默认 {bits}bit_loss_history.txt)')
parser.add_argument('--epochs', type=int, default=50,
                    help='训练轮数 (默认 50)')
parser.add_argument('--batch_size', type=int, default=256,
                    help='批次大小 (默认 256)')
parser.add_argument('--lr', type=float, default=0.0005,
                    help='学习率 (默认 0.0005)')
parser.add_argument('--noise_level', type=float, default=0,
                    help='噪声水平 (默认 0，不启用噪声)')
parser.add_argument('--seed', type=int, default=5,
                    help='随机种子 (默认 5)')
args = parser.parse_args()

bits = args.bits
set_all_seeds(args.seed)

device = 'cuda'
input_shape = 320

loss_record = args.loss_record or f'{bits}bit_loss_history.txt'
weight_path = args.pretrained
save_path = args.save_path or f'weight/best_{bits}bit_model.pt'

print(f"QAT 训练配置: bits={bits}, percentile={args.percentile}, noise_level={args.noise_level}")
print(f"  预训练权重: {weight_path}")
print(f"  保存路径: {save_path}")
print(f"  Loss 记录: {loss_record}")

anchors = np.loadtxt('data/anchor.txt').reshape(-1, 2)
model = YOLO(anchors, input_shape, quantize=True, bits=bits, percentile=args.percentile,
             noise_level=args.noise_level)
model.to(device)

model.load_state_dict(torch.load(weight_path, device))
print('已加载预训练模型')

# 数据集相关设置
batch_size = args.batch_size

train_img_path = 'data/images/train'
valid_img_path = 'data/images/valid'
train_dataset = YOLODataset(train_img_path, img_size=input_shape, quantize=True)
valid_dataset = YOLODataset(valid_img_path, img_size=input_shape, quantize=True)
train_dataloader = DataLoader(train_dataset, batch_size, shuffle=True, collate_fn=yolo_collate_fn)
valid_dataloader = DataLoader(valid_dataset, batch_size, shuffle=False, collate_fn=yolo_collate_fn)

# 校准数据收集
calibration = []
for i in np.random.randint(0, len(valid_dataset), 500):
    imgs, labels = valid_dataset[i]
    calibration.append(imgs)

calibration = torch.stack(calibration, dim=0)

# 训练相关设置
optimizer = Adam(model.parameters(), lr=args.lr)

# 早停和自适应学习率配置
early_stop_patience = 10
lr_patience = 5
lr_factor = 0.5
min_lr = 1e-7

scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=lr_factor,
                               patience=lr_patience, min_lr=min_lr)

epochs = args.epochs
epochs_no_improve = 0
best_epoch = 0

best_AP = 0
for epoch in range(epochs):
    model.train()
    total_loss = loss_box = loss_obj = 0
    batch = 0
    for images, labels in train_dataloader:
        images = images.to(device)
        optimizer.zero_grad()
        loss_dict = model(images, labels)
        batch_loss = loss_dict['total_loss']
        batch_loss_box = loss_dict['loss_box']
        batch_loss_obj = loss_dict['loss_obj']
        batch_loss.backward()
        optimizer.step()

        total_loss += batch_loss
        loss_box += batch_loss_box
        loss_obj += batch_loss_obj

        batch += 1

        print(f"[Epoch {epoch+1}/{epochs}, Batch {batch}/{len(train_dataloader)}]",
              f"[loss:{batch_loss:.5f}, loss_box:{batch_loss_box:.5f}, loss_obj:{batch_loss_obj:.5f}]")
        

    AP = test(model,valid_dataloader,device) 
    print(f"Average Precisions:{AP:5f}")
    with open(loss_record,'a') as f:
        f.write(f"Epoch {epoch+1}/{epochs}, loss:{total_loss/batch:.5f}, loss_box:{loss_box/batch:.5f}, loss_obj:{loss_obj/batch:.5f}, ap:{AP:.5f}\n")

    if AP > best_AP:
        best_AP = AP
        best_epoch = epoch
        epochs_no_improve = 0
        model.backbone.prepare_quantization(calibration)
        torch.save(model.state_dict(),save_path)
        print(f"New Best AP appear !!! {best_AP:.5f}")
    else:
        epochs_no_improve += 1
        print(f"AP未提升，已连续 {epochs_no_improve} 轮未超过最佳值")

    current_lr = optimizer.param_groups[0]['lr']
    scheduler.step(AP)
    new_lr = optimizer.param_groups[0]['lr']
    if new_lr < current_lr:
        print(f"学习率降低: {current_lr:.2e} -> {new_lr:.2e}")

    if epochs_no_improve >= early_stop_patience:
        print(f"早停触发！连续 {early_stop_patience} 轮 AP 未提升，训练终止。")
        print(f"最佳 AP: {best_AP:.5f} (Epoch {best_epoch+1})")
        break

print(f"\n训练完成。最佳 AP: {best_AP:.5f} (Epoch {best_epoch+1}/{epoch+1})")
