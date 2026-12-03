import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
import random
import numpy as np
import os

from model import YOLO
from utils import *
from test import test
from dataset import YOLODataset, yolo_collate_fn



def set_all_seeds(seed: int = 42):
    """
    设置所有随机种子
    
    Args:
        seed: 随机种子，常用42、1234、2024等
    """
    print(f"设置随机种子: {seed}")
    
    # 1. Python随机模块
    random.seed(seed)
    
    # 2. NumPy
    np.random.seed(seed)
    
    # 3. PyTorch CPU
    torch.manual_seed(seed)
    
    # 4. PyTorch GPU（如果可用）
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # 5. 操作系统环境变量
    os.environ['PYTHONHASHSEED'] = str(seed)

set_all_seeds(89)

device = 'cuda'
pre_trained = False

loss_record = 'loss_history.txt'
weight_path = 'weight/base_model.pt'
save_path = 'weight/best_model_89.pt'

input_shape = 320
anchors = np.loadtxt('data/anchor.txt').reshape(-1,2)

model = YOLO(anchors, input_shape)
model.to(device)

if pre_trained:
    model.load_state_dict(torch.load(weight_path, device))

batch_size = 256

train_img_path = 'data/images/train'

valid_img_path = 'data/images/valid'

train_dataset = YOLODataset(train_img_path, img_size=input_shape)
valid_dataset = YOLODataset(valid_img_path, img_size=input_shape)
train_dataloader = DataLoader(train_dataset, batch_size, shuffle=True, collate_fn=yolo_collate_fn)
valid_dataloader = DataLoader(valid_dataset, batch_size, shuffle=False, collate_fn=yolo_collate_fn)

optimizer = Adam(model.parameters(),lr=0.001)

# 早停配置
early_stop_patience = 100

epochs = 100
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
        torch.save(model.state_dict(),save_path)
        print(f"New Best AP appear !!! {best_AP:.5f}")
    else:
        epochs_no_improve += 1
        print(f"AP未提升，已连续 {epochs_no_improve} 轮未超过最佳值")

    if epochs_no_improve >= early_stop_patience:
        print(f"早停触发！连续 {early_stop_patience} 轮 AP 未提升，训练终止。")
        print(f"最佳 AP: {best_AP:.5f} (Epoch {best_epoch+1})")
        break

print(f"\n训练完成。最佳 AP: {best_AP:.5f} (Epoch {best_epoch+1}/{epoch+1})")
