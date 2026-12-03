'''
Author: 谢弈
Date: 2026-04-21 21:53:49
LastEditTime: 2026-06-13 19:06:10
FilePath: \\car_detection_final\\PTQ.py
Description: 训练后量化 — 校准并保存量化参数

Copyright (c) 2026 by 谢弈, All Rights Reserved.
'''
import random
import numpy as np
import os
import torch
from torch.utils.data import DataLoader
from torch.optim import Adam

from model import YOLO
from utils import *
from test import test
from dataset import YOLODataset, yolo_collate_fn


# ============================================================
# 1. 配置参数
# ============================================================
device = 'cuda'
input_shape = 320
quantize_bits = 8
percentile = 99.9
noise_level = 0.02
batch_size = 512
calibration_samples = 500

weight_path = 'weight/best_8bit_model.pt'       # 预训练权重路径
save_path = 'weight/best_8bit_test.pt'     # 带量化参数的保存路径

valid_img_path = 'data/images/valid'

# ============================================================
# 2. 加载模型
# ============================================================
anchors = np.loadtxt('data/anchor.txt').reshape(-1, 2)
model = YOLO(anchors, input_shape, conf_threshold=0.5,
             quantize=True, bits=quantize_bits, percentile=percentile, noise_level=noise_level)
model.to(device)
# 兼容原始 state_dict 和包含量化参数的 checkpoint
raw = torch.load(weight_path, device, weights_only=False)
if isinstance(raw, dict) and 'model_state_dict' in raw:
    model.load_state_dict(raw['model_state_dict'])
else:
    model.load_state_dict(raw)

# ============================================================
# 3. 加载校准数据集
# ============================================================
valid_dataset = YOLODataset(valid_img_path, img_size=input_shape, quantize=True, quantized_bits=8)
valid_dataloader = DataLoader(valid_dataset, batch_size, shuffle=False, collate_fn=yolo_collate_fn)

# 收集校准数据
np.random.seed(42)
calibration = []
for i in np.random.randint(0, len(valid_dataset), calibration_samples):
    imgs, labels = valid_dataset[i]
    calibration.append(imgs)
calibration = torch.stack(calibration, dim=0)

# ============================================================
# 4. 校准并保存量化参数
# ============================================================
model.backbone.prepare_quantization(calibration)

# 提取量化参数
quant_params = model.backbone.get_quantization_params()
print(f'已收集 {len(quant_params)} 个量化器的参数')

# 保存权重和量化参数
checkpoint = {
    'model_state_dict': model.state_dict(),
    'quantization_params': quant_params,
}
torch.save(checkpoint, save_path)
print(f'已保存带量化参数的模型至: {save_path}')

# ============================================================
# 5. 评估
# ============================================================
ap = test(model, valid_dataloader, device)
print(f'AP: {ap}')
