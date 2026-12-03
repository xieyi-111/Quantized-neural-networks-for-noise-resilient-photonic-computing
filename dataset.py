import torch
from torch.utils.data import Dataset
import cv2
import numpy as np
import os
from typing import List, Tuple
import random


class YOLODataset(Dataset):
    def __init__(self, 
                 img_dir: str, 
                 img_size: int = 320,
                 quantize: bool = False,
                 quantized_bits: int = 4,
                 augment: bool = False):
        """
        Args:
            img_dir: 图片目录路径
            img_size: 模型输入尺寸（正方形）
            quantize: 是否对数据数据做量化处理
            quantized_bit: 量化比特数
            augment: 是否启用数据增强
        """
        self.img_dir = img_dir
        self.img_size = img_size
        self.augment = augment
        self.quantize = quantize
        self.q_bits = quantized_bits
        self.scale = 2 ** quantized_bits - 1
        
        # 获取所有图片
        self.img_files = os.listdir(self.img_dir)

    def __getitem__(self, idx):

        #---------
        #  图像处理
        #---------

        # 读取图像
        img_path = os.path.join(self.img_dir, self.img_files[idx])
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 转为RGB
        h_orig, w_orig = img.shape[:2]

        # 保持长宽比的Resize + 填充灰条
        img_padded, ratio, (dw, dh) = self._letterbox(img)
        input_img = torch.from_numpy(img_padded).permute(2, 0, 1).float() / 255.0

        # 量化处理
        if self.quantize:
            input_img = torch.clamp(input_img, 0, 1)
            input_img = torch.round(input_img * self.scale) / self.scale

        #---------
        #  标签处理
        #---------

        label_path = img_path.replace('images','labels').replace('jpg','txt')

        labels = None
        if os.path.exists(label_path):
            labels = np.loadtxt(label_path).reshape(-1, 5)
            # 提取原始坐标信息
            x1 = w_orig * (labels[:, 1] - labels[:, 3]/2)
            y1 = h_orig * (labels[:, 2] - labels[:, 4]/2)
            x2 = w_orig * (labels[:, 1] + labels[:, 3]/2)
            y2 = h_orig * (labels[:, 2] + labels[:, 4]/2)
            # 加上填充调整
            x1 = x1 * ratio + dw
            y1 = y1 * ratio + dh
            x2 = x2 * ratio + dw
            y2 = y2 * ratio + dh
            # 获取resize之后的xywh
            labels[:, 1] = ((x1 + x2) / 2) / self.img_size
            labels[:, 2] = ((y1 + y2) / 2) / self.img_size
            labels[:, 3] = (x2 - x1) / self.img_size
            labels[:, 4] = (y2 - y1) / self.img_size

        input_labels = torch.zeros((1, 5))
        if labels is not None:
            input_labels = torch.tensor(labels)

        return input_img, input_labels


    def __len__(self):
        return len(self.img_files)

    def _letterbox(self, img: np.ndarray, color=(114, 114, 114)) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """
        保持长宽比的Resize，并在多余部分填充灰条
        返回:
            img_padded: 处理后的图像
            ratio: 缩放比例
            (dw, dh): 两侧填充的像素数
        """
        h, w = img.shape[:2]
        # 计算缩放比例
        ratio = min(self.img_size / w, self.img_size / h)
        new_w = int(w * ratio)
        new_h = int(h * ratio)
        
        # Resize图像
        img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # 创建新图像并填充
        img_padded = np.full((self.img_size, self.img_size, 3), color, dtype=np.uint8)
        dw = (self.img_size - new_w) // 2
        dh = (self.img_size - new_h) // 2
        img_padded[dh:dh+new_h, dw:dw+new_w, :] = img_resized
        
        return img_padded, ratio, (dw, dh)
    

def yolo_collate_fn(batch):
    """
    YOLO数据集的collate_fn
    batch: list of tuples (image, targets)
    - image: Tensor [C, H, W]
    - targets: Tensor [N, 5] 或 [N, 6] (如果包含batch_idx)
    """
    images = []
    targets = []
    
    for img, target in batch:
        images.append(img)
        targets.append(target)
    
    # 图像堆叠成batch
    images = torch.stack(images, dim=0)
    
    return images, targets