'''
Author: 谢弈
Date: 2026-05-11 17:10:35
LastEditTime: 2026-06-30 20:12:55
FilePath: \\car_detection_final\\detect.py
Description: 目标检测推理脚本

Copyright (c) 2026 by 谢弈, All Rights Reserved.
'''
import os
import argparse
import cv2
import torch
from torch.utils.data import DataLoader
import numpy as np

from model import YOLO
from utils import *
from dataset import YOLODataset, yolo_collate_fn


def parse_color_rgb(s):
    """解析 RGB 颜色字符串 'R,G,B', 转换为 OpenCV 使用的 BGR 格式"""
    parts = s.split(',')
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f'颜色格式需为 R,G,B, 实际输入: {s}')
    r, g, b = int(parts[0]), int(parts[1]), int(parts[2])
    return (b, g, r)


def main():
    parser = argparse.ArgumentParser(description='目标检测推理')
    parser.add_argument('--quantize', type=int, default=1, help='是否使用量化模型 (1=True, 0=False)')
    parser.add_argument('--bits', type=int, default=8, help='量化位宽')
    parser.add_argument('--percentile', type=float, default=99.9, help='量化校准百分位')
    parser.add_argument('--noise_level', type=float, default=0.015, help='噪声水平')
    parser.add_argument('--conf_threshold', type=float, default=0.5, help='检测置信度阈值')
    parser.add_argument('--nms_threshold', type=float, default=0.2, help='NMS IoU 阈值')
    parser.add_argument('--weight', type=str, default='weight/best_8bit_test.pt', help='模型权重路径')
    parser.add_argument('--test_path', type=str, default='detect_imgs', help='待探测图片目录')
    parser.add_argument('--output_dir', type=str, default='outputs/default', help='检测结果输出目录')
    parser.add_argument('--device', type=str, default='cuda', help='运行设备')
    parser.add_argument('--img_size', type=int, default=320, help='输入分辨率')
    parser.add_argument('--batch_size', type=int, default=1, help='批大小')
    parser.add_argument('--color', type=parse_color_rgb, default='255,0,0',
                        help='边界框颜色 (RGB格式, 如 255,0,0)')
    args = parser.parse_args()

    quantize = bool(args.quantize)

    # ============================================================
    # 加载模型
    # ============================================================
    anchors = np.loadtxt('data/anchor.txt').reshape(-1, 2)
    model = YOLO(anchors, args.img_size, conf_threshold=args.conf_threshold,
                 nms_threshold=args.nms_threshold, quantize=quantize, bits=args.bits,
                 percentile=args.percentile, noise_level=args.noise_level)
    model.to(args.device)

    checkpoint = torch.load(args.weight, args.device, weights_only=False)
    if isinstance(checkpoint, dict) and 'quantization_params' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        if quantize:
            model.backbone.load_quantization_params(checkpoint['quantization_params'])
            print('已从 checkpoint 加载量化参数，跳过重新校准')
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    # ============================================================
    # 加载待探测集
    # ============================================================
    test_dataset = YOLODataset(args.test_path, img_size=args.img_size,
                               quantize=quantize, quantized_bits=args.bits)
    test_dataloader = DataLoader(test_dataset, args.batch_size, shuffle=False,
                                 collate_fn=yolo_collate_fn)
    imgs_list = [os.path.join(args.test_path, img)
                 for img in sorted(os.listdir(args.test_path))]

    # ============================================================
    # 探测
    # ============================================================
    img_detections = []
    print(f'Performing object detection (quantize={quantize}, bits={args.bits}, noise={args.noise_level}):')
    for imgs, labels in test_dataloader:
        input_imgs = imgs.to(args.device)
        with torch.no_grad():
            detections = model(input_imgs)
        img_detections.extend(detections)

    # ============================================================
    # 绘制并保存图片
    # ============================================================
    print(f'\nSaving images to {args.output_dir}:')
    os.makedirs(args.output_dir, exist_ok=True)
    for img_i, (path, detections) in enumerate(zip(imgs_list, img_detections)):
        print(f"({img_i}) Image: '{path}'")
        img = plot_detected_image(path, detections, img_size=args.img_size, thickness=40, color=args.color)
        cv2.imwrite(os.path.join(args.output_dir, f'{img_i}.jpg'), img)

    print(f'\nDone. Saved {len(img_detections)} images to {args.output_dir}/')


if __name__ == '__main__':
    main()
