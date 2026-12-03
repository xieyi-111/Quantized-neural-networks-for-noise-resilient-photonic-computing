import matplotlib.pyplot as plt
import cv2
import os
import numpy as np
import torch

from dataset import YOLODataset


def plot_yolo_bboxes(img_path, label_path, class_names=None, color=(0, 255, 0), thickness=2):
    """
    在图片上绘制 YOLO 格式的标注框
    
    参数:
        img_path (str): 图片路径
        label_path (str): YOLO 格式标注文件路径 (.txt)
        class_names (list, optional): 类别名称列表，如 ["car", "person"]
        color (tuple): 边界框颜色 (BGR格式)
        thickness (int): 边界框线条粗细
    """
    # 读取图片
    img = cv2.imread(img_path)
    if img is None:
        print(f"错误: 无法读取图片 {img_path}")
        return None
    
    img_h, img_w = img.shape[:2]
    
    # 如果没有提供类别名称，默认使用数字ID
    if class_names is None:
        class_names = {}
        print("警告: 未提供类别名称列表，将直接显示类别ID")
    
    # 读取标注文件
    if not os.path.exists(label_path):
        print(f"错误: 标注文件 {label_path} 不存在")
        return img
    
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    # 绘制每个边界框
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
            
        class_id = int(parts[0])
        x_center, y_center = float(parts[1]), float(parts[2])
        width, height = float(parts[3]), float(parts[4])
        
        # 转换为绝对坐标
        x1 = int((x_center - width / 2) * img_w)
        y1 = int((y_center - height / 2) * img_h)
        x2 = int((x_center + width / 2) * img_w)
        y2 = int((y_center + height / 2) * img_h)
        
        # 确保坐标不越界
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w - 1, x2), min(img_h - 1, y2)
        
        # 绘制矩形框
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        
        # 绘制类别标签
        label = class_names.get(class_id, str(class_id))
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (x1, y1 - label_h - 5), (x1 + label_w, y1), color, -1)
        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    
    return img

def plot_dataset_sample(dataset: YOLODataset, idx: int = None, ):
    """
    可视化数据集中的样本（图像和对应的边界框）
    
    Args:
        dataset: YOLODataset 实例
        idx: 样本索引（若为None则随机选择）
    """
    # 随机选择样本（如果未指定）
    if idx is None:
        idx = np.random.randint(0, len(dataset))
    
    # 获取数据
    img_tensor, label_tensor = dataset[idx]
    img = img_tensor.permute(1, 2, 0).numpy()  # [H, W, C]
    labels = label_tensor.numpy() if isinstance(label_tensor, torch.Tensor) else np.array(label_tensor)
    
    # 反归一化图像（如果之前归一化了）
    if img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    else:
        img = img.astype(np.uint8)
    
    # 绘制边界框和标签
    for label in labels:
        if len(label) == 0:
            continue
        
        class_id, x_center, y_center, width, height = label
        # 转换为绝对坐标
        x1 = int((x_center - width/2) * dataset.img_size)
        y1 = int((y_center - height/2) * dataset.img_size)
        x2 = int((x_center + width/2) * dataset.img_size)
        y2 = int((y_center + height/2) * dataset.img_size)
        
        # 绘制矩形框
        cv2.rectangle(img, (x1, y1), (x2, y2), color=(0,255,0), thickness=2)

        # 绘制类别标签
        label = 'car'
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (x1, y1 - label_h - 5), (x1 + label_w, y1), color=(0,255,0), thickness=-1)
        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

    return img

def plot_detected_image(img_path, detections, img_size, color=(0, 255, 0), thickness=2):
    """
    在图片上绘制 YOLO 格式的标注框
    
    参数:
        img_path (str): 图片路径
        detections (tensor): 预测的边界框x1,y1,x2,y2,conf
        img_size (int): 用于还原预测框尺寸
        color (tuple): 边界框颜色 (BGR格式)
        thickness (int): 边界框线条粗细
    """
    # 读取图片
    img = cv2.imread(img_path)
    if img is None:
        print(f"错误: 无法读取图片 {img_path}")
        return None
    # The amount of padding that was added
    pad_x = max(img.shape[0] - img.shape[1], 0) * (img_size / max(img.shape))
    pad_y = max(img.shape[1] - img.shape[0], 0) * (img_size / max(img.shape))
    # Image height and width after padding is removed
    unpad_h = img_size - pad_y
    unpad_w = img_size - pad_x

    # Draw bounding boxes and labels of detections
    if detections is not None:
        for x1, y1, x2, y2, conf in detections:
            # Rescale coordinates to original dimensions
            x1 = int(((x1 - pad_x // 2) / unpad_w) * (img.shape[1]))
            y1 = int(((y1 - pad_y // 2) / unpad_h) * (img.shape[0]))
            x2 = int(((x2 - pad_x // 2) / unpad_w) * (img.shape[1]))
            y2 = int(((y2 - pad_y // 2) / unpad_h) * (img.shape[0]))

            # 绘制矩形框
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
            
            # 绘制类别标签
            # label = f'{conf:.2f}'
            # (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 2, 3)
            # cv2.rectangle(img, (x1-15, y1 - label_h - 5), (x1 + label_w, y1), color, -1)
            # cv2.putText(img, label, (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)

    return img

def compute_ap(recall, precision):
    """ Compute the average precision, given the recall and precision curves.
    Code originally from https://github.com/rbgirshick/py-faster-rcnn.

    # Arguments
        recall:    The recall curve (list).
        precision: The precision curve (list).
    # Returns
        The average precision as computed in py-faster-rcnn.
    """
    # correct AP calculation
    # first append sentinel values at the end
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))

    # compute the precision envelope
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

    # to calculate area under PR curve, look for points
    # where X axis (recall) changes value
    i = np.where(mrec[1:] != mrec[:-1])[0]

    # and sum (\Delta recall) * prec
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    return ap

def bbox_iou(box1, box2, eps=1e-7):
    """
    优化版本的IoU计算，支持多种输入类型和维度
    
    Args:
        box1: Tensor (n, 4) or (4,)
        box2: Tensor (m, 4) or (4,)
        eps: 数值稳定性小值
    
    Returns:
        iou: Tensor (n, m) or scalar
    """
    # 确保是二维Tensor
    if box1.dim() == 1:
        box1 = box1.unsqueeze(0)
    if box2.dim() == 1:
        box2 = box2.unsqueeze(0)
    
    # 确保是float类型
    box1 = box1.float()
    box2 = box2.float()
    
    # 计算面积
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    
    # 计算交集
    lt = torch.max(box1[:, None, :2], box2[:, :2])  # (n, m, 2)
    rb = torch.min(box1[:, None, 2:], box2[:, 2:])  # (n, m, 2)
    
    wh = (rb - lt).clamp(min=0)  # (n, m, 2)
    inter = wh[:, :, 0] * wh[:, :, 1]  # (n, m)
    
    # 计算并集
    union = area1[:, None] + area2 - inter  # (n, m)
    
    # 计算IoU
    iou = inter / (union + eps)  # (n, m)
    
    return iou

# 示例用法
if __name__ == "__main__":

    # 初始化数据集
    dataset = YOLODataset(
        img_dir="data/images/train",
        img_size=640,
        quantize=False,
        augment=False,
    )
    
    # 可视化随机样本
    img = plot_dataset_sample(dataset, idx=5000)  # 显示第0个样本和网格
    cv2.imshow('debug', img)
    cv2.waitKey(0)

    # 设置路径
    img_path = "data/images/train/vehicle_0000991.jpg"  # 替换为你的图片路径
    label_path = "data/labels/train/vehicle_0000991.txt"  # 替换为你的标注文件路径
    
    # 定义类别名称 (根据你的数据集调整)
    class_names = {0: "car"}
    
    # 绘制边界框
    img_with_boxes = plot_yolo_bboxes(img_path, label_path, class_names)
    
    if img_with_boxes is not None:
        # 显示结果
        cv2.imshow("Image with Bounding Boxes", img_with_boxes)
        cv2.waitKey(0)
        cv2.destroyAllWindows()