import torch
from torch.utils.data import DataLoader
import numpy as np

from dataset import YOLODataset, yolo_collate_fn
from model import YOLO
from utils import compute_ap, bbox_iou


iou_thres = 0.5

def test(model, test_loader, device):
    '''
    test 的 Docstring
    
    :param model: 说明
    :param test_loader: 说明
    :param device: 说明
    '''
    all_detections = []
    all_annotations = []
    model.eval()
    for imgs, labels in test_loader:
        imgs = imgs.to(device)

        with torch.no_grad():
            detections = model(imgs)
        all_detections.extend(detections)
        all_annotations.extend(labels)

    true_positives = []
    scores = []
    num_annotations = 0#总真实样本数量

    for i in range(len(all_annotations)):
        detections = all_detections[i]# 第i张图片的预测值
        annotations = all_annotations[i]# 第i张图片的实际值

        # 将实际值的xywh转化为xyxy
        _annotations = annotations[:,1:] * model.input_shape# 保留xywh，去除conf，然后转化到img_size
        trans_annotations = torch.ones_like(_annotations)
        trans_annotations[:, 0] = _annotations[:, 0] - _annotations[:, 2] / 2# x1
        trans_annotations[:, 1] = _annotations[:, 1] - _annotations[:, 3] / 2# y1
        trans_annotations[:, 2] = _annotations[:, 0] + _annotations[:, 2] / 2# x2
        trans_annotations[:, 3] = _annotations[:, 1] + _annotations[:, 3] / 2# y2

        num_annotations += trans_annotations.shape[0]#将第i张图片的目标数量添加到总真实样本数量中
        detected_annotations = []#第i张图片中已经被探测到的目标

        # 逐个计算探测值与真实值的对比
        for *bbox, score in detections:
            scores.append(score)
            #如果图片中没有目标，则该探测框为假阳性
            if trans_annotations.shape[0] == 0:
                true_positives.append(0)
                continue

            #找出最符合的该探测框的真实值
            overlaps = bbox_iou(torch.tensor(bbox), trans_annotations)
            assigned_annotation = torch.argmax(overlaps, axis=1)
            max_overlap = overlaps[0, assigned_annotation]
            # 如果iou超过阈值且该真实框尚未被探测到，则记录一个真阳性，否则为假阳性
            if max_overlap >= iou_thres and assigned_annotation not in detected_annotations:
                true_positives.append(1)
                detected_annotations.append(assigned_annotation)
            else:
                true_positives.append(0)

    true_positives = torch.tensor(true_positives)
    false_positives = torch.ones_like(true_positives) - true_positives
    print(f'recall:{true_positives.sum()/num_annotations},precision:{true_positives.sum()/(true_positives.sum()+false_positives.sum())}')
    # 按照置信度从大到小排列
    indices = torch.argsort(-torch.tensor(scores))
    false_positives = false_positives[indices]
    true_positives = true_positives[indices]

    # compute false positives and true positives
    false_positives = torch.cumsum(false_positives,0)
    true_positives = torch.cumsum(true_positives,0)

    # compute recall and precision
    recall = true_positives / num_annotations
    precision = true_positives / (true_positives + false_positives)

    # compute average precision
    average_precision = compute_ap(recall, precision)
    
    return average_precision

if __name__ == '__main__':
    img_path = 'E:/xieyi/python/object-detection/car_detection_full_quantize/minidata/images/'
    # img_path = 'data/images/valid'
    batch_size = 1
    device = 'cuda'

    input_shape = 320
    anchors = np.loadtxt('data/anchor.txt').reshape(-1,2)
    
    model = YOLO(anchors,input_shape,conf_threshold=0.5,noise_level=0.02,percentile=100,quantize=False,bits=8)
    model.to(device)
    # checkpoint = torch.load('weight/best_8bit_test.pt', device, weights_only=False)
    # if isinstance(checkpoint, dict) and 'quantization_params' in checkpoint:
    #     model.load_state_dict(checkpoint['model_state_dict'])
    #     model.backbone.load_quantization_params(checkpoint['quantization_params'])
    #     print('已从 checkpoint 加载量化参数，跳过重新校准')
    # else:
    #     model.load_state_dict(checkpoint)
    # model.eval()
    model.load_state_dict(torch.load('weight/best_model.pt','cuda'))
    model.eval()

    test_dataloader = DataLoader(YOLODataset(img_path,input_shape,quantize=True,quantized_bits=8),batch_size,collate_fn=yolo_collate_fn)
    # test_dataloader = [next(iter(test_dataloader))]
    AP = test(model, test_dataloader, device)
    print(AP)
