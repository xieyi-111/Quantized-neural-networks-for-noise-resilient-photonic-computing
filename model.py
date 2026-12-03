import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from torchinfo import summary

from dataset import YOLODataset, yolo_collate_fn
from utils import compute_ap, bbox_iou
from backbone import Backbone
from quantized_backbone import QuantBackbone


class YOLOLoss(nn.Module):
    '''构建YOLO的损失函数'''
    def __init__(self, anchors, input_shape, cuda=True):
        super(YOLOLoss, self).__init__()
        self.anchors = anchors  # 形状: [2, 2]
        self.num_anchors = len(anchors)
        self.num_classes = 0  # 只有1个类别
        self.bbox_attrs = 5 + self.num_classes  # 4+1+1
        self.input_shape = input_shape  # 输入图像大小
        self.device = 'cuda' if cuda else 'cpu' #指定设备
        
        # 阈值参数
        self.anchor_threshold = 4

        # 损失函数
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCELoss()
        
        # 损失权重
        self.box_ratio = 4
        self.obj_ratio = 1
        self.noobj_ratio = 0.5 

    def box_giou(self, b1, b2):
        """
        计算GIoU损失
        b1, b2: tensor, shape=(batch, anchor_num, feat_h, feat_w, 4)
        """
        # 预测框
        b1_xy = b1[..., :2]
        b1_wh = b1[..., 2:4]
        b1_wh_half = b1_wh / 2.
        b1_mins = b1_xy - b1_wh_half
        b1_maxes = b1_xy + b1_wh_half
        
        # 真实框
        b2_xy = b2[..., :2]
        b2_wh = b2[..., 2:4]
        b2_wh_half = b2_wh / 2.
        b2_mins = b2_xy - b2_wh_half
        b2_maxes = b2_xy + b2_wh_half

        # 计算IoU
        intersect_mins = torch.max(b1_mins, b2_mins)
        intersect_maxes = torch.min(b1_maxes, b2_maxes)
        intersect_wh = torch.max(intersect_maxes - intersect_mins, torch.zeros_like(intersect_maxes))
        intersect_area = intersect_wh[..., 0] * intersect_wh[..., 1]
        b1_area = b1_wh[..., 0] * b1_wh[..., 1]
        b2_area = b2_wh[..., 0] * b2_wh[..., 1]
        union_area = b1_area + b2_area - intersect_area
        iou = intersect_area / torch.clamp(union_area, min=1e-7)

        # 计算GIoU
        enclose_mins = torch.min(b1_mins, b2_mins)
        enclose_maxes = torch.max(b1_maxes, b2_maxes)
        enclose_wh = torch.max(enclose_maxes - enclose_mins, torch.zeros_like(intersect_maxes))
        enclose_area = enclose_wh[..., 0] * enclose_wh[..., 1]
        giou = iou - (enclose_area - union_area) / torch.clamp(enclose_area, min=1e-7)
        
        return giou
    
    def box_diou(self, b1, b2):
        """
        计算DIoU损失
        b1, b2: tensor, shape=(batch, anchor_num, feat_h, feat_w, 4)
        """
        # 预测框
        b1_xy = b1[..., :2]
        b1_wh = b1[..., 2:4]
        b1_wh_half = b1_wh / 2.
        b1_mins = b1_xy - b1_wh_half
        b1_maxes = b1_xy + b1_wh_half
        
        # 真实框
        b2_xy = b2[..., :2]
        b2_wh = b2[..., 2:4]
        b2_wh_half = b2_wh / 2.
        b2_mins = b2_xy - b2_wh_half
        b2_maxes = b2_xy + b2_wh_half

        # 计算IoU
        intersect_mins = torch.max(b1_mins, b2_mins)
        intersect_maxes = torch.min(b1_maxes, b2_maxes)
        intersect_wh = torch.max(intersect_maxes - intersect_mins, torch.zeros_like(intersect_maxes))
        intersect_area = intersect_wh[..., 0] * intersect_wh[..., 1]
        b1_area = b1_wh[..., 0] * b1_wh[..., 1]
        b2_area = b2_wh[..., 0] * b2_wh[..., 1]
        union_area = b1_area + b2_area - intersect_area
        iou = intersect_area / torch.clamp(union_area, min=1e-7)

        # 计算DIoU
        center = b1_xy - b2_xy
        center_distance = center[..., 0]**2 + center[..., 1]**2
        enclose_mins = torch.min(b1_mins, b2_mins)
        enclose_maxes = torch.max(b1_maxes, b2_maxes)
        enclose_wh = torch.max(enclose_maxes - enclose_mins, torch.zeros_like(intersect_maxes))
        enclose_distance = enclose_wh[..., 0]**2 + enclose_wh[..., 1] **2
        diou = iou - center_distance / torch.clamp(enclose_distance, min=1e-7)
        
        return diou

    def get_near_points(self, x, y, i, j):
        """获取邻近点（简化版本）"""
        sub_x = x - i
        sub_y = y - j
        if sub_x > 0.5 and sub_y > 0.5:
            return [[0, 0], [1, 0], [0, 1]]
        elif sub_x < 0.5 and sub_y > 0.5:
            return [[0, 0], [-1, 0], [0, 1]]
        elif sub_x < 0.5 and sub_y < 0.5:
            return [[0, 0], [-1, 0], [0, -1]]
        else:
            return [[0, 0], [1, 0], [0, -1]]

    def forward(self, predictions, labels):
        """
        Args:
            predictions: [batch_size, 2*(5), 20, 20]
            labels: list of tensors, 每个元素是 [num_gt, 5] (class, x_center, y_center, w, h)
        """

        self.batch_size = predictions.size(0)
        self.feature_size = predictions.size(2)
        
        # 计算步长
        self.stride = self.input_shape / self.feature_size
        
        # 相对于特征图的anchor
        self.scaled_anchors = torch.tensor(self.anchors / self.stride, device=self.device, requires_grad=False)
        
        # 构建目标（正负样本分配）
        y_true, obj_mask, noobj_mask = self.build_targets(labels)
        
        # 移动设备
        # if predictions.is_cuda:
        #     y_true = y_true.cuda()
        #     obj_mask = obj_mask.cuda()
        #     noobj_mask = noobj_mask.cuda()

        # 解码预测
        pred_boxes, pred_obj = self.predictions_box(predictions)
        
        # 计算GIOU损失（只对正样本）
        if obj_mask.sum() > 0:
            # 获取正样本的预测框和真实框
            pos_pred_boxes = pred_boxes[obj_mask == 1]
            pos_true_boxes = y_true[..., :4][obj_mask == 1]
            
            # 计算GIOU
            giou = self.box_diou(pos_pred_boxes, pos_true_boxes)
            loss_box = torch.mean(1.0 - giou) * self.box_ratio
        else:
            loss_box = torch.tensor(0.0).to(self.device)
        
        # 计算置信度损失
        # 正样本：目标 = 1
        pos_obj_loss = 0
        if obj_mask.sum() > 0:
            pos_obj_pred = pred_obj[obj_mask == 1]
            pos_obj_loss = self.bce_loss(pos_obj_pred, torch.ones_like(pos_obj_pred))
        
        # 负样本：目标 = 0
        neg_obj_loss = 0
        if noobj_mask.sum() > 0:
            neg_obj_pred = pred_obj[noobj_mask == 1]
            neg_obj_loss = self.bce_loss(neg_obj_pred, torch.zeros_like(neg_obj_pred))
        
        loss_obj = (pos_obj_loss + neg_obj_loss * self.noobj_ratio) * self.obj_ratio
        
        # 6. 总损失
        total_loss = loss_box + loss_obj
        
        return {
            'total_loss': total_loss,
            'loss_box': loss_box,
            'loss_obj': loss_obj
        }
    
    def build_targets(self, labels):
        """
        构建训练目标（正负样本分配）
        Args:
            labels: List[torch.Tensor]: 每个批次的真实框列表，每个张量形状为 (N, 5)，
                    其中每行是 (class, x, y, w, h)
        
        Returns:
            y_true: (batch_size, 2, 20, 20, 5+num_classes) 真实标签
            obj_mask: (batch_size, 2, 20, 20) 正样本掩码
            noobj_mask: (batch_size, 2, 20, 20) 负样本掩码
        """
        batch_size = len(labels)
        
        # 初始化 - 注意格式变为 [bs, anchor, grid, grid, attrs]
        y_true = torch.zeros(batch_size, self.num_anchors, self.feature_size, 
                            self.feature_size, self.bbox_attrs, device=self.device)
        obj_mask = torch.zeros(batch_size, self.num_anchors, self.feature_size, 
                            self.feature_size, device=self.device)
        noobj_mask = torch.ones(batch_size, self.num_anchors, self.feature_size, 
                            self.feature_size, device=self.device)
        
        for b in range(batch_size):
            # 获取有效目标（过滤无效的）
            batch_target = labels[b]
            valid_targets = batch_target[torch.sum(batch_target, dim=1) != 0]
            
            if len(valid_targets) == 0:
                continue
            
            # 转换到特征图尺度
            target_boxes = valid_targets.clone()
            target_boxes[:, 1:5] *= self.feature_size  # 中心点坐标和宽高
            
            # 为每个目标寻找最佳匹配的anchor
            for t_idx in range(len(target_boxes)):
                gt_box = target_boxes[t_idx]
                gt_class = int(gt_box[0].item())
                gt_x, gt_y, gt_w, gt_h = gt_box[1:5]
                
                # 目标中心点所在的grid cell
                grid_i = int(torch.floor(gt_x).item())
                grid_j = int(torch.floor(gt_y).item())
                grid_i = max(0, min(grid_i, self.feature_size - 1))
                grid_j = max(0, min(grid_j, self.feature_size - 1))
                
                # 计算目标与所有anchor的宽高比
                # best_anchors = []
                
                # for a_idx, anchor in enumerate(self.scaled_anchors):
                #     anchor_w, anchor_h = anchor
                    
                #     # 计算宽高比
                #     ratio_w = gt_w / anchor_w
                #     ratio_h = gt_h / anchor_h
                    
                #     # 取最大值作为匹配标准
                #     ratio = max(ratio_w, 1/ratio_w, ratio_h, 1/ratio_h)
                    
                #     if ratio < self.anchor_threshold:
                #         best_anchors.append(a_idx)

                # 为了手动加速运算，此处设置为全部anchor符合条件
                best_anchors = [0,1]
                
                # 如果匹配成功（宽高比在阈值内）
                for best_anchor in best_anchors:
                    # 标记为正样本
                    obj_mask[b, best_anchor, grid_j, grid_i] = 1
                    noobj_mask[b, best_anchor, grid_j, grid_i] = 0
                    
                    # 填充真实值
                    # 中心点偏移量
                    y_true[b, best_anchor, grid_j, grid_i, 0] = gt_x
                    y_true[b, best_anchor, grid_j, grid_i, 1] = gt_y
                    
                    # 宽高
                    y_true[b, best_anchor, grid_j, grid_i, 2] = gt_w
                    y_true[b, best_anchor, grid_j, grid_i, 3] = gt_h
                    
                    # 置信度
                    y_true[b, best_anchor, grid_j, grid_i, 4] = 1
        
        return y_true, obj_mask, noobj_mask

    def predictions_box(self, predictions):
        """
        解码模型预测
        Args:
            predictions: (batch_size, 2*(5+num_classes), 20, 20)
        
        Returns:
            pred_boxes: (batch_size, 2, 20, 20, 4) 解码后的边界框
            pred_obj: (batch_size, 2, 20, 20) 置信度
        """
        batch_size = predictions.shape[0]
        # 重新组织张量
        pred = predictions.view(batch_size, self.num_anchors, self.bbox_attrs, 
                            self.feature_size, self.feature_size)
        pred = pred.permute(0, 1, 3, 4, 2).contiguous()  # (B,2,20,20,5)
        
        # 提取各部分
        x = torch.sigmoid(pred[..., 0])
        y = torch.sigmoid(pred[..., 1])
        w = torch.sigmoid(pred[..., 2])
        h = torch.sigmoid(pred[..., 3])
        pred_obj = torch.sigmoid(pred[..., 4])   # 置信度
        
        # 构建网格 - 需要适配新格式
        grid_x = torch.arange(self.feature_size, device=self.device, 
                            dtype=torch.float32).repeat(self.feature_size, 1)
        grid_y = torch.arange(self.feature_size, device=self.device, 
                            dtype=torch.float32).repeat(self.feature_size, 1).t()
        
        # 扩展维度以匹配 pred 的格式
        grid_x = grid_x.unsqueeze(0).unsqueeze(0)  # (1,1,20,20)
        grid_y = grid_y.unsqueeze(0).unsqueeze(0)  # (1,1,20,20)
        
        # 解码边界框
        pred_boxes = torch.zeros_like(pred[..., :4])
        
        # 解码中心点坐标
        pred_boxes[..., 0] = (2 * x - 0.5) + grid_x
        pred_boxes[..., 1] = (2 * y - 0.5) + grid_y
        
        # 解码宽高
        anchor_w = self.scaled_anchors[:, 0]
        anchor_h = self.scaled_anchors[:, 1]
        anchor_w = anchor_w.repeat(batch_size, 1).repeat(1, 1, self.feature_size * self.feature_size).view(w.shape)
        anchor_h = anchor_h.repeat(batch_size, 1).repeat(1, 1, self.feature_size * self.feature_size).view(h.shape)
        pred_boxes[..., 2] = ((2 * w)**2 * anchor_w)
        pred_boxes[..., 3] = ((2 * h)**2 * anchor_h)
        
        return pred_boxes, pred_obj


class YOLO(nn.Module):
    '''构建完整的YOLO模型，包含量化的骨干网络，预测值处理等'''
    def __init__(self, anchors, input_shape, conf_threshold=0.5, nms_threshold=0.2, cuda=True,
                 quantize=False, bits=4, symmetric=False, percentile=99.9, noise_level=0):
        super().__init__()
        if quantize:
            self.backbone = QuantBackbone(img_size=input_shape,cuda=cuda,bits=bits,symmetric=symmetric,percentile=percentile, noise_level=noise_level)
        else:
            self.backbone = Backbone(img_size=input_shape, noise_level=noise_level, percentile=percentile)
        self.yololoss = YOLOLoss(anchors, input_shape, cuda)
        self.device = 'cuda' if cuda else 'cpu'
        self.anchors = torch.tensor(anchors,requires_grad=False,device=self.device)
        self.num_anchors = len(anchors)
        self.bbox_attrs = 5
        self.input_shape = input_shape
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

    def forward(self, x, labels=None):
        output = self.backbone(x)
        if labels is not None:
            loss_dict = self.yololoss(output, labels)
            return loss_dict
        else:
            detections = self.get_bboxes(output)
            return detections

    def get_bboxes(self, output):
        '''
        此函数与YOLOloss中的predictions_box函数基本一致，不过添加了更多后处理过程。
        '''
        batch_size = output.shape[0]
        feature_size = output.shape[-1]
        stride = self.input_shape / feature_size

        # 重新组织张量
        pred = output.view(batch_size, self.num_anchors, self.bbox_attrs, feature_size, feature_size)
        pred = pred.permute(0, 1, 3, 4, 2).contiguous()  # (B,2,20,20,6)
        
        # 提取各部分
        x = torch.sigmoid(pred[..., 0])
        y = torch.sigmoid(pred[..., 1])
        w = torch.sigmoid(pred[..., 2])
        h = torch.sigmoid(pred[..., 3])
        pred_obj = torch.sigmoid(pred[..., 4])   # 置信度
        
        # 构建网格 - 需要适配新格式
        grid_x = torch.arange(feature_size, dtype=torch.float32, device=self.device).repeat(feature_size, 1)
        grid_y = torch.arange(feature_size, dtype=torch.float32, device=self.device).repeat(feature_size, 1).t()
        
        # 扩展维度以匹配 pred 的格式
        grid_x = grid_x.unsqueeze(0).unsqueeze(0)  # (1,1,20,20)
        grid_y = grid_y.unsqueeze(0).unsqueeze(0)  # (1,1,20,20)
        
        # 解码边界框
        pred_boxes = torch.zeros_like(pred[..., :4])
        
        # 解码中心点坐标
        pred_boxes[..., 0] = (2 * x - 0.5 + grid_x) * stride
        pred_boxes[..., 1] = (2 * y - 0.5 + grid_y) * stride
        
        # 解码宽高
        anchor_w = self.anchors[:, 0]
        anchor_h = self.anchors[:, 1]
        anchor_w = anchor_w.repeat(batch_size, 1).repeat(1, 1, feature_size ** 2).view(w.shape)
        anchor_h = anchor_h.repeat(batch_size, 1).repeat(1, 1, feature_size ** 2).view(h.shape)
        pred_boxes[..., 2] = ((2 * w)**2 * anchor_w)
        pred_boxes[..., 3] = ((2 * h)**2 * anchor_h)

        # 将中心点坐标转换为角点坐标 (x, y, w, h) -> (x1, y1, x2, y2)
        pred_boxes_xyxy = torch.zeros_like(pred_boxes)
        pred_boxes_xyxy[..., 0] = pred_boxes[..., 0] - pred_boxes[..., 2] / 2  # x1
        pred_boxes_xyxy[..., 1] = pred_boxes[..., 1] - pred_boxes[..., 3] / 2  # y1
        pred_boxes_xyxy[..., 2] = pred_boxes[..., 0] + pred_boxes[..., 2] / 2  # x2
        pred_boxes_xyxy[..., 3] = pred_boxes[..., 1] + pred_boxes[..., 3] / 2  # y2
        
        # 限制边界框在图像范围内
        pred_boxes_xyxy[..., 0::2] = torch.clamp(pred_boxes_xyxy[..., 0::2], 0, self.input_shape)
        pred_boxes_xyxy[..., 1::2] = torch.clamp(pred_boxes_xyxy[..., 1::2], 0, self.input_shape)
        
        return self.non_max_suppression(pred_boxes_xyxy, pred_obj)

    def non_max_suppression(self, pred_boxes, pred_obj):
        """
        非极大值抑制 (NMS) 函数
        
        Args:
            pred_boxes: 预测边界框，形状为 (B, A, H, W, 4)，格式为 (x1, y1, x2, y2)
            pred_obj: 目标置信度，形状为 (B, A, H, W)
        
        Returns:
            List[torch.Tensor]: 每个图像的检测结果列表，每个张量形状为 (N, 5)，
                                其中每行是 (x1, y1, x2, y2, conf)
        """
        batch_size = pred_boxes.shape[0]
        
        # 存储每个图像的最终检测结果
        all_detections = []
        
        # 对每个图像单独处理
        for batch_idx in range(batch_size):
            # 展平预测结果: (A, H, W) -> (A*H*W,)
            boxes_flat = pred_boxes[batch_idx].view(-1, 4)  # (A*H*W, 4)
            scores_flat = pred_obj[batch_idx].view(-1)      # (A*H*W,)
            
            # 应用置信度阈值筛选
            conf_mask = scores_flat >= self.conf_threshold
            boxes_filtered = boxes_flat[conf_mask]
            scores_filtered = scores_flat[conf_mask]
            
            if len(boxes_filtered) == 0:
                all_detections.append(torch.zeros((0, 5), device=self.device))
                continue
            

            final_scores = scores_filtered
            
            # 按分数降序排序
            sorted_indices = torch.argsort(scores_filtered, descending=True)
            boxes_sorted = boxes_filtered[sorted_indices]
            scores_sorted = scores_filtered[sorted_indices]
            
            # 进行NMS
            keep = []
            while sorted_indices.shape[0] > 0:
                # 取当前最高分框
                current_idx = 0
                current_box = boxes_sorted[current_idx]
                keep.append(sorted_indices[current_idx].item())
                
                if sorted_indices.shape[0] == 1:
                    break
                
                # 获取剩余框
                remaining_boxes = boxes_sorted[current_idx + 1:]
                
                # 计算IoU
                iou = bbox_iou(current_box, remaining_boxes).squeeze()
                
                # 保留IoU小于阈值的框
                keep_mask = iou < self.nms_threshold
                
                # 更新排序后的框和索引
                boxes_sorted = remaining_boxes[keep_mask]
                scores_sorted = scores_sorted[current_idx + 1:][keep_mask]
                sorted_indices = sorted_indices[current_idx + 1:][keep_mask]
            
            # 整理最终结果
            if keep:
                final_indices = torch.tensor(keep, device=self.device)
                final_boxes = boxes_filtered[final_indices]
                final_scores = scores_filtered[final_indices]
                
                # 组合结果: [x1, y1, x2, y2, conf]
                detections = torch.cat([
                    final_boxes,
                    final_scores.unsqueeze(1),
                ], dim=1)
            else:
                detections = torch.zeros((0, 5), device=self.device)
            
            all_detections.append(detections)
        
        return all_detections


# 使用示例
if __name__ == "__main__":
    img_path = 'data/images/valid/'
    batch_size = 4
    device = 'cuda'

    img_size = 320
    anchors = np.loadtxt('data/anchor.txt').reshape(-1,2)
    model = YOLO(anchors,img_size,quantize=True)
    model.to(device)

    test_dataloader = DataLoader(YOLODataset(img_path),batch_size,collate_fn=yolo_collate_fn)
    
    
    # 计算损失
    for imgs, labs in test_dataloader:
        imgs = imgs.to(device)
        loss = model(imgs,labs)
        print(loss)
        break
    
    # 测试目标分配
    y_true, obj_masj, noobj_mask = model.yololoss.build_targets(labs)
    print(f"y_true shape: {y_true.shape}")
    print(f"noobj_mask shape: {noobj_mask.shape}")
    print(f"Positive samples: {torch.sum(y_true[..., 4] == 1).item()}")
    