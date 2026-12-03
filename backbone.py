import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from torchinfo import summary


class Backbone(nn.Module):
    def __init__(self, img_size: int = 320, num_classes=0, num_anchors=2,
                 noise_level=0, percentile=99.9):
        super().__init__()
        self.img_size = img_size

        # 噪声参数：percentile 始终传入，with_noise/noise_level 仅在 noise_level > 0 时启用
        conv_noise_kwargs = {'percentile': percentile}
        if noise_level > 0:
            conv_noise_kwargs['with_noise'] = True
            conv_noise_kwargs['noise_level'] = noise_level

        # 网络结构
        # 初始输入3，320，320
        self.conv1 = ConvBlock(3, 32, 3, 2, with_noise=False)
        # 32，160，160
        self.conv2 = ConvBlock(32, 64, 3, 2, **conv_noise_kwargs)
        # 64，80，80
        self.csp1 = CSPBlock(64, 64)
        # 64，80，80
        self.conv3 = ConvBlock(64, 128, 3, 2, **conv_noise_kwargs)
        # 128，40，40
        self.conv4 = ConvBlock(128, 256, 3, 2, **conv_noise_kwargs)
        # 256，20，20
        self.sppf = SPPF(256, 256)
        # 256，20，20
        self.conv5 = ConvBlock(256, 256, 3, 2, **conv_noise_kwargs)
        # 256，10，10
        self.head_conv = nn.Conv2d(256, num_anchors * (5 + num_classes), 1)
        # 最终输出num_anchors*(5+num_classes)，10，10
        
        # 初始化参数
        self._initialize_weights()
    
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Backbone
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.csp1(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.sppf(x)
        x = self.conv5(x)
        # head
        outputs = self.head_conv(x)
        
        return outputs
    
    def set_noise_level(self, noise_level: float):
        """仅对下采样卷积层(conv2~conv5)设置噪声水平"""
        for name in ['conv2', 'conv3', 'conv4', 'conv5']:
            conv_block = getattr(self, name)
            conv_block.with_noise = noise_level > 0
            conv_block.noise_level = noise_level

    def _initialize_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

class ConvBlock(nn.Module):
    """卷积块：Conv + BN + ReLU，支持可选的高斯噪声注入
    噪声尺度 = noise_level * delta_x * delta_w * sqrt(add_times)
    在 conv 之后、BN+激活之前注入噪声。
    """
    def __init__(self, in_channels, out_channels, kernel=3, stride=1,
                 with_noise=False, noise_level=0, percentile=99.9):
        super().__init__()
        padding = kernel // 2
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel, stride=stride,
            padding=padding, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU()
        self.with_noise = with_noise
        self.noise_level = noise_level
        self.percentile = percentile
        self.add_times = in_channels * kernel * kernel

    def forward(self, x):
        if self.with_noise:
            scale, min_val, max_val = self._compute_scale(x)
            # print(scale, min_val, max_val)
            x = torch.clamp(x, min_val, max_val)
            x = self.conv(x)
            noise = torch.normal(0, 1, x.shape, device=x.device) * self.noise_level * scale
            x = x + noise
        else:
            x = self.conv(x)
        return self.act(self.bn(x))

    def _compute_scale(self, x):
        w = self.conv.weight.data
        delta_w = torch.max(torch.abs(w)).item()

        x_np = x.detach().cpu().numpy()
        min_val = np.percentile(x_np, 100 - self.percentile)
        max_val = np.percentile(x_np, self.percentile)
        delta_x = max_val - min_val

        return delta_x * delta_w * np.sqrt(self.add_times), min_val, max_val

class Bottleneck(nn.Module):
    # bottleneck结构，含残差链接
    def __init__(self, c1, c2, shortcut=True,
                 with_noise=False, noise_level=0, percentile=99.9):
        super(Bottleneck, self).__init__()
        c_ = c2 // 2  # hidden channels
        self.cv1 = ConvBlock(c1, c_, 1, 1,
                             with_noise=with_noise, noise_level=noise_level, percentile=percentile)
        self.cv2 = ConvBlock(c_, c2, 3, 1,
                             with_noise=with_noise, noise_level=noise_level, percentile=percentile)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class CSPBlock(nn.Module):
    """标准CSP结构"""
    def __init__(self, in_channels, out_channels,
                 with_noise=False, noise_level=0, percentile=99.9):
        super().__init__()
        hidden_channels = out_channels // 2

        self.conv1 = ConvBlock(in_channels, hidden_channels, kernel=1,
                               with_noise=with_noise, noise_level=noise_level, percentile=percentile)
        self.conv2 = ConvBlock(in_channels, hidden_channels, kernel=1,
                               with_noise=with_noise, noise_level=noise_level, percentile=percentile)
        self.conv3 = ConvBlock(hidden_channels * 2, out_channels, kernel=1,
                               with_noise=with_noise, noise_level=noise_level, percentile=percentile)

        self.bottleneck = Bottleneck(hidden_channels, hidden_channels, shortcut=True,
                                     with_noise=with_noise, noise_level=noise_level, percentile=percentile)
    
    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x2 = self.bottleneck(x2)
        x = torch.cat([x1, x2], dim=1)
        return self.conv3(x)

class SPPF(nn.Module):
    """空间金字塔池化快速版"""
    def __init__(self, in_channels, out_channels,
                 with_noise=False, noise_level=0, percentile=99.9):
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = ConvBlock(in_channels, hidden_channels, kernel=1,
                               with_noise=with_noise, noise_level=noise_level, percentile=percentile)
        self.conv2 = ConvBlock(hidden_channels * 4, out_channels, kernel=1,
                               with_noise=with_noise, noise_level=noise_level, percentile=percentile)
        
        # 不同尺寸的最大池化
        self.pool1 = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.pool2 = nn.MaxPool2d(kernel_size=9, stride=1, padding=4)
        self.pool3 = nn.MaxPool2d(kernel_size=13, stride=1, padding=6)
    
    def forward(self, x):
        x = self.conv1(x)
        x1 = self.pool1(x)
        x2 = self.pool2(x1)
        x3 = self.pool3(x2)
        x = torch.cat([x, x1, x2, x3], dim=1)
        return self.conv2(x)
    
class SPP(nn.Module):
    # 空间金字塔池化
    def __init__(self, c1, c2, k=(5, 9, 13),
                 with_noise=False, noise_level=0, percentile=99.9):
        super(SPP, self).__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = ConvBlock(c1, c_, 1, 1,
                             with_noise=with_noise, noise_level=noise_level, percentile=percentile)
        self.cv2 = ConvBlock(c_ * (len(k) + 1), c2, 1, 1,
                             with_noise=with_noise, noise_level=noise_level, percentile=percentile)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x):
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))
    

if __name__ == "__main__":
    test = Backbone()
    test = test.to('cuda')
    summary(test,(1,3,320,320))