import torch
import torch.nn as nn
import numpy as np
from torchinfo import summary


class QuantBackbone(nn.Module):
    def __init__(self, img_size: int = 320, num_classes=0, num_anchors=2, cuda=True, bits=4, symmetric=False, percentile=99.9,
                 noise_level=0):
        super().__init__()
        self.img_size = img_size
        self.device = 'cuda' if cuda else 'cpu'

        # 量化层公共参数，下采样层额外注入噪声
        qt = {'bits': bits, 'symmetric': symmetric, 'percentile': percentile}
        qt_n = {**qt, 'with_noise': noise_level > 0, 'noise_level': noise_level}

        # 网络结构
        # 初始输入3，320，320
        self.conv1 = QuantizedConvBlock(3, 32, 3, 2, bits=8, symmetric=symmetric, percentile=percentile, with_noise=False)
        # 32，160，160
        self.conv2 = QuantizedConvBlock(32, 64, 3, 2, **qt_n)
        # 64，80，80
        self.csp1 = CSPBlock(64, 64)
        # 64, 80, 80
        self.conv3 = QuantizedConvBlock(64, 128, 3, 2, **qt_n)
        # 128，40，40
        self.conv4 = QuantizedConvBlock(128, 256, 3, 2, **qt_n)
        # 256，20，20
        self.sppf = SPPF(256, 256)
        # 256，20，20
        self.conv5 = QuantizedConvBlock(256, 256, 3, 2, **qt_n)
        # 256, 10, 10
        self.head_conv = nn.Conv2d(256, num_anchors * (5 + num_classes), 1)
        # 最终输出num_anchors*(5+num_classes)，10，10

        # 初始化参数
        self._initialize_weights()

        self.quantized = False

    def set_noise_level(self, noise_level: float):
        """仅对下采样卷积层(conv2~conv5)设置噪声水平"""
        for name in ['conv2', 'conv3', 'conv4', 'conv5']:
            conv_block = getattr(self, name)
            conv_block.conv.with_noise = noise_level > 0
            conv_block.conv.noise_level = noise_level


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
        output = self.head_conv(x)
        
        return output
    
    def prepare_quantization(self, calibration_data):
        """准备量化：校准量化参数"""
        self.eval()
        # 将所有quantied参数设置为false
        self.recursive_search()
        
        # 校准输入量化器
        with torch.no_grad():
            calibration_data = calibration_data.to(self.device)
            _ = self.forward(calibration_data)

        self.quantized = True
        print('已完成量化准备')

    def recursive_search(self, module=None, prefix: str = ''):
        """通过递归将所有量化层设置为未量化"""
        module = self if module is None else module
        for name, child in module.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            # 检查是否是目标模块
            if hasattr(child, 'quantized'):
                setattr(child,'quantized',False)

            # 递归搜索
            self.recursive_search(child, full_name)

    def get_quantization_params(self) -> dict:
        """收集所有量化器的 scale 和 zero_point，用于持久化保存"""
        params = {}
        for name, module in self.named_modules():
            for attr_name in dir(module):
                attr = getattr(module, attr_name, None)
                if isinstance(attr, BaseQuantizer) and attr.scale is not None:
                    key = f"{name}.{attr_name}" if name else attr_name
                    params[key] = {
                        'scale': attr.scale,
                        'zero_point': attr.zero_point,
                        'bits': attr.bits,
                        'symmetric': attr.symmetric,
                        'qmin': attr.qmin,
                        'qmax': attr.qmax,
                    }
        return params

    def load_quantization_params(self, params: dict):
        """加载量化参数并直接进入量化推理模式，无需重新校准"""
        for name, module in self.named_modules():
            for attr_name in dir(module):
                attr = getattr(module, attr_name, None)
                key = f"{name}.{attr_name}" if name else attr_name
                if isinstance(attr, BaseQuantizer) and key in params:
                    p = params[key]
                    attr.scale = p['scale']
                    attr.zero_point = p['zero_point']
                    attr.bits = p['bits']
                    attr.symmetric = p['symmetric']
                    attr.qmin = p['qmin']
                    attr.qmax = p['qmax']
        # 将所有量化层标记为已量化，跳过校准
        for module in self.modules():
            if hasattr(module, 'quantized'):
                module.quantized = True
        self.quantized = True
    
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

class BaseQuantizer:
    """基础量化器"""
    def __init__(self, bits: int = 8, symmetric: bool = False):
        self.bits = bits
        self.symmetric = symmetric
        self.scale = None
        self.zero_point = None
        
        if symmetric:
            self.qmin = -2 ** (bits - 1)
            self.qmax = 2 ** (bits - 1) - 1
        else:
            self.qmin = 0
            self.qmax = 2 ** bits - 1
    
    def observe(self, x: torch.Tensor):
        """观察数据分布，计算量化参数"""
        if self.symmetric:
            # 对称量化：scale基于最大绝对值
            max_val = torch.max(torch.abs(x)).item()
            self.scale = max_val / (2 ** (self.bits - 1) - 1)
            self.zero_point = 0
        else:
            # 非对称量化：scale基于最小最大值
            min_val = torch.min(x).item()
            max_val = torch.max(x).item()
            self.scale = (max_val - min_val) / (self.qmax - self.qmin)
            self.zero_point = torch.round(torch.tensor(self.qmin - min_val / self.scale))

    def calibration(self, x: torch.Tensor, percentile: float):
        """观察校准数据分布，统计量化参数"""
        if self.symmetric:
            # 对称量化：scale基于最大绝对值
            x = x.detach().cpu().numpy()
            max_val = np.percentile(np.abs(x), percentile)
            self.scale = max_val / (2 ** (self.bits - 1) - 1)
            self.zero_point = 0
        else:
            # 非对称量化：scale基于最小最大值
            x = x.detach().cpu().numpy()
            min_val = np.percentile(x, 100 - percentile)
            max_val = np.percentile(x, percentile)
            self.scale = (max_val - min_val) / (self.qmax - self.qmin)
            self.zero_point = torch.round(torch.tensor(self.qmin - min_val / self.scale))

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        """量化张量"""
        if self.scale is None:
            raise ValueError("Quantizer not calibrated. Call observe() first.")
        
        # 量化公式：q = round(x / scale) + zero_point
        x_int = torch.round(x / self.scale + self.zero_point)
        x_int = torch.clamp(x_int, self.qmin, self.qmax)
        
        return x_int
    
    def dequantize(self, x_int: torch.Tensor) -> torch.Tensor:
        """反量化张量"""
        if self.scale is None:
            raise ValueError("Quantizer not calibrated.")
        
        # 反量化公式：x = (q - zero_point) * scale
        return (x_int - self.zero_point) * self.scale
    
    def fake_quantize(self, x: torch.Tensor, percentile: float=100) -> torch.Tensor:
        """伪量化：量化后立即反量化，用于训练"""
        self.calibration(x, percentile)
        
        x_int = self.quantize(x)
        x_fake = self.dequantize(x_int)
        
        # 直通估计器：在前向传播中量化，在反向传播中跳过量化
        return x + (x_fake - x).detach()

class QuantConv2d(nn.Module):
    """可量化的卷积层，支持可配置的输出噪声"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1, bias=False,
                 bits=4, symmetric=False, percentile=99.9, noise_level=0, with_noise=False):
        super().__init__()

        # 原始卷积层
        self.weight = nn.Parameter(torch.randn([out_channels,in_channels,kernel_size,kernel_size]))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

        # 权重量化器
        self.weight_quantizer = BaseQuantizer(bits=bits, symmetric=True)
        self.bias_quantizer = BaseQuantizer(bits=bits, symmetric=symmetric) if bias else None

        # 激活量化器（通常使用非对称量化）
        self.input_quantizer = BaseQuantizer(bits=bits, symmetric=False)
        self.output_quantizer = BaseQuantizer(bits=bits, symmetric=symmetric)

        # 量化配置
        self.bits = bits
        self.symmetric = symmetric
        self.quantized = False
        self.percentile = percentile
        self.noise_level = noise_level
        self.with_noise = with_noise
        self.add_times = in_channels * kernel_size * kernel_size
        
    def forward(self, x):
        # 1. 输入量化
        if not self.quantized:
            # 未校准时执行校准
            self.input_quantizer.calibration(x,self.percentile)
        else:
            pass
        if self.training:
            # 训练时：伪量化
            x = self.input_quantizer.fake_quantize(x,self.percentile)
        else:
            # 推理时: 真实量化
            x_int = self.input_quantizer.quantize(x)
            x = self.input_quantizer.dequantize(x_int)

        # 2. 权重量化
        if not self.quantized:
            self.weight.data = self.weight_quantizer.fake_quantize(self.weight.data)
            if self.bias_quantizer is not None and self.bias is not None:
                self.bias.data = self.bias_quantizer.fake_quantize(self.bias.data)
        else:
            pass
        if self.training:
            # 训练时：应用伪量化
            self.weight.data = self.weight_quantizer.fake_quantize(self.weight.data)
            if self.bias_quantizer is not None and self.bias is not None:
                self.bias.data = self.bias_quantizer.fake_quantize(self.bias.data)
        else:
            # 推理时: 直接用已有参数
            pass

        # 3. 执行卷积
        output = nn.functional.conv2d(x, self.weight, self.bias,
                                      self.stride, self.padding,
                                      self.dilation, self.groups)
        
        # 4. 输出量化
        if not self.quantized:
            # 未校准时执行校准
            self.output_quantizer.calibration(output,self.percentile)

        # 引入量化噪声（训练和推理均生效）
        if self.with_noise and self.noise_level > 0:
            delta_x = self.input_quantizer.scale * self.input_quantizer.qmax
            delta_w = self.weight_quantizer.scale * self.weight_quantizer.qmax
            scale = delta_x * delta_w * np.sqrt(self.add_times)
            noise = torch.normal(0, 1, output.shape, device=output.device) * self.noise_level * scale
            output = output + noise

        if self.training:
            # 训练时：伪量化
            output = self.output_quantizer.fake_quantize(output,self.percentile)
        else:
            # 推理时：真实量化
            output_int = self.output_quantizer.quantize(output)
            output = self.output_quantizer.dequantize(output_int)

        # 5. 修改校准状态
        self.quantized = True
        
        return output
    
class QuantizedConvBlock(nn.Module):
    """卷积块：QuantConv + BN + ReLU"""
    def __init__(self, in_channels, out_channels, kernel=3, stride=1, bits=4, symmetric=False, percentile=99.9,
                 with_noise=False, noise_level=0):
        super().__init__()
        padding = kernel // 2
        self.conv = QuantConv2d(in_channels, out_channels,
                                 kernel_size=kernel, stride=stride,
                                 padding=padding, bias=False,
                                 bits=bits, symmetric=symmetric, percentile=percentile, noise_level=noise_level, with_noise=with_noise)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

  
class ConvBlock(nn.Module):
    """卷积块：Conv + BN + ReLU"""
    def __init__(self, in_channels, out_channels, kernel=3, stride=1):
        super().__init__()
        padding = kernel // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel,
                              stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Bottleneck(nn.Module):
    """bottleneck结构，含残差连接"""
    def __init__(self, c1, c2, shortcut=True):
        super().__init__()
        c_ = c2 // 2
        self.cv1 = ConvBlock(c1, c_, 1, 1)
        self.cv2 = ConvBlock(c_, c2, 3, 1)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class QuantizedBottleneck(nn.Module):
    """量化版bottleneck结构"""
    def __init__(self, c1, c2, shortcut=True, bits=4, symmetric=False, percentile=99.9,
                 with_noise=False, noise_level=0):
        super().__init__()
        c_ = c2 // 2
        self.cv1 = QuantizedConvBlock(c1, c_, 1, 1, bits=bits,
                                       symmetric=symmetric, percentile=percentile,
                                       with_noise=with_noise, noise_level=noise_level)
        self.cv2 = QuantizedConvBlock(c_, c2, 3, 1, bits=bits,
                                       symmetric=symmetric, percentile=percentile,
                                       with_noise=with_noise, noise_level=noise_level)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class CSPBlock(nn.Module):
    """标准CSP结构"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        hidden_channels = out_channels // 2

        self.conv1 = ConvBlock(in_channels, hidden_channels, kernel=1)
        self.conv2 = ConvBlock(in_channels, hidden_channels, kernel=1)
        self.conv3 = ConvBlock(hidden_channels * 2, out_channels, kernel=1)
        self.bottleneck = Bottleneck(hidden_channels, hidden_channels, shortcut=True)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x2 = self.bottleneck(x2)
        x = torch.cat([x1, x2], dim=1)
        return self.conv3(x)


class QuantizedCSPBlock(nn.Module):
    """量化版CSP结构"""
    def __init__(self, in_channels, out_channels, bits=4, symmetric=False, percentile=99.9,
                 with_noise=False, noise_level=0):
        super().__init__()
        hidden_channels = out_channels // 2

        self.conv1 = QuantizedConvBlock(in_channels, hidden_channels, kernel=1, bits=bits,
                                         symmetric=symmetric, percentile=percentile,
                                         with_noise=with_noise, noise_level=noise_level)
        self.conv2 = QuantizedConvBlock(in_channels, hidden_channels, kernel=1, bits=bits,
                                         symmetric=symmetric, percentile=percentile,
                                         with_noise=with_noise, noise_level=noise_level)
        self.conv3 = QuantizedConvBlock(hidden_channels * 2, out_channels, kernel=1, bits=bits,
                                         symmetric=symmetric, percentile=percentile,
                                         with_noise=with_noise, noise_level=noise_level)

        self.bottleneck = QuantizedBottleneck(hidden_channels, hidden_channels, shortcut=True,
                                               bits=bits, symmetric=symmetric, percentile=percentile,
                                               with_noise=with_noise, noise_level=noise_level)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x2 = self.bottleneck(x2)
        x = torch.cat([x1, x2], dim=1)
        return self.conv3(x)

class SPPF(nn.Module):
    """空间金字塔池化快速版"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = ConvBlock(in_channels, hidden_channels, kernel=1)
        self.conv2 = ConvBlock(hidden_channels * 4, out_channels, kernel=1)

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


class QuantizedSPPF(nn.Module):
    """量化版空间金字塔池化快速版"""
    def __init__(self, in_channels, out_channels, bits=4, symmetric=False, percentile=99.9,
                 with_noise=False, noise_level=0):
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = ConvBlock(in_channels, hidden_channels, kernel=1)
        # self.conv1 = QuantizedConvBlock(in_channels, hidden_channels, kernel=1, bits=bits,
        #                                  symmetric=symmetric, percentile=percentile,
        #                                  with_noise=with_noise, noise_level=noise_level)
        self.conv2 = QuantizedConvBlock(hidden_channels * 4, out_channels, kernel=1, bits=bits,
                                         symmetric=symmetric, percentile=percentile,
                                         with_noise=with_noise, noise_level=noise_level)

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
