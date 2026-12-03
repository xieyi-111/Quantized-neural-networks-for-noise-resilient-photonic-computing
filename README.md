# 低比特量化与噪声注入车辆检测

基于简化 YOLO 结构的单类别车辆检测研究代码，包含 FP32 训练、训练后量化（PTQ）、量化感知训练（QAT）及高斯噪声注入。默认输入为 320×320，使用两个锚框和单尺度检测头，采用 DIoU 与目标置信度损失。

## 算法实现

- `backbone.py`：浮点骨干网络。
- `quantized_backbone.py`：量化器、STE 伪量化、校准及噪声注入。当前 QuantBackbone 的 conv1 使用 8-bit，conv2–conv5 使用目标位宽并支持噪声；当前实例化的 CSP、SPPF 和检测头保持浮点计算。
- `model.py`：模型封装、损失、预测解码与 NMS。
- `dataset.py`、`utils.py`：数据预处理、指标及可视化工具。
- `train.py`、`QAT.py`、`PTQ.py`：训练和校准入口。
- `test.py`：训练流程依赖的 AP 验证函数，故保留。
- `detect.py`：批量图片推理入口。
- `data_select.py`、`data_split.py`、`anchor.py`：数据筛选、划分和锚框生成。
- `data/anchor.txt`：当前 320×320 配置所用锚框。

量化通过浮点张量模拟低比特离散值，不是原生整数推理或压缩权重格式。噪声在指定卷积层输出处、BN/激活之前注入。噪声强度为 0 时关闭。

## 安装

使用独立 Python 环境，并安装与设备匹配的 PyTorch，然后执行：

```bash
python -m pip install -r requirements.txt
```

依赖未锁定版本，尚未进行全新环境的兼容性测试。训练脚本默认使用 CUDA；仅使用 CPU 时须修改 train.py、QAT.py、PTQ.py 中的 device。根据显存调整 batch_size 和 calibration_samples。

## 准备数据

本仓库不包含数据集、训练权重或检测样例。自行准备具有使用权限的数据，按下列结构放置：

```text
data/
  anchor.txt
  images/train/*.jpg
  images/valid/*.jpg
  labels/train/*.txt
  labels/valid/*.txt
```

图片与标签同名；每行标签为 `0 x_center y_center width height`，坐标归一化到 0–1。模型只检测 car，无单独的多类别分类分支。

若使用原项目 BIT-Vehicle 数据流程，将原始图片放在 `original_data/JPEGImages`，标注放在 `original_data/VehicleInfo.txt`，然后运行 `python data_select.py` 和 `python data_split.py`。筛选排除 Bus、Truck、Minivan，将剩余类别合并为 car。划分脚本会移动自行准备的数据文件，应只运行一次。也可以直接准备上述 YOLO 格式数据。

更换数据时可运行 `python anchor.py` 重新生成锚框；修改输入尺寸时需同步相关脚本和锚框配置。

## 训练与推理

所有命令均在本仓库根目录运行。

### 1. FP32 训练

```bash
python train.py
```

默认保存到 `weight/best_model_89.pt`。训练轮数、批大小和数据路径在脚本中配置。

### 2. 低比特 QAT 与噪声训练

```bash
python QAT.py --bits 8 --pretrained weight/best_model_89.pt --noise_level 0.02
python QAT.py --bits 4 --pretrained weight/best_model_89.pt --noise_level 0 --batch_size 32
```

支持 4/6/8-bit，默认输出 `weight/best_{bits}bit_model.pt`。QAT 可直接加载 FP32 state_dict，不要求先执行 PTQ。输入图像的量化由 dataset.py 的 quantized_bits 控制；当前 QAT 未显式传入该参数，因此它不会自动随 --bits 改变。

### 3. 校准并保存量化参数

```bash
python PTQ.py
```

默认读取 `weight/best_8bit_model.pt`，保存包含 `model_state_dict` 和 `quantization_params` 的 `weight/best_8bit_test.pt`。运行前核对脚本顶部的位宽、噪声、输入权重及保存路径；其他位宽需同步修改配置与数据集 quantized_bits。

### 4. 检测

将图片放入自行创建的 `detect_imgs/`：

```bash
python detect.py --quantize 1 --bits 8 --weight weight/best_8bit_test.pt --noise_level 0.02 --test_path detect_imgs --output_dir outputs/quantized
python detect.py --quantize 0 --weight weight/best_model_89.pt --noise_level 0 --device cpu --test_path detect_imgs --output_dir outputs/fp32
```

量化检测的位宽应与训练、校准配置一致。输出图像及新产生的权重会由 .gitignore 排除。

