# YOLO + TensorRT 部署指南

基于 Ultralytics YOLOv8 模型，在 **NVIDIA RTX 4050 Laptop GPU (6GB)** 上完成 TensorRT 推理部署的完整流程。

## 环境

| 组件 | 版本 |
|------|------|
| OS | Windows 11 |
| GPU | NVIDIA GeForce RTX 4050 Laptop (SM 8.9, 6GB VRAM) |
| CUDA | 13.3 |
| Python | 3.11 |
| TensorRT | 10.16.1 |
| ONNX Runtime | 最新版 |
| Ultralytics | 8.4.104 |

## 快速开始

### 1. 安装 TensorRT

TensorRT 在 Windows 上无法通过 `pip install` 直接安装（均需源码编译），必须从 NVIDIA 官网下载 ZIP 包。

```bash
# 下载地址
https://developer.nvidia.com/tensorrt/download
# 选择：TensorRT 10.x GA for Windows + CUDA 13.x ZIP Package

# 解压后安装 Python wheel
pip install python/tensorrt-*-cp311-none-win_amd64.whl

# 将 bin 目录加入系统 PATH（关键！DLL 在 bin 目录）
setx PATH "%PATH%;D:\TensorRT\TensorRT-10.16.1.11\bin"
```

### 2. 安装 Python 依赖

```bash
pip install ultralytics onnxruntime opencv-python
```

### 3. 导出模型

```bash
# PT → ONNX（CPU 版 PyTorch 即可完成）
yolo export model=yolov8n.pt format=onnx opset=17 simplify=True

# ONNX → TensorRT Engine（需要 GPU）
trtexec --onnx=yolov8n.onnx --saveEngine=yolov8n_fp16.engine --fp16
```

### 4. 推理

#### 方式 A：ONNX Runtime 推理（CPU 即可）

```bash
python inference_onnx.py
```

#### 方式 B：TensorRT Engine 推理（GPU 加速）

```python
from ultralytics import YOLO
model = YOLO("yolov8n_fp16.engine")
results = model("image.jpg")
```

## 核心文件

```text
d:\YOLO/
├── .gitignore              # Git 忽略模型文件等
├── inference_onnx.py       # ONNX Runtime 推理脚本
├── yolov8n.pt              # PyTorch 原始模型（需下载：yolo download）
├── yolov8n.onnx            # ONNX 中间格式（需导出：yolo export）
└── yolov8n_fp16.engine     # TensorRT 引擎（需构建：trtexec）
```

## 数据流

```
yolov8n.pt ──torch.onnx──▶ yolov8n.onnx ──trtexec──▶ yolov8n_fp16.engine
   (6.5 MB)                  (12.8 MB)                   (~15 MB)
   PyTorch                   通用格式                    GPU 优化引擎
```

## Trtexec 常用参数

| 参数 | 说明 |
|------|------|
| `--fp16` | 启用 FP16 半精度（推荐，精度无损 + 速度提升 ~40%） |
| `--int8` | 启用 INT8 量化（需校准数据集） |
| `--skipInference` | 只构建引擎，跳过推理测试 |
| `--builderOptimizationLevel=3` | 更快构建（降低调优等级） |
| `--verbose` | 显示详细调优日志（调试用） |

## 踩坑记录

1. **TensorRT DLL 路径**：需添加 `bin` 目录（非 `lib`）到 PATH，因为 `nvinfer_10.dll` 等动态库在 `bin` 下。
2. **ONNX opset 版本**：opset=20 可能不兼容 TensorRT 10.16.1，推荐使用 opset=17。
3. **首次构建耗时**：首次在 GPU 上构建引擎时，TensorRT 会逐层自动调优算子（autotuning），整个过程可能耗时 5-15 分钟，后续重建可利用缓存加速。
4. **多 trtexec 进程冲突**：如果有多个 trtexec 同时运行，会争抢 GPU 并导致构建卡住。
