import sys
print("=== ONNX Runtime 推理演示 ===", flush=True)

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics.utils import ASSETS
import os

# 1. 加载 ONNX 模型
onnx_path = "yolov8n.onnx"
session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
print(f"ONNX 模型加载成功: {onnx_path}", flush=True)

# 2. 读取测试图片（使用 ultralytics 自带的）
img_path = os.path.join(ASSETS, 'bus.jpg')
if not os.path.exists(img_path):
    # 如果没有，用一张纯色图替代
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    img[:] = (128, 128, 128)
    print("使用空白测试图片", flush=True)
else:
    img = cv2.imread(img_path)
    print(f"测试图片: {img_path}, 尺寸: {img.shape}", flush=True)

# 3. 预处理（缩放到 640x640）
img_resized = cv2.resize(img, (640, 640))
img_input = img_resized.transpose(2, 0, 1)  # HWC -> CHW
img_input = np.expand_dims(img_input, axis=0).astype(np.float32) / 255.0  # 归一化

# 4. 推理
input_name = session.get_inputs()[0].name
output = session.run(None, {input_name: img_input})
print(f"推理完成，输出 shape: {output[0].shape}", flush=True)

# 5. 简单后处理（提取检测框数量）
predictions = output[0]  # shape: (1, 84, 8400)
# 转置为 (8400, 84)
predictions = np.transpose(predictions[0])  # (8400, 84)
# 前4列是 bbox, 第5列是 objectness, 后面80列是类别分数
bboxes = predictions[:, :4]
scores = predictions[:, 4:].max(axis=1)
# 筛选置信度 > 0.5 的结果
confident = scores > 0.5
num_detections = confident.sum()
print(f"检测到 {num_detections} 个目标 (置信度 > 0.5)", flush=True)
if num_detections > 0:
    top_classes = np.argmax(predictions[:, 4:], axis=1)[confident][:5]
    top_scores = scores[confident][:5]
    for i, (cls, s) in enumerate(zip(top_classes, top_scores)):
        print(f"  目标{i+1}: 类别{cls}, 置信度{s:.3f}", flush=True)

print("\n=== ONNX 推理成功 ===", flush=True)
