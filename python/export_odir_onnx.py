"""
ODIR-5K 多疾病分类 ONNX 导出（从 HuggingFace 直接下载权重）
基于 Isaskar/dinov2-base-ODIR-5K（DINOv2 fine-tuned on ODIR-5K）
性能: Accuracy 71.9%, F1 63.3%（8 类）

用法：python export_odir_onnx.py
生成 odir_ensemble.onnx 后复制到 E:\FundusSeg\python\weights\
"""
import torch
import numpy as np
from transformers import AutoImageProcessor, AutoModelForImageClassification
import onnx
import onnxruntime as ort

MODEL_ID = "Isaskar/dinov2-base-ODIR-5K"
OUTPUT_ONNX = "odir_ensemble.onnx"

# 8 类标签（DINOv2-ODIR-5K 的分类）
LABELS_EN = ["Normal", "Diabetes", "Glaucoma", "Cataract", "AMD", "Myopia", "Hypertension", "Other"]
LABELS_ZH = ["正常", "糖尿病", "青光眼", "白内障", "黄斑变性", "近视", "高血压", "其他病变"]

print(f"Downloading {MODEL_ID} from HuggingFace...")

# 如果国内网络慢，设置镜像
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model.eval()

print(f"Model loaded. Architecture: {model.config.model_type}")
print(f"Number of classes: {model.config.num_labels}")

# 导出 ONNX
dummy_input = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model, dummy_input, OUTPUT_ONNX,
    input_names=["pixel_values"],
    output_names=["logits"],
    opset_version=12,
    dynamic_axes={"pixel_values": {0: "batch_size"}, "logits": {0: "batch_size"}},
)
print(f"Exported ONNX: {OUTPUT_ONNX}")

# 验证 ONNX
print("\nVerifying ONNX...")
sess = ort.InferenceSession(OUTPUT_ONNX, providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name
out_name = sess.get_outputs()[0].name
print(f"  Input: {inp_name}, shape={sess.get_inputs()[0].shape}")
print(f"  Output: {out_name}, shape={sess.get_outputs()[0].shape}")

# 测试随机输入
dummy_np = np.random.randn(1, 3, 224, 224).astype(np.float32)
out = sess.run([out_name], {inp_name: dummy_np})[0][0]
probs = 1 / (1 + np.exp(-out))
print("\n  Random input test:")
for i, (en, zh) in enumerate(zip(LABELS_EN, LABELS_ZH)):
    print(f"    {en:15s} {zh:6s}: {probs[i]*100:5.2f}%")

print(f"\nDone! Copy {OUTPUT_ONNX} to E:\\FundusSeg\\python\\weights\\")
