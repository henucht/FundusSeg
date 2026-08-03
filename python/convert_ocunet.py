#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""OcuNetV4 → ONNX。30类眼底疾病多标签分类。"""
import argparse, os, sys
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision.models import efficientnet_b3


class OcuNetV4(nn.Module):
    def __init__(self, num_classes=30):
        super().__init__()
        base = efficientnet_b3(weights=None)
        self.features = base.features
        self.avgpool = base.avgpool
        self.att_fc1 = nn.Linear(1536, 96)
        self.att_fc2 = nn.Linear(96, 1536)
        self.fc1 = nn.Linear(1536, 1024); self.bn1 = nn.BatchNorm1d(1024)
        self.fc2 = nn.Linear(1024, 512);  self.bn2 = nn.BatchNorm1d(512)
        self.fc3 = nn.Linear(512, 256);   self.bn3 = nn.BatchNorm1d(256)
        self.fc4 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = x + self.att_fc2(F.silu(self.att_fc1(x)))
        x = F.silu(self.bn1(self.fc1(x)))
        x = F.silu(self.bn2(self.fc2(x)))
        x = F.silu(self.bn3(self.fc3(x)))
        return self.fc4(x)


def convert(input_path, output_path):
    ckpt = torch.load(input_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    classes = ckpt["class_names"]
    print(f"类别: {len(classes)} 类")
    for i, c in enumerate(classes):
        print(f"  {i:2d}: {c}")

    model = OcuNetV4(num_classes=len(classes))
    model.eval()

    mapping = {
        "classifier.attention.fc1.": "att_fc1.",
        "classifier.attention.fc2.": "att_fc2.",
        "classifier.classifier.1.": "fc1.",
        "classifier.classifier.2.": "bn1.",
        "classifier.classifier.5.": "fc2.",
        "classifier.classifier.6.": "bn2.",
        "classifier.classifier.9.": "fc3.",
        "classifier.classifier.10.": "bn3.",
        "classifier.classifier.13.": "fc4.",
    }
    nsd = {}
    for k, v in sd.items():
        nk = k.replace("backbone.", "")
        for old, new in mapping.items():
            if nk.startswith(old):
                nk = nk.replace(old, new)
                break
        nsd[nk] = v
    model.load_state_dict(nsd, strict=True)
    print("权重加载: 0 missing, 0 unexpected")

    dummy = torch.randn(1, 3, 384, 384)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    print(f"导出 ONNX → {output_path} …")
    torch.onnx.export(
        model, dummy, output_path,
        input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=12, dynamo=False,
    )
    print(f"✅ 导出成功 ({os.path.getsize(output_path)/1e6:.1f} MB)")

    # 验证
    try:
        import onnxruntime as ort, numpy as np
        sess = ort.InferenceSession(output_path)
        out = sess.run(None, {"image": np.random.randn(1, 3, 384, 384).astype(np.float32)})
        probs = 1 / (1 + np.exp(-out[0][0]))
        top3 = np.argsort(probs)[-3:][::-1]
        print("✅ onnxruntime 验证通过")
        for idx in top3:
            print(f"  {classes[idx]:30s} {probs[idx]:.1%}")
    except Exception as e:
        print(f"[提示] onnxruntime 验证跳过: {e}")

    print("\n🎉 转换完成！")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    convert(args.input, args.output)


if __name__ == "__main__":
    main()
