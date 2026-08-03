#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
眼底病变「DR 5 级分级」分析后端。

支持两种开源权重（自动从 state_dict 推断 backbone）：
    - ClementP/FundusDRGrading 系列  ResNet18  MIT 协议（默认优先）
    - sakshamkr1/ResNet50-APTOS-DR     ResNet50  CC-BY-NC

输出 5 类：0 无 DR / 1 轻度 / 2 中度 / 3 重度 / 4 增殖期

桥接协议（逐行 JSON 到 stdout）：
    {"progress": int(0-100), "message": str}   进度
    {"done": true, "classes": [p0..p4], "predicted": int,
     "label": str, "label_zh": str, "confidence": float, "mode": "real|placeholder"}
    {"error": str}

未提供权重文件时自动回退到「占位模式」，用确定性启发式给出可复现的 5 类概率，
保证不接模型也能端到端跑通演示（无临床意义，仅用于验证界面与流程）。
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

DR_CLASSES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
DR_CLASSES_ZH = ["无 DR", "轻度", "中度", "重度", "增殖期"]


def emit(msg: str, progress: int):
    print(json.dumps({"progress": progress, "message": msg}), flush=True)


def _find_default_weights(script_dir: str) -> str:
    """--weights 为空时，在 weights/ 目录里找第一个 .pt/.pth。"""
    cand = Path(script_dir) / "weights"
    if cand.is_dir():
        for ext in ("*.pt", "*.pth", "*.ckpt"):
            hits = sorted(cand.glob(ext))
            if hits:
                return str(hits[0])
    return ""


def _detect_backbone_from_state_dict(sd: dict) -> str:
    """从 state_dict 的 fc 权重维度推断 backbone：
    fc.weight shape [5, 512]  → ResNet18
    fc.weight shape [5, 2048] → ResNet50
    """
    fc_w = sd.get("fc.weight", None)
    if fc_w is not None:
        in_features = fc_w.shape[1] if hasattr(fc_w, 'shape') else len(fc_w[0])
        if in_features == 512:
            return "resnet18"
        elif in_features == 2048:
            return "resnet50"
    # fallback: 检查 layer4 结构（ResNet50 有 bottleneck，ResNet18 有 basicblock）
    for key in sd:
        if "layer4.0.downsample" in key:
            return "resnet50"
    return "resnet18"  # 默认猜 18


def load_real_model(weights_path: str, device: str):
    """加载开源权重；根据 state_dict 自动选择 ResNet18 或 ResNet50。
    失败（缺 torch / 权重不存在）返回 None。"""
    try:
        import torch
        from torchvision import models
    except Exception as e:
        print(f"[warn] torch/torchvision 不可用，回退占位模式：{e}", file=sys.stderr)
        return None
    if not weights_path or not os.path.exists(weights_path):
        print(f"[warn] 未找到权重文件 {weights_path!r}，回退占位模式", file=sys.stderr)
        return None
    try:
        sd = torch.load(weights_path, map_location=device, weights_only=False)

        # 情况 1：整个 model 对象
        if not isinstance(sd, dict) or not any(k.startswith(("conv1", "layer", "fc")) for k in sd):
            model = sd
            if hasattr(model, 'eval'):
                model = model.to(device)
                model.eval()
            return model

        # 情况 2：state_dict → 需要构造对应 backbone
        backbone = _detect_backbone_from_state_dict(sd)
        emit(f"检测 backbone：{backbone}", 42)

        if backbone == "resnet18":
            model = models.resnet18(weights=None)
            model.fc = torch.nn.Linear(model.fc.in_features, 5)  # 512 → 5
        else:
            model = models.resnet50(weights=None)
            model.fc = torch.nn.Linear(model.fc.in_features, 5)  # 2048 → 5

        model.load_state_dict(sd, strict=False)
        model = model.to(device)
        model.eval()
        return model
    except Exception as e:
        print(f"[warn] 权重加载失败，回退占位模式：{e}", file=sys.stderr)
        return None


def predict_real(model, image: Image.Image, device: str):
    import torch
    from torchvision import transforms

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    t = tf(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(t)
        probs = torch.softmax(out, dim=1)[0].cpu().numpy()
    return probs


def predict_placeholder(image: Image.Image):
    """无权重时的确定性回退：用图像统计映射为 5 类概率（仅演示，无临床意义）。"""
    arr = np.asarray(image.convert("L"), dtype=np.float32)
    mean = float(arr.mean())
    std = float(arr.std())
    score = (255.0 - mean) / 255.0 * 0.6 + (std / 128.0) * 0.4
    score = max(0.0, min(1.0, score))
    idx = int(round(score * 4))
    logits = [0.0, 0.0, 0.0, 0.0, 0.0]
    logits[idx] = 2.0
    if idx > 0:
        logits[idx - 1] = 0.6
    if idx < 4:
        logits[idx + 1] = 0.6
    e = np.exp(np.array(logits) - max(logits))
    return (e / e.sum()).tolist()


def run(input_path: str, weights: str, device: str):
    emit("读取眼底图…", 10)
    image = Image.open(input_path).convert("RGB")

    emit("加载模型…", 40)
    script_dir = str(Path(__file__).resolve().parent)
    if not weights:
        weights = _find_default_weights(script_dir)
    model = load_real_model(weights, device)
    mode = "real" if model is not None else "placeholder"

    emit("推理中…", 70)
    if model is not None:
        probs = predict_real(model, image, device)
    else:
        probs = predict_placeholder(image)

    emit("完成", 100)
    predicted = int(np.argmax(probs))
    result = {
        "done": True,
        "classes": [round(float(p), 4) for p in probs],
        "predicted": predicted,
        "label": DR_CLASSES[predicted],
        "label_zh": DR_CLASSES_ZH[predicted],
        "confidence": round(float(probs[predicted]), 4),
        "mode": mode,
    }
    print(json.dumps(result), flush=True)


def main():
    ap = argparse.ArgumentParser(description="DR 5级分级分析")
    ap.add_argument("--input", required=True, help="眼底彩图路径")
    ap.add_argument("--weights", default="", help="模型权重(.pt/.pth)，空则自动查找 weights/ 或回退占位")
    ap.add_argument("--device", default="cpu", help="cuda / cpu")
    args = ap.parse_args()
    try:
        run(args.input, args.weights, args.device)
    except Exception as e:
        print(json.dumps({"error": str(e)}), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
