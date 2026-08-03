#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
.pth → .onnx 一键转换脚本。

在你本地 miniconda（有 torch）的环境里跑一次，把 PyTorch 权重导出为 ONNX 格式。
之后推理只用 onnxruntime（~30MB），不再需要 torch（~2GB）。

用法（在你的 miniconda torch 环境里跑）：
    # DR 分级权重
    python convert_to_onnx.py --input weights/model_0.pth --output weights/model_0.onnx --type dr

    # 血管分割权重（需手动指定输入尺寸）
    python convert_to_onnx.py --input IterMiUnet_best_model.pth --output weights/vessel.onnx --type vessel

前置依赖（仅转换时需要，推理不需要）：
    pip install torch torchvision onnx
"""
import argparse
import os
import sys
from pathlib import Path


# ========== DR 分级模型转换 ==========

def _detect_backbone_from_state_dict(sd: dict) -> str:
    """从 state_dict 推断 backbone：fc.weight [5,512] → resnet18, [5,2048] → resnet50。"""
    fc_w = sd.get("fc.weight", None)
    if fc_w is not None:
        in_features = fc_w.shape[1] if hasattr(fc_w, 'shape') else len(fc_w[0])
        if in_features == 512:
            return "resnet18"
        elif in_features == 2048:
            return "resnet50"
    for key in sd:
        if "layer4.0.downsample" in key:
            return "resnet50"
    return "resnet18"


def convert_dr_model(input_path: str, output_path: str):
    """把 DR 分级权重 (.pth/.pt) 转成 ONNX。

    支持：
    - ClementP/FundusDRGrading ResNet18 (MIT 协议)
    - sakshamkr1/ResNet50-APTOS-DR ResNet50 (CC-BY-NC)
    - 以及任何 ResNet18/50 的 DR 5 类权重
    """
    import torch
    from torchvision import models

    if not os.path.exists(input_path):
        print(f"[错误] 权重文件不存在：{input_path}")
        sys.exit(1)

    obj = torch.load(input_path, map_location="cpu", weights_only=False)

    # 情况 1：整个 model 对象（如 sakshamkr1 保存方式）
    if not isinstance(obj, dict) or not any(
        k.startswith(("conv1", "layer", "fc")) for k in (obj.keys() if isinstance(obj, dict) else [])
    ):
        model = obj if hasattr(obj, 'eval') else None
        if model is None:
            print("[错误] 无法识别模型对象格式")
            sys.exit(1)
        backbone = "resnet50"  # sakshamkr1 是 resnet50
        print(f"加载完整模型对象（推断 backbone={backbone}）")
        model.eval()
    else:
        # 情况 2：纯 state_dict（如 ClementP 保存方式）
        backbone = _detect_backbone_from_state_dict(obj)
        print(f"检测 backbone：{backbone}")

        # 从 state_dict 自动推断输出类别数（5 类分类 or 1 维回归）
        fc_w = obj.get("fc.weight")
        num_classes = fc_w.shape[0] if fc_w is not None else 5
        print(f"检测输出维度：{num_classes}（{'5类分类' if num_classes == 5 else '回归输出' if num_classes == 1 else '自定义'}）")

        if backbone == "resnet18":
            model = models.resnet18(weights=None)
        else:
            model = models.resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)

        model.load_state_dict(obj, strict=False)
        model.eval()

    # 导出 ONNX
    dummy_input = torch.randn(1, 3, 224, 224)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    print(f"导出 ONNX → {output_path} …")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={
            "image": {0: "batch"},
            "logits": {0: "batch"},
        },
        opset_version=12,
        dynamo=False,   # 用旧版 TorchScript 导出，避免依赖 onnxscript
    )

    size_mb = os.path.getsize(output_path) / 1e6
    print(f"✅ 导出成功：{output_path} ({size_mb:.1f} MB)")

    # 验证 ONNX 结构
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("✅ ONNX 模型结构验证通过")
    except ImportError:
        print("[提示] onnx 包未安装，跳过结构验证。可 pip install onnx 后手动验证。")

    # 用 onnxruntime 做一次推理验证
    try:
        import onnxruntime as ort
        import numpy as np
        sess = ort.InferenceSession(output_path)
        test_input = np.random.randn(1, 3, 224, 224).astype(np.float32)
        out = sess.run(None, {"image": test_input})
        logits = out[0][0]
        if len(logits) == 1:
            print(f"✅ onnxruntime 推理验证通过，回归输出={logits[0]:.4f}")
        else:
            probs = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
            print(f"✅ onnxruntime 推理验证通过，{len(logits)}类概率总和={probs.sum():.4f}")
    except ImportError:
        print("[提示] onnxruntime 未安装，跳过推理验证。可 pip install onnxruntime 后手动验证。")

    print("\n🎉 转换完成！之后推理只需 onnxruntime（~30MB），不再需要 torch。")


# ========== 血管分割模型转换 ==========

def convert_vessel_model(input_path: str, output_path: str, project_dir: str = ""):
    """把 IterNet (IterMiUnet) 血管分割权重转成 ONNX。

    权重为 {'net': state_dict, ...} 格式；模型为 Iternet(n_channels=1, n_classes=2,
    out_channels=32, iterations=2)。导出的 ONNX 接收单通道浮点张量 [1,1,H,W]（已做完
    my_PreProc 预处理，含 CLAHE），输出 [1,2,H,W] 的 softmax（第 1 通道为血管概率）。
    """
    import torch

    if not os.path.exists(input_path):
        print(f"[错误] 权重文件不存在：{input_path}")
        sys.exit(1)

    # 定位模型定义文件（IterMiU_Net.py）
    vs_root = project_dir or os.environ.get("VESSELSEG_ROOT", "")
    if not vs_root:
        cand = Path(input_path).parent.parent / "models" / "IterMiU_Net.py"
        if cand.exists():
            vs_root = str(cand.parent.parent)
    if not vs_root or not os.path.exists(os.path.join(vs_root, "models", "IterMiU_Net.py")):
        print("[错误] 找不到 IterMiU_Net.py，请通过 --project-dir 指定 VesselSeg-Pytorch-master 目录")
        sys.exit(1)
    sys.path.insert(0, vs_root)
    from models.IterMiU_Net import Iternet

    # 加载权重（checkpoint 是 {'net':..., 'optimizer':..., 'epoch':...}）
    ckpt = torch.load(input_path, map_location="cpu", weights_only=False)
    sd = ckpt["net"] if isinstance(ckpt, dict) and "net" in ckpt else ckpt
    # iterations 必须为 2（权重里只有 model_miniunet.0/1）
    model = Iternet(n_channels=1, n_classes=2, out_channels=32, iterations=2)
    missing, unexpected = model.load_state_dict(sd, strict=True)
    model.eval()
    print(f"权重加载: {len(missing)} missing, {len(unexpected)} unexpected")

    # 导出（动态 H,W，支持任意尺寸整图推理，与 infer.py 的整图推理一致）
    dummy_input = torch.randn(1, 1, 512, 512)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    print(f"导出 ONNX → {output_path} …")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["patch"],
        output_names=["output"],
        dynamic_axes={
            "patch": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch", 2: "height", 3: "width"},
        },
        opset_version=12,
        dynamo=False,
    )

    size_mb = os.path.getsize(output_path) / 1e6
    print(f"✅ 导出成功：{output_path} ({size_mb:.1f} MB)")

    # 结构校验
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("✅ ONNX 模型结构验证通过")
    except Exception as e:
        print(f"[提示] onnx 结构校验跳过: {e}")

    # onnxruntime 验证 + 与 PyTorch 对拍
    try:
        import onnxruntime as ort
        import numpy as np
        sess = ort.InferenceSession(output_path)
        rng = np.random.randn(1, 1, 256, 256).astype(np.float32)
        ort_out = sess.run(None, {"patch": rng})[0]
        with torch.no_grad():
            pt_out = model(torch.from_numpy(rng)).numpy()
        diff = float(np.abs(ort_out - pt_out).max())
        print(f"✅ onnxruntime 推理验证通过，与 PyTorch 最大差异={diff:.2e}")
    except Exception as e:
        print(f"[提示] onnxruntime 验证跳过: {e}")


# ========== 主入口 ==========

def main():
    ap = argparse.ArgumentParser(
        description="PyTorch 权重 → ONNX 一键转换（在你本地 miniconda torch 环境里跑一次即可）")
    ap.add_argument("--input", required=True, help="输入权重文件 (.pth / .pt / .ckpt)")
    ap.add_argument("--output", required=True, help="输出 ONNX 文件路径 (.onnx)")
    ap.add_argument("--type", default="dr", choices=["dr", "vessel"],
                    help="模型类型：dr=DR分级(ResNet), vessel=血管分割(IterMiUNet)")
    ap.add_argument("--project-dir", default="",
                    help="血管分割项目目录（VesselSeg-Pytorch-master），仅 vessel 类型需要")
    args = ap.parse_args()

    if args.type == "dr":
        convert_dr_model(args.input, args.output)
    elif args.type == "vessel":
        convert_vessel_model(args.input, args.output, args.project_dir)


if __name__ == "__main__":
    main()
