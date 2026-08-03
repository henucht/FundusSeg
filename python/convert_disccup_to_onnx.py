#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将预训练的视盘/视杯分割模型转为 ONNX（供 infer.py 的 run_disccup_real 使用）。

推荐目标模型：pamixsun/segformer_for_optic_disc_cup_segmentation (Apache-2.0)
  - 3 类输出：背景(0) / 视盘(1) / 视杯(2)
  - 输入约定与 infer.py 一致：
      RGB [1,3,H,W] float32，ImageNet 归一化 ((R/255-mean)/std)
  - 输出：[1,3,H,W] logits（取 argmax 得标签图）

用法（需网络可访问 HuggingFace，在有 GPU/CPU 的机器上运行）：
  python convert_disccup_to_onnx.py --output weights/disc_cup.onnx
  python convert_disccup_to_onnx.py --output weights/disc_cup.onnx --size 384

依赖：pip install transformers timm torch onnx
"""

import argparse
import os
import sys

import numpy as np
import torch

HF_REPO = "pamixsun/segformer_for_optic_disc_cup_segmentation"
DEFAULT_SIZE = 512


def convert_segformer(output_path, size=DEFAULT_SIZE):
    """从 HuggingFace 拉取 SegFormer 视盘/视杯模型并导出为 ONNX。"""
    from transformers import SegformerForSemanticSegmentation

    print(f"Loading {HF_REPO} ...")
    model = SegformerForSemanticSegmentation.from_pretrained(HF_REPO)
    model.eval()

    # 构造符合 infer.py 预处理约定的输入张量
    #   infer.py 中: rgb_float /255 → (mean=[0.485,0.456,0.406])/std=[0.229,0.224,0.225]
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    dummy = torch.randn(1, 3, size, size)
    dummy_normed = (dummy - mean) / std

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    dynamic_axes = {
        "input":  {0: "batch", 2: "height", 3: "width"},
        "output": {0: "batch", 2: "height", 3: "width"},
    }

    print(f"导出 ONNX → {output_path} (参考尺寸={size}×{size})...")
    torch.onnx.export(
        model,
        dummy_normed,
        output_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
        opset_version=14,
        do_constant_folding=True,
    )

    # 校验
    import onnx
    m = onnx.load(output_path)
    onnx.checker.check_model(m)

    mb = os.path.getsize(output_path) / 1e6
    print(f"\n✅ 导出成功: {output_path} ({mb:.1f} MB)")
    print("ONNX 约定:")
    print("  输入:  [N, 3, H, W]  float32  (RGB, ImageNet 归一化)")
    print("  输出:  [N, 3, H, W]  float32  (logits; argmax → 0=背景 / 1=视盘 / 2=视杯)")
    print("\n使用方式: 将此文件复制到 python/weights/disc_cup.onnx")
    print("       然后 python infer.py --task disc --input <图> --output <dir>")
    return True


def main():
    ap = argparse.ArgumentParser(description="视盘/视杯分割模型 → ONNX 转换工具")
    ap.add_argument("--output", default="weights/disc_cup.onnx",
                    help="ONNX 输出路径 (默认 weights/disc_cup.onnx)")
    ap.add_argument("--size", type=int, default=DEFAULT_SIZE,
                    help="导出时的参考输入尺寸 (默认 512)")
    args = ap.parse_args()

    try:
        convert_segformer(args.output, args.size)
    except ImportError as e:
        print(f"[错误] 缺少依赖: {e}\n请运行: pip install transformers timm torch onnx",
              file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"[错误] 转换失败: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
