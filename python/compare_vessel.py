#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
血管分割结果对拍工具（C# 原生 ONNX vs Python 后端 ONNX）。

用法:
  # 1) 用现有 Python 后端产出参考掩膜（可选，若已有可跳过）
  python infer.py --input <img> --output _previews/cmp_ref --task vessel

  # 2) 用编译后的 C# 原生服务产出待比对掩膜，放到另一个目录（结构同上）
  #    （C# 端输出同样为 <outDir>/<imgName>/mask_vessel.png）

  # 3) 对拍两个目录
  python compare_vessel.py --ref-dir _previews/cmp_ref --pred-dir _previews/cmp_csharp \
        [--report _previews/vessel_compare_report.md]

掩膜约定:
  - 文件名固定为 mask_vessel.png
  - 位于 <outDir>/<imgName>/mask_vessel.png  （与 infer.py / OnnxVesselSegService 输出一致）
匹配规则: 以「包含 mask_vessel.png 的父目录名」作为图像 key 配对。
指标:
  - 像素一致率 (agreement)
  - IoU (交并比)
  - Dice
  - 差异像素数
"""
import argparse
import os
import sys
import glob
import numpy as np
from PIL import Image


def collect_masks(root):
    """返回 {img_key: mask_path}"""
    res = {}
    for p in glob.glob(os.path.join(root, "**", "mask_vessel.png"), recursive=True):
        key = os.path.basename(os.path.dirname(os.path.abspath(p)))
        res[key] = p
    return res


def load_bin(path):
    arr = np.array(Image.open(path).convert("L"))
    return (arr > 127).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", required=True, help="参考掩膜目录（如 Python 后端输出）")
    ap.add_argument("--pred-dir", required=True, help="待比对掩膜目录（如 C# 原生服务输出）")
    ap.add_argument("--report", default="", help="可选: 写出 markdown 报告路径")
    args = ap.parse_args()

    ref = collect_masks(args.ref_dir)
    pred = collect_masks(args.pred_dir)
    if not ref or not pred:
        print(f"[错误] 未找到足够掩膜: ref={len(ref)} pred={len(pred)}")
        sys.exit(1)

    common = sorted(set(ref) & set(pred))
    if not common:
        print(f"[错误] 两个目录没有可配对的图像 key。ref keys={list(ref)} pred keys={list(pred)}")
        sys.exit(1)

    rows = []
    agg_i, agg_u, agg_a = 0, 0, 0  # 累加交/并/总数，用于整体指标
    for k in common:
        a = load_bin(ref[k]); b = load_bin(pred[k])
        if a.shape != b.shape:
            print(f"[警告] {k} 尺寸不一致 ref={a.shape} pred={b.shape} -> 跳过")
            continue
        inter = int((a & b).sum())
        union = int((a | b).sum())
        iou = inter / union if union else 1.0
        dice = 2 * inter / (int(a.sum()) + int(b.sum())) if (a.sum() + b.sum()) else 1.0
        agree = float((a == b).mean())
        diff = int((a != b).sum())
        rows.append((k, a.shape[0] * a.shape[1], iou, dice, agree, diff))
        agg_i += inter; agg_u += union; agg_a += (a == b).sum()

    # 整体指标（微平均）
    micro_iou = agg_i / agg_u if agg_u else 1.0
    micro_agree = agg_a / sum(r[1] for r in rows) if rows else 1.0

    print(f"\n{'image':<14}{'pixels':>9}{'IoU':>9}{'Dice':>9}{'agree%':>9}{'diff':>9}")
    print("-" * 60)
    for k, px, iou, dice, agree, diff in rows:
        print(f"{k:<14}{px:>9}{iou:>9.4f}{dice:>9.4f}{agree*100:>8.2f}%{diff:>9}")
    print("-" * 60)
    print(f"{'MICRO-AVG':<14}{sum(r[1] for r in rows):>9}{micro_iou:>9.4f}{'':>9}{micro_agree*100:>8.2f}%")

    if args.report:
        lines = ["# 血管分割对拍报告", "",
                 f"- 参考目录: `{args.ref_dir}`",
                 f"- 比对目录: `{args.pred_dir}`",
                 f"- 配对数: {len(rows)}", "",
                 "| 图像 | 像素数 | IoU | Dice | 一致率 | 差异像素 |",
                 "|------|--------|-----|------|--------|----------|"]
        for k, px, iou, dice, agree, diff in rows:
            lines.append(f"| {k} | {px} | {iou:.4f} | {dice:.4f} | {agree*100:.2f}% | {diff} |")
        lines += ["", f"**微平均 IoU**: {micro_iou:.4f}",
                  f"**微平均一致率**: {micro_agree*100:.2f}%", ""]
        with open(args.report, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"\n报告已写出: {args.report}")


if __name__ == "__main__":
    main()
