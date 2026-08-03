"""
convert_av_to_onnx.py
======================
把 RRWNet (j-morano/rrwnet) 的动静脉(A/V)分割权重导出为 ONNX。

关键设计
--------
* RRWNet.forward 返回 predictions 列表，最终使用的是 predictions[-1]，
  其通道顺序为 [artery_logit, vein_logit, bv_logit]（bv 来自 first_u 原始 logit）。
* 推理脚本 get_predictions.py 在最后对 predictions[-1] 做 sigmoid，
  得到 3 通道 0~1 概率：[artery, vein, blood_vessel]。
* first_u: UNet(3 -> 3)；second_u: UNet(3 -> 2)；递归精修 iterations=5，
  second_u 的输入是上一轮 (artery, vein, bv) 三通道。
* 递归是 Python for 循环 + 固定迭代次数，导出 ONNX 时会自然展开成静态图。

导出约定（与本项目其它 ONNX 一致）
----------------------------------
* 输入: float32 [1, 3, H, W]，取值范围 0~1（即 img/255 或 enhance_image 之后的结果）。
* 输出: float32 [1, 3, H, W]，sigmoid 之后的概率，通道顺序 [artery, vein, blood_vessel]。
* H/W 动态轴，但必须是 32 的倍数（UNet 5 次下采样的对称性要求）。
  参考代码 get_predictions.py 也是先用 pad_images_unet 零填充到 32 倍数再推理、
  最后裁剪回原尺寸。因此：C# 端负责把图像零填充到 32 倍数，调用 ONNX，再裁剪回原图尺寸。

用法
----
  # 导出真实权重
  python convert_av_to_onnx.py --weights ../weights/rrwnet_RITE_1.pth --out ../weights/av.onnx

  # 随机权重自检（无需 248MB 权重，验证导出图与 PyTorch 一致性，输入均为 32 倍数）
  python convert_av_to_onnx.py --selftest
"""
import sys
import os

# 让本脚本能 import 仓库里的 model.py
_HERE = os.path.dirname(os.path.abspath(__file__))
_RRWNET_SRC = os.path.join(os.path.dirname(_HERE), "_rrwnet_src")
if _RRWNET_SRC not in sys.path:
    sys.path.insert(0, _RRWNET_SRC)

import torch
import torch.nn as nn


class RRWNetExport(nn.Module):
    """把 RRWNet 的递归精修展开成单次 forward，输出最终 3 通道 sigmoid。"""
    def __init__(self, base: nn.Module):
        super().__init__()
        self.first_u = base.first_u
        self.second_u = base.second_u
        self.iterations = base.iterations

    def forward(self, x):
        # 第一级：3 通道 (artery, vein, bv)
        pred_1 = self.first_u(x)                 # [B,3,H,W] raw logits
        bv_logits = pred_1[:, 2:3, :, :]         # 血管原始 logit（贯穿全程，不 sigmoid）
        pred_1 = torch.sigmoid(pred_1)
        bv = pred_1[:, 2:3, :, :]                # 血管概率（作为 second_u 的第三通道）

        # 第二级：2 通道 (artery, vein)
        pred_2 = self.second_u(pred_1)           # [B,2,H,W] raw logits

        # 递归精修 iterations 次
        for _ in range(self.iterations):
            pred_2 = torch.sigmoid(pred_2)
            pred_2 = torch.cat((pred_2, bv), dim=1)   # [B,3,H,W] (artery, vein, bv)
            pred_2 = self.second_u(pred_2)            # [B,2,H,W] raw logits

        last = torch.cat((pred_2, bv_logits), dim=1)  # [B,3,H,W]
        return torch.sigmoid(last)                    # [B,3,H,W] 概率


def build_model(weights_path=None, iterations=5):
    from model import RRWNet
    model = RRWNet(iterations=iterations)
    if weights_path is not None:
        sd = torch.load(weights_path, map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        model.load_state_dict(sd, strict=True)
    model.eval()
    return RRWNetExport(model)


def export_onnx(weights_path, out_path, iterations=5, opset=17):
    torch_model = build_model(weights_path, iterations)
    dummy = torch.rand(1, 3, 608, 576)  # RITE 584x565 零填充到 32 倍数后的尺寸
    torch_model(dummy)  # 触发形状推断

    dynamic_axes = {
        "input": {2: "height", 3: "width"},
        "output": {2: "height", 3: "width"},
    }
    with torch.no_grad():
        torch.onnx.export(
            torch_model,
            dummy,
            out_path,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
        )
    print(f"[export] wrote {out_path}")

    # 校验 ONNX 合法 + 形状
    import onnxruntime as ort
    import numpy as np
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    test = np.random.rand(1, 3, 576, 544).astype("float32")
    o = sess.run([out_name], {in_name: test})[0]
    print(f"[export] onnx output shape {o.shape}, range [{o.min():.4f}, {o.max():.4f}]")

    # PyTorch vs ONNX 一致性（动态尺寸）
    h, w = 320, 352
    x = torch.rand(1, 3, h, w)
    with torch.no_grad():
        pt = torch_model(x).numpy()
    o2 = sess.run([out_name], {in_name: x.numpy()})[0]
    diff = np.abs(pt - o2).max()
    print(f"[export] parity (random, {h}x{w}): max diff = {diff:.3e}")
    assert diff < 1e-4, "parity too large!"
    print("[export] OK")


def selftest(iterations=5):
    """用随机权重的 RRWNet 验证导出图与 PyTorch 一致（无需真实权重）。"""
    import numpy as np
    import onnxruntime as ort

    torch_model = build_model(weights_path=None, iterations=iterations)
    dummy = torch.rand(1, 3, 576, 544)
    tmp = os.path.join(_HERE, "_av_selftest.onnx")
    dynamic_axes = {
        "input": {2: "height", 3: "width"},
        "output": {2: "height", 3: "width"},
    }
    with torch.no_grad():
        torch.onnx.export(
            torch_model, dummy, tmp,
            input_names=["input"], output_names=["output"],
            dynamic_axes=dynamic_axes, opset_version=17,
            do_constant_folding=True,
        )

    sess = ort.InferenceSession(tmp, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    for (h, w) in [(608, 576), (320, 352), (640, 640)]:
        x = torch.rand(1, 3, h, w)
        with torch.no_grad():
            pt = torch_model(x).numpy()
        o = sess.run([out_name], {in_name: x.numpy()})[0]
        diff = np.abs(pt - o).max()
        print(f"[selftest] {h}x{w}: max diff = {diff:.3e}")
        assert diff < 1e-4, f"parity failed at {h}x{w}"
    print("[selftest] ALL PASS")
    os.remove(tmp)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest(args.iterations)
    else:
        assert args.weights and args.out, "need --weights and --out"
        export_onnx(args.weights, args.out, args.iterations)
