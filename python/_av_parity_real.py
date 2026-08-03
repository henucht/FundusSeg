"""
_av_parity_real.py — 用真实 RITE 眼底图对拍 PyTorch(RRWNetExport) 与 av.onnx。
同时存一张 A/V 叠加图到 _previews/ 供肉眼检查。
"""
import sys, os
import numpy as np
from PIL import Image
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "_rrwnet_src"))
from convert_av_to_onnx import build_model, RRWNetExport
from model import RRWNet  # noqa: F401 (architecture sanity)

WEIGHTS = os.path.join(HERE, "weights", "rrwnet_RITE_1.pth")
ONNX = os.path.join(HERE, "weights", "av.onnx")
IMG = os.path.join(HERE, "..", "dataset", "OpenDataLab___RITE",
                  "sample", "image", "sample_0.png")
OUT = os.path.join(HERE, "..", "_previews", "av_parity_sample0.png")


def pad32(a):
    H, W = a.shape[:2]
    Hp, Wp = ((H + 31) // 32) * 32, ((W + 31) // 32) * 32
    return np.pad(a, ((0, Hp - H), (0, Wp - W), (0, 0)), mode="constant"), (H, W)


def main():
    img = Image.open(IMG).convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0          # [H,W,3]
    arr_p, (H, W) = pad32(arr)
    x = arr_p.transpose(2, 0, 1)[None].astype(np.float32)     # [1,3,Hp,Wp]

    # PyTorch（复用 convert 的构造逻辑）
    from convert_av_to_onnx import build_model
    import torch as _torch
    model = build_model(WEIGHTS, 5)
    with _torch.no_grad():
        pt = model(_torch.from_numpy(x)).numpy()[0]           # [3,Hp,Wp]

    # ONNX
    sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
    onx = sess.run(["output"], {"input": x})[0][0]            # [3,Hp,Wp]

    diff = float(np.abs(pt - onx).max())
    print(f"[parity] real-image max abs diff = {diff:.3e}")

    # crop 回原图
    pt = pt[:, :H, :W]; onx = onx[:, :H, :W]
    bv = pt[2] > 0.5
    av_pt = (pt[0] > pt[1]).astype(np.uint8)
    av_onx = (onx[0] > onx[1]).astype(np.uint8)
    agree = float((av_pt == av_onx)[bv].mean()) if bv.sum() else 1.0
    print(f"[parity] vessel px = {int(bv.sum())}, "
          f"A/V argmax agreement within vessel = {agree*100:.3f}%")

    # 叠加图：原图 + 红=动脉 / 绿=静脉
    rgb = (arr * 255).astype(np.uint8).copy()
    artery = (pt[0] > pt[1]) & bv
    vein = (~artery) & bv
    rgb[artery] = [230, 40, 40]
    rgb[vein] = [40, 200, 60]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    Image.fromarray(rgb).save(OUT)
    print(f"[parity] saved overlay -> {OUT}")


if __name__ == "__main__":
    import torch  # noqa
    main()
