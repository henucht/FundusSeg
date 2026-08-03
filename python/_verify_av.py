"""
_verify_av.py — 逐行复刻 MyApp/Services/OnnxAVSegService.cs 的完整功能管线，
用真实 RITE 眼底图验证 AV 分割功能是否正常（并产出与 C# 服务相同格式的输出）。

管线：读图(BGR) → maskless 高通增强 → 零填充32倍数 → NCHW → av.onnx → 裁剪 →
      血管区内 A/V argmax → 出 mask_av(红动脉/绿静脉)/mask_vessel/overlay。
"""
import os, glob
import numpy as np
import cv2
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
ONNX = os.path.join(HERE, "weights", "av.onnx")
RITE_DIR = os.path.join(HERE, "..", "dataset", "OpenDataLab___RITE",
                        "sample", "image")
OUT_ROOT = os.path.join(HERE, "..", "_previews", "verify_av")
DIV = 32
ArteryRgb = np.array([220, 40, 40], dtype=np.float64)   # RGB
VeinRgb = np.array([40, 200, 80], dtype=np.float64)     # RGB
BaseWeight = 0.5


def list_images(d):
    return sorted(glob.glob(os.path.join(d, "*.png")))[:3]


# ---- 复刻 C# Enhance（maskless 高通增强）----
def enhance(src_bgr):
    h, w = src_bgr.shape[:2]
    rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0  # HWC [0,1]
    sigma = 10.0 * (h / 565.0)
    if sigma < 1.0:
        sigma = 1.0
    blur = cv2.GaussianBlur(rgb, (0, 0), sigma, sigma)
    high = rgb - blur  # 可能负值
    n3 = high.size
    mean = high.mean()
    std = high.std() + 1e-6
    high = (high - mean) / std
    mn, mx = high.min(), high.max()
    if mx > mn:
        high = (high - mn) / (mx - mn + 1e-6)
    else:
        high = np.zeros_like(high)
    return np.clip(high, 0, 1).astype(np.float32), h, w


# ---- 复刻 C# PadTo32 + NCHW ----
def pad_to_32(enh):
    h, w = enh.shape[:2]
    padH = (DIV - (h % DIV)) % DIV
    padW = (DIV - (w % DIV)) % DIV
    padTop = padH // 2
    padBottom = padH - padTop
    padLeft = padW // 2
    padRight = padW - padLeft
    padded = cv2.copyMakeBorder(enh, padTop, padBottom, padLeft, padRight,
                                cv2.BORDER_CONSTANT, 0.0)
    Hp, Wp = padded.shape[:2]
    # HWC -> NCHW
    nchw = padded.transpose(2, 0, 1).astype(np.float32)[None]  # [1,3,Hp,Wp]
    return nchw, padTop, padLeft, Hp, Wp


def infer(sess, nchw, Hp, Wp, padTop, padLeft, H0, W0):
    out = sess.run(["output"], {"input": nchw})[0][0]  # [3,Hp,Wp]
    prob = np.zeros((H0, W0, 3), dtype=np.float32)
    prob[:, :, 0] = out[0, padTop:padTop + H0, padLeft:padLeft + W0]   # artery
    prob[:, :, 1] = out[1, padTop:padTop + H0, padLeft:padLeft + W0]   # vein
    prob[:, :, 2] = out[2, padTop:padTop + H0, padLeft:padLeft + W0]   # vessel
    return prob


def save_outputs(src_bgr, prob, name, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    h, w = prob.shape[:2]
    a = prob[:, :, 0]; v = prob[:, :, 1]; bv = prob[:, :, 2]
    vessel_bin = (bv > 0.5).astype(np.uint8) * 255
    av_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    av_label = np.zeros((h, w), dtype=np.uint8)
    artery = (bv > 0.5) & (a >= v)
    vein = (bv > 0.5) & (a < v)
    av_label[artery] = 1
    av_label[vein] = 2
    av_rgb[artery] = [255, 0, 0]
    av_rgb[vein] = [0, 255, 0]

    cv2.imwrite(os.path.join(out_dir, "mask_av.png"), av_rgb)
    cv2.imwrite(os.path.join(out_dir, "mask_vessel.png"), vessel_bin)
    cv2.imwrite(os.path.join(out_dir, "preview_orig.png"), src_bgr)

    # 叠加：BGR，0.5 混合（复刻 C# overlay 公式）
    overlay = src_bgr.astype(np.float64).copy()
    for mask, rgb in ((artery, ArteryRgb), (vein, VeinRgb)):
        ys, xs = np.where(mask)
        # RGB -> BGR 分量
        b, g, r = rgb[2], rgb[1], rgb[0]
        overlay[ys, xs, 0] = BaseWeight * overlay[ys, xs, 0] + BaseWeight * b
        overlay[ys, xs, 1] = BaseWeight * overlay[ys, xs, 1] + BaseWeight * g
        overlay[ys, xs, 2] = BaseWeight * overlay[ys, xs, 2] + BaseWeight * r
    cv2.imwrite(os.path.join(out_dir, "preview_overlay_av.png"),
                overlay.astype(np.uint8))

    nArtery = int(artery.sum())
    nVein = int(vein.sum())
    nVessel = int((bv > 0.5).sum())
    return nArtery, nVein, nVessel


def main():
    imgs = list_images(RITE_DIR)
    print(f"found {len(imgs)} test images")
    sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
    print(f"ONNX loaded: {ONNX}\n")
    print(f"{'image':16} {'size':10} {'vessel':>8} {'artery':>8} {'vein':>8} {'A/V':>6} {'v%img':>7}")
    print("-" * 70)
    for p in imgs:
        name = os.path.splitext(os.path.basename(p))[0]
        src = cv2.imread(p, cv2.IMREAD_COLOR)
        if src is None:
            print(f"{name}: FAILED to read"); continue
        H0, W0 = src.shape[:2]
        enh, h, w = enhance(src)
        nchw, padTop, padLeft, Hp, Wp = pad_to_32(enh)
        prob = infer(sess, nchw, Hp, Wp, padTop, padLeft, H0, W0)
        na, nv, nvsl = save_outputs(src, prob, name,
                                    os.path.join(OUT_ROOT, name))
        ratio = (na / nv) if nv else 0
        vpct = 100.0 * nvsl / (H0 * W0)
        print(f"{name:16} {H0}x{W0:<5} {nvsl:8d} {na:8d} {nv:8d} "
              f"{ratio:6.2f} {vpct:6.2f}%")
        # sanity checks
        assert nvsl > 0, "vessel empty!"
        assert na > 0 and nv > 0, "A/V both empty!"
    print("\n[verify] all images processed; outputs in", OUT_ROOT)


if __name__ == "__main__":
    main()
