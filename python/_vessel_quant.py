"""血管量化验证脚本（验证 C# OnnxVesselQuantService 的算法正确性）
========================================================
基于已就绪的权重：
  - python/weights/av.onnx  -> [动脉, 静脉, 血管] 三通道 sigmoid
    （RRWNet RITE 权重；血管通道分割可靠，已肉眼+IoU 验证）

注意：本项目早期导出的 vessel.onnx 在 RITE 数据集上几乎失效
（仅检出 ~104 像素血管，通道1最大概率 0.24），故血管量化统一
改用 av.onnx 的「血管」通道作为血管掩膜，A/V 分类用其前两个通道。

计算指标：
  1. 血管密度 (Vessel Density)            = 血管像素 / 总像素
  2. 动脉密度 / 静脉密度
  3. AVR 动静脉比 (简化版)               = median(动脉口径) / median(静脉口径)
                                             口径用距离变换: d=2*dist_transform(血管)
                                             聚焦最粗 10% 血管，避免细末梢口径退化
  4. 弯曲度 Tortuosity                    = 骨架长度 / 端点直线距离（各血管均值）
  5. 分形维数 Fractal Dimension           = box-counting (log N vs log 1/s 斜率)
  6. 分支数 Branches                      = 骨架分叉点(8邻域>=3)个数

预处理严格复刻 C# OnnxAVSegService：maskless 高通增强（unsharp）。

用法：
  python _vessel_quant.py [图片路径...]
  默认跑 dataset/OpenDataLab___RITE/sample/image 下 3 张图。
"""
import os
import sys
import json
import argparse
import numpy as np
import cv2
import onnxruntime as ort
from skimage.morphology import skeletonize
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.abspath(__file__))
AV_ONNX = os.path.join(ROOT, "weights", "av.onnx")
DIV = 32


def pad32(img):
    h, w = img.shape[:2]
    pH = (DIV - (h % DIV)) % DIV
    pW = (DIV - (w % DIV)) % DIV
    pt, pl = pH // 2, pW // 2
    p = cv2.copyMakeBorder(img, pt, pH - pt, pl, pW - pl, cv2.BORDER_CONSTANT, 0.0)
    return p, pt, pl


def av_preprocess(rgb):
    """复刻 OnnxAVSegService：maskless 高通增强 -> [H,W,3] float[0,1]"""
    h, w = rgb.shape[:2]
    sigma = max(10.0 * (h / 565.0), 1.0)
    blur = cv2.GaussianBlur(rgb, (0, 0), sigma, sigma)
    high = rgb - blur
    high = (high - high.mean()) / (high.std() + 1e-6)
    mn, mx = high.min(), high.max()
    high = (high - mn) / (mx - mn) if mx > mn else np.zeros_like(high)
    return np.clip(high, 0, 1).astype(np.float32)  # [H,W,3]


def infer(sess, x):
    iname = sess.get_inputs()[0].name
    oname = sess.get_outputs()[0].name
    return sess.run([oname], {iname: x})[0]


def tortuosity(skel):
    """每条连通血管骨架长度 / 端点直线距离，返回均值（仅含>=2端点的分量）"""
    if skel.sum() == 0:
        return 0.0, 0
    struct = ndi.generate_binary_structure(2, 2)  # 8-连接（骨架为8-连接）
    lab, n = ndi.label(skel, structure=struct)
    torts = []
    for i in range(1, n + 1):
        comp = lab == i
        L = int(comp.sum())
        if L < 5:
            continue
        conv = ndi.convolve(comp.astype(np.int8), struct)
        nbr = conv - comp.astype(np.int8)  # 8-邻域邻居数（不含自身）
        ep = np.argwhere((nbr == 1) & comp)
        if len(ep) >= 2:
            D = np.linalg.norm(ep[0] - ep[-1])
            if D > 0:
                torts.append(L / D)
    return (float(np.mean(torts)) if torts else 0.0), len(torts)


def fractal_dimension(mask):
    maxs = int(np.log2(min(mask.shape))) - 1
    if maxs < 2:
        return 0.0
    sizes = 2 ** np.arange(1, maxs + 1)
    counts = []
    for s in sizes:
        h, w = mask.shape
        ph = (s - h % s) % s
        pw = (s - w % s) % s
        m = np.pad(mask.astype(np.int8), ((0, ph), (0, pw)))
        blocks = m.reshape(m.shape[0] // s, s, m.shape[1] // s, s).max(axis=(1, 3))
        counts.append(int(blocks.sum()))
    counts = np.array(counts, dtype=float)
    valid = counts > 0
    if valid.sum() < 2:
        return 0.0
    coeffs = np.polyfit(np.log(1.0 / sizes[valid]), np.log(counts[valid]), 1)
    return float(coeffs[0])


def branch_count(skel):
    if skel.sum() == 0:
        return 0
    struct = ndi.generate_binary_structure(2, 2)
    conv = ndi.convolve(skel.astype(np.int8), struct)
    nbr = conv - skel.astype(np.int8)  # 8-邻域邻居数（不含自身）
    return int(((nbr >= 3) & skel).sum())


def run_one(img_path, out_dir):
    bgr = cv2.imread(img_path)
    H0, W0 = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # --- av.onnx：同时给出 血管 / 动脉 / 静脉 三通道 ---
    ap, pt2, pl2 = pad32(av_preprocess(rgb))
    aout = infer(asess, ap.transpose(2, 0, 1)[None])[0]  # [3,Hp,Wp]
    a = aout[0, pt2:pt2 + H0, pl2:pl2 + W0]
    v = aout[1, pt2:pt2 + H0, pl2:pl2 + W0]
    bv = aout[2, pt2:pt2 + H0, pl2:pl2 + W0]

    vessel = bv > 0.5
    artery = vessel & (a >= v)
    vein = vessel & (a < v)

    total = H0 * W0
    density = float(vessel.sum()) / total * 100.0
    artery_density = float(artery.sum()) / total * 100.0
    vein_density = float(vein.sum()) / total * 100.0

    # AVR：聚焦最粗的血管（距离变换大=主干），避免细末梢口径退化到 2px 导致 AVR=1
    dist = ndi.distance_transform_edt(vessel)
    p90 = float(np.percentile(dist[vessel], 90)) if vessel.sum() else 0.0
    thick = vessel & (dist >= max(p90, 1.0))
    artery_thick = thick & artery
    vein_thick = thick & vein
    if artery_thick.sum() and vein_thick.sum():
        avr_median = float(np.median(2.0 * dist[artery_thick]) / np.median(2.0 * dist[vein_thick]))
        avr_mean = float(np.mean(2.0 * dist[artery_thick]) / np.mean(2.0 * dist[vein_thick]))
        artery_cal = float(np.median(2.0 * dist[artery_thick]))
        vein_cal = float(np.median(2.0 * dist[vein_thick]))
    else:
        avr_median = avr_mean = 0.0
        artery_cal = vein_cal = 0.0

    # 骨架分析前闭运算连接断点（不用 opening，避免抹掉细血管）
    vessel_clean = ndi.binary_closing(vessel, iterations=2)
    skel = skeletonize(vessel_clean)
    tort, n_vessels = tortuosity(skel)
    fd = fractal_dimension(vessel_clean)
    n_branch = branch_count(skel)

    metrics = {
        "image": os.path.basename(img_path),
        "size": [H0, W0],
        "vessel_pixels": int(vessel.sum()),
        "artery_pixels": int(artery.sum()),
        "vein_pixels": int(vein.sum()),
        "vessel_density_pct": round(density, 3),
        "artery_density_pct": round(artery_density, 3),
        "vein_density_pct": round(vein_density, 3),
        "avr_median": round(avr_median, 4),
        "avr_mean": round(avr_mean, 4),
        "artery_caliber_px": round(artery_cal, 3),
        "vein_caliber_px": round(vein_cal, 3),
        "tortuosity": round(tort, 4),
        "vessel_segments": n_vessels,
        "fractal_dimension": round(fd, 4),
        "branch_points": n_branch,
    }

    # --- 可视化 ---
    base = (rgb * 255).astype(np.uint8)
    overlay = base.copy()
    overlay[artery] = (overlay[artery] * 0.5 + np.array([230, 60, 60]) * 0.5).astype(np.uint8)
    overlay[vein] = (overlay[vein] * 0.5 + np.array([60, 200, 90]) * 0.5).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "preview_overlay_av.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    skel_img = base.copy()
    skel_img[skel] = (240, 220, 60)
    struct = ndi.generate_binary_structure(2, 2)
    nbr = ndi.convolve(skel.astype(np.int8), struct) - skel.astype(np.int8)
    bp = np.argwhere((nbr >= 3) & skel)
    for (y, x) in bp:
        cv2.circle(skel_img, (x, y), 4, (0, 220, 220), -1)
    cv2.imwrite(os.path.join(out_dir, "preview_skeleton.png"), cv2.cvtColor(skel_img, cv2.COLOR_RGB2BGR))

    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*")
    args = ap.parse_args()

    asess = ort.InferenceSession(AV_ONNX, providers=["CPUExecutionProvider"])

    if args.images:
        imgs = args.images
    else:
        d = os.path.join(ROOT, "..", "dataset", "OpenDataLab___RITE", "sample", "image")
        imgs = [os.path.join(d, f"sample_{i}.png") for i in (0, 1, 10)]

    out_root = os.path.join(ROOT, "..", "_previews", "vessel_quant")
    os.makedirs(out_root, exist_ok=True)
    all_metrics = []
    for p in imgs:
        if not os.path.exists(p):
            print("skip (not found):", p)
            continue
        od = os.path.join(out_root, os.path.splitext(os.path.basename(p))[0])
        os.makedirs(od, exist_ok=True)
        m = run_one(p, od)
        all_metrics.append(m)
        print(json.dumps(m, ensure_ascii=False))

    with open(os.path.join(out_root, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    print("\nSaved ->", os.path.join(out_root, "metrics.json"))
