"""
眼底图像分割推理后端（FundusSeg）
--------------------------------
被 WPF 前端以子进程方式调用。约定：
  - 命令行参数接收输入影像、输出目录、任务类型等信息
  - 每完成一步，向 stdout 打印一行 JSON（前端逐行解析更新进度）
      {"stage": "loading", "progress": 0.1, "message": "读取影像..."}
  - 全部完成后打印一行 {"stage": "done", "progress": 1.0, "result": {...}}
  - 出错时打印 {"stage": "error", "message": "..."} 并以非零码退出

支持任务 --task：
  disc   视盘 (optic disc) 分割
  cup    视杯 (optic cup) 分割
  vessel 血管 (vessel) 分割
  lesion 病变 (出血 / 渗出) 分割

输入 --input：
  单张眼底彩照 (PNG/JPG/TIF) 或一个包含眼底图的文件夹（批量）。

依赖见 requirements.txt。
  - 血管(vessel): 真实 ONNX(vessel.onnx)，ONNX 优先→PyTorch 兜底→占位。
  - 视盘/视杯(disc/cup): ONNX(disc_cup.onnx, 3 类 0背景/1盘/2杯)优先→经典 CV 兜底。
        把权重放进 python/weights/disc_cup.onnx 即自动启用（输入 RGB [1,3,H,W] ImageNet 归一化）。
  - 病变(lesion): ONNX(lesion.onnx, 5 类 0背景/1微动脉瘤/2出血/3硬性渗出/4棉絮斑)优先→经典 CV 兜底。
        把权重放进 python/weights/lesion.onnx 即自动启用（输入 RGB [1,3,H,W] ImageNet 归一化）。
无权重时 disc/cup/lesion 用经典算法，保证不接模型也能端到端跑通、看到效果。
"""

import argparse
import json
import math
import os
import sys
import traceback

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

try:
    import torch
except ImportError:
    torch = None

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def emit(stage, progress=None, message=None, **extra):
    """向前端发送一条进度消息（一行 JSON）。"""
    payload = {"stage": stage}
    if progress is not None:
        payload["progress"] = round(float(progress), 3)
    if message is not None:
        payload["message"] = message
    payload.update(extra)
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def list_images(input_path):
    """单文件返回 [文件]；目录返回其中所有图片的完整路径（排序后）。"""
    if os.path.isdir(input_path):
        return sorted(
            os.path.join(input_path, f)
            for f in os.listdir(input_path)
            if f.lower().endswith(IMAGE_EXTS)
        )
    return [input_path]


def load_rgb(path):
    """读取眼底彩照为 float32 的 HxWx3 数组，值域 0-1。"""
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype="float32") / 255.0


# ----------------------------------------------------------------------------
# 传统图像处理占位算法（无需深度学习即可给出粗略结果，用于打通流程）
# ----------------------------------------------------------------------------

def segment_disc(gray):
    """视盘：眼底中最亮的圆盘区域。大模糊突出亮区 + 高百分位阈值 + 最大连通域。"""
    blur = ndimage.gaussian_filter(gray, sigma=15)
    thr = np.percentile(blur, 98)
    mask = blur > thr
    mask = ndimage.binary_fill_holes(mask)
    mask = ndimage.binary_closing(mask, iterations=3)
    labels, n = ndimage.label(mask)
    if n:
        sizes = ndimage.sum(mask, labels, range(1, n + 1))
        mask = labels == (int(np.argmax(sizes)) + 1)
    return mask


def segment_cup(gray, disc_mask):
    """视杯：视盘内的中央暗区（生理凹陷）。经典 CV 兜底（非模型，仅供参考）。
    策略：盘内低于「盘均值 - 0.3·标准差」的暗区 → 取包含盘心的最大连通域；
    若该结果过大或为空，退化为中心圆盘(半径 = 0.5×盘半径)，使 CDR 稳定在 ~0.5。
    注意：经典方法对杯的估计不可靠，真值须来自 disc_cup.onnx。"""
    if not disc_mask.any():
        return np.zeros_like(disc_mask)
    cy, cx = ndimage.center_of_mass(disc_mask)
    R = max(math.sqrt(disc_mask.sum() / math.pi), 1.0)

    region = gray[disc_mask]
    thr = region.mean() - 0.3 * (region.std() + 1e-6)
    cup = (gray < thr) & disc_mask
    cup = ndimage.binary_fill_holes(cup)
    cup = ndimage.binary_opening(cup, iterations=1)

    labels, n = ndimage.label(cup)
    if n:
        best, best_d = None, 1e18
        for i in range(1, n + 1):
            comp = labels == i
            if comp.sum() < 20:
                continue
            cyc, cxc = ndimage.center_of_mass(comp)
            d = (cyc - cy) ** 2 + (cxc - cx) ** 2
            if d < best_d:
                best_d, best = d, comp
        cup = best if best is not None else np.zeros_like(cup)

    # 约束：杯限制在盘心 0.55R 内（防细长血管阴影导致垂直 CDR 虚高）
    yy, xx = np.ogrid[:gray.shape[0], :gray.shape[1]]
    central = (xx - cx) ** 2 + (yy - cy) ** 2 <= (0.55 * R) ** 2
    cup = cup & central & disc_mask
    # 兜底：若杯为空或过大，用中心圆盘(半径 0.5R)
    if not cup.any() or cup.sum() > disc_mask.sum() * 0.6:
        disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= (0.5 * R) ** 2
        cup = disk & disc_mask
    return cup.astype(bool)


def segment_vessel(green):
    """血管：绿色通道做高通滤波（原图减模糊），多尺度叠加后阈值。"""
    hp1 = np.clip(green - ndimage.gaussian_filter(green, 8), 0, None)
    hp2 = np.clip(green - ndimage.gaussian_filter(green, 3), 0, None)
    hp1 /= hp1.max() + 1e-6
    hp2 /= hp2.max() + 1e-6
    v = np.maximum(hp1, hp2 * 0.8)
    thr = np.percentile(v, 95)
    vessel = v > thr
    vessel = ndimage.binary_opening(vessel, iterations=1)
    return vessel


def segment_lesion(rgb):
    """病变占位：视网膜出血在 RGB 中表现为「红高绿低」。用 (R - G) 阈值近似。"""
    score = rgb[..., 0] - rgb[..., 1]
    thr = np.percentile(score, 97)
    lesion = score > thr
    lesion = ndimage.binary_opening(lesion, iterations=1)
    return lesion


def compute_cdr(cup_mask, disc_mask):
    """杯盘比（CDR），青光眼筛查关键指标。
    优先返回垂直直径比（临床常用）；盘掩膜退化时回退到面积等效直径比。"""
    dd = float(disc_mask.sum())
    dc = float(cup_mask.sum())
    if dd <= 0:
        return None

    def vdiam(m):
        if not m.any():
            return 0.0
        ys = np.where(m.any(axis=1))[0]
        return float(ys[-1] - ys[0] + 1)

    cd, dd_ = vdiam(cup_mask), vdiam(disc_mask)
    if dd_ > 0 and cd > 0:
        return round(float(cd / dd_), 3)
    return round(float(np.sqrt(dc) / np.sqrt(dd)), 3)  # 退化：面积比


# ----------------------------------------------------------------------------
# 真实血管分割模型（IterNet / IterMiUnet）
# 权重：VesselSeg-Pytorch-master/experiments/IterMiUnet_best_model.pth
# ----------------------------------------------------------------------------

_VESSEL_NET = None  # lazy cache (PyTorch)
_VESSEL_ONNX_SESS = None  # lazy cache (onnxruntime)


def _get_vessel_onnx_session():
    """懒加载血管 ONNX 推理会话。无 onnxruntime 或无 onnx 文件时返回 None。"""
    global _VESSEL_ONNX_SESS
    if _VESSEL_ONNX_SESS is not None:
        return _VESSEL_ONNX_SESS
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    here = os.path.dirname(os.path.abspath(__file__))
    onnx_path = os.path.join(here, "weights", "vessel.onnx")
    if not os.path.exists(onnx_path):
        return None
    _VESSEL_ONNX_SESS = ort.InferenceSession(onnx_path)
    return _VESSEL_ONNX_SESS


def _get_vessel_model():
    """懒加载 IterNet 血管分割模型。仅首次调用加载权重，后续复用。"""
    global _VESSEL_NET
    if _VESSEL_NET is not None:
        return _VESSEL_NET
    if torch is None:
        raise ImportError("torch 未安装，无法加载血管模型")

    vs_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                            "VesselSeg-Pytorch-master")
    ckpt_path = os.path.join(vs_root, "experiments", "IterMiUnet_best_model.pth")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"血管模型权重未找到: {ckpt_path}")

    sys.path.insert(0, vs_root)
    from models.IterMiU_Net import Iternet

    net = Iternet(n_channels=1, n_classes=2, out_channels=32, iterations=2)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    net.load_state_dict(ckpt["net"])
    net.eval()
    _VESSEL_NET = net
    return _VESSEL_NET


def _vessel_preprocess(rgb_uint8_255):
    """rgb [H,W,3] uint8 → 单通道浮点张量 [1,1,H,W]∈[0,1]。
    预处理与 VesselSeg 训练时一致: rgb→luma→z-score→CLAHE→gamma1.2→/255。"""
    x = rgb_uint8_255.transpose(2, 0, 1)[None].astype(np.float32)

    gray = np.float32(x[:, 0] * 0.299 + x[:, 1] * 0.587 + x[:, 2] * 0.114)[None]
    mean_g, std_g = gray.mean(), gray.std() + 1e-6
    normed = (gray - mean_g) / std_g
    mn, mx = normed.min(), normed.max()
    normed = ((normed - mn) / (mx - mn + 1e-6)) * 255.0 if mx > mn else np.zeros_like(normed)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_out = clahe.apply(normed[0, 0].astype(np.uint8))[None, None]

    gamma_table = np.array([((i / 255.0) ** (1.0 / 1.2)) * 255 for i in range(256)], dtype=np.uint8)
    gamma_out = cv2.LUT(clahe_out[0, 0], gamma_table)[None, None]

    return gamma_out.astype(np.float32) / 255.0  # [1,1,H,W] ∈[0,1]


def run_vessel_real(rgb_uint8_255):
    """
    真实血管分割推理。
    参数: rgb_uint8_255 (H,W,3) uint8 [0,255]
    返回: binary mask (bool array H×W)
    优先 ONNX（onnxruntime），失败回退 PyTorch；都失败则抛异常由调用方降级占位。
    """
    pre = _vessel_preprocess(rgb_uint8_255)  # [1,1,H,W] ∈[0,1]

    # 1) ONNX 优先（onnxruntime，无需 torch）
    sess = _get_vessel_onnx_session()
    if sess is not None:
        out = sess.run(None, {"patch": pre})[0]  # [1,2,H,W] softmax
        return out[0, 1] > 0.5

    # 2) PyTorch 兜底
    net = _get_vessel_model()
    t = torch.from_numpy(pre)
    with torch.no_grad():
        out = net(t)              # [1,2,H,W] softmax
    return out[0, 1].numpy() > 0.5


# ----------------------------------------------------------------------------
# 真实视盘/视杯分割模型（ONNX，3 类: 0=背景 1=视盘 2=视杯）
# 权重约定: python/weights/disc_cup.onnx
#   输入: RGB [1,3,H,W] (uint8→ImageNet 归一化)，H/W 由模型决定（动态则默认 512）
#   输出: [1,3,H,W] softmax/logits（取 argmax 得 0/1/2）
# 无权重时回退到经典 CV（见 run_segmentation 的 try/except）。
# ----------------------------------------------------------------------------

_DISCCUP_ONNX_SESS = None  # lazy cache


def _get_disccup_onnx_session():
    """懒加载视盘/视杯 ONNX 推理会话。无 onnxruntime 或无 onnx 文件时返回 None。"""
    global _DISCCUP_ONNX_SESS
    if _DISCCUP_ONNX_SESS is not None:
        return _DISCCUP_ONNX_SESS
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    here = os.path.dirname(os.path.abspath(__file__))
    onnx_path = os.path.join(here, "weights", "disc_cup.onnx")
    if not os.path.exists(onnx_path):
        return None
    _DISCCUP_ONNX_SESS = ort.InferenceSession(onnx_path)
    return _DISCCUP_ONNX_SESS


def _clean_mask(m, min_area=50):
    """填洞 + 开运算 + 保留最大连通域。"""
    m = ndimage.binary_fill_holes(m)
    m = ndimage.binary_opening(m, iterations=1)
    labels, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(m, labels, range(1, n + 1))
        m = labels == (int(np.argmax(sizes)) + 1)
    return m


def run_disccup_real(rgb_uint8_255):
    """
    真实视盘/视杯分割推理。
    参数: rgb_uint8_255 (H,W,3) uint8 [0,255]
    返回: (disc_mask, cup_mask) 两个 bool 数组 H×W
    优先 ONNX（onnxruntime）；无权重文件则抛 FileNotFoundError 由调用方降级经典算法。
    """
    sess = _get_disccup_onnx_session()
    if sess is None:
        raise FileNotFoundError("未找到 disc_cup.onnx，请放入 python/weights/ 或依赖经典算法")

    inp = sess.get_inputs()[0]
    shape = inp.shape  # [N, 3, H, W]

    def _dim(d):
        try:
            return int(d)
        except (TypeError, ValueError):
            return 0

    H = _dim(shape[2]) or 512
    W = _dim(shape[3]) or 512

    rgb_f = rgb_uint8_255.astype(np.float32)
    if (rgb_uint8_255.shape[0], rgb_uint8_255.shape[1]) != (H, W):
        rgb_f = cv2.resize(rgb_f, (W, H), interpolation=cv2.INTER_LINEAR)

    # ImageNet 归一化
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (rgb_f / 255.0 - mean) / std
    blob = norm.transpose(2, 0, 1)[None].astype(np.float32)  # [1,3,H,W]

    out = sess.run(None, {inp.name: blob})[0]          # [1,C,H,W]
    label_map = out[0].argmax(axis=0).astype(np.int32)  # H,W, 值∈{0,1,2}

    H0, W0 = rgb_uint8_255.shape[:2]
    disc = (label_map == 1)
    cup = (label_map == 2)
    if (H, W) != (H0, W0):
        disc = cv2.resize(disc.astype(np.uint8), (W0, H0),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        cup = cv2.resize(cup.astype(np.uint8), (W0, H0),
                         interpolation=cv2.INTER_NEAREST).astype(bool)

    disc = _clean_mask(disc)
    cup = _clean_mask(cup) & disc   # 杯必须落在盘内
    return disc, cup


# ----------------------------------------------------------------------------
# 真实病变分割模型（ONNX，5 类: 0=背景 1=微动脉瘤 2=出血 3=硬性渗出 4=棉絮斑）
# 权重约定: python/weights/lesion.onnx
#   输入: RGB [1,3,H,W] (uint8→ImageNet 归一化)，H/W 由模型决定（动态则默认 512）
#   输出: [1,5,H,W] logits/softmax（取 argmax 得 0..4）
# 无权重时回退到经典 CV（见 run_segmentation 的 try/except）。
# ----------------------------------------------------------------------------

_LESION_ONNX_SESS = None  # lazy cache

# 病变类别：索引与 ONNX 输出通道严格对应（生成 lesion.onnx 时务必保持此顺序）
LESION_CLASS_NAMES = ["背景", "微动脉瘤", "出血", "硬性渗出", "棉絮斑"]
LESION_PALETTE = {  # 叠加色（RGB），与 C# OnnxLesionSegService 完全一致
    1: (255, 90, 60),    # 微动脉瘤
    2: (210, 30, 30),    # 出血
    3: (240, 200, 40),   # 硬性渗出
    4: (60, 200, 200),   # 棉絮斑
}


def _get_lesion_onnx_session():
    """懒加载病变 ONNX 推理会话。无 onnxruntime 或无 onnx 文件时返回 None。"""
    global _LESION_ONNX_SESS
    if _LESION_ONNX_SESS is not None:
        return _LESION_ONNX_SESS
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    here = os.path.dirname(os.path.abspath(__file__))
    onnx_path = os.path.join(here, "weights", "lesion.onnx")
    if not os.path.exists(onnx_path):
        return None
    _LESION_ONNX_SESS = ort.InferenceSession(onnx_path)
    return _LESION_ONNX_SESS


def run_lesion_real(rgb_uint8_255):
    """
    真实病变分割推理。
    参数: rgb_uint8_255 (H,W,3) uint8 [0,255]
    返回: label_map (H,W) int32，取值 0..4（与 LESION_CLASS_NAMES 对应）
    优先 ONNX（onnxruntime）；无权重文件则抛 FileNotFoundError 由调用方降级经典算法。
    """
    sess = _get_lesion_onnx_session()
    if sess is None:
        raise FileNotFoundError("未找到 lesion.onnx，请放入 python/weights/ 或依赖经典算法")

    inp = sess.get_inputs()[0]
    shape = inp.shape

    def _dim(d):
        try:
            return int(d)
        except (TypeError, ValueError):
            return 0

    H = _dim(shape[2]) or 512
    W = _dim(shape[3]) or 512

    rgb_f = rgb_uint8_255.astype(np.float32)
    if (rgb_uint8_255.shape[0], rgb_uint8_255.shape[1]) != (H, W):
        rgb_f = cv2.resize(rgb_f, (W, H), interpolation=cv2.INTER_LINEAR)

    # ImageNet 归一化（seresnext50 主干）
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (rgb_f / 255.0 - mean) / std
    blob = norm.transpose(2, 0, 1)[None].astype(np.float32)  # [1,3,H,W]

    out = sess.run(None, {inp.name: blob})[0]          # [1,5,H,W]
    label_map = out[0].argmax(axis=0).astype(np.int32) # H,W, 值∈{0..4}

    H0, W0 = rgb_uint8_255.shape[:2]
    if (H, W) != (H0, W0):
        label_map = cv2.resize(label_map.astype(np.uint8), (W0, H0),
                               interpolation=cv2.INTER_NEAREST).astype(np.int32)
    return label_map


def color_lesion_overlay(base, label_map):
    """按类别上色叠加图（base/overlay 为 H,W,3 uint8 RGB）。"""
    overlay = base.copy()
    for c, col in LESION_PALETTE.items():
        m = label_map == c
        if not m.any():
            continue
        overlay[m] = (0.5 * overlay[m] + 0.5 * np.array(col, dtype=np.float32)).astype("uint8")
    return overlay


def run_segmentation(task, rgb):
    """
    视盘/视杯: ONNX(disc_cup.onnx, 3 类) 优先 → 经典 CV 兜底。
    血管: ONNX(vessel.onnx) 优先 → PyTorch → 占位。
    病变: ONNX(lesion.onnx, 5 类) 优先 → 经典 CV 兜底。
    返回 (mask, label, cdr, cup_mask, label_map)；cup_mask 仅 disc/cup 非 None，
    label_map 仅 lesion 非 None（用于多类别彩色上色）。
    """
    green = rgb[..., 1]
    gray = rgb[..., :3].mean(axis=-1)

    if task in ("disc", "cup"):
        try:
            disc_mask, cup_mask = run_disccup_real((rgb * 255).astype(np.uint8))
        except Exception as exc:
            emit("warning", message=f"视盘/视杯模型不可用({exc})，回退经典算法")
            disc_mask = segment_disc(gray)
            cup_mask = segment_cup(gray, disc_mask)
        if task == "disc":
            mask, label = disc_mask, "disc"
        else:
            mask, label = cup_mask, "cup"
        cdr = compute_cdr(cup_mask, disc_mask)
        return mask.astype("uint8"), label, cdr, cup_mask, None, disc_mask.astype("uint8")

    if task == "vessel":
        try:
            mask = run_vessel_real((rgb * 255).astype(np.uint8))
            return mask.astype("uint8"), "vessel", None, None, None, None
        except Exception as exc:
            emit("warning", message=f"血管模型推理失败({exc})，回退到占位算法")
            return segment_vessel(green).astype("uint8"), "vessel", None, None, None, None

    if task == "lesion":
        try:
            label_map = run_lesion_real((rgb * 255).astype(np.uint8))
        except Exception as exc:
            emit("warning", message=f"病变模型不可用({exc})，回退经典算法")
            binm = segment_lesion(rgb)
            label_map = binm.astype(np.int32)  # 经典估为 class 1
        mask = (label_map > 0).astype("uint8")
        return mask, "lesion", None, None, label_map, None

    raise ValueError(f"未知任务: {task}")


def save_outputs(rgb, mask, task, output_dir, cup_mask=None, label_map=None, disc_mask=None):
    """保存掩膜 PNG 与叠加预览 PNG，返回结果路径与指标。
    disc/cup 任务且传入 cup_mask 时：叠加图同时画盘(黄描边)与杯(红填充)，
    并额外写出 mask_disc.png / mask_cup.png。
    lesion 任务且传入 label_map 时：写类别索引掩膜 mask_lesion.png(0..4) +
    按类别彩色叠加 preview_overlay_lesion.png。"""
    os.makedirs(output_dir, exist_ok=True)

    emit("saving", 0.85, "保存掩膜与预览图...")
    mask_png = os.path.join(output_dir, f"mask_{task}.png")
    base = (np.clip(rgb, 0, 1) * 255).astype("uint8")

    # 病变：多类别 → 类别索引掩膜 + 彩色叠加
    if task == "lesion" and label_map is not None:
        Image.fromarray(label_map.astype(np.uint8)).save(mask_png)
        overlay = color_lesion_overlay(base, label_map)
        orig_png = os.path.join(output_dir, "preview_orig.png")
        overlay_png = os.path.join(output_dir, f"preview_overlay_{task}.png")
        Image.fromarray(base).save(orig_png)
        Image.fromarray(overlay).save(overlay_png)
        return {
            "mask": mask_png,
            "preview_orig": orig_png,
            "preview_overlay": overlay_png,
        }

    Image.fromarray((mask * 255).astype("uint8")).save(mask_png)

    overlay = base.copy()

    if cup_mask is not None and task in ("disc", "cup"):
        cup = cup_mask.astype(bool)
        # 视盘边界：task=disc 时 mask 就是 disc；task=cup 时 disc_mask 是独立传入的
        disc = disc_mask.astype(bool) if disc_mask is not None else mask.astype(bool)
        # 杯：红色填充（75% 不透明度，让掩码更明显）
        overlay[cup] = (0.25 * overlay[cup] + 0.75 * np.array([220, 40, 40])).astype("uint8")
        # 盘：黄色描边（盘与腐蚀盘的差集）
        eroded = ndimage.binary_erosion(disc, iterations=3)
        rim = disc & ~eroded
        overlay[rim] = (0.25 * overlay[rim] + 0.75 * np.array([240, 200, 40])).astype("uint8")
        # 同时保存两个掩膜
        Image.fromarray((disc.astype("uint8") * 255)).save(
            os.path.join(output_dir, "mask_disc.png"))
        Image.fromarray((cup.astype("uint8") * 255)).save(
            os.path.join(output_dir, "mask_cup.png"))

    orig_png = os.path.join(output_dir, "preview_orig.png")
    overlay_png = os.path.join(output_dir, f"preview_overlay_{task}.png")
    Image.fromarray(base).save(orig_png)
    Image.fromarray(overlay).save(overlay_png)

    return {
        "mask": mask_png,
        "preview_orig": orig_png,
        "preview_overlay": overlay_png,
    }


def process_one(path, task, output_dir):
    emit("loading", 0.1, f"读取眼底图: {os.path.basename(path)}")
    rgb = load_rgb(path)
    emit("preprocess", 0.35, "预处理（绿通道 / 增强）...")
    mask, label, cdr, cup_mask, label_map, disc_mask = run_segmentation(task, rgb)
    result = save_outputs(rgb, mask, task, output_dir,
                          cup_mask=cup_mask, label_map=label_map, disc_mask=disc_mask)
    result["cdr"] = cdr
    result["task"] = label
    return result


def main():
    parser = argparse.ArgumentParser(description="眼底图像分割推理后端")
    parser.add_argument("--input", required=True, help="眼底彩照文件或文件夹")
    parser.add_argument("--output", required=True, help="输出目录")
    parser.add_argument("--task", default="disc",
                        choices=["disc", "cup", "vessel", "lesion"],
                        help="分割任务")
    parser.add_argument("--device", default="cuda", help="cuda / cpu（真实模型时使用）")
    args = parser.parse_args()

    try:
        emit("start", 0.0, "开始处理")
        images = list_images(args.input)
        if not images:
            raise ValueError("未找到任何眼底图像")
        total = len(images)
        last = None
        for i, path in enumerate(images):
            sub = os.path.join(args.output, os.path.splitext(os.path.basename(path))[0])
            last = process_one(path, args.task, sub)
            emit("progress", round((i + 1) / total, 3),
                 f"已完成 {i + 1}/{total}")
        emit("done", 1.0, "完成", result=last)
    except Exception as e:
        emit("error", message=f"{e}")
        sys.stderr.write(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
