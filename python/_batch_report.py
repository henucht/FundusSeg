"""批量结构化报告生成器（验证 C# OnnxBatchReportService 的算法/合并逻辑）
====================================================================

对文件夹内的每张眼底彩照，运行「全部可用分析」并合并为一张结构化总表，
输出三件套：batch_report.csv / batch_report.json / batch_report.html。

可用分析（按模型存在与否自动启用/跳过）：
  - DR 5 级分级        : python/weights/dr_grading.onnx   (seresnet50)
  - 多病筛查(30 类)    : python/weights/ocunet_v4.onnx     (OcuNetV4)
  - 血管量化(AVR等)    : python/weights/av.onnx            (RRWNet, 同时给出血管/动脉/静脉)
  - 视盘/视杯 CDR      : python/weights/disc_cup.onnx      (缺失则跳过, 标注 模型缺失)
  - 病灶(5 类)         : python/weights/lesion.onnx        (缺失则跳过, 标注 模型缺失)

报告列（扁平 CSV / 表格列）：
  image, width, height,
  dr_grade, dr_label_zh, dr_confidence,
  disease_detected, disease_top,
  cdr,
  vessel_density_pct, artery_density_pct, vein_density_pct,
  avr, artery_caliber_px, vein_caliber_px,
  tortuosity, vessel_segments, fractal_dimension, branch_points,
  av_artery_px, av_vein_px,
  lesion_status,
  output_dir

异常高亮（HTML）：DR>=2(中度及以上) / CDR>0.65(青光眼风险) / AVR 不在 [0.67,1.30] / 检出疾病>=1。

血管量化严格复用 _vessel_quant 的底层函数（pad32/av_preprocess/infer/tortuosity/
fractal_dimension/branch_count），保证与已验证脚本逐行一致。

用法：
  python _batch_report.py [文件夹] [--out 输出目录] [--thr 0.5]
  默认：dataset/OpenDataLab___RITE/sample/image 下 sample_0/1/10
"""
import os
import sys
import csv
import json
import argparse
import html
import numpy as np
import cv2
import onnxruntime as ort
from skimage.morphology import skeletonize
from scipy.special import expit
from scipy import ndimage as ndi

# 复用已验证的量化底层函数（导入安全：__main__ 才跑主流程，不会触发会话创建）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _vessel_quant import pad32, av_preprocess, infer, tortuosity, fractal_dimension, branch_count  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(ROOT, "weights")

DR_ONNX = os.path.join(WEIGHTS, "dr_grading.onnx")
MULTI_ONNX = os.path.join(WEIGHTS, "ocunet_v4.onnx")
AV_ONNX = os.path.join(WEIGHTS, "av.onnx")
DISC_CUP_ONNX = os.path.join(WEIGHTS, "disc_cup.onnx")
LESION_ONNX = os.path.join(WEIGHTS, "lesion.onnx")

DR_LABELS_ZH = ["无 DR", "轻度", "中度", "重度", "增殖期"]

# OcuNetV4 30 类 (Name, Zh) —— 与 OnnxMultiDiseaseService.Classes 一致
MD_CLASSES = [
    ("Disease_Risk", "疾病风险"), ("DR", "糖尿病视网膜病变"), ("ARMD", "黄斑变性"),
    ("MH", "黄斑裂孔"), ("DN", "糖尿病神经病变"), ("MYA", "近视"),
    ("BRVO", "视网膜分支静脉阻塞"), ("TSLN", "TSLN"), ("ERM", "视网膜前膜"),
    ("LS", "LS"), ("MS", "多发性硬化"), ("CSR", "中心性浆液性视网膜病变"),
    ("ODC", "视盘杯状"), ("CRVO", "视网膜中央静脉阻塞"), ("AH", "动脉高血压"),
    ("ODP", "视盘玻璃疣"), ("ODE", "视盘水肿"), ("AION", "前部缺血性视神经病变"),
    ("PT", "PT"), ("RT", "RT"), ("RS", "RS"), ("CRS", "CRS"), ("EDN", "EDN"),
    ("RPEC", "RPEC"), ("MHL", "MHL"), ("CATARACT", "白内障"), ("GLAUCOMA", "青光眼"),
    ("NORMAL", "正常"), ("RD", "视网膜脱离"), ("RP", "视网膜色素变性"),
]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".ppm")


def list_images(folder):
    if os.path.isfile(folder):
        return [folder]
    return sorted(
        os.path.join(folder, f) for f in os.listdir(folder)
        if f.lower().endswith(IMG_EXTS)
    )


# ---------------- DR 分级（复刻 OnnxDrGradingService 解码） ----------------
def dr_preprocess(path, size=224):
    bgr = cv2.imread(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = cv2.resize(rgb, (size, size))
    arr = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1)[None].astype(np.float32)  # [1,3,size,size]


def dr_decode(out):
    if out.shape[0] == 1:
        score = float(out[0])
        pred = 0 if score < 0.5 else 1 if score < 1.5 else 2 if score < 2.5 else 3 if score < 3.5 else 4
        centers = np.array([0, 1, 2, 3, 4], np.float32)
        d = -np.abs(score - centers)
        e = np.exp((d - d.max()) * 2)
        p = e / e.sum()
        return pred, DR_LABELS_ZH[pred], float(p[pred]), score
    x = out - out.max()
    e = np.exp(x)
    p = e / e.sum()
    pred = int(p.argmax())
    return pred, DR_LABELS_ZH[pred], float(p[pred]), None


# ---------------- 多病筛查（复刻 OnnxMultiDiseaseService） ----------------
def md_preprocess(path, size=384):
    return dr_preprocess(path, size)


def md_decode(logits, thr=0.5):
    probs = expit(logits)  # 数值稳定，无溢出警告
    items = []
    for i in range(len(probs)):
        detected = bool(probs[i] >= thr)
        items.append((MD_CLASSES[i][1], float(probs[i]), detected))
    detected = [it for it in items if it[2]]
    return detected


# ---------------- 血管量化（复用 _vessel_quant，参数化 session） ----------------
def quantify(av_sess, img_path, out_dir):
    bgr = cv2.imread(img_path)
    H0, W0 = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    ap, pt2, pl2 = pad32(av_preprocess(rgb))
    aout = infer(av_sess, ap.transpose(2, 0, 1)[None])[0]  # [3,Hp,Wp]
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

    vessel_clean = ndi.binary_closing(vessel, iterations=2)
    skel = skeletonize(vessel_clean)
    tort, n_vessels = tortuosity(skel)
    fd = fractal_dimension(vessel_clean)
    n_branch = branch_count(skel)

    # 可视化（供 HTML 缩略图链接）
    base = (rgb * 255).astype(np.uint8)
    overlay = base.copy()
    overlay[artery] = (overlay[artery] * 0.5 + np.array([230, 60, 60]) * 0.5).astype(np.uint8)
    overlay[vein] = (overlay[vein] * 0.5 + np.array([60, 200, 90]) * 0.5).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "preview_overlay_av.png"),
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    skel_img = base.copy()
    skel_img[skel] = (240, 220, 60)
    nbr = ndi.convolve(skel.astype(np.int8),
                       ndi.generate_binary_structure(2, 2)) - skel.astype(np.int8)
    for (y, x) in np.argwhere((nbr >= 3) & skel):
        cv2.circle(skel_img, (x, y), 4, (0, 220, 220), -1)
    cv2.imwrite(os.path.join(out_dir, "preview_skeleton.png"),
                cv2.cvtColor(skel_img, cv2.COLOR_RGB2BGR))

    return {
        "vessel_density_pct": round(density, 3),
        "artery_density_pct": round(artery_density, 3),
        "vein_density_pct": round(vein_density, 3),
        "avr": round(avr_median, 4),
        "avr_mean": round(avr_mean, 4),
        "artery_caliber_px": round(artery_cal, 3),
        "vein_caliber_px": round(vein_cal, 3),
        "tortuosity": round(tort, 4),
        "vessel_segments": int(n_vessels),
        "fractal_dimension": round(fd, 4),
        "branch_points": int(n_branch),
        "av_artery_px": int(artery.sum()),
        "av_vein_px": int(vein.sum()),
    }


# ---------------- 视盘/视杯 CDR（可选，模型缺失则跳过） ----------------
def disc_cup_cdr(dc_sess, path):
    bgr = cv2.imread(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = cv2.resize(rgb, (512, 512))
    arr = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    x = arr.transpose(2, 0, 1)[None].astype(np.float32)
    iname = dc_sess.get_inputs()[0].name
    oname = dc_sess.get_outputs()[0].name
    logits = dc_sess.run([oname], {iname: x})[0][0]  # [3,H,W]
    lab = logits.argmax(0)  # 0 bg / 1 disc / 2 cup
    disc = (lab == 1)
    cup = (lab == 2)

    def vdiam(mask):
        ys = np.where(mask.any(1))[0]
        return int(ys.max() - ys.min() + 1) if len(ys) else 0

    dd, cd = vdiam(disc), vdiam(cup)
    cdr = round(cd / dd, 3) if dd > 0 else 0.0
    return cdr


# ---------------- 病灶（可选，模型缺失则跳过） ----------------
def lesion_count(les_sess, path):
    bgr = cv2.imread(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = cv2.resize(rgb, (512, 512))
    arr = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    x = arr.transpose(2, 0, 1)[None].astype(np.float32)
    iname = les_sess.get_inputs()[0].name
    oname = les_sess.get_outputs()[0].name
    logits = les_sess.run([oname], {iname: x})[0][0]  # [5,H,W]
    lab = logits.argmax(0)
    lesion_px = int((lab > 0).sum())
    return lesion_px


# ---------------- 单图分析 ----------------
def analyze_image(path, sessions, out_dir, thr):
    H0 = W0 = 0
    try:
        bgr = cv2.imread(path)
        H0, W0 = bgr.shape[:2]
    except Exception:
        pass

    row = {
        "image": os.path.basename(path),
        "width": H0, "height": W0,
        "dr_grade": None, "dr_label_zh": "模型缺失", "dr_confidence": None,
        "disease_detected": None, "disease_top": "模型缺失",
        "cdr": None,
        "vessel_density_pct": None, "artery_density_pct": None, "vein_density_pct": None,
        "avr": None, "artery_caliber_px": None, "vein_caliber_px": None,
        "tortuosity": None, "vessel_segments": None,
        "fractal_dimension": None, "branch_points": None,
        "av_artery_px": None, "av_vein_px": None,
        "lesion_status": "模型缺失",
        "output_dir": out_dir,
    }

    # DR 分级
    if sessions["dr"] is not None:
        out = sessions["dr"].run(
            [sessions["dr"].get_outputs()[0].name],
            {sessions["dr"].get_inputs()[0].name: dr_preprocess(path)})[0]
        out = np.asarray(out).reshape(-1)
        pred, label, conf, _ = dr_decode(out)
        row["dr_grade"] = int(pred)
        row["dr_label_zh"] = label
        row["dr_confidence"] = round(conf, 4)

    # 多病筛查
    if sessions["multi"] is not None:
        logits = sessions["multi"].run(
            [sessions["multi"].get_outputs()[0].name],
            {sessions["multi"].get_inputs()[0].name: md_preprocess(path)})[0]
        logits = np.asarray(logits).reshape(-1)
        detected = md_decode(logits, thr)
        row["disease_detected"] = len(detected)
        row["disease_top"] = "; ".join(d[0] for d in detected[:5]) if detected else "无"
        row["disease_items"] = [{"name_zh": d[0], "probability": d[1], "detected": d[2]} for d in detected]

    # 血管量化 + 动静脉
    if sessions["av"] is not None:
        q = quantify(sessions["av"], path, out_dir)
        for k, v in q.items():
            row[k] = v

    # 视盘/视杯 CDR
    if sessions["dc"] is not None:
        try:
            row["cdr"] = disc_cup_cdr(sessions["dc"], path)
        except Exception as e:
            row["cdr"] = None
            row["lesion_status"] = f"CDR错误:{e}"

    # 病灶
    if sessions["les"] is not None:
        try:
            px = lesion_count(sessions["les"], path)
            row["lesion_status"] = f"检出{px}px" if px > 0 else "未检出"
        except Exception as e:
            row["lesion_status"] = f"病灶错误:{e}"

    return row


# ---------------- 报告写入 ----------------
COLUMNS = [
    "image", "width", "height",
    "dr_grade", "dr_label_zh", "dr_confidence",
    "disease_detected", "disease_top",
    "cdr",
    "vessel_density_pct", "artery_density_pct", "vein_density_pct",
    "avr", "avr_mean", "artery_caliber_px", "vein_caliber_px",
    "tortuosity", "vessel_segments", "fractal_dimension", "branch_points",
    "av_artery_px", "av_vein_px",
    "lesion_status",
    "output_dir",
]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in COLUMNS})


def write_json(path, meta, rows):
    payload = {
        "meta": meta,
        "rows": rows,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _flag(row):
    """返回异常标记列表（用于 HTML 高亮）"""
    flags = []
    if row.get("dr_grade") is not None and row["dr_grade"] >= 2:
        flags.append("DR≥中度")
    if row.get("cdr") is not None and row["cdr"] > 0.65:
        flags.append("CDR偏高(青光眼风险)")
    avr = row.get("avr")
    if avr is not None and avr > 0 and not (0.67 <= avr <= 1.30):
        flags.append("AVR异常")
    if row.get("disease_detected") is not None and row["disease_detected"] >= 1:
        flags.append("检出疾病")
    return flags


def write_html(path, meta, rows):
    def esc(x):
        return html.escape("" if x is None else str(x))

    # 表头（去掉 output_dir，HTML 用链接代替）
    head_cols = [c for c in COLUMNS if c != "output_dir"]
    thead = "".join(f"<th>{esc(c)}</th>" for c in head_cols)

    body = []
    for r in rows:
        flags = _flag(r)
        cls = ' class="warn"' if flags else ''
        tds = []
        for c in head_cols:
            v = r.get(c)
            if c == "image" and r.get("output_dir"):
                link = os.path.join(r["output_dir"], "preview_overlay_av.png")
                rel = os.path.relpath(link, os.path.dirname(path)).replace("\\", "/")
                tds.append(f'<td><a href="{esc(rel)}">{esc(v)}</a></td>')
            else:
                tds.append(f"<td>{esc(v)}</td>")
        flag_td = f'<td>{" / ".join(flags)}</td>' if flags else "<td></td>"
        body.append(f"<tr{cls}>" + "".join(tds) + flag_td + "</tr>")

    avail = ", ".join(f"{k}={ '有' if meta['models'][k] else '缺'}" for k in meta["models"])
    html_doc = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>眼底批量分析报告</title>
<style>
 body{{font-family:system-ui,'Microsoft YaHei',sans-serif;margin:24px;color:#222}}
 h1{{font-size:20px}} .meta{{color:#666;font-size:13px;margin-bottom:12px}}
 table{{border-collapse:collapse;font-size:12px}} th,td{{border:1px solid #ddd;padding:4px 8px;text-align:center}}
 th{{background:#f3f3f3}} tr.warn{{background:#fff3f3}} tr.warn td{{color:#b00}}
 .flag{{color:#b00;font-weight:600}}
 caption{{caption-side:bottom;color:#999;font-size:11px;margin-top:8px}}
</style></head><body>
<h1>眼底图像批量分析报告</h1>
<div class="meta">生成时间：{esc(meta['generated'])} ｜ 图像数：{meta['image_count']} ｜ 模型：{esc(avail)}</div>
<table>
<caption>红底行为异常（DR≥中度 / CDR&gt;0.65 / AVR 不在[0.67,1.30] / 检出疾病）。点击图名查看血管叠加图。</caption>
<thead><tr>{thead}<th>异常标记</th></tr></thead>
<tbody>
{''.join(body)}
</tbody>
</table>
</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html_doc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--thr", type=float, default=0.5)
    args = ap.parse_args()

    if args.folder:
        imgs = list_images(args.folder)
    else:
        # 默认只跑 3 张样例图，便于快速验证
        d = os.path.join(ROOT, "..", "dataset", "OpenDataLab___RITE", "sample", "image")
        imgs = [os.path.join(d, f"sample_{i}.png") for i in (0, 1, 10)]

    out_root = os.path.abspath(args.out or os.path.join(ROOT, "..", "_previews", "batch_report"))
    os.makedirs(out_root, exist_ok=True)

    imgs = [p for p in imgs if os.path.exists(p)]
    if not imgs:
        print("未找到眼底图像")
        return

    # 惰性加载可用模型
    def load(p):
        return ort.InferenceSession(p, providers=["CPUExecutionProvider"]) if os.path.exists(p) else None

    sessions = {
        "dr": load(DR_ONNX),
        "multi": load(MULTI_ONNX),
        "av": load(AV_ONNX),
        "dc": load(DISC_CUP_ONNX),
        "les": load(LESION_ONNX),
    }
    meta_models = {
        "dr_grading": sessions["dr"] is not None,
        "multi_disease": sessions["multi"] is not None,
        "vessel_quant": sessions["av"] is not None,
        "disc_cup": sessions["dc"] is not None,
        "lesion": sessions["les"] is not None,
    }

    rows = []
    for p in imgs:
        name = os.path.splitext(os.path.basename(p))[0]
        out_dir = os.path.join(out_root, name)
        os.makedirs(out_dir, exist_ok=True)
        print(f"分析：{os.path.basename(p)} ...")
        rows.append(analyze_image(p, sessions, out_dir, args.thr))

    meta = {
        "generated": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "image_count": len(rows),
        "models": meta_models,
        "columns": COLUMNS,
    }

    csv_path = os.path.join(out_root, "batch_report.csv")
    json_path = os.path.join(out_root, "batch_report.json")
    html_path = os.path.join(out_root, "batch_report.html")
    write_csv(csv_path, rows)
    write_json(json_path, meta, rows)
    write_html(html_path, meta, rows)

    print(f"\n已生成：\n  CSV : {csv_path}\n  JSON: {json_path}\n  HTML: {html_path}")
    print("模型可用：", {k: v for k, v in meta_models.items() if v})


if __name__ == "__main__":
    main()
