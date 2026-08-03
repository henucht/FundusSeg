# 眼底分类数据集 ↔ 开源 GitHub 项目对应表

> 来源：CSDN 博客 youcans《50个眼科影像数据集(1)分类任务》列出的 18 个眼底(fundus)分类数据集
> 目的：按"分类任务类别"归类，逐个列出**使用了该数据集的真实 GitHub 项目**，并标注是否有可直接加载的开源权重
> 说明：你现有工具(FundusSeg)的「病变分级」模块做的是 **DR 5 级分级**（无DR/轻度/中度/重度/增殖期）。下面 ★ 标的是与你需求最贴合、且**带可下载权重**的项目。

---

## 一、糖尿病视网膜病变分级 / 分类（DR Grading）★ 你工具的核心类别

> 类别数：5 类（对照 APTOS/EyePACS/DeepDRiD/RetinaMNIST 的等级定义），满足"三四种以上"。

### Messidor-2（DR 检测，官方无标注，第三方提供；2 分类）
- **mikevoets/jama16-retina-replication** — JAMA 2016 复现研究，用 EyePACS+Messidor-2；**有训练好模型(figshare: 10.6084/m9.figshare.8312183)**；TF1.x。
  https://github.com/mikevoets/jama16-retina-replication

### Eyepacs（DR 5 级；35,126 张，Kaggle/天池）
- **mikevoets/jama16-retina-replication**（同上，含 preprocess_eyepacs.py）
- **wangjialei1998/diabetic_demo** — ResNet50 + EyePACS，能跑的最小 demo（PyTorch）。
  https://github.com/wangjialei1998/diabetic_demo
- 另：Kaggle 上大量 APTOS/EyePACS 方案（见下 APTOS 条目，多数通用）。

### DeepDRiD（DR 分级 5 类；2,000 张，ISBI-2020 挑战）
- **deepdrdoc/DeepDRiD** — 官方数据集仓库（双视角分级任务）。
  https://github.com/deepdrdoc/DeepDRiD
- **lmlxiaoai/DeepDRiD-Project** — ResNet50+BAM / 多预训练模型对比，Kappa 最高 0.82；有完整训练代码。
  https://github.com/lmlxiaoai/DeepDRiD-Project
- **FDU-VTS/Awesome-Diabetic-Retinopathy-Detection** — DR 检测/分级论文与数据集汇总（必逛索引）。
  https://github.com/FDU-VTS/Awesome-Diabetic-Retinopathy-Detection

### BiDR（DR 早期检测，2 分类；2,838 张）— 未找到明确独立 GitHub 项目

### APTOS 2019（DR 5 级；3,662 张 Kaggle）★ 你工具当前接的就是它
- **sakshamkr1/ResNet50-APTOS-DR**（HuggingFace）— **ResNet50 + APTOS，有现成 .pt 权重(CC-BY-NC)**；FundusSeg 当前加载的就是它。
  https://huggingface.co/sakshamkr1/ResNet50-APTOS-DR
- **ClementP/FundusDRGrading**（HuggingFace）— ResNet18 + APTOS+EyePACS+DDR+IDRiD，**25 个模型可挑，MIT 协议（商用更友好）**。
  https://huggingface.co/ClementP
- **reneshravi/diabetic-retinopathy-detection** — ConvNeXt V2，单/双阶段微调，QWK 0.87+；架构清晰，需自训。
  https://github.com/reneshravi/diabetic-retinopathy-detection
- **Anu27n/Project-2** — EfficientNet-B4 + CBAM，QWK 0.878 / AUC 0.964。
  https://github.com/Anu27n/Project-2
- **khornlund/aptos2019-blindness-detection** — Kaggle 金牌方案模板(Miccai cookiecutter)，结构规范。
  https://github.com/khornlund/aptos2019-blindness-detection

### RetinaMNIST（DR 5 类序数回归；1,600 张，来自 DeepDRiD，属 MedMNISTv2）
- **MedMNIST/MedMNIST** — 官方 API + baseline(ResNet/autoML)；**pip install medmnist 直接拿数据+标准划分**。
  https://github.com/MedMNIST/MedMNIST

---

## 二、眼底多疾病分类（Multi-disease / 广义多分类）★ 你"病变多分类三四种以上"的另一条路

### RFMiD2.0（眼底多标签疾病，45 种；3,200 张，Zenodo/Kaggle）
- **mtnvdsk/Multi-Disease-Fundus-Image-Classification-using-Transfer-Learning-LIME** — VGG16 多标签 + LIME 可解释。
  https://github.com/mtnvdsk/Multi-Disease-Fundus-Image-Classification-using-Transfer-Learning-LIME
- **Esams5/PDI_retina** — Query2Label(Transformer) 29 类，含预处理/训练/对比 SOTA。
  https://github.com/Esams5/PDI_retina
- **anilkp-hub/RetinaAI-Pro** — **ResNet18 + Grad-CAM 热力图 + Streamlit**，筛选 12 类高频病，有完整 pipeline。
  https://github.com/anilkp-hub/RetinaAI-Pro
- **sid-jpg/retinal-disease-model** — CNN 多标签基线。
  https://github.com/sid-jpg/retinal-disease-model
- **ruc-aimc-lab/CdCL**（BIBM 2023）— 域适应多病识别 RFMiD+TOP，**有 Google Drive checkpoint 下载**。
  https://github.com/ruc-aimc-lab/CdCL

### JSIEC Retinal39（39 种眼底疾病；1,000 公开图）
- 原论文代码 **linchundan88/fundus_multiple_diseases**（Nature Communications 2021, 两级层次 CNN+Mask-RCNN）；Kaggle 数据 `linchundan/fundusimage1000`。
  https://github.com/linchundan88/fundus_multiple_diseases
- 注：多数为研究代码，**没有现成可直接 torch.load 的轻量权重**，需自训或自己导出。

### ODIR-5K（8 类眼底病：正常/糖尿病/青光眼/白内障/AMD/高血压/近视/其他；5,000 例）
- **dduwa/ocular-disease-recognition** — VGG16/ResNet50/InceptionV3 + SHAP/LIME/Grad-CAM，8 类，Google Colab  notebooks。
  https://github.com/dduwa/ocular-disease-recognition
- **fdbadmin/ODRV2** — 5-fold 集成 + Focal Loss + **Grad-CAM API**，阈值优化；工程化程度高。
  http://patch-diff.githubusercontent.com/fdbadmin/ODRV2
- **OOOHGOD/Resnet_Eye_Class_ODIR** — 中文双分支系统(ResNet)，含设计文档，适合参考工程化。
  https://github.com/OOOHGOD/Resnet_Eye_Class_ODIR

### MuReD（20 种视网膜病，多标签；2,208 张）— 未找到明确独立 GitHub 项目

### ToxoFundus（弓形虫视网膜脉络膜炎 4 类；412 张）— 未找到明确 GitHub 项目
### FARFUM-RoP（早产儿视网膜病变 3 类；1,533 张）— 未找到明确 GitHub 项目

---

## 三、青光眼分类（Glaucoma）— 你工具暂未做，但博客有，备用

### AIROGS（青光眼筛查，2 分类；113,893 张，Zenodo）
- **ahmed1996said/gardnet**（MICCAI 2022 OMIA9）— 多视角网络，AUC 0.92；**有 Google Drive 权重/checkpoint**。
  https://github.com/ahmed1996said/gardnet
- **Nithin8919/computer-vision-for-glaucoma** — ResNet50 + TFLite 量化 + **CDR 估算 + Grad-CAM**，低资源可跑。
  https://github.com/Nithin8919/computer-vision-for-glaucoma

### ACRIMA / DRISHTI-GS / ORIGA / RIM-ONE（青光眼 2~3 分类）
- **nishithat-28/Glucose-Detection-using-Deep-Learning** — ResNet50，合并 ACRIMA+DRISHTI-GS+ORIGA。
  https://github.com/nishithat-28/Glaucoma-Detection-using-Deep-Learning
- **Soham2004GitHub/DADGC** — Dual-Attention DenseNet-121，用 RIM-ONE + ACRIMA，超 SOTA。
  https://github.com/Soham2004GitHub/DADGC
- **smilell/AG-CNN** — LAG 数据集官方(注意力引导 CNN)。
  https://github.com/smilell/AG-CNN
- **Harvard-Ophthalmology-AI-Lab/Harvard-GDP** — Harvard-GDP 官方(正常/早期/中晚期 3 类)。
  https://github.com/Harvard-Ophthalmology-AI-Lab/Harvard-GDP
- **TheBeastCoding/glaucoma-metadata** — 维护中的公开青光眼数据集目录(含获取链接)。
  https://github.com/TheBeastCoding/glaucoma-metadata

---

## 四、给你的直接建议（按"有开源权重"约束筛选）

| 你的目标模块 | 首选数据集 | 首选可加载权重项目 | 协议 |
|---|---|---|---|
| DR 5 级分级（已有） | APTOS2019 | **sakshamkr1/ResNet50-APTOS-DR**（.pt 直接 torch.load） | CC-BY-NC |
| DR 分级（想换宽松协议） | APTOS/EyePACS/DDR | **ClementP/FundusDRGrading**（ResNet18, 多模型） | MIT |
| 眼底多疾病分类（扩展） | RFMiD2.0 | anilkp-hub/RetinaAI-Pro 或自训 ResNet18 | MIT(项目) |
| 青光眼（备用） | AIROGS | ahmed1996said/gardnet（有 checkpoint） | 研究 |

**要点**
- 你强调"要有开源权重"——目前**唯一能直接 `torch.load` 且文档完整**的就是 `sakshamkr1/ResNet50-APTOS-DR`（已在 FundusSeg 接入）和 `ClementP/FundusDRGrading`。其余多需自训或下载 checkpoint。
- DR 分级最稳的对比基准是 **APTOS + EyePACS + Messidor-2 + DeepDRiD**；论文指标用 **QWK(二次加权kappa)** 而非简单 acc（等级有序）。
- 多疾病分类若做，建议先 **RFMiD（多标签，数据干净）**，再叠加 ODIR-5K（8 类常用）。
