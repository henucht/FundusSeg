# FundusSeg · 眼底影像多任务 AI 分析系统

基于 **WPF (.NET 8)** 的 Windows 桌面应用，把多种眼底 AI 模型封装成一个面向医生 / 研究者的易用工具：血管分割、视盘视杯、病变检测、动静脉分类、血管量化、DR 分级、多疾病筛查、批量报告，一站式完成糖尿病视网膜病变（DR）筛查核心流程。

> 双引擎推理：C# 原生 ONNX Runtime 主路径（进程内、零 Python 依赖）+ Python 子进程兜底。模型缺失时自动回退，功能不中断。

---

## ✨ 功能模块（8 大页）

| 模块 | 说明 | 核心模型 |
|------|------|---------|
| 血管分割 | 血管二值掩膜提取 | IterNet / UNet |
| 视盘 / 视杯分割 | 分割 + 自动计算杯盘比（CDR） | SegFormer |
| 病变检测 | 5 类病变：微动脉瘤 / 出血 / 硬性渗出 / 棉絮斑 / 水肿 | UNet 类 |
| 动静脉 A/V 分类 | 动脉 / 静脉 / 血管三通道输出 | RRWNet |
| 血管量化 | 6 项指标：血管密度、AVR 动静脉比、动静脉密度、弯曲度、分形维数、分支数 | 基于血管掩膜 |
| DR 分级 | 5 级（无 DR → 增殖期），概率柱状图 | ResNet |
| 多疾病筛查 | 8 类（DINOv2）/ 30 类细粒度（OcuNetV4） | DINOv2 / EfficientNet |
| 批量报告 | 文件夹级一键分析，输出 CSV / JSON / HTML 三件套 | 编排上述所有 |

---

## 🧱 技术栈

| 领域 | 技术 |
|------|------|
| 桌面框架 | WPF (.NET 8，`net8.0-windows`)、自定义无边框窗口、深色 / 浅色混合主题 |
| 架构模式 | MVVM（CommunityToolkit.Mvvm 源生成器）、DI（Microsoft.Extensions.DependencyInjection）、Serilog 结构化日志 |
| AI 推理引擎 | C# 原生 ONNX Runtime（进程内，零 Python 依赖）为主，Python 子进程兜底 |
| 图像处理 | OpenCvSharp 4.10（CLAHE / 形态学 / 距离变换 / 分形维数）、ImageSharp |
| 模型转换 | PyTorch → ONNX（ResNet / SegFormer / RRWNet / DINOv2 / EfficientNet） |

---

## 🏗️ 架构

**双引擎推理**
- 主路径：C# 进程内 ONNX Runtime 直接加载 `python/weights/*.onnx`，无 Python 依赖；
- 兜底：ONNX 文件缺失时，自动回退到 Python 子进程推理，功能不中断；
- 所有服务接入 DI + ViewModel + UI；C# ↔ Python 逐像素对拍验证 100% 一致。

**工程质量**
- 248MB 大模型推理 OOM 防护：图像最长边超过 1280px 自动缩放后再推理，避免原生层 `AccessViolation` 导致进程静默闪退；
- 全局异常三重兜底（AppDomain / TaskScheduler / Dispatcher）+ 批量任务单图异常隔离（单张失败不中断整批）。

**UI**
- 自定义无边框窗口，左侧 8 页导航 + 右侧内容区；
- 配色：深色侧栏 `#070B14` + 浅色内容区 `#F1F5F9` + 蓝色强调 `#3B82F6`；
- 统一组件体系（PrimaryBtn / GhostBtn / Card / MetricCard），原图 vs 结果对比视图，概率柱状图与指标卡片可视化。

---

## 📂 项目结构

```
FundusSeg/
├── MyApp/                 # WPF 主程序（MVVM + DI + Serilog）
├── MyApp.TestCli/         # 命令行自动化测试（DI 一致性 / 推理对拍）
├── MyApp.BatchRepro/      # 批量报告复现工具
├── python/                # 模型转换 / Python 兜底推理
│   ├── convert_*.py        # PyTorch → ONNX 转换脚本
│   ├── infer.py            # Python 兜底推理入口
│   └── weights/            # ONNX 权重（见下方说明，默认不入库）
├── assets/                # 图标 / 品牌资源（icon.svg / icon.ico）
├── scripts/               # 辅助脚本
├── dataset/               # 数据集（不入库）
├── _previews/ _converted/ # 推理 / 转换生成产物（不入库）
└── README.md
```

---

## 🚀 构建与运行

**前置依赖**
- Windows + **.NET 8 SDK**
- （可选）**Python 3.10+** 含 `torch` / `onnxruntime`：用于缺失模型的兜底推理，以及权重转换

**构建**
```bash
dotnet build MyApp/MyApp.csproj -c Release
```

**运行**
```bash
dotnet run --project MyApp/MyApp.csproj
# 或启动产物：MyApp/bin/Release/net8.0-windows/MyApp.exe
```

> 注：仓库根目录无 `.sln`，按项目单独 `dotnet build` 即可。

---

## 🧠 模型权重

权重文件放在 `python/weights/`，应用启动时自动检测；缺失则回退 Python。

| 文件 | 用途 | 状态 |
|------|------|------|
| `dr_grading.onnx` | DR 5 级分级 | 本地提供（不入库） |
| `ocunet_v4.onnx` | 30 类多病筛查 | 本地提供（不入库） |
| `av.onnx` | A/V 分割（RRWNet） | 本地提供（不入库） |
| `vessel.onnx` | 血管分割（占位 / 兜底） | 本地提供（不入库） |
| `disc_cup.onnx` | 视盘视杯分割 | 运行 `python/convert_disccup_to_onnx.py` 生成 |
| `lesion.onnx` | 病变分割 | 运行 `python/convert_lesion_to_onnx.py` 生成 |

因体积较大，权重与 PyTorch 检查点（`.pth` / `.bin`）默认 **不纳入 Git**（见 `.gitignore`）。获取方式：
- 已列出的 ONNX 随工程在本地 `python/weights/` 放置；
- 缺失的 ONNX 运行对应 `convert_*.py` 脚本，从 PyTorch 检查点生成（部分检查点需自行下载，如 RRWNet RITE 权重 `rrwnet_RITE_1.pth`、`pytorch_model.bin`）。

---

## 📁 数据集目录约定

把眼底数据集按下面结构放进来。图片与掩膜用**相同文件名**配对（仅扩展名可不同），例如 `images/001.png` ↔ `vessel_masks/001.png`。

### 已有数据（直接丢）

#### DRIVE（血管分割 + 动静脉分类）
| 子文件夹 | 放什么 | 格式 |
|----------|--------|------|
| `DRIVE/images/` | 原始眼底彩图 | .tif/.png/.jpg |
| `DRIVE/vessel_masks/` | 血管二值掩膜 | 单通道 PNG，白=血管 |
| `DRIVE/av_masks/` | 动静脉标注 | 单通道 PNG：0背景 1动脉 2静脉 |

### 未来补充（先空着）

#### REFUGE（视盘 / 视杯 → 算 CDR）
`REFUGE/images/`、`REFUGE/disc_masks/`、`REFUGE/cup_masks/`

#### IDRID（病变分割）
`IDRID/images/`、`IDRID/lesion_masks/`（5 类：微动脉瘤/出血/硬性渗出/棉絮斑/水肿）

### 自动生成目录（不用手动放）
- `_converted/`：格式转换脚本输出（单通道 PNG、统一尺寸）
- `_previews/`：推理 / 预览生成的叠加图

### 约定
1. 图片与掩膜靠文件名配对。
2. 掩膜统一单通道 PNG；多类用像素值 1/2/3 区分，0=背景。
3. 训练 / 预览前统一缩放到 512 或 1024，避免 CDR 等统计受分辨率影响。

---

## 📝 说明

内部研究工具，仅供学习与研究使用。
