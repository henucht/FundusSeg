# 简历项目描述

---

## 项目名称

**FundusSeg — 眼底影像多任务 AI 分析系统**

## 项目简介

基于 **WPF (.NET 8) + MVVM + 依赖注入** 架构的眼底医学影像智能分析桌面应用，集成血管分割、视盘/视杯分割、病变检测、动静脉分类、血管量化、DR 分级、多疾病筛查及批量结构化报告等 **8 大功能模块**，覆盖糖尿病视网膜病变（DR）筛查的核心临床场景。

## 四句话（按参考风格，4 点）

- 基于 WPF (.NET 8) + MVVM + DI 搭建 Windows 桌面端眼底影像多任务 AI 分析工具，一体化可视化血管分割、视盘视杯、病变检测、动静脉、DR 分级等 8 大模块。
- 推理基于 C# 原生 ONNX Runtime（进程内、零 Python 依赖），将 ResNet / SegFormer / RRWNet / DINOv2 / EfficientNet 等 7 种模型导出 ONNX 部署，缺模型时 Python 兜底回退。
- 基于 OpenCvSharp 做 CLAHE 预处理、形态学后处理与距离变换血管量化，无边框窗口 + 8 页导航 + MetricCard 串联各功能面板与结果叠加视图。
- 批量结构化报告输出 CSV/JSON/HTML 三件套；dotnet 自包含发布为独立 exe，内置暗色主题与示例权重，离线双击即用。

## 技术栈

| 领域 | 技术 |
|------|------|
| 桌面框架 | WPF (.NET 8)、自定义无边框窗口、深色/浅色混合主题 |
| 架构模式 | MVVM（CommunityToolkit.Mvvm 源生成器）、DI（Microsoft.Extensions.DependencyInjection）、Serilog 结构化日志 |
| AI 推理引擎 | C# 原生 ONNX Runtime 1.20（进程内推理，零 Python 依赖）+ Python 子进程兜底 |
| 图像处理 | OpenCvSharp 4.10（CLAHE / 形态学 / 距离变换 / 分形维数）、SixLabors.ImageSharp |
| 模型转换 | PyTorch → ONNX（ResNet / SegFormer / RRWNet / DINOv2 / EfficientNet-B3） |

## 核心工作

**1. 多模型推理引擎设计**
- 设计双引擎推理策略：C# ONNX Runtime 为主路径（进程内、毫秒级加载），Python 子进程为兜底后备；模型文件存在自动启用 ONNX 路径，缺失时透明回退，保证功能可用性。
- 将 7 种 PyTorch 深度学习模型（ResNet18/50、SegFormer、RRWNet、DINOv2-base、EfficientNet-B3+注意力、IterNet）通过 Python 脚本统一导出为 ONNX 格式，实现训练与部署解耦。

**2. 眼底多任务分析管线**
- **血管分割**：复现 Python 端 luma→z-score→CLAHE→gamma 预处理管线，2 类血管掩膜提取。
- **视盘/视杯分割**：SegFormer 3 类分割 + 形态学后处理（填洞/开运算/最大连通域），自动计算杯盘比（CDR）。
- **病变分割**：5 类病变（微动脉瘤/出血/硬性渗出/棉絮斑/水肿）分割，5 色调色板叠加可视化。
- **动静脉 A/V 分类**：RRWNet 递归精修网络，3 通道（动脉/静脉/血管）输出，32 倍数零填充对齐。
- **血管量化**：基于距离变换计算 6 项指标（血管密度、AVR 动静脉比、动静脉密度、弯曲度、分形维数、分支数）。
- **DR 分级**：ResNet 5 级分级（无 DR → 增殖期），概率柱状图展示。
- **多疾病筛查**：DINOv2-base ViT 8 类分类（正常/糖尿病/青光眼/白内障/黄斑变性/近视/高血压/其他）+ OcuNetV4 30 类细粒度分类。
- **批量报告**：文件夹级批量分析，输出 CSV/JSON/HTML 三件套结构化报告，25 列指标数据。

**3. 工程质量与容错**
- 全局异常三重兜底（AppDomain / TaskScheduler / Dispatcher）+ 原生崩溃捕获策略。
- 大模型（248MB）推理 OOM 防护：自动检测图像尺寸，超限缩放至最长边 1280 像素后推理，避免原生层 AccessViolation 导致进程静默闪退。
- C# ↔ Python 逐像素对拍验证，确保预处理/推理/后处理管线 100% 一致。
- 批量任务单图异常隔离：单张图失败不中断整批，记录错误行继续执行。

**4. UI/UX 设计**
- 自定义无边框窗口，左侧 8 页导航栏 + 右侧内容区布局。
- 配色方案：深色侧栏（#070B14）+ 浅色内容区（#F1F5F9）+ 蓝色强调色（#3B82F6）。
- 统一组件体系：PrimaryBtn / GhostBtn / Card / MetricCard 样式，原图 vs 结果对比视图，概率柱状图与指标卡片可视化。

## 项目成果

- 8 大功能模块全部接入 DI + ViewModel + UI，10/10 自动化测试通过。
- C# 原生 ONNX 推理路径零 Python 依赖，部署仅需 .NET 8 运行时 + ONNX 权重文件。
- 支持 7 种深度学习模型、涵盖分割（UNet/SegFormer/RRWNet）与分类（ResNet/DINOv2/EfficientNet）两大方向。
- 批量报告支持文件夹级一键分析，输出 CSV/JSON/HTML 三种格式，可直接用于临床筛查流程。

---

## 三百字左右版（推荐）

> **FundusSeg — 眼底影像多任务 AI 分析系统**
>
> 基于 WPF (.NET 8) + MVVM + 依赖注入架构的眼底医学影像智能分析桌面应用，集成血管分割、视盘/视杯分割（含 CDR 计算）、病变检测（5 类）、动静脉分类、血管量化（6 项指标）、DR 5 级分级、多疾病筛查（8/30 类）及批量结构化报告共 8 大模块，覆盖糖尿病视网膜病变筛查核心场景。
>
> 设计 C# 原生 ONNX Runtime 双引擎推理架构：主路径进程内推理、零 Python 依赖，Python 子进程兜底，模型缺失时透明回退；通过 Python 脚本将 7 种 PyTorch 模型（ResNet / SegFormer / RRWNet / DINOv2 / EfficientNet）统一导出 ONNX，实现训练与部署解耦。使用 OpenCvSharp 实现 CLAHE 预处理、形态学后处理、距离变换血管量化与分形维数计算等影像管线，C#↔Python 逐像素对拍验证 100% 一致。
>
> 工程上解决 248MB 大模型推理 OOM 致原生层崩溃问题（自动缩放 + 尺寸上限防护），并实现全局异常三重兜底、批量任务单图异常隔离。UI 采用自定义无边框窗口、8 页导航与 MetricCard 可视化，批量报告支持 CSV/JSON/HTML 三件套输出，可直接用于临床筛查流程。

---

## 简历精简版（适合一页纸简历）

> **FundusSeg — 眼底影像多任务 AI 分析系统**
>
> 基于 WPF (.NET 8) + MVVM + 依赖注入架构的眼底医学影像智能分析桌面应用。集成血管分割、视盘/视杯分割（CDR 计算）、病变检测（5 类）、动静脉分类、血管量化（6 项指标）、DR 5 级分级、多疾病筛查（8/30 类）及批量结构化报告共 8 大模块。
>
> - 设计 C# 原生 ONNX Runtime 双引擎推理架构（主路径零 Python 依赖，Python 子进程兜底），将 7 种 PyTorch 模型（ResNet/SegFormer/RRWNet/DINOv2/EfficientNet）统一导出为 ONNX 部署。
> - 使用 OpenCvSharp 实现 CLAHE 预处理、形态学后处理、距离变换血管量化、分形维数计算等医学影像处理管线，C#↔Python 逐像素对拍验证 100% 一致。
> - 解决 248MB 大模型推理 OOM 导致原生层崩溃问题（自动缩放 + 尺寸上限防护），实现全局异常三重兜底与批量任务单图异常隔离。
> - 设计自定义无边框窗口 UI 体系，深色/浅色混合主题 + 8 页导航 + MetricCard/概率柱状图可视化，批量报告输出 CSV/JSON/HTML 三件套。
