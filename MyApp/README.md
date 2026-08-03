# FundusSeg — 眼底图像分割与病变分级辅助工具

一个面向**医学影像（眼底方向）**的 Windows 桌面工具。WPF 做界面与交互，
Python 做图像处理与模型推理，两层用「子进程 + 逐行 JSON 进度」桥接。

> 设计原则：重活（读图、分割、渲染预览、分级推理）全交给 Python，C# 只负责界面和调度。
> 你的 PyTorch / torchvision 生态原样复用，无需搬进 C#。

---

## 模块一：分割（Segmentation）

| 任务 | 说明 | 输出 |
|------|------|------|
| `disc`   视盘 | 检测视盘边界 | 掩膜 + 叠加预览 |
| `cup`    视杯 | 检测视杯区域 | 掩膜 + 叠加预览 |
| `vessel` 血管 | 提取血管树 | 掩膜 + 叠加预览 |
| `lesion` 病变 | 出血 / 渗出（占位）| 掩膜 + 叠加预览 |

**CDR 杯盘比**：选择「视盘」或「视杯」任务时，工具自动算出杯盘比
（等效直径比 = √杯像素 / √盘像素），这是青光眼筛查的关键临床指标，界面直接显示。

---

## 模块二：病变分级（DR 5 级）

基于开源 **ResNet50-APTOS** 权重，对单张眼底彩图做糖尿病视网膜病变分级，
输出 5 类概率 + 预测等级 + 置信度：

| 等级 | 含义 |
|------|------|
| 0 | 无 DR（No DR）|
| 1 | 轻度（Mild）|
| 2 | 中度（Moderate）|
| 3 | 重度（Severe）|
| 4 | 增殖期（Proliferative DR）|

这是眼底领域论文最常用的「病变多分类」任务，开源权重充足（见下）。

### 开源权重（真实推理用，二选一）

1. **`sakshamkr1/ResNet50-APTOS-DR`**（CC-BY-NC，文档最完整）
   ```bash
   git clone https://huggingface.co/sakshamkr1/ResNet50-APTOS-DR
   # 把其中的 .pt 权重放到 python/weights/ 即可（或界面里手动选）
   ```
2. **`ClementP/FundusDRGrading` 系列**（MIT，含 APTOS/EyePACS/DDR/IDRiD 训练的多个模型）
   ```bash
   # https://huggingface.co/ClementP  选 resnet18 等权重下载
   ```

> 把权重放进 `python/weights/` 后，界面「模型权重」留空即可自动加载；
> 也可在界面里手动指向 `.pt/.pth` 文件。
> 若未提供权重，工具自动回退到**占位模式**（用确定性启发式给可复现的 5 类概率，
> 仅用于验证界面与流程，**无临床意义**）。

---

## 目录结构

```
MyApp/                WPF 前端（C# / .NET 8）
  App.xaml.cs         DI 容器 + 日志 + Python 路径装配
  MainWindow.xaml     界面（Tab：分割 / 病变分级）
  ViewModels/          MVVM 视图模型（源生成器）
  Services/            Python 子进程桥接服务（分割 + 分级）
  Models/              进度 / 结果 JSON 模型
python/                Python 后端
  infer.py            分割推理脚本（占位用传统算法，留好模型接入点）
  classify_dr.py       DR 分级推理脚本（真实 ResNet50 + 占位回退）
  _make_test_fundus.py合成眼底图，用于无数据本地验证
  requirements.txt    依赖
  weights/            存放下载的开源权重（自建，git 忽略）
```

## 本地验证（分割，无需深度学习模型，1 分钟跑通）

```bash
cd python
pip install -r requirements.txt
python _make_test_fundus.py          # 生成 test_fundus.png（合成眼底图）
python infer.py --input test_fundus.png --output seg_output --task disc
```

`seg_output/` 里生成 `mask_disc.png`、`preview_overlay_disc.png`，
stdout 打印逐行进度，最后一行 `done` 含 CDR。

## 本地验证（病变分级，无需权重也能跑通）

```bash
cd python
python classify_dr.py --input test_fundus.png --device cpu
```

未提供权重时输出 `mode: placeholder` 的 5 类概率，验证桥接与界面正常；
下载权重放进 `python/weights/` 后重跑即显示 `mode: real` 的真实分级。

## 前端运行（Windows + Visual Studio / dotnet）

打开 `MyApp/MyApp.csproj` 按 F5。切换「分割」「病变分级」两个标签页分别使用。
> `App.xaml.cs` 里 `pythonExe` 默认是 `python`（取 PATH）。
> 用 conda 虚拟环境时，改成该环境的 `python.exe` 绝对路径即可。

## 接入你的真实模型

- **分割**：打开 `python/infer.py` 的 `run_segmentation()`，把占位传统算法换成
  MONAI 2D U-Net 或 nnU-Net 2D 推理，前端/桥接/预览/CDR 一行都不用动。
- **分级**：下载上面任一开源权重放进 `python/weights/`，`classify_dr.py` 已写好
  `torch.load` 加载 + 224 归一化 + softmax 的完整真实推理路径，无需改代码。

常用库：`fo-dicom`（DICOM）、`SimpleITK`/`nibabel`（NIfTI）、
`OpenCvSharp`/`ImageSharp`（图像处理）、`LiveCharts`（指标曲线）、
3D/MPR 体渲染用 `VTK`/`ActiViz.NET`。

## 常见数据集目录约定

工具按文件扩展名递归收集图片，可直接把 DRIVE / REFUGE / IDRID 数据集文件夹
作为 `--input` 传入做批量推理。整理标准见 `E:\FundusSeg\README.md`。
