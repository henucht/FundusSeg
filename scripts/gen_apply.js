// FundusSeg 申请信息生成脚本
const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, Header, Footer, AlignmentType, HeadingLevel, PageNumber } = require("docx");

function heading(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { before: 360, after: 240 }, children: [new TextRun({ text, size: 32, bold: true, font: "Arial" })] });
}
function field(label, value) {
  return new Paragraph({ spacing: { after: 180, line: 360 }, children: [new TextRun({ text: label, size: 24, bold: true, font: "Arial" }), new TextRun({ text: value, size: 24, font: "Arial" })] });
}
function para(text) {
  return new Paragraph({ spacing: { after: 120, line: 360 }, children: [new TextRun({ text, size: 24, font: "Arial" })] });
}

const doc = new Document({
  styles: {
    default: { document: { run: { font: "Arial", size: 24 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 32, bold: true, font: "Arial" },
        paragraph: { spacing: { before: 360, after: 240 }, outlineLevel: 0 } },
    ]
  },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    headers: {
      default: new Header({
        children: [
          new Paragraph({
            alignment: AlignmentType.RIGHT,
            children: [new TextRun({ text: "FundusSeg 著作权登记申请信息", size: 18, color: "999999", font: "Arial" })]
          })
        ]
      })
    },
    footers: {
      default: new Footer({
        children: [
          new Paragraph({
            alignment: AlignmentType.CENTER,
            children: [
              new TextRun({ text: "第 ", size: 18, font: "Arial" }),
              new TextRun({ children: [PageNumber.CURRENT], size: 18, font: "Arial" }),
              new TextRun({ text: " 页", size: 18, font: "Arial" })
            ]
          })
        ]
      })
    },
    children: [
      heading("FundusSeg 眼底影像分析工具 著作权登记申请信息"),
      para(""),

      field("【软件全称】：", "FundusSeg 眼底影像分析工具"),
      field("【软件简称】：", "FundusSeg"),
      field("【版本号】：", "V2.0"),

      field("【开发的硬件环境】：", "Intel 或 AMD 64 位四核及以上 CPU，16GB 及以上内存，256GB 及以上固态硬盘"),
      field("【运行的硬件环境】：", "64 位处理器，内存 8GB 及以上，可用磁盘空间 5GB 及以上（需存储 ONNX 模型权重文件）"),

      field("【开发该软件的操作系统】：", "Windows 10 / Windows 11（64 位）"),
      field("【软件开发环境 / 开发工具】：", "Visual Studio 2022、JetBrains Rider、.NET SDK 8.0、Python 3.10（Miniconda / PyTorch 2.6 + CUDA 11.8）、ONNX Runtime 1.20、OpenCvSharp 4.10、Git"),
      field("【该软件的运行平台 / 操作系统】：", "Windows 10 版本 1903 及以上 / Windows 11（64 位），需安装 .NET Desktop Runtime 8.0"),
      field("【软件运行支撑环境 / 支持软件】：", "Microsoft .NET 8.0 桌面运行时、Microsoft Visual C++ 运行库（VC++ 2015-2022）；Python 3.10 + PyTorch 环境为可选依赖（C# 原生推理失败时兜底）"),

      field("【编程语言】：", "C#（WPF、ONNX Runtime 推理、OpenCvSharp 图像处理）、Python（PyTorch 模型训练/导出/兜底推理）、XAML（界面标记）"),
      field("【源程序量】：", "7,199（行，不含依赖、模型文件与构建产物；统计范围：.cs / .xaml / .py / .csproj，共 42 个源文件）"),

      field("【开发目的】：", "为眼科医学影像领域的研究者与临床医生提供一款桌面端 AI 辅助分析工具，集成深度学习驱动的眼底图像病灶检测、病变分级、疾病分析、血管分割与量化分析等核心功能，将复杂的 ONNX 模型推理与图像处理封装为简洁的图形界面操作，降低 AI 辅助眼科诊断的技术门槛。"),
      field("【开发日期】：", "2026-06-01 至 2026-07-18"),
      field("【面向领域 / 行业】：", "医学影像分析 / 眼科辅助诊断 / AI 医疗工具"),

      field("【软件的主要功能】：", "《FundusSeg 眼底影像分析工具》是一款面向眼科医学影像领域的 Windows 桌面 AI 辅助分析软件。软件以 C# WPF 构建用户界面，通过 Microsoft.ML.OnnxRuntime 原生调用深度学习模型进行眼底图像分析。"),
      para("主要功能包括："),
      para("（1）病灶分类：基于启发式图像处理算法，自动检测眼底图像中的微动脉瘤、出血、硬性渗出、软性渗出和新生血管等五类常见病变，以列表形式展示检出结果；"),
      para("（2）DR 分级：使用 seresnet50 深度卷积网络对眼底图像进行 5 级糖尿病视网膜病变自动分级（0=无 DR、1=轻度、2=中度、3=重度、4=增殖期 DR），输出分级标签与置信度；"),
      para("（3）疾病分析：使用 （EfficientNet-B3）模型进行 30 类眼底疾病的多标签筛查，包括青光眼、老年黄斑变性、白内障、视网膜脱离等，按概率降序展示；"),
      para("（4）视盘/视杯分割：对视盘和视杯进行语义分割，自动计算杯盘比（CDR），为青光眼风险评估提供定量参考；C# ONNX 推理优先，模型缺失时回退 Python 经典图像处理；"),
      para("（5）血管分割：提取眼底图像中的视网膜血管网络，生成二值掩膜，基于 RRWNet 模型的 blood_vessel 通道；"),
      para("（6）动静脉 A/V 分割：对视网膜血管进行动脉/静脉分类，使用 RRWNet 模型一次推理输出动脉（红色）、静脉（绿色）和血管三个通道的叠加可视化；"),
      para("（7）血管量化：对眼底血管进行多维度定量分析，计算血管密度、动静脉比（AVR）、弯曲度（tortuosity）、血管段数、分形维数（fractal dimension）和分支点数六项指标；"),
      para("（8）批量报告：对文件夹内所有眼底图像批量执行上述全部分析任务，生成 CSV 数据表、JSON 结构化数据和 HTML 网页报告三件套，异常指标以红色高亮标记。单张图失败不中断整体流程。"),

      field("【软件的技术特点选项】：", "应用软件"),
      field("【技术特点】：", "本软件基于 .NET 8 与 WPF 框架构建，采用 MVVM 架构模式，通过 CommunityToolkit.Mvvm 实现响应式数据绑定与命令系统，使用 Microsoft.Extensions.DependencyInjection 进行依赖注入管理，以 Serilog 框架记录运行日志。"),
      para("核心推理引擎以 C# Microsoft.ML.OnnxRuntime 原生调用 ONNX 模型（av.onnx / dr_grading.onnx / ）为主路径，图像预处理与后处理基于 OpenCvSharp 4.10 库，包含 RGB 转换、z-score 归一化、CLAHE 增强、gamma 校正、连通域分析、骨架细化（Zhang-Suen）、分形维数（box-counting）等完整视觉算法链。DR 分级与多病筛查使用 ImageSharp 进行图像解码与规格化。"),
      para("软件采用双引擎兜底架构：C# 原生推理为主（零 Python、零子进程、零网络请求），在模型缺失时自动回退 Python 子进程（torch + onnxruntime）确保功能可用。大模型（av.onnx 248MB）推理前对大图自动降采样至 1280px 防止原生 OOM 崩溃。"),

      field("【软件分类】：", "应用软件"),
      para(""),
      para("注：源程序量按作者源码（.cs / .xaml / .py / .csproj）统计，已排除 NuGet 依赖包、Python 第三方库、ONNX 模型权重文件（.onnx / .pth，约 500MB）及编译构建产物。"),
    ]
  }]
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync("E:/软著/FundusSeg_申请信息.docx", buf);
  console.log("OK: FundusSeg_申请信息.docx");
});
