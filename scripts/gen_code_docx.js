// FundusSeg 代码 Word 文档生成脚本
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun,
  Header, Footer, AlignmentType, HeadingLevel,
  PageNumber, PageBreak, BorderStyle, ShadingType
} = require("docx");

const projectRoot = "E:\\FundusSeg";
const outputFile = "E:\\软著\\FundusSeg_代码.docx";

const extensions = [".cs", ".xaml", ".py", ".csproj"];
const excludeDirs = new Set(["obj", "bin", ".git", ".workbuddy", "__pycache__", "_converted",
  "node_modules", "outputs", "assets", "scripts", "logs", "MyApp.BatchRepro", "MyApp.AvRepro", "_previews"]);

// 收集文件
function collectFiles(dir) {
  const results = [];
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  for (const e of entries) {
    if (e.name.startsWith(".") || excludeDirs.has(e.name)) continue;
    const full = path.join(dir, e.name);
    if (e.isDirectory()) {
      results.push(...collectFiles(full));
    } else if (extensions.includes(path.extname(e.name).toLowerCase())) {
      results.push(full);
    }
  }
  return results;
}

const files = collectFiles(projectRoot).sort();
console.log(`Found ${files.length} source files`);

const C = [];

// ============ 封面 ============
C.push(new Paragraph({ spacing: { before: 3000 } }));
C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
  children: [new TextRun({ text: "源代码文档", size: 48, bold: true, font: "Arial" })] }));
C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 },
  children: [new TextRun({ text: "FundusSeg \u773C\u5E95\u5F71\u50CF\u5206\u6790\u5DE5\u5177", size: 36, bold: true, font: "Arial" })] }));
C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 400 },
  children: [new TextRun({ text: "V2.0", size: 28, font: "Arial" })] }));
C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 },
  children: [new TextRun({ text: `共 ${files.length} 个源文件`, size: 22, color: "666666", font: "Arial" })] }));

// ============ 文件清单页 ============
C.push(new Paragraph({ children: [new PageBreak()] }));
C.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: "一、项目目录结构", font: "Arial" })] }));

// 目录树
const treeLines = [
  "FundusSeg/",
  "\u2502",
  "\u251C\u2500\u2500 MyApp/                          WPF \u684C\u9762\u5E94\u7528\u4E3B\u9879\u76EE",
  "\u2502   \u251C\u2500\u2500 Assets/                     \u5E94\u7528\u56FE\u6807\u8D44\u6E90\uff08icon.ico / icon_256.png\uff09",
  "\u2502   \u251C\u2500\u2500 Converters/                 WPF \u503C\u8F6C\u6362\u5668",
  "\u2502   \u2502   \u251C\u2500\u2500 PathToFileNameConverter.cs   \u8DEF\u5F84\u2192\u6587\u4EF6\u540D\u8F6C\u6362",
  "\u2502   \u2502   \u2514\u2500\u2500 StringEqualsConverter.cs       \u5B57\u7B26\u4E32\u7B49\u4E8E\u5224\u65AD\uff08\u5355\u9009\u6309\u94AE\uff09",
  "\u2502   \u251C\u2500\u2500 Models/                     \u6570\u636E\u6A21\u578B",
  "\u2502   \u2502   \u251C\u2500\u2500 BatchReport.cs              \u6279\u91CF\u62A5\u544A\u6A21\u578B",
  "\u2502   \u2502   \u251C\u2500\u2500 DrGradeResult.cs            DR\u5206\u7EA7\u7ED3\u679C\u6A21\u578B",
  "\u2502   \u2502   \u251C\u2500\u2500 GradeBarItem.cs             \u5206\u7EA7\u53EF\u89C6\u5316\u6761\u6A21\u578B",
  "\u2502   \u2502   \u251C\u2500\u2500 InferenceProgress.cs        \u63A8\u7406\u8FDB\u5EA6\u6A21\u578B",
  "\u2502   \u2502   \u251C\u2500\u2500 LesionItem.cs               \u75C5\u7076\u68C0\u51FA\u9879\u6A21\u578B",
  "\u2502   \u2502   \u251C\u2500\u2500 MultiDiseaseResult.cs       \u591A\u75C5\u7B5B\u67E5\u7ED3\u679C\u6A21\u578B",
  "\u2502   \u2502   \u2514\u2500\u2500 ReportFileItem.cs            \u62A5\u544A\u6587\u4EF6\u9879\u6A21\u578B",
  "\u2502   \u251C\u2500\u2500 Services/                   \u4E1A\u52A1\u670D\u52A1\u5C42\uff08ONNX\u63A8\u7406/Python\u515C\u5E95\uff09",
  "\u2502   \u2502   \u251C\u2500\u2500 DrGradingService.cs         DR\u5206\u7EA7 Python \u540E\u7AEF\u670D\u52A1",
  "\u2502   \u2502   \u251C\u2500\u2500 HeuristicLesionService.cs    \u75C5\u7076\u542F\u53D1\u5F0F\u68C0\u6D4B\u670D\u52A1",
  "\u2502   \u2502   \u251C\u2500\u2500 OnnxAVSegService.cs         \u52A8\u9759\u8109 A/V \u5206\u5272\u670D\u52A1",
  "\u2502   \u2502   \u251C\u2500\u2500 OnnxBatchReportService.cs    \u6279\u91CF\u62A5\u544A\u7F16\u6392\u670D\u52A1",
  "\u2502   \u2502   \u251C\u2500\u2500 OnnxDiscCupSegService.cs     \u89C6\u76D8/\u89C6\u676F\u5206\u5272\u670D\u52A1",
  "\u2502   \u2502   \u251C\u2500\u2500 OnnxDrGradingService.cs      DR\u5206\u7EA7 C#\u539F\u751F ONNX \u670D\u52A1",
  "\u2502   \u2502   \u251C\u2500\u2500 OnnxLesionSegService.cs      \u75C5\u7076\u5206\u5272\u670D\u52A1",
  "\u2502   \u2502   \u251C\u2500\u2500 OnnxMultiDiseaseService.cs   \u591A\u75C5\u7B5B\u67E5\u670D\u52A1",
  "\u2502   \u2502   \u251C\u2500\u2500 OnnxVesselQuantService.cs    \u8840\u7BA1\u91CF\u5316\u670D\u52A1",
  "\u2502   \u2502   \u251C\u2500\u2500 OnnxVesselSegService.cs      \u8840\u7BA1\u5206\u5272\u670D\u52A1",
  "\u2502   \u2502   \u251C\u2500\u2500 PythonClassificationService.cs  Python\u5206\u7C7B\u540E\u7AEF\u901A\u7528\u670D\u52A1",
  "\u2502   \u2502   \u2514\u2500\u2500 PythonInferenceService.cs      Python\u5206\u5272\u540E\u7AEF\u901A\u7528\u670D\u52A1",
  "\u2502   \u251C\u2500\u2500 ViewModels/                 \u89C6\u56FE\u6A21\u578B\uff08MVVM\uff09",
  "\u2502   \u2502   \u2514\u2500\u2500 MainViewModel.cs              \u4E3B\u89C6\u56FE\u6A21\u578B\uff08\u5168\u90E8 UI \u903B\u8F91\uff09",
  "\u2502   \u251C\u2500\u2500 App.xaml                     \u5E94\u7528\u8D44\u6E90\u5B9A\u4E49",
  "\u2502   \u251C\u2500\u2500 App.xaml.cs                   \u5E94\u7528\u542F\u52A8/\u5F02\u5E38\u6355\u83B7/DI\u5BB9\u5668",
  "\u2502   \u251C\u2500\u2500 MainWindow.xaml               \u4E3B\u7A97\u53E3\u5E03\u5C40\uff08\u6807\u9898\u680F+\u4FA7\u8FB9\u680F+8\u9875\uff09",
  "\u2502   \u251C\u2500\u2500 MainWindow.xaml.cs             \u4E3B\u7A97\u53E3\u4E8B\u4EF6\u5904\u7406",
  "\u2502   \u2514\u2500\u2500 MyApp.csproj                  \u9879\u76EE\u914D\u7F6E\uff08.NET 8 WPF\uff09",
  "\u2502",
  "\u251C\u2500\u2500 MyApp.TestCli/                \u547D\u4EE4\u884C\u5168\u529F\u80FD\u6D4B\u8BD5\u5DE5\u7A0B",
  "\u2502   \u251C\u2500\u2500 Program.cs                    \u6D4B\u8BD5\u5165\u53E3\uff0810\u9879\u5168\u8986\u76D6\uff09",
  "\u2502   \u2514\u2500\u2500 MyApp.TestCli.csproj           \u6D4B\u8BD5\u5DE5\u7A0B\u914D\u7F6E",
  "\u2502",
  "\u251C\u2500\u2500 VesselSeg-Pytorch-master/      \u8840\u7BA1\u5206\u5272\u8BAD\u7EC3\u4EE3\u7801\uff08PyTorch\uff09",
  "\u2502   \u251C\u2500\u2500 lib/                          \u6838\u5FC3\u5E93\uff08\u6570\u636E\u96C6/\u635F\u5931/\u6307\u6807/\u9884\u5904\u7406\uff09",
  "\u2502   \u251C\u2500\u2500 models/                       \u6A21\u578B\u5B9A\u4E49\uff08UNet/DenseUnet/IterMiU-Net\uff09",
  "\u2502   \u251C\u2500\u2500 prepare_dataset/              \u6570\u636E\u96C6\u9884\u5904\u7406\uff08DRIVE/CHASE/STARE\uff09",
  "\u2502   \u251C\u2500\u2500 tools/                        \u53EF\u89C6\u5316\u4E0E\u5206\u6790\u5DE5\u5177",
  "\u2502   \u251C\u2500\u2500 train.py                      \u8BAD\u7EC3\u5165\u53E3",
  "\u2502   \u251C\u2500\u2500 test.py                       \u6D4B\u8BD5\u5165\u53E3",
  "\u2502   \u2514\u2500\u2500 config.py / function.py         \u914D\u7F6E\u4E0E\u8F85\u52A9\u51FD\u6570",
  "\u2502",
  "\u251C\u2500\u2500 _rrwnet_src/                   RRWNet \u52A8\u9759\u8109\u5206\u7C7B\u8BAD\u7EC3\u4EE3\u7801\uff08PyTorch\uff09",
  "\u2502   \u251C\u2500\u2500 data_processing/              \u6570\u636E\u9884\u5904\u7406\u4E0E\u5206\u5E03\u5206\u6790",
  "\u2502   \u251C\u2500\u2500 eval/                         \u8BC4\u4F30\u4E0E\u663E\u8457\u6027\u68C0\u9A8C",
  "\u2502   \u251C\u2500\u2500 train/                        \u8BAD\u7EC3\u6D41\u7A0B\uFF08\u6A21\u578B/\u635F\u5931/\u8F6C\u6362\uff09",
  "\u2502   \u251C\u2500\u2500 model.py                      \u6A21\u578B\u5B9A\u4E49",
  "\u2502   \u251C\u2500\u2500 preprocessing.py              \u9884\u5904\u7406\u7BA1\u7EBF",
  "\u2502   \u2514\u2500\u2500 utils.py                      \u5DE5\u5177\u51FD\u6570",
  "\u2502",
  "\u2514\u2500\u2500 python/                        Python \u8F85\u52A9\u811A\u672C",
  "    \u251C\u2500\u2500 infer.py                        \u901A\u7528\u5206\u5272\u63A8\u7406\u540E\u7AEF\uff08\u53EF\u5355\u72EC\u8C03\u7528\uff09",
  "    \u251C\u2500\u2500 classify_dr.py                  DR\u5206\u7EA7\u63A8\u7406",
  "    \u251C\u2500\u2500 convert_*.py                     ONNX\u6A21\u578B\u5BFC\u51FA\u811A\u672C\uFF083\u4E2A\uff09",
  "    \u251C\u2500\u2500 _batch_report.py                 \u6279\u91CF\u62A5\u544A Python\u9A8C\u8BC1\u811A\u672C",
  "    \u251C\u2500\u2500 _vessel_quant.py                 \u8840\u7BA1\u91CF\u5316 Python\u9A8C\u8BC1\u811A\u672C",
  "    \u251C\u2500\u2500 _av_parity_real.py               A/V\u5206\u5272 C#-Python\u5BF9\u62CD\u9A8C\u8BC1",
  "    \u2514\u2500\u2500 _chunk_dl_av.py                  \u591A\u7EBF\u7A0B\u5206\u5757\u4E0B\u8F7D",
];

for (const line of treeLines) {
  C.push(new Paragraph({ spacing: { after: 0, line: 260 },
    children: [new TextRun({ text: line, size: 16, font: "Courier New" })] }));
}

// ============ 二、模块说明 ============
C.push(new Paragraph({ children: [new PageBreak()] }));
C.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: "二、模块说明", font: "Arial" })] }));

function modulePara(text) { return new Paragraph({ spacing: { after: 60, line: 320 }, children: [new TextRun({ text, size: 20, font: "Arial" })] }); }
function moduleTitle(text) { return new Paragraph({ spacing: { before: 120, after: 40 }, children: [new TextRun({ text, size: 22, bold: true, font: "Arial" })] }); }

C.push(moduleTitle("1. MyApp/ — WPF 桌面应用主项目"));
C.push(modulePara("FundusSeg 的核心用户界面工程，基于 .NET 8 WPF 框架构建，采用 MVVM 架构模式。包含 29 个源文件，涵盖界面布局（XAML）、视图逻辑（ViewModel）、业务服务（Services）和数据模型（Models）。"));
C.push(modulePara("\u2022 Assets/ — 应用图标资源文件（icon.ico 多尺寸图标、icon_256.png 高清预览），编译时作为 Resource 嵌入可执行文件。"));
C.push(modulePara("\u2022 Converters/ — WPF 值转换器。PathToFileNameConverter 将完整文件路径转换为文件名显示；StringEqualsConverter 用于单选按钮的双向绑定判断。"));
C.push(modulePara("\u2022 Models/ — 数据模型定义，不含业务逻辑。包括 DR 分级结果（DrGradeResult）、病灶检出项（LesionItem）、多病筛查结果（MultiDiseaseResult）、批量报告行（BatchRow/ReportFileItem）、推理进度（InferenceProgress）等。"));
C.push(modulePara("\u2022 Services/ — 核心业务服务层，共 12 个 Service 类。Onnx* 前缀的为 C# 原生 ONNX Runtime 推理服务；HeuristicLesionService 为经典图像处理病灶检测；DrGradingService/PythonInferenceService/PythonClassificationService 为 Python 子进程后端兜底服务。"));
C.push(modulePara("\u2022 ViewModels/ — 视图模型层。MainViewModel.cs 为整个应用的核心 ViewModel（约 800 行），管理全部 8 个功能页的状态、命令和数据绑定。"));
C.push(modulePara("\u2022 App.xaml/App.xaml.cs — 应用入口，负责注册全局资源样式、构建 DI 容器、配置 Serilog 日志、挂载全局异常捕获（Dispatcher/AppDomain/TaskScheduler 三层兜底）。"));
C.push(modulePara("\u2022 MainWindow.xaml/MainWindow.xaml.cs — 主窗口定义，包含自绘标题栏（WindowStyle=None）、左侧 8 页导航 TabControl、右侧内容区布局、菜单栏事件处理（文件/编辑/查看/帮助/关于）。"));
C.push(modulePara("\u2022 MyApp.csproj — 项目配置文件，声明 .NET 8 Windows WPF 目标框架、NuGet 依赖包（CommunityToolkit.Mvvm/Serilog/Microsoft.ML.OnnxRuntime/OpenCvSharp4/ImageSharp）、嵌入资源图标等。"));

C.push(moduleTitle("2. MyApp.TestCli/ — 命令行全功能测试工程"));
C.push(modulePara("独立的控制台测试项目，引用 MyApp 项目，使用与 WPF 应用完全相同的 DI 容器配置和服务注册。覆盖全部 10 项功能测试：UI 命令可用性、病灶分类、DR 分级、多病筛查、血管分割、A/V 分割、血管量化、批量报告、视盘/视杯分割、病灶分割。用于每次代码变更后快速验证各服务是否正常，无需启动 WPF GUI。"));

C.push(moduleTitle("3. VesselSeg-Pytorch-master/ — 血管分割训练代码"));
C.push(modulePara("基于 PyTorch 的视网膜血管分割研究代码库，包含 IterMiU-Net、DenseUNet、LadderNet、UNet 等多模型实现。用于训练和评估血管分割模型，模型导出为 ONNX 格式后供 C# 推理服务调用。"));
C.push(modulePara("\u2022 lib/ — 核心库：数据加载（dataset.py/datasetV2.py）、损失函数（loss.py/loss_lab.py）、评估指标（metrics.py）、预处理（pre_processing.py）、可视化（visualize.py）。"));
C.push(modulePara("\u2022 models/ — 模型定义：IterMiU-Net（IterMiU_Net.py）、DenseUNet（DenseUnet.py）、LadderNet（LadderNet.py）、UNet 族（UNetFamily.py）+ 注意力模块（nn/attention.py）。"));
C.push(modulePara("\u2022 prepare_dataset/ — 数据集预处理脚本（DRIVE/CHASE_DB1/STARE 三个公开眼底血管数据集）。"));
C.push(modulePara("\u2022 train.py / test.py — 训练与测试入口脚本。"));

C.push(moduleTitle("4. _rrwnet_src/ — 动静脉分类训练代码"));
C.push(modulePara("基于 PyTorch 的 RRWNet（Retinal Rods and Wide Net）动静脉分类研究代码库，使用 RITE 数据集训练。训练好的模型权重（av.onnx，248MB）为 C# 端动静脉 A/V 分割和血管量化的核心模型。"));
C.push(modulePara("\u2022 data_processing/ — RITE 数据集预处理与标注分发分析。"));
C.push(modulePara("\u2022 eval/ — 模型评估、topology 指标、效率分析、显著性检验。"));
C.push(modulePara("\u2022 train/ — 训练流程、模型工厂、RAV 损失函数、数据增强变换。"));
C.push(modulePara("\u2022 model.py — RRWNet 网络结构定义。"));
C.push(modulePara("\u2022 preprocessing.py — 眼底图像预处理管线（maskless 高通增强/z-score/CLAHE/gamma）。"));

C.push(moduleTitle("5. python/ — Python 辅助脚本与后端"));
C.push(modulePara("独立 Python 脚本集合，提供 ONNX 模型导出、推理后端兜底、C#-Python 精度对拍验证与批量下载等辅助功能。"));
C.push(modulePara("\u2022 infer.py — 通用分割推理后端（约 500 行），支持 vessel/av/disc/cup/lesion 五类任务。通过 argparse 接收参数，以 JSON stdout 输出进度与结果。C# 端在模型缺失时通过 PythonInferenceService 启动此脚本兜底。"));
C.push(modulePara("\u2022 classify_dr.py — DR 分级独立推理脚本，支持自定义权重和设备。"));
C.push(modulePara("\u2022 convert_av_to_onnx.py — 将 RRWNet PyTorch 权重导出为 av.onnx（固定 iterations=5，输入 32 倍数对齐）。"));
C.push(modulePara("\u2022 convert_disccup_to_onnx.py / convert_lesion_to_onnx.py — 分别导出视盘/视杯和病灶分割 ONNX 模型（需在有网 GPU 机器上运行）。"));
C.push(modulePara("\u2022 convert_ocunet.py / convert_to_onnx.py — OcuNetV4 和血管分割模型 ONNX 导出。"));
C.push(modulePara("\u2022 _batch_report.py / _vessel_quant.py — 批量报告和血管量化的 Python 参考实现，用于与 C# 版本逐行对拍验证。"));
C.push(modulePara("\u2022 _av_parity_real.py / _verify_av.py / compare_vessel.py — C#-Python 像素级精度对拍与验证脚本。"));
C.push(modulePara("\u2022 _chunk_dl_av.py — GitHub Release 大文件多线程分块下载脚本（突破限速）。"));

// ============ 三、文件清单（简化） ============
C.push(new Paragraph({ children: [new PageBreak()] }));
C.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: "\u4E09\u3001\u6587\u4EF6\u6E05\u5355", font: "Arial" })] }));
C.push(new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: `共 ${files.length} 个源文件`, size: 20, color: "666666", font: "Arial" })] }));
for (const f of files) {
  const rel = path.relative(projectRoot, f);
  C.push(new Paragraph({ spacing: { after: 40 },
    children: [new TextRun({ text: rel, size: 18, font: "Arial" })] }));
}

// ============ 代码正文 ============
let fileIdx = 0;
for (const f of files) {
  fileIdx++;
  process.stdout.write(`\r[${fileIdx}/${files.length}] ${path.relative(projectRoot, f)}`);

  let content;
  try {
    content = fs.readFileSync(f, "utf-8");
  } catch {
    try {
      content = fs.readFileSync(f, "latin1");
    } catch {
      content = "[无法读取此文件]";
    }
  }

  const rel = path.relative(projectRoot, f);
  const lines = content.split("\n");

  // 文件标题页
  C.push(new Paragraph({ children: [new PageBreak()] }));
  C.push(new Paragraph({
    heading: HeadingLevel.HEADING_1,
    children: [new TextRun({ text: rel, font: "Arial" })]
  }));
  C.push(new Paragraph({ spacing: { after: 60 },
    children: [new TextRun({ text: `路径: ${f}`, size: 18, color: "999999", font: "Arial" })] }));
  C.push(new Paragraph({ spacing: { after: 120 },
    children: [new TextRun({ text: `行数: ${lines.length}  |  大小: ${content.length} 字符`, size: 18, color: "999999", font: "Arial" })] }));

  // 代码内容（带行号，Courier New 等宽字体）
  // 每行作为一个 Paragraph
  const maxLineDigits = String(lines.length).length;
  for (let i = 0; i < lines.length; i++) {
    const lineNum = String(i + 1).padStart(maxLineDigits, " ");
    let lineText = lines[i].replace(/\t/g, "    ").replace(/\r/g, "");
    // 截断过长行
    if (lineText.length > 180) lineText = lineText.substring(0, 177) + "...";
    if (lineText === "") lineText = " ";

    C.push(new Paragraph({
      spacing: { after: 0, line: 240 },
      children: [
        new TextRun({ text: lineNum + "  ", size: 14, color: "999999", font: "Courier New" }),
        new TextRun({ text: lineText, size: 14, font: "Courier New" }),
      ]
    }));
  }
}

process.stdout.write("\n");

// Build doc
const doc = new Document({
  styles: {
    default: { document: { run: { font: "Arial", size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, font: "Arial" },
        paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 0 } },
    ]
  },
  sections: [{
    properties: {
      page: {
        size: { width: 15840, height: 12240 },
        margin: { top: 1080, right: 1080, bottom: 1080, left: 1080 }
      }
    },
    headers: {
      default: new Header({ children: [
        new Paragraph({ alignment: AlignmentType.RIGHT, children: [
          new TextRun({ text: "FundusSeg \u6E90\u4EE3\u7801\u6587\u6863 V2.0", size: 16, color: "999999", font: "Arial" })
        ]})
      ]})
    },
    footers: {
      default: new Footer({ children: [
        new Paragraph({ alignment: AlignmentType.CENTER, children: [
          new TextRun({ text: "\u7B2C ", size: 16, font: "Arial" }),
          new TextRun({ children: [PageNumber.CURRENT], size: 16, font: "Arial" }),
          new TextRun({ text: " \u9875", size: 16, font: "Arial" })
        ]})
      ]})
    },
    children: C
  }]
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync(outputFile, buf);
  console.log(`OK: FundusSeg_代码.docx (${(buf.length / 1024).toFixed(0)} KB)`);
});
