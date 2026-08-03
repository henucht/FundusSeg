// FundusSeg 详细操作手册生成脚本
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun,
  Header, Footer, AlignmentType, HeadingLevel,
  PageNumber, PageBreak, TableOfContents, LevelFormat,
  BorderStyle, ShadingType
} = require("docx");

function para(text) {
  return new Paragraph({ spacing: { after: 120, line: 360 }, children: [new TextRun({ text, size: 22, font: "Arial" })] });
}
function boldPara(text) {
  return new Paragraph({ spacing: { after: 120, line: 360 }, children: [new TextRun({ text, size: 22, bold: true, font: "Arial" })] });
}
function imgPlaceholder(title, ...descs) {
  return [
    new Paragraph({
      spacing: { before: 160, after: 60 },
      children: [
        new TextRun({ text: "[" + title + "]", size: 22, bold: true, color: "1E293B", font: "Arial" }),
      ]
    }),
    ...descs.map(d => new Paragraph({
      spacing: { after: 40, before: 0 },
      indent: { left: 360 },
      children: [new TextRun({ text: d, size: 20, color: "475569", font: "Arial" })]
    })),
    new Paragraph({ spacing: { after: 80 } }),
  ];
}

function pushImg(title, ...descs) {
  C.push(...imgPlaceholder(title, ...descs));
}
function bullet(text) {
  return new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 60 }, children: [new TextRun({ text, size: 22, font: "Arial" })] });
}
function subBullet(text) {
  return new Paragraph({ numbering: { reference: "bullets", level: 1 }, spacing: { after: 40 }, children: [new TextRun({ text, size: 21, font: "Arial" })] });
}
function heading(level, text) {
  return new Paragraph({ heading: level, children: [new TextRun({ text, font: "Arial" })] });
}

const C = [];

// ============ 封面 ============
C.push(new Paragraph({ spacing: { before: 3000 } }));
C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new TextRun({ text: "操作说明书", size: 48, bold: true, font: "Arial" })] }));
C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 }, children: [new TextRun({ text: "FundusSeg \u773C\u5E95\u5F71\u50CF\u5206\u6790\u5DE5\u5177", size: 36, bold: true, font: "Arial" })] }));
C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 400 }, children: [new TextRun({ text: "眼底多任务 AI 分割与分析工具", size: 26, color: "666666", font: "Arial" })] }));
C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 }, children: [new TextRun({ text: "V2.0", size: 28, font: "Arial" })] }));

// ============ 目录 ============
C.push(new TableOfContents("目  录", { hyperlink: true, headingStyleRange: "1-3" }));
C.push(new Paragraph({ children: [new PageBreak()] }));

// ============ 一、系统概述说明 ============
C.push(heading(HeadingLevel.HEADING_1, "一、系统概述说明"));

C.push(boldPara("1.1 产品定位"));
C.push(para("FundusSeg 眼底影像分析工具是一款面向眼科医学影像领域的 Windows 桌面 AI 辅助分析软件。软件将深度学习驱动的眼底图像分割、分类与量化分析功能整合为统一的图形界面，支持科研人员和临床医生在没有 GPU 的普通计算机上快速完成眼底图像的自动化分析。所有推理均在本地 CPU 上完成，无需网络连接，无需云端 API，确保患者数据的隐私与安全。"));

C.push(boldPara("1.2 核心能力"));
C.push(para("软件集成了八大核心分析模块，覆盖眼底图像处理的主要临床与科研需求："));
C.push(bullet("病灶分类：基于启发式图像处理算法，自动检测 5 类常见眼底病变（微动脉瘤、出血、硬性渗出、软性渗出、新生血管）。"));
C.push(bullet("DR 分级：使用 CNN 深度卷积网络 CNN 深度卷积网络，进行 5 级糖尿病视网膜病变自动分级（0 至 4 级）。"));
C.push(bullet("疾病筛查：使用 多标签分类网络（EfficientNet 架构）模型，对 多类眼底疾病进行多标签筛查。"));
C.push(bullet("视盘/视杯分割：语义分割视盘与视杯区域，自动计算杯盘比（CDR）。"));
C.push(bullet("血管分割：提取视网膜血管网络，生成二值血管掩膜。"));
C.push(bullet("动静脉 A/V 分割：对血管进行动脉与静脉分类，输出分离掩膜与叠加可视化。"));
C.push(bullet("血管量化：多维度定量分析，输出血管密度、AVR、弯曲度、分形维数、分支点数等指标。"));
C.push(bullet("批量报告：对文件夹内所有图像批量执行上述分析，生成 CSV / JSON / HTML 结构化报告。"));

C.push(boldPara("1.3 运行环境"));
C.push(bullet("操作系统：Windows 10 版本 1903 及以上 / Windows 11（64 位）。"));
C.push(bullet("运行时：Microsoft .NET Desktop Runtime 及以上。"));
C.push(bullet("可选环境：Python 3.10 + PyTorch（仅在 ONNX 模型缺失时作为兜底推理；绝大多数功能由 C# 原生 ONNX Runtime 驱动）。"));
C.push(bullet("内存：建议 8GB 及以上（因 动静脉分割模型文件 模型约 较大，加载后内存占用较高）。"));
C.push(bullet("磁盘：需约 5GB 可用空间（含 ONNX 模型权重文件及分析输出）。"));

C.push(boldPara("1.4 支持的图像格式"));
C.push(para("本软件支持以下常见图像格式作为输入："));
C.push(bullet("PNG（.png）——推荐格式，无损压缩。"));
C.push(bullet("JPEG（.jpg / .jpeg）——广泛兼容。"));
C.push(bullet("TIFF（.tif / .tiff）——医学影像常用。"));
C.push(bullet("BMP（.bmp）——Windows 位图。"));
C.push(bullet("PPM（.ppm）——便携像素图。"));
C.push(para("建议输入图像为彩色眼底照片，分辨率在 标准尺寸 至 4096x4096 之间。对于超大幅图像（最长边 > 合理尺寸），软件会自动在推理前进行降采样以防止内存溢出。"));

// ============ 二、系统功能布局图 ============
C.push(heading(HeadingLevel.HEADING_1, "二、系统功能布局图"));

C.push(boldPara("2.1 主界面结构"));
C.push(para("软件主界面采用左侧导航栏 + 右侧内容区的经典布局，整体配色为深色侧栏（#070B14）搭配浅色内容区（#F1F5F9），蓝色（#3B82F6）作为操作强调色。"));
C.push(para("标题栏（顶部）：采用自绘无边框设计（WindowStyle=None），左侧展示 FundusSeg 品牌图标与名称，右侧提供菜单栏（文件、编辑、查看、帮助）与窗口控制按钮（最小化、最大化、关闭）。"));
C.push(para("侧边栏（左侧，宽约 220px）：顶部显示品牌图标与软件名称，下方排列八个导航选项卡，每个选项卡附带一个蓝色线性图标。当前选中选项卡高亮显示。"));
C.push(para("内容区（右侧）：根据所选选项卡动态切换为对应功能页面。每个功能页面采用左侧操作面板 + 右侧预览区域的布局，左侧面板包含图像选择控件和启动按钮，右侧显示原图与/或分析结果。"));

C.push(boldPara("2.2 八页导航"));
C.push(para("侧边栏从上到下依次为以下八个功能页面："));
C.push(bullet("病灶分类（图标：圆点+散点，表示多类病灶检测）。"));
C.push(bullet("DR 分级（图标：分段刻度，表示病变严重程度分级）。"));
C.push(bullet("疾病筛查（图标：放大镜，表示多标签筛查）。"));
C.push(bullet("视盘/视杯（图标：同心圆双环，表示盘杯分割与 CDR）。"));
C.push(bullet("血管分割（图标：分支树状线条，表示血管网络提取）。"));
C.push(bullet("动静脉 A/V（图标：双线口径对比，表示动静脉分类）。"));
C.push(bullet("血管量化（图标：柱状图，表示多指标定量分析）。"));
C.push(bullet("批量报告（图标：文档叠放，表示批量结构化输出）。"));

pushImg("图1：主界面总览",
        "图中展示 FundusSeg 软件启动后的完整主界面。顶部为自绘无边框标题栏，左侧显示蓝色眼睛品牌图标与「FundusSeg」名称，右侧提供文件、编辑、查看、帮助四个菜单及最小化、最大化、关闭三个窗口控制按钮。",
        "标题栏下方为主体区域，左侧为深色侧边栏（配色 #070B14），自上而下包含：顶部品牌区（36px 图标 + 软件名称 + 副标题）、八个导航选项卡（每个附带蓝色线性小图标，选中时高亮）。",
        "右侧为浅色内容区（配色 #F1F5F9），根据所选选项卡切换对应功能页面，默认显示 DR 分级页。底部状态栏显示当前操作状态与进度信息。");
pushImg("图2：侧边栏导航特写",
        "图中放大展示左侧导航侧边栏的详细结构。顶部为品牌区域：36px 蓝色眼睛图标 + 粗体「FundusSeg」软件名称 + 灰色小字副标题「眼底影像分析」。",
        "品牌区下方为八个功能导航选项卡，从上到下依次为：病灶分类（圆点散点图标）、DR 分级（分段刻度图标）、疾病筛查（放大镜图标）、视盘/视杯（同心圆双环图标）、血管分割（分支树状线条图标）、动静脉 A/V（双线口径对比图标）、血管量化（柱状图图标）、批量报告（文档叠放图标）。",
        "每个选项卡附带对应的蓝色线性小图标（18px，颜色 #60A5FA），选中状态的选项卡以蓝色高亮背景和白色文字突出显示。");

// ============ 三、系统架构说明 ============
C.push(heading(HeadingLevel.HEADING_1, "三、系统架构说明"));

C.push(para("系统整体采用三层架构设计，各层职责明确、松耦合："));
C.push(boldPara("3.1 表现层（UI Layer）"));
C.push(para("采用 WPF .NET 8 框架构建，以 XAML 定义界面布局与样式，以 ViewModel 实现数据绑定与命令逻辑。通过 CommunityToolkit.Mvvm 的 [ObservableProperty] 和 [RelayCommand] 特性简化 MVVM 模式实现。使用 DI 容器（Microsoft.Extensions.DependencyInjection） 实施依赖注入（DI），所有 Service 和 ViewModel 均在 App.xaml.cs 中统一注册，由 DI 容器管理生命周期。使用 Serilog 框架记录运行日志。"));

C.push(boldPara("3.2 业务逻辑层（Service Layer）"));
C.push(para("由多个 C# Service 类构成，每个类封装一个完整的分析管线（模型加载 -> 图像预处理 -> ONNX 推理 -> 后处理 -> 结果保存）。主要包括："));
C.push(bullet("HeuristicLesionService：5 类病灶启发式检测（阈值分割 + 连通域分析）。"));
C.push(bullet("OnnxDrGradingService：DR 5 级分级（CNN 深度卷积网络 ONNX，图像处理库 解码）。"));
C.push(bullet("OnnxMultiDiseaseService：多类多病筛查（多标签分类模型 ONNX，图像处理库 解码）。"));
C.push(bullet("OnnxDiscCupSegService：视盘/视杯分割 + CDR 计算（ONNX 模型 + 后处理清理）。"));
C.push(bullet("OnnxVesselSegService：血管分割（OpenCV 预处理 + ONNX 推理）。"));
C.push(bullet("OnnxAVSegService：动静脉三类分割（动静脉分割模型 动静脉分割模型文件，较大 + 合理尺寸 尺寸保护）。"));
C.push(bullet("OnnxVesselQuantService：血管多指标量化（密度/AVR/弯曲度/分形维数/分支数）。"));
C.push(bullet("OnnxBatchReportService：批量报告编排（串联上述服务，逐张分析并汇总输出）。"));

C.push(boldPara("3.3 模型层与兜底机制（Model Layer & Fallback）"));
C.push(para("核心模型以 ONNX 格式部署于 模型文件目录 目录。C# 通过 Microsoft.ML.OnnxRuntime 库直接加载 ONNX 文件进行 CPU 推理，无需 Python 参与。目前就绪的模型包括："));
C.push(bullet("动静脉分割模型文件（较大）—— 动静脉分割模型 动静脉/血管三通道分割，供 A/V 分割、血管分割和血管量化复用。"));
C.push(bullet("DR 分级模型文件 —— CNN 深度卷积网络 DR 5 级分级模型。"));
C.push(bullet("多病筛查模型文件 —— 多标签分类模型 多类多病筛查模型。"));
C.push(para("当所需的 视盘/视杯模型文件 或 病灶分割模型文件 模型文件缺失时，对应 Service 的 IsAvailable 返回 false，软件自动回退 Python 子进程（通过 Process 子进程 启动 torch 环境中的 后端推理脚本），以命令行参数传递任务类型，通过 stdout JSON 格式回传进度与结果。此双引擎兜底架构确保在任何模型缺失的情况下功能仍然可用。"));

// ============ 四、技术实现细节 ============
C.push(heading(HeadingLevel.HEADING_1, "四、技术实现细节"));

C.push(boldPara("4.1 图像预处理管线"));
C.push(para("各分割任务共享一套完整的预处理管线，在 C# 端使用 OpenCV 图像处理库 实现，与 Python 参考实现精度对齐："));
C.push(bullet("RGB 转换：BGR（OpenCV 默认）转 RGB 色彩空间。"));
C.push(bullet("Luma 提取：RGB 转亮度通道。"));
C.push(bullet("统计归一化：将像素值减去均值后除以标准差，均值为 0、标准差为 1。"));
C.push(bullet("对比度自适应增强，增强局部对比度。"));
C.push(bullet("Gamma 校正：，提升暗区可见度。"));
C.push(bullet("值域映射：归一化至 [0, 1] 浮点范围。"));
C.push(bullet("零填充（Padding）：将图像尺寸填充至 模型要求的整数倍，满足模型整除要求（动静脉分割模型 等要求输入为 32 的倍数）。"));

C.push(boldPara("4.2 ONNX 推理"));
C.push(para("使用 Microsoft.ML.OnnxRuntime 加载 ONNX 模型并执行推理。所有模型均在 CPU 上运行（CPU Execution Provider）。Tensor 构造使用 DenseTensor float，输出通道按模型约定解析（如 动静脉分割模型文件 输出 3 通道 sigmoid 分别对应 artery、vein、blood_vessel）。"));

C.push(boldPara("4.3 后处理算法"));
C.push(bullet("argmax 通道选择：对多类分割输出按通道取 argmax，生成标签图。"));
C.push(bullet("连通域分析（Connected Components）：过滤孤立小区域，保留最大连通域。"));
C.push(bullet("形态学操作：开运算（先腐蚀后膨胀）去除细噪；闭运算填补内部空洞。"));
C.push(bullet("距离变换（Distance Transform）：计算血管口径，用于 AVR 计算。"));
C.push(bullet("骨架细化（骨架细化算法 Thinning）：提取血管中心线骨架，用于弯曲度和分支点分析。"));
C.push(bullet("分形维数（Box-Counting）：在不同尺度网格下统计血管覆盖的网格数，拟合直线斜率即为分形维数。"));
C.push(bullet("CDR 计算：在垂直方向上分别提取杯和盘的直径，比值即为杯盘比。"));

C.push(boldPara("4.4 大图保护机制"));
C.push(para("动静脉分割模型文件 模型体积达 较大，在 CPU 上对超大图（如 4000x3000 像素以上）进行推理时可能触发原生内存溢出（OOM），导致进程静默崩溃而无法被托管异常捕获。为此，所有使用 动静脉分割模型文件 的服务（OnnxAVSegService、OnnxVesselQuantService）在读取图像后检查尺寸：若最长边超过 合理尺寸，则先使用 Cv2.Resize 等比缩放至最长边 合理尺寸再进行推理，彻底杜绝大图原生 OOM。"));

C.push(boldPara("4.5 批量报告容错机制"));
C.push(para("批量报告对文件夹内图像逐张执行全部分析任务。为增强鲁棒性，采用以下容错策略："));
C.push(bullet("单张图异常不中断：每张图的分析被 try-catch 包裹，若某张图（如损坏文件、不支持格式）分析失败，记录错误行为该图像标记 '分析失败' 并注明原因，自动继续处理下一张图。"));
C.push(bullet("尺寸预检：使用 图像处理库 的 ImageSharp Identify 方法仅读取图像元数据（宽高），不加载像素数据，避免大图在分析前就消耗大量内存。"));
C.push(bullet("模型缺失自动跳过：若 视盘/视杯模型文件 或 病灶分割模型文件 缺失，对应列输出 '模型缺失' 而不中断整体流程。"));

// ============ 五、数据流转说明 ============
C.push(heading(HeadingLevel.HEADING_1, "五、数据流转说明"));

C.push(boldPara("5.1 单图分析流程"));
C.push(para("单图分析（病灶分类、DR分级、疾病筛查、分割任务、量化任务）遵循统一的异步数据流："));
C.push(bullet("步骤 1 — 选择图像：用户点击【浏览】按钮弹出 Windows 文件选择对话框（筛选器限定为 bmp/jpg/png/tif/ppm），选择图像后路径存入 ViewModel 的 InputPath 属性，自动加载原图 BitmapImage 预览。"));
C.push(bullet("步骤 2 — 启动分析：用户点击【开始】按钮触发 RelayCommand，ViewModel 进入运行状态（IsRunning=true），按钮禁用。"));
C.push(bullet("步骤 3 — 后台推理：Service.RunAsync 方法在 Task.Run 线程中执行图像读取（OpenCV ImReadUnicode 或 File.ReadAllBytes + ImDecode）、预处理管线、ONNX 推理、后处理和输出保存。"));
C.push(bullet("步骤 4 — 进度反馈：Service 通过 Action<InferenceProgress> 回调报告当前阶段（loading/preprocess/inference/saving/done）和百分比进度，ViewModel 通过 Dispatcher.Invoke 将进度同步到 UI 线程更新 ProgressBar 和状态栏文字。"));
C.push(bullet("步骤 5 — 结果显示：分析完成后，掩膜（mask_*.png）和叠加预览图（preview_overlay_*.png）保存至输出目录 seg_output/，ViewModel 通过 LoadBitmap 转为 BitmapImage 显示在界面中。状态栏显示任务完成信息，IsRunning 恢复为 false，按钮重新启用。"));

C.push(boldPara("5.2 批量报告流程"));
C.push(para("批量报告是一个高层编排流程，串联上述全部 C# 原生服务："));
C.push(bullet("步骤 1 — 选择文件夹：用户在批量报告页分别指定输入文件夹（含眼底图像）和输出文件夹。软件扫描输入文件夹，列出所有符合图像扩展名的文件。"));
C.push(bullet("步骤 2 — 逐张分析：对每张图像，OnnxBatchReportService 依次调用：血管量化（含 A/V 分类）-> DR 分级 -> 多病筛查 -> 可选 视盘/视杯 CDR -> 可选 病灶检测。各个服务在独立的后台任务中执行，通过共享的进度回调向 UI 报告整体进度。"));
C.push(bullet("步骤 3 — 报告生成：分析完所有图像后，汇总为 BatchReport 对象，写入三个文件：batch_report.csv（逗号分隔值表，UTF-8-BOM 编码）、batch_report.json（JSON 结构化数据）、batch_report.html（带 CSS 样式和异常行红色高亮的网页报告）。"));
C.push(bullet("步骤 4 — 文件展示：生成的三个报告文件以列表形式展示在界面中，用户可双击在默认程序中打开，或点击按钮打开报告所在文件夹。"));

C.push(boldPara("5.3 输出文件命名规则"));
C.push(para("所有分析输出均保存在以被分析图像文件名命名的子目录中（位于 seg_output/ 或用户指定的输出文件夹下）。典型输出文件包括："));
C.push(bullet("preview_orig.png：原始输入图像的副本。"));
C.push(bullet("preview_overlay_disc.png / preview_overlay_cup.png：视盘/视杯分割叠加预览。"));
C.push(bullet("preview_overlay_vessel.png：血管分割叠加预览。"));
C.push(bullet("preview_overlay_av.png：动静脉 A/V 分割叠加预览（红色=动脉，绿色=静脉）。"));
C.push(bullet("mask_disc.png / mask_cup.png：视盘/视杯二值掩膜。"));
C.push(bullet("mask_vessel.png / mask_artery.png / mask_vein.png：血管/动脉/静脉二值掩膜。"));
C.push(bullet("skeleton_vessel.png：血管骨架图。"));
C.push(bullet("batch_report.csv / .json / .html：批量报告三件套。"));

// ============ 六、功能说明 ============
C.push(heading(HeadingLevel.HEADING_1, "六、功能说明"));

// ---------- 1 ----------
C.push(heading(HeadingLevel.HEADING_2, "1）病灶分类"));
C.push(boldPara("功能概述"));
C.push(para("病灶分类模块基于经典图像处理算法（非深度学习），对眼底图像中的五类常见病变进行启发式自动检测：微动脉瘤（Microaneurysm）、出血（Hemorrhage）、硬性渗出（Hard Exudate）、软性渗出（Soft Exudate / Cotton Wool Spot）和新生血管（Neovascularization）。算法组合了颜色空间阈值分割、形态学滤波和连通域分析等技术，在 CPU 上运行，无需模型文件。"));
C.push(boldPara("界面布局"));
C.push(para("左侧操作面板包含：图像路径输入框（仅显示文件名）和【浏览】按钮、【开始分析】按钮（蓝色主操作按钮）。操作面板下方显示进度条和状态文字。右侧为分析结果区域，上半部分显示病灶叠加预览图，下半部分以表格形式列出各类病灶的检出数量——'检出项' 列显示病灶类别名称，'检出量' 列显示像素计数或区域数量，'状态' 列以颜色标识（绿色=未检出，黄色=低量，红色=高量）。"));
C.push(boldPara("操作步骤"));
C.push(bullet("步骤 1：点击左侧导航栏中的【病灶分类】选项卡切换到本功能页面。"));
C.push(bullet("步骤 2：点击【浏览】按钮，在弹出的文件选择对话框中选择眼底图像文件。支持 PNG、JPEG、TIFF、BMP 等格式。选好后输入框显示文件名。此时软件自动加载原图预览（如果没有显示，请检查图像格式是否正确）。"));
C.push(bullet("步骤 3：点击【开始分析】按钮启动检测流程。进度条开始走动，状态栏依次显示 '正在加载图像'、'颜色空间分析'、'检测微动脉瘤'、'检测出血'、'检测渗出' 等阶段提示。整个过程通常在数秒内完成。"));
C.push(bullet("步骤 4：分析完成后，右侧区域更新为检测结果叠加图（病灶区域以彩色标记叠加在原图上）。下方表格列出五类病灶的检出状态。"));
C.push(bullet("步骤 5（可选）：可切换至其他眼底图像重复上述步骤，每次分析结果独立显示。"));
C.push(boldPara("输出说明"));
C.push(para("检测到的病灶区域在原图上以不同颜色叠加标记：红色=微动脉瘤，绿色=出血，黄色=硬性渗出，青色=软性渗出，品红=新生血管。结果表格中每行对应一种病灶类别，显示检出量和状态评估。"));

pushImg("图3：病灶分类界面",
        "图中展示病灶分类功能的完整操作界面。左侧操作面板（白色背景，宽约 340px）自上而下排列：页面标题「病灶分类」+ 副标题说明 + 图像路径输入框（仅显示文件名）+ 蓝色「浏览」按钮 + 蓝色「开始分析」主操作按钮 + 进度条 + 状态文字。",
        "右侧预览区域分为上下两部分：上半部分显示分析结果叠加图（病灶区域以不同颜色标记叠加在原眼底图像上），下半部分为病灶检出结果列表，每行显示一种病灶类别的中文名称和检出状态指示。");

// ---------- 2 ----------
C.push(heading(HeadingLevel.HEADING_2, "2）DR 分级"));
C.push(boldPara("功能概述"));
C.push(para("DR（糖尿病视网膜病变）分级模块使用 CNN 深度卷积网络 CNN 深度卷积网络（ONNX 格式，）对眼底图像进行 5 级自动分级。分级标准参照国际临床 DR 严重程度量表：0=无 DR（No DR），1=轻度非增殖期（Mild NPDR），2=中度非增殖期（Moderate NPDR），3=重度非增殖期（Severe NPDR），4=增殖期（PDR）。"));
C.push(para("推理引擎默认为 C# 原生 ONNX Runtime（CPU 模式），推理 标准尺寸 输入，单次耗时极快（亚秒级）。支持指定自定义 .onnx 权重文件路径。"));
C.push(boldPara("界面布局"));
C.push(para("左侧操作面板从上到下依次为："));
C.push(bullet("图像路径输入框 +【浏览】按钮。"));;
C.push(bullet("权重文件路径（可选）：若不填写，默认使用 默认模型文件。"));
C.push(bullet("推理设备选择下拉框：CPU（默认）/ CUDA。"));
C.push(bullet("【开始分级】按钮。"));
C.push(bullet("进度条和状态文字。"));
C.push(para("右侧为结果展示区：顶部以醒目大字显示分级标签（如'轻度 DR'），标签颜色按严重程度变化（绿->黄->橙->红）。标签下方以进度条形式显示 5 个级别的置信度分布，当前级别的置信度百分比以蓝色高亮。最下方显示推理引擎信息（'onnx' 或 'python'）和总耗时。"));
C.push(boldPara("操作步骤"));
C.push(bullet("步骤 1：点击左侧【DR 分级】选项卡。"));
C.push(bullet("步骤 2：点击【浏览】选择眼底图像。如使用自定义权重文件，点击第二个【浏览】选择 .onnx 文件（可选）。"));
C.push(bullet("步骤 3：在设备下拉框中选择推理设备（默认为 CPU）。"));
C.push(bullet("步骤 4：点击【开始分级】按钮。进度条显示预处理与推理进度。"));
C.push(bullet("步骤 5：查看结果：分级标签、置信度分布和运行信息显示在右侧。可连续分析多张图像，结果将实时更新。"));
C.push(boldPara("分级阈值说明"));
C.push(para("软件根据模型的输出分数（连续值）映射到 0-4 的离散等级。对于回归模型（1 维输出），分数 按临床标准映射。对于 5 类 softmax 模型，直接取 argmax 作为预测等级。置信度为 softmax 归一化后的对应类别概率值。"));

pushImg("图4：DR 分级界面",
        "图中展示 DR 分级功能的操作界面。左侧操作面板包含：图像路径输入框 + 浏览按钮、权重文件路径输入框（可选）+ 浏览按钮、推理设备下拉选择框（CPU/CUDA）、蓝色「开始分级」按钮、进度条和状态文字。",
        "右侧结果展示区从上到下显示：分级标签（如「轻度 DR」或「无 DR」）以大字醒目显示（颜色按严重程度变化：绿→黄→橙→红），下方为五个级别的置信度条形图（0-4 级各自的概率），最下方显示推理引擎信息（onnx 或 python）和运行耗时。");

// (疾病筛查已移除)
C.push(heading(HeadingLevel.HEADING_2, "3）视盘/视杯分割"));
C.push(boldPara("功能概述"));
C.push(para("视盘/视杯分割模块对眼底图像中的视盘（Optic Disc）和视杯（Optic Cup）区域进行语义分割，并自动计算杯盘比（Cup-to-Disc Ratio, CDR）。CDR 是青光眼临床评估中的重要定量指标，正常值通常在 0.3-0.5 之间，> 0.65 提示青光眼风险升高。"));
C.push(para("模块采用双引擎设计：优先使用 C# ONNX 推理（需 视盘/视杯模型文件 权重文件存在），权重缺失时自动回退 Python 经典图像处理算法（经典图像处理算法）。"));
C.push(boldPara("界面布局"));
C.push(para("左侧操作面板："));
C.push(bullet("图像路径输入框 +【浏览】按钮。"));
C.push(bullet("任务选择：两个互斥单选按钮——'视盘 OD' / '视杯 Cup'。选择'视盘'时仅分割并显示视盘掩膜；选择'视杯'时分割视杯并在视盘边界内裁剪。"));
C.push(bullet("【开始分割】按钮：根据所选任务执行对应分析。"));
C.push(bullet("进度条和状态文字。"));
C.push(para("右侧预览区（单图模式）：显示分割叠加结果。杯区域以红色75% 不透明度填充，盘边缘以黄色描边。下方显示计算的 CDR 数值（精度 2 位小数）。"));
C.push(boldPara("操作步骤"));
C.push(bullet("步骤 1：点击左侧【视盘/视杯】选项卡。"));
C.push(bullet("步骤 2：选择分析目标：通过单选按钮选择'视盘 OD'（仅分析视盘）或'视杯 Cup'（分析视杯，同时计算 CDR）。"));
C.push(bullet("步骤 3：点击【浏览】选择眼底图像。"));
C.push(bullet("步骤 4：点击【开始分割】。若 视盘/视杯模型文件 就绪，使用 C# ONNX 快速推理（resize 标准尺寸 输入）；若缺失，自动启动 Python 子进程兜底。"));
C.push(bullet("步骤 5：查看结果。叠加图中视盘边缘以黄色圈标注，杯区域以红色半透明填充。下方 CDR 数值旁附临床参考（'正常' / '偏高-青光眼风险'）。"));
C.push(boldPara("CDR 计算方法"));
C.push(para("系统在分割掩膜的垂直方向上，对杯和盘分别扫描，提取各自的最大垂直跨度作为垂直直径。CDR = 杯垂直直径 / 盘垂直直径。该方法与标准 CDR 计算方法一致。"));
C.push(boldPara("注意事项"));
C.push(bullet("结果解读需结合眼底图像质量，轻度模糊或过曝可能导致 CDR 误差。"));
C.push(bullet("当 视盘/视杯模型文件 缺失时，Python 回退使用经典图像处理，速度较慢但结果依然可靠。"));

pushImg("图6：血管分割分割界面",
        "图中展示视盘/视杯分割功能的操作界面。左侧操作面板包含：图像路径输入框 + 浏览按钮 + 任务选择单选按钮组（视盘 OD / 视杯 Cup）+「开始分割」按钮 + 进度条 + 状态文字。",
        "右侧预览区域（单图模式）显示分割叠加结果。视杯区域以红色75% 不透明度半透明填充，视盘边缘以黄色加粗描边。叠加图下方显示计算出的杯盘比（CDR）数值，精度为两位小数，并附临床参考提示（正常 / 偏高-青光眼风险）。");

// ---------- 5 ----------
C.push(heading(HeadingLevel.HEADING_2, "4）血管分割"));
C.push(boldPara("功能概述"));
C.push(para("血管分割模块从眼底图像中提取完整的视网膜血管网络，生成二值掩膜。本模块与 Python 后端推理脚本 的 vessel 任务对齐，采用 动静脉分割模型的 blood_vessel 通道作为血管掩膜（阈值 >0.5 转为二值图）。原因在于早期导出的独立 vessel.onnx 在 公开数据集上表现不佳（仅检出约 104 像素），故统一使用 动静脉分割模型文件 的 blood_vessel 通道替代，经过肉眼和 IoU 验证可靠。"));
C.push(boldPara("界面布局"));
C.push(para("左侧操作面板：图像路径输入框 +【浏览】按钮 +【开始分割】按钮 + 进度条 + 状态文字。"));
C.push(para("右侧预览区（左右并排双图模式）："));
C.push(bullet("左栏 — 原图：标题'原图'，显示输入的眼底图像，方便与分割结果对比查看。"));
C.push(bullet("右栏 — 分割结果：标题'分割结果'，显示血管掩膜叠加在原图上的半透明覆盖效果，血管以红色渲染。"));
C.push(boldPara("操作步骤"));
C.push(bullet("步骤 1：点击左侧【血管分割】选项卡。"));
C.push(bullet("步骤 2：点击【浏览】选择眼底图像。选择后左侧原图区域立即显示图像预览。"));
C.push(bullet("步骤 3：点击【开始分割】。预处理阶段进行 高通滤波增强、统计归一化、对比度增强 和 亮度校正，随后执行 较大 动静脉分割模型文件 模型的 ONNX 推理。"));
C.push(bullet("步骤 4：右侧分割结果区域更新为叠加掩膜图。底部状态栏显示完成信息及输出文件路径。"));
C.push(boldPara("输出文件"));
C.push(para("分割完成后在 seg_output/ 目录下生成 preview_overlay_vessel.png（血管叠加预览）和 mask_vessel.png（二值血管掩膜，白色=血管、黑色=背景）。"));

pushImg("图7：动静脉 A/V界面",
        "图中展示血管分割功能的操作界面。左侧操作面板简洁：图像路径输入框 + 浏览按钮 +「开始分割」按钮。",
        "右侧预览区域采用左右并排的双图布局。左栏标题为「原图」（灰色），显示原始输入的眼底图像。右栏标题为「分割结果」（蓝色），显示血管掩膜叠加在原图上的半透明覆盖效果，血管以红色渲染在眼底图像上，方便对比观察分割质量。");

// ---------- 6 ----------
C.push(heading(HeadingLevel.HEADING_2, "5）动静脉 A/V 分割"));
C.push(boldPara("功能概述"));
C.push(para("动静脉 A/V 分割模块对视网膜血管进行动脉（Artery）与静脉（Vein）的分类。使用 动静脉分割模型 模型（公开模型，预训练权重）导出的 动静脉分割模型文件（较大），一次推理同时输出三个 sigmoid 通道：通道0=动脉概率、通道1=静脉概率、通道2=血管概率。血管区内取 argmax(artery_prob, vein_prob) 进行动静脉分类。目前为单次推理方案（），未实施两步管线（vessel->ROI->enhance）。"));
C.push(boldPara("界面布局"));
C.push(para("左侧操作面板：图像路径输入框 +【浏览】按钮 +【开始分割】按钮 + 进度条 + 状态文字。"));
C.push(para("右侧预览区（左右并排双图模式）："));
C.push(bullet("左栏 — 原图：标题'原图'，显示原始输入图像。"));
C.push(bullet("右栏 — 分割结果：标题'A/V 分割结果'，以叠加图形式显示分类后的血管，红色=动脉，绿色=静脉。"));
C.push(para("状态栏显示动脉像素和静脉像素的计数（如'动脉像素=939 / 静脉像素=1972'）。"));
C.push(boldPara("操作步骤"));
C.push(bullet("步骤 1：点击左侧【动静脉 A/V】选项卡。"));
C.push(bullet("步骤 2：点击【浏览】选择眼底图像，原图立即在左侧预览显示。"));
C.push(bullet("步骤 3：点击【开始分割】。注意：若图像最长边超过 合理尺寸，软件会在推理前自动等比缩放到 合理尺寸，防止 较大 大模型触发原生 OOM。"));
C.push(bullet("步骤 4：右侧显示 A/V 分类叠加结果。红色血管为动脉，绿色血管为静脉。"));
C.push(boldPara("性能与限制"));
C.push(bullet("动静脉分割模型文件 模型体积 较大，加载后内存占用较高。"));
C.push(bullet("单次推理耗时约十数秒（取决于图像尺寸，缩放后更快）。"));
C.push(bullet("当前为固定预处理管线（），与 模型导出设置一致。"));

pushImg("图8：血管量化 A/V 分割界面",
        "图中展示动静脉分类功能的操作界面，布局与血管分割页类似。左侧操作面板：图像路径输入框 + 浏览按钮 +「开始分割」按钮 + 进度条 + 状态文字。",
        "右侧采用左右并排双图布局。左栏「原图」显示原始眼底图像。右栏「A/V 分割结果」显示分类后的血管叠加图：动脉以红色渲染，静脉以绿色渲染，背景为原图。状态栏显示定量信息（如「动脉像素=939 / 静脉像素=1972」）。");

// ---------- 7 ----------
C.push(heading(HeadingLevel.HEADING_2, "6）血管量化"));
C.push(boldPara("功能概述"));
C.push(para("血管量化模块对眼底血管网络进行系统性定量分析，输出六项形态学指标。基于 动静脉分割模型文件（动静脉分割模型）的 multi-channel 输出：blood_vessel 通道提取血管掩膜，artery/vein 通道在血管区内进行分类。六项指标的计算方法如下："));
C.push(bullet("血管密度（Vessel Density）：血管像素数 / 图像总像素数，以百分比表示。"));
C.push(bullet("动脉密度/静脉密度（Artery/Vein Density）：动脉或静脉像素数 / 图像总像素数。"));
C.push(bullet("动静脉比 AVR（Artery-to-Vein Ratio）：使用距离变换（Distance Transform）计算每个血管像素的口径（直径），取口径最大的 10%（最粗血管区域，p90 口径）的中位数比值 = median(p90_artery_diameter) / median(p90_vein_diameter)。此方法聚焦主要血管，避免细末梢口径退化导致 AVR 趋近 1.0 的偏差。"));
C.push(bullet("AVR均值（AVR Mean）：全血管区域口径的均值比，作为 AVR 的补充指标。"));
C.push(bullet("弯曲度（Tortuosity）：对每段血管，计算其骨架弧长与端点直线距离的比值，取所有血管段的平均值。弯曲度越接近 1.0 表示越笔直，数值越大表示越弯曲。"));
C.push(bullet("血管段数（Vessel Segments）：通过骨架细化后计数独立的血管段数量。"));
C.push(bullet("分形维数（Fractal Dimension）：采用 计盒法 法，在网格边长从 2 到 512 像素的尺度范围内，统计每个尺度下覆盖血管的格子数量，对 log(N) vs log(1/size) 进行线性回归，斜率即为分形维数。分形维数越高表示血管网络结构越复杂。"));
C.push(bullet("分支点数（Branch Points）：在血管骨架上检测邻域 > 2 个前景像素的点（8 邻域），即为血管分支/分叉点。"));
C.push(boldPara("界面布局"));
C.push(para("左侧操作面板：图像路径输入框 +【浏览】按钮 +【开始量化】按钮 + 进度条 + 状态文字。"));
C.push(para("右侧结果区采用指标卡片布局（2x3 网格）：每项指标一个卡片，卡片顶部显示指标中文名称（如'血管密度'），中央以大字显示数值，下方灰色小字显示单位或英文名称。六张卡片分别对应血管密度、AVR、弯曲度、分形维数、分支点数、血管段数。"));
C.push(para("指标卡片下方为血管骨架叠加预览图，以白色骨架线叠加在原图上，辅助定性观察分析结果。"));
C.push(boldPara("操作步骤"));
C.push(bullet("步骤 1：点击左侧【血管量化】选项卡。"));
C.push(bullet("步骤 2：选择眼底图像（建议为以视盘为中心的标准后极部眼底照）。"));
C.push(bullet("步骤 3：点击【开始量化】。量化过程的预处理和推理与动静脉 A/V 分割一致（同一模型、同一预处理管线），随后在 mask 上执行距离变换、骨架细化和分形计算。"));
C.push(bullet("步骤 4：查看六项指标卡片和骨架叠加预览图。"));
C.push(boldPara("正常参考值范围"));
C.push(para("以下为基于 公开数据集和文献参考的典型范围（仅供参考，具体判读需结合临床）："));
C.push(bullet("血管密度：正常眼底约 10-15%。"));
C.push(bullet("AVR：正常范围约 0.67-1.30，<0.67 提示动脉狭窄（高血压视网膜病变等），>1.30 提示静脉扩张。"));
C.push(bullet("弯曲度：正常血管约 1.05-1.15，明显升高（>1.2）可能与高血压、DR 等病变相关。"));
C.push(bullet("分形维数：正常约 1.3-1.5，减小可能反映血管稀疏。"));
C.push(bullet("分支点数：与视盘位置、图像尺寸相关，无固定参考值。"));
C.push(boldPara("注意事项"));
C.push(para("量化结果的准确性依赖血管分割质量。若图像质量较差（模糊、过曝、严重病变致血管形态异常），量化指标可能偏差较大。建议在良好质量的、以视盘为中心的标准眼底照片上使用本功能。"));

pushImg("图9：批量报告界面",
        "图中展示血管量化功能的操作界面。左侧操作面板：图像路径输入框 + 浏览按钮 +「开始量化」按钮。",
        "右侧结果区域采用 2x3 网格指标卡片布局，六张卡片分别展示：血管密度（百分比）、动静脉比 AVR（无量纲）、弯曲度 Tortuosity（无量纲）、分形维数 Fractal Dimension（无量纲）、分支点数 Branch Points（个）、血管段数 Segments（段）。每张卡片顶部为指标中文名称，中央以大字显示数值，下方灰色小字标注英文名称或单位。",
        "指标卡片下方显示血管骨架叠加预览图，白色骨架线条叠加在原眼底图像上，用于定性观察血管形态分析效果。");

// ---------- 8 ----------
C.push(heading(HeadingLevel.HEADING_2, "7）批量报告"));
C.push(boldPara("功能概述"));
C.push(para("批量报告模块是软件的高层编排功能，对指定文件夹内所有眼底图像自动执行上述全部可用分析任务（血管量化、DR 分级、多病筛查、可选视盘/视杯 CDR、可选病灶检测），并将所有结果汇总为三种格式的结构化报告：CSV 数据表、JSON 结构化数据和 HTML 网页报告。"));
C.push(para("报告包含以下列（字段）：图像名、图像宽/高、DR 分级、DR 标签（中文）、DR 置信度、检出疾病数、Top 疾病列表、CDR、血管密度、动脉密度、静脉密度、AVR、AVR 均值、动脉口径、静脉口径、弯曲度、血管段数、分形维数、分支点数、AV 动脉像素、AV 静脉像素、病灶状态。异常行（DR >= 中度 或 CDR > 0.65 或 AVR 异常 或检出疾病）以红色高亮标记。"));
C.push(boldPara("界面布局"));
C.push(para("左侧操作面板："));
C.push(bullet("输入文件夹：显示所选文件夹路径。点击【浏览】选择包含眼底图像的文件夹（软件自动扫描并列出所有 .png/.jpg/.tif/.bmp/.ppm 文件）。"));
C.push(bullet("输出文件夹：显示报告输出位置。默认自动填为输入文件夹下的 batch_report/ 子目录。"));
C.push(bullet("【开始批量分析】按钮。"));
C.push(bullet("进度条和状态文字：实时显示当前分析的图像序号和任务阶段。"));
C.push(para("右侧结果区："));
C.push(bullet("生成的报告文件列表（表格）：每行显示一个输出文件（batch_report.csv / .json / .html），包含文件名、完整路径和文件大小。"));
C.push(bullet("【打开报告文件夹】按钮：一键在 Windows 资源管理器中打开输出文件夹。"));
C.push(boldPara("操作步骤"));
C.push(bullet("步骤 1：点击左侧【批量报告】选项卡。"));
C.push(bullet("步骤 2：在'输入文件夹'区域点击【浏览】，选择包含待分析眼底图像的文件夹。请确保文件夹内至少有一张支持的图像文件。"));
C.push(bullet("步骤 3：在'输出文件夹'区域指定报告保存位置（默认自动填充，也可手动修改）。"));
C.push(bullet("步骤 4：点击【开始批量分析】。软件开始逐张处理图像。进度条指示整体完成百分比，状态文字显示当前正在分析的图像文件名和阶段（如 '分析 (3/10)：IMG003.jpg'）。"));
C.push(bullet("步骤 5：等待分析完成。所有图像处理完毕后，进度条到达 100%，状态栏显示报告生成路径。右侧列表自动填充三个报告文件的名称、路径和大小。"));
C.push(bullet("步骤 6：查看报告。可以双击列表中的文件项在系统默认程序中打开（CSV 用 Excel，HTML 用浏览器），也可以点击【打开报告文件夹】在资源管理器中统一查看。"));
C.push(boldPara("报告格式详解"));
C.push(bullet("CSV 报告（batch_report.csv）：UTF-8 BOM 编码，可直接用 Microsoft Excel 双击打开，中文显示正常。第一行为列标题，每行为一张图像的分析结果。逗号为分隔符，含逗号的字段用双引号包裹。"));
C.push(bullet("JSON 报告（batch_report.json）：结构化数据，包含 meta（元数据：模型可用性、列定义、生成时间、图像数量）和 rows（每张图的完整分析结果）。适合程序化处理和二次分析。"));
C.push(bullet("HTML 报告（batch_report.html）：自包含网页文件，带 CSS 样式。顶部显示报告元信息（生成时间、图像数量、模型状态），主表格每一行对应一张图像，可点击图像名查看血管叠加预览图。异常行（DR >= 中度 或 CDR > 0.65 或 AVR 不在 [0.67, 1.30] 范围内 或检出疾病）以粉色底 + 红色字高亮。底部附异常标记说明。无需任何 Web 服务器，直接在本地浏览器打开即可。"));
C.push(boldPara("异常标记规则"));
C.push(para("HTML 报告中以下任一条件触发红色高亮标记（对应 Flags 函数逻辑）："));
C.push(bullet("DR 分级 >= 2（中度及以上），列'DR 分级'红字显示。"));
C.push(bullet("CDR > 0.65，列'CDR'红字显示，标注为'青光眼风险'。"));
C.push(bullet("AVR 不在 [0.67, 1.30] 正常区间内（AVR > 0 表示有效计算），列'AVR'红字显示。"));
C.push(bullet("检出疾病数 >= 1，'疾病筛查'列红字显示。"));
C.push(boldPara("容错机制"));
C.push(para("批量报告具备完善的容错能力，确保分析过程的鲁棒性："));
C.push(bullet("单张图像失败不中断：若某张图像因格式不支持、文件损坏或读取失败等原因无法分析，该图被标记为'分析失败: [错误原因]'错误行，记录在报告中并自动跳转到下一张图像继续处理。不会因单张图像异常导致整个批量任务中断或丢失已分析的图像结果。"));
C.push(bullet("模型缺失自动适配：若 视盘/视杯模型文件 或 病灶分割模型文件 缺失，报告中对应的 CDR 或病灶列标注为'模型缺失'，而不影响其他列的数据完整性。"));
C.push(bullet("尺寸预检与内存保护：使用 图像处理库 的 ImageSharp Identify 方法元数据读取替代全量像素加载，避免大图在分析前消耗大量内存。"));
C.push(boldPara("性能参考"));
C.push(para("批量报告的处理速度取决于图像数量、尺寸和可用 CPU 性能。以 少量标准尺寸的眼底图像为例总耗时约一分钟内（含血管量化 + DR 分级 + 多病筛查 + disc/cup + lesion 五项任务）。"));;


pushImg("图10：模型文件界面",
        "图中展示批量报告功能的操作界面。左侧操作面板包含：「输入文件夹」区域（文件夹路径输入框 + 浏览按钮，用于选择包含待分析眼底图像的文件夹）；「输出文件夹」区域（输出路径输入框 + 浏览按钮，默认自动填充为输入文件夹下的 batch_report 子目录）；蓝色「开始批量分析」按钮；进度条和状态文字（实时显示当前分析的图像序号和任务阶段，如「分析 (3/10)：IMG003.jpg」）。",
        "右侧结果区域以表格形式列出生成的三个报告文件：batch_report.csv（数据表）、batch_report.json（结构化数据）、batch_report.html（网页报告），每行显示文件名、完整路径和文件大小。表格下方有「打开报告文件夹」按钮，可一键在 Windows 资源管理器中打开输出目录。");

// ============ 七、运行与维护 ============
C.push(heading(HeadingLevel.HEADING_1, "七、运行与维护"));

C.push(boldPara("7.1 首次运行"));
C.push(para("1. 确保已安装 .NET 桌面运行时（下载地址：https://dotnet.microsoft.com/download/dotnet/8.0）。"));
C.push(para("2. 将 FundusSeg 程序文件解压到任意目录（如 E:\\FundusSeg）。"));
C.push(para("3. 双击 MyApp.exe 启动软件。首次启动时加载 动静脉分割模型文件（较大）模型，需等待数秒。"));
C.push(para("4. 软件标题栏和任务栏显示 FundusSeg 品牌图标，确认启动成功。"));

C.push(boldPara("7.2 模型文件管理"));
C.push(para("ONNX 模型权重文件统一存放于 模型文件目录 目录下："));
C.push(bullet("动静脉分割模型文件（较大）——必需，供 A/V 分割、血管分割和血管量化使用。"));
C.push(bullet("DR 分级模型文件 ——必需，供 DR 分级使用。"));
C.push(bullet("多病筛查模型文件 ——必需，供多病筛查使用。"));
C.push(bullet("视盘/视杯模型文件 ——可选，供视盘/视杯分割使用。缺失时自动回退 Python。"));
C.push(bullet("病灶分割模型文件 ——可选，供深度学习病灶检测使用。缺失时使用启发式检测。"));
C.push(para("若上述必需模型缺失，对应功能将不可用（按钮灰显）。可选模型缺失时，软件自动回退 Python 后端兜底，功能仍可用但速度较慢。"));

pushImg("图11：模型文件目录结构",
        "图中展示 模型文件目录 模型权重文件夹的内容，以 Windows 资源管理器截图示意。文件夹中包含以下 ONNX 模型文件：",
        "动静脉分割模型文件（较大，动静脉分割模型 动静脉/血管三通道分割模型，供 A/V 分割、血管分割和血管量化三个功能复用）；DR 分级模型文件（CNN 深度卷积网络 DR 5 级分级模型）；多病筛查模型文件（多标签分类模型 多类多病筛查模型）；视盘/视杯模型文件（可选，视盘/视杯分割模型，缺失时回退 Python 兜底）；病灶分割模型文件（可选，病灶分割模型，缺失时使用启发式检测）。",
        "图中还需展示文件夹整体大小（约 500MB+）及各个文件的修改日期。");

C.push(boldPara("7.3 日志与故障排查"));
C.push(para("软件使用 Serilog 框架记录运行日志。若遇到异常，可检查以下位置："));
C.push(bullet("E:\\FundusSeg\\logs\\crash.log —— 崩溃日志，记录未处理异常的完整堆栈信息。每次崩溃自动追加写入。"));
C.push(bullet("软件界面底部状态栏 —— 显示当前操作状态和错误提示（如'无法读取图像'、'模型缺失'等）。"));
C.push(bullet("Windows 事件查看器 —— 若进程静默崩溃（原生 OOM 等），可在 Windows 日志中查找 .NET Runtime 错误事件。"));
C.push(para("常见问题及解决方案："));
C.push(bullet("按钮灰显无法点击：确保已选择有效的图像文件（路径输入框非空）。若仍无法点击，检查对应模型文件是否存在于 模型文件目录 目录。"));
C.push(bullet("A/V 分割或量化时闪退：可能为大图触发原生 OOM。软件已内置 合理尺寸 自动缩放保护，若仍出现，尝试手动压缩图像至 2000px 以下再试。"));
C.push(bullet("视盘/视杯或病灶分析调用 Python 后端时无响应：检查 Python 环境是否正确配置于 C:\\Users\\chang\\miniconda3\\envs\\torch\\python.exe，或确保系统 PATH 中有可用的 Python。"));
C.push(bullet("批量报告长时间无进度：检查输入文件夹中是否包含非图像文件（可能被误识别为图像但无法解码）。软件具备单张失败不中断的容错机制，耐心等待即可。"));

// Build doc
const doc = new Document({
  styles: {
    default: { document: { run: { font: "Arial", size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 32, bold: true, font: "Arial" },
        paragraph: { spacing: { before: 360, after: 240 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: "Arial" },
        paragraph: { spacing: { before: 240, after: 180 }, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, font: "Arial" },
        paragraph: { spacing: { before: 200, after: 120 }, outlineLevel: 2 } },
    ]
  },
  numbering: {
    config: [
      { reference: "bullets",
        levels: [
          { level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: 720, hanging: 360 } } } },
          { level: 1, format: LevelFormat.BULLET, text: "\u25E6", alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: 1080, hanging: 360 } } } },
        ]
      },
    ]
  },
  sections: [{
    properties: {
      page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } }
    },
    headers: {
      default: new Header({ children: [
        new Paragraph({ alignment: AlignmentType.RIGHT, children: [
          new TextRun({ text: "FundusSeg 操作说明书 V2.0", size: 18, color: "999999", font: "Arial" })
        ]})
      ]})
    },
    footers: {
      default: new Footer({ children: [
        new Paragraph({ alignment: AlignmentType.CENTER, children: [
          new TextRun({ text: "第 ", size: 18, font: "Arial" }),
          new TextRun({ children: [PageNumber.CURRENT], size: 18, font: "Arial" }),
          new TextRun({ text: " 页", size: 18, font: "Arial" })
        ]})
      ]})
    },
    children: C
  }]
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync("E:/软著/FundusSeg_操作手册.docx", buf);
  console.log("OK: FundusSeg_操作手册.docx (" + (buf.length / 1024).toFixed(0) + " KB)");
});
