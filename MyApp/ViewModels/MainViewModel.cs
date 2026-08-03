using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Microsoft.Win32;
using MyApp.Models;
using MyApp.Services;
using System.Collections.ObjectModel;
using System.IO;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace MyApp.ViewModels;

public partial class MainViewModel : ObservableObject
{
    private readonly PythonInferenceService _inference;
    private readonly OnnxVesselSegService _vesselSeg;
    private readonly OnnxDiscCupSegService _discCupSeg;
    private readonly OnnxLesionSegService _lesionSeg;
    private readonly OnnxAVSegService _avSeg;
    private readonly OnnxVesselQuantService _quantSeg;
    private readonly OnnxBatchReportService _batchReport;
    private readonly DrGradingService _grading;
    private readonly OnnxMultiDiseaseService _multiDisease;
    private readonly OnnxOdirDiseaseService _odirDisease;
    private readonly HeuristicLesionService _lesion;

    public MainViewModel(PythonInferenceService inference, OnnxVesselSegService vesselSeg,
                         OnnxDiscCupSegService discCupSeg, OnnxLesionSegService lesionSeg,
                         OnnxAVSegService avSeg, OnnxVesselQuantService quantSeg,
                         OnnxBatchReportService batchReport,
                         DrGradingService grading,
                         OnnxMultiDiseaseService multiDisease, OnnxOdirDiseaseService odirDisease,
                         HeuristicLesionService lesion)
    {
        _inference = inference;
        _vesselSeg = vesselSeg;
        _discCupSeg = discCupSeg;
        _lesionSeg = lesionSeg;
        _avSeg = avSeg;
        _quantSeg = quantSeg;
        _batchReport = batchReport;
        _grading = grading;
        _multiDisease = multiDisease;
        _odirDisease = odirDisease;
        _lesion = lesion;
    }

    // ========== 分割模块（各页面独立输入路径） ==========
    [ObservableProperty]
    private string _discCupInputPath = "";

    [ObservableProperty]
    private string _discCupTaskType = "disc"; // disc 或 cup

    [ObservableProperty]
    private string _vesselInputPath = "";

    [ObservableProperty]
    private string _avInputPath = "";

    [ObservableProperty]
    private string _quantInputPath = "";

    [ObservableProperty]
    private InferenceResult? _quantResult;

    [ObservableProperty]
    private string _reportInputPath = "";

    [ObservableProperty]
    private string _reportOutputPath = "";

    [ObservableProperty]
    private ObservableCollection<ReportFileItem> _reportFiles = new();

    [ObservableProperty]
    private bool _isReportRunning;

    [ObservableProperty]
    private double _reportProgress;

    [ObservableProperty]
    private string _reportStatus = "请选择包含眼底图像的文件夹，生成批量结构化报告";

    // 为兼容旧版保留的通用字段（新页面已不再绑定）
    [ObservableProperty]
    [Obsolete("保留给旧绑定，新页面请用 DiscCup/Vessel/Av/Quant 专用路径")]
    private string _inputPath = "";

    [ObservableProperty]
    [Obsolete("保留给旧绑定，新页面已不再使用")]
    private string _taskType = "disc";
    [ObservableProperty]
    private string _device = "cuda";  // cuda / cpu（真实模型时使用）

    [ObservableProperty]
    private double _progress;

    [ObservableProperty]
    private string _status = "请选择眼底彩照（PNG/JPG/TIF）或包含眼底图的文件夹";

    [ObservableProperty]
    private bool _isRunning;

    // 各分割页独立图片属性（避免跨页串台）
    [ObservableProperty]
    private BitmapImage? _discCupPreviewImage;

    [ObservableProperty]
    private BitmapImage? _discCupOriginalImage;

    [ObservableProperty]
    private BitmapImage? _vesselOriginalImage;

    [ObservableProperty]
    private BitmapImage? _vesselPreviewImage;

    [ObservableProperty]
    private BitmapImage? _avOriginalImage;

    [ObservableProperty]
    private BitmapImage? _avPreviewImage;

    [ObservableProperty]
    private BitmapImage? _quantOriginalImage;

    [ObservableProperty]
    private BitmapImage? _quantPreviewImage;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CdrText))]
    [NotifyPropertyChangedFor(nameof(CdrVisibility))]
    private double? _cdr;

    public string CdrText => Cdr is { } v ? v.ToString("F2") : "—";

    public Visibility CdrVisibility => Cdr is { } ? Visibility.Visible : Visibility.Collapsed;

    // 通用进度回调
    private Action<InferenceProgress> MakeReport(Action<double>? progressSetter = null, Action<string>? statusSetter = null) =>
        p => Application.Current.Dispatcher.Invoke(() =>
        {
            if (p.Progress is double v) progressSetter?.Invoke(v * 100);
            if (!string.IsNullOrEmpty(p.Message)) statusSetter?.Invoke(p.Message!);
        });

    private async Task<InferenceResult?> RunSegmentationAsync(string inputPath, string taskType, string outputDir)
    {
        if ((taskType == "disc" || taskType == "cup") && _discCupSeg.IsAvailable)
            return await _discCupSeg.RunAsync(inputPath, outputDir, taskType, MakeReport(v => Progress = v, s => Status = s));
        if (taskType == "vessel" && _vesselSeg.IsAvailable)
            return await _vesselSeg.RunAsync(inputPath, outputDir, MakeReport(v => Progress = v, s => Status = s));
        if (taskType == "av" && _avSeg.IsAvailable)
            return await _avSeg.RunAsync(inputPath, outputDir, MakeReport(v => Progress = v, s => Status = s));
        if (taskType == "quant" && _quantSeg.IsAvailable)
            return await _quantSeg.RunAsync(inputPath, outputDir, MakeReport(v => Progress = v, s => Status = s));

        // 原生 ONNX 模型缺失时，回退到 Python 后端（infer.py）
        return await _inference.RunAsync(inputPath, outputDir, taskType, Device, onProgress: MakeReport(v => Progress = v, s => Status = s));
    }

    // 状态提示与结果展示（按任务类型分发到各页独立图片属性，避免跨页串台）
    private void ShowResult(InferenceResult? result)
    {
        if (result is null) return;

        var origPath = result.PreviewOrig is string po && File.Exists(po) ? po : null;
        var overlayPath = result.PreviewOverlay is string ov && File.Exists(ov) ? ov : origPath;

        switch (result.Task)
        {
            case "disc":
            case "cup":
                DiscCupPreviewImage = overlayPath is not null ? LoadBitmap(overlayPath) : null;
                break;
            case "vessel":
                VesselOriginalImage = origPath is not null ? LoadBitmap(origPath) : null;
                VesselPreviewImage = overlayPath is not null ? LoadBitmap(overlayPath) : null;
                break;
            case "av":
                AvOriginalImage = origPath is not null ? LoadBitmap(origPath) : null;
                AvPreviewImage = overlayPath is not null ? LoadBitmap(overlayPath) : null;
                break;
            case "quant":
                QuantOriginalImage = origPath is not null ? LoadBitmap(origPath) : null;
                QuantPreviewImage = overlayPath is not null ? LoadBitmap(overlayPath) : null;
                break;
        }

        var cdrMsg = result.Cdr is { } c ? $"，CDR={c:F2}" : "";
        var avMsg = result.Task == "av" && result.AvArtery is { } a && result.AvVein is { } v
            ? $"，动脉像素={a} / 静脉像素={v}"
            : "";
        Status = $"完成（任务={result.Task}）{cdrMsg}{avMsg}。掩膜已保存：{result.Mask}";
        Cdr = result.Cdr;
    }

    // 文件选择命令（各页面独立）
    [RelayCommand]
    private void PickDiscCupFile()
    {
        var dlg = new OpenFileDialog
        {
            Filter = "眼底图像 (*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp)|*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp|所有文件 (*.*)|*.*"
        };
        if (dlg.ShowDialog() == true)
        {
            DiscCupInputPath = dlg.FileName;
            DiscCupOriginalImage = LoadBitmap(DiscCupInputPath);
            Status = $"已选择：{Path.GetFileName(DiscCupInputPath)}";
        }
    }

    [RelayCommand]
    private void PickVesselFile()
    {
        var dlg = new OpenFileDialog
        {
            Filter = "眼底图像 (*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp)|*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp|所有文件 (*.*)|*.*"
        };
        if (dlg.ShowDialog() == true)
        {
            VesselInputPath = dlg.FileName;
            VesselOriginalImage = LoadBitmap(VesselInputPath);
            VesselPreviewImage = null;
            Status = $"已选择：{Path.GetFileName(VesselInputPath)}";
        }
    }

    [RelayCommand]
    private void PickAvFile()
    {
        var dlg = new OpenFileDialog
        {
            Filter = "眼底图像 (*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp)|*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp|所有文件 (*.*)|*.*"
        };
        if (dlg.ShowDialog() == true)
        {
            AvInputPath = dlg.FileName;
            AvOriginalImage = LoadBitmap(AvInputPath);
            AvPreviewImage = null;
            Status = $"已选择：{Path.GetFileName(AvInputPath)}";
        }
    }

    [RelayCommand]
    private void PickQuantFile()
    {
        var dlg = new OpenFileDialog
        {
            Filter = "眼底图像 (*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp)|*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp|所有文件 (*.*)|*.*"
        };
        if (dlg.ShowDialog() == true)
        {
            QuantInputPath = dlg.FileName;
            QuantOriginalImage = LoadBitmap(QuantInputPath);
            QuantPreviewImage = null;
            Status = $"已选择：{Path.GetFileName(QuantInputPath)}";
        }
    }

    [RelayCommand]
    private void PickReportInputFolder()
    {
        var dlg = new OpenFolderDialog();
        if (dlg.ShowDialog() == true)
        {
            ReportInputPath = dlg.FolderName;
            if (string.IsNullOrWhiteSpace(ReportOutputPath))
                ReportOutputPath = Path.Combine(ReportInputPath, "batch_report");
            ReportStatus = $"已选择输入文件夹：{ReportInputPath}";
        }
    }

    [RelayCommand]
    private void PickReportOutputFolder()
    {
        var dlg = new OpenFolderDialog();
        if (dlg.ShowDialog() == true)
        {
            ReportOutputPath = dlg.FolderName;
        }
    }

    // 运行命令
    private bool CanRunDiscCup() => !IsRunning && !string.IsNullOrWhiteSpace(DiscCupInputPath);

    [RelayCommand(CanExecute = nameof(CanRunDiscCup))]
    private async Task RunDiscCupAsync()
    {
        IsRunning = true;
        RunDiscCupCommand.NotifyCanExecuteChanged();
        Progress = 0;
        DiscCupPreviewImage = null;
        DiscCupOriginalImage = null;
        Cdr = null;
        Status = "开始分析视盘/视杯...";

        var outputDir = Path.Combine(Path.GetDirectoryName(DiscCupInputPath) ?? ".", "seg_output");
        try
        {
            var result = await RunSegmentationAsync(DiscCupInputPath, DiscCupTaskType, outputDir);
            ShowResult(result);
        }
        catch (Exception ex)
        {
            Status = $"出错：{ex.Message}";
        }
        finally
        {
            IsRunning = false;
            RunDiscCupCommand.NotifyCanExecuteChanged();
        }
    }

    private bool CanRunVessel() => !IsRunning && !string.IsNullOrWhiteSpace(VesselInputPath);

    [RelayCommand(CanExecute = nameof(CanRunVessel))]
    private async Task RunVesselAsync()
    {
        IsRunning = true;
        RunVesselCommand.NotifyCanExecuteChanged();
        Progress = 0;
        VesselOriginalImage = null;
        VesselPreviewImage = null;
        Cdr = null;
        Status = "开始血管分割...";

        var outputDir = Path.Combine(Path.GetDirectoryName(VesselInputPath) ?? ".", "seg_output");
        try
        {
            ShowResult(await RunSegmentationAsync(VesselInputPath, "vessel", outputDir));
        }
        catch (Exception ex)
        {
            Status = $"出错：{ex.Message}";
        }
        finally
        {
            IsRunning = false;
            RunVesselCommand.NotifyCanExecuteChanged();
        }
    }

    private bool CanRunAv() => !IsRunning && !string.IsNullOrWhiteSpace(AvInputPath);

    [RelayCommand(CanExecute = nameof(CanRunAv))]
    private async Task RunAvAsync()
    {
        IsRunning = true;
        RunAvCommand.NotifyCanExecuteChanged();
        Progress = 0;
        AvOriginalImage = null;
        AvPreviewImage = null;
        Cdr = null;
        Status = "开始动静脉分割...";

        var outputDir = Path.Combine(Path.GetDirectoryName(AvInputPath) ?? ".", "seg_output");
        try
        {
            ShowResult(await RunSegmentationAsync(AvInputPath, "av", outputDir));
        }
        catch (Exception ex)
        {
            Status = $"出错：{ex.Message}";
        }
        finally
        {
            IsRunning = false;
            RunAvCommand.NotifyCanExecuteChanged();
        }
    }

    private bool CanRunQuant() => !IsRunning && !string.IsNullOrWhiteSpace(QuantInputPath);

    [RelayCommand(CanExecute = nameof(CanRunQuant))]
    private async Task RunQuantAsync()
    {
        IsRunning = true;
        RunQuantCommand.NotifyCanExecuteChanged();
        Progress = 0;
        QuantOriginalImage = null;
        QuantPreviewImage = null;
        QuantResult = null;
        Status = "开始血管量化...";

        var outputDir = Path.Combine(Path.GetDirectoryName(QuantInputPath) ?? ".", "seg_output");
        try
        {
            var result = await RunSegmentationAsync(QuantInputPath, "quant", outputDir);
            QuantResult = result;
            if (result is not null)
            {
                var origPath = result.PreviewOrig is string po && File.Exists(po) ? po : null;
                var overlayPath = result.PreviewOverlay is string ov && File.Exists(ov) ? ov : origPath;
                if (origPath is not null) QuantOriginalImage = LoadBitmap(origPath);
                if (overlayPath is not null) QuantPreviewImage = LoadBitmap(overlayPath);
                Status = $"血管量化完成：掩膜={result.Mask}，密度={result.VesselDensity:F2}%，AVR={result.Avr:F2}";
            }
        }
        catch (Exception ex)
        {
            Status = $"出错：{ex.Message}";
        }
        finally
        {
            IsRunning = false;
            RunQuantCommand.NotifyCanExecuteChanged();
        }
    }

    private bool CanRunReport() => !IsReportRunning && !string.IsNullOrWhiteSpace(ReportInputPath) && !string.IsNullOrWhiteSpace(ReportOutputPath);

    [RelayCommand(CanExecute = nameof(CanRunReport))]
    private async Task RunReportAsync()
    {
        IsReportRunning = true;
        RunReportCommand.NotifyCanExecuteChanged();
        ReportProgress = 0;
        ReportFiles.Clear();
        ReportStatus = "正在扫描输入文件夹...";

        try
        {
            void Report(InferenceProgress p) =>
                Application.Current.Dispatcher.Invoke(() =>
                {
                    if (p.Progress is double v) ReportProgress = v * 100;
                    if (!string.IsNullOrEmpty(p.Message)) ReportStatus = p.Message!;
                });

            var result = await _batchReport.RunAsync(ReportInputPath, ReportOutputPath, Report);
            if (result?.Task == "report" && result.Mask is { } rep)
            {
                ReportStatus = $"批量报告完成：{rep}";
                var dir = Path.GetDirectoryName(rep) ?? ReportOutputPath;
                ReportFiles.Clear();
                foreach (var ext in new[] { ".csv", ".json", ".html" })
                {
                    var f = Path.Combine(dir, "batch_report" + ext);
                    if (File.Exists(f))
                        ReportFiles.Add(new ReportFileItem
                        {
                            Name = Path.GetFileName(f),
                            FullPath = f,
                            SizeBytes = new FileInfo(f).Length
                        });
                }
            }
        }
        catch (Exception ex)
        {
            ReportStatus = $"出错：{ex.Message}";
        }
        finally
        {
            IsReportRunning = false;
            RunReportCommand.NotifyCanExecuteChanged();
        }
    }

    // ========== 病变分级模块（DR 5 级） ==========
    [ObservableProperty]
    private string _gradeInputPath = "";

    [ObservableProperty]
    private BitmapImage? _gradeOriginalImage;

    [ObservableProperty]
    private string _gradeWeightsPath = "";  // 空 = 自动查找 weights/ 或回退占位

    [ObservableProperty]
    private string _gradeDevice = "cpu";

    [ObservableProperty]
    private double _gradeProgress;

    [ObservableProperty]
    private string _gradeStatus = "请选择一张眼底彩图进行 DR 分级";

    [ObservableProperty]
    private bool _isGrading;

    [ObservableProperty]
    private ObservableCollection<GradeBarItem> _gradeBars = new();

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(GradeResultVisibility))]
    [NotifyPropertyChangedFor(nameof(GradeLabelText))]
    [NotifyPropertyChangedFor(nameof(GradeConfidenceText))]
    [NotifyPropertyChangedFor(nameof(GradeModeText))]
    private DrGradeResult? _gradeResult;

    public string GradeLabelText =>
        GradeResult is { } r ? $"{r.LabelZh}（{r.Label}）" : "—";

    public string GradeConfidenceText =>
        GradeResult is { } r ? $"{r.Confidence * 100:F1}%" : "—";

    public string GradeModeText =>
        GradeResult is { } r ? (r.Mode == "real" ? "真实开源权重" : "占位演示（未加载权重，无临床意义）") : "";

    public Visibility GradeResultVisibility =>
        GradeResult is { } ? Visibility.Visible : Visibility.Collapsed;

    [RelayCommand]
    private void PickGradeFile()
    {
        var dlg = new OpenFileDialog
        {
            Filter = "眼底图像 (*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp)|*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp|所有文件 (*.*)|*.*"
        };
        if (dlg.ShowDialog() == true)
        {
            GradeInputPath = dlg.FileName;
            GradeOriginalImage = LoadBitmap(GradeInputPath);
            GradeResult = null;   // 清空旧分级结果
            GradeStatus = $"已选择：{Path.GetFileName(GradeInputPath)}";
        }
    }

    [RelayCommand]
    private void PickWeightsFile()
    {
        var dlg = new OpenFileDialog
        {
            Filter = "模型权重 (*.pt;*.pth;*.ckpt)|*.pt;*.pth;*.ckpt|所有文件 (*.*)|*.*"
        };
        if (dlg.ShowDialog() == true)
            GradeWeightsPath = dlg.FileName;
    }

    private bool CanGrade() => !IsGrading && !string.IsNullOrWhiteSpace(GradeInputPath);

    [RelayCommand(CanExecute = nameof(CanGrade))]
    private async Task RunGradeAsync()
    {
        IsGrading = true;
        RunGradeCommand.NotifyCanExecuteChanged();
        GradeProgress = 0;
        GradeResult = null;
        GradeBars.Clear();

        try
        {
            var result = await _grading.RunAsync(
                GradeInputPath, GradeWeightsPath, GradeDevice,
                onProgress: p =>
                {
                    Application.Current.Dispatcher.Invoke(() =>
                    {
                        if (p.Progress is double v) GradeProgress = v;
                        if (!string.IsNullOrEmpty(p.Message)) GradeStatus = p.Message!;
                    });
                });

            if (result is not null)
            {
                GradeResult = result;
                var labels = new[] { "无 DR", "轻度", "中度", "重度", "增殖期" };
                if (result.Classes is not null)
                {
                    for (var i = 0; i < result.Classes.Length; i++)
                        GradeBars.Add(new GradeBarItem
                        {
                            Label = labels[i],
                            Probability = result.Classes[i]
                        });
                }
                GradeStatus = result.Mode == "real"
                    ? $"分级完成：{result.LabelZh}（{result.Label}），置信度 {result.Confidence * 100:F1}%"
                    : "占位演示完成（未加载真实权重，结果无临床意义）";
            }
        }
        catch (Exception ex)
        {
            GradeStatus = $"出错：{ex.Message}";
        }
        finally
        {
            IsGrading = false;
            RunGradeCommand.NotifyCanExecuteChanged();
        }
    }

    // ========== 病灶分类（启发式图像处理，4种病变） ==========
    [ObservableProperty]
    private string _lesionInputPath = "";

    [ObservableProperty]
    private BitmapImage? _lesionOriginalImage;

    [ObservableProperty]
    private bool _isLesionRunning;

    [ObservableProperty]
    private string _lesionStatus = "请选择一张眼底图进行病灶分析";

    [ObservableProperty]
    private ObservableCollection<LesionItem> _lesionResults = new();

    public Visibility LesionResultVisibility =>
        LesionResults.Count > 0 ? Visibility.Visible : Visibility.Collapsed;

    [RelayCommand]
    private void PickLesionFile()
    {
        var dlg = new OpenFileDialog
        {
            Filter = "眼底图像 (*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp;*.ppm)|*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp;*.ppm|所有文件 (*.*)|*.*"
        };
        if (dlg.ShowDialog() == true)
        {
            LesionInputPath = dlg.FileName;
            LesionOriginalImage = LoadBitmap(LesionInputPath);
            LesionResults.Clear();  // 清空旧病灶结果
            LesionStatus = $"已选择：{Path.GetFileName(LesionInputPath)}";
        }
    }

    private bool CanLesion() => !IsLesionRunning && !string.IsNullOrWhiteSpace(LesionInputPath);

    [RelayCommand(CanExecute = nameof(CanLesion))]
    private async Task RunLesionAsync()
    {
        IsLesionRunning = true;
        RunLesionCommand.NotifyCanExecuteChanged();
        LesionResults.Clear();

        try
        {
            var items = await Task.Run(() => _lesion.Analyze(LesionInputPath));
            foreach (var item in items)
                LesionResults.Add(item);
            var detected = items.Where(i => i.Score > 0.15).ToList();
            LesionStatus = detected.Count > 0
                ? $"检测完成：{string.Join("、", detected.Select(d => d.Name.Split(' ')[0]))}"
                : "未检测到明显病灶";
        }
        catch (Exception ex)
        {
            LesionStatus = $"出错：{ex.Message}";
        }
        finally
        {
            IsLesionRunning = false;
            RunLesionCommand.NotifyCanExecuteChanged();
        }
    }

    // ========== 疾病筛查（OcuNetV4 30类多标签） ==========
    [ObservableProperty]
    private string _screenInputPath = "";

    [ObservableProperty]
    private BitmapImage? _screenOriginalImage;

    [ObservableProperty]
    private bool _isScreening;

    [ObservableProperty]
    private string _screenStatus = "请选择一张眼底图进行疾病筛查";

    [ObservableProperty]
    private ObservableCollection<MultiDiseaseItem> _screenResults = new();

    [ObservableProperty]
    private string _screenSummary = "";

    // 只想看检出的疾病，还是全部 30 类
    [ObservableProperty]
    private bool _showDetectedOnly = true;

    public Visibility ScreenResultVisibility =>
        ScreenResults.Count > 0 ? Visibility.Visible : Visibility.Collapsed;

    public string ScreenModeText =>
        _odirDisease.IsAvailable ? "ODIR Ensemble · 7 类（推荐）"
        : _multiDisease.IsAvailable ? "OcuNetV4 ONNX · 30 类（回退）"
        : "模型未找到";

    public string ScreenSubtitle =>
        _odirDisease.IsAvailable
            ? "ODIR-5K 集成 · 7 类眼底疾病多标签分类（91.5% F1）"
            : "OcuNetV4 · 30 类眼底疾病多标签分类（回退模型）";

    [RelayCommand]
    private void PickScreenFile()
    {
        var dlg = new OpenFileDialog
        {
            Filter = "眼底图像 (*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp;*.ppm)|*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp;*.ppm|所有文件 (*.*)|*.*"
        };
        if (dlg.ShowDialog() == true)
        {
            ScreenInputPath = dlg.FileName;
            ScreenOriginalImage = LoadBitmap(ScreenInputPath);
            ScreenStatus = $"已选择：{Path.GetFileName(ScreenInputPath)}";
        }
    }

    private bool CanScreen() => !IsScreening && !string.IsNullOrWhiteSpace(ScreenInputPath)
        && (_odirDisease.IsAvailable || _multiDisease.IsAvailable);

    [RelayCommand(CanExecute = nameof(CanScreen))]
    private async Task RunScreenAsync()
    {
        IsScreening = true;
        RunScreenCommand.NotifyCanExecuteChanged();
        ScreenResults.Clear();
        ScreenSummary = "";

        try
        {
            // 优先使用 ODIR-5K 集成模型，回退 OcuNetV4
            var activeService = _odirDisease.IsAvailable ? (object)_odirDisease : _multiDisease;
            var result = await Task.Run(() =>
                activeService is OnnxOdirDiseaseService odir
                    ? odir.Predict(ScreenInputPath)
                    : _multiDisease.Predict(ScreenInputPath));

            var detected = result.Items.Where(i => i.Detected).ToList();
            foreach (var item in result.Items)
                ScreenResults.Add(item);

            // 第 0 类 (Disease_Risk) 是整体异常指示器
            var diseaseRisk = result.Items.FirstOrDefault();
            var riskPct = diseaseRisk != null ? (diseaseRisk.Probability * 100).ToString("F0") : "0";

            // 概率最高的 3 个具体疾病（排除 Disease_Risk 自身）
            var topCandidates = result.Items
                .Skip(1)
                .OrderByDescending(i => i.Probability)
                .Take(3)
                .Where(i => i.Probability > 0.01)
                .Select(i => $"{i.NameZh} {i.Probability * 100:F0}%")
                .ToList();

            // 状态文字：综合"疾病风险"和具体疾病候选
            string summary;
            if (detected.Count > 0)
            {
                summary = $"检出 {detected.Count} 种病变：{string.Join("、", detected.Take(5).Select(d => d.NameZh))}";
            }
            else if (topCandidates.Count > 0)
            {
                summary = $"疾病风险 {riskPct}%；候选：{string.Join("、", topCandidates)}";
            }
            else
            {
                summary = diseaseRisk != null && diseaseRisk.Probability > 0.3
                    ? $"疾病风险 {riskPct}%：可能存在轻度异常，建议结合临床判断"
                    : "未检出明显病变";
            }
            ScreenSummary = summary;
            ScreenStatus = summary;
        }
        catch (Exception ex)
        {
            ScreenStatus = $"出错：{ex.Message}";
        }
        finally
        {
            IsScreening = false;
            RunScreenCommand.NotifyCanExecuteChanged();
        }
    }

    // 显式通知：当 CanExecute 依赖的属性变化时，重新评估命令可用性。
    // CommunityToolkit.Mvvm 源生成器通常会自动处理，但显式调用可避免某些版本/边界下按钮不启用的 bug。
    partial void OnDiscCupInputPathChanged(string value) => RunDiscCupCommand.NotifyCanExecuteChanged();

    partial void OnDiscCupTaskTypeChanged(string value)
    {
        // 切换视盘/视杯时清空旧的分割结果
        DiscCupPreviewImage = null;
        Cdr = null;
    }
    partial void OnVesselInputPathChanged(string value) => RunVesselCommand.NotifyCanExecuteChanged();
    partial void OnAvInputPathChanged(string value) => RunAvCommand.NotifyCanExecuteChanged();
    partial void OnQuantInputPathChanged(string value) => RunQuantCommand.NotifyCanExecuteChanged();
    partial void OnReportInputPathChanged(string value) => RunReportCommand.NotifyCanExecuteChanged();
    partial void OnReportOutputPathChanged(string value) => RunReportCommand.NotifyCanExecuteChanged();
    partial void OnGradeInputPathChanged(string value) => RunGradeCommand.NotifyCanExecuteChanged();
    partial void OnLesionInputPathChanged(string value) => RunLesionCommand.NotifyCanExecuteChanged();
    partial void OnScreenInputPathChanged(string value) => RunScreenCommand.NotifyCanExecuteChanged();

    partial void OnIsRunningChanged(bool value)
    {
        RunDiscCupCommand.NotifyCanExecuteChanged();
        RunVesselCommand.NotifyCanExecuteChanged();
        RunAvCommand.NotifyCanExecuteChanged();
        RunQuantCommand.NotifyCanExecuteChanged();
    }

    partial void OnIsReportRunningChanged(bool value) => RunReportCommand.NotifyCanExecuteChanged();
    partial void OnIsGradingChanged(bool value) => RunGradeCommand.NotifyCanExecuteChanged();
    partial void OnIsLesionRunningChanged(bool value) => RunLesionCommand.NotifyCanExecuteChanged();
    partial void OnIsScreeningChanged(bool value) => RunScreenCommand.NotifyCanExecuteChanged();

    [RelayCommand]
    private void OpenReportFile(ReportFileItem? item)
    {
        if (item is null || !File.Exists(item.FullPath)) return;
        try
        {
            System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(item.FullPath) { UseShellExecute = true });
        }
        catch (Exception ex)
        {
            ReportStatus = $"无法打开文件：{ex.Message}";
        }
    }

    [RelayCommand]
    private void OpenReportFolder()
    {
        if (string.IsNullOrWhiteSpace(ReportOutputPath) || !Directory.Exists(ReportOutputPath)) return;
        try
        {
            System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(ReportOutputPath) { UseShellExecute = true });
        }
        catch (Exception ex)
        {
            ReportStatus = $"无法打开文件夹：{ex.Message}";
        }
    }
    private static BitmapImage LoadBitmap(string path)
    {
        // 用 OpenCV 读图（支持 TIFF/CMYK/多通道等），编码为 PNG 给 WPF
        // 比直接 WPF UriSource 更兼容（特别是 TIFF）
        using var src = OpenCvSharp.Cv2.ImRead(path, OpenCvSharp.ImreadModes.Color);
        if (src.Empty())
            throw new InvalidOperationException($"无法读取图像: {path}");

        // OpenCV 编码为 PNG → 内存流 → BitmapImage
        OpenCvSharp.Cv2.ImEncode(".png", src, out var buf);
        var ms = new MemoryStream(buf);
        ms.Position = 0;

        var bmp = new BitmapImage();
        bmp.BeginInit();
        bmp.CacheOption = BitmapCacheOption.OnLoad;
        bmp.StreamSource = ms;
        bmp.EndInit();
        bmp.Freeze();
        return bmp;
    }
}
