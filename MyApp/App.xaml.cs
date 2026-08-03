using Microsoft.Extensions.DependencyInjection;
using MyApp.Services;
using MyApp.ViewModels;
using Serilog;
using System;
using System.IO;
using System.Windows;
using System.Windows.Threading;

namespace MyApp;

public partial class App : Application
{
    public static ServiceProvider Services { get; private set; } = null!;

    protected override void OnStartup(StartupEventArgs e)
    {
        // 全局兜底：非 UI 线程 / 原生损坏状态异常也写日志并尽量弹窗（避免静默退出看不到原因）
        AppDomain.CurrentDomain.UnhandledException += OnUnhandledException;
        TaskScheduler.UnobservedTaskException += OnUnobservedTaskException;

        try
        {
            // 1) 日志
            Log.Logger = new LoggerConfiguration()
                .WriteTo.File("logs/app-.log", rollingInterval: RollingInterval.Day)
                .CreateLogger();

            // 2) 项目根目录 (E:\FundusSeg)
            var projectRoot = Path.GetFullPath(Path.Combine(
                AppContext.BaseDirectory, "..", "..", "..", ".."));
            var pythonDir = Path.Combine(projectRoot, "python");
            var weightsDir = Path.Combine(pythonDir, "weights");

            var pythonExe = @"C:\Users\chang\miniconda3\python.exe";  // 本地 conda
            var inferScript = Path.Combine(pythonDir, "infer.py");
            var classifyScript = Path.Combine(pythonDir, "classify_dr.py");

            // 3) 注册服务
            var services = new ServiceCollection();
            services.AddSingleton(Log.Logger);
            services.AddSingleton(new PythonInferenceService(pythonExe, inferScript));

            // 兜底 Python 分类服务
            var classifyService = new PythonClassificationService(pythonExe, classifyScript);
            services.AddSingleton(classifyService);

            // C# ONNX 主推理路径
            var onnxModelPath = Path.Combine(weightsDir, "dr_grading.onnx");
            var onnxService = new OnnxDrGradingService(onnxModelPath);
            services.AddSingleton(onnxService);

            // 混合编排器：ONNX 优先 → Python 兜底
            services.AddSingleton(new DrGradingService(classifyService, onnxService));

            // 多疾病分类：优先使用 ODIR-5K 集成模型（7 类，91% F1），回退 OcuNetV4（30 类）
            var odirOnnxPath = Path.Combine(weightsDir, "odir_ensemble.onnx");
            var multiOnnxPath = Path.Combine(weightsDir, "ocunet_v4.onnx");
            services.AddSingleton(new OnnxOdirDiseaseService(odirOnnxPath));
            services.AddSingleton(new OnnxMultiDiseaseService(multiOnnxPath));

            // 血管分割：C# 原生 ONNX（零 Python / 零子进程）
            var vesselOnnxPath = Path.Combine(weightsDir, "vessel.onnx");
            services.AddSingleton(new OnnxVesselSegService(vesselOnnxPath));

            // 视盘/视杯分割：C# 原生 ONNX（零 Python / 零子进程）
            //   把真实权重 disc_cup.onnx 放进 weights/ 即自动启用，否则回退 Python 后端。
            var discCupOnnxPath = Path.Combine(weightsDir, "disc_cup.onnx");
            services.AddSingleton(new OnnxDiscCupSegService(discCupOnnxPath));

            // 病变分割：C# 原生 ONNX（零 Python / 零子进程）
            //   5 类 (0背景/1微动脉瘤/2出血/3硬性渗出/4棉絮斑)
            //   把真实权重 lesion.onnx 放进 weights/ 即自动启用，否则回退 Python 后端。
            var lesionOnnxPath = Path.Combine(weightsDir, "lesion.onnx");
            services.AddSingleton(new OnnxLesionSegService(lesionOnnxPath));

            // 动静脉(A/V)分割：C# 原生 ONNX（零 Python / 零子进程）
            //   RRWNet(RITE 权重导出 av.onnx)，输出 [artery, vein, blood_vessel] 三通道。
            //   把 av.onnx 放进 weights/ 即自动启用，否则回退 Python 后端（Python 端暂未实现 av）。
            var avOnnxPath = Path.Combine(weightsDir, "av.onnx");
            services.AddSingleton(new OnnxAVSegService(avOnnxPath));

            // 血管量化：C# 原生 ONNX（零 Python / 零子进程）
            //   基于 av.onnx（血管/动脉/静脉三通道），计算 AVR、密度、弯曲度、分形维数、分支数。
            services.AddSingleton(new OnnxVesselQuantService(avOnnxPath));

            // 批量结构化报告：编排以上各服务，合并为 batch_report.csv/.json/.html（三件套）。
            //   依赖前面的单图服务，由 DI 自动注入（均为已注册的 Singleton）。
            services.AddSingleton<OnnxBatchReportService>();

            // 启发式病灶检测（图像处理，无需模型）
            services.AddSingleton<HeuristicLesionService>();

            services.AddSingleton<MainViewModel>();
            Services = services.BuildServiceProvider();

            // 4) 启动主窗口
            var main = new MainWindow();
            main.Show();
        }
        catch (Exception ex)
        {
            WriteCrashLog("OnStartup", ex);
            MessageBox.Show(
                "应用启动失败：\n" + ex.Message + "\n\n详细错误已写入 logs/crash.log",
                "FundusSeg 启动错误", MessageBoxButton.OK, MessageBoxImage.Error);
            Shutdown(1);
            return;
        }

        base.OnStartup(e);
    }

    private void App_OnDispatcherUnhandledException(object sender, DispatcherUnhandledExceptionEventArgs e)
    {
        WriteCrashLog("DispatcherUnhandledException", e.Exception);
        try
        {
            MessageBox.Show(
                "运行时错误：\n" + e.Exception.Message + "\n\n详细错误已写入 logs/crash.log",
                "FundusSeg 错误", MessageBoxButton.OK, MessageBoxImage.Error);
        }
        catch { }
        e.Handled = true;
        Shutdown(1);
    }

    private void OnUnhandledException(object sender, UnhandledExceptionEventArgs e)
    {
        WriteCrashLog("AppDomain.UnhandledException", e.ExceptionObject as Exception);
        try
        {
            MessageBox.Show(
                "发生严重错误（可能来自原生层）：\n" + (e.ExceptionObject as Exception)?.Message +
                "\n\n详细错误已写入 logs/crash.log",
                "FundusSeg 严重错误", MessageBoxButton.OK, MessageBoxImage.Error);
        }
        catch { }
    }

    private void OnUnobservedTaskException(object? sender, UnobservedTaskExceptionEventArgs e)
    {
        WriteCrashLog("TaskScheduler.UnobservedTaskException", e.Exception);
        e.SetObserved();
    }

    private void WriteCrashLog(string where, Exception? ex)
    {
        try
        {
            var root = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
            var dir = Path.Combine(root, "logs");
            Directory.CreateDirectory(dir);
            var stamp = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss");
            var text = $"[{stamp}] {where}\n{ex}\n\n";
            File.AppendAllText(Path.Combine(dir, "crash.log"), text);
        }
        catch { /* 尽力而为，忽略日志自身失败 */ }
    }

    protected override void OnExit(ExitEventArgs e)
    {
        Log.CloseAndFlush();
        base.OnExit(e);
    }
}
