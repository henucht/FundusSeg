using Microsoft.Extensions.DependencyInjection;
using MyApp.Models;
using MyApp.Services;
using MyApp.ViewModels;
using System.Diagnostics;
using System.IO;
using System.Windows.Threading;

namespace MyApp.TestCli;

public class Program
{
    public static async Task<int> Main(string[] args)
    {
        Console.WriteLine("=== FundusSeg 服务集成测试 ===");

        var projectRoot = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
        var pythonDir = Path.Combine(projectRoot, "python");
        var weightsDir = Path.Combine(pythonDir, "weights");

        var imageDir = Path.Combine(projectRoot, "dataset", "OpenDataLab___RITE", "sample", "image");
        var sampleImg = Path.Combine(imageDir, "sample_0.png");
        if (!File.Exists(sampleImg))
        {
            Console.WriteLine($"[SKIP] 找不到测试图：{sampleImg}");
            return 1;
        }

        var outDir = Path.Combine(projectRoot, "_previews", "test_cli");
        Directory.CreateDirectory(outDir);

        var pythonExe = args.Length > 0 ? NormalizePath(args[0]) : @"C:\Users\chang\miniconda3\envs\torch\python.exe";
        var inferScript = Path.Combine(pythonDir, "infer.py");
        var classifyScript = Path.Combine(pythonDir, "classify_dr.py");

        var services = new ServiceCollection();
        var pythonInference = new PythonInferenceService(pythonExe, inferScript);
        services.AddSingleton(pythonInference);
        var classifyService = new PythonClassificationService(pythonExe, classifyScript);
        services.AddSingleton(classifyService);

        var onnxService = new OnnxDrGradingService(Path.Combine(weightsDir, "dr_grading.onnx"));
        services.AddSingleton(onnxService);
        services.AddSingleton(new DrGradingService(classifyService, onnxService));

        services.AddSingleton(new OnnxMultiDiseaseService(Path.Combine(weightsDir, "ocunet_v4.onnx")));
        services.AddSingleton(new OnnxOdirDiseaseService(Path.Combine(weightsDir, "odir_ensemble.onnx")));
        services.AddSingleton(new OnnxVesselSegService(Path.Combine(weightsDir, "vessel.onnx")));
        services.AddSingleton(new OnnxDiscCupSegService(Path.Combine(weightsDir, "disc_cup.onnx")));
        services.AddSingleton(new OnnxLesionSegService(Path.Combine(weightsDir, "lesion.onnx")));

        var avOnnxPath = Path.Combine(weightsDir, "av.onnx");
        services.AddSingleton(new OnnxAVSegService(avOnnxPath));
        services.AddSingleton(new OnnxVesselQuantService(avOnnxPath));
        services.AddSingleton<OnnxBatchReportService>();
        services.AddSingleton<HeuristicLesionService>();

        var provider = services.BuildServiceProvider();

        var results = new List<TestResult>();
        var stopwatch = Stopwatch.StartNew();

        // 0. UI 按钮命令 CanExecute 验证（模拟用户选图后按钮是否可点）
        results.Add(await TestServiceAsync("UI Command CanExecute", () =>
        {
            // 需要 WPF Dispatcher 才能在后台构造 ViewModel（部分属性使用 Visibility 等 WPF 类型）
            var tcs = new TaskCompletionSource<(bool ok, string msg)>();
            var th = new Thread(() =>
            {
                try
                {
                    var vm = new MainViewModel(
                        provider.GetRequiredService<PythonInferenceService>(),
                        provider.GetRequiredService<OnnxVesselSegService>(),
                        provider.GetRequiredService<OnnxDiscCupSegService>(),
                        provider.GetRequiredService<OnnxLesionSegService>(),
                        provider.GetRequiredService<OnnxAVSegService>(),
                        provider.GetRequiredService<OnnxVesselQuantService>(),
                        provider.GetRequiredService<OnnxBatchReportService>(),
                        provider.GetRequiredService<DrGradingService>(),
                        provider.GetRequiredService<OnnxMultiDiseaseService>(),
                        provider.GetRequiredService<OnnxOdirDiseaseService>(),
                        provider.GetRequiredService<HeuristicLesionService>());

                    // 初始状态：未选图，按钮应禁用
                    bool beforeOk = !vm.RunDiscCupCommand.CanExecute(null)
                                     && !vm.RunVesselCommand.CanExecute(null)
                                     && !vm.RunAvCommand.CanExecute(null)
                                     && !vm.RunQuantCommand.CanExecute(null)
                                     && !vm.RunReportCommand.CanExecute(null)
                                     && !vm.RunGradeCommand.CanExecute(null)
                                     && !vm.RunLesionCommand.CanExecute(null)
                                     && !vm.RunScreenCommand.CanExecute(null);

                    // 模拟选图
                    vm.DiscCupInputPath = sampleImg;
                    vm.VesselInputPath = sampleImg;
                    vm.AvInputPath = sampleImg;
                    vm.QuantInputPath = sampleImg;
                    vm.GradeInputPath = sampleImg;
                    vm.LesionInputPath = sampleImg;
                    vm.ScreenInputPath = sampleImg;
                    vm.ReportInputPath = imageDir;
                    vm.ReportOutputPath = outDir;

                    // 选图后：按钮应启用（screen 还需模型可用，但初始状态检测为零）
                    bool afterOk = vm.RunDiscCupCommand.CanExecute(null)
                                   && vm.RunVesselCommand.CanExecute(null)
                                   && vm.RunAvCommand.CanExecute(null)
                                   && vm.RunQuantCommand.CanExecute(null)
                                   && vm.RunReportCommand.CanExecute(null)
                                   && vm.RunGradeCommand.CanExecute(null)
                                   && vm.RunLesionCommand.CanExecute(null)
                                   && vm.RunScreenCommand.CanExecute(null);

                    // 验证派生属性通知：设置 GradeResult 后 GradeResultVisibility 应为 Visible
                    vm.GradeResult = new DrGradeResult
                    {
                        Label = "No DR",
                        LabelZh = "无 DR",
                        Confidence = 0.865,
                        Classes = new[] { 0.865, 0.1, 0.02, 0.01, 0.005 }
                    };
                    bool gradeVisOk = vm.GradeResultVisibility == System.Windows.Visibility.Visible;
                    bool gradeLabelOk = vm.GradeLabelText == "无 DR（No DR）";

                    tcs.SetResult((beforeOk && afterOk && gradeVisOk && gradeLabelOk,
                        $"beforeDisabled={beforeOk}, afterEnabled={afterOk}, gradeVis={gradeVisOk}, gradeLabel={gradeLabelOk}"));
                }
                catch (Exception ex)
                {
                    tcs.SetResult((false, $"EXCEPTION: {ex.Message}"));
                }
                Dispatcher.CurrentDispatcher.InvokeShutdown();
            });
            th.SetApartmentState(ApartmentState.STA);
            th.Start();
            return tcs.Task;
        }));

        // 1. 启发式病灶检测
        results.Add(await TestServiceAsync("Lesion (Heuristic)", () =>
        {
            var svc = provider.GetRequiredService<HeuristicLesionService>();
            var items = svc.Analyze(sampleImg);
            return Task.FromResult<(bool ok, string msg)>((items.Count > 0, $"items={items.Count}"));
        }));

        // 2. DR 分级
        results.Add(await TestServiceAsync("DR Grading", async () =>
        {
            var svc = provider.GetRequiredService<DrGradingService>();
            var r = await svc.RunAsync(sampleImg, "", "cpu", p => Console.WriteLine($"  [DR] {p.Message} {p.Progress * 100:F0}%"));
            return (r != null, r is { } v ? $"label={v.LabelZh}, conf={v.Confidence:P1}" : "null");
        }));

        // 3. 30 类多病筛查
        results.Add(await TestServiceAsync("Multi-Disease Screening", async () =>
        {
            var svc = provider.GetRequiredService<OnnxMultiDiseaseService>();
            if (!svc.IsAvailable) return (false, "model missing");
            var r = await Task.Run(() => svc.Predict(sampleImg));
            return (r != null, $"detected={r.Items.Count(i => i.Detected)}");
        }));

        // 4. 血管分割（vessel.onnx）
        results.Add(await TestServiceAsync("Vessel Segmentation", async () =>
        {
            var svc = provider.GetRequiredService<OnnxVesselSegService>();
            if (!svc.IsAvailable) return (false, "model missing");
            var r = await svc.RunAsync(sampleImg, outDir, p => Console.WriteLine($"  [Vessel] {p.Message} {p.Progress * 100:F0}%"));
            return (r != null && File.Exists(r.PreviewOverlay ?? ""), r?.PreviewOverlay ?? "null");
        }));

        // 5. 动静脉 A/V
        results.Add(await TestServiceAsync("AV Segmentation", async () =>
        {
            var svc = provider.GetRequiredService<OnnxAVSegService>();
            if (!svc.IsAvailable) return (false, "model missing");
            var r = await svc.RunAsync(sampleImg, outDir, p => Console.WriteLine($"  [AV] {p.Message} {p.Progress * 100:F0}%"));
            return (r != null && File.Exists(r.PreviewOverlay ?? ""), r?.PreviewOverlay ?? "null");
        }));

        // 6. 血管量化
        results.Add(await TestServiceAsync("Vessel Quantification", async () =>
        {
            var svc = provider.GetRequiredService<OnnxVesselQuantService>();
            if (!svc.IsAvailable) return (false, "model missing");
            var r = await svc.RunAsync(sampleImg, outDir, p => Console.WriteLine($"  [Quant] {p.Message} {p.Progress * 100:F0}%"));
            var ok = r != null && r.VesselDensity > 0 && r.Avr > 0;
            return (ok, r is { } v ? $"density={v.VesselDensity:F2}%, avr={v.Avr:F2}, tort={v.Tortuosity:F2}, fractal={v.FractalDimension:F2}, branches={v.BranchPoints}" : "null");
        }));

        // 7. 批量报告（仅 3 张图）
        results.Add(await TestServiceAsync("Batch Report (3 imgs)", async () =>
        {
            var svc = provider.GetRequiredService<OnnxBatchReportService>();
            if (!svc.IsAvailable) return (false, "model missing");
            var batchIn = Path.Combine(outDir, "batch_in");
            var batchOut = Path.Combine(outDir, "batch_report");
            Directory.CreateDirectory(batchIn);
            Directory.CreateDirectory(batchOut);
            foreach (var f in Directory.GetFiles(imageDir).Take(3))
            {
                var dest = Path.Combine(batchIn, Path.GetFileName(f));
                if (!File.Exists(dest)) File.Copy(f, dest);
            }
            var r = await svc.RunAsync(batchIn, batchOut, p => Console.WriteLine($"  [Report] {p.Message} {p.Progress * 100:F0}%"));
            var ok = r != null && File.Exists(r.Mask ?? "");
            return (ok, r?.Mask ?? "null");
        }));

        // 8. 视盘/视杯：原生 ONNX 优先，缺失则回退 Python 后端
        results.Add(await TestServiceAsync("Disc/Cup Segmentation", async () =>
        {
            var svc = provider.GetRequiredService<OnnxDiscCupSegService>();
            if (svc.IsAvailable)
            {
                var r = await svc.RunAsync(sampleImg, outDir, "disc", p => Console.WriteLine($"  [DiscCup] {p.Message} {p.Progress * 100:F0}%"));
                return (r != null && File.Exists(r.PreviewOverlay ?? ""), r?.PreviewOverlay ?? "native onnx");
            }
            Console.WriteLine("  [DiscCup] ONNX 模型缺失，回退 Python 后端...");
            var r2 = await pythonInference.RunAsync(sampleImg, outDir, "disc", "cpu", p => Console.WriteLine($"  [DiscCup-py] {p.Message} {p.Progress * 100:F0}%"));
            return (r2 != null && File.Exists(r2.PreviewOverlay ?? ""), r2?.PreviewOverlay ?? "python fallback");
        }));

        // 9. 病变分割：原生 ONNX 优先，缺失则回退 Python 后端
        results.Add(await TestServiceAsync("Lesion Segmentation", async () =>
        {
            var svc = provider.GetRequiredService<OnnxLesionSegService>();
            if (svc.IsAvailable)
            {
                var r = await svc.RunAsync(sampleImg, outDir, "lesion", p => Console.WriteLine($"  [LesionSeg] {p.Message} {p.Progress * 100:F0}%"));
                return (r != null && File.Exists(r.PreviewOverlay ?? ""), r?.PreviewOverlay ?? "native onnx");
            }
            Console.WriteLine("  [LesionSeg] ONNX 模型缺失，回退 Python 后端...");
            var r2 = await pythonInference.RunAsync(sampleImg, outDir, "lesion", "cpu", p => Console.WriteLine($"  [LesionSeg-py] {p.Message} {p.Progress * 100:F0}%"));
            return (r2 != null && File.Exists(r2.PreviewOverlay ?? ""), r2?.PreviewOverlay ?? "python fallback");
        }));

        stopwatch.Stop();

        Console.WriteLine("\n=== 测试结果 ===");
        foreach (var r in results)
            Console.WriteLine($"{(r.Ok ? "✅" : "❌")} {r.Name,-30} {r.Message}");

        var passed = results.Count(r => r.Ok);
        Console.WriteLine($"\n通过 {passed}/{results.Count}，耗时 {stopwatch.Elapsed.TotalSeconds:F1}s");
        return passed == results.Count ? 0 : 1;
    }

    private static string NormalizePath(string path)
    {
        if (path.Length >= 3 && path[0] == '/' && char.IsLetter(path[1]) && path[2] == '/')
        {
            var drive = char.ToUpperInvariant(path[1]);
            var rest = path[3..].Replace('/', '\\');
            return $"{drive}:\\{rest}";
        }
        return path;
    }

    private static async Task<TestResult> TestServiceAsync(string name, Func<Task<(bool ok, string msg)>> action)
    {
        try
        {
            Console.WriteLine($"\n[{name}] 开始...");
            var (ok, msg) = await action();
            return new TestResult { Name = name, Ok = ok, Message = msg };
        }
        catch (Exception ex)
        {
            return new TestResult { Name = name, Ok = false, Message = $"EXCEPTION: {ex.Message}" };
        }
    }
}

public class TestResult
{
    public string Name { get; set; } = "";
    public bool Ok { get; set; }
    public string Message { get; set; } = "";
}
