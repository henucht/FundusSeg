using Microsoft.Extensions.DependencyInjection;
using MyApp.Services;

var services = new ServiceCollection();
var projectRoot = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
var weightsDir = Path.Combine(projectRoot, "python", "weights");
services.AddSingleton(new OnnxVesselQuantService(Path.Combine(weightsDir, "av.onnx")));
services.AddSingleton(new OnnxDrGradingService(Path.Combine(weightsDir, "dr_grading.onnx")));
services.AddSingleton(new OnnxMultiDiseaseService(Path.Combine(weightsDir, "ocunet_v4.onnx")));
services.AddSingleton<OnnxDiscCupSegService>(_ => new OnnxDiscCupSegService(Path.Combine(weightsDir, "disc_cup.onnx")));
services.AddSingleton<OnnxLesionSegService>(_ => new OnnxLesionSegService(Path.Combine(weightsDir, "lesion.onnx")));
services.AddSingleton<OnnxBatchReportService>();
var sp = services.BuildServiceProvider();

var batch = sp.GetRequiredService<OnnxBatchReportService>();
Console.WriteLine($"BatchReport.IsAvailable = {batch.IsAvailable}");

var inputDir = args.Length > 0 ? args[0] : Path.Combine(projectRoot, "_previews", "batch_test");
var outputDir = Path.Combine(projectRoot, "_previews", "batch_report_out");
Directory.CreateDirectory(outputDir);

Console.WriteLine($"inputDir = {inputDir}");
Console.WriteLine($"outputDir = {outputDir}");
Console.WriteLine("starting batch report...");
var sw = System.Diagnostics.Stopwatch.StartNew();

try
{
    var result = await batch.RunAsync(inputDir, outputDir, p =>
        Console.WriteLine($"  [{p.Stage}] {p.Progress*100:F0}% - {p.Message}"));
    Console.WriteLine($"DONE in {sw.Elapsed.TotalSeconds:F1}s, result.Task={result?.Task}");
}
catch (Exception ex)
{
    Console.WriteLine($"EXCEPTION: {ex.GetType().Name}: {ex.Message}");
    Console.WriteLine(ex.StackTrace);
}
