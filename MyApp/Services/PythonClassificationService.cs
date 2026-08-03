using MyApp.Models;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace MyApp.Services;

// 分类任务的逐行进度（与 Python classify_dr.py 的 JSON 协议对应）。
public class ClassificationProgress
{
    public double? Progress { get; set; }
    public string? Message { get; set; }
    public bool? Done { get; set; }
    public DrGradeResult? Result { get; set; }
    public string? Error { get; set; }
}

// 以子进程方式调用 python/classify_dr.py，逐行解析 stdout 的 JSON 进度。
public class PythonClassificationService
{
    private readonly string _pythonExe;
    private readonly string _scriptPath;

    public PythonClassificationService(string pythonExe, string scriptPath)
    {
        _pythonExe = pythonExe;
        _scriptPath = scriptPath;
    }

    public async Task<DrGradeResult?> RunAsync(
        string inputPath,
        string weights,
        string device,
        Action<ClassificationProgress> onProgress,
        CancellationToken ct = default)
    {
        var psi = new ProcessStartInfo
        {
            FileName = _pythonExe,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        psi.ArgumentList.Add(_scriptPath);
        psi.ArgumentList.Add("--input");
        psi.ArgumentList.Add(inputPath);
        psi.ArgumentList.Add("--weights");
        psi.ArgumentList.Add(weights);
        psi.ArgumentList.Add("--device");
        psi.ArgumentList.Add(device);

        using var process = new Process { StartInfo = psi, EnableRaisingEvents = true };
        var stderr = new StringBuilder();
        DrGradeResult? result = null;

        process.Start();

        var errTask = Task.Run(async () =>
        {
            string? line;
            while ((line = await process.StandardError.ReadLineAsync()) != null)
                stderr.AppendLine(line);
        }, ct);

        string? outLine;
        while ((outLine = await process.StandardOutput.ReadLineAsync()) != null)
        {
            if (string.IsNullOrWhiteSpace(outLine)) continue;
            ClassificationProgress? progress = null;
            try
            {
                progress = JsonSerializer.Deserialize<ClassificationProgress>(outLine);
            }
            catch (JsonException)
            {
                // 非 JSON 的普通打印忽略
            }
            if (progress is null) continue;

            if (progress.Error is not null)
                throw new InvalidOperationException($"Python 错误：{progress.Error}\n{stderr}");

            onProgress(progress);
            if (progress.Done == true && progress.Result is not null)
                result = progress.Result;
        }

        await process.WaitForExitAsync(ct);
        await errTask;

        if (process.ExitCode != 0)
            throw new InvalidOperationException(
                $"Python 进程退出码 {process.ExitCode}。\n{stderr}");

        return result;
    }
}
