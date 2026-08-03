using MyApp.Models;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace MyApp.Services;

// 负责以子进程方式调用 Python 推理脚本，并逐行解析 stdout 的 JSON 进度。
// 这种「进程调用」桥接方式最简单、无需常驻服务，适合批处理型推理任务。
public class PythonInferenceService
{
    private readonly string _pythonExe;
    private readonly string _scriptPath;

    public PythonInferenceService(string pythonExe, string scriptPath)
    {
        _pythonExe = pythonExe;
        _scriptPath = scriptPath;
    }

    // onProgress 在后台线程回调，UI 层需自行 Dispatcher 切回主线程。
    public async Task<InferenceResult?> RunAsync(
        string inputPath,
        string outputDir,
        string task,
        string device,
        Action<InferenceProgress> onProgress,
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
        psi.ArgumentList.Add("--output");
        psi.ArgumentList.Add(outputDir);
        psi.ArgumentList.Add("--task");
        psi.ArgumentList.Add(task);
        psi.ArgumentList.Add("--device");
        psi.ArgumentList.Add(device);

        using var process = new Process { StartInfo = psi, EnableRaisingEvents = true };
        var stderr = new StringBuilder();
        InferenceResult? result = null;

        process.Start();

        // 后台读取 stderr，便于出错时定位
        var errTask = Task.Run(async () =>
        {
            string? line;
            while ((line = await process.StandardError.ReadLineAsync()) != null)
                stderr.AppendLine(line);
        }, ct);

        // 逐行解析 stdout 的 JSON 进度
        string? outLine;
        while ((outLine = await process.StandardOutput.ReadLineAsync()) != null)
        {
            if (string.IsNullOrWhiteSpace(outLine)) continue;
            InferenceProgress? progress = null;
            try
            {
                progress = JsonSerializer.Deserialize<InferenceProgress>(outLine);
            }
            catch (JsonException)
            {
                // 不是 JSON 的普通打印，忽略或按需当日志处理
            }
            if (progress is null) continue;

            onProgress(progress);
            if (progress.Stage == "done" && progress.Result is not null)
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
