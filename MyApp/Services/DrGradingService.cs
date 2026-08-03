using MyApp.Models;

namespace MyApp.Services;

// DR 5 级分级推理编排器：C# ONNX 主路径 + Python 子进程兜底。
public class DrGradingService
{
    private readonly OnnxDrGradingService? _onnx;
    private readonly PythonClassificationService _python;

    // 当前用的推理模式（给 UI 展示）
    public string CurrentMode => _onnx?.IsAvailable == true ? "onnx" : "python";

    public DrGradingService(PythonClassificationService python,
                            OnnxDrGradingService? onnx = null)
    {
        _python = python;
        _onnx = onnx;
    }

    public async Task<DrGradeResult?> RunAsync(
        string inputPath,
        string weights,
        string device,
        Action<ClassificationProgress> onProgress,
        CancellationToken ct = default)
    {
        // 主路径：C# ONNX Runtime（零 Python / 零 torch）
        if (_onnx?.IsAvailable == true)
        {
            onProgress(new ClassificationProgress
            {
                Progress = 10,
                Message = "C# ONNX 推理中（零 Python / 零 torch）…",
            });

            try
            {
                // ONNX 推理是纯 C# 同步操作，扔到线程池跑，不阻塞 UI
                var result = await Task.Run(() => _onnx.Predict(inputPath), ct);

                onProgress(new ClassificationProgress
                {
                    Progress = 100,
                    Message = $"完成（ONNX，{result.LabelZh}，置信度 {result.Confidence * 100:F1}%）",
                    Done = true,
                    Result = result,
                });

                return result;
            }
            catch (Exception ex)
            {
                onProgress(new ClassificationProgress
                {
                    Progress = 5,
                    Message = $"ONNX 推理失败，回退 Python 兜底：{ex.Message}",
                });
                // 继续往下走 Python 兜底
            }
        }
        else
        {
            onProgress(new ClassificationProgress
            {
                Progress = 5,
                Message = "未找到 ONNX 模型，走 Python 兜底路径",
            });
        }

        // 兜底路径：Python 子进程（C 盘 miniconda torch 或占位模式）
        return await _python.RunAsync(inputPath, weights, device, onProgress, ct);
    }
}
