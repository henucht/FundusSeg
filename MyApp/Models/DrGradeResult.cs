using System.Text.Json.Serialization;

namespace MyApp.Models;

// DR 5 级分级结果，对应 Python classify_dr.py 的 done 行 JSON。
public class DrGradeResult
{
    // 5 类概率：无 DR / 轻度 / 中度 / 重度 / 增殖期（5 类模型时有值）
    public double[]? Classes { get; set; }

    // 回归原始分数（1 维回归模型时有值，通过阈值映射到 5 级）
    public double? Score { get; set; }

    public int Predicted { get; set; }

    public string? Label { get; set; }

    [JsonPropertyName("label_zh")]
    public string? LabelZh { get; set; }

    public double Confidence { get; set; }

    // "onnx" = C# ONNX 推理, "real" = Python torch 推理, "placeholder" = 占位回退
    public string? Mode { get; set; }
}
