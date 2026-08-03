using System.Text.Json.Serialization;

namespace MyApp.Models;

// 对应 Python 脚本每行输出的 JSON 进度消息
public class InferenceProgress
{
    [JsonPropertyName("stage")]
    public string Stage { get; set; } = "";

    [JsonPropertyName("progress")]
    public double? Progress { get; set; }

    [JsonPropertyName("message")]
    public string? Message { get; set; }

    [JsonPropertyName("task")]
    public string? Task { get; set; }

    [JsonPropertyName("result")]
    public InferenceResult? Result { get; set; }
}

// stage=done 时携带的结果路径
public class InferenceResult
{
    [JsonPropertyName("mask")]
    public string? Mask { get; set; }

    [JsonPropertyName("preview_orig")]
    public string? PreviewOrig { get; set; }

    [JsonPropertyName("preview_overlay")]
    public string? PreviewOverlay { get; set; }

    // 杯盘比（CDR）：青光眼筛查关键指标，仅视盘/视杯任务返回
    [JsonPropertyName("cdr")]
    public double? Cdr { get; set; }

    [JsonPropertyName("task")]
    public string? Task { get; set; }

    // 动静脉（A/V）分割：动脉 / 静脉像素计数，仅 av 任务返回
    [JsonPropertyName("av_artery")]
    public int? AvArtery { get; set; }

    [JsonPropertyName("av_vein")]
    public int? AvVein { get; set; }

    // 血管量化指标（基于 av.onnx），仅 quant 任务返回
    [JsonPropertyName("vessel_density_pct")]
    public double? VesselDensity { get; set; }

    [JsonPropertyName("artery_density_pct")]
    public double? ArteryDensity { get; set; }

    [JsonPropertyName("vein_density_pct")]
    public double? VeinDensity { get; set; }

    [JsonPropertyName("avr")]
    public double? Avr { get; set; }

    [JsonPropertyName("avr_mean")]
    public double? AvrMean { get; set; }

    [JsonPropertyName("artery_caliber_px")]
    public double? ArteryCaliber { get; set; }

    [JsonPropertyName("vein_caliber_px")]
    public double? VeinCaliber { get; set; }

    [JsonPropertyName("tortuosity")]
    public double? Tortuosity { get; set; }

    [JsonPropertyName("vessel_segments")]
    public int? VesselSegments { get; set; }

    [JsonPropertyName("fractal_dimension")]
    public double? FractalDimension { get; set; }

    [JsonPropertyName("branch_points")]
    public int? BranchPoints { get; set; }
}
