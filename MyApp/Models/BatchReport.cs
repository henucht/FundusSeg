using System.Text.Json.Serialization;

namespace MyApp.Models;

// 批量结构化报告：一张总表，每行对应一张眼底图的全部分析结果。
// 字段与 python/_batch_report.py 的 COLUMNS / 行字典逐一对齐（JSON 含完整的疾病列表）。

public class BatchRow
{
    [JsonPropertyName("image")] public string Image { get; set; } = "";

    [JsonPropertyName("width")] public int Width { get; set; }
    [JsonPropertyName("height")] public int Height { get; set; }

    // DR 5 级分级
    [JsonPropertyName("dr_grade")] public int? DrGrade { get; set; }
    [JsonPropertyName("dr_label_zh")] public string? DrLabelZh { get; set; }
    [JsonPropertyName("dr_confidence")] public double? DrConfidence { get; set; }

    // 多病筛查（OcuNetV4 30 类多标签）
    [JsonPropertyName("disease_detected")] public int? DiseaseDetected { get; set; }
    [JsonPropertyName("disease_top")] public string? DiseaseTop { get; set; }

    // 视盘/视杯 CDR（青光眼筛查）
    [JsonPropertyName("cdr")] public double? Cdr { get; set; }

    // 血管量化（基于 av.onnx）
    [JsonPropertyName("vessel_density_pct")] public double? VesselDensity { get; set; }
    [JsonPropertyName("artery_density_pct")] public double? ArteryDensity { get; set; }
    [JsonPropertyName("vein_density_pct")] public double? VeinDensity { get; set; }
    [JsonPropertyName("avr")] public double? Avr { get; set; }
    [JsonPropertyName("avr_mean")] public double? AvrMean { get; set; }
    [JsonPropertyName("artery_caliber_px")] public double? ArteryCaliber { get; set; }
    [JsonPropertyName("vein_caliber_px")] public double? VeinCaliber { get; set; }
    [JsonPropertyName("tortuosity")] public double? Tortuosity { get; set; }
    [JsonPropertyName("vessel_segments")] public int? VesselSegments { get; set; }
    [JsonPropertyName("fractal_dimension")] public double? FractalDimension { get; set; }
    [JsonPropertyName("branch_points")] public int? BranchPoints { get; set; }

    // 动静脉像素计数（来自血管量化）
    [JsonPropertyName("av_artery_px")] public int? AvArteryPx { get; set; }
    [JsonPropertyName("av_vein_px")] public int? AvVeinPx { get; set; }

    // 病灶状态（模型缺失 / 检出Npx / 未检出）
    [JsonPropertyName("lesion_status")] public string? LesionStatus { get; set; }

    // 该图逐分析输出目录（HTML 缩略图相对链接用）
    [JsonPropertyName("output_dir")] public string? OutputDir { get; set; }

    // JSON 专用：完整的多病列表（CSV 只用 disease_top 摘要）
    [JsonPropertyName("disease_items")] public List<MultiDiseaseItem>? DiseaseItems { get; set; }
}

public class BatchMeta
{
    [JsonPropertyName("generated")] public string Generated { get; set; } = "";
    [JsonPropertyName("image_count")] public int ImageCount { get; set; }
    [JsonPropertyName("models")] public Dictionary<string, bool> Models { get; set; } = new();
    [JsonPropertyName("columns")] public List<string> Columns { get; set; } = new();
}

public class BatchReport
{
    [JsonPropertyName("meta")] public BatchMeta Meta { get; set; } = new();
    [JsonPropertyName("rows")] public List<BatchRow> Rows { get; set; } = new();
}
