using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using MyApp.Models;
using OpenCvSharp;

namespace MyApp.Services;

// 批量结构化报告：对文件夹内每张眼底图运行「全部可用分析」，合并为一张总表，
// 输出三件套：batch_report.csv / batch_report.json / batch_report.html。
//
// 复用已有 C# 原生服务（零 Python / 零子进程）：
//   - 血管量化 + 动静脉 : OnnxVesselQuantService（基于 av.onnx，同时给血管/动脉/静脉）
//   - DR 分级           : OnnxDrGradingService.Predict
//   - 多病筛查(30类)    : OnnxMultiDiseaseService.Predict
//   - 视盘/视杯 CDR     : OnnxDiscCupSegService（模型缺失则跳过，标注 模型缺失）
//   - 病灶(5类)         : OnnxLesionSegService（模型缺失则跳过，标注 模型缺失）
//
// 与 python/_batch_report.py 的列定义 / 异常规则逐行对齐（CSV/JSON/HTML 三件套）。
public class OnnxBatchReportService
{
    private readonly OnnxVesselQuantService _quant;
    private readonly OnnxDrGradingService _dr;
    private readonly OnnxMultiDiseaseService _multi;
    private readonly OnnxDiscCupSegService _discCup;
    private readonly OnnxLesionSegService _lesion;

    private static readonly string[] ImageExts =
        [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".ppm"];

    // 与 python/_batch_report.py 的 COLUMNS 完全一致
    private static readonly string[] Columns =
    [
        "image", "width", "height",
        "dr_grade", "dr_label_zh", "dr_confidence",
        "disease_detected", "disease_top",
        "cdr",
        "vessel_density_pct", "artery_density_pct", "vein_density_pct",
        "avr", "avr_mean", "artery_caliber_px", "vein_caliber_px",
        "tortuosity", "vessel_segments", "fractal_dimension", "branch_points",
        "av_artery_px", "av_vein_px",
        "lesion_status",
        "output_dir",
    ];

    // 核心三模型齐备才可生成报告；disc/cup、lesion 为可选。
    public bool IsAvailable => _quant.IsAvailable && _dr.IsAvailable && _multi.IsAvailable;

    public OnnxBatchReportService(OnnxVesselQuantService quant, OnnxDrGradingService dr,
        OnnxMultiDiseaseService multi, OnnxDiscCupSegService discCup, OnnxLesionSegService lesion)
    {
        _quant = quant;
        _dr = dr;
        _multi = multi;
        _discCup = discCup;
        _lesion = lesion;
    }

    public Task<InferenceResult?> RunAsync(
        string inputPath,
        string outputDir,
        Action<InferenceProgress> onProgress,
        CancellationToken ct = default)
    {
        return Task.Run<InferenceResult?>(() =>
        {
            var images = ListImages(inputPath);
            if (images.Count == 0)
                throw new InvalidOperationException("未找到任何眼底图像");

            var report = new BatchReport();
            report.Meta.Models = new Dictionary<string, bool>
            {
                ["dr_grading"] = _dr.IsAvailable,
                ["multi_disease"] = _multi.IsAvailable,
                ["vessel_quant"] = _quant.IsAvailable,
                ["disc_cup"] = _discCup.IsAvailable,
                ["lesion"] = _lesion.IsAvailable,
            };
            report.Meta.Columns = Columns.ToList();
            report.Meta.Generated =
                System.DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture);

            int total = images.Count;
            for (int i = 0; i < total; i++)
            {
                ct.ThrowIfCancellationRequested();
                var path = images[i];
                var name = Path.GetFileNameWithoutExtension(path);
                var subDir = Path.Combine(outputDir, name);
                Directory.CreateDirectory(subDir);

                onProgress(new InferenceProgress
                {
                    Stage = "report",
                    Progress = Math.Round((i + 0.5) / total, 3),
                    Message = $"分析 ({i + 1}/{total})：{Path.GetFileName(path)}"
                });

                BatchRow row;
                try
                {
                    row = AnalyzeOne(path, subDir, onProgress, ct);
                }
                catch (Exception ex)
                {
                    // 单张图失败不中断整个批量报告，记录错误行
                    row = new BatchRow
                    {
                        Image = Path.GetFileName(path),
                        DrLabelZh = $"分析失败: {ex.Message}",
                        DiseaseTop = "—",
                        LesionStatus = "—",
                        OutputDir = subDir,
                    };
                    onProgress(new InferenceProgress
                    {
                        Stage = "warn",
                        Message = $"⚠ {Path.GetFileName(path)} 分析失败：{ex.Message}"
                    });
                }
                report.Rows.Add(row);
            }

            report.Meta.ImageCount = report.Rows.Count;

            var csvPath = Path.Combine(outputDir, "batch_report.csv");
            var jsonPath = Path.Combine(outputDir, "batch_report.json");
            var htmlPath = Path.Combine(outputDir, "batch_report.html");
            WriteCsv(csvPath, report.Rows);
            WriteJson(jsonPath, report);
            WriteHtml(htmlPath, report);

            onProgress(new InferenceProgress
            {
                Stage = "done",
                Progress = 1.0,
                Message = $"批量报告完成：CSV/JSON/HTML 已生成于 {outputDir}",
            });

            return new InferenceResult
            {
                Task = "report",
                Mask = htmlPath,
                PreviewOrig = csvPath,
                PreviewOverlay = null,
            };
        }, ct);
    }

    private BatchRow AnalyzeOne(string path, string subDir,
        Action<InferenceProgress> onProgress, CancellationToken ct)
    {
        // 只读元数据取宽高，不加载像素，避免超大图 OOM
        var info = SixLabors.ImageSharp.Image.Identify(path);
        int h = info.Height, w = info.Width;

        var row = new BatchRow
        {
            Image = Path.GetFileName(path),
            Width = w,
            Height = h,
            DrLabelZh = _dr.IsAvailable ? "—" : "模型缺失",
            DiseaseTop = _multi.IsAvailable ? "—" : "模型缺失",
            LesionStatus = _lesion.IsAvailable ? "已分析" : "模型缺失",
            OutputDir = subDir,
        };

        // 1) 血管量化 + 动静脉（同时写出 mask_vessel / mask_av / overlay / skeleton）
        if (_quant.IsAvailable)
        {
            var qr = _quant.RunAsync(path, subDir, onProgress, ct).GetAwaiter().GetResult();
            if (qr is not null)
            {
                row.VesselDensity = qr.VesselDensity;
                row.ArteryDensity = qr.ArteryDensity;
                row.VeinDensity = qr.VeinDensity;
                row.Avr = qr.Avr;
                row.ArteryCaliber = qr.ArteryCaliber;
                row.VeinCaliber = qr.VeinCaliber;
                row.Tortuosity = qr.Tortuosity;
                row.VesselSegments = qr.VesselSegments;
                row.FractalDimension = qr.FractalDimension;
                row.BranchPoints = qr.BranchPoints;
                row.AvArteryPx = qr.AvArtery;
                row.AvVeinPx = qr.AvVein;
                row.AvrMean = qr.AvrMean;
            }
        }

        // 2) DR 分级（CNN ONNX 直接推理）
        if (_dr.IsAvailable)
        {
            var dr = _dr.Predict(path);
            row.DrGrade = dr.Predicted;
            row.DrLabelZh = dr.LabelZh;
            row.DrConfidence = dr.Confidence;
        }

        // 3) 多病筛查（OcuNetV4 30 类多标签）
        if (_multi.IsAvailable)
        {
            var md = _multi.Predict(path);
            var detected = md.Items.Where(it => it.Detected).ToList();
            row.DiseaseDetected = detected.Count;
            row.DiseaseTop = detected.Count > 0
                ? string.Join("; ", detected.Take(5).Select(d => d.NameZh))
                : "无";
            row.DiseaseItems = md.Items;
        }

        // 4) 视盘/视杯 CDR（可选）
        if (_discCup.IsAvailable)
        {
            var dc = _discCup.RunAsync(path, subDir, "disc", onProgress, ct).GetAwaiter().GetResult();
            row.Cdr = dc?.Cdr;
        }

        // 5) 病灶（可选，统计 mask 非零像素）
        if (_lesion.IsAvailable)
        {
            _lesion.RunAsync(path, subDir, "lesion", onProgress, ct).GetAwaiter().GetResult();
            var maskPath = Path.Combine(subDir, "mask_lesion.png");
            if (File.Exists(maskPath))
            {
                using var m = Cv2.ImRead(maskPath, ImreadModes.Grayscale);
                int px = m.CountNonZero();
                row.LesionStatus = px > 0 ? $"检出{px}px" : "未检出";
            }
        }

        return row;
    }

    // ---------------- 报告写入 ----------------
    private static void WriteCsv(string path, List<BatchRow> rows)
    {
        using var sw = new StreamWriter(path, false, new UTF8Encoding(true));
        sw.WriteLine(string.Join(",", Columns));
        foreach (var r in rows)
        {
            var vals = Columns.Select(c => CsvCell(GetCell(r, c)));
            sw.WriteLine(string.Join(",", vals));
        }
    }

    private static string GetCell(BatchRow r, string col) => col switch
    {
        "image" => r.Image,
        "width" => r.Width.ToString(),
        "height" => r.Height.ToString(),
        "dr_grade" => r.DrGrade?.ToString() ?? "",
        "dr_label_zh" => r.DrLabelZh ?? "",
        "dr_confidence" => r.DrConfidence?.ToString("F4", CultureInfo.InvariantCulture) ?? "",
        "disease_detected" => r.DiseaseDetected?.ToString() ?? "",
        "disease_top" => r.DiseaseTop ?? "",
        "cdr" => r.Cdr?.ToString("F3", CultureInfo.InvariantCulture) ?? "",
        "vessel_density_pct" => r.VesselDensity?.ToString("F3", CultureInfo.InvariantCulture) ?? "",
        "artery_density_pct" => r.ArteryDensity?.ToString("F3", CultureInfo.InvariantCulture) ?? "",
        "vein_density_pct" => r.VeinDensity?.ToString("F3", CultureInfo.InvariantCulture) ?? "",
        "avr" => r.Avr?.ToString("F4", CultureInfo.InvariantCulture) ?? "",
        "avr_mean" => r.AvrMean?.ToString("F4", CultureInfo.InvariantCulture) ?? "",
        "artery_caliber_px" => r.ArteryCaliber?.ToString("F3", CultureInfo.InvariantCulture) ?? "",
        "vein_caliber_px" => r.VeinCaliber?.ToString("F3", CultureInfo.InvariantCulture) ?? "",
        "tortuosity" => r.Tortuosity?.ToString("F4", CultureInfo.InvariantCulture) ?? "",
        "vessel_segments" => r.VesselSegments?.ToString() ?? "",
        "fractal_dimension" => r.FractalDimension?.ToString("F4", CultureInfo.InvariantCulture) ?? "",
        "branch_points" => r.BranchPoints?.ToString() ?? "",
        "av_artery_px" => r.AvArteryPx?.ToString() ?? "",
        "av_vein_px" => r.AvVeinPx?.ToString() ?? "",
        "lesion_status" => r.LesionStatus ?? "",
        "output_dir" => r.OutputDir ?? "",
        _ => "",
    };

    private static string CsvCell(string v)
    {
        if (v.Contains(',') || v.Contains('"') || v.Contains('\n'))
            return "\"" + v.Replace("\"", "\"\"") + "\"";
        return v;
    }

    private static void WriteJson(string path, BatchReport report)
    {
        var opts = new JsonSerializerOptions { WriteIndented = true };
        File.WriteAllText(path, JsonSerializer.Serialize(report, opts));
    }

    private static void WriteHtml(string path, BatchReport report)
    {
        var sb = new StringBuilder();
        sb.Append("<!DOCTYPE html><html lang=\"zh\"><head><meta charset=\"utf-8\">");
        sb.Append("<title>眼底批量分析报告</title><style>");
        sb.Append("body{font-family:system-ui,'Microsoft YaHei',sans-serif;margin:24px;color:#222}");
        sb.Append("h1{font-size:20px}.meta{color:#666;font-size:13px;margin-bottom:12px}");
        sb.Append("table{border-collapse:collapse;font-size:12px}th,td{border:1px solid #ddd;padding:4px 8px;text-align:center}");
        sb.Append("th{background:#f3f3f3}tr.warn{background:#fff3f3}tr.warn td{color:#b00}");
        sb.Append("caption{caption-side:bottom;color:#999;font-size:11px;margin-top:8px}");
        sb.Append("</style></head><body>");
        sb.Append("<h1>眼底图像批量分析报告</h1>");

        var avail = string.Join(", ", report.Meta.Models.Select(kv => $"{kv.Key}={(kv.Value ? "有" : "缺")}"));
        sb.Append($"<div class=\"meta\">生成时间：{WebUtility.HtmlEncode(report.Meta.Generated)} ｜ ");
        sb.Append($"图像数：{report.Meta.ImageCount} ｜ 模型：{WebUtility.HtmlEncode(avail)}</div>");

        var headCols = Columns.Where(c => c != "output_dir").ToList();
        sb.Append("<table><caption>红底行为异常（DR≥中度 / CDR&gt;0.65 / AVR 不在[0.67,1.30] / 检出疾病）。点击图名查看血管叠加图。</caption>");
        sb.Append("<thead><tr>");
        foreach (var c in headCols) sb.Append($"<th>{WebUtility.HtmlEncode(c)}</th>");
        sb.Append("<th>异常标记</th></tr></thead><tbody>");

        foreach (var r in report.Rows)
        {
            var flags = Flags(r);
            if (flags.Count > 0) sb.Append("<tr class=\"warn\">");
            else sb.Append("<tr>");
            foreach (var c in headCols)
            {
                if (c == "image" && !string.IsNullOrEmpty(r.OutputDir))
                {
                    var link = Path.Combine(r.OutputDir, "preview_overlay_av.png");
                    var rel = "." + link.Substring(Path.GetDirectoryName(path)!.Length).Replace('\\', '/');
                    sb.Append($"<td><a href=\"{WebUtility.HtmlEncode(rel)}\">{WebUtility.HtmlEncode(r.Image)}</a></td>");
                }
                else
                {
                    sb.Append($"<td>{WebUtility.HtmlEncode(GetCell(r, c))}</td>");
                }
            }
            sb.Append(flags.Count > 0 ? $"<td>{WebUtility.HtmlEncode(string.Join(" / ", flags))}</td>" : "<td></td>");
            sb.Append("</tr>");
        }
        sb.Append("</tbody></table></body></html>");
        File.WriteAllText(path, sb.ToString());
    }

    private static List<string> Flags(BatchRow r)
    {
        var f = new List<string>();
        if (r.DrGrade is { } g && g >= 2) f.Add("DR≥中度");
        if (r.Cdr is { } c && c > 0.65) f.Add("CDR偏高(青光眼风险)");
        if (r.Avr is { } a && a > 0 && !(a >= 0.67 && a <= 1.30)) f.Add("AVR异常");
        if (r.DiseaseDetected is { } d && d >= 1) f.Add("检出疾病");
        return f;
    }

    // ---------------- 工具 ----------------
    private static Mat ImDecodeUTF8(string path)
    {
        var bytes = File.ReadAllBytes(path);
        return Cv2.ImDecode(bytes, ImreadModes.Color);
    }

    private static List<string> ListImages(string inputPath)
    {
        if (Directory.Exists(inputPath))
        {
            return Directory.GetFiles(inputPath)
                .Where(f => ImageExts.Contains(Path.GetExtension(f).ToLowerInvariant()))
                .OrderBy(f => f)
                .ToList();
        }
        return [inputPath];
    }
}
