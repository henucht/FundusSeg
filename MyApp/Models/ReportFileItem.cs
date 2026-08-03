using System;
using System.IO;

namespace MyApp.Models;

public class ReportFileItem
{
    public string Name { get; set; } = "";
    public string FullPath { get; set; } = "";
    public long SizeBytes { get; set; }

    public string SizeText
    {
        get
        {
            if (SizeBytes < 1024) return $"{SizeBytes} B";
            if (SizeBytes < 1024 * 1024) return $"{SizeBytes / 1024.0:F1} KB";
            return $"{SizeBytes / (1024.0 * 1024):F2} MB";
        }
    }

    public string Extension => Path.GetExtension(Name).ToLowerInvariant();

    public string TypeText => Extension switch
    {
        ".csv" => "CSV 表格",
        ".json" => "JSON 数据",
        ".html" => "HTML 可视化",
        _ => "文件"
    };
}
