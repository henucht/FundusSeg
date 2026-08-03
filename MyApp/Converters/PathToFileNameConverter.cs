using System;
using System.Globalization;
using System.IO;
using System.Windows.Data;

namespace MyApp.Converters;

/// <summary>
/// 完整路径 → 文件名（单向显示）。ConvertBack 原样返回，保证浏览选文件时完整路径存入 ViewModel。
/// </summary>
public class PathToFileNameConverter : IValueConverter
{
    public object Convert(object value, Type targetType, object parameter, CultureInfo culture)
    {
        if (value is string s && s.Length > 0)
            return Path.GetFileName(s);
        return "";
    }

    public object ConvertBack(object value, Type targetType, object parameter, CultureInfo culture)
    {
        return value?.ToString() ?? "";
    }
}
