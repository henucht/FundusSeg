using System.Globalization;
using System.Windows.Data;

namespace MyApp.Converters;

[ValueConversion(typeof(string), typeof(bool))]
public class StringEqualsConverter : IValueConverter
{
    public object? Convert(object value, Type targetType, object parameter, CultureInfo culture)
    {
        var s = value?.ToString() ?? string.Empty;
        var p = parameter?.ToString() ?? string.Empty;
        return s.Equals(p, StringComparison.OrdinalIgnoreCase);
    }

    public object? ConvertBack(object value, Type targetType, object parameter, CultureInfo culture)
    {
        if (value is true)
            return parameter?.ToString() ?? string.Empty;
        return Binding.DoNothing;
    }
}
