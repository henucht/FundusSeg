namespace MyApp.Models;

// 单类病灶检测结果
public class LesionItem
{
    public string Name { get; set; } = "";
    public double Score { get; set; }        // 0-1，越高越可能
    public string Severity { get; set; } = "";  // 无 / 少量 / 明显
}
