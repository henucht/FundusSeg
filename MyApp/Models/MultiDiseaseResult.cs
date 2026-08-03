namespace MyApp.Models;

// 单个疾病检出项
public class MultiDiseaseItem
{
    public string Name { get; set; } = "";
    public string NameZh { get; set; } = "";
    public double Probability { get; set; }
    public bool Detected { get; set; }  // 默认阈值 0.5
}

// OcuNetV4 多疾病分类结果（30 类多标签）
public class MultiDiseaseResult
{
    public List<MultiDiseaseItem> Items { get; set; } = [];
    public int DetectedCount => Items.Count(i => i.Detected);
    public string Mode { get; set; } = "onnx";
}
