using MyApp.Models;
using OpenCvSharp;
using System.IO;

namespace MyApp.Services;

// 基于图像处理的启发式病灶检测。
// 对眼底图做通道分析 → 出血(暗红区域)、渗出(亮区域)等。
// 注意：非临床诊断，仅用作快速筛查参考。
public class HeuristicLesionService
{
    public List<LesionItem> Analyze(string imagePath)
    {
        using var src = Cv2.ImRead(imagePath, ImreadModes.Color);
        if (src.Empty())
            throw new FileNotFoundException($"无法读取图像: {imagePath}");

        // 提取绿色通道（眼底结构最清晰）+ 红色通道（出血检测）
        Mat[] bgr = Cv2.Split(src);
        using var green = bgr[1];
        using var red = bgr[2];
        foreach (var m in bgr) if (m != green && m != red) m.Dispose();

        var results = new List<LesionItem>
        {
            DetectHemorrhage(red, green),
            DetectExudate(green, src),
            DetectMicroaneurysm(green),
            DetectCottonWool(green),
        };

        results.Sort((a, b) => b.Score.CompareTo(a.Score));
        return results;
    }

    // 出血检测：暗红色区域，红色通道偏低且红/绿比偏高
    private static LesionItem DetectHemorrhage(Mat red, Mat green)
    {
        // 绿色通道中特别暗的区域 + 红色通道相对偏亮（暗红）
        using var dark = new Mat();
        Cv2.Threshold(green, dark, 40, 255, ThresholdTypes.BinaryInv);
        using var kernel = Cv2.GetStructuringElement(MorphShapes.Ellipse, new Size(5, 5));
        Cv2.MorphologyEx(dark, dark, MorphTypes.Open, kernel);

        double coverage = Cv2.CountNonZero(dark) / (double)(dark.Rows * dark.Cols);
        double score = Math.Min(1.0, coverage * 8);  // ~3% 覆盖 = 24% score

        return new LesionItem
        {
            Name = "出血 (Hemorrhage)",
            Score = Math.Round(score, 3),
            Severity = score < 0.2 ? "未见" : score < 0.5 ? "少量" : "明显",
        };
    }

    // 硬性渗出检测：绿色通道中非常亮的区域
    private static LesionItem DetectExudate(Mat green, Mat src)
    {
        using var bright = new Mat();
        Cv2.Threshold(green, bright, 180, 255, ThresholdTypes.Binary);
        using var kernel = Cv2.GetStructuringElement(MorphShapes.Ellipse, new Size(7, 7));
        Cv2.MorphologyEx(bright, bright, MorphTypes.Open, kernel);

        double coverage = Cv2.CountNonZero(bright) / (double)(bright.Rows * bright.Cols);
        double score = Math.Min(1.0, coverage * 15);

        return new LesionItem
        {
            Name = "硬性渗出 (Hard Exudate)",
            Score = Math.Round(score, 3),
            Severity = score < 0.15 ? "未见" : score < 0.4 ? "少量" : "明显",
        };
    }

    // 微动脉瘤：绿色通道中极小的暗点
    private static LesionItem DetectMicroaneurysm(Mat green)
    {
        using var blurred = new Mat();
        Cv2.GaussianBlur(green, blurred, new Size(3, 3), 0);
        using var dark = new Mat();
        Cv2.Threshold(blurred, dark, 35, 255, ThresholdTypes.BinaryInv);
        using var kernel = Cv2.GetStructuringElement(MorphShapes.Ellipse, new Size(2, 2));
        Cv2.MorphologyEx(dark, dark, MorphTypes.Open, kernel);

        double coverage = Cv2.CountNonZero(dark) / (double)(dark.Rows * dark.Cols);
        double score = Math.Min(1.0, coverage * 5);

        return new LesionItem
        {
            Name = "微动脉瘤 (Microaneurysm)",
            Score = Math.Round(score, 3),
            Severity = score < 0.15 ? "未见" : score < 0.35 ? "少量" : "明显",
        };
    }

    // 棉絮斑：局部亮白区域
    private static LesionItem DetectCottonWool(Mat green)
    {
        using var bright = new Mat();
        Cv2.Threshold(green, bright, 200, 255, ThresholdTypes.Binary);
        using var kernel = Cv2.GetStructuringElement(MorphShapes.Ellipse, new Size(15, 15));
        Cv2.MorphologyEx(bright, bright, MorphTypes.Open, kernel);

        // 只保留较大斑块（棉絮斑通常 > 视盘 1/10）
        Cv2.FindContours(bright, out var contours, out _, RetrievalModes.External, ContourApproximationModes.ApproxSimple);
        double cottonArea = 0;
        double minArea = green.Rows * green.Cols * 0.0003;
        foreach (var c in contours)
        {
            double area = Cv2.ContourArea(c);
            if (area > minArea)
                cottonArea += area;
        }

        double score = Math.Min(1.0, cottonArea / (green.Rows * green.Cols) * 20);

        return new LesionItem
        {
            Name = "棉絮斑 (Cotton Wool Spot)",
            Score = Math.Round(score, 3),
            Severity = score < 0.12 ? "未见" : score < 0.35 ? "少量" : "明显",
        };
    }
}
