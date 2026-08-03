using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using MyApp.Models;
using OpenCvSharp;
using System;
using System.IO;

namespace MyApp.Services;

// OcuNetV4：30 类眼底疾病多标签分类（C# ONNX 推理，零 Python/零 torch）。
public class OnnxMultiDiseaseService : IDisposable
{
    private readonly string _modelPath;
    private InferenceSession? _session;

    // 归一化：直接 [0,1] 缩放（模型训练时未使用 ImageNet 均值/方差）

    // 30 类中英文名（与 OcuNetV4 checkpoint class_names 一致）
    private static readonly (string Name, string Zh)[] Classes =
    [
        ("Disease_Risk", "疾病风险"),
        ("DR", "糖尿病视网膜病变"),
        ("ARMD", "黄斑变性"),
        ("MH", "黄斑裂孔"),
        ("DN", "糖尿病神经病变"),
        ("MYA", "近视"),
        ("BRVO", "视网膜分支静脉阻塞"),
        ("TSLN", "TSLN"),
        ("ERM", "视网膜前膜"),
        ("LS", "LS"),
        ("MS", "多发性硬化"),
        ("CSR", "中心性浆液性视网膜病变"),
        ("ODC", "视盘杯状"),
        ("CRVO", "视网膜中央静脉阻塞"),
        ("AH", "动脉高血压"),
        ("ODP", "视盘玻璃疣"),
        ("ODE", "视盘水肿"),
        ("AION", "前部缺血性视神经病变"),
        ("PT", "PT"),
        ("RT", "RT"),
        ("RS", "RS"),
        ("CRS", "CRS"),
        ("EDN", "EDN"),
        ("RPEC", "RPEC"),
        ("MHL", "MHL"),
        ("CATARACT", "白内障"),
        ("GLAUCOMA", "青光眼"),
        ("NORMAL", "正常"),
        ("RD", "视网膜脱离"),
        ("RP", "视网膜色素变性"),
    ];

    public bool IsAvailable => File.Exists(_modelPath);

    public OnnxMultiDiseaseService(string modelPath)
    {
        _modelPath = modelPath;
    }

    private InferenceSession GetSession()
    {
        if (_session is not null) return _session;
        _session = new InferenceSession(_modelPath);
        return _session;
    }

    public MultiDiseaseResult Predict(string imagePath, double threshold = 0.3)
    {
        var session = GetSession();

        // 1) 预处理：resize 384×384 + 归一化
        var data = Preprocess(imagePath);

        // 2) tensor [1, 3, 384, 384]
        var tensor = new DenseTensor<float>(data, [1, 3, 384, 384]);

        // 3) ONNX 推理
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("image", tensor),
        };
        using var results = session.Run(inputs);
        var logits = results[0].AsTensor<float>().ToArray();

        // 4) sigmoid → 概率
        var items = new List<MultiDiseaseItem>();
        for (int i = 0; i < logits.Length; i++)
        {
            float prob = 1f / (1f + MathF.Exp(-logits[i]));
            items.Add(new MultiDiseaseItem
            {
                Name = Classes[i].Name,
                NameZh = Classes[i].Zh,
                Probability = Math.Round(prob, 4),
                Detected = prob >= threshold,
            });
        }

        // 按概率降序排列
        items.Sort((a, b) => b.Probability.CompareTo(a.Probability));

        return new MultiDiseaseResult { Items = items, Mode = "onnx" };
    }

    private static float[] Preprocess(string imagePath)
    {
        using var src = Cv2.ImRead(imagePath, ImreadModes.Color);
        if (src.Empty())
            throw new InvalidOperationException($"无法读取图像: {imagePath}");

        // 1) ROI Crop — 裁掉黑色边框
        using var gray = new Mat();
        Cv2.CvtColor(src, gray, ColorConversionCodes.BGR2GRAY);
        Cv2.Threshold(gray, gray, 10, 255, ThresholdTypes.Binary);
        using var idx = new Mat();
        Cv2.FindNonZero(gray, idx);
        if (!idx.Empty())
        {
            var rect = Cv2.BoundingRect(idx);
            int padX = rect.Width / 20, padY = rect.Height / 20;
            rect.X = Math.Max(0, rect.X - padX);
            rect.Y = Math.Max(0, rect.Y - padY);
            rect.Width = Math.Min(src.Cols - rect.X, rect.Width + padX * 2);
            rect.Height = Math.Min(src.Rows - rect.Y, rect.Height + padY * 2);
            if (rect.Width > 10 && rect.Height > 10)
            {
                using var roi = new Mat(src, rect);
                roi.CopyTo(src);
            }
        }

        // 2) CLAHE 在 LAB/L 通道
        using var lab = new Mat();
        Cv2.CvtColor(src, lab, ColorConversionCodes.BGR2Lab);
        var labChs = Cv2.Split(lab);
        using (labChs[0]) using (labChs[2])
        {
            using var clahe = Cv2.CreateCLAHE(2.0, new Size(8, 8));
            using var enhanced = new Mat();
            clahe.Apply(labChs[0], enhanced);
            using (labChs[1])
            {
                Cv2.Merge(new Mat[] { enhanced, labChs[1], labChs[2] }, lab);
            }
        }
        Cv2.CvtColor(lab, src, ColorConversionCodes.Lab2BGR);

        // 3) Resize 384×384
        using var resized = new Mat();
        Cv2.Resize(src, resized, new Size(384, 384));

        // 4) ImageNet 归一化 (保持 BGR 通道与模型训练一致: R=channel2, G=channel1, B=channel0)
        var data = new float[3 * 384 * 384];
        for (int y = 0; y < 384; y++)
        {
            for (int x = 0; x < 384; x++)
            {
                var px = resized.At<Vec3b>(y, x);
                int pix = y * 384 + x;
                data[0 * 384 * 384 + pix] = px.Item2 / 255f;
                data[1 * 384 * 384 + pix] = px.Item1 / 255f;
                data[2 * 384 * 384 + pix] = px.Item0 / 255f;
            }
        }

        return data;
    }

    public void Dispose()
    {
        _session?.Dispose();
        _session = null;
    }
}
