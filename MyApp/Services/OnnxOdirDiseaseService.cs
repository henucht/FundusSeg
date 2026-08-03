using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using MyApp.Models;
using OpenCvSharp;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace MyApp.Services;

/// <summary>
/// ODIR-5K 多疾病分类服务（7 类 + 各类专属阈值）。
/// 替代旧的 OcuNetV4 30 类服务——模型更强、预处理更正确。
///
/// 模型：HuggingFace Isaskar/dinov2-base-ODIR-5K（DINOv2 fine-tuned）
///   架构：DINOv2-base（Vision Transformer）
///   输入：224×224，ImageNet 归一化（mean/std）
///   输出：8 类 sigmoid logits（含 Hypertension 高血压）
///   性能：71.9% Acc, 63.3% F1（优于 OcuNetV4 的 25%）
///
/// 约定：把 odir_ensemble.onnx 放到 python/weights/ 即自动启用。
/// </summary>
public class OnnxOdirDiseaseService : IDisposable
{
    private readonly string _modelPath;
    private InferenceSession? _session;

    private const int InputSize = 224;
    private const int NumClasses = 8;

    // ImageNet 归一化参数
    private const float MeanR = 0.485f, MeanG = 0.456f, MeanB = 0.406f;
    private const float StdR = 0.229f, StdG = 0.224f, StdB = 0.225f;

    // DINOv2-ODIR 未有优化阈值，使用标准 0.5
    private static readonly double[] Thresholds = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];

    private static readonly string[] LabelsEn = ["Normal", "Diabetes", "Glaucoma", "Cataract", "AMD", "Myopia", "Hypertension", "Other"];
    private static readonly string[] LabelsZh = ["正常", "糖尿病", "青光眼", "白内障", "黄斑变性", "近视", "高血压", "其他病变"];

    public bool IsAvailable => File.Exists(_modelPath);

    public OnnxOdirDiseaseService(string modelPath)
    {
        _modelPath = modelPath;
    }

    private InferenceSession GetSession()
    {
        if (_session is not null) return _session;
        _session = new InferenceSession(_modelPath);
        return _session;
    }

    public MultiDiseaseResult Predict(string imagePath)
    {
        var session = GetSession();
        var data = Preprocess(imagePath);
        var tensor = new DenseTensor<float>(data, [1, 3, InputSize, InputSize]);

        var inputName = session.InputMetadata.Keys.First();
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, tensor),
        };

        using var results = session.Run(inputs);
        var logits = results[0].AsTensor<float>().ToArray();

        var items = new List<MultiDiseaseItem>();
        for (int i = 0; i < NumClasses; i++)
        {
            float prob = 1f / (1f + MathF.Exp(-logits[i]));
            items.Add(new MultiDiseaseItem
            {
                Name = LabelsEn[i],
                NameZh = LabelsZh[i],
                Probability = Math.Round(prob, 4),
                Detected = prob >= Thresholds[i],
            });
        }

        return new MultiDiseaseResult { Items = items, Mode = "odir-ensemble" };
    }

    /// <summary>
    /// DINOv2 预处理：
    /// 1. ROI Crop（去黑边）
    /// 2. CLAHE 增强
    /// 3. Resize 224×224
    /// 4. ImageNet 归一化 (pixel/255 → (p-mean)/std)
    /// </summary>
    private static float[] Preprocess(string imagePath)
    {
        using var src = Cv2.ImRead(imagePath, ImreadModes.Color);
        if (src.Empty())
            throw new InvalidOperationException($"无法读取图像: {imagePath}");

        // 1) ROI Crop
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

        // 2) CLAHE 在 LAB/L 通道（保留完整 3 通道 RGB 信息）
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

        // 3) BGR→RGB + Resize 224×224
        using var rgb = new Mat();
        Cv2.CvtColor(src, rgb, ColorConversionCodes.BGR2RGB);
        using var resized = new Mat();
        Cv2.Resize(rgb, resized, new Size(InputSize, InputSize));

        // 4) ImageNet 归一化 (pixel/255 → (p-mean)/std), CHW 格式
        var data = new float[3 * InputSize * InputSize];
        for (int y = 0; y < InputSize; y++)
        {
            for (int x = 0; x < InputSize; x++)
            {
                var px = resized.At<Vec3b>(y, x);
                int pix = y * InputSize + x;
                data[0 * InputSize * InputSize + pix] = (px.Item0 / 255f - MeanR) / StdR;
                data[1 * InputSize * InputSize + pix] = (px.Item1 / 255f - MeanG) / StdG;
                data[2 * InputSize * InputSize + pix] = (px.Item2 / 255f - MeanB) / StdB;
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
