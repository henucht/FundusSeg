using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using MyApp.Models;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using System.IO;

namespace MyApp.Services;

// DR 5 级分级的 C# ONNX 推理。
// 零 Python、零 torch，在 WPF 进程内直接跑。
public class OnnxDrGradingService : IDisposable
{
    private readonly string _modelPath;
    private InferenceSession? _session;

    private static readonly string[] DrLabels =
        ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"];
    private static readonly string[] DrLabelsZh =
        ["无 DR", "轻度", "中度", "重度", "增殖期"];

    // ImageNet 归一化参数（与 torchvision 完全一致）
    private const float MeanR = 0.485f;
    private const float MeanG = 0.456f;
    private const float MeanB = 0.406f;
    private const float StdR = 0.229f;
    private const float StdG = 0.224f;
    private const float StdB = 0.225f;

    public bool IsAvailable => File.Exists(_modelPath);

    public OnnxDrGradingService(string modelPath)
    {
        _modelPath = modelPath;
    }

    private InferenceSession GetSession()
    {
        _session?.Dispose();
        _session = new InferenceSession(_modelPath);
        return _session;
    }

    public DrGradeResult Predict(string imagePath)
    {
        var session = GetSession();

        // 1) 加载 + 预处理：resize 224×224，转 float32 并归一化
        var data = Preprocess(imagePath);

        // 2) 构造 tensor [1, 3, 224, 224]
        var tensor = new DenseTensor<float>(data, [1, 3, 224, 224]);

        // 3) 跑 ONNX 推理
        var inputName = session.InputMetadata.Keys.FirstOrDefault() ?? "input";
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, tensor),
        };

        using var results = session.Run(inputs);
        var output = results[0].AsTensor<float>().ToArray();

        // 4) 解码输出：1 维回归 or 5 类 softmax
        if (output.Length == 1)
        {
            return RegressionResult(output[0]);
        }
        else
        {
            return ClassificationResult(output);
        }
    }

    // 回归模型（1 维输出）→ 分数映射到 5 级
    private static DrGradeResult RegressionResult(float score)
    {
        // 阈值映射 DR 0-4 级
        int predicted = score switch
        {
            < 0.5f => 0,
            < 1.5f => 1,
            < 2.5f => 2,
            < 3.5f => 3,
            _ => 4,
        };

        // 基于到各类中心距离的概率
        float[] centers = [0f, 1f, 2f, 3f, 4f];
        float[] dists = centers.Select(c => -MathF.Abs(score - c)).ToArray();
        float maxD = dists.Max();
        float[] exps = dists.Select(d => MathF.Exp((d - maxD) * 2f)).ToArray();
        float sum = exps.Sum();
        float[] probs = exps.Select(e => e / sum).ToArray();

        return new DrGradeResult
        {
            Score = Math.Round(score, 4),
            Classes = probs.Select(p => Math.Round(p, 4)).Cast<double>().ToArray(),
            Predicted = predicted,
            Label = DrLabels[predicted],
            LabelZh = DrLabelsZh[predicted],
            Confidence = Math.Round(probs[predicted], 4),
            Mode = "onnx",
        };
    }

    // 多类模型（5 维输出）→ softmax
    private static DrGradeResult ClassificationResult(float[] logits)
    {
        float max = logits.Max();
        float[] exps = logits.Select(x => MathF.Exp(x - max)).ToArray();
        float sum = exps.Sum();
        float[] probs = exps.Select(x => x / sum).ToArray();

        int predicted = Array.IndexOf(probs, probs.Max());

        return new DrGradeResult
        {
            Classes = probs.Select(p => Math.Round(p, 4)).Cast<double>().ToArray(),
            Predicted = predicted,
            Label = DrLabels[predicted],
            LabelZh = DrLabelsZh[predicted],
            Confidence = Math.Round(probs[predicted], 4),
            Mode = "onnx",
        };
    }

    private static float[] Preprocess(string imagePath)
    {
        using var image = Image.Load<Rgb24>(imagePath);
        image.Mutate(x => x.Resize(224, 224));

        var data = new float[3 * 224 * 224];

        image.ProcessPixelRows(accessor =>
        {
            for (int y = 0; y < 224; y++)
            {
                var row = accessor.GetRowSpan(y);
                int rowBase = y * 224;
                for (int x = 0; x < 224; x++)
                {
                    var px = row[x];
                    int pix = rowBase + x;
                    // CHW 排列，BGR → RGB 且归一化
                    data[0 * 224 * 224 + pix] = (px.R / 255f - MeanR) / StdR;
                    data[1 * 224 * 224 + pix] = (px.G / 255f - MeanG) / StdG;
                    data[2 * 224 * 224 + pix] = (px.B / 255f - MeanB) / StdB;
                }
            }
        });

        return data;
    }

    public void Dispose()
    {
        _session?.Dispose();
        _session = null;
    }
}
