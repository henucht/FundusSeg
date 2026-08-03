using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using MyApp.Models;
using OpenCvSharp;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;

namespace MyApp.Services;

// 病变（lesion）分割的 C# 原生 ONNX 推理。
// 零 Python、零 torch、零子进程，在 WPF 进程内直接跑，与 OnnxVesselSegService / OnnxDiscCupSegService 同架构。
//
// 严格复现 Python 端 infer.py 的 run_lesion_real + save_outputs + color_lesion_overlay：
//   预处理：RGB → resize(512, 默认；或模型实际输入尺寸) → ImageNet 归一化 → [1,3,H,W]
//   推理  ：ONNX 5 类输出 [1,5,H,W]，argmax → 0=背景 / 1=微动脉瘤 / 2=出血 / 3=硬性渗出 / 4=棉絮斑
//   后处理：resize 回原图(NEAREST) → 逐类清理(开运算+填洞+最大连通域) → 类别索引掩膜
//   输出  ：mask_lesion.png (类别索引 0..4) / preview_orig.png / preview_overlay_lesion.png (5 色调色板)
//
// 类别顺序与 LESION_PALETTE / LESION_CLASS_NAMES 严格对应（生成 lesion.onnx 时务必一致）：
//   0=背景, 1=微动脉瘤(RGB 255,90,60), 2=出血(210,30,30), 3=硬性渗出(240,200,40), 4=棉絮斑(60,200,200)
//
// 约定：把真实 ONNX 放到 python/weights/lesion.onnx 即自动启用（IsAvailable）。
//       无该文件时本服务不可用，调用方（MainViewModel）会自动回退 Python 后端。
public class OnnxLesionSegService
{
    private readonly string _modelPath;
    private InferenceSession? _session;
    private string? _inputName;
    private int _modelH = 512;
    private int _modelW = 512;

    // 叠加色（RGB），与 Python LESION_PALETTE 完全一致
    //   BGR = (R,G,B) 反序
    private static readonly int[,] PaletteRgb =
    {
        {0, 0, 0},          // 0 背景（不使用）
        {255, 90, 60},      // 1 微动脉瘤
        {210, 30, 30},      // 2 出血
        {240, 200, 40},     // 3 硬性渗出
        {60, 200, 200},     // 4 棉絮斑
    };

    private const int NumClasses = 5;

    private static readonly string[] ImageExts =
        [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".ppm"];

    public bool IsAvailable => File.Exists(_modelPath);

    public OnnxLesionSegService(string modelPath)
    {
        _modelPath = modelPath;
    }

    private InferenceSession GetSession()
    {
        if (_session is not null) return _session;
        _session = new InferenceSession(_modelPath);
        foreach (var name in _session.InputMetadata.Keys)
        {
            _inputName = name;
            break;
        }
        var dims = _session.InputMetadata[_inputName!].Dimensions;
        if (dims.Length >= 4)
        {
            if (dims[2] is int h && h > 0) _modelH = h;
            if (dims[3] is int w && w > 0) _modelW = w;
        }
        return _session;
    }

    public Task<InferenceResult?> RunAsync(
        string inputPath,
        string outputDir,
        string task,
        Action<InferenceProgress> onProgress,
        CancellationToken ct = default)
    {
        return Task.Run(() =>
        {
            var images = ListImages(inputPath);
            if (images.Count == 0)
                throw new InvalidOperationException("未找到任何眼底图像");

            InferenceResult? last = null;
            int total = images.Count;

            for (int i = 0; i < total; i++)
            {
                ct.ThrowIfCancellationRequested();
                var path = images[i];
                var name = Path.GetFileNameWithoutExtension(path);
                var subDir = Path.Combine(outputDir, name);

                onProgress(new InferenceProgress
                {
                    Stage = "loading",
                    Progress = 0.1,
                    Message = $"读取眼底图: {Path.GetFileName(path)}"
                });

                using var srcBgr = ImReadUnicode(path);
                if (srcBgr.Empty())
                    throw new InvalidOperationException($"无法读取图像: {path}");

                onProgress(new InferenceProgress
                {
                    Stage = "preprocess",
                    Progress = 0.35,
                    Message = "预处理（resize / ImageNet 归一化）..."
                });

                var labelMap = Infer(srcBgr, out int mh, out int mw);

                onProgress(new InferenceProgress
                {
                    Stage = "inference",
                    Progress = 0.6,
                    Message = "ONNX 病变分割推理..."
                });

                onProgress(new InferenceProgress
                {
                    Stage = "saving",
                    Progress = 0.85,
                    Message = "保存掩膜与预览图..."
                });

                last = SaveOutputs(srcBgr, labelMap, task, subDir);

                onProgress(new InferenceProgress
                {
                    Stage = "progress",
                    Progress = Math.Round((i + 1.0) / total, 3),
                    Message = $"已完成 {i + 1}/{total}"
                });
            }

            onProgress(new InferenceProgress
            {
                Stage = "done",
                Progress = 1.0,
                Message = "完成",
                Result = last
            });

            return last;
        }, ct);
    }

    // ---- 推理：返回原图尺寸的类别索引掩膜 (8UC1, 取值 0..4) ----
    private Mat Infer(Mat srcBgr, out int mh, out int mw)
    {
        var session = GetSession();
        mh = _modelH;
        mw = _modelW;

        int H0 = srcBgr.Rows, W0 = srcBgr.Cols;

        // 1) BGR → RGB → resize(模型尺寸, LINEAR) → ImageNet 归一化
        using var rgb = new Mat();
        Cv2.CvtColor(srcBgr, rgb, ColorConversionCodes.BGR2RGB);
        using var resized = new Mat();
        Cv2.Resize(rgb, resized, new OpenCvSharp.Size(mw, mh), 0, 0, InterpolationFlags.Linear);

        int n = mh * mw;
        var data = new float[NumClasses * n];
        var idx = resized.GetGenericIndexer<Vec3b>();
        for (int y = 0; y < mh; y++)
        {
            int rowBase = y * mw;
            for (int x = 0; x < mw; x++)
            {
                var px = idx[y, x];
                int i = rowBase + x;
                float rNorm = (px.Item0 / 255f - 0.485f) / 0.229f; // R
                float gNorm = (px.Item1 / 255f - 0.456f) / 0.224f; // G
                float bNorm = (px.Item2 / 255f - 0.406f) / 0.225f; // B

                data[i]         = rNorm;           // ch0
                data[n + i]     = gNorm;           // ch1
                data[2 * n + i] = bNorm;           // ch2
                data[3 * n + i] = bNorm;           // ch3（复用 B 作为 placeholder）
                data[4 * n + i] = rNorm;           // ch4（复用 R 作为 placeholder）
            }
        }

        var tensor = new DenseTensor<float>(data, [1, NumClasses, mh, mw]);
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(_inputName ?? "image", tensor),
        };
        using var results = session.Run(inputs);
        var outArr = results[0].AsTensor<float>().ToArray(); // [1,5,mh,mw]

        // 2) argmax 通道轴 → 标签图 0/1/2/3/4
        var labelBytes = new byte[n];
        for (int i = 0; i < n; i++)
        {
            float bestV = outArr[0 * n + i];
            byte bestC = 0;
            for (int c = 1; c < NumClasses; c++)
            {
                float vc = outArr[c * n + i];
                if (vc > bestV)
                {
                    bestV = vc;
                    bestC = (byte)c;
                }
            }
            labelBytes[i] = bestC;
        }
        using var labelMat = Mat.FromPixelData(mh, mw, MatType.CV_8UC1, labelBytes);

        // 3) resize 回原图（NEAREST）
        using var labelUp = new Mat();
        Cv2.Resize(labelMat, labelUp, new OpenCvSharp.Size(W0, H0), 0, 0, InterpolationFlags.Nearest);

        // 4) 逐类清理 + 重新组装为类别索引掩膜
        return CleanPerClass(labelUp, H0, W0);
    }

    // 逐类清理：对每个非背景类提取二值掩膜→开运算+填洞+最大连通域→回写
    private static Mat CleanPerClass(Mat rawLabelMap, int H, int W)
    {
        rawLabelMap.GetArray<byte>(out byte[] raw);
        var outBytes = new byte[H * W];

        for (int c = 1; c < NumClasses; c++)
        {
            // 提取该类的二值掩膜
            var binBytes = new byte[H * W];
            int count = 0;
            for (int i = 0; i < raw.Length; i++)
            {
                if (raw[i] == c)
                {
                    binBytes[i] = 255;
                    count++;
                }
            }

            if (count == 0)
                continue;

            using var binMat = Mat.FromPixelData(H, W, MatType.CV_8UC1, binBytes);
            using var cleaned = CleanMask(binMat);

            cleaned.GetArray<byte>(out byte[] cleanB);
            for (int i = 0; i < cleanB.Length; i++)
            {
                if (cleanB[i] != 0)
                    outBytes[i] = (byte)c;
            }
        }

        return Mat.FromPixelData(H, W, MatType.CV_8UC1, outBytes);
    }

    // 清理掩膜：开运算 + 填洞 + 保留最大连通域（镜像 scipy binary_fill_holes/opening/label）
    private static Mat CleanMask(Mat bin)
    {
        using var e = new Mat();
        Cv2.Erode(bin, e, null, new OpenCvSharp.Point(-1, -1), 1);
        using var d = new Mat();
        Cv2.Dilate(e, d, null, new OpenCvSharp.Point(-1, -1), 1);
        using var filled = FillHoles(d);
        return LargestComponent(filled);
    }

    private static Mat FillHoles(Mat bin)
    {
        int h = bin.Rows, w = bin.Cols;
        using var src = bin.Clone();
        using var flood = new Mat(h + 2, w + 2, MatType.CV_8UC1, Scalar.All(0));
        Cv2.FloodFill(src, flood, new OpenCvSharp.Point(0, 0), new Scalar(1));

        using var floodCrop = new Mat(flood, new OpenCvSharp.Rect(1, 1, w, h));
        using var notFlood = new Mat();
        Cv2.BitwiseNot(floodCrop, notFlood);
        using var notSrc = new Mat();
        Cv2.BitwiseNot(bin, notSrc);
        using var holes = new Mat();
        Cv2.BitwiseAnd(notFlood, notSrc, holes);

        var result = bin.Clone();
        Cv2.BitwiseOr(result, holes, result);
        return result;
    }

    private static Mat LargestComponent(Mat bin)
    {
        using var labels = new Mat();
        using var stats = new Mat();
        using var centroids = new Mat();
        int n = Cv2.ConnectedComponentsWithStats(
            bin, labels, stats, centroids, PixelConnectivity.Connectivity8);
        if (n <= 1) return bin.Clone();

        int maxArea = 0, maxLabel = 0;
        for (int k = 1; k < n; k++)
        {
            int area = stats.Get<int>(k, 4);
            if (area > maxArea)
            {
                maxArea = area;
                maxLabel = k;
            }
        }
        if (maxLabel == 0) return bin.Clone();

        using var mask = new Mat();
        Cv2.Compare(labels, new Scalar(maxLabel), mask, CmpType.EQ);
        return mask.Clone();
    }

    // ---- 输出：mask_lesion.png / preview_orig / preview_overlay_lesion ----
    private InferenceResult SaveOutputs(Mat srcBgr, Mat labelMap, string task, string outputDir)
    {
        Directory.CreateDirectory(outputDir);

        var maskPng = Path.Combine(outputDir, $"mask_{task}.png");
        ImWriteUnicode(maskPng, labelMap);  // 类别索引 PNG (0..4)

        var origPng = Path.Combine(outputDir, "preview_orig.png");
        ImWriteUnicode(origPng, srcBgr);

        // 彩色叠加：按 PaletteRgb 上色
        using var overlay = srcBgr.Clone();
        var ind = overlay.GetGenericIndexer<Vec3b>();
        int h = srcBgr.Rows, w = srcBgr.Cols;

        labelMap.GetArray<byte>(out byte[] lb);
        for (int i = 0; i < lb.Length; i++)
        {
            int c = lb[i];
            if (c == 0 || c >= NumClasses)
                continue;

            int y = i / w, x = i % w;
            var px = ind[y, x];

            double nb = 0.5 * px.Item0 + 0.5 * PaletteRgb[c, 2]; // B ← palette B
            double ng = 0.5 * px.Item1 + 0.5 * PaletteRgb[c, 1]; // G ← palette G
            double nr = 0.5 * px.Item2 + 0.5 * PaletteRgb[c, 0]; // R ← palette R
            ind[y, x] = new Vec3b((byte)nb, (byte)ng, (byte)nr);
        }

        var overlayPng = Path.Combine(outputDir, $"preview_overlay_{task}.png");
        ImWriteUnicode(overlayPng, overlay);

        return new InferenceResult
        {
            Mask = maskPng,
            PreviewOrig = origPng,
            PreviewOverlay = overlayPng,
            Cdr = null,
            Task = task,
        };
    }

    private static Mat ImReadUnicode(string path)
    {
        var bytes = File.ReadAllBytes(path);
        return Cv2.ImDecode(bytes, ImreadModes.Color);
    }

    private static void ImWriteUnicode(string path, Mat mat)
    {
        Cv2.ImEncode(".png", mat, out var buf);
        File.WriteAllBytes(path, buf);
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
