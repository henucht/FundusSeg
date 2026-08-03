using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using MyApp.Models;
using OpenCvSharp;
using System.IO;
using System.Threading;
using System.Threading.Tasks;

namespace MyApp.Services;

// 血管分割的 C# 原生 ONNX 推理。
// 零 Python、零 torch、零子进程，在 WPF 进程内直接跑，
// 与 OnnxDrGradingService / OnnxMultiDiseaseService 同架构。
//
// 预处理严格复现 Python 端 infer.py 的 _vessel_preprocess：
//   RGB → luma 灰度 → z-score 归一化 → min-max 缩放到[0,255]
//        → CLAHE(clipLimit=2.0, 8×8) → gamma 1.2 → /255
// 关键对齐点：Python 用 np.astype(np.uint8) 做的是「截断取整」（非四舍五入），
//            C# 侧统一用 (byte) 强转以保证数值一致。
public class OnnxVesselSegService
{
    private readonly string _modelPath;
    private InferenceSession? _session;
    private string? _inputName;

    private static readonly string[] ImageExts =
        [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".ppm"];

    // 叠加色（RGB）与混合系数，与 Python save_outputs 完全一致
    private static readonly double[] OverlayRgb = [230, 60, 60];
    private const double BaseWeight = 0.45;
    private const double OverlayWeight = 0.55;

    public bool IsAvailable => File.Exists(_modelPath);

    public OnnxVesselSegService(string modelPath)
    {
        _modelPath = modelPath;
    }

    private InferenceSession GetSession()
    {
        if (_session is not null) return _session;
        _session = new InferenceSession(_modelPath);
        // 动态取输入名（导出时命名为 "patch"，此处稳妥起见按元数据取）
        foreach (var name in _session.InputMetadata.Keys)
        {
            _inputName = name;
            break;
        }
        return _session;
    }

    // 镜像 PythonInferenceService.RunAsync 的签名，便于在 ViewModel 中直接替换。
    // 支持单张图片或文件夹（批量）。onProgress 在后台线程回调。
    public Task<InferenceResult?> RunAsync(
        string inputPath,
        string outputDir,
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
                    Message = "预处理（luma / z-score / CLAHE / gamma）..."
                });

                var input = Preprocess(srcBgr, out int h, out int w);

                onProgress(new InferenceProgress
                {
                    Stage = "inference",
                    Progress = 0.6,
                    Message = "ONNX 血管分割推理..."
                });

                var mask = Infer(input, h, w);

                onProgress(new InferenceProgress
                {
                    Stage = "saving",
                    Progress = 0.85,
                    Message = "保存掩膜与预览图..."
                });

                last = SaveOutputs(srcBgr, mask, subDir);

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

    // ---- 预处理：严格对齐 Python infer.py._vessel_preprocess ----
    // 返回 DenseTensor [1,1,H,W] ∈[0,1]
    private DenseTensor<float> Preprocess(Mat srcBgr, out int h, out int w)
    {
        h = srcBgr.Rows;
        w = srcBgr.Cols;
        int n = h * w;

        // 1) 手动 luma（保留浮点精度，不能用 BGR2GRAY，否则会先量化成 uint8）
        //    luma = R*0.299 + G*0.587 + B*0.114
        var gray = new float[n];
        var indexer = srcBgr.GetGenericIndexer<Vec3b>();
        for (int y = 0; y < h; y++)
        {
            int rowBase = y * w;
            for (int x = 0; x < w; x++)
            {
                var px = indexer[y, x];       // OpenCV 通道序为 BGR
                float b = px.Item0;
                float g = px.Item1;
                float r = px.Item2;
                gray[rowBase + x] = r * 0.299f + g * 0.587f + b * 0.114f;
            }
        }

        // 2) z-score（numpy 默认总体标准差 ddof=0），+1e-6 与 Python 一致
        double mean = 0;
        for (int i = 0; i < n; i++) mean += gray[i];
        mean /= n;
        double var = 0;
        for (int i = 0; i < n; i++) { double d = gray[i] - mean; var += d * d; }
        var /= n;
        double std = Math.Sqrt(var) + 1e-6;

        var normed = new float[n];
        for (int i = 0; i < n; i++) normed[i] = (float)((gray[i] - mean) / std);

        // 3) min-max 缩放到 [0,255]
        float mn = normed[0], mx = normed[0];
        for (int i = 1; i < n; i++)
        {
            if (normed[i] < mn) mn = normed[i];
            if (normed[i] > mx) mx = normed[i];
        }
        var scaledBytes = new byte[n];
        if (mx > mn)
        {
            double range = (mx - mn) + 1e-6;
            for (int i = 0; i < n; i++)
            {
                double v = (normed[i] - mn) / range * 255.0;
                // Python: .astype(np.uint8) → 截断取整（向零取整）
                scaledBytes[i] = (byte)v;
            }
        }
        // 若 mx==mn 则全 0（数组默认即 0），与 Python np.zeros_like 一致

        using var grayMat = Mat.FromPixelData(h, w, MatType.CV_8UC1, scaledBytes);

        // 4) CLAHE(clipLimit=2.0, tileGridSize=8×8)
        using var clahe = Cv2.CreateCLAHE(2.0, new OpenCvSharp.Size(8, 8));
        using var claheOut = new Mat();
        clahe.Apply(grayMat, claheOut);

        // 5) gamma 1.2：LUT[i] = (byte)((i/255)^(1/1.2) * 255)（同样截断取整）
        var lut = new byte[256];
        for (int i = 0; i < 256; i++)
            lut[i] = (byte)(Math.Pow(i / 255.0, 1.0 / 1.2) * 255.0);
        using var lutMat = Mat.FromPixelData(1, 256, MatType.CV_8UC1, lut);
        using var gammaOut = new Mat();
        Cv2.LUT(claheOut, lutMat, gammaOut);

        // 6) /255 → float 张量 [1,1,H,W]
        gammaOut.GetArray(out byte[] gbytes);
        var data = new float[n];
        for (int i = 0; i < n; i++) data[i] = gbytes[i] / 255.0f;

        return new DenseTensor<float>(data, [1, 1, h, w]);
    }

    // ---- 推理：输出 [1,2,H,W] softmax，取通道1（血管概率）>0.5 ----
    private bool[] Infer(DenseTensor<float> input, int h, int w)
    {
        var session = GetSession();
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(_inputName ?? "patch", input),
        };
        using var results = session.Run(inputs);
        var output = results[0].AsTensor<float>().ToArray(); // [1,2,H,W] 展平

        int n = h * w;
        var mask = new bool[n];
        // 通道1 起始偏移 = 1*H*W
        int ch1 = n;
        for (int i = 0; i < n; i++)
            mask[i] = output[ch1 + i] > 0.5f;
        return mask;
    }

    // ---- 输出：mask PNG + 原图 PNG + 红色叠加 PNG，返回结果路径 ----
    private InferenceResult SaveOutputs(Mat srcBgr, bool[] mask, string outputDir)
    {
        Directory.CreateDirectory(outputDir);
        int h = srcBgr.Rows, w = srcBgr.Cols;

        // mask_vessel.png（二值）
        var maskBytes = new byte[h * w];
        for (int i = 0; i < mask.Length; i++) maskBytes[i] = mask[i] ? (byte)255 : (byte)0;
        using var maskMat = Mat.FromPixelData(h, w, MatType.CV_8UC1, maskBytes);
        var maskPng = Path.Combine(outputDir, "mask_vessel.png");
        ImWriteUnicode(maskPng, maskMat);

        // preview_orig.png（原图，直接存 BGR 副本）
        var origPng = Path.Combine(outputDir, "preview_orig.png");
        ImWriteUnicode(origPng, srcBgr);

        // preview_overlay_vessel.png（血管处红色叠加）
        // Python: overlay[m] = 0.45*base + 0.55*[230,60,60] (RGB) → BGR:[60,60,230]
        double ob = BaseWeight * 0 + OverlayWeight * OverlayRgb[2]; // 蓝分量目标: 0.55*60
        double og = OverlayWeight * OverlayRgb[1];                  // 绿分量目标: 0.55*60
        double or_ = OverlayWeight * OverlayRgb[0];                 // 红分量目标: 0.55*230
        using var overlay = srcBgr.Clone();
        var ind = overlay.GetGenericIndexer<Vec3b>();
        for (int y = 0; y < h; y++)
        {
            int rowBase = y * w;
            for (int x = 0; x < w; x++)
            {
                if (!mask[rowBase + x]) continue;
                var px = ind[y, x]; // BGR
                double nb = BaseWeight * px.Item0 + OverlayWeight * OverlayRgb[2]; // B ← 60
                double ng = BaseWeight * px.Item1 + OverlayWeight * OverlayRgb[1]; // G ← 60
                double nr = BaseWeight * px.Item2 + OverlayWeight * OverlayRgb[0]; // R ← 230
                ind[y, x] = new Vec3b((byte)nb, (byte)ng, (byte)nr);
            }
        }
        var overlayPng = Path.Combine(outputDir, "preview_overlay_vessel.png");
        ImWriteUnicode(overlayPng, overlay);

        return new InferenceResult
        {
            Mask = maskPng,
            PreviewOrig = origPng,
            PreviewOverlay = overlayPng,
            Cdr = null,
            Task = "vessel",
        };
    }

    // ---- 工具：兼容中文/非 ASCII 路径的读写（Cv2.ImRead/ImWrite 对非 ASCII 路径有 bug）----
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
