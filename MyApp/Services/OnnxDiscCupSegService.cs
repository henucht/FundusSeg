using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using MyApp.Models;
using OpenCvSharp;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;

namespace MyApp.Services;

// 视盘/视杯（disc/cup）分割的 C# 原生 ONNX 推理。
// 零 Python、零 torch、零子进程，在 WPF 进程内直接跑，与 OnnxVesselSegService 同架构。
//
// 严格复现 Python 端 infer.py 的 run_disccup_real + save_outputs：
//   预处理：RGB → resize(512, 默认；或模型实际输入尺寸) → ImageNet 归一化 → [1,3,H,W]
//   推理  ：ONNX 3 类输出 [1,3,H,W]，argmax → 0=背景 / 1=视盘 / 2=视杯
//   后处理：resize 回原图(NEAREST) → 清理(填洞+开运算+最大连通域) → 杯裁剪到盘内
//   指标  ：CDR = 杯垂直直径 / 盘垂直直径（与 Python compute_cdr 一致）
//   输出  ：mask_disc.png / mask_cup.png / preview_orig.png / preview_overlay_{task}.png
//
// 约定：把真实 ONNX 放到 python/weights/disc_cup.onnx 即自动启用（IsAvailable）。
//       无该文件时本服务不可用，调用方（MainViewModel）会自动回退到 Python 后端。
public class OnnxDiscCupSegService
{
    private readonly string _modelPath;
    private InferenceSession? _session;
    private string? _inputName;
    private int _modelH = 512;
    private int _modelW = 512;

    private static readonly string[] ImageExts =
        [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".ppm"];

    // 叠加色（RGB），与 Python save_outputs 完全一致
    //   杯填充：RGB(220,40,40) → BGR(40,40,220)
    //   盘描边：RGB(240,200,40) → BGR(40,200,240)
    private static readonly double[] CupRgb = [220, 40, 40];
    private static readonly double[] DiscRimRgb = [240, 200, 40];

    public bool IsAvailable => File.Exists(_modelPath);

    public OnnxDiscCupSegService(string modelPath)
    {
        _modelPath = modelPath;
    }

    private InferenceSession GetSession()
    {
        if (_session is not null) return _session;
        _session = new InferenceSession(_modelPath);
        // 动态取输入名（转换模板命名为 "input"，此处稳妥起见按元数据取）
        foreach (var name in _session.InputMetadata.Keys)
        {
            _inputName = name;
            break;
        }
        // 解析输入尺寸：动态轴为 null，则默认 512（与 Python run_disccup_real 的 "or 512" 一致）
        var dims = _session.InputMetadata[_inputName!].Dimensions;
        if (dims.Length >= 4)
        {
            if (dims[2] is int h && h > 0) _modelH = h;
            if (dims[3] is int w && w > 0) _modelW = w;
        }
        return _session;
    }

    // 镜像 PythonInferenceService.RunAsync 的签名（多了 task 参数，因盘/杯一次推理同出）。
    // 支持单张图片或文件夹（批量）。onProgress 在后台线程回调。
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

                int H0 = srcBgr.Rows, W0 = srcBgr.Cols;

                onProgress(new InferenceProgress
                {
                    Stage = "preprocess",
                    Progress = 0.35,
                    Message = "预处理（resize / ImageNet 归一化）..."
                });

                var (disc, cup) = Infer(srcBgr, H0, W0, out int mh, out int mw);

                onProgress(new InferenceProgress
                {
                    Stage = "inference",
                    Progress = 0.6,
                    Message = "ONNX 视盘/视杯分割推理..."
                });

                onProgress(new InferenceProgress
                {
                    Stage = "saving",
                    Progress = 0.85,
                    Message = "保存掩膜与预览图..."
                });

                double? cdr = ComputeCdr(cup, disc);
                last = SaveOutputs(srcBgr, disc, cup, task, cdr, subDir);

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

    // ---- 预处理 + 推理：返回原图尺寸(已 resize 回原图)的盘/杯二值掩膜 ----
    private (Mat disc, Mat cup) Infer(Mat srcBgr, int H0, int W0, out int mh, out int mw)
    {
        var session = GetSession();
        mh = _modelH;
        mw = _modelW;

        // 1) BGR → RGB → resize(模型尺寸, LINEAR) → ImageNet 归一化
        using var rgb = new Mat();
        Cv2.CvtColor(srcBgr, rgb, ColorConversionCodes.BGR2RGB);
        using var resized = new Mat();
        Cv2.Resize(rgb, resized, new OpenCvSharp.Size(mw, mh), 0, 0, InterpolationFlags.Linear);

        int n = mh * mw;
        var data = new float[3 * n];
        var idx = resized.GetGenericIndexer<Vec3b>();
        for (int y = 0; y < mh; y++)
        {
            int rowBase = y * mw;
            for (int x = 0; x < mw; x++)
            {
                var px = idx[y, x]; // RGB 序：Item0=R, Item1=G, Item2=B
                int i = rowBase + x;
                data[i] = (px.Item0 / 255f - 0.485f) / 0.229f; // R
                data[n + i] = (px.Item1 / 255f - 0.456f) / 0.224f; // G
                data[2 * n + i] = (px.Item2 / 255f - 0.406f) / 0.225f; // B
            }
        }

        var tensor = new DenseTensor<float>(data, [1, 3, mh, mw]);
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(_inputName ?? "image", tensor),
        };
        using var results = session.Run(inputs);
        var outArr = results[0].AsTensor<float>().ToArray(); // [1,3,mh,mw] 展平

        // 2) argmax 通道轴 → 标签图 0/1/2
        var labelBytes = new byte[n];
        for (int i = 0; i < n; i++)
        {
            float v0 = outArr[i];
            float v1 = outArr[n + i];
            float v2 = outArr[2 * n + i];
            int lab = 0;
            if (v1 >= v0 && v1 >= v2) lab = 1;
            else if (v2 >= v0 && v2 >= v1) lab = 2;
            labelBytes[i] = (byte)lab;
        }
        using var labelMat = Mat.FromPixelData(mh, mw, MatType.CV_8UC1, labelBytes);

        // 3) resize 回原图（NEAREST），再拆盘/杯
        using var labelUp = new Mat();
        Cv2.Resize(labelMat, labelUp, new OpenCvSharp.Size(W0, H0), 0, 0, InterpolationFlags.Nearest);
        labelUp.GetArray<byte>(out byte[] upBytes);

        var discBytes = new byte[H0 * W0];
        var cupBytes = new byte[H0 * W0];
        for (int i = 0; i < H0 * W0; i++)
        {
            discBytes[i] = upBytes[i] == 1 ? (byte)255 : (byte)0;
            cupBytes[i] = upBytes[i] == 2 ? (byte)255 : (byte)0;
        }
        var discMat = Mat.FromPixelData(H0, W0, MatType.CV_8UC1, discBytes);
        var cupMat = Mat.FromPixelData(H0, W0, MatType.CV_8UC1, cupBytes);

        // 4) 清理 + 杯裁剪到盘内（与 Python run_disccup_real 一致）
        discMat = CleanMask(discMat);
        cupMat = CleanMask(cupMat);
        using var discBin = discMat.Clone();
        Cv2.BitwiseAnd(cupMat, discBin, cupMat); // 杯必须落在盘内

        return (discMat, cupMat);
    }

    // ---- 清理掩膜：开运算 + 填洞 + 保留最大连通域（镜像 scipy binary_fill_holes/opening/label）----
    private static Mat CleanMask(Mat bin)
    {
        using var e = new Mat();
        Cv2.Erode(bin, e, null, new OpenCvSharp.Point(-1, -1), 1);
        using var d = new Mat();
        Cv2.Dilate(e, d, null, new OpenCvSharp.Point(-1, -1), 1);
        using var filled = FillHoles(d);
        return LargestComponent(filled);
    }

    // 填洞：从 (0,0) 漫水标出外部背景，未达之处且原为 0 即孔洞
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

    // 保留最大连通域（OpenCV ConnectedComponentsWithStats）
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

    // ---- CDR：垂直直径比（与 Python compute_cdr 一致；退化回面积等效直径比）----
    private static double? ComputeCdr(Mat cup, Mat disc)
    {
        long dc = Cv2.CountNonZero(cup);
        long dd = Cv2.CountNonZero(disc);
        if (dd <= 0) return null;

        int cupD = VDiam(cup);
        int discD = VDiam(disc);
        if (discD > 0 && cupD > 0)
            return Math.Round((double)cupD / discD, 3);
        return Math.Round(Math.Sqrt(dc) / Math.Sqrt(dd), 3);
    }

    private static int VDiam(Mat bin)
    {
        bin.GetArray<byte>(out byte[] data);
        int h = bin.Rows, w = bin.Cols;
        int minY = -1, maxY = -1;
        for (int y = 0; y < h; y++)
        {
            int rowBase = y * w;
            bool any = false;
            for (int x = 0; x < w; x++)
            {
                if (data[rowBase + x] != 0) { any = true; break; }
            }
            if (any)
            {
                if (minY == -1) minY = y;
                maxY = y;
            }
        }
        return minY == -1 ? 0 : (maxY - minY + 1);
    }

    // ---- 输出：mask_disc/mask_cup/preview_orig/preview_overlay_{task}，返回结果路径 ----
    private InferenceResult SaveOutputs(Mat srcBgr, Mat disc, Mat cup, string task, double? cdr, string outputDir)
    {
        Directory.CreateDirectory(outputDir);

        var discPng = Path.Combine(outputDir, "mask_disc.png");
        var cupPng = Path.Combine(outputDir, "mask_cup.png");
        ImWriteUnicode(discPng, disc);
        ImWriteUnicode(cupPng, cup);

        var origPng = Path.Combine(outputDir, "preview_orig.png");
        ImWriteUnicode(origPng, srcBgr);

        // preview_overlay_{task}.png：杯红填充 + 盘黄描边（与 Python save_outputs 同色）
        using var overlay = srcBgr.Clone();
        var ind = overlay.GetGenericIndexer<Vec3b>();
        int h = srcBgr.Rows, w = srcBgr.Cols;

        cup.GetArray<byte>(out byte[] cupB);
        for (int i = 0; i < cupB.Length; i++)
        {
            if (cupB[i] == 0) continue;
            int y = i / w, x = i % w;
            var px = ind[y, x];
            double nb = 0.5 * px.Item0 + 0.5 * CupRgb[2];     // B ← 40
            double ng = 0.5 * px.Item1 + 0.5 * CupRgb[1];     // G ← 40
            double nr = 0.5 * px.Item2 + 0.5 * CupRgb[0];     // R ← 220
            ind[y, x] = new Vec3b((byte)nb, (byte)ng, (byte)nr);
        }

        using var eroded = new Mat();
        Cv2.Erode(disc, eroded, null, new OpenCvSharp.Point(-1, -1), 3);
        using var notEroded = new Mat();
        Cv2.BitwiseNot(eroded, notEroded);
        using var rim = new Mat();
        Cv2.BitwiseAnd(disc, notEroded, rim);
        rim.GetArray<byte>(out byte[] rimB);
        for (int i = 0; i < rimB.Length; i++)
        {
            if (rimB[i] == 0) continue;
            int y = i / w, x = i % w;
            var px = ind[y, x];
            double nb = 0.5 * px.Item0 + 0.5 * DiscRimRgb[2]; // B ← 40
            double ng = 0.5 * px.Item1 + 0.5 * DiscRimRgb[1]; // G ← 200
            double nr = 0.5 * px.Item2 + 0.5 * DiscRimRgb[0]; // R ← 240
            ind[y, x] = new Vec3b((byte)nb, (byte)ng, (byte)nr);
        }

        var overlayPng = Path.Combine(outputDir, $"preview_overlay_{task}.png");
        ImWriteUnicode(overlayPng, overlay);

        return new InferenceResult
        {
            Mask = task == "cup" ? cupPng : discPng,
            PreviewOrig = origPng,
            PreviewOverlay = overlayPng,
            Cdr = cdr,
            Task = task,
        };
    }

    // ---- 工具：兼容中文/非 ASCII 路径的读写 ----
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
