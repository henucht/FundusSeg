using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using MyApp.Models;
using OpenCvSharp;
using System.IO;
using System.Threading;
using System.Threading.Tasks;

namespace MyApp.Services;

// 视网膜动静脉（A/V）分割的 C# 原生 ONNX 推理。
// 零 Python、零 torch、零子进程，在 WPF 进程内直接跑，与 OnnxVesselSegService 同架构。
//
// 模型：RRWNet (j-morano/rrwnet)，RITE 权重导出为 av.onnx。
//   输出：3 通道 sigmoid 概率，通道顺序 = [artery, vein, blood_vessel]。
//   A/V 分类：在 blood_vessel>0.5 的区域内，对 (artery, vein) 两通道 argmax
//             → 动脉 / 静脉；其余为背景。
//
// 预处理（复现 Python 端 preprocessing.enhance_image 的「无 ROI 掩膜」近似）：
//   原论文 enhance_image 需要血管 ROI 掩膜（用掩膜做局部高通增强）。
//   本服务默认采用 maskless 近似：zoom(crop 回原尺寸) → 整图高斯高通(unsharp)
//   → 按全局 std 归一化 → 线性拉伸到 [0,1]。该近似不依赖外部掩膜，自包含可用。
//   （若要论文级精度，可改用 vessel.onnx 的输出作为 ROI 掩膜，见下方注释。）
//
// 尺寸约定：UNet 要求输入为 32 的倍数（5 次下采样对称性）。
//   本服务自动零填充到 32 倍数，调用 ONNX，再裁剪回原图尺寸（与 Python pad_images_unet 一致）。
//
// 约定：把 av.onnx 放到 python/weights/av.onnx 即自动启用（IsAvailable）。
//       无该文件时本服务不可用，调用方（MainViewModel）会自动回退到 Python 后端。
public class OnnxAVSegService
{
    private readonly string _modelPath;
    private InferenceSession? _session;
    private string? _inputName;

    private static readonly string[] ImageExts =
        [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".ppm"];

    // A/V 叠加色（RGB）
    //   动脉 = 红 (220,40,40) → BGR(40,40,220)
    //   静脉 = 绿 (40,200,80) → BGR(80,200,40)
    private const double BaseWeight = 0.5;
    private static readonly double[] ArteryRgb = [220, 40, 40];
    private static readonly double[] VeinRgb = [40, 200, 80];

    private const int Div = 32; // UNet 下采样倍数

    public bool IsAvailable => File.Exists(_modelPath);

    public OnnxAVSegService(string modelPath)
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
        return _session;
    }

    // 镜像 PythonInferenceService.RunAsync 的签名，便于在 ViewModel 中直接替换。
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

                var srcBgr = ImReadUnicode(path);
                if (srcBgr.Empty())
                {
                    srcBgr.Dispose();
                    throw new InvalidOperationException($"无法读取图像: {path}");
                }

                // 限制最大边长，避免 248MB 大模型在超大图上原生 OOM / 卡死（导致进程闪退）。
                const int MaxSide = 1280;
                int H0 = srcBgr.Rows, W0 = srcBgr.Cols;
                Mat work = srcBgr;
                if (Math.Max(H0, W0) > MaxSide)
                {
                    double scale = (double)MaxSide / Math.Max(H0, W0);
                    int nh = (int)Math.Round(H0 * scale), nw = (int)Math.Round(W0 * scale);
                    var resized = new Mat();
                    Cv2.Resize(srcBgr, resized, new OpenCvSharp.Size(nw, nh));
                    srcBgr.Dispose();
                    work = resized;
                    H0 = nh; W0 = nw;
                }

                onProgress(new InferenceProgress
                {
                    Stage = "preprocess",
                    Progress = 0.35,
                    Message = "预处理（maskless 高通增强 / 零填充到 32 倍数）..."
                });

                // 1) 增强 → float[0,1] HWC（CV_32FC3）
                using var enhanced = Enhance(work, out int h, out int w);

                // 2) 零填充到 32 倍数 → NCHW 张量
                PadTo32(enhanced, out var tensor, out int padTop, out int padLeft,
                        out int Hp, out int Wp);

                onProgress(new InferenceProgress
                {
                    Stage = "inference",
                    Progress = 0.6,
                    Message = "ONNX 动静脉分割推理..."
                });

                // 3) 推理 → [1,3,Hp,Wp] → 裁剪回 [H0,W0] 的 3 通道概率
                var prob = Infer(tensor, Hp, Wp, padTop, padLeft, H0, W0);

                onProgress(new InferenceProgress
                {
                    Stage = "saving",
                    Progress = 0.85,
                    Message = "保存掩膜与预览图..."
                });

                last = SaveOutputs(work, prob, H0, W0, subDir);
                work.Dispose();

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

    // ---- 预处理：maskless 高通增强（近似论文 enhance_image，无需 ROI 掩膜）----
    // 返回 CV_32FC3，数值范围 [0,1]，HWC。
    private static Mat Enhance(Mat srcBgr, out int h, out int w)
    {
        h = srcBgr.Rows;
        w = srcBgr.Cols;

        // BGR → RGB → /255 → float[0,1]（HWC）
        using var rgb = new Mat();
        Cv2.CvtColor(srcBgr, rgb, ColorConversionCodes.BGR2RGB);
        var fmat = new Mat();
        rgb.ConvertTo(fmat, MatType.CV_32FC3, 1.0 / 255.0);

        // 高斯高通（unsharp）：sigma 随图高缩放，参考论文固定 sigma=10 @ ~565px
        double sigma = 10.0 * (h / 565.0);
        if (sigma < 1.0) sigma = 1.0;
        using var blur = new Mat();
        Cv2.GaussianBlur(fmat, blur, new OpenCvSharp.Size(0, 0), sigma, sigma);
        using var high = new Mat();
        Cv2.Subtract(fmat, blur, high); // [H,W,3] float，可能负值

        // 全局 std 归一化（复现 subtracted/std）
        using var highFlat = high.Reshape(1); // 3ch -> 1ch，否则 GetArray<float> 在 OpenCvSharp 4.10 报通道不匹配
        highFlat.GetArray<float>(out float[] ha);
        int n3 = ha.Length;
        double mean = 0;
        for (int i = 0; i < n3; i++) mean += ha[i];
        mean /= n3;
        double var = 0;
        for (int i = 0; i < n3; i++) { double d = ha[i] - mean; var += d * d; }
        double std = Math.Sqrt(var / n3) + 1e-6;
        for (int i = 0; i < n3; i++) ha[i] = (float)((ha[i] - mean) / std);

        // 线性拉伸到 [0,1]（复现 to_0_1：按 [min,max] 映射）
        float mn = ha[0], mx = ha[0];
        for (int i = 1; i < n3; i++)
        {
            if (ha[i] < mn) mn = ha[i];
            if (ha[i] > mx) mx = ha[i];
        }
        if (mx > mn)
        {
            float range = (mx - mn) + 1e-6f;
            for (int i = 0; i < n3; i++) ha[i] = (ha[i] - mn) / range;
        }
        else
        {
            for (int i = 0; i < n3; i++) ha[i] = 0f;
        }

        var outMat = Mat.FromPixelData(h, w, MatType.CV_32FC3, ha);
        return outMat;
    }

    // ---- 零填充到 32 倍数，并构造 NCHW 张量 [1,3,Hp,Wp] ----
    private static void PadTo32(Mat enhanced, out DenseTensor<float> tensor,
        out int padTop, out int padLeft, out int Hp, out int Wp)
    {
        int h = enhanced.Rows, w = enhanced.Cols;
        int padH = (Div - (h % Div)) % Div;
        int padW = (Div - (w % Div)) % Div;
        padTop = padH / 2;
        int padBottom = padH - padTop;
        padLeft = padW / 2;
        int padRight = padW - padLeft;

        using var padded = new Mat();
        Cv2.CopyMakeBorder(enhanced, padded, padTop, padBottom, padLeft, padRight,
            BorderTypes.Constant, Scalar.Black);

        Hp = padded.Rows;
        Wp = padded.Cols;
        using var paddedFlat = padded.Reshape(1); // 3ch -> 1ch for GetArray<float>
        paddedFlat.GetArray<float>(out float[] data); // HWC

        // 转 NCHW：R 平面、G 平面、B 平面
        int n = Hp * Wp;
        var nchw = new float[3 * n];
        for (int y = 0; y < Hp; y++)
        {
            int rowBase = y * Wp;
            for (int x = 0; x < Wp; x++)
            {
                int i = (rowBase + x) * 3; // HWC 索引
                int j = rowBase + x;       // 平面索引
                nchw[j] = data[i];           // R
                nchw[n + j] = data[i + 1];   // G
                nchw[2 * n + j] = data[i + 2]; // B
            }
        }
        tensor = new DenseTensor<float>(nchw, [1, 3, Hp, Wp]);
    }

    // ---- 推理：返回裁剪回原图尺寸的 3 通道概率 float[H0*W0*3]（HWC：A,V,Vessel）----
    private float[] Infer(DenseTensor<float> tensor, int Hp, int Wp,
        int padTop, int padLeft, int H0, int W0)
    {
        var session = GetSession();
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(_inputName ?? "input", tensor),
        };
        using var results = session.Run(inputs);
        var outArr = results[0].AsTensor<float>().ToArray(); // [1,3,Hp,Wp] 展平（NCHW）

        int n = Hp * Wp;
        // 裁剪回原图（去掉 pad）
        var prob = new float[H0 * W0 * 3];
        for (int y = 0; y < H0; y++)
        {
            int sy = y + padTop;
            for (int x = 0; x < W0; x++)
            {
                int sx = x + padLeft;
                int srcBase = sy * Wp + sx;
                int dstBase = (y * W0 + x) * 3;
                prob[dstBase] = outArr[srcBase];              // artery
                prob[dstBase + 1] = outArr[n + srcBase];      // vein
                prob[dstBase + 2] = outArr[2 * n + srcBase];  // vessel
            }
        }
        return prob;
    }

    // ---- 输出：mask_av.png(红=动脉/绿=静脉) / mask_vessel.png / preview_orig / preview_overlay_av ----
    private InferenceResult SaveOutputs(Mat srcBgr, float[] prob, int h, int w, string outputDir)
    {
        Directory.CreateDirectory(outputDir);

        var avRgb = new byte[h * w * 3];   // 红=动脉, 绿=静脉
        var vesselBin = new byte[h * w];
        var avLabel = new byte[h * w];     // 0=背景,1=动脉,2=静脉

        for (int i = 0; i < h * w; i++)
        {
            float a = prob[i * 3];
            float v = prob[i * 3 + 1];
            float bv = prob[i * 3 + 2];

            vesselBin[i] = bv > 0.5f ? (byte)255 : (byte)0;

            if (bv > 0.5f)
            {
                if (a >= v)
                {
                    avLabel[i] = 1;
                    avRgb[i * 3] = 255; avRgb[i * 3 + 1] = 0; avRgb[i * 3 + 2] = 0; // 红
                }
                else
                {
                    avLabel[i] = 2;
                    avRgb[i * 3] = 0; avRgb[i * 3 + 1] = 255; avRgb[i * 3 + 2] = 0; // 绿
                }
            }
        }

        using var avMat = Mat.FromPixelData(h, w, MatType.CV_8UC3, avRgb);
        var avPng = Path.Combine(outputDir, "mask_av.png");
        ImWriteUnicode(avPng, avMat);

        using var vesselMat = Mat.FromPixelData(h, w, MatType.CV_8UC1, vesselBin);
        var vesselPng = Path.Combine(outputDir, "mask_vessel.png");
        ImWriteUnicode(vesselPng, vesselMat);

        var origPng = Path.Combine(outputDir, "preview_orig.png");
        ImWriteUnicode(origPng, srcBgr);

        // 叠加图：动脉红、静脉绿（各 0.5 权重混合，BGR 序）
        using var overlay = srcBgr.Clone();
        var ind = overlay.GetGenericIndexer<Vec3b>();
        for (int i = 0; i < h * w; i++)
        {
            if (avLabel[i] == 0) continue;
            int y = i / w, x = i % w;
            var px = ind[y, x];
            if (avLabel[i] == 1) // 动脉红
            {
                double nb = BaseWeight * px.Item0 + BaseWeight * ArteryRgb[2];
                double ng = BaseWeight * px.Item1 + BaseWeight * ArteryRgb[1];
                double nr = BaseWeight * px.Item2 + BaseWeight * ArteryRgb[0];
                ind[y, x] = new Vec3b((byte)nb, (byte)ng, (byte)nr);
            }
            else // 静脉绿
            {
                double nb = BaseWeight * px.Item0 + BaseWeight * VeinRgb[2];
                double ng = BaseWeight * px.Item1 + BaseWeight * VeinRgb[1];
                double nr = BaseWeight * px.Item2 + BaseWeight * VeinRgb[0];
                ind[y, x] = new Vec3b((byte)nb, (byte)ng, (byte)nr);
            }
        }
        var overlayPng = Path.Combine(outputDir, "preview_overlay_av.png");
        ImWriteUnicode(overlayPng, overlay);

        // A/V 像素计数（供下游统计）
        int nArtery = 0, nVein = 0;
        for (int i = 0; i < avLabel.Length; i++)
        {
            if (avLabel[i] == 1) nArtery++;
            else if (avLabel[i] == 2) nVein++;
        }

        return new InferenceResult
        {
            Mask = avPng,
            PreviewOrig = origPng,
            PreviewOverlay = overlayPng,
            Cdr = null,
            Task = "av",
            // 复用 Cdr 字段承载 A/V 计数（下游可按需解析），或用扩展字段
            AvArtery = nArtery,
            AvVein = nVein,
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
