using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using MyApp.Models;
using OpenCvSharp;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace MyApp.Services;

// 血管量化（基于已就绪的 av.onnx）。
// 零 Python、零 torch、零子进程，在 WPF 进程内直接跑，与 OnnxAVSegService 同架构。
//
// 模型：RRWNet (j-morano/rrwnet)，RITE 权重导出为 av.onnx。
//   av.onnx 输出 3 通道 sigmoid：通道顺序 = [artery, vein, blood_vessel]。
//   血管 = blood_vessel>0.5；A/V 分类 = 血管区内对 (artery,vein) argmax。
//
// ⚠️ 关于 vessel.onnx：本项目早期导出的 vessel.onnx 在 RITE 数据集上几乎失效
//   （infer.py 官方预处理 + 通道1 仅检出 ~104 像素血管），故血管量化统一
//   使用 av.onnx 的 blood_vessel 通道作为血管掩膜（已肉眼 + IoU 验证可靠）。
//
// 计算指标：
//   1. 血管/动脉/静脉 密度
//   2. AVR 动静脉比 = median(动脉口径) / median(静脉口径)，口径用距离变换，
//      聚焦最粗 10% 血管（避免细末梢口径退化到 2px 导致 AVR=1）
//   3. 弯曲度 Tortuosity = 骨架长度 / 端点直线距离（各血管段均值）
//   4. 分形维数 Fractal Dimension = box-counting
//   5. 分支数 Branches = 骨架分叉点（8 邻域 >=3）个数
//
// 约定：把 av.onnx 放到 python/weights/av.onnx 即自动启用（IsAvailable）。
public class OnnxVesselQuantService
{
    private readonly string _modelPath;
    private InferenceSession? _session;
    private string? _inputName;

    private static readonly string[] ImageExts =
        [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".ppm"];

    private const double BaseWeight = 0.5;
    private static readonly double[] ArteryRgb = [220, 40, 40];
    private static readonly double[] VeinRgb = [40, 200, 80];
    private const int Div = 32;

    public bool IsAvailable => File.Exists(_modelPath);

    public OnnxVesselQuantService(string modelPath)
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

                using var enhanced = Enhance(work, out int h, out int w);
                PadTo32(enhanced, out var tensor, out int padTop, out int padLeft,
                        out int Hp, out int Wp);

                onProgress(new InferenceProgress
                {
                    Stage = "inference",
                    Progress = 0.6,
                    Message = "ONNX 推理（血管 / 动脉 / 静脉）..."
                });

                var prob = Infer(tensor, Hp, Wp, padTop, padLeft, H0, W0);

                onProgress(new InferenceProgress
                {
                    Stage = "saving",
                    Progress = 0.85,
                    Message = "计算血管量化指标并保存..."
                });

                last = QuantifyAndSave(work, prob, H0, W0, subDir);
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

    // ---- 预处理：maskless 高通增强（与 OnnxAVSegService 完全一致）----
    private static Mat Enhance(Mat srcBgr, out int h, out int w)
    {
        h = srcBgr.Rows;
        w = srcBgr.Cols;
        using var rgb = new Mat();
        Cv2.CvtColor(srcBgr, rgb, ColorConversionCodes.BGR2RGB);
        var fmat = new Mat();
        rgb.ConvertTo(fmat, MatType.CV_32FC3, 1.0 / 255.0);

        double sigma = 10.0 * (h / 565.0);
        if (sigma < 1.0) sigma = 1.0;
        using var blur = new Mat();
        Cv2.GaussianBlur(fmat, blur, new OpenCvSharp.Size(0, 0), sigma, sigma);
        using var high = new Mat();
        Cv2.Subtract(fmat, blur, high);

        using var highFlat = high.Reshape(1); // 3ch -> 1ch for GetArray<float>
        highFlat.GetArray<float>(out float[] ha);
        int n3 = ha.Length;
        double mean = 0;
        for (int i = 0; i < n3; i++) mean += ha[i];
        mean /= n3;
        double var = 0;
        for (int i = 0; i < n3; i++) { double d = ha[i] - mean; var += d * d; }
        double std = Math.Sqrt(var / n3) + 1e-6;
        for (int i = 0; i < n3; i++) ha[i] = (float)((ha[i] - mean) / std);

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

        return Mat.FromPixelData(h, w, MatType.CV_32FC3, ha);
    }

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
        paddedFlat.GetArray<float>(out float[] data);

        int n = Hp * Wp;
        var nchw = new float[3 * n];
        for (int y = 0; y < Hp; y++)
        {
            int rowBase = y * Wp;
            for (int x = 0; x < Wp; x++)
            {
                int i = (rowBase + x) * 3;
                int j = rowBase + x;
                nchw[j] = data[i];
                nchw[n + j] = data[i + 1];
                nchw[2 * n + j] = data[i + 2];
            }
        }
        tensor = new DenseTensor<float>(nchw, [1, 3, Hp, Wp]);
    }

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
        var prob = new float[H0 * W0 * 3];
        for (int y = 0; y < H0; y++)
        {
            int sy = y + padTop;
            for (int x = 0; x < W0; x++)
            {
                int sx = x + padLeft;
                int srcBase = sy * Wp + sx;
                int dstBase = (y * W0 + x) * 3;
                prob[dstBase] = outArr[srcBase];
                prob[dstBase + 1] = outArr[n + srcBase];
                prob[dstBase + 2] = outArr[2 * n + srcBase];
            }
        }
        return prob;
    }

    // ---- 量化 + 输出 ----
    private InferenceResult QuantifyAndSave(Mat srcBgr, float[] prob, int H0, int W0, string outputDir)
    {
        Directory.CreateDirectory(outputDir);
        int n = H0 * W0;

        var vesselBin = new byte[n];
        var arteryBin = new byte[n];
        var veinBin = new byte[n];
        var avRgb = new byte[n * 3];
        int nVessel = 0, nArtery = 0, nVein = 0;

        for (int i = 0; i < n; i++)
        {
            float a = prob[i * 3];
            float v = prob[i * 3 + 1];
            float bv = prob[i * 3 + 2];
            if (bv <= 0.5f) continue;
            nVessel++;
            vesselBin[i] = 255;
            if (a >= v)
            {
                nArtery++;
                arteryBin[i] = 255;
                avRgb[i * 3] = 255; // 红=动脉
            }
            else
            {
                nVein++;
                veinBin[i] = 255;
                avRgb[i * 3 + 1] = 255; // 绿=静脉
            }
        }

        double density = 100.0 * nVessel / n;
        double arteryDensity = 100.0 * nArtery / n;
        double veinDensity = 100.0 * nVein / n;

        // ---- AVR：DistanceTransform + 粗血管聚焦 ----
        using var vessel8u = Mat.FromPixelData(H0, W0, MatType.CV_8UC1, vesselBin);
        using var distMat = new Mat();
        Cv2.DistanceTransform(vessel8u, distMat, DistanceTypes.L2, DistanceTransformMasks.Mask5);
        distMat.GetArray(out float[] dist);

        var dvals = new List<float>();
        for (int i = 0; i < n; i++) if (vesselBin[i] > 0) dvals.Add(dist[i]);
        dvals.Sort();
        float p90 = dvals.Count > 0 ? dvals[(int)(0.9 * (dvals.Count - 1))] : 0f;

        var arteryD = new List<float>();
        var veinD = new List<float>();
        for (int i = 0; i < n; i++)
        {
            if (vesselBin[i] == 0) continue;
            if (p90 > 0 && dist[i] < p90) continue; // 仅取最粗 10% 血管
            if (arteryBin[i] > 0) arteryD.Add(2 * dist[i]);
            else if (veinBin[i] > 0) veinD.Add(2 * dist[i]);
        }
        arteryD.Sort();
        veinD.Sort();
        double arteryCal = arteryD.Count > 0 ? Median(arteryD) : 0;
        double veinCal = veinD.Count > 0 ? Median(veinD) : 0;
        double avrMedian = (arteryD.Count > 0 && veinD.Count > 0 && Median(veinD) > 0)
            ? Median(arteryD) / Median(veinD) : 0;
        double avrMean = (arteryD.Count > 0 && veinD.Count > 0 && Mean(veinD) > 0)
            ? Mean(arteryD) / Mean(veinD) : 0;

        // ---- 骨架（Zhang-Suen 细化）用于弯曲度 / 分支数 ----
        byte[] skelBytes = ZhangThinning(vesselBin, H0, W0);

        int[] nbr = new int[n];
        for (int y = 0; y < H0; y++)
        {
            for (int x = 0; x < W0; x++)
            {
                int idx = y * W0 + x;
                if (skelBytes[idx] == 0) continue;
                int c = 0;
                for (int dy = -1; dy <= 1; dy++)
                {
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        if (dy == 0 && dx == 0) continue;
                        int ny = y + dy, nx = x + dx;
                        if (ny < 0 || nx < 0 || ny >= H0 || nx >= W0) continue;
                        if (skelBytes[ny * W0 + nx] > 0) c++;
                    }
                }
                nbr[idx] = c;
            }
        }

        int branchPoints = 0;
        for (int i = 0; i < n; i++)
            if (skelBytes[i] > 0 && nbr[i] >= 3) branchPoints++;

        // ---- 连通分量（8 连接）求弯曲度 ----
        using var skelMat = Mat.FromPixelData(H0, W0, MatType.CV_8UC1, skelBytes);
        using var labels = new Mat();
        Cv2.ConnectedComponents(skelMat, labels, PixelConnectivity.Connectivity8, MatType.CV_32SC1);
        labels.GetArray(out int[] lab);

        var comps = new Dictionary<int, List<int>>();
        for (int i = 0; i < n; i++)
        {
            if (skelBytes[i] == 0) continue;
            int id = lab[i];
            if (!comps.ContainsKey(id)) comps[id] = new List<int>();
            comps[id].Add(i);
        }

        double tortSum = 0;
        int tortCount = 0;
        foreach (var kv in comps)
        {
            var pts = kv.Value;
            if (pts.Count < 5) continue;
            var ends = new List<int>();
            foreach (var p in pts) if (nbr[p] == 1) ends.Add(p);
            if (ends.Count < 2) continue;
            int p0 = ends[0], p1 = ends[ends.Count - 1];
            int y0 = p0 / W0, x0 = p0 % W0, y1 = p1 / W0, x1 = p1 % W0;
            double D = Math.Sqrt((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0));
            if (D > 0)
            {
                tortSum += (double)pts.Count / D;
                tortCount++;
            }
        }
        double tortuosity = tortCount > 0 ? tortSum / tortCount : 0;

        // ---- 分形维数（box-counting）----
        double fd = FractalDimension(vesselBin, H0, W0);

        // ---- 输出图像 ----
        using var avMat = Mat.FromPixelData(H0, W0, MatType.CV_8UC3, avRgb);
        var avPng = Path.Combine(outputDir, "mask_av.png");
        ImWriteUnicode(avPng, avMat);

        using var vesselMat = Mat.FromPixelData(H0, W0, MatType.CV_8UC1, vesselBin);
        var vesselPng = Path.Combine(outputDir, "mask_vessel.png");
        ImWriteUnicode(vesselPng, vesselMat);

        var origPng = Path.Combine(outputDir, "preview_orig.png");
        ImWriteUnicode(origPng, srcBgr);

        using var overlay = srcBgr.Clone();
        var oind = overlay.GetGenericIndexer<Vec3b>();
        for (int i = 0; i < n; i++)
        {
            if (vesselBin[i] == 0) continue;
            int y = i / W0, x = i % W0;
            var px = oind[y, x];
            if (arteryBin[i] > 0)
            {
                double nb = BaseWeight * px.Item0 + BaseWeight * ArteryRgb[2];
                double ng = BaseWeight * px.Item1 + BaseWeight * ArteryRgb[1];
                double nr = BaseWeight * px.Item2 + BaseWeight * ArteryRgb[0];
                oind[y, x] = new Vec3b((byte)nb, (byte)ng, (byte)nr);
            }
            else
            {
                double nb = BaseWeight * px.Item0 + BaseWeight * VeinRgb[2];
                double ng = BaseWeight * px.Item1 + BaseWeight * VeinRgb[1];
                double nr = BaseWeight * px.Item2 + BaseWeight * VeinRgb[0];
                oind[y, x] = new Vec3b((byte)nb, (byte)ng, (byte)nr);
            }
        }
        var overlayPng = Path.Combine(outputDir, "preview_overlay_av.png");
        ImWriteUnicode(overlayPng, overlay);

        using var skelImg = srcBgr.Clone();
        var sind = skelImg.GetGenericIndexer<Vec3b>();
        for (int i = 0; i < n; i++)
        {
            if (skelBytes[i] == 0) continue;
            int y = i / W0, x = i % W0;
            if (nbr[i] >= 3)
                Cv2.Circle(skelImg, new OpenCvSharp.Point(x, y), 4, new Scalar(0, 220, 220), -1);
            else
                sind[y, x] = new Vec3b(240, 220, 60);
        }
        var skelPng = Path.Combine(outputDir, "preview_skeleton.png");
        ImWriteUnicode(skelPng, skelImg);

        // ---- metrics.json ----
        var metrics = new Dictionary<string, object>
        {
            ["image"] = "",
            ["size"] = new[] { H0, W0 },
            ["vessel_pixels"] = nVessel,
            ["artery_pixels"] = nArtery,
            ["vein_pixels"] = nVein,
            ["vessel_density_pct"] = Math.Round(density, 3),
            ["artery_density_pct"] = Math.Round(arteryDensity, 3),
            ["vein_density_pct"] = Math.Round(veinDensity, 3),
            ["avr_median"] = Math.Round(avrMedian, 4),
            ["avr_mean"] = Math.Round(avrMean, 4),
            ["artery_caliber_px"] = Math.Round(arteryCal, 3),
            ["vein_caliber_px"] = Math.Round(veinCal, 3),
            ["tortuosity"] = Math.Round(tortuosity, 4),
            ["vessel_segments"] = tortCount,
            ["fractal_dimension"] = Math.Round(fd, 4),
            ["branch_points"] = branchPoints,
        };
        File.WriteAllText(Path.Combine(outputDir, "metrics.json"),
            JsonSerializer.Serialize(metrics, new JsonSerializerOptions { WriteIndented = true }));

        return new InferenceResult
        {
            Mask = avPng,
            PreviewOrig = origPng,
            PreviewOverlay = overlayPng,
            Cdr = null,
            Task = "quant",
            AvArtery = nArtery,
            AvVein = nVein,
            VesselDensity = density,
            ArteryDensity = arteryDensity,
            VeinDensity = veinDensity,
            Avr = avrMedian,
            AvrMean = avrMean,
            ArteryCaliber = arteryCal,
            VeinCaliber = veinCal,
            Tortuosity = tortuosity,
            VesselSegments = tortCount,
            FractalDimension = fd,
            BranchPoints = branchPoints,
        };
    }

    private static double Median(List<float> sorted)
    {
        if (sorted.Count == 0) return 0;
        int m = sorted.Count / 2;
        return sorted.Count % 2 == 1 ? sorted[m] : (sorted[m - 1] + sorted[m]) / 2.0;
    }

    private static double Mean(List<float> xs)
    {
        if (xs.Count == 0) return 0;
        double s = 0;
        foreach (var x in xs) s += x;
        return s / xs.Count;
    }

    private static double FractalDimension(byte[] bin, int H0, int W0)
    {
        var sizes = new List<int>();
        for (int s = 2; s <= Math.Min(H0, W0) / 2; s *= 2) sizes.Add(s);
        if (sizes.Count < 2) return 0;

        var xs = new List<double>();
        var ys = new List<double>();
        foreach (int s in sizes)
        {
            int by = (H0 + s - 1) / s, bx = (W0 + s - 1) / s;
            var occ = new bool[by, bx];
            for (int y = 0; y < H0; y++)
                for (int x = 0; x < W0; x++)
                    if (bin[y * W0 + x] > 0) occ[y / s, x / s] = true;
            int cnt = 0;
            foreach (var o in occ) if (o) cnt++;
            if (cnt == 0) continue;
            xs.Add(Math.Log(1.0 / s));
            ys.Add(Math.Log(cnt));
        }
        if (xs.Count < 2) return 0;

        int N = xs.Count;
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (int i = 0; i < N; i++)
        {
            sx += xs[i]; sy += ys[i]; sxx += xs[i] * xs[i]; sxy += xs[i] * ys[i];
        }
        double denom = N * sxx - sx * sx;
        return Math.Abs(denom) < 1e-9 ? 0 : (N * sxy - sx * sy) / denom;
    }

    // ---- Zhang-Suen 二值图像细化（OpenCvSharp 无 Cv2.Thinning）----
    private static byte[] ZhangThinning(byte[] bin, int H0, int W0)
    {
        int n = H0 * W0;
        var src = new byte[n];
        for (int i = 0; i < n; i++) src[i] = bin[i] > 0 ? (byte)255 : (byte)0;

        bool changed;
        do
        {
            changed = false;
            var toRemove = new List<int>();

            // 子迭代 1
            for (int y = 1; y < H0 - 1; y++)
            {
                for (int x = 1; x < W0 - 1; x++)
                {
                    int idx = y * W0 + x;
                    if (src[idx] == 0) continue;
                    var (a, b) = ZhangNeighbors(src, x, y, W0);
                    if (b is >= 2 and <= 6 && a == 1)
                    {
                        int p2 = src[(y - 1) * W0 + x] == 0 ? 0 : 1;
                        int p4 = src[y * W0 + (x + 1)] == 0 ? 0 : 1;
                        int p6 = src[(y + 1) * W0 + x] == 0 ? 0 : 1;
                        if (p2 * p4 * p6 == 0)
                        {
                            int p8 = src[y * W0 + (x - 1)] == 0 ? 0 : 1;
                            if (p4 * p6 * p8 == 0)
                                toRemove.Add(idx);
                        }
                    }
                }
            }
            if (toRemove.Count > 0) changed = true;
            foreach (var idx in toRemove) src[idx] = 0;

            // 子迭代 2
            toRemove.Clear();
            for (int y = 1; y < H0 - 1; y++)
            {
                for (int x = 1; x < W0 - 1; x++)
                {
                    int idx = y * W0 + x;
                    if (src[idx] == 0) continue;
                    var (a, b) = ZhangNeighbors(src, x, y, W0);
                    if (b is >= 2 and <= 6 && a == 1)
                    {
                        int p2 = src[(y - 1) * W0 + x] == 0 ? 0 : 1;
                        int p4 = src[y * W0 + (x + 1)] == 0 ? 0 : 1;
                        int p8 = src[y * W0 + (x - 1)] == 0 ? 0 : 1;
                        if (p2 * p4 * p8 == 0)
                        {
                            int p6 = src[(y + 1) * W0 + x] == 0 ? 0 : 1;
                            if (p2 * p6 * p8 == 0)
                                toRemove.Add(idx);
                        }
                    }
                }
            }
            if (toRemove.Count > 0) changed = true;
            foreach (var idx in toRemove) src[idx] = 0;
        } while (changed);

        return src;
    }

    private static (int A, int B) ZhangNeighbors(byte[] src, int x, int y, int W0)
    {
        // P2..P9 按顺时针顺序：P2=上, P3=右上, P4=右, P5=右下, P6=下, P7=左下, P8=左, P9=左上
        int[] p = new int[8];
        p[0] = src[(y - 1) * W0 + x] == 0 ? 0 : 1;
        p[1] = src[(y - 1) * W0 + (x + 1)] == 0 ? 0 : 1;
        p[2] = src[y * W0 + (x + 1)] == 0 ? 0 : 1;
        p[3] = src[(y + 1) * W0 + (x + 1)] == 0 ? 0 : 1;
        p[4] = src[(y + 1) * W0 + x] == 0 ? 0 : 1;
        p[5] = src[(y + 1) * W0 + (x - 1)] == 0 ? 0 : 1;
        p[6] = src[y * W0 + (x - 1)] == 0 ? 0 : 1;
        p[7] = src[(y - 1) * W0 + (x - 1)] == 0 ? 0 : 1;

        int a = 0;
        for (int i = 0; i < 8; i++)
            if (p[i] == 0 && p[(i + 1) % 8] == 1) a++;

        int b = 0;
        for (int i = 0; i < 8; i++) b += p[i];
        return (a, b);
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
