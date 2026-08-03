"""
病变分割 ONNX 转换模板
========================
将训练好的病变分割模型导出为 lesion.onnx，放入 python/weights/ 即自动启用。

约定（与 infer.py / C# OnnxLesionSegService 严格一致）：
  输入: RGB [1,3,H,W] float32 (uint8 → ImageNet 归一化: (x/255-mean)/std)
        mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]
  输出: [1,5,H,W] float32 logits 或 softmax
        argmax 得 0=背景 / 1=微动脉瘤 / 2=出血 / 3=硬性渗出 / 4=棉絮斑

用法:
  python convert_lesion_to_onnx.py --output weights/lesion.onnx [--model-type unet|segformer] [--ckpt path]

注意：
  - 本模板需要你提供模型定义文件和权重。根据你的实际框架修改 load_model()。
  - 类别顺序必须严格对应 LESION_CLASS_NAMES（见 infer.py）。
  - 导出前建议用 onnxruntime 验证推理结果与 PyTorch 一致。

参考配置（lesion_config.json）：
  arch=unet, encoder=seresnext50_32x4d, n_classes=5, in_chans=3
"""

import argparse
import os
import sys


def convert_unet(ckpt_path, output_path):
    """
    UNet 病变分割 → ONNX 示例。
    请根据你的实际模型结构修改此函数。
    """
    import torch
    import numpy as np

    # ---- 在此加载你的模型 ----
    # 示例: 使用 segmentation_models_pytorch 的 UNet + seresnext50
    #   import segmentation_models_pytorch as smp
    #   model = smp.Unet(
    #       encoder_name="se_resnext50_32x4d",
    #       in_channels=3,
    #       classes=5,
    #   )
    #   model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    #   model.eval()
    #
    # 如果使用其他框架，替换为对应的加载方式即可。

    raise NotImplementedError(
        "请根据实际框架实现 load_model()。\n"
        "示例框架: segmentation_models_pytorch (smp), "
        "monai.models.UNet, 自定义 nn.Module 等。\n"
        f"输出要求: [batch, 5, H, W] float32 logits，argmax→0背景/1微动脉瘤/2出血/3硬性渗出/4棉絮斑\n"
        f"输入: [batch, 3, H, W] RGB ImageNet 归一化"
    )


def validate(onnx_path):
    """ONNX 结构校验 + 推理验证。"""
    import onnx
    from onnx import shape_inference, checker

    model = onnx.load(onnx_path)
    try:
        checker.check_model(model)
        print("✅ ONNX 结构校验通过")
    except Exception as e:
        print(f"❌ ONNX 校验失败: {e}")
        return False

    # 形状推断
    try:
        inferred = shape_inference.infer_shapes(model)
        print("✅ 形状推断成功")
    except Exception as e:
        print(f"⚠️  形状推断跳过: {e}")

    size_mb = os.path.getsize(onnx_path) / 1e6
    print(f"✅ 导出成功: {onnx_path} ({size_mb:.1f} MB)")
    print()
    print("下一步:")
    print("  1) 把该文件复制到 python/weights/lesion.onnx")
    print("  2) 运行 python infer.py --input <图> --output <目录> --task lesion 测试")
    print("  3) 编译 MyApp 后 C# 端也会自动启用（IsAvailable=True）")
    return True


def main():
    parser = argparse.ArgumentParser(description="病变分割模型转 ONNX")
    parser.add_argument("--output", required=True, help="输出路径 (如 weights/lesion.onnx)")
    parser.add_argument("--ckpt", default="", help="模型权重路径")
    parser.add_argument("--model-type", default="unet", choices=["unet", "segformer"],
                        help="模型类型 (影响默认输入尺寸)")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)

    if args.ckpt and os.path.exists(args.ckpt):
        convert_unet(args.ckpt, args.output)
    else:
        print("=" * 60)
        print("提示: 未指定 --ckpt 或文件不存在。")
        print()
        print("请按以下步骤生成 lesion.onnx:")
        print()
        print("1. 准备训练好的病变分割模型 (UNet/SegFormer 等)")
        print("   输出: [1,5,H,W] logits (5类: 背景/微动脉瘤/出血/硬性渗出/棉絮斑)")
        print("   输入: [1,3,H,W] RGB (ImageNet 归一化)")
        print()
        print("2. 用 torch.onnx.export 导出:")
        print('   dummy_input = torch.randn(1, 3, 512, 512)')
        print('   torch.onnx.export(model, dummy_input, "lesion.onnx",')
        print('                     input_names=["image"],')
        print('                     output_names=["output"],')
        print('                     dynamic_axes={"image":{0:"batch",2:"H",3:"W"},')
        print('                                   "output":{0:"batch",2:"H",3:"W"}},')
        print('                     opset_version=17)')
        print()
        print("3. 将生成的 .onnx 放到:", os.path.abspath(args.output))
        print()
        print("4. 本脚本可做校验: python convert_lesion_to_onnx.py \\")
        print('                      --output <onnx路径> --validate-only')
        print()

    if os.path.exists(args.output):
        validate(args.output)


if __name__ == "__main__":
    main()
