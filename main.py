
import os
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from models.net import vgg, decoder
from models.function import adaptive_instance_normalization


# ==============================
# 1. 基础配置
# ==============================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CONTENT_PATH = "data/content/content.jpg"
STYLE_PATH = "data/style/style.jpg"

OUTPUT_PATH = "outputs/result.jpg"

ALPHA = 0.8
IMAGE_SIZE = 512


# ==============================
# 2. 图片预处理
# ==============================

def load_image(path):

    image = Image.open(path).convert("RGB")

    width, height = image.size

    scale = min(IMAGE_SIZE / max(width, height), 1.0)

    new_width = max(8, round(width * scale / 8) * 8)
    new_height = max(8, round(height * scale / 8) * 8)

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    transform = transforms.ToTensor()

    image = transform(image).unsqueeze(0)

    return image.to(DEVICE)


# ==============================
# 3. 图片保存
# ==============================

def save_image(tensor, path):

    tensor = tensor.detach().cpu().clamp(0, 1)

    image = transforms.ToPILImage()(tensor.squeeze(0))

    image.save(path, quality=95)

    print("图片保存成功:", path)


# ==============================
# 4. 加载预训练模型
# ==============================

def load_models():

    encoder = nn.Sequential(
        *list(vgg.children())[:31]
    )

    encoder.load_state_dict(
        {
            k: v for k, v in
            torch.load(
                "checkpoints/vgg_normalised.pth",
                map_location="cpu",
                weights_only=True
            ).items()
            if k in encoder.state_dict()
        },
        strict=True
    )

    decoder.load_state_dict(
        torch.load(
            "checkpoints/decoder.pth",
            map_location="cpu",
            weights_only=True
        ),
        strict=True
    )

    encoder = encoder.to(DEVICE).eval()
    decoder_model = decoder.to(DEVICE).eval()

    for parameter in encoder.parameters():
        parameter.requires_grad = False

    for parameter in decoder_model.parameters():
        parameter.requires_grad = False

    return encoder, decoder_model


# ==============================
# 5. AdaIN 风格迁移
# ==============================

def run_style_transfer():

    print("=" * 45)
    print("AdaIN 图像风格迁移系统")
    print("=" * 45)

    print("当前计算设备:", DEVICE)

    if DEVICE.type == "cuda":
        print("显卡型号:", torch.cuda.get_device_name(0))

    print("\n正在加载预训练模型...")

    encoder, decoder_model = load_models()

    print("模型加载成功！")

    print("\n正在读取内容图片...")
    content = load_image(CONTENT_PATH)

    print("正在读取风格图片...")
    style = load_image(STYLE_PATH)

    print("内容图片尺寸:", content.shape)
    print("风格图片尺寸:", style.shape)

    print("\n正在提取图像特征...")

    with torch.inference_mode():

        content_feat = encoder(content)
        style_feat = encoder(style)

        print("特征提取成功！")

        print("正在执行 AdaIN 特征融合...")

        target_feat = adaptive_instance_normalization(
            content_feat,
            style_feat
        )

        target_feat = (
            ALPHA * target_feat
            + (1 - ALPHA) * content_feat
        )

        print("正在生成风格迁移图片...")

        output = decoder_model(target_feat)

    os.makedirs("outputs", exist_ok=True)

    save_image(output, OUTPUT_PATH)

    print("\n" + "=" * 45)
    print("风格迁移任务完成！")
    print("结果位置:", OUTPUT_PATH)
    print("=" * 45)


# ==============================
# 6. 程序入口
# ==============================

if __name__ == "__main__":

    try:
        run_style_transfer()

    except Exception as error:

        print("\n程序运行失败：")
        print(type(error).__name__, error)

        raise
