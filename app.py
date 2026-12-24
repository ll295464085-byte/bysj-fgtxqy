
import torch
import torch.nn as nn
import gradio as gr

from PIL import Image
from torchvision import transforms

from models.net import vgg, decoder
from models.function import adaptive_instance_normalization

# 选择 GPU 或 CPU
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = 512

# 加载模型
def load_models():

    # 创建 VGG19 编码器
    encoder = nn.Sequential(
        *list(vgg.children())[:31]
    )

    # 加载 VGG19 权重
    vgg_weights = torch.load(
        "checkpoints/vgg_normalised.pth",
        map_location="cpu",
        weights_only=True
    )

    encoder.load_state_dict(
        {
            k: v for k, v in vgg_weights.items()
            if k in encoder.state_dict()
        },
        strict=True
    )

    # 加载 Decoder 权重
    decoder_weights = torch.load(
        "checkpoints/decoder.pth",
        map_location="cpu",
        weights_only=True
    )

    decoder.load_state_dict(
        decoder_weights,
        strict=True
    )

    # 将模型放到计算设备
    encoder = encoder.to(DEVICE).eval()
    decoder_model = decoder.to(DEVICE).eval()

    # 冻结模型参数
    for p in encoder.parameters():
        p.requires_grad = False

    for p in decoder_model.parameters():
        p.requires_grad = False

    return encoder, decoder_model

# 程序启动时加载一次模型
print("正在加载 AdaIN 模型...")

encoder, decoder_model = load_models()

print("模型加载成功！")
print("计算设备:", DEVICE)

# 图片预处理
def preprocess_image(image):

    # 转换为 RGB 格式
    image = image.convert("RGB")

    # 获取图片尺寸
    width, height = image.size

    # 计算缩放比例
    scale = min(
        IMAGE_SIZE / max(width, height),
        1.0
    )

    # 调整图片尺寸
    new_width = max(
        8, round(width * scale / 8) * 8
    )

    new_height = max(
        8, round(height * scale / 8) * 8
    )

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # 转换成张量
    tensor = transforms.ToTensor()(image)

    # 增加批次维度并放入 GPU
    return tensor.unsqueeze(0).to(DEVICE)

# 张量转换为图片
def postprocess_image(tensor):

    tensor = tensor.detach().cpu().clamp(0, 1)

    return transforms.ToPILImage()(
        tensor.squeeze(0)
    )

# 风格迁移核心函数
def transfer_style(content_image, style_image, alpha):

    # 检查是否上传图片
    if content_image is None or style_image is None:
        raise gr.Error("请先上传两张图片！")

    # 预处理图片
    content = preprocess_image(content_image)
    style = preprocess_image(style_image)

    # 开始模型推理
    with torch.inference_mode():

        # 提取内容特征
        content_feat = encoder(content)

        # 提取风格特征
        style_feat = encoder(style)

        # AdaIN 特征融合
        target_feat = adaptive_instance_normalization(
            content_feat,
            style_feat
        )

        # 调节风格强度
        target_feat = (
            alpha * target_feat
            + (1 - alpha) * content_feat
        )

        # Decoder 生成图片
        output = decoder_model(target_feat)

    # 转换为图片
    result = postprocess_image(output)

    return result

# 创建网页界面
with gr.Blocks(title="AdaIN 图像风格迁移系统") as demo:

    gr.Markdown(
        """
        # 🎨 AdaIN 图像风格迁移系统

        上传内容图片和艺术风格图片，
        AI 将自动生成新的艺术风格图像。
        """
    )

    with gr.Row():

        content_input = gr.Image(
            type="pil",
            label="上传内容图片"
        )

        style_input = gr.Image(
            type="pil",
            label="上传风格图片"
        )

    alpha_input = gr.Slider(
        minimum=0,
        maximum=1,
        value=0.8,
        step=0.05,
        label="风格迁移强度"
    )

    generate_button = gr.Button(
        "开始生成",
        variant="primary"
    )

    output_image = gr.Image(
        type="pil",
        label="风格迁移生成结果"
    )

    generate_button.click(
        fn=transfer_style,
        inputs=[
            content_input,
            style_input,
            alpha_input
        ],
        outputs=output_image
    )

# 启动网站
if __name__ == "__main__":

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860
    )