# AdaIN 图像风格迁移系统

本科毕业论文项目：基于深度学习的风格迁移图像生成算法。

本仓库收录原始的 VGG19 + 单尺度 AdaIN 推理基线及 Gradio 网页。多尺度融合、注意力增强等为后续研究方向，尚未在这份代码中实现。

## 目录

- `app.py`：Gradio 网页入口
- `main.py`：命令行单图风格迁移
- `models/net.py`：VGG19 编码器与解码器
- `models/function.py`：AdaIN 通道统计对齐
- `checkpoints/`：预训练权重（请从已有本地项目复制）

## 本地运行（Windows）

进入仓库根目录，用 Python 3.12 建立虚拟环境（如果已有可用环境可跳过），安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

将原项目中的两个预训练权重放到以下位置（权重未随本次提交上传）：

```text
checkpoints/vgg_normalised.pth
checkpoints/decoder.pth
```

运行网页：

```powershell
.\.venv\Scripts\python.exe app.py
```

浏览器打开 http://127.0.0.1:7860 。上传内容图及参考风格图，调整风格迁移强度后生成。

命令行模式需准备 `data/content/content.jpg` 和 `data/style/style.jpg`：

```powershell
.\.venv\Scripts\python.exe main.py
```

程序保存结果到 `outputs/result.jpg`。默认 ALPHA=0.8，最大预处理边长 512 像素，自动选择可用的 CUDA 或 CPU。依赖版本为当前代码所需包名，原始本地精确版本未提供；请按设备选择兼容的 PyTorch 和 torchvision 版本。

## 研究进度

已具备单尺度 AdaIN 基线与网页推理代码；后续拟开展多尺度融合、注意力模块设计及质量与效率对照实验。

本次整理保留原始代码，未上传 Python 缓存、浏览器未完成下载文件及大型预训练权重。

## 现有示例结果

| 内容图 | 参考风格图 | 前期生成结果 |
| --- | --- | --- |
| ![内容图](data/content/content.jpg) | ![风格图](data/style/style.jpg) | ![生成图](outputs/result.jpg) |

示例图片来自原始项目压缩包。单个样例用于定性展示，不能据此推断准确率或推理速度。
