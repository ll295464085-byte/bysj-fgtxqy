
import torch

def calc_mean_std(feat, eps=1e-5):
    """
    计算特征图每个通道的均值和标准差。

    Args:
        feat: 输入特征 [N, C, H, W]
        eps: 防止除零的小常数

    Returns:
        feat_mean: 特征均值
        feat_std: 特征标准差
    """
    size = feat.size()

    assert len(size) == 4, "输入特征必须是四维张量"

    N, C = size[:2]

    feat_var = feat.view(N, C, -1).var(
        dim=2, unbiased=False
    ) + eps

    feat_std = feat_var.sqrt().view(N, C, 1, 1)

    feat_mean = feat.view(
        N, C, -1
    ).mean(dim=2).view(N, C, 1, 1)

    return feat_mean, feat_std

def adaptive_instance_normalization(
    content_feat,
    style_feat
):
    """
    AdaIN 自适应实例归一化。

    将风格特征的均值和标准差
    迁移到内容特征中。
    """

    assert content_feat.size()[:2] == style_feat.size()[:2], \
        "内容特征与风格特征的批次和通道数必须一致"

    size = content_feat.size()

    style_mean, style_std = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)

    normalized_feat = (
        content_feat - content_mean.expand(size)
    ) / content_std.expand(size)

    return (
        normalized_feat * style_std.expand(size)
        + style_mean.expand(size)
    )

def style_transfer(
    content_feat,
    style_feat,
    alpha=1.0
):
    """
    控制风格迁移强度。

    alpha=1.0：完全采用风格迁移结果
    alpha=0.0：保留原始内容特征
    """

    assert 0.0 <= alpha <= 1.0, \
        "alpha 必须在 0 到 1 之间"

    target_feat = adaptive_instance_normalization(
        content_feat,
        style_feat
    )

    return alpha * target_feat + (1 - alpha) * content_feat