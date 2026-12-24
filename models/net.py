
import torch.nn as nn

# =====================================
# AdaIN 图像解码器
# =====================================

decoder = nn.Sequential(
    nn.ReflectionPad2d(1),
    nn.Conv2d(512, 256, 3),
    nn.ReLU(),

    nn.Upsample(scale_factor=2, mode="nearest"),

    nn.ReflectionPad2d(1),
    nn.Conv2d(256, 256, 3),
    nn.ReLU(),

    nn.ReflectionPad2d(1),
    nn.Conv2d(256, 256, 3),
    nn.ReLU(),

    nn.ReflectionPad2d(1),
    nn.Conv2d(256, 256, 3),
    nn.ReLU(),

    nn.ReflectionPad2d(1),
    nn.Conv2d(256, 128, 3),
    nn.ReLU(),

    nn.Upsample(scale_factor=2, mode="nearest"),

    nn.ReflectionPad2d(1),
    nn.Conv2d(128, 128, 3),
    nn.ReLU(),

    nn.ReflectionPad2d(1),
    nn.Conv2d(128, 64, 3),
    nn.ReLU(),

    nn.Upsample(scale_factor=2, mode="nearest"),

    nn.ReflectionPad2d(1),
    nn.Conv2d(64, 64, 3),
    nn.ReLU(),

    nn.ReflectionPad2d(1),
    nn.Conv2d(64, 3, 3)
)

# =====================================
# VGG19 特征提取网络
# =====================================

vgg = nn.Sequential(
    nn.Conv2d(3, 3, 1),

    nn.ReflectionPad2d(1),
    nn.Conv2d(3, 64, 3),
    nn.ReLU(),

    nn.ReflectionPad2d(1),
    nn.Conv2d(64, 64, 3),
    nn.ReLU(),

    nn.MaxPool2d(2, 2, ceil_mode=True),

    nn.ReflectionPad2d(1),
    nn.Conv2d(64, 128, 3),
    nn.ReLU(),

    nn.ReflectionPad2d(1),
    nn.Conv2d(128, 128, 3),
    nn.ReLU(),

    nn.MaxPool2d(2, 2, ceil_mode=True),

    nn.ReflectionPad2d(1),
    nn.Conv2d(128, 256, 3),
    nn.ReLU(),

    nn.ReflectionPad2d(1),
    nn.Conv2d(256, 256, 3),
    nn.ReLU(),

    nn.ReflectionPad2d(1),
    nn.Conv2d(256, 256, 3),
    nn.ReLU(),

    nn.ReflectionPad2d(1),
    nn.Conv2d(256, 256, 3),
    nn.ReLU(),

    nn.MaxPool2d(2, 2, ceil_mode=True),

    nn.ReflectionPad2d(1),
    nn.Conv2d(256, 512, 3),
    nn.ReLU(),

    nn.ReflectionPad2d(1),
    nn.Conv2d(512, 512, 3),
    nn.ReLU(),

    nn.ReflectionPad2d(1),
    nn.Conv2d(512, 512, 3),
    nn.ReLU(),

    nn.ReflectionPad2d(1),
    nn.Conv2d(512, 512, 3),
    nn.ReLU(),

    nn.MaxPool2d(2, 2, ceil_mode=True),

    nn.ReflectionPad2d(1),
    nn.Conv2d(512, 512, 3),
    nn.ReLU(),

    nn.ReflectionPad2d(1),
    nn.Conv2d(512, 512, 3),
    nn.ReLU(),

    nn.ReflectionPad2d(1),
    nn.Conv2d(512, 512, 3),
    nn.ReLU(),

    nn.ReflectionPad2d(1),
    nn.Conv2d(512, 512, 3),
    nn.ReLU()
)