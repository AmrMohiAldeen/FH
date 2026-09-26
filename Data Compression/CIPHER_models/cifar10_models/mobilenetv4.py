import torch
import torch.nn as nn
import torch.nn.functional as F
import os

__all__ = ['MobileNetV4', 'mobilenet_v4']

class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True)
        )

class UniversalInvertedBottleneck(nn.Module):
    """ Universal Inverted Bottleneck (UIB) Block from MobileNetV4 """
    def __init__(self, in_channels, out_channels, expand_ratio=2.0, stride=1, use_start_dw=False, use_middle_dw=True):
        super().__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels
        hidden_dim = int(in_channels * expand_ratio)

        layers = []
        # Optional Start Depthwise
        if use_start_dw:
            layers.append(ConvBNReLU(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels))

        # Expansion Pointwise
        layers.append(nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False))
        layers.append(nn.BatchNorm2d(hidden_dim))
        layers.append(nn.ReLU6(inplace=True))

        # Optional Middle Depthwise
        if use_middle_dw:
            dw_stride = stride if not use_start_dw else 1
            layers.append(ConvBNReLU(hidden_dim, hidden_dim, kernel_size=3, stride=dw_stride, padding=1, groups=hidden_dim))

        # Projection Pointwise
        layers.append(nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.block(x)
        else:
            return self.block(x)

class MobileNetV4(nn.Module):
    """ MobileNetV4 Architecture adapted for native 32x32 CIFAR-10 """
    def __init__(self, num_classes=10):
        super().__init__()
        # Stem: Conv2d 3 -> 32, stride 1 (native 32x32)
        self.stem = ConvBNReLU(3, 32, kernel_size=3, stride=1, padding=1)

        # UIB Stages
        self.stage1 = nn.Sequential(
            UniversalInvertedBottleneck(32, 48, expand_ratio=2.0, stride=1),
            UniversalInvertedBottleneck(48, 48, expand_ratio=2.0, stride=1)
        )
        self.stage2 = nn.Sequential(
            UniversalInvertedBottleneck(48, 80, expand_ratio=3.0, stride=2), # 32x32 -> 16x16
            UniversalInvertedBottleneck(80, 80, expand_ratio=2.0, stride=1)
        )
        self.stage3 = nn.Sequential(
            UniversalInvertedBottleneck(80, 160, expand_ratio=3.0, stride=2), # 16x16 -> 8x8
            UniversalInvertedBottleneck(160, 160, expand_ratio=2.0, stride=1)
        )

        self.conv_head = ConvBNReLU(160, 320, kernel_size=1, stride=1, padding=0)
        self.classifier = nn.Linear(320, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.conv_head(x)
        x = F.adaptive_avg_pool2d(x, (1, 1)).view(x.size(0), -1)
        out = self.classifier(x)
        return out

def mobilenet_v4(pretrained=False, device='cpu', **kwargs):
    model = MobileNetV4(**kwargs)
    if pretrained:
        script_dir = os.path.dirname(__file__)
        ckpt_path = os.path.join(script_dir, 'state_dicts', 'mobilenet_v4.pt')
        if os.path.exists(ckpt_path):
            state_dict = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(state_dict)
    return model
