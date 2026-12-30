import torch
import torch.nn as nn
import torch.nn.functional as F
import os

__all__ = ['ConvNeXtV2', 'convnextv2_nano']

class GRN(nn.Module):
    """ Global Response Normalization (GRN) layer from ConvNeXt V2 """
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x):
        Gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * Nx) + self.beta + x

class Block(nn.Module):
    """ ConvNeXt V2 Block """
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim) # depthwise conv
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim) # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.grn = GRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1) # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2) # (N, H, W, C) -> (N, C, H, W)

        x = input + x
        return x

class ConvNeXtV2(nn.Module):
    """ ConvNeXt V2 Architecture adapted for native 32x32 CIFAR-10 """
    def __init__(self, in_chans=3, num_classes=10, 
                 depths=[2, 2, 6, 2], dims=[40, 80, 160, 320]):
        super().__init__()

        self.downsample_layers = nn.ModuleList()
        # Stem adapted for CIFAR-10 32x32: kernel size 3, stride 1, padding 1
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=3, stride=1, padding=1),
            nn.LayerNorm(dims[0], eps=1e-6)
        )
        # Custom stem forward helper for 4D tensor
        self.stem_conv = nn.Conv2d(in_chans, dims[0], kernel_size=3, stride=1, padding=1)
        self.stem_norm = nn.LayerNorm(dims[0], eps=1e-6)
        
        self.downsample_layers.append(nn.Identity()) # Stem handled separately

        for i in range(3):
            downsample_layer = nn.Sequential(
                nn.LayerNorm(dims[i], eps=1e-6),
                nn.Conv2d(dims[i], dims[i+1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        for i in range(4):
            stage = nn.Sequential(
                *[Block(dim=dims[i]) for _ in range(depths[i])]
            )
            self.stages.append(stage)

        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.head = nn.Linear(dims[-1], num_classes)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Stem
        x = self.stem_conv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.stem_norm(x)
        x = x.permute(0, 3, 1, 2)

        # Stages & Downsampling
        for i in range(4):
            if i > 0:
                # Permute for LayerNorm in downsample layer
                x = x.permute(0, 2, 3, 1)
                x = self.downsample_layers[i][0](x)
                x = x.permute(0, 3, 1, 2)
                x = self.downsample_layers[i][1](x)
            x = self.stages[i](x)

        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = torch.flatten(x, 1)
        x = self.head(x)
        return x

def convnextv2_nano(pretrained=False, device='cpu', **kwargs):
    model = ConvNeXtV2(depths=[2, 2, 6, 2], dims=[40, 80, 160, 320], **kwargs)
    if pretrained:
        script_dir = os.path.dirname(__file__)
        ckpt_path = os.path.join(script_dir, 'state_dicts', 'convnextv2_nano.pt')
        if os.path.exists(ckpt_path):
            state_dict = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(state_dict)
    return model
