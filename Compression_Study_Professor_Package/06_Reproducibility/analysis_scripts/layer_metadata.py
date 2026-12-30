"""Normalized module metadata shared by weight and activation analysis."""

from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class LayerMetadata:
    module_name: str
    module_type: str
    layer_family: str
    kernel_size: str = ""
    groups: int | None = None
    in_channels: int | None = None
    out_channels: int | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def classify_module(module_name: str, module) -> LayerMetadata:
    import torch.nn as nn

    module_type = type(module).__name__
    family = "other"
    kernel_size = ""
    groups = in_channels = out_channels = None

    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        kernel = module.kernel_size if isinstance(module.kernel_size, tuple) else (module.kernel_size,)
        kernel_size = "x".join(str(value) for value in kernel)
        groups = int(module.groups)
        in_channels = int(module.in_channels)
        out_channels = int(module.out_channels)
        if groups == in_channels and out_channels % in_channels == 0:
            family = "depthwise_conv"
        elif all(value == 1 for value in kernel):
            family = "conv_1x1"
        elif all(value == 3 for value in kernel):
            family = "conv_3x3"
        else:
            family = "conv_other"
    elif isinstance(module, nn.Linear):
        family = "linear"
    elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm, nn.GroupNorm, nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)):
        family = "normalization"
    elif isinstance(module, (nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.PReLU, nn.ELU, nn.CELU, nn.SELU)):
        family = "activation_relu"
    elif isinstance(module, nn.GELU):
        family = "activation_gelu"
    elif isinstance(module, (nn.SiLU, nn.Hardswish)):
        family = "activation_silu"
    elif isinstance(module, (nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d, nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d, nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d, nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d, nn.AdaptiveMaxPool3d)):
        family = "pooling"
    elif isinstance(module, (nn.Embedding, nn.EmbeddingBag)):
        family = "embedding"
    elif isinstance(module, nn.MultiheadAttention) or "attention" in module_type.lower():
        family = "attention"

    return LayerMetadata(module_name, module_type, family, kernel_size, groups, in_channels, out_channels)


def should_hook_module(module) -> bool:
    """Select meaningful runtime operators while excluding containers."""
    import torch.nn as nn

    supported = (
        nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear,
        nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
        nn.LayerNorm, nn.GroupNorm, nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d,
        nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.PReLU, nn.ELU, nn.CELU, nn.SELU,
        nn.GELU, nn.SiLU, nn.Hardswish,
        nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d,
        nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d,
        nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d,
        nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d, nn.AdaptiveMaxPool3d,
        nn.Embedding, nn.EmbeddingBag, nn.MultiheadAttention,
    )
    return isinstance(module, supported) and not isinstance(module, (nn.Sequential, nn.ModuleList, nn.ModuleDict))


def weight_module_metadata(model, parameter_name: str) -> LayerMetadata:
    module_name = parameter_name.rsplit(".", 1)[0] if "." in parameter_name else ""
    modules = dict(model.named_modules())
    module = modules.get(module_name, model if module_name == "" else None)
    if module is None:
        return LayerMetadata(module_name, "Unknown", "other")
    return classify_module(module_name, module)

