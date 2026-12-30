"""Model registry and strict checkpoint loading for the CIPHER model set."""

from __future__ import annotations

import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


PACKAGE_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = PACKAGE_DIR.parent
MODEL_ROOT = WORKSPACE_ROOT / "Data Compression" / "CIPHER_models"
CHECKPOINT_ROOT = MODEL_ROOT / "checkpoint"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    constructor: str
    checkpoint: str


MODEL_SPECS = OrderedDict((spec.key, spec) for spec in (
    ModelSpec("cct", "CCT-7/3x1", "cct_7_3x1", "cct_7_3x1.pt"),
    ModelSpec("convnextv2_nano", "ConvNeXtV2 Nano", "convnextv2_nano", "convnextv2_nano.pt"),
    ModelSpec("densenet121", "DenseNet121", "densenet121", "densenet121.pt"),
    ModelSpec("googlenet", "GoogLeNet", "googlenet", "googlenet.pt"),
    ModelSpec("inception_v3", "InceptionV3", "Inception3", "inception_v3.pt"),
    ModelSpec("mobilenet_v2", "MobileNetV2", "mobilenet_v2", "mobilenet_v2.pt"),
    ModelSpec("mobilenet_v4", "MobileNetV4", "mobilenet_v4", "mobilenet_v4.pt"),
    ModelSpec("resnet18", "ResNet18", "resnet18", "resnet18.pt"),
    ModelSpec("vgg16_bn", "VGG16-BN", "vgg16_bn", "vgg16_bn.pt"),
))


def resolve_model_keys(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return list(MODEL_SPECS)
    aliases = {
        "convnext_v2": "convnextv2_nano", "convnext": "convnextv2_nano",
        "densenet": "densenet121", "inception": "inception_v3",
        "mobilenetv2": "mobilenet_v2", "mobilenetv4": "mobilenet_v4",
        "vgg16": "vgg16_bn", "vgg": "vgg16_bn",
    }
    keys: list[str] = []
    for raw in value.split(","):
        key = aliases.get(raw.strip().lower(), raw.strip().lower())
        if key not in MODEL_SPECS:
            raise ValueError(f"Unknown model '{raw}'. Choices: {', '.join(MODEL_SPECS)} or all")
        if key not in keys:
            keys.append(key)
    return keys


def load_model(key: str, device: str = "cpu"):
    """Construct a model and load its checkpoint with strict key checking."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to load the CIPHER checkpoints") from exc

    if key not in MODEL_SPECS:
        raise KeyError(key)
    spec = MODEL_SPECS[key]
    checkpoint = CHECKPOINT_ROOT / spec.checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    model_path = str(MODEL_ROOT)
    if model_path not in sys.path:
        sys.path.insert(0, model_path)
    import cifar10_models as model_module

    constructor = getattr(model_module, spec.constructor)
    model = constructor()
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(checkpoint, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Checkpoint {checkpoint} does not contain a state dictionary")
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, spec, checkpoint


def iter_weight_parameters(model) -> Iterator[tuple[str, object]]:
    """Yield every learned parameter whose final path component is 'weight'."""
    for name, parameter in model.named_parameters():
        if name.rsplit(".", 1)[-1] == "weight":
            yield name, parameter

