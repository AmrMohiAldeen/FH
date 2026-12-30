"""Deterministic representations used by the compression experiment."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


REPRESENTATIONS = ("fp32", "int8", "int16")


@dataclass(frozen=True)
class TensorRepresentation:
    name: str
    values: np.ndarray
    scale_factor: float | None
    delta: float | None

    @property
    def bytes(self) -> bytes:
        return self.values.tobytes(order="C")


def dynamic_fixed_point(tensor, bits: int) -> TensorRepresentation:
    """Match the repository's per-tensor dynamic fixed-point quantizer."""
    if bits not in (8, 16):
        raise ValueError("Only INT8 and INT16 representations are supported")
    import torch

    source = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    max_abs = float(source.abs().max().item()) if source.numel() else 0.0
    integral_part = math.ceil(math.log2(max_abs + 1e-12))
    scale_factor = bits - 1.0 - integral_part
    delta = 2.0 ** (-scale_factor)
    lower = -(2 ** (bits - 1))
    upper = 2 ** (bits - 1) - 1
    quantized = torch.round(source / delta).clamp(lower, upper)
    dtype = np.dtype("i1") if bits == 8 else np.dtype("<i2")
    values = quantized.reshape(-1).numpy().astype(dtype, copy=False)
    return TensorRepresentation(f"int{bits}", values, scale_factor, delta)


def represent_tensor(tensor, representation: str) -> TensorRepresentation:
    representation = representation.lower()
    if representation == "fp32":
        values = tensor.detach().to(device="cpu").contiguous().float().reshape(-1).numpy().astype("<f4", copy=False)
        return TensorRepresentation("fp32", values, None, None)
    if representation == "int8":
        return dynamic_fixed_point(tensor, 8)
    if representation == "int16":
        return dynamic_fixed_point(tensor, 16)
    raise ValueError(f"Unsupported representation: {representation}")


def parse_representations(value: str) -> list[str]:
    result: list[str] = []
    for item in value.split(","):
        name = item.strip().lower()
        if name not in REPRESENTATIONS:
            raise ValueError(f"Unknown representation '{item}'. Choices: {', '.join(REPRESENTATIONS)}")
        if name not in result:
            result.append(name)
    return result

