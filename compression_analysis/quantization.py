"""Deterministic representations used by the compression experiment."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


REPRESENTATIONS = ("fp32", "int32", "int16", "int8")


@dataclass(frozen=True)
class TensorRepresentation:
    name: str
    values: np.ndarray
    scale_factor: float | None
    delta: float | None
    zero_point: int | None = None
    policy: str = "identity"
    rounding: str | None = None
    clamp_min: int | None = None
    clamp_max: int | None = None

    @property
    def bytes(self) -> bytes:
        return self.values.tobytes(order="C")


def fixed_point_parameters(max_abs: float, bits: int) -> tuple[float, float]:
    if bits not in (8, 16, 32):
        raise ValueError("Only INT8, INT16, and INT32 representations are supported")
    if not math.isfinite(max_abs) or max_abs < 0:
        raise ValueError(f"invalid calibration max_abs: {max_abs}")
    scale_factor = bits - 1.0 - math.ceil(math.log2(max_abs + 1e-12))
    return scale_factor, 2.0 ** (-scale_factor)


def dynamic_fixed_point(tensor, bits: int, *, calibration_max_abs: float | None = None) -> TensorRepresentation:
    """Match the repository's per-tensor dynamic fixed-point quantizer."""
    if bits not in (8, 16, 32):
        raise ValueError("Only INT8, INT16, and INT32 representations are supported")
    import torch

    # Float64 arithmetic is required for the asymmetric signed INT32 endpoints:
    # float32 cannot distinguish 2**31-1 from 2**31 before the integer cast.
    source = tensor.detach().to(device="cpu", dtype=torch.float64).contiguous()
    max_abs = calibration_max_abs if calibration_max_abs is not None else (float(source.abs().max().item()) if source.numel() else 0.0)
    scale_factor, delta = fixed_point_parameters(max_abs, bits)
    lower = -(2 ** (bits - 1))
    upper = 2 ** (bits - 1) - 1
    quantized = torch.round(source / delta).clamp(lower, upper)
    dtype = {8: np.dtype("i1"), 16: np.dtype("<i2"), 32: np.dtype("<i4")}[bits]
    values = quantized.reshape(-1).numpy().astype(dtype, copy=False)
    return TensorRepresentation(
        f"int{bits}", values, scale_factor, delta, 0,
        ("symmetric fixed activation calibration" if calibration_max_abs is not None else "symmetric per-weight-tensor dynamic fixed-point"),
        "torch.round (ties-to-even)",
        lower, upper,
    )


def represent_tensor(tensor, representation: str, *, calibration_max_abs: float | None = None) -> TensorRepresentation:
    representation = representation.lower()
    if representation == "fp32":
        values = tensor.detach().to(device="cpu").contiguous().float().reshape(-1).numpy().astype("<f4", copy=False)
        return TensorRepresentation("fp32", values, None, None, None, "IEEE-754 binary32 identity")
    if representation == "int32":
        return dynamic_fixed_point(tensor, 32, calibration_max_abs=calibration_max_abs)
    if representation == "int8":
        return dynamic_fixed_point(tensor, 8, calibration_max_abs=calibration_max_abs)
    if representation == "int16":
        return dynamic_fixed_point(tensor, 16, calibration_max_abs=calibration_max_abs)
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
