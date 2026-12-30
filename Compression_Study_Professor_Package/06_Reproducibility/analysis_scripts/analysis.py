"""Experiment orchestration and exact metric aggregation."""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .bridge import (
    BDI_MODE_NAMES,
    FPC_PATTERN_NAMES,
    BlockResults,
    CompressionBridge,
)
from .models import MODEL_SPECS, iter_weight_parameters, load_model
from .quantization import represent_tensor
from .layer_metadata import weight_module_metadata


CODECS = ("bdi", "fpc", "best")


def _codec_array(result: BlockResults, codec: str) -> np.ndarray:
    return {
        "bdi": result.bdi_sizes,
        "fpc": result.fpc_sizes,
        "best": result.best_sizes,
    }[codec]


def _metrics(valid_bytes: int, padded_bytes: int, compressed_bytes: int, elements: int) -> dict:
    physical_ratio = padded_bytes / compressed_bytes if compressed_bytes else 0.0
    effective_ratio = valid_bytes / compressed_bytes if compressed_bytes else 0.0
    return {
        "valid_bytes": valid_bytes,
        "padded_bytes": padded_bytes,
        "padding_bytes": padded_bytes - valid_bytes,
        "padding_percent": 100.0 * (padded_bytes - valid_bytes) / padded_bytes if padded_bytes else 0.0,
        "compressed_bytes": compressed_bytes,
        "physical_ratio": physical_ratio,
        "effective_ratio": effective_ratio,
        "physical_savings_percent": 100.0 * (1.0 - compressed_bytes / padded_bytes) if padded_bytes else 0.0,
        "bits_per_parameter": 8.0 * compressed_bytes / elements if elements else 0.0,
    }


@dataclass
class Aggregate:
    block_size: int
    valid_bytes: int = 0
    padded_bytes: int = 0
    element_count: int = 0
    compressed: dict[str, int] = field(default_factory=lambda: {name: 0 for name in CODECS})
    size_counts: dict[str, np.ndarray] = field(default_factory=dict)
    bdi_modes: np.ndarray = field(default_factory=lambda: np.zeros(len(BDI_MODE_NAMES), dtype=np.int64))
    fpc_patterns: np.ndarray = field(default_factory=lambda: np.zeros(len(FPC_PATTERN_NAMES), dtype=np.int64))
    winner_counts: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.int64))
    difference_counts: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.size_counts = {name: np.zeros(self.block_size + 1, dtype=np.int64) for name in CODECS}
        self.difference_counts = np.zeros(self.block_size * 2 + 1, dtype=np.int64)

    def update(self, result: BlockResults, elements: int = 0) -> None:
        self.valid_bytes += result.valid_bytes
        self.padded_bytes += result.padded_bytes
        self.element_count += elements
        for codec in CODECS:
            values = _codec_array(result, codec)
            self.compressed[codec] += int(values.sum(dtype=np.int64))
            self.size_counts[codec] += np.bincount(values, minlength=self.block_size + 1)[: self.block_size + 1]
        self.bdi_modes += np.bincount(result.bdi_modes, minlength=len(BDI_MODE_NAMES))[: len(BDI_MODE_NAMES)]
        self.fpc_patterns += result.fpc_pattern_counts.sum(axis=0, dtype=np.int64)
        difference = result.bdi_sizes.astype(np.int16) - result.fpc_sizes.astype(np.int16)
        self.difference_counts += np.bincount(difference + self.block_size, minlength=self.block_size * 2 + 1)[: self.block_size * 2 + 1]
        self.winner_counts[0] += int(np.count_nonzero(result.bdi_sizes < result.fpc_sizes))
        self.winner_counts[1] += int(np.count_nonzero(result.fpc_sizes < result.bdi_sizes))
        self.winner_counts[2] += int(np.count_nonzero(result.fpc_sizes == result.bdi_sizes))


@dataclass
class ExperimentData:
    model_rows: list[dict] = field(default_factory=list)
    layer_rows: list[dict] = field(default_factory=list)
    block_hist_rows: list[dict] = field(default_factory=list)
    pattern_rows: list[dict] = field(default_factory=list)
    difference_rows: list[dict] = field(default_factory=list)
    plot_aggregates: dict[tuple[str, str, str, int], Aggregate] = field(default_factory=dict)


def _append_block_histograms(
    rows: list[dict], result: BlockResults, context: dict
) -> None:
    for codec in CODECS:
        counts = np.bincount(_codec_array(result, codec), minlength=result.block_size + 1)
        for returned_bytes, count in enumerate(counts):
            if count:
                rows.append({
                    **context,
                    "codec": codec,
                    "returned_bytes": returned_bytes,
                    "block_ratio": result.block_size / returned_bytes if returned_bytes else 0.0,
                    "block_count": int(count),
                })


def _append_aggregate_histograms(rows: list[dict], aggregate: Aggregate, context: dict) -> None:
    for codec, counts in aggregate.size_counts.items():
        for returned_bytes, count in enumerate(counts):
            if count:
                rows.append({
                    **context,
                    "codec": codec,
                    "returned_bytes": returned_bytes,
                    "block_ratio": aggregate.block_size / returned_bytes if returned_bytes else 0.0,
                    "block_count": int(count),
                })


def _append_patterns(rows: list[dict], result: BlockResults, context: dict) -> None:
    bdi = np.bincount(result.bdi_modes, minlength=len(BDI_MODE_NAMES))
    fpc = result.fpc_pattern_counts.sum(axis=0, dtype=np.int64)
    for index, name in enumerate(BDI_MODE_NAMES):
        rows.append({**context, "codec": "bdi", "category": name, "count": int(bdi[index])})
    for index, name in enumerate(FPC_PATTERN_NAMES):
        rows.append({**context, "codec": "fpc", "category": name, "count": int(fpc[index])})


def _append_differences(rows: list[dict], result: BlockResults, context: dict) -> None:
    difference = result.bdi_sizes.astype(np.int16) - result.fpc_sizes.astype(np.int16)
    values, counts = np.unique(difference, return_counts=True)
    for value, count in zip(values, counts):
        winner = "bdi" if value < 0 else "fpc" if value > 0 else "tie"
        rows.append({**context, "bdi_minus_fpc_bytes": int(value), "winner": winner, "block_count": int(count)})


def _append_aggregate_patterns(rows: list[dict], aggregate: Aggregate, context: dict) -> None:
    for name, count in zip(BDI_MODE_NAMES, aggregate.bdi_modes):
        rows.append({**context, "codec": "bdi", "category": name, "count": int(count)})
    for name, count in zip(FPC_PATTERN_NAMES, aggregate.fpc_patterns):
        rows.append({**context, "codec": "fpc", "category": name, "count": int(count)})


def _append_aggregate_differences(rows: list[dict], aggregate: Aggregate, context: dict) -> None:
    for index, count in enumerate(aggregate.difference_counts):
        if count:
            value = index - aggregate.block_size
            winner = "bdi" if value < 0 else "fpc" if value > 0 else "tie"
            rows.append({**context, "bdi_minus_fpc_bytes": value, "winner": winner, "block_count": int(count)})


def run_experiment(
    model_keys: list[str],
    representations: list[str],
    block_sizes: list[int],
    primary_block_size: int,
    layouts: list[str],
    output_dir: Path,
    plots: str,
    progress: Callable[[str], None] = print,
) -> ExperimentData:
    bridge = CompressionBridge()
    data = ExperimentData()

    if plots != "none":
        from .plots import plot_layer_dashboard, plot_model_representation
    else:
        plot_layer_dashboard = plot_model_representation = None

    for model_key in model_keys:
        progress(f"[model] Loading {model_key}")
        model, spec, checkpoint = load_model(model_key)
        parameters = list(iter_weight_parameters(model))
        if not parameters:
            raise RuntimeError(f"No weight tensors selected for {model_key}")
        progress(f"[model] {spec.display_name}: {len(parameters)} weight tensors")

        for representation in representations:
            progress(f"  [representation] {representation}")
            aligned = {size: Aggregate(size) for size in block_sizes}
            packed_parts: list[bytes] = []
            representation_elements = 0
            fp32_zero_count = 0
            representation_zero_count = 0
            induced_zero_count = 0
            positive_count = 0
            negative_count = 0
            primary_layer_rows: list[dict] = []

            for layer_index, (layer_name, parameter) in enumerate(parameters):
                metadata = weight_module_metadata(model, layer_name)
                represented = represent_tensor(parameter, representation)
                raw_bytes = represented.bytes
                packed_parts.append(raw_bytes)
                representation_elements += int(represented.values.size)
                source_values = parameter.detach().to(device="cpu").contiguous().float().reshape(-1).numpy()
                source_zero = source_values == 0
                represented_zero = represented.values == 0
                induced_zero = (~source_zero) & represented_zero
                fp32_zero_count += int(source_zero.sum())
                representation_zero_count += int(represented_zero.sum())
                induced_zero_count += int(induced_zero.sum())
                positive_count += int((represented.values > 0).sum())
                negative_count += int((represented.values < 0).sum())
                numeric_zero_fraction = float(np.mean(represented.values == 0)) if represented.values.size else 0.0
                byte_values = np.frombuffer(raw_bytes, dtype=np.uint8)
                byte_zero_fraction = float(np.mean(byte_values == 0)) if byte_values.size else 0.0
                shape = "x".join(str(value) for value in parameter.shape)
                primary_result: BlockResults | None = None

                for block_size in block_sizes:
                    result = bridge.compress(byte_values, block_size)
                    aligned[block_size].update(result, int(represented.values.size))
                    context = {
                        "data_category": "weights",
                        "model": model_key,
                        "representation": representation,
                        "scope": "layer",
                        "layout": "layer-aligned",
                        "layer_name": layer_name,
                        "block_size": block_size,
                    }
                    _append_block_histograms(data.block_hist_rows, result, context)
                    _append_patterns(data.pattern_rows, result, context)
                    _append_differences(data.difference_rows, result, context)
                    for codec in CODECS:
                        compressed = int(_codec_array(result, codec).sum(dtype=np.int64))
                        row = {
                            **context,
                            **metadata.as_dict(),
                            "layer_index": layer_index,
                            "shape": shape,
                            "element_count": int(represented.values.size),
                            "dtype": str(represented.values.dtype),
                            "scale_factor": represented.scale_factor,
                            "delta": represented.delta,
                            "numeric_zero_fraction": numeric_zero_fraction,
                            "fp32_zero_fraction": float(source_zero.mean()) if source_zero.size else 0.0,
                            "representation_zero_fraction": float(represented_zero.mean()) if represented_zero.size else 0.0,
                            "quantization_induced_zero_fraction": float(induced_zero.mean()) if induced_zero.size else 0.0,
                            "positive_fraction": float((represented.values > 0).mean()) if represented.values.size else 0.0,
                            "negative_fraction": float((represented.values < 0).mean()) if represented.values.size else 0.0,
                            "byte_zero_fraction": byte_zero_fraction,
                            "codec": codec,
                            **_metrics(result.valid_bytes, result.padded_bytes, compressed, int(represented.values.size)),
                            "bits_per_element": 8.0 * compressed / int(represented.values.size) if represented.values.size else 0.0,
                            "fp32_baseline_effective_ratio": int(represented.values.size) * 4 / compressed if compressed else 0.0,
                        }
                        data.layer_rows.append(row)
                        if block_size == primary_block_size:
                            primary_layer_rows.append(row)
                    if block_size == primary_block_size:
                        primary_result = result

                if plots == "all" and primary_result is not None:
                    plot_layer_dashboard(
                        output_dir,
                        model_key,
                        representation,
                        layer_name,
                        represented.values,
                        byte_values,
                        primary_result,
                    )
                progress(f"    [{layer_index + 1}/{len(parameters)}] {layer_name}")

            for block_size, aggregate in aligned.items():
                context = {
                    "data_category": "weights",
                    "model": model_key,
                    "representation": representation,
                    "scope": "model",
                    "layout": "layer-aligned",
                    "layer_name": "",
                    "block_size": block_size,
                }
                for codec in CODECS:
                    data.model_rows.append({
                        **context,
                        "element_count": representation_elements,
                        "tensor_count": len(parameters),
                        "codec": codec,
                        **_metrics(aggregate.valid_bytes, aggregate.padded_bytes, aggregate.compressed[codec], representation_elements),
                        "bits_per_element": 8.0 * aggregate.compressed[codec] / representation_elements if representation_elements else 0.0,
                        "fp32_baseline_effective_ratio": representation_elements * 4 / aggregate.compressed[codec] if aggregate.compressed[codec] else 0.0,
                        "fp32_zero_fraction": fp32_zero_count / representation_elements if representation_elements else 0.0,
                        "representation_zero_fraction": representation_zero_count / representation_elements if representation_elements else 0.0,
                        "quantization_induced_zero_fraction": induced_zero_count / representation_elements if representation_elements else 0.0,
                        "positive_fraction": positive_count / representation_elements if representation_elements else 0.0,
                        "negative_fraction": negative_count / representation_elements if representation_elements else 0.0,
                    })
                _append_aggregate_histograms(data.block_hist_rows, aggregate, context)
                _append_aggregate_patterns(data.pattern_rows, aggregate, context)
                _append_aggregate_differences(data.difference_rows, aggregate, context)
                data.plot_aggregates[(model_key, representation, "layer-aligned", block_size)] = aggregate

            if "model-packed" in layouts:
                packed = b"".join(packed_parts)
                for block_size in block_sizes:
                    result = bridge.compress(packed, block_size)
                    aggregate = Aggregate(block_size)
                    aggregate.update(result, representation_elements)
                    context = {
                        "data_category": "weights",
                        "model": model_key,
                        "representation": representation,
                        "scope": "model",
                        "layout": "model-packed",
                        "layer_name": "",
                        "block_size": block_size,
                    }
                    for codec in CODECS:
                        data.model_rows.append({
                            **context,
                            "element_count": representation_elements,
                            "tensor_count": len(parameters),
                            "codec": codec,
                            **_metrics(result.valid_bytes, result.padded_bytes, int(_codec_array(result, codec).sum(dtype=np.int64)), representation_elements),
                            "bits_per_element": 8.0 * int(_codec_array(result, codec).sum(dtype=np.int64)) / representation_elements if representation_elements else 0.0,
                            "fp32_baseline_effective_ratio": representation_elements * 4 / int(_codec_array(result, codec).sum(dtype=np.int64)) if int(_codec_array(result, codec).sum(dtype=np.int64)) else 0.0,
                            "fp32_zero_fraction": fp32_zero_count / representation_elements if representation_elements else 0.0,
                            "representation_zero_fraction": representation_zero_count / representation_elements if representation_elements else 0.0,
                            "quantization_induced_zero_fraction": induced_zero_count / representation_elements if representation_elements else 0.0,
                            "positive_fraction": positive_count / representation_elements if representation_elements else 0.0,
                            "negative_fraction": negative_count / representation_elements if representation_elements else 0.0,
                        })
                    _append_block_histograms(data.block_hist_rows, result, context)
                    _append_patterns(data.pattern_rows, result, context)
                    _append_differences(data.difference_rows, result, context)
                    data.plot_aggregates[(model_key, representation, "model-packed", block_size)] = aggregate
                del packed

            if plots != "none":
                plot_model_representation(
                    output_dir,
                    model_key,
                    representation,
                    primary_block_size,
                    primary_layer_rows,
                    data.plot_aggregates,
                )
            del packed_parts

        del model
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    return data
