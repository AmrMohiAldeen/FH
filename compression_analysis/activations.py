"""CIFAR-10 runtime activation collection and compression analysis."""

from __future__ import annotations

import csv
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .analysis import Aggregate, CODECS, _codec_array, _metrics
from .bridge import BDI_MODE_NAMES, FPC_PATTERN_NAMES, CompressionBridge
from .hooks import ActivationHookManager, CapturedTensor
from .models import WORKSPACE_ROOT, load_model
from .quantization import represent_tensor
from .util import sha256_file


DEFAULT_CIFAR_ROOT = WORKSPACE_ROOT / "Data Compression" / "Datasets" / "Datasets" / "cifar10"
ACTIVATION_SUMMARY_FIELDS = (
    "data_category", "model", "checkpoint", "sample_index", "module_name", "module_order", "invocation_index",
    "module_type", "layer_family", "kernel_size", "groups", "in_channels", "out_channels",
    "tensor_role", "tensor_index", "shape", "element_count", "source_dtype", "representation",
    "representation_dtype", "quantization_scale_factor", "quantization_delta", "quantization_scale", "block_size", "codec",
    "valid_bytes", "padded_bytes", "padding_bytes", "padding_percent", "padding_overhead", "compressed_bytes",
    "physical_ratio", "effective_ratio", "physical_savings_percent", "savings_percent", "bits_per_element",
    "fp32_baseline_effective_ratio", "fp32_zero_fraction", "representation_zero_fraction",
    "quantization_induced_zero_fraction", "positive_fraction", "negative_fraction",
    "mean", "std", "minimum", "maximum",
)


class CIFAR10TestDataset:
    """Read the official CIFAR-10 Python test batch without torchvision."""

    mean = np.asarray((0.4914, 0.4822, 0.4465), dtype=np.float32)[:, None, None]
    std = np.asarray((0.2023, 0.1994, 0.2010), dtype=np.float32)[:, None, None]

    def __init__(self, root: Path) -> None:
        root = Path(root).resolve()
        batch_dir = root / "cifar-10-batches-py" if (root / "cifar-10-batches-py").is_dir() else root
        batch_file = batch_dir / "test_batch"
        if not batch_file.is_file():
            raise FileNotFoundError(f"CIFAR-10 test_batch not found under {root}")
        with batch_file.open("rb") as handle:
            payload = pickle.load(handle, encoding="bytes")
        self.data = np.asarray(payload[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
        labels = payload.get(b"labels", payload.get(b"fine_labels"))
        self.labels = np.asarray(labels, dtype=np.int64)
        self.root = root
        self.batch_file = batch_file

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, index: int):
        import torch
        image = self.data[index].astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        return torch.from_numpy(image), int(self.labels[index])


def select_sample_indices(dataset_size: int, sample_count: str | int, seed: int) -> list[int]:
    if str(sample_count).lower() == "all":
        return list(range(dataset_size))
    count = int(sample_count)
    if count <= 0:
        raise ValueError("activation sample count must be positive or 'all'")
    if count > dataset_size:
        raise ValueError(f"Requested {count} activation samples from a dataset of {dataset_size}")
    rng = np.random.default_rng(seed)
    return sorted(int(value) for value in rng.choice(dataset_size, size=count, replace=False))


def tensor_statistics(source, represented_values: np.ndarray) -> dict:
    source_values = source.detach().to(device="cpu", dtype=__import__("torch").float32).contiguous().reshape(-1).numpy()
    represented = represented_values.reshape(-1)
    elements = represented.size
    if source_values.size != elements:
        raise ValueError("Source and represented activation element counts differ")
    source_zero = source_values == 0
    represented_zero = represented == 0
    induced = (~source_zero) & represented_zero
    return {
        "fp32_zero_fraction": float(source_zero.mean()) if elements else 0.0,
        "representation_zero_fraction": float(represented_zero.mean()) if elements else 0.0,
        "quantization_induced_zero_fraction": float(induced.mean()) if elements else 0.0,
        "positive_fraction": float((represented > 0).mean()) if elements else 0.0,
        "negative_fraction": float((represented < 0).mean()) if elements else 0.0,
        "mean": float(represented.astype(np.float64).mean()) if elements else 0.0,
        "std": float(represented.astype(np.float64).std()) if elements else 0.0,
        "minimum": float(represented.min()) if elements else 0.0,
        "maximum": float(represented.max()) if elements else 0.0,
        "fp32_zero_count": int(source_zero.sum()),
        "representation_zero_count": int(represented_zero.sum()),
        "quantization_induced_zero_count": int(induced.sum()),
        "positive_count": int((represented > 0).sum()),
        "negative_count": int((represented < 0).sum()),
    }


@dataclass
class ActivationAccumulator:
    block_size: int
    aggregate: Aggregate = field(init=False)
    tensor_count: int = 0
    fp32_bytes: int = 0
    fp32_zero_count: int = 0
    representation_zero_count: int = 0
    induced_zero_count: int = 0
    positive_count: int = 0
    negative_count: int = 0
    byte_counts: np.ndarray = field(default_factory=lambda: np.zeros(256, dtype=np.int64))

    def __post_init__(self) -> None:
        self.aggregate = Aggregate(self.block_size)

    def update(self, result, elements: int, stats: dict, represented_bytes: np.ndarray) -> None:
        self.aggregate.update(result, elements)
        self.tensor_count += 1
        self.fp32_bytes += elements * 4
        self.fp32_zero_count += stats["fp32_zero_count"]
        self.representation_zero_count += stats["representation_zero_count"]
        self.induced_zero_count += stats["quantization_induced_zero_count"]
        self.positive_count += stats["positive_count"]
        self.negative_count += stats["negative_count"]
        self.byte_counts += np.bincount(represented_bytes, minlength=256)[:256]

    def rows(self, context: dict) -> list[dict]:
        elements = self.aggregate.element_count
        base = {
            **context,
            "tensor_count": self.tensor_count,
            "element_count": elements,
            "fp32_zero_fraction": self.fp32_zero_count / elements if elements else 0.0,
            "representation_zero_fraction": self.representation_zero_count / elements if elements else 0.0,
            "quantization_induced_zero_fraction": self.induced_zero_count / elements if elements else 0.0,
            "positive_fraction": self.positive_count / elements if elements else 0.0,
            "negative_fraction": self.negative_count / elements if elements else 0.0,
        }
        rows = []
        for codec in CODECS:
            compressed = self.aggregate.compressed[codec]
            rows.append({
                **base,
                "codec": codec,
                **_metrics(self.aggregate.valid_bytes, self.aggregate.padded_bytes, compressed, elements),
                "bits_per_element": 8.0 * compressed / elements if elements else 0.0,
                "fp32_baseline_effective_ratio": self.fp32_bytes / compressed if compressed else 0.0,
                "padding_overhead": (self.aggregate.padded_bytes - self.aggregate.valid_bytes) / self.aggregate.padded_bytes if self.aggregate.padded_bytes else 0.0,
                "savings_percent": 100.0 * (1.0 - compressed / self.aggregate.padded_bytes) if self.aggregate.padded_bytes else 0.0,
                "bdi_minus_fpc_compressed_bytes": self.aggregate.compressed["bdi"] - self.aggregate.compressed["fpc"],
            })
        return rows


@dataclass
class ActivationRunData:
    summary_row_count: int = 0
    module_rows: list[dict] = field(default_factory=list)
    model_rows: list[dict] = field(default_factory=list)
    family_rows: list[dict] = field(default_factory=list)
    block_hist_rows: list[dict] = field(default_factory=list)
    pattern_rows: list[dict] = field(default_factory=list)
    difference_rows: list[dict] = field(default_factory=list)
    selected_indices: list[int] = field(default_factory=list)
    registered_modules: dict[str, list[str]] = field(default_factory=dict)
    dataset_metadata: dict = field(default_factory=dict)
    plot_accumulators: dict = field(default_factory=dict)


def _append_aggregate_instrumentation(run_data: ActivationRunData, accumulator: ActivationAccumulator, context: dict) -> None:
    aggregate = accumulator.aggregate
    for codec, counts in aggregate.size_counts.items():
        for returned_bytes, count in enumerate(counts):
            if count:
                run_data.block_hist_rows.append({**context, "codec": codec, "returned_bytes": returned_bytes, "block_ratio": aggregate.block_size / returned_bytes, "block_count": int(count)})
    for name, count in zip(BDI_MODE_NAMES, aggregate.bdi_modes):
        run_data.pattern_rows.append({**context, "codec": "bdi", "category": name, "count": int(count)})
    for name, count in zip(FPC_PATTERN_NAMES, aggregate.fpc_patterns):
        run_data.pattern_rows.append({**context, "codec": "fpc", "category": name, "count": int(count)})
    for index, count in enumerate(aggregate.difference_counts):
        if count:
            value = index - aggregate.block_size
            run_data.difference_rows.append({**context, "bdi_minus_fpc_bytes": value, "winner": "bdi" if value < 0 else "fpc" if value > 0 else "tie", "block_count": int(count)})


def run_activation_experiment(
    model_keys: list[str], representations: list[str], block_sizes: list[int],
    activation_samples: str | int, dataset_root: Path, seed: int, device: str,
    output_dir: Path, progress: Callable[[str], None] = print,
) -> ActivationRunData:
    import torch

    dataset = CIFAR10TestDataset(dataset_root)
    indices = select_sample_indices(len(dataset), activation_samples, seed)
    resolved_device = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
    run_data = ActivationRunData(selected_indices=indices)
    run_data.dataset_metadata = {
        "name": "CIFAR-10", "split": "test", "version": "python batches",
        "root": str(dataset.root), "batch_file": str(dataset.batch_file),
        "preprocessing": "ToTensor; Normalize(mean=(0.4914,0.4822,0.4465), std=(0.2023,0.1994,0.2010))",
        "sample_count": len(indices), "selected_indices": indices, "seed": seed,
        "batch_sha256": sha256_file(dataset.batch_file),
        "device": resolved_device,
    }
    bridge = CompressionBridge()
    summary_path = output_dir / "activation_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    module_accumulators: dict[tuple, ActivationAccumulator] = {}
    model_accumulators: dict[tuple, ActivationAccumulator] = {}
    family_accumulators: dict[tuple, ActivationAccumulator] = {}

    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ACTIVATION_SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for model_key in model_keys:
            progress(f"[activation model] Loading {model_key} on {resolved_device}")
            model, spec, checkpoint = load_model(model_key, resolved_device)

            def process(captured: CapturedTensor) -> None:
                tensor = captured.tensor
                elements = int(tensor.numel())
                if elements == 0 or not tensor.is_floating_point():
                    return
                shape = "x".join(str(value) for value in tensor.shape)
                metadata = captured.metadata
                for representation in representations:
                    represented = represent_tensor(tensor, representation)
                    stats = tensor_statistics(tensor, represented.values)
                    byte_values = np.frombuffer(represented.bytes, dtype=np.uint8)
                    for block_size in block_sizes:
                        result = bridge.compress(byte_values, block_size)
                        common = {
                            "data_category": f"activation_{captured.tensor_role}",
                            "model": model_key, "checkpoint": str(checkpoint),
                            "sample_index": captured.sample_index,
                            **metadata.as_dict(), "module_order": captured.module_order,
                            "invocation_index": captured.invocation_index,
                            "tensor_role": captured.tensor_role, "tensor_index": captured.tensor_index,
                            "shape": shape, "element_count": elements,
                            "source_dtype": str(tensor.dtype), "representation": representation,
                            "representation_dtype": str(represented.values.dtype),
                            "quantization_scale_factor": represented.scale_factor,
                            "quantization_delta": represented.delta,
                            "quantization_scale": represented.delta,
                            "block_size": block_size,
                        }
                        for codec in CODECS:
                            compressed = int(_codec_array(result, codec).sum(dtype=np.int64))
                            row = {
                                **common, "codec": codec,
                                **_metrics(result.valid_bytes, result.padded_bytes, compressed, elements),
                                "bits_per_element": 8.0 * compressed / elements,
                                "padding_overhead": result.padding_bytes / result.padded_bytes if result.padded_bytes else 0.0,
                                "savings_percent": 100.0 * (1.0 - compressed / result.padded_bytes) if result.padded_bytes else 0.0,
                                "fp32_baseline_effective_ratio": elements * 4 / compressed if compressed else 0.0,
                                **{key: stats[key] for key in (
                                    "fp32_zero_fraction", "representation_zero_fraction",
                                    "quantization_induced_zero_fraction", "positive_fraction", "negative_fraction",
                                    "mean", "std", "minimum", "maximum",
                                )},
                            }
                            writer.writerow(row)
                            run_data.summary_row_count += 1

                        module_key = (model_key, metadata.module_name, metadata.module_type, metadata.layer_family, metadata.kernel_size, metadata.groups, metadata.in_channels, metadata.out_channels, captured.module_order, captured.tensor_role, representation, block_size)
                        model_key_tuple = (model_key, captured.tensor_role, representation, block_size)
                        family_key = (model_key, metadata.layer_family, captured.tensor_role, representation, block_size)
                        for mapping, key in ((module_accumulators, module_key), (model_accumulators, model_key_tuple), (family_accumulators, family_key)):
                            accumulator = mapping.setdefault(key, ActivationAccumulator(block_size))
                            accumulator.update(result, elements, stats, byte_values)

            with ActivationHookManager(model, process) as hooks:
                run_data.registered_modules[model_key] = list(hooks.registered_modules)
                with torch.inference_mode():
                    for position, dataset_index in enumerate(indices, 1):
                        hooks.sample_index = dataset_index
                        image, _ = dataset[dataset_index]
                        model(image.unsqueeze(0).to(resolved_device))
                        progress(f"  [activation sample {position}/{len(indices)}] dataset index {dataset_index}")
            if hooks.active_handle_count != 0:
                raise RuntimeError(f"Lingering activation hooks after {model_key}")
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    for key, accumulator in module_accumulators.items():
        model_key, module_name, module_type, family, kernel, groups, in_ch, out_ch, order, role, representation, block_size = key
        context = {
            "data_category": f"activation_{role}", "model": model_key, "module_name": module_name,
            "module_type": module_type, "layer_family": family, "kernel_size": kernel,
            "groups": groups, "in_channels": in_ch, "out_channels": out_ch, "module_order": order,
            "tensor_role": role, "representation": representation, "block_size": block_size,
        }
        run_data.module_rows.extend(accumulator.rows(context))
        _append_aggregate_instrumentation(run_data, accumulator, {**context, "scope": "activation_module"})
        run_data.plot_accumulators[("module",) + key] = accumulator

    for key, accumulator in model_accumulators.items():
        model_key, role, representation, block_size = key
        context = {"data_category": f"activation_{role}", "model": model_key, "tensor_role": role, "representation": representation, "block_size": block_size}
        run_data.model_rows.extend(accumulator.rows(context))
        _append_aggregate_instrumentation(run_data, accumulator, {**context, "scope": "activation_model", "module_name": "", "module_type": "", "layer_family": ""})
        run_data.plot_accumulators[("model",) + key] = accumulator

    for key, accumulator in family_accumulators.items():
        model_key, family, role, representation, block_size = key
        context = {"data_category": f"activation_{role}", "model": model_key, "layer_family": family, "tensor_role": role, "representation": representation, "block_size": block_size}
        run_data.family_rows.extend(accumulator.rows(context))

    return run_data
