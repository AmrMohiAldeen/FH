"""Command-line entry point for the complete CIPHER BDI/FPC experiment."""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .analysis import ExperimentData, run_experiment
from .activations import DEFAULT_CIFAR_ROOT, run_activation_experiment
from .bridge import BUILD_DIR, SOURCE_C, build_library
from .models import CHECKPOINT_ROOT, MODEL_ROOT, MODEL_SPECS, resolve_model_keys
from .quantization import parse_representations
from .report import generate_report
from .summaries import aggregate_weight_layer_families
from .util import sha256_file, write_csv, write_json


def _csv_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _block_sizes(value: str) -> list[int]:
    result = [int(item) for item in _csv_list(value)]
    if not result or any(size not in (32, 64, 128) for size in result):
        raise argparse.ArgumentTypeError("block sizes must be a comma-separated subset of 32,64,128")
    return list(dict.fromkeys(result))


def _layouts(value: str) -> list[str]:
    result = _csv_list(value)
    allowed = {"layer-aligned", "model-packed"}
    if not result or any(item not in allowed for item in result):
        raise argparse.ArgumentTypeError("layouts must contain layer-aligned and/or model-packed")
    return list(dict.fromkeys(result))


def _data_categories(value: str) -> list[str]:
    result = _csv_list(value)
    allowed = {"weights", "activations"}
    if not result or any(item not in allowed for item in result):
        raise argparse.ArgumentTypeError("data must contain weights and/or activations")
    return list(dict.fromkeys(result))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the original C BDI/FPC estimators on CIPHER weights and runtime activations")
    parser.add_argument("--models", default="all", help="Comma-separated model keys, aliases, or all")
    parser.add_argument("--data", type=_data_categories, default=_data_categories("weights"), help="weights, activations, or weights,activations")
    parser.add_argument("--representations", default="fp32,int8,int16")
    parser.add_argument("--scope", choices=("weights",), default="weights")
    parser.add_argument("--activation-samples", default="100", help="Positive integer or all")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_CIFAR_ROOT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a torch device such as cuda:0")
    parser.add_argument("--primary-block-size", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--block-sizes", type=_block_sizes, default=_block_sizes("32,64,128"))
    parser.add_argument("--layouts", type=_layouts, default=_layouts("layer-aligned,model-packed"))
    parser.add_argument("--plots", choices=("none", "curated", "all"), default="all")
    parser.add_argument("--output", type=Path, default=Path("Results/bdi_fpc"))
    parser.add_argument("--force-rebuild", action="store_true", help="Recompile the C bridge even if current")
    return parser.parse_args(argv)


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"numpy": np.__version__}
    for package in ("torch", "torchvision", "matplotlib", "pandas"):
        try:
            module = __import__(package)
            versions[package] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[package] = None
    return versions


def _compiler_description() -> str:
    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        return "unavailable"
    completed = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=False)
    return (completed.stdout or completed.stderr).splitlines()[0]


def _gpu_description() -> dict:
    try:
        import torch
    except ImportError:
        return {"available": False}
    return {
        "available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "devices": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    models = resolve_model_keys(args.models)
    representations = parse_representations(args.representations)
    if args.primary_block_size not in args.block_sizes:
        raise SystemExit("--primary-block-size must also appear in --block-sizes")
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Building/loading the original compression.c bridge...")
    library = build_library(force=args.force_rebuild)
    started = datetime.now(timezone.utc)

    checkpoint_hashes = {}
    for key in models:
        path = CHECKPOINT_ROOT / MODEL_SPECS[key].checkpoint
        if not path.is_file():
            raise FileNotFoundError(path)
        print(f"Hashing {path.name}...")
        checkpoint_hashes[key] = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    model_source_hashes = {
        path.name: sha256_file(path)
        for path in sorted((MODEL_ROOT / "cifar10_models").glob("*.py"))
    }

    experiment = ExperimentData()
    if "weights" in args.data:
        experiment = run_experiment(
            model_keys=models,
            representations=representations,
            block_sizes=args.block_sizes,
            primary_block_size=args.primary_block_size,
            layouts=args.layouts,
            output_dir=output_dir,
            plots=args.plots,
        )
        write_csv(output_dir / "model_summary.csv", experiment.model_rows)
        write_csv(output_dir / "layer_summary.csv", experiment.layer_rows)
        write_csv(output_dir / "block_size_histograms.csv", experiment.block_hist_rows)
        write_csv(output_dir / "pattern_histograms.csv", experiment.pattern_rows)
        write_csv(output_dir / "bdi_fpc_difference_histograms.csv", experiment.difference_rows)

    activation_data = None
    if "activations" in args.data:
        activation_data = run_activation_experiment(
            model_keys=models,
            representations=representations,
            block_sizes=args.block_sizes,
            activation_samples=args.activation_samples,
            dataset_root=args.dataset_root,
            seed=args.seed,
            device=args.device,
            output_dir=output_dir,
        )
        write_csv(output_dir / "activation_module_summary.csv", activation_data.module_rows)
        write_csv(output_dir / "activation_model_summary.csv", activation_data.model_rows)
        write_csv(output_dir / "activation_block_size_histograms.csv", activation_data.block_hist_rows)
        write_csv(output_dir / "activation_pattern_histograms.csv", activation_data.pattern_rows)
        write_csv(output_dir / "activation_bdi_fpc_difference_histograms.csv", activation_data.difference_rows)

    family_rows = aggregate_weight_layer_families(experiment.layer_rows) if experiment.layer_rows else []
    if activation_data:
        family_rows.extend(activation_data.family_rows)
    if family_rows:
        write_csv(output_dir / "layer_family_summary.csv", family_rows)

    if args.plots != "none":
        from .plots import plot_activation_overviews, plot_overviews
        if experiment.model_rows:
            plot_overviews(output_dir, experiment.model_rows, experiment.layer_rows, experiment.plot_aggregates, args.primary_block_size)
        if activation_data:
            plot_activation_overviews(
                output_dir, activation_data.model_rows, activation_data.module_rows,
                activation_data.family_rows, experiment.model_rows,
                activation_data.plot_accumulators, args.primary_block_size,
            )
        report_path = generate_report(output_dir)
    else:
        report_path = None

    completed = datetime.now(timezone.utc)
    manifest = {
        "analysis_version": __version__,
        "status": "complete",
        "started_utc": started.isoformat(),
        "completed_utc": completed.isoformat(),
        "elapsed_seconds": (completed - started).total_seconds(),
        "arguments": {
            "models": models,
            "data": args.data,
            "representations": representations,
            "scope": args.scope,
            "primary_block_size": args.primary_block_size,
            "block_sizes": args.block_sizes,
            "layouts": args.layouts,
            "plots": args.plots,
            "output": str(output_dir),
            "activation_samples": args.activation_samples,
            "dataset_root": str(args.dataset_root.resolve()),
            "seed": args.seed,
            "device": args.device,
        },
        "interpretation": {
            "source_behavior": "unmodified compression.c return values",
            "is_encoder": False,
            "bdi_selector_metadata_included": False,
            "fpc_three_bit_tags_included": True,
            "fpc_001_010_instrumentation": "source's shared <=0xFF branch is split at <=0x0F for category counts only",
            "byte_order": sys.byteorder,
            "activation_aggregation": "cumulative observed tensor volume over selected inference samples",
            "activation_layout": "each captured tensor is independently terminal-padded; model-packed is not applied to activations",
            "activation_hook_limit": "functional nonlinearities without nn.Module objects cannot be hooked directly",
        },
        "source": {"path": str(SOURCE_C), "sha256": sha256_file(SOURCE_C)},
        "bridge_library": str(library),
        "checkpoints": checkpoint_hashes,
        "model_source_hashes": model_source_hashes,
        "dataset": activation_data.dataset_metadata if activation_data else None,
        "activation_hooks": activation_data.registered_modules if activation_data else None,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "compiler": _compiler_description(),
            "packages": _package_versions(),
            "cpu": platform.processor(),
            "gpu": _gpu_description(),
        },
        "outputs": {
            "model_summary_rows": len(experiment.model_rows),
            "layer_summary_rows": len(experiment.layer_rows),
            "block_histogram_rows": len(experiment.block_hist_rows),
            "pattern_histogram_rows": len(experiment.pattern_rows),
            "difference_histogram_rows": len(experiment.difference_rows),
            "activation_summary_rows": activation_data.summary_row_count if activation_data else 0,
            "activation_module_summary_rows": len(activation_data.module_rows) if activation_data else 0,
            "activation_model_summary_rows": len(activation_data.model_rows) if activation_data else 0,
            "layer_family_summary_rows": len(family_rows),
            "activation_block_histogram_rows": len(activation_data.block_hist_rows) if activation_data else 0,
            "activation_pattern_histogram_rows": len(activation_data.pattern_rows) if activation_data else 0,
            "activation_difference_histogram_rows": len(activation_data.difference_rows) if activation_data else 0,
            "report": str(report_path) if report_path else None,
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    print(f"Complete. Results: {output_dir}")
    if report_path:
        print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
