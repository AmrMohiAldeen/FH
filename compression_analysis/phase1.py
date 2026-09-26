"""Phase 1 block-level DNN compression and redundancy characterization."""

from __future__ import annotations

import argparse
from pathlib import Path

from .activations import DEFAULT_CIFAR_ROOT
from .phase1_validation import BLOCK_SIZES


def _csv_ints(value: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values or any(item not in BLOCK_SIZES for item in values):
        raise argparse.ArgumentTypeError("block sizes must be a subset of 2,4,8,16,32,64,128,256,512")
    return list(dict.fromkeys(values))


def _csv_data(value: str) -> list[str]:
    values = [item.strip().lower() for item in value.split(",") if item.strip()]
    if not values or any(item not in ("weights", "activations") for item in values):
        raise argparse.ArgumentTypeError("data must contain weights and/or activations")
    return list(dict.fromkeys(values))


def _csv_roles(value: str) -> list[str]:
    values = [item.strip().lower() for item in value.split(",") if item.strip()]
    if not values or any(item not in ("input", "output") for item in values):
        raise argparse.ArgumentTypeError("activation roles must contain input and/or output")
    return list(dict.fromkeys(values))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 1 lossless block characterization")
    parser.add_argument("--models", default="all")
    parser.add_argument("--data", type=_csv_data, default=_csv_data("weights,activations"))
    parser.add_argument("--representations", default="fp32,int32,int16,int8")
    parser.add_argument("--block-sizes", type=_csv_ints, default=list(BLOCK_SIZES))
    parser.add_argument("--activation-samples", default="256")
    parser.add_argument("--activation-roles", type=_csv_roles, default=_csv_roles("output"))
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_CIFAR_ROOT)
    parser.add_argument("--seed", type=int, default=20260921)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=Path("Results2/phase1"))
    parser.add_argument("--near-pairs-per-tensor", type=int, default=1024)
    parser.add_argument("--skip-validation", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--max-tensors-per-model", type=int)
    parser.add_argument("--max-activation-tensors-per-sample", type=int)
    parser.add_argument("--max-source-bytes-per-tensor", type=int)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from .phase1_runner import run
    return run(parse_args(argv), argv)


if __name__ == "__main__":
    raise SystemExit(main())
