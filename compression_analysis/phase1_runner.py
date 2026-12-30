"""Two-pass, streaming Phase 1 experiment runner."""

from __future__ import annotations

import collections
import dataclasses
import importlib.metadata
import json
import platform
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .activations import CIFAR10TestDataset, select_sample_indices
from .hooks import ActivationHookManager
from .layer_metadata import weight_module_metadata
from .models import MODEL_ROOT, iter_weight_parameters, load_model, resolve_model_keys
from .phase1_blocks import characterize_tensor
from .phase1_io import ParquetSink, block_schema, source_schema, source_block_schema, near_schema, redundancy_schema, write_json
from .phase1_metrics import TensorBytes, ExactRedundancyAccumulator, near_redundancy
from .phase1_validation import run_validations
from .quantization import fixed_point_parameters, parse_representations, represent_tensor
from .util import sha256_file


def _git_metadata() -> dict:
    def git(*args):
        result = subprocess.run(["git", *args], cwd=Path(__file__).resolve().parent,
                                capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None
    return {"commit": git("rev-parse", "HEAD"), "status": git("status", "--short")}


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _limit(represented, max_bytes: int | None):
    if max_bytes is None:
        return represented
    if max_bytes <= 0:
        raise ValueError("--max-source-bytes-per-tensor must be positive")
    item_count = max_bytes // represented.values.dtype.itemsize
    return dataclasses.replace(represented, values=represented.values[:item_count])


def _record(model_key, layer_index, layer_name, tensor_name, role, representation, raw, sample_id=None):
    return TensorBytes(model_key, layer_index, layer_name, tensor_name, role,
                       representation, raw, sample_id)


def _signature(captured):
    return (captured.module_order, captured.metadata.module_name,
            captured.invocation_index, captured.tensor_role, captured.tensor_index,
            tuple(int(x) for x in captured.tensor.shape), str(captured.tensor.dtype))


def _activation_key(captured):
    return (captured.module_order, captured.metadata.module_name,
            captured.invocation_index, captured.tensor_role, captured.tensor_index)


def _accepted(captured, roles, accepted_per_sample, max_per_sample):
    if captured.tensor_role not in roles or not captured.tensor.is_floating_point() or captured.tensor.numel() == 0:
        return False
    used = accepted_per_sample.get(captured.sample_index, 0)
    if max_per_sample is not None and used >= max_per_sample:
        return False
    accepted_per_sample[captured.sample_index] = used + 1
    return True


def _run_samples(model, dataset, indices, device, callback, label):
    import torch
    with ActivationHookManager(model, callback) as hooks:
        with torch.inference_mode():
            for position, sample_id in enumerate(indices, 1):
                hooks.sample_index = sample_id
                image, _ = dataset[sample_id]
                model(image.unsqueeze(0).to(device))
                print(f"  {label} sample {position}/{len(indices)} id={sample_id}", flush=True)
    if hooks.active_handle_count:
        raise AssertionError("activation hooks were not removed")


def _calibrate(model_key, model, dataset, indices, device, args, representations):
    max_abs: dict[tuple, float] = {}
    signatures: dict[int, list[tuple]] = collections.defaultdict(list)
    accepted = {}
    def collect(captured):
        if not _accepted(captured, args.activation_roles, accepted, args.max_activation_tensors_per_sample):
            return
        signature = _signature(captured)
        signatures[captured.sample_index].append(signature)
        key = _activation_key(captured)
        value = float(captured.tensor.abs().max().item())
        if value != value or value == float("inf"):
            raise ValueError(f"nonfinite activation calibration statistic model={model_key} key={key} sample={captured.sample_index}")
        max_abs[key] = max(value, max_abs.get(key, 0.0))
    _run_samples(model, dataset, indices, device, collect, "calibration")
    if indices:
        baseline = signatures[indices[0]]
        for sample_id in indices:
            if signatures[sample_id] != baseline:
                raise AssertionError(f"activation identities/shapes changed in calibration model={model_key} sample={sample_id}")
    params = {json.dumps(key): {
        "model": model_key, "activation_key": list(key), "max_abs": value,
        "parameters": {name: {"scale_factor": fixed_point_parameters(value, int(name[3:]))[0],
                              "delta": fixed_point_parameters(value, int(name[3:]))[1],
                              "zero_point": 0}
                       for name in representations if name != "fp32"},
    } for key, value in max_abs.items()}
    return max_abs, signatures, params


def run(args, argv=None) -> int:
    import torch
    started = datetime.now(timezone.utc)
    models = resolve_model_keys(args.models)
    representations = parse_representations(args.representations)
    output = args.output.resolve()
    raw_dir = output / "raw"
    repro = output / "reproducibility"
    if (output / 'experiment_manifest.json').exists() or (raw_dir.exists() and any(raw_dir.glob('*.parquet'))):
        raise FileExistsError(f'Preserving existing experiment output: {output}. Use a new --output directory; this runner does not resume.')
    raw_dir.mkdir(parents=True, exist_ok=True)
    repro.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "experiment_manifest.json"
    command = subprocess.list2cmdline([sys.executable, "-m", "compression_analysis.phase1", *(argv if argv is not None else sys.argv[1:])])
    write_json(manifest_path, {"status": "incomplete", "started_utc": started.isoformat(), "command": command})
    sinks = {}
    try:
        validation = {"status": "skipped"} if args.skip_validation else run_validations()
        write_json(repro / "validation_results.json", validation)
        if validation["status"] != "passed" and not args.skip_validation:
            raise RuntimeError("Phase 1 preflight validation failed")
        resolved_device = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device
        paths = {
            "sources": raw_dir / "tensor_sources.parquet",
            "source_blocks": raw_dir / "source_blocks.parquet",
            "weights": raw_dir / "block_results.parquet",
            "activations": raw_dir / "activation_block_results.parquet",
            "redundancy": raw_dir / "redundancy_results.parquet",
            "near": raw_dir / "near_redundancy_results.parquet",
        }
        schemas = {"sources": source_schema(), "source_blocks": source_block_schema(),
                   "weights": block_schema(), "activations": block_schema(),
                   "redundancy": redundancy_schema(), "near": near_schema()}
        sinks = {key: ParquetSink(path, schemas[key]) for key, path in paths.items()}
        ids = {"source": 0, "block": 0}
        modes = collections.Counter()
        checkpoints = {}
        calibration = {}
        dataset_manifest = {"status": "not used"}
        input_bytes = 0
        if "weights" in args.data:
            for model_key in models:
                print(f"[weights] {model_key}", flush=True)
                model, _, checkpoint = load_model(model_key)
                checkpoints[model_key] = {"path": str(checkpoint), "bytes": checkpoint.stat().st_size,
                                          "sha256": sha256_file(checkpoint)}
                parameters = list(iter_weight_parameters(model))
                if args.max_tensors_per_model is not None:
                    parameters = parameters[:args.max_tensors_per_model]
                for representation in representations:
                    exact = ExactRedundancyAccumulator(args.block_sizes)
                    for layer_index, (tensor_name, tensor) in enumerate(parameters):
                        metadata = weight_module_metadata(model, tensor_name)
                        represented = _limit(represent_tensor(tensor, representation), args.max_source_bytes_per_tensor)
                        raw = characterize_tensor(
                            source_sink=sinks["sources"], source_block_sink=sinks["source_blocks"],
                            codec_sink=sinks["weights"], ids=ids, mode_counts=modes, model=model_key,
                            layer_index=layer_index, layer_name=metadata.module_name,
                            layer_type=metadata.module_type, tensor_name=tensor_name,
                            tensor_shape=json.dumps(list(tensor.shape)), data_role="weight",
                            representation=representation, represented=represented,
                            block_sizes=args.block_sizes, sample_id=None, pytorch_batch_size=None)
                        input_bytes += len(raw)
                        record = _record(model_key, layer_index, metadata.module_name, tensor_name,
                                         "weight", representation, raw)
                        exact.add(record)
                        sinks["redundancy"].write_buffered(exact.drain_tensor(record))
                        sinks["near"].write(near_redundancy([record], args.block_sizes, args.near_pairs_per_tensor))
                    sinks["redundancy"].write_buffered(exact.rows())
                del model
        if "activations" in args.data:
            dataset = CIFAR10TestDataset(args.dataset_root)
            indices = select_sample_indices(len(dataset), args.activation_samples, args.seed)
            dataset_manifest = {
                "dataset": "CIFAR-10", "split": "test", "sample_ids": indices,
                "sample_count": len(indices), "seed": args.seed,
                "preprocessing": "uint8/255; Normalize(mean=(0.4914,0.4822,0.4465), std=(0.2023,0.1994,0.2010))",
                "batch_file": str(dataset.batch_file), "batch_sha256": sha256_file(dataset.batch_file),
            }
            for model_key in models:
                print(f"[activations] {model_key}", flush=True)
                model, _, checkpoint = load_model(model_key, resolved_device)
                checkpoints.setdefault(model_key, {"path": str(checkpoint), "bytes": checkpoint.stat().st_size,
                                                   "sha256": sha256_file(checkpoint)})
                max_abs, signatures, parameters = _calibrate(model_key, model, dataset, indices,
                                                               resolved_device, args, representations)
                calibration[model_key] = parameters
                sample_count = max(1, len(indices))
                activation_bytes_estimate = sum(
                    sum(min(int(__import__("math").prod(sig[5])) *
                            {"fp32": 4, "int32": 4, "int16": 2, "int8": 1}[r],
                            args.max_source_bytes_per_tensor or 2**63)
                        for r in representations)
                    for sig in signatures[indices[0]]) * sample_count if indices else 0
                estimated_blocks = activation_bytes_estimate * sum(1 / width for width in args.block_sizes)
                estimated_uncompressed_table_bytes = int(estimated_blocks * 350)
                print(f"[workload] model={model_key} estimated_activation_source_bytes={activation_bytes_estimate:,} "
                      f"estimated_blocks={estimated_blocks:,.0f} codec_rows={2 * estimated_blocks:,.0f} "
                      f"rough_uncompressed_table_bytes={estimated_uncompressed_table_bytes:,}; "
                      "Parquet size depends on entropy and encoding", flush=True)
                exact = {name: ExactRedundancyAccumulator(args.block_sizes) for name in representations}
                accepted = {}
                characterized: dict[int, list[tuple]] = collections.defaultdict(list)
                def process(captured):
                    nonlocal input_bytes
                    if not _accepted(captured, args.activation_roles, accepted, args.max_activation_tensors_per_sample):
                        return
                    signature = _signature(captured)
                    characterized[captured.sample_index].append(signature)
                    key = _activation_key(captured)
                    if key not in max_abs:
                        raise AssertionError(f"uncalibrated activation model={model_key} key={key} sample={captured.sample_index}")
                    tensor_name = f"{captured.tensor_role}:{captured.invocation_index}:{captured.tensor_index}"
                    for representation in representations:
                        represented = _limit(represent_tensor(
                            captured.tensor, representation,
                            calibration_max_abs=max_abs[key] if representation != "fp32" else None),
                            args.max_source_bytes_per_tensor)
                        raw = characterize_tensor(
                            source_sink=sinks["sources"], source_block_sink=sinks["source_blocks"],
                            codec_sink=sinks["activations"], ids=ids, mode_counts=modes,
                            model=model_key, layer_index=captured.module_order,
                            layer_name=captured.metadata.module_name,
                            layer_type=captured.metadata.module_type, tensor_name=tensor_name,
                            tensor_shape=json.dumps(list(captured.tensor.shape)),
                            data_role=f"activation_{captured.tensor_role}",
                            representation=representation, represented=represented,
                            block_sizes=args.block_sizes, sample_id=captured.sample_index,
                            pytorch_batch_size=1)
                        input_bytes += len(raw)
                        record = _record(model_key, captured.module_order,
                                         captured.metadata.module_name, tensor_name,
                                         f"activation_{captured.tensor_role}", representation,
                                         raw, captured.sample_index)
                        exact[representation].add(record)
                        sinks["redundancy"].write_buffered(exact[representation].drain_tensor(record))
                        sinks["near"].write(near_redundancy([record], args.block_sizes, args.near_pairs_per_tensor))
                _run_samples(model, dataset, indices, resolved_device, process, "characterization")
                for sample_id in indices:
                    if characterized[sample_id] != signatures[sample_id]:
                        raise AssertionError(f"activation identities/shapes changed between passes model={model_key} sample={sample_id}")
                for accumulator in exact.values():
                    sinks["redundancy"].write_buffered(accumulator.rows())
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        for sink in sinks.values():
            sink.close()
        write_json(repro / "dataset_manifest.json", dataset_manifest)
        write_json(repro / "model_hashes.json", {
            "checkpoints": checkpoints,
            "model_sources": {path.name: {"path": str(path), "sha256": sha256_file(path)}
                              for path in sorted((MODEL_ROOT / "cifar10_models").glob("*.py"))},
        })
        write_json(repro / "activation_calibration.json", {
            "scope": "Phase-1 characterization over selected CIFAR-10 samples; no production accuracy claim",
            "models": calibration,
        })
        config = {
            "models": models, "data": args.data, "representations": representations,
            "block_sizes_bytes": args.block_sizes, "seed": args.seed,
            "device_requested": args.device, "device_resolved": resolved_device,
            "activation_samples": args.activation_samples, "activation_roles": args.activation_roles,
            "weight_quantization": "deterministic per-weight-tensor symmetric fixed point",
            "activation_quantization": "two-pass fixed max_abs per stable activation key over selected samples",
            "tail_policy": "unmodified partial source blocks retained; primary fixed-block filter is is_tail == false",
            "primary_fixed_block_filter": "is_tail == false",
            "micro_block_class": "2,4,8 bytes; FPC word eligibility recorded per codec row",
            "canonical_fpc": "1 mode bit + 3-bit word prefixes or 6-bit zero-run prefix + payload + byte alignment; RAW is mode + source bytes",
            "canonical_bdi": "4 mode bits + base/delta payload + 1 selector per base-width value + byte alignment; modes raw,zero,repeat_8byte and six published base/delta modes",
            "serialization": "F1/B1 7-byte frame; wrapper_bits = serialized_stream_bits - canonical_codec_bits",
            "source_schema": "tensor_sources(source_id, source_bytes, identity, quantization); source_blocks(block_id,source_id,offset,length,logical width,metrics); codec results(block_id,codec,accounting). Encoded streams are checked but not persisted; regenerate from source bytes.",
            "near_redundancy": {"method": "adjacent rows, deterministic stride", "max_pairs_per_tensor": args.near_pairs_per_tensor},
            "exact_redundancy": {"method": "SHA-256 then byte-for-byte verification", "spill_after_unique_rows": 10000,
                                 "spill_storage": "temporary SQLite files removed after scope summary"},
            "smoke_limits": {"max_tensors_per_model": args.max_tensors_per_model,
                             "max_activation_tensors_per_sample": args.max_activation_tensors_per_sample,
                             "max_source_bytes_per_tensor": args.max_source_bytes_per_tensor},
            "schema_version": "phase1-normalized-v2",
        }
        write_json(repro / "experiment_config.json", config)
        (repro / "commands.txt").write_text(command + "\n", encoding="utf-8")
        environment = {"python": sys.version, "python_executable": sys.executable,
                       "packages": {name: _version(name) for name in ("numpy", "torch", "pyarrow")},
                       "os": platform.platform(), "git": _git_metadata(),
                       "resolved_device": resolved_device}
        write_json(repro / "environment.json", environment)
        produced = [*paths.values(), *sorted(repro.glob("*"))]
        files = {path.relative_to(output).as_posix(): {"path": str(path), "bytes": path.stat().st_size,
                                                        "sha256": sha256_file(path)}
                 for path in produced if path.is_file()}
        completed = datetime.now(timezone.utc)
        manifest = {
            "status": "complete", "started_utc": started.isoformat(), "completed_utc": completed.isoformat(),
            "elapsed_seconds": (completed - started).total_seconds(), "command": command,
            "schema_version": config["schema_version"], "resolved_device": resolved_device,
            "row_counts": {key: sink.rows for key, sink in sinks.items()},
            "logical_source_blocks": ids["block"], "represented_source_bytes": input_bytes,
            "codec_mode_counts": {f"{codec}:{mode}": count for (codec, mode), count in sorted(modes.items())},
            "files": files, "config": config, "oracle_results": False,
        }
        if sinks["weights"].rows + sinks["activations"].rows != 2 * ids["block"]:
            raise AssertionError("each source block must map to exactly two codec rows")
        write_json(manifest_path, manifest)
        print(json.dumps(manifest["row_counts"], indent=2), flush=True)
        print(f"Phase 1 complete: {output}", flush=True)
        return 0
    except BaseException as exc:
        for sink in sinks.values():
            try:
                sink.close()
            except Exception:
                pass
        write_json(manifest_path, {"status": "failed", "started_utc": started.isoformat(),
                                   "failed_utc": datetime.now(timezone.utc).isoformat(),
                                   "command": command, "error": repr(exc),
                                   "traceback": traceback.format_exc()})
        raise
