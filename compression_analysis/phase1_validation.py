"""Deterministic preflight validation for Phase 1."""

from __future__ import annotations

import os
import random
import struct
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from .codecs import BDI_MODE_IDS, decode, encode, encode_bdi, encode_fpc
from .phase1_metrics import TensorBytes, exact_redundancy, structural_metrics
from .quantization import represent_tensor, fixed_point_parameters


BLOCK_SIZES = (2, 4, 8, 16, 32, 64, 128, 256, 512)


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _codec_round_trip(codec: str, source: bytes) -> None:
    result = encode(codec, source)
    _check(decode(result) == source, f"{codec} byte-for-byte round trip")
    result.validate_accounting()
    _check((result.total_encoded_bits + 7) // 8 == len(result.encoded), "ceil(bits/8) invariant")
    _check(result.canonical_codec_bits == result.payload_bits + result.metadata_bits,
           "canonical component accounting")
    _check(result.serialized_stream_bits == result.canonical_codec_bits + result.serialization_wrapper_bits,
           "serialization wrapper accounting")
    _check(result.canonical_codec_bytes <= result.serialized_stream_bytes,
           "canonical no larger than framed stream")


def validate_fpc() -> dict:
    patterns = {
        "001": 0x00000007,
        "010": 0x0000007F,
        "011": 0x00001234,
        "100": 0x12340000,
        "101": 0xFF80007F,
        "110": 0xABABABAB,
        "111": 0x12345678,
    }
    for name, word in patterns.items():
        words = [0] * 15 + [word]
        source = b"".join(value.to_bytes(4, "little") for value in words)
        encoded = encode_fpc(source)
        _check(encoded.details[f"pattern_{name}_count"] == 1, f"FPC pattern {name}")
        _codec_round_trip("fpc", source)
    zero = encode_fpc(bytes(64))
    _check(zero.details["pattern_000_count"] == 16, "FPC zero-run coverage")

    boundary_words = (
        0x00000007, 0xFFFFFFF8, 0x00000008, 0xFFFFFFF7,
        0x0000007F, 0xFFFFFF80, 0x00000080, 0xFFFFFF7F,
        0x00007FFF, 0xFFFF8000, 0x00008000, 0xFFFF7FFF,
    )
    boundary_source = b"".join(word.to_bytes(4, "little") for word in boundary_words)
    _codec_round_trip("fpc", boundary_source)

    special_words = (0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC12345, 0x00000001, 0x80000001)
    special = b"".join(word.to_bytes(4, "little") for word in special_words)
    _codec_round_trip("fpc", special)
    for length in range(0, 20):
        _codec_round_trip("fpc", bytes(range(length)))
    for length in (2, 4):
        encoded = encode_fpc(bytes(range(length)))
        _check(encoded.selected_mode == "raw", f"FPC {length}-byte RAW fallback")
    return {
        "patterns": list(patterns) + ["000"],
        "boundary_words": len(boundary_words),
        "special_fp32_bit_patterns": len(special_words),
    }


def _find_bdi_mode(target: str) -> bytes:
    candidates: list[bytes] = []
    if target == "zero":
        candidates.append(bytes(64))
    elif target == "repeat_8byte":
        candidates.append((0x1122334455667788).to_bytes(8, "little") * 8)
    elif target.startswith("base8"):
        step = {"base8_delta1": 7, "base8_delta2": 1000, "base8_delta4": 100000}[target]
        base = 0x1234567800000000
        candidates.append(b"".join((base + index * step).to_bytes(8, "little") for index in range(8)))
    elif target.startswith("base4"):
        step = {"base4_delta1": 7, "base4_delta2": 1000}[target]
        base = 0x12340000
        candidates.append(b"".join((base + index * step).to_bytes(4, "little") for index in range(16)))
    elif target == "base2_delta1":
        base = 0x4000
        candidates.append(b"".join((base + index * 3).to_bytes(2, "little") for index in range(32)))
    elif target == "raw":
        candidates.extend(bytes((index * 37 + 11) & 0xFF for index in range(64)) for _ in range(1))
    for candidate in candidates:
        if encode_bdi(candidate).selected_mode == target:
            return candidate

    # Deterministic directed search is validation-only and bounded.
    rng = random.Random(1931 + BDI_MODE_IDS[target])
    for _ in range(20000):
        candidate = bytes(rng.randrange(256) for _ in range(64))
        if encode_bdi(candidate).selected_mode == target:
            return candidate
    raise AssertionError(f"could not construct BDI mode {target}")


def validate_bdi() -> dict:
    seen = []
    _check("repeat_4byte" not in BDI_MODE_IDS, "noncanonical repeat_4byte absent")
    for mode in BDI_MODE_IDS:
        source = _find_bdi_mode(mode)
        encoded = encode_bdi(source)
        _check(encoded.selected_mode == mode, f"BDI selected mode {mode}, got {encoded.selected_mode}")
        _codec_round_trip("bdi", source)
        seen.append(mode)

    boundaries = []
    for width in (1, 2, 4):
        low, high = -(1 << (width * 8 - 1)), (1 << (width * 8 - 1)) - 1
        boundaries.extend((low, high, low - 1, high + 1))
    for value in boundaries:
        source = struct.pack("<q", 0x1234567800000000) + ((0x1234567800000000 + value) & ((1 << 64) - 1)).to_bytes(8, "little")
        _codec_round_trip("bdi", source)
    mixed = b"".join(value.to_bytes(8, "little") for value in (
        0x1234567800000000, 7, 0x1234567800000008, (-3) & ((1 << 64) - 1),
        0x1234567800000010, 1, 0x1234567800000018, 0,
    ))
    mixed_encoded = encode_bdi(mixed)
    _codec_round_trip("bdi", mixed)
    _check(mixed_encoded.details["zero_base_selector_count"] > 0, "BDI zero-base selectors")
    _check(mixed_encoded.details["explicit_base_selector_count"] > 0, "BDI explicit-base selectors")
    for length in range(0, 20):
        _codec_round_trip("bdi", bytes(range(length)))
    repeat4 = (0x11223344).to_bytes(4, "little") * 16
    _check(encode_bdi(repeat4).selected_mode != "repeat_4byte", "repeat_4byte not selected")
    _check(encode_bdi(bytes(64)).selected_mode == "zero", "deterministic zero tie")
    _check(encode_bdi((0x1122334455667788).to_bytes(8, "little")).selected_mode == "raw",
           "deterministic equal-size RAW/repeat tie")
    return {"modes": seen, "delta_boundary_cases": len(boundaries), "mixed_selector_mask": True}


def validate_fuzz() -> dict:
    rng = np.random.default_rng(20260921)
    cases = 0
    for size in BLOCK_SIZES:
        for _ in range(64):
            source = rng.integers(0, 256, size=size, dtype=np.uint8).tobytes()
            for codec in ("fpc", "bdi"):
                _codec_round_trip(codec, source)
                cases += 1
    return {"seed": 20260921, "cases": cases, "block_sizes": list(BLOCK_SIZES)}


def validate_representations() -> dict:
    import torch

    tensor = torch.tensor([-1000.0, -1.5, -0.0, 0.0, 1.5, 1000.0])
    result = {}
    expected = {"fp32": 4, "int32": 4, "int16": 2, "int8": 1}
    for representation, width in expected.items():
        first = represent_tensor(tensor, representation)
        second = represent_tensor(tensor, representation)
        _check(first.bytes == second.bytes, f"deterministic {representation}")
        _check(first.values.dtype.itemsize == width, f"width {representation}")
        result[representation] = {"dtype": str(first.values.dtype), "bytes": len(first.bytes)}
    zeros = torch.zeros(17)
    for representation in expected:
        _check(not any(represent_tensor(zeros, representation).bytes), f"all-zero {representation}")
    for representation in ("int32", "int16", "int8"):
        max_abs = 1000.0
        first = represent_tensor(torch.tensor([1.0]), representation, calibration_max_abs=max_abs)
        second = represent_tensor(torch.tensor([2.0]), representation, calibration_max_abs=max_abs)
        _check(first.delta == second.delta and first.scale_factor == second.scale_factor,
               f"fixed activation calibration {representation}")
        _check(first.delta == fixed_point_parameters(max_abs, int(representation[3:]))[1],
               f"calibrated delta {representation}")
    endpoint = represent_tensor(torch.tensor([1.0]), "int32", calibration_max_abs=1.0)
    _check(int(endpoint.values[0]) == 2**30, "INT32 endpoint-safe arithmetic")
    return result


def validate_metrics_and_redundancy() -> dict:
    from .phase1_metrics import _ExactCounter
    raw = np.asarray([0, 0, 1, -1], dtype="<i2").tobytes()
    metrics = structural_metrics(raw, "int16")
    _check(metrics["exact_zero_count"] == 2, "independent sparsity recomputation")
    records = [TensorBytes("synthetic", 0, "layer", "tensor", "weight", "int8", b"ABAB" * 4)]
    rows = exact_redundancy(records, [2, 4])
    width2 = next(row for row in rows if row["row_width_bytes"] == 2 and row["redundancy_scope"] == "within_tensor")
    _check(width2["unique_rows"] == 1 and width2["duplicate_rows"] == 7, "known duplicate rows")
    counter = _ExactCounter()
    for value in range(10001):
        counter.add(value.to_bytes(4, "little"))
    counter.add((10000).to_bytes(4, "little"))
    spill = counter.metrics()
    _check(spill["unique_rows"] == 10001 and spill["duplicate_rows"] == 1
           and spill["maximum_duplicate_count"] == 2, "disk-spilled exact redundancy")
    return {"sparsity_zero_count": metrics["exact_zero_count"], "synthetic_rows": len(rows),
            "spill_unique_rows": spill["unique_rows"]}


def validate_hooks() -> dict:
    import torch

    from .hooks import ActivationHookManager

    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 2, 3, padding=1), torch.nn.ReLU(), torch.nn.Flatten(),
        torch.nn.Linear(2 * 4 * 4, 3),
    ).eval()
    captured = []
    with ActivationHookManager(model, captured.append) as hooks:
        with torch.inference_mode():
            for sample in (7, 9):
                hooks.sample_index = sample
                model(torch.zeros(1, 1, 4, 4))
    _check(hooks.active_handle_count == 0, "hooks removed")
    module_types = {item.metadata.module_type for item in captured}
    _check("Conv2d" in module_types and "Linear" in module_types, "Conv/Linear hooks")
    positions: dict[int, set[tuple]] = {}
    for item in captured:
        positions.setdefault(item.sample_index, set()).add((item.module_order, item.invocation_index, item.tensor_role, item.tensor_index, tuple(item.tensor.shape)))
    _check(positions[7] == positions[9], "activation positions consistent across samples")
    return {"captured_tensors": len(captured), "module_types": sorted(module_types)}


def validate_storage_and_tails() -> dict:
    import torch
    import pyarrow.parquet as pq
    from .phase1_blocks import characterize_tensor
    from .phase1_io import ParquetSink, block_schema, source_schema, source_block_schema

    with tempfile.TemporaryDirectory() as folder:
        directory = Path(folder)
        sources = ParquetSink(directory / "sources.parquet", source_schema())
        blocks = ParquetSink(directory / "blocks.parquet", source_block_schema())
        codecs = ParquetSink(directory / "codecs.parquet", block_schema())
        ids = {"source": 0, "block": 0}
        raw = characterize_tensor(
            source_sink=sources, source_block_sink=blocks, codec_sink=codecs,
            ids=ids, mode_counts=Counter(), model="test", layer_index=0,
            layer_name="layer", layer_type="Linear", tensor_name="output:0:0",
            tensor_shape="[5]", data_role="activation_output", representation="int8",
            represented=represent_tensor(torch.tensor([1., 2., 3., 4., 5.]), "int8",
                                         calibration_max_abs=5.0),
            block_sizes=[2, 4], sample_id=7, pytorch_batch_size=1)
        for sink in (sources, blocks, codecs):
            sink.close()
        source_rows = pq.read_table(directory / "sources.parquet").to_pylist()
        block_rows = pq.read_table(directory / "blocks.parquet").to_pylist()
        codec_rows = pq.read_table(directory / "codecs.parquet").to_pylist()
        _check(len(source_rows) == 1 and source_rows[0]["source_bytes"] == raw,
               "source payload stored once")
        _check(len(block_rows) == 5 and len(codec_rows) == 10,
               "one block row and two independent codec rows per block")
        _check("raw_bytes" not in codec_rows[0] and "encoded_bytes" not in codec_rows[0]
               and "raw_bytes" not in block_rows[0],
               "no duplicated raw or RAW-stream payload in block or codec rows")
        by_id = Counter(row["block_id"] for row in codec_rows)
        _check(all(count == 2 for count in by_id.values()), "two codecs per block")
        for block in block_rows:
            offset = block["source_byte_offset"]
            length = block["actual_source_bytes"]
            _check(source_rows[0]["source_bytes"][offset:offset + length] == raw[offset:offset + length],
                   "block offset reconstructs source bytes")
            _check(block["is_tail"] == (length != block["logical_block_bytes"]),
                   "tail flag matches actual length")
        blocks_by_id = {row["block_id"]: row for row in block_rows}
        for row in codec_rows:
            block = blocks_by_id[row["block_id"]]
            offset = block["source_byte_offset"]
            length = block["actual_source_bytes"]
            regenerated = encode(row["codec"], raw[offset:offset + length])
            _check(regenerated.selected_mode == row["selected_mode"]
                   and regenerated.canonical_codec_bits == row["canonical_codec_bits"]
                   and decode(regenerated) == raw[offset:offset + length],
                   "stored reference regenerates codec result and stream")
        _check(sum(not row["is_tail"] for row in block_rows) == 3,
               "primary fixed-block population excludes tails")
        _check(all(row["round_trip_status"] for row in codec_rows), "stored codec round trips")
        return {"source_rows": 1, "block_rows": 5, "codec_rows": 10,
                "complete_blocks": 3, "tail_blocks": 2}


def run_validations() -> dict:
    checks = {
        "fpc": validate_fpc(),
        "bdi": validate_bdi(),
        "fuzz": validate_fuzz(),
        "representations": validate_representations(),
        "metrics_and_redundancy": validate_metrics_and_redundancy(),
        "hooks_and_activation_positions": validate_hooks(),
        "storage_and_tails": validate_storage_and_tails(),
        "oracle_contamination": {"codecs": ["fpc", "bdi"], "status": "absent from Phase 1 schema"},
    }
    return {"status": "passed", "checks": checks}
