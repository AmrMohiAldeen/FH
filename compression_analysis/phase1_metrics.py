"""Block structural, exact-redundancy, and near-redundancy metrics."""

from __future__ import annotations

import hashlib
import math
import os
import sqlite3
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np


DTYPES = {
    "fp32": np.dtype("<f4"),
    "int32": np.dtype("<i4"),
    "int16": np.dtype("<i2"),
    "int8": np.dtype("i1"),
}


def _entropy(counts: np.ndarray) -> float:
    total = int(counts.sum())
    if not total:
        return 0.0
    probabilities = counts[counts > 0].astype(np.float64) / total
    return float(-(probabilities * np.log2(probabilities)).sum())


def _repeated_fraction(values: np.ndarray) -> float:
    if not values.size:
        return 0.0
    _, counts = np.unique(values, return_counts=True)
    return float(counts[counts > 1].sum() / values.size)


def _unit_fraction(raw: bytes, width: int) -> float | None:
    if not raw or len(raw) % width:
        return None
    dtype = np.dtype(f"V{width}")
    return _repeated_fraction(np.frombuffer(raw, dtype=dtype))


def structural_metrics(raw: bytes, representation: str) -> dict[str, object]:
    """Calculate metrics using source bytes only; no logical-block padding exists."""
    raw = bytes(raw)
    byte_values = np.frombuffer(raw, dtype=np.uint8)
    byte_counts = np.bincount(byte_values, minlength=256) if byte_values.size else np.zeros(256, dtype=np.int64)
    bit_ones = sum(int(byte).bit_count() for byte in raw)

    longest_zero = current_zero = zero_runs = 0
    in_zero_run = False
    for byte in raw:
        if byte == 0:
            current_zero += 1
            if not in_zero_run:
                zero_runs += 1
                in_zero_run = True
            longest_zero = max(longest_zero, current_zero)
        else:
            current_zero = 0
            in_zero_run = False

    result: dict[str, object] = {
        "unique_byte_count": int(np.count_nonzero(byte_counts)),
        "byte_entropy": _entropy(byte_counts),
        "bit_entropy": 0.0,
        "bit_one_fraction": bit_ones / (len(raw) * 8) if raw else 0.0,
        "longest_zero_byte_run": longest_zero,
        "zero_byte_run_count": zero_runs,
        "repeated_byte_fraction": _repeated_fraction(byte_values),
        "repeated_16bit_fraction": _unit_fraction(raw, 2),
        "repeated_32bit_fraction": _unit_fraction(raw, 4),
        "total_values": None,
        "exact_zero_count": None,
        "exact_zero_percentage": None,
        "nonzero_count": None,
        "nonzero_percentage": None,
        "unique_value_count": None,
        "fraction_signed_4bit": None,
        "fraction_signed_8bit": None,
        "fraction_signed_16bit": None,
        "minimum_value": None,
        "maximum_value": None,
        "dynamic_range": None,
        "delta_min": None,
        "delta_max": None,
        "delta_mean_abs": None,
        "fraction_delta_fits_int8": None,
        "fraction_delta_fits_int16": None,
        "fraction_delta_fits_int32": None,
    }
    p = result["bit_one_fraction"]
    if raw and p not in (0.0, 1.0):
        result["bit_entropy"] = float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))

    dtype = DTYPES[representation]
    if not raw or len(raw) % dtype.itemsize:
        return result
    values = np.frombuffer(raw, dtype=dtype)
    total = int(values.size)
    zeros = int(np.count_nonzero(values == 0))
    result.update({
        "total_values": total,
        "exact_zero_count": zeros,
        "exact_zero_percentage": 100.0 * zeros / total if total else 0.0,
        "nonzero_count": total - zeros,
        "nonzero_percentage": 100.0 * (total - zeros) / total if total else 0.0,
        "unique_value_count": int(np.unique(values).size),
    })
    if not total:
        return result

    if representation != "fp32":
        wide = values.astype(np.int64)
        minimum = int(wide.min())
        maximum = int(wide.max())
        result.update({
            "fraction_signed_4bit": float(np.mean((wide >= -8) & (wide <= 7))),
            "fraction_signed_8bit": float(np.mean((wide >= -128) & (wide <= 127))),
            "fraction_signed_16bit": float(np.mean((wide >= -32768) & (wide <= 32767))),
            "minimum_value": float(minimum),
            "maximum_value": float(maximum),
            "dynamic_range": float(maximum - minimum),
        })
        if total >= 2:
            # Python integers prevent INT32 subtraction overflow.
            deltas = np.asarray([int(wide[i]) - int(wide[i - 1]) for i in range(1, total)], dtype=object)
            result.update({
                "delta_min": float(min(deltas)),
                "delta_max": float(max(deltas)),
                "delta_mean_abs": float(sum(abs(value) for value in deltas) / len(deltas)),
                "fraction_delta_fits_int8": float(sum(-128 <= value <= 127 for value in deltas) / len(deltas)),
                "fraction_delta_fits_int16": float(sum(-32768 <= value <= 32767 for value in deltas) / len(deltas)),
                "fraction_delta_fits_int32": float(sum(-(2**31) <= value <= 2**31 - 1 for value in deltas) / len(deltas)),
            })
    else:
        finite = np.isfinite(values)
        if finite.all():
            minimum = float(values.min())
            maximum = float(values.max())
            result.update({
                "minimum_value": minimum,
                "maximum_value": maximum,
                "dynamic_range": maximum - minimum,
            })
            if total >= 2:
                deltas = np.diff(values.astype(np.float64))
                if np.isfinite(deltas).all():
                    result.update({
                        "delta_min": float(deltas.min()),
                        "delta_max": float(deltas.max()),
                        "delta_mean_abs": float(np.abs(deltas).mean()),
                    })
    return result


@dataclass(frozen=True)
class TensorBytes:
    model: str
    layer_index: int
    layer_name: str
    tensor_name: str
    data_role: str
    representation: str
    raw: bytes
    sample_id: int | None = None


class _ExactCounter:
    def __init__(self) -> None:
        self.total_rows = 0
        self.total_bytes = 0
        self.all_zero_rows = 0
        self.constant_rows = 0
        self._buckets: dict[bytes, list[list[object]]] = defaultdict(list)
        self._unique_rows = 0
        self._unique_bytes = 0
        self._maximum_duplicate_count = 0
        self._database = None
        self._database_path = None

    def _spill(self) -> None:
        with tempfile.NamedTemporaryFile(prefix="phase1_exact_", suffix=".sqlite", delete=False) as handle:
            self._database_path = handle.name
        self._database = sqlite3.connect(self._database_path)
        self._database.execute("CREATE TABLE rows (digest BLOB, raw BLOB, count INTEGER, PRIMARY KEY (digest, raw)) WITHOUT ROWID")
        self._database.executemany(
            "INSERT INTO rows VALUES (?, ?, ?)",
            ((digest, entry[0], entry[1]) for digest, bucket in self._buckets.items() for entry in bucket),
        )
        self._buckets.clear()

    def _close_spill(self) -> None:
        if self._database is not None:
            self._database.close()
            self._database = None
        if self._database_path is not None:
            try:
                os.unlink(self._database_path)
            except FileNotFoundError:
                pass
            self._database_path = None

    def add(self, row: bytes) -> None:
        self.total_rows += 1
        self.total_bytes += len(row)
        if not any(row):
            self.all_zero_rows += 1
        if row and row == row[:1] * len(row):
            self.constant_rows += 1
        digest = hashlib.sha256(len(row).to_bytes(4, "little") + row).digest()
        if self._database is not None:
            for candidate, count in self._database.execute("SELECT raw, count FROM rows WHERE digest=?", (digest,)):
                if candidate == row:  # byte-for-byte verification after hash candidacy
                    new_count = count + 1
                    self._database.execute("UPDATE rows SET count=? WHERE digest=? AND raw=?", (new_count, digest, row))
                    self._maximum_duplicate_count = max(self._maximum_duplicate_count, new_count)
                    return
            self._database.execute("INSERT INTO rows VALUES (?, ?, 1)", (digest, row))
        else:
            for entry in self._buckets[digest]:
                if entry[0] == row:  # byte-for-byte verification after strong-hash candidacy
                    entry[1] = int(entry[1]) + 1
                    self._maximum_duplicate_count = max(self._maximum_duplicate_count, int(entry[1]))
                    return
            self._buckets[digest].append([row, 1])
        self._unique_rows += 1
        self._unique_bytes += len(row)
        self._maximum_duplicate_count = max(self._maximum_duplicate_count, 1)
        if self._database is None and self._unique_rows >= 10000:
            self._spill()

    def metrics(self) -> dict[str, object]:
        self._close_spill()
        unique_rows = self._unique_rows
        unique_bytes = self._unique_bytes
        return {
            "total_rows": self.total_rows,
            "all_zero_rows": self.all_zero_rows,
            "constant_rows": self.constant_rows,
            "unique_rows": unique_rows,
            "duplicate_rows": self.total_rows - unique_rows,
            "duplicate_row_percentage": 100.0 * (self.total_rows - unique_rows) / self.total_rows if self.total_rows else 0.0,
            "maximum_duplicate_count": self._maximum_duplicate_count,
            "unique_bytes_after_exact_dedup": unique_bytes,
            "potential_bytes_saved_by_exact_dedup": self.total_bytes - unique_bytes,
            "hash_algorithm": "SHA-256 with byte-for-byte verification",
        }

    def __del__(self) -> None:
        self._close_spill()


class ExactRedundancyAccumulator:
    """Consume represented tensors one at a time, keeping exact scope counters."""

    def __init__(self, widths: list[int]) -> None:
        self.widths = widths
        self.counters: dict[tuple[int, str, str], _ExactCounter] = {}
        self.exemplar: TensorBytes | None = None

    def add(self, record: TensorBytes) -> None:
        if self.exemplar is None:
            self.exemplar = record
        scope_keys = (
            ("within_tensor", f"{record.layer_name}/{record.tensor_name}/sample={record.sample_id}"),
            ("within_layer", record.layer_name),
            ("across_layers_within_model", record.model),
        )
        for width in self.widths:
            for offset in range(0, len(record.raw), width):
                block = record.raw[offset:offset + width]
                for scope, scope_name in scope_keys:
                    self.counters.setdefault((width, scope, scope_name), _ExactCounter()).add(block)

    def rows(self) -> list[dict[str, object]]:
        if self.exemplar is None:
            return []
        exemplar = self.exemplar
        return [{
            "model": exemplar.model, "data_role": exemplar.data_role,
            "representation": exemplar.representation, "row_width_bytes": width,
            "redundancy_scope": scope, "scope_name": scope_name, **counter.metrics(),
        } for (width, scope, scope_name), counter in sorted(self.counters.items())]

    def drain_tensor(self, record: TensorBytes) -> list[dict[str, object]]:
        """Emit completed within-tensor scopes immediately instead of retaining them."""
        scope_name = f"{record.layer_name}/{record.tensor_name}/sample={record.sample_id}"
        rows = []
        for width in self.widths:
            counter = self.counters.pop((width, "within_tensor", scope_name), None)
            if counter is not None:
                rows.append({
                    "model": record.model, "data_role": record.data_role,
                    "representation": record.representation, "row_width_bytes": width,
                    "redundancy_scope": "within_tensor", "scope_name": scope_name,
                    **counter.metrics(),
                })
        return rows


def exact_redundancy(records: list[TensorBytes], widths: list[int]) -> list[dict[str, object]]:
    accumulator = ExactRedundancyAccumulator(widths)
    for record in records:
        accumulator.add(record)
    return accumulator.rows()


def near_redundancy(
    records: list[TensorBytes], widths: list[int], max_pairs_per_tensor: int = 1024,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for record in records:
        for width in widths:
            block_count = (len(record.raw) + width - 1) // width
            pair_count = max(0, block_count - 1)
            stride = max(1, math.ceil(pair_count / max_pairs_per_tensor)) if max_pairs_per_tensor else max(1, pair_count)
            for left_index in range(0, pair_count, stride):
                left = record.raw[left_index * width:(left_index + 1) * width]
                right = record.raw[(left_index + 1) * width:(left_index + 2) * width]
                compared = min(len(left), len(right))
                if not compared:
                    continue
                differing = sum(a != b for a, b in zip(left[:compared], right[:compared])) + abs(len(left) - len(right))
                hamming = sum((a ^ b).bit_count() for a, b in zip(left[:compared], right[:compared]))
                hamming += 8 * abs(len(left) - len(right))
                bit_count = max(len(left), len(right)) * 8
                rows.append({
                    "model": record.model,
                    "layer_index": record.layer_index,
                    "layer_name": record.layer_name,
                    "tensor_name": record.tensor_name,
                    "data_role": record.data_role,
                    "representation": record.representation,
                    "sample_id": record.sample_id,
                    "row_width_bytes": width,
                    "comparison_method": "adjacent_rows_deterministic_stride",
                    "candidate_rule": f"adjacent row; stride={stride}; cap={max_pairs_per_tensor}",
                    "left_row_index": left_index,
                    "right_row_index": left_index + 1,
                    "left_source_byte_offset": left_index * width,
                    "right_source_byte_offset": (left_index + 1) * width,
                    "differing_byte_count": differing,
                    "bit_hamming_distance": hamming,
                    "normalized_bit_hamming_distance": hamming / bit_count if bit_count else 0.0,
                })
    return rows
