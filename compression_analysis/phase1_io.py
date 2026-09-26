"""Streaming Parquet and manifest helpers for Phase 1."""

from __future__ import annotations

import json
from pathlib import Path


def _pa():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Phase 1 requires pyarrow for lossless typed Parquet output; "
            "install compression_analysis/requirements.txt"
        ) from exc
    return pa, pq


def block_schema():
    pa, _ = _pa()
    text = ["codec", "selected_mode", "explicit_base"]
    i64 = [
        "block_id",
        "payload_bits", "metadata_bits", "mode_or_prefix_bits", "base_selector_bits",
        "framing_bits", "alignment_padding_bits", "canonical_codec_bits",
        "canonical_codec_bytes", "serialization_wrapper_bits", "serialized_stream_bits",
        "serialized_stream_bytes", "total_encoded_bits", "total_encoded_bytes", "bytes_saved",
        "zero_base_selector_count", "explicit_base_selector_count",
        "pattern_000_count", "pattern_001_count", "pattern_010_count", "pattern_011_count",
        "pattern_100_count", "pattern_101_count", "pattern_110_count", "pattern_111_count",
    ]
    i32 = ["delta_width"]
    floats = ["compression_ratio", "percentage_saved"]
    fields = [pa.field(name, pa.string()) for name in text]
    fields += [pa.field(name, pa.int64()) for name in i64]
    fields += [pa.field(name, pa.int32()) for name in i32]
    fields += [pa.field(name, pa.float64()) for name in floats]
    fields += [
        pa.field("is_size_beneficial", pa.bool_()),
        pa.field("round_trip_status", pa.bool_()),
        pa.field("fpc_word_pattern_eligible", pa.bool_()),
    ]
    return pa.schema(fields)


def source_schema():
    pa, _ = _pa()
    return pa.schema([
        pa.field("source_id", pa.int64()), pa.field("model", pa.string()),
        pa.field("layer_index", pa.int64()), pa.field("layer_name", pa.string()),
        pa.field("layer_type", pa.string()), pa.field("tensor_name", pa.string()),
        pa.field("tensor_shape", pa.string()), pa.field("data_role", pa.string()),
        pa.field("representation", pa.string()), pa.field("sample_id", pa.int64()),
        pa.field("pytorch_batch_size", pa.int32()), pa.field("source_bytes", pa.large_binary()),
        pa.field("quantization_scale_factor", pa.float64()),
        pa.field("quantization_scale", pa.float64()),
        pa.field("quantization_zero_point", pa.int64()),
        pa.field("quantization_policy", pa.string()),
        pa.field("quantization_rounding", pa.string()),
        pa.field("quantization_clamp_min", pa.int64()),
        pa.field("quantization_clamp_max", pa.int64()),
    ])


def source_block_schema():
    pa, _ = _pa()
    metrics_i64 = ["total_values", "exact_zero_count", "nonzero_count", "unique_value_count",
                   "unique_byte_count", "longest_zero_byte_run", "zero_byte_run_count"]
    metrics_float = ["exact_zero_percentage", "nonzero_percentage", "byte_entropy", "bit_entropy",
                     "bit_one_fraction", "repeated_byte_fraction", "repeated_16bit_fraction",
                     "repeated_32bit_fraction", "fraction_signed_4bit", "fraction_signed_8bit",
                     "fraction_signed_16bit", "minimum_value", "maximum_value", "dynamic_range",
                     "delta_min", "delta_max", "delta_mean_abs", "fraction_delta_fits_int8",
                     "fraction_delta_fits_int16", "fraction_delta_fits_int32"]
    return pa.schema([
        pa.field("block_id", pa.int64()), pa.field("source_id", pa.int64()),
        pa.field("logical_block_bytes", pa.int32()), pa.field("block_index", pa.int64()),
        pa.field("source_byte_offset", pa.int64()), pa.field("actual_source_bytes", pa.int32()),
        pa.field("is_tail", pa.bool_()), pa.field("block_class", pa.string()),
        *[pa.field(name, pa.int64()) for name in metrics_i64],
        *[pa.field(name, pa.float64()) for name in metrics_float],
    ])


def redundancy_schema():
    pa, _ = _pa()
    return pa.schema([
        pa.field("model", pa.string()), pa.field("data_role", pa.string()),
        pa.field("representation", pa.string()), pa.field("row_width_bytes", pa.int32()),
        pa.field("redundancy_scope", pa.string()), pa.field("scope_name", pa.string()),
        pa.field("total_rows", pa.int64()), pa.field("all_zero_rows", pa.int64()),
        pa.field("constant_rows", pa.int64()), pa.field("unique_rows", pa.int64()),
        pa.field("duplicate_rows", pa.int64()), pa.field("duplicate_row_percentage", pa.float64()),
        pa.field("maximum_duplicate_count", pa.int64()),
        pa.field("unique_bytes_after_exact_dedup", pa.int64()),
        pa.field("potential_bytes_saved_by_exact_dedup", pa.int64()),
        pa.field("hash_algorithm", pa.string()),
    ])


def near_schema():
    pa, _ = _pa()
    return pa.schema([
        pa.field("model", pa.string()), pa.field("layer_index", pa.int64()),
        pa.field("layer_name", pa.string()), pa.field("tensor_name", pa.string()),
        pa.field("data_role", pa.string()), pa.field("representation", pa.string()),
        pa.field("sample_id", pa.int64()), pa.field("row_width_bytes", pa.int32()),
        pa.field("comparison_method", pa.string()), pa.field("candidate_rule", pa.string()),
        pa.field("left_row_index", pa.int64()), pa.field("right_row_index", pa.int64()),
        pa.field("left_source_byte_offset", pa.int64()),
        pa.field("right_source_byte_offset", pa.int64()),
        pa.field("differing_byte_count", pa.int64()),
        pa.field("bit_hamming_distance", pa.int64()),
        pa.field("normalized_bit_hamming_distance", pa.float64()),
    ])


class ParquetSink:
    def __init__(self, path: Path, schema) -> None:
        pa, pq = _pa()
        self.pa = pa
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.schema = schema
        self.writer = pq.ParquetWriter(self.path, schema, compression="zstd")
        self.rows = 0
        self.closed = False
        self.pending: list[dict] = []
        self.pending_bytes = 0

    def write_one(self, row: dict) -> None:
        self.pending.append(row)
        self.pending_bytes += len(row.get("source_bytes", b""))
        if len(self.pending) >= 64 or self.pending_bytes >= 16 * 1024 * 1024:
            self.write(self.pending)
            self.pending.clear()
            self.pending_bytes = 0

    def write_buffered(self, rows: list[dict], batch_size: int = 4096) -> None:
        self.pending.extend(rows)
        if len(self.pending) >= batch_size:
            self.write(self.pending)
            self.pending.clear()

    def write(self, rows: list[dict]) -> None:
        if not rows:
            return
        table = self.pa.Table.from_pylist(rows, schema=self.schema)
        self.writer.write_table(table)
        self.rows += len(rows)

    def close(self) -> None:
        if not self.closed:
            self.write(self.pending)
            self.pending.clear()
            self.pending_bytes = 0
            self.writer.close()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
