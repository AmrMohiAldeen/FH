"""Deterministic synthetic tensors, measured with the real Phase-1 codecs.

No models, checkpoints, datasets, or inference are used by this generator.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from .codecs import decode, encode
from .phase1_io import (ParquetSink, block_schema, near_schema, redundancy_schema,
                        source_block_schema, source_schema, write_json)
from .phase1_metrics import DTYPES, ExactRedundancyAccumulator, TensorBytes, near_redundancy, structural_metrics

NOTICE = "PREVIEW USING SYNTHETIC DATA — NOT EXPERIMENTAL RESULTS"
DEFAULT_SEED = 20260928
WIDTHS = [2, 4, 8, 16, 32, 64, 128, 256, 512]


class SyntheticSink(ParquetSink):
    def __init__(self, path, schema):
        import pyarrow as pa
        schema = schema.append(pa.field("data_origin", pa.string())).append(pa.field("preview_notice", pa.string()))
        schema = schema.with_metadata({b"data_origin": b"synthetic", b"preview_notice": NOTICE.encode()})
        super().__init__(path, schema)

    def write(self, rows):
        super().write([{**row, "data_origin": "synthetic", "preview_notice": NOTICE} for row in rows])


def _tensor(rng, representation, layer, sample, model, length):
    """Ordered 64-byte regions create stable regions, changes, and rare RAW regions."""
    dtype = DTYPES[representation]
    chunks = []
    # Words are deliberate byte-pattern fixtures; they are not learned parameters.
    palette = [0, 5, 65, 4097, 0x12340000, 0x00120034, 0x12121212, 0x12345678]
    # Different fabricated layer mixtures make the preview heatmap useful.
    mixtures = [[0, 0, 0, 0, 1, 2, 3, 7],
                [3, 4, 6, 7, 7, 7, 2, 5],
                [0, 1, 1, 1, 2, 4, 5, 6]]
    for position in range((length + 63) // 64):
        kind = mixtures[layer][(position // 2 + model) % 8]
        if model == 1 and position % 5 == 0:
            kind = 7
        elif model == 2 and position % 7 == 0:
            kind = 0
        # Keep early locations fixed across inputs; later locations depend on input.
        if sample is not None and position >= 8:
            kind = (kind + sample * (1 + layer % 2)) % 8
        local = np.random.default_rng(12345 + model * 1000 + layer * 100 + position) if position < 8 else rng
        if kind == 0:
            chunk = bytes(64)
        elif kind == 1:
            chunk = (palette[(layer + model) % 7 + 1].to_bytes(8, "little")) * 8
        elif kind == 2:
            values = local.integers(-7, 8, size=64 // dtype.itemsize).astype(dtype)
            values[::3] = 0
            chunk = values.tobytes()
        elif kind == 3:
            chunk = b"".join(palette[i % 8].to_bytes(4, "little") for i in range(16))
        elif kind == 4:
            chunk = (np.arange(64 // dtype.itemsize) + 40 + layer * 3).astype(dtype).tobytes()
        elif kind == 5:
            # Adjacent near matches differ in one byte.
            chunk = bytearray(bytes([18 + model]) * 64)
            chunk[(position % 8) * 8] ^= 1
            chunk = bytes(chunk)
        elif kind == 6:
            values = local.normal(size=64 // dtype.itemsize)
            if representation != "fp32":
                values = values * (12 if layer == 0 else 60)
            chunk = values.astype(dtype).tobytes()
        else:
            chunk = local.integers(0, 256, size=64, dtype=np.uint8).tobytes()
            if representation == "fp32":
                chunk = local.normal(0, 1e5, size=16).astype(dtype).tobytes()
        chunks.append(chunk)
    return b"".join(chunks)[:length]


def generate_preview(output: Path, seed=DEFAULT_SEED, activation_samples=6, tensor_bytes=1024):
    output = Path(output).resolve()
    if "phase1" in {part.lower() for part in output.parts} or (output / "raw").exists():
        raise ValueError("Synthetic output must be separate from any real Phase-1 raw directory")
    manifest_path = output / "experiment_manifest.json"
    if manifest_path.exists() and not __import__("json").loads(manifest_path.read_text()).get("synthetic", False):
        raise ValueError("Refusing to replace a real experiment manifest")
    if activation_samples < 2 or tensor_bytes < 512:
        raise ValueError("Preview needs at least two samples and 512 bytes per tensor")
    raw_dir = output / "synthetic_raw"
    specs = {"tensor_sources": source_schema(), "source_blocks": source_block_schema(),
             "block_results": block_schema(), "activation_block_results": block_schema(),
             "redundancy_results": redundancy_schema(), "near_redundancy_results": near_schema()}
    sinks = {name: SyntheticSink(raw_dir / f"{name}.parquet", schema) for name, schema in specs.items()}
    rng = np.random.default_rng(seed)
    source_id = block_id = 0
    modes = Counter()

    @lru_cache(maxsize=32768)
    def measured(raw, representation):
        metric = structural_metrics(raw, representation)
        records = []
        for codec in ("fpc", "bdi"):
            e = encode(codec, raw)
            assert decode(e) == raw
            d = e.details
            row = {key: getattr(e, key) for key in (
                "codec", "selected_mode", "payload_bits", "metadata_bits", "mode_or_prefix_bits",
                "base_selector_bits", "framing_bits", "alignment_padding_bits", "canonical_codec_bits",
                "canonical_codec_bytes", "serialization_wrapper_bits", "serialized_stream_bits",
                "serialized_stream_bytes", "total_encoded_bits", "total_encoded_bytes")}
            row.update(compression_ratio=len(raw) / e.canonical_codec_bytes,
                       bytes_saved=len(raw) - e.canonical_codec_bytes,
                       percentage_saved=100 * (1 - e.canonical_codec_bytes / len(raw)),
                       is_size_beneficial=e.canonical_codec_bytes < len(raw), round_trip_status=True,
                       fpc_word_pattern_eligible=(len(raw) >= 4 and len(raw) % 4 == 0) if codec == "fpc" else None,
                       explicit_base=hex(d["explicit_base"]) if d.get("explicit_base") is not None else None)
            row.update({key: d.get(key) for key in ["delta_width", "zero_base_selector_count", "explicit_base_selector_count"]
                        + [f"pattern_{i:03b}_count" for i in range(8)]})
            records.append(row)
        return metric, records

    try:
        for model_i, model in enumerate(("synthetic_resnet", "synthetic_vgg", "synthetic_mobile")):
            for role in ("weight", "activation_output"):
                for representation in DTYPES:
                    exact = ExactRedundancyAccumulator(WIDTHS)
                    for layer_i, (layer, layer_type) in enumerate((("features.conv", "Conv2d"), ("classifier.fc", "Linear"), ("features.norm", "BatchNorm2d"))):
                        for sample in ([None] if role == "weight" else range(activation_samples)):
                            tensor_name = "weight" if role == "weight" else "output:0:0"
                            length = tensor_bytes + DTYPES[representation].itemsize * (1 + layer_i)
                            raw = _tensor(rng, representation, layer_i, sample, model_i, length)
                            sinks["tensor_sources"].write_one(dict(source_id=source_id, model=model,
                                layer_index=layer_i, layer_name=layer, layer_type=layer_type, tensor_name=tensor_name,
                                tensor_shape=str([length // DTYPES[representation].itemsize]), data_role=role,
                                representation=representation, sample_id=sample, pytorch_batch_size=1 if sample is not None else None,
                                source_bytes=raw, quantization_policy="synthetic byte-pattern fixtures; no accuracy claim"))
                            blocks, codecs = [], []
                            for width in WIDTHS:
                                for index, offset in enumerate(range(0, length, width)):
                                    part = raw[offset:offset + width]
                                    metric, encoded = measured(part, representation)
                                    blocks.append(dict(block_id=block_id, source_id=source_id, logical_block_bytes=width,
                                        block_index=index, source_byte_offset=offset, actual_source_bytes=len(part),
                                        is_tail=len(part) != width, block_class="micro" if width <= 8 else "architectural", **metric))
                                    for row in encoded:
                                        codecs.append(dict(block_id=block_id, **row))
                                        modes[(row["codec"], row["selected_mode"])] += 1
                                    block_id += 1
                            sinks["source_blocks"].write(blocks)
                            sinks["block_results" if role == "weight" else "activation_block_results"].write(codecs)
                            record = TensorBytes(model, layer_i, layer, tensor_name, role, representation, raw, sample)
                            exact.add(record)
                            sinks["redundancy_results"].write(exact.drain_tensor(record))
                            sinks["near_redundancy_results"].write(near_redundancy([record], WIDTHS, 64))
                            source_id += 1
                    sinks["redundancy_results"].write(exact.rows())
            print(f"Synthetic fixtures measured: {model}", flush=True)
    finally:
        for sink in sinks.values():
            sink.close()
    write_json(manifest_path, dict(status="complete", synthetic=True, data_origin="synthetic", preview_notice=NOTICE,
        seed=seed, schema_version="phase1-normalized-v2", oracle_results=False,
        config=dict(models=["synthetic_resnet", "synthetic_vgg", "synthetic_mobile"],
                    representations=list(DTYPES), block_sizes_bytes=WIDTHS, activation_samples=activation_samples,
                    tensor_bytes=tensor_bytes, primary_fixed_block_filter="is_tail == false"),
        row_counts={name: sink.rows for name, sink in sinks.items()},
        codec_mode_counts={f"{c}:{m}": n for (c, m), n in modes.items()},
        files={p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in raw_dir.glob("*.parquet")}))
    (raw_dir / "README_SYNTHETIC.txt").write_text(NOTICE + f"\nSeed: {seed}\nSynthetic tensors measured using real codecs; no DNN experiment was run.\n", encoding="utf-8")
    return manifest_path
