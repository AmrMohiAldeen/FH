"""Stream one represented tensor into normalized Phase 1 Parquet tables."""

from __future__ import annotations

from collections import Counter

from .codecs import decode, encode
from .phase1_metrics import structural_metrics


def characterize_tensor(*, source_sink, source_block_sink, codec_sink, ids: dict[str, int],
                        mode_counts: Counter, model: str, layer_index: int, layer_name: str,
                        layer_type: str, tensor_name: str, tensor_shape: str, data_role: str,
                        representation: str, represented, block_sizes: list[int],
                        sample_id: int | None, pytorch_batch_size: int | None) -> bytes:
    raw_all = represented.bytes
    source_id = ids["source"]
    ids["source"] += 1
    source_sink.write_one({
        "source_id": source_id, "model": model, "layer_index": layer_index,
        "layer_name": layer_name, "layer_type": layer_type, "tensor_name": tensor_name,
        "tensor_shape": tensor_shape, "data_role": data_role, "representation": representation,
        "sample_id": sample_id, "pytorch_batch_size": pytorch_batch_size,
        "source_bytes": raw_all, "quantization_scale_factor": represented.scale_factor,
        "quantization_scale": represented.delta, "quantization_zero_point": represented.zero_point,
        "quantization_policy": represented.policy, "quantization_rounding": represented.rounding,
        "quantization_clamp_min": represented.clamp_min,
        "quantization_clamp_max": represented.clamp_max,
    })
    blocks: list[dict] = []
    codecs: list[dict] = []
    for block_size in block_sizes:
        for block_index, offset in enumerate(range(0, len(raw_all), block_size)):
            raw = raw_all[offset:offset + block_size]
            block_id = ids["block"]
            ids["block"] += 1
            blocks.append({
                "block_id": block_id, "source_id": source_id,
                "logical_block_bytes": block_size, "block_index": block_index,
                "source_byte_offset": offset, "actual_source_bytes": len(raw),
                "is_tail": len(raw) != block_size,
                "block_class": "micro" if block_size <= 8 else "architectural",
                **structural_metrics(raw, representation),
            })
            for codec in ("fpc", "bdi"):
                encoded = encode(codec, raw)
                if decode(encoded) != raw:
                    raise AssertionError(
                        f"round trip failed model={model} role={data_role} layer={layer_name} "
                        f"tensor={tensor_name} sample={sample_id} representation={representation} "
                        f"block_size={block_size} block_index={block_index} codec={codec} "
                        f"mode={encoded.selected_mode}"
                    )
                details = encoded.details
                mode_counts[(codec, encoded.selected_mode)] += 1
                codecs.append({
                    "block_id": block_id, "codec": codec, "selected_mode": encoded.selected_mode,
                    "payload_bits": encoded.payload_bits, "metadata_bits": encoded.metadata_bits,
                    "mode_or_prefix_bits": encoded.mode_or_prefix_bits,
                    "base_selector_bits": encoded.base_selector_bits,
                    "framing_bits": encoded.framing_bits,
                    "alignment_padding_bits": encoded.alignment_padding_bits,
                    "canonical_codec_bits": encoded.canonical_codec_bits,
                    "canonical_codec_bytes": encoded.canonical_codec_bytes,
                    "serialization_wrapper_bits": encoded.serialization_wrapper_bits,
                    "serialized_stream_bits": encoded.serialized_stream_bits,
                    "serialized_stream_bytes": encoded.serialized_stream_bytes,
                    "total_encoded_bits": encoded.total_encoded_bits,
                    "total_encoded_bytes": encoded.total_encoded_bytes,
                    "compression_ratio": len(raw) / encoded.canonical_codec_bytes,
                    "bytes_saved": len(raw) - encoded.canonical_codec_bytes,
                    "percentage_saved": 100.0 * (1 - encoded.canonical_codec_bytes / len(raw)),
                    "is_size_beneficial": encoded.canonical_codec_bytes < len(raw),
                    "round_trip_status": True,
                    "fpc_word_pattern_eligible": len(raw) >= 4 and len(raw) % 4 == 0 if codec == "fpc" else None,
                    "explicit_base": hex(details["explicit_base"]) if details.get("explicit_base") is not None else None,
                    "delta_width": details.get("delta_width"),
                    "zero_base_selector_count": details.get("zero_base_selector_count"),
                    "explicit_base_selector_count": details.get("explicit_base_selector_count"),
                    **{f"pattern_{bits}_count": details.get(f"pattern_{bits}_count")
                       for bits in ("000", "001", "010", "011", "100", "101", "110", "111")},
                })
                if (encoded.payload_bits + encoded.mode_or_prefix_bits + encoded.base_selector_bits
                        + encoded.alignment_padding_bits != encoded.canonical_codec_bits):
                    raise AssertionError(f"canonical accounting mismatch block_id={block_id} codec={codec}")
            if len(blocks) >= 2048:
                source_block_sink.write(blocks)
                codec_sink.write(codecs)
                blocks.clear()
                codecs.clear()
    source_block_sink.write(blocks)
    codec_sink.write(codecs)
    return raw_all
