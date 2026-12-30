"""Cross-category aggregation helpers."""

from __future__ import annotations

from collections import defaultdict

from .analysis import _metrics


WEIGHT_FAMILY_KEYS = (
    "data_category", "model", "layer_family", "representation", "block_size", "codec",
)


def aggregate_weight_layer_families(layer_rows: list[dict]) -> list[dict]:
    groups: dict[tuple, dict] = defaultdict(lambda: {
        "valid_bytes": 0, "padded_bytes": 0, "compressed_bytes": 0,
        "element_count": 0, "tensor_count": 0, "fp32_zero": 0.0,
        "representation_zero": 0.0, "induced_zero": 0.0,
        "positive": 0.0, "negative": 0.0,
    })
    for row in layer_rows:
        key = tuple(row.get(name, "") for name in WEIGHT_FAMILY_KEYS)
        group = groups[key]
        elements = int(row["element_count"])
        group["valid_bytes"] += int(row["valid_bytes"])
        group["padded_bytes"] += int(row["padded_bytes"])
        group["compressed_bytes"] += int(row["compressed_bytes"])
        group["element_count"] += elements
        group["tensor_count"] += 1
        group["fp32_zero"] += float(row.get("fp32_zero_fraction", 0.0)) * elements
        group["representation_zero"] += float(row.get("representation_zero_fraction", 0.0)) * elements
        group["induced_zero"] += float(row.get("quantization_induced_zero_fraction", 0.0)) * elements
        group["positive"] += float(row.get("positive_fraction", 0.0)) * elements
        group["negative"] += float(row.get("negative_fraction", 0.0)) * elements

    rows = []
    for key, group in groups.items():
        context = dict(zip(WEIGHT_FAMILY_KEYS, key))
        elements = group["element_count"]
        compressed = group["compressed_bytes"]
        rows.append({
            **context,
            "tensor_role": "weight",
            "tensor_count": group["tensor_count"],
            "element_count": elements,
            **_metrics(group["valid_bytes"], group["padded_bytes"], compressed, elements),
            "bits_per_element": 8.0 * compressed / elements if elements else 0.0,
            "fp32_baseline_effective_ratio": elements * 4 / compressed if compressed else 0.0,
            "fp32_zero_fraction": group["fp32_zero"] / elements if elements else 0.0,
            "representation_zero_fraction": group["representation_zero"] / elements if elements else 0.0,
            "quantization_induced_zero_fraction": group["induced_zero"] / elements if elements else 0.0,
            "positive_fraction": group["positive"] / elements if elements else 0.0,
            "negative_fraction": group["negative"] / elements if elements else 0.0,
        })
    return rows

