"""Static, publication-friendly figures for the experiment."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .bridge import BDI_MODE_NAMES, FPC_PATTERN_NAMES, BlockResults
from .util import safe_name


COLORS = {"bdi": "#4472C4", "fpc": "#ED7D31", "best": "#70AD47"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".png"), dpi=180, bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    _plt().close(fig)


def plot_layer_dashboard(
    output_dir: Path,
    model: str,
    representation: str,
    layer_name: str,
    numeric_values: np.ndarray,
    byte_values: np.ndarray,
    result: BlockResults,
) -> None:
    plt = _plt()
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    fig.suptitle(f"{model} / {representation} / {layer_name}\n{result.block_size}-byte blocks", fontsize=13)

    values = numeric_values
    axes[0, 0].hist(values, bins=min(80, max(10, int(math.sqrt(max(values.size, 1))))), color="#5B9BD5")
    axes[0, 0].set_title("Numeric value distribution")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("Count (log)")

    byte_counts = np.bincount(byte_values, minlength=256)
    axes[0, 1].bar(np.arange(256), byte_counts, width=1.0, color="#A5A5A5")
    axes[0, 1].set_title("Stored byte values")
    axes[0, 1].set_xlabel("Byte value")
    axes[0, 1].set_yscale("symlog", linthresh=1)

    bins = np.arange(0.5, result.block_size + 1.5)
    axes[0, 2].hist(result.bdi_sizes, bins=bins, alpha=0.55, label="BDI", color=COLORS["bdi"])
    axes[0, 2].hist(result.fpc_sizes, bins=bins, alpha=0.55, label="FPC", color=COLORS["fpc"])
    axes[0, 2].hist(result.best_sizes, bins=bins, histtype="step", linewidth=2, label="Best", color=COLORS["best"])
    axes[0, 2].set_title("Returned bytes per block")
    axes[0, 2].set_xlabel("Estimated compressed bytes")
    axes[0, 2].legend()

    difference = result.bdi_sizes.astype(np.int16) - result.fpc_sizes.astype(np.int16)
    axes[1, 0].hist(difference, bins=np.arange(-result.block_size - 0.5, result.block_size + 1.5), color="#8064A2")
    axes[1, 0].axvline(0, color="black", linewidth=1)
    axes[1, 0].set_title("BDI − FPC bytes")
    axes[1, 0].set_xlabel("Negative means BDI is smaller")

    mode_counts = np.bincount(result.bdi_modes, minlength=len(BDI_MODE_NAMES))
    axes[1, 1].barh(BDI_MODE_NAMES, mode_counts, color=COLORS["bdi"])
    axes[1, 1].set_title("BDI winning formats")
    axes[1, 1].set_xlabel("Blocks")

    pattern_counts = result.fpc_pattern_counts.sum(axis=0, dtype=np.int64)
    axes[1, 2].bar(FPC_PATTERN_NAMES, pattern_counts, color=COLORS["fpc"])
    axes[1, 2].set_title("FPC source-pattern categories")
    axes[1, 2].set_xlabel("Pattern tag")
    axes[1, 2].set_yscale("symlog", linthresh=1)

    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.25)
    fig.text(0.5, 0.01, "compression.c footprint estimates; BDI selector metadata is not included", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    base = output_dir / "plots" / "layers" / model / representation / safe_name(layer_name)
    _save(fig, base)


def plot_model_representation(
    output_dir: Path,
    model: str,
    representation: str,
    primary_block_size: int,
    layer_rows: list[dict],
    aggregates: dict,
) -> None:
    plt = _plt()
    aligned = aggregates[(model, representation, "layer-aligned", primary_block_size)]
    best_layer_rows = [row for row in layer_rows if row["codec"] == "best"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"{model} / {representation} compression summary", fontsize=15)

    x = np.arange(primary_block_size + 1)
    for codec in ("bdi", "fpc", "best"):
        mask = aligned.size_counts[codec] > 0
        axes[0, 0].step(x[mask], aligned.size_counts[codec][mask], where="mid", label=codec.upper(), color=COLORS[codec])
    axes[0, 0].set_title("Block compressed-size histogram")
    axes[0, 0].set_xlabel("Returned bytes")
    axes[0, 0].set_ylabel("Blocks")
    axes[0, 0].set_yscale("log")
    axes[0, 0].legend()

    layer_ratios = [row["physical_ratio"] for row in best_layer_rows]
    axes[0, 1].hist(layer_ratios, bins=min(30, max(5, len(layer_ratios))), color=COLORS["best"])
    axes[0, 1].set_title("Per-layer best-codec ratios")
    axes[0, 1].set_xlabel("Physical compression ratio")

    total_winners = aligned.winner_counts.sum()
    shares = aligned.winner_counts / total_winners * 100 if total_winners else aligned.winner_counts
    axes[0, 2].bar(("BDI", "FPC", "Tie"), shares, color=(COLORS["bdi"], COLORS["fpc"], "#A5A5A5"))
    axes[0, 2].set_title("Per-block winner share")
    axes[0, 2].set_ylabel("Percent")

    axes[1, 0].barh(BDI_MODE_NAMES, aligned.bdi_modes, color=COLORS["bdi"])
    axes[1, 0].set_title("BDI winning formats")

    axes[1, 1].bar(FPC_PATTERN_NAMES, aligned.fpc_patterns, color=COLORS["fpc"])
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_title("FPC pattern mix")

    block_sizes = sorted({key[3] for key in aggregates if key[:2] == (model, representation) and key[2] == "layer-aligned"})
    for layout, style in (("layer-aligned", "o-"), ("model-packed", "s--")):
        values = []
        available = []
        for block_size in block_sizes:
            aggregate = aggregates.get((model, representation, layout, block_size))
            if aggregate:
                available.append(block_size)
                values.append(aggregate.padded_bytes / aggregate.compressed["best"])
        if available:
            axes[1, 2].plot(available, values, style, label=layout)
    axes[1, 2].set_title("Block-size/layout sensitivity")
    axes[1, 2].set_xlabel("Block size (bytes)")
    axes[1, 2].set_ylabel("Best physical ratio")
    axes[1, 2].legend()

    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.25)
    fig.text(0.5, 0.01, "compression.c footprint estimates; BDI selector metadata is not included", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    base = output_dir / "plots" / "models" / model / f"{representation}_dashboard"
    _save(fig, base)

    # Layer-by-layer grouped bars, split into pages so labels remain readable.
    by_name: dict[str, dict[str, float]] = {}
    for row in layer_rows:
        by_name.setdefault(row["layer_name"], {})[row["codec"]] = row["physical_ratio"]
    names = list(by_name)
    page_size = 35
    for page, start in enumerate(range(0, len(names), page_size), 1):
        page_names = names[start : start + page_size]
        fig_height = max(6, len(page_names) * 0.3)
        fig2, ax = plt.subplots(figsize=(13, fig_height))
        y = np.arange(len(page_names))
        height = 0.24
        for offset, codec in zip((-height, 0, height), ("bdi", "fpc", "best")):
            ax.barh(y + offset, [by_name[name][codec] for name in page_names], height, label=codec.upper(), color=COLORS[codec])
        ax.set_yticks(y)
        ax.set_yticklabels(page_names, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("Physical compression ratio")
        ax.set_title(f"{model} / {representation}: layers {start + 1}–{start + len(page_names)}")
        ax.grid(axis="x", alpha=0.25)
        ax.legend()
        fig2.tight_layout()
        _save(fig2, output_dir / "plots" / "models" / model / f"{representation}_layers_{page:02d}")

    # Compact heatmap of all layer/codec ratios.
    matrix = np.array([[by_name[name][codec] for codec in ("bdi", "fpc", "best")] for name in names])
    fig3, ax = plt.subplots(figsize=(7, max(6, len(names) * 0.16)))
    image = ax.imshow(matrix, aspect="auto", cmap="viridis")
    ax.set_xticks(range(3), labels=("BDI", "FPC", "Best"))
    ax.set_yticks(range(len(names)), labels=names, fontsize=5)
    ax.set_title(f"{model} / {representation}: per-layer compression-ratio heatmap")
    fig3.colorbar(image, ax=ax, label="Physical ratio")
    fig3.tight_layout()
    _save(fig3, output_dir / "plots" / "models" / model / f"{representation}_layer_heatmap")


def plot_overviews(output_dir: Path, model_rows: list[dict], layer_rows: list[dict], aggregates: dict, primary_block_size: int) -> None:
    plt = _plt()
    primary = [
        row for row in model_rows
        if row["block_size"] == primary_block_size and row["layout"] == "layer-aligned"
    ]
    models = list(dict.fromkeys(row["model"] for row in primary))
    representations = list(dict.fromkeys(row["representation"] for row in primary))

    # Physical compression ratios and compressed sizes across every model.
    fig, axes = plt.subplots(len(representations), 1, figsize=(15, 4.5 * len(representations)), squeeze=False)
    for ax, representation in zip(axes.flat, representations):
        x = np.arange(len(models))
        width = 0.25
        for index, codec in enumerate(("bdi", "fpc", "best")):
            values = [next(row["physical_ratio"] for row in primary if row["model"] == model and row["representation"] == representation and row["codec"] == codec) for model in models]
            ax.bar(x + (index - 1) * width, values, width, label=codec.upper(), color=COLORS[codec])
        ax.set_xticks(x, models, rotation=25, ha="right")
        ax.set_ylabel("Physical compression ratio")
        ax.set_title(representation.upper())
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    fig.suptitle(f"BDI/FPC compression across CIPHER models ({primary_block_size}-byte layer-aligned blocks)", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, output_dir / "plots" / "overview" / "compression_ratios")

    fig2, axes2 = plt.subplots(len(representations), 1, figsize=(15, 4.5 * len(representations)), squeeze=False)
    for ax, representation in zip(axes2.flat, representations):
        x = np.arange(len(models))
        width = 0.25
        for index, codec in enumerate(("bdi", "fpc", "best")):
            values = [next(row["compressed_bytes"] for row in primary if row["model"] == model and row["representation"] == representation and row["codec"] == codec) / (1024 ** 2) for model in models]
            ax.bar(x + (index - 1) * width, values, width, label=codec.upper(), color=COLORS[codec])
        ax.set_xticks(x, models, rotation=25, ha="right")
        ax.set_ylabel("Estimated compressed MiB")
        ax.set_title(representation.upper())
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    fig2.suptitle("Estimated compressed footprint", fontsize=15)
    fig2.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig2, output_dir / "plots" / "overview" / "compressed_sizes")

    # Layer explanatory plots.
    layer_best = [row for row in layer_rows if row["block_size"] == primary_block_size and row["codec"] == "best"]
    fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5))
    for representation in representations:
        subset = [row for row in layer_best if row["representation"] == representation]
        axes3[0].scatter([row["element_count"] for row in subset], [row["physical_ratio"] for row in subset], s=10, alpha=0.45, label=representation.upper())
        axes3[1].scatter([row["numeric_zero_fraction"] for row in subset], [row["physical_ratio"] for row in subset], s=10, alpha=0.45, label=representation.upper())
    axes3[0].set_xscale("log")
    axes3[0].set_xlabel("Layer elements (log)")
    axes3[0].set_ylabel("Best physical ratio")
    axes3[0].set_title("Compression versus layer size")
    axes3[1].set_xlabel("Numeric zero fraction")
    axes3[1].set_ylabel("Best physical ratio")
    axes3[1].set_title("Compression versus sparsity")
    for ax in axes3:
        ax.grid(alpha=0.25)
        ax.legend()
    fig3.tight_layout()
    _save(fig3, output_dir / "plots" / "overview" / "layer_explanatory_scatter")

    # Global block histograms and winner shares by representation.
    fig4, axes4 = plt.subplots(len(representations), 2, figsize=(15, 4.5 * len(representations)), squeeze=False)
    for row_axes, representation in zip(axes4, representations):
        combined = {codec: np.zeros(primary_block_size + 1, dtype=np.int64) for codec in ("bdi", "fpc", "best")}
        winners = np.zeros(3, dtype=np.int64)
        for model in models:
            aggregate = aggregates[(model, representation, "layer-aligned", primary_block_size)]
            for codec in combined:
                combined[codec] += aggregate.size_counts[codec]
            winners += aggregate.winner_counts
        for codec in combined:
            mask = combined[codec] > 0
            row_axes[0].step(np.arange(primary_block_size + 1)[mask], combined[codec][mask], where="mid", label=codec.upper(), color=COLORS[codec])
        row_axes[0].set_yscale("log")
        row_axes[0].set_title(f"{representation.upper()} global block-size histogram")
        row_axes[0].set_xlabel("Returned bytes")
        row_axes[0].legend()
        shares = winners / winners.sum() * 100 if winners.sum() else winners
        row_axes[1].bar(("BDI", "FPC", "Tie"), shares, color=(COLORS["bdi"], COLORS["fpc"], "#A5A5A5"))
        row_axes[1].set_title(f"{representation.upper()} block winner share")
        row_axes[1].set_ylabel("Percent")
    fig4.tight_layout()
    _save(fig4, output_dir / "plots" / "overview" / "global_block_histograms")

    # Padding and layout effect distributions.
    fig5, axes5 = plt.subplots(1, 2, figsize=(14, 5))
    for representation in representations:
        subset = [row for row in layer_best if row["representation"] == representation]
        axes5[0].hist([row["padding_percent"] for row in subset], bins=30, alpha=0.5, label=representation.upper())
    axes5[0].set_title("Per-layer padding overhead")
    axes5[0].set_xlabel("Padding percent")
    axes5[0].set_ylabel("Layers")
    axes5[0].legend()
    packed = [row for row in model_rows if row["block_size"] == primary_block_size and row["codec"] == "best" and row["layout"] == "model-packed"]
    aligned_best = [row for row in primary if row["codec"] == "best"]
    labels, values = [], []
    for representation in representations:
        diffs = []
        for model in models:
            a = next(row["physical_ratio"] for row in aligned_best if row["model"] == model and row["representation"] == representation)
            matches = [row["physical_ratio"] for row in packed if row["model"] == model and row["representation"] == representation]
            if matches:
                diffs.append(matches[0] - a)
        if diffs:
            labels.append(representation.upper())
            values.append(diffs)
    if values:
        axes5[1].boxplot(values, tick_labels=labels)
        axes5[1].axhline(0, color="black", linewidth=1)
        axes5[1].set_title("Model-packed minus layer-aligned ratio")
        axes5[1].set_ylabel("Compression-ratio difference")
    else:
        axes5[1].text(0.5, 0.5, "Model-packed layout not selected", ha="center", va="center")
        axes5[1].set_axis_off()
    fig5.tight_layout()
    _save(fig5, output_dir / "plots" / "overview" / "padding_and_layout")


def plot_activation_overviews(
    output_dir: Path,
    activation_model_rows: list[dict],
    activation_module_rows: list[dict],
    activation_family_rows: list[dict],
    weight_model_rows: list[dict],
    accumulators: dict,
    primary_block_size: int,
) -> None:
    """Curated activation figures; never emits per-sample dashboards."""
    plt = _plt()
    model_primary = [row for row in activation_model_rows if row["block_size"] == primary_block_size]
    module_primary = [row for row in activation_module_rows if row["block_size"] == primary_block_size and row["codec"] == "best"]
    family_primary = [row for row in activation_family_rows if row["block_size"] == primary_block_size and row["codec"] == "best"]
    models = list(dict.fromkeys(row["model"] for row in model_primary))
    representations = list(dict.fromkeys(row["representation"] for row in model_primary))
    roles = ("input", "output")

    fig, axes = plt.subplots(3, 3, figsize=(20, 16))
    fig.suptitle("Runtime activation compression overview", fontsize=16)

    # Input versus output for the best codec.
    x = np.arange(len(models))
    width = 0.8 / max(1, len(representations) * 2)
    offset_index = 0
    for representation in representations:
        for role in roles:
            values = [next((row["physical_ratio"] for row in model_primary if row["model"] == model and row["representation"] == representation and row["tensor_role"] == role and row["codec"] == "best"), 0.0) for model in models]
            axes[0, 0].bar(x + (offset_index - (len(representations) * 2 - 1) / 2) * width, values, width, label=f"{representation.upper()} {role}")
            offset_index += 1
    axes[0, 0].set_xticks(x, models, rotation=30, ha="right")
    axes[0, 0].set_title("Activation input versus output")
    axes[0, 0].set_ylabel("Physical ratio")
    axes[0, 0].legend(fontsize=7)

    # BDI versus FPC versus best, pooled across model/role for each representation.
    for representation in representations:
        values = []
        for codec in ("bdi", "fpc", "best"):
            subset = [row["physical_ratio"] for row in model_primary if row["representation"] == representation and row["codec"] == codec]
            values.append(float(np.mean(subset)) if subset else 0.0)
        axes[0, 1].plot(("BDI", "FPC", "Best"), values, marker="o", label=representation.upper())
    axes[0, 1].set_title("Codec and precision comparison")
    axes[0, 1].set_ylabel("Mean model/role physical ratio")
    axes[0, 1].legend()

    # Weight versus activation footprint.
    weight_best = [row for row in weight_model_rows if row.get("block_size") == primary_block_size and row.get("layout") == "layer-aligned" and row.get("codec") == "best"]
    compare_labels, weight_values, input_values, output_values = [], [], [], []
    for model in models:
        for representation in representations:
            matches = [row for row in weight_best if row["model"] == model and row["representation"] == representation]
            if not matches:
                continue
            compare_labels.append(f"{model}\n{representation}")
            weight_values.append(matches[0]["physical_ratio"])
            input_values.append(next(row["physical_ratio"] for row in model_primary if row["model"] == model and row["representation"] == representation and row["tensor_role"] == "input" and row["codec"] == "best"))
            output_values.append(next(row["physical_ratio"] for row in model_primary if row["model"] == model and row["representation"] == representation and row["tensor_role"] == "output" and row["codec"] == "best"))
    if compare_labels:
        cx = np.arange(len(compare_labels))
        axes[0, 2].plot(cx, weight_values, "o-", label="weights")
        axes[0, 2].plot(cx, input_values, "s-", label="activation input")
        axes[0, 2].plot(cx, output_values, "^-", label="activation output")
        axes[0, 2].set_xticks(cx, compare_labels, rotation=45, ha="right", fontsize=6)
        axes[0, 2].legend()
    else:
        axes[0, 2].text(0.5, 0.5, "Weights not selected", ha="center", va="center")
    axes[0, 2].set_title("Weights versus activations")
    axes[0, 2].set_ylabel("Physical ratio")

    for representation in representations:
        subset = [row for row in module_primary if row["representation"] == representation]
        axes[1, 0].scatter([row["representation_zero_fraction"] for row in subset], [row["physical_ratio"] for row in subset], s=9, alpha=0.4, label=representation.upper())
        axes[1, 1].scatter([row["quantization_induced_zero_fraction"] for row in subset], [row["physical_ratio"] for row in subset], s=9, alpha=0.4, label=representation.upper())
        axes[1, 2].scatter([row["element_count"] for row in subset], [row["physical_ratio"] for row in subset], s=9, alpha=0.4, label=representation.upper())
    axes[1, 0].set_title("Compression versus exact zeros")
    axes[1, 0].set_xlabel("Representation zero fraction")
    axes[1, 1].set_title("Compression versus quantization-induced zeros")
    axes[1, 1].set_xlabel("Induced-zero fraction")
    axes[1, 2].set_title("Compression versus tensor size")
    axes[1, 2].set_xlabel("Cumulative elements")
    axes[1, 2].set_xscale("log")
    for ax in axes[1]:
        ax.set_ylabel("Physical ratio")
        ax.legend(fontsize=7)

    # Layer-family comparison.
    families = sorted({row["layer_family"] for row in family_primary})
    selected_rep = "int8" if "int8" in representations else representations[0]
    family_values = []
    for family in families:
        subset = [row["physical_ratio"] for row in family_primary if row["layer_family"] == family and row["representation"] == selected_rep]
        family_values.append(float(np.mean(subset)) if subset else 0.0)
    axes[2, 0].barh(families, family_values, color=COLORS["best"])
    axes[2, 0].set_title(f"Compression by layer family ({selected_rep.upper()})")
    axes[2, 0].set_xlabel("Mean physical ratio")

    for representation in representations:
        subset = [row["padding_percent"] for row in module_primary if row["representation"] == representation]
        axes[2, 1].hist(subset, bins=30, alpha=0.45, label=representation.upper())
    axes[2, 1].set_title("Activation tensor padding overhead")
    axes[2, 1].set_xlabel("Padding percent")
    axes[2, 1].set_ylabel("Module aggregates")
    axes[2, 1].legend()

    for representation in representations:
        sizes = sorted({row["block_size"] for row in activation_model_rows if row["representation"] == representation})
        values = []
        for block_size in sizes:
            subset = [row["physical_ratio"] for row in activation_model_rows if row["representation"] == representation and row["block_size"] == block_size and row["codec"] == "best"]
            values.append(float(np.mean(subset)) if subset else 0.0)
        axes[2, 2].plot(sizes, values, "o-", label=representation.upper())
    axes[2, 2].set_title("Block-size sensitivity")
    axes[2, 2].set_xlabel("Block size (bytes)")
    axes[2, 2].set_ylabel("Mean physical ratio")
    axes[2, 2].legend()

    for ax in axes.flat:
        ax.grid(alpha=0.22)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, output_dir / "plots" / "overview" / "activation_overview")

    # Explicit before/after comparison for activation modules.
    activation_families = {"activation_relu", "activation_gelu", "activation_silu"}
    paired = [row for row in module_primary if row["layer_family"] in activation_families and row["representation"] == selected_rep]
    pair_keys = list(dict.fromkeys((row["model"], row["module_name"]) for row in paired))
    if pair_keys:
        fig2, ax = plt.subplots(figsize=(14, max(5, len(pair_keys) * 0.25)))
        labels = [f"{model}:{module}" for model, module in pair_keys]
        before = [next((row["physical_ratio"] for row in paired if (row["model"], row["module_name"]) == key and row["tensor_role"] == "input"), np.nan) for key in pair_keys]
        after = [next((row["physical_ratio"] for row in paired if (row["model"], row["module_name"]) == key and row["tensor_role"] == "output"), np.nan) for key in pair_keys]
        y = np.arange(len(labels))
        ax.barh(y - 0.18, before, 0.36, label="before activation", color="#A5A5A5")
        ax.barh(y + 0.18, after, 0.36, label="after activation", color=COLORS["best"])
        ax.set_yticks(y, labels, fontsize=6)
        ax.invert_yaxis()
        ax.set_xlabel("Physical compression ratio")
        ax.set_title(f"Before versus after explicit activation modules ({selected_rep.upper()})")
        ax.legend()
        ax.grid(axis="x", alpha=0.25)
        fig2.tight_layout()
        _save(fig2, output_dir / "plots" / "overview" / "activation_before_after")

    # Model-level BDI modes, FPC patterns, and byte-value distributions.
    for model in models:
        for representation in representations:
            keys = [("model", model, role, representation, primary_block_size) for role in roles]
            if not all(key in accumulators for key in keys):
                continue
            fig3, axes3 = plt.subplots(2, 2, figsize=(15, 10))
            for role, key in zip(roles, keys):
                accumulator = accumulators[key]
                axes3[0, 0].plot(BDI_MODE_NAMES, accumulator.aggregate.bdi_modes, marker="o", label=role)
                axes3[0, 1].plot(FPC_PATTERN_NAMES, accumulator.aggregate.fpc_patterns, marker="o", label=role)
                axes3[1, 0].plot(np.arange(256), accumulator.byte_counts, label=role)
            axes3[0, 0].tick_params(axis="x", rotation=50)
            axes3[0, 0].set_title("BDI winning modes")
            axes3[0, 1].set_title("FPC pattern distribution")
            axes3[0, 1].set_yscale("log")
            axes3[1, 0].set_title("Stored byte-value distribution")
            axes3[1, 0].set_yscale("symlog", linthresh=1)
            axes3[1, 0].set_xlabel("Byte value")
            diff_x = np.arange(-primary_block_size, primary_block_size + 1)
            for role, key in zip(roles, keys):
                axes3[1, 1].plot(diff_x, accumulators[key].aggregate.difference_counts, label=role)
            axes3[1, 1].set_title("BDI − FPC byte difference")
            axes3[1, 1].set_xlabel("Bytes per block")
            for ax in axes3.flat:
                ax.legend()
                ax.grid(alpha=0.22)
            fig3.suptitle(f"{model} / {representation}: activation compression details")
            fig3.tight_layout(rect=(0, 0, 1, 0.96))
            _save(fig3, output_dir / "plots" / "activations" / model / f"{representation}_patterns")

            # Network-depth heatmap, output role by default, with input alongside it.
            subset = [row for row in module_primary if row["model"] == model and row["representation"] == representation]
            modules = sorted({(row["module_order"], row["module_name"]) for row in subset})
            matrix = np.full((len(modules), 2), np.nan)
            for row_index, (_, module_name) in enumerate(modules):
                for col, role in enumerate(roles):
                    values = [row["physical_ratio"] for row in subset if row["module_name"] == module_name and row["tensor_role"] == role]
                    if values:
                        matrix[row_index, col] = values[0]
            fig4, ax = plt.subplots(figsize=(7, max(6, len(modules) * 0.15)))
            image = ax.imshow(matrix, aspect="auto", cmap="viridis")
            ax.set_xticks((0, 1), ("input", "output"))
            ax.set_yticks(range(len(modules)), [name for _, name in modules], fontsize=5)
            ax.set_title(f"{model} / {representation}: activation ratio across depth")
            fig4.colorbar(image, ax=ax, label="Best physical ratio")
            fig4.tight_layout()
            _save(fig4, output_dir / "plots" / "activations" / model / f"{representation}_depth_heatmap")
