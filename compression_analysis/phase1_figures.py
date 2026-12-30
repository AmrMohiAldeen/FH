"""Research figures drawn from the same queries in real and preview modes."""
from __future__ import annotations

from pathlib import Path
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .phase1_analysis import columns, literal
from .phase1_preview import NOTICE

COLORS = ["#167d9a", "#e29338", "#704fa3", "#b54864", "#529477"]
CODEC_COLORS = {"fpc": COLORS[0], "bdi": COLORS[1]}


def make_figures(analysis, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    db = analysis
    matrix = db.frame("SELECT DISTINCT model,data_role,representation,logical_block_bytes FROM blocks ORDER BY ALL")
    models = sorted(matrix.model.unique())
    model = models[0]
    rep = "int8" if "int8" in set(matrix.representation) else matrix.representation.iloc[0]
    role = "weight" if "weight" in set(matrix.data_role) else matrix.data_role.iloc[0]
    # Choose an available joint context, not independent dimensions that may not coexist.
    possible = matrix[(matrix.model == model) & (matrix.representation == rep) & (matrix.data_role == role)]
    if possible.empty:
        model, role, rep, _ = matrix.iloc[0]
        possible = matrix[(matrix.model == model) & (matrix.representation == rep) & (matrix.data_role == role)]
    width = 64 if 64 in set(possible.logical_block_bytes) else int(possible.logical_block_bytes.iloc[0])
    focus = f"model={literal(model)} AND representation={literal(rep)} AND data_role={literal(role)}"
    focus_width = focus + f" AND logical_block_bytes={width}"
    context = f"{model} · {role} · {rep.upper()} · {width} B · {analysis.size_basis} bytes"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 11, "axes.labelsize": 9,
                         "figure.facecolor": "#ffffff", "axes.prop_cycle": plt.cycler(color=COLORS)})
    figures = {}

    def save(name, fig, title, caption):
        fig.tight_layout(rect=(.015, .13, .985, .81), pad=2.0, w_pad=4.5)
        fig.suptitle(title, x=.06, ha="left", y=.985, fontweight="bold", fontsize=15, color="#122d40")
        fig.text(.06, .895, textwrap.fill(caption, width=125), va="top", fontsize=8, color="#506779")
        label = NOTICE if analysis.synthetic else "EXPERIMENTAL PHASE-1 DATA · " + analysis.size_basis.upper() + " SIZE BASIS"
        fig.text(.5, .025, label, ha="center", fontsize=9, fontweight="bold", color="#793815" if analysis.synthetic else "#167d9a",
                 bbox=dict(facecolor="#fff0dd" if analysis.synthetic else "#e5f3f5", edgecolor="none", pad=8))
        path = output / f"{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Title": title, "Description": label + " | " + caption})
        plt.close(fig)
        figures[name] = dict(path=path, title=title, caption=caption)

    def no_data(name, title, message):
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.axis("off")
        ax.text(.5, .5, message, ha="center", va="center", wrap=True, transform=ax.transAxes)
        save(name, fig, title, "Unavailable metrics are not replaced with estimates.")

    def heat(ax, values, xlabels, ylabels, *, cmap="YlGnBu", vmin=None, vmax=None, label=""):
        if values.size == 0:
            ax.axis("off")
            ax.text(.5, .5, "No supported observations", ha="center", transform=ax.transAxes)
            return
        im = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(xlabels)), xlabels, rotation=45, ha="right")
        ax.set_yticks(range(len(ylabels)), ylabels)
        plt.colorbar(im, ax=ax, fraction=.04, pad=.03, label=label)

    df = db.frame(f"SELECT codec,representation,round(expansion_factor/.05)*.05 AS bin,count(*) AS n FROM blocks WHERE logical_block_bytes={width} GROUP BY ALL ORDER BY bin")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for codec, part in df.groupby("codec"):
        bins = part.groupby("bin").n.sum()
        axes[0].plot(bins.index, bins / bins.sum(), label=codec.upper(), color=CODEC_COLORS.get(codec))
    axes[0].axvline(1, color="#a5afb7", linestyle="--")
    axes[0].set(xlabel="Encoded bytes / raw bytes (0.05 bins)", ylabel="Fraction of codec's blocks", title="Block size distribution")
    axes[0].legend()
    df = db.frame(f"SELECT codec,data_role,sum(raw_bytes)::DOUBLE/sum(encoded_bytes) AS ratio FROM model_summary WHERE logical_block_bytes={width} GROUP BY ALL ORDER BY ALL")
    labels = [f"{r.codec.upper()}\n{r.data_role}" for r in df.itertuples()]
    axes[1].bar(range(len(df)), df.ratio, color=[CODEC_COLORS.get(c) for c in df.codec])
    axes[1].set_xticks(range(len(df)), labels, rotation=35, ha="right")
    axes[1].axhline(1, color="#a5afb7", linestyle="--")
    axes[1].set(ylabel="Σ raw bytes / Σ encoded bytes", title="Byte-weighted aggregate ratio")
    save("overall", fig, "Overall compression behavior", f"All available models and representations at {width} B. One ratio per codec and role; representations are pooled for illustration.")

    roles = sorted(matrix[matrix.model == model].data_role.unique())[:3]
    fig, axes = plt.subplots(1, len(roles), figsize=(11, 5), squeeze=False)
    selected_widths = sorted(set(possible.logical_block_bytes), key=lambda v: (abs(v - width), v))[:2]
    for ax, data_role in zip(axes[0], roles):
        for block_width in selected_widths:
            df = db.frame(f"SELECT codec,encoded_bytes,count(*) AS n FROM blocks WHERE model={literal(model)} AND representation={literal(rep)} AND data_role={literal(data_role)} AND logical_block_bytes={block_width} GROUP BY ALL ORDER BY encoded_bytes")
            for codec, part in df.groupby("codec"):
                x, y = part.encoded_bytes.to_numpy(), part.n.cumsum() / part.n.sum()
                ax.step(np.r_[0, x], np.r_[0, y], where="post", label=f"{codec.upper()} · {block_width} B", color=CODEC_COLORS.get(codec), linestyle="-" if block_width == selected_widths[0] else "--")
        ax.set(title=data_role, xlabel="Physical encoded capacity (bytes)", ylabel="Fraction of blocks fitting", ylim=(0, 1.02))
        ax.legend(fontsize=7)
        ax.axhline(.99, color="#a5afb7", linestyle="--", linewidth=.7)
    save("cdf", fig, "Physical capacity: how many blocks fit?", f"{model} · {rep.upper()}. Exact empirical CDFs; equal weight per block. Dashed line = 99%.")

    trend = db.frame(f"SELECT codec,logical_block_bytes,sum(raw_bytes)::DOUBLE/sum(encoded_bytes) AS ratio,sum(metadata_bytes)/sum(raw_bytes) AS overhead, sum(block_count*fraction_larger)/sum(block_count) AS expands FROM model_summary WHERE {focus} GROUP BY ALL ORDER BY logical_block_bytes")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for codec, part in trend.groupby("codec"):
        axes[0].plot(part.logical_block_bytes, part.ratio, marker="o", label=codec.upper(), color=CODEC_COLORS.get(codec))
        axes[1].plot(part.logical_block_bytes, part.overhead * 100, marker="o", label=codec.upper(), color=CODEC_COLORS.get(codec))
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Logical block bytes")
        ax.legend()
    axes[0].set_ylabel("Aggregate compression ratio")
    axes[0].axhline(1, color="#a5afb7", linestyle="--")
    axes[1].set_ylabel("Canonical metadata / raw bytes (%)")
    save("block_size", fig, "Block width changes both compression and overhead", context.replace(f" · {width} B", " · all widths") + ". Wrapper bytes are a separate accounting component.")

    tail = db.frame(f"SELECT codec,logical_block_bytes,encoded_bytes_P95 AS p95,encoded_bytes_P99 AS p99,encoded_bytes_P99_9 AS p999,encoded_bytes_MAX AS maximum FROM model_summary WHERE {focus} ORDER BY logical_block_bytes")
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4))
    for ax, codec in zip(axes[:2], ("fpc", "bdi")):
        part = tail[tail.codec == codec]
        for col, label, style, marker in [("maximum", "MAX", "-", "s"), ("p999", "P99.9", ":", "x"), ("p99", "P99", "--", "o"), ("p95", "P95", "-.", "+")]:
            ax.plot(part.logical_block_bytes, part[col] / part.logical_block_bytes, marker=marker, linestyle=style, label=label, linewidth=2.4 if col == "maximum" else 1.3, markerfacecolor="none")
        ax.set_xscale("log", base=2)
        ax.set(title=codec.upper(), xlabel="Logical block bytes", ylabel="Encoded percentile / logical bytes")
        ax.axhline(1, color="#a5afb7", linestyle="--")
        ax.legend()
    gap_width = int(db.db.execute(f"SELECT logical_block_bytes FROM layer_summary WHERE {focus} GROUP BY logical_block_bytes ORDER BY sum(encoded_bytes_MAX-encoded_bytes_P99) DESC,logical_block_bytes LIMIT 1").fetchone()[0])
    gaps = db.frame(f"SELECT layer_name,codec,block_count,encoded_bytes_MAX-encoded_bytes_P99 AS gap FROM layer_summary WHERE {focus} AND logical_block_bytes={gap_width} ORDER BY gap DESC,layer_name,codec LIMIT 12")
    labels = [f"{r.layer_name} / {r.codec.upper()} (n={r.block_count})" for r in gaps.itertuples()]
    axes[2].barh(labels, gaps.gap, color=COLORS[3])
    axes[2].plot(gaps.gap, range(len(gaps)), "o", color=COLORS[3])
    axes[2].set(title=f"MAX − P99 at {gap_width} B", xlabel="Observed size gap (bytes)")
    axes[2].tick_params(axis="y", labelsize=7)
    if not gaps.empty and float(gaps.gap.max()) == 0:
        axes[2].set_xlim(0, 1)
        axes[2].text(.5, .95, "No observed gap", ha="center", transform=axes[2].transAxes, fontsize=8)
    save("tails", fig, "Average behavior does not describe the tail", context.replace(f" · {width} B", " · all widths") + f". Right: width with largest summed layer gaps ({gap_width} B); labels give n. Continuous quantiles; MAX is observed.")

    displayed_layers = db.frame(f"SELECT layer_name,sum(raw_bytes) AS size FROM layer_summary WHERE {focus_width} GROUP BY ALL ORDER BY size DESC,layer_name LIMIT 18").layer_name.tolist()
    layer_filter = 'layer_name IN (' + ','.join(literal(n) for n in displayed_layers) + ')'
    layer = db.frame(f"SELECT layer_name,layer_type,codec,sum(encoded_bytes)/sum(raw_bytes) AS fraction,sqrt(sum(block_count*within_group_variance)/sum(block_count))/{width} AS std FROM layer_summary WHERE {focus_width} AND {layer_filter} GROUP BY ALL ORDER BY layer_name,codec")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, col, title in zip(axes, ["fraction", "std"], ["Mean size fraction", "Within-layer standard deviation / width"]):
        pivot = layer.pivot(index="layer_name", columns="codec", values=col)
        values = pivot.to_numpy(dtype=float)
        scale = max(1.1 if col == 'fraction' else .5, float(np.nanmax(values)))
        heat(ax, values, [c.upper() for c in pivot.columns], list(pivot.index), vmin=0, vmax=scale, label=title)
    save("layers", fig, "Layers can differ in level and variability", context + ". Up to 18 layers by raw bytes; each cell is one layer/codec configuration.")

    repdata = db.frame(f"SELECT representation,codec,sum(raw_bytes)::DOUBLE/sum(encoded_bytes) AS ratio FROM model_summary WHERE logical_block_bytes={width} AND data_role={literal(role)} GROUP BY ALL ORDER BY representation,codec")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    pivot = repdata.pivot(index="representation", columns="codec", values="ratio")
    pivot.plot.bar(ax=ax, color=[CODEC_COLORS.get(c) for c in pivot.columns], rot=0)
    ax.set(xlabel="Stored representation", ylabel="Aggregate compression ratio (own representation)")
    ax.axhline(1, color="#a5afb7", linestyle="--")
    save("representations", fig, "Representation comparison", f"All models · {role} · {width} B. Denominator is each representation's own raw bytes; no accuracy comparison.")

    compare = db.frame(f"SELECT layer_name,sum(paired_blocks*fraction_FPC_smaller)/sum(paired_blocks) AS fpc,sum(paired_blocks*fraction_BDI_smaller)/sum(paired_blocks) AS bdi,sum(paired_blocks*fraction_tied)/sum(paired_blocks) AS tie FROM codec_comparison WHERE {focus_width} GROUP BY ALL ORDER BY layer_name")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    bottom = np.zeros(len(compare))
    for name, label, color in [("fpc", "FPC smaller", COLORS[0]), ("bdi", "BDI smaller", COLORS[1]), ("tie", "Tied", "#b7c3ca")]:
        axes[0].barh(compare.layer_name, compare[name], left=bottom, label=label, color=color)
        bottom += compare[name].to_numpy()
    axes[0].set_xlabel("Fraction of matched blocks")
    axes[0].legend(fontsize=7)
    delta = db.frame(f"SELECT bdi_minus_fpc_bytes,count(*) AS n FROM codec_pairs WHERE {focus_width} GROUP BY ALL ORDER BY bdi_minus_fpc_bytes")
    axes[1].bar(delta.bdi_minus_fpc_bytes, delta.n / max(delta.n.sum(), 1), width=1)
    axes[1].axvline(0, color="#a5afb7", linestyle="--")
    axes[1].set(xlabel="BDI − FPC encoded bytes", ylabel="Fraction of matched blocks")
    save("codec_comparison", fig, "FPC and BDI compared on the same source blocks", context + ". Positive difference favors FPC; no combined or oracle codec is constructed.")

    if "counting_unit" in columns(db.db, "codec_mode_summary"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.8))
        for ax, codec, unit, modes in [(axes[0], "bdi", "blocks", ["ZERO", "REPEATED_VALUE", "BASE8_DELTA1", "BASE8_DELTA2", "BASE8_DELTA4", "BASE4_DELTA1", "BASE4_DELTA2", "BASE2_DELTA1", "RAW"]),
                                      (axes[1], "fpc", "compressed_words", [f"{i:03b}" for i in range(8)])]:
            mode = db.frame(f"SELECT layer_name,mode,sum(mode_count) AS n FROM codec_mode_summary WHERE {focus_width} AND {layer_filter} AND codec='{codec}' AND counting_unit='{unit}' GROUP BY ALL")
            pivot = mode.pivot(index="layer_name", columns="mode", values="n").reindex(columns=modes).fillna(0)
            values = pivot.to_numpy(dtype=float)
            denom = values.sum(axis=1, keepdims=True)
            heat(ax, np.divide(values, denom, out=np.full_like(values, np.nan), where=denom != 0), modes, list(pivot.index), vmin=0, vmax=1, label="Fraction")
            ax.set_title(codec.upper() + " · " + unit.replace("_", " "))
        save("modes", fig, "Codec choices and word patterns", context + ". Up to 18 layers by raw bytes. FPC RAW has no prefixes; absent word counts are blank.")
    else:
        no_data("modes", "Codec modes", "Codec mode counters were not emitted.")

    exp = db.frame(f"SELECT codec,logical_block_bytes,avg((encoded_bytes<raw_bytes)::INT) AS smaller,avg((encoded_bytes=raw_bytes)::INT) AS equal,avg((encoded_bytes>raw_bytes)::INT) AS larger FROM blocks WHERE {focus} GROUP BY ALL ORDER BY logical_block_bytes")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, codec in zip(axes, ["fpc", "bdi"]):
        part = exp[exp.codec == codec]
        bottom = np.zeros(len(part))
        for name, label, color in [("smaller", "Smaller", COLORS[0]), ("equal", "Equal", "#b7c3ca"), ("larger", "Expansion", COLORS[3])]:
            ax.bar(range(len(part)), part[name], bottom=bottom, color=color, label=label)
            bottom += part[name].to_numpy()
        ax.set_xticks(range(len(part)), part.logical_block_bytes)
        ax.set(title=codec.upper(), xlabel="Logical block bytes", ylabel="Fraction of blocks", ylim=(0, 1))
        ax.legend(fontsize=7)
    save("expansion", fig, "Expansion is visible, including micro blocks", context.replace(f" · {width} B", " · all widths") + ". Equal-sized blocks occupy the middle band.")

    redundant = db.frame(f"SELECT * FROM redundancy_summary WHERE model={literal(model)} AND representation={literal(rep)} AND data_role={literal(role)}") if db.db.execute("SELECT count(*) FROM redundancy_summary").fetchone()[0] else None
    if redundant is not None and not redundant.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        for scope, part in redundant.groupby("redundancy_scope"):
            agg = part.groupby("row_width_bytes")[["duplicate_rows", "total_rows", "potential_bytes_saved_by_exact_dedup", "unique_bytes_after_exact_dedup"]].sum()
            axes[0].plot(agg.index, 100 * agg.duplicate_rows / agg.total_rows, marker="o", label=scope.replace("across_layers_within_model", "model scope"))
            axes[1].plot(agg.index, agg.potential_bytes_saved_by_exact_dedup / (agg.potential_bytes_saved_by_exact_dedup + agg.unique_bytes_after_exact_dedup) * 100, marker="o", label=scope.replace("across_layers_within_model", "model scope"))
        for ax in axes:
            ax.set_xscale("log", base=2)
            ax.set_xlabel("Row width (bytes)")
            ax.legend(fontsize=6)
        axes[0].set_ylabel("Duplicate rows (%)")
        axes[1].set_ylabel("Potential exact-dedup bytes saved (%)")
        save("redundancy", fig, "Exact redundancy at distinct scopes", context.replace(f" · {width} B", " · all widths") + ". Scopes overlap; savings exclude dictionary, indexing, and lookup costs. Includes original tail rows.")
    else:
        no_data("redundancy", "Exact redundancy", "No exact-redundancy observations available.")

    if db.db.execute("SELECT count(*) FROM near_redundancy_summary").fetchone()[0]:
        near = db.frame(f"SELECT row_width_bytes,difference_bin,sum(pair_count) AS n FROM near_redundancy_summary WHERE model={literal(model)} AND representation={literal(rep)} AND data_role={literal(role)} GROUP BY ALL ORDER BY ALL")
        fig, ax = plt.subplots(figsize=(11, 5.2))
        pivot = near.pivot(index="row_width_bytes", columns="difference_bin", values="n").fillna(0)
        values = pivot.to_numpy(dtype=float)
        totals = values.sum(axis=1, keepdims=True)
        heat(ax, np.divide(values, totals, out=np.zeros_like(values), where=totals != 0), [s[3:] for s in pivot.columns], list(pivot.index), vmin=0, vmax=1, label="Fraction of sampled adjacent pairs")
        ax.set(xlabel="Differing byte count", ylabel="Row width (bytes)")
        save("near_redundancy", fig, "Near matches depend on row width", context.replace(f" · {width} B", " · all widths") + ". Adjacent-pair sample, not all-pairs similarity; original tail comparisons retained.")
    else:
        no_data("near_redundancy", "Near redundancy", "No near-redundancy observations available.")

    locality_width = 16 if 16 in set(possible.logical_block_bytes) else width
    rows = db.frame(f"SELECT source_id,codec,block_index,encoded_bytes,logical_block_bytes FROM blocks WHERE {focus} AND logical_block_bytes={locality_width} AND block_index<256 AND source_id=(SELECT min(source_id) FROM blocks WHERE {focus} AND logical_block_bytes={locality_width}) ORDER BY codec,block_index")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    masks, labels = [], []
    for codec, part in rows.groupby("codec"):
        for threshold in [.25, .5, 1]:
            masks.append((part.encoded_bytes <= part.logical_block_bytes * threshold).to_numpy(dtype=float))
            labels.append(f"{codec.upper()} ≤ {threshold:.0%} raw")
    if masks:
        # Limit the strip to 256 ordered positions and state that display limit.
        values = np.asarray(masks)[:, :256]
        heat(axes[0], values, [], labels, vmin=0, vmax=1, label="Fits (1) / does not fit (0)")
        axes[0].set_xlabel("Ordered block position (first 256)")
    runs = db.frame(f"SELECT fits,run_length,count(*) AS n FROM spatial_runs WHERE {focus} AND logical_block_bytes={locality_width} AND threshold_fraction=.5 GROUP BY ALL ORDER BY run_length")
    for fits, part in runs.groupby("fits"):
        axes[1].plot(part.run_length, part.n / part.n.sum(), marker="o", label="Fit" if fits else "Nonfit")
    axes[1].set(xlabel="Run length (blocks)", ylabel="Fraction of runs at 50% capacity")
    axes[1].legend()
    save("spatial", fig, "Ordered compressibility and runs", context.replace(f" · {width} B", f" · {locality_width} B") + ". Left: one source tensor. Right: selected context, both codecs pooled, tensor boundaries respected.")

    activation = db.frame(f"SELECT layer_name,tensor_name,data_role,codec,sum(encoded_bytes_std) AS variation FROM activation_stability WHERE model={literal(model)} AND representation={literal(rep)} AND logical_block_bytes={locality_width} AND sample_count>=2 GROUP BY ALL ORDER BY variation DESC LIMIT 1")
    if not activation.empty:
        chosen = activation.iloc[0]
        act_where = f"model={literal(model)} AND representation={literal(rep)} AND logical_block_bytes={locality_width} AND layer_name={literal(chosen.layer_name)} AND tensor_name={literal(chosen.tensor_name)} AND data_role={literal(chosen.data_role)} AND codec={literal(chosen.codec)}"
        act = db.frame(f"SELECT sample_id,block_index,encoded_bytes::DOUBLE/logical_block_bytes AS size_fraction FROM blocks WHERE {act_where} AND block_index<256 AND sample_id IS NOT NULL ORDER BY sample_id,block_index")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        pivot = act.pivot(index="sample_id", columns="block_index", values="size_fraction")
        heat(axes[0], pivot.to_numpy(), [], list(pivot.index), label="Encoded / logical bytes")
        axes[0].set(xlabel="Fixed block position (first 256)", ylabel="Input sample ID")
        sd = db.frame(f"SELECT block_index,encoded_bytes_std/logical_block_bytes AS std,probability_fit_50pct FROM activation_stability WHERE {act_where} ORDER BY block_index LIMIT 256")
        axes[1].plot(sd.block_index, sd["std"], label="Std / width")
        axes[1].plot(sd.block_index, sd.probability_fit_50pct, label="P(fit at 50% raw)")
        axes[1].set(xlabel="Fixed block position", ylabel="Normalized std / probability")
        axes[1].legend(fontsize=7)
        save("activation", fig, "Stable positions and input-dependent positions", f"{model} · {chosen.layer_name} · {chosen.tensor_name} · {chosen.codec.upper()} · {rep.upper()} · {locality_width} B. Selected by highest summed positional size std.")
    else:
        no_data("activation", "Activation stability", "Requires at least two activation input samples at the same tensor/block location.")

    features = ["exact_zero_percentage", "byte_entropy", "bit_entropy", "unique_value_count", "dynamic_range", "fraction_signed_4bit", "delta_mean_abs", "repeated_byte_fraction"]
    queries = [f"SELECT representation,codec,{literal(feature)} AS feature,corr({feature},expansion_factor) AS r FROM blocks WHERE model={literal(model)} AND data_role={literal(role)} AND logical_block_bytes={width} AND isfinite({feature}) GROUP BY ALL" for feature in features]
    cor = db.frame(" UNION ALL ".join(queries))
    cor["configuration"] = cor.representation.str.upper() + " / " + cor.codec.str.upper()
    pivot = cor.pivot(index="feature", columns="configuration", values="r").reindex(features)
    fig, ax = plt.subplots(figsize=(11, 5.7))
    heat(ax, pivot.to_numpy(dtype=float), list(pivot.columns), list(pivot.index), cmap="RdBu_r", vmin=-1, vmax=1, label="Pearson r with encoded / raw size")
    save("correlations", fig, "Structural associations with compression", f"{model} · {role} · {width} B. Positive r means larger encoded fraction; blank means unsupported/constant features. Association is not causation.")

    scatter = db.frame(f"SELECT codec,byte_entropy,exact_zero_percentage,expansion_factor FROM blocks WHERE {focus_width} ORDER BY hash(block_id,codec) LIMIT 2000")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for codec, part in scatter.groupby("codec"):
        for ax, col in zip(axes, ["byte_entropy", "exact_zero_percentage"]):
            ax.scatter(part[col], part.expansion_factor, s=9, alpha=.3, label=codec.upper(), color=CODEC_COLORS.get(codec))
    axes[0].set(xlabel="Byte entropy (bits per byte)", ylabel="Encoded / raw bytes")
    axes[1].set(xlabel="Exact zero values (%)", ylabel="Encoded / raw bytes")
    for ax in axes:
        ax.legend()
    save("predictors", fig, "Inspect the association, including exceptions", context + ". Deterministic display sample: at most 2,000 codec observations; no fitted predictor or causal claim.")
    return figures, dict(model=model, representation=rep, data_role=role, logical_block_bytes=width, context=context,
                         filter=focus_width, widths=selected_widths)
