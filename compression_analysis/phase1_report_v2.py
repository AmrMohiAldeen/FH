"""Compact, figure-led Phase-1 report built from existing analysis artifacts.

This renderer does not recompute or mutate the analyzed data, figures, or the
two original reports. It can also be called after a future real-data analysis.
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import json
from pathlib import Path

from .phase1_preview import NOTICE


# Each figure gets a specific axes/interpretation note. These describe methods,
# not outcomes; any numerical values in the page are read from summary CSVs.
FIGURES = {
    "overall": (
        "Block compression and aggregate footprint",
        "Left: encoded/raw size on X and the fraction of blocks on Y. The vertical line at 1 marks no size change. Right: codec and data role on X, Σraw/Σencoded on Y.",
        "A block left of 1 saves bytes; an aggregate ratio above 1 represents net savings. The right panel pools models and representations at the width named in the figure; the two-codec table below fixes the reference configuration."),
    "expansion": (
        "Expansion frequency",
        "X is logical block width. Each column partitions blocks into encoded size smaller than, equal to, or larger than raw; Y is the fraction in each class.",
        "The expansion band is especially relevant at 2–8 B, where tags can dominate. Fraction expanded does not determine net bytes saved; that requires summing the byte differences."),
    "cdf": (
        "Physical capacity and empirical coverage",
        "X is encoded capacity in bytes. Y is the fraction of blocks whose encoded size fits at or below that capacity. Curves distinguish codec and logical width; panels distinguish data role.",
        "Read horizontally from a target coverage (for example 99%) to a curve, then down to the required capacity. The 100% point is an observed maximum, not a guarantee for unseen inputs."),
    "tails": (
        "Upper-tail size",
        "The first two panels plot P95, P99, P99.9, and MAX encoded size divided by logical width, by codec. The right panel plots observed MAX−P99 in bytes for selected layer/codec pairs.",
        "A gap between P99 and MAX identifies rare larger observations. Descriptive quantiles interpolate; the discrete capacity table below gives actual byte thresholds. Read the sample counts beside the right-panel labels."),
    "block_size": (
        "Logical-width sensitivity",
        "X is logical block width (log₂ scale). Left Y is Σraw/Σencoded; right Y is canonical metadata bytes divided by raw bytes.",
        "Compression and overhead may move in different directions. Any design choice must also account for tails, expansion, access granularity, and metadata storage; no optimum is assumed."),
    "layers": (
        "Layer heterogeneity",
        "Rows are layer names and columns are codecs. The left color scale is mean encoded/raw size; the right is within-layer encoded-size standard deviation divided by logical width.",
        "Lower mean size indicates better footprint. A high standard deviation means blocks within the same layer vary, limiting what a layer average can describe. The figure displays at most 18 layers by raw bytes."),
    "representations": (
        "Stored representation",
        "X distinguishes FP32, INT32, INT16, and INT8; Y is aggregate compression ratio against each representation’s own raw bytes. Color identifies codec.",
        "The chart compares lossless compression of different stored byte layouts. It does not compare end-to-end FP32-relative storage or establish numerical accuracy after quantization."),
    "codec_comparison": (
        "Matched FPC / BDI comparison",
        "Left: for each layer, the fractions of blocks where FPC is smaller, BDI is smaller, or sizes tie. Right: X is BDI−FPC encoded bytes; Y is the fraction of matched blocks.",
        "Positive byte differences favor FPC. Matching uses the same source block ID. This is a comparison of two independently encoded streams, not an oracle codec that selects the smaller result."),
    "modes": (
        "Selected modes and FPC word prefixes",
        "Rows are layers. BDI columns count selected block modes; FPC columns count prefix patterns among words in selected compressed blocks. Color is within-row fraction.",
        "The two heatmaps have different denominators. RAW FPC blocks have no word prefixes; prefix frequency cannot by itself quantify per-pattern byte savings."),
    "redundancy": (
        "Exact byte repetition",
        "X is row width. Left Y is the duplicate-row fraction; right Y is theoretical data bytes saved by exact deduplication. Each line is a separately measured scope.",
        "Within-tensor, within-layer, and model-wide scopes overlap. Their savings must not be added; dictionary entries, references, and lookups are not included. Original partial rows may contribute."),
    "near_redundancy": (
        "Adjacent near matches",
        "Rows are row widths; columns are bins of differing-byte counts between sampled adjacent rows. Color is the fraction of sampled pairs in that bin.",
        "A concentration in low-distance bins describes the experiment’s deterministic adjacent-pair candidate rule. It is not an all-pairs nearest-neighbor distribution; bit Hamming statistics are in the CSV."),
    "spatial": (
        "Order-dependent compressibility",
        "Left X is ordered block position; rows give codec and fit threshold, with color distinguishing fit/nonfit. Right X is run length and Y is the fraction of runs at the 50%-raw threshold.",
        "Long contiguous bands indicate clustering in recorded tensor order. Runs reset at tensor/sample boundaries; this is not a measurement of physical address placement or cache behavior."),
    "activation": (
        "Variation across activation inputs",
        "Heatmap X is a fixed block position, Y is input sample ID, and color is encoded/logical size. The right panel gives size standard deviation/width and probability of fitting a 50%-raw threshold by position.",
        "A stable encoded size does not mean identical activation bytes. Intermediate fit probability signals input dependence in the observed samples; sample coverage and unseen-input behavior still matter."),
    "correlations": (
        "Structural-feature associations",
        "Rows are measured byte/value features; columns are representation/codec configurations. Color is Pearson correlation with encoded/raw size, from −1 to +1.",
        "Positive correlation means larger relative encodings tend to accompany higher feature values. Blank cells mean undefined or unsupported metrics. Correlation is not causation or a validated predictor."),
    "predictors": (
        "Inspecting feature exceptions",
        "X is byte entropy in the first scatter plot and exact-zero percentage in the second; Y is encoded/raw size. Point color identifies codec.",
        "Points are a deterministic display sample, limited to 2,000 observations. Outliers and nonlinearity help qualify the correlation heatmap; no fitted model or held-out accuracy is reported."),
}

CHAPTERS = [
    ("01", "Block footprint", ["overall", "expansion"]),
    ("02", "Capacity and tail risk", ["cdf", "tails"]),
    ("03", "Granularity and tensor structure", ["block_size", "layers", "representations"]),
    ("04", "Codec behavior", ["codec_comparison", "modes"]),
    ("05", "Repetition and order", ["redundancy", "near_redundancy", "spatial"]),
    ("06", "Input dependence and structural features", ["activation", "correlations", "predictors"]),
]

CSS = """
:root{--ink:#1f2933;--muted:#52616f;--rule:#cdd5dc;--accent:#194d68}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#fff;color:var(--ink);font:14px/1.55 Arial,'Segoe UI',sans-serif}
.notice{position:sticky;top:0;z-index:3;padding:9px 16px;text-align:center;background:#f9e7ce;border-bottom:2px solid #a96c31;color:#71380c;font:bold 12px/1.3 Arial,sans-serif;letter-spacing:.035em}
.paper{max-width:1060px;margin:auto;padding:34px 38px 70px}.series{font:11px/1.3 Consolas,monospace;letter-spacing:.12em;color:var(--accent);text-transform:uppercase}
h1{font:600 31px/1.18 Georgia,serif;letter-spacing:-.02em;margin:9px 0 6px}h2{font:600 23px/1.25 Georgia,serif;margin:0 0 12px}h3{font:600 17px/1.35 Georgia,serif;margin:0 0 8px}
header{padding:0 0 23px;border-bottom:2px solid var(--ink)}header p{margin:8px 0;color:var(--muted)}.meta{display:flex;gap:24px;flex-wrap:wrap;margin-top:17px;font:12px/1.5 Consolas,monospace;color:#344b5a}
nav{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px 17px;padding:20px 0;border-bottom:1px solid var(--rule)}a{color:var(--accent)}nav a{text-decoration:none;font-size:12px}nav a:hover{text-decoration:underline}
section{padding:27px 0 4px;border-bottom:1px solid var(--rule);scroll-margin-top:55px}.section-no{font:11px Consolas,monospace;color:var(--accent);letter-spacing:.1em;margin-bottom:6px}
p{margin:8px 0 13px}.muted{color:var(--muted)}.method{border-left:2px solid var(--accent);padding-left:13px;color:#314453}.label{font:700 10px/1.3 Consolas,monospace;text-transform:uppercase;letter-spacing:.09em;color:var(--accent)}
figure{margin:22px 0 30px;padding:0}figure+figure{margin-top:31px}.fig-no{font:11px Consolas,monospace;color:var(--muted);margin-bottom:4px}figure img{display:block;width:100%;height:auto;max-width:970px;margin:7px auto 9px}figcaption{font-size:12px;color:#425563;max-width:850px}.figure-title{font-weight:700;color:var(--ink);font-size:14px}
.readout{display:grid;grid-template-columns:82px minmax(0,1fr);gap:3px 12px;margin-top:10px;font-size:12px;line-height:1.55}.readout p{margin:0 0 5px}.readout strong{font:700 10px/1.5 Consolas,monospace;letter-spacing:.07em;color:var(--accent);text-transform:uppercase;padding-top:2px}
.compact-table{border-collapse:collapse;width:100%;max-width:850px;margin:14px 0 3px;font-size:12px;font-variant-numeric:tabular-nums}.compact-table caption{text-align:left;color:var(--muted);font-size:11px;margin-bottom:7px}.compact-table th{border-bottom:1px solid #748491;text-align:right;padding:7px 9px;white-space:normal}.compact-table td{border-bottom:1px solid #e1e5e8;text-align:right;padding:7px 9px}.compact-table th:first-child,.compact-table td:first-child{text-align:left}.table-wrap{overflow-x:auto}.small{font-size:11px;color:var(--muted)}
.foot{font-size:12px;line-height:1.6}.foot ul{margin:5px 0 16px;padding-left:19px}.foot li{margin:4px 0}.links{columns:3;column-gap:25px}.links a{display:block;break-inside:avoid;margin:3px 0;font-size:11px}details{margin:12px 0}summary{cursor:pointer;font-weight:600}code{font:11px Consolas,monospace;background:#f0f3f5;padding:1px 3px}
@media(max-width:720px){.paper{padding:22px 17px 55px}h1{font-size:26px}nav{grid-template-columns:repeat(2,minmax(0,1fr))}.meta{gap:10px}.links{columns:2}.compact-table{font-size:11px}}
@media print{@page{margin:19mm 14mm}.notice{position:fixed;top:0;left:0;right:0;font-size:9px;padding:4px}.paper{max-width:none;padding:7mm 0 0}nav{display:none}section{break-before:page;padding:10mm 0 0;border:0}figure{break-inside:avoid;margin:12px 0 17px}figure img{max-height:155mm;object-fit:contain}h2{font-size:19px}.readout{break-inside:avoid}.compact-table{font-size:10px}}
"""


def _csv_rows(path: Path, synthetic: bool):
    if not path.is_file():
        raise ValueError(f"Missing analyzed summary: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if rows:
        origin = "synthetic" if synthetic else "experimental"
        if any(row.get("data_origin", origin) != origin for row in rows):
            raise ValueError(f"Mixed or incorrect provenance in {path}")
        if synthetic and any(row.get("report_notice") != NOTICE for row in rows):
            raise ValueError(f"Synthetic notice missing from {path}")
        if not synthetic and any(row.get("report_notice") == NOTICE for row in rows):
            raise ValueError(f"Synthetic notice appeared in real summary: {path}")
    return rows


def _fmt(value, places=2, pct=False):
    if value in (None, ""):
        return "—"
    number = float(value)
    return f"{number * (100 if pct else 1):,.{places}f}{'%' if pct else ''}"


def _table(headers, rows, caption):
    if not rows:
        return '<p class="small">No observations in this selection.</p>'
    head = "".join(f"<th scope='col'>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="table-wrap"><table class="compact-table"><caption>{html.escape(caption)}</caption><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def render_compact_report(input_dir: Path) -> Path:
    root = Path(input_dir).resolve()
    analysis_path, experiment_path = root / "analysis_manifest.json", root / "experiment_manifest.json"
    if not analysis_path.is_file() or not experiment_path.is_file():
        raise ValueError("V2 requires an existing completed Phase-1 report folder with both manifests")
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    synthetic = bool(analysis.get("synthetic"))
    if experiment.get("status") != "complete" or bool(experiment.get("synthetic", False)) != synthetic:
        raise ValueError("Experiment/analysis provenance mismatch")
    if synthetic and analysis.get("report_notice") != NOTICE:
        raise ValueError("Synthetic analysis manifest is missing its preview notice")
    focus = analysis.get("figure_focus") or {}
    required = ("model", "data_role", "representation", "logical_block_bytes")
    if any(key not in focus for key in required):
        raise ValueError("Analysis manifest has no complete figure reference configuration")
    model_rows = _csv_rows(root / "summaries/model_summary.csv", synthetic)
    capacity_rows = _csv_rows(root / "summaries/capacity_percentiles.csv", synthetic)
    matrix_rows = _csv_rows(root / "summaries/experiment_matrix.csv", synthetic)
    def selected(row):
        return all(str(row.get(key)) == str(focus[key]) for key in required)
    chosen = sorted((row for row in model_rows if selected(row)), key=lambda row: row["codec"])
    if not chosen:
        raise ValueError("Figure reference configuration has no matching model summary")
    notices = NOTICE if synthetic else "EXPERIMENTAL PHASE-1 MEASUREMENTS"
    suffix = "preview_v2" if synthetic else "v2"
    target = root / f"report_professor_{suffix}.html"
    contexts = f"{focus['model']} / {focus['data_role']} / {focus['representation'].upper()} / {focus['logical_block_bytes']} B"
    summary_table = _table(
        ["Codec", "Blocks", "Σ raw / Σ encoded", "P99 (B)", "MAX (B)", "Expanded", "Net saved"],
        [[row["codec"].upper(), f"{int(row['block_count']):,}", _fmt(row["aggregate_compression_ratio"], 3),
          _fmt(row["encoded_bytes_P99"], 1), _fmt(row["encoded_bytes_MAX"], 0),
          _fmt(row["fraction_larger"], 1, True), f"{_fmt(row['net_percentage_saved'], 1)}%"] for row in chosen],
        f"Selected configuration: {contexts}. P99 is descriptive; bytes follow the {analysis.get('size_basis', 'unspecified')} size basis.")
    capacity = [row for row in capacity_rows if selected(row)]
    layer_counts = {}
    for row in capacity:
        layer_counts[row["layer_name"]] = layer_counts.get(row["layer_name"], 0) + int(row["block_count"])
    shown_layers = {name for name, _ in sorted(layer_counts.items(), key=lambda item: (-item[1], item[0]))[:2]}
    capacity = sorted((row for row in capacity if row["layer_name"] in shown_layers), key=lambda row: (row["layer_name"], row["codec"]))
    capacity_table = _table(
        ["Layer / codec", "Blocks", "50% (B)", "95% (B)", "99% (B)", "100% (B)"],
        [[f"{row['layer_name']} / {row['codec'].upper()}", f"{int(row['block_count']):,}",
          *[f"{int(row['capacity_' + p + '_bytes']):,}" for p in ("50", "95", "99", "100")]] for row in capacity],
        "Minimum observed integer-byte capacities; at most two layers with the most blocks. Full layer coverage is in capacity_percentiles.csv.")
    distinct = lambda key: sorted({str(row[key]) for row in matrix_rows if row.get(key) not in (None, "")})
    widths = sorted({int(row["logical_block_bytes"]) for row in matrix_rows})
    samples = max((int(row.get("activation_samples") or 0) for row in matrix_rows), default=0)
    scope = (f"{len(distinct('model'))} models · {', '.join(distinct('data_role'))} · "
             f"{', '.join(v.upper() for v in distinct('representation'))} · "
             f"{', '.join(v.upper() for v in distinct('codec'))} · widths {', '.join(map(str, widths))} B · "
             f"up to {samples} activation input samples")
    nav = "".join(f'<a href="#chapter-{number}">{number} &nbsp; {html.escape(title)}</a>' for number, title, _ in CHAPTERS)
    figure_number = 0
    seen_figures = set()
    chapters = []
    for number, title, keys in CHAPTERS:
        figures = []
        for key in keys:
            if key in seen_figures:
                raise AssertionError(f"Figure assigned to more than one chapter: {key}")
            seen_figures.add(key)
            figure_number += 1
            image_path = root / "plots" / f"{key}.png"
            if not image_path.is_file():
                raise ValueError(f"Missing figure: {image_path}")
            figure_title, axes, interpretation = FIGURES[key]
            encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
            figures.append(f'''<figure id="figure-{figure_number}"><div class="fig-no">FIGURE {figure_number:02d} / 15</div>
                <div class="figure-title">{html.escape(figure_title)}</div>
                <img src="data:image/png;base64,{encoded}" alt="{html.escape(figure_title + '. ' + axes)}">
                <figcaption><div class="readout"><strong>Axes</strong><p>{html.escape(axes)}</p>
                <strong>Reading</strong><p>{html.escape(interpretation)}</p></div></figcaption></figure>''')
        if number == "02":
            figures.insert(1, capacity_table)
        chapters.append(f'<section id="chapter-{number}"><div class="section-no">SECTION {number} / 06</div><h2>{html.escape(title)}</h2>{"".join(figures)}</section>')
    if seen_figures != set(FIGURES):
        raise AssertionError("Not every report graph received an explanation")
    download_paths = [str(p) for p in analysis.get("summary_files", [])]
    download_links = "".join(f'<a href="{html.escape(p, quote=True)}">{html.escape(Path(p).stem.replace("_", " "))}</a>'
                             for p in download_paths if (root / p).is_file())
    note = "Synthetic tensors only. The chart shapes and numerical values on this page are illustrative, not findings about trained DNNs." if synthetic else "Measured Phase-1 footprints. These results do not measure inference accuracy, latency, energy, or hardware cost."
    limitation = ("This preview tests the reporting layout and calculations. Do not cite its sizes or trends as experimental results." if synthetic else
                  "Interpret estimates within the measured models, tensors, inputs, and selected size basis; observed tails are not universal bounds.")
    html_page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Phase 1 technical report · {html.escape(notices)}</title><style>{CSS}</style></head><body>
    <div class="notice">{html.escape(notices)}</div><main class="paper"><header><div class="series">Phase 1 / Technical report / Version 2</div>
    <h1>Block compression characterization</h1><p>{html.escape(note)}</p>
    <div class="meta"><span>REFERENCE {html.escape(contexts)}</span><span>SIZE BASIS {html.escape(str(analysis.get('size_basis', 'unspecified')).upper())}</span>
    <span>PRIMARY FILTER {html.escape(str(analysis.get('primary_population', 'unspecified')))}</span>
    {f'<span>SYNTHETIC SEED {html.escape(str(experiment.get("seed", "unspecified")))}</span>' if synthetic else ''}</div></header>
    <nav aria-label="Report sections">{nav}<a href="#methods">Methods and data files</a></nav>
    <section id="scope"><div class="section-no">MEASUREMENT SCOPE</div><h2>Configuration and accounting</h2>
    <p>{html.escape(scope)}. Each codec was measured independently on the same source blocks. The figures use the existing analysis output; captions identify pooled or selected views.</p>
    <p class="method"><strong>Accounting.</strong> Aggregate ratio = Σ raw bytes / Σ encoded bytes. The selected size basis is <code>{html.escape(str(analysis.get('size_basis', 'unspecified')))}</code>.
    Canonical bytes include codec payload, mode/prefix, selectors, and alignment. Serialized bytes also include the local F1/B1 wrapper.
    Primary summaries {"include unpadded tails" if analysis.get('primary_population') == 'all blocks including unpadded tails' else 'exclude partial tail blocks'}.</p>
    {summary_table}<p class="small">{html.escape(limitation)}</p></section>
    {''.join(chapters)}
    <section id="methods" class="foot"><div class="section-no">APPENDIX</div><h2>Definitions, data, and limits</h2>
    <p>Capacity entries are discrete empirical byte thresholds that fit at least the stated fraction of blocks. Descriptive P99 values in the summary table use linear interpolation. Population standard deviation uses ddof=0. A blank or unsupported metric is not zero.</p>
    <ul><li>Exact-redundancy scopes overlap; potential saved bytes omit references, dictionaries, and lookup costs.</li>
    <li>Near redundancy uses deterministically sampled adjacent pairs. Spatial runs follow recorded tensor order, not physical memory placement.</li>
    <li>FPC prefix counts refer to words in selected compressed blocks; per-prefix saved bytes are unavailable. Correlations are associations, not causal or predictive evidence.</li></ul>
    <p>Next measurements: overflow policy and capacity cost; decompressor latency/energy/area; access traces and placement; quantization accuracy; stability on unseen inputs.</p>
    <details><summary>Open full summary CSVs ({len(download_paths)})</summary><div class="links">{download_links}</div></details>
    <p><a href="report_professor_preview.html">Original professor preview</a> · <a href="report_analysis_explained_preview.html">Original explained preview</a> ·
    <a href="HOW_TO_READ_AND_PRESENT_REPORT.md">Detailed presenter guide</a> · <a href="analysis_manifest.json">Analysis manifest</a> ·
    <a href="experiment_manifest.json">Experiment manifest</a></p>
    <p class="small">Standalone offline HTML; figures are embedded. CSV and companion-report links require this file to remain in the report folder.</p></section>
    </main></body></html>'''
    # Keep links accurate when the same renderer is used on real Phase-1 output.
    if not synthetic:
        html_page = html_page.replace('report_professor_preview.html', 'report_professor.html').replace(
            'report_analysis_explained_preview.html', 'report_analysis_explained.html')
    target.write_text(html_page, encoding="utf-8")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render the compact Phase-1 report from existing analyzed output")
    parser.add_argument("--input", type=Path, required=True, help="Analyzed Phase-1 directory")
    args = parser.parse_args(argv)
    print(render_compact_report(args.input))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
