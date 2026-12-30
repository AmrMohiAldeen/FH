"""Generate a self-contained navigation page for the static figures."""

from __future__ import annotations

import html
from pathlib import Path


def _relative(path: Path, report_dir: Path) -> str:
    return path.relative_to(report_dir.parent).as_posix()


def generate_report(output_dir: Path) -> Path:
    report_dir = output_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    overview = sorted((output_dir / "plots" / "overview").glob("*.png"))
    models = sorted((output_dir / "plots" / "models").rglob("*.png"))
    activations = sorted((output_dir / "plots" / "activations").rglob("*.png"))
    layers = sorted((output_dir / "plots" / "layers").rglob("*.png"))

    def cards(paths: list[Path], embedded: bool) -> str:
        result = []
        for path in paths:
            href = "../" + _relative(path, report_dir)
            label = html.escape(str(path.relative_to(output_dir / "plots")))
            if embedded:
                result.append(f'<article><a href="{href}"><img src="{href}" alt="{label}"></a><p>{label}</p></article>')
            else:
                result.append(f'<li><a href="{href}">{label}</a></li>')
        return "\n".join(result)

    raw_files = [
        ("model summary", "model_summary.csv"), ("layer summary", "layer_summary.csv"),
        ("weight block histograms", "block_size_histograms.csv"), ("weight pattern histograms", "pattern_histograms.csv"),
        ("activation tensors", "activation_summary.csv"), ("activation module summary", "activation_module_summary.csv"),
        ("activation model summary", "activation_model_summary.csv"), ("activation block histograms", "activation_block_size_histograms.csv"),
        ("activation pattern histograms", "activation_pattern_histograms.csv"), ("layer-family summary", "layer_family_summary.csv"),
        ("manifest", "manifest.json"),
    ]
    raw_links = " · ".join(f'<a href="../{name}">{html.escape(label)}</a>' for label, name in raw_files if (output_dir / name).is_file())

    content = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BDI/FPC CIPHER Analysis</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1500px;margin:auto;padding:2rem;color:#222}}
.warning{{background:#fff3cd;border-left:5px solid #d39e00;padding:1rem}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:1.2rem}}
article{{border:1px solid #ddd;padding:.7rem;background:#fff}} img{{width:100%;height:auto}} p{{overflow-wrap:anywhere}}
details{{margin:1rem 0}} li{{margin:.2rem 0}}
</style></head><body>
<h1>BDI/FPC compression-footprint analysis</h1>
<p>This report covers selected CIPHER checkpoint weights and observed CIFAR-10 runtime activations in FP32, INT8, and INT16 layouts.</p>
<div class="warning"><strong>Interpretation caveat:</strong> these are the byte counts returned by the supplied <code>compression.c</code>. It is a footprint estimator, not an encoder. FPC includes its three-bit pattern tags; BDI does not include an explicit format-selector cost.</div>
<p>Raw data: {raw_links}</p>
<h2>Overview</h2><div class="grid">{cards(overview, True)}</div>
<h2>Activation appendix</h2><div class="grid">{cards(activations, True)}</div>
<h2>Per-model appendix</h2><div class="grid">{cards(models, True)}</div>
<details><summary><strong>Exhaustive per-layer dashboards ({len(layers)})</strong></summary><ul>{cards(layers, False)}</ul></details>
</body></html>"""
    target = report_dir / "index.html"
    target.write_text(content, encoding="utf-8")
    return target
