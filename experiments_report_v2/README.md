# experiments_report_v2

Consolidated report of all recorded experiment families, detailed methodology,
latest complete results, preserved historical figures and layer atlases. Every
graph has its own short analysis below it. Synthetic previews and software smoke
runs are identified separately in the complete run register.

Open `experiments_report_v2.html` or `experiments_report_v2.pdf`.

The report also includes complete-block INT8 per-tensor dynamic capacity CDFs at
B=64, B=128, B=256 and B=512 for all nine models, with BDI/FPC packed, framed
and fallback curves. `physical_capacity_cdf_64_128_all_models.pdf` and
`physical_capacity_cdf_256_512_all_models.pdf` each provide two standalone
all-model overview pages. To generate just the 64/128 overview, run
`python experiments_report_v2/capacity_cdf.py --widths 64 128`.
SVG and PNG exports are in `figures/`; the exact
histograms and capacity coverage summaries are in `tables/`. Their source
partition hashes and numerical checks are in `qa/capacity_cdf_validation.json`.
The report builder invokes `capacity_cdf.py`, which reads existing measurements
and verifies them without re-encoding or inference.

The dedicated **Worst case and tail compression** section covers the 216 weight
configurations and 15 separately scoped activation configurations. It reports
P50/P90/P95/P99/P99.9/MAX, exact maximum tie frequencies, expansion, physical bit
components, tensor locations, and minimum capacities for 90/95/99/99.9/100% coverage.
Packed, framed and fallback formats and complete blocks versus unpadded tails
retain separate rows and denominators. Overlapping activation selection scopes
remain separate configurations and are never pooled as independent observations.

Reproduce the analysis alone with the same Python environment:

```powershell
& 'C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe' experiments_report_v2/tail_analysis.py --rehash
& 'C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe' experiments_report_v2/verify_tail_analysis.py
```

`tables/tail_compression/` contains matching CSV and Zstandard Parquet exports:

- `percentiles`: exact size quantiles, expansion, maximum frequency, bit overhead.
- `population_coverage`: every configuration/codec/format/population combination,
  with n=0, unavailable status and undefined percentiles for empty populations.
- `capacity_targets`: slot capacity, actual coverage and overflow count/volume;
  hypothetical full-stream and split-stream storage totals exclude directories.
- `worst_blocks`: ten examples ranked by absolute size and ten by expansion per
  population, with deterministic ties, full identities, modes and bit components.
- `histograms`: exact size frequencies and empirical coverage for every population.
- `size_modes` and `tail_causes`: mode/size frequencies, components and structural
  feature associations for typical, upper, exceptional and maximum-size cohorts.
- `tail_contrasts`: maximum-versus-typical differences in RAW frequency, structural
  feature means and bit components, with feature-valid observation counts.
- `tail_length_effects`: physical cost and expansion by exact valid tail length,
  including word/base-width divisibility indicators.
- `population_footprints`: separate complete/tail byte totals and tail count,
  source-volume and encoded-volume shares, without pooling their percentiles.
- `source_histograms` and `layer_tail_locations`: exact tensor/input size counts,
  maximum rates/shares, expansion counts and input coverage.
- `location_concentration`: largest tensor contributors, their share of maxima
  versus their share of all blocks, and concentration across the top five tensors.
- `scope`: configuration and source-manifest selection, with referenced weight
  configurations deduplicated.

`tail_compression_findings.md` explains definitions, limitations and architectural
implications. `tail_compression_figures.pdf` collects the standalone figures; SVG
and PNG versions beginning `T_` are in `figures/`. The main report embeds selected
figures and readable tables. `qa/tail_analysis_validation.json` records source and
output hashes and agreement with the previously verified physical-size tables.
`qa/tail_cache/` stores resumable per-configuration sufficient statistics. Normal
cache reuse checks file size/mtime and output hashes; `--rehash` additionally checks
all saved partition hashes. No codec, quantizer or model execution is invoked.

Rebuild from the workspace root using the existing Python dependencies:

```powershell
$env:PYTHONPATH = (Resolve-Path .analysis_deps).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe' experiments_report_v2/build_report.py
$env:NODE_PATH = 'C:\Users\Pc\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\node_modules'
& 'C:\Users\Pc\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\bin\node.exe' experiments_report_v2/export_pdf.cjs
$env:PYTHONPATH = ''
& 'C:\Users\Pc\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' experiments_report_v2/review_tail_artifacts.py
```

Rebuilding recomputes final-prediction summaries and report graphs; no model
inference or codec experiment is run. `source_inventory.json` fingerprints all
used sources. `tables/` preserves the CSV inputs, `figure_index.json` records figure
provenance and page references, and `qa/` contains rendering and numeric checks.
