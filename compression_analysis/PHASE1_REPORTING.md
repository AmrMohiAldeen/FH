# Phase-1 post-experiment reporting

The reusable reporting command reads the normalized `phase1-normalized-v2`
Parquet output. It does not load models, download datasets, or perform inference.
Synthetic fixtures substitute only for the missing experiment data; the same
statistics, plots, reports, and explanation guide run in both modes.

## Commands (from the repository root)

Install dependencies into your normal Python environment:

```powershell
python -m pip install -r compression_analysis/requirements.txt
```

Regenerate the complete deterministic preview:

```powershell
python -m compression_analysis.phase1_reporting --mode preview --seed 20260928 --output Results2/phase1_preview
```

After the real experiment finishes:

```powershell
python -m compression_analysis.phase1_reporting --mode real --input Results2/phase1
```

That creates `report_professor.html`, `report_analysis_explained.html`,
`HOW_TO_READ_AND_PRESENT_REPORT.md`, `summaries/`, `plots/`, and
`analysis_manifest.json` under the input directory. It also creates a concise
figure-led `report_professor_v2.html` (or `report_professor_preview_v2.html` in
preview mode) with inline graph explanations and two small reference tables.
A different `--output`
directory is supported. Double-click the HTML file or use:

```powershell
Start-Process 'Results2/phase1_preview/report_professor_preview.html'
```

All report HTML files embed their figures and work offline. Sending just the HTML
preserves the full visual report; sending the whole output folder also preserves
CSV links and provenance. The report's print button supports browser PDF export.
To rebuild only the V2 HTML from saved summaries and figures without changing
the original reports, use:

```powershell
python -m compression_analysis.phase1_report_v2 --input Results2/phase1_preview
```
Every preview figure, section, CSV row, Parquet schema/row, manifest, and guide
identifies synthetic provenance. Synthetic rows are stored only in
`synthetic_raw/`; real mode refuses a synthetic manifest or labeled source.

The existing workspace has an isolated dependency installation. On that machine,
the following also works (if `python` points to a different environment):

```powershell
$env:PYTHONPATH = (Resolve-Path .analysis_deps).Path
& 'C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe' -m compression_analysis.phase1_reporting --mode preview --seed 20260928 --output Results2/phase1_preview
& 'C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe' -m compression_analysis.phase1_reporting --mode real --input Results2/phase1
```

## Inputs and accounting

Required: a complete `experiment_manifest.json`, `raw/tensor_sources.parquet`,
`raw/source_blocks.parquet`, and at least one of the weight/activation codec
result files. Unlike a flattened dataset, codec rows contain only `block_id`,
codec, and size/mode fields. The reporting join retrieves identities from
`tensor_sources` and lengths/order/structural features from `source_blocks`.
Tensor byte blobs are never selected into the reporting join.

`raw/redundancy_results.parquet` and `raw/near_redundancy_results.parquet` are
optional: missing inputs produce empty summary CSVs and explicit unavailable
sections. Missing structural columns become NULL, and unsupported correlations
are omitted. Missing modes likewise have an unavailable panel. Source identity,
block order, actual byte length, tails, and selected size accounting are required.
Broken keys, duplicate codec rows, failed round trips, empty populations, and
incomplete manifests are rejected rather than quietly treated as results.

Default primary population is `is_tail == false`, matching the experiment.
`--include-tails` includes original partial blocks without padding. Structural
value features on partial scalars are NULL. Auxiliary redundancy/near summaries
always retain the original experiment rows, including tails and recorded scopes.

**Size distinction:** current Phase 1's `total_encoded_bytes` and
`serialized_stream_bytes` include the local F1/B1 wrapper. Its stored
`compression_ratio` and `bytes_saved` use `canonical_codec_bytes`. The reporter
retains the literal `total_encoded_bytes` distribution, defaults primary
`encoded_bytes` to **canonical**, and recomputes all ratios/savings consistently.
Use `--size-basis serialized` to include the wrapper in capacity, expansion,
ratios, etc. Outputs explicitly record the size basis. Canonical metadata
includes mode/prefix, base selectors, and alignment; wrapper bytes are separate.

Distributions include MIN, P1/P5/P10/P25/P50/P75/P90/P95/P99/P99.9, MAX,
mean, and population std for selected encoded bytes, literal total encoded
bytes, selected-basis compression ratio, and selected-basis bytes saved.
Aggregate compression always uses `sum(raw)/sum(encoded)`.
Descriptive quantiles use linear interpolation; physical coverage capacities
use discrete empirical quantiles, ensuring the reported integer capacity
actually fits at least the target fraction. Standard deviation/variance use
population normalization (`ddof=0`). Expansion factors are encoded/raw on all
blocks, so the quantiles can be below, at, or above one.

CSV outputs are exhaustive within their stated scope. Model, layer, and
layer-type configurations are analyzed independently. Tables/figures are
selected views; captions state pooling and deterministic display samples.
No per-block-minimum oracle codec or implicit RAW fallback is constructed.

## Synthetic generator

`phase1_preview.py`, seed **20260928** by default. Synthetic model names are
explicitly prefixed `synthetic_`. Byte fixtures cover three layer types, four
representations, weights and six activation inputs, and all nine widths.
Zero/repeated/small/ramp/pattern-rich/random regions yield exact and near matches,
clustering, stable and changing activation locations, and codec differences.
The generator measures the real codecs, verifies round trips, computes real
structural metrics on fabricated bytes, and uses the existing exact/near metric
implementations. It never claims to simulate trained model distributions or
quantization accuracy. `--activation-samples` and `--tensor-bytes` adjust only
the preview generator. `--reuse-preview` skips generation while retaining
strict synthetic provenance checks.

## Scaling and focusing

DuckDB queries Parquet directly with a default `--memory-limit 1GB`, four
threads, and temporary disk spill beneath the report directory. Exact
quantiles, positional stability, and runs can still require substantial disk
and time on a full nine-model experiment; this is analysis work, not inference.
Primary distribution/capacity quantiles use exact frequency histograms and
weighted order statistics, retaining repeated values without large per-block
quantile arrays. This is not approximate quantile sampling. Other exact
aggregations may still require more memory; increase the budget or use the
documented primary filters if machine resources limit a full analysis.
Temporary databases and spills are closed and removed after report generation.
The pipeline does not materialize the full normalized join into pandas.
CSV export streams from DuckDB; only plot aggregates and bounded report views
are loaded as data frames. Scatter displays use at most 2,000 deterministic
observations; strip/activation heatmaps display the first 256 positions.

Optional `--models`, `--roles`, `--representations`, `--block-sizes`, and
`--codecs` select the primary compression population. Example:

```powershell
python -m compression_analysis.phase1_reporting --mode real --input Results2/phase1 --output Results2/phase1_int8 --representations int8 --block-sizes 16,64,256 --memory-limit 2GB
```

Both codecs must be present for matched comparisons. The mode/size dimensions
of figures are chosen from available combinations; absent combinations are
not fabricated. Auxiliary exact/near CSVs retain the whole original dataset
and this is recorded in `analysis_manifest.json`. `--capacity-thresholds`
sets absolute byte budgets; 25/50/75/100% logical-width budgets are also reported.
If tails are included, relative threshold-table budgets use logical width;
layer fit fractions use each block's actual raw byte length.

## Fields and limitations of the current experiment

All required identities, accounting fields, structural features, selected
BDI modes, FPC counters, exact scopes, and sampled adjacent near distances
are emitted by the current normalized Phase-1 implementation. No experiment
changes are required for this reporting pipeline.

Metrics not generated by current Phase 1, and therefore not invented here:

- Per-FPC-pattern byte savings. FPC patterns are counts of words in selected
  compressed blocks (000 counts zero-run-covered words); RAW has no prefix
  counts. Per-pattern savings remain NULL. BDI selected-mode savings can be
  calculated from whole-block accounting.
- Exhaustive all-pairs near-neighbor search or a complete nearest-distance
  distribution. `candidate_rule` records adjacent-pair deterministic stride/cap.
- Separate exact activation layer/model redundancy per input: current layer/
  model scopes pool selected inputs. Within-tensor scopes include sample ID.
  The model-wide exact scope includes intra-layer duplication; additional
  cross-layer unique-byte saving is derived by comparing scope unique bytes.
- Rejected BDI candidate modes, per-mode encoding timing, and candidate cost.
- Persisted encoded streams (they are round-trip checked and can be regenerated
  from source bytes), accelerator access traces, address placement, latency,
  hardware area/energy, bandwidth, and quantization accuracy evaluations.
- Value-based metrics for blocks that split represented scalars, notably 2 B
  FP32/INT32 blocks; those fields are intentionally NULL, while byte features
  remain available.

Near/duplication scopes are not additive to codec savings. Correlations are
associations within configurations; observations are spatially and temporally
dependent. No claims of causality, predictor generalization, or hardware
benefit are made. The presenter guide explains these limits for every section.

## Validation

```powershell
python -m unittest compression_analysis.tests.test_phase1_reporting -v
```

Analytical fixtures verify weighted ratios, size-basis consistency, continuous
vs discrete quantiles, tail byte coverage, exact codec pairing, bounded runs,
activation positional std/probabilities, missing metrics, incomplete manifests,
and preview/real separation. Existing `phase1_smoke_v2` can be reported read-only
with an output directory separate from the synthetic preview; this never runs
model inference.
