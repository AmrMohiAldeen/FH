# Compression Study Professor Package

This package contains reports, summarized results, raw evidence, configuration, figures and reproducibility code for the BDI/FPC weights-and-activations compression study.

## What this package contains

- `01_Reports/01_Explained_Report.html` — best place to start; visual explanation of the experiment, storage sources and limits.
- `01_Reports/02_Technical_Results_Report.html` — neutral technical evidence report with complete primary tables and methodology.
- `02_Key_Results/` — clean summarized CSVs for overall, model, layer, weight, activation and combined results.
- `03_Histograms_and_Distributions/` — raw and derived histogram/distribution CSVs.
- `04_Figures/` — selected standalone SVG figures grouped by topic.
- `05_Experiment_Configuration/` — manifest, configuration, checkpoint hashes, commands and environment.
- `06_Reproducibility/` — instructions, analysis code, C compression source and requirements.
- `07_Raw_Results/` — original unmodified experimental CSV/JSON outputs used by the reports.
- `08_Notes_and_Limitations/` — metric definitions, assumptions and factual limitations.
- `PACKAGE_MANIFEST.csv` — package file list with byte sizes and SHA-256 hashes.

## Recommended reading order

1. Open `01_Reports/01_Explained_Report.html`.
2. Use `01_Reports/02_Technical_Results_Report.html` for detailed evidence.
3. Inspect `02_Key_Results/` for summarized numerical data.
4. Inspect `07_Raw_Results/` for original experimental output.
5. Use `06_Reproducibility/README_REPRODUCE.md` to reproduce the study.

## Scope and important caveats

- Quantized model accuracy was **not evaluated**.
- End-to-end encoded-stream decompression correctness was **not verified**; the C implementation estimates footprint and does not emit a stream.
- FPC includes its three-bit tags. BDI selector metadata and oracle selector/framing overhead are excluded.
- Latency, throughput, bandwidth, power and energy were **not measured**.
- Activation results use 100 deterministic CIFAR-10 test inputs and may depend on the workload.
- Checkpoint binaries are omitted; filenames, sizes and SHA-256 hashes are included.

## Data traceability

Every summarized CSV contains source-file fields or a `derived_from` field. Metric formulas are defined in `08_Notes_and_Limitations/metric_definitions.md`. Original result files are copied unchanged into `07_Raw_Results/`.
