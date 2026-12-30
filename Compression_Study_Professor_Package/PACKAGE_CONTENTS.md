# Package contents

- `README.md` — entry point and recommended reading order.
- `01_Reports/` — 2 self-contained HTML reports: explained and technical.
- `02_Key_Results/` — 6 summarized CSVs covering overall, per-model, per-layer, weights, activations and combined results.
- `03_Histograms_and_Distributions/` — 9 raw or derived histogram/distribution CSVs.
- `04_Figures/` — 11 standalone SVG figures grouped by topic.
- `05_Experiment_Configuration/` — 5 files covering the manifest, normalized configuration, checkpoint hashes, commands and environment.
- `06_Reproducibility/` — 37 files containing instructions, Python analysis modules/tests/model definitions, the C bridge/source and requirements.
- `07_Raw_Results/` — 13 original unmodified CSV/JSON result files.
- `08_Notes_and_Limitations/` — metric definitions and limitations.
- `PACKAGE_MANIFEST.csv` — detailed relative path, byte size and SHA-256 for every package file except the manifest itself.

Checkpoint binaries are not included. Their filenames, byte sizes and SHA-256 hashes are recorded in `05_Experiment_Configuration/model_checkpoint_hashes.csv`.
