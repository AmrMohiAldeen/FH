# 04 — Data and artifact map

This is the inventory of every major folder and result batch, with sizes on the original C: workspace at handover. It explains what is canonical, what is historical, what is in Git, what is in the curated Drive archive, and what must be transferred separately.

## 1. Workspace top level

| Path | Size | Role | Git / curated archive |
|---|---:|---|---|
| `README.md` | small | New repository entry point and quick links | **Tracked** / included |
| `HANDOVER/` | small | This handover documentation set | **Tracked** / included |
| `compression_analysis/` | 2.9 MB (122 files) | Main research package: codecs, models, runners, analysis, report builders, tests, C/C++ bridges; includes `build/` DLLs and `__pycache__` (ignored) | Source/tests/docs **tracked**; `build/` and caches ignored; included in curated archive excluding caches/build binaries? see zip guide |
| `professor_report/` | 146.6 MB (447 files) | Latest validated professor report main + supplement HTML/PDF, methodology/findings, figures 28.2 MB, tables 59.3 MB, QA 38.8 MB, version snapshot 9.2 MB | Reports/scripts/docs/figures/tables **tracked**; `qa/` and superseded `versions/` ignored; curated archive includes tracked content (not QA/versions) |
| `experiments_report_v2/` | 402.3 MB (1,722 files) | Consolidated all-experiment report; HTML 10.1 MB, PDF 4.7 MB, figures 22.6 MB, tables 296.9 MB, QA 63.4 MB, scripts/docs/source inventory | HTML/PDF/scripts/figures/notes **tracked**; `tables/` (contains a 132.6 MB CSV above GitHub limit) and `qa/` ignored; curated archive includes HTML/PDF/figures/scripts/notes |
| `bdi_fpc_comparison/` | 23.9 MB (109 files) | BDI-vs-FPC comprehensive report (MD/PDF, figures, CSVs, scripts); QA 13.6 MB | Report/scripts/figures **tracked**; `comprehensive_qa/` ignored; curated archive excludes QA |
| `Compression_Study_Professor_Package/` | 3,182.5 MB (88 files) | Legacy estimator package: reports 11.9 MB, key results 4.8 MB, histograms 259.5 MB, raw 2,905.9 MB, config/notes/reproducibility ~0.4 MB, manifest | Reports/key CSVs/config/notes/reproducibility **tracked**; `03_Histograms_and_Distributions/` and `07_Raw_Results/` ignored; curated archive includes everything except those two heavy folders |
| `Results3/` | about 23.0 GB | Canonical new batches (details below) | Ignored by Git; curated archive includes lightweight reports/tables/verification summaries only |
| `Results2/` | 79 MB (105 files) | Phase-1 synthetic preview (`phase1_preview` 61.7 MB), reporting validation (15.1 MB), real bounded smoke `phase1_smoke` (0.5 MB) and `phase1_smoke_v2` (1.8 MB). **No full real `Results2/phase1`.** | Ignored by Git; curated archive includes preview HTML/guide/plots, reporting-validation top-level reports/guide, and both smoke folders; excludes preview synthetic summaries/raw and duplicate validation summaries/plots |
| `Data Compression/` | 779.2 MB (460 files) | CIPHER reference tree: models source 0.3 MB, `CIPHER_models/checkpoint` 327.2 MB (9 .pt files), `CIPHER_models/weights_import` 111.3 MB (354 files), `Datasets` 340.2 MB (9 files), `CIPHER-PCM-DNN-Weight-Compression-main` 0.3 MB | Source tracked; Datasets, `checkpoint/`, `weights_import/` ignored. **Not in curated archive** (large/licensing); copy separately |
| `BDICompression/` | small (upstream checkout) | CMU-SAFARI reference C implementation, fixed at commit `48af86b096e8925c6cd6847e3c2511e481937cfe`; parent gitlink entry registered in `.gitmodules` | Submodule fetched from `https://github.com/CMU-SAFARI/BDICompression.git`; working tree restored to match pinned commit. Small upstream source also included in the curated archive for offline convenience |
| `.analysis_deps/` | 844.6 MB | Isolated Python 3.12 dependencies for October experiments | Ignored; not in archive (recreate from `requirements.txt` or copy separately) |
| `.sweep_test_tmp/`, `__pycache__/` | empty/tiny | Temporary/cache dirs | Ignored |
| `.gitignore` | small | Tracked ignore rules | Tracked |
| `PHASE1_COMMAND_BEHAVIOR.md` | small | Exact Phase-1 CLI/schema behavior and caveats | Tracked / included |
| `FH_Research_Handover_2026-12-30.zip` | ~curated size | Prepared curated handover package for Drive | Ignored by Git; upload to Drive |

Note: the workspace `Results/` folder no longer exists at top level because the complete legacy run was preserved under `D:\Results\bdi_fpc`; legacy report `raw/canonical_data.json` still names the historical path.

## 2. `Results3/` batch detail

| Batch | Size / files | Status | What it contains / key entry points |
|---|---:|---|---|
| `validated_20261014/` | 726.4 MB / 399 files | Complete (58 shards; 2,082,232 blocks; verified) | `README.md`, `methodology.md`, `findings.md`, `verification.json` (passed, 11,863 checks), `reproducibility_inventory.json`, `feasibility.json`; `tables/` 30.1 MB (18 CSVs: `physical_sizes.csv`, `accuracy.csv`, `legacy_same_source.csv`, `redundancy.csv`, `prediction.csv`, `spatial.csv`, `runs.csv`, `worst_blocks.csv`, etc.); `raw/` 675.8 MB (297 files, emitted streams/source tensors); `accuracy/` 0.5 MB (1,000-image policy predictions/JSON); `accuracy_full_fp32/` 0.2 MB (10,000-image FP32 baselines for 3 models); `activation_sources/` 19.7 MB. Curated archive: docs/json/tables/accuracy folders; excludes `raw/` and `activation_sources/`. |
| `weight_widths_20261019/` | 6,132.2 MB / 13,450 files | Complete (48 configs: 43 new + 5 reused; 26,691,768 obs; verified) | GoogLeNet + InceptionV3, six widths, all four representation/policy populations. `README.md`, `findings.md`, `status.json`, `plan.json`, `verification.json/.log`, `resume_verification.*`, `code_provenance.json`, `tables/` 0.2 MB (`physical_sizes.csv`, `best_measured_widths.csv`, `experiment_scope.csv`), `figures/` 0.5 MB, `report.html`, `tests.log`; `raw/` 5,988.5 MB (13,398 files) and `sources/` 142.7 MB. Curated archive excludes raw/sources. |
| `weight_widths_all_models_20261019/` | 16,057.5 MB / 40,890 files | Complete (216 configs: 130 new + 86 reused; 83,729,539 obs; verified; 23 tests passed; restart audit passed) | All nine models × 24 configs (6 widths × 4 populations). Same layout as above; `tables/` 0.9 MB; `figures/` 2.0 MB; `report.html` 0.78 MB; `verification.json` (passed: 56,398,725 new rows, 1,966 source reconstructions, 488,484 stream decodes), `execution_latest.json`; `raw/` 15,677.8 MB (40,772 files), `sources/` 375.8 MB. Curated archive excludes raw/sources. |
| `full_accuracy_20261019/` | 74.7 MB / 59,105 files | Complete (99/99 evals; 990,000 predictions; final verification passed) | `README.md`, `findings.md` (note: file was generated during the run and still says "running"; authoritative completion is `status.json`, `accuracy.csv`, and `verification.json`), `plan.json` 116 KB, `accuracy.csv`, `ablation.csv`, `accuracy_storage.csv`, `report.html`, per-policy `*_json`/`*_predictions.npz` (99 each), calibration JSONs, `verification.json` (passed 99/99), `verification_partial.json` (superseded intermediate 1/99), `run.log`, `tests.log`; `parts/` 61.4 MB / 58,884 batch commit files. Curated archive includes top-level docs/CSVs/verification/calibrations and per-policy predictions/JSON; excludes `parts/`, lock/process id logs if large. |
| `convnext_checkpoint_audit_20261020/` | 1.1 MB / 1,387 files | Complete | `findings.md`, `audit.json`, `parameter_audit.json`, `training_diagnostics.csv/.json`, `plan.json`, `source_inventory.json`, `status.json`, `parts/` (per-batch logits, 0.9 MB). All included in curated archive. |
| `.weight_width_sweep.lock` | lock file | — | OS lock artifact, not evidence. |

Total `Results3`: raw-heavy ~22.99 GB; key reports/tables/verification summaries without raw/sources/parts are ~60–80 MB (most of that is `validated_20261014/tables` 30 MB plus per-policy accuracy artifacts).

## 3. `D:\Results` external preserved outputs

At handover, `D:\Results` contains **5,674 files, 4,095.5 MB**:

| Subfolder | Files | Size | Meaning |
|---|---:|---:|---|
| `bdi_fpc/` | 5,415 | 4,031.7 MB | Complete legacy nine-model weights + 100-input activations run (FP32/INT8/INT16, widths 32/64/128, layered/model-packed weights). Manifest: `status: complete`, started `2026-09-20T17:42:26Z`, completed `2026-09-20T22:07:53Z`, elapsed 15,926.6 s; Python 3.13.3, CPU, gcc 15.2.0. Contains `manifest.json`, `experiment_and_data_inventory.md`, `report_analysis_explained_weightsandactivations.html` (0.52 MB), `report_analysis_detailed.html` (0.35 MB), `report_analysis.html`, `report/index.html`, `model_summary.csv`, `activation_model_summary.csv`, `layer_summary.csv`, `layer_family_summary.csv`, `activation_module_summary.csv`, `pattern_histograms.csv` (12.7 MB), histograms, `activation_summary.csv` (2,622.1 MB), `activation_block_size_histograms.csv` (123.6 MB), `activation_bdi_fpc_difference_histograms.csv` (64.2 MB), and `plots/`. |
| `activation_all_models_smoke/` | 8 | 27.4 MB | Earlier smoke run |
| `activation_invocation_smoke/` | 8 | 0.4 MB | Earlier smoke run |
| `activation_smoke/` | 25 | 6.9 MB | Earlier smoke run with report/plots |
| `bdi_fpc_layer_smoke/` | 107 | 17.9 MB | Earlier smoke run |
| `bdi_fpc_smoke/` | 24 | 1.8 MB | Earlier smoke run |
| `weight_compatibility_smoke/` | 7 | 0.1 MB | Earlier smoke run |
| `weights_activations_combined_smoke/` | 40 | 4.7 MB | Earlier smoke run |
| `weights_activations_combined_smoke_final/` | 40 | 4.7 MB | Earlier smoke run |

`D:\Results\bdi_fpc` is the full output behind the legacy professor package (`Compression_Study_Professor_Package`). Its `manifest.json` records source `BDICompression/compression.c` SHA-256 `40726e74a8aad3df2e8a337d1684ee32c41c5c29fbbf00f15337f38091efafe2` at run time, all arguments, dataset hashes, 100 selected test IDs and environment. It is valuable as preserved legacy raw data, but is **not** a physical-stream validation and should not be mixed with `Results3`. The curated archive includes only a small summary selection from `D:\Results\bdi_fpc` (inventory, manifest, reports, model summaries); full raw remains on D:.

## 4. Report and table quick reference

| Question | Where to look first |
|---|---|
| Main validated narrative and charts | `professor_report/report_professor.html` / `.pdf`; supplement `report_professor_supplement.html` / `.pdf` |
| Latest methods and limitations in report form | `professor_report/methodology.md`, `professor_report/findings.md`, `professor_report/required_followup_experiments.md` |
| Every experiment family in one report | `experiments_report_v2/experiments_report_v2.html` / `.pdf` |
| Tail/worst-case findings | `experiments_report_v2/tail_compression_findings.md`; tables in `experiments_report_v2/tables/tail_compression/` (workspace); standalone PDF `tail_compression_figures.pdf` |
| Focused BDI vs FPC decision guidance | `bdi_fpc_comparison/bdi_fpc_comparison_comprehensive.md` / `.pdf`; companion `bdi_fpc_comparison.md` |
| Legacy explained/technical reports | `Compression_Study_Professor_Package/01_Reports/01_Explained_Report.html`, `02_Technical_Results_Report.html` |
| All-model width best values | `Results3/weight_widths_all_models_20261019/tables/best_measured_widths.csv` and `physical_sizes.csv` |
| All full-test accuracy numbers | `Results3/full_accuracy_20261019/accuracy.csv`, `ablation.csv`, `accuracy_storage.csv`, `report.html` |
| Validated physical sizes and legacy replay | `Results3/validated_20261014/tables/physical_sizes.csv`, `legacy_same_source.csv`, `redundancy.csv`, `accuracy.csv`, `worst_blocks.csv` |
| Checkpoint audit | `Results3/convnext_checkpoint_audit_20261020/findings.md`, `audit.json`, `parameter_audit.json` |
| Provenance / hashes | Batch `plan.json`, `reproducibility_inventory.json`, `verification.json`, `source_inventory.json`, `code_provenance.json`; legacy `PACKAGE_MANIFEST.csv`, `05_Experiment_Configuration/` |
| Phase-1 preview and smoke | `Results2/phase1_preview/report_professor_preview.html` / `_v2.html`, `Results2/phase1_smoke_v2/`, `Results2/phase1_smoke/`; `compression_analysis/PHASE1_REPORTING.md` |

## 5. What is intentionally not tracked in Git

The `.gitignore` excludes:

- `/Results/` (historical), `/Results2/`, `/Results3/`, `/.sweep_test_tmp/`, `/FH_Research_Handover_*.zip`
- `/Compression_Study_Professor_Package/03_Histograms_and_Distributions/` and `/07_Raw_Results/` (legacy heavy raw/histograms; report and key results remain tracked)
- `/experiments_report_v2/tables/` (includes the 132.6 MB `source_histograms.csv`, above GitHub's 100 MB limit) and `/experiments_report_v2/qa/`
- `/bdi_fpc_comparison/comprehensive_qa/`
- `/professor_report/qa/` and `/professor_report/versions/` (QA screenshots and superseded pre-experiment snapshot; kept locally and not needed for reading current reports)
- `/Data Compression/Datasets/`, `/Data Compression/CIPHER_models/checkpoint/`, `/Data Compression/CIPHER_models/weights_import/`
- `/.analysis_deps/`, Python caches, build outputs (`build/`, `*.dll` etc.), editor/OS metadata

`Results3`'s raw data and large `experiments_report_v2/tables` are therefore **not on GitHub**. The professor/reviewer gets the conclusions, reports, tables (most), code and reproduction scripts from Git + curated Drive zip, and can request/access raw folders from the original workspace or a separate Drive/raw upload. See `06_DRIVE_UPLOAD_AND_PACKAGE.md`.

## 6. Integrity and immutability conventions

- Never modify completed evidence directories in place. Their `plan.json`, source hashes, `status.json`, verification logs and file inventories are part of the proof.
- Existing results are preserved across version changes: legacy `Results/bdi_fpc` (now `D:\Results\bdi_fpc`) and `Compression_Study_Professor_Package`; Phase-1 preview/smoke in `Results2`; validated/width/accuracy in `Results3`; report snapshots in `professor_report/versions/2026-10-14_before_experiments/`.
- The incomplete validated shard `googlenet_weights_fp32_dynamic_64` is preserved but excluded from completed summaries.
- `verification_partial.json` in `full_accuracy_20261019` is superseded by `verification.json` (passed 99/99).
- Checkpoint/dataset hashes appear in batch plans and reproducibility inventories; verify them before resuming any batch on another machine.
