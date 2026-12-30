# 03 — Reproducibility guide

This guide documents the environment, data placement, and exact commands recorded for the experiments already completed. Most experiments are expensive and several are already complete. **Do not rerun a completed batch merely to inspect its results.** Read the saved CSVs/HTML first. If you change code, data, a checkpoint, or a configuration, use a **fresh `--output` directory** and treat the result as a new experiment identity.

All commands are for Windows PowerShell 5.1 from the workspace root:

```powershell
Set-Location 'C:\Users\Pc\Desktop\AUS\FH'
```

## 1. Environment

### Main environment used for the October 2026 runs

- **Python:** `3.12.0` at `C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe`
- **Isolated dependencies:** `.analysis_deps\` in the workspace root (about 845 MB, gitignored). The recorded validated run used this environment via `PYTHONPATH`.
- **Platform:** Windows 11 x64, CPU-only (no GPU available; `torch` CPU build). The legacy package records Python 3.13.3, `torch 2.14.0+cpu`, `torchvision 0.29.0+cpu`, `numpy 2.3.5`, `pandas 2.3.3`, `matplotlib 3.11.2`, GCC `gcc.EXE (Rev13, MSYS2) 15.2.0`. The validated/width runs record Python 3.12 and the same style of packages in their reproducibility inventories.
- **Extra tooling for PDF export / QA (optional):** Node with `NODE_PATH` pointed at the local Codex runtime dependencies and the runtime Python for `inspect_pdf.py`; paths are machine-specific and documented in the report READMEs. HTML reports are self-contained and need no server.

PowerShell setup used below:

```powershell
$env:PYTHONPATH = (Resolve-Path .analysis_deps).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$py = 'C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe'
```

Dependencies are listed in `compression_analysis/requirements.txt` (includes `duckdb`). The legacy package copied an older requirements snapshot in `Compression_Study_Professor_Package/06_Reproducibility/`.

### Preflight health checks (only if setting up a new machine)

```powershell
& $py -c "import numpy, pandas, pyarrow, torch, torchvision; print(numpy.__version__, pandas.__version__, torch.__version__)"
& $py -m unittest discover -s compression_analysis/tests -v
```

Saved logs already exist for prior runs, including `Results3/validated_20261014/unit_tests.log` (12 tests), `Results3/weight_widths_20261019/tests.log`, and `Results3/weight_widths_all_models_20261019/tests.log` (23 tests passed). Avoid starting the full test/output suite unless you are changing code.

## 2. Data and checkpoints (excluded from Git)

`Data Compression/` is about 779 MB total on the original machine. The large inputs are intentionally in `.gitignore`:

| Required path | Contents | Notes |
|---|---|---|
| `Data Compression/CIPHER_models/checkpoint/` | Nine `.pt` checkpoints listed in `HANDOVER/01_RESEARCH_LOG_AND_METHODS.md` | Not in Git; copy from the original workspace/Drive or reconstruct from the source CIPHER materials |
| `Data Compression/Datasets/Datasets/cifar10/cifar-10-batches-py/` | CIFAR-10 Python batches, including `test_batch` | Not in Git; standard CIFAR-10 Python archive. Test batch SHA-256 recorded as `f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831` |
| `Data Compression/CIPHER_models/cifar10_models/` | Local model definitions (tracked source) | Strict incoming state-dict names must match |
| `Data Compression/CIPHER-PCM-DNN-Weight-Compression-main/` | Upstream CIPHER reference material | Tracked/available in workspace |
| `BDICompression/compression.c` | Upstream CMU-SAFARI BDI reference C code | Nested checkout; do not modify for reproducibility (the workspace cleanup restored its original content) |

On a different machine, copy `Data Compression\Datasets` and `Data Compression\CIPHER_models\checkpoint` into the same relative locations. Checkpoint identities are pinned in `plan.json`/reproducibility inventories; a changed checkpoint hash will (and should) fail a resume check.

**Disk warning:** `Results3` is about 23 GB, `Compression_Study_Professor_Package` about 3.18 GB, and `Data Compression` about 779 MB. The C: drive had roughly 22 GB free at handover. Do not extract/copy the full raw outputs into C: without archiving or streaming from Drive/another drive.

## 3. Reading existing results (no execution)

Open directly in a browser:

- `professor_report/report_professor.html` — main validated report, 15 sections. PDF: `report_professor.pdf`.
- `professor_report/report_professor_supplement.html` — detailed supplement/atlas; PDF alongside.
- `experiments_report_v2/experiments_report_v2.html` — consolidated all-experiment report; PDF alongside.
- `bdi_fpc_comparison/bdi_fpc_comparison_comprehensive.html` (or `.md`/`.pdf`).
- `Compression_Study_Professor_Package/01_Reports/01_Explained_Report.html` — legacy explained report.
- `Results3/validated_20261014/tables/*.csv`, `Results3/full_accuracy_20261019/accuracy.csv`, `Results3/weight_widths_all_models_20261019/tables/best_measured_widths.csv`, and `experiments_report_v2/tables/tail_compression/` for machine-readable numbers.

## 4. Validated physical + accuracy follow-up (14 October 2026; complete)

Source README: `Results3/validated_20261014/README.md`. Commands recorded there (each resumes compatible completed shards; never overwrites completed artifacts):

```powershell
$env:PYTHONPATH = (Resolve-Path .analysis_deps).Path
$env:PYTHONDONTWRITEBYTECODE = 1
$py = 'C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe'

# Targeted unit tests
& $py -m unittest compression_analysis.tests.test_validated_experiments compression_analysis.tests.test_codecs -v

# Physical configurations (complete weights / activations; see results README for scope)
& $py -m compression_analysis.validated_experiments
& $py -m compression_analysis.validated_experiments --models googlenet,inception_v3,convnextv2_nano --representations int8 --widths 64 --channel
& $py -m compression_analysis.validated_experiments --models googlenet --representations int16 --widths 64
& $py -m compression_analysis.validated_experiments --role activations --models mobilenet_v4,googlenet,inception_v3,convnextv2_nano --widths 64
& $py -m compression_analysis.validated_experiments --role activations --models inception_v3 --widths 64 --activation-extra-layer Mixed_7c.branch3x3_2b.bn

# Accuracy simulations and full-test FP32 baselines
& $py -m compression_analysis.accuracy_validation
& $py -m compression_analysis.accuracy_validation --samples all --policies fp32 --output Results3/validated_20261014/accuracy_full_fp32

# Analysis, replay, metadata, independent checks
& $py -m compression_analysis.validated_analysis
& $py -m compression_analysis.legacy_replay
& $py -m compression_analysis.record_scale_directories
& $py -m compression_analysis.verify_validated_results

# Report regeneration
& $py professor_report/validated_documentation.py
& $py professor_report/validated_report.py
```

Notes from the recorded run:

- The actual physical run included 58 completed shards; an incomplete preserved configuration (`googlenet_weights_fp32_dynamic_64`) is not used in summaries.
- Verification record: `Results3/validated_20261014/verification.json` (`passed`, 11,863 checks, 2,082,232 blocks), `reproducibility_inventory.json` (46 preservation checks, source hashes), `legacy_replay_validation.json`, `scale_directory_validation.json`.
- Outputs: `Results3/validated_20261014/{raw,tables,accuracy,accuracy_full_fp32,activation_sources}`. Raw and activation sources are large (~676 MB raw, ~20 MB activation sources); curated archive includes summary tables/accuracy only.

## 5. Physical weight-width sweeps (19 October 2026; complete)

Source READMEs: `Results3/weight_widths_20261019/README.md` and `Results3/weight_widths_all_models_20261019/README.md`. The all-model command resumes/reuses compatible completed configurations across `Results3`; it never copies or recompresses completed work.

```powershell
$env:PYTHONPATH = (Resolve-Path .analysis_deps).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$py = 'C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe'
$out = 'Results3/weight_widths_all_models_20261019'

& $py -m unittest compression_analysis.tests.test_weight_width_sweep compression_analysis.tests.test_validated_experiments compression_analysis.tests.test_codecs -v
& $py -m compression_analysis.weight_width_sweep --models all --output $out --plan-only
& $py -u -m compression_analysis.weight_width_sweep --models all --output $out --workers 4
& $py -u -m compression_analysis.verify_weight_width_sweep --output $out
& $py -u -m compression_analysis.verify_weight_width_sweep --output $out --resume-only
& $py -m compression_analysis.weight_width_report --output $out
```

For the earlier two-model GoogLeNet/Inception batch, run the same commands with `--models googlenet,inception_v3 --output Results3/weight_widths_20261019`.

Recorded evidence:

- `weight_widths_20261019/status.json`: complete; 48 configs (43 new, 5 references); 26,691,768 observations.
- `weight_widths_all_models_20261019/status.json`: complete; 216 configs (130 new, 86 references); 83,729,539 observations.
- `weight_widths_all_models_20261019/verification.json`: passed; 56,398,725 new rows; 1,966 source reconstructions; 488,484 independent stream decodes; 23 tests passed; restart audit executed zero encoder/source-generation/codec tasks.
- Output layout: `plan.json` immutable matrix, `sources/` (represented tensor bytes/scales), `raw/` (partitioned block data/manifests, largest part), `tables/physical_sizes.csv`, `tables/best_measured_widths.csv`, `tables/experiment_scope.csv`, `figures/`, `report.html`, `findings.md`. Curated archive includes tables/reports/figures but **not** `raw/` (21.7 GB across both width batches) or `sources/` (about 518 MB).

## 6. Full-test accuracy and controlled INT8 grid (19 October 2026; complete, verified)

Source README: `Results3/full_accuracy_20261019/README.md`.

```powershell
$env:PYTHONPATH = (Resolve-Path .analysis_deps).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$py = 'C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe'
& $py -m compression_analysis.full_accuracy
& $py -m compression_analysis.verify_full_accuracy
```

- `status.json`: complete, 99/99 evaluations, 942,000 new predictions, 48,000 reused. A single OS-owned lock prevents concurrent runs; predictions commit after batches of up to 16 missing images, so restart reuses committed batches and may only recompute the interrupted batch.
- `verification.json`: passed, 99 verified, 990,000 predictions, 48,000 reused, checks data/checkpoint identities, artifact hashes, unique exact population, labels/classes, independent correctness, partition reconstruction and clipping totals. (`verification_partial.json` is the superseded intermediate result.)
- Do not modify `plan.json` or code and resume into this directory; use a new `--output` for changed inputs/code. Outputs include per-policy `*_predictions.npz` and JSON summaries, `accuracy.csv`, `ablation.csv`, `accuracy_storage.csv`, `report.html`.
- `parts/` (~61 MB) contains resumable batch logs/commits and is not included in the curated archive; all final artifacts/CSVs are included.

## 7. ConvNeXt checkpoint audit (20 October 2026; complete)

Source: `Results3/convnext_checkpoint_audit_20261020/` and `compression_analysis/README.md`.

```powershell
$env:PYTHONPATH = (Resolve-Path .analysis_deps).Path
$py = 'C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe'
& $py -m compression_analysis.checkpoint_audit
```

Use a fresh `--output` for changed inputs/code. Audit outputs: `audit.json`, `parameter_audit.json`, `training_diagnostics.csv/.json`, `plan.json`, `source_inventory.json`, `parts/` (per-batch logits), `findings.md`, `status.json`.

## 8. Tail / worst-case analysis (20 October 2026; complete)

Source: `experiments_report_v2/README.md`. This reads existing results; it does not invoke any codec or model inference.

```powershell
& 'C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe' experiments_report_v2/tail_analysis.py --rehash
& 'C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe' experiments_report_v2/verify_tail_analysis.py
```

Optional report/PDF rebuild commands (from the README):

```powershell
$env:PYTHONPATH = (Resolve-Path .analysis_deps).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe' experiments_report_v2/build_report.py
$env:NODE_PATH = 'C:\Users\Pc\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\node_modules'
& 'C:\Users\Pc\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\bin\node.exe' experiments_report_v2/export_pdf.cjs
$env:PYTHONPATH = ''
& 'C:\Users\Pc\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' experiments_report_v2/review_tail_artifacts.py
```

Large `tables/tail_compression/`, `tables/`, and `qa/` (~360 MB together) remain in the workspace and are excluded from the curated zip/Git; reports HTML/PDF embed the key findings and figures.

## 9. Phase-1 pipeline (synthetic preview and smoke only; full real run not done)

Source: `compression_analysis/README.md`, `compression_analysis/PHASE1_REPORTING.md`, `PHASE1_COMMAND_BEHAVIOR.md`.

Preview (synthetic; safe to regenerate into a fresh directory):

```powershell
$env:PYTHONPATH = (Resolve-Path .analysis_deps).Path
$py = 'C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe'
& $py -m compression_analysis.phase1_reporting --mode preview --seed 20260928 --output Results2/phase1_preview
```

Real full command (not yet run; very large; use a fresh output directory, the runner now refuses to overwrite existing output):

```powershell
& $py -m compression_analysis.phase1 --models all --data weights,activations --activation-samples 256 --representations fp32,int32,int16,int8 --block-sizes 2,4,8,16,32,64,128,256,512 --seed 20260921 --device auto --output Results2/phase1
```

After a real run completes, generate the real report with:

```powershell
& $py -m compression_analysis.phase1_reporting --mode real --input Results2/phase1
```

Bounded smoke example (already preserved in `Results2/phase1_smoke_v2` / `phase1_smoke`):

```powershell
& $py -m compression_analysis.phase1 --models resnet18 --data weights,activations --activation-samples 2 --representations fp32,int32,int16,int8 --block-sizes 2,4,8,16,32,64,128,256,512 --seed 20260921 --device auto --output Results2/phase1_smoke --max-tensors-per-model 4 --max-activation-tensors-per-sample 4 --max-source-bytes-per-tensor 512
```

Do not run `phase1_reporting --mode real --input Results2/phase1_preview`; preview data is synthetic and the reporter rejects synthetic sources in real mode.

## 10. Legacy estimator reproduction (optional, older version)

Source: `Compression_Study_Professor_Package/05_Experiment_Configuration/commands_used.txt` and `06_Reproducibility/README_REPRODUCE.md`. Requires the legacy Python 3.13 environment with packages installed and `gcc` on PATH (or use `.analysis_deps` if compatible). Example commands from the package:

```powershell
python -m compression_analysis.run --models all --representations fp32,int8,int16 --scope weights --primary-block-size 64 --block-sizes 32,64,128 --layouts layer-aligned,model-packed --plots all --output Results/bdi_fpc
python -m compression_analysis.run --models all --data weights,activations --activation-samples 100 --representations fp32,int8,int16 --primary-block-size 64 --block-sizes 32,64,128 --layouts layer-aligned,model-packed --plots all --output Results/bdi_fpc
python 06_Reproducibility/analysis_scripts/build_professor_package.py
```

These regenerate the legacy report only. They are not on the current validated path and should not be mixed with `Results3` outputs. The `Compression_Study_Professor_Package` raw outputs and `D:\Results\bdi_fpc` are preserved; do not overwrite them.

## 11. PDF export and QA (existing report tooling)

From `professor_report/README.md` (optional, machine-specific Node path):

```powershell
$env:NODE_PATH = 'C:\Users\Pc\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\node_modules'
$node = 'C:\Users\Pc\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\bin\node.exe'
& $node professor_report/export_pdf.cjs
& $node professor_report/verify_layout.cjs
$env:PYTHONPATH = ''
& 'C:\Users\Pc\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' professor_report/inspect_pdf.py
```

The main professor report HTML/PDF is the latest validated report; the superseded snapshot is in `professor_report/versions/2026-10-14_before_experiments/`. The consolidated report builders are `experiments_report_v2/build_report.py` and `bdi_fpc_comparison/build_*.py`; they read existing measurements and do not rerun inference or compression.

## 12. Interpreting status files and failures

- `status.json` is authoritative for completion of width/accuracy batches. Do not infer completion from the presence of partial files; incomplete shards are excluded.
- `plan.json` pins checkpoints, dataset, source code and runtime; a mismatch must stop a resume. Use fresh output directories for changed conditions.
- `verification_partial.json` (if present alongside final `verification.json`) is historical; final verification wins. For full accuracy, final `verification.json` is present and passed.
- Every codec run writes actual stream bytes; if a run was interrupted mid-shard, rerun the same command to resume compatible work. Do not hand-edit Parquet, plan, or manifest files.
- `BDICompression/` is a nested external checkout pinned to upstream commit `48af86b096e8925c6cd6847e3c2511e481937cfe` (`.gitmodules` points to `https://github.com/CMU-SAFARI/BDICompression.git`); keep it unchanged.
- On a fresh clone, initialize it with `git submodule update --init --recursive`. If Git shows `BDICompression` modified, restore its blank-line-only working tree change with `git -C BDICompression checkout -- compression.c` (done during handover cleanup) rather than committing inside the upstream clone.
