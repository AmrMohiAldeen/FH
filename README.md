# FH — BDI/FPC lossless compression of DNN weights and activations

This repository contains a research study of lossless block compression for deep-neural-network weights and activations. It compares **Base-Delta-Immediate (BDI)** and **Frequent Pattern Compression (FPC)** on CIFAR-10 classifiers from the CIPHER model set, with separate stages for size estimation, physical stream emission/round-trip checks, quantization, accuracy simulation, and tail/redundancy analysis.

> **Handover status (30 December 2026).** Research activity is paused and the work is handed over in its current state. No new experiments were run for handover; the handover documents report only results already saved on disk. **Start with [`HANDOVER/README.md`](HANDOVER/README.md).**

## Quick links

- **Handover index and status:** [`HANDOVER/README.md`](HANDOVER/README.md)
- **What was done and how:** [`HANDOVER/01_RESEARCH_LOG_AND_METHODS.md`](HANDOVER/01_RESEARCH_LOG_AND_METHODS.md)
- **All main results and findings:** [`HANDOVER/02_RESULTS_AND_FINDINGS.md`](HANDOVER/02_RESULTS_AND_FINDINGS.md)
- **How to reproduce / verify:** [`HANDOVER/03_REPRODUCIBILITY.md`](HANDOVER/03_REPRODUCIBILITY.md)
- **Where every artifact lives:** [`HANDOVER/04_DATA_AND_ARTIFACT_MAP.md`](HANDOVER/04_DATA_AND_ARTIFACT_MAP.md)
- **Limitations and next experiments:** [`HANDOVER/05_LIMITATIONS_AND_NEXT_STEPS.md`](HANDOVER/05_LIMITATIONS_AND_NEXT_STEPS.md)
- **Drive package instructions:** [`HANDOVER/06_DRIVE_UPLOAD_AND_PACKAGE.md`](HANDOVER/06_DRIVE_UPLOAD_AND_PACKAGE.md)
- **Email draft:** [`HANDOVER/07_EMAIL_TO_PROFESSOR.md`](HANDOVER/07_EMAIL_TO_PROFESSOR.md)
- **Latest professor-facing report:** [`professor_report/report_professor.html`](professor_report/report_professor.html) / [`report_professor.pdf`](professor_report/report_professor.pdf)
- **Consolidated all-experiment report:** [`experiments_report_v2/experiments_report_v2.html`](experiments_report_v2/experiments_report_v2.html) / [`experiments_report_v2.pdf`](experiments_report_v2/experiments_report_v2.pdf)
- **Focused BDI-vs-FPC comparison:** [`bdi_fpc_comparison/bdi_fpc_comparison_comprehensive.md`](bdi_fpc_comparison/bdi_fpc_comparison_comprehensive.md) / [`bdi_fpc_comparison_comprehensive.pdf`](bdi_fpc_comparison/bdi_fpc_comparison_comprehensive.pdf)
- **Code package documentation:** [`compression_analysis/README.md`](compression_analysis/README.md)

## Repository layout

| Path | Contents |
|---|---|
| `compression_analysis/` | Python research package: codecs, quantizers, model loading, runners, verifiers, reports, tests, C/C++ accelerator sources |
| `professor_report/` | Validated professor report (HTML/PDF), supplement, methodology, findings, figures, tables, QA and version snapshot |
| `experiments_report_v2/` | Consolidated report of all experiment families, tail analysis, figures, and large tables/QA |
| `bdi_fpc_comparison/` | Focused BDI-vs-FPC report, figures, CSVs and build scripts |
| `Compression_Study_Professor_Package/` | Older legacy estimator report package (HTML reports, key CSVs, notes; large raw/histograms excluded from Git) |
| `Results3/` | Canonical new output batches (validated, physical widths, full accuracy, ConvNeXt audit). Mostly raw data; ignored by Git and too large for the curated archive. |
| `Results2/` | Phase-1 synthetic preview, normalized-v2 smoke data, and reporting validation. Ignored by Git. |
| `Data Compression/` | CIPHER reference code, model definitions, datasets and checkpoints. Datasets/checkpoints are ignored by Git and supplied separately. |
| `BDICompression/` | Upstream CMU-SAFARI BDI reference implementation (nested Git checkout; unchanged). |
| `PHASE1_COMMAND_BEHAVIOR.md` | Exact Phase-1 CLI/schema behavior and caveats. |
| `HANDOVER/` | Handover documentation created for the professor and the next student. |

## Important cautions before using results

1. **Do not pool experiment versions.** The legacy C-estimator results (`Compression_Study_Professor_Package`, `D:\Results\bdi_fpc`) are estimates, not emitted streams. Validated physical results (`Results3/validated_20261014`, the width sweeps, `experiments_report_v2`, `bdi_fpc_comparison`) use different codec implementations and accounting. Phase-1 preview data is synthetic; Phase-1 smoke data is a tiny bounded check.
2. **Weak checkpoints remain unresolved.** ConvNeXtV2 Nano reproduces 8.03% FP32 test accuracy and shows initialization-like parameter defaults. CCT (9.47%), DenseNet121 (10.00%), MobileNetV2 (10.46%) and MobileNetV4 (10.00%) are also near chance in the full-test baseline. Their quantized accuracy/compression results do not establish useful trained-model behaviour.
3. **Quantization accuracy was simulated in floating point** with rounded/dequantized weights and activations; native integer kernels, hardware timing/energy, and full all-model activation sweeps were not measured.
4. **Large raw outputs are not in Git.** `Results3/` is about 23 GB, `Data Compression/` about 779 MB, and the legacy package's raw/histogram directories about 3.1 GB. They remain in the workspace (and are available in the Drive/raw delivery described in handover) but are intentionally excluded from the Git repository.

## Minimal setup for reading reports

The HTML reports are self-contained and open in any modern browser. No Python environment is needed to read them. For running existing code, see [`HANDOVER/03_REPRODUCIBILITY.md`](HANDOVER/03_REPRODUCIBILITY.md); checkpoints and CIFAR-10 must be placed at the paths documented there, and the existing `.analysis_deps` environment or an equivalent Python 3.12 environment is required.
