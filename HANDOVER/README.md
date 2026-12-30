# FH research handover

**Prepared:** 30 December 2026  
**Author / contact:** Amr Mohi Aldeen — `amrmohi117@gmail.com`  
**Workspace:** `C:\Users\Pc\Desktop\AUS\FH`  
**GitHub remote:** `git@github.com:AmrMohiAldeen/FH.git` (branch `master`)

This folder is the entry point for the professor and for any student who continues the work. It explains what was studied, every experiment that was run, all measured findings, what is still unfinished, how to reproduce or extend the work, and where every artifact lives. **No new experiments, model inference, or codec runs were performed to prepare this handover**; all numbers are copied from results already saved in the workspace and `D:\Results`. During handover, the existing full-accuracy artifact verifier was run once and wrote `Results3/full_accuracy_20261019/verification.json` (`passed`, 99/99); it checks existing prediction artifacts and does not rerun inference or compression.

## Status at handover

Research activity is paused because the author's new startup now demands all available time. The work is left in a usable, documented state rather than partially deleted or silently abandoned.

### At a glance

- **Research question:** How much do lossless BDI and FPC block compression reduce DNN weight and activation footprints, and how do codec choice, quantization, block width, location, and representation affect the answer?
- **Models:** Nine CIFAR-10 image classifiers from CIPHER: CCT-7/3x1, ConvNeXtV2 Nano, DenseNet121, GoogLeNet, InceptionV3, MobileNetV2, MobileNetV4, ResNet18, VGG16-BN.
- **Work completed:**
  1. Legacy nine-model estimator study on weights and 100 activation inputs, with reports and package (`Compression_Study_Professor_Package`, also `D:\Results`).
  2. Phase-1 normalized-v2 pipeline with synthetic preview and smoke tests; **the full real Phase-1 run was never done**.
  3. Validated physical-stream study (58 configurations, 2,082,232 blocks) plus executable floating-point quantization accuracy simulation and full-test FP32 baselines.
  4. Complete physical weight-width sweep for all nine models: **216 configurations, 83,729,539 block observations**, six widths, four representation/policy combinations.
  5. Full-test accuracy for all nine models × eleven forward policies: **99/99 evaluations complete**, 990,000 predictions (942,000 newly computed, 48,000 reused), 10,000 test images each. Independent verification passed for all 99 evaluations (`verification.json`: `status: passed`, `verified: 99`, 990,000 predictions, including 48,000 reused predictions checked).
  6. ConvNeXtV2 Nano checkpoint audit: reproduced the 8.03% FP32 baseline and found strong evidence of an initialization-like supplied checkpoint.
  7. Tail and worst-case analysis across 231 configurations / 1,350 complete-block codec-format populations; consolidated `experiments_report_v2`.
  8. BDI-vs-FPC comprehensive comparison built from existing measurements (no new encoding).
- **Main positive finding:** FPC materially compresses the highly sparse GoogLeNet and InceptionV3 INT8 weights (about 59% and 71% savings at 64-byte packed blocks; best whole-tensor measured widths about 59% and 71% including tails/scales). ResNet18 gains about 7% with FPC. BDI is competitive only on patterns with a shared base or repeated values.
- **Main negative finding:** Most of the other models barely compress or expand under both codecs (CCT, ConvNeXtV2 Nano, MobileNetV2/V4: roughly −1.5% to +1.3% across best widths; BDI on ResNet18 expands). A single nine-model average hides this model dependence.
- **Main external issue:** The supplied ConvNeXtV2 Nano checkpoint appears untrained/initialization-like, and several other checkpoints have near-chance FP32 baselines. Trained-checkpoint provenance must be resolved before architecture-level claims.
- **Main scope limits:** Accuracy results are floating-point simulations of quantized weights/activations, not native integer kernels or hardware measurements. Complete activation physical sweeps across all models and widths are not done. The full-accuracy batch passed independent verification (`verification.json`, 99/99); `verification_partial.json` is a superseded intermediate check preserved in the same directory.

## Reading order

| Order | File | Why read it |
|---:|---|---|
| 1 | [README.md](README.md) | This overview, status audit, and index |
| 2 | [01_RESEARCH_LOG_AND_METHODS.md](01_RESEARCH_LOG_AND_METHODS.md) | Research questions, data/models, codec versions, quantizers, chronological record of work |
| 3 | [02_RESULTS_AND_FINDINGS.md](02_RESULTS_AND_FINDINGS.md) | All main results tables, findings, negative results and evidence caveats |
| 4 | [03_REPRODUCIBILITY.md](03_REPRODUCIBILITY.md) | Environment, paths, exact commands, resume rules, verification and report rebuilding |
| 5 | [04_DATA_AND_ARTIFACT_MAP.md](04_DATA_AND_ARTIFACT_MAP.md) | Every directory, size, canonical status, what is in Git vs external storage, `D:\Results` inventory |
| 6 | [05_LIMITATIONS_AND_NEXT_STEPS.md](05_LIMITATIONS_AND_NEXT_STEPS.md) | What cannot be claimed, pitfalls to avoid, prioritized research plan for a new student |
| 7 | [06_DRIVE_UPLOAD_AND_PACKAGE.md](06_DRIVE_UPLOAD_AND_PACKAGE.md) | What to upload/send, curated zip contents, raw-data upload options |
| 8 | [07_EMAIL_TO_PROFESSOR.md](07_EMAIL_TO_PROFESSOR.md) | Draft email explaining the pause and pointing to the handover |

## Primary reports (already existing)

- **Professor report (latest validated version):** `professor_report/report_professor.html` and `.pdf`; supplement `report_professor_supplement.html/.pdf`; methodology `professor_report/methodology.md`; findings `professor_report/findings.md`; follow-up specification `professor_report/required_followup_experiments.md`.
- **Consolidated all-experiment report:** `experiments_report_v2/experiments_report_v2.html` and `.pdf`; tail findings `experiments_report_v2/tail_compression_findings.md`; run register `experiments_report_v2/run_register.json`.
- **Focused BDI vs FPC comparison:** `bdi_fpc_comparison/bdi_fpc_comparison_comprehensive.html` (PDF/MD alongside).
- **Legacy package:** `Compression_Study_Professor_Package/01_Reports/01_Explained_Report.html` and `02_Technical_Results_Report.html`.

## Canonical data locations

| Data | Location | Status |
|---|---|---|
| Validated physical + 1k accuracy batch | `Results3/validated_20261014/` | Complete for its scoped 58 configurations; 726 MB |
| Physical weight-width sweep, GoogLeNet + Inception | `Results3/weight_widths_20261019/` | Complete; 48 configs; 6.13 GB |
| Physical weight-width sweep, all nine models | `Results3/weight_widths_all_models_20261019/` | Complete; 216 configs total (130 new + 86 reused); 16.06 GB |
| Full-test accuracy, 99 evaluations | `Results3/full_accuracy_20261019/` | Complete (`status.json`); 74.7 MB; independent verification passed 99/99 (`verification.json`). The batch-local `findings.md` is a stale in-progress snapshot; use `status.json`, `accuracy.csv`, `report.html`, and `verification.json`. |
| ConvNeXt checkpoint audit | `Results3/convnext_checkpoint_audit_20261020/` | Complete; 1.1 MB |
| Phase-1 synthetic preview / smoke / reporting validation | `Results2/` | Preview synthetic; smoke bounded; no full real Phase-1 dataset |
| Legacy estimator outputs | `D:\Results\bdi_fpc/` and `Compression_Study_Professor_Package/` | Preserved; estimated sizes only, not physical streams |

## Curated package for Drive

A curated archive is prepared at the workspace root:

`C:\Users\Pc\Desktop\AUS\FH\FH_Research_Handover_2026-12-30.zip`

It contains these handover documents, the cleaned code/docs, the main HTML/PDF reports, selected tables/figures, and lightweight summaries/provenance — not the multi-GB raw folders. See [06_DRIVE_UPLOAD_AND_PACKAGE.md](06_DRIVE_UPLOAD_AND_PACKAGE.md) for exact contents and raw-data upload guidance. The raw outputs remain in the workspace and on `D:\Results`; checkpoints/datasets are separate inputs under `Data Compression/`.

## What was not done (short list)

- Complete real Phase-1 normalized-v2 run.
- Complete physical activation width sweeps across all models, locations and six widths.
- Native integer kernels, actual quantized activation traces, QAT/production calibration.
- Resolution of weak/init-like checkpoints (especially ConvNeXtV2 Nano and other near-chance baselines).
- Cross-checkpoint / new-seed generalization of layer/location predictors.
- Achieved deduplication/reference codec and deployment-container accounting.
- Hardware lifetime/traffic/allocation simulation, latency, bandwidth, energy measurements.
- Git push of the final cleanup commit (the commit is prepared locally; see handover checklist in the final message).

## Handover checklist for the next person

1. Open the three HTML reports above and confirm they match the summaries in this folder.
2. Copy `Data Compression/Datasets/` and `Data Compression/CIPHER_models/checkpoint/` if working on a different machine (both are intentionally excluded from Git).
3. Use a **fresh output directory** for any changed code, data or configuration; completed batches are immutable evidence.
4. Read [05_LIMITATIONS_AND_NEXT_STEPS.md](05_LIMITATIONS_AND_NEXT_STEPS.md) before proposing new experiments, especially the checkpoint-provenance and codec-version pitfalls.
5. Keep `D:\Results` and `Results3/` raw folders separate from Git; use the curated archive for sharing and Drive for large raw data.
