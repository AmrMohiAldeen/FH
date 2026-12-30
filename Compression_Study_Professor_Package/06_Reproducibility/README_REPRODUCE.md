# Reproducing the compression study

## Requirements

- Python 3.10 or newer. The completed run used `3.13.3 (tags/v3.13.3:6280bb5, Apr  8 2025, 14:47:33) [MSC v.1943 64 bit (AMD64)]`.
- A C compiler on `PATH` (`gcc` or `clang`). The completed run used `gcc.EXE (Rev13, Built by MSYS2 project) 15.2.0`.
- Python packages listed in `requirements.txt`.
- Repository root containing `compression_analysis/`, `BDICompression/compression.c`, CIPHER model sources, checkpoints and CIFAR-10 data.

## Install

```powershell
python -m pip install -r 06_Reproducibility/requirements.txt
```

## Commands

```powershell
# Run from the repository root.

# Weights-only run
python -m compression_analysis.run --models all --representations fp32,int8,int16 --scope weights --primary-block-size 64 --block-sizes 32,64,128 --layouts layer-aligned,model-packed --plots all --output Results/bdi_fpc

# Weights + 100 activation inputs (completed run represented by this package)
python -m compression_analysis.run --models all --data weights,activations --activation-samples 100 --representations fp32,int8,int16 --primary-block-size 64 --block-sizes 32,64,128 --layouts layer-aligned,model-packed --plots all --output Results/bdi_fpc
```

Expected raw outputs are written to `Results/bdi_fpc/`. The package copies them unchanged into `07_Raw_Results/`.

## Checkpoints

Checkpoint binaries are not included because they total approximately 324 MiB. Filenames, byte counts and SHA-256 hashes are in `../05_Experiment_Configuration/model_checkpoint_hashes.csv`. Place matching files in the project checkpoint directory used by `compression_analysis/models.py`. Model source hashes are recorded in `experiment_manifest.json`.

## Activation inputs

The completed run used 100 deterministic CIFAR-10 test inputs with seed 0. Inputs and outputs from registered modules were captured; functional operations without modules are outside hook coverage. Each captured activation tensor was compressed independently and terminal-padded.

## Regenerate reports and summaries

Place the package builder at the repository root or run it from its package location after adjusting `ROOT` to the repository root:

```powershell
python 06_Reproducibility/analysis_scripts/build_professor_package.py
```

## Verification

1. Confirm `manifest.json` reports status `complete`.
2. Compare checkpoint and C-source SHA-256 values with `05_Experiment_Configuration/`.
3. Recompute `valid_bytes / compressed_bytes` for representative rows in `02_Key_Results/`.
4. Confirm aggregate weight rows reconcile to `model_summary.csv` and activation rows reconcile to `activation_model_summary.csv` after dividing cumulative activation bytes by 100.
5. Use `PACKAGE_MANIFEST.csv` for package file sizes and hashes.

## Platform notes

The recorded run used Windows 11 and CPU-only PyTorch. Path separators and compiler invocation may need adjustment on Linux/macOS. The supplied C estimator behavior should remain unchanged.
