# CIPHER BDI/FPC compression analysis

This package compiles and calls the unchanged estimators in
`../BDICompression/compression.c`, then analyzes selected `weight` parameters
and observed CIFAR-10 runtime activations in the nine CIPHER checkpoints.

## Setup

Use Python 3.10 or newer with the packages in `requirements.txt`, and ensure
`gcc` or `clang` is on `PATH`.

```powershell
python -m pip install -r compression_analysis/requirements.txt
```

## Full experiment

Run from the workspace root:

```powershell
python -m compression_analysis.run --models all --representations fp32,int8,int16 --scope weights --primary-block-size 64 --block-sizes 32,64,128 --layouts layer-aligned,model-packed --plots all --output Results/bdi_fpc
```

Weights plus 100 deterministic CIFAR-10 test activations per model:

```powershell
python -m compression_analysis.run --models all --data weights,activations --activation-samples 100 --representations fp32,int8,int16 --primary-block-size 64 --block-sizes 32,64,128 --layouts layer-aligned,model-packed --plots all --output Results/bdi_fpc
```

Use `--activation-samples all` for the complete 10,000-image test split.
Activation tensors are always compressed independently and terminal-padded;
`model-packed` applies only to weights because packing unrelated runtime
tensors or samples would not represent meaningful activation traffic.

For a quick data-only check, select one model and disable figures:

```powershell
python -m compression_analysis.run --models resnet18 --representations int8 --primary-block-size 64 --block-sizes 64 --plots none --output Results/smoke
```

The C source reports estimated sizes; it does not emit a compressed stream.
FPC includes three-bit tags, while BDI omits an explicit format selector. All
tables and figures preserve and label this behavior.

For instrumentation only, the source's combined `001 010` small-value branch
is split at magnitude `0x0F`: values through `0x0F` are counted as `001`, and
the remaining values through `0xFF` as `010`. Both retain the source's same
one-byte footprint, so this split cannot change any compression result.
