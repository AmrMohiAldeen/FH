# CIPHER BDI/FPC compression analysis

## Phase 1 lossless block dataset

The architecture-neutral Phase 1 pipeline emits and round-trip checks real
FPC and BDI streams independently. Primary sizes use canonical codec bits;
the local F1/B1 serialization wrapper is reported separately:

```powershell
python -m compression_analysis.phase1 --models all --data weights,activations --activation-samples 256 --representations fp32,int32,int16,int8 --block-sizes 2,4,8,16,32,64,128,256,512 --seed 20260921 --device auto --output Results2/phase1
```

Run a deliberately bounded one-model smoke test with:

```powershell
python -m compression_analysis.phase1 --models resnet18 --data weights,activations --activation-samples 2 --representations fp32,int32,int16,int8 --block-sizes 2,4,8,16,32,64,128,256,512 --seed 20260921 --device auto --output Results2/phase1_smoke --max-tensors-per-model 4 --max-activation-tensors-per-sample 4 --max-source-bytes-per-tensor 512
```

FPC follows the published eight prefix patterns, including zero runs. Primary
BDI includes zero, repeated 8-byte values, six base/delta organizations, and
RAW; repeated 4-byte values are excluded. Source bytes are stored once per
represented tensor, source metrics once per block, and each block has separate
FPC and BDI rows. Partial tensor tails remain unpadded and are marked `is_tail`;
the primary fixed-block analysis uses `is_tail == false`. See
[`PHASE1_COMMAND_BEHAVIOR.md`](../PHASE1_COMMAND_BEHAVIOR.md) for the full schema.

INT8/INT16/INT32 weights use symmetric per-tensor dynamic fixed point, zero point 0,
ties-to-even rounding, and clamping to the signed target range. INT32 uses the
same policy and float64 conversion arithmetic so its asymmetric endpoint is
represented correctly. Activations use a fixed calibration per stable location
over the selected samples in a deterministic two-pass run. FP32 is emitted as
deterministic little-endian IEEE-754 binary32 bytes.

The older `compression_analysis.run` command below is retained only to
reproduce the prior estimator-based reports; it is not used by Phase 1.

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
