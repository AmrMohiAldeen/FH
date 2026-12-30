# CIPHER BDI/FPC compression analysis

## ConvNeXt checkpoint investigation (20 October 2026)

`python -m compression_analysis.checkpoint_audit` audits the supplied ConvNeXtV2
checkpoint and independently reruns FP32 inference on the complete CIFAR-10 test
split. It checks exact strict loading, initialization defaults, a separate
functional forward, and four input conventions on fixed training images only.
The [audit findings](../Results3/convnext_checkpoint_audit_20261020/findings.md)
distinguish reproduction of the weak baseline from establishing trained-model
quality. The audit records input/source hashes and retains committed batch logits
for restart. Use the existing `.analysis_deps` on `PYTHONPATH`; changed inputs or
code require a fresh `--output`. Earlier experiments retain their original identities.

## Full-test accuracy and controlled INT8 comparison (19 October 2026)

`python -m compression_analysis.full_accuracy` runs/resumes all nine models across
11 policies on the complete CIFAR-10 test split, with prediction-level historical
reuse and batch-level commits. The controlled INT8 grid separates tensor/channel
scaling from preserving all 1D weights. See the [batch README](../Results3/full_accuracy_20261019/README.md)
for scope, progress, limitations, and the independent verifier. Existing physical
weight measurements are joined without rerunning compression.

## Physical weight-width extension (19 October 2026)

The all-model extension uses the same physical codecs and policies for all nine
registered checkpoints. Its [separate batch](../Results3/weight_widths_all_models_20261019/README.md)
plans 216 configurations, referencing 86 completed configurations and measuring
only the 130 missing ones. Run/resume with
`python -m compression_analysis.weight_width_sweep --models all --output Results3/weight_widths_all_models_20261019`.
The batch's `status.json` records completion. Verification and reports accept
`--output` for either batch; they derive coverage from its immutable plan.

Priority 4 extends GoogLeNet and Inception v3 physical weight measurements to
16/32/64/128/256/512-byte blocks, using unchanged FP32/INT16/INT8 dynamic and
INT8 channel policies. The batch has its own immutable plan and report in
[`Results3/weight_widths_20261019`](../Results3/weight_widths_20261019/README.md).
`status.json` records completion; previously completed configurations are
referenced without recompression. The old professor report remains a snapshot
of its prior dataset. This extension does not run new accuracy or activation
experiments. Run/resume with `python -m compression_analysis.weight_width_sweep`.

## Phase 1 lossless block dataset

Post-experiment reports and a labeled synthetic preview are available without
running inference. See [PHASE1_REPORTING.md](PHASE1_REPORTING.md) for schema,
accounting, provenance, and presentation details:

```powershell
python -m compression_analysis.phase1_reporting --mode preview --seed 20260928 --output Results2/phase1_preview
python -m compression_analysis.phase1_reporting --mode real --input Results2/phase1
```

Open `Results2/phase1_preview/report_professor_preview.html` for the meeting
layout, its explained companion, and `HOW_TO_READ_AND_PRESENT_REPORT.md` for
the section-by-section guide. `report_professor_preview_v2.html` is a shorter,
figure-led technical edition with inline graph explanations and two small
reference tables. Synthetic data stays in `synthetic_raw/`, never
in a real `raw/` directory.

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

## Validated physical and inference follow-up (14 October 2026)

`validated_codecs.py` emits and decodes separately versioned packed/framed/fallback
streams, fixing the BDI explicit-base selection in a new implementation. The old
estimators and normalized-v2 codecs are preserved. `validated_experiments.py` writes
resumable complete-tensor shards with source identity, exact bytes and structural
metrics. `accuracy_validation.py` evaluates FP32 and explicitly documented quantized
forward simulations; native integer kernels are not claimed.

Completed experiments, full-test baselines, precise scope, independent checks and
reproduction commands are in `../Results3/validated_20261014/README.md` and
`../professor_report/methodology.md`. The revised professor report integrates those
verified populations with separately labeled legacy estimates. Original Phase 1
now refuses an existing output directory to preserve previous experiments.
