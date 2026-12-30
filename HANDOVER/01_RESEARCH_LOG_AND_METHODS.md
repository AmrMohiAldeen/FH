# 01 — Research log and methods

This document records the research question, shared data and methods, the codec versions, and the chronological work that produced the saved results. It describes what was actually done; it does not report new experiments.

## 1. Research question

The study asks:

> For DNN weights and runtime activations represented as raw bytes (FP32, INT16, INT8), how much storage do lossless BDI and FPC block codecs save, how does the answer depend on the model, layer/location, block width, quantization policy, and format overhead, and what evidence would be needed before turning these measurements into an accelerator or memory-system claim?

Sub-questions that emerged during the work:

- Do legacy size estimates survive when codecs actually emit canonical/framed/fallback byte streams and round-trip decode them?
- How does model state after quantization change compressibility (especially dynamic per-tensor INT8 zeros)?
- Can location or layer predict when a block fits a smaller slot, and is that stable across inputs?
- What happens in the worst-case/upper tail, and how much do format headers and fallback flags cost?
- Is FPC or BDI preferable, for which models and widths, and is the answer stable across widths?
- Are the supplied checkpoints trained models on which accuracy-preservation claims can be made?

## 2. Models, data and preprocessing

### Models

Nine CIFAR-10 classifiers are registered in `compression_analysis/models.py`:

| Key | Display name | Checkpoint file under `Data Compression/CIPHER_models/checkpoint/` | Size (MB) |
|---|---|---|---:|
| `cct` | CCT-7/3x1 | `cct_7_3x1.pt` | 2.06 |
| `convnextv2_nano` | ConvNeXtV2 Nano | `convnextv2_nano.pt` | 12.98 |
| `densenet121` | DenseNet121 | `densenet121.pt` | 27.11 |
| `googlenet` | GoogLeNet | `googlenet.pt` | 21.11 |
| `inception_v3` | InceptionV3 | `inception_v3.pt` | 82.86 |
| `mobilenet_v2` | MobileNetV2 | `mobilenet_v2.pt` | 8.76 |
| `mobilenet_v4` | MobileNetV4 | `mobilenet_v4.pt` | 1.16 |
| `resnet18` | ResNet18 | `resnet18.pt` | 42.70 |
| `vgg16_bn` | VGG16-BN | `vgg16_bn.pt` | 128.41 |

Architecture constructors live in `Data Compression/CIPHER_models/cifar10_models/` (or the CIPHER reference tree). Checkpoints are loaded strictly (`weights_only=True` where supported for legacy/PyTorch load; `strict=True`), placed in evaluation mode, and moved to CPU for the reproducible experiments (the earlier legacy runner accepted `--device auto`, which resolved to CPU on this workstation because no GPU was available). Checkpoint filenames, sizes and SHA-256 hashes are recorded in the batches and in `Compression_Study_Professor_Package/05_Experiment_Configuration/model_checkpoint_hashes.csv`.

### Dataset

CIFAR-10 Python batches are used from `Data Compression/Datasets/Datasets/cifar10/` (the `cifar-10-batches-py` directory). Images are loaded as uint8 RGB `(N, 3, 32, 32)`, converted to float32, divided by 255, and normalized with:

- mean `(0.4914, 0.4822, 0.4465)`
- standard deviation `(0.2023, 0.1994, 0.2010)`

No test-time augmentation is used. Relevant saved splits:

| Purpose | Population | Seed/selection |
|---|---|---|
| Legacy activation measurements | 100 test IDs, batch size 1 | `seed=0`, sorted IDs; same IDs reused by validated activation follow-up |
| Validated activation scale calibration | 128 training images (training batch 1) | `seed=37`; frozen before test measurements |
| Historical subset accuracy | 1,000 test IDs | `seed=0`; same IDs across policies |
| Full-test accuracy | All 10,000 test IDs (0–9,999) | Complete CIFAR-10 test split; calibration shared from 128 training images as above |
| ConvNeXt preprocessing diagnostics | 256 training images from training batch 1 | `seed=37`, training images only |
| Phase-1 preview | Synthetic | Deterministic synthetic fixture; not model data |
| Phase-1 smoke | 2 test IDs | Bounded smoke; not full evidence |

The test batch SHA-256 recorded by the legacy run is `f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831` (`test_batch`).

### Weight selection

All studies use the same parameter predicate:

> `name.split(".")[-1] == "weight"`

This includes every learned parameter whose final path component is exactly `weight` (Conv/Linear weights, normalization `weight` parameters, etc.) and excludes biases, buffers (for example BatchNorm running statistics), and differently named learned parameters (for example ConvNeXt GRN gamma/beta). “Complete weights” always means complete for this predicate, not the entire checkpoint or deployment container.

Across the nine checkpoints, the selected weights in the legacy census contained **85,019,704 values**, **340,078,816 FP32 bytes** (324.32 MiB). Per-model tensor and block counts are in `professor_report/tables/experimental_population.csv`.

## 3. Representations and quantization

### Byte representations

Each selected floating tensor is represented as contiguous little-endian bytes in one of:

| Representation | Bytes/value | Conversion |
|---|---:|---|
| `fp32` | 4 | CPU contiguous cast to IEEE-754 binary32 |
| `int32` | 4 | Symmetric signed fixed point (Phase 1 / `compression_analysis` where supported) |
| `int16` | 2 | Symmetric signed fixed point |
| `int8` | 1 | Symmetric signed fixed point |

### Per-tensor dynamic quantization

For integer bit width `b` and tensor maximum absolute value `M`:

```
delta = 2 ** (ceil(log2(M + 1e-12)) - (b - 1))
q     = clamp(round_ties_to_even(x / delta), -2**(b-1), 2**(b-1)-1)
x_hat = q * delta
```

Zero point is 0. Integer conversion uses float64 arithmetic where needed (especially for INT32 endpoints). Quantization is a lossy transform of the original float model; codec compression itself is lossless on whichever represented bytes it receives.

### Policy variants

- **`dynamic` / per-tensor weight policy:** one `delta` for each selected tensor. Biases and buffers remain FP32. For activation simulation, activations are quantized per stable hooked location (calibrated from training images) with the same power-of-two scheme.
- **`channel` policy:** axis-0 per-output-channel scaling for multidimensional Conv/Linear weights, while **preserving all 1-D weights in FP32** (including normalization weights). This is a composite alternative, not an isolated channel-only ablation.
- **Full 99-evaluation controlled grid:** four additional INT8 policies separate scaling axis from 1-D preservation for both weight-only and weight+activation forwards:

| Scaling of multidimensional weights | All 1-D weights quantized | All 1-D weights preserved |
|---|---|---|
| Per tensor | `tensor_keep1d_w8` / `tensor_keep1d_wa8` | (`dynamic_w8` / `dynamic_wa8` have all 1-D quantized; `channel_w8` / `channel_wa8` correspond to preserve) |
| Axis-0 per channel | `channel_all_w8` / `channel_all_wa8` | `channel_w8` / `channel_wa8` |

Naming in the full accuracy CSV:

- `fp32`
- `dynamic_w16`, `dynamic_w8` — weight-only, per-tensor
- `channel_w8` — weight-only, per-channel, 1-D preserved
- `dynamic_wa16`, `dynamic_wa8` — weights + activations per-tensor
- `channel_wa8` — weights + activations, per-channel, 1-D preserved
- `tensor_keep1d_w8`, `tensor_keep1d_wa8` — per-tensor scaling, 1-D weights preserved, weight-only / with activations
- `channel_all_w8`, `channel_all_wa8` — per-channel scaling, 1-D weights also quantized, weight-only / with activations

Only parameters with final name component `weight` are transformed. Biases, buffers, and other parameters retain checkpoint values. Activation scale maxima come from the FP32 model on 128 fixed training images (seed 37) and are shared across policies; calibration is not retuned on test images.

**Accuracy simulation is not native integer inference.** Forward passes use floating-point operators with rounded, clamped, dequantized weights and optional hooked module-output quantization. Functional operators and residual sums between hooked modules remain FP32. No latency, energy, bandwidth, or hardware kernel behavior is measured.

### Activation capture scope

- **Legacy:** runtime activations from 100 deterministic test inputs were captured via hooks for observed output tensors; activation totals are cumulative observed volumes, not peak live memory.
- **Validated follow-up:** batch size 1 over the same 100 seed-0 test IDs; every complete hooked floating output tensor with at most 4,096 values is captured for MobileNetV4, GoogLeNet, Inception and ConvNeXt. No tensor prefix is truncated. Inception's standard population is classifier-heavy; a separate named configuration adds the entire `Mixed_7c.branch3x3_2b.bn` output. These overlapping configurations are never pooled.
- **Important:** validated activation scales are frozen from training images and then applied to FP32 forward captures. They are post-hoc representations of captured FP32-network tensors, **not** activation traces from an actual integer or quantized-weight forward pass.

## 4. Codec versions and accounting

Several codec generations exist and must never be mixed silently.

### 4.1 Legacy C-estimator version (`compression_analysis.run`)

- Uses the unmodified C implementation in `BDICompression/compression.c` via a compiled bridge (`compression_analysis/bridge.py`).
- The C source **returns estimated sizes; it does not emit a compressed stream**. End-to-end decompression/round-trip correctness was not checked in this version.
- FPC includes its 3-bit pattern tags. BDI selector metadata and oracle selector/framing overhead are excluded. The C bridge splits the source's combined small-value branch for instrumentation only without changing sizes.
- Block sizes 32/64/128 bytes; weights support `layer-aligned` and `model-packed` layouts; activations are always independently terminal-padded per tensor (model-packed not applied).
- Results are labeled “estimated capacity/returned bytes”. They are preserved in `Compression_Study_Professor_Package` and `D:\Results\bdi_fpc`.

### 4.2 Phase-1 normalized-v2 version (`compression_analysis.phase1`)

- Architecture-neutral CLI; nine byte widths `2,4,8,16,32,64,128,256,512`; representations `fp32,int32,int16,int8`; weights and activations; actual normalized-v2 codecs with round-trip validation and F1/B1 serialization wrapper.
- BDI normalized-v2 used the first word as an unconditional explicit base (different from the BDI paper's first non-immediate rule); FPC includes zero-run handling.
- Primary accounting separates canonical codec bytes from the local serialized wrapper; partial tails remain unpadded and marked `is_tail`.
- The runner supports bounded smoke limits. **Only synthetic preview, bounded smoke, and reporting validation were completed.** The full real Phase-1 run (`--activation-samples 256`, nine widths, four representations) was never run; `Results2/phase1` does not exist. The runner now refuses to overwrite existing output.
- See `PHASE1_COMMAND_BEHAVIOR.md` and `compression_analysis/PHASE1_REPORTING.md`.

### 4.3 Validated physical version `v3` (`validated_codecs.py`)

This is the canonical physical-stream implementation used by `Results3/validated_20261014`, the width sweeps, and `experiments_report_v2`.

- **BDI v3:** chooses the smallest legal encoded mode among RAW, all-zero, repeated 8-byte values, and six base/delta organizations. The explicit base is the **first non-immediate value** (fixing the normalized-v2 first-word behavior). It records a 4-bit mode, payload, one selector per base-width value, and byte alignment. Repeated 4-byte mode is excluded.
- **FPC:** 32-bit words, the published eight prefix patterns, zero runs of up to eight zero words, payload bits, one-bit raw/compressed mode, and byte alignment.
- Both codecs encode the same represented source block independently. No per-block best-codec oracle is presented as an achieved format.

Three physical formats are emitted and decoded separately:

| Format | Contents | Example for a raw 64 B block |
|---|---|---:|
| Packed canonical | mode/prefix, selectors/payload, alignment; source length supplied by external tensor/block directory | 65 B |
| F1/B1 framed | 2 magic bytes + 1 mode byte + 4-byte source length + aligned body (56-bit header) | 71 B |
| Optional fallback | 1 emitted flag byte + `min(source bytes, packed bytes)`, RAW selected on ties | 65 B when RAW selected |

- All distinct source byte strings are actually encoded and decoded in all three emitted formats. Identical byte strings may reuse a verified result through a byte-exact inverse map, while every observation and every stream's storage cost remains counted.
- Codec accounting includes mode/prefix/selectors/payload/alignment; the framed canonical mode is repacked into the frame field, not double-counted. No source zero padding is charged; tails are unpadded and reported separately from complete blocks.
- **Weight footprint with scales:** reported weight footprints add 8 bytes per saved float64 delta (per tensor or per channel). External tensor shape/offset JSON directories, allocator alignment, biases/buffers, and deployment container overhead are excluded. This is a scoped weight-data footprint, not full executable model size.
- **Dedup is never credited:** duplicate or zero blocks are still charged their normal BDI/FPC stream bytes. Redundancy is reported only as an analysis.

**Metric definitions**

```
Saving (%)     = 100 * (1 - sum(encoded bytes) / sum(valid source bytes))
Half-fit (%)   = 100 * count(encoded bytes <= B/2) / complete-block count
Expansion (%)  = 100 * count(encoded bytes > valid source bytes) / block count
```

- Negative saving means expansion relative to the represented raw bytes.
- Primary fixed-block tables exclude partial tails (`complete_blocks`); combined footprints include unpadded tails (`complete_plus_tails`) and saved scale bytes where stated.
- P50/P90/P95/P99/P99.9/MAX in tail analysis use exact nearest-rank integer order statistics. Complete-block P99.9 equals MAX when fewer than 1,000 observations or when ties place the maximum at that rank; the analysis records this explicitly.
- Raw 64-byte completion of an ideal oracle is not used anywhere.

## 5. Chronological record of work

### Phase A — Legacy estimator study (September 2026)

- Built the Python/C pipeline (`compression_analysis/`) around the CMU-SAFARI `BDICompression/compression.c` reference estimator.
- Selected the nine CIPHER checkpoints and `weight`-parameter population, ran CIFAR-10 inference with hooks for 100 deterministic test inputs, quantized weights/activations to FP32/INT16/INT8, and compressed weights at 32/64/128 bytes with layer-aligned and model-packed layouts.
- Produced the professor package (`Compression_Study_Professor_Package`), including explained and technical HTML reports, key result CSVs, histograms, figures, configuration and reproducibility files, raw outputs (2.9 GB) and limitations. `D:\Results\bdi_fpc` preserves the complete run output (4.0 GB alongside smoke directories) from the final legacy run dated 2026-09-20 in its manifest.
- Core caveats were documented in `Compression_Study_Professor_Package/08_Notes_and_Limitations/limitations.md`: no accuracy evaluation, no stream round-trip, missing BDI selector/framing/scale metadata, 100-input activation sample, no latency/energy/bandwidth measurements.
- A first Git commit `173f863 first commit` captured the initial code and documentation.

### Phase B — Phase-1 normalized-v2 dataset and reporting pipeline (late September 2026)

- Added a standalone architecture-neutral Phase-1 CLI (`compression_analysis/phase1*.py`) with nine widths (2–512 B), four representations (FP32/INT32/INT16/INT8), weights/activations, symmetric per-tensor fixed point, deterministic calibration, Parquet outputs, independent round-trip validation, and synthetic preview/reporting support.
- Built the Phase-1 post-experiment report generator with two HTML editions, summaries, figure set, and guide. `Results2/phase1_preview` is synthetic (clearly marked everywhere) and `Results2/phase1_smoke_v2` is a bounded smoke on real data; `Results2/phase1_reporting_validation` checks reporting. The full real Phase-1 dataset was not run.
- On 14 October 2026 the Phase-1 runner was changed to refuse an existing output directory; older overwrite behavior is superseded by `PHASE1_COMMAND_BEHAVIOR.md`.

### Phase C — Validated physical streams and first accuracy/follow-up (14 October 2026)

A documented codec audit identified two issues in earlier versions: BDI base selection differed from the paper's first-non-immediate rule, and estimated sizes did not correspond to actually emitted streams. A new versioned implementation (`validated_codecs.py`) was created while preserving old versions and outputs.

- Completed 58 physical-size configurations covering:
  - Complete selected weights of MobileNetV4 and CCT: FP32, INT16, INT8, each at 16/32/64/128/256/512 B.
  - Complete selected INT8 weights of GoogLeNet, InceptionV3 and ConvNeXtV2 Nano at 64 B, under both dynamic per-tensor and the composite channel policy (1-D weights preserved in FP32).
  - GoogLeNet INT16 at 64 B.
  - Activation configurations over 100 seed-0 test inputs for MobileNetV4, GoogLeNet, InceptionV3 and ConvNeXtV2 Nano, plus a separate Inception late-BN configuration (`Mixed_7c.branch3x3_2b.bn`) not pooled with the standard activation population.
- Total: **2,082,232 represented source-block observations**; `verification.json` records 11,863 accounting checks passed. The batch was independently analyzed, verified, and integrated into the revised professor report (`professor_report/`), preserving the prior report in `professor_report/versions/2026-10-14_before_experiments/`.
- Ran executable floating-point quantization simulations on a deterministic 1,000-image subset (seed 0) for FP32, W8, WA8 and C-W8/C-WA8 in three models, plus full-test FP32 baselines for GoogLeNet (92.20%), InceptionV3 (93.35%) and ConvNeXtV2 Nano (8.03%).
- Exact-source legacy replay compared unchanged legacy FPC estimates against the validated packed output on identical bytes; it exposed a large version difference, especially for InceptionV3 (details in results).

### Phase D — Physical weight-width sweep (19 October 2026)

Two immutable, resumable sweeps with the same validated codecs and quantization policies were run:

1. **Priority 4, GoogLeNet + InceptionV3:** 48 configurations (43 new + 5 reused references), six widths 16–512 B, four representation/policy populations, **26,691,768 block observations**, 6.13 GB. Verification checked 25,672,182 new block rows and 223,446 saved-stream decodes.
2. **All nine checkpoints:** 216 configurations total (130 new + 86 reused references from prior batches), **83,729,539 block observations**, 16.06 GB, six widths × four populations (FP32/dynamic, INT16/dynamic, INT8/dynamic, INT8/channel). `verification.json` reports 56,398,725 new block rows checked, 1,966 represented source tensors reconstructed, 488,484 saved streams decoded by the reference decoder, 23 tests passed, and a real restart audit that executed zero encoders/source-generation/codec tasks. `status.json` records `complete`. Batch totals across both sweeps overlap by references and must not be added as independent data.

### Phase E — Full-test accuracy and controlled INT8 grid (19 October 2026)

- Ran `full_accuracy`: all nine models × 11 forward policies × all 10,000 CIFAR-10 test images = **99 evaluations, 990,000 predictions**; 942,000 newly computed and 48,000 historical predictions reused (three models' FP32 full-test and 1,000-image quantized subset baselines). Per-batch atomic commits allow restart.
- `status.json` records `completed: 99`, `planned: 99`, `status: complete`. Outputs include `accuracy.csv`, `ablation.csv`, `accuracy_storage.csv`, `report.html`, per-policy JSON/NPZ predictions and calibration files under `Results3/full_accuracy_20261019/`.
- `accuracy_storage.csv` joins existing physical weight footprints only for matching policies/populations; the four new controlled-grid ablations have no physical compression population yet and are excluded from that join.
- Independent verification passed over all 99 artifacts: `Results3/full_accuracy_20261019/verification.json` records `status: passed`, `verified: 99`, `planned: 99`, `predictions: 990000`, `reused_predictions: 48000` (data/checkpoint identities, artifact hashes, exact population, labels/classes, independent correctness, partition reconstruction and clipping totals). `verification_partial.json` is an earlier intermediate check (1/99) retained as provenance and superseded by `verification.json`. The report builder also rechecks final prediction populations.

### Phase F — ConvNeXt checkpoint audit (20 October 2026)

- `checkpoint_audit.py` re-executed FP32 inference on all 10,000 test images and reproduced 8.03% accuracy (803/10,000) with 10,000/10,000 prediction agreement.
- Verified strict loading and exact equality of all loaded tensors; all 140 tensors (3,389,770 values) finite; all 99 checked affine/GRN tensors retain constructor defaults (biases and GRN gamma/beta zero, normalization weights one); independent functional forward agrees on 16 fixed training images (max logit difference 0); preprocessing alternatives on 256 fixed training images gave only 7.81–10.55%.
- Conclusion recorded: the supplied checkpoint is strongly consistent with an initialization-like state; trained-model provenance is unresolved and a trained ConvNeXt baseline has not been established. Outputs in `Results3/convnext_checkpoint_audit_20261020/`.

### Phase G — Tails, consolidated report, and BDI/FPC comparison (20–21 October 2026)

- `experiments_report_v2` consolidated all experiment families and added a dedicated worst-case/tail analysis over **231 completed configurations**: 1,350 complete-block codec/format populations and 852 nonempty partial-tail populations. It reports P50/P90/P95/P99/P99.9/MAX, expansion, mode/bit components, worst blocks, tensor locations, capacity targets, capacity CDFs, and tail causes. It also rechecks final prediction files (99 NPZ populations, 990,000 predictions).
- `bdi_fpc_comparison` built a standalone comprehensive report (HTML/PDF/MD) from existing physical width measurements (no new codec runs) comparing BDI and FPC across INT8 dynamic weights at 64/128/256/512 B, whole-tensor best widths, layers and practical decision guidance.
- On 21 October 2026 the work was packaged for handover. No further experiments were run afterward. At handover on 30 December 2026, documentation and repository cleanup were added without executing new experiments, model inference, or codec runs. The existing full-accuracy artifact verifier was run once during handover and wrote `Results3/full_accuracy_20261019/verification.json` (`passed`, 99/99); it checks existing prediction artifacts rather than rerunning inference.

## 6. Evidence levels / version map

| Level | Where | What it proves | What it does not prove |
|---|---|---|---|
| Legacy C estimator | `Compression_Study_Professor_Package`, `D:\Results\bdi_fpc` | Approximate block-size behavior from unmodified C return values | Emitted-stream validity, framing/selector/scale metadata, round-trip correctness, accuracy |
| Phase-1 preview/smoke | `Results2/` | Pipeline and reporting work on synthetic/bounded data | Any full real-model compression result |
| Validated physical | `Results3/validated_20261014`, `Results3/weight_widths_*`, `experiments_report_v2` | Actual emitted packed/framed/fallback bytes, decoded round trips, exact accounting, scale bytes, tails | Accuracy preservation without separate accuracy runs; native integer execution; deployment/hardware performance |
| Accuracy simulation | `Results3/validated_20261014/accuracy*`, `Results3/full_accuracy_20261019` | Floating-point forward behavior under explicit quantize/dequantize policies on stated image populations | Native integer kernels, QAT-trained behavior, hardware speed/energy, trained quality of weak checkpoints |
| ConvNeXt audit | `Results3/convnext_checkpoint_audit_20261020` | Reproducibility of the 8.03% baseline and initialization-like parameter state | Original training history, trained accuracy |
| BDI/FPC comparison | `bdi_fpc_comparison` | Synthesis of existing physical measurements and decision guidance | New measurements (none were run) |

## 7. What was built (code and tooling inventory)

`compression_analysis/` contains:

- **Core codecs/analysis:** `codecs.py` (normalized-v2/reference packing, optimized bit I/O), `validated_codecs.py` (v3 physical formats), `quantization.py`, `activations.py`, `hooks.py`, `layer_metadata.py`, `models.py`, `util.py`, `analysis.py`, `summaries.py`, `plots.py`, `report.py`, `run.py` (legacy runner).
- **Phase-1 system:** `phase1.py`, `phase1_runner.py`, `phase1_io.py`, `phase1_blocks.py`, `phase1_metrics.py`, `phase1_validation.py`, `phase1_analysis.py`, `phase1_figures.py`, `phase1_report*.py`, `phase1_reporting.py`, `phase1_preview.py`.
- **Validated follow-up:** `validated_experiments.py`, `validated_analysis.py`, `accuracy_validation.py`, `legacy_replay.py`, `record_scale_directories.py`, `verify_validated_results.py`.
- **Width sweeps and native accelerator:** `weight_width_sweep.py`, `weight_width_report.py`, `width_native.py`, `c_bridge/validated_widths.cpp`, `verify_weight_width_sweep.py`.
- **Full accuracy and audit:** `full_accuracy.py`, `verify_full_accuracy.py`, `checkpoint_audit.py`.
- **Tests:** `tests/` with 21 test modules/files covering activations, bridge, checkpoint audit, codecs, full accuracy, layer metadata, models, Phase-1 reporting, quantization, validated experiments, and weight-width sweep. Saved logs record passing runs for completed batches (for example 12 tests in the validated batch and 23 in the width extension; the final consolidated run should be invoked as documented before making a new change).

Report generation and QA scripts live beside their reports: `professor_report/`, `experiments_report_v2/`, `bdi_fpc_comparison/`, and `Compression_Study_Professor_Package/06_Reproducibility/`.

## 8. Practical notes for whoever continues

- The codebase is on Windows PowerShell 5.1 paths; commands in READMEs are written for PowerShell.
- The original local environment uses Python 3.12 at `C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe` plus the gitignored `.analysis_deps` folder (about 845 MB) on `PYTHONPATH`. The legacy run used Python 3.13.3 with system packages. Use the isolated environment for reproducibility.
- No GPU was available on the workstation; all recorded runs are CPU. Full-test accuracy and width sweeps are expensive but resumable; never launch them again just to inspect results—read saved CSVs/HTML.
- Disk C: had only about 22 GB free at handover, while `Results3` is about 23 GB and `Data Compression` about 779 MB; avoid duplicating raw folders on C:. See the reproduction and Drive documents for safe handling.
- Every completed batch has immutable plans, source/checkpoint/dataset hashes, status JSON and verification records. Use a new `--output` directory for any changed code/data/configuration; do not overwrite completed evidence.
