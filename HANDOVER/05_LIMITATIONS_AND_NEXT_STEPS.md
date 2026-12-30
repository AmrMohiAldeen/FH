# 05 — Limitations, cautions, and prioritized next steps

This document separates what the saved evidence supports from what it does not. It is written for a new student who will either continue the project or decide which part is worth a paper. **Do not rerun completed batches just to get oriented**; read the reports and canonical CSVs first.

## 1. Checkpoint quality and provenance (highest-priority external issue)

Full-test FP32 accuracy of the supplied checkpoints is:

| Checkpoint | FP32 accuracy | Status |
|---|---:|---|
| GoogLeNet | 92.20% | Usable trained baseline |
| InceptionV3 | 93.35% | Usable trained baseline |
| ResNet18 | 92.59% | Usable trained baseline |
| VGG16-BN | 93.45% | Usable trained baseline |
| CCT-7/3x1 | 9.47% | Near chance; unresolved |
| ConvNeXtV2 Nano | 8.03% | Near chance; audit found initialization-like state |
| DenseNet121 | 10.00% | Near chance; unresolved |
| MobileNetV2 | 10.46% | Near chance; unresolved |
| MobileNetV4 | 10.00% | Near chance; unresolved |

CIFAR-10 has 10 classes, so chance is 10%. Specific cautions:

- **ConvNeXtV2 Nano:** The 8.03% baseline is reproducible on all 10,000 test images with 10,000/10,000 agreement. The checkpoint is a bare state dict; all 140 tensors are finite; all 99 checked affine/GRN tensors retain constructor defaults (biases/GRN gamma/beta zero, normalization weights one). This strongly indicates an initialization-like checkpoint, but does not prove the complete training history or seed. Do not describe ConvNeXt compression results as a trained-architecture comparison.
- **The other near-chance checkpoints** (CCT, DenseNet121, MobileNetV2, MobileNetV4) were evaluated as provided. Their weak baselines have not been independently audited to the same depth, so the cause could be checkpoint quality, wrong architecture variant/class mapping, preprocessing, or another loading mismatch. Treat their accuracy and compression as measurements of those files only.
- **Never claim “accuracy is preserved” using a near-chance baseline.** Small changes around 10% can look numerically stable while the model is not doing meaningful classification. Accuracy-preservation statements in the handover are scoped to GoogLeNet, InceptionV3, ResNet18 and VGG16-BN under the tested simulations.

**First follow-up for a new student:** obtain trained checkpoints with documented source, training recipe, label mapping, normalization, epoch, and held-out accuracy. Match the exact graph (for ConvNeXt: depths `[2,2,6,2]`, dims `[40,80,160,320]`, 3×3 stride-1 stem, 10 classes). Strict-load and evaluate under a **new experiment identity**; retain old results labeled as measurements of the old checkpoint. Do not silently replace the file.

## 2. Accuracy is simulated, not native integer inference

All quantized accuracy numbers come from CPU floating-point forward passes using rounded, clamped, dequantized weights and optional hooked module-output activation quantization. Properties and limits:

- No native integer kernels (e.g. INT8 GEMM/conv) were used, and no supported operator graph was validated for deployment.
- Functional operators and residual additions between hooked modules remain FP32 unless explicitly hooked.
- Activation scales are calibrated per location from 128 fixed training images (seed 37) and shared across policies; calibration is not retuned per test input or per model treatment.
- No quantization-aware training (QAT), per-channel activation quantization, mixed precision search, or production calibration pipeline was studied.
- No latency, throughput, memory-bandwidth, allocation, energy, or area measurements exist. Compression byte savings alone do not imply runtime speed or energy savings.
- On the four strong checkpoints, the full-test grid's largest drop was 0.39 pp (ResNet18 `channel_all_wa8`). That is evidence for those 4 checkpoints and 11 tested policies, not a general guarantee. On five weak checkpoints it is not meaningful accuracy evidence.

**Follow-up:** implement/reference a real integer inference path for at least one architecture/backend; document operator coverage and collect real activation traces from the quantized network; compare against these simulations; then, only if the research question needs it, measure bandwidth/latency/energy on target hardware. If training is in scope, compare post-training quantization with QAT and re-run accuracy/compression under new identities.

## 3. Activation evidence is narrow and post-hoc

- Legacy measurements used 100 deterministic test inputs (`seed=0`) and cumulative observed activation volumes, not peak live memory.
- Validated activation physical measurements exist for **MobileNetV4, GoogLeNet, InceptionV3 and ConvNeXtV2 Nano** at 64-byte blocks over the same 100 test IDs, with one extra Inception late-BN configuration (`Mixed_7c.branch3x3_2b.bn`). These are separate, overlapping scopes and must not be pooled.
- The validated capture uses FP32-network activations with post-hoc frozen quantization scales; they are not activation traces from an actual integer or quantized-weight forward pass.
- No complete physical activation width sweep across all nine models, all locations, six widths, and four representation/policy combinations exists. The all-nine-model width sweep is **weights only**.
- Capturing every small hooked output (≤4,096 values) covers what the hooks observed; it is not an exhaustive graph-level memory trace and excludes functional/temporary tensors unless hooked.
- Location/prediction results are scoped: GoogLeNet 304 complete positions, InceptionV3 294, ConvNeXtV2 Nano 5 (never half-fit; zero Brier is constant-class), MobileNetV4 short tails only. These are not universal activation statistics.

**Follow-up:** choose a small set of trained models, capture real integer inference activation traces (per operator and boundary), extend to all relevant widths and representations, and analyze lifetime/peak memory, not only cumulative bytes. Separate complete-block from tail populations and never pool overlapping scopes.

## 4. Codec-version and comparability limits

Three generations exist and must not be silently combined:

1. **Legacy C estimator** (`compression_analysis.run` / `Compression_Study_Professor_Package` / `D:\Results\bdi_fpc`): unmodified C returns estimated sizes; does **not emit streams**; no round-trip decode; BDI selector metadata, framing, and oracle overhead are excluded; FPC includes its 3-bit tags; 32/64/128 B, 100 activations, layers/model-packed weights.
2. **Phase-1 normalized-v2** (`compression_analysis.phase1`): actual emitted streams with round-trip checks, nine widths 2–512 B, FP32/INT32/INT16/INT8; BDI first-word explicit-base behavior was later corrected in validated v3. Only synthetic preview, bounded smoke, and reporting validation were run. The full real Phase-1 dataset (`Results2/phase1`) was **never produced**.
3. **Validated physical v3** (`validated_codecs.py`): canonical packed, F1/B1 framed, optional fallback; BDI uses first-non-immediate explicit base; all distinct source byte strings encoded/decoded and checked; weight footprints include scale directories. This is the basis for `Results3` width/accuracy-physical work, `experiments_report_v2`, and `bdi_fpc_comparison`.

Consequences:

- Never average legacy and validated savings, or complete-block percentages with whole-tensor footprints including tails/scale directories.
- The legacy replay on exact InceptionV3 INT8 source bytes showed a large implementation difference: legacy FPC estimated 10,870,263 bytes versus 6,355,660 actual packed v3 bytes on 337,830 complete blocks; half-fit changed from 71.01% to 73.69%. This is more than metadata addition and reflects codec implementation details (notably zero-run handling); old results remain archived as historical estimates.
- Legacy/pooled statements such as “INT8 weights save ~19%” are not a validated physical-stream result; model dependence and format overhead reverse them for several models.
- Controlled-grid physical compression for `tensor_keep1d_*` and `channel_all_*` policies was **not measured**; only accuracy was evaluated for the four additional grid policies. `accuracy_storage.csv` joins only matching existing physical policies.
- The incomplete validated shard `googlenet_weights_fp32_dynamic_64` exists and is excluded from completed summaries. Use `status.json`/`plan.json`/`verification.json`, not file presence.

**Follow-up:** keep each codec/accounting version immutable. If changing a codec, create a new versioned module and new output identity; do not overwrite completed results. Reconcile all reports against a single accounting definition.

## 5. Scope and accounting limits of the physical-size results

- **Weight selection:** `name.split(".")[-1] == "weight"`. Biases, buffers (e.g. BatchNorm running statistics), and differently named parameters (e.g. ConvNeXt GRN gamma/beta) are excluded. “Complete weights” means complete for this predicate, not complete model file.
- **Weight footprint with scales:** includes packed/framed/fallback stream bytes, unpadded tails, and 8 bytes per saved float64 scale (per tensor or per channel). It excludes external tensor shape/offset directories, allocator alignment, executable code, biases/buffers, and deployment-container overhead. For small tensors/models, directories or alignment can outweigh the measured 0.1–1% gains.
- **Tails:** partial tensors are unpadded and reported separately. Width sweeps show simple complete-block percentages can reverse once small tensors become tails; always use the whole-tensor table with stated population.
- **Formats:** raw 64 B block costs 65 B packed and 71 B framed; fallback adds one flag byte. A framed compressed FPC block can still exceed 64 B at 64 B source width (e.g. GoogLeNet 5,066, InceptionV3 5,611, ResNet18 31,819, VGG16-BN 30,158 blocks). Do not equate “compressed” with “smaller than source” across formats.
- **Widths tested:** 16, 32, 64, 128, 256, 512 B for physical width sweeps; validated batch tested 16–512 B for two models/FP32/INT16/INT8; legacy 32/64/128 B. Other widths and block alignment strategies remain open.
- **Redundancy:** zero/duplicate block shares are observations only. No deduplication or reference codec was implemented/charged; all observations and streams pay normal BDI/FPC bytes.
- **No per-block oracle:** BDI/FPC results are single-codec streams, not an achieved best-of-both format. Legacy “best” is an oracle-style estimate and not a deployable single-codec measurement.
- **Hardware-independent:** no actual compression/decompression throughput, area, energy, or memory-traffic simulation was done.

**Follow-up:** if pursuing systems relevance, add explicit deployment container/directory accounting and test alignment/blocking choices; implement a reference/dedup format with full metadata cost; evaluate blocks beyond the current set only under new experiment identities.

## 6. Tail, predictor, and generalization cautions

- Tail analysis covers 231 completed configs, 1,350 complete-block codec/format populations, 852 nonempty partial-tail populations. P99.9 = MAX in **all** 1,350 populations because maximum ties are common and many populations are small; P99.9 is not a rare-tail estimate here. Use MAX/tie frequencies and capacity targets, not “99.9th percentile outlier” language.
- Layer/region predictors were evaluated within a tensor using block-index interpolation (e.g. hold out indices ≡ 4 mod 5), not extrapolation to unseen checkpoints, layers, or model families. The strong Brier improvement from layer identity is promising but not validated across seeds.
- Activation stability used held-out 40 of 100 inputs (trained on 60) for GoogLeNet/InceptionV3/ConvNeXt. Inception late-BN positions are highly input-dependent (94.22% switch class), so a static half-capacity policy is unsafe there. GoogLeNet has stable half-fit positions, but this needs replication on more inputs/checkpoints.
- No lifetime-aware allocation or overflow simulation on real runtime traces exists; predictor Brier is not a demonstrated speed/memory improvement.

**Follow-up:** test predictors across checkpoint seeds, training runs, datasets, and disjoint input workloads; simulate explicit split/half-capacity allocation and overflow policies on real traces; measure resulting traffic/peak memory before claiming benefit.

## 7. Verification status and provenance cautions

- Every batch's `status.json`, `plan.json`, and `verification*.json` are authoritative. `verification_partial.json` in `full_accuracy_20261019` is a superseded intermediate 1/99 check; final `verification.json` records `passed`, 99/99, 990,000 predictions (48,000 reused).
- `Results3/full_accuracy_20261019/findings.md` was generated while the batch was running and still says “running”; it is stale and should not be used as a status indicator. Use `README.md`, `status.json`, `accuracy.csv`, `report.html`, and `verification.json`.
- The legacy `D:\Results\bdi_fpc` run manifest pins source hash `40726e74a8aad3df2e8a337d1684ee32c41c5c29fbbf00f15337f38091efafe2` for the C source at run time; this is the legacy estimator, not the v3 codec.
- Datasets/checkpoints are excluded from Git and stored under `Data Compression/` in the original workspace. A different machine must restore identical hashes or resume checks will (correctly) stop.
- Some reports/tools use machine-specific Node/Python paths and Windows PowerShell; adapt paths rather than assuming the same local environment.
- `Results3` (~23 GB) and legacy raw/histograms (~3.1 GB) are too large for Git/one C:-drive zip; see `06_DRIVE_UPLOAD_AND_PACKAGE.md` for separate handling.

## 8. Recommended next-work sequence

### Track A — Fix the foundation first (days–weeks)
1. Collect/verify trained checkpoints for the five weak models; start with ConvNeXtV2 Nano (audit exists) and CCT/DenseNet121/MobileNetV2/MobileNetV4.
2. Reproduce their full-test FP32 baselines under new experiment identities; record hashes, source, preprocessing, label mapping, and expected accuracy.
3. Re-evaluate the existing compression/accuracy matrix on trained checkpoints. Do not overwrite old results.

### Track B — Strongest publishable systems/ML study (weeks–months)
1. Pick 2–3 trained architectures with genuinely high baseline accuracy.
2. Build native integer inference/quantization (or a documented framework backend) and QAT/production calibration; collect real activation traces.
3. Run physical weight + activation width/representation sweeps across relevant models/locations/formats, including tails and scale/container metadata. Reuse the existing immutable v3 accounting.
4. Add a separate reference/deduplication format where zero/duplicate blocks are abundant (e.g. GoogLeNet/Inception-like sparse representations), charging directory/dictionary/header overhead.
5. Measure real latency/bandwidth/energy on hardware or an accepted simulator only after the compression path is correct.

### Track C — Prediction/location-guided design (medium risk, needs replication)
1. Replicate layer/location half-fit predictors on multiple trained checkpoints and input seeds.
2. Test activation stability and predictor transfer across models/datasets.
3. Build trace-driven allocation/overflow simulations with fixed slot capacities; report achieved footprint, fallback rate, and performance only if measured.

### Track D — Paper/report consolidation (if scope is narrowed)
1. Write a clean methods/results paper from the existing validated v3 data for the four strong checkpoints and clearly separate the weak-checkpoint observations.
2. Treat legacy estimates and Phase-1 preview only as historical pipeline development, not primary evidence.
3. Keep codecs, accounting, and report versions immutable; archive new runs separately.

## 9. Do-not-repeat checklist

- Do not rerun the 99 full-accuracy evaluations, 216 width-sweep configs, 58 validated configs, or ConvNeXt audit to “check” them; read `verification.json` and saved tables.
- Do not run `phase1_reporting --mode real --input Results2/phase1_preview`; preview is synthetic and the reporter rejects synthetic data in real mode.
- Do not edit `plan.json`, completed shard outputs, or manifests to make a new result fit.
- Do not use `git add -f` on ignored multi-GB runtime data or generated raw streams.
- Do not claim hardware speed/energy or native-integer accuracy from the current floating-point simulations.
- Do not present the nine-model pooled legacy averages as the final physical-stream result; present model-wise validated results and caveats.
