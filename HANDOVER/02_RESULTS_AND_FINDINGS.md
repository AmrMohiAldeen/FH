# 02 — Results and findings

This document consolidates the measured results that already exist in the workspace. Tables are copied or rounded from saved CSVs and reports; no experiment, model inference, or codec run was rerun for this handover. The only verification action during handover was running the existing full-accuracy artifact verifier once, which wrote `Results3/full_accuracy_20261019/verification.json` (`passed`, 99/99). Where a number comes from a particular experiment version, that version is stated. **Legacy estimates and validated physical streams must not be pooled.**

## 1. Legacy nine-model estimator results (64-byte blocks)

Source: `Compression_Study_Professor_Package/02_Key_Results/overall_results.csv`; complete run also preserved in `D:\Results\bdi_fpc/`. These are **estimated capacities from the unmodified C source**, not emitted streams; BDI selector metadata and framing are omitted, and round-trip decoding was not verified. Activations are over 100 deterministic test inputs. “Best” is the legacy per-block oracle selection, not an achieved single-codec format.

All-model size-weighted codec-only saving (%):

| Scope | Representation | BDI | FPC | Legacy best/oracle |
|---|---:|---:|---:|---:|
| Weights | FP32 | 0.07% | 0.03% | 0.07% |
| Weights | INT16 | 10.20% | 7.11% | 11.04% |
| Weights | INT8 | 19.14% | 17.19% | 23.03% |
| Activations | FP32 | 8.32% | 6.90% | 11.44% |
| Activations | INT16 | 21.72% | 17.13% | 25.97% |
| Activations | INT8 | 28.17% | 26.20% | 34.69% |
| Combined | FP32 | 3.79% | 3.13% | 5.20% |
| Combined | INT16 | 15.40% | 11.63% | 17.78% |
| Combined | INT8 | 23.21% | 21.26% | 28.30% |

Saved final percentage of FP32 from the same file (lower is smaller):

| Scope | Representation | BDI final % of FP32 | FPC final % of FP32 | Best final % of FP32 |
|---|---:|---:|---:|---:|
| Weights | FP32 | 99.93% | 99.97% | 99.93% |
| Weights | INT16 | 44.90% | 46.44% | 44.48% |
| Weights | INT8 | 20.22% | 20.70% | 19.24% |
| Activations | FP32 | 91.68% | 93.10% | 88.56% |
| Activations | INT16 | 39.14% | 41.43% | 37.02% |
| Activations | INT8 | 17.96% | 18.45% | 16.33% |
| Combined | FP32 | 96.21% | 96.87% | 94.80% |
| Combined | INT16 | 42.30% | 44.18% | 41.11% |
| Combined | INT8 | 19.20% | 19.69% | 17.93% |

Interpretation and caveats from the legacy package and report:

- For FP32 weights, both codecs return essentially the FP32 size (BDI 0.07%, FPC 0.03% saving).
- Most of the legacy “saving” in INT8/INT16 comes from quantization reducing raw bytes, not from the codec; codec-only saving on INT8 weights is 17–19% on the pooled population, with an oracle 23.03%.
- These pooled nine-model numbers hide strong model dependence; the validated study later showed that the pooled gain is concentrated in GoogLeNet/Inception, while several models expand.
- `Compression_Study_Professor_Package` documents model/layer/activation distributions and limitations in detail. Its raw and histogram directories are preserved in the workspace but excluded from the curated archive and Git because of size.
- `D:\Results` contains the complete legacy run `bdi_fpc` (4.03 GB, 5,415 files) with arguments/models/seed/source hash in `manifest.json`, plus nine smoke/validation directories; see `04_DATA_AND_ARTIFACT_MAP.md`.

## 2. Validated physical streams (64-byte complete-block INT8 dynamic weights)

Source: `Results3/validated_20261014/tables/physical_sizes.csv`; canonical 58-configuration batch (2,082,232 source blocks, 726 MB). “Saving” is packed canonical bytes relative to represented INT8 source bytes, including mode/prefix/selectors/payload/alignment, on complete 64-byte blocks; tails and saved scales are excluded in this table. Half-fit means encoded bytes ≤ 32 bytes for a 64-byte source block.

| Model | BDI saving | FPC saving | BDI half-fit | FPC half-fit | BDI expansion blocks | FPC expansion blocks |
|---|---:|---:|---:|---:|---:|---:|
| CCT | −1.23% | −1.31% | 0.38% | 0.38% | 99.62% | 99.62% |
| ConvNeXtV2 Nano | −1.51% | −1.52% | 0.06% | 0.06% | 99.94% | 99.94% |
| GoogLeNet | +45.26% | +58.96% | 46.70% | 62.16% | 49.01% | 20.06% |
| InceptionV3 | +60.55% | +70.60% | 62.22% | 73.69% | 34.39% | 15.34% |
| MobileNetV4 | −0.80% | −0.99% | 0.88% | 0.88% | 99.12% | 99.12% |

(Expansion percentage is the complete-block share encoded larger than the 64-byte source.)

Key findings:

- **Model dependence dominates.** GoogLeNet and InceptionV3 compress strongly (FPC 58.96% / 70.60%, BDI 45.26% / 60.55% complete-block savings at 64 B). CCT and MobileNetV4 expand by about 0.8–1.3%; ConvNeXtV2 Nano expands by about 1.5%.
- **Physical format overhead matters.** A raw/incompressible 64-byte source block costs **65 B packed** and **71 B framed**. How much of a model expands is therefore partly fixed header cost; worst-case expansion is bounded by the RAW candidate, not unbounded codec blow-up.
- **Exact-source legacy replay shows version differences are material.** For 337,830 complete InceptionV3 INT8 blocks, the unchanged legacy FPC estimator returns **10,870,263** estimated bytes versus **6,355,660** actually emitted packed bytes in the new implementation; half-fit changes from **71.01%** to **73.69%**. Metadata addition alone cannot explain it; zero-run handling and other implementation details differ. Full replay rows are in `Results3/validated_20261014/tables/legacy_same_source.csv` (including GoogLeNet, CCT, ConvNeXt and MobileNetV4).
- **Quantization-induced sparsity drives apparent compressibility.** Labeling properties at 64 B (validated):
  - GoogLeNet dynamic INT8 zero fraction 68.68%; channel composite policy reduces it to 26.64%. BDI half-fit falls from 46.70% to 6.58%.
  - InceptionV3 dynamic INT8 zero fraction 77.42%; channel policy 26.77%. BDI half-fit falls from 62.22% to 7.12%.
  - ConvNeXtV2 Nano zero fraction 1.94% → 1.50%; BDI half-fit 0.06% → 0.29%.
  - Channel policy keeps all 1-D weights (including normalization) in FP32, so it is a composite alternative, not an isolated axis ablation.
- Legacy and validated physical batches are preserved separately; original results were hash-checked unchanged during the follow-up.

## 3. Physical weight-width results for all nine models

Source: `Results3/weight_widths_all_models_20261019/tables/best_measured_widths.csv`, `physical_sizes.csv`; consolidated from the two width batches (`Results3/weight_widths_20261019/` for GoogLeNet/Inception; 48 configs, 26,691,768 obs; all-model extension 130 new configs, 86 reused refs, 83,729,539 total block observations). Widths tested: 16, 32, 64, 128, 256, 512 bytes; representations/policies: FP32/dynamic, INT16/dynamic, INT8/dynamic, INT8/channel.

Best measured width per model for **INT8 per-tensor dynamic weights**, by smallest packed weight footprint including unpadded tails and saved float64 scale directories (higher saving is better; negative = expansion):

| Model | BDI best width | BDI saving incl. scales | FPC best width | FPC saving incl. scales |
|---|---:|---:|---:|---:|
| CCT | 512 B | +0.10% | 512 B | −0.01% |
| ConvNeXtV2 Nano | 512 B | −0.14% | 512 B | −0.16% |
| DenseNet121 | 512 B | +0.36% | 512 B | +0.17% |
| GoogLeNet | 16 B | +50.28% | 512 B | +59.36% |
| InceptionV3 | 16 B | +62.73% | 512 B | +71.34% |
| MobileNetV2 | 512 B | +0.51% | 512 B | +0.27% |
| MobileNetV4 | 512 B | +0.67% | 512 B | +0.37% |
| ResNet18 | 512 B | −0.20% | 512 B | +7.32% |
| VGG16-BN | 512 B | +1.31% | 512 B | +2.12% |

Additional width findings:

- **FPC's best measured width is 512 B for all nine models** in this INT8 dynamic footprint; **BDI's best is 16 B for the two highly compressible models** (GoogLeNet 50.28%, InceptionV3 62.73%) and 512 B for the rest. A wider block is not automatically better for BDI.
- **Channel policy changes best-width outcomes:** GoogLeNet channel INT8 best is BDI 16 B (+7.12%) / FPC 256 B (+15.91%); InceptionV3 channel INT8 best is BDI 16 B (+6.99%) / FPC 256 B (+17.52%). All-model full 216-config rows are in `Results3/weight_widths_all_models_20261019/tables/best_measured_widths.csv` and `physical_sizes.csv`.
- **Whole-tensor footprint can reverse complete-block impressions** because short tensors become unpadded tails at larger widths. Example from the validated CCT/MobileNetV4 batch: total packed/valid bytes including tails for MobileNetV4/Bdi changes from **1.0573 at 16 B** to **0.9922 at 512 B** (FPC 1.0553 → 0.9952); CCT/Bdi 1.0606 → 0.9984 (FPC 1.0599 → 0.9995). Complete-block half-fit can simultaneously fall as small tensors leave the complete-block population.
- **No new accuracy or activation experiments were included in the width sweeps.** ConvNeXtV2 Nano retains the unresolved 8.03% FP32 baseline; its compression describes that saved checkpoint.

### BDI vs FPC at four widths (INT8 dynamic weights, complete 64–512 B packed blocks)

Source: `bdi_fpc_comparison/bdi_fpc_comparison_comprehensive.md` (built from saved physical measurements; no new runs). Saving = 100 × (1 − encoded/source bytes) on complete blocks; negative means expansion. Values are rounded; exact winner decisions use byte totals.

| Model | 64 B BDI | 64 B FPC | 128 B BDI | 128 B FPC | 256 B BDI | 256 B FPC | 512 B BDI | 512 B FPC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CCT | −1.23% | −1.31% | −0.42% | −0.53% | −0.39% | −0.39% (tie) | −0.20% | −0.20% (tie) |
| ConvNeXtV2 Nano | −1.51% | −1.52% | −0.73% | −0.75% | −0.37% | −0.38% | −0.20% | −0.20% (tie) |
| DenseNet121 | −1.04% | −1.17% | −0.25% | −0.41% | −0.01% | −0.13% | +0.08% | −0.01% |
| GoogLeNet | +45.26% | +58.96% | +39.94% | +59.12% | +33.77% | +59.32% | +29.23% | +59.44% |
| InceptionV3 | +60.55% | +70.60% | +57.28% | +70.86% | +53.38% | +71.21% | +49.20% | +71.39% |
| MobileNetV2 | −0.91% | −1.07% | −0.16% | −0.35% | +0.10% | −0.06% | +0.12% | +0.02% |
| MobileNetV4 | −0.80% | −0.99% | −0.19% | −0.37% | −0.13% | −0.21% | −0.20% | −0.20% (tie) |
| ResNet18 | −1.55% | +6.65% | −0.78% | +7.05% | −0.39% | +7.23% | −0.20% | +7.32% |
| VGG16-BN | +0.07% | +1.02% | +0.79% | +1.65% | +1.14% | +1.96% | +1.31% | +2.12% |

(Exact byte totals determine ties and winners; percentages rounded to 2 decimals. The same values appear in `Results3/weight_widths_all_models_20261019/tables/physical_sizes.csv`.)

**Decision guidance from the comparison:**

- FPC is the stronger storage choice for the measured GoogLeNet, InceptionV3, ResNet18 and VGG16-BN INT8 weights across widths. BDI only wins narrowly on the remaining models at 64 B, and those models still expand under both codecs at 64 B.
- BDI fits blocks dominated by one common base, small immediates, all-zero blocks, or repeated 8-byte values; FPC fits mixed compressible 32-bit word patterns and zero runs.
- At each codec's best measured whole-tensor width, BDI's gains on CCT, DenseNet121 and the two MobileNets are only ~0.10–0.67% including scales; ConvNeXt expands under both. External directories or allocator overhead could outweigh such small gains.
- These are storage measurements on the recorded checkpoints/quantizers, not latency, bandwidth, energy, or trained-accuracy recommendations.

## 4. Full-test quantized accuracy (nine models × eleven policies × 10,000 images)

Source: `Results3/full_accuracy_20261019/accuracy.csv` and `report.html`; independent verification `verification.json` = passed, 99/99, 990,000 predictions. All values are percentages on the complete CIFAR-10 test split. Floating-point forward simulations with quantized/dequantized weights and optional module-output activation quantization. The batch-local `findings.md` is an in-progress snapshot that still says “running”; it is stale and superseded by `status.json`, `accuracy.csv`, `report.html`, and `verification.json`.

| Model | FP32 | dynamic W16 | dynamic W8 | channel W8 | dynamic WA16 | dynamic WA8 | channel WA8 | tensor keep1D W8 | channel-all W8 | tensor keep1D WA8 | channel-all WA8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CCT-7/3x1 | 9.47% ⚠ | 9.47% | 9.49% | 9.49% | 9.47% | 9.58% | 9.58% | 9.49% | 9.49% | 9.58% | 9.58% |
| ConvNeXtV2 Nano | 8.03% ⚠ | 8.03% | 7.98% | 7.97% | 8.03% | 7.95% | 7.99% | 7.98% | 7.97% | 7.95% | 7.99% |
| DenseNet121 | 10.00% ⚠ | 10.00% | 10.00% | 10.00% | 10.00% | 10.00% | 10.00% | 10.00% | 10.00% | 10.00% | 10.00% |
| GoogLeNet | 92.20% | 92.20% | 92.22% | 92.19% | 92.20% | 92.00% | 92.07% | 92.18% | 92.18% | 92.20% | 92.27% |
| InceptionV3 | 93.35% | 93.35% | 93.27% | 93.37% | 93.36% | 93.30% | 93.44% | 93.24% | 93.33% | 93.30% | 93.36% |
| MobileNetV2 | 10.46% ⚠ | 10.47% | 10.22% | 10.20% | 10.46% | 10.30% | 10.22% | 10.22% | 10.20% | 10.30% | 10.22% |
| MobileNetV4 | 10.00% ⚠ | 10.00% | 10.00% | 10.00% | 10.00% | 10.00% | 10.00% | 10.00% | 10.00% | 10.00% | 10.00% |
| ResNet18 | 92.59% | 92.59% | 92.56% | 92.56% | 92.59% | 92.32% | 92.23% | 92.47% | 92.50% | 92.28% | 92.20% |
| VGG16-BN | 93.45% | 93.45% | 93.48% | 93.50% | 93.45% | 93.31% | 93.26% | 93.48% | 93.45% | 93.34% | 93.28% |

⚠ Five checkpoints have near-chance FP32 baselines (chance = 10% for 10-class CIFAR-10): CCT, ConvNeXtV2 Nano, DenseNet121, MobileNetV2, MobileNetV4. Quantized changes on these rows cannot be interpreted as useful accuracy preservation.

Findings for the four stronger baselines (GoogLeNet, InceptionV3, ResNet18, VGG16-BN):

- Across the 10 non-FP32 policies, the **largest accuracy drop is 0.39 percentage points** (ResNet18 `channel_all_wa8`: 92.20% vs 92.59%). For GoogLeNet, InceptionV3 and VGG16-BN, every policy stays within about ±0.2 pp of its FP32 baseline.
- Examples: GoogLeNet FP32 92.20% → best quantized 92.27% (`channel_all_wa8`), worst 92.00% (`dynamic_wa8`); InceptionV3 FP32 93.35% → 93.37% (`channel_w8`), 93.27% (`dynamic_w8`); VGG16-BN FP32 93.45% → 93.50% (`channel_w8`), 93.26% (`channel_wa8`); ResNet18 FP32 92.59% → 92.56% (`dynamic_w8`/`channel_w8`), 92.20% (`channel_all_wa8`).
- The **controlled 2×2 INT8 grid** (`ablation.csv`) separates scaling axis from 1-D preservation. All contrast changes are small (about −0.20 to +0.27 pp on these populations; many are exactly 0.00 pp). Full per-model/contrast rows are in `accuracy.csv`, `ablation.csv`, `report.html`.
- Historical subset (1,000 images) accuracies used in the earlier report were: GoogLeNet FP32 92.3 / W8 92.8 / WA8 92.2 / C-W8 92.6; InceptionV3 93.9 / 93.6 / 93.5 / 93.9; ConvNeXtV2 Nano 8.1 / 8.2 / 7.8 / 7.7. The full-test table above supersedes those for accuracy claims.
- **Interpretation limits:** floating-point dequantized simulation is not integer kernel execution; activation quantization applies only to hooked module outputs while functional ops and residual additions stay FP32; activation scales are shared from 128 training images; no QAT or production calibration was tested; no latency/energy was measured; weak checkpoints remain unexplained for most models.
- `accuracy_storage.csv` joins accuracy to physical weight compression only for matching existing policies; the four added ablation policies have no matched physical sweep and are excluded from that join. Savings there are versus represented bytes, not FP32 or complete deployed model.

## 5. ConvNeXtV2 Nano checkpoint audit (20 October 2026)

Source: `Results3/convnext_checkpoint_audit_20261020/findings.md`, `audit.json`, `parameter_audit.json`, `training_diagnostics.json`.

- Supplied checkpoint SHA-256: `c42da7b22f6d11fb5896aee21169244f2f3ee687b98c535eb07b1ded749954e0`.
- Fresh unquantized full-test run reproduces **8.03%** (803/10,000), with **10,000/10,000** predictions agreeing with the historical baseline.
- Strict loading followed by exact equality of every loaded tensor passed; all **140 tensors (3,389,770 values)** are finite.
- All **99/99 checked affine/GRN tensors retain constructor defaults:** biases and GRN gamma/beta zero, normalization weights one. The file is a bare state dictionary with no optimizer/epoch/training metrics/normalization metadata. This is strong evidence of an initialization-like checkpoint but does not prove complete training history or original seed.
- Independent functional forward agrees on 16 fixed training images (maximum absolute logit difference 0).
- Local architecture: depths `[2,2,6,2]`, dimensions `[40,80,160,320]`, 3×3 stride-1 stem, 10 output classes. Any replacement must match this graph or receive a new model identity.
- Preprocessing diagnostics on 256 fixed training images only: original CIFAR normalization 7.81%, CIFAR population std 8.59%, ImageNet normalization 7.81%, unit interval 10.55%. None recovers a trained recipe.
- **Conclusion:** the weak baseline is reproducible without quantization and is most likely a checkpoint-quality/provenance issue. Obtain a trained checkpoint for this graph with source, training recipe, label mapping, normalization, epoch and reported held-out accuracy; evaluate it under a new experiment identity and keep the old file's results labeled as measurements of that old file.

## 6. Location, clustering, activation stability and redundancy (validated scoped populations)

Source: `Results3/validated_20261014/tables/*`, `professor_report/findings.md`, `experiments_report_v2`.

**Within-tensor layer/region prediction of weight half-fit (64 B BDI):**

| Model | Global Brier | Layer Brier | 1,024-block region Brier |
|---|---:|---:|---:|
| GoogLeNet | 0.2489 | 0.1303 | 0.1292 |
| InceptionV3 | 0.2347 | 0.0926 | 0.0918 |

Most gain comes from layer membership under this interpolation split (hold out block indices ≡ 4 mod 5); region adds a small improvement. This is within-tensor interpolation, not extrapolation to new checkpoints/models.

**Activation stability across the 100 captured inputs (held-out 40 IDs trained on 60):**

| Model | Complete positions | Always half-fit | Switches class | Held-out Brier global | Held-out Brier layer | Held-out Brier position |
|---|---:|---:|---:|---:|---:|---:|
| GoogLeNet | 304 | 49.67% | 23.68% | 0.2438 | 0.1712 | 0.0236 |
| InceptionV3 | 294 | 3.06% | 94.22% | 0.2425 | 0.2425 | 0.1955 |
| ConvNeXtV2 Nano | 5 | 0.00% | 0.00% | 0.0000 | 0.0000 | 0.0000 |

InceptionV3's selected late-BN positions are highly input-dependent: position helps relative to global/layer Brier but does not make a static half-capacity safe. GoogLeNet has many stable half-fit positions. ConvNeXtV2 Nano has only five complete positions and they never half-fit; its zero error is constant-class, not predictive evidence. MobileNetV4 selected activation outputs are short tails; no complete INT8 activation block supports an analogous claim.

**Exact redundancy:** GoogLeNet complete-block dynamic INT8 population has **41.45%** all-zero blocks, **49.41%** duplicate occurrences and **50.59%** unique blocks; InceptionV3 has **57.31%** zero blocks, **64.08%** duplicate occurrences and **35.92%** unique blocks. Adjacent block groups of 2/4/8 sum existing streams with all headers; no deduplication codec is claimed, and redundancy savings are not credited to BDI/FPC. Spatial maps show observed logical block clustering in tensor order, not physical memory contiguity.

## 7. Worst-case and tail results (`experiments_report_v2`)

Source: `experiments_report_v2/tail_compression_findings.md`, `experiments_report_v2/tables/tail_compression/` (large CSV/Parquet tables preserved locally; HTML/PDF embed findings). Analysis covers **231 completed configurations**, **1,350 complete-block codec/format populations**, **852 nonempty partial-tail populations**. It reads existing measurements only.

Main findings:

- **P99.9 = MAX in all 1,350 complete-block populations**; there is no positive final P99.9-to-MAX gap. Maximum tie frequencies range from **3.0102% to 100%**; the maximum is a common size state, commonly the RAW boundary block, not a rare outlier. For populations smaller than 1,000 observations nearest-rank P99.9 must equal MAX; this is identified in the data.
- **Raw expansion is bounded and mainly header cost:** packed RAW candidate is valid+1 bytes in both codecs; framed RAW is valid+7 bytes; fallback is `1 + min(source, packed)` and costs one byte even when compressed. Extreme expansion is therefore not unbounded codec blow-up.
- **Framed compressed FPC blocks can still expand past 64 B** at 64-byte source width when canonical saving is smaller than frame cost: GoogLeNet 5,066 blocks, InceptionV3 5,611, ResNet18 31,819, VGG16-BN 30,158; CCT, ConvNeXtV2 Nano, DenseNet121, MobileNetV2, MobileNetV4: 0.
- **Complete INT8/dynamic 64 B packed BDI/FPC P50 = MAX = 65 B** for CCT (99.62% at max), ConvNeXtV2 Nano (99.94%), DenseNet121 (99.41%), MobileNetV2 (99.26%), MobileNetV4 (99.12%), ResNet18 (BDI 99.98%; FPC P50 65 with max 51.25% and some compressed), VGG16-BN (BDI 98.14%, FPC 90.17%). GoogLeNet: BDI P50 39/max 65 at 49.01%; FPC P50 13/max 65 at 20.06%. InceptionV3: BDI P50 1/max 65 at 34.39%; FPC P50 2/max 65 at 15.34%.
- **Max-location concentration:** e.g. GoogLeNet FPC maxima concentrated in `inception5a.branch1.conv.weight` (19.36% of maxima from 3.89% of blocks; top five tensors 57.98%); InceptionV3 FPC `Mixed_7a.branch3x3_2.conv.weight` 16.68% of maxima from 2.56% of blocks (top five 70.17%); CCT BDI/FPC maxima nearly uniformly spread across blocks (`blocks.0.mlp.0.weight` 9.85% of maxima from 9.82% of blocks).
- **Tail volume is usually small in model bytes** (e.g. 64 B INT8 tensor-policy BDI packed tails: CCT 0 tails; ConvNeXtV2 Nano 25 tails/497 B; DenseNet121 29/261 B; GoogLeNet 24/765 B; InceptionV3 24/812 B; MobileNetV2 25/313 B; MobileNetV4 20/300 B; ResNet18 and VGG16-BN 0 tails). Tails matter disproportionately for small-tensor populations and for whole-tensor width comparisons.
- Detailed capacity targets, worst-block examples, structural cohorts, location tables and histograms are in `experiments_report_v2/tables/tail_compression/` and summarized in `experiments_report_v2/experiments_report_v2.html` (dedicated Worst case and tail compression section) and `tail_compression_figures.pdf`.

## 8. Evidence status / verification summary

| Batch | Completion record | Independent verification record |
|---|---|---|
| Validated 58-config batch | `Results3/validated_20261014/` tables/manifest; 58 complete shards; 2,082,232 blocks | `verification.json`: passed, 11,863 checks; worst identities reconstructed; all-block accounting true |
| GoogLeNet/Inception width batch | `weight_widths_20261019/status.json`: complete; 48 configs (43 new + 5 refs) | `verification.json`/`.log`: passed; 25,672,182 new block rows, 223,446 independent stream decodes |
| All-model width batch | `weight_widths_all_models_20261019/status.json`: complete; 216 configs (130 new + 86 refs), 83,729,539 block observations | `verification.json`: passed; 56,398,725 new rows; 1,966 source reconstructions; 488,484 independent stream decodes; 23 tests passed; restart audit zero encoder calls |
| Full accuracy batch | `full_accuracy_20261019/status.json`: complete; 99/99 evaluations; 990,000 predictions (942,000 new, 48,000 reused) | `verification.json`: passed; verified 99/99; 990,000 predictions; 48,000 reused verified. (`verification_partial.json` is a superseded intermediate check.) |
| ConvNeXt audit | `convnext_checkpoint_audit_20261020/status.json`/audit: complete | 10,000/10,000 prediction agreement with historical baseline; strict load/default checks/independent forward recorded |
| Tail analysis | `experiments_report_v2/qa/tail_analysis_validation.json` and verification scripts | 231 configs, 1,350 complete-block populations, 852 tail populations; source hashes/cross-checks recorded |
| Professor report v2 | `professor_report/qa/` | Whole-data, numerical, browser and PDF verification records; all pages reviewed per report notes |
| Legacy package | `Compression_Study_Professor_Package/PACKAGE_MANIFEST.csv` | Hash manifest; original results copied unchanged; known estimator limitations documented |

## 9. Bottom-line scientific conclusions

1. **Compression is strongly model-, checkpoint- and quantizer-dependent.** Pooled nine-model averages from the legacy study are misleading as universal properties. GoogLeNet and InceptionV3 INT8 weights are highly compressible (mostly because dynamic per-tensor quantization creates many zeros); CCT, ConvNeXtV2 Nano, MobileNetV4 (and generally DenseNet121, MobileNetV2, ResNet18 under BDI) show tiny gains or expansion.
2. **FPC is the better general storage codec for the compressible measured weights; BDI is not a general winner.** BDI fits base/delta and zero/repeated-value cases and can be more compact for tiny blocks on sparse GoogLeNet/Inception weights (best at 16 B), but FPC yields larger whole-tensor savings on GoogLeNet, InceptionV3, ResNet18 and VGG16-BN and has best measured widths at 512 B.
3. **Format overhead and block width are first-order.** Raw packets expand to 65 B packed / 71 B framed at a 64 B source width; larger widths amortize headers but turn small tensors into tails and change complete-block populations. Reporting only complete-block percentages can obscure whole-tensor outcomes.
4. **Quantization policy materially changes the apparent compression advantage.** Channel scaling with 1-D weight preservation removes most of the dynamic INT8 sparsity/compressibility on GoogLeNet/InceptionV3 (half-fit drops from 46.7%/62.2% to 6.6%/7.1%), and the controlled 2×2 grid shows small accuracy contrasts on full test. Thus the large dynamic-INT8 compression gains are tied to a specific lossy quantization choice, not a property of arbitrary INT8 deployment.
5. **Four stronger checkpoints tolerate the tested simulated quantization within ≤0.39 pp on full test, but that is not native-integer validation.** Five checkpoints are near chance and cannot support useful accuracy preservation claims; ConvNeXtV2 Nano's 8.03% is reproducible and linked to initialization-like checkpoint state.
6. **There is real structure to exploit in future work:** layer identity strongly predicts weight half-fit within-tensor; GoogLeNet has stable half-fit activation positions; Inception late-BN positions are highly input-dependent; duplicate/zero blocks are abundant but not yet exploited by an implemented dedup/reference codec.
7. **Many important questions remain open** (all-model activation width sweeps, native integer kernels/QAT, trained checkpoints, predictor generalization, deployment metadata, hardware measurements). See `05_LIMITATIONS_AND_NEXT_STEPS.md`.
