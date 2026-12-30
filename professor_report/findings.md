# Evidence-backed findings

All results below are measured in the scoped new populations. Legacy estimates and
normalized-v2 smoke evidence remain separate. Tables referenced here are in the
canonical Results3/validated_20261014/tables folder or the report tables/ copies.

## Physical sizes and codec dependence

* mobilenet_v4, INT8/64 B: BDI half-fit 0.88%, net packed saving -0.80%; FPC half-fit 0.88%, saving -0.99%. BDI expansion affects 99.12% of complete blocks.
* cct, INT8/64 B: BDI half-fit 0.38%, net packed saving -1.23%; FPC half-fit 0.38%, saving -1.31%. BDI expansion affects 99.62% of complete blocks.
* googlenet, INT8/64 B: BDI half-fit 46.70%, net packed saving +45.26%; FPC half-fit 62.16%, saving +58.96%. BDI expansion affects 49.01% of complete blocks.
* inception_v3, INT8/64 B: BDI half-fit 62.22%, net packed saving +60.55%; FPC half-fit 73.69%, saving +70.60%. BDI expansion affects 34.39% of complete blocks.
* convnextv2_nano, INT8/64 B: BDI half-fit 0.06%, net packed saving -1.51%; FPC half-fit 0.06%, saving -1.52%. BDI expansion affects 99.94% of complete blocks.

Raw 64 B blocks reach 65 B packed and 71 B framed. The worst-case table identifies
exact source locations and all tie counts. This overhead is not an intrinsic bound
on information entropy or on every possible codec. Many CCT/MobileNet/ConvNeXt
blocks do not benefit under either tested codec, while highly sparse represented
GoogLeNet/Inception weights do. This directly contradicts treating one nine-model
pooled legacy average as a universal compressibility property.

Exact-source replay: for 337,830 complete Inception INT8 blocks, unchanged legacy FPC returns 10,870,263 estimated bytes versus 6,355,660 actually emitted packed bytes in the new implementation. Legacy/new half-fit changes 71.01% to 73.69%. The implementations differ, especially zero-run handling; metadata addition alone cannot reproduce this result. Original saved outputs are unchanged.

## Quantization affects the apparent advantage

* googlenet: subset FP32 92.3%, W8 92.8%, WA8 92.2%, C-W8 92.6%. Zero fraction falls from 68.68% dynamic to 26.64% channel; BDI half-fit falls from 46.70% to 6.58%. Channel policies retain normalization weights in FP32, so this is an explicit composite alternative, not an isolated axis-only experiment.
* inception_v3: subset FP32 93.9%, W8 93.6%, WA8 93.5%, C-W8 93.9%. Zero fraction falls from 77.42% dynamic to 26.77% channel; BDI half-fit falls from 62.22% to 7.12%. Channel policies retain normalization weights in FP32, so this is an explicit composite alternative, not an isolated axis-only experiment.
* convnextv2_nano: subset FP32 8.1%, W8 8.2%, WA8 7.8%, C-W8 7.7%. Zero fraction falls from 1.94% dynamic to 1.50% channel; BDI half-fit falls from 0.06% to 0.29%. Channel policies retain normalization weights in FP32, so this is an explicit composite alternative, not an isolated axis-only experiment.

The unusually high GoogLeNet/Inception zero fractions are sensitive to the quantizer
and remain compatible with high observed subset accuracy under the existing dynamic
method. That does not prove acceptable accuracy on all test images or an integer
deployment. ConvNeXt already has a near-chance FP32 baseline, so its tiny accuracy
changes do not demonstrate useful accuracy preservation. Verify checkpoint/training
provenance before attributing this baseline weakness to any compression scheme.

## Location, clustering and input dependence

* googlenet weight half-fit Brier: global 0.2489, layer 0.1303, region 0.1292. Most gain comes from knowing the layer; region adds a smaller improvement under this interpolation split.
* inception_v3 weight half-fit Brier: global 0.2347, layer 0.0926, region 0.0918. Most gain comes from knowing the layer; region adds a smaller improvement under this interpolation split.
* googlenet, 304 complete positions over 100 inputs: always half-fit 49.67%, switches class 23.68%. Held-out Brier global 0.2438, layer 0.1712, position 0.0236.
* inception_v3, 294 complete positions over 100 inputs: always half-fit 3.06%, switches class 94.22%. Held-out Brier global 0.2425, layer 0.2425, position 0.1955.
* convnextv2_nano, 5 complete positions over 100 inputs: always half-fit 0.00%, switches class 0.00%. Held-out Brier global 0.0000, layer 0.0000, position 0.0000.

The selected Inception late-BN positions are highly input-dependent; knowing their
position helps but does not make a static half-capacity universally safe. GoogLeNet
has substantially more stable locations. ConvNeXt selected positions never half-fit,
so location adds no predictive benefit in that population. MobileNetV4 selected
outputs are short tails; no complete INT8 activation block supports an analogous
claim. Spatial maps and whole-tensor run/transition tables show exact observed
clustering, not physical memory contiguity. Location-specific probabilities motivate
trace-based policy tests, not a demonstrated speed or energy improvement.

## Redundancy and width

* googlenet: 41.45% zero blocks, 49.41% duplicate occurrences, 50.59% unique blocks.
* inception_v3: 57.31% zero blocks, 64.08% duplicate occurrences, 35.92% unique blocks.
* mobilenet_v4/bdi: total packed/valid bytes, including unpadded tails, change 1.0573 at 16 B to 0.9922 at 512 B; complete-block half-fit changes 0.00% to 0.00%. Small tensors become tails at larger widths and leave the complete-block coverage population.
* mobilenet_v4/fpc: total packed/valid bytes, including unpadded tails, change 1.0553 at 16 B to 0.9952 at 512 B; complete-block half-fit changes 1.04% to 0.00%. Small tensors become tails at larger widths and leave the complete-block coverage population.
* cct/bdi: total packed/valid bytes, including unpadded tails, change 1.0606 at 16 B to 0.9984 at 512 B; complete-block half-fit changes 0.00% to 0.00%. Small tensors become tails at larger widths and leave the complete-block coverage population.
* cct/fpc: total packed/valid bytes, including unpadded tails, change 1.0599 at 16 B to 0.9995 at 512 B; complete-block half-fit changes 0.38% to 0.00%. Small tensors become tails at larger widths and leave the complete-block coverage population.

Larger blocks can amortize format overhead while reducing half-fit coverage; the
actual direction is recorded separately for each codec/model. Adjacent-block group
capacities sum streams and retain all per-block headers. Exact or approximate
redundancy savings have not been achieved by a deduplicating codec in this study.

## Prioritized next experiments

1. Verify ConvNeXt checkpoint/training provenance and reproduce its expected FP32
   accuracy before making architecture-level comparisons of trained models.
2. Extend the seven quantized forward policies to all 10,000 test images, then use
   native integer kernels with a documented supported operator graph and QAT or
   production calibration where appropriate. Re-capture those actual activations.
3. Extend physical complete-tensor studies to the remaining models, activation
   locations and six widths, with the same immutable shard configuration.
4. Test layer/position predictors on new checkpoint seeds and disjoint workloads,
   then replay explicit allocation/overflow policies on lifetime and traffic traces.
5. Implement and account for any reference/deduplication format separately before
   claiming storage savings from redundancy.
