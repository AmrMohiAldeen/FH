# Evidence that is still needed

Implementation update, 14 October 2026: the follow-up now includes 58 complete physical-size configurations, 2,082,232 identity-preserving source blocks, exact redundancy and spatial/stability analyses, seven executable forward policies on 1,000 test images in three models, and FP32 baselines on all 10,000 images. See [methodology.md](methodology.md) and [findings.md](findings.md) for exact coverage. These are separately versioned new measurements; the original nine-model results remain capped estimates and the earlier ResNet18 smoke remains separate.

Still missing: complete physical sweeps for all nine models and all activation locations; full-test quantized forward accuracy; native integer execution and its actual activation traces; ConvNeXt checkpoint/training provenance; cross-checkpoint prediction generalization; complete deployment-container metadata; and architectural lifetime/traffic/overflow experiments. The requirements below retain the original comprehensive experiment specification. Completed scoped evidence does not imply these full populations are covered.

## 1. Complete encoded-size distributions for all nine models

Run a separately versioned experiment with explicitly specified BDI and FPC implementations for FP32/INT16/INT8, 32/64/128-byte blocks, tensor-aligned weights and the documented activation output locations. It must record:

Record the exact parameter-selection predicate. The original weight scope selects a final path component exactly equal to `weight`; differently named parameters are outside that scope. Any broader parameter population must be identified as a changed experiment population.

- A stable source/tensor/block ID; model, full layer/operator name and type, representation, sample ID, tensor invocation, logical width, actual source byte length, source offset and tail flag.
- Canonical payload, mode/prefix, selector and alignment bits, plus canonical byte length. Record external framing/container/quantization-scale metadata separately and state its amortization scope.
- Actual serialized stream length and a successful exact decode/round-trip flag for each block.
- Selected codec mode and word-pattern counters with explicit denominators.
- Pre-fallback encoding candidate sizes and separately labeled RAW/fallback output. Do not silently cap away candidate expansion or construct a per-block best-codec oracle.
- A published tail policy: unpadded final tails versus zero-padded fixed-width blocks must remain distinguishable.

Do not retroactively call these sizes equivalent to the original C estimators: the existing canonical BDI excludes repeated four-byte mode and includes per-value selectors; its FPC has zero-run encoding. Preserve original results as a distinct experiment/version. Fully accounted capacities cannot be reconstructed from the original capped return values alone.

## 2. Quantization accuracy for the existing checkpoints

Evaluate original FP32 and the exact saved INT16/INT8 per-tensor quantization policies on a documented test set. Record accuracy/error metrics, clamping counts and quantization parameters. Focus on GoogLeNet and Inception v3, whose saved INT8 weight zero fractions are 68.68% and 77.42%.

The read-only checkpoint audit in this revision verifies why these zeros arise: nonzero FP32 values inside the saved ±delta/2 rounding interval reproduce every audited INT8 zero count. It does not run quantized inference or establish an acceptable accuracy trade-off. Any alternative calibration, per-channel scaling or precision policy is a new experiment, not a relabeling of these results.

Existing integer activation results are post hoc representations of captured FP32-inference tensors. For an evaluated quantized network, collect activations from that actual quantized forward pass with its documented tensor-selection and calibration policy; keep those traces distinct from the current transformed FP32 captures.

## 3. Spatial clustering and redundancy

Save per-block offsets and identities at tensor boundaries so runs of difficult blocks can be analyzed in tensor order. Save exact source bytes or verifiable hashes plus equality checks for repeated-block analysis. Reset run statistics at tensor/input boundaries. Physical adjacency still requires an actual placement/address trace; tensor order alone is insufficient.

## 4. Activation distribution stability across inputs

Retain per-input/per-location block-size histograms and, when positional stability is desired, stable block offsets matched across samples. Record which locations/invocations occur and their counts. The current full study saves per-input aggregate byte totals only, so it supports variability of total saving, not per-input percentiles, positional variance or exact block stability.

Use the same documented sample set and calibration policy for comparisons. Distinguish sample-balanced, model-balanced and block-weighted summaries. Larger tensors and more repeated invocations must not silently count as more independent test inputs.

## 5. Architectural claims require separate measurement

Only if a future architecture is proposed: collect address placement, access ordering, lifetimes/reuse, peak live allocation and relevant encode/decode latency, bandwidth and energy measurements. Compression distributions and captured tensor volumes alone do not identify a memory-bank layout, physical traffic or a hardware benefit.
