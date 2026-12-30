# Worst-case and tail compression

The analysis reuses 231 completed scientific configurations. Each
model, role, experiment representation/policy, logical block width, codec and physical
format is separate. Earlier referenced weight runs occur once. Historical capped
estimators, different-version bounded smoke runs, synthetic previews and unfinished
shards are excluded. Scoped activation captures are included with their original
selection and calibration policy; they do not imply all-model activation coverage.

## Definitions and reproducibility

Percentiles use exact nearest rank ceil(n*p), including P99.9 = ceil(999*n/1000).
P50/P90/P95/P99/P99.9/MAX are integer physical bytes. Complete source blocks and
unpadded tails have separate denominators. Tail size percentiles mix different valid
lengths; expansion factors always divide by actual valid source length. Compression
ratio is original/encoded; expansion factor is encoded/original. MAX includes its
exact tie count and frequency. Worst tables show the first ten blocks by absolute
size and first ten by expansion factor per population, with deterministic source/index
tie breaking. They are examples, not an exhaustive listing of every maximum tie.
Source histograms retain every maximum location and input frequency without exporting
millions of identical ties. Block indices and offsets reset at each source tensor/input.

Physical accounting is bit exact. Packed metadata comprises mode/prefix and BDI
selector bits. Payload includes BDI explicit base and deltas. Framed metadata includes
the existing 56-bit frame header; its mode replaces the canonical mode. Body alignment
is recomputed from recorded bit counts. Fallback RAW has valid_bytes*8 payload and an
8-bit flag; fallback compressed has canonical payload/metadata/alignment plus that flag.
No source zero padding is charged; tails are unpadded. External directories, shape,
allocator alignment, saved quantization scales, overflow pointers and hardware ECC
are outside these per-block streams. No invented cache-line alignment is added.

Capacity targets are the minimum integer slot bytes covering at least the requested
block fraction. Discrete ties often yield more coverage. uniform_slot_array_bytes is
n*capacity; it does not store overflowing data by itself. Two explicit hypothetical
totals add either entire overflow streams or just excess bytes beyond the slot. Both
exclude allocator and directory costs; exact_variable_stream_bytes is the observed
stream sum. These are storage models, not achieved hardware allocation measurements.

Run `python experiments_report_v2/tail_analysis.py --rehash` with `.analysis_deps` on
PYTHONPATH. No codec or model is invoked. Checkpoints, producing verifiers, partitions,
derived table hashes and reconciliation counts are in `qa/tail_analysis_validation.json`.
Per-configuration caches resume extraction; --rehash checks source bytes on reuse.

## Observed tails

Of 1,350 complete-block codec/format populations, 1,350
have P99.9 = MAX and 0 have a positive final gap. Maximum tie frequency
ranges from 3.0102% to 100%.
There are 852 separate nonempty partial-tail populations. A zero P99.9-to-MAX
gap does not imply that typical blocks equal MAX: compare P50, maximum frequency,
and the whole histogram. For fewer than 1,000 observations, nearest-rank P99.9 must
equal MAX; `p999_resolves_below_max` explicitly identifies this resolution limit.

Largest positive complete-block gaps (configuration/codec/format, P50, P99.9, MAX, maximum frequency):

None observed. The maximum is a common size state in every complete-block population.

1,320 complete-block populations have P99.9 rank below the final observation; 1,320 of them still have P99.9 = MAX. P90 is below MAX in 3, P95 in 3, and P99 in 0 populations. Formats of one source configuration are separate accounting observations, not independent replications.

Complete INT8 tensor-policy 64-byte packed populations:

|Model|Codec|P50|P99.9|MAX|MAX %|Expansion %|
|---|---|---:|---:|---:|---:|---:|
|cct|bdi|65|65|65|99.6166|99.6166|
|cct|fpc|65|65|65|99.6166|99.6166|
|convnextv2_nano|bdi|65|65|65|99.9390|99.9390|
|convnextv2_nano|fpc|65|65|65|99.9390|99.9390|
|densenet121|bdi|65|65|65|99.4085|99.4085|
|densenet121|fpc|65|65|65|99.4085|99.4085|
|googlenet|bdi|39|65|65|49.0131|49.0131|
|googlenet|fpc|13|65|65|20.0623|20.0623|
|inception_v3|bdi|1|65|65|34.3865|34.3865|
|inception_v3|fpc|2|65|65|15.3376|15.3376|
|mobilenet_v2|bdi|65|65|65|99.2559|99.2559|
|mobilenet_v2|fpc|65|65|65|99.2559|99.2559|
|mobilenet_v4|bdi|65|65|65|99.1248|99.1248|
|mobilenet_v4|fpc|65|65|65|99.1248|99.1248|
|resnet18|bdi|65|65|65|99.9811|99.9811|
|resnet18|fpc|65|65|65|51.2526|51.2526|
|vgg16_bn|bdi|65|65|65|98.1358|98.1358|
|vgg16_bn|fpc|65|65|65|90.1724|90.1724|

Framed FPC compressed-mode expansion at this width (canonical saving smaller than frame cost):

- cct: 0 complete blocks use compressed FPC mode but exceed 64 B when framed.
- convnextv2_nano: 0 complete blocks use compressed FPC mode but exceed 64 B when framed.
- densenet121: 0 complete blocks use compressed FPC mode but exceed 64 B when framed.
- googlenet: 5,066 complete blocks use compressed FPC mode but exceed 64 B when framed.
- inception_v3: 5,611 complete blocks use compressed FPC mode but exceed 64 B when framed.
- mobilenet_v2: 0 complete blocks use compressed FPC mode but exceed 64 B when framed.
- mobilenet_v4: 0 complete blocks use compressed FPC mode but exceed 64 B when framed.
- resnet18: 31,819 complete blocks use compressed FPC mode but exceed 64 B when framed.
- vgg16_bn: 30,158 complete blocks use compressed FPC mode but exceed 64 B when framed.

Tail volume in 64 B INT8 tensor-policy BDI packed streams:

- cct: 0 tails, 0 tail stream bytes, 0.00000% of complete-plus-tail stream bytes.
- convnextv2_nano: 25 tails, 497 tail stream bytes, 0.01457% of complete-plus-tail stream bytes.
- densenet121: 29 tails, 261 tail stream bytes, 0.00374% of complete-plus-tail stream bytes.
- googlenet: 24 tails, 765 tail stream bytes, 0.02548% of complete-plus-tail stream bytes.
- inception_v3: 24 tails, 812 tail stream bytes, 0.00952% of complete-plus-tail stream bytes.
- mobilenet_v2: 25 tails, 313 tail stream bytes, 0.01398% of complete-plus-tail stream bytes.
- mobilenet_v4: 20 tails, 300 tail stream bytes, 0.10425% of complete-plus-tail stream bytes.
- resnet18: 0 tails, 0 tail stream bytes, 0.00000% of complete-plus-tail stream bytes.
- vgg16_bn: 0 tails, 0 tail stream bytes, 0.00000% of complete-plus-tail stream bytes.

Where maxima occur in those same populations (share is compared with tensor volume):

- cct/bdi: blocks.0.mlp.0.weight supplies 9.854% of maxima from 9.816% of blocks (1.004x relative concentration); top five tensors supply 49.269%.
- cct/fpc: blocks.0.mlp.0.weight supplies 9.854% of maxima from 9.816% of blocks (1.004x relative concentration); top five tensors supply 49.269%.
- convnextv2_nano/bdi: stages.3.0.pwconv1.weight supplies 12.197% of maxima from 12.190% of blocks (1.001x relative concentration); top five tensors supply 54.889%.
- convnextv2_nano/bdi: stem_conv.weight supplies 100.000% of maxima from 4.000% of blocks (25.000x relative concentration); top five tensors supply 100.000%.
- convnextv2_nano/fpc: stages.3.0.pwconv1.weight supplies 12.197% of maxima from 12.190% of blocks (1.001x relative concentration); top five tensors supply 54.889%.
- convnextv2_nano/fpc: stem_conv.weight supplies 100.000% of maxima from 4.000% of blocks (25.000x relative concentration); top five tensors supply 100.000%.
- densenet121/bdi: features.transition3.conv.weight supplies 7.628% of maxima from 7.583% of blocks (1.006x relative concentration); top five tensors supply 15.019%.
- densenet121/bdi: features.denseblock1.denselayer2.norm1.weight supplies 3.448% of maxima from 3.448% of blocks (1.000x relative concentration); top five tensors supply 17.241%.
- densenet121/fpc: features.transition3.conv.weight supplies 7.628% of maxima from 7.583% of blocks (1.006x relative concentration); top five tensors supply 15.019%.
- densenet121/fpc: features.denseblock1.denselayer2.norm1.weight supplies 3.448% of maxima from 3.448% of blocks (1.000x relative concentration); top five tensors supply 17.241%.
- googlenet/bdi: inception5b.branch2.1.conv.weight supplies 11.312% of maxima from 12.102% of blocks (0.935x relative concentration); top five tensors supply 41.768%.
- googlenet/bdi: inception4a.branch3.1.bn.weight supplies 25.000% of maxima from 4.167% of blocks (6.000x relative concentration); top five tensors supply 100.000%.
- googlenet/fpc: inception5a.branch1.conv.weight supplies 19.362% of maxima from 3.885% of blocks (4.984x relative concentration); top five tensors supply 57.976%.
- googlenet/fpc: inception4b.branch2.0.bn.weight supplies 50.000% of maxima from 4.167% of blocks (12.000x relative concentration); top five tensors supply 100.000%.
- inception_v3/bdi: Mixed_7a.branch3x3_2.conv.weight supplies 7.438% of maxima from 2.557% of blocks (2.908x relative concentration); top five tensors supply 31.890%.
- inception_v3/bdi: Mixed_5b.branch5x5_1.bn.weight supplies 33.333% of maxima from 4.167% of blocks (8.000x relative concentration); top five tensors supply 100.000%.
- inception_v3/fpc: Mixed_7a.branch3x3_2.conv.weight supplies 16.675% of maxima from 2.557% of blocks (6.520x relative concentration); top five tensors supply 70.167%.
- inception_v3/fpc: Mixed_5b.branch5x5_1.bn.weight supplies 33.333% of maxima from 4.167% of blocks (8.000x relative concentration); top five tensors supply 100.000%.
- mobilenet_v2/bdi: features.18.0.weight supplies 18.598% of maxima from 18.459% of blocks (1.007x relative concentration); top five tensors supply 53.468%.
- mobilenet_v2/bdi: features.0.0.weight supplies 33.333% of maxima from 4.000% of blocks (8.333x relative concentration); top five tensors supply 100.000%.
- mobilenet_v2/fpc: features.18.0.weight supplies 18.598% of maxima from 18.459% of blocks (1.007x relative concentration); top five tensors supply 53.468%.
- mobilenet_v2/fpc: features.0.0.weight supplies 33.333% of maxima from 4.000% of blocks (8.333x relative concentration); top five tensors supply 100.000%.
- mobilenet_v4/bdi: conv_head.0.weight supplies 18.112% of maxima from 17.953% of blocks (1.009x relative concentration); top five tensors supply 74.711%.
- mobilenet_v4/bdi: stage3.0.block.3.0.weight supplies 100.000% of maxima from 5.000% of blocks (20.000x relative concentration); top five tensors supply 100.000%.
- mobilenet_v4/fpc: conv_head.0.weight supplies 18.112% of maxima from 17.953% of blocks (1.009x relative concentration); top five tensors supply 74.711%.
- mobilenet_v4/fpc: stage3.0.block.3.0.weight supplies 100.000% of maxima from 5.000% of blocks (20.000x relative concentration); top five tensors supply 100.000%.
- resnet18/bdi: layer4.0.conv2.weight supplies 21.127% of maxima from 21.123% of blocks (1.000x relative concentration); top five tensors supply 79.209%.
- resnet18/fpc: layer4.0.conv1.weight supplies 20.380% of maxima from 10.562% of blocks (1.930x relative concentration); top five tensors supply 66.953%.
- vgg16_bn/bdi: classifier.3.weight supplies 49.554% of maxima from 49.888% of blocks (0.993x relative concentration); top five tensors supply 78.146%.
- vgg16_bn/fpc: classifier.3.weight supplies 50.992% of maxima from 49.888% of blocks (1.022x relative concentration); top five tensors supply 78.661%.

Conditional structural observations for those populations:

- cct_weights_int8_dynamic_64/bdi: typical_le_p50: RAW 99.617%, mean zeros 0.488%, byte entropy 5.689 bits; maximum: RAW 100.000%, mean zeros 0.490%, byte entropy 5.710 bits.
- cct_weights_int8_dynamic_64/fpc: typical_le_p50: RAW 99.617%, mean zeros 0.488%, byte entropy 5.689 bits; maximum: RAW 100.000%, mean zeros 0.490%, byte entropy 5.710 bits.
- convnextv2_nano_weights_int8_dynamic_64/bdi: typical_le_p50: RAW 99.912%, mean zeros 1.940%, byte entropy 5.275 bits; maximum: RAW 100.000%, mean zeros 1.941%, byte entropy 5.280 bits.
- convnextv2_nano_weights_int8_dynamic_64/fpc: typical_le_p50: RAW 99.912%, mean zeros 1.940%, byte entropy 5.275 bits; maximum: RAW 100.000%, mean zeros 1.941%, byte entropy 5.280 bits.
- densenet121_weights_int8_dynamic_64/bdi: typical_le_p50: RAW 99.382%, mean zeros 1.875%, byte entropy 5.267 bits; maximum: RAW 99.973%, mean zeros 1.886%, byte entropy 5.298 bits.
- densenet121_weights_int8_dynamic_64/fpc: typical_le_p50: RAW 99.382%, mean zeros 1.875%, byte entropy 5.267 bits; maximum: RAW 99.973%, mean zeros 1.886%, byte entropy 5.298 bits.
- googlenet_weights_int8_dynamic_64/bdi: typical_le_p50: RAW 0.044%, mean zeros 98.368%, byte entropy 0.080 bits; maximum: RAW 100.000%, mean zeros 37.948%, byte entropy 2.943 bits.
- googlenet_weights_int8_dynamic_64/fpc: typical_le_p50: RAW 0.012%, mean zeros 98.370%, byte entropy 0.083 bits; maximum: RAW 100.000%, mean zeros 11.093%, byte entropy 4.070 bits.
- inception_v3_weights_int8_dynamic_64/bdi: typical_le_p50: RAW 0.010%, mean zeros 99.992%, byte entropy 0.000 bits; maximum: RAW 100.000%, mean zeros 36.328%, byte entropy 2.970 bits.
- inception_v3_weights_int8_dynamic_64/fpc: typical_le_p50: RAW 0.006%, mean zeros 99.992%, byte entropy 0.000 bits; maximum: RAW 100.000%, mean zeros 6.594%, byte entropy 4.405 bits.
- mobilenet_v2_weights_int8_dynamic_64/bdi: typical_le_p50: RAW 99.199%, mean zeros 2.040%, byte entropy 5.210 bits; maximum: RAW 100.000%, mean zeros 2.056%, byte entropy 5.252 bits.
- mobilenet_v2_weights_int8_dynamic_64/fpc: typical_le_p50: RAW 99.199%, mean zeros 2.040%, byte entropy 5.210 bits; maximum: RAW 100.000%, mean zeros 2.056%, byte entropy 5.252 bits.
- mobilenet_v4_weights_int8_dynamic_64/bdi: typical_le_p50: RAW 98.792%, mean zeros 0.565%, byte entropy 5.596 bits; maximum: RAW 100.000%, mean zeros 0.572%, byte entropy 5.664 bits.
- mobilenet_v4_weights_int8_dynamic_64/fpc: typical_le_p50: RAW 98.881%, mean zeros 0.565%, byte entropy 5.601 bits; maximum: RAW 100.000%, mean zeros 0.572%, byte entropy 5.664 bits.
- resnet18_weights_int8_dynamic_64/bdi: typical_le_p50: RAW 99.981%, mean zeros 15.261%, byte entropy 3.346 bits; maximum: RAW 100.000%, mean zeros 15.251%, byte entropy 3.346 bits.
- resnet18_weights_int8_dynamic_64/fpc: typical_le_p50: RAW 51.253%, mean zeros 15.261%, byte entropy 3.346 bits; maximum: RAW 100.000%, mean zeros 5.933%, byte entropy 4.036 bits.
- vgg16_bn_weights_int8_dynamic_64/bdi: typical_le_p50: RAW 98.136%, mean zeros 16.714%, byte entropy 4.060 bits; maximum: RAW 100.000%, mean zeros 15.182%, byte entropy 4.135 bits.
- vgg16_bn_weights_int8_dynamic_64/fpc: typical_le_p50: RAW 90.172%, mean zeros 16.714%, byte entropy 4.060 bits; maximum: RAW 100.000%, mean zeros 13.509%, byte entropy 4.256 bits.

## What causes the difficult blocks?

`tail_causes` contrasts the P50-and-below body, P99-and-above upper body, strict
above-P99.9 exceptions, and all maximum ties. Inclusive upper cohorts may be large
when a percentile lies on a raw spike; the strict exceptional cohort avoids calling
that whole spike a rare tail. Codec mode and payload/metadata/alignment explain the
emitted size directly. Zero fraction, byte entropy, repeated words, unique values and
small-delta fraction provide descriptive associations, not causal intervention tests.
An entropy average alone cannot prove a codec's pattern failure; the recorded mode
is the direct evidence of the format selected.

RAW selection caps the packed candidate at valid+1 bytes in both codecs. Thus extreme
absolute expansion is bounded by the implementation's raw candidate, while a frame
can spend seven bytes above valid RAW length. Fallback still needs its one-byte flag;
it can lose one byte relative to packed for a compressed stream, and RAW on ties can
discard a codec mode without changing the observed size. Full-block physical expansion
can therefore be common header cost, rather than a few runaway encodings. The saved
bit accounting, rather than a capped legacy estimator, makes that distinction visible.

Tail length can also restrict mode eligibility: FPC only attempts its compressed
32-bit-word patterns when valid length is divisible by four. Non-word-aligned tails
therefore take RAW even when their byte distribution looks simple. BDI base/delta
candidates have their own base-width divisibility constraints. `tail_length_effects`
retains each exact valid tail length, its divisibility, expansion and size cost so
these format constraints can be distinguished from high-entropy source values.

## Frequency, location and architectural opportunities

`layer_tail_locations` reports each layer/tensor's population share, MAX rate and share
of all MAX blocks, strict exception count, expansion count and observed-input coverage.
The full source-size histogram preserves sample IDs for scoped activations. Concentration
must be judged against layer volume: a large layer may contribute many maxima without
a higher maximum rate. No physical address, access order, lifetime or concurrent-live
population was recorded here. Logical tensor locality supports investigating placement
policies; it does not establish spatial locality in a deployed memory system.

When P99.9 equals MAX, a P99.9 slot buys no capacity reduction over a MAX slot. Inspect
P90/P95 targets and their measured overflow volume before proposing a small overflow
pool. When a positive final gap is genuinely rare and tied to a few tensors, a tensor
exception directory or separate capacity class is a candidate. Compare the modeled
full-stream and split-stream totals, then add real pointers, alignment and traffic.
Payload-dominated RAW regions suggest bypass/RAW placement; metadata-dominated short
tails suggest a shared tail area or coalesced framing, requiring a new format evaluation.
Static weights can use measured tensor classes; activations need disjoint-input validation
and an overflow guarantee. None of these designs has been implemented or benchmarked.

Five supplied checkpoints have near-chance classifier baselines; their distributions
describe those saved files. Conclusions about trained models need useful trained
checkpoint identities. Representation changes and preserved 1D FP32 tensors under the
channel policy must also be retained when interpreting cross-model comparisons.
