# Methodology and scope of the validated follow-up

This extends the existing pipeline. Original Results/bdi_fpc and Results2 data are
unchanged. The previous professor-facing HTML/PDF and generators are preserved in
versions/2026-10-14_before_experiments. Detailed validated tables are in tables/
with the validated_ prefix; raw/canonical_data.json points to the canonical new data.

## Completed populations

* Complete selected weight tensors of MobileNetV4 and CCT: FP32, INT16 and INT8,
  each at 16/32/64/128/256/512 bytes.
* Complete selected INT8 weight tensors of GoogLeNet, Inception v3 and ConvNeXtV2
  Nano at 64 bytes, for the existing dynamic per-tensor method and an explicitly
  different per-output-channel Conv/Linear alternative. GoogLeNet INT16 at 64 bytes
  also completed. No unavailable model/representation is pooled as zero.
* Weight selection exactly matches the existing predicate: final parameter name
  component equals weight. Biases, buffers and differently named learned parameters
  (including any positional parameters) are outside this population. Complete means
  all tensors matching this predicate; it does not mean all checkpoint state bytes.
* Activation measurements: same 100 seed-0 CIFAR-10 test IDs as the legacy study,
  batch size one. Every complete hooked floating output tensor with at most 4096
  values in MobileNetV4, GoogLeNet, Inception and ConvNeXt is captured. No tensor
  prefix is truncated. Inception's initial population is classifier tails only;
  a SEPARATE configuration adds the entire Mixed_7c.branch3x3_2b.bn output, selected
  by name before analysis. These overlapping configurations are never pooled.
* Activation scales are frozen from 128 disjoint TRAINING images (seed 37, first
  training batch), not estimated from the test measurements. Their sources remain
  FP32 forward captures represented post hoc, not integer-network activation traces.

## Actual codec bytes and version boundaries

The original C bridge, quantizer and normalized-v2 codecs are preserved. A new
validated_codecs module emits and independently decodes three physical formats:

1. Packed canonical: BDI 4-bit mode, payload, one selector per base-width value,
   byte alignment; FPC 1-bit raw/compressed mode, word prefixes/zero-run lengths,
   payload, byte alignment. Source length, codec and block width are supplied by
   the external tensor/block directory. These are actual bytes, not just bit counts.
2. Self-identifying F1/B1 framed stream: 2 magic bytes, 1 mode byte, 4-byte source
   length, and an aligned body. All emitted bytes are measured. The canonical mode
   is repacked into the frame's mode field; canonical and framed metadata are not
   double counted. Raw 64-byte blocks produce 65 packed or 71 framed bytes.
3. Optional fallback: one emitted flag byte followed by original source bytes or
   packed codec bytes, whichever is shorter, with raw selected on ties. Its decoder
   verifies the original. It costs 1+min(source,packed), not min(source,packed).

FPC uses the existing normalized-v2 word patterns and runs of up to eight zero
words. BDI v3 fixes normalized-v2's unconditional first-word explicit base to the
paper's first NON-IMMEDIATE word, retaining six base/delta organizations, all-zero
and repeated 8-byte modes, selectors and deterministic ties. It chooses the smallest
legal encoded mode, including RAW. Expansion is metadata overhead of this selected
mode, not an artificially forced rejected pattern. These results are not equivalent
to legacy estimators or to the normalized-v2 smoke sizes.

Primary tables use complete blocks only. Tensor tails stay unpadded in separate
strata; valid bytes and zero padding bytes (zero) are recorded. Padded-tail alternative
sizes are recorded without merging them into the primary population. Byte saving is
1 minus total encoded bytes divided by total VALID source bytes. P50/P90/P95/P99/MAX
use exact integer nearest-rank order statistics, no interpolation. All tied MAX counts
and deterministic first identities are saved; source SHA-256 and exact bytes permit
reconstruction. Groups of 2/4/8 consecutive 64-byte blocks SUM existing streams,
including their repeated metadata; they never recompress at a different width.

Every distinct input byte string is encoded and decoded in all three formats.
Identical bytes may reuse a checked result, but every observation and every stream's
storage cost remains counted. NumPy inverse mappings are checked byte-for-byte.
Block tables store emitted streams; source tables store represented original tensors.
Independent verification checks accounting over EVERY row and reconstructs worst
sources to decode the saved streams. Parquet container byte counts are file sizes,
not codec payload totals. Reported weight footprints add 8 bytes per tensor or channel
delta; shape/offset directory, bias/buffer state and operator/runtime metadata remain
external. These are scoped weight-data footprints, not complete executable model size.
Actual little-endian float64 deltas are emitted to raw/quantization_metadata/*/
deltas.bin, with external index JSON and separately recorded file sizes. Recomputing
the represented tensor bytes from checkpoints or saved FP32 captures verifies every
source against its saved bytes; sidecar length matches the recorded delta count.

Algorithm sources: [BDI paper, section 5.1](https://www.cs.toronto.edu/~pekhimenko/Papers/pact12_pekhimenko.pdf)
and [FPC technical report, table 1](https://pages.cs.wisc.edu/~alaa/papers/tr1500_frequent_pattern_compression.pdf).
The local frames, little-endian LSB-first packing and extended block widths are explicit
software format choices; they are not claims about those papers' cache organizations.

## Quantized forward evaluation

The 1000-image evaluation subset uses seed 0, without replacement, identical IDs and
labels for all policies. FP32 checkpoint loading is strict. CPU, four threads,
deterministic algorithms, batch size 16, same CIFAR normalization as the repository
training script. Predictions, labels, IDs, checkpoint/dataset hashes, per-tensor zero
counts and clipping counts are saved, so accuracy and paired changes are recomputable.

Dynamic W16/W8 applies the SAME existing per-tensor power-of-two fixed-point method:
delta=2**(ceil(log2(max_abs+1e-12))-(bits-1)); ties-to-even rounding, signed clamping,
then dequantization before forward execution. Biases and buffers remain FP32. WA16/WA8
also quantize/dequantize all supported module outputs with frozen training-derived
maxima from the original FP32 network. Functional operators/residual sums between
hooked modules remain FP32. C-W8/C-WA8 use output-channel axis 0 for multidimensional
Conv/Linear weights and preserve 1-D normalization weights in FP32; their extra scale
count and retained FP32 weights are included in scoped physical weight totals.

These are EXECUTABLE quantization simulations with floating-point operators, not
native integer kernels or post-hoc accuracy guesses. They do not measure integer
latency, energy or activation footprint under an integer deployment. Wilson 95%
intervals describe individual accuracy proportions; exported paired discordances and
exact binomial tests compare predictions on the same IDs. Small subset differences
do not establish full-test noninferiority. ConvNeXt's weak FP32 baseline is reported
explicitly; no useful accuracy preservation is inferred from a weak baseline.

## Spatial, structure, prediction and redundancy definitions

Layout: flatten each contiguous tensor in C order, little endian. Block index starts
at zero independently for every tensor/input/representation/width. Offset=index*B.
Recorded layer order is parameter/module registration, not an execution trace or a
physical address map. Module invocation and nested output identity remain in tensor
names; signatures and shapes must match across the 100 inputs.

Runs contain consecutive complete blocks fitting B/2 or exceeding B/2. All four
transition counts and conditional next-fit probabilities are exported. Spatial plots
select maximum p(1-p) among tensors with at least 256 complete blocks and show up to
1024 consecutive blocks; table statistics cover the entire selected tensor.

Weight predictors hold out block indices congruent to 4 modulo 5. Global, layer and
1024-block region probabilities use the remaining indices; this is within-tensor
INTERPOLATION, not extrapolation to new models/checkpoints. Activation predictors
train on the first 60 sorted IDs and test on 40 disjoint IDs at the same complete
positions. Metrics include Brier, accuracy and class-balanced accuracy; constant
classes cannot demonstrate extra predictive information. Fixed-position stability
includes mean/population std, nearest-rank P95/P99/MAX and fit probabilities at
16/32/64 B. Tails are labeled separately in the position CSV.

Exact redundancy uses source bytes as dictionary keys, with equality, separately
within each model/role/representation/width. Duplicate occurrences=n-unique; within-
layer duplicates and additional cross-layer unique signatures are separate counts.
All-zero and constant-byte blocks are counted. Activation redundancy includes across-
input repetition; it is not a per-input deduplicated model size. Approximate similarity
compares at most 1024 deterministically strided ADJACENT complete pairs per tensor/input
using XOR popcount. It is not an all-pairs nearest-neighbor search. Neither analysis
is counted as achieved BDI/FPC savings. Structural metrics reuse Phase 1: unique values,
byte entropy, repeated 32-bit words, represented-value zeros and integer deltas.

## Reproducibility and unfinished coverage

Each completed shard has checkpoint and source/stream hashes, selected population,
implementation IDs and codec source hash. The final reproducibility inventory hashes
the runner, quantizer, hooks, model definitions, dataset and checkpoints. Existing
experiments are never overwritten; interrupted shards remain incomplete and are
excluded. The original Phase 1 runner now refuses an existing output directory.
The new runner resumes matching completed shards and supports a fresh --output.

All nine models, all activations and six widths are NOT complete. Native integer
execution, full-test quantized inference, training-aware quantization, deployment
containers, lifetime/traffic traces, architectural simulation and training provenance
of the weak ConvNeXt checkpoint remain follow-ups. No placement, runtime performance
or achieved deduplication benefit is claimed.

The preserved original FP32 census implies approximately 73.2 million weight blocks
and 2.60 billion output-activation blocks for a complete nine-model, three-
representation, six-width sweep over the existing 100 inputs. This approximation
uses FP32 bytes*(1+1/2+1/4)*sum(1/B), excluding tensor-tail ceilings. Each block
needs two independent codecs plus multiple emitted-format checks and source metrics.
The initial CPU benchmark measured about 2760 source blocks/second for two 64 B codec
round trips before metrics and I/O; it is a cost proxy, not a sweep ETA. The scale
justifies the explicitly prioritized populations. See the canonical feasibility.json.

Completed shards: 58. Represented source-block observations across distinct
width/representation configurations: 2,082,232.
Incomplete preserved configurations: googlenet_weights_fp32_dynamic_64.

Separate complete-test FP32 baselines (10,000 images each):
* convnextv2_nano: 803/10000 (8.03%).
* googlenet: 9220/10000 (92.20%).
* inception_v3: 9335/10000 (93.35%).
