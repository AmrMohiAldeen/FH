"""Write measured findings and exact reproducibility/scope documentation."""
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'professor_report';DATA=ROOT/'Results3/validated_20261014'

def main():
    read=lambda name:pd.read_csv(DATA/'tables'/(name+'.csv'))
    p=read('physical_sizes');accuracy=read('accuracy');red=read('redundancy');stable=read('activation_stability');pred=read('prediction');widths=[]
    def row(df,**kw):
        for k,v in kw.items():df=df[df[k]==v]
        return df.iloc[0]
    def weight(model,codec='bdi',policy='dynamic',rep='int8',b=64):
        return row(p,model=model,codec=codec,policy=policy,representation=rep,logical_bytes=b,role='weights',accounting='packed',population='complete_blocks')
    manifests=[json.loads(f.read_text()) for f in (DATA/'raw').glob('*/manifest.json')]
    complete=[m for m in manifests if m.get('status')=='complete'];incomplete=[m.get('key') for m in manifests if m.get('status')!='complete']
    methodology='''# Methodology and scope of the validated follow-up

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
'''
    methodology+=f'\nCompleted shards: {len(complete)}. Represented source-block observations across distinct\nwidth/representation configurations: {sum(m["blocks"] for m in complete):,}.\nIncomplete preserved configurations: {", ".join(incomplete)}.\n'
    full_file=DATA/'tables/accuracy_full_fp32.csv'
    if full_file.exists() and len(pd.read_csv(full_file)):
        full=pd.read_csv(full_file);methodology+='\nSeparate complete-test FP32 baselines (10,000 images each):\n'
        for _,r in full.iterrows():methodology+=f'* {r.model}: {int(r.correct)}/10000 ({r.accuracy_percent:.2f}%).\n'
    findings='# Evidence-backed findings\n\nAll results below are measured in the scoped new populations. Legacy estimates and\nnormalized-v2 smoke evidence remain separate. Tables referenced here are in the\ncanonical Results3/validated_20261014/tables folder or the report tables/ copies.\n\n'
    findings+='## Physical sizes and codec dependence\n\n'
    for key in ['mobilenet_v4','cct','googlenet','inception_v3','convnextv2_nano']:
        b=weight(key);f=weight(key,'fpc');findings+=f'* {key}, INT8/64 B: BDI half-fit {b.fit_half:.2f}%, net packed saving {b.saved_percent:+.2f}%; FPC half-fit {f.fit_half:.2f}%, saving {f.saved_percent:+.2f}%. BDI expansion affects {b.expansion_percent:.2f}% of complete blocks.\n'
    findings+='\nRaw 64 B blocks reach 65 B packed and 71 B framed. The worst-case table identifies\nexact source locations and all tie counts. This overhead is not an intrinsic bound\non information entropy or on every possible codec. Many CCT/MobileNet/ConvNeXt\nblocks do not benefit under either tested codec, while highly sparse represented\nGoogLeNet/Inception weights do. This directly contradicts treating one nine-model\npooled legacy average as a universal compressibility property.\n\n'
    replay=read('legacy_same_source');r=row(replay,model='inception_v3',codec='fpc',policy='dynamic')
    findings+=f'Exact-source replay: for {int(r.n):,} complete Inception INT8 blocks, unchanged legacy FPC returns {int(r.legacy_bytes):,} estimated bytes versus {int(r.packed_bytes):,} actually emitted packed bytes in the new implementation. Legacy/new half-fit changes {r.legacy_half_fit_percent:.2f}% to {r.packed_half_fit_percent:.2f}%. The implementations differ, especially zero-run handling; metadata addition alone cannot reproduce this result. Original saved outputs are unchanged.\n\n'
    findings+='## Quantization affects the apparent advantage\n\n'
    for key in ['googlenet','inception_v3','convnextv2_nano']:
        a=row(accuracy,model=key,policy='fp32');w=row(accuracy,model=key,policy='dynamic_w8');wa=row(accuracy,model=key,policy='dynamic_wa8');c=row(accuracy,model=key,policy='channel_w8')
        dynamic=weight(key);channel=weight(key,policy='channel')
        findings+=f'* {key}: subset FP32 {a.accuracy_percent:.1f}%, W8 {w.accuracy_percent:.1f}%, WA8 {wa.accuracy_percent:.1f}%, C-W8 {c.accuracy_percent:.1f}%. Zero fraction falls from {w.weight_zero_percent:.2f}% dynamic to {c.weight_zero_percent:.2f}% channel; BDI half-fit falls from {dynamic.fit_half:.2f}% to {channel.fit_half:.2f}%. Channel policies retain normalization weights in FP32, so this is an explicit composite alternative, not an isolated axis-only experiment.\n'
    findings+='\nThe unusually high GoogLeNet/Inception zero fractions are sensitive to the quantizer\nand remain compatible with high observed subset accuracy under the existing dynamic\nmethod. That does not prove acceptable accuracy on all test images or an integer\ndeployment. ConvNeXt already has a near-chance FP32 baseline, so its tiny accuracy\nchanges do not demonstrate useful accuracy preservation. Verify checkpoint/training\nprovenance before attributing this baseline weakness to any compression scheme.\n\n'
    findings+='## Location, clustering and input dependence\n\n'
    for key in ['googlenet','inception_v3']:
        q=pred[(pred.model==key)&(pred.role=='weights')&(pred.representation=='int8')&(pred.policy=='dynamic')&(pred.codec=='bdi')].set_index('method')
        findings+=f'* {key} weight half-fit Brier: global {q.loc["global","brier"]:.4f}, layer {q.loc["layer","brier"]:.4f}, region {q.loc["region_1024","brier"]:.4f}. Most gain comes from knowing the layer; region adds a smaller improvement under this interpolation split.\n'
    for key,policy in [('googlenet','fixed_train_calibration'),('inception_v3','fixed_train_calibration_latebn'),('convnextv2_nano','fixed_train_calibration')]:
        q=stable[(stable.model==key)&(stable.policy==policy)&(stable.representation=='int8')&(stable.codec=='bdi')&(~stable.is_tail)]
        pr=pred[(pred.model==key)&(pred.policy==policy)&(pred.representation=='int8')&(pred.codec=='bdi')].set_index('method')
        findings+=f'* {key}, {len(q)} complete positions over 100 inputs: always half-fit {100*q.always_fit_32.mean():.2f}%, switches class {100*q.switches_fit_class.mean():.2f}%. Held-out Brier global {pr.loc["global","brier"]:.4f}, layer {pr.loc["layer","brier"]:.4f}, position {pr.loc["position","brier"]:.4f}.\n'
    findings+='\nThe selected Inception late-BN positions are highly input-dependent; knowing their\nposition helps but does not make a static half-capacity universally safe. GoogLeNet\nhas substantially more stable locations. ConvNeXt selected positions never half-fit,\nso location adds no predictive benefit in that population. MobileNetV4 selected\noutputs are short tails; no complete INT8 activation block supports an analogous\nclaim. Spatial maps and whole-tensor run/transition tables show exact observed\nclustering, not physical memory contiguity. Location-specific probabilities motivate\ntrace-based policy tests, not a demonstrated speed or energy improvement.\n\n'
    findings+='## Redundancy and width\n\n'
    for key in ['googlenet','inception_v3']:
        r=row(red,model=key,role='weights',representation='int8',policy='dynamic')
        findings+=f'* {key}: {r.all_zero_percent:.2f}% zero blocks, {r.duplicate_percent:.2f}% duplicate occurrences, {r.unique_percent:.2f}% unique blocks.\n'
    for key in ['mobilenet_v4','cct']:
        for codec in ['bdi','fpc']:
            a=weight(key,codec,b=16);b=weight(key,codec,b=512)
            aa=row(p,model=key,codec=codec,policy='dynamic',representation='int8',logical_bytes=16,role='weights',accounting='packed',population='all_including_unpadded_tails')
            bb=row(p,model=key,codec=codec,policy='dynamic',representation='int8',logical_bytes=512,role='weights',accounting='packed',population='all_including_unpadded_tails')
            findings+=f'* {key}/{codec}: total packed/valid bytes, including unpadded tails, change {aa.encoded_bytes/aa.source_bytes:.4f} at 16 B to {bb.encoded_bytes/bb.source_bytes:.4f} at 512 B; complete-block half-fit changes {a.fit_half:.2f}% to {b.fit_half:.2f}%. Small tensors become tails at larger widths and leave the complete-block coverage population.\n'
    findings+='\nLarger blocks can amortize format overhead while reducing half-fit coverage; the\nactual direction is recorded separately for each codec/model. Adjacent-block group\ncapacities sum streams and retain all per-block headers. Exact or approximate\nredundancy savings have not been achieved by a deduplicating codec in this study.\n\n## Prioritized next experiments\n\n1. Verify ConvNeXt checkpoint/training provenance and reproduce its expected FP32\n   accuracy before making architecture-level comparisons of trained models.\n2. Extend the seven quantized forward policies to all 10,000 test images, then use\n   native integer kernels with a documented supported operator graph and QAT or\n   production calibration where appropriate. Re-capture those actual activations.\n3. Extend physical complete-tensor studies to the remaining models, activation\n   locations and six widths, with the same immutable shard configuration.\n4. Test layer/position predictors on new checkpoint seeds and disjoint workloads,\n   then replay explicit allocation/overflow policies on lifetime and traffic traces.\n5. Implement and account for any reference/deduplication format separately before\n   claiming storage savings from redundancy.\n'
    (OUT/'methodology.md').write_text(methodology,encoding='utf-8');(OUT/'findings.md').write_text(findings,encoding='utf-8')
    (DATA/'methodology.md').write_text(methodology,encoding='utf-8');(DATA/'findings.md').write_text(findings,encoding='utf-8')
    commands='''# Reproduce the validated experiments

Use the existing dependencies and Python 3.12 from the workspace root:

```powershell
$env:PYTHONPATH = (Resolve-Path .analysis_deps).Path
$env:PYTHONDONTWRITEBYTECODE = 1
$py = 'C:\\Users\\Pc\\AppData\\Local\\Programs\\Python\\Python312\\python.exe'
& $py -m unittest compression_analysis.tests.test_validated_experiments compression_analysis.tests.test_codecs -v
& $py -m compression_analysis.validated_experiments
& $py -m compression_analysis.validated_experiments --models googlenet,inception_v3,convnextv2_nano --representations int8 --widths 64 --channel
& $py -m compression_analysis.validated_experiments --models googlenet --representations int16 --widths 64
& $py -m compression_analysis.validated_experiments --role activations --models mobilenet_v4,googlenet,inception_v3,convnextv2_nano --widths 64
& $py -m compression_analysis.validated_experiments --role activations --models inception_v3 --widths 64 --activation-extra-layer Mixed_7c.branch3x3_2b.bn
& $py -m compression_analysis.accuracy_validation
& $py -m compression_analysis.accuracy_validation --samples all --policies fp32 --output Results3/validated_20261014/accuracy_full_fp32
& $py -m compression_analysis.validated_analysis
& $py -m compression_analysis.legacy_replay
& $py -m compression_analysis.record_scale_directories
& $py -m compression_analysis.verify_validated_results
& $py professor_report/validated_documentation.py
& $py professor_report/validated_report.py
```

These are expensive experiments, but matching completed shards and forward policies
resume without recomputation. Use a fresh --output directory for changed populations
or codec versions. Partial shards are retained, not reported as completed data.
The actual run prioritized INT8/channel comparisons and retained an extra completed
GoogLeNet INT16 shard; incomplete extra FP32 files were not used.

PDF export and complete page rendering:

```powershell
$env:NODE_PATH = 'C:\\Users\\Pc\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\node\\node_modules'
$node = 'C:\\Users\\Pc\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\node\\bin\\node.exe'
& $node professor_report/export_pdf.cjs
& $node professor_report/verify_layout.cjs
$env:PYTHONPATH = ''
& 'C:\\Users\\Pc\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\python\\python.exe' professor_report/inspect_pdf.py
```

The exporter removes browser file-path/timestamp headers and uses custom page numbers.
Every final page must be visually reviewed, not only checked by text extraction.
Original report reproduction remains available in the versioned generator. Calling
generate_report.py alone regenerates the legacy report; validated_report.py performs
the explicit integration after verified follow-up measurements.
'''
    readme='''# Professor report: validated follow-up

Start with [the standalone report](report_professor.html) or its PDF. The separate
[supplement](report_professor_supplement.html) retains full layer atlases and legacy
evidence. All charts are embedded for offline use.

* `figures/`: SVG, vector PDF and 300 dpi PNG assets; V01-V06 are new measured studies.
* `tables/`: original CSVs retained plus validated_ copies of new summaries.
* `raw/canonical_data.json`: paths to canonical new streams/sources and separate
  original legacy/smoke results, without duplicating or mixing observations.
* `methodology.md`: accounting, precise populations, quantizers, layouts and limits.
* `findings.md`: measured answers, negative findings and scoped research directions.
* `versions/2026-10-14_before_experiments/`: previous delivered HTML/PDF, generators
  and original CSV hash inventory. Legacy original results are unchanged.
* `qa/`: unit/numerical/accounting/browser/PDF verification and page review records.

New canonical data: `../Results3/validated_20261014/`. It contains 58 completed
configuration shards, represented tensor bytes, emitted packed/framed/fallback
streams, checkpoint/dataset/source hashes, accuracy predictions and analysis tables.
Every distinct source byte pattern was decoded in every emitted format; inverse-map
checks prove reuse across identical observations. No deduplication storage saving is
subtracted. Full accounting is independently checked over all 2,082,232 source blocks.

Read the methodology before interpreting footprint as complete model/deployment size
or post-hoc activation capture as a quantized-network trace. In particular, the weak
ConvNeXt FP32 baseline limits accuracy interpretation. The main physical comparison
is five complete weight-model populations at 64 B; six-width sweeps cover two models.

'''+commands
    (OUT/'README.md').write_text(readme,encoding='utf-8');(DATA/'README.md').write_text(commands,encoding='utf-8')

if __name__=='__main__':main()
