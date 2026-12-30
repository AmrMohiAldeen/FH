# Exact behavior of the Phase 1 command

Update, 14 October 2026: the original Phase 1 runner now refuses an output directory
containing a manifest or raw Parquet files, preserving earlier runs. The older
overwrite behavior described below is superseded. Use a fresh output directory.
New resumable physical-size and executable quantization experiments are documented
in `Results3/validated_20261014/README.md`; the original codecs remain unchanged.

This describes the checked-in `compression_analysis` code when the command is entered from the workspace root, `C:\Users\Pc\Desktop\AUS\FH`:

```powershell
python -m compression_analysis.phase1 --models all --data weights,activations --activation-samples 256 --representations fp32,int32,int16,int8 --block-sizes 2,4,8,16,32,64,128,256,512 --seed 20260921 --device auto --output Results2/phase1
```

## What happens with the current `python` on this machine

As checked on 2026-09-25, the `python` on `PATH` is Python 3.13.3 and lacks `numpy`, `torch`, `pyarrow`, `pandas`, and `matplotlib`. I ran `python -m compression_analysis.phase1 --help`: it stopped while importing `compression_analysis.activations` with `ModuleNotFoundError: No module named 'numpy'`. The full command would stop at that same import, **before argument parsing or creating `Results2/phase1`**. The package's declared dependencies are in `compression_analysis/requirements.txt`. A different interpreter with those dependencies installed would proceed as documented below.

I did **not** run the full experiment. The remainder is a source-code walkthrough of a successful run. Actual runtime, device, file sizes, row counts, and compression ratios depend on the installed environment and data.

## Purpose and limits

The command characterizes selected model **weights** and observed **activations** from nine trained CIPHER image classifiers. It creates four byte representations of each included tensor, partitions each representation independently at nine byte widths, compresses and immediately decompresses every resulting block with both FPC and BDI, computes structural and redundancy measures, and writes raw Parquet data plus reproducibility records. “Lossless” refers to FPC/BDI recovering the **represented bytes**; integer quantization itself changes the original floating-point values. It does not train, alter checkpoints, evaluate prediction accuracy, use compressed weights during inference, or invoke the older C-based estimation command `compression_analysis.run`.

## Meaning of every command argument

| Argument | Concrete effect |
| --- | --- |
| `python -m compression_analysis.phase1` | Imports the package's `phase1.py`, parses the CLI, and calls `phase1_runner.run`. The package must be importable from the selected working directory/environment. |
| `--models all` | Uses the fixed registry, in this order: `cct`, `convnextv2_nano`, `densenet121`, `googlenet`, `inception_v3`, `mobilenet_v2`, `mobilenet_v4`, `resnet18`, `vgg16_bn`. It does not discover arbitrary checkpoint files. |
| `--data weights,activations` | Completes the weight stage across all models **before** beginning the activation stage. |
| `--activation-samples 256` | Selects 256 distinct CIFAR-10 **test images** without replacement; it does not mean 256 tensors. The same sorted image IDs are used for every model and both activation passes. |
| `--representations fp32,int32,int16,int8` | Produces each listed representation, in that order, for each selected weight or activation tensor. Value widths are 4, 4, 2, and 1 byte. |
| `--block-sizes 2,4,8,16,32,64,128,256,512` | Repartitions each represented tensor nine times using **byte** widths. Each width starts at offset zero. Partial final blocks remain unpadded. |
| `--seed 20260921` | Seeds NumPy's random generator for image-index selection and is recorded in metadata. It does not seed PyTorch or force deterministic CUDA kernels. |
| `--device auto` | After preflight, resolves to `cuda` when `torch.cuda.is_available()` is true, otherwise `cpu`. Activation inference uses that device; weight-stage model loads use the default CPU. |
| `--output Results2/phase1` | Resolves relative to the process's current working directory. From this workspace root it means `C:\Users\Pc\Desktop\AUS\FH\Results2\phase1`. |

Implicit defaults matter: `--activation-roles output` accepts only module outputs, `--near-pairs-per-tensor 1024` caps adjacent-pair comparisons per tensor and width, and preflight validation is enabled. The three smoke limits (`--max-tensors-per-model`, `--max-activation-tensors-per-sample`, `--max-source-bytes-per-tensor`) are unset. Thus this command has **no intentional sample, tensor, or source-byte truncation** beyond selecting 256 test images. `--dataset-root` defaults to `Data Compression/Datasets/Datasets/cifar10` under the workspace. Duplicate CSV values would be removed by the parser, although this invocation has none.

## Inputs, initial setup, and preflight

The registered checkpoints reside under `Data Compression/CIPHER_models/checkpoint/`: `cct_7_3x1.pt`, `convnextv2_nano.pt`, `densenet121.pt`, `googlenet.pt`, `inception_v3.pt`, `mobilenet_v2.pt`, `mobilenet_v4.pt`, `resnet18.pt`, and `vgg16_bn.pt`. All nine exist in the current workspace. For each load, the code constructs the registered model, uses `torch.load(checkpoint, map_location="cpu", weights_only=True)` when supported, optionally extracts a nested `state_dict`, requires a dictionary, loads it with `strict=True`, moves it to the requested device, and sets `.eval()`. Missing files, mismatched state keys, or construction errors abort the run. It hashes checkpoint files and, at the end, Python source files directly under `Data Compression/CIPHER_models/cifar10_models/`.

The CIFAR loader looks for `test_batch` either at the dataset root or beneath `cifar-10-batches-py/`; the current workspace has the latter. It unpickles the Python-format batch, reshapes data into `(N,3,32,32)` `uint8`, and reads labels. For each image it converts pixels to `float32`, divides by 255, and normalizes channels with mean `(0.4914,0.4822,0.4465)` and standard deviation `(0.2023,0.1994,0.2010)`. Inference receives one image at a time (`batch_size=1`). Labels are not used for accuracy. `np.random.default_rng(20260921).choice(N, size=256, replace=False)` picks image IDs; the code sorts those IDs and writes them to the dataset manifest. For the usual 10,000-image test split, that is 256 of 10,000.

After imports and CLI parsing, the runner resolves model and representation names, makes the output root's `raw/` and `reproducibility/` directories, and writes `experiment_manifest.json` with `status: incomplete`, a UTC start time, and a reconstructed command. It then executes deterministic preflight validation **before** loading experiment models/data or opening the six experiment Parquet writers. Preflight checks FPC patterns, BDI modes and boundary cases, both codecs on 64 random blocks at each of the nine widths (1,152 codec/block fuzz round trips), deterministic quantization, structural/redundancy metrics and a SQLite spill, activation hooks, and Parquet storage plus tail reconstruction. It writes the details to `reproducibility/validation_results.json`. Any failure marks the experiment manifest `failed` and raises an exception. An initial import error, such as this machine's missing NumPy, occurs earlier and writes no manifest.

## Weight stage, exactly in loop order

For each of the nine model keys it prints `[weights] <key>`, loads the checkpoint on CPU, records its path/length/SHA-256, and takes `model.named_parameters()` whose **last name component equals `weight`**. This includes applicable learned weights outside convolution/linear modules; it excludes biases and buffers such as running statistics. PyTorch parameter order supplies zero-based `layer_index`. The owning module supplies `layer_name` and `layer_type`.

Within each model, the loop is **representation first, then weight parameter**. For each pair it detaches and copies the tensor to CPU, makes it contiguous, converts or quantizes it, flattens to bytes, and writes one represented tensor source. It partitions those bytes at every requested width and records two independently validated codec results per block. It also adds the source bytes to exact- and near-redundancy analyses. Exact redundancy is accumulated across weight tensors separately for each representation. After finishing a model it discards the loaded model. There is **no forward pass** during weight characterization.

## Activation stage: two passes per model

The dataset and sorted 256 image IDs are loaded once. For each model, it prints `[activations] <key>`, loads its checkpoint on the resolved device, then performs these sweeps under `torch.inference_mode()`:

1. **Calibration:** run all 256 images, one at a time. For each accepted module-output tensor, store its maximum absolute value under a stable key of module order/name, invocation number, role, and nested tensor index. Also store a signature that includes shape and dtype. Reject a nonfinite calibration maximum and any change in the accepted signature sequence between images. Print a `calibration sample <position>/256 id=<ID>` line for each image.
2. **Characterization:** run the same 256 images again. For each accepted output, use the location's frozen maximum for INT32/INT16/INT8 quantization, then write one source for each of the four representations and characterize its blocks/redundancy. Require the location to have been calibrated and the signature sequence to match its calibration pass. Print a `characterization sample <position>/256 id=<ID>` line per image. Flush remaining exact summaries, discard the model, and empty CUDA's cache when CUDA is available.

This is **9 × 256 × 2 = 4,608 single-image model forward passes** if the run completes, excluding preflight's tiny synthetic model. The actual number of captured output tensors depends on model architecture and outputs.

The hooks register on named, supported PyTorch convolution, linear, normalization, activation, pooling, embedding, and multihead-attention submodules; they exclude container modules. Both forward pre-hooks and post-hooks run. Hook extraction recursively visits tensors in a tensor, tuple/list, or dictionary (dictionary keys sorted as strings), and de-duplicates tensor object identities within one extraction. Each encountered tensor is detached, copied to CPU, made contiguous, and cloned **before** the runner callback filters it. The default role filter accepts only `output`; inputs are therefore hooked/copied but discarded. Non-floating and empty outputs are also discarded. Repeated calls to a module have distinct invocation numbers. Nested output tensors have tensor indices. Thus the command analyzes selected submodule outputs, not all imaginable intermediate tensors or a separate top-level model-output record.

After calibration and before characterization, a per-model `[workload]` line estimates activation source bytes from the first image's accepted shapes times 256, estimates block count by multiplying bytes by `sum(1/B)`, doubles that for codec rows, and prints `350 × estimated_blocks` as a rough uncompressed-table byte count. It ignores ceiling/tail effects and actual Parquet encoding; it is a warning estimate, **not a limit**.

## Conversion to the four representations

All four representations are separate source byte streams for the same input tensor. They are flattened in contiguous C order and serialized little-endian (INT8 is a single signed byte):

| Name | Conversion | Bytes/value |
| --- | --- | ---: |
| `fp32` | Detach, CPU, contiguous, cast to FP32, flatten, write little-endian IEEE-754 binary32. An originally different dtype is cast. | 4 |
| `int32` | Symmetric signed fixed point with zero point 0; round ties to even, clamp to `[-2^31,2^31−1]`, write little-endian signed 32-bit. | 4 |
| `int16` | Same method, clamp to `[-32768,32767]`, write little-endian signed 16-bit. | 2 |
| `int8` | Same method, clamp to `[-128,127]`, write signed 8-bit. | 1 |

For integer bit width `b`, `scale_factor = b - 1 - ceil(log2(max_abs + 1e-12))`; `delta = 2 ** (-scale_factor)`; `q = clamp(torch.round(source / delta), -2**(b-1), 2**(b-1)-1)`. Integer conversion starts with a CPU `float64` tensor so the INT32 signed endpoints remain distinguishable. For weights, `max_abs` comes from **the entire weight tensor** independently. For activations, it is the maximum for a stable hooked position over the selected 256 images, frozen before pass two. Signature checks require the accepted output's shape and dtype to remain stable. Quantization scale factor, `delta` (field `quantization_scale`), zero point, policy, rounding, and clamp bounds are stored in each source row. Activation maxima and derived scales/deltas are also in `reproducibility/activation_calibration.json`. Inapplicable FP32 quantization fields are null. The calibration is for this characterization sample, not a production quantizer or accuracy validation.

## Block partitioning, tails, IDs, and scale

For a represented tensor of `L` bytes and a requested width `B`, the code slices `[0:B]`, `[B:2B]`, and onward. For `L > 0` it emits `ceil(L/B)` blocks at that width. An empty source would emit none. For this command, one source creates:

```text
source-block rows = sum(ceil(L/B) for B in [2,4,8,16,32,64,128,256,512])
codec rows        = 2 × source-block rows
```

It assigns one global `source_id` per represented tensor and one global `block_id` per slice **at a given width**. `block_index` restarts at zero for each width. `source_byte_offset = block_index × B`; `actual_source_bytes` is the slice length. A short final slice has `is_tail=true`; its original bytes are processed **without zero padding**. Widths restart at offset zero, so the same byte appears in separate width experiments. Nothing crosses tensor, layer, or sample boundaries. `block_class=micro` for 2/4/8 bytes and `architectural` for 16–512 bytes. The command keeps tails in the raw dataset. A later query can filter `is_tail=false` for the repository's primary fixed-block population.

For a large source, the nine widths make approximately `L × (1/2+1/4+...+1/512) ≈ 0.998L` source-block rows, plus ceiling effects, and twice that many codec rows. The four representations together comprise approximately **11 represented bytes per original element** (`4+4+2+1`). Each selected activation tensor repeats per image. The 2-byte partition dominates row count, so this can be a very large computation and dataset. No implicit work cap is applied.

## Measurements on each source block

`source_blocks.parquet` contains codec-independent statistics calculated from the represented **source slice**, never from padded bytes: distinct byte count; Shannon entropy of the byte histogram; fraction of one bits and binary entropy of that pooled fraction; longest contiguous zero-byte run and zero-byte-run count; and fractions of bytes, 16-bit units, and 32-bit units that belong to values repeated within the slice. The 16/32-bit repeated-unit fractions are null if the actual slice length is not a multiple of that unit width.

If the slice length is a multiple of its representation's value width, it also records the number of values; exact zero/nonzero counts and percentages; and unique value count. Otherwise those value fields are null: a 2-byte FP32 slice, for example, has no complete FP32 value. Integer-valued slices additionally record fractions fitting signed 4/8/16-bit ranges, min/max/range, and consecutive-value delta min/max/mean absolute value plus fractions of deltas fitting signed INT8/INT16/INT32. The code uses Python integers to avoid INT32 subtraction overflow. FP32 min/max/range are present only when all viewed values are finite; its delta summaries require finite differences. Signed-fit fields are null for FP32. Fewer than two whole values leave delta fields null. These metrics describe quantized values where applicable, not the pre-quantization tensor.

## FPC and BDI, separately for every block

Both codecs build a real encoded byte stream, immediately decode it, and require the resulting bytes to match the source slice exactly. Failure raises an assertion identifying model, role, layer, tensor, sample, representation, width, block index, codec, and mode. The streams themselves are **not stored per block**; they can be regenerated from the source bytes and codec. The program does not invoke the older `BDICompression/compression.c` estimators.

### FPC details

FPC attempts word patterns only for a nonempty block whose length is divisible by four. It views each four bytes as a little-endian 32-bit word. Zero words are grouped in runs of one through eight: a three-bit `000` prefix and three bits for run length minus one. A nonzero word takes the first matching pattern in this order: signed 4-bit (`001`, 4 payload bits), signed 8-bit (`010`, 8 bits), signed 16-bit (`011`, 16 bits), zero low 16 bits (`100`, high 16-bit payload), two sign-extendable 8-bit halves (`101`, 16 bits), a repeated byte four times (`110`, 8 bits), or full 32-bit literal (`111`, 32 bits). Prefixes are grouped before payloads, bits are packed least-significant first, and the body is padded to a byte boundary. `pattern_000_count` counts zero **words**, including all words in zero runs; other counts count words using those patterns.

If the padded FPC body is **at least as long as** the uncompressed source, or word patterns are ineligible, it selects `raw`, uses source bytes as the body, and clears pattern counts. All full 2-byte blocks therefore select FPC RAW. `fpc_word_pattern_eligible` is true for a block of at least four bytes with length divisible by four, regardless of whether FPC eventually selects RAW; it is null for BDI rows. Note that the RAW decision compares **body bytes** with source bytes, while the final canonical size includes a mode bit. A selected `fpc` result can still have no canonical byte savings.

### BDI details

BDI constructs candidates in this order: RAW; ZERO if every byte is zero; REPEAT_8BYTE if the nonempty length is divisible by eight and every eight-byte value matches; then six `(base width, delta width)` modes `(8,1)`, `(8,2)`, `(8,4)`, `(4,1)`, `(4,2)`, `(2,1)` bytes. It does **not** implement a repeated-four-byte mode. A base/delta candidate requires a nonempty block divisible by its base width. It takes the first base-width value as explicit base. For each value it prefers a signed immediate that fits the delta width (selector for zero base); otherwise it tries a signed modular difference from the explicit base (selector for explicit base). The candidate is invalid if neither fits for any value. It stores one selector bit per base-width value, the explicit base, and fixed-width deltas. The result records the explicit base in hexadecimal, delta width in **bytes**, and selector counts.

BDI chooses the candidate with the fewest **canonical bytes**, including a four-bit mode field and alignment. Equal-size candidates retain construction order, so RAW wins a tie. The possible reported modes are `raw`, `zero`, `repeat_8byte`, `base8_delta1`, `base8_delta2`, `base8_delta4`, `base4_delta1`, `base4_delta2`, and `base2_delta1`.

### Size accounting and ratios

Each codec also emits a local **seven-byte F1/B1 frame**: two magic bytes, one mode byte, and a little-endian 32-bit source length. That frame makes immediate stream decoding possible. The **primary** compression metrics use `canonical_codec_bytes`, not the full serialized frame length. Canonical FPC counts its one mode bit, prefixes, payload, and byte-alignment bits. Canonical BDI counts its four mode bits, base/delta payload, selectors, and alignment. RAW still pays its mode field and alignment and normally expands the source by one canonical byte. `serialization_wrapper_bits = serialized_stream_bits - canonical_codec_bits` reports the extra framed-stream accounting. The seven-byte frame should not be confused with the canonical metadata field.

For actual source block length `S > 0` and canonical result length `C`, a codec row records `compression_ratio = S/C`, `bytes_saved = S-C`, `percentage_saved = 100 × (1-C/S)`, and `is_size_beneficial = (C < S)`. A ratio under 1 and negative savings mean expansion. Rows also contain payload, mode/prefix, selector, alignment, metadata, canonical, framing/wrapper, serialized, and total bit/byte accounting; selected mode; FPC pattern counts or BDI details; and `round_trip_status=true`. The FPC and BDI rows are independent results for the same `block_id`.

## Exact and near redundancy

These are observations on represented **source bytes** at each requested row width. They do not influence codec choice and do not deduplicate stored data.

* **Exact redundancy:** Partition tensors with the same unpadded-tail rule. For each width and representation, count byte-identical rows within a tensor, within a layer, and across layers within that model. Weight and activation accumulators are separate. Activation layer/model scopes can include multiple selected images. SHA-256 finds candidates and a byte-for-byte comparison confirms equality. Output includes total, all-zero, constant-byte, unique, and duplicate row counts; duplicate percentage; greatest multiplicity; unique bytes after hypothetical deduplication; and potential saved source bytes **without accounting for references or indices**. At 10,000 unique rows in a scope, the counter spills to a temporary SQLite database and normally deletes it after summarizing.
* **Near redundancy:** Compare **adjacent rows within the same represented tensor**, never an all-pairs nearest-neighbor search. If there are more than 1,024 adjacent pairs at a width, sample left indices with stride `ceil(pair_count/1024)`. Record exact stride/cap, pair indices and byte offsets, differing-byte count, bit Hamming distance, and normalized bit Hamming distance. Missing bytes on a shorter tail count as differing bytes and eight bit differences each. At most 1,024 pair rows are written per represented tensor and width.

## Output tree and schemas

A completed run writes the following under `Results2/phase1/`:

| Relative path | Contents |
| --- | --- |
| `experiment_manifest.json` | Status `complete`; UTC start/end and elapsed seconds; reconstructed command; schema version; resolved device; row counts; number of source blocks and represented source bytes; codec mode counts; config; file paths, lengths, and SHA-256; `oracle_results=false`. Its `files` map covers the six Parquet and reproducibility files, not itself. |
| `raw/tensor_sources.parquet` | One row per represented tensor, with global `source_id`, model/layer/tensor identity, shape, role, representation, sample ID, batch size, full binary `source_bytes`, and quantization policy/parameters. Weight sample ID and batch size are null; activation batch size is 1. |
| `raw/source_blocks.parquet` | One row per slice and width, with global `block_id`, `source_id`, logical width, block index, source byte offset, actual source length, tail flag, micro/architectural class, and all source structural metrics. No duplicate raw slice. |
| `raw/block_results.parquet` | One FPC and one BDI row per **weight** block, joined by `block_id`, with modes, accounting, ratios/savings, round-trip status, and mode-specific details. |
| `raw/activation_block_results.parquet` | The same codec-result schema for **activation** blocks. |
| `raw/redundancy_results.parquet` | Exact-redundancy summaries by model, data role, representation, width, scope, and scope name. |
| `raw/near_redundancy_results.parquet` | Deterministically selected adjacent-pair comparisons with tensor identity, width, offsets, and distances. |
| `reproducibility/validation_results.json` | Preflight results. |
| `reproducibility/dataset_manifest.json` | CIFAR-10 test split, selected IDs, sample count, seed, preprocessing text, batch-file path/hash. |
| `reproducibility/model_hashes.json` | Used checkpoint paths/sizes/hashes and model-source Python file paths/hashes. |
| `reproducibility/activation_calibration.json` | Per-model hook-position maxima and integer scales/deltas. |
| `reproducibility/experiment_config.json` | Resolved options and policies, including schema version `phase1-normalized-v2`. |
| `reproducibility/commands.txt` | Reconstructed invocation beginning with the actual Python executable path. |
| `reproducibility/environment.json` | Python/OS, NumPy/PyTorch/PyArrow versions, Git commit/status if available, and resolved device. |

The six raw tables use PyArrow Parquet with Zstandard compression. All six writers are opened even if a category would remain empty. Source rows flush after 64 pending tensors or 16 MiB of payload. Block and codec rows flush during characterization when 2,048 block records have accumulated; exact-summary rows are buffered at 4,096. These batching numbers affect memory/I/O, not the intended results.

To reconstruct a block, join `source_blocks.source_id` to `tensor_sources.source_id` and take `source_bytes[source_byte_offset : source_byte_offset + actual_source_bytes]`. Join the block's `block_id` to the appropriate weight or activation codec table. Every block should have exactly one FPC and one BDI row. Before declaring completion, the runner checks that total codec rows equal `2 × logical_source_blocks`.

### Exact raw-table column inventory

The columns below are useful when querying the data directly. Parquet types are strings, signed 64-bit integers, signed 32-bit integers, 64-bit floating-point numbers, booleans, or large binary as defined in `phase1_io.py`; missing or inapplicable values are null.

* `tensor_sources`: identity columns `source_id`, `model`, `layer_index`, `layer_name`, `layer_type`, `tensor_name`, `tensor_shape`, `data_role`, `representation`, `sample_id`, `pytorch_batch_size`; payload `source_bytes` (`large_binary`); quantization columns `quantization_scale_factor`, `quantization_scale`, `quantization_zero_point`, `quantization_policy`, `quantization_rounding`, `quantization_clamp_min`, `quantization_clamp_max`. Shapes are JSON strings such as `[1, 64, 32, 32]`, not nested Parquet arrays.
* `source_blocks`: linkage/partition columns `block_id`, `source_id`, `logical_block_bytes`, `block_index`, `source_byte_offset`, `actual_source_bytes`, `is_tail`, `block_class`; count columns `total_values`, `exact_zero_count`, `nonzero_count`, `unique_value_count`, `unique_byte_count`, `longest_zero_byte_run`, `zero_byte_run_count`; floating metrics `exact_zero_percentage`, `nonzero_percentage`, `byte_entropy`, `bit_entropy`, `bit_one_fraction`, `repeated_byte_fraction`, `repeated_16bit_fraction`, `repeated_32bit_fraction`, `fraction_signed_4bit`, `fraction_signed_8bit`, `fraction_signed_16bit`, `minimum_value`, `maximum_value`, `dynamic_range`, `delta_min`, `delta_max`, `delta_mean_abs`, `fraction_delta_fits_int8`, `fraction_delta_fits_int16`, `fraction_delta_fits_int32`.
* Both codec-result files: text `codec`, `selected_mode`, `explicit_base`; linkage `block_id`; bit/byte accounting `payload_bits`, `metadata_bits`, `mode_or_prefix_bits`, `base_selector_bits`, `framing_bits`, `alignment_padding_bits`, `canonical_codec_bits`, `canonical_codec_bytes`, `serialization_wrapper_bits`, `serialized_stream_bits`, `serialized_stream_bytes`, `total_encoded_bits`, `total_encoded_bytes`; `bytes_saved`, `compression_ratio`, `percentage_saved`, `is_size_beneficial`, `round_trip_status`, `fpc_word_pattern_eligible`; BDI detail `delta_width`, `zero_base_selector_count`, `explicit_base_selector_count`; FPC details `pattern_000_count` through `pattern_111_count`. The codec row does **not** repeat model, representation, source bytes, or block width: join through `source_blocks` and `tensor_sources` to get those.
* `redundancy_results`: `model`, `data_role`, `representation`, `row_width_bytes`, `redundancy_scope`, `scope_name`, `total_rows`, `all_zero_rows`, `constant_rows`, `unique_rows`, `duplicate_rows`, `duplicate_row_percentage`, `maximum_duplicate_count`, `unique_bytes_after_exact_dedup`, `potential_bytes_saved_by_exact_dedup`, `hash_algorithm`.
* `near_redundancy_results`: `model`, `layer_index`, `layer_name`, `tensor_name`, `data_role`, `representation`, `sample_id`, `row_width_bytes`, `comparison_method`, `candidate_rule`, `left_row_index`, `right_row_index`, `left_source_byte_offset`, `right_source_byte_offset`, `differing_byte_count`, `bit_hamming_distance`, `normalized_bit_hamming_distance`.

For a concrete partition example, a five-byte INT8 source at `B=2` makes `[bytes 0–1]`, `[bytes 2–3]`, and `[byte 4]`; the last is a one-byte tail. At `B=4` it makes a four-byte full block and a one-byte tail. Those are **five distinct block records across the two widths** and ten codec rows. The one-byte tails have valid byte statistics and codec results, but they have no 16/32-bit unit fractions. FPC selects RAW for the four one- or two-byte blocks; the four-byte block is eligible for word patterns but may still choose RAW if its pattern body does not shrink it.

## Completion, errors, and reruns

On success, the runner closes Parquet writers; writes dataset, model-hash, calibration, config, command, and environment records; hashes output files; sets the manifest to `complete`; prints JSON row counts and `Phase 1 complete: <absolute output path>`; and returns exit code 0. There are per-model headings, per-image calibration/characterization progress lines, and per-model workload estimates along the way.

On an exception **inside** the runner's guarded section, it attempts to close writers, replaces the manifest with `status: failed`, UTC failure time, exception text, and traceback, then re-raises for a nonzero process exit. Partial Parquet and previously written reproducibility files may remain. An initial import failure, or invalid model/representation names resolved before the guarded section, can fail before any manifest is written. There is no resume operation or output-directory cleanup. Reusing the same output path opens the same Parquet names again and can overwrite old tables, while unrelated/stale files can remain. A fresh output path is appropriate when preserving an earlier run.

## Code locations used for this walkthrough

`compression_analysis/phase1.py` parses the CLI; `phase1_runner.py` controls stage order, calibration, and manifests; `models.py` defines the model registry, checkpoint loading, and weight filter; `activations.py` loads/selects test images; `hooks.py` and `layer_metadata.py` define capture scope; `quantization.py` defines representations; `phase1_blocks.py` writes source/block/codec rows; `codecs.py` implements actual FPC/BDI streams; `phase1_metrics.py` computes structural and redundancy measures; `phase1_io.py` defines schemas/writers; and `phase1_validation.py` performs preflight checks.
