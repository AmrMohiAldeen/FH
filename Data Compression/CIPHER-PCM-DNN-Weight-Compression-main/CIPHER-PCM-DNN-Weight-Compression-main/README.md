# PCM-Oriented Compression & Fault Injection for Quantized DNN Weights

**Status:** Unpublished, in-progress research code. Shared privately for review —
not for redistribution or reuse without permission.

## Overview

This repo implements and benchmarks several lossless compression schemes for
8-bit quantized neural network weights, alongside a bit-level error injection
model that mimics multi-level-cell (MLC) non-volatile memory behavior
(originally targeting Phase-Change Memory). The goal is to measure the
compression/reliability trade-off when quantized weights are stored on
error-prone NVM cells, and to see whether the same approach generalizes to
other memory substrates (e.g. racetrack memory).

## What's in this repo

| File | Role |
|---|---|
| `main_2026_08_15.py` | Complete experiment: quantization, FPC fault simulation, and CIFAR-10.  |
| `compression_methods.py` | Top-level orchestration layer. Wraps FPC (3-bit tag), RFPC (2-bit tag), Huffman, and arithmetic coding into a common interface; computes exact hardware bit footprints for each; runs the two-phase (compress → inject error → reconstruct) protocol. |
| `fpc.py` | Vectorized Frequent Pattern Compression (FPC) and Reduced FPC (RFPC): pattern-matches 32-bit words against 8 (or 4) common bit patterns, encodes a short key + payload, and reconstructs from that key/payload pair. |
| `huffman.py` | Standard Huffman tree construction, codebook generation, encode/decode, and tree-size accounting for the metadata-overhead calculation. |
| `arithmetic_coding.py` | Arithmetic-coding bit accounting and coding utilities. |
| `error_injection.py` | Stochastic bit-error injection over compressed/uncompressed payloads, modeling MLC error probabilities by cell-value frequency tier. Includes a baseline version, an SLC-protected variant, and a "SMART-SLC" variant with data-dependent protection masking. |
| `compression_check_v4.py` | Standalone compression-footprint analysis. |
| `utils.py` | Shared helpers (mean/std computation, parameter init, training progress bar, frequency-distribution plotting). |

## Requirements

- Python 3.x
  - `torch`

## Quick start

### Compression analysis only

This is the fastest way to inspect compression results without downloading CIFAR-10 or running fault-injection inference.

```bash
python compression_check_v4.py --model resnet18 --compression all --num_bits 8 --per_layer
```

Supported values for `--compression` are `fpc`, `rfpc`, `huffman`, `arithmetic`, and `all`. Run `python compression_check_v4.py --help` for all options.

### Clean quantized baseline

```bash
python main.py --model resnet18 --num_bits 8 --no_fault_injection
```

### Full reliability experiment

```bash
python main.py --model resnet18 --num_bits 8 --save_states 0,1,2
```

By default, the complete run evaluates 25 error levels for every requested storage policy. It writes per-policy accuracy CSV files and, when more than one policy is selected, a comparison CSV and plot under `Results/`.

Useful variations:

```bash
# Evaluate only MLC-only storage
python main.py --model resnet18 --save_states 0

# Simulate errors on uncompressed quantized weights instead of FPC payloads
python main.py --model resnet18 --no_compression

# Use a selected GPU; CPU is used automatically when CUDA is unavailable
python main.py --model resnet18 --gpu 0
```

Run `python main.py --help` for the complete argument list.

## Experiment flow

1. Load a CIFAR-10 model and checkpoint.
2. Quantize each non-batch-normalization weight tensor with dynamic fixed-point quantization.
3. Pack INT8 values into 32-bit words for FPC/RFPC, then calculate compressed payload and metadata sizes.
4. For reliability experiments, inject stochastic errors into either the FPC payload or uncompressed packed weights.
5. Reconstruct and dequantize the weights, run CIFAR-10 inference, and save accuracy by error level.

The size reports include codec metadata. FPC/RFPC include tags, packing padding, and a 32-bit scale-factor allowance per layer; Huffman and arithmetic reports include their respective coding metadata.

## License

Copyright © 2026. All rights reserved.

This repository and all its contents (including code, documentation, and media) are the exclusive intellectual property of the authors. No part of this project may be copied, reproduced, distributed, modified, or reused in any form or by any means without the prior written, explicit permission of the repository owner.
