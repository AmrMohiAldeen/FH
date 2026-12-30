# BDI vs FPC

BDI is best suited to blocks with a shared base and small deltas, all zeros, or repeated 8-byte values. FPC is best suited to a mixture of compressible 32-bit word patterns and zero runs. The measured winner depends on the represented bytes, model and block width.

## When BDI is better

Base-Delta-Immediate (BDI) benefits when values fit small signed immediates or small differences from one explicit base. Its all-zero and repeated-value modes are compact. In this implementation, a complete all-zero 64-byte block uses 1 packed byte with BDI versus 2 with FPC. A single incompatible value can invalidate a BDI base/delta mode.

## When FPC is better

Frequent Pattern Compression (FPC) handles each 32-bit word with its own pattern, including small signed values, repeated bytes and zero runs. It can therefore compress mixed patterns even when no BDI base/delta mode fits the whole block. Pattern prefixes cost space, so this advantage depends on enough words matching useful patterns.

## What the measurements show

Same-width comparison: INT8 per-tensor dynamic weights, complete 64-byte blocks, packed physical streams. Savings = 100 x (1 - encoded/source bytes). Higher is better; negative values mean expansion. Mode, prefix/selector and byte-padding costs are included; tails, scale directories and external metadata are excluded.

| Model | BDI saving | FPC saving | Smaller output |
|---|---:|---:|---|
| CCT | -1.23% | -1.31% | BDI |
| ConvNeXtV2 Nano | -1.51% | -1.52% | BDI |
| DenseNet121 | -1.04% | -1.17% | BDI |
| GoogLeNet | 45.26% | 58.96% | FPC |
| Inception v3 | 60.55% | 70.60% | FPC |
| MobileNetV2 | -0.91% | -1.07% | BDI |
| MobileNetV4 | -0.80% | -0.99% | BDI |
| ResNet18 | -1.55% | 6.65% | FPC |
| VGG16 BN | 0.07% | 1.02% | FPC |

## How to choose

Use FPC first for the measured GoogLeNet, Inception and ResNet18 INT8 weights; VGG16 BN also favors FPC, but its gain is small. BDI wins narrowly on the other five models at 64 B, yet both expand them. At each codec's best measured width (16-512 B), BDI saves only 0.10-0.67% including scales on CCT, DenseNet121 and the two MobileNets; both still expand ConvNeXtV2 Nano.

Choose by total physical bytes at the intended representation and width. Both codecs are lossless on the same input bytes; quantization is a separate step. These results compare storage, not measured hardware speed, energy or area. Reported checkpoint-quality limitations also prevent treating these as accuracy-matched model recommendations.

Sources: `experiments_report_v2/tables/weight_widths_all_models_20261019/physical_sizes.csv`, `best_measured_widths.csv`; `compression_analysis/validated_codecs.py`, `codecs.py`. Existing measurements reused; no new experiment run.
