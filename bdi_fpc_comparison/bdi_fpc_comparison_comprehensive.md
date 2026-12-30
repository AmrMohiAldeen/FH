BDI vs FPC

Comprehensive comparison | 21 October 2026

Main findings

**FPC gives the larger storage reduction for the measured GoogLeNet, Inception v3, ResNet18 and VGG16 BN INT8 weights at 64, 128, 256 and 512 bytes.** BDI is competitive on blocks dominated by a common base, repeated values or zeros. Its model-level gains on the remaining checkpoints are small, and a relative win can still mean expansion.

| Situation | Preferred starting point | Reason |
|---|---|---|
| Low range around one base; small immediates | BDI | Compact base/delta representation with predictable field widths. |
| All-zero or repeated 8-byte block | BDI | Dedicated zero and repeated-value modes avoid per-word patterns. |
| Mixed compressible 32-bit patterns | FPC | Each word can use a different pattern; no shared-base requirement. |
| Mostly incompressible bytes | Raw storage may be smaller | Both packed codecs carry metadata and can expand data. |

Scope and definitions

The four width matrices compare **INT8 per-tensor dynamic weights** on complete source blocks. Both codecs see identical represented bytes at each width. Saving is 100 x (1 - total encoded bytes / total source bytes), so higher is better. Negative savings mean expansion. Darker cells indicate larger savings; printed values show small differences. Winners use exact byte totals, including differences hidden by rounding.

Packed streams include codec modes, prefixes or selectors, payload and final byte alignment. Complete-block tables exclude unpadded tails, saved quantization scales and external tensor/allocator metadata. They cover parameters whose final name is weight, rather than every checkpoint byte. Different block widths may include different complete-block populations; the whole-tensor comparison on page 4 retains tails and scales.

These are storage results for the recorded checkpoints and quantization method. Both codecs are lossless on their represented input; quantization can affect model accuracy. Existing checkpoint-quality limitations remain relevant. No new model inference or compression experiment is run for this report. [1-3]

64- and 128-byte blocks

INT8 per-tensor dynamic weights | Packed complete blocks | Saving relative to the same uncompressed INT8 bytes

64-byte source blocks

![blocks_64](readability_figures/blocks_64.png)

| Model | BDI saving | FPC saving | Smaller output |
|---|---|---|---|
| CCT | -1.23% | -1.31% | BDI |
| ConvNeXtV2 Nano | -1.51% | -1.52% | BDI |
| DenseNet121 | -1.04% | -1.17% | BDI |
| GoogLeNet | 45.26% | 58.96% | FPC |
| Inception v3 | 60.55% | 70.60% | FPC |
| MobileNetV2 | -0.91% | -1.07% | BDI |
| MobileNetV4 | -0.80% | -0.99% | BDI |
| ResNet18 | -1.55% | 6.65% | FPC |
| VGG16 BN | 0.07% | 1.02% | FPC |

FPC saves 58.96% for GoogLeNet and 70.60% for Inception v3, versus 45.26% and 60.55% with BDI. ResNet18 benefits from FPC while BDI expands its data. The five BDI-winning models still expand under both codecs at this width.

128-byte source blocks

![blocks_128](readability_figures/blocks_128.png)

| Model | BDI saving | FPC saving | Smaller output |
|---|---|---|---|
| CCT | -0.42% | -0.53% | BDI |
| ConvNeXtV2 Nano | -0.73% | -0.75% | BDI |
| DenseNet121 | -0.25% | -0.41% | BDI |
| GoogLeNet | 39.94% | 59.12% | FPC |
| Inception v3 | 57.28% | 70.86% | FPC |
| MobileNetV2 | -0.16% | -0.35% | BDI |
| MobileNetV4 | -0.19% | -0.37% | BDI |
| ResNet18 | -0.78% | 7.05% | FPC |
| VGG16 BN | 0.79% | 1.65% | FPC |

FPC remains ahead on the same four models. BDI loses compression on GoogLeNet and Inception as the block grows, while its overhead is amortized on several less compressible models. A larger block is therefore not automatically better for BDI. [1]

256- and 512-byte blocks

INT8 per-tensor dynamic weights | Packed complete blocks | Same definitions as page 2

256-byte source blocks

![blocks_256](readability_figures/blocks_256.png)

| Model | BDI saving | FPC saving | Smaller output |
|---|---|---|---|
| CCT | -0.39% | -0.39% | Tie |
| ConvNeXtV2 Nano | -0.37% | -0.38% | BDI |
| DenseNet121 | -0.01% | -0.13% | BDI |
| GoogLeNet | 33.77% | 59.32% | FPC |
| Inception v3 | 53.38% | 71.21% | FPC |
| MobileNetV2 | 0.10% | -0.06% | BDI |
| MobileNetV4 | -0.13% | -0.21% | BDI |
| ResNet18 | -0.39% | 7.23% | FPC |
| VGG16 BN | 1.14% | 1.96% | FPC |

FPC reaches 59.32% saving for GoogLeNet and 71.21% for Inception v3. MobileNetV2 has a small positive BDI saving. CCT ties exactly; an exact tie is distinct from two percentages rounding to the same value.

512-byte source blocks

![blocks_512](readability_figures/blocks_512.png)

| Model | BDI saving | FPC saving | Smaller output |
|---|---|---|---|
| CCT | -0.20% | -0.20% | Tie |
| ConvNeXtV2 Nano | -0.20% | -0.20% | Tie |
| DenseNet121 | 0.08% | -0.01% | BDI |
| GoogLeNet | 29.23% | 59.44% | FPC |
| Inception v3 | 49.20% | 71.39% | FPC |
| MobileNetV2 | 0.12% | 0.02% | BDI |
| MobileNetV4 | -0.20% | -0.20% | Tie |
| ResNet18 | -0.20% | 7.32% | FPC |
| VGG16 BN | 1.31% | 2.12% | FPC |

FPC reaches 59.44% and 71.39% saving for GoogLeNet and Inception v3, while BDI falls to 29.23% and 49.20%. CCT, ConvNeXtV2 Nano and MobileNetV4 tie exactly in this complete-block population. Their whole-tensor outcomes can differ once short tensors and tails are retained. [1]

Choosing a block width

Whole selected weight-tensor footprints | Packed streams, unpadded tails and saved scale directories included

For a deployment choice, total stored bytes are more useful than complete-block percentages alone. The table selects each codec's best measured width from 16, 32, 64, 128, 256 and 512 bytes. BDI and FPC may choose different widths; this is a codec-level choice, not a per-block hybrid. [1,2]

![best_width](readability_figures/best_width.png)

| Model | BDI width (B) | BDI saving | FPC width (B) | FPC saving |
|---|---|---|---|---|
| CCT | 512 | 0.10% | 512 | -0.01% |
| ConvNeXtV2 Nano | 512 | -0.14% | 512 | -0.16% |
| DenseNet121 | 512 | 0.36% | 512 | 0.17% |
| GoogLeNet | 16 | 50.28% | 512 | 59.36% |
| Inception v3 | 16 | 62.73% | 512 | 71.34% |
| MobileNetV2 | 512 | 0.51% | 512 | 0.27% |
| MobileNetV4 | 512 | 0.67% | 512 | 0.37% |
| ResNet18 | 512 | -0.20% | 512 | 7.32% |
| VGG16 BN | 512 | 1.31% | 512 | 2.12% |

What changes with width

**BDI:** larger blocks spread fixed mode/base costs across more bytes, but every value must fit an available base/delta organization. One incompatible region can force a worse mode or RAW. For GoogLeNet and Inception v3, the best measured BDI width is 16 bytes, despite its higher overhead per source byte.

**FPC:** per-word patterns accommodate variation inside a block. In these INT8 model footprints, its best measured width is 512 bytes for all nine models. The result is specific to the tested widths and data, rather than a claim that still larger blocks always help.

**Tails explain apparent reversals:** a tensor shorter than 512 bytes has no complete 512-byte block but still contributes an unpadded tail to the total footprint. Thus CCT can tie at -0.20% on complete blocks while BDI saves 0.10% over all selected tensor bytes including scales.

Practical storage decision

FPC is the strongest storage candidate for the highly compressible GoogLeNet and Inception checkpoints. BDI's best savings on CCT, DenseNet121 and MobileNetV2/V4 are only 0.10-0.67%; external directories or allocator costs could outweigh these small gains. Both codecs expand ConvNeXtV2 Nano even at their best measured widths. These totals still exclude biases, buffers, tensor shape/offset directories, allocator alignment and runtime state.

Understanding the layers

Layer analysis | INT8 per-tensor dynamic weights | Packed complete blocks | 64-byte blocks unless specified

Read a layer result in three steps

**1. Does either codec save space?** A layer saving of 80% means 100 source bytes become 20 stored bytes on average. A negative saving means the layer becomes larger. A tie can mean both codecs compress well, or both expand.

**2. Which codec is smaller?** Compare BDI and FPC within the same layer. The following pages plot every available layer so that local wins and exceptions are visible.

**3. Is that layer large enough to matter?** Saving 20 extra percentage points on a tiny normalization tensor can matter less than saving 1 point on a large convolution tensor. Whole-model saving must weight each layer by its source bytes.

![overview](layer_figures/overview.png)

**How to read the graphs:** blue means the layer is smaller with BDI, gold means it is smaller with FPC, and gray means an exact byte tie. The left graph counts layers equally; the right graph weights the same layers by their uncompressed bytes. These are source-data shares, not the amount of saving.

**Main lesson:** BDI wins some layers in CCT, ConvNeXt and MobileNetV4, but those layers hold less than 1% of each model's complete-block weight bytes. Most bytes tie and expand slightly. In GoogLeNet and Inception, FPC-favoring layers hold 93.43% and 81.85% of the bytes, respectively, so their advantages affect much more of the model.

Available coverage

The next five pages cover all 25 CCT, 54 ConvNeXtV2 Nano, 38 MobileNetV4, 99 GoogLeNet and 177 Inception v3 layers with at least one complete 64-byte block. These are module-associated weight tensors, not all activations or every parameter in a module. The existing validated layer table has no equivalent summaries for DenseNet121, MobileNetV2, ResNet18 or VGG16 BN. Larger-width summaries are available for CCT and MobileNetV4 only. [1,3]

CCT: layer results

Normalization layers favor BDI; large layers tie

25 layers | 326.0 KiB source bytes | BDI saving -1.23% | FPC saving -1.31% | Wins: 10 BDI, 0 FPC, 15 ties

![cct_all_layers](layer_figures/cct_all_layers.png)

**Upper graph:** higher means more compression. Each point is one complete-block layer result; blue circles are BDI and gold crosses are FPC. Coincident markers mean a tie. The dashed zero line separates compression from expansion. Lines guide the eye through registration order; they are not an execution trace.

All ten BDI-favoring layers are normalization weights. Together they contain only 0.383% of the source bytes. The linear/attention and convolution weights dominate storage and tie at -1.56% saving: 64-byte source blocks become 65 packed bytes. Thus 85.94% saving on individual normalization layers does not translate into meaningful model compression.

![cct_difference](layer_figures/cct_difference.png)

The top-six difference bars are each only 28 bytes (0.027 KiB) in BDI's favor. They show how a visually strong percentage advantage can correspond to very few bytes.

| Layer type | Layers | Source-byte share | BDI saving | FPC saving |
|---|---|---|---|---|
| BatchNorm2d | 1 | 0.038% | 85.94% | 64.06% |
| Conv2d | 1 | 1.035% | -1.56% | -1.56% |
| LayerNorm | 9 | 0.345% | 85.94% | 64.06% |
| Linear | 10 | 78.949% | -1.56% | -1.56% |
| Attention output linear | 4 | 19.632% | -1.56% | -1.56% |

Type-level savings use summed bytes, not an average of layer percentages. Only complete blocks are included. The six ranked layers are selected for the largest absolute codec byte differences, not as a representative sample. [3]

ConvNeXtV2 Nano: layer results

Almost all weight bytes tie

54 layers | 3,281.4 KiB source bytes | BDI saving -1.51% | FPC saving -1.52% | Wins: 13 BDI, 0 FPC, 41 ties

![convnextv2_nano_all_layers](layer_figures/convnextv2_nano_all_layers.png)

**Upper graph:** higher means more compression. Each point is one complete-block layer result; blue circles are BDI and gold crosses are FPC. Coincident markers mean a tie. The dashed zero line separates compression from expansion. Lines guide the eye through registration order; they are not an execution trace.

All 13 BDI-favoring layers are LayerNorm weights. They contain only 0.061% of the complete-block source bytes. The 41 tied convolution and linear layers hold 99.939% of the bytes and expand by 1.56%. The normalization gains are therefore too small to offset the dominant expansion.

![convnextv2_nano_difference](layer_figures/convnextv2_nano_difference.png)

Even the largest layer-level codec differences are only 70 bytes (0.068 KiB). The useful conclusion is that neither codec compresses the dominant weights in this checkpoint.

| Layer type | Layers | Source-byte share | BDI saving | FPC saving |
|---|---|---|---|---|
| Conv2d | 16 | 10.704% | -1.56% | -1.56% |
| LayerNorm | 13 | 0.061% | 85.94% | 64.06% |
| Linear | 25 | 89.235% | -1.56% | -1.56% |

Type-level savings use summed bytes, not an average of layer percentages. Only complete blocks are included. The six ranked layers are selected for the largest absolute codec byte differences, not as a representative sample. [3]

MobileNetV4: layer results

BDI helps BatchNorm, but convolution dominates

38 layers | 278.5 KiB source bytes | BDI saving -0.80% | FPC saving -0.99% | Wins: 17 BDI, 0 FPC, 21 ties

![mobilenet_v4_all_layers](layer_figures/mobilenet_v4_all_layers.png)

**Upper graph:** higher means more compression. Each point is one complete-block layer result; blue circles are BDI and gold crosses are FPC. Coincident markers mean a tie. The dashed zero line separates compression from expansion. Lines guide the eye through registration order; they are not an execution trace.

The 17 BatchNorm layers favor BDI, with 85.94% saving versus 64.06% for FPC. However, they contain only 0.875% of source bytes. The 20 convolution layers and classifier tie at -1.56% and hold the other 99.125%. Both codecs therefore expand the complete 64-byte population overall.

![mobilenet_v4_difference](layer_figures/mobilenet_v4_difference.png)

The largest BDI advantages are 70 bytes per layer. The lower graph ranks byte differences, so the many small normalization wins are kept in proportion to their storage impact.

| Layer type | Layers | Source-byte share | BDI saving | FPC saving |
|---|---|---|---|---|
| BatchNorm2d | 17 | 0.875% | 85.94% | 64.06% |
| Conv2d | 20 | 98.003% | -1.56% | -1.56% |
| Linear | 1 | 1.122% | -1.56% | -1.56% |

Type-level savings use summed bytes, not an average of layer percentages. Only complete blocks are included. The six ranked layers are selected for the largest absolute codec byte differences, not as a representative sample. [3]

GoogLeNet: layer results

FPC wins across the large convolution weights

99 layers | 5,354.6 KiB source bytes | BDI saving 45.26% | FPC saving 58.96% | Wins: 1 BDI, 64 FPC, 34 ties

![googlenet_all_layers](layer_figures/googlenet_all_layers.png)

**Upper graph:** higher means more compression. Each point is one complete-block layer result; blue circles are BDI and gold crosses are FPC. Coincident markers mean a tie. The dashed zero line separates compression from expansion. Lines guide the eye through registration order; they are not an execution trace.

FPC is smaller in 64 of 99 layers, which together hold 93.43% of the source bytes. Convolution weights account for 99.70% of bytes, so their codec differences dominate. One convolution layer favors BDI, and 34 layers tie; neither exception overturns FPC's total saving of 58.96% versus 45.26% for BDI.

![googlenet_difference](layer_figures/googlenet_difference.png)

The largest FPC advantage is inception5b.branch2.1.conv: 279,973 fewer stored bytes (273.4 KiB) than BDI. This one layer supplies a substantial part of the model-level codec gap. The bar chart ranks absolute byte differences, not percentage differences.

| Layer type | Layers | Source-byte share | BDI saving | FPC saving |
|---|---|---|---|---|
| BatchNorm2d | 43 | 0.117% | -0.16% | 7.67% |
| Conv2d | 55 | 99.697% | 45.33% | 59.05% |
| Linear | 1 | 0.187% | 38.08% | 43.97% |

Type-level savings use summed bytes, not an average of layer percentages. Only complete blocks are included. The six ranked layers are selected for the largest absolute codec byte differences, not as a representative sample. [3]

Inception v3: layer results

Some BDI wins coexist with a broad FPC advantage

177 layers | 21,114.4 KiB source bytes | BDI saving 60.55% | FPC saving 70.60% | Wins: 9 BDI, 117 FPC, 51 ties

![inception_v3_all_layers](layer_figures/inception_v3_all_layers.png)

**Upper graph:** higher means more compression. Each point is one complete-block layer result; blue circles are BDI and gold crosses are FPC. Coincident markers mean a tie. The dashed zero line separates compression from expansion. Lines guide the eye through registration order; they are not an execution trace.

FPC is smaller in 117 of 177 layers, covering 81.85% of source bytes. Nine BDI-favoring layers still hold 10.06% of bytes; they are real exceptions worth inspecting. Convolution weights account for 99.83% of bytes overall. FPC's broad advantage there produces 70.60% model saving versus 60.55% with BDI.

![inception_v3_difference](layer_figures/inception_v3_difference.png)

The largest FPC advantages come from Mixed_7c convolution branches. Mixed_7c.branch3x3_2b.conv alone stores 252,376 fewer bytes (246.5 KiB) with FPC. A few BDI-favoring layers do not negate these larger cumulative FPC savings.

| Layer type | Layers | Source-byte share | BDI saving | FPC saving |
|---|---|---|---|---|
| BatchNorm2d | 86 | 0.075% | 3.16% | 22.65% |
| Conv2d | 90 | 99.830% | 60.64% | 70.69% |
| Linear | 1 | 0.095% | 17.56% | 21.65% |

Type-level savings use summed bytes, not an average of layer percentages. Only complete blocks are included. The six ranked layers are selected for the largest absolute codec byte differences, not as a representative sample. [3]

Layers at larger block widths

Only CCT and MobileNetV4 have existing validated layer summaries at 128, 256 and 512 bytes.

![width_effect](layer_figures/width_effect.png)

**How to read:** each point combines all available layers at that width using their source-byte weights. Values below zero mean expansion. These plots reconcile to the complete-block tables on pages 2-3, rather than the whole-tensor totals on page 4. [1,3]

| Model | Width (B) | Layers | Normalization byte share | BDI / FPC / ties |
|---|---|---|---|---|
| CCT | 64 | 25 | 0.383% | 10 / 0 / 15 |
| CCT | 128 | 25 | 0.383% | 10 / 0 / 15 |
| CCT | 256 | 14 | 0.000% | 0 / 0 / 14 |
| CCT | 512 | 14 | 0.000% | 0 / 0 / 14 |
| MobileNetV4 | 64 | 38 | 0.875% | 17 / 0 / 21 |
| MobileNetV4 | 128 | 32 | 0.631% | 11 / 0 / 21 |
| MobileNetV4 | 256 | 24 | 0.271% | 3 / 0 / 21 |
| MobileNetV4 | 512 | 21 | 0.000% | 0 / 0 / 21 |

**Why do the layer counts fall?** A layer shorter than the block width has no complete block, so it drops out of these summaries. At 256 and 512 bytes for CCT, and at 512 bytes for MobileNetV4, normalization tensors contribute no complete blocks. The remaining large-layer data tie and expand. This is a change in the included population, not evidence that the omitted normalization weights became incompressible.

**What to choose:** for these two models, the broad lesson is to inspect the large convolution/linear weights first. Their behavior controls the footprint. Whole-tensor decisions must also retain small tensors, unpadded tails and scales; page 4 includes those costs. Layer-dependent codec selection could exploit local wins, but its selector and directory costs are not measured here.

Sources and complete layer data

[1] experiments_report_v2/tables/weight_widths_all_models_20261019/physical_sizes.csv. [2] best_measured_widths.csv in the same folder. [3] professor_report/tables/validated_layers.csv; methodology.md. Codec definitions: compression_analysis/validated_codecs.py and codecs.py. The 523 available layer/width pairs and exact totals are in bdi_fpc_comparison_layers.csv. Source hashes and reconciliation checks are in comprehensive_validation.json. Figures are exported as PNG and PDF in layer_figures/. No new model or codec experiments were run.

How to read capacity CDFs

GoogLeNet and Inception v3 only | INT8 per-tensor dynamic weights | Exact physical emitted bytes

What a physical capacity CDF measures

A physical capacity CDF answers: **if each encoded block gets a slot of C bytes, what percentage of blocks fit?** CDF means cumulative distribution function. Here it is the cumulative fraction of measured block sizes at or below C. It uses actual emitted bytes, including codec metadata and byte alignment, rather than just compressed payload bits.

**Horizontal axis:** C, the stored-byte capacity you allow for one block. **Vertical axis:** the percentage of complete blocks whose encoded size is no greater than C. The source block width B is fixed within each panel; C is allowed to vary. For example, B = 256 means 256 original bytes per block, even when the stored slot is only C = 128 bytes.

Which curve is better?

**At the same C, higher is better:** more blocks fit in that slot. **At the same target coverage, further left is better:** less capacity is required. A curve starting at a smaller byte size does not automatically win at other capacities. If curves cross, neither codec is better for every capacity.

**Your 256-byte example does show a BDI advantage at very small capacities.** For packed streams, BDI is higher at integer capacities of 1-6 bytes for both models. Its all-zero mode needs only 1 byte; FPC uses word-pattern/zero-run metadata and needs more bytes for the same zero blocks. But FPC covers more blocks at useful larger capacities, including C = 128. The low blue plateau means many BDI blocks still do not fit, not that they occupy less space.

| C for B = 256 | GoogLeNet BDI | GoogLeNet FPC | Inception BDI | Inception FPC |
|---|---|---|---|---|
| 1 bytes | 30.77% | 0.00% | 49.33% | 0.00% |
| 8 bytes | 30.77% | 30.99% | 49.33% | 49.59% |
| 64 bytes | 33.05% | 52.36% | 51.87% | 67.54% |
| 128 bytes | 33.71% | 62.00% | 52.97% | 73.94% |
| 256 bytes | 36.07% | 83.56% | 56.50% | 85.68% |
| 257 bytes | 100.00% | 100.00% | 100.00% | 100.00% |

**Concrete reading:** at C = 128 bytes, 66.29% of GoogLeNet blocks overflow with BDI, compared with 38.00% with FPC. BDI packs some blocks extremely tightly, but many others remain near RAW size. Both packed curves reach 100% at C = 257 because a RAW 256-byte block includes mode/alignment overhead.

Capacity coverage versus total saving

The CDF counts blocks that fit a chosen threshold. The saving tables sum all stored bytes. These are different questions. A codec can win at a tiny capacity but lose the mean size because its remaining blocks are much larger. At B = 256, FPC still saves 59.32% versus BDI's 33.77% for GoogLeNet, and 71.21% versus 53.38% for Inception. A fixed-slot design also needs an overflow policy and directory; this CDF alone does not measure their storage cost. [1,4]

Capacity CDFs: 64 and 128 B

Two models only | Complete blocks | Higher coverage at the same capacity is better

![cdf_64_128](capacity_figures/cdf_64_128.png)

**Legend:** blue = BDI; gold = FPC. Solid = packed; dashed = framed; dotted = fallback. Compare matching line styles to compare codecs. The vertical guides mark half the original block width (B/2) and the original width (B). Each panel has its own byte scale and block count.

| Model | B: source bytes | C: slot bytes | BDI packed fits | FPC packed fits |
|---|---|---|---|---|
| GoogLeNet | 64 | 32 | 46.70% | 62.16% |
| Inception v3 | 64 | 32 | 62.22% | 73.69% |
| GoogLeNet | 128 | 64 | 40.23% | 61.93% |
| Inception v3 | 128 | 64 | 57.60% | 73.82% |

**Interpretation:** FPC fits more blocks into half-size slots for both models at both widths. BDI's packed advantage is confined to C = 1 byte at B = 64, and C = 1-3 bytes at B = 128. These intervals are calculated from the exact histograms; they are difficult to see at the full horizontal scale. Both codecs eventually reach 100%, so the location of the curve before that point matters.

**Physical formats:** packed is the canonical bitstream; framed carries a 7-byte header with the canonical mode repacked; fallback stores a 1-byte flag plus the shorter of raw source or packed bytes. For a full RAW block the sizes are B+1 packed, B+7 framed and B+1 fallback. Extra format bytes shift capacity curves to the right. Tails, quantization scales, external directories, allocator alignment and overflow handling are excluded.

[4] Exact histograms: experiments_report_v2/tables/physical_capacity_histograms_64_128.csv and physical_capacity_histograms_256_512.csv. All 48 displayed curves were checked against the physical_sizes.csv block counts and encoded-byte totals. The two-model subset is saved as bdi_fpc_comparison_capacity_histograms.csv; standalone figures are in capacity_figures/.

Capacity CDFs: 256 and 512 B

Two models only | Complete blocks | Higher coverage at the same capacity is better

![cdf_256_512](capacity_figures/cdf_256_512.png)

**Legend:** blue = BDI; gold = FPC. Solid = packed; dashed = framed; dotted = fallback. Compare matching line styles to compare codecs. The vertical guides mark half the original block width (B/2) and the original width (B). Each panel has its own byte scale and block count.

| Model | B: source bytes | C: slot bytes | BDI packed fits | FPC packed fits |
|---|---|---|---|---|
| GoogLeNet | 256 | 128 | 33.71% | 62.00% |
| Inception v3 | 256 | 128 | 52.97% | 73.94% |
| GoogLeNet | 512 | 256 | 28.81% | 62.94% |
| Inception v3 | 512 | 256 | 48.48% | 74.04% |

**Interpretation:** BDI covers a visible group of very small blocks, then stays nearly flat until the large jump near RAW size. FPC's rising gold curves show many more intermediate-size blocks. At B = 512, the packed BDI advantage is confined to C = 1-12 bytes; at the half-size C = 256, FPC again fits substantially more blocks in both models.

**Physical formats:** packed is the canonical bitstream; framed carries a 7-byte header with the canonical mode repacked; fallback stores a 1-byte flag plus the shorter of raw source or packed bytes. For a full RAW block the sizes are B+1 packed, B+7 framed and B+1 fallback. Extra format bytes shift capacity curves to the right. Tails, quantization scales, external directories, allocator alignment and overflow handling are excluded.

[4] Exact histograms: experiments_report_v2/tables/physical_capacity_histograms_64_128.csv and physical_capacity_histograms_256_512.csv. All 48 displayed curves were checked against the physical_sizes.csv block counts and encoded-byte totals. The two-model subset is saved as bdi_fpc_comparison_capacity_histograms.csv; standalone figures are in capacity_figures/.

Same blocks: frequency and impact

Additional evidence and decisions | Builds on the layer results (pages 5-11) and capacity CDFs (pages 12-14)

The CDFs compare size distributions. We now compare the **same source blocks**, explain the selected codec modes, change the input representation, check accuracy, translate CDFs into slot requirements, and finish with recommendations. All earlier sections remain intact.

![matched](decision_figures/matched.png)

**How to read:** the left chart asks how often a codec is smaller on the identical block; the right asks how many bytes it saves over its rival on those winning blocks. A win count gives every block one vote; total storage also depends on the size of each advantage.

| 64 B model | Blocks | BDI wins | FPC wins | Ties | BDI gain / win | FPC gain / win |
|---|---|---|---|---|---|---|
| CCT | 5,216 | 0.38% | 0.00% | 99.62% | 14.00 B | No wins |
| ConvNeXtV2 Nano | 52,502 | 0.06% | 0.00% | 99.94% | 14.00 B | No wins |
| GoogLeNet | 85,673 | 41.45% | 38.49% | 20.06% | 1.00 B | 23.85 B |
| Inception v3 | 337,830 | 57.31% | 27.35% | 15.34% | 1.00 B | 25.62 B |
| MobileNetV4 | 4,456 | 0.88% | 0.00% | 99.12% | 14.00 B | No wins |

**Why BDI can win more blocks while FPC saves more space:** in GoogLeNet, BDI wins 41.45% of blocks by 1 byte on average, while FPC wins 38.49% by 23.85 bytes. In Inception, BDI wins 57.31% by about 1 byte, while FPC wins 27.35% by 25.62 bytes. FPC's larger advantages outweigh BDI's more frequent small wins. This resolves the apparent conflict between block win counts and the storage tables.

Packed complete 64-byte INT8 per-tensor blocks only. Existing matched physical results cover these five models; no paired results are invented for the other four. The signed byte advantages reconcile to model encoded-byte totals. These counts are different from the layer-win counts on page 5. [5]

Why the codecs win

Selected block modes explain the matched results | Same five models, representation and 64-byte population

![modes](decision_figures/modes.png)

**Interpretation:** BDI encodes all-zero blocks very compactly, giving frequent small wins. FPC pattern-compresses a larger fraction of GoogLeNet and Inception blocks, including many that BDI leaves RAW. CCT, ConvNeXt and MobileNetV4 instead select RAW for almost all blocks; their small repeated-value populations explain their limited BDI advantage.

Inside FPC compressed blocks

![fpc_patterns](readability_figures/fpc_patterns.png)

| Pattern / represented word kind | GoogLeNet | Inception v3 |
|---|---|---|
| 000: Zero words represented by runs | 74.52% | 84.22% |
| 001: Signed 4-bit values | 1.18% | 1.08% |
| 010: Signed 8-bit values | 0.11% | 0.12% |
| 011: Signed 16-bit values | 2.49% | 2.23% |
| 100: Zero low halfword | 4.49% | 3.41% |
| 101: Two signed-byte halfwords | 0.67% | 0.58% |
| 110: Repeated byte | 0.60% | 0.22% |
| 111: Literal 32-bit word | 15.95% | 8.15% |

**Keep the denominators separate:** both upper panels count blocks, so their RAW fractions are comparable. This lower table counts original 32-bit words **only inside selected FPC compressed blocks**. Zero-run counts represent the words covered, not the number of run tokens. Literal words can occur inside an otherwise compressed block. Do not compare a word-pattern percentage with a BDI block-mode percentage. [6]

Does representation change the winner?

All nine models | All selected weight bytes, unpadded tails and scales | Each codec optimized over measured widths 16-512 B

![representations](decision_figures/representations.png)

**Read each cell:** the percentage is byte saving relative to that cell's represented source weights; the width below it is the codec's best measured block width. Positive values mean compression; negative values mean expansion. Both panels share the same color scale. [1,2]

**Fair comparisons:** compare BDI and FPC for the same model and representation. FP32, INT16 and INT8 have different source sizes. The INT8 channel policy also preserves 1D weights in FP32, so it changes the represented byte population as well as the scales; it is not a pure scaling-only experiment.

**Separate quantization from compression:** changing FP32 weights to INT8 reduces represented bytes before either codec runs. The percentages here measure only the additional codec-plus-scale effect. A large overall reduction relative to FP32 must not be attributed entirely to BDI or FPC.

| FPC / tensor INT8 | FP32 source MiB | INT8 source MiB | Stored INT8 MiB | Reduction vs FP32 |
|---|---|---|---|---|
| GoogLeNet | 20.92 | 5.23 | 2.13 | 89.84% |
| Inception v3 | 82.48 | 20.62 | 5.91 | 92.84% |

The last column combines representation change and codec saving; it is not the codec-only percentage shown in the heatmap. All values remain scoped to selected weight tensors, not the complete executable model. Accuracy is checked next.

Accuracy and checkpoint context

Full CIFAR-10 test set | 10,000 images per cell | All 11 recorded policies, 99 evaluations

![accuracy_matrix](readability_figures/accuracy_matrix.png)

| Model | FP32 % | W16 tensor % | W8 tensor % | W8 drop pp | W8 channel % | Channel drop pp |
|---|---|---|---|---|---|---|
| CCT | 9.47 | 9.47 | 9.49 | -0.02 | 9.49 | -0.02 |
| ConvNeXtV2 Nano | 8.03 | 8.03 | 7.98 | +0.05 | 7.97 | +0.06 |
| DenseNet121 | 10.00 | 10.00 | 10.00 | +0.00 | 10.00 | +0.00 |
| GoogLeNet | 92.20 | 92.20 | 92.22 | -0.02 | 92.19 | +0.01 |
| Inception v3 | 93.35 | 93.35 | 93.27 | +0.08 | 93.37 | -0.02 |
| MobileNetV2 | 10.46 | 10.47 | 10.22 | +0.24 | 10.20 | +0.26 |
| MobileNetV4 | 10.00 | 10.00 | 10.00 | +0.00 | 10.00 | +0.00 |
| ResNet18 | 92.59 | 92.59 | 92.56 | +0.03 | 92.56 | +0.03 |
| VGG16 BN | 93.45 | 93.45 | 93.48 | -0.03 | 93.50 | -0.05 |

**Read the matrix:** rows are models; columns are forward policies. Every cell prints top-1 test accuracy (%). Darker blue means higher absolute accuracy, using the same 0-100% scale for every model. Small changes are easier to compare in the change matrix on the next page.

Policy key

**FP32** is the unquantized baseline. **W16 / W8** quantize selected weights per tensor to 16 / 8 bits. **WA16 / WA8** also quantize supported module-output activations. **C-W8 / C-WA8** use per-channel scaling for multidimensional weights and preserve all 1D weights in FP32.

**T-keep1D** uses per-tensor scaling while preserving all 1D weights. **C-all** uses per-channel scaling for multidimensional weights while also quantizing 1D weights. W and WA distinguish weight-only from weight-plus-activation forwards. These ablations separate the effect of scaling from the treatment of 1D weights; they are not normalization-only experiments.

The full matrix includes policies without corresponding physical compression populations. In particular, storage measurements are unavailable for the four keep1D / C-all ablations; no codec footprint is inferred for them. The accuracy/storage plot on the next page remains matched to the original tensor W8 policy. [7]

Accuracy changes and storage

Same measurements, a different scale | Changes relative to each model's own FP32 baseline

![accuracy_changes](readability_figures/accuracy_changes.png)

**Drop = FP32 accuracy minus policy accuracy**, in percentage points (pp). Red means a measured accuracy loss; blue means a measured gain; pale cells mean little change. The fixed scale is -0.50 to +0.50 pp, and exact values are printed. A negative drop is not proof of improved generalization. BDI and FPC reconstruct the same represented bytes and do not have separate accuracy values. [7]

![accuracy](decision_figures/accuracy.png)

**What is supported:** GoogLeNet, Inception, ResNet18 and VGG16 BN have FP32 baselines above 92% and small measured weight-only INT8 changes. CCT, ConvNeXt, DenseNet121 and both MobileNets have baseline accuracy near the 10-class chance level; their compression describes those saved checkpoints but does not establish a useful accuracy/storage tradeoff.

The plot uses each model's best packed INT8 tensor codec/width footprint including tails and scales, joined to the matching weight-only accuracy policy. Quantized forwards use floating-point operators after rounding, clamping and dequantization. Channel W8 preserves all 1D weights. The data also contain weight-and-activation policies, which are not substituted for this weight-only comparison. [7]

From CDFs to slot requirements

All nine models | INT8 per-tensor dynamic | Complete 64-byte blocks | Packed physical streams

Pages 12-14 show how coverage changes with capacity. Here each target is inverted: **what is the minimum integer slot capacity covering at least 90%, 95%, 99% or 100% of blocks?** Actual coverage can exceed the target because many blocks have the same size. [8]

All high-coverage targets require 65 bytes

**For every model and both codecs:** C90 = C95 = C99 = C100 = **65 bytes** for complete 64-byte packed blocks. One repeated result replaces 72 identical table cells. The more useful distinction is coverage in a smaller 32-byte slot, shown below.

![half_slot](readability_figures/half_slot.png)

**Read the bars:** longer is better; printed labels give exact coverage. Overflow is 100% minus the printed fit percentage. For example, GoogLeNet FPC fits 62.16%, so 37.84% overflows. [8]

| Model | Codec | C90 B | C95 B | C99 B | C100 B | Fits C=32 | Overflows C=32 |
|---|---|---|---|---|---|---|---|
| CCT | BDI | 65 | 65 | 65 | 65 | 0.38% | 99.62% |
| CCT | FPC | 65 | 65 | 65 | 65 | 0.38% | 99.62% |
| ConvNeXtV2 Nano | BDI | 65 | 65 | 65 | 65 | 0.06% | 99.94% |
| ConvNeXtV2 Nano | FPC | 65 | 65 | 65 | 65 | 0.06% | 99.94% |
| DenseNet121 | BDI | 65 | 65 | 65 | 65 | 0.59% | 99.41% |
| DenseNet121 | FPC | 65 | 65 | 65 | 65 | 0.59% | 99.41% |
| GoogLeNet | BDI | 65 | 65 | 65 | 65 | 46.70% | 53.30% |
| GoogLeNet | FPC | 65 | 65 | 65 | 65 | 62.16% | 37.84% |
| Inception v3 | BDI | 65 | 65 | 65 | 65 | 62.22% | 37.78% |
| Inception v3 | FPC | 65 | 65 | 65 | 65 | 73.69% | 26.31% |
| MobileNetV2 | BDI | 65 | 65 | 65 | 65 | 0.74% | 99.26% |
| MobileNetV2 | FPC | 65 | 65 | 65 | 65 | 0.74% | 99.26% |
| MobileNetV4 | BDI | 65 | 65 | 65 | 65 | 0.88% | 99.12% |
| MobileNetV4 | FPC | 65 | 65 | 65 | 65 | 0.88% | 99.12% |
| ResNet18 | BDI | 65 | 65 | 65 | 65 | 0.00% | 100.00% |
| ResNet18 | FPC | 65 | 65 | 65 | 65 | 0.60% | 99.40% |
| VGG16 BN | BDI | 65 | 65 | 65 | 65 | 1.53% | 98.47% |
| VGG16 BN | FPC | 65 | 65 | 65 | 65 | 2.04% | 97.96% |

**Key result:** every row needs a 65-byte slot for these high coverage targets. Even a model with strong average saving can have enough RAW-sized blocks to prevent a smaller 90%-coverage slot. Half-size slots therefore require explicit overflow handling, particularly for BDI.

**Worked example:** at B = 256 and C = 128, GoogLeNet overflows on 66.29% of BDI blocks versus 38.00% of FPC blocks (page 12). This is a block-frequency question. A design must also charge the bytes stored for overflow blocks, slots, indices and alignment. The existing capacity-target data offer hypothetical full-stream and excess-only overflow totals, excluding directory/allocator costs; they are storage models, not implemented hardware measurements.

Do not interpret 65-byte high-coverage slots as a recommendation to compress every model into fixed slots: 65 is larger than the original 64 bytes. The model-specific variable-stream storage decisions follow after accounting for tails and metadata. [8]

Physical bytes and the raw baseline

Supporting accounting comparison | INT8 per-tensor dynamic | Best packed codec/width by stored bytes

The accounting table decomposes the most compact measured codec option for each model. **Total stored = encoded complete blocks + encoded unpadded tails + scales.** Raw + scales stores the same represented source bytes and scale directory without per-block codec streams. External directories, allocator alignment, biases, buffers and runtime state are excluded from both. [1]

| Model | Codec/B | Full MiB | Tail KiB | Scale KiB | Total MiB | Raw + scales MiB | Smaller |
|---|---|---|---|---|---|---|---|
| CCT | BDI/512 | 0.317 | 0.84 | 0.20 | 0.318 | 0.319 | Codec |
| ConvNeXtV2 Nano | BDI/512 | 3.205 | 4.39 | 0.45 | 3.210 | 3.206 | Raw |
| DenseNet121 | BDI/512 | 6.567 | 1.21 | 1.89 | 6.570 | 6.596 | Codec |
| GoogLeNet | FPC/512 | 2.118 | 6.59 | 0.87 | 2.126 | 5.231 | Codec |
| Inception v3 | FPC/512 | 5.895 | 12.89 | 1.41 | 5.909 | 20.622 | Codec |
| MobileNetV2 | BDI/512 | 2.098 | 6.92 | 0.82 | 2.106 | 2.118 | Codec |
| MobileNetV4 | BDI/512 | 0.268 | 2.91 | 0.32 | 0.271 | 0.273 | Codec |
| ResNet18 | FPC/512 | 9.870 | 2.39 | 0.32 | 9.872 | 10.652 | Codec |
| VGG16 BN | FPC/512 | 31.392 | 1.31 | 0.23 | 31.394 | 32.072 | Codec |

MiB = 1,048,576 bytes; KiB = 1,024 bytes. Winners use exact totals, so a displayed tie after rounding can still have a smaller option. The earlier saving percentages use represented source bytes as denominator and include scales in the encoded total. This table additionally compares codec storage directly with raw + the same required scales.

Physical format can change a small gain

![format_costs](readability_figures/format_costs.png)

| 64 B whole tensor | Codec | Packed saving | Framed saving | Fallback saving |
|---|---|---|---|---|
| GoogLeNet | BDI | 45.24% | 35.86% | 44.44% |
| GoogLeNet | FPC | 58.94% | 48.42% | 57.69% |
| Inception v3 | BDI | 60.54% | 51.17% | 59.52% |
| Inception v3 | FPC | 70.60% | 59.96% | 69.27% |
| ResNet18 | BDI | -1.56% | -10.93% | -1.56% |
| ResNet18 | FPC | 6.65% | -3.27% | 5.89% |
| VGG16 BN | BDI | 0.07% | -9.31% | 0.04% |
| VGG16 BN | FPC | 1.02% | -8.46% | 0.87% |

Framing has a source-length/header cost; fallback has its own flag. Neither is free. A fallback flag does not guarantee total bytes at or below raw source size. The all-tensor totals include short tensors and unpadded tails; complete-block worst cases are B+1 packed/fallback and B+7 framed. [1,8]

Choose for the objective

Recommendations refer to the recorded INT8 per-tensor weight populations; changing representation requires revisiting page 17.

| Model | Smallest codec stream | Raw or codec? | Best half-slot fit | Accuracy context |
|---|---|---|---|---|
| CCT | BDI / 512 B
0.10% saving | Codec | BDI / 64 B
0.38% fit | Near chance |
| ConvNeXtV2 Nano | BDI / 512 B
-0.14% saving | Raw | BDI / 64 B
0.06% fit | Near chance |
| DenseNet121 | BDI / 512 B
0.36% saving | Codec | BDI / 64 B
0.59% fit | Near chance |
| GoogLeNet | FPC / 512 B
59.36% saving | Codec | FPC / 512 B
62.94% fit | Above 92% baseline |
| Inception v3 | FPC / 512 B
71.34% saving | Codec | FPC / 512 B
74.04% fit | Above 92% baseline |
| MobileNetV2 | BDI / 512 B
0.51% saving | Codec | BDI / 64 B
0.74% fit | Near chance |
| MobileNetV4 | BDI / 512 B
0.67% saving | Codec | BDI / 64 B
0.88% fit | Near chance |
| ResNet18 | FPC / 512 B
7.32% saving | Codec | FPC / 64 B
0.60% fit | Above 92% baseline |
| VGG16 BN | FPC / 512 B
2.12% saving | Codec | FPC / 128 B
2.05% fit | Above 92% baseline |

**Total storage column:** each codec is optimized over measured widths 16-512 B, including all selected tensor bytes, tails and scales. The raw decision compares exact bytes against raw + the same scales, rather than blindly selecting the better codec. Very small gains can be outweighed by excluded deployment costs.

**Half-slot column:** maximizes complete-block coverage at C = B/2 over the report's four widths 64/128/256/512 B. This is the best measured half-size-slot fraction, not the smallest whole-model stream. Width changes can change the complete-block population. Tied coverage is resolved by smaller B, then BDI; such tie-breaking is not evidence of an intrinsic codec advantage.

Putting the evidence together

**GoogLeNet and Inception:** FPC is the stronger general storage choice here. BDI still wins many zero blocks and extremely small capacities. Its win count should not override FPC's larger average byte advantages or superior half-slot coverage. Their strong baselines and small W8 accuracy changes support discussing useful storage/accuracy tradeoffs for these checkpoints.

**ResNet18 and VGG16 BN:** FPC wins storage, although the gains are much smaller. Use the format-cost matrix and raw baseline accounting before deciding whether extra framing or indexing is worthwhile. Detailed physical layer and matched-block summaries are unavailable in the existing report inputs for these models.

**The other five models:** treat codec comparisons as descriptions of saved checkpoint bytes. Their near-chance accuracy and small codec gains do not support a useful deployment recommendation. Improving or validating those baselines is a separate experiment, not a conclusion that either codec fixes.

Additional sources and validation

[5] professor_report/tables/validated_matched_codecs.csv. [6] validated_codec_modes.csv in the same folder. [7] Results3/full_accuracy_20261019/{accuracy.csv, accuracy_storage.csv}. [8] experiments_report_v2/tables/tail_compression/capacity_targets.csv. The added figures and their derived inputs are in decision_figures/ and decision_data.json. All earlier findings and CDFs remain present; numeric matrices and coverage bars replace selected tables. Exact replaced tables remain in the Markdown companion, and chart values are in readability_figures/chart_data.json. No new inference, training or codec experiments were run.
