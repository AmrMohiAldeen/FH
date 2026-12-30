# Metric definitions

- **Compression ratio (effective)**: `valid_bytes / compressed_bytes`. A value of 1.0 means no reduction; values below 1.0 indicate expansion relative to valid bytes.
- **Codec-only saving**: `100 × (1 − compressed_bytes / valid_bytes)`. This isolates BDI/FPC after a representation is selected.
- **Final % of FP32**: `100 × compressed_bytes(representation, codec) / valid_bytes(FP32)`. This combines representation width and codec size.
- **Representation-only saving**: FP32→INT16 is 50%; FP32→INT8 is 75% before BDI/FPC.
- **Size-weighted aggregate**: sums valid and compressed bytes first, then calculates the ratio or saving. Large tensors/models contribute proportionally.
- **Macro average**: arithmetic mean of per-model compression ratios. Every model has equal weight.
- **Oracle**: per-block `min(BDI bytes, FPC bytes)`. It is a lower bound because codec-selection metadata and framing are not included.
- **Valid bytes**: bytes corresponding to actual tensor values before terminal padding.
- **Padded bytes**: bytes passed to the codec after zero-filling the last partial block.
- **Compressed bytes**: byte count returned by the supplied footprint estimator. It is not a serialized output file.
- **BDI/FPC assumptions**: FPC includes its three-bit source-pattern tags. BDI omits an explicit mode selector. The oracle also omits the BDI/FPC selector.
- **Activation total**: cumulative captured input and output tensor volume across 100 inputs. Reports divide by 100 for mean per-input comparisons.
- **Combined index**: weights once plus mean captured activation input+output volume per input. It is not peak live memory.
