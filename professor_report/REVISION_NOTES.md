# What changed in the professor report

## Implemented experimental follow-up, 14 October 2026

The delivered previous report and generators are preserved in `versions/2026-10-14_before_experiments/`. Original result files and every pre-existing CSV export are hash-verified unchanged. The new report integrates 58 completed physical configurations and seven forward policies, with explicit population/version boundaries.

| New figure | Measured question |
|---|---|
| V1 | Actual packed/framed/fallback CDFs, expansion, upper sizes, exact-source legacy replay and worst identities. |
| V2 | Complete 16/32/64/128/256/512 B weight sweeps in two models; total storage on the same valid source population and zoomed half-fit coverage; separate adjacent-block groups. |
| V3 | Paired 1,000-image FP32/INT16/INT8 and channel-policy forward simulations, sparsity and scoped actual weight footprint. Full 10,000-image FP32 baselines appear separately in the executive table. |
| V4 | Consecutive block maps, complete-tensor runs/transitions, layer/region held-out interpolation. |
| V5 | Mean/std/upper sizes and fit probabilities at fixed positions across 100 inputs; held-out input prediction. |
| V6 | Exact zero/duplicate blocks, unique fractions, bounded adjacent XOR similarity and source-structure associations. |

Retained in the main narrative: legacy empirical CDFs, capacity coverage, quantization-versus-codec savings, model distributions, matched codec wins and conditional successful-block sizes. Existing histogram, selected-layer, checkpoint-sparsity and difficult-block concentration views remain in the supplement. New full physical layer atlases include all recorded weight locations for five models, with explicit tail-only cells and layer types. Near-uniform or repetitive exhaustive tables remain CSVs.

The new BDI implementation fixes first-non-immediate base selection under an explicit version; original code/results are preserved. Physical packed streams now really emit mode, selector/prefix, payload and alignment bits, rather than treating a bit-count estimate as emitted bytes. Optional fallback is separately emitted and decoded. Forward quantization is actually evaluated with floating-point operators, while native integer kernels remain an explicit limitation.

The main report is 15 A4 sections; the supplementary atlas/evidence is 45 sections. Balanced page chunks and larger atlas figures avoid sparse one-row pages. No repeated section numbers, default browser headers or path/timestamp footers remain. See `qa/` for whole-data checks and complete rendered-page review.

## Earlier presentation revision, retained for provenance

This is a revision of the existing report and its analysis infrastructure. The existing exact-count analyses, original CSV exports, source hashes, validation checks and separate smoke evidence are retained. Original experiment results and codecs are unchanged. The previous HTML and generator are preserved in `qa/baseline/`; its PDF is a review render of the previous HTML, because no original full-report export was found.

| Figure | Revision |
|---|---|
| 1 | Retained the raw spike; added an unconditional compressed-body zoom, readable inclusive byte intervals, and counted below/equal/above-raw partitions. FP32/INT16 versions moved to S7. |
| 2 | Retained exact CDFs; added pre-jump zooms, relative-capacity guides and half-capacity callouts. Weights and outputs get separate readable pages. |
| 3 | Replaced near-flat lines with a model × width × capacity coverage matrix. INT8 is main; FP32/INT16 are complete S8 matrices. |
| 3b | Added representation-width versus additional codec savings. Added CDF-inversion table for 10/25/50/75/90/95/99/100% coverage; complete tables remain supplemental. |
| 4 | Retained 100% stacked bars; use a common model order, explicit B/F labels and numeric raw fractions. Added four-metric model findings summary S9. |
| 5 | Removed evenly spaced selection. Selected best/worst coverage, large raw contributors, codec gaps and operator examples with saved selection reasons. Added complete S10 layer coverage, all three representations and both codecs, for all 455 primary recorded ResNet18/Inception weight/output locations at 64 B. |
| 6 | Retained matched wins/ties; added average byte advantage on winning blocks and exported absolute margins, per-all-block contributions and ≥8-byte win rates. |
| 7 | Removed the almost uniform upper-percentile heatmap from the narrative. Added conditional successful-block P10/P50/P90 and explicit raw mass/success counts. Preserved all original upper-percentile tables and added lower-tail percentiles. |
| 8 | Retained the sparsity association, using counted density bins to avoid overplotting. Added a read-only, hash-verified checkpoint audit explaining quantization-induced zeros; accuracy remains unmeasured. |
| 9 | Retained count-concentration curves; added raw rate, share of all raw counts and absolute raw count for the largest contributors. |

## Presentation and scope

- Main narrative is designed as 12 A4 sections with one focused figure per page, or a compact figure/table combination. Each section reports actual observations in a few sentences.
- Exhaustive/repetitive evidence is in `report_professor_supplement.html` and its separate PDF; large detailed tables remain CSVs rather than dense printed rows.
- Figures are authored near their actual A4 reading size with Arial labels, common scales, restrained colors and vector SVG/PDF exports.
- The PDF export uses controlled A4 margins and custom page numbering. Browser file paths, timestamps and default headers are suppressed.
- Main-study headings say estimated capacity/returned bytes. The decoder-verified smoke dataset is separately scoped and never used as a metadata adjustment to legacy sizes.
- The attached sketches inspired capacity and layer views; published-paper photographs inspired grouped distributions and readable compact panels. They contribute no experimental values, placement claims or instructions.

## New derivation and checks

`revision_analysis.py` verifies original source hashes, reconstructs disjoint frequencies, conditional/lower-tail distributions and matched codec magnitudes, and checks checkpoint values against recorded zero-rounding intervals. This reads existing results and checkpoint tensors without constructing a model, running inference, compressing new data or modifying quantization.

`required_followup_experiments.md` specifies the missing physical-size, accuracy, spatial/redundancy and activation-stability evidence. `qa/` retains review renders and validation records.
