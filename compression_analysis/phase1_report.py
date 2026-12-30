"""Portable professor/explained HTML and a section-by-section presenter guide."""
from __future__ import annotations
import base64
import html
from pathlib import Path

from .phase1_analysis import columns, literal
from .phase1_preview import NOTICE

# These are questions and interpretation rules, not precomputed findings.
# The same text and figures are used by both reports and the personal guide.
SECTIONS = [
    ("Executive Overview", [], [
        "The dataset's provenance, analysis scope, and selected reference configuration. Cards count observations and sources, not memory traffic.",
        "No axes: these are counts and provenance fields. Ratios later use each stored representation's own raw-byte baseline.",
        "More observations improve descriptive coverage; they do not establish representativeness or independent replication.",
        "Start with the synthetic banner. Explain that the report layout is ready and all displayed preview numbers describe fabricated tensors.",
        "What was characterized, and which population do the displayed summaries describe?",
        "A completed real manifest, adequate sample coverage, and transparent separation of roles and configurations.",
        "An incomplete or narrow experiment limits what can be compared; a well-formed dataset is still a useful measurement result.",
        "Do not call synthetic values experimental findings, add alternative widths/codecs as physical traffic, or infer accelerator speedups.",
        "Establishes the footprint baseline and provenance required before translating measurements into a memory design." ]),
    ("Experiment Matrix", [], [
        "The actual model × role × representation × codec × logical-width combinations and their observation counts.",
        "Table columns are configuration dimensions, codec-observation counts, source tensors, and distinct activation sample IDs per model/role.",
        "Large counts mean more recorded blocks; tiny widths create more blocks from the same tensor. Counts are not balanced experimental repetitions.",
        "Show all four representations, both codecs, nine requested widths, and activation sample coverage. Missing combinations remain missing.",
        "Are the comparisons supported by the experiment matrix?",
        "Consistent configurations across models and coverage of Conv, Linear, and other layer families.",
        "A missing cell indicates unsupported comparison, not zero compression. A limited sample set may still validate the pipeline.",
        "Do not assume all models share layer shapes or that representation changes preserve inference accuracy.",
        "Identifies the range of tensor formats and block granularity a future memory interface would need to support." ]),
    ("Overall Compression Behavior", ["overall"], [
        "A distribution of encoded/raw size fractions and byte-weighted aggregate ratios, shown separately by codec and data role.",
        "Left X: encoded bytes/raw bytes in 0.05-wide bins; Y: fraction of that codec's blocks. Right X: codec and role; Y: Σraw/Σencoded. Both pool available models and representations at the stated width.",
        "Encoded/raw below one means savings; above one means expansion. An aggregate compression ratio above one means net footprint savings.",
        "Explain the inverse scales before comparing them. Use the chosen-width summary table to recover per-model/per-representation configurations.",
        "How heterogeneous is block compressibility, and does total encoded storage shrink?",
        "A broad or multimodal distribution, codec differences, or activation/weight differences that persist in separated configurations.",
        "A ratio near or below one shows little or negative storage benefit under the measured accounting; it is a legitimate result.",
        "Do not replace Σraw/Σencoded with mean block ratio, or treat a pooled illustrative figure as a per-model result.",
        "Quantifies possible storage and transfer-byte changes before cache-line placement, decompression latency, and access cost are considered." ]),
    ("Physical Capacity / CDF Analysis", ["cdf"], [
        "Exact empirical CDFs and minimal observed integer-byte capacities needed to fit 50/75/90/95/99/99.9/100% of blocks.",
        "X: physical encoded capacity in bytes. Y: fraction of blocks whose encoded size is at most X. Each panel names its role; line labels specify codec and logical width. The threshold table also weights coverage by represented raw bytes.",
        "Higher Y at a fixed capacity means more blocks fit; smaller X at a fixed target coverage requires less capacity. A long right tail separates typical capacity from worst-case capacity.",
        "Read horizontally from 99% to the curve, then down to capacity. Compare that capacity with the 100% column and identify the overflow fraction.",
        "What physical capacity would cover a chosen fraction of logical blocks?",
        "A large gap between 99% and 100%, sharp CDF steps, or codec/role differences at the same logical width.",
        "If near-full raw capacity is needed for nearly all blocks, a smaller fixed allocation may offer little benefit.",
        "Do not interpret P99 as a hard maximum, interpolate integer capacities, infer raw-byte coverage from block coverage when tails are included, or infer a complete memory architecture.",
        "Motivates capacity classes, overflow storage, variable-size placement, and fixed-capacity versus flexible allocation studies." ]),
    ("Block-Size Sensitivity", ["block_size"], [
        "Compression and canonical metadata costs as logical block width changes. Exhaustive CSVs also join width to tails, redundancy, locality, modes, and layer variance.",
        "X: logical width in bytes on a base-2 logarithmic scale. Left Y: aggregate compression ratio. Right Y: canonical metadata bytes/raw bytes (%). Metadata includes mode/prefix, selectors, and alignment; wrapper overhead is separate.",
        "A higher ratio is more compression; higher metadata percentage is a larger accounting cost. Large blocks may amortize metadata but mix different content.",
        "Walk from 2 to 512 B. Check tail and expansion panels before calling a width promising; compare roles and representations in the CSVs.",
        "Does any width offer a useful tradeoff among average footprint, tails, overhead, locality, and variability?",
        "An interior optimum, monotonic behavior, role-specific optima, or width-dependent codec choices.",
        "No sweet spot means these measurements do not favor an interior width; endpoint or nearly identical behavior is informative.",
        "Do not assume an optimum exists, or choose a hardware block size from compression ratio alone.",
        "Connects block granularity to metadata storage, allocation fragmentation, access amplification, and decompressor organization." ]),
    ("Worst-Case / Tail Behavior", ["tails"], [
        "P95, P99, P99.9, and observed MAX across widths, with exact identities of largest encoded and worst-ratio blocks in the table/CSV.",
        "First two panels X: logical width; Y: encoded-size quantile divided by logical width; panels separate FPC/BDI. Right panel Y: up to 12 layer/codec configurations; X: MAX−P99 encoded bytes at the caption's width. Tables record model, layer, tensor, sample, block index, representation, codec, and width.",
        "Higher normalized values require more space. Separation between P99 and MAX indicates rare large blocks; coincident lines mean those summaries are equal in the observed data.",
        "Identify MAX independently of P99. Check the worst-block identity and the count behind P99.9. These plot quantiles interpolate descriptively; capacity-table quantiles are discrete.",
        "How much can rare blocks exceed typical encoded size?",
        "Extreme values confined to specific layers, modes, samples, or representations; rare expansion despite average savings.",
        "Overlapping tail lines imply little observed separation at that configuration, not absence of future extremes.",
        "Do not promise a bound for unseen data or equate a descriptive P99.9 with hardware guaranteed capacity.",
        "Frames worst-case allocation, overflow handling, buffer sizing, and potential variability in transfer sizes." ]),
    ("Layer-Level Behavior", ["layers"], [
        "Per-layer mean encoded fraction and standard deviation, with layer/configuration percentiles and threshold-fit fractions in the summary table.",
        "Heatmap rows: actual layer names (layer types are in the table). Columns: codecs. Left color: encoded/raw mean size; right color: within-layer encoded-size standard deviation divided by width. Tables include P50/P90/P95/P99/MAX and fit at 25/50/75/100% raw.",
        "Low mean fraction suggests savings; high std/variance indicates heterogeneous blocks inside a layer. Low std alone does not mean good compression.",
        "Contrast layer differences with variation within each layer. Use layer-type summaries for Conv, Linear/FC, and other types without conflating type with model.",
        "Could layer-level characterization be useful, or do blocks inside a layer behave too differently?",
        "Low variance with stable layer differences, or a single layer with both very small and very large blocks.",
        "Similar layers or high within-layer variation weakens a simple per-layer policy, but still documents where block decisions may be needed.",
        "Do not claim a per-layer policy is sufficient from mean alone, or confuse different layer tensor sizes with better compression.",
        "Could motivate layer hints, block metadata, allocation classes, or adaptation between layer and per-block policies." ]),
    ("Representation Comparison", ["representations"], [
        "FP32, INT32, INT16, and INT8 compression relative to each representation's stored bytes.",
        "X: representation. Y: Σraw/Σencoded. Bar color: codec. The selected role and width are fixed; available models are pooled and identified in the caption.",
        "A higher ratio means better compression of that representation, not necessarily fewer absolute bytes than another representation.",
        "Separate savings due to a smaller datatype from savings due to lossless compression of its bytes. Inspect per-model summaries before comparing models.",
        "How does stored representation affect the byte patterns visible to each codec?",
        "Rank reversals between codecs or representation-specific sparsity, repetition, and mode distributions.",
        "Little representation sensitivity suggests the tested codecs see similar relative benefit under the selected configurations.",
        "Do not infer accuracy, quantization quality, or an FP32-baseline reduction from this own-representation ratio.",
        "Connects datatype choices to transport size and codec support; end-to-end accuracy and numerical requirements require separate experiments." ]),
    ("FPC vs BDI", ["codec_comparison"], [
        "Matched-block codec win/tie fractions and the distribution of BDI−FPC byte size. The matching key is the actual block_id.",
        "Left Y: layer; X: fractions FPC smaller, BDI smaller, tied. Right X: BDI−FPC bytes; Y: fraction of matched blocks. All dimensions except codec are fixed or identified.",
        "Positive difference favors FPC; negative favors BDI. Many ties imply similar sizes, not equal algorithms or equal latency.",
        "Show whether dominance is layer-dependent and whether byte differences are large enough to merit further study. Check unmatched-block warnings.",
        "Which codec produces a smaller size on the same source block, and how often?",
        "A layer- or representation-dependent reversal, frequent ties, or a few blocks with large size differences.",
        "One codec uniformly smaller weakens the footprint case for codec selection in that measured context; selection cost still has not been tested.",
        "Do not invent an oracle codec or sum per-block minima as an implemented system result; no codec selection overhead or latency was measured.",
        "Informs whether separately studying codec support and a real selection mechanism could be worthwhile." ]),
    ("Codec-Mode Analysis", ["modes"], [
        "BDI's nine selected block modes and FPC's eight prefix-pattern word counts, plus FPC RAW/compressed block fractions in the table.",
        "Rows: layers. Columns: BDI mode or FPC prefix bits. Color: within-layer fraction using the stated counting unit. BDI counts blocks; FPC pattern fractions count words in selected compressed blocks, with zero-run counts expanded to covered words.",
        "High concentration means a subset of modes/patterns is common. It does not automatically mean that subset creates most net savings.",
        "State the denominator difference. BDI mode_net_bytes_saved can quantify mode contributions; per-FPC-pattern savings are unavailable and are left blank.",
        "Which selected modes and word patterns dominate, and how do their distributions vary with layer and width?",
        "A concentrated BDI mode set with substantial recorded savings, layer-dependent FPC prefixes, or rising RAW fallback at small widths.",
        "Diffuse modes or frequent RAW fallback may limit simplification opportunities; zero-frequency modes may simply be absent in this dataset.",
        "Do not equate FPC word fraction with block fraction, count RAW as a ninth prefix, infer rejected candidate frequencies, or attribute FPC savings to individual prefixes.",
        "Motivates investigation of supported format subsets, tag fields, decoding structures, and complexity versus measured format coverage." ]),
    ("Compression Expansion", ["expansion"], [
        "Fractions smaller, equal, and larger than raw for every width. Tables include expansion factors at P95/P99/MAX, net bytes saved, and net percent saved.",
        "X: logical width. Y: fraction of blocks (stacked to one). Panels: codec. Expansion factor is encoded/raw, so one means no size change; net savings can be negative.",
        "A large expansion band is unfavorable per block; net benefit depends on the saved bytes in other blocks. High P99/MAX expansion is a tail cost.",
        "Spend extra time on 2/4/8 B. Explain canonical metadata costs and compare --size-basis serialized separately if wrapper cost matters.",
        "When does compression increase footprint rather than reduce it?",
        "Micro-block expansion despite larger-width savings, or rare costly expansion hidden by a positive aggregate ratio.",
        "Net zero/negative savings is an explicit footprint result; it does not require inventing a fallback scheme to improve the figure.",
        "Do not silently clamp expansion to raw size or infer that a RAW codec mode is zero-overhead storage.",
        "Motivates an explicit stored-raw policy, bounded-size encodings, or metadata amortization in a future implemented system." ]),
    ("Exact Redundancy", ["redundancy"], [
        "Byte-identical rows at within-tensor, within-layer, and model-wide scopes. Tables include zero/constant/unique/duplicate rows, maximum repetition, unique bytes, and potential saved bytes.",
        "X: row width in bytes. Left Y: duplicate rows (%). Right Y: potential exact-dedup bytes saved (%). Lines are independent scopes; they overlap. Original partial tails are included by the experiment's redundancy metrics.",
        "High duplicates indicate repeated byte strings at that width. Larger scopes can capture more matches. Unique storage is a theoretical data-only quantity.",
        "Explain that model scope includes within-layer matches. Additional cross-layer data savings are Σlayer unique bytes minus model-scope unique bytes, rather than all model-scope savings.",
        "How much exact repetition exists, and at which row widths and scopes?",
        "Cross-layer additional reuse, strong zero/constant repetition, or a decline in duplicates as rows get wider.",
        "Low duplicate fractions mean exact deduplication has little data-only opportunity at that scope; compression may still help other structure.",
        "Do not add overlapping scope savings, treat hashes alone as proof (the experiment verifies bytes), or omit dictionary/index/access costs from an actual design claim. Activation layer/model scopes may pool inputs.",
        "Can motivate content-addressed storage, shared zero rows, dictionaries, and studies of sharing scope and lookup overhead." ]),
    ("Near Redundancy", ["near_redundancy"], [
        "Distributions of differing byte counts, bit Hamming distances, and normalized bit distances among the experiment's sampled adjacent row pairs.",
        "Heatmap rows: widths. Columns: exact, one byte, 2–4, 5–8, 9–16, and larger difference bins. Color: pair fraction at that width. Summary tables report byte/bit/normalized-distance statistics.",
        "More mass in low-distance bins suggests nearby rows differ in fewer bytes. Normalized Hamming distance divides differing bits by the compared maximum row bit length.",
        "State the comparison rule and sampling cap. Read candidate_rule in raw rows. Partial-tail unequal lengths count unmatched bytes/bits as differences.",
        "Do nearby rows show approximate byte similarity under this candidate rule?",
        "A substantial near-match population beyond exact matches, or representation/width dependence in normalized distances.",
        "Large distances suggest little opportunity for that adjacent-pair candidate method, not an exhaustive absence of similar rows.",
        "Do not infer all-pairs nearest neighbors, compressible delta formats, value-space numerical similarity, or acceptable approximation error.",
        "Could motivate base-plus-patch formats and candidate search research, with actual patch size and reconstruction cost still to measure." ]),
    ("Spatial Clustering", ["spatial"], [
        "Ordered fit/nonfit classifications and empirical run-length distributions. CSVs give run counts, length quantiles, maxima, transitions, and gap boundaries per tensor/sample.",
        "Left X: ordered block position (first 256 displayed); Y: codec/threshold; color: fits=1, nonfit=0. Right X: run length in blocks; Y: fraction of fit or nonfit runs at 50% raw capacity. Caption identifies the width and population.",
        "Long bands/runs mean local clustering in this tensor order. Many transitions mean frequent changes. Tensor-wide fit can produce one long run.",
        "Point out boundaries and the displayed position limit. Each source tensor/sample starts a new run; nonconsecutive positions break runs. Right plot pools the two codecs for this context.",
        "Is compressibility spatially organized in the recorded tensor byte order?",
        "Long fit runs, long nonfit regions, sharp boundaries, or large differences across layers and thresholds.",
        "Short scattered runs suggest weaker simple locality. Appearance alone cannot establish randomness; fit rate and sequence length affect expected runs.",
        "Do not claim statistical randomness, physical address locality, cache behavior, or layer-wide clustering from one strip. Serialization order is not a hardware placement policy.",
        "Can motivate grouping, chunk allocation, prefetching, or metadata sharing if a real placement/access study preserves this locality." ]),
    ("Activation Stability Across Inputs", ["activation"], [
        "Encoded size at a fixed activation location across input samples, and each location's size std and probability of fitting 50% capacity.",
        "Heatmap X: block position (first 256); Y: input sample ID; color: encoded/logical bytes. Line X: the same position; Y: std/width or fit probability. Caption names the automatically selected tensor/codec, chosen by highest summed positional std.",
        "Low std means size is stable in observed inputs; high std means input-dependent size. Fit probability near one or zero is more consistent than intermediate probability. Constant encoded size does not mean identical contents.",
        "Compare stable columns with changing columns and inspect per-position sample_count and zero-metric coverage. Positions with fewer than two samples cannot establish variability.",
        "Can activation capacity at a stable location be predicted across the selected inputs?",
        "Stable low-capacity regions, input-dependent outliers, or differing zero percentages at locations with similar encoded sizes.",
        "High variability or limited samples weakens a static activation-size policy. Stable but consistently expanded locations are not storage wins.",
        "Do not infer identical activations, guarantee unseen-input stability, or merge changing tensor shapes/lengths. The grouping fixes location and actual byte length.",
        "Motivates profiling, capacity reservation, overflow paths, and studying static versus adaptive activation memory planning." ]),
    ("What Predicts Compression?", ["correlations", "predictors"], [
        "Within-configuration correlations and display-sampled scatter plots linking structural byte/value features to encoded size fraction.",
        "Correlation rows: sparsity, entropy, uniqueness, range, small values, deltas, repetition. Columns: representation/codec at the stated model/role/width. Color: Pearson r with encoded/raw size. Scatter X: byte entropy or exact-zero value percentage; Y: encoded/raw fraction; color: codec.",
        "Positive r means higher feature values accompany larger relative encodings; negative means smaller. Blank cells mean unsupported, insufficient, or constant data; r≈0 does not exclude nonlinear relations.",
        "Use scatter exceptions to qualify a correlation. Scatter includes at most 2,000 deterministically chosen observations; summary correlations use all finite observations within each configuration.",
        "Which measured features are associated with compression, after holding configuration fixed?",
        "Consistent or reversed associations by representation/codec, nonlinear bands, outliers, or features that explain different mechanisms.",
        "Weak correlations suggest these linear summaries are not useful alone; a nonlinear or multivariate relation could still exist.",
        "Do not claim causation, independent observations, statistical significance, prediction accuracy, or validate a predictor using this synthetic construction. Repeated/spatial blocks are dependent.",
        "Could motivate a tested compression estimator or policy hint, but feature cost, held-out generalization, and actual decision overhead need separate evaluation." ]),
    ("Key Observations", [], [
        "Automatically computed descriptive values for the explicitly stated reference configuration, plus data limitations.",
        "No axes. Each numeric sentence names its configuration and statistic; synthetic sentences start with an illustrative-observation label.",
        "Larger aggregate ratios indicate byte savings; larger expansion fractions indicate more expanded blocks. Neither is an end-to-end benefit estimate.",
        "Recap the most relevant measured quantities while retaining their provenance and scope. Explain that real reporting will regenerate these values.",
        "What descriptive statements are supported by the selected measurements?",
        "Coherent evidence across distribution, capacity, layer variance, and activation variability rather than a single attractive number.",
        "No strong benefit is still a useful characterization outcome and can narrow follow-up work.",
        "Do not turn preview commentary into scientific findings or choose universal conclusions from one reference configuration.",
        "Provides traceable measurement evidence to guide, rather than pre-justify, an eventual architecture hypothesis." ]),
    ("Questions Motivated for Phase 2", [], [
        "A research-question checklist linking measured footprint patterns to future system experiments.",
        "No axes. Questions refer back to capacity, tails, layers, modes, redundancy, locality, and input variability.",
        "There are no performance values here. A question's relevance depends on the real dataset and the target system.",
        "End by choosing a testable question after real results are available: capacity policy, metadata design, codec costs, or access behavior.",
        "Which system hypotheses should be tested next, and which measurements are still missing?",
        "A sharply scoped hypothesis with an explicit baseline, codec implementation, overflow policy, workload, and evaluation metric.",
        "If footprint advantages are small or costly, Phase 2 may favor simpler baselines or a smaller scope rather than an elaborate architecture.",
        "Do not claim latency, energy, bandwidth, accuracy, area, or feasibility gains from Phase-1 footprint statistics.",
        "Defines experiments for access traces, placement, decompression latency, hardware area/energy, accuracy, and robustness on unseen inputs." ]),
]

QUESTIONS = ["What am I looking at?", "What are the X and Y axes?", "What does a high/low value mean?",
             "What should I point out to the professor?", "What research question does this answer?",
             "What patterns would be interesting?", "What would a negative/uninteresting result mean?",
             "What should I NOT claim?", "How could this connect to future memory/accelerator research?"]


def render_reports(analysis, figures, focus, output, summary_names):
    output = Path(output)
    preview = analysis.synthetic
    title = "Phase 1 · Compression characterization"
    note = NOTICE if preview else "EXPERIMENTAL PHASE-1 MEASUREMENTS"
    suffix = "_preview" if preview else ""
    escaped = html.escape
    scope = focus["filter"]
    width = focus["logical_block_bytes"]
    source_counts = analysis.frame("SELECT model,data_role,count(*) AS represented_tensors,count(DISTINCT sample_id) AS input_samples FROM tensor_sources GROUP BY ALL ORDER BY ALL")
    observations = analysis.db.execute("SELECT count(*),count(DISTINCT block_id),count(DISTINCT source_id) FROM blocks").fetchone()
    model_count = analysis.db.execute("SELECT count(DISTINCT model) FROM blocks").fetchone()[0]

    def table(frame, caption, max_rows=18):
        if frame.empty:
            return f'<div class="empty">{escaped(caption)}: no supported observations.</div>'
        frame = frame.copy()
        for col in frame:
            if frame[col].dtype.kind == "f":
                frame[col] = frame[col].map(lambda v: "—" if __import__("math").isnan(v) else f"{v:,.4g}")
        shown = frame.head(max_rows)
        return f'<div class="table-caption">{escaped(caption)} · {len(shown):,} of {len(frame):,} rows displayed; exhaustive CSVs below.</div><div class="table-scroll">' + shown.to_html(index=False, border=0, escape=True, classes="data-table") + "</div>"

    def frame(query):
        return analysis.frame(query)

    summary = frame(f"SELECT codec,block_count,aggregate_compression_ratio,net_bytes_saved,net_percentage_saved,fraction_larger,expansion_MAX FROM model_summary WHERE {scope} ORDER BY codec")
    capacity = frame(f"SELECT layer_name,codec,block_count,capacity_50_bytes,capacity_75_bytes,capacity_90_bytes,capacity_95_bytes,capacity_99_bytes,capacity_99_9_bytes,capacity_100_bytes FROM capacity_percentiles WHERE {scope} ORDER BY layer_name,codec")
    threshold = frame(f"SELECT layer_name,codec,threshold_bytes,fraction_blocks_encoded_le_T,fraction_raw_bytes_represented_by_those_blocks FROM threshold_fit_summary WHERE {scope} AND threshold_kind='fraction_logical_raw' ORDER BY layer_name,codec,threshold_bytes")
    bodies = {}
    bodies[1] = ("<p>This report measures storage footprint and variation. It records independent FPC/BDI encodings of represented tensor blocks; it does not measure accelerator performance.</p>"
                 + f'<div class="cards"><div><b>{model_count:,}</b><span>models in scope</span></div><div><b>{observations[0]:,}</b><span>codec observations</span></div><div><b>{observations[1]:,}</b><span>logical source blocks</span></div><div><b>{observations[2]:,}</b><span>represented tensors/samples</span></div></div>'
                 + f'<p class="scope"><strong>Reference configuration:</strong> {escaped(focus["context"])}. Each figure states its own scope; wider comparisons are explicit.</p>'
                 + "<p>Alternative block widths and representations reuse tensor content; these counts are observation counts, not distinct data traffic. Headline compression ratios are never averaged over block ratios.</p>")
    matrix = frame("SELECT model,data_role,representation,codec,logical_block_bytes,count(*) AS codec_observations,count(DISTINCT source_id) AS source_tensors,count(DISTINCT sample_id) AS activation_samples FROM blocks GROUP BY ALL ORDER BY ALL")
    dimensions = frame("SELECT string_agg(DISTINCT model,', ' ORDER BY model) AS models,string_agg(DISTINCT data_role,', ' ORDER BY data_role) AS roles,string_agg(DISTINCT upper(representation),', ' ORDER BY upper(representation)) AS representations,string_agg(DISTINCT upper(codec),', ' ORDER BY upper(codec)) AS codecs,string_agg(DISTINCT logical_block_bytes::VARCHAR,', ' ORDER BY logical_block_bytes::VARCHAR) AS logical_block_bytes FROM blocks")
    dimensions.loc[0, 'logical_block_bytes'] = ', '.join(str(v) for v in sorted(matrix.logical_block_bytes.unique()))
    bodies[2] = table(dimensions, "Actual dimensions", 1) + table(source_counts, "Source manifest coverage") + table(matrix, "Observed experiment matrix")
    # The full matrix is exported separately because the preview page intentionally remains concise.
    matrix.insert(0, "report_notice", note)
    matrix.to_csv(output / "summaries" / "experiment_matrix.csv", index=False, encoding="utf-8")
    bodies[3] = table(summary, "Headline summary — reference configuration")
    bodies[4] = "<p class='emphasis'>Capacity uses exact empirical coverage: the smallest observed encoded byte size fitting at least the target fraction. 100% is the observed maximum, not a guarantee for future inputs.</p>" + table(capacity, "Physical capacities in bytes — reference configuration") + table(threshold, "Capacity coverage by block count and represented raw bytes", 24)
    bodies[5] = table(frame(f"SELECT codec,logical_block_bytes,aggregate_compression_ratio,metadata_fraction_raw,serialization_wrapper_bytes,within_group_variance FROM model_summary WHERE model={literal(focus['model'])} AND representation={literal(focus['representation'])} AND data_role={literal(focus['data_role'])} ORDER BY logical_block_bytes,codec"), "Width comparison — reference model/role/representation", 18)
    bodies[6] = table(frame(f"SELECT layer_name,codec,encoded_bytes_P95,encoded_bytes_P99,encoded_bytes_P99_9,encoded_bytes_MAX FROM layer_summary WHERE {scope} ORDER BY ALL"), "Continuous size quantiles and observed MAX (bytes)") + table(frame(f"SELECT worst_case,model,layer_name,tensor_name,sample_id,block_index,representation,codec,logical_block_bytes,encoded_bytes,total_encoded_bytes,compression_ratio FROM worst_blocks WHERE {scope} ORDER BY layer_name,codec,worst_case"), "Worst-block identities; encoded_bytes uses selected basis, total_encoded_bytes always includes wrapper", 12)
    bodies[7] = table(frame(f"SELECT layer_name,layer_type,codec,encoded_bytes_mean,encoded_bytes_std,encoded_bytes_P50,encoded_bytes_P90,encoded_bytes_P95,encoded_bytes_P99,encoded_bytes_MAX,fraction_fit_25pct_raw,fraction_fit_50pct_raw,fraction_fit_75pct_raw,fraction_fit_100pct_raw,within_group_variance FROM layer_summary WHERE {scope} ORDER BY ALL"), "Layer configuration summaries (size in bytes; variance in bytes²)")
    bodies[8] = "<p>Ratios use each representation's own raw bytes. Quantization changes the stored representation; this report makes no claim about inference accuracy.</p>"
    bodies[9] = table(frame(f"SELECT layer_name,paired_blocks,fraction_FPC_smaller,fraction_BDI_smaller,fraction_tied,bdi_minus_fpc_bytes_mean,bdi_minus_fpc_bytes_P99 FROM codec_comparison WHERE {scope} ORDER BY layer_name"), "Matched source blocks; no oracle codec")
    if "counting_unit" in columns(analysis.db, "codec_mode_summary"):
        bodies[10] = table(frame(f"SELECT codec,counting_unit,mode,sum(mode_count) AS count,sum(mode_net_bytes_saved) AS net_bytes_saved FROM codec_mode_summary WHERE {scope} GROUP BY ALL ORDER BY codec,counting_unit,mode"), "Mode counts; FPC pattern-level savings are unsupported", 24)
    bodies[11] = table(frame(f"SELECT codec,logical_block_bytes,fraction_smaller,fraction_equal,fraction_larger,expansion_P95,expansion_P99,expansion_MAX,net_bytes_saved,net_percentage_saved FROM model_summary WHERE model={literal(focus['model'])} AND representation={literal(focus['representation'])} AND data_role={literal(focus['data_role'])} ORDER BY logical_block_bytes,codec"), "Expansion factors = encoded/raw; negative net savings are retained", 18)
    if analysis.db.execute("SELECT count(*) FROM redundancy_summary").fetchone()[0]:
        redwhere = f"model={literal(focus['model'])} AND representation={literal(focus['representation'])} AND data_role={literal(focus['data_role'])} AND row_width_bytes={width}"
        bodies[12] = table(frame(f"SELECT redundancy_scope,scope_name,total_rows,all_zero_rows,constant_rows,unique_rows,duplicate_rows,duplicate_row_percentage,maximum_duplicate_count,unique_bytes_after_exact_dedup,potential_bytes_saved_by_exact_dedup FROM redundancy_summary WHERE {redwhere} ORDER BY redundancy_scope,scope_name"), "Exact redundancy — original row-width scopes (may include tails)")
        extra = frame(f"SELECT sum(unique_bytes_after_exact_dedup) FILTER(WHERE redundancy_scope='within_layer') - sum(unique_bytes_after_exact_dedup) FILTER(WHERE redundancy_scope='across_layers_within_model') AS additional_cross_layer_unique_bytes_saved FROM redundancy_summary WHERE {redwhere}")
        bodies[12] += table(extra, "Additional data-only sharing beyond separate layer dictionaries", 1) + "<p>Scopes overlap and must not be added. Activation layer/model scopes pool the selected inputs; potential savings omit indexes, dictionaries, references, and access costs.</p>"
    if analysis.db.execute("SELECT count(*) FROM near_redundancy_summary").fetchone()[0]:
        bodies[13] = table(frame(f"SELECT layer_name,row_width_bytes,difference_bin,pair_count,differing_byte_count_mean,bit_hamming_distance_mean,normalized_bit_hamming_distance_mean FROM near_redundancy_summary WHERE model={literal(focus['model'])} AND representation={literal(focus['representation'])} AND data_role={literal(focus['data_role'])} AND row_width_bytes={width} ORDER BY ALL"), "Adjacent sampled pairs: distance summaries") + "<p>The experiment samples adjacent rows with a deterministic stride/cap. This is not an exhaustive nearest-neighbor search. Unequal tail lengths count unmatched bytes and bits as differences.</p>"
    bodies[14] = table(frame(f"SELECT layer_name,codec,sample_id,threshold_fraction,fits,run_count,mean_run_length,P95_run_length,largest_run,fit_nonfit_transitions,gap_boundaries FROM spatial_clustering_summary WHERE {scope} ORDER BY ALL LIMIT 18"), "Per-source runs; transitions sum across fit/nonfit rows for a source")
    bodies[15] = table(frame(f"SELECT layer_name,tensor_name,codec,block_index,sample_count,encoded_bytes_mean,encoded_bytes_std,encoded_bytes_MIN,encoded_bytes_MAX,encoded_bytes_P50,encoded_bytes_P95,encoded_bytes_P99,mean_zero_percentage,std_zero_percentage,probability_fit_50pct FROM activation_stability WHERE model={literal(focus['model'])} AND representation={literal(focus['representation'])} AND logical_block_bytes={width} AND sample_count>=2 ORDER BY encoded_bytes_std DESC LIMIT 12"), "Locations with highest observed size variability — reference model/representation/width") + "<p>Missing value metrics for partial scalar blocks are unavailable, not zero. Exact-zero metrics require a whole number of representation values. Size stability does not imply byte-identical activations.</p>"
    bodies[16] = "<p>Associations are descriptive and configuration-specific. Layer type, representation, and width are categorical stratifications in layer/type/model summaries; numeric Pearson correlations are computed only within fixed configurations. No causal or predictive claim is made.</p>"
    prefix = "Illustrative observation from synthetic preview:" if preview else "Descriptive observation in the selected configuration:"
    observations_text = []
    for row in summary.itertuples():
        observations_text.append(f"<p><strong>{prefix}</strong> {escaped(focus['context'])}, {row.codec.upper()}: aggregate ratio {row.aggregate_compression_ratio:.3f}; expanded blocks {row.fraction_larger:.1%}; net savings {row.net_percentage_saved:.2f}%.</p>")
    bodies[17] = "".join(observations_text) + "<p>These values are regenerated from the supplied dataset. No universal preferred block size, codec, representation, or architecture is assumed.</p>"
    bodies[18] = "<ul>" + "".join(f"<li>{escaped(q)}</li>" for q in [
        "Would a fixed capacity with an explicit overflow path outperform variable-size allocation?",
        "Do per-layer hints remain useful after accounting for within-layer variability and unseen activation inputs?",
        "What are the actual latency, area, energy, tag, and metadata costs of each codec and supported mode subset?",
        "Do exact/near matches justify dictionary or patch overhead under real access traces?",
        "Does recorded tensor-order clustering survive physical placement and the accelerator's access pattern?",
        "How do quantization accuracy, workload representativeness, and future inputs affect the observed footprint patterns?"]) + "</ul><p>Phase 1 characterizes bytes; Phase 2 must implement and evaluate any proposed memory or accelerator mechanism.</p>"

    css = """
    :root{--ink:#163447;--muted:#52697a;--line:#dce5eb;--accent:#167d9a;--paper:#fff;--bg:#edf3f7}
    *{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,-apple-system,Segoe UI,sans-serif}
    .banner{position:sticky;top:0;z-index:10;background:#ffedcf;color:#6c3212;border-bottom:2px solid #e29338;text-align:center;padding:13px 20px;font-weight:800;letter-spacing:.055em;font-size:13px}
    .shell{max-width:1550px;margin:auto;padding:35px;display:grid;grid-template-columns:240px minmax(0,1fr);gap:30px}
    aside{position:sticky;top:80px;height:calc(100vh - 105px);overflow:auto;font-size:12px}aside a{display:block;padding:7px 10px;border-radius:6px;color:var(--muted);text-decoration:none}aside a:hover{background:white;color:var(--accent)}
    main{min-width:0}.hero{padding:38px;background:#132f43;color:white;border-radius:13px;margin-bottom:25px}.eyebrow{text-transform:uppercase;letter-spacing:.14em;font-size:12px;color:#8bd1de}h1{font-size:36px;line-height:1.2;letter-spacing:-.035em;margin:15px 0}h2{font-size:24px;line-height:1.3;margin:0 0 14px}h3{font-size:15px;margin:18px 0 4px}.hero p{color:#cbdce7}.tag{display:inline-block;font-size:12px;background:#254d67;border:1px solid #4e738c;padding:5px 10px;border-radius:20px}
    section{background:white;border:1px solid var(--line);border-radius:12px;padding:28px;margin:0 0 24px;scroll-margin-top:85px}.number{font-size:12px;color:var(--accent);letter-spacing:.08em;text-transform:uppercase;font-weight:700;margin-bottom:5px}
    .preview-note{background:#fff6e8;color:#793815;padding:7px 10px;font-weight:800;font-size:10px;margin-bottom:18px;border-left:3px solid #e29338}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:22px 0}.cards div{padding:16px;border:1px solid var(--line);border-radius:8px}.cards b{font-size:25px;display:block;line-height:1.2}.cards span{font-size:11px;color:var(--muted)}p{margin:10px 0}.scope,.emphasis{padding:14px 17px;background:#eaf5f8;border-left:3px solid var(--accent)}
    figure{margin:24px -6px 18px}figure img{width:100%;display:block}figcaption{font-size:12px;color:var(--muted);margin:0 10px}.table-caption{font-size:11px;color:var(--muted);margin:19px 0 7px}.table-scroll{max-width:100%;overflow:auto;border:1px solid var(--line);border-radius:7px}table{border-collapse:collapse;font-size:11px;width:100%;white-space:nowrap}th{background:#edf4f7;color:var(--ink);text-align:left;font-size:10px;padding:9px 11px}td{padding:8px 11px;border-top:1px solid #e6edf1}tr:nth-child(even){background:#f8fafb}.explanation{background:#f5f8fb;border-radius:7px;padding:18px;margin-top:22px}.explanation p{font-size:13px;color:var(--muted)}.empty{background:#f6f8fa;padding:18px;color:var(--muted)}a{color:var(--accent)}.downloads{display:flex;gap:8px;flex-wrap:wrap}.downloads a{padding:6px 10px;background:#edf4f7;border-radius:6px;font-size:11px;text-decoration:none}footer{font-size:12px;color:var(--muted);padding:20px}button{cursor:pointer;background:#eaf5f8;color:var(--ink);border:1px solid #acd2db;border-radius:6px;padding:7px 12px;font:inherit}
    @media(max-width:1000px){.shell{display:block;padding:16px}aside{position:static;height:auto;margin-bottom:20px;columns:2}.hero{padding:24px}h1{font-size:29px}.cards{grid-template-columns:repeat(2,1fr)}section{padding:18px}.banner{font-size:11px}}
    @media print{@page{margin:18mm 12mm}body{background:white;font-size:11px}.banner{position:fixed;top:0;left:0;right:0;font-size:9px;padding:5px}aside,.screen-actions{display:none}.shell{display:block;padding:20px 0}.hero{color:#163447;background:#eef4f7}.hero p{color:#52697a}section{break-before:page;border:0;padding:12px 0}.table-scroll{overflow:visible}table{font-size:8px;white-space:normal;overflow-wrap:anywhere}th,td{padding:4px}figure{break-inside:avoid}h2{font-size:19px}.cards{break-inside:avoid}}
    """
    nav = "".join(f'<a href="#s{i}">{i:02d} · {escaped(name)}</a>' for i, (name, _, _) in enumerate(SECTIONS, 1))
    downloads = "".join(f'<a href="summaries/{name}.csv">{escaped(name.replace("_", " "))}</a>' for name in summary_names + ["experiment_matrix"])
    warnings = "".join(f"<li>{escaped(w)}</li>" for w in analysis.warnings)
    provenance = f"Input: {escaped(str(analysis.root))}<br>Size basis: {escaped(analysis.size_basis)}. Primary population: {'full blocks and unpadded tails' if analysis.include_tails else 'full blocks only (is_tail=false)'}. Auxiliary redundancy/near metrics retain the experiment's original rows and scopes.<br>Canonical bytes include codec payload, modes/prefixes, selectors, and alignment. Serialized bytes additionally include the local F1/B1 wrapper. total_encoded_bytes summaries always describe serialized storage; encoded_bytes, ratios, saved bytes, capacity, and other analyses use the selected size basis."
    for explained in [False, True]:
        content = []
        for i, (name, images, guide) in enumerate(SECTIONS, 1):
            if not preview and i == 1:
                guide = list(guide)
                guide[3] = "Start with the completed experiment provenance and the stated scope. Explain that these are recorded byte-footprint measurements; hardware performance remains a Phase-2 question."
            banner = f'<div class="preview-note">{NOTICE}</div>' if preview else ""
            picture = ""
            for image_name in images:
                f = figures[image_name]
                data = base64.b64encode(f["path"].read_bytes()).decode()
                picture += f'<figure><img src="data:image/png;base64,{data}" alt="{escaped(f["title"] + ". " + f["caption"])}"><figcaption>{escaped(f["caption"])}</figcaption></figure>'
            explanation = ""
            if explained:
                explanation = '<div class="explanation">' + "".join(f'<h3>{escaped(question)}</h3><p>{escaped(answer)}</p>' for question, answer in zip(QUESTIONS, guide)) + "</div>"
                if preview:
                    explanation += "<p><strong>Synthetic example:</strong> the displayed shape demonstrates how to read this analysis; it is not evidence about trained models.</p>"
            content.append(f'<section id="s{i}"><div class="number">Analysis {i:02d} / 18</div><h2>{escaped(name)}</h2>{banner}{picture}{bodies.get(i, "")}{explanation}</section>')
        counterpart = f"report_{'professor' if explained else 'analysis_explained'}{suffix}.html"
        subtitle = "Analysis explained · presenter edition" if explained else "Professor edition · research meeting"
        seed = f" · Synthetic seed {analysis.manifest.get('seed', 'unknown')}" if preview else ""
        document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escaped(subtitle)} — {escaped(note)}</title><style>{css}</style></head><body>
        <div class="banner">{escaped(note)}</div><div class="shell"><aside><strong>REPORT CONTENTS</strong>{nav}<a href="#downloads">Data & provenance</a><a href="{counterpart}">Open companion edition</a><a href="HOW_TO_READ_AND_PRESENT_REPORT.md">Personal presentation guide</a></aside><main>
        <header class="hero"><div class="eyebrow">DNN compression research · Phase 1</div><h1>{title}</h1><p>{subtitle}. Storage footprint, capacity tails, layer variation, and activation behavior.</p><span class="tag">{escaped(analysis.size_basis)} size basis{seed}</span><p>{'Synthetic tensors only. No full Phase-1 experiment was run to produce this preview.' if preview else 'Generated from the completed experiment manifest and measured Parquet observations.'}</p></header>
        <p class="screen-actions"><button onclick="window.print()">Print / Save as PDF</button> · <a href="{counterpart}">Companion report</a></p>
        {''.join(content)}<section id="downloads"><h2>Data, methodology & provenance</h2>{'<div class="preview-note">'+NOTICE+'</div>' if preview else ''}<p>{provenance}</p><p>Standard deviations use population normalization (ddof=0). Descriptive quantiles use linear interpolation; capacity quantiles use discrete empirical order statistics. NULL/unsupported metrics remain unavailable. Exact and near scopes overlap with compression observations; savings are not additive.</p><p>Tables on this page are selected excerpts. CSVs cover every supported configuration in the selected primary scope; auxiliary scope CSVs preserve the original dataset scopes. Figures are focus views and explicitly name pooled populations or display samples.</p><div class="downloads">{downloads}</div><p><a href="analysis_manifest.json">Analysis manifest</a> · <a href="experiment_manifest.json">Experiment provenance</a> · <a href="HOW_TO_READ_AND_PRESENT_REPORT.md">Presentation guide</a></p>{'<ul>'+warnings+'</ul>' if warnings else ''}</section><footer>{escaped(note)} · Portable HTML: figures are embedded; no network connection required. Summary CSV links require the surrounding report folder.</footer></main></div></body></html>'''
        filename = f"report_{'analysis_explained' if explained else 'professor'}{suffix}.html"
        (output / filename).write_text(document, encoding="utf-8")
    write_guide(analysis, figures, focus, output)


def write_guide(analysis, figures, focus, output):
    preview = analysis.synthetic
    note = NOTICE if preview else "Guide for experimental Phase-1 measurements"
    text = [f"# How to read and present the Phase-1 report\n\n**{note}**\n",
        "This guide is for you while presenting. Open the professor HTML as the visual artifact and keep this file or the explained edition beside it. The figures are identical in both HTML editions. Every plotted view names its population; full configuration tables are under `summaries/`.\n",
        ("Opening script: ‘This is a synthetic preview of my reporting pipeline. The tensors are fabricated and the codec sizes are measured on those fabricated bytes. These are not results from trained DNN models. The real experiment will populate this same report.’\n" if preview else
         "Opening script: ‘These are Phase-1 byte-footprint measurements. They characterize compression and variability; they do not establish hardware performance or accuracy.’\n"),
        f"Reference configuration: **{focus['context']}**. Some figures deliberately broaden or change this scope; read the caption. Primary analysis {'includes tails' if analysis.include_tails else 'excludes partial tails'}. Redundancy/near rows keep the source experiment's tail and sampling rules.\n",
        "Accounting: `encoded_bytes` is the chosen basis (`canonical` by default). Canonical includes payload, mode/prefix, selectors, and alignment; serialized also includes the local wrapper. `total_encoded_bytes` is always the serialized field from the experiment. Ratios and saved bytes are recomputed consistently from the selected basis. Do not compare a canonical ratio with a serialized capacity without saying so.\n",
        "A common reading trap: descriptive size P99 is a linearly interpolated statistical quantile, while capacity for 99% is a discrete observed byte count that really fits at least 99%. Population std/variance use ddof=0. Blank metrics are unsupported, not zero. Low counts limit tail resolution.\n"]
    for i, (name, images, guide) in enumerate(SECTIONS, 1):
        if not preview and i == 1:
            guide = list(guide)
            guide[3] = "Start with the completed experiment provenance and the stated scope. Explain that these are recorded byte-footprint measurements; hardware performance remains a Phase-2 question."
        text.append(f"\n## {i}. {name}\n\n**{note}**\n")
        if images:
            text.append("Graphs: " + "; ".join(f"`plots/{image}.png` — {figures[image]['title']}" for image in images) + ".\n")
        for j, (question, answer) in enumerate(zip(QUESTIONS, guide), 1):
            text.append(f"\n### {j}. {question}\n\n{answer}\n")
        if preview:
            text.append("\n**Synthetic example:** the displayed numbers and shapes are only an illustration of this analysis. Replace any preview observation with a data-derived statement after the real experiment.\n")
    text.extend([
        "\n## Suggested walkthroughs\n\n",
        "### If I have 5 minutes\n\n1. Overview (section 1, 45 s): say the provenance sentence and identify the scope.\n2. Capacity/CDF (4, 90 s): read one coverage target, compare 99% with 100%, and show overflow as a question.\n3. Block size and tails (5–6, 90 s): compare metadata with average/tail behavior; do not assert a sweet spot.\n4. Activation stability (15, 45 s): contrast stable and variable positions within sampled inputs.\n5. Phase-2 questions (18, 30 s): propose one measurement to perform next.\n",
        "### If I have 15 minutes\n\n1. Overview and matrix (1–2, 2 min): provenance, roles, four representations, two codecs, widths, sample coverage.\n2. Overall and CDF/capacity (3–4, 4 min): distinguish ratio from encoded/raw; read target capacity and MAX.\n3. Width, tails, expansion (5–6 and 11, 3 min): emphasize 2/4/8 B and net bytes saved.\n4. Layers and codec comparison/modes (7, 9–10, 3 min): variability, matched blocks, and mode denominators.\n5. Activations and Phase-2 questions (15 and 18, 3 min): scope stability to observed inputs and close with a testable hypothesis.\n",
        "### If I have 30 minutes\n\n1. Overview/matrix and methodology (1–2, 3 min): provenance, normalized join, tails, and size basis.\n2. Overall/CDF/block size/tails (3–6, 8 min): coverage targets, thresholds, P99 vs MAX, and tradeoffs.\n3. Layers/representations/codecs/modes/expansion (7–11, 7 min): layer variance, own-representation baselines, wins/ties, and FPC word denominators.\n4. Exact/near redundancy and spatial clustering (12–14, 5 min): overlapping scopes, adjacent candidate sampling, and tensor boundaries.\n5. Activation stability and predictors (15–16, 4 min): fixed position, sample coverage, null metrics, and association limits.\n6. Key observations and Phase 2 (17–18, 3 min): recap only supported descriptions; select an explicit system experiment.\n",
        "\n## Practical presentation checks\n\n- In preview mode, keep the synthetic banner visible and repeat the provenance statement when exporting a figure. Every PNG has its own label.\n- Use the figure captions to name model, role, representation, width, codec, pooling, and any position/sample limit.\n- CSV values include labels and a size basis. Counts across alternate codecs/widths/representations are not independent workload bytes.\n- For broad comparisons, open the exhaustive summaries rather than extending the selected reference view verbally. Do not sum dedup savings with codec savings.\n- If an optional section is unavailable, say which source measurement is missing. No metric is substituted.\n",
        "\n## Glossary\n\n",
        "| Term | Meaning and caution |\n|---|---|\n",
        "| Compression ratio | Raw bytes / encoded bytes. Above 1 means savings. Aggregate ratio is Σraw/Σencoded, never mean block ratio. |\n",
        "| Encoded size | Bytes required by the stated canonical or serialized size basis. Metadata and alignment count. |\n",
        "| Metadata overhead | Mode/prefix, base-selector, and alignment bits in canonical accounting. The local serialization wrapper is separate. |\n",
        "| P95 / P99 / P99.9 | Descriptive percentiles of a measured distribution. Not universal upper bounds. Small populations have limited tail resolution. |\n",
        "| MAX | Largest observed value. 100% empirical capacity equals the observed maximum, not an unseen-input guarantee. |\n",
        "| CDF | Fraction of blocks with encoded size ≤ a given capacity. The step curve counts each block equally. |\n",
        "| Capacity threshold | Chosen physical encoded byte budget. Fit probability and represented raw-byte coverage are different measures when block lengths differ. |\n",
        "| Codec expansion | Encoded bytes exceed raw bytes. Expansion factor = encoded/raw; net savings are allowed to be negative. |\n",
        "| Exact redundancy | Byte-identical rows verified after hash candidacy. A dedup dictionary/reference design has additional costs. |\n",
        "| Near redundancy | Similarity under the recorded row-pair candidate rule; this experiment samples adjacent pairs. Does not establish numerical approximation quality. |\n",
        "| Hamming distance | Number of differing bits (XOR bit counts). Normalized bit distance divides by the maximum row length in bits; unequal tail lengths count unmatched bits. |\n",
        "| Spatial clustering | Consecutive fit/nonfit runs in serialized tensor order. Tensor/sample boundaries reset runs; physical placement was not measured. |\n",
        "| Activation stability | Variation in encoded size or source features at a fixed tensor/block location across observed inputs. Does not imply byte identity or future-input guarantees. |\n",
        "| Within-layer variance | Population variance of block encoded bytes inside one fixed layer/configuration (bytes²); std is its square root (bytes). |\n",
        "| FPC pattern | One of eight three-bit word-prefix categories. Here 000 zero-run counts represent covered words; RAW blocks have no word-pattern counts. |\n",
        "| BDI mode | Selected block format: ZERO, repeated 8-byte value, six base/delta organizations, or RAW. Counts record selected modes, not rejected candidates. |\n",
        "| Byte entropy | Shannon entropy of byte values, 0–8 bits/byte. It is not a lower bound for this fixed codec on a finite block. |\n",
        "| Bit entropy | Binary entropy of the marginal one-bit fraction, 0–1 bit. It ignores bit positions and dependencies. |\n",
        "| Exact sparsity | Fraction of represented scalar values exactly zero. Unsupported if block bytes do not form whole values. |\n",
        "| Correlation | Linear association within a stated configuration. Constant features produce undefined r; association does not prove causation or predictive utility. |\n",
        "| Raw-byte coverage | Fraction of raw source bytes belonging to blocks that fit a threshold; denominator counts the blocks in that configuration. |\n",
        "| Potential bytes saved | Data-only hypothetical saving (for example exact deduplication). Does not include dictionary, references, or accelerator implementation costs. |\n"])
    (Path(output) / "HOW_TO_READ_AND_PRESENT_REPORT.md").write_text("\n".join(text), encoding="utf-8")
