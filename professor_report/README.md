# Professor report: validated follow-up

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

# Reproduce the validated experiments

Use the existing dependencies and Python 3.12 from the workspace root:

```powershell
$env:PYTHONPATH = (Resolve-Path .analysis_deps).Path
$env:PYTHONDONTWRITEBYTECODE = 1
$py = 'C:\Users\Pc\AppData\Local\Programs\Python\Python312\python.exe'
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
$env:NODE_PATH = 'C:\Users\Pc\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\node_modules'
$node = 'C:\Users\Pc\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\bin\node.exe'
& $node professor_report/export_pdf.cjs
& $node professor_report/verify_layout.cjs
$env:PYTHONPATH = ''
& 'C:\Users\Pc\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' professor_report/inspect_pdf.py
```

The exporter removes browser file-path/timestamp headers and uses custom page numbers.
Every final page must be visually reviewed, not only checked by text extraction.
Original report reproduction remains available in the versioned generator. Calling
generate_report.py alone regenerates the legacy report; validated_report.py performs
the explicit integration after verified follow-up measurements.
