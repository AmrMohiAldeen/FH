"""CLI for real Phase-1 reports or a strictly separated synthetic preview."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from .phase1_io import write_json
from .phase1_preview import DEFAULT_SEED, NOTICE, generate_preview


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["real", "preview"], required=True)
    p.add_argument("--input", type=Path, help="Completed Phase-1 directory; defaults to Results2/phase1 in real mode")
    p.add_argument("--output", type=Path, help="Report directory; defaults to input for real or Results2/phase1_preview for preview")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--activation-samples", type=int, default=6, help="Synthetic generator sample count only")
    p.add_argument("--tensor-bytes", type=int, default=1024, help="Synthetic nominal tensor byte count only")
    p.add_argument("--reuse-preview", action="store_true", help="Analyze existing labeled synthetic data instead of regenerating")
    p.add_argument("--size-basis", choices=["canonical", "serialized"], default="canonical")
    p.add_argument("--include-tails", action="store_true", help="Include unpadded partial blocks in primary compression analyses")
    p.add_argument("--memory-limit", default="1GB", help="DuckDB memory budget; larger runs spill in the output directory")
    p.add_argument("--models", help="Optional comma-separated primary compression model filter")
    p.add_argument("--roles", help="Optional primary data_role filter, e.g. weight,activation_output")
    p.add_argument("--representations", help="Optional primary representation filter")
    p.add_argument("--block-sizes", help="Optional primary logical widths, e.g. 16,64,256")
    p.add_argument("--codecs", help="Optional primary codec filter; pairing requires both codecs")
    p.add_argument("--capacity-thresholds", default="1,2,4,8,16,32,64,128,256,512,1024")
    return p


def run(args):
    from .phase1_analysis import Analysis
    from .phase1_figures import make_figures
    from .phase1_report import render_reports
    from .phase1_report_v2 import render_compact_report
    synthetic = args.mode == "preview"
    output = (args.output or (Path("Results2/phase1_preview") if synthetic else args.input or Path("Results2/phase1"))).resolve()
    input_dir = (args.input or (output if synthetic else Path("Results2/phase1"))).resolve()
    if synthetic:
        if "phase1" in {part.lower() for part in output.parts + input_dir.parts} or (output / "raw").exists():
            raise ValueError("Preview must never write into real Phase-1 directories")
        if args.input and not args.reuse_preview and input_dir != output:
            raise ValueError("Use --reuse-preview for an existing synthetic input directory")
        if not args.reuse_preview:
            print(NOTICE, flush=True)
            generate_preview(output, args.seed, args.activation_samples, args.tensor_bytes)
            input_dir = output
    elif args.reuse_preview:
        raise ValueError("--reuse-preview applies only to preview mode")
    # Validate provenance before writing any reports or plots into an existing destination.
    target_manifest = output / "experiment_manifest.json"
    if target_manifest.exists():
        current = json.loads(target_manifest.read_text(encoding="utf-8"))
        if bool(current.get("synthetic", False) or current.get("data_origin") == "synthetic") != synthetic:
            raise ValueError("Report destination belongs to another provenance mode")
    input_manifest = input_dir / "experiment_manifest.json"
    if not input_manifest.exists():
        raise ValueError(f"Missing completed experiment manifest: {input_manifest}")
    manifest = json.loads(input_manifest.read_text(encoding="utf-8"))
    if bool(manifest.get("synthetic", False) or manifest.get("data_origin") == "synthetic") != synthetic:
        raise ValueError("Requested reporting mode disagrees with input provenance")
    thresholds = [int(value) for value in args.capacity_thresholds.split(",")]
    if not thresholds or min(thresholds) <= 0:
        raise ValueError("Capacity thresholds must be positive integer bytes")
    filters = {}
    for argument, column in [("models", "model"), ("roles", "data_role"), ("representations", "representation"),
                             ("block_sizes", "logical_block_bytes"), ("codecs", "codec")]:
        value = getattr(args, argument)
        if value:
            filters[column] = [item.strip() for item in value.split(",") if item.strip()]
    output.mkdir(parents=True, exist_ok=True)
    # Temporary database and spills stay below the approved output directory and are closed before cleanup.
    with tempfile.TemporaryDirectory(prefix=".report_work_", dir=output) as work:
        analysis = Analysis(input_dir, work, synthetic=synthetic, size_basis=args.size_basis,
                            include_tails=args.include_tails, memory_limit=args.memory_limit,
                            filters=filters, capacity_thresholds=thresholds)
        try:
            print("Computing exhaustive Phase-1 summary tables...", flush=True)
            analysis.compute()
            names = analysis.export(output / "summaries")
            print("Rendering figures and portable HTML reports...", flush=True)
            figures, focus = make_figures(analysis, output / "plots")
            render_reports(analysis, figures, focus, output, names)
            if output != input_dir:
                write_json(output / "experiment_manifest.json", manifest)
            provenance = dict(data_origin="synthetic" if synthetic else "experimental", synthetic=synthetic,
                report_notice=NOTICE if synthetic else "Experimental Phase-1 measurements", input_directory=str(input_dir),
                seed=manifest.get("seed") if synthetic else None, size_basis=args.size_basis,
                primary_population="all blocks including unpadded tails" if args.include_tails else "is_tail=false",
                primary_filters=filters, auxiliary_population="original redundancy/near rows and scopes; not filtered by primary compression flags",
                aggregate_ratio="sum(raw_bytes)/sum(encoded_bytes)", descriptive_quantiles="continuous linear interpolation",
                capacity_quantiles="discrete empirical quantiles", std_variance="population ddof=0",
                capacity_thresholds=thresholds, figure_focus={k: v for k, v in focus.items() if k != "filter"},
                warnings=analysis.warnings, summary_files=[f"summaries/{n}.csv" for n in names + ["experiment_matrix"]],
                expected_normalized_files=["tensor_sources.parquet", "source_blocks.parquet", "block_results.parquet", "activation_block_results.parquet"],
                optional_files=["redundancy_results.parquet", "near_redundancy_results.parquet"],
                not_emitted_by_phase1=["per-FPC-pattern encoded byte savings", "exhaustive all-pairs near neighbors", "hardware/access-trace/accuracy/performance metrics"],
                auxiliary_limitations=["redundancy scopes overlap", "activation layer/model dedup scopes may pool inputs",
                    "near pairs use adjacent deterministic sampling", "partial-value structural metrics are NULL",
                    "selected BDI modes do not record rejected candidates", "encoded streams are checked but not persisted"])
            write_json(output / "analysis_manifest.json", provenance)
            render_compact_report(output)
        finally:
            analysis.close()
    print(f"Reports ready: {output}", flush=True)
    return 0


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        return run(args)
    except (ValueError, FileNotFoundError) as exc:
        p.exit(2, f"Reporting input error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
