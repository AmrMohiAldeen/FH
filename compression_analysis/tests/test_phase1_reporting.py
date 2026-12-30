"""Analytical fixtures test definitions, pairing, runs, and provenance boundaries."""
from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np

from compression_analysis.phase1_analysis import Analysis, FEATURES, PERCENTILES
from compression_analysis.phase1_io import block_schema, source_block_schema, source_schema
from compression_analysis.phase1_preview import generate_preview


def fixture(root, synthetic=False, missing_features=False):
    raw = root / ("synthetic_raw" if synthetic else "raw")
    raw.mkdir()
    sources = []
    for source_id, role, sample in [(0, "weight", None), (1, "activation_output", 0), (2, "activation_output", 1)]:
        sources.append(dict(source_id=source_id, model="fixture", layer_index=0, layer_name="conv", layer_type="Conv2d",
                            tensor_name="weight" if source_id == 0 else "output:0:0", tensor_shape="[8]",
                            data_role=role, representation="int8", sample_id=sample, source_bytes=bytes(34 if source_id == 0 else 16)))
    pq.write_table(pa.Table.from_pylist(sources, schema=source_schema()), raw / "tensor_sources.parquet")
    blocks, weights, activations = [], [], []
    specifications = [(0, 0, [1, 2, 8, 9], [2, 2, 8, 10]),
                      (1, 4, [1, 8], [2, 8]), (2, 6, [5, 8], [6, 8])]
    for source_id, start, fpc, bdi in specifications:
        for index, (fsize, bsize) in enumerate(zip(fpc, bdi)):
            block_id = start + index
            blocks.append(dict(block_id=block_id, source_id=source_id, logical_block_bytes=8, block_index=index,
                source_byte_offset=index * 8, actual_source_bytes=8, is_tail=False,
                byte_entropy=float(index), exact_zero_percentage=50.0, bit_entropy=.5, unique_value_count=4,
                dynamic_range=10., fraction_signed_4bit=.9, delta_mean_abs=1., repeated_byte_fraction=.5))
            target = weights if source_id == 0 else activations
            for codec, size in [("fpc", fsize), ("bdi", bsize)]:
                target.append(dict(block_id=block_id, codec=codec, selected_mode="raw", canonical_codec_bytes=size,
                    total_encoded_bytes=size + 6, metadata_bits=8, serialization_wrapper_bits=48,
                    round_trip_status=True, compression_ratio=999., bytes_saved=999,
                    **{f"pattern_{i:03b}_count": 0 for i in range(8)}))
    blocks.append(dict(block_id=8, source_id=0, logical_block_bytes=8, block_index=4, source_byte_offset=32, actual_source_bytes=2, is_tail=True))
    weights.extend(dict(block_id=8, codec=c, selected_mode="raw", canonical_codec_bytes=3,total_encoded_bytes=9,round_trip_status=True) for c in ["fpc", "bdi"])
    schema = source_block_schema()
    if missing_features:
        schema = pa.schema([field for field in schema if field.name not in FEATURES])
    pq.write_table(pa.Table.from_pylist(blocks, schema=schema), raw / "source_blocks.parquet")
    for filename, records in [("block_results", weights), ("activation_block_results", activations)]:
        pq.write_table(pa.Table.from_pylist(records, schema=block_schema()), raw / f"{filename}.parquet")
    (root / "experiment_manifest.json").write_text(json.dumps(dict(status="complete", synthetic=synthetic)))


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        fixture(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def analysis(self, **kwargs):
        a = Analysis(self.root, self.root, memory_limit="256MB", **kwargs)
        self.addCleanup(a.close)
        a.compute()
        return a

    def test_weighted_ratio_accounting_quantiles_and_tail(self):
        a = self.analysis()
        row = a.frame("SELECT * FROM model_summary WHERE data_role='weight' AND codec='fpc'").iloc[0]
        self.assertAlmostEqual(row.aggregate_compression_ratio, 32 / 20)
        self.assertEqual(row.net_bytes_saved, 12)
        self.assertEqual(row.fraction_smaller, .5)
        self.assertEqual(row.fraction_equal, .25)
        self.assertEqual(row.fraction_larger, .25)
        self.assertEqual(row.encoded_bytes_MIN, 1)
        self.assertEqual(row.encoded_bytes_MAX, 9)
        self.assertEqual(row.total_encoded_bytes_MAX, 15)
        self.assertAlmostEqual(row.compression_ratio_mean, (8 + 4 + 1 + 8 / 9) / 4)
        self.assertAlmostEqual(row.encoded_bytes_P99, 8.97)
        self.assertEqual(a.db.execute("SELECT capacity_75_bytes,capacity_99_bytes,capacity_100_bytes FROM capacity_percentiles WHERE data_role='weight' AND codec='fpc'").fetchone(), (8, 9, 9))
        threshold = a.db.execute("SELECT fraction_blocks_encoded_le_T,fraction_raw_bytes_represented_by_those_blocks FROM threshold_fit_summary WHERE data_role='weight' AND codec='fpc' AND threshold_kind='fraction_logical_raw' AND threshold_value=.5").fetchone()
        self.assertEqual(threshold, (.5, .5))
        worst = a.db.execute("SELECT block_index FROM worst_blocks WHERE data_role='weight' AND codec='fpc' AND worst_case='largest_encoded'").fetchone()[0]
        self.assertEqual(worst, 3)

    def test_codec_pairing_runs_and_activation_positions(self):
        a = self.analysis()
        row = a.db.execute("SELECT fraction_FPC_smaller,fraction_BDI_smaller,fraction_tied FROM codec_comparison WHERE data_role='weight'").fetchone()
        self.assertEqual(row, (.5, 0., .5))
        runs = a.db.execute("SELECT fits,run_count,largest_run,fit_nonfit_transitions FROM spatial_clustering_summary WHERE source_id=0 AND codec='fpc' AND threshold_fraction=.5 ORDER BY fits").fetchall()
        self.assertEqual(runs, [(False, 1, 2, 1), (True, 1, 2, 0)])
        row = a.db.execute("SELECT sample_count,encoded_bytes_mean,encoded_bytes_std,probability_fit_50pct FROM activation_stability WHERE codec='fpc' AND block_index=0").fetchone()
        self.assertEqual(row, (2, 3., 2., .5))
        self.assertEqual(a.db.execute("SELECT encoded_bytes_std FROM activation_stability WHERE codec='fpc' AND block_index=1").fetchone()[0], 0.)

    def test_serialized_basis_is_consistent(self):
        a = self.analysis(size_basis="serialized")
        row = a.db.execute("SELECT aggregate_compression_ratio,net_bytes_saved FROM model_summary WHERE data_role='weight' AND codec='fpc'").fetchone()
        self.assertAlmostEqual(row[0], 32 / 44)
        self.assertEqual(row[1], -12)

    def test_tail_raw_byte_coverage_differs_from_block_coverage(self):
        a = self.analysis(include_tails=True)
        row = a.db.execute("SELECT fraction_blocks_encoded_le_T,fraction_raw_bytes_represented_by_those_blocks FROM threshold_fit_summary WHERE data_role='weight' AND codec='fpc' AND threshold_kind='absolute_bytes' AND threshold_value=4").fetchone()
        self.assertAlmostEqual(row[0], 3 / 5)
        self.assertAlmostEqual(row[1], 18 / 34)

    def test_frequency_quantiles_match_numpy_for_every_metric(self):
        a = self.analysis(include_tails=True)
        row = a.frame("SELECT * FROM model_summary WHERE data_role='weight' AND codec='fpc'").iloc[0]
        metrics = dict(encoded_bytes=[1,2,8,9,3], total_encoded_bytes=[7,8,14,15,9],
                       compression_ratio=[8,4,1,8/9,2/3], bytes_saved=[7,6,0,-1,-1])
        for metric, values in metrics.items():
            for name, p in PERCENTILES:
                self.assertAlmostEqual(row[f'{metric}_{name}'], np.quantile(values, p), places=10)
            self.assertAlmostEqual(row[f'{metric}_mean'], np.mean(values), places=10)
            self.assertAlmostEqual(row[f'{metric}_std'], np.std(values, ddof=0), places=10)

    def test_missing_metrics_remain_unavailable(self):
        with tempfile.TemporaryDirectory() as other:
            root = Path(other)
            fixture(root, missing_features=True)
            a = Analysis(root, root)
            try:
                a.compute()
                self.assertEqual(a.db.execute("SELECT count(*) FROM correlation_summary").fetchone()[0], 0)
                self.assertGreaterEqual(len(a.warnings), len(FEATURES))
                self.assertEqual(a.db.execute("SELECT count(*) FROM redundancy_summary").fetchone()[0], 0)
            finally:
                a.close()

    def test_duplicate_and_broken_join_keys_are_rejected(self):
        path = self.root / 'raw' / 'block_results.parquet'
        original = pq.read_table(path)
        pq.write_table(pa.concat_tables([original, original.slice(0, 1)]), path)
        work = self.root / 'work_duplicate'
        work.mkdir()
        with self.assertRaisesRegex(ValueError, 'Duplicate codec'):
            Analysis(self.root, work)
        rows = original.to_pylist()
        rows[0]['block_id'] = 999
        pq.write_table(pa.Table.from_pylist(rows, schema=original.schema), path)
        work = self.root / 'work_foreign_key'
        work.mkdir()
        with self.assertRaisesRegex(ValueError, 'foreign keys'):
            Analysis(self.root, work)

    def test_labeled_synthetic_rows_cannot_be_reported_as_real(self):
        path = self.root / 'raw' / 'tensor_sources.parquet'
        table = pq.read_table(path)
        table = table.append_column('data_origin', pa.array(['synthetic'] * len(table)))
        pq.write_table(table, path)
        with self.assertRaisesRegex(ValueError, 'provenance'):
            Analysis(self.root, self.root)

    def test_provenance_and_generator_separation_guards(self):
        with self.assertRaisesRegex(ValueError, "provenance"):
            Analysis(self.root, self.root, synthetic=True)
        with self.assertRaisesRegex(ValueError, "real Phase-1"):
            generate_preview(self.root)
        with self.assertRaisesRegex(ValueError, "separate"):
            generate_preview(self.root / "phase1")
        with self.assertRaisesRegex(ValueError, "separate"):
            generate_preview(self.root / "phase1" / "raw" / "nested_preview")
        manifest = self.root / "experiment_manifest.json"
        manifest.write_text(json.dumps(dict(status="incomplete")))
        with self.assertRaisesRegex(ValueError, "not complete"):
            Analysis(self.root, self.root)


if __name__ == "__main__":
    unittest.main()
