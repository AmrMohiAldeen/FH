"""Disk-backed, exhaustive Phase-1 statistics over normalized Parquet.

DuckDB scans Parquet directly and spills to disk; source tensor byte blobs are
never selected into the reporting join. Plots may sample, summary CSVs do not.
"""
from __future__ import annotations

import json
from pathlib import Path

from .phase1_preview import NOTICE

CONFIG = ["model", "data_role", "representation", "codec", "logical_block_bytes"]
LAYER = ["model", "layer_index", "layer_name", "layer_type", "data_role", "representation", "codec", "logical_block_bytes"]
PERCENTILES = [("P1", .01), ("P5", .05), ("P10", .10), ("P25", .25), ("P50", .5),
               ("P75", .75), ("P90", .90), ("P95", .95), ("P99", .99), ("P99_9", .999)]
FEATURES = ["exact_zero_percentage", "byte_entropy", "bit_entropy", "unique_value_count",
            "dynamic_range", "fraction_signed_4bit", "fraction_signed_8bit", "fraction_signed_16bit",
            "delta_mean_abs", "fraction_delta_fits_int8", "repeated_byte_fraction", "repeated_32bit_fraction"]


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def columns(connection, name):
    return {row[0] for row in connection.execute(f"DESCRIBE {name}").fetchall()}


def stats(metric, prefix=None, discrete=False):
    prefix = prefix or metric
    quantile = "quantile_disc" if discrete else "quantile_cont"
    return ", ".join([f"min({metric}) AS {prefix}_MIN"] +
        [f"{quantile}({metric}, {p}) AS {prefix}_{name}" for name, p in PERCENTILES] +
        [f"max({metric}) AS {prefix}_MAX", f"avg({metric}) AS {prefix}_mean",
         f"stddev_pop({metric}) AS {prefix}_std"])


class Analysis:
    def __init__(self, input_dir, work_dir, *, synthetic=False, size_basis="canonical", include_tails=False,
                 memory_limit="1GB", filters=None, capacity_thresholds=None):
        self.db = None
        try:
            self._initialize(input_dir, work_dir, synthetic=synthetic, size_basis=size_basis, include_tails=include_tails,
                             memory_limit=memory_limit, filters=filters, capacity_thresholds=capacity_thresholds)
        except BaseException:
            self.close()
            raise

    def _initialize(self, input_dir, work_dir, *, synthetic, size_basis, include_tails, memory_limit, filters, capacity_thresholds):
        import duckdb
        self.root = Path(input_dir).resolve()
        self.synthetic = synthetic
        self.size_basis = size_basis
        self.include_tails = include_tails
        self.warnings = []
        self.manifest = json.loads((self.root / "experiment_manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("status") != "complete":
            raise ValueError("Experiment manifest is not complete; finish/repair the run before reporting")
        marked = self.manifest.get("synthetic", False) or self.manifest.get("data_origin") == "synthetic"
        if bool(marked) != bool(synthetic):
            raise ValueError("Data provenance does not match requested mode; synthetic data cannot be reported as real")
        self.db = duckdb.connect(str(Path(work_dir) / "analysis.duckdb"))
        self.db.execute(f"SET memory_limit={literal(memory_limit)}")
        self.db.execute(f"SET temp_directory={literal(Path(work_dir) / 'spill')}")
        self.db.execute("SET threads=4")
        self.db.execute("SET enable_progress_bar=false")
        self.db.execute("SET preserve_insertion_order=false")
        self.raw = self.root / ("synthetic_raw" if synthetic else "raw")
        for name in ("tensor_sources", "source_blocks"):
            if not (self.raw / f"{name}.parquet").exists():
                raise ValueError(f"Normalized Phase-1 input requires {name}.parquet")
            self.db.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet({literal(self.raw / (name + '.parquet'))})")
        codec_paths = [str(p) for p in [self.raw / "block_results.parquet", self.raw / "activation_block_results.parquet"] if p.exists()]
        if not codec_paths:
            raise ValueError("No codec results found")
        paths = "[" + ",".join(literal(p) for p in codec_paths) + "]"
        self.db.execute(f"CREATE VIEW codec_raw AS SELECT * FROM read_parquet({paths}, union_by_name=true)")
        for table, key in [("tensor_sources", "source_id"), ("source_blocks", "block_id")]:
            if self.db.execute(f"SELECT count(*) - count(DISTINCT {key}) FROM {table}").fetchone()[0]:
                raise ValueError(f"Duplicate {key} in {table}")
        if self.db.execute("SELECT count(*) FROM (SELECT block_id,codec FROM codec_raw GROUP BY ALL HAVING count(*) > 1)").fetchone()[0]:
            raise ValueError("Duplicate codec observations for one block")
        if self.db.execute("SELECT count(*) FROM codec_raw c LEFT JOIN source_blocks b USING(block_id) LEFT JOIN tensor_sources s USING(source_id) WHERE b.block_id IS NULL OR s.source_id IS NULL").fetchone()[0]:
            raise ValueError("Broken source/codec foreign keys")
        if self.db.execute("SELECT count(*) FROM source_blocks b LEFT JOIN tensor_sources s USING(source_id) WHERE s.source_id IS NULL").fetchone()[0]:
            raise ValueError("Broken source-block foreign keys")
        cc, bc = columns(self.db, "codec_raw"), columns(self.db, "source_blocks")
        required = {"total_encoded_bytes", "codec", "block_id"}
        if required - cc:
            raise ValueError(f"Missing codec columns: {sorted(required - cc)}")
        encoded = "canonical_codec_bytes" if size_basis == "canonical" else "total_encoded_bytes"
        if encoded not in cc:
            raise ValueError(f"Size basis {size_basis} requires {encoded}")
        for name in FEATURES:
            if name not in bc:
                self.warnings.append(f"Structural metric {name} is absent; its analyses are unavailable.")
        extra = ",".join(f"NULL::DOUBLE AS {n}" for n in FEATURES if n not in bc)
        where = ["true" if include_tails else "NOT b.is_tail"]
        for name, values in (filters or {}).items():
            if values:
                table = "b" if name == "logical_block_bytes" else "c" if name == "codec" else "s"
                where.append(f"{table}.{name} IN ({','.join(literal(v) for v in values)})")
        self.db.execute(f"""CREATE VIEW blocks AS SELECT
            s.model,s.layer_index,s.layer_name,s.layer_type,s.tensor_name,s.data_role,s.representation,s.sample_id,
            b.* EXCLUDE(block_id), c.* EXCLUDE(compression_ratio,bytes_saved,percentage_saved),
            b.actual_source_bytes AS raw_bytes,c.{encoded} AS encoded_bytes,
            b.actual_source_bytes::DOUBLE/c.{encoded} AS compression_ratio,
            b.actual_source_bytes-c.{encoded} AS bytes_saved,
            100.0*(1-c.{encoded}::DOUBLE/b.actual_source_bytes) AS percentage_saved,
            c.{encoded}::DOUBLE/b.actual_source_bytes AS expansion_factor
            {',' + extra if extra else ''}
            FROM codec_raw c JOIN source_blocks b USING(block_id) JOIN tensor_sources s USING(source_id)
            WHERE {' AND '.join(where)}""")
        if not self.db.execute("SELECT count(*) FROM blocks").fetchone()[0]:
            raise ValueError("No blocks remain after filters")
        if self.db.execute("SELECT count(*) FROM blocks WHERE raw_bytes<=0 OR encoded_bytes<=0 OR total_encoded_bytes<=0 OR raw_bytes IS NULL OR encoded_bytes IS NULL").fetchone()[0]:
            raise ValueError("Nonpositive or missing byte accounting")
        if "round_trip_status" in cc and self.db.execute("SELECT count(*) FROM blocks WHERE round_trip_status IS NOT TRUE").fetchone()[0]:
            raise ValueError("Codec rows contain failed/unverified round trips")
        # Check row-level labels as well as the manifest.
        for name in ("codec_raw", "source_blocks", "tensor_sources"):
            if "data_origin" in columns(self.db, name):
                origins = {r[0] for r in self.db.execute(f"SELECT DISTINCT data_origin FROM {name}").fetchall()}
                if origins != ({"synthetic"} if synthetic else {"experimental"}):
                    raise ValueError(f"Unexpected/mixed data provenance in {name}: {origins}")
        self.capacity_thresholds = capacity_thresholds or [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]

    def frame(self, query):
        return self.db.execute(query).fetchdf()

    def table(self, name, query):
        self.db.execute(f"CREATE TABLE {name} AS {query}")

    def _distributions(self):
        # Encoded byte sizes have a small discrete domain. Retain frequencies,
        # rather than millions of values in holistic quantile aggregate states.
        metrics = ['encoded_bytes', 'total_encoded_bytes', 'compression_ratio', 'bytes_saved']
        self.table('metric_histogram', f"""SELECT {','.join(LAYER)},metric,value,count(*) AS frequency
            FROM blocks CROSS JOIN LATERAL (VALUES {','.join(f"('{m}',{m}::DOUBLE)" for m in metrics)}) v(metric,value)
            GROUP BY ALL""")
        parts = []
        for level, keys in [('model', CONFIG), ('layer', LAYER), ('layer_type', ['model','layer_type',*CONFIG[1:]])]:
            projected = ','.join(k if k in keys else f'NULL AS {k}' for k in LAYER)
            parts.append(f"SELECT '{level}' AS analysis_level,{projected},metric,value,sum(frequency) AS frequency FROM metric_histogram GROUP BY ALL")
        partitions = ','.join(['analysis_level', *LAYER, 'metric'])
        self.table('histogram_levels', ' UNION ALL '.join(parts))
        self.table('histogram_ordered', f"""SELECT *,
            sum(frequency) OVER(PARTITION BY {partitions} ORDER BY value ROWS UNBOUNDED PRECEDING) AS stop_rank,
            sum(frequency) OVER(PARTITION BY {partitions}) AS population
            FROM histogram_levels""")
        # Ranks are zero-based intervals [stop-frequency,stop). This reproduces
        # NumPy/DuckDB linear quantiles exactly, including repeated values.
        quantiles = []
        for name, p in PERCENTILES:
            low_rank = f'floor({p}*(population-1))'
            high_rank = f'ceil({p}*(population-1))'
            low = f'max(CASE WHEN stop_rank-frequency<={low_rank} AND stop_rank>{low_rank} THEN value END)'
            high = f'max(CASE WHEN stop_rank-frequency<={high_rank} AND stop_rank>{high_rank} THEN value END)'
            fraction = f'({p}*(max(population)-1)-floor({p}*(max(population)-1)))'
            quantiles.append(f'{low}+({high}-{low})*{fraction} AS {name}')
        self.table('distribution_cells', f"""SELECT {partitions},max(population) AS block_count,
            min(value) AS MIN,max(value) AS MAX,sum(value*frequency)/max(population) AS mean,
            sqrt(greatest(0.0,sum(value*value*frequency)/max(population)-pow(sum(value*frequency)/max(population),2))) AS std,
            {','.join(quantiles)} FROM histogram_ordered GROUP BY {partitions}""")
        fields = ['MIN', *[name for name,_ in PERCENTILES], 'MAX', 'mean', 'std']
        pivot = ','.join(f"max({field}) FILTER(WHERE metric='{metric}') AS {metric}_{field}" for metric in metrics for field in fields)
        self.table('block_distribution_summary', f"SELECT analysis_level,{','.join(LAYER)},{pivot},max(block_count) AS block_count FROM distribution_cells GROUP BY ALL")

    def compute(self):
        self._distributions()
        accounting = """count(*) AS block_count, sum(raw_bytes) AS raw_bytes, sum(encoded_bytes) AS encoded_bytes,
            sum(raw_bytes)::DOUBLE/sum(encoded_bytes) AS aggregate_compression_ratio,
            sum(bytes_saved) AS net_bytes_saved,100.0*sum(bytes_saved)/sum(raw_bytes) AS net_percentage_saved,
            avg((encoded_bytes<raw_bytes)::INT) AS fraction_smaller,
            avg((encoded_bytes=raw_bytes)::INT) AS fraction_equal,
            avg((encoded_bytes>raw_bytes)::INT) AS fraction_larger,
            quantile_cont(expansion_factor,.95) AS expansion_P95,
            quantile_cont(expansion_factor,.99) AS expansion_P99,max(expansion_factor) AS expansion_MAX,
            avg((encoded_bytes<=raw_bytes*.25)::INT) AS fraction_fit_25pct_raw,
            avg((encoded_bytes<=raw_bytes*.50)::INT) AS fraction_fit_50pct_raw,
            avg((encoded_bytes<=raw_bytes*.75)::INT) AS fraction_fit_75pct_raw,
            avg((encoded_bytes<=raw_bytes)::INT) AS fraction_fit_100pct_raw,
            var_pop(encoded_bytes) AS within_group_variance"""
        bc = columns(self.db, "blocks")
        accounting += (", sum(metadata_bits)/8.0 AS metadata_bytes, sum(metadata_bits)/(8.0*sum(raw_bytes)) AS metadata_fraction_raw"
                       if "metadata_bits" in bc else ", NULL::DOUBLE AS metadata_bytes,NULL::DOUBLE AS metadata_fraction_raw")
        accounting += (", sum(serialization_wrapper_bits)/8.0 AS serialization_wrapper_bytes"
                       if "serialization_wrapper_bits" in bc else ", NULL::DOUBLE AS serialization_wrapper_bytes")
        for name, keys in [("model_summary", CONFIG), ("layer_summary", LAYER),
                           ("layer_type_summary", ["model", "layer_type", *CONFIG[1:]])]:
            level = {'model_summary':'model','layer_summary':'layer','layer_type_summary':'layer_type'}[name]
            excluded = ','.join(['analysis_level',*LAYER,'block_count'])
            self.table(name, f"SELECT a.*,d.* EXCLUDE({excluded}) FROM (SELECT {','.join(keys)},{accounting} FROM blocks GROUP BY {','.join(keys)}) a JOIN block_distribution_summary d USING({','.join(keys)}) WHERE d.analysis_level='{level}'")
        identity = ",".join(LAYER + ["tensor_name", "sample_id", "block_id", "block_index", "source_byte_offset", "is_tail", "raw_bytes", "encoded_bytes", "total_encoded_bytes", "compression_ratio"])
        self.table("worst_blocks", " UNION ALL ".join(
            f"SELECT {literal(label)} AS worst_case,{identity} FROM blocks QUALIFY row_number() OVER(PARTITION BY {','.join(LAYER)} ORDER BY {order},block_id)=1"
            for label, order in [("largest_encoded", "encoded_bytes DESC"), ("worst_ratio", "compression_ratio ASC")]))
        self.table("capacity_percentiles", f"SELECT {','.join(LAYER)},max(population) AS block_count," +
                   ",".join(f"min(value) FILTER(WHERE stop_rank>=ceil({p}*population))::BIGINT AS capacity_{name}_bytes" for name, p in
                            [("50", .5), ("75", .75), ("90", .9), ("95", .95), ("99", .99), ("99_9", .999), ("100", 1)]) +
                   f" FROM histogram_ordered WHERE analysis_level='layer' AND metric='encoded_bytes' GROUP BY {','.join(LAYER)}")
        self.table("threshold_fit_summary", f"""WITH thresholds AS (
            SELECT 'fraction_logical_raw' AS threshold_kind,r AS threshold_value FROM (VALUES (.25),(.5),(.75),(1.0)) t(r)
            UNION ALL SELECT 'absolute_bytes',r FROM (VALUES {','.join(f'({v})' for v in self.capacity_thresholds)}) t(r))
            SELECT {','.join('b.' + k for k in LAYER)},threshold_kind,threshold_value,
            CASE WHEN threshold_kind='absolute_bytes' THEN threshold_value ELSE threshold_value*logical_block_bytes END AS threshold_bytes,
            count(*) AS block_count,avg((encoded_bytes<=CASE WHEN threshold_kind='absolute_bytes' THEN threshold_value ELSE threshold_value*logical_block_bytes END)::INT) AS fraction_blocks_encoded_le_T,
            sum(CASE WHEN encoded_bytes<=CASE WHEN threshold_kind='absolute_bytes' THEN threshold_value ELSE threshold_value*logical_block_bytes END THEN raw_bytes ELSE 0 END)::DOUBLE/sum(raw_bytes) AS fraction_raw_bytes_represented_by_those_blocks
            FROM blocks b CROSS JOIN thresholds GROUP BY ALL""")
        pairkeys = [k for k in LAYER if k != "codec"]
        self.table("codec_pairs", "SELECT f.* EXCLUDE(codec),b.encoded_bytes-f.encoded_bytes AS bdi_minus_fpc_bytes FROM blocks f JOIN blocks b ON f.block_id=b.block_id AND b.codec='bdi' WHERE f.codec='fpc'")
        self.table("codec_comparison", f"""SELECT {','.join(pairkeys)},count(*) AS paired_blocks,
            avg((bdi_minus_fpc_bytes>0)::INT) AS fraction_FPC_smaller,
            avg((bdi_minus_fpc_bytes<0)::INT) AS fraction_BDI_smaller,
            avg((bdi_minus_fpc_bytes=0)::INT) AS fraction_tied,{stats('bdi_minus_fpc_bytes')}
            FROM codec_pairs GROUP BY {','.join(pairkeys)}""")
        n = self.db.execute("SELECT count(*) FROM blocks").fetchone()[0]
        pairs = self.db.execute("SELECT count(*) FROM codec_pairs").fetchone()[0]
        if pairs * 2 != n:
            self.warnings.append("Some blocks lack one codec; FPC/BDI comparison uses matched block IDs only.")
        self._modes(bc)
        self._auxiliary()
        self._spatial()
        self._activation()
        queries = []
        for feature in FEATURES:
            valid = f"isfinite({feature}) AND isfinite(expansion_factor) AND isfinite(compression_ratio)"
            queries.append(f"""SELECT {','.join(LAYER)},{literal(feature)} AS feature,count(*) AS valid_blocks,
                CASE WHEN count(*)>=3 THEN corr({feature},expansion_factor) END AS pearson_encoded_fraction_raw,
                CASE WHEN count(*)>=3 THEN corr({feature},compression_ratio) END AS pearson_compression_ratio
                FROM blocks WHERE {valid} GROUP BY {','.join(LAYER)}""")
        self.table("correlation_summary", " UNION ALL ".join(queries))

    def _modes(self, bc):
        selects = []
        mapping = "CASE selected_mode WHEN 'zero' THEN 'ZERO' WHEN 'repeat_8byte' THEN 'REPEATED_VALUE' ELSE upper(selected_mode) END"
        if "selected_mode" in bc:
            selects.append(f"SELECT {','.join(LAYER)},{mapping} AS mode,'blocks' AS counting_unit,count(*) AS mode_count,sum(bytes_saved) AS mode_net_bytes_saved FROM blocks WHERE codec='bdi' GROUP BY ALL")
            # RAW is a separate denominator, never a fictitious ninth word prefix.
            selects.append(f"SELECT {','.join(LAYER)},upper(selected_mode) AS mode,'blocks' AS counting_unit,count(*) AS mode_count,sum(bytes_saved) AS mode_net_bytes_saved FROM blocks WHERE codec='fpc' GROUP BY ALL")
        for i in range(8):
            name = f"pattern_{i:03b}_count"
            if name in bc:
                selects.append(f"SELECT {','.join(LAYER)},'{i:03b}' AS mode,'compressed_words' AS counting_unit,sum({name}) AS mode_count,NULL::HUGEINT AS mode_net_bytes_saved FROM blocks WHERE codec='fpc' GROUP BY {','.join(LAYER)}")
        if selects:
            self.table("codec_mode_summary", "SELECT *,mode_count::DOUBLE/sum(mode_count) OVER(PARTITION BY " +
                       ",".join(LAYER + ["counting_unit"]) + ") AS mode_fraction FROM (" + " UNION ALL ".join(selects) + ")")
        else:
            self.warnings.append("Codec mode fields unavailable.")
            self.table("codec_mode_summary", "SELECT NULL::VARCHAR AS mode WHERE false")

    def _auxiliary(self):
        for name in ["redundancy_results", "near_redundancy_results"]:
            path = self.raw / f"{name}.parquet"
            if path.exists():
                self.db.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet({literal(path)})")
                if "data_origin" in columns(self.db, name):
                    origins = {r[0] for r in self.db.execute(f"SELECT DISTINCT data_origin FROM {name}").fetchall()}
                    if origins and origins != ({"synthetic"} if self.synthetic else {"experimental"}):
                        raise ValueError(f"Unexpected/mixed data provenance in {name}: {origins}")
            else:
                self.warnings.append(f"{name}.parquet unavailable; section has no measured data.")
        if "redundancy_results" not in {r[0] for r in self.db.execute("SHOW TABLES").fetchall()}:
            self.table("redundancy_summary", "SELECT NULL::VARCHAR AS redundancy_scope WHERE false")
        else:
            # These scopes overlap. Keep original rows; do not add their savings.
            labels = sorted(columns(self.db, 'redundancy_results') & {'data_origin','preview_notice'})
            self.table("redundancy_summary", f"SELECT * EXCLUDE({','.join(labels)}) FROM redundancy_results" if labels else "SELECT * FROM redundancy_results")
        if "near_redundancy_results" not in {r[0] for r in self.db.execute("SHOW TABLES").fetchall()}:
            self.table("near_redundancy_summary", "SELECT NULL::VARCHAR AS difference_bin WHERE false")
        else:
            keys = ["model", "layer_index", "layer_name", "data_role", "representation", "row_width_bytes", "comparison_method"]
            binning = "CASE WHEN differing_byte_count=0 THEN '00 Exact match' WHEN differing_byte_count=1 THEN '01 One byte' WHEN differing_byte_count<=4 THEN '02 2–4 bytes' WHEN differing_byte_count<=8 THEN '03 5–8 bytes' WHEN differing_byte_count<=16 THEN '04 9–16 bytes' WHEN differing_byte_count<=32 THEN '05 17–32 bytes' WHEN differing_byte_count<=64 THEN '06 33–64 bytes' ELSE '07 >64 bytes' END"
            self.table("near_redundancy_summary", f"SELECT {','.join(keys)},{binning} AS difference_bin,count(*) AS pair_count," +
                       ",".join(stats(m) for m in ["differing_byte_count", "bit_hamming_distance", "normalized_bit_hamming_distance"]) +
                       f" FROM near_redundancy_results GROUP BY ALL")

    def _spatial(self):
        keys = LAYER + ["source_id", "tensor_name", "sample_id", "threshold_fraction"]
        # Partition by source_id: adjacent layers, samples, or tensors never become one run.
        self.table("spatial_runs", """WITH classified AS (
            SELECT *,encoded_bytes<=logical_block_bytes*threshold_fraction AS fits,
                lag(encoded_bytes<=logical_block_bytes*threshold_fraction) OVER w AS prior_fit,
                lag(block_index) OVER w AS prior_index
            FROM blocks CROSS JOIN (VALUES (.25),(.5),(.75),(1.0)) t(threshold_fraction)
            WINDOW w AS (PARTITION BY source_id,codec,logical_block_bytes,threshold_fraction ORDER BY block_index)),
            numbered AS (SELECT *,sum(CASE WHEN prior_fit IS NULL OR fits!=prior_fit OR block_index!=prior_index+1 THEN 1 ELSE 0 END)
                OVER(PARTITION BY source_id,codec,logical_block_bytes,threshold_fraction ORDER BY block_index) AS run_id FROM classified)
            SELECT """ + ",".join(keys) + """,fits,run_id,count(*) AS run_length,
                sum((prior_fit IS NOT NULL AND fits!=prior_fit AND block_index=prior_index+1)::INT) AS transitions,
                sum((prior_index IS NOT NULL AND block_index!=prior_index+1)::INT) AS gaps
                FROM numbered GROUP BY ALL""")
        self.table("spatial_clustering_summary", f"""SELECT {','.join(keys)},fits,count(*) AS run_count,
            sum(run_length) AS blocks_in_runs,avg(run_length) AS mean_run_length,stddev_pop(run_length) AS std_run_length,
            quantile_cont(run_length,.5) AS P50_run_length,quantile_cont(run_length,.95) AS P95_run_length,
            quantile_cont(run_length,.99) AS P99_run_length,max(run_length) AS largest_run,
            sum(transitions) AS fit_nonfit_transitions,sum(gaps) AS gap_boundaries FROM spatial_runs GROUP BY ALL""")

    def _activation(self):
        keys = LAYER + ["tensor_name", "block_index", "source_byte_offset", "actual_source_bytes"]
        self.table("activation_stability", f"""SELECT {','.join(keys)},count(DISTINCT sample_id) AS sample_count,
            count(*) AS observation_count,{stats('encoded_bytes')},avg(exact_zero_percentage) AS mean_zero_percentage,
            stddev_pop(exact_zero_percentage) AS std_zero_percentage,count(exact_zero_percentage) AS zero_metric_observations,
            avg((encoded_bytes<=logical_block_bytes*.25)::INT) AS probability_fit_25pct,
            avg((encoded_bytes<=logical_block_bytes*.5)::INT) AS probability_fit_50pct,
            avg((encoded_bytes<=logical_block_bytes*.75)::INT) AS probability_fit_75pct,
            avg((encoded_bytes<=logical_block_bytes)::INT) AS probability_fit_100pct
            FROM blocks WHERE data_role LIKE 'activation%' AND sample_id IS NOT NULL GROUP BY ALL""")

    def export(self, output):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        names = ["model_summary", "layer_summary", "layer_type_summary", "block_distribution_summary", "worst_blocks",
                 "capacity_percentiles", "threshold_fit_summary", "redundancy_summary", "near_redundancy_summary",
                 "spatial_clustering_summary", "activation_stability", "codec_mode_summary", "codec_comparison", "correlation_summary"]
        origin = "synthetic" if self.synthetic else "experimental"
        for name in names:
            # Labels are first columns in every CSV, including a useful notice in empty CSV headers.
            notice = NOTICE if self.synthetic else "Experimental Phase-1 measurements"
            self.db.execute(f"""COPY (SELECT {literal(notice)} AS report_notice,{literal(origin)} AS data_origin,
                {literal(self.size_basis)} AS size_basis,* FROM {name}) TO {literal(output / (name + '.csv'))} (HEADER,DELIMITER ',')""")
        return names

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
