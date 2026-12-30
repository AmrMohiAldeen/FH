"""Priority 4: immutable, resumable physical weight-width sweeps.

Existing completed populations are referenced, never copied or recompressed.
New work commits independent bounded chunks, so a restart skips committed work.
Quantized source tensors/scales are materialized once and shared across widths.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from . import validated_codecs as vc
from . import validated_experiments as ve
from .accuracy_validation import quantized_weight
from .models import CHECKPOINT_ROOT, MODEL_SPECS, load_model, resolve_model_keys
from .quantization import represent_tensor
from .util import sha256_file
from . import width_native

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'Results3/weight_widths_20261019'
VERSION = 'weight-width-sweep-v1'
CHUNK_BYTES = 1024 * 1024  # multiple of every supported block width


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


@contextmanager
def sweep_lock(path):
    """OS-owned lock releases on crashes; a stale PID cannot block a restart."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('a+b')
    try:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        handle.close()


def validate_legacy(path, expected):
    m = read_json(path)
    if m.get('status') != 'complete':
        return None
    if m.get('storage') == 'partitioned-parquet-v1':
        config = m['config']
        if any(config.get(k) != expected.get(k) for k in
               ('model', 'representation', 'policy', 'logical_bytes', 'checkpoint_sha256')):
            return None
        if m.get('implementation') != vc.IMPLEMENTATION:
            return None
        if sha256_file(path.parent/'summary.json') != m['summary_sha256']:
            raise ValueError(f'Existing summary hash mismatch: {path}')
        for part in m['partitions']:
            if sha256_file(path.parent/'parts'/part['file']) != part['sha256']:
                raise ValueError(f'Existing partition hash mismatch: {path}')
        source_marker = Path(m['source_manifest'])
        source = read_json(source_marker)
        for file, h in source['files'].items():
            if sha256_file(source_marker.parent/file) != h:
                raise ValueError(f'Existing source cache hash mismatch: {source_marker}')
        return m
    actual = (m.get('model'), m.get('role'), m.get('representation'),
              m.get('policy'), m.get('logical_bytes'))
    wanted = (expected['model'], 'weights', expected['representation'],
              expected['policy'], expected['logical_bytes'])
    if actual != wanted or m.get('implementation') != vc.IMPLEMENTATION:
        return None
    if m['metadata']['checkpoint_sha256'] != expected['checkpoint_sha256']:
        return None
    if m['metadata'].get('scope') != 'all parameters whose last path component is weight':
        return None
    for name in ('blocks', 'sources'):
        file = path.parent / (name + '.parquet')
        if sha256_file(file) != m[name + '_sha256']:
            raise ValueError(f'Existing completed data failed its hash check: {file}')
    return m


def discover(models, output, roots):
    """Scan completed Results3 shards before planning any codec execution."""
    inventory = []
    for root in roots:
        for path in sorted(root.glob('*/raw/*/manifest.json')):
            if path.parents[2].resolve() == output.resolve():
                continue
            m = read_json(path)
            if m.get('storage') == 'partitioned-parquet-v1':
                m = {**m, **m['config'], 'role':'weights'}
            if m.get('status') == 'complete' and m.get('model') in models and m.get('role') == 'weights':
                inventory.append((path.resolve(), m))
    return inventory


def make_plan(args):
    models = resolve_model_keys(args.models)
    widths = list(dict.fromkeys(args.widths))
    if any(w not in ve.WIDTHS for w in widths):
        raise ValueError(f'Widths must be selected from {ve.WIDTHS}')
    inventory = discover(models, args.output, args.reuse_roots)
    items = []
    for model in models:
        checkpoint = CHECKPOINT_ROOT / MODEL_SPECS[model].checkpoint
        checkpoint_hash = sha256_file(checkpoint)
        for rep, policy in [('fp32', 'dynamic'), ('int16', 'dynamic'), ('int8', 'dynamic'), ('int8', 'channel')]:
            for width in widths:
                key = f'{model}_weights_{rep}_{policy}_{width}'
                item = dict(key=key, model=model, representation=rep, policy=policy,
                            logical_bytes=width, checkpoint_sha256=checkpoint_hash)
                for path, m in inventory:
                    if m['key'] == key and validate_legacy(path, item):
                        item['reuse_manifest'] = str(path)
                        item['reuse_manifest_sha256'] = sha256_file(path)
                        break
                items.append(item)
    return dict(version=VERSION, implementation=vc.IMPLEMENTATION, items=items,
                chunk_bytes=CHUNK_BYTES,
                source_contract='All parameters ending in weight; biases and buffers excluded. Channel INT8 keeps 1D weights FP32.',
                accuracy_contract='Existing quantizers unchanged; this batch does not establish new accuracy claims.')


def source_cache(output, item, inventory):
    """Reuse represented sources or quantize exactly once, independent of width."""
    key = f"{item['model']}_{item['representation']}_{item['policy']}"
    dest = output / 'sources' / key
    config = {k: item[k] for k in ('model', 'representation', 'policy', 'checkpoint_sha256')}
    marker = dest / 'manifest.json'
    if marker.exists():
        m = read_json(marker)
        if m['config'] != config:
            raise ValueError(f'Source cache configuration changed: {dest}')
        for file, h in m['files'].items():
            if sha256_file(dest / file) != h:
                raise ValueError(f'Source cache hash mismatch: {dest / file}')
        return pq.read_table(dest / 'sources.parquet').to_pylist(), m
    dest.mkdir(parents=True, exist_ok=True)
    origin = None
    for path, old in inventory:
        same = all(old.get(k) == item[k] for k in ('model', 'representation', 'policy'))
        if same and validate_legacy(path, {**item, 'logical_bytes': old['logical_bytes']}):
            origin = path
            break
    if origin:
        original_manifest = read_json(origin)
        if original_manifest.get('storage') == 'partitioned-parquet-v1':
            scale_dir = Path(original_manifest['source_manifest']).parent
            index = read_json(scale_dir/'scale_index.json')
            records = pq.read_table(scale_dir/'sources.parquet').to_pylist()
        else:
            records = pq.read_table(origin.parent / 'sources.parquet').to_pylist()
            scale_dir = origin.parent.parent / 'quantization_metadata' / original_manifest['key']
            if not (scale_dir / 'index.json').exists():
                raise ValueError(f'Missing existing quantization scale sidecar: {scale_dir}')
            index = read_json(scale_dir / 'index.json')
        provenance = dict(kind='existing represented sources', manifest=str(origin), sha256=sha256_file(origin))
        payload = (scale_dir / 'deltas.bin').read_bytes()
        expected_scale_hash = index.get('deltas_sha256')
        if expected_scale_hash is None:
            expected_scale_hash = read_json(scale_dir/'manifest.json')['files']['deltas.bin']
        if hashlib.sha256(payload).hexdigest() != expected_scale_hash:
            raise ValueError(f'Scale sidecar hash mismatch: {scale_dir}')
        if len(payload) != sum(r['delta_count'] * 8 for r in records):
            raise ValueError('Scale sidecar length disagrees with sources')
        entries = index['entries']
    else:
        model, _, path = load_model(item['model'])
        if sha256_file(path) != item['checkpoint_sha256']:
            raise ValueError('Checkpoint changed since planning')
        records = []
        entries = []
        payload = bytearray()
        for source_id, r in enumerate(ve.represented_weights(model, item['representation'], item['policy'], include_scales=True)):
            r = dict(r)
            raw = r.pop('source')
            delta_bytes = r.pop('delta_bytes')
            if len(delta_bytes) != r['delta_count'] * 8:
                raise ValueError('Quantizer scale length mismatch')
            entries.append(dict(source_id=source_id, tensor=r['tensor'], representation=r['representation'],
                                byte_offset=len(payload), delta_count=r['delta_count'], delta_dtype='<f8', shape=r['shape']))
            payload.extend(delta_bytes)
            records.append({**r, 'source_id': source_id, 'source_bytes': raw})
        del model
        provenance = dict(kind='checkpoint representation generated once', checkpoint=str(path))
    if not records:
        raise ValueError('Empty source population')
    for r in records:
        r['source_sha256'] = hashlib.sha256(r['source_bytes']).hexdigest()
    source_temp = dest / 'sources.tmp.parquet'
    pq.write_table(pa.Table.from_pylist(records), source_temp, compression='zstd')
    source_temp.replace(dest / 'sources.parquet')
    (dest / 'deltas.bin').write_bytes(payload)
    atomic_json(dest / 'scale_index.json', dict(entries=entries, delta_bytes=len(payload),
                index_accounting='External JSON directory; actual float64 scale bytes included once per population.'))
    m = dict(status='complete', config=config, origin=provenance, sources=len(records),
             source_bytes=sum(len(r['source_bytes']) for r in records), scale_directory_bytes=len(payload),
             files={f: sha256_file(dest / f) for f in ('sources.parquet', 'deltas.bin', 'scale_index.json')})
    atomic_json(marker, m)
    return records, m


def describe(frame, width):
    """Integer histograms give exact quantiles without retaining all block rows."""
    rows = []
    for population, data in [('complete_blocks', frame[~frame.is_tail]),
                             ('unpadded_tails', frame[frame.is_tail]),
                             ('all_including_unpadded_tails', frame)]:
        if data.empty:
            continue
        valid = data.valid_bytes.to_numpy()
        for codec in ('bdi', 'fpc'):
            for accounting, column in [('packed', codec + '_bytes'), ('framed', codec + '_framed_bytes'),
                                       ('fallback', codec + '_fallback_bytes')]:
                x = data[column].to_numpy()
                hist = {str(int(k)): int(v) for k, v in data[column].value_counts().items()}
                rows.append(dict(population=population, codec=codec, accounting=accounting,
                    n=len(data), source_bytes=int(valid.sum()), encoded_bytes=int(x.sum()), histogram=hist,
                    compressed=int((x < valid).sum()), raw=int((x == valid).sum()), expanded=int((x > valid).sum())))
    return rows


def worker_init():
    torch.set_num_threads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def compute_part(job):
    """No mutable experiment state shared with the coordinator or other workers."""
    # Also guard against an orphan worker surviving a coordinator interruption.
    # A competing process fails closed before either can encode the same chunk.
    with sweep_lock(Path(job['path']).with_suffix('.lock')):
        return _compute_part(job)


def _compute_part(job):
    path = Path(job['path'])
    raw = job['raw']
    identity = job['identity']
    identity_hash = digest(identity)
    if path.exists():
        metadata = pq.read_schema(path).metadata or {}
        if metadata.get(b'weight_width_identity') != identity_hash.encode():
            raise ValueError(f'Committed partition identity mismatch: {path}')
        frame = pq.read_table(path).to_pandas()
        # A marker-less Parquet commit is recoverable only after all its distinct
        # saved streams are independently decoded against the planned source.
        # This verifies work; it does not execute either encoder again.
        for codec in ('bdi','fpc'):
            decoded = {}
            for _, row in frame.iterrows():
                start = int(row.byte_offset) - job['offset']
                length = int(row.valid_bytes)
                expected = raw[start:start+length]
                key = (row[codec+'_stream'],row[codec+'_framed_stream'],row[codec+'_fallback_stream'],length)
                if key not in decoded:
                    decoder = ve.codecs.decode_bdi if codec=='bdi' else ve.codecs.decode_fpc
                    values = (vc.decode_canonical(codec,key[0],length),decoder(key[1]),vc.decode_fallback(codec,key[2],length))
                    if values[0] != values[1] or values[0] != values[2]:
                        raise ValueError(f'Interrupted partition formats disagree: {path}')
                    decoded[key] = values[0]
                if decoded[key] != expected:
                    raise ValueError(f'Interrupted partition stream verification failed: {path}')
        reused = True
    else:
        frame = width_native.quantify(raw, job['representation'], job['width'])
        frame['block_index'] += job['offset'] // job['width']
        frame['byte_offset'] += job['offset']
        frame['source_id'] = job['source_id']
        frame['source_sha256'] = job['source_sha256']
        table = pa.Table.from_pandas(frame, preserve_index=False)
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), b'weight_width_identity':identity_hash.encode(),
            b'producer':b'bulk native codec; byte-compatible with v3',
            b'native_source_sha256':sha256_file(width_native.SOURCE).encode()})
        temp = path.with_suffix('.tmp.parquet')
        pq.write_table(table, temp, compression='zstd')
        temp.replace(path)
        reused = False
    if int(frame.valid_bytes.sum()) != len(raw) or len(frame) != math.ceil(len(raw) / job['width']):
        raise ValueError(f'Partition source accounting failed: {path}')
    result = dict(status='complete', identity=identity, identity_sha256=identity_hash,
                  file=path.name, sha256=sha256_file(path), blocks=len(frame),
                  source_bytes=len(raw), summaries=describe(frame, job['width']))
    atomic_json(path.with_suffix('.json'), result)
    return dict(reused=reused, blocks=len(frame), file=str(path))


def part_jobs(output, item, records):
    folder = output / 'raw' / item['key'] / 'parts'
    folder.mkdir(parents=True, exist_ok=True)
    for record in records:
        raw = record['source_bytes']
        for offset in range(0, len(raw), CHUNK_BYTES):
            chunk = raw[offset:offset + CHUNK_BYTES]
            identity = dict(version=VERSION, config=item['key'], checkpoint_sha256=item['checkpoint_sha256'],
                implementation=vc.IMPLEMENTATION, source_id=record['source_id'],
                source_sha256=record['source_sha256'], byte_offset=offset,
                chunk_sha256=hashlib.sha256(chunk).hexdigest(), valid_bytes=len(chunk),
                logical_bytes=item['logical_bytes'], representation=record['representation'])
            path = folder / f"s{record['source_id']:05d}_o{offset:010d}.parquet"
            marker = path.with_suffix('.json')
            if marker.exists():
                done = read_json(marker)
                if done.get('status') != 'complete' or done['identity'] != identity:
                    raise ValueError(f'Completed partition configuration changed: {marker}')
                if sha256_file(path) != done['sha256']:
                    raise ValueError(f'Completed partition hash mismatch: {path}')
                yield None
            else:
                yield dict(path=str(path), raw=chunk, identity=identity, representation=record['representation'],
                    width=item['logical_bytes'], offset=offset, source_id=record['source_id'],
                    source_sha256=record['source_sha256'])


def bounded_run(executor, jobs, workers):
    pending = set()
    stats = dict(computed_parts=0, reused_parts=0, computed_blocks=0)
    last = time.monotonic()
    def collect(futures):
        for future in futures:
            result = future.result()
            stats['reused_parts' if result['reused'] else 'computed_parts'] += 1
            if not result['reused']:
                stats['computed_blocks'] += result['blocks']
    for job in jobs:
        if job is None:
            stats['reused_parts'] += 1
            continue
        pending.add(executor.submit(compute_part, job))
        if len(pending) >= workers * 2:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            collect(finished)
        if time.monotonic() - last > 20:
            print('progress', stats, flush=True)
            last = time.monotonic()
    while pending:
        finished, pending = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
        collect(finished)
        if time.monotonic() - last > 20:
            print('progress', stats, flush=True)
            last = time.monotonic()
    return stats


def merge_summaries(parts):
    merged = {}
    for part in parts:
        for s in part['summaries']:
            key = (s['population'], s['codec'], s['accounting'])
            if key not in merged:
                merged[key] = dict(population=key[0], codec=key[1], accounting=key[2],
                    n=0, source_bytes=0, encoded_bytes=0, compressed=0, raw=0, expanded=0, histogram=Counter())
            target = merged[key]
            for name in ('n', 'source_bytes', 'encoded_bytes', 'compressed', 'raw', 'expanded'):
                target[name] += s[name]
            target['histogram'].update({int(k): v for k, v in s['histogram'].items()})
    return list(merged.values())


def summary_rows(item, summaries, scale_bytes):
    rows = []
    width = item['logical_bytes']
    for s in summaries:
        hist = sorted((int(k), v) for k, v in s['histogram'].items())
        def quantile(p):
            rank = max(1, math.ceil(s['n'] * p / 100))
            count = 0
            for size, frequency in hist:
                count += frequency
                if count >= rank:
                    return size
            raise ValueError('Bad quantile histogram')
        row = {k: item[k] for k in ('key', 'model', 'representation', 'policy', 'logical_bytes')}
        row.update({k: v for k, v in s.items() if k not in ('histogram', 'compressed', 'raw', 'expanded')})
        row.update(mean=s['encoded_bytes']/s['n'], saved_percent=100*(1-s['encoded_bytes']/s['source_bytes']),
            compress_percent=100*s['compressed']/s['n'], raw_percent=100*s['raw']/s['n'],
            expansion_percent=100*s['expanded']/s['n'],
            **{f'p{p}':quantile(p) for p in (50,90,95,99,100)})
        for name, threshold in [('quarter', width/4), ('half', width/2), ('threequarter',3*width/4),('32',32),('64',64)]:
            row['fit_'+name] = 100*sum(n for size,n in hist if size<=threshold)/s['n']
        if s['population']=='all_including_unpadded_tails':
            row['scale_directory_bytes'] = scale_bytes
            row['encoded_plus_scale_directory_bytes'] = s['encoded_bytes'] + scale_bytes
            row['saved_with_scales_percent'] = 100*(1-(s['encoded_bytes']+scale_bytes)/s['source_bytes'])
        rows.append(row)
    return rows


def finish_configuration(output, item, sources, cache_manifest):
    folder = output / 'raw' / item['key']
    parts = []
    for job in part_jobs(output, item, sources):
        if job is not None:
            raise ValueError(f'Missing committed partition: {job["path"]}')
    # Every partition must correspond to exactly one planned source interval.
    expected = sum(math.ceil(len(s['source_bytes'])/CHUNK_BYTES) for s in sources)
    files = sorted((folder/'parts').glob('*.json'))
    if len(files) != expected:
        raise ValueError('Unexpected or missing partition files')
    parts = [read_json(p) for p in files]
    if sum(p['source_bytes'] for p in parts) != cache_manifest['source_bytes']:
        raise ValueError('Configuration byte population mismatch')
    summaries = merge_summaries(parts)
    rows = summary_rows(item, summaries, cache_manifest['scale_directory_bytes'])
    atomic_json(folder/'summary.json', rows)
    m = dict(status='complete', version=VERSION, config=item, implementation=vc.IMPLEMENTATION,
        storage='partitioned-parquet-v1', source_manifest=str((output/'sources'/f"{item['model']}_{item['representation']}_{item['policy']}"/'manifest.json').resolve()),
        sources=len(sources), source_bytes=cache_manifest['source_bytes'],
        scale_directory_bytes=cache_manifest['scale_directory_bytes'], blocks=sum(p['blocks'] for p in parts),
        partitions=[dict(file=p['file'], sha256=p['sha256']) for p in parts],
        summary_sha256=sha256_file(folder/'summary.json'),
        tail_policy='Full blocks and unpadded tails separate; padded-tail alternatives in raw rows',
        verification='Every distinct block decoded in all three formats; byte-equal inverse maps; hashed partitions')
    atomic_json(folder/'manifest.json', m)
    return rows, m


def legacy_rows(item):
    path = Path(item['reuse_manifest'])
    m = validate_legacy(path, item)
    if m is None or sha256_file(path) != item['reuse_manifest_sha256']:
        raise ValueError('Referenced completed experiment changed')
    if m.get('storage') == 'partitioned-parquet-v1':
        return read_json(path.parent/'summary.json'), m
    cols = ['valid_bytes','is_tail'] + [c+s for c in ('bdi','fpc') for s in ('_bytes','_framed_bytes','_fallback_bytes')]
    # Reading existing emitted lengths is analysis, not another codec experiment.
    parts = []
    for batch in pq.ParquetFile(path.parent/'blocks.parquet').iter_batches(columns=cols, batch_size=65536):
        parts.append(dict(summaries=describe(batch.to_pandas(), item['logical_bytes'])))
    return summary_rows(item, merge_summaries(parts), m['scale_directory_bytes']), m


def export_tables(output, plan):
    rows = []
    scope = []
    for item in plan['items']:
        if 'reuse_manifest' in item:
            r, m = legacy_rows(item)
            origin = item['reuse_manifest']
        else:
            marker = output/'raw'/item['key']/'manifest.json'
            if not marker.exists():
                continue
            m = read_json(marker)
            if m.get('status') != 'complete':
                continue
            summary = marker.parent/'summary.json'
            if sha256_file(summary) != m['summary_sha256']:
                raise ValueError('Configuration summary hash mismatch')
            r = read_json(summary)
            origin = str(marker.resolve())
        rows.extend(r)
        scope.append(dict(key=item['key'], model=item['model'], representation=item['representation'],
            policy=item['policy'], logical_bytes=item['logical_bytes'], sources=m['sources'],
            blocks=m['blocks'], source_bytes=m['source_bytes'],
            reused_prior_experiment='reuse_manifest' in item, origin_manifest=origin))
    tables = output/'tables'
    tables.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(tables/'physical_sizes.csv', index=False)
    pd.DataFrame(scope).to_csv(tables/'experiment_scope.csv', index=False)
    status = 'complete' if len(scope) == len(plan['items']) else 'incomplete'
    atomic_json(output/'status.json', dict(status=status, configurations=len(scope), planned_configurations=len(plan['items']),
        reused_prior_configurations=sum(s['reused_prior_experiment'] for s in scope),
        new_completed_configurations=sum(not s['reused_prior_experiment'] for s in scope),
        source_blocks=sum(s['blocks'] for s in scope),
        source_note='Same represented tensors reused across widths; block observations are distinct per width.'))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', default='googlenet,inception_v3')
    p.add_argument('--widths', type=lambda s:[int(v) for v in s.split(',')], default=list(ve.WIDTHS))
    p.add_argument('--workers', type=int, default=min(4, max(1, (os.cpu_count() or 2)//2)))
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--reuse-root', type=Path, action='append', dest='reuse_roots')
    p.add_argument('--plan-only', action='store_true')
    p.add_argument('--summarize-only', action='store_true')
    args = p.parse_args()
    args.models = ','.join(resolve_model_keys(args.models))
    if not 1 <= args.workers <= 12:
        p.error('--workers must be between 1 and 12')
    args.output = args.output.resolve()
    args.reuse_roots = [p.resolve() for p in (args.reuse_roots or [ROOT/'Results3'])]
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    pa.set_cpu_count(1)
    with sweep_lock(ROOT/'Results3/.weight_width_sweep.lock'):
        plan_file = args.output/'plan.json'
        if plan_file.exists():
            plan = read_json(plan_file)
            expected = make_plan(args)
            if plan != expected:
                raise ValueError('Immutable experiment plan differs; use the original arguments or another output directory')
        else:
            plan = make_plan(args)
            atomic_json(plan_file, plan)
        reused = sum('reuse_manifest' in item for item in plan['items'])
        print(f"planned {len(plan['items'])} configurations: {reused} prior completed, {len(plan['items'])-reused} missing", flush=True)
        if args.plan_only:
            return
        if not args.summarize_only:
            width_native.build_library()  # Compile once before child processes start.
            inventory = discover(args.models.split(','), args.output, args.reuse_roots)
            stats = []
            with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init) as executor:
                # Group by representation so each source population is read only once.
                groups = {}
                for item in plan['items']:
                    if 'reuse_manifest' not in item:
                        groups.setdefault((item['model'],item['representation'],item['policy']), []).append(item)
                for group in groups.values():
                    records, cache_manifest = source_cache(args.output, group[0], inventory)
                    for item in group:
                        marker = args.output/'raw'/item['key']/'manifest.json'
                        if marker.exists() and read_json(marker).get('status')=='complete':
                            # Validate committed hashes without calling either codec.
                            for _ in part_jobs(args.output,item,records):
                                if _ is not None:
                                    raise ValueError('Completed configuration has a missing partition')
                            print('reuse', item['key'], flush=True)
                            continue
                        print('start', item['key'], flush=True)
                        result = bounded_run(executor, part_jobs(args.output,item,records), args.workers)
                        _, m = finish_configuration(args.output,item,records,cache_manifest)
                        stats.append(dict(key=item['key'], **result))
                        atomic_json(args.output/'execution_latest.json', stats)
                        print('complete', item['key'], m['blocks'], result, flush=True)
                    del records
        export_tables(args.output, plan)
        print(read_json(args.output/'status.json'), flush=True)


if __name__ == '__main__':
    main()
