"""Full-test forward simulations with verified prediction reuse and a 2x2 INT8 ablation."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import accuracy_validation as av
from .activations import CIFAR10TestDataset, DEFAULT_CIFAR_ROOT
from .models import CHECKPOINT_ROOT, MODEL_SPECS, iter_weight_parameters, load_model, resolve_model_keys
from .util import sha256_file
from .weight_width_sweep import atomic_json, read_json, sweep_lock

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'Results3/full_accuracy_20261019'
POLICIES = (*av.POLICIES, 'tensor_keep1d_w8', 'channel_all_w8',
            'tensor_keep1d_wa8', 'channel_all_wa8')


def policy_spec(policy):
    if policy not in POLICIES:
        raise ValueError(policy)
    return dict(bits=32 if policy == 'fp32' else (16 if policy.endswith('16') else 8),
                channel=policy.startswith('channel'),
                preserve_1d=policy.startswith(('channel_w', 'tensor_keep1d')),
                activations='_wa' in policy)


def apply_weights(model, policy):
    spec = policy_spec(policy)
    rows = []
    if spec['bits'] == 32:
        return rows
    with torch.no_grad():
        for name, weight in iter_weight_parameters(model):
            if spec['preserve_1d'] and weight.ndim < 2:
                codes, count, bits = weight, 0, 32
            else:
                codes, delta, dq = av.quantized_weight(weight, spec['bits'], spec['channel'])
                weight.copy_(dq)
                count, bits = delta.numel(), spec['bits']
            rows.append(dict(tensor=name, values=weight.numel(), zeros=int((codes == 0).sum()),
                             storage_bits=bits, delta_count=count))
    return rows


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    temp.replace(path)


def load_predictions(path, labels, expected_ids=None):
    with np.load(path, allow_pickle=False) as data:
        ids, truth, pred = (data[k].copy() for k in ('ids', 'labels', 'predictions'))
    if (ids.ndim != 1 or truth.shape != ids.shape or pred.shape != ids.shape
            or not np.issubdtype(ids.dtype, np.integer) or not np.issubdtype(pred.dtype, np.integer)
            or len(np.unique(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= len(labels))
            or np.any(pred < 0) or np.any(pred >= 10) or not np.array_equal(truth, labels[ids])
            or (expected_ids is not None and not np.array_equal(ids, expected_ids))):
        raise ValueError(f'Invalid prediction population: {path}')
    return ids, pred


def prior_predictions(key, policy, checkpoint_hash, config, labels):
    """Legacy reuse is restricted to the documented, semantically identical policies."""
    if policy not in av.POLICIES:
        return None
    for folder in ('accuracy_full_fp32', 'accuracy'):
        base = ROOT / 'Results3/validated_20261014' / folder
        summary = base / f'{key}_{policy}.json'
        if not summary.exists():
            continue
        old, record = read_json(base/'configuration.json'), read_json(summary)
        if record.get('status') != 'complete' or record.get('checkpoint_sha256') != checkpoint_hash:
            continue
        if any(old.get(k) != config.get(k) for k in ('dataset_sha256', 'batch_size', 'threads', 'seed')):
            continue
        if policy_spec(policy)['activations'] and old['calibration'] != config['calibration']:
            continue
        path = summary.with_name(summary.stem+'_predictions.npz')
        ids, pred = load_predictions(path, labels, np.asarray(old['evaluation_ids']))
        correct = int((pred == labels[ids]).sum())
        if record['n'] != len(ids) or record['correct'] != correct:
            raise ValueError(f'Legacy summary inconsistent: {summary}')
        return dict(summary=str(summary), summary_sha256=sha256_file(summary),
                    predictions=str(path), predictions_sha256=sha256_file(path), n=len(ids)), ids, pred
    return None


def report(output, plan):
    rows = []
    for key in plan['models']:
        base_file = output/f'{key}_fp32.json'
        if not base_file.exists():
            continue
        baseline = read_json(base_file)
        with np.load(output/f'{key}_fp32_predictions.npz') as data:
            base = data['predictions'].copy()
        for policy in plan['policies']:
            path = output/f'{key}_{policy}.json'
            if not path.exists():
                continue
            row = read_json(path)
            with np.load(output/f'{key}_{policy}_predictions.npz') as data:
                pred, labels = data['predictions'], data['labels']
                row['prediction_agreement_percent'] = 100*float((pred == base).mean())
                row['paired_losses'] = int(((base == labels) & (pred != labels)).sum())
                row['paired_gains'] = int(((base != labels) & (pred == labels)).sum())
            row['accuracy_drop_pp'] = baseline['accuracy_percent'] - row['accuracy_percent']
            row['baseline_quality_unresolved'] = key == 'convnextv2_nano'
            rows.append(row)
    columns = ['model', 'policy', 'n', 'correct', 'accuracy_percent', 'accuracy_drop_pp',
               'prediction_agreement_percent', 'paired_losses', 'paired_gains', 'reused_predictions',
               'new_predictions', 'baseline_quality_unresolved']
    with (output/'accuracy.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    lookup = {(r['model'], r['policy']): r for r in rows}
    contrasts = []
    for key in plan['models']:
        for mode in ('w8', 'wa8'):
            for factor, a, b in (
                ('channel effect, all weights quantized', 'dynamic_', 'channel_all_'),
                ('channel effect, 1D preserved', 'tensor_keep1d_', 'channel_'),
                ('preserve 1D effect, tensor scaling', 'dynamic_', 'tensor_keep1d_'),
                ('preserve 1D effect, channel scaling', 'channel_all_', 'channel_')):
                left, right = lookup.get((key, a+mode)), lookup.get((key, b+mode))
                if left and right:
                    contrasts.append(dict(model=key, mode=mode, contrast=factor, reference=a+mode,
                                          treatment=b+mode, accuracy_change_pp=right['accuracy_percent']-left['accuracy_percent']))
    with (output/'ablation.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['model','mode','contrast','reference','treatment','accuracy_change_pp'])
        writer.writeheader(); writer.writerows(contrasts)
    storage_path = ROOT/'Results3/weight_widths_all_models_20261019/tables/best_measured_widths.csv'
    paired = []
    if storage_path.exists():
        with storage_path.open(encoding='utf-8') as f:
            storage_rows = list(csv.DictReader(f))
        for row in rows:
            # New ablations have no matching physical population; never assign them another policy's sizes.
            mapping = {'fp32':('fp32','dynamic'), 'dynamic_w16':('int16','dynamic'),
                       'dynamic_w8':('int8','dynamic'), 'channel_w8':('int8','channel'),
                       'dynamic_wa16':('int16','dynamic'), 'dynamic_wa8':('int8','dynamic'),
                       'channel_wa8':('int8','channel')}
            if row['policy'] not in mapping: continue
            rep, quant = mapping[row['policy']]
            for storage in storage_rows:
                if (storage['model'],storage['representation'],storage['policy']) == (row['model'],rep,quant):
                    paired.append(dict(model=row['model'],forward_policy=row['policy'], accuracy_percent=row['accuracy_percent'],
                        accuracy_drop_pp=row['accuracy_drop_pp'], codec=storage['codec'],
                        best_measured_width=storage['best_measured_width'],
                        weight_saving_vs_represented_bytes_percent=storage['saved_with_scales_percent']))
    with (output/'accuracy_storage.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['model','forward_policy','accuracy_percent','accuracy_drop_pp',
            'codec','best_measured_width','weight_saving_vs_represented_bytes_percent'])
        writer.writeheader(); writer.writerows(paired)
    done = len(rows)
    atomic_json(output/'status.json', dict(status='complete' if done == len(plan['models'])*len(plan['policies']) else 'running',
        completed=done, planned=len(plan['models'])*len(plan['policies']),
        reused_predictions=sum(r['reused_predictions'] for r in rows), new_predictions=sum(r['new_predictions'] for r in rows)))
    table = ''.join('<tr>'+''.join(f'<td>{html.escape(str(r[c]))}</td>' for c in columns)+'</tr>' for r in rows)
    (output/'report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Full-test quantized accuracy</title>'
        '<style>body{font:16px system-ui;margin:40px;color:#172434}table{border-collapse:collapse;font-size:13px}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:right}th{background:#edf2f7}a{color:#165d99}</style>'
        f'<h1>Full-test quantized accuracy</h1><p>{done} / {len(plan["models"])*len(plan["policies"])} evaluations complete.</p>'
        '<p>Floating-point forward simulations with quantized/dequantized weights and optional module outputs. '
        'No native integer kernels. Complete CIFAR-10 test set; training-only calibration. '
        'The controlled INT8 grid crosses tensor/channel scaling with quantizing/preserving all 1D weight parameters. '
        'Biases, buffers and differently named parameters remain unchanged. Preserved 1D weights include normalization and other 1D weights.</p>'
        '<p>Compatible historical predictions are reused per image. Historical files lack original code hashes; their identities are pinned on import. '
        'Reused subsets and new images can have different batch grouping (maximum size 16); floating-point batch rounding can affect borderline predictions. '
        'ConvNeXtV2 Nano checkpoint/preprocessing quality remains unresolved; its accuracy must be interpreted against its weak baseline.</p>'
        '<p><a href="accuracy.csv">Accuracy table</a> · <a href="ablation.csv">Controlled contrasts</a> · '
        '<a href="accuracy_storage.csv">Accuracy and measured weight storage</a> · <a href="plan.json">Provenance</a></p>'
        '<table><thead><tr>'+''.join(f'<th>{c}</th>' for c in columns)+'</tr></thead><tbody>'+table+'</tbody></table></html>', encoding='utf-8')


def run(args):
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads); torch.manual_seed(0); torch.use_deterministic_algorithms(True)
    keys = resolve_model_keys(args.models)
    dataset = CIFAR10TestDataset(args.dataset_root)
    labels = dataset.labels
    if len(labels) != 10000:
        raise ValueError('This experiment requires the complete 10,000-image CIFAR-10 test split')
    training, calibration = av.training_calibration(args.dataset_root, 128, 37)
    config = dict(dataset_sha256=sha256_file(dataset.batch_file), calibration=calibration,
                  batch_size=16, threads=args.threads, seed=0)
    source_paths = [Path(__file__), Path(av.__file__), ROOT/'compression_analysis/quantization.py',
                    ROOT/'compression_analysis/models.py', ROOT/'compression_analysis/activations.py',
                    ROOT/'compression_analysis/layer_metadata.py']
    source_paths += sorted((ROOT/'Data Compression/CIPHER_models').rglob('*.py'))
    storage_file = ROOT/'Results3/weight_widths_all_models_20261019/tables/best_measured_widths.csv'
    plan = dict(version='full-accuracy-v1', models=keys, policies=list(POLICIES), config=config,
        policy_specs={p: policy_spec(p) for p in POLICIES},
        checkpoints={k: sha256_file(CHECKPOINT_ROOT/MODEL_SPECS[k].checkpoint) for k in keys},
        sources={str(p.relative_to(ROOT)):sha256_file(p) for p in source_paths},
        runtime=dict(torch=torch.__version__, numpy=np.__version__, device='cpu', deterministic=True),
        population=list(range(len(labels))), native_integer_kernel=False,
        storage_table=dict(file=str(storage_file),sha256=sha256_file(storage_file)),
        calibration_policy='FP32 model module-output maxima on 128 fixed training images, shared across policies')
    with sweep_lock(output/'.run.lock'):
        plan_file = output/'plan.json'
        if plan_file.exists() and read_json(plan_file) != plan:
            raise ValueError('Plan/code/data/runtime mismatch: use a new output directory')
        atomic_json(plan_file, plan)
        if args.plan_only:
            print('planned', len(keys)*len(POLICIES), 'evaluations', flush=True); return
        report(output, plan)
        images = torch.from_numpy((dataset.data.astype(np.float32)/255.-dataset.mean)/dataset.std)
        for key in keys:
            original = None; maxima = None; weight_model = None; weight_identity = None; weight_rows = []
            for policy in POLICIES:
                pred = np.full(len(labels), -1, dtype=np.int64)
                imported = prior_predictions(key, policy, plan['checkpoints'][key], config, labels)
                provenance = None
                if imported:
                    provenance, ids, values = imported; pred[ids] = values
                folder = output/'parts'/f'{key}_{policy}'; folder.mkdir(parents=True, exist_ok=True)
                marker = output/f'{key}_{policy}.json'
                if marker.exists():
                    for part_record in read_json(marker)['parts']:
                        if sha256_file(output/part_record['file']) != part_record['sha256']:
                            raise ValueError('Committed partition checksum mismatch')
                # NPZ is the atomic commit record: orphan committed batches are reusable too.
                for part in sorted(folder.glob('*.npz')):
                    ids, values = load_predictions(part, labels)
                    if np.any(pred[ids] != -1):
                        raise ValueError(f'Overlapping committed prediction population: {part}')
                    pred[ids] = values
                if marker.exists():
                    record = read_json(marker)
                    path = output/f'{key}_{policy}_predictions.npz'
                    if sha256_file(path) != record['predictions_sha256']:
                        raise ValueError(f'Prediction checksum mismatch: {path}')
                    _, stored = load_predictions(path, labels, np.arange(len(labels)))
                    if not np.array_equal(pred, stored) or record['reuse'] != provenance:
                        raise ValueError(f'Reuse/partition identity changed: {marker}')
                    print('reuse complete', key, policy, flush=True); continue
                missing = np.flatnonzero(pred < 0)
                started = time.perf_counter()
                spec = policy_spec(policy)
                handles = []; clip = {}
                if len(missing):
                    if original is None:
                        original, _, _ = load_model(key)
                    identity = (spec['bits'], spec['channel'], spec['preserve_1d'])
                    if identity != weight_identity:
                        weight_model = copy.deepcopy(original)
                        weight_rows = apply_weights(weight_model, policy); weight_identity = identity
                    if spec['activations']:
                        cache = output/f'{key}_calibration.json'
                        if maxima is None:
                            if cache.exists():
                                cached = read_json(cache)
                                maxima = cached['maxima']
                                if cached['source'] != calibration or cached['maxima_sha256'] != hashlib.sha256(json.dumps(maxima, sort_keys=True).encode()).hexdigest():
                                    raise ValueError('Calibration cache mismatch')
                            else:
                                old = ROOT/'Results3/validated_20261014/accuracy'/f'{key}_calibration.json'
                                old_config = old.parent/'configuration.json'
                                if old.exists() and read_json(old_config)['calibration'] == calibration and prior_predictions(key, 'fp32', plan['checkpoints'][key], config, labels):
                                    maxima = read_json(old)
                                    origin = dict(file=str(old), sha256=sha256_file(old))
                                else:
                                    maxima = av.calibrate(original, training, 16)
                                    origin = 'new FP32 training-only calibration'
                                atomic_json(cache, dict(maxima=maxima, source=calibration, origin=origin,
                                    maxima_sha256=hashlib.sha256(json.dumps(maxima, sort_keys=True).encode()).hexdigest()))
                        handles, clip = av.activation_quantization(weight_model, maxima, spec['bits'])
                    try:
                        with torch.inference_mode():
                            for start in range(0, len(missing), 16):
                                ids = missing[start:start+16]
                                before_clip = sum(v[0] for v in clip.values())
                                before_values = sum(v[1] for v in clip.values())
                                logits = weight_model(images[ids])
                                if not torch.is_tensor(logits):
                                    logits = logits.logits
                                if not torch.isfinite(logits).all():
                                    raise ValueError('Nonfinite logits')
                                values = logits.argmax(1).cpu().numpy()
                                atomic_npz(folder/f'{int(ids[0]):05d}.npz', ids=ids, labels=labels[ids], predictions=values,
                                    activation_clipped=np.asarray(sum(v[0] for v in clip.values())-before_clip),
                                    activation_values=np.asarray(sum(v[1] for v in clip.values())-before_values))
                                pred[ids] = values
                                if start % 1024 == 0:
                                    print(key, policy, 'new', min(start+16,len(missing)), '/', len(missing), flush=True)
                    finally:
                        for handle in handles: handle.remove()
                if np.any(pred < 0): raise ValueError('Incomplete population')
                path = output/f'{key}_{policy}_predictions.npz'
                atomic_npz(path, ids=np.arange(len(labels)), labels=labels, predictions=pred)
                parts = [dict(file=str(p.relative_to(output)), sha256=sha256_file(p)) for p in sorted(folder.glob('*.npz'))]
                clipped = activation_values = 0
                for part in parts:
                    with np.load(output/part['file']) as data:
                        clipped += int(data['activation_clipped']); activation_values += int(data['activation_values'])
                if provenance:
                    prior = read_json(provenance['summary'])
                    clipped += prior['activation_clipped']; activation_values += prior['activation_values']
                correct = int((pred == labels).sum())
                atomic_json(marker, dict(status='complete', model=key, policy=policy, n=len(labels), correct=correct,
                    accuracy_percent=100*correct/len(labels), checkpoint_sha256=plan['checkpoints'][key],
                    reused_predictions=provenance['n'] if provenance else 0,
                    new_predictions=len(labels)-(provenance['n'] if provenance else 0), reuse=provenance,
                    activation_clipped=clipped, activation_values=activation_values,
                    predictions_sha256=sha256_file(path), parts=parts,
                    elapsed_this_attempt_seconds=time.perf_counter()-started, weights=weight_rows if len(missing) else [],
                    native_integer_kernel=False))
                print('complete', key, policy, 100*correct/len(labels), flush=True)
                report(output, plan)
            del original, weight_model
        report(output, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', default='all')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--dataset-root', type=Path, default=DEFAULT_CIFAR_ROOT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        atomic_json(args.output/'failure.json',dict(error=repr(exc),time=time.time(),pid=os.getpid()))
        raise


if __name__ == '__main__':
    main()
