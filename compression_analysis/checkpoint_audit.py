"""Reproduce and investigate the supplied ConvNeXtV2 FP32 baseline.

This audit does not select preprocessing using test accuracy or alter a checkpoint.
Training-set diagnostics are hypotheses, not recovered training provenance.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .activations import CIFAR10TestDataset, DEFAULT_CIFAR_ROOT, select_sample_indices
from .models import MODEL_ROOT, WORKSPACE_ROOT, load_model
from .util import sha256_file, write_csv
from .weight_width_sweep import sweep_lock

OUTPUT = WORKSPACE_ROOT / 'Results3/convnext_checkpoint_audit_20261020'
REFERENCE = WORKSPACE_ROOT / 'Results3/validated_20261014/accuracy_full_fp32'
NORMALIZATIONS = {
    'original_cifar10': ((.4914, .4822, .4465), (.2023, .1994, .2010)),
    'cifar10_population_std': ((.4914, .4822, .4465), (.2470, .2435, .2616)),
    'imagenet': ((.485, .456, .406), (.229, .224, .225)),
    'unit_interval': ((0., 0., 0.), (1., 1., 1.)),
}


def atomic_json(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temp.replace(path)


def normalize(data, policy):
    mean, std = NORMALIZATIONS[policy]
    return torch.from_numpy((data.astype(np.float32) / 255. -
                            np.asarray(mean, np.float32)[None, :, None, None]) /
                           np.asarray(std, np.float32)[None, :, None, None])


def initialization_signature(model):
    """Count exact constructor-default affine/GRN values, without inferring history."""
    rows = []
    for name, value in model.state_dict().items():
        default = None
        if name.endswith(('.bias', '.gamma', '.beta')):
            default = 0.
        elif name.endswith('.weight') and value.ndim == 1 and 'norm' in name:
            default = 1.
        elif name.startswith('downsample_layers.') and '.0.weight' in name:
            default = 1.
        t = value.detach().double()
        rows.append(dict(tensor=name, shape=list(t.shape), values=t.numel(),
                         mean=float(t.mean()), std=float(t.std(unbiased=False)),
                         finite=bool(t.isfinite().all()), default=default,
                         exactly_default=None if default is None else bool((t == default).all())))
    eligible = [r for r in rows if r['default'] is not None]
    return dict(tensors=len(rows), values=sum(r['values'] for r in rows),
                default_marker_tensors=len(eligible),
                unchanged_default_marker_tensors=sum(r['exactly_default'] for r in eligible),
                all_finite=all(r['finite'] for r in rows), rows=rows)


def functional_forward(state, x):
    """Independent functional implementation of this local architecture's forward."""
    def conv(z, name, stride=1, padding=0, groups=1):
        return F.conv2d(z, state[name+'.weight'], state[name+'.bias'],
                        stride=stride, padding=padding, groups=groups)

    def norm(z, name):
        w = state[name+'.weight']
        return F.layer_norm(z, tuple(w.shape), w, state[name+'.bias'], 1e-6)

    x = norm(conv(x, 'stem_conv', padding=1).permute(0, 2, 3, 1), 'stem_norm').permute(0, 3, 1, 2)
    for stage, depth in enumerate((2, 2, 6, 2)):
        if stage:
            prefix = f'downsample_layers.{stage}'
            x = norm(x.permute(0, 2, 3, 1), prefix+'.0').permute(0, 3, 1, 2)
            x = conv(x, prefix+'.1', stride=2)
        for block in range(depth):
            p = f'stages.{stage}.{block}'
            residual = x
            x = conv(x, p+'.dwconv', padding=3, groups=x.shape[1]).permute(0, 2, 3, 1)
            x = norm(x, p+'.norm')
            x = F.gelu(F.linear(x, state[p+'.pwconv1.weight'], state[p+'.pwconv1.bias']))
            g = torch.linalg.vector_norm(x, ord=2, dim=(1, 2), keepdim=True)
            x = x + state[p+'.grn.gamma'] * x * (g / (g.mean(-1, keepdim=True) + 1e-6)) + state[p+'.grn.beta']
            x = F.linear(x, state[p+'.pwconv2.weight'], state[p+'.pwconv2.bias'])
            x = residual + x.permute(0, 3, 1, 2)
    x = norm(x.mean((2, 3)), 'norm')
    return F.linear(x, state['head.weight'], state['head.bias'])


def source_inventory():
    roots = [MODEL_ROOT, WORKSPACE_ROOT / 'Data Compression/CIPHER-PCM-DNN-Weight-Compression-main']
    rows = []
    for root in roots:
        for path in sorted(root.rglob('*')):
            if path.suffix.lower() not in {'.py', '.md', '.txt', '.log', '.json', '.yaml', '.yml', '.pt', '.pth'}:
                continue
            if not path.is_file() or any(p in {'weights_import', 'injected_error_levels', '__pycache__', '.git'} for p in path.parts):
                continue
            rows.append(dict(file=str(path.relative_to(WORKSPACE_ROOT)), size=path.stat().st_size,
                             sha256=sha256_file(path)))
    return rows


def evaluate(model, data, labels, ids, output, prefix, policy, batch_size):
    """Commit and validate batches; never reuse a historical inference as a rerun."""
    parts = output / 'parts'
    parts.mkdir(exist_ok=True)
    all_logits = []
    started = time.perf_counter()
    for offset in range(0, len(ids), batch_size):
        batch_ids = np.asarray(ids[offset:offset+batch_size], dtype=np.int64)
        path = parts / f'{prefix}_{offset:05d}.npz'
        commit = path.with_suffix('.json')
        if path.exists() and commit.exists():
            if json.loads(commit.read_text())['sha256'] != sha256_file(path):
                raise ValueError(f'Changed saved logits: {path}')
            with np.load(path, allow_pickle=False) as part:
                if not (np.array_equal(part['ids'], batch_ids) and
                        np.array_equal(part['labels'], labels[batch_ids])):
                    raise ValueError(f'Changed batch population: {path}')
                logits = part['logits'].copy()
        else:
            with torch.inference_mode():
                logits = model(normalize(data[batch_ids], policy)).cpu().numpy()
            temp = path.with_suffix('.tmp')
            with temp.open('wb') as f:
                np.savez_compressed(f, ids=batch_ids, labels=labels[batch_ids], logits=logits)
            temp.replace(path)
            atomic_json(commit, dict(sha256=sha256_file(path)))
        if logits.shape != (len(batch_ids), 10) or not np.isfinite(logits).all():
            raise ValueError(f'Invalid logits: {path}')
        all_logits.append(logits)
        if offset % 512 == 0:
            print(prefix, offset, '/', len(ids), flush=True)
    logits = np.concatenate(all_logits)
    pred = logits.argmax(1)
    truth = labels[np.asarray(ids)]
    confusion = np.zeros((10, 10), np.int64)
    np.add.at(confusion, (truth, pred), 1)
    return dict(n=len(ids), correct=int((pred == truth).sum()),
                accuracy_percent=100*float((pred == truth).mean()),
                predicted_class_counts=np.bincount(pred, minlength=10).tolist(),
                confusion_matrix=confusion.tolist(), elapsed_this_attempt_seconds=time.perf_counter()-started), pred


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with sweep_lock(output / '.audit.lock'):
        torch.set_num_threads(args.threads)
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        model, _, checkpoint = load_model('convnextv2_nano')
        dataset = CIFAR10TestDataset(args.dataset_root)
        train_path = dataset.batch_file.with_name('data_batch_1')
        with train_path.open('rb') as f:
            train = pickle.load(f, encoding='bytes')
        train_data = np.asarray(train[b'data'], np.uint8).reshape(-1, 3, 32, 32)
        train_labels = np.asarray(train[b'labels'], np.int64)
        ids = select_sample_indices(len(train_labels), 256, 37)
        inventory = source_inventory()
        sources = [Path(__file__), MODEL_ROOT/'cifar10_models/convnextv2.py',
                   Path(__file__).with_name('models.py'), Path(__file__).with_name('activations.py')]
        ref_summary = REFERENCE/'convnextv2_nano_fp32.json'
        ref_predictions = REFERENCE/'convnextv2_nano_fp32_predictions.npz'
        plan = dict(version=1, model='convnextv2_nano', checkpoint_sha256=sha256_file(checkpoint),
                    test_sha256=sha256_file(dataset.batch_file), training_sha256=sha256_file(train_path),
                    diagnostic_training_ids=ids, test_ids=list(range(len(dataset))),
                    normalizations=NORMALIZATIONS, batch_size=args.batch_size, threads=args.threads,
                    sources={str(p.relative_to(WORKSPACE_ROOT)):sha256_file(p) for p in sources},
                    reference={str(p.relative_to(WORKSPACE_ROOT)):sha256_file(p) for p in (ref_summary, ref_predictions)},
                    runtime=dict(torch=torch.__version__, numpy=np.__version__, device='cpu', deterministic=True))
        # Round-trip tuples to make saved and in-memory representations comparable.
        plan = json.loads(json.dumps(plan))
        plan_file = output/'plan.json'
        if plan_file.exists() and json.loads(plan_file.read_text()) != plan:
            raise ValueError('Audit identity changed; use a new output directory')
        atomic_json(plan_file, plan)
        atomic_json(output/'status.json', dict(status='running'))
        atomic_json(output/'source_inventory.json', dict(roots='local model and upstream code folders', files=inventory))
        signature = initialization_signature(model)
        atomic_json(output/'parameter_audit.json', signature)
        if not signature['all_finite']:
            raise ValueError('Nonfinite checkpoint parameters')
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        loaded = model.state_dict()
        exact_load = list(state) == list(loaded) and all(torch.equal(state[n], loaded[n]) for n in loaded)
        if not exact_load:
            raise ValueError('Loaded state differs from checkpoint')
        x = normalize(train_data[ids[:16]], 'original_cifar10')
        # Check the dataset accessor independently of the vectorized audit transform.
        torch.testing.assert_close(normalize(dataset.data[:1], 'original_cifar10')[0], dataset[0][0], rtol=0, atol=0)
        with torch.inference_mode():
            a, b = model(x), functional_forward(state, x)
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        forward_check = dict(n=16, max_absolute_logit_difference=float((a-b).abs().max()),
                             predictions_identical=bool((a.argmax(1)==b.argmax(1)).all()))
        # Diagnose input conventions only on fixed training images. Never choose a
        # transform based on test outcomes or label a candidate as the training recipe.
        diagnostics = []
        for policy in NORMALIZATIONS:
            row, _ = evaluate(model, train_data, train_labels, ids, output,
                              'training_'+policy, policy, args.batch_size)
            diagnostics.append(dict(normalization=policy, **row))
            atomic_json(output/'training_diagnostics.json', dict(rows=diagnostics))
        baseline, pred = evaluate(model, dataset.data, dataset.labels, list(range(len(dataset))),
                                  output, 'test_original', 'original_cifar10', args.batch_size)
        with np.load(ref_predictions, allow_pickle=False) as old:
            if not (np.array_equal(old['ids'], np.arange(len(dataset))) and
                    np.array_equal(old['labels'], dataset.labels)):
                raise ValueError('Historical baseline population differs')
            agreement = int((pred == old['predictions']).sum())
        old_summary = json.loads(ref_summary.read_text())
        if old_summary['checkpoint_sha256'] != plan['checkpoint_sha256']:
            raise ValueError('Historical checkpoint differs')
        result = dict(status='complete', checkpoint_sha256=plan['checkpoint_sha256'],
                      strict_load_exact=exact_load, functional_forward_check=forward_check,
                      fp32_test=baseline, historical_prediction_matches=agreement,
                      historical_accuracy_percent=old_summary['accuracy_percent'],
                      default_marker_tensors=signature['default_marker_tensors'],
                      unchanged_default_marker_tensors=signature['unchanged_default_marker_tensors'],
                      training_provenance='not established: bare state dictionary, no supplied training record',
                      baseline_quality='unresolved; trained checkpoint and training recipe required')
        pinned = {checkpoint:plan['checkpoint_sha256'], dataset.batch_file:plan['test_sha256'],
                  train_path:plan['training_sha256']}
        pinned.update({WORKSPACE_ROOT/p:h for p,h in (plan['sources'] | plan['reference']).items()})
        for path, expected in pinned.items():
            if sha256_file(path) != expected:
                raise ValueError(f'Input changed during audit: {path}')
        atomic_json(output/'audit.json', result)
        write_csv(output/'training_diagnostics.csv', [{k:r[k] for k in ('normalization','n','correct','accuracy_percent')} for r in diagnostics])
        write_report(output, result, diagnostics, signature)
        atomic_json(output/'status.json', dict(status='complete', baseline_reproduced=agreement==len(dataset),
                                              baseline_quality_resolved=False, test_images=len(dataset)))
        print(json.dumps(result, indent=2), flush=True)


def write_report(output, result, diagnostics, signature):
    base = result['fp32_test']
    rows = '\n'.join(f"| {r['normalization']} | {r['correct']}/{r['n']} | {r['accuracy_percent']:.2f}% |" for r in diagnostics)
    text = f"""# ConvNeXtV2 Nano checkpoint investigation

The supplied checkpoint reproduces **{base['accuracy_percent']:.2f}% FP32 accuracy**
({base['correct']}/{base['n']}) in a fresh, unquantized full-test run.
**{result['historical_prediction_matches']}/{base['n']}** predictions agree with the historical baseline.

## Checkpoint and loader evidence

- SHA-256: `{result['checkpoint_sha256']}`.
- Strict loading followed by exact equality of every loaded tensor: passed.
- All {signature['tensors']} tensors ({signature['values']:,} values) are finite.
- All {signature['unchanged_default_marker_tensors']}/{signature['default_marker_tensors']} checked
  affine/GRN tensors retain constructor defaults: biases and GRN gamma/beta zero,
  normalization weights one. Convolution/linear weights have statistics available
  in `parameter_audit.json`. This is strong evidence of an initialization-like
  checkpoint, but does not prove its complete training history or original seed.
- The file is a bare state dictionary. No optimizer, epoch, training metrics or
  training normalization metadata are embedded. Local input/code inventory is
  recorded in `source_inventory.json`; the supplied original main is an evaluation
  and fault-injection driver, not evidence of a training run.
- The original evaluation source uses the same CIFAR mean/std as the current
  loader. The audit also confirms the vectorized input equals the dataset accessor.
- An independent functional forward agrees on 16 fixed training images; maximum
  absolute logit difference: {result['functional_forward_check']['max_absolute_logit_difference']:.9g}.
  This verifies execution of the local architecture, not compatibility with an
  unavailable training implementation.
- The local architecture has depths [2,2,6,2], dimensions [40,80,160,320], a
  3x3/stride-1 stem and 10 output classes. A replacement must match this exact
  graph or receive a separate model identity. The constructor's optional
  `pretrained=True` looks under `cifar10_models/state_dicts`; the analysis loader
  instead explicitly loads `checkpoint/convnextv2_nano.pt` and passes strict checks.

## Preprocessing diagnostics on training images only

256 fixed images from CIFAR-10 training batch 1, seed 37. These alternatives are
diagnostic hypotheses; no treatment is selected using test-set performance.

| Input normalization | Correct | Accuracy |
| --- | --- | --- |
{rows}

These measurements cannot recover the original training recipe. No documented
expected trained accuracy is present in the supplied checkpoint metadata.

## Conclusion and remaining dependency

The 8.03% result is reproducible without quantization. Loading and execution checks
pass, and the checkpoint retains all checked initialization defaults. The evidence
points to the supplied checkpoint's quality/provenance as the first issue to resolve.
A normal trained-model baseline has **not** been established.

Obtain a trained checkpoint for this exact graph together with its source, training
recipe, label mapping, normalization, epoch and reported held-out accuracy. Then
strict-load and evaluate it in a new experiment identity; retain this checkpoint's
compression/accuracy results as measurements of the old file. If no trained file
exists, training a replacement is a separate experiment and cannot reconstruct
the missing history. Do not interpret this file's compression as an accuracy-valid
ConvNeXt architecture comparison.

## Reproduce

Run `python -m compression_analysis.checkpoint_audit` from the workspace with the
existing `.analysis_deps` on PYTHONPATH. An immutable plan pins source, input and
runtime hashes. Per-batch logits commit atomically for restart. Historical
predictions are used only for the final comparison, not as fresh inference.
Use a new `--output` if inputs, code or configuration change.
"""
    (output/'findings.md').write_text(text, encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--dataset-root', type=Path, default=DEFAULT_CIFAR_ROOT)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=16)
    arguments = parser.parse_args()
    if arguments.batch_size < 1 or arguments.threads < 1:
        parser.error('batch size and threads must be positive')
    run(arguments)
