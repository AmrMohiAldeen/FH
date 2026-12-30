"""Independently check saved accuracy populations, historical references and counts."""
import argparse
from pathlib import Path

import numpy as np

from .activations import CIFAR10TestDataset, DEFAULT_CIFAR_ROOT
from .util import sha256_file
from .weight_width_sweep import atomic_json, read_json


def verify(output, root=DEFAULT_CIFAR_ROOT, require_complete=True):
    plan = read_json(output/'plan.json')
    dataset = CIFAR10TestDataset(root)
    assert sha256_file(dataset.batch_file) == plan['config']['dataset_sha256']
    expected = np.asarray(plan['population'])
    labels = dataset.labels
    verified = []
    for model in plan['models']:
        for policy in plan['policies']:
            marker = output/f'{model}_{policy}.json'
            if not marker.exists():
                continue
            summary = read_json(marker)
            assert summary['status'] == 'complete'
            assert summary['checkpoint_sha256'] == plan['checkpoints'][model]
            path = output/f'{model}_{policy}_predictions.npz'
            assert sha256_file(path) == summary['predictions_sha256']
            with np.load(path, allow_pickle=False) as data:
                assert np.array_equal(data['ids'], expected)
                assert np.array_equal(data['labels'], labels)
                pred = data['predictions'].copy()
            assert pred.shape == labels.shape and np.all((pred >= 0) & (pred < 10))
            assert summary['n'] == len(labels)
            correct = int(np.count_nonzero(pred == labels))
            assert summary['correct'] == correct
            assert abs(summary['accuracy_percent'] - 100*correct/len(labels)) < 1e-10
            reconstructed = np.full(len(labels), -1, dtype=np.int64)
            clipped = values = reused = 0
            prior = summary['reuse']
            if prior:
                for name in ('summary', 'predictions'):
                    assert sha256_file(Path(prior[name])) == prior[name+'_sha256']
                record = read_json(prior['summary'])
                assert record['checkpoint_sha256'] == plan['checkpoints'][model]
                with np.load(prior['predictions'], allow_pickle=False) as data:
                    ids = data['ids']
                    assert len(np.unique(ids)) == len(ids)
                    assert np.array_equal(data['labels'], labels[ids])
                    reconstructed[ids] = data['predictions']
                reused = len(ids)
                clipped, values = record['activation_clipped'], record['activation_values']
            for part in summary['parts']:
                path = output/part['file']
                assert sha256_file(path) == part['sha256']
                with np.load(path, allow_pickle=False) as data:
                    ids = data['ids']
                    assert len(np.unique(ids)) == len(ids)
                    assert np.array_equal(data['labels'],labels[ids])
                    assert np.all(reconstructed[ids] == -1), 'overlapping parts'
                    reconstructed[ids] = data['predictions']
                    clipped += int(data['activation_clipped'])
                    values += int(data['activation_values'])
            assert np.array_equal(pred,reconstructed)
            assert summary['reused_predictions'] == reused
            assert summary['new_predictions'] == len(labels)-reused
            assert (summary['activation_clipped'],summary['activation_values']) == (clipped,values)
            verified.append(dict(model=model, policy=policy, correct=correct, reused=reused))
    complete = len(verified) == len(plan['models'])*len(plan['policies'])
    result = dict(status='passed' if complete else 'partial', verified=len(verified),
                  planned=len(plan['models'])*len(plan['policies']),
                  predictions=sum(len(labels) for _ in verified),
                  reused_predictions=sum(r['reused'] for r in verified),
                  checks='Data/checkpoint identities; artifact hashes; unique exact population; labels/classes; independent correctness; partition reconstruction; clipping totals')
    atomic_json(output/('verification.json' if complete else 'verification_partial.json'), result)
    if require_complete and not complete:
        raise ValueError(f'Only {len(verified)} evaluations complete')
    print(result,flush=True)
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('Results3/full_accuracy_20261019'))
    parser.add_argument('--dataset-root',type=Path,default=DEFAULT_CIFAR_ROOT)
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    verify(args.output,args.dataset_root,not args.allow_partial)
