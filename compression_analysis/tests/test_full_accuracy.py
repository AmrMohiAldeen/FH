import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from compression_analysis import accuracy_validation as legacy
from compression_analysis import full_accuracy as fa


class AccuracyTests(unittest.TestCase):
    def test_legacy_policies_are_numerically_identical(self):
        class Network(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 3)
                self.norm = torch.nn.LayerNorm(3)
        for policy in legacy.POLICIES:
            torch.manual_seed(42); old = Network()
            torch.manual_seed(42); new = Network()
            legacy.apply_weights(old, policy); fa.apply_weights(new, policy)
            for a, b in zip(old.parameters(), new.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_factorial_policies_change_only_selected_factor(self):
        expected = {'dynamic_w8':(False,False), 'channel_all_w8':(True,False),
                    'tensor_keep1d_w8':(False,True), 'channel_w8':(True,True)}
        for name, (channel, preserve) in expected.items():
            spec = fa.policy_spec(name)
            self.assertEqual((spec['channel'],spec['preserve_1d']), (channel,preserve))
            wa = fa.policy_spec(name.replace('_w8','_wa8'))
            self.assertEqual({k:v for k,v in spec.items() if k!='activations'},
                             {k:v for k,v in wa.items() if k!='activations'})
            self.assertTrue(wa['activations'])

    def test_predictions_reject_population_and_class_corruption(self):
        with tempfile.TemporaryDirectory(dir=fa.ROOT) as folder:
            path = Path(folder)/'p.npz'; labels = np.array([0,1,2])
            fa.atomic_npz(path, ids=np.array([0,2]), labels=labels[[0,2]], predictions=np.array([1,2]))
            self.assertEqual(fa.load_predictions(path,labels)[0].tolist(),[0,2])
            with self.assertRaises(ValueError): fa.load_predictions(path,labels,np.array([0,1]))
            fa.atomic_npz(path, ids=np.array([0,0]), labels=np.array([0,0]), predictions=np.array([1,1]))
            with self.assertRaises(ValueError): fa.load_predictions(path,labels)
            fa.atomic_npz(path, ids=np.array([0]), labels=np.array([0]), predictions=np.array([10]))
            with self.assertRaises(ValueError): fa.load_predictions(path,labels)

    def test_complete_population_reuse_and_restart_need_no_inference(self):
        import argparse
        class Dataset:
            labels = np.arange(10000,dtype=np.int64)%10
            data = np.zeros((10000,3,1,1),dtype=np.uint8)
            mean = np.zeros((3,1,1),dtype=np.float32)
            std = np.ones((3,1,1),dtype=np.float32)
            batch_file = Path(fa.__file__)
        def prior(*args):
            return dict(summary=str(summary), n=10000),np.arange(10000),Dataset.labels.copy()
        with tempfile.TemporaryDirectory(dir=fa.ROOT) as folder:
            output=Path(folder)/'out'; summary=Path(folder)/'prior.json'
            summary.write_text(json.dumps(dict(activation_clipped=0,activation_values=0)))
            args=argparse.Namespace(output=output,models='resnet18',threads=1,
                                    dataset_root=Path(folder),plan_only=False)
            with patch.object(fa,'CIFAR10TestDataset',return_value=Dataset()), \
                 patch.object(fa.av,'training_calibration',return_value=(torch.zeros(1),{})), \
                 patch.object(fa,'prior_predictions',side_effect=prior), \
                 patch.object(fa,'load_model',side_effect=AssertionError('inference repeated')):
                fa.run(args); fa.run(args)
            status=fa.read_json(output/'status.json')
            self.assertEqual(status['status'],'complete')
            self.assertEqual(status['new_predictions'],0)
            self.assertEqual(status['reused_predictions'],110000)
            self.assertEqual(len((output/'ablation.csv').read_text().splitlines()),9)

    def test_independent_verifier_detects_incorrect_summary(self):
        from compression_analysis import verify_full_accuracy as verifier
        class Dataset:
            labels = np.array([0,1,2],dtype=np.int64)
            batch_file = Path(fa.__file__)
        with tempfile.TemporaryDirectory(dir=fa.ROOT) as folder:
            out=Path(folder); part=out/'part.npz'; path=out/'toy_fp32_predictions.npz'
            arrays=dict(ids=np.arange(3), labels=Dataset.labels, predictions=np.array([0,2,2]))
            fa.atomic_npz(part,**arrays,activation_clipped=np.array(0),activation_values=np.array(0))
            fa.atomic_npz(path,**arrays)
            fa.atomic_json(out/'plan.json',dict(models=['toy'],policies=['fp32'],population=[0,1,2],
                config=dict(dataset_sha256=fa.sha256_file(Dataset.batch_file)),checkpoints=dict(toy='checkpoint')))
            summary=dict(status='complete',checkpoint_sha256='checkpoint',n=3,correct=2,accuracy_percent=200/3,
                predictions_sha256=fa.sha256_file(path),reuse=None,reused_predictions=0,new_predictions=3,
                parts=[dict(file='part.npz',sha256=fa.sha256_file(part))],activation_clipped=0,activation_values=0)
            fa.atomic_json(out/'toy_fp32.json',summary)
            with patch.object(verifier,'CIFAR10TestDataset',return_value=Dataset()):
                self.assertEqual(verifier.verify(out)['status'],'passed')
                summary['correct']=3; fa.atomic_json(out/'toy_fp32.json',summary)
                with self.assertRaises(AssertionError): verifier.verify(out)


if __name__ == '__main__':
    unittest.main()
