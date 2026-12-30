import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np
import torch

from compression_analysis import checkpoint_audit as audit
from compression_analysis.models import MODEL_ROOT, WORKSPACE_ROOT


class CheckpointAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        sys.path.insert(0, str(MODEL_ROOT))
        from cifar10_models.convnextv2 import ConvNeXtV2
        cls.constructor = staticmethod(ConvNeXtV2)

    def model(self):
        return self.constructor(dims=[4, 8, 16, 32]).eval()

    def test_default_markers_detect_updated_affine_and_grn_parameters(self):
        model = self.model()
        before = audit.initialization_signature(model)
        self.assertEqual(before['default_marker_tensors'], before['unchanged_default_marker_tensors'])
        with torch.no_grad():
            model.stages[0][0].grn.gamma.fill_(.1)
            model.stem_norm.weight[0] = 1.1
            model.head.bias[0] = .1
        after = audit.initialization_signature(model)
        self.assertEqual(after['unchanged_default_marker_tensors'], before['default_marker_tensors'] - 3)

    def test_functional_forward_handles_nondefault_grn_and_affine_weights(self):
        torch.manual_seed(17)
        model = self.model()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if 'grn' in name or name.endswith('bias'):
                    p.uniform_(-.1, .1)
            x = torch.randn(3, 3, 32, 32)
            torch.testing.assert_close(model(x), audit.functional_forward(model.state_dict(), x), rtol=1e-5, atol=1e-6)

    def test_restart_reuses_logits_and_rejects_modified_committed_batch(self):
        class Counter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                return torch.arange(10, dtype=torch.float32).expand(len(x), -1)

        with tempfile.TemporaryDirectory(dir=WORKSPACE_ROOT) as folder:
            out = Path(folder)
            model = Counter()
            data = np.zeros((3, 3, 32, 32), np.uint8)
            labels = np.array([9, 1, 9])
            args = (model, data, labels, [0, 1, 2], out, 'test', 'original_cifar10', 2)
            first, pred = audit.evaluate(*args)
            self.assertEqual(first['correct'], 2)
            self.assertEqual(model.calls, 2)
            audit.evaluate(*args)
            self.assertEqual(model.calls, 2)
            path = out/'parts/test_00000.npz'
            with np.load(path) as part:
                saved = {k:part[k].copy() for k in part.files}
            saved['logits'][0, 0] = 100
            np.savez_compressed(path, **saved)
            with self.assertRaisesRegex(ValueError, 'Changed saved logits'):
                audit.evaluate(*args)


if __name__ == '__main__':
    unittest.main()
