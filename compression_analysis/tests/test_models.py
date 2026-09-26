from __future__ import annotations

import importlib.util
import os
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
@unittest.skipUnless(os.environ.get("RUN_MODEL_TESTS") == "1", "set RUN_MODEL_TESTS=1 for checkpoint integration tests")
class ModelCheckpointTests(unittest.TestCase):
    def test_all_checkpoints_load_strictly_and_have_weights(self):
        from compression_analysis.models import MODEL_SPECS, iter_weight_parameters, load_model

        for key in MODEL_SPECS:
            with self.subTest(model=key):
                model, _, checkpoint = load_model(key)
                self.assertTrue(checkpoint.is_file())
                weights = list(iter_weight_parameters(model))
                self.assertGreater(len(weights), 0)
                self.assertTrue(all(name.rsplit(".", 1)[-1] == "weight" for name, _ in weights))
