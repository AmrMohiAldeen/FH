from __future__ import annotations

import importlib.util
import gc
import unittest
import weakref

import numpy as np

from compression_analysis.activations import (
    ActivationAccumulator,
    CIFAR10TestDataset,
    DEFAULT_CIFAR_ROOT,
    select_sample_indices,
    tensor_statistics,
)
from compression_analysis.bridge import CompressionBridge
from compression_analysis.hooks import ActivationHookManager, extract_tensors


class SampleSelectionTests(unittest.TestCase):
    def test_selection_is_deterministic_unique_and_sorted(self):
        first = select_sample_indices(10000, 100, 1234)
        second = select_sample_indices(10000, "100", 1234)
        self.assertEqual(first, second)
        self.assertEqual(first, sorted(first))
        self.assertEqual(len(first), len(set(first)))

    def test_all_selects_complete_ordered_split(self):
        self.assertEqual(select_sample_indices(4, "all", 999), [0, 1, 2, 3])

    def test_invalid_sample_count(self):
        with self.assertRaises(ValueError):
            select_sample_indices(10, 11, 0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class ActivationTensorTests(unittest.TestCase):
    def test_nested_extraction_is_stable_and_deduplicated(self):
        import torch
        tensor = torch.tensor([1.0])
        other = torch.tensor([2.0])
        extracted = list(extract_tensors((tensor, [tensor, {"z": other}], "ignored")))
        self.assertEqual([path for path, _ in extracted], ["0", "1.1.z"])
        self.assertIs(extracted[0][1], tensor)

    def test_zero_and_quantization_induced_zero_statistics(self):
        import torch
        source = torch.tensor([-0.1, 0.0, 0.1, 2.0])
        represented = np.array([0, 0, 1, 2], dtype=np.int8)
        stats = tensor_statistics(source, represented)
        self.assertAlmostEqual(stats["fp32_zero_fraction"], 0.25)
        self.assertAlmostEqual(stats["representation_zero_fraction"], 0.5)
        self.assertAlmostEqual(stats["quantization_induced_zero_fraction"], 0.25)
        self.assertEqual(stats["quantization_induced_zero_count"], 1)

    def test_pre_hook_preserves_true_input_for_inplace_relu(self):
        import torch
        import torch.nn as nn

        model = nn.Sequential(nn.ReLU(inplace=True))
        captures = []
        manager = ActivationHookManager(model, captures.append)
        with manager:
            manager.sample_index = 7
            model(torch.tensor([[-1.0, 2.0]]))
            self.assertGreater(manager.active_handle_count, 0)
        self.assertEqual(manager.active_handle_count, 0)
        relu = [capture for capture in captures if capture.metadata.module_name == "0"]
        before = next(capture.tensor for capture in relu if capture.tensor_role == "input")
        after = next(capture.tensor for capture in relu if capture.tensor_role == "output")
        np.testing.assert_array_equal(before.numpy(), np.array([[-1.0, 2.0]], dtype=np.float32))
        np.testing.assert_array_equal(after.numpy(), np.array([[0.0, 2.0]], dtype=np.float32))
        self.assertEqual({capture.invocation_index for capture in relu}, {0})

    def test_reused_module_invocations_are_distinguished(self):
        import torch
        import torch.nn as nn

        class Reused(nn.Module):
            def __init__(self):
                super().__init__()
                self.relu = nn.ReLU()

            def forward(self, value):
                return self.relu(self.relu(value))

        captures = []
        manager = ActivationHookManager(Reused(), captures.append)
        with manager:
            manager.sample_index = 3
            manager.model(torch.tensor([[-1.0, 2.0]]))
        invocations = {capture.invocation_index for capture in captures if capture.metadata.module_name == "relu"}
        self.assertEqual(invocations, {0, 1})

    def test_streaming_callback_does_not_retain_activation_tensors(self):
        import torch
        import torch.nn as nn

        references = []
        manager = ActivationHookManager(nn.Sequential(nn.ReLU()), lambda captured: references.append(weakref.ref(captured.tensor)))
        with manager, torch.inference_mode():
            manager.sample_index = 0
            output = manager.model(torch.randn(4, 4))
        del output
        gc.collect()
        self.assertTrue(references)
        self.assertTrue(all(reference() is None for reference in references))

    def test_cifar_loader_shape_and_normalization(self):
        dataset = CIFAR10TestDataset(DEFAULT_CIFAR_ROOT)
        image, label = dataset[0]
        self.assertEqual(len(dataset), 10000)
        self.assertEqual(tuple(image.shape), (3, 32, 32))
        self.assertEqual(str(image.dtype), "torch.float32")
        self.assertIsInstance(label, int)

    def test_activation_aggregate_totals(self):
        import torch
        source = torch.zeros(16)
        represented = np.zeros(16, dtype=np.float32)
        stats = tensor_statistics(source, represented)
        byte_values = np.frombuffer(represented.astype("<f4").tobytes(), dtype=np.uint8)
        result = CompressionBridge().compress(byte_values, 64)
        accumulator = ActivationAccumulator(64)
        accumulator.update(result, 16, stats, byte_values)
        accumulator.update(result, 16, stats, byte_values)
        rows = accumulator.rows({"model": "test"})
        self.assertEqual(accumulator.aggregate.valid_bytes, 128)
        self.assertEqual(accumulator.aggregate.padded_bytes, 128)
        self.assertEqual(accumulator.aggregate.element_count, 32)
        self.assertEqual(accumulator.tensor_count, 2)
        self.assertTrue(all(row["element_count"] == 32 for row in rows))


if __name__ == "__main__":
    unittest.main()
