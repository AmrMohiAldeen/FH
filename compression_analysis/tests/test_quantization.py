from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from compression_analysis.quantization import parse_representations


class RepresentationParsingTests(unittest.TestCase):
    def test_parse_is_ordered_and_unique(self):
        self.assertEqual(parse_representations("fp32,int8,fp32,int32,int16"), ["fp32", "int8", "int32", "int16"])

    def test_invalid_representation(self):
        with self.assertRaises(ValueError):
            parse_representations("fp64")


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class QuantizationTests(unittest.TestCase):
    def test_quantization_is_deterministic_and_clamped(self):
        import torch
        from compression_analysis.quantization import dynamic_fixed_point

        tensor = torch.tensor([-1000.0, -1.0, 0.0, 1.0, 1000.0])
        first = dynamic_fixed_point(tensor, 8)
        second = dynamic_fixed_point(tensor, 8)
        np.testing.assert_array_equal(first.values, second.values)
        self.assertEqual(first.values.dtype, np.dtype("int8"))
        self.assertGreaterEqual(int(first.values.min()), -128)
        self.assertLessEqual(int(first.values.max()), 127)

    def test_int32_uses_same_policy_without_endpoint_overflow(self):
        import torch
        from compression_analysis.quantization import dynamic_fixed_point

        result = dynamic_fixed_point(torch.tensor([-1.0, 0.0, 1.0]), 32)
        self.assertEqual(result.values.dtype, np.dtype("<i4"))
        self.assertEqual(result.zero_point, 0)
        self.assertGreater(int(result.values[-1]), 0)


if __name__ == "__main__":
    unittest.main()
