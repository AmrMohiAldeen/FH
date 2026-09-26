from __future__ import annotations

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class LayerMetadataTests(unittest.TestCase):
    def test_convolution_families_use_module_metadata(self):
        import torch.nn as nn
        from compression_analysis.layer_metadata import classify_module

        self.assertEqual(classify_module("a", nn.Conv2d(4, 8, 1)).layer_family, "conv_1x1")
        self.assertEqual(classify_module("b", nn.Conv2d(4, 8, 3)).layer_family, "conv_3x3")
        depthwise = classify_module("c", nn.Conv2d(4, 8, 3, groups=4))
        self.assertEqual(depthwise.layer_family, "depthwise_conv")
        self.assertEqual(depthwise.groups, 4)
        self.assertEqual(depthwise.in_channels, 4)
        self.assertEqual(depthwise.out_channels, 8)

    def test_activation_and_normalization_families(self):
        import torch.nn as nn
        from compression_analysis.layer_metadata import classify_module

        self.assertEqual(classify_module("relu", nn.ReLU()).layer_family, "activation_relu")
        self.assertEqual(classify_module("gelu", nn.GELU()).layer_family, "activation_gelu")
        self.assertEqual(classify_module("norm", nn.LayerNorm(4)).layer_family, "normalization")


if __name__ == "__main__":
    unittest.main()
