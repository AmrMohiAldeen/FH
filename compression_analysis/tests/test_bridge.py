from __future__ import annotations

import unittest

import numpy as np

from compression_analysis.bridge import CompressionBridge


class CompressionBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bridge = CompressionBridge()

    def test_known_zero_block(self):
        result = self.bridge.compress(bytes(64), 64)
        self.assertEqual(result.bdi_sizes.tolist(), [1])
        self.assertEqual(result.fpc_sizes.tolist(), [22])
        self.assertEqual(result.best_sizes.tolist(), [1])
        self.assertEqual(result.bdi_modes.tolist(), [1])
        self.assertEqual(result.fpc_pattern_counts.tolist(), [[16, 0, 0, 0, 0, 0, 0, 0]])

    def test_supported_block_sizes_and_padding(self):
        for block_size in (32, 64, 128):
            with self.subTest(block_size=block_size):
                result = self.bridge.compress(bytes(range(19)), block_size)
                self.assertEqual(result.valid_bytes, 19)
                self.assertEqual(result.padded_bytes, block_size)
                self.assertEqual(result.padding_bytes, block_size - 19)
                self.assertEqual(result.bdi_sizes.size, 1)

    def test_batch_matches_direct_original_calls(self):
        rng = np.random.default_rng(20260920)
        for block_size in (32, 64, 128):
            blocks = rng.integers(0, 256, size=(25, block_size), dtype=np.uint8)
            result = self.bridge.compress(blocks.reshape(-1), block_size)
            for index, block in enumerate(blocks):
                with self.subTest(block_size=block_size, index=index):
                    self.assertEqual(int(result.bdi_sizes[index]), self.bridge.direct_one(block, block_size, 1))
                    self.assertEqual(int(result.fpc_sizes[index]), self.bridge.direct_one(block, block_size, 2))
                    self.assertEqual(int(result.best_sizes[index]), self.bridge.direct_one(block, block_size, 3))

    def test_empty_input(self):
        result = self.bridge.compress(b"", 64)
        self.assertEqual(result.padded_bytes, 0)
        self.assertEqual(result.bdi_sizes.size, 0)
        self.assertEqual(result.fpc_pattern_counts.shape, (0, 8))


if __name__ == "__main__":
    unittest.main()

