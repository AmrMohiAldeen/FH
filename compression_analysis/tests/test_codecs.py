from __future__ import annotations

import os
import unittest

from compression_analysis.codecs import decode, encode, encode_bdi, encode_fpc


class LosslessCodecTests(unittest.TestCase):
    def test_fpc_preserves_special_bit_patterns(self):
        words = (0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC12345, 1, 0x80000001)
        raw = b"".join(word.to_bytes(4, "little") for word in words)
        encoded = encode_fpc(raw)
        self.assertEqual(decode(encoded), raw)
        encoded.validate_accounting()

    def test_fpc_patterns(self):
        words = [0] * 8 + [7, 0x7F, 0x1234, 0x12340000, 0xFF80007F, 0xABABABAB, 0x12345678, 0]
        encoded = encode_fpc(b"".join(word.to_bytes(4, "little") for word in words))
        self.assertEqual(encoded.selected_mode, "fpc")
        for pattern in ("000", "001", "010", "011", "100", "101", "110", "111"):
            self.assertGreater(encoded.details[f"pattern_{pattern}_count"], 0)

    def test_bdi_modes_and_selectors(self):
        raw = b"".join((0x1234567800000000 + index * 7).to_bytes(8, "little") for index in range(8))
        encoded = encode_bdi(raw)
        self.assertEqual(encoded.selected_mode, "base8_delta1")
        self.assertEqual(decode(encoded), raw)
        self.assertEqual(encoded.base_selector_bits, 8)

    def test_fuzz_all_logical_sizes(self):
        for size in (2, 4, 8, 16, 32, 64, 128, 256, 512):
            for codec in ("fpc", "bdi"):
                for raw in (bytes(size), os.urandom(size)):
                    encoded = encode(codec, raw)
                    self.assertEqual(decode(encoded), raw)
                    encoded.validate_accounting()


if __name__ == "__main__":
    unittest.main()
