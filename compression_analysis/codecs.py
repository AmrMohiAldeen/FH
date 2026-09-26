"""Lossless FPC and BDI block codecs used by the Phase 1 experiment.

The canonical transforms follow Alameldeen & Wood's FPC word patterns and
Pekhimenko et al.'s BDI organizations.  ``F1``/``B1`` framing is local to this
project: two magic bytes, one mode byte, and a little-endian uint32 source
length.  Canonical bit fields are packed least-significant bit first.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Iterable


FRAME = struct.Struct("<2sBI")
FRAME_BITS = FRAME.size * 8
FORMAT_VERSION = 1
FPC_PATTERNS = tuple(f"{value:03b}" for value in range(8))


class _BitWriter:
    def __init__(self) -> None:
        self.bits: list[int] = []

    def write(self, value: int, width: int) -> None:
        if width < 0 or value < 0 or value >= (1 << width if width else 1):
            raise ValueError(f"value {value} does not fit {width} bits")
        self.bits.extend((value >> bit) & 1 for bit in range(width))

    def write_bytes(self, value: bytes) -> None:
        for byte in value:
            self.write(byte, 8)

    def extend(self, other: "_BitWriter") -> None:
        self.bits.extend(other.bits)

    def to_bytes(self) -> tuple[bytes, int]:
        padding = (-len(self.bits)) % 8
        bits = self.bits + [0] * padding
        result = bytearray(len(bits) // 8)
        for index, bit in enumerate(bits):
            result[index // 8] |= bit << (index % 8)
        return bytes(result), padding


class _BitReader:
    def __init__(self, data: bytes, start: int = 0) -> None:
        self.data = data
        self.position = start

    def read(self, width: int) -> int:
        if self.position + width > len(self.data) * 8:
            raise ValueError("truncated encoded bit stream")
        value = 0
        for bit in range(width):
            value |= ((self.data[self.position // 8] >> (self.position % 8)) & 1) << bit
            self.position += 1
        return value

    def read_bytes(self, width: int) -> bytes:
        return bytes(self.read(8) for _ in range(width))


@dataclass(frozen=True)
class EncodedBlock:
    codec: str
    encoded: bytes
    payload_bits: int
    mode_or_prefix_bits: int
    base_selector_bits: int
    framing_bits: int
    alignment_padding_bits: int
    selected_mode: str
    details: dict[str, object] = field(default_factory=dict)

    @property
    def metadata_bits(self) -> int:
        return (
            self.mode_or_prefix_bits
            + self.base_selector_bits
            + self.alignment_padding_bits
        )

    @property
    def canonical_codec_bits(self) -> int:
        return self.payload_bits + self.metadata_bits

    @property
    def canonical_codec_bytes(self) -> int:
        return (self.canonical_codec_bits + 7) // 8

    @property
    def serialization_wrapper_bits(self) -> int:
        return self.total_encoded_bits - self.canonical_codec_bits

    @property
    def serialized_stream_bits(self) -> int:
        return self.total_encoded_bits

    @property
    def serialized_stream_bytes(self) -> int:
        return self.total_encoded_bytes

    @property
    def total_encoded_bits(self) -> int:
        return len(self.encoded) * 8

    @property
    def total_encoded_bytes(self) -> int:
        return len(self.encoded)

    def validate_accounting(self) -> None:
        if self.canonical_codec_bits != self.canonical_codec_bytes * 8:
            raise AssertionError(
                f"{self.codec} canonical accounting is not byte aligned"
            )
        if self.canonical_codec_bits + self.serialization_wrapper_bits != self.total_encoded_bits:
            raise AssertionError(f"{self.codec} serialization accounting mismatch")
        if self.serialization_wrapper_bits < 0:
            raise AssertionError(f"{self.codec} negative serialization wrapper")
        if self.framing_bits != self.serialization_wrapper_bits:
            raise AssertionError(f"{self.codec} framing component mismatch")
        if (self.total_encoded_bits + 7) // 8 != len(self.encoded):
            raise AssertionError("emitted byte length does not match bit length")


def _signed(value: int, width_bits: int) -> int:
    sign = 1 << (width_bits - 1)
    return value - (1 << width_bits) if value & sign else value


def _fits_signed(value: int, width_bits: int) -> bool:
    return -(1 << (width_bits - 1)) <= value <= (1 << (width_bits - 1)) - 1


def _sign_extend_payload(value: int, width_bits: int) -> int:
    return value & ((1 << width_bits) - 1)


def _fpc_word_pattern(word: int) -> tuple[int, int, int]:
    signed_word = _signed(word, 32)
    if _fits_signed(signed_word, 4):
        return 1, word & 0xF, 4
    if _fits_signed(signed_word, 8):
        return 2, word & 0xFF, 8
    if _fits_signed(signed_word, 16):
        return 3, word & 0xFFFF, 16
    if word & 0xFFFF == 0:
        return 4, (word >> 16) & 0xFFFF, 16
    low = _signed(word & 0xFFFF, 16)
    high = _signed((word >> 16) & 0xFFFF, 16)
    if _fits_signed(low, 8) and _fits_signed(high, 8):
        return 5, (word & 0xFF) | (((word >> 16) & 0xFF) << 8), 16
    byte = word & 0xFF
    if word == byte * 0x01010101:
        return 6, byte, 8
    return 7, word, 32


def encode_fpc(source: bytes) -> EncodedBlock:
    """Encode one independent block using canonical FPC patterns plus F1 framing."""
    source = bytes(source)
    if len(source) > 0xFFFFFFFF:
        raise ValueError("block is too large for F1 framing")

    counts = {name: 0 for name in FPC_PATTERNS}
    compressed_body: bytes | None = None
    prefix_bits = payload_bits = padding = 0
    if source and len(source) % 4 == 0:
        words = [int.from_bytes(source[pos:pos + 4], "little") for pos in range(0, len(source), 4)]
        prefixes = _BitWriter()
        payload = _BitWriter()
        index = 0
        while index < len(words):
            if words[index] == 0:
                run = 1
                while index + run < len(words) and words[index + run] == 0 and run < 8:
                    run += 1
                prefixes.write(0, 3)
                prefixes.write(run - 1, 3)
                prefix_bits += 6
                counts["000"] += run
                index += run
                continue
            pattern, value, width = _fpc_word_pattern(words[index])
            prefixes.write(pattern, 3)
            payload.write(value, width)
            prefix_bits += 3
            payload_bits += width
            counts[f"{pattern:03b}"] += 1
            index += 1
        body = _BitWriter()
        body.extend(prefixes)
        body.extend(payload)
        compressed_body, padding = body.to_bytes()

    # The paper stores uncompressible lines uncompressed.  F1 retains its mode
    # and frame even for RAW, so expansion caused by framing remains visible.
    if compressed_body is None or len(compressed_body) >= len(source):
        mode = 0
        selected_mode = "raw"
        body_bytes = source
        payload_bits = len(source) * 8
        prefix_bits = 0
        padding = 0
        counts = {name: 0 for name in FPC_PATTERNS}
    else:
        mode = 1
        selected_mode = "fpc"
        body_bytes = compressed_body

    encoded = FRAME.pack(b"F1", mode, len(source)) + body_bytes
    canonical_padding = (-(1 + prefix_bits + payload_bits)) % 8
    wrapper_bits = len(encoded) * 8 - (payload_bits + 1 + prefix_bits + canonical_padding)
    result = EncodedBlock(
        "fpc", encoded, payload_bits, 1 + prefix_bits, 0, wrapper_bits,
        canonical_padding, selected_mode,
        {**{f"pattern_{name}_count": counts[name] for name in FPC_PATTERNS}},
    )
    result.validate_accounting()
    return result


def decode_fpc(encoded: bytes | EncodedBlock) -> bytes:
    data = encoded.encoded if isinstance(encoded, EncodedBlock) else bytes(encoded)
    if len(data) < FRAME.size:
        raise ValueError("truncated F1 frame")
    magic, mode, source_length = FRAME.unpack_from(data)
    if magic != b"F1":
        raise ValueError("not an F1 frame")
    body = data[FRAME.size:]
    if mode == 0:
        if len(body) != source_length:
            raise ValueError("invalid RAW FPC body length")
        return body
    if mode != 1 or source_length % 4:
        raise ValueError("invalid FPC mode or source length")

    word_count = source_length // 4
    prefix_reader = _BitReader(body)
    tokens: list[tuple[int, int]] = []
    produced = 0
    while produced < word_count:
        pattern = prefix_reader.read(3)
        if pattern == 0:
            run = prefix_reader.read(3) + 1
            if produced + run > word_count:
                raise ValueError("FPC zero run exceeds source length")
            tokens.append((0, run))
            produced += run
        else:
            tokens.append((pattern, 1))
            produced += 1

    payload_reader = _BitReader(body, prefix_reader.position)
    output = bytearray()
    for pattern, run in tokens:
        if pattern == 0:
            output.extend(b"\0\0\0\0" * run)
        elif pattern == 1:
            value = _signed(payload_reader.read(4), 4) & 0xFFFFFFFF
            output.extend(value.to_bytes(4, "little"))
        elif pattern == 2:
            value = _signed(payload_reader.read(8), 8) & 0xFFFFFFFF
            output.extend(value.to_bytes(4, "little"))
        elif pattern == 3:
            value = _signed(payload_reader.read(16), 16) & 0xFFFFFFFF
            output.extend(value.to_bytes(4, "little"))
        elif pattern == 4:
            output.extend((payload_reader.read(16) << 16).to_bytes(4, "little"))
        elif pattern == 5:
            low = _signed(payload_reader.read(8), 8) & 0xFFFF
            high = _signed(payload_reader.read(8), 8) & 0xFFFF
            output.extend((low | (high << 16)).to_bytes(4, "little"))
        elif pattern == 6:
            byte = payload_reader.read(8)
            output.extend(bytes((byte,)) * 4)
        else:
            output.extend(payload_reader.read(32).to_bytes(4, "little"))
    if len(output) != source_length:
        raise ValueError("FPC decoded length mismatch")
    return bytes(output)


BDI_MODES: tuple[tuple[str, int, int], ...] = (
    ("base8_delta1", 8, 1),
    ("base8_delta2", 8, 2),
    ("base8_delta4", 8, 4),
    ("base4_delta1", 4, 1),
    ("base4_delta2", 4, 2),
    ("base2_delta1", 2, 1),
)
BDI_MODE_IDS = {
    "raw": 0, "zero": 1, "repeat_8byte": 2,
    "base8_delta1": 3, "base8_delta2": 4, "base8_delta4": 5,
    "base4_delta1": 7, "base4_delta2": 8, "base2_delta1": 9,
}
BDI_ID_MODES = {value: key for key, value in BDI_MODE_IDS.items()}


def _bdi_delta_candidate(source: bytes, name: str, base_width: int, delta_width: int):
    if not source or len(source) % base_width:
        return None
    values = [int.from_bytes(source[pos:pos + base_width], "little") for pos in range(0, len(source), base_width)]
    base = values[0]
    word_bits = base_width * 8
    word_mask = (1 << word_bits) - 1
    selectors: list[int] = []
    deltas: list[int] = []
    for value in values:
        immediate = _signed(value, word_bits)
        modular_delta = (value - base) & word_mask
        explicit_delta = _signed(modular_delta, word_bits)
        if _fits_signed(immediate, delta_width * 8):
            selectors.append(1)
            deltas.append(immediate)
        elif _fits_signed(explicit_delta, delta_width * 8):
            selectors.append(0)
            deltas.append(explicit_delta)
        else:
            return None

    body = _BitWriter()
    body.write_bytes(base.to_bytes(base_width, "little"))
    for selector in selectors:
        body.write(selector, 1)
    for delta in deltas:
        body.write(_sign_extend_payload(delta, delta_width * 8), delta_width * 8)
    body_bytes, padding = body.to_bytes()
    return {
        "name": name,
        "body": body_bytes,
        "payload_bits": base_width * 8 + len(values) * delta_width * 8,
        "selector_bits": len(values),
        "padding": padding,
        "explicit_base": base,
        "delta_width": delta_width,
        "zero_count": sum(selectors),
        "explicit_count": len(selectors) - sum(selectors),
    }


def encode_bdi(source: bytes) -> EncodedBlock:
    """Encode one block using BDI's published organizations plus B1 framing."""
    source = bytes(source)
    if len(source) > 0xFFFFFFFF:
        raise ValueError("block is too large for B1 framing")
    candidates: list[dict[str, object]] = [{
        "name": "raw", "body": source, "payload_bits": len(source) * 8,
        "selector_bits": 0, "padding": 0, "explicit_base": None,
        "delta_width": None, "zero_count": 0, "explicit_count": 0,
    }]
    if not any(source):
        candidates.append({
            "name": "zero", "body": b"", "payload_bits": 0,
            "selector_bits": 0, "padding": 0, "explicit_base": 0,
            "delta_width": 0, "zero_count": 0, "explicit_count": 0,
        })
    for width, name in ((8, "repeat_8byte"),):
        if source and len(source) % width == 0 and all(source[pos:pos + width] == source[:width] for pos in range(0, len(source), width)):
            candidates.append({
                "name": name, "body": source[:width], "payload_bits": width * 8,
                "selector_bits": 0, "padding": 0,
                "explicit_base": int.from_bytes(source[:width], "little"),
                "delta_width": 0, "zero_count": 0, "explicit_count": len(source) // width,
            })
    for name, base_width, delta_width in BDI_MODES:
        candidate = _bdi_delta_candidate(source, name, base_width, delta_width)
        if candidate is not None:
            candidates.append(candidate)

    # Stable candidate order resolves equal canonical sizes.
    chosen = min(candidates, key=lambda item: (4 + int(item["payload_bits"]) + int(item["selector_bits"]) + 7) // 8)
    mode = BDI_MODE_IDS[str(chosen["name"])]
    encoded = FRAME.pack(b"B1", mode, len(source)) + bytes(chosen["body"])
    canonical_padding = (-(4 + int(chosen["payload_bits"]) + int(chosen["selector_bits"]))) % 8
    wrapper_bits = len(encoded) * 8 - (4 + int(chosen["payload_bits"]) + int(chosen["selector_bits"]) + canonical_padding)
    result = EncodedBlock(
        "bdi", encoded, int(chosen["payload_bits"]), 4,
        int(chosen["selector_bits"]), wrapper_bits, canonical_padding,
        str(chosen["name"]),
        {
            "explicit_base": chosen["explicit_base"],
            "delta_width": chosen["delta_width"],
            "zero_base_selector_count": chosen["zero_count"],
            "explicit_base_selector_count": chosen["explicit_count"],
        },
    )
    result.validate_accounting()
    return result


def decode_bdi(encoded: bytes | EncodedBlock) -> bytes:
    data = encoded.encoded if isinstance(encoded, EncodedBlock) else bytes(encoded)
    if len(data) < FRAME.size:
        raise ValueError("truncated B1 frame")
    magic, mode_id, source_length = FRAME.unpack_from(data)
    if magic != b"B1" or mode_id not in BDI_ID_MODES:
        raise ValueError("invalid B1 frame")
    mode = BDI_ID_MODES[mode_id]
    body = data[FRAME.size:]
    if mode == "raw":
        if len(body) != source_length:
            raise ValueError("invalid RAW BDI body length")
        return body
    if mode == "zero":
        if body:
            raise ValueError("zero BDI mode has a payload")
        return bytes(source_length)
    if mode == "repeat_8byte":
        width = 8
        if source_length % width or len(body) != width:
            raise ValueError("invalid repeated-value BDI body")
        return body * (source_length // width)

    spec = {name: (base, delta) for name, base, delta in BDI_MODES}[mode]
    base_width, delta_width = spec
    if not source_length or source_length % base_width:
        raise ValueError("invalid base/delta BDI source length")
    count = source_length // base_width
    reader = _BitReader(body)
    base = int.from_bytes(reader.read_bytes(base_width), "little")
    selectors = [reader.read(1) for _ in range(count)]
    word_mask = (1 << (base_width * 8)) - 1
    output = bytearray()
    for selector in selectors:
        delta = _signed(reader.read(delta_width * 8), delta_width * 8)
        value = delta & word_mask if selector else (base + delta) & word_mask
        output.extend(value.to_bytes(base_width, "little"))
    if len(output) != source_length:
        raise ValueError("BDI decoded length mismatch")
    return bytes(output)


def encode(codec: str, source: bytes) -> EncodedBlock:
    return {"fpc": encode_fpc, "bdi": encode_bdi}[codec.lower()](source)


def decode(encoded: EncodedBlock) -> bytes:
    return {"fpc": decode_fpc, "bdi": decode_bdi}[encoded.codec](encoded)


def round_trip(codec: str, blocks: Iterable[bytes]) -> None:
    for block in blocks:
        result = encode(codec, block)
        if decode(result) != bytes(block):
            raise AssertionError(f"{codec} round trip failed")
        result.validate_accounting()
