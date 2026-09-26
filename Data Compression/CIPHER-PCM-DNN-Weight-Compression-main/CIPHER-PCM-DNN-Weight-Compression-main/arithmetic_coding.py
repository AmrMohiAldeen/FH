"""
arithmetic_coding.py

Arithmetic coding utilities for quantized neural network weights.

This module is intended to integrate with:
    - compression_methods.py
    - compression_check_v4.py

It provides:
    1. Frequency-table construction.
    2. Theoretical arithmetic-coded payload estimation.
    3. Frequency-table overhead estimation.
    4. Layer-level compression statistics compatible with the rest of the project.
    5. A reference integer arithmetic encoder.
    6. A matching arithmetic decoder.

The size-estimation functions use the Shannon cross-entropy bound plus a small
termination overhead. The encoder/decoder are provided for round-trip testing
and reconstruction, but the main compression reports in compression_check_v4.py
use the theoretical payload estimate.
"""

import math
import numpy as np


# ----------------------------------------------------------------------------
# Arithmetic coder precision constants
# ----------------------------------------------------------------------------

CODER_PRECISION = 32
CODER_TOP_VALUE = (1 << CODER_PRECISION) - 1
CODER_FIRST_QTR = 1 << (CODER_PRECISION - 2)
CODER_HALF = 1 << (CODER_PRECISION - 1)
CODER_THIRD_QTR = 3 * CODER_FIRST_QTR


# ----------------------------------------------------------------------------
# Frequency-table utilities
# ----------------------------------------------------------------------------

def build_frequency_table(data):
    """
    Compute the symbol frequency table for a quantized weight array.

    Args:
        data:
            NumPy array or tensor-like containing quantized symbols.
            For 8-bit weights, these are typically int8 values.

    Returns:
        unique_symbols:
            Sorted unique symbols.
        counts:
            Frequency count for each symbol.
        total_count:
            Total number of symbols.
    """
    flat_data = np.asarray(data).reshape(-1)

    if flat_data.size == 0:
        return np.array([]), np.array([]), 0

    unique_symbols, counts = np.unique(flat_data, return_counts=True)
    return unique_symbols, counts.astype(np.int64), int(flat_data.size)


# ----------------------------------------------------------------------------
# Size estimation functions used by compression_methods.py
# ----------------------------------------------------------------------------

def calculate_arithmetic_payload_bits(data):
    """
    Estimate the arithmetic-coded payload size using Shannon cross-entropy.

    For a symbol i with frequency f_i and total symbol count N:

        bits_i = f_i * log2(N / f_i)

    The total payload is:

        ceil(sum(bits_i)) + 2

    The extra 2 bits are a small termination overhead for arithmetic coding.
    """
    flat_data = np.asarray(data).reshape(-1)
    n = int(flat_data.size)

    if n == 0:
        return 0

    _, counts, _ = build_frequency_table(flat_data)

    if counts.size == 1:
        # Entropy is zero for a single repeated symbol.
        # Keep a small termination overhead.
        return 2

    log2_n = math.log2(n)
    counts_float = counts.astype(np.float64)

    total_entropy_bits = float(
        np.sum(counts_float * (log2_n - np.log2(counts_float)))
    )

    payload_bits = int(math.ceil(total_entropy_bits)) + 2
    return payload_bits


def calculate_arithmetic_overhead_bits(data, size_per_symbol=8, size_per_freq=32):
    """
    Calculate the overhead needed to store the frequency table.

    Assumed stored header:

        16 bits:
            number of unique symbols, K

        For each unique symbol:
            size_per_symbol bits for the symbol value
            size_per_freq bits for its frequency count

    For 8-bit quantized weights:

        size_per_symbol = 8
        size_per_freq = 32
    """
    flat_data = np.asarray(data).reshape(-1)

    if flat_data.size == 0:
        return 0

    unique_symbols, _, _ = build_frequency_table(flat_data)
    num_unique = int(unique_symbols.size)

    table_header_bits = 16
    entry_bits = size_per_symbol + size_per_freq

    total_table_bits = table_header_bits + num_unique * entry_bits
    return total_table_bits


def compress_layer_arithmetic_stats(data, num_bits=8):
    """
    Compute the full compressed bit footprint for one layer using arithmetic coding.

    This function is compatible with compression_methods.py and
    compression_check_v4.py.

    Returns:
        dict containing:
            payload_bits:
                Estimated arithmetic-coded payload bits.
            key_bits:
                Frequency-table overhead bits.
            overhead_bits:
                Frequency-table overhead + quantization metadata.
            total_bits:
                payload_bits + overhead_bits.
    """
    payload_bits = calculate_arithmetic_payload_bits(data)

    table_overhead_bits = calculate_arithmetic_overhead_bits(
        data,
        size_per_symbol=num_bits,
        size_per_freq=32
    )

    # 32-bit quantization scale factor, delta.
    metadata_bits = 32

    total_bits = payload_bits + table_overhead_bits + metadata_bits

    return {
        "payload_bits": payload_bits,
        "key_bits": table_overhead_bits,
        "overhead_bits": table_overhead_bits + metadata_bits,
        "total_bits": total_bits,
    }


def compress_layer_arithmetic(data, num_bits=8):
    """
    Convenience alias matching the naming style of other compression methods.
    """
    return compress_layer_arithmetic_stats(data, num_bits=num_bits)


# ----------------------------------------------------------------------------
# Internal helper for arithmetic encoder/decoder frequency tables
# ----------------------------------------------------------------------------

def _normalize_counts_for_coder(symbols, counts, max_total):
    """
    Normalize frequency counts so that their sum fits inside the coder range.

    Arithmetic coding requires the total frequency count to be smaller than the
    minimum guaranteed interval range. With 32-bit precision, we use
    CODER_FIRST_QTR as a safe maximum total frequency.

    This function preserves the approximate probability distribution while
    ensuring every symbol has at least frequency 1.
    """
    symbols = np.asarray(symbols)
    counts = np.asarray(counts, dtype=np.int64)

    total = int(counts.sum())

    if symbols.size == 0 or total == 0:
        return symbols, counts, 0

    if total <= max_total:
        return symbols, counts, total

    # Proportional down-scaling using Python integers to avoid overflow.
    scaled = np.array(
        [
            max(1, (int(cnt) * max_total) // total)
            for cnt in counts
        ],
        dtype=np.int64
    )

    current_total = int(scaled.sum())

    # If rounding made the total too large, reduce the largest scaled counts.
    while current_total > max_total:
        reducible = np.where(scaled > 1)[0]

        if reducible.size == 0:
            # This should not happen for 8-bit symbols because there are at most
            # 256 unique symbols, while max_total is very large.
            break

        idx = int(reducible[np.argmax(scaled[reducible])])
        scaled[idx] -= 1
        current_total -= 1

    # If rounding made the total too small, add the remainder to the most
    # frequent symbol.
    current_total = int(scaled.sum())
    if current_total < max_total:
        idx = int(np.argmax(counts))
        scaled[idx] += max_total - current_total

    return symbols, scaled, int(scaled.sum())


def _build_cumulative_tables(symbols, counts):
    """
    Build cumulative frequency tables for arithmetic coding.

    For each symbol, the interval is:

        [cum_low, cum_high)

    where cum_high is exclusive.
    """
    symbols = np.asarray(symbols)
    counts = np.asarray(counts, dtype=np.int64)

    n = symbols.size

    cum_low = np.empty(n, dtype=np.int64)
    cum_high = np.empty(n, dtype=np.int64)
    cum_freq = {}

    cumulative = 0

    for i, (sym, cnt) in enumerate(zip(symbols, counts)):
        cnt = int(cnt)

        cum_low[i] = cumulative
        cumulative += cnt
        cum_high[i] = cumulative

        key = sym.item() if isinstance(sym, np.generic) else sym
        cum_freq[key] = (int(cum_low[i]), int(cum_high[i]))

    return cum_low, cum_high, cum_freq


def _symbol_key(sym):
    """
    Convert NumPy scalar symbols into plain Python scalar dictionary keys.
    """
    return sym.item() if isinstance(sym, np.generic) else sym


# ----------------------------------------------------------------------------
# Arithmetic encoder
# ----------------------------------------------------------------------------

class ArithmeticEncoder:
    """
    Reference integer arithmetic encoder.

    This encoder uses 32-bit interval arithmetic.

    The encoder maintains an interval:

        [low, high]

    Initially, the interval is the full 32-bit range:

        [0, 2^32 - 1]

    For each symbol, the interval is narrowed to the subinterval assigned to
    that symbol by the cumulative frequency model.

    After each update, the encoder renormalizes the interval:
        - If the interval is fully in the lower half, output 0.
        - If the interval is fully in the upper half, output 1.
        - If the interval is in the middle half, defer the decision using
          pending bits.
    """

    PRECISION = CODER_PRECISION
    TOP_VALUE = CODER_TOP_VALUE
    FIRST_QTR = CODER_FIRST_QTR
    HALF = CODER_HALF
    THIRD_QTR = CODER_THIRD_QTR

    def __init__(self, data):
        """
        Args:
            data:
                Flat or non-flat array of quantized symbols.
        """
        self.flat_data = np.asarray(data).reshape(-1)

        self.symbols, raw_counts, self.num_symbols = build_frequency_table(
            self.flat_data
        )

        # The coder frequency model may be normalized to fit in 32-bit range.
        self.symbols, self.model_counts, self.model_total = (
            _normalize_counts_for_coder(
                self.symbols,
                raw_counts,
                max_total=self.FIRST_QTR
            )
        )

        self.cum_low, self.cum_high, self.cum_freq = _build_cumulative_tables(
            self.symbols,
            self.model_counts
        )

    def encode(self):
        """
        Encode the symbol sequence into a bit array.

        Returns:
            encoded_bits:
                np.uint8 array containing 0/1 bits.
        """
        if self.num_symbols == 0:
            return np.array([], dtype=np.uint8)

        # If there is only one unique symbol, no payload bits are needed.
        # The decoder can reconstruct by repeating that symbol num_symbols times.
        if self.symbols.size <= 1:
            return np.array([], dtype=np.uint8)

        low = 0
        high = self.TOP_VALUE
        pending = 0
        bits = []

        def emit(bit):
            nonlocal pending

            bits.append(bit)

            if pending > 0:
                bits.extend([1 - bit] * pending)
                pending = 0

        for sym in self.flat_data:
            sym_low, sym_high = self.cum_freq[_symbol_key(sym)]

            range_val = high - low + 1

            high = low + (range_val * sym_high) // self.model_total - 1
            low = low + (range_val * sym_low) // self.model_total

            while True:
                if high < self.HALF:
                    emit(0)

                    low = low * 2
                    high = high * 2 + 1

                elif low >= self.HALF:
                    emit(1)

                    low = (low - self.HALF) * 2
                    high = (high - self.HALF) * 2 + 1

                elif low >= self.FIRST_QTR and high < self.THIRD_QTR:
                    pending += 1

                    low = (low - self.FIRST_QTR) * 2
                    high = (high - self.FIRST_QTR) * 2 + 1

                else:
                    break

        # Flush enough bits so the decoder can identify a value inside the
        # final interval.
        pending += 1

        if low < self.FIRST_QTR:
            emit(0)
        else:
            emit(1)

        return np.asarray(bits, dtype=np.uint8)


# ----------------------------------------------------------------------------
# Arithmetic decoder
# ----------------------------------------------------------------------------

class ArithmeticDecoder:
    """
    Reference integer arithmetic decoder matching ArithmeticEncoder.

    The decoder maintains:
        low, high:
            the current interval, updated exactly like the encoder.
        value:
            a number inside the current interval, initialized from the encoded
            bitstream.

    For each symbol:
        1. Use value to determine which cumulative-frequency subinterval it lies in.
        2. Select the corresponding symbol.
        3. Narrow low/high exactly as the encoder did.
        4. Renormalize and read new bits from the stream.
    """

    PRECISION = CODER_PRECISION
    TOP_VALUE = CODER_TOP_VALUE
    FIRST_QTR = CODER_FIRST_QTR
    HALF = CODER_HALF
    THIRD_QTR = CODER_THIRD_QTR

    def __init__(self, symbols, counts, encoded_bits, num_symbols):
        """
        Args:
            symbols:
                Unique symbols used by the arithmetic coding model.
            counts:
                Frequency counts used by the arithmetic coding model.
                These should be the same model counts produced by the encoder.
            encoded_bits:
                Encoded bitstream.
            num_symbols:
                Number of symbols to decode. For a neural network layer, this is
                weight.numel().
        """
        self.symbols = np.asarray(symbols)
        self.num_symbols = int(num_symbols)

        self.bits = (
            np.asarray(encoded_bits, dtype=np.uint8)
            if encoded_bits is not None
            else np.array([], dtype=np.uint8)
        )

        self.bit_pos = 0

        # Normalize again defensively so the decoder can accept raw counts.
        self.symbols, self.model_counts, self.model_total = (
            _normalize_counts_for_coder(
                self.symbols,
                counts,
                max_total=self.FIRST_QTR
            )
        )

        self.cum_low, self.cum_high, self.cum_freq = _build_cumulative_tables(
            self.symbols,
            self.model_counts
        )

        self.value = self._read_initial_value()

    def _read_bit(self):
        """
        Read one bit from the encoded stream.

        If the stream is exhausted, return 0. This is standard for arithmetic
        decoding because the final bits can be zero-padded.
        """
        if self.bit_pos < len(self.bits):
            bit = int(self.bits[self.bit_pos]) & 1
            self.bit_pos += 1
            return bit

        return 0

    def _read_initial_value(self):
        """
        Read the first PRECISION bits from the stream into value.
        """
        value = 0

        for _ in range(self.PRECISION):
            value = ((value << 1) | self._read_bit()) & self.TOP_VALUE

        return value

    def decode(self):
        """
        Decode num_symbols symbols from the encoded bitstream.

        Returns:
            decoded:
                NumPy array of reconstructed symbols.
        """
        if self.num_symbols == 0:
            return np.array([], dtype=self.symbols.dtype if self.symbols.size else np.int8)

        if self.symbols.size <= 1:
            fill_value = self.symbols[0] if self.symbols.size > 0 else 0
            return np.full(self.num_symbols, fill_value, dtype=self.symbols.dtype)

        decoded = np.empty(self.num_symbols, dtype=self.symbols.dtype)

        low = 0
        high = self.TOP_VALUE
        value = self.value

        for i in range(self.num_symbols):
            range_val = high - low + 1

            # Determine the cumulative-frequency bin containing value.
            target = ((value - low + 1) * self.model_total - 1) // range_val

            # Defensive clipping. In an error-free stream this should not be needed.
            if target < 0:
                target = 0
            elif target >= self.model_total:
                target = self.model_total - 1

            idx = int(np.searchsorted(self.cum_high, target, side="right"))

            decoded[i] = self.symbols[idx]

            sym_low = int(self.cum_low[idx])
            sym_high = int(self.cum_high[idx])

            # Narrow the interval exactly as the encoder did.
            high = low + (range_val * sym_high) // self.model_total - 1
            low = low + (range_val * sym_low) // self.model_total

            # Renormalize.
            while True:
                if high < self.HALF:
                    low = low * 2
                    high = high * 2 + 1
                    value = ((value * 2) + self._read_bit()) & self.TOP_VALUE

                elif low >= self.HALF:
                    low = (low - self.HALF) * 2
                    high = (high - self.HALF) * 2 + 1
                    value = ((value - self.HALF) * 2 + self._read_bit()) & self.TOP_VALUE

                elif low >= self.FIRST_QTR and high < self.THIRD_QTR:
                    low = (low - self.FIRST_QTR) * 2
                    high = (high - self.FIRST_QTR) * 2 + 1
                    value = ((value - self.FIRST_QTR) * 2 + self._read_bit()) & self.TOP_VALUE

                else:
                    break

        return decoded


# ----------------------------------------------------------------------------
# Convenience layer encode/decode helpers
# ----------------------------------------------------------------------------

def encode_layer(data):
    """
    Encode one quantized weight layer.

    Returns a packet containing everything needed for reconstruction:
        encoded_bits:
            compressed payload bits
        symbols:
            unique symbols in the frequency model
        model_counts:
            frequency counts used by the coder model
        num_symbols:
            number of weights in the layer
    """
    encoder = ArithmeticEncoder(data)

    encoded_bits = encoder.encode()

    return {
        "encoded_bits": encoded_bits,
        "symbols": encoder.symbols,
        "model_counts": encoder.model_counts,
        "num_symbols": encoder.num_symbols,
    }


def decode_layer(encoded_bits, symbols, model_counts, num_symbols):
    """
    Decode one quantized weight layer.

    Args:
        encoded_bits:
            compressed payload bits
        symbols:
            unique symbols in the frequency model
        model_counts:
            frequency counts used by the coder model
        num_symbols:
            number of weights in the layer

    Returns:
        reconstructed quantized weight array
    """
    decoder = ArithmeticDecoder(
        symbols=symbols,
        counts=model_counts,
        encoded_bits=encoded_bits,
        num_symbols=num_symbols
    )

    return decoder.decode()