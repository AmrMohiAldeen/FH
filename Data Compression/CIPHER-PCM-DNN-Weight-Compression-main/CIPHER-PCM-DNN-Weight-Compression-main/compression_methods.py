"""
compression_methods.py
======================
Unified Compression & Preprocessing Protocols for Neural Network Weights.
Supports vectorized FPC (3-bit tags), RFPC (2-bit tags), Huffman coding, and Arithmetic coding.
"""

import numpy as np
import math
from fpc import (
    fpc_compress_vectorized,
    fpc_compress_vectorized_reduced,
    bit_reconstructor_32_vectorized,
    bit_reconstructor_32_vectorized_reduced
)
from huffman import build_huffman_tree, build_huffman_codes, calculate_tree_size
from arithmetic_coding import compress_layer_arithmetic_stats
from error_injection import (
    error_injection,
    error_injection_with_SLC,
    error_injection_with_SMARTSLC
)


def weight_8_to_32(quant_weight_in):
    """
    Packs 8-bit quantized weight values into 32-bit words (4 weights per word).
    Appends zero padding if necessary.
    """
    quant_weight_in = quant_weight_in.astype('uint8').reshape(-1)
    remainder = len(quant_weight_in) % 4
    if remainder != 0:
        padding_needed = 4 - remainder
        quant_weight_in = np.concatenate([np.zeros(padding_needed, dtype=np.uint8), quant_weight_in])
    else:
        padding_needed = 0

    weight_in32 = ((quant_weight_in[::4].astype(np.uint32) << 24) |
                   (quant_weight_in[1::4].astype(np.uint32) << 16) |
                   (quant_weight_in[2::4].astype(np.uint32) << 8)  |
                   (quant_weight_in[3::4]))
    return weight_in32, padding_needed


def preprocess_layer_fpc(quant_weight_in):
    """
    Phase 1: Deterministic FPC Preprocessing.
    Converts 8-bit weights into 32-bit packed words and performs vectorized FPC compression.
    Returns pattern keys, bit payload, and padding count.
    """
    weight_in32, padding_needed = weight_8_to_32(quant_weight_in)
    unpacked_word = np.unpackbits(weight_in32.byteswap(inplace=True).view(np.uint8)).reshape(-1, 32)
    key, compressed_payload = fpc_compress_vectorized(unpacked_word)
    return key, compressed_payload, padding_needed


def preprocess_layer_rfpc(quant_weight_in):
    """
    Phase 1: Deterministic Reduced FPC (RFPC) Preprocessing.
    Returns 2-bit pattern keys, compressed bit payload, and padding count.
    """
    weight_in32, padding_needed = weight_8_to_32(quant_weight_in)
    unpacked_word = np.unpackbits(weight_in32.byteswap(inplace=True).view(np.uint8)).reshape(-1, 32)
    key, compressed_payload = fpc_compress_vectorized_reduced(unpacked_word)
    return key, compressed_payload, padding_needed


def compress_layer_fpc(quant_weight_np):
    """
    Computes exact hardware bit footprint for standard FPC (3-bit tags).
    """
    key, compressed_payload, padding_needed = preprocess_layer_fpc(quant_weight_np)
    payload_bits = len(compressed_payload)
    key_bits = key.shape[0] * 3
    padding_bits = padding_needed * 8
    metadata_bits = 32  # 32-bit scale factor (delta)
    total_bits = payload_bits + key_bits + padding_bits + metadata_bits
    return {
        "payload_bits": payload_bits,
        "key_bits": key_bits,
        "overhead_bits": key_bits + padding_bits + metadata_bits,
        "total_bits": total_bits,
        "key": key,
        "compressed_payload": compressed_payload,
        "padding_needed": padding_needed
    }


def compress_layer_rfpc(quant_weight_np):
    """
    Computes exact hardware bit footprint for Reduced FPC (2-bit tags).
    """
    key, compressed_payload, padding_needed = preprocess_layer_rfpc(quant_weight_np)
    payload_bits = len(compressed_payload)
    key_bits = key.shape[0] * 2
    padding_bits = padding_needed * 8
    metadata_bits = 32
    total_bits = payload_bits + key_bits + padding_bits + metadata_bits
    return {
        "payload_bits": payload_bits,
        "key_bits": key_bits,
        "overhead_bits": key_bits + padding_bits + metadata_bits,
        "total_bits": total_bits,
        "key": key,
        "compressed_payload": compressed_payload,
        "padding_needed": padding_needed
    }


def compress_layer_huffman(quant_weight_np, num_bits=8):
    """
    Computes exact hardware bit footprint for Huffman Coding.
    """
    tree = build_huffman_tree(quant_weight_np)
    codes = build_huffman_codes(tree)
    unique, counts = np.unique(quant_weight_np, return_counts=True)
    payload_bits = sum(cnt * len(codes[val]) for val, cnt in zip(unique, counts))
    tree_overhead_bits = calculate_tree_size(tree, size_per_symbol=num_bits, size_per_freq=32)
    metadata_bits = 32
    total_bits = payload_bits + tree_overhead_bits + metadata_bits
    return {
        "payload_bits": payload_bits,
        "key_bits": tree_overhead_bits,
        "overhead_bits": tree_overhead_bits + metadata_bits,
        "total_bits": total_bits
    }


def compress_layer_arithmetic(quant_weight_np, num_bits=8):
    """
    Computes exact hardware bit footprint for Arithmetic Coding.
    """
    return compress_layer_arithmetic_stats(quant_weight_np, num_bits=num_bits)


def simulate_fpc_error(key, compressed_payload, padding_needed, errlvl1, errlvl2, save_state):
    """
    Phase 2: Stochastic error injection and reconstruction from cached compressed payload.
    """
    word_copy = compressed_payload.copy()
    word_inject = word_copy.reshape(-1, 2)

    if save_state == 0:
        prccsd_weight = error_injection(word_inject, errlvl1, errlvl2)
    elif save_state == 1:
        prccsd_weight = error_injection_with_SLC(word_inject, errlvl1, errlvl2)
    else:
        prccsd_weight = error_injection_with_SMARTSLC(word_inject, errlvl1, errlvl2)

    reconstructed_weights = bit_reconstructor_32_vectorized(key, prccsd_weight.flatten())
    if padding_needed > 0:
        reconstructed_weights = reconstructed_weights[padding_needed:]
    return reconstructed_weights


def simulate_uncompressed_error(quantized_weight_np, errlvl1, errlvl2, save_state):
    """
    Phase 2: Stochastic error injection mirroring MLC cell characteristics.
    """
    weight_in32, padding_needed = weight_8_to_32(quantized_weight_np)
    unpacked = np.unpackbits(weight_in32.byteswap(inplace=True).view(np.uint8)).reshape(-1, 2)
    
    if save_state == 0:
        corrupted_unpacked = error_injection(unpacked, errlvl1, errlvl2)
    elif save_state == 1:
        corrupted_unpacked = error_injection_with_SLC(unpacked, errlvl1, errlvl2)
    else:
        corrupted_unpacked = error_injection_with_SMARTSLC(unpacked, errlvl1, errlvl2)
        
    packed = np.packbits(corrupted_unpacked.flatten())
    uint32_vals = packed.view(np.uint32).byteswap(inplace=True)
    
    # Extract original 8-bit format
    extracted = np.array([
        (uint32_vals >> 24) & 0xFF,
        (uint32_vals >> 16) & 0xFF,
        (uint32_vals >> 8) & 0xFF,
        (uint32_vals) & 0xFF
    ]).T.flatten().astype(np.uint8)
    
    if padding_needed > 0:
        extracted = extracted[padding_needed:]
    # Reinterpret bytes back to the original signed dtype so two's-complement
    # negative values are preserved correctly after the bit-level round-trip.
    return extracted.view(quantized_weight_np.dtype)


def fpc_protocol(quant_weight_in, errlvl1, errlvl2, save_state, stat_print=0):
    """Backward-compatible FPC execution protocol."""
    key, compressed_payload, padding_needed = preprocess_layer_fpc(quant_weight_in)
    if stat_print == 0:
        return simulate_fpc_error(key, compressed_payload, padding_needed, errlvl1, errlvl2, save_state)
    else:
        weight_in32, _ = weight_8_to_32(quant_weight_in)
        unpacked_word = np.unpackbits(weight_in32.byteswap(inplace=True).view(np.uint8))
        fpc_compression_stats(unpacked_word.flatten(), compressed_payload.flatten(), key.flatten())


def fpc_protocol_reduced(quant_weight_in, errlvl1, errlvl2, save_state, stat_print=0):
    """Backward-compatible RFPC execution protocol."""
    weight_in32, padding_needed = weight_8_to_32(quant_weight_in)
    unpacked_word = np.unpackbits(weight_in32.byteswap(inplace=True).view(np.uint8)).reshape(-1, 32)
    key, compressed_payload = fpc_compress_vectorized_reduced(unpacked_word)

    if stat_print == 0:
        word_copy = compressed_payload.copy().reshape(-1, 2)
        if save_state == 0:
            prccsd_weight = error_injection(word_copy, errlvl1, errlvl2)
        elif save_state == 1:
            prccsd_weight = error_injection_with_SLC(word_copy, errlvl1, errlvl2)
        else:
            prccsd_weight = error_injection_with_SMARTSLC(word_copy, errlvl1, errlvl2)

        reconstructed_weights = bit_reconstructor_32_vectorized_reduced(key, prccsd_weight.flatten())
        if padding_needed > 0:
            reconstructed_weights = reconstructed_weights[padding_needed:]
        return reconstructed_weights
    else:
        fpc_compression_stats(unpacked_word.flatten(), compressed_payload.flatten(), key.flatten())


def err_handler_8(weight_in, errlvl1, errlvl2, save_state):
    return fpc_protocol(weight_in, errlvl1, errlvl2, save_state)


def fpc_compression_stats(original_data, encoded_data, encoded_key):
    original_size = len(original_data)
    compressed_size = len(encoded_data) + len(encoded_key)
    print(f"Original size: {original_size} bits")
    print(f"Compressed size (including key): {compressed_size} bits")
    print(f"Compression ratio: {compressed_size / original_size:.2%}")