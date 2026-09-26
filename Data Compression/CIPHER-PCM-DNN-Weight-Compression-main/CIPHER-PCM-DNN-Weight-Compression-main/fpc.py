"""
fpc.py
======
Vectorized Frequent Pattern Compression (FPC) and Reduced FPC (RFPC) implementations.
Provides fast bit-level pattern encoding and reconstruction using PyTorch/NumPy.
"""
import numpy as np

def fpc_compress_vectorized(W):
    """
    Vectorized FPC Compression.
    Processes all 32-bit words in W simultaneously using boolean masks.
    Input W: 2D uint8/int array of shape (N, 32), where each row is 32 bits (0/1).
    Returns:
        key: 2D int array of shape (N, 3)
        compressed_payload: 1D uint8 array containing the flattened bit stream
    """
    N = W.shape[0]
    key = np.empty((N, 3), dtype=np.uint8)

    # Pre-calculate segment sums across all rows
    sum_32 = W.sum(axis=1)
    sum_29 = W[:, :29].sum(axis=1)
    sum_25 = W[:, :25].sum(axis=1)
    sum_17 = W[:, :17].sum(axis=1)
    sum_16 = W[:, :16].sum(axis=1)
    sum_9_a = W[:, 0:9].sum(axis=1)
    sum_9_b = W[:, 16:25].sum(axis=1)

    # Byte equality checks for Case 7
    b0 = W[:, 0:8]
    b1 = W[:, 8:16]
    b2 = W[:, 16:24]
    b3 = W[:, 24:32]
    eq01 = (b0 == b1).all(axis=1)
    eq12 = (b1 == b2).all(axis=1)
    eq23 = (b2 == b3).all(axis=1)

    # Evaluate pattern matching masks in exact order of precedence
    m1 = (sum_32 == 0)
    m2 = (~m1) & ((sum_29 == 0) | (sum_29 == 29))
    m3 = (~m1) & (~m2) & ((sum_25 == 0) | (sum_25 == 25))
    m4 = (~m1) & (~m2) & (~m3) & ((sum_17 == 0) | (sum_17 == 17))
    m5 = (~m1) & (~m2) & (~m3) & (~m4) & (sum_16 == 0)
    m6 = (~m1) & (~m2) & (~m3) & (~m4) & (~m5) & ((sum_9_a == 0) | (sum_9_a == 9)) & ((sum_9_b == 0) | (sum_9_b == 9))
    m7 = (~m1) & (~m2) & (~m3) & (~m4) & (~m5) & (~m6) & (eq01 & eq12 & eq23)
    m8 = (~m1) & (~m2) & (~m3) & (~m4) & (~m5) & (~m6) & (~m7)

    # Assign key codes
    key[m1] = [0, 0, 0]
    key[m2] = [0, 0, 1]
    key[m3] = [0, 1, 0]
    key[m4] = [0, 1, 1]
    key[m5] = [1, 0, 0]
    key[m6] = [1, 0, 1]
    key[m7] = [1, 1, 0]
    key[m8] = [1, 1, 1]

    # Buffer matrix for payload bits (-1 represents padding)
    P = np.full((N, 32), -1, dtype=np.int8)

    P[m2, 28:32] = W[m2, 28:32]
    P[m3, 24:32] = W[m3, 24:32]
    P[m4, 16:32] = W[m4, 16:32]
    P[m5, 16:32] = W[m5, 16:32]
    P[m6, 16:24] = W[m6, 8:16]
    P[m6, 24:32] = W[m6, 24:32]
    P[m7, 24:32] = W[m7, 0:8]
    P[m8, 0:32] = W[m8, 0:32]

    # Flatten payload in C-order and exclude padding (-1)
    compressed_payload = P[P != -1].astype(np.uint8)

    return key, compressed_payload


def bit_reconstructor_32_vectorized(keys, compressed_word):
    """
    Vectorized Bit Reconstructor.
    Reconstructs all 32-bit words simultaneously using cumulative offsets and parallel indexing.
    """
    N = keys.shape[0]
    # Convert 3-bit key to pattern index 0..7
    codes = (keys[:, 0].astype(int) << 2) | (keys[:, 1].astype(int) << 1) | keys[:, 2].astype(int)

    # Payload length lookup table for patterns 0..7
    payload_lengths = np.array([0, 4, 8, 16, 16, 16, 8, 32], dtype=np.int64)
    word_lengths = payload_lengths[codes]

    # Compute start bit offsets in compressed_word for every word
    offsets = np.empty(N + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(word_lengths, out=offsets[1:])

    original_data = np.zeros((N, 32), dtype=np.uint8)

    # Case 1: [0, 0, 1]
    m1 = (codes == 1)
    if np.any(m1):
        st = offsets[:-1][m1]
        b0 = compressed_word[st]
        b4 = compressed_word[st[:, None] + np.arange(4)]
        original_data[m1, :28] = b0[:, None]
        original_data[m1, 28:32] = b4

    # Case 2: [0, 1, 0]
    m2 = (codes == 2)
    if np.any(m2):
        st = offsets[:-1][m2]
        b0 = compressed_word[st]
        b8 = compressed_word[st[:, None] + np.arange(8)]
        original_data[m2, :24] = b0[:, None]
        original_data[m2, 24:32] = b8

    # Case 3: [0, 1, 1]
    m3 = (codes == 3)
    if np.any(m3):
        st = offsets[:-1][m3]
        b0 = compressed_word[st]
        b16 = compressed_word[st[:, None] + np.arange(16)]
        original_data[m3, :16] = b0[:, None]
        original_data[m3, 16:32] = b16

    # Case 4: [1, 0, 0]
    m4 = (codes == 4)
    if np.any(m4):
        st = offsets[:-1][m4]
        b16 = compressed_word[st[:, None] + np.arange(16)]
        original_data[m4, 16:32] = b16

    # Case 5: [1, 0, 1]
    m5 = (codes == 5)
    if np.any(m5):
        st = offsets[:-1][m5]
        b16 = compressed_word[st[:, None] + np.arange(16)]
        original_data[m5, 0:8] = b16[:, 0:1]
        original_data[m5, 8:16] = b16[:, 0:8]
        original_data[m5, 16:24] = b16[:, 8:9]
        original_data[m5, 24:32] = b16[:, 8:16]

    # Case 6: [1, 1, 0]
    m6 = (codes == 6)
    if np.any(m6):
        st = offsets[:-1][m6]
        b8 = compressed_word[st[:, None] + np.arange(8)]
        original_data[m6, 0:8] = b8
        original_data[m6, 8:16] = b8
        original_data[m6, 16:24] = b8
        original_data[m6, 24:32] = b8

    # Case 7: [1, 1, 1]
    m7 = (codes == 7)
    if np.any(m7):
        st = offsets[:-1][m7]
        b32 = compressed_word[st[:, None] + np.arange(32)]
        original_data[m7, 0:32] = b32

    # Pack reconstructed bit array into uint8 bytes and view as int8
    return np.packbits(original_data.reshape(-1, 8)).view(np.int8)


def fpc_compress_vectorized_reduced(W):
    """Vectorized Reduced FPC (RFPC) Compression."""
    N = W.shape[0]
    key = np.empty((N, 2), dtype=np.uint8)

    sum_32 = W.sum(axis=1)
    sum_29 = W[:, :29].sum(axis=1)
    sum_25 = W[:, :25].sum(axis=1)

    m0 = (sum_32 == 0) | (sum_32 == 32)
    m1 = (~m0) & ((sum_29 == 0) | (sum_29 == 29))
    m2 = (~m0) & (~m1) & ((sum_25 == 0) | (sum_25 == 25))
    m3 = (~m0) & (~m1) & (~m2)

    key[m0] = [0, 0]
    key[m1] = [0, 1]
    key[m2] = [1, 0]
    key[m3] = [1, 1]

    P = np.full((N, 32), -1, dtype=np.int8)
    P[m0, 31:32] = W[m0, 31:32]
    P[m1, 28:32] = W[m1, 28:32]
    P[m2, 24:32] = W[m2, 24:32]
    P[m3, 0:32] = W[m3, 0:32]

    compressed_payload = P[P != -1].astype(np.uint8)
    return key, compressed_payload


def bit_reconstructor_32_vectorized_reduced(keys, compressed_word):
    """Vectorized Reduced FPC Bit Reconstructor."""
    N = keys.shape[0]
    codes = (keys[:, 0].astype(int) << 1) | keys[:, 1].astype(int)
    payload_lengths = np.array([1, 4, 8, 32], dtype=np.int64)
    word_lengths = payload_lengths[codes]

    offsets = np.empty(N + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(word_lengths, out=offsets[1:])

    original_data = np.zeros((N, 32), dtype=np.uint8)

    m0 = (codes == 0)
    if np.any(m0):
        st = offsets[:-1][m0]
        b1 = compressed_word[st]
        original_data[m0, :31] = b1[:, None]
        original_data[m0, 31:32] = b1[:, None]

    m1 = (codes == 1)
    if np.any(m1):
        st = offsets[:-1][m1]
        b0 = compressed_word[st]
        b4 = compressed_word[st[:, None] + np.arange(4)]
        original_data[m1, :28] = b0[:, None]
        original_data[m1, 28:32] = b4

    m2 = (codes == 2)
    if np.any(m2):
        st = offsets[:-1][m2]
        b0 = compressed_word[st]
        b8 = compressed_word[st[:, None] + np.arange(8)]
        original_data[m2, :24] = b0[:, None]
        original_data[m2, 24:32] = b8

    m3 = (codes == 3)
    if np.any(m3):
        st = offsets[:-1][m3]
        b32 = compressed_word[st[:, None] + np.arange(32)]
        original_data[m3, 0:32] = b32

    return np.packbits(original_data.reshape(-1, 8)).view(np.int8)


# Backward compatibility fallbacks
def fpc_compress_word(input_word):
    k, p = fpc_compress_vectorized(input_word.reshape(1, 32))
    return np.concatenate((k[0], np.full((32 - p.size), -1), p)).astype(int)

def fpc_compress_word_reduced(input_word):
    k, p = fpc_compress_vectorized_reduced(input_word.reshape(1, 32))
    return np.concatenate((k[0], np.full((32 - p.size), -1), p)).astype(int)

def bit_reconstructor_32(keys, compressed_word):
    return bit_reconstructor_32_vectorized(keys, compressed_word)

def bit_reconstructor_32_reduced(keys, compressed_word):
    return bit_reconstructor_32_vectorized_reduced(keys, compressed_word)