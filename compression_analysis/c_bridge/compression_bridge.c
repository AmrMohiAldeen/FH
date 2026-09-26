#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
#define CA_EXPORT __declspec(dllexport)
#else
#define CA_EXPORT __attribute__((visibility("default")))
#endif

/* Implemented by the unmodified BDICompression/compression.c. */
unsigned BDICompress(char *buffer, unsigned block_size);
unsigned FPCCompress(char *buffer, unsigned words);
unsigned GeneralCompress(char *buffer, unsigned block_size, unsigned codec);

enum {
    CA_BDI_RAW = 0,
    CA_BDI_ZERO = 1,
    CA_BDI_REPEAT_8 = 2,
    CA_BDI_B8_D1 = 3,
    CA_BDI_B8_D2 = 4,
    CA_BDI_B8_D4 = 5,
    CA_BDI_REPEAT_4 = 6,
    CA_BDI_B4_D1 = 7,
    CA_BDI_B4_D2 = 8,
    CA_BDI_B2_D1 = 9
};

static uint64_t ca_read_le(const uint8_t *buffer, unsigned width) {
    uint64_t value = 0;
    unsigned i;
    for (i = 0; i < width; ++i) {
        value |= ((uint64_t)buffer[i]) << (8U * i);
    }
    return value;
}

static uint64_t ca_abs_delta(uint64_t left, uint64_t right) {
    int64_t delta = (int64_t)(left - right);
    uint64_t sign = (uint64_t)(delta >> 63);
    return (((uint64_t)delta) ^ sign) - sign;
}

static unsigned ca_multibase_size(
    const uint8_t *buffer,
    unsigned block_size,
    unsigned delta_width,
    unsigned base_width
) {
    uint64_t values[64];
    uint64_t bases[2] = {0, 0};
    uint64_t limit;
    unsigned count = block_size / base_width;
    unsigned base_count = 1;
    unsigned compressible = 0;
    unsigned i, j;

    if (delta_width == 1) limit = UINT64_C(0xFF);
    else if (delta_width == 2) limit = UINT64_C(0xFFFF);
    else limit = UINT64_C(0xFFFFFFFF);

    for (i = 0; i < count; ++i) {
        values[i] = ca_read_le(buffer + i * base_width, base_width);
    }
    for (i = 0; i < count; ++i) {
        for (j = 0; j < base_count; ++j) {
            if (ca_abs_delta(bases[j], values[i]) > limit) {
                bases[base_count++] = values[i];
            }
        }
        if (base_count >= 2) break;
    }
    for (i = 0; i < count; ++i) {
        for (j = 0; j < base_count; ++j) {
            if (ca_abs_delta(bases[j], values[i]) <= limit) {
                ++compressible;
                break;
            }
        }
    }
    if (compressible < count) return block_size;
    return delta_width * compressible + base_width * 2U;
}

static int ca_all_equal(const uint8_t *buffer, unsigned block_size, unsigned width) {
    uint64_t first = ca_read_le(buffer, width);
    unsigned i;
    for (i = width; i < block_size; i += width) {
        if (ca_read_le(buffer + i, width) != first) return 0;
    }
    return 1;
}

static int ca_all_zero(const uint8_t *buffer, unsigned block_size) {
    unsigned i;
    for (i = 0; i < block_size; ++i) {
        if (buffer[i] != 0) return 0;
    }
    return 1;
}

/* Replays BDICompress's candidate order solely to identify the winning mode. */
static unsigned ca_bdi_mode(const uint8_t *buffer, unsigned block_size, unsigned *size_out) {
    unsigned best = block_size;
    unsigned current = block_size;
    unsigned mode = CA_BDI_RAW;

    if (ca_all_zero(buffer, block_size)) {
        best = 1;
        mode = CA_BDI_ZERO;
    }
    if (ca_all_equal(buffer, block_size, 8)) current = 8;
    if (best > current) { best = current; mode = CA_BDI_REPEAT_8; }

    current = ca_multibase_size(buffer, block_size, 1, 8);
    if (best > current) { best = current; mode = CA_BDI_B8_D1; }
    current = ca_multibase_size(buffer, block_size, 2, 8);
    if (best > current) { best = current; mode = CA_BDI_B8_D2; }
    current = ca_multibase_size(buffer, block_size, 4, 8);
    if (best > current) { best = current; mode = CA_BDI_B8_D4; }

    if (ca_all_equal(buffer, block_size, 4)) current = 4;
    if (best > current) { best = current; mode = CA_BDI_REPEAT_4; }
    current = ca_multibase_size(buffer, block_size, 1, 4);
    if (best > current) { best = current; mode = CA_BDI_B4_D1; }
    current = ca_multibase_size(buffer, block_size, 2, 4);
    if (best > current) { best = current; mode = CA_BDI_B4_D2; }

    current = ca_multibase_size(buffer, block_size, 1, 2);
    if (best > current) { best = current; mode = CA_BDI_B2_D1; }

    *size_out = best;
    return mode;
}

static uint32_t ca_abs32(uint32_t value) {
    int32_t signed_value = (int32_t)value;
    uint32_t sign = (uint32_t)(signed_value >> 31);
    return (((uint32_t)signed_value) ^ sign) - sign;
}

/* Split the source's combined 001/010 condition at 4-bit magnitude. */
static unsigned ca_fpc_pattern(uint32_t value) {
    uint32_t byte0, byte1, byte2, byte3;
    if (value == 0) return 0;
    if (ca_abs32(value) <= UINT32_C(0x0F)) return 1;
    if (ca_abs32(value) <= UINT32_C(0xFF)) return 2;
    if (ca_abs32(value) <= UINT32_C(0xFFFF)) return 3;
    if ((value & UINT32_C(0xFFFF)) == 0) return 4;
    if (ca_abs32(value & UINT32_C(0xFFFF)) <= UINT32_C(0xFF) &&
        ca_abs32((value >> 16) & UINT32_C(0xFFFF)) <= UINT32_C(0xFF)) return 5;
    byte0 = value & UINT32_C(0xFF);
    byte1 = (value >> 8) & UINT32_C(0xFF);
    byte2 = (value >> 16) & UINT32_C(0xFF);
    byte3 = (value >> 24) & UINT32_C(0xFF);
    if (byte0 == byte1 && byte0 == byte2 && byte0 == byte3) return 6;
    return 7;
}

CA_EXPORT int ca_compress_blocks(
    const uint8_t *input,
    size_t block_count,
    unsigned block_size,
    uint8_t *bdi_sizes,
    uint8_t *fpc_sizes,
    uint8_t *best_sizes,
    uint8_t *bdi_modes,
    uint16_t *fpc_pattern_counts
) {
    size_t block_index;
    if (!input || !bdi_sizes || !fpc_sizes || !best_sizes || !bdi_modes || !fpc_pattern_counts) return -1;
    if ((block_size != 32 && block_size != 64 && block_size != 128) || block_count == 0) return -1;

    for (block_index = 0; block_index < block_count; ++block_index) {
        const uint8_t *block = input + block_index * block_size;
        unsigned classified_size;
        unsigned bdi = BDICompress((char *)block, block_size);
        unsigned fpc = FPCCompress((char *)block, block_size / 4U);
        unsigned mode = ca_bdi_mode(block, block_size, &classified_size);
        unsigned word;
        if (classified_size != bdi) return -2;
        bdi_sizes[block_index] = (uint8_t)bdi;
        fpc_sizes[block_index] = (uint8_t)fpc;
        best_sizes[block_index] = (uint8_t)(bdi <= fpc ? bdi : fpc);
        bdi_modes[block_index] = (uint8_t)mode;
        for (word = 0; word < 8; ++word) {
            fpc_pattern_counts[block_index * 8U + word] = 0;
        }
        for (word = 0; word < block_size / 4U; ++word) {
            uint32_t value = (uint32_t)ca_read_le(block + word * 4U, 4);
            unsigned pattern = ca_fpc_pattern(value);
            ++fpc_pattern_counts[block_index * 8U + pattern];
        }
    }
    return 0;
}

CA_EXPORT int ca_direct_one(
    const uint8_t *block,
    unsigned block_size,
    unsigned codec
) {
    if (!block || (block_size != 32 && block_size != 64 && block_size != 128)) return -1;
    return (int)GeneralCompress((char *)block, block_size, codec);
}

