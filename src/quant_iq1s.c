// Q4.12k-a: the IQ1_S scalar reference dequantizer (see quant_iq1s.h). Same operations as llama.cpp's dequantize_row_iq1_s: dl = d * (2 * s3 + 1) and
// delta = +-0.125 (one bit per 32 weights), y = dl * (grid + delta), grid bytes -1, 0, 1 (iq1s_grid, src/tables.c).
#include "quant_iq1s.h"

#include "tables.h"
#include <immintrin.h>

#include <assert.h>

static uint32_t rd16(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8); }

void iq1s_dequantize_row(const void *row, float *out, int n) {
    assert(n % 256 == 0);
    const uint8_t *blk = row;
    for (int i = 0; i < n / 256; i++, blk += IQ1S_BLOCK_BYTES) {
        const float d = _cvtsh_ss((uint16_t)rd16(blk));
        const uint8_t *qs = blk + 2;
        for (int ib = 0; ib < 8; ib++) {
            const uint32_t qh = rd16(blk + 34 + 2 * ib);
            const float dl = d * (float)(2 * (int)((qh >> 12) & 7) + 1);
            const float delta = qh & 0x8000 ? -0.125f : 0.125f;
            for (int l = 0; l < 4; l++) {
                const uint64_t g = iq1s_grid[qs[l] | (((qh >> (3 * l)) & 7) << 8)];
                for (int j = 0; j < 8; j++) *out++ = dl * ((float)(int8_t)(uint8_t)(g >> (8 * j)) + delta);
            }
            qs += 4;
        }
    }
}
