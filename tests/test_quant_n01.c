// NemoChonk N0.1: model-free unit test for IQ1_S (type 19) and MXFP4 (type 39) GGUF row sizes, input sizes,
// row decoding (bit-equal to iq1s_dequantize_row and ggml's dequantize_row_mxfp4 formula), and (without --decode-only)
// AVX-VNNI-INT8 dot and four-input dot products against a double-precision reference.
#include "gguf.h"
#include "quant.h"
#include "quant_iq1s.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { NB = 8, N = NB * 256 };
typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } q8k_blk;
typedef struct { uint16_t d; int8_t qs[32]; } __attribute__((packed)) q80_blk;

static uint64_t rng = 0x517cc1b727220a95ull;
static uint32_t next_u32(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 32); }

static float ref_e8m0_half(uint8_t x) {
    const uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t)(x - 1u) << 23);
    float r;
    memcpy(&r, &bits, 4);
    return r;
}

static float ref_fp16_to_f32(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 31u, m = h & 1023u, u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            int sh = 0;
            while (!(m & 1024u)) { m <<= 1; sh++; }
            m &= 1023u;
            u = s | ((uint32_t)(113 - sh) << 23) | (m << 13);
        }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112u) << 23) | (m << 13);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int failures;

static void check_sizes(void) {
    if (gguf_row_bytes(T_IQ1_S, N) != NB * 50u) { printf("FAIL IQ1_S row bytes\n"); failures++; }
    if (gguf_row_bytes(T_IQ1_S, 768) != 3u * 50u) { printf("FAIL IQ1_S 768 row bytes\n"); failures++; }
    if (gguf_row_bytes(T_MXFP4, N) != NB * 136u) { printf("FAIL MXFP4 row bytes\n"); failures++; }
    if (gguf_row_bytes(T_MXFP4, 64) != 2u * 17u) { printf("FAIL MXFP4 64 row bytes\n"); failures++; }
    if (quant_input_bytes(T_IQ1_S, N) != NB * 292u) { printf("FAIL IQ1_S input bytes\n"); failures++; }
    if (quant_input_bytes(T_MXFP4, N) != (N / 32u) * 34u) { printf("FAIL MXFP4 input bytes\n"); failures++; }
    if (!quant_dot_for(T_IQ1_S) || !quant_dot4_for(T_IQ1_S)) { printf("FAIL IQ1_S dot pointers\n"); failures++; }
    if (!quant_dot_for(T_MXFP4) || !quant_dot4_for(T_MXFP4)) { printf("FAIL MXFP4 dot pointers\n"); failures++; }
}

static void check_iq1s(int decode_only) {
    static uint8_t row[NB * 50];
    static float ref[N], got[N], x[4][N];
    static q8k_blk y[4][NB];
    for (int round = 0; round < 500; round++) {
        for (size_t i = 0; i < sizeof row; i++) row[i] = round == 0 ? 0 : round == 1 ? 0xff : (uint8_t)next_u32();
        for (int b = 0; b < NB; b++) {
            const uint16_t d = (uint16_t)(0x3000 + (next_u32() & 0x0fff));
            memcpy(row + b * 50, &d, 2);
        }
        iq1s_dequantize_row(row, ref, N);
        quant_decode_row(T_IQ1_S, row, got, N);
        for (int i = 0; i < N; i++) {
            if (memcmp(&ref[i], &got[i], 4) != 0) {
                if (failures++ < 10) printf("FAIL IQ1_S decode round %d i %d: got %.9g ref %.9g\n", round, i, (double)got[i], (double)ref[i]);
                return;
            }
        }
        if (decode_only) continue;
        const void *in[4];
        for (int j = 0; j < 4; j++) {
            for (int i = 0; i < N; i++) x[j][i] = ((float)(next_u32() >> 8) / 8388608.0f - 1.0f) * 3.0f;
            quant_input(T_IQ1_S, x[j], y[j], N);
            in[j] = y[j];
        }
        float four[4];
        quant_dot4_for(T_IQ1_S)(N, row, in, four);
        for (int j = 0; j < 4; j++) {
            double want = 0.0, mag = 0.0;
            for (int b = 0; b < NB; b++)
                for (int i = 0; i < 256; i++) {
                    const double t = (double)ref[b * 256 + i] * (double)y[j][b].d * y[j][b].qs[i];
                    want += t;
                    mag += fabs(t);
                }
            const float one = quant_dot_for(T_IQ1_S)(N, row, y[j]);
            if (fabs((double)one - want) > 1e-5 * mag + 1e-6) {
                if (failures++ < 10) printf("FAIL IQ1_S dot round %d j %d: got %.9g want %.9g\n", round, j, (double)one, want);
                return;
            }
            if (memcmp(&one, &four[j], 4) != 0) {
                if (failures++ < 10) printf("FAIL IQ1_S dot4 round %d j %d: %.9g vs %.9g\n", round, j, (double)four[j], (double)one);
                return;
            }
        }
    }
}

static void check_mxfp4(int decode_only) {
    static const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    static uint8_t row[(N / 32) * 17];
    static float ref[N], got[N], x[4][N];
    static q80_blk y[4][N / 32];
    for (int round = 0; round < 500; round++) {
        for (int b = 0; b < N / 32; b++) {
            uint8_t *mb = row + b * 17;
            // Cover all 256 E8M0 values across rounds in decode-only mode; avoid Inf/NaN-range overflow in dot checks.
            mb[0] = (uint8_t)(decode_only ? ((round + b) & 255) : (round < 2 ? 127 : 100 + (next_u32() % 48)));
            for (int j = 0; j < 16; j++) mb[1 + j] = round == 0 ? 0 : round == 1 ? 0xff : (uint8_t)next_u32();
            const float d = ref_e8m0_half(mb[0]);
            for (int j = 0; j < 16; j++) {
                ref[b * 32 + j] = (float)kv[mb[1 + j] & 0x0fu] * d;
                ref[b * 32 + j + 16] = (float)kv[mb[1 + j] >> 4] * d;
            }
        }
        quant_decode_row(T_MXFP4, row, got, N);
        for (int i = 0; i < N; i++) {
            if (memcmp(&ref[i], &got[i], 4) != 0) {
                if (failures++ < 10) printf("FAIL MXFP4 decode round %d i %d: got %.9g ref %.9g\n", round, i, (double)got[i], (double)ref[i]);
                return;
            }
        }
        if (decode_only) continue;
        const void *in[4];
        for (int j = 0; j < 4; j++) {
            for (int i = 0; i < N; i++) x[j][i] = ((float)(next_u32() >> 8) / 8388608.0f - 1.0f) * 3.0f;
            quant_input(T_MXFP4, x[j], y[j], N);
            in[j] = y[j];
        }
        float four[4];
        quant_dot4_for(T_MXFP4)(N, row, in, four);
        for (int j = 0; j < 4; j++) {
            double want = 0.0, mag = 0.0;
            for (int b = 0; b < N / 32; b++) {
                const float dy = ref_fp16_to_f32(y[j][b].d);
                for (int i = 0; i < 32; i++) {
                    const double t = (double)ref[b * 32 + i] * (double)dy * y[j][b].qs[i];
                    want += t;
                    mag += fabs(t);
                }
            }
            const float one = quant_dot_for(T_MXFP4)(N, row, y[j]);
            if (fabs((double)one - want) > 1e-5 * mag + 1e-6) {
                if (failures++ < 10) printf("FAIL MXFP4 dot round %d j %d: got %.9g want %.9g\n", round, j, (double)one, want);
                return;
            }
            if (memcmp(&one, &four[j], 4) != 0) {
                if (failures++ < 10) printf("FAIL MXFP4 dot4 round %d j %d: %.9g vs %.9g\n", round, j, (double)four[j], (double)one);
                return;
            }
        }
    }
}

int main(int argc, char **argv) {
    const int decode_only = argc > 1 && strcmp(argv[1], "--decode-only") == 0;
    check_sizes();
    check_iq1s(decode_only);
    check_mxfp4(decode_only);
    printf("quant_n01 (%s): %s (%d failures)\n", decode_only ? "decode-only" : "full", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
