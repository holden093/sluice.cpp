// Unit tests for XE2_Q8/Q4/Q3/Q2 CPU reference dequantizers and AVX-VNNI dot products.
// Exhaustively verifies Spec 3.3 / GSQ v2 branchless 2's-complement unpackers (Q8 [-128..+127],
// Q4 [-8..+7], Q3 [-4..+3], Q2 [-2..+1], including -128 * -128 and u == 0, -0.0 / +0.0 / subnormal /
// max FP16 scales) and checks bit-exact xe2_dot4 vs 4x xe2_dot.
#include "gguf.h"
#include "quant.h"
#include "quant_xe2.h"

#include <assert.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint16_t d; int8_t qs[32]; } __attribute__((packed)) q8_0_blk;

static uint32_t rng_state = 0x12345678u;
static uint32_t rng_u32(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    return x;
}

static void check_unpackers(void) {
    // XE2_Q4: all 65536 16-bit pairs (4 nibbles, including u == 0 -> q == -8)
    for (uint32_t r = 0; r < 65536; r++) {
        const uint32_t w = xe2_unpack_q4_lo16(r);
        const int8_t *q = (const int8_t *)&w;
        assert(q[0] == (int)((r & 0xfu)) - 8);
        assert(q[1] == (int)(((r >> 4) & 0xfu)) - 8);
        assert(q[2] == (int)(((r >> 8) & 0xfu)) - 8);
        assert(q[3] == (int)(((r >> 12) & 0xfu)) - 8);
    }
    // XE2_Q3: all 256 lo2 bytes x all 16 hi4 nibbles (including u == 0 -> q == -4)
    for (uint32_t b = 0; b < 256; b++) {
        for (uint32_t h4 = 0; h4 < 16; h4++) {
            const uint32_t w = xe2_unpack_q3_4(b, h4);
            const int8_t *q = (const int8_t *)&w;
            for (int i = 0; i < 4; i++) {
                const int u = (int)(((b >> (2 * i)) & 3u) | (((h4 >> i) & 1u) << 2));
                assert(q[i] == u - 4);
            }
        }
    }
    // XE2_Q2: all 256 bytes (GSQ v2 2's-complement u in [0..3] -> {-2,-1,0,+1})
    for (uint32_t b = 0; b < 256; b++) {
        const uint32_t w = xe2_unpack_q2_4(b);
        const int8_t *q = (const int8_t *)&w;
        for (int i = 0; i < 4; i++) {
            const int u = (int)((b >> (2 * i)) & 3u);
            assert(q[i] == u - 2);
        }
    }
}

static void check_scale_edges(void) {
    const uint16_t scales[] = {0x0000u /* +0.0 */, 0x8000u /* -0.0 */, 0x0001u /* min subnormal */, 0x7bffu /* 65504 */, 0x3c00u /* 1.0 */};
    const uint32_t types[] = {T_XE2_Q8, T_XE2_Q4, T_XE2_Q3, T_XE2_Q2};
    uint8_t p0[32], p1[32], p2[32];
    float out[32];
    for (int ti = 0; ti < 4; ti++) {
        const uint32_t t = types[ti];
        for (int si = 0; si < 5; si++) {
            memset(p0, 0, sizeof p0); // tests u == 0 for Q4/Q3/Q2 and q == 0 for Q8
            memset(p1, 0, sizeof p1);
            memset(p2, 0, sizeof p2);
            if (t == T_XE2_Q3) memcpy(p2, &scales[si], 2);
            else memcpy(p1, &scales[si], 2);
            xe2_decode_row(t, p0, p1, p2, out, 32);
            if (si <= 1) {
                for (int i = 0; i < 32; i++) {
                    uint32_t bits; memcpy(&bits, &out[i], 4);
                    assert(bits == 0x00000000u); // -0.0 scale MUST produce +0.0f
                }
            } else {
                const float d = _cvtsh_ss(scales[si]);
                const float want_q = t == T_XE2_Q8 ? 0.0f : t == T_XE2_Q4 ? -8.0f : t == T_XE2_Q3 ? -4.0f : -2.0f;
                for (int i = 0; i < 32; i++) assert(out[i] == d * want_q);
            }
        }
    }
    // XE2_Q8 extreme int8 magnitudes: -128, -127, +127
    {
        uint16_t one = 0x3c00u;
        memset(p0, 0, sizeof p0);
        p0[0] = (uint8_t)(int8_t)-128;
        p0[1] = (uint8_t)(int8_t)-127;
        p0[2] = (uint8_t)(int8_t)127;
        xe2_decode_row(T_XE2_Q8, p0, (const uint8_t *)&one, NULL, out, 32);
        assert(out[0] == -128.0f && out[1] == -127.0f && out[2] == 127.0f);
    }
    // Exact boundary dot products: -128 (Q8), -8 (Q4 u=0), -4 (Q3 u=0), -2 (Q2 u=0) vs -128 int8 activations.
    // Exercises both __AVXVNNIINT8__ (dpbssd) and __AVXVNNI__ (dpbusd bias) fallback on -128 * -128.
    {
        const int n = 64, nb = n / 32;
        const uint16_t one = 0x3c00u;
        uint8_t b0[64], b1[64], b2[64];
        q8_0_blk x[2];
        for (int sb = 0; sb < nb; sb++) {
            x[sb].d = one;
            memset(x[sb].qs, -128, 32);
        }
        const void *ins[4] = {x, x, x, x};
        const float want[4] = {
            (float)(n * (-128) * (-128)),
            (float)(n * (-8)   * (-128)),
            (float)(n * (-4)   * (-128)),
            (float)(n * (-2)   * (-128)),
        };
        for (int ti = 0; ti < 4; ti++) {
            const uint32_t t = types[ti];
            memset(b0, t == T_XE2_Q8 ? 0x80u : 0x00u, sizeof b0);
            memset(b1, 0, sizeof b1);
            memset(b2, 0, sizeof b2);
            uint8_t *dp = (t == T_XE2_Q3) ? b2 : b1;
            for (int sb = 0; sb < nb; sb++) memcpy(dp + (size_t)sb * 2, &one, 2);
            const float dot1 = xe2_dot(t, n, b0, b1, t == T_XE2_Q3 ? b2 : NULL, x);
            float dot4[4];
            xe2_dot4(t, n, b0, b1, t == T_XE2_Q3 ? b2 : NULL, ins, dot4);
            assert(dot1 == want[ti]);
            for (int k = 0; k < 4; k++) assert(memcmp(&dot1, &dot4[k], 4) == 0);
        }
    }
}

static void check_dots(void) {
    const uint32_t types[] = {T_XE2_Q8, T_XE2_Q4, T_XE2_Q3, T_XE2_Q2};
    const int sizes[] = {64, 256, 512, 2048, 8192};
    for (int ti = 0; ti < 4; ti++) {
        const uint32_t t = types[ti];
        for (int si = 0; si < 5; si++) {
            const int n = sizes[si];
            const size_t rp0 = xe2_plane_row_bytes(t, 0, n);
            const size_t rp1 = xe2_plane_row_bytes(t, 1, n);
            const size_t rp2 = xe2_plane_row_bytes(t, 2, n);
            uint8_t *p0 = calloc(1, rp0 ? rp0 : 1);
            uint8_t *p1 = calloc(1, rp1 ? rp1 : 1);
            uint8_t *p2 = calloc(1, rp2 ? rp2 : 1);
            for (size_t i = 0; i < rp0; i++) p0[i] = (uint8_t)rng_u32();
            if (t == T_XE2_Q3) {
                for (size_t i = 0; i < rp1; i++) p1[i] = (uint8_t)rng_u32();
                for (int b = 0; b < n / 32; b++) {
                    uint16_t h = _cvtss_sh((float)(rng_u32() % 1000) * 1e-4f, _MM_FROUND_TO_NEAREST_INT);
                    memcpy(p2 + (size_t)b * 2, &h, 2);
                }
            } else {
                for (int b = 0; b < n / 32; b++) {
                    uint16_t h = _cvtss_sh((float)(rng_u32() % 1000) * 1e-4f, _MM_FROUND_TO_NEAREST_INT);
                    memcpy(p1 + (size_t)b * 2, &h, 2);
                }
            }
            float *w_f = malloc((size_t)n * sizeof(float));
            xe2_decode_row(t, p0, p1, p2, w_f, n);

            float *x[4];
            q8_0_blk *q[4];
            const void *ins[4];
            for (int k = 0; k < 4; k++) {
                x[k] = malloc((size_t)n * sizeof(float));
                q[k] = malloc((size_t)(n / 32) * sizeof(q8_0_blk));
                for (int i = 0; i < n; i++) x[k][i] = (float)((int)(rng_u32() % 2001) - 1000) * 0.002f;
                quant_input(t, x[k], q[k], n);
                ins[k] = q[k];
            }
            float four[4];
            xe2_dot4(t, n, p0, p1, p2, ins, four);
            for (int k = 0; k < 4; k++) {
                const float one = xe2_dot(t, n, p0, p1, p2, q[k]);
                assert(memcmp(&one, &four[k], 4) == 0); // bit-exact!
                double ref = 0.0, mag = 0.0;
                for (int sb = 0; sb < n / 32; sb++) {
                    const float dx = _cvtsh_ss(q[k][sb].d);
                    for (int j = 0; j < 32; j++) {
                        const double prod = (double)w_f[sb * 32 + j] * (double)(dx * (float)q[k][sb].qs[j]);
                        ref += prod;
                        mag += fabs(prod);
                    }
                }
                const double err = fabs((double)one - ref);
                assert(err <= 1e-6 * (mag > 1.0 ? mag : 1.0));
            }
            for (int k = 0; k < 4; k++) { free(x[k]); free(q[k]); }
            free(w_f); free(p0); free(p1); free(p2);
        }
    }
}

int main(void) {
    check_unpackers();
    check_scale_edges();
    check_dots();
    printf("quant_xe2: PASS (unpackers, scale edges, dot/dot4 bit-exact across 4 types x 5 sizes)\n");
    return 0;
}
