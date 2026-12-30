// CPU reference dequantizer and AVX-VNNI / AVX-VNNI-INT8 dot products for XE2_Q8/Q4/Q3/Q2.
#include "quant_xe2.h"
#include "gguf.h"
#include "util.h"

#include <immintrin.h>
#include <string.h>

typedef struct { uint16_t d; int8_t qs[32]; } __attribute__((packed)) xe2_block_q8_0;
_Static_assert(sizeof(xe2_block_q8_0) == 34, "xe2_block_q8_0");

static inline float xe2_fp16_scale(uint16_t h) {
    return (h & 0x7fffu) == 0 ? 0.0f : _cvtsh_ss(h);
}

static inline float xe2_hsum8(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

static inline __m256i xe2_dp_i8_i8(__m256i acc, __m256i a, __m256i b) {
#if defined(__AVXVNNIINT8__)
    return _mm256_dpbssd_epi32(acc, a, b);
#elif defined(__AVXVNNI__)
    const __m256i bias = _mm256_set1_epi8((char)0x80);
    return _mm256_sub_epi32(_mm256_dpbusd_epi32(acc, _mm256_xor_si256(a, bias), b),
                            _mm256_dpbusd_epi32(_mm256_setzero_si256(), bias, b));
#else
#error "AVX-VNNI or AVX-VNNI-INT8 is required"
#endif
}

// Unpack one 32-element sub-block into 8 uint32_t words (each holding 4 signed int8 weights).
static inline void xe2_unpack_sb(uint32_t type, const uint8_t *p0, const uint8_t *p1, int sb, uint32_t w[8]) {
    switch (type) {
        case T_XE2_Q8:
            memcpy(w, p0 + (size_t)sb * 32, 32);
            return;
        case T_XE2_Q4: {
            uint32_t raw[4];
            memcpy(raw, p0 + (size_t)sb * 16, 16);
            for (int i = 0; i < 4; i++) {
                w[2 * i]     = xe2_unpack_q4_lo16(raw[i] & 0xffffu);
                w[2 * i + 1] = xe2_unpack_q4_lo16(raw[i] >> 16);
            }
            return;
        }
        case T_XE2_Q3: {
            const uint8_t *lo2 = p0 + (size_t)sb * 8;
            uint32_t hi1;
            memcpy(&hi1, p1 + (size_t)sb * 4, 4);
            for (int k = 0; k < 8; k++)
                w[k] = xe2_unpack_q3_4(lo2[k], (hi1 >> (4 * k)) & 0xfu);
            return;
        }
        case T_XE2_Q2: {
            const uint8_t *q = p0 + (size_t)sb * 8;
            for (int k = 0; k < 8; k++)
                w[k] = xe2_unpack_q2_4(q[k]);
            return;
        }
    }
    die("xe2_unpack_sb: unsupported type %u", type);
}

static inline uint16_t xe2_sb_scale_u16(uint32_t type, const uint8_t *p1, const uint8_t *p2, int sb) {
    const uint8_t *dp = type == T_XE2_Q3 ? p2 : p1;
    uint16_t h;
    memcpy(&h, dp + (size_t)sb * 2, 2);
    return h;
}

void xe2_decode_row(uint32_t type, const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, float *out, int n) {
    if (n % 32 != 0) die("xe2_decode_row: n=%d is not a multiple of 32", n);
    const int nb = n / 32;
    for (int sb = 0; sb < nb; sb++) {
        uint32_t w[8];
        xe2_unpack_sb(type, p0, p1, sb, w);
        const float d = xe2_fp16_scale(xe2_sb_scale_u16(type, p1, p2, sb));
        const int8_t *q = (const int8_t *)w;
        float *o = out + (size_t)sb * 32;
        for (int i = 0; i < 32; i++) o[i] = d == 0.0f ? 0.0f : d * (float)q[i];
    }
}

float xe2_dot(uint32_t type, int n, const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const void *q8_0_in) {
    const xe2_block_q8_0 *y = q8_0_in;
    const int nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    for (int sb = 0; sb < nb; sb++) {
        uint32_t w[8];
        xe2_unpack_sb(type, p0, p1, sb, w);
        const float dw = xe2_fp16_scale(xe2_sb_scale_u16(type, p1, p2, sb));
        const __m256 d = _mm256_set1_ps(dw * _cvtsh_ss(y[sb].d));
        const __m256i qw = _mm256_loadu_si256((const __m256i *)w);
        const __m256i qy = _mm256_loadu_si256((const __m256i *)y[sb].qs);
        const __m256i s = xe2_dp_i8_i8(_mm256_setzero_si256(), qw, qy);
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc);
    }
    return xe2_hsum8(acc);
}

void xe2_dot4(uint32_t type, int n, const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const void *const *q8_0_ins, float *out) {
    const xe2_block_q8_0 *y0 = q8_0_ins[0], *y1 = q8_0_ins[1], *y2 = q8_0_ins[2], *y3 = q8_0_ins[3];
    const int nb = n / 32;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    const __m256i z = _mm256_setzero_si256();
    for (int sb = 0; sb < nb; sb++) {
        uint32_t w[8];
        xe2_unpack_sb(type, p0, p1, sb, w);
        const float dw = xe2_fp16_scale(xe2_sb_scale_u16(type, p1, p2, sb));
        const __m256i qw = _mm256_loadu_si256((const __m256i *)w);
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(dw * _cvtsh_ss(y0[sb].d)), _mm256_cvtepi32_ps(xe2_dp_i8_i8(z, qw, _mm256_loadu_si256((const __m256i *)y0[sb].qs))), a0);
        a1 = _mm256_fmadd_ps(_mm256_set1_ps(dw * _cvtsh_ss(y1[sb].d)), _mm256_cvtepi32_ps(xe2_dp_i8_i8(z, qw, _mm256_loadu_si256((const __m256i *)y1[sb].qs))), a1);
        a2 = _mm256_fmadd_ps(_mm256_set1_ps(dw * _cvtsh_ss(y2[sb].d)), _mm256_cvtepi32_ps(xe2_dp_i8_i8(z, qw, _mm256_loadu_si256((const __m256i *)y2[sb].qs))), a2);
        a3 = _mm256_fmadd_ps(_mm256_set1_ps(dw * _cvtsh_ss(y3[sb].d)), _mm256_cvtepi32_ps(xe2_dp_i8_i8(z, qw, _mm256_loadu_si256((const __m256i *)y3[sb].qs))), a3);
    }
    out[0] = xe2_hsum8(a0);
    out[1] = xe2_hsum8(a1);
    out[2] = xe2_hsum8(a2);
    out[3] = xe2_hsum8(a3);
}
