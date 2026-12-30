// Quantized kernels. Layouts and integer math follow ggml (MIT), so logits can
// be compared with the llama.cpp reference. Rewrites for speed must keep these
// results: tests/compare_logits.py checks them against the reference.
#include "quant.h"
#include "quant_xe2.h"
#include "gguf.h"
#include "tables.h"
#include "util.h"

#include <immintrin.h>
#include <math.h>
#include <string.h>

#define QK_K 256

typedef struct { float d; int8_t qs[QK_K]; int16_t bsums[QK_K / 16]; } block_q8_k;

typedef struct { uint16_t d; int8_t qs[32]; } __attribute__((packed)) block_q8_0;

typedef struct {
    uint16_t d;
    uint8_t qs[QK_K / 4];
    uint8_t qh[QK_K / 32];
    uint8_t signs[QK_K / 8];
    uint8_t scales[QK_K / 64];
} __attribute__((packed)) block_iq3_s;

typedef struct {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[QK_K / 64];
    uint8_t qs[QK_K / 2];
} __attribute__((packed)) block_iq4_xs;

typedef struct {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t scales[QK_K / 16];
    uint16_t d;
} __attribute__((packed)) block_q6_k;

typedef struct {
    uint8_t hmask[QK_K / 8];
    uint8_t qs[QK_K / 4];
    uint8_t scales[12];
    uint16_t d;
} __attribute__((packed)) block_q3_k;

typedef struct {
    uint16_t d, dmin;
    uint8_t scales[12];
    uint8_t qs[QK_K / 2];
} __attribute__((packed)) block_q4_k;

typedef struct {
    uint16_t d, dmin;
    uint8_t scales[12];
    uint8_t qh[QK_K / 8];
    uint8_t qs[QK_K / 2];
} __attribute__((packed)) block_q5_k;

typedef struct { uint16_t d; uint8_t qs[16]; } __attribute__((packed)) block_iq4_nl;
typedef struct { uint8_t e; uint8_t qs[16]; } __attribute__((packed)) block_mxfp4;

_Static_assert(sizeof(block_q5_k) == 176, "q5_k");
_Static_assert(sizeof(block_iq4_nl) == 18, "iq4_nl");
_Static_assert(sizeof(block_mxfp4) == 17, "mxfp4");
_Static_assert(sizeof(block_q3_k) == 110, "q3_k");
_Static_assert(sizeof(block_q4_k) == 144, "q4_k");
_Static_assert(sizeof(block_q8_k) == 292, "q8_k");
_Static_assert(sizeof(block_q8_0) == 34, "q8_0");
_Static_assert(sizeof(block_iq3_s) == 110, "iq3_s");
_Static_assert(sizeof(block_iq4_xs) == 136, "iq4_xs");
_Static_assert(sizeof(block_q6_k) == 210, "q6_k");

static inline float fp16_to_f32(uint16_t h) { return _cvtsh_ss(h); }
static inline uint16_t f32_to_fp16(float f) { return (uint16_t)_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT); }

static inline float hsum8(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

//
// Input quantization
//

static void quant_q8_0(const float *x, block_q8_0 *y, int n) {
    int nb = n / 32;
    for (int i = 0; i < nb; i++, x += 32) {
        __m256 v[4];
        __m256 mx = _mm256_setzero_ps();
        const __m256 sign = _mm256_set1_ps(-0.0f);
        for (int j = 0; j < 4; j++) {
            v[j] = _mm256_loadu_ps(x + 8 * j);
            mx = _mm256_max_ps(mx, _mm256_andnot_ps(sign, v[j]));
        }
        __m128 m4 = _mm_max_ps(_mm256_extractf128_ps(mx, 1), _mm256_castps256_ps128(mx));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float amax = _mm_cvtss_f32(m4);
        y[i].d = f32_to_fp16(amax / 127.f);
        const __m256 mul = _mm256_set1_ps(amax != 0.0f ? 127.f / amax : 0.0f);
        __m256i q[4];
        for (int j = 0; j < 4; j++)
            q[j] = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v[j], mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i a = _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3]));
        a = _mm256_permutevar8x32_epi32(a, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256((__m256i *)y[i].qs, a);
    }
}

static void quant_q8_k(const float *x, block_q8_k *y, int n) {
    int nb = n / QK_K;
    for (int i = 0; i < nb; i++, x += QK_K) {
        float mx = 0, amax = 0;
        for (int j = 0; j < QK_K; j++) {
            float ax = fabsf(x[j]);
            if (ax > amax) { amax = ax; mx = x[j]; }
        }
        if (amax == 0) {
            y[i].d = 0;
            memset(y[i].qs, 0, QK_K);
            memset(y[i].bsums, 0, sizeof y[i].bsums);
            continue;
        }
        const float iscale = -127.f / mx;
        for (int j = 0; j < QK_K; j++) {
            int v = (int)lrintf(iscale * x[j]);
            y[i].qs[j] = (int8_t)(v < 127 ? v : 127);
        }
        for (int j = 0; j < QK_K / 16; j++) {
            int sum = 0;
            for (int k = 0; k < 16; k++) sum += y[i].qs[j * 16 + k];
            y[i].bsums[j] = (int16_t)sum;
        }
        y[i].d = 1 / iscale;
    }
}

// Same rounding as ggml_compute_fp32_to_bf16.
static void f32_to_bf16(const float *x, uint16_t *y, int n) {
    for (int i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &x[i], 4);
        if ((u & 0x7fffffff) > 0x7f800000) y[i] = (uint16_t)((u >> 16) | 64);
        else y[i] = (uint16_t)((u + (0x7fff + ((u >> 16) & 1))) >> 16);
    }
}

size_t quant_input_bytes(uint32_t weight_type, int n) {
    switch (weight_type) {
        case T_F32: return (size_t)n * 4;
        case T_BF16: return (size_t)n * 2;
        case T_Q8_0: case T_MXFP4: case T_XE2_Q8: case T_XE2_Q4: case T_XE2_Q3: case T_XE2_Q2: return (size_t)(n / 32) * sizeof(block_q8_0);
        case T_Q3_K: case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_IQ3_S: case T_IQ4_XS: case T_IQ1_M: case T_IQ1_S: case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S: case T_IQ3_XXS: return (size_t)(n / QK_K) * sizeof(block_q8_k);
    }
    die("no input quantization for weight type %u", weight_type);
}

void quant_input(uint32_t weight_type, const float *x, void *out, int n) {
    switch (weight_type) {
        case T_F32: memcpy(out, x, (size_t)n * 4); return;
        case T_BF16: f32_to_bf16(x, out, n); return;
        case T_Q8_0: case T_MXFP4: case T_XE2_Q8: case T_XE2_Q4: case T_XE2_Q3: case T_XE2_Q2: quant_q8_0(x, out, n); return;
        case T_Q3_K: case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_IQ3_S: case T_IQ4_XS: case T_IQ1_M: case T_IQ1_S: case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S: case T_IQ3_XXS: quant_q8_k(x, out, n); return;
    }
    die("no input quantization for weight type %u", weight_type);
}

//
// Dot products
//

static float dot_f32(int n, const void *row, const void *input) { return vec_dot(n, row, input); }

static inline __m256i dp_i8_i8(__m256i acc, __m256i a, __m256i b) {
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

static float dot_q8_0(int n, const void *row, const void *input) {
    const block_q8_0 *x = row, *y = input;
    int nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const __m256 d = _mm256_set1_ps(fp16_to_f32(x[i].d) * fp16_to_f32(y[i].d));
        __m256i qx = _mm256_loadu_si256((const __m256i *)x[i].qs);
        __m256i qy = _mm256_loadu_si256((const __m256i *)y[i].qs);
        __m256i s = dp_i8_i8(_mm256_setzero_si256(), qx, qy);
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc);
    }
    return hsum8(acc);
}

static float dot_iq3_s(int n, const void *row, const void *input) {
    const block_iq3_s *x = row;
    const block_q8_k *y = input;
    int nb = n / QK_K;

    static const uint8_t k_mask1[32] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
    static const uint8_t k_mask2[32] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const __m256i mask1 = _mm256_loadu_si256((const __m256i *)k_mask1);
    const __m256i mask2 = _mm256_loadu_si256((const __m256i *)k_mask2);
    const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    const __m256i idx_mask = _mm256_set1_epi32(256);

    struct { __m256i vec[2]; } idx;

    __m256 accum = _mm256_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_f32(x[i].d) * y[i].d;
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const uint16_t *signs = (const uint16_t *)x[i].signs;
        const int8_t *q8 = y[i].qs;
        __m256i sum1 = _mm256_setzero_si256();
        __m256i sum2 = _mm256_setzero_si256();
        for (int ib = 0; ib < QK_K / 32; ib += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i idx_l = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)qs)); qs += 16;
            idx.vec[0] = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(qh[ib + 0]), idx_shift), idx_mask);
            idx.vec[1] = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(qh[ib + 1]), idx_shift), idx_mask);
            idx.vec[0] = _mm256_or_si256(idx.vec[0], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(idx_l)));
            idx.vec[1] = _mm256_or_si256(idx.vec[1], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(idx_l, 1)));

            const __m256i q2_1 = _mm256_i32gather_epi32((const int *)iq3s_grid, idx.vec[0], 4);
            const __m256i q2_2 = _mm256_i32gather_epi32((const int *)iq3s_grid, idx.vec[1], 4);

            __m256i aux = _mm256_set1_epi32((int)(signs[0] | ((uint32_t)signs[1] << 16)));
            aux = _mm256_and_si256(_mm256_shuffle_epi8(aux, mask1), mask2);
            const __m256i s2_1 = _mm256_cmpeq_epi8(aux, mask2);
            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);

            aux = _mm256_set1_epi32((int)(signs[2] | ((uint32_t)signs[3] << 16)));
            aux = _mm256_and_si256(_mm256_shuffle_epi8(aux, mask1), mask2);
            const __m256i s2_2 = _mm256_cmpeq_epi8(aux, mask2);
            const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);
            signs += 4;

            const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = x[i].scales[ib / 2] & 0xf;
            const uint16_t ls2 = x[i].scales[ib / 2] >> 4;
            sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(dot1, _mm256_set1_epi16((short)(2 * ls1 + 1))));
            sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(dot2, _mm256_set1_epi16((short)(2 * ls2 + 1))));
        }
        accum = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sum1, sum2)), accum);
    }
    return hsum8(accum);
}

static inline __m256i mul_add_epi8(__m256i x, __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_maddubs_epi16(ax, sy);
}

static float dot_iq4_xs(int n, const void *row, const void *input) {
    const block_iq4_xs *x = row;
    const block_q8_k *y = input;
    int nb = n / QK_K;

    const __m128i values = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const __m128i m4b = _mm_set1_epi8(0x0f);

    __m256 accum = _mm256_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const uint8_t *qs = x[i].qs;
        const int8_t *q8 = y[i].qs;
        uint16_t sh = x[i].scales_h;
        __m256i sum1 = _mm256_setzero_si256();
        __m256i sum2 = _mm256_setzero_si256();
        for (int ib = 0; ib < QK_K / 32; ib += 2) {
            const __m128i b1 = _mm_loadu_si128((const __m128i *)qs); qs += 16;
            const __m128i b2 = _mm_loadu_si128((const __m128i *)qs); qs += 16;
            const __m256i q8b1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8b2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q4b1 = _mm256_set_m128i(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(b1, 4), m4b)),
                                                  _mm_shuffle_epi8(values, _mm_and_si128(b1, m4b)));
            const __m256i q4b2 = _mm256_set_m128i(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(b2, 4), m4b)),
                                                  _mm_shuffle_epi8(values, _mm_and_si128(b2, m4b)));
            const __m256i p1 = mul_add_epi8(q4b1, q8b1);
            const __m256i p2 = mul_add_epi8(q4b2, q8b2);
            const int16_t ls1 = (int16_t)(((x[i].scales_l[ib / 2] & 0xf) | ((sh << 4) & 0x30)) - 32);
            const int16_t ls2 = (int16_t)(((x[i].scales_l[ib / 2] >> 4) | ((sh << 2) & 0x30)) - 32);
            sh >>= 4;
            sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(p1, _mm256_set1_epi16(ls1)));
            sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(p2, _mm256_set1_epi16(ls2)));
        }
        accum = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_f32(x[i].d) * y[i].d),
                                _mm256_cvtepi32_ps(_mm256_add_epi32(sum1, sum2)), accum);
    }
    return hsum8(accum);
}

static float dot_q6_k(int n, const void *row, const void *input) {
    const block_q6_k *x = row;
    const block_q8_k *y = input;
    int nb = n / QK_K;

    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);
    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; i++) {
        const float d = y[i].d * fp16_to_f32(x[i].d);
        const uint8_t *q4 = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t *q8 = y[i].qs;

        const __m256i q8sums = _mm256_loadu_si256((const __m256i *)y[i].bsums);
        const __m128i scales = _mm_loadu_si128((const __m128i *)x[i].scales);
        const __m256i q8sub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, _mm256_cvtepi8_epi16(scales)), 5);

        __m256i sumi = _mm256_setzero_si256();
        int is = 0;
        for (int j = 0; j < QK_K / 128; j++) {
            const __m256i b1 = _mm256_loadu_si256((const __m256i *)q4); q4 += 32;
            const __m256i b2 = _mm256_loadu_si256((const __m256i *)q4); q4 += 32;
            const __m256i bh = _mm256_loadu_si256((const __m256i *)qh); qh += 32;

            const __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(bh, m3), 4);
            const __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(bh, _mm256_set1_epi8(12)), 2);
            const __m256i h2 = _mm256_and_si256(bh, _mm256_set1_epi8(48));
            const __m256i h3 = _mm256_srli_epi16(_mm256_and_si256(bh, _mm256_set1_epi8(-64)), 2);

            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(b1, m15), h0);
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(b2, m15), h1);
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b1, 4), m15), h2);
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b2, 4), m15), h3);

            __m256i p[4];
            const __m256i *qv[4] = {&q0, &q1, &q2, &q3};
            for (int k = 0; k < 4; k++) {
                const __m256i q8v = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
                p[k] = _mm256_maddubs_epi16(*qv[k], q8v);
                // Two scales apply per 32 values: one for each 16-byte half.
                const __m128i sc = _mm_setr_epi8(
                    x[i].scales[is], x[i].scales[is], x[i].scales[is], x[i].scales[is], x[i].scales[is], x[i].scales[is], x[i].scales[is], x[i].scales[is],
                    x[i].scales[is + 1], x[i].scales[is + 1], x[i].scales[is + 1], x[i].scales[is + 1], x[i].scales[is + 1], x[i].scales[is + 1], x[i].scales[is + 1], x[i].scales[is + 1]);
                is += 2;
                p[k] = _mm256_madd_epi16(_mm256_cvtepi8_epi16(sc), p[k]);
            }
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p[0], p[1]));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p[2], p[3]));
        }
        sumi = _mm256_sub_epi32(sumi, q8sub);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum8(acc);
}

//
// One weight row with four inputs. Each repeats its single-dot function's arithmetic
// per input, in the same order, so the results are identical.
//

static void dot4_q8_0(int n, const void *row, const void *const *inputs, float *out) {
    const block_q8_0 *x = row;
    const block_q8_0 *y[4] = {inputs[0], inputs[1], inputs[2], inputs[3]};
    int nb = n / 32;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; i++) {
        const float dx = fp16_to_f32(x[i].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i *)x[i].qs);
        for (int j = 0; j < 4; j++) {
            const __m256 d = _mm256_set1_ps(dx * fp16_to_f32(y[j][i].d));
            const __m256i qy = _mm256_loadu_si256((const __m256i *)y[j][i].qs);
            const __m256i s = dp_i8_i8(_mm256_setzero_si256(), qx, qy);
            acc[j] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(s), acc[j]);
        }
    }
    for (int j = 0; j < 4; j++) out[j] = hsum8(acc[j]);
}

static void dot4_iq3_s(int n, const void *row, const void *const *inputs, float *out) {
    const block_iq3_s *x = row;
    const block_q8_k *y[4] = {inputs[0], inputs[1], inputs[2], inputs[3]};
    int nb = n / QK_K;

    static const uint8_t k_mask1[32] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
    static const uint8_t k_mask2[32] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const __m256i mask1 = _mm256_loadu_si256((const __m256i *)k_mask1);
    const __m256i mask2 = _mm256_loadu_si256((const __m256i *)k_mask2);
    const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    const __m256i idx_mask = _mm256_set1_epi32(256);

    __m256 accum[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; i++) {
        const float dx = fp16_to_f32(x[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const uint16_t *signs = (const uint16_t *)x[i].signs;
        __m256i sum[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
        for (int ib = 0; ib < QK_K / 32; ib += 2) {
            const __m256i idx_l = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)qs)); qs += 16;
            __m256i i0 = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(qh[ib + 0]), idx_shift), idx_mask);
            __m256i i1 = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(qh[ib + 1]), idx_shift), idx_mask);
            i0 = _mm256_or_si256(i0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(idx_l)));
            i1 = _mm256_or_si256(i1, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(idx_l, 1)));
            const __m256i q2_1 = _mm256_i32gather_epi32((const int *)iq3s_grid, i0, 4);
            const __m256i q2_2 = _mm256_i32gather_epi32((const int *)iq3s_grid, i1, 4);

            __m256i aux = _mm256_set1_epi32((int)(signs[0] | ((uint32_t)signs[1] << 16)));
            aux = _mm256_and_si256(_mm256_shuffle_epi8(aux, mask1), mask2);
            const __m256i s2_1 = _mm256_cmpeq_epi8(aux, mask2);
            aux = _mm256_set1_epi32((int)(signs[2] | ((uint32_t)signs[3] << 16)));
            aux = _mm256_and_si256(_mm256_shuffle_epi8(aux, mask1), mask2);
            const __m256i s2_2 = _mm256_cmpeq_epi8(aux, mask2);
            signs += 4;

            const __m256i sc1 = _mm256_set1_epi16((short)(2 * (x[i].scales[ib / 2] & 0xf) + 1));
            const __m256i sc2 = _mm256_set1_epi16((short)(2 * (x[i].scales[ib / 2] >> 4) + 1));
            for (int j = 0; j < 4; j++) {
                const int8_t *q8 = y[j][i].qs + ib * 32;
                const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8);
                const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
                const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);
                const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);
                sum[j] = _mm256_add_epi32(sum[j], _mm256_madd_epi16(_mm256_maddubs_epi16(q2_1, q8s_1), sc1));
                sum[j] = _mm256_add_epi32(sum[j], _mm256_madd_epi16(_mm256_maddubs_epi16(q2_2, q8s_2), sc2));
            }
        }
        for (int j = 0; j < 4; j++)
            accum[j] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[j][i].d), _mm256_cvtepi32_ps(sum[j]), accum[j]);
    }
    for (int j = 0; j < 4; j++) out[j] = hsum8(accum[j]);
}

static void dot4_iq4_xs(int n, const void *row, const void *const *inputs, float *out) {
    const block_iq4_xs *x = row;
    const block_q8_k *y[4] = {inputs[0], inputs[1], inputs[2], inputs[3]};
    int nb = n / QK_K;

    const __m128i values = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const __m128i m4b = _mm_set1_epi8(0x0f);

    __m256 accum[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; i++) {
        const float dx = fp16_to_f32(x[i].d);
        const uint8_t *qs = x[i].qs;
        uint16_t sh = x[i].scales_h;
        __m256i sum[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
        for (int ib = 0; ib < QK_K / 32; ib += 2) {
            const __m128i b1 = _mm_loadu_si128((const __m128i *)qs); qs += 16;
            const __m128i b2 = _mm_loadu_si128((const __m128i *)qs); qs += 16;
            const __m256i q4b1 = _mm256_set_m128i(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(b1, 4), m4b)),
                                                  _mm_shuffle_epi8(values, _mm_and_si128(b1, m4b)));
            const __m256i q4b2 = _mm256_set_m128i(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(b2, 4), m4b)),
                                                  _mm_shuffle_epi8(values, _mm_and_si128(b2, m4b)));
            const __m256i ax1 = _mm256_sign_epi8(q4b1, q4b1);
            const __m256i ax2 = _mm256_sign_epi8(q4b2, q4b2);
            const __m256i ls1 = _mm256_set1_epi16((int16_t)(((x[i].scales_l[ib / 2] & 0xf) | ((sh << 4) & 0x30)) - 32));
            const __m256i ls2 = _mm256_set1_epi16((int16_t)(((x[i].scales_l[ib / 2] >> 4) | ((sh << 2) & 0x30)) - 32));
            sh >>= 4;
            for (int j = 0; j < 4; j++) {
                const int8_t *q8 = y[j][i].qs + ib * 32;
                const __m256i p1 = _mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)q8), q4b1));
                const __m256i p2 = _mm256_maddubs_epi16(ax2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(q8 + 32)), q4b2));
                sum[j] = _mm256_add_epi32(sum[j], _mm256_madd_epi16(p1, ls1));
                sum[j] = _mm256_add_epi32(sum[j], _mm256_madd_epi16(p2, ls2));
            }
        }
        for (int j = 0; j < 4; j++)
            accum[j] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[j][i].d), _mm256_cvtepi32_ps(sum[j]), accum[j]);
    }
    for (int j = 0; j < 4; j++) out[j] = hsum8(accum[j]);
}

//
// The low-bit IQ types (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS) share one kernel shape. Each 32 weights of a block decode to int8 values (low_values) and two integer
// scales, one per 16; the dot is the int32 sum of scale * weight * input per block, times a float factor (low_factor), as in ggml's vec_dot kernels. The layouts
// follow ggml-quants.c; IQ1_M's grid values are -1, 0 or 1 shifted by +-1/8, kept here as 8 g +- 1.
//

enum { LOW_BYTES_IQ1_S = 50, LOW_BYTES_IQ1_M = 56, LOW_BYTES_IQ2_XXS = 66, LOW_BYTES_IQ2_XS = 74, LOW_BYTES_IQ2_S = 82, LOW_BYTES_IQ3_XXS = 98 };

// The value of one unit of (scale * int8 weight) of a block.
static inline __attribute__((always_inline)) float low_factor(uint32_t type, const uint8_t *blk) {
    if (type == T_IQ1_M) { // the F16 block scale is spread over the top 4 bits of the first four 16-bit scale words
        uint16_t sc[4];
        memcpy(sc, blk + 48, 8);
        return fp16_to_f32((uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000))) * 0.125f;
    }
    uint16_t d;
    memcpy(&d, blk, 2);
    return fp16_to_f32(d) * (type == T_IQ3_XXS ? 0.25f : 0.125f);
}

// 0xff where the bit of the 32 sign bits is set (value j of the 32 takes bit j).
static inline __m256i low_sign_mask(uint32_t bits) {
    const __m256i bytes = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    return _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)bits), bytes), bit), bit);
}

static inline __m256i low_negate(__m256i v, __m256i mask) { return _mm256_sub_epi8(_mm256_xor_si256(v, mask), mask); }

// The 32 weights of group g (0..7) of a block and the scales of its two halves.
static inline __attribute__((always_inline)) __m256i low_values(uint32_t type, const uint8_t *blk, int g, int *s0, int *s1) {
    if (type == T_IQ2_XXS) {
        const uint8_t *p = blk + 2 + 8 * g;
        uint32_t aux;
        memcpy(&aux, p + 4, 4);
        const __m256i v = _mm256_set_epi64x((long long)iq2xxs_grid[p[3]], (long long)iq2xxs_grid[p[2]], (long long)iq2xxs_grid[p[1]], (long long)iq2xxs_grid[p[0]]);
        const uint32_t signs = (uint32_t)ksigns_iq2xs[aux & 127] | (uint32_t)ksigns_iq2xs[(aux >> 7) & 127] << 8 |
                               (uint32_t)ksigns_iq2xs[(aux >> 14) & 127] << 16 | (uint32_t)ksigns_iq2xs[(aux >> 21) & 127] << 24;
        *s0 = *s1 = 2 * (int)(aux >> 28) + 1;
        return low_negate(v, low_sign_mask(signs));
    }
    if (type == T_IQ2_XS) {
        uint16_t q[4];
        memcpy(q, blk + 2 + 8 * g, 8);
        const uint8_t sc = blk[66 + g];
        const __m256i v = _mm256_set_epi64x((long long)iq2xs_grid[q[3] & 511], (long long)iq2xs_grid[q[2] & 511], (long long)iq2xs_grid[q[1] & 511],
                                            (long long)iq2xs_grid[q[0] & 511]);
        const uint32_t signs = (uint32_t)ksigns_iq2xs[q[0] >> 9] | (uint32_t)ksigns_iq2xs[q[1] >> 9] << 8 | (uint32_t)ksigns_iq2xs[q[2] >> 9] << 16 |
                               (uint32_t)ksigns_iq2xs[q[3] >> 9] << 24;
        *s0 = 2 * (sc & 0xf) + 1;
        *s1 = 2 * (sc >> 4) + 1;
        return low_negate(v, low_sign_mask(signs));
    }
    if (type == T_IQ2_S) { // qs[64]: 32 grid bytes, then 32 sign bytes; qh[8]; scales[8]
        const uint8_t *q = blk + 2 + 4 * g;
        const uint8_t qh = blk[66 + g], sc = blk[74 + g];
        const __m256i v = _mm256_set_epi64x((long long)iq2s_grid[q[3] | (qh << 2 & 0x300)], (long long)iq2s_grid[q[2] | (qh << 4 & 0x300)],
                                            (long long)iq2s_grid[q[1] | (qh << 6 & 0x300)], (long long)iq2s_grid[q[0] | (qh << 8 & 0x300)]);
        uint32_t signs;
        memcpy(&signs, q + 32, 4);
        *s0 = 2 * (sc & 0xf) + 1;
        *s1 = 2 * (sc >> 4) + 1;
        return low_negate(v, low_sign_mask(signs));
    }
    if (type == T_IQ3_XXS) { // qs[96]: 64 grid bytes, then a 32-bit word of scale and signs per group
        const uint8_t *q = blk + 2 + 8 * g;
        uint32_t aux;
        memcpy(&aux, blk + 66 + 4 * g, 4);
        const __m256i v = _mm256_setr_epi32((int)iq3xxs_grid[q[0]], (int)iq3xxs_grid[q[1]], (int)iq3xxs_grid[q[2]], (int)iq3xxs_grid[q[3]],
                                            (int)iq3xxs_grid[q[4]], (int)iq3xxs_grid[q[5]], (int)iq3xxs_grid[q[6]], (int)iq3xxs_grid[q[7]]);
        const uint32_t signs = (uint32_t)ksigns_iq2xs[aux & 127] | (uint32_t)ksigns_iq2xs[(aux >> 7) & 127] << 8 |
                               (uint32_t)ksigns_iq2xs[(aux >> 14) & 127] << 16 | (uint32_t)ksigns_iq2xs[(aux >> 21) & 127] << 24;
        *s0 = *s1 = 2 * (int)(aux >> 28) + 1;
        return low_negate(v, low_sign_mask(signs));
    }
    if (type == T_IQ1_S) { // d[2], qs[32], qh[16] (a 16-bit word per 32 weights: 4 x 3 high index bits, 3-bit scale, delta sign)
        const uint8_t *q = blk + 2 + 4 * g;
        uint16_t qh;
        memcpy(&qh, blk + 34 + 2 * g, 2);
        const __m256i grid = _mm256_set_epi64x((long long)iq1s_grid[q[3] | (((qh >> 9) & 7) << 8)], (long long)iq1s_grid[q[2] | (((qh >> 6) & 7) << 8)],
                                               (long long)iq1s_grid[q[1] | (((qh >> 3) & 7) << 8)], (long long)iq1s_grid[q[0] | ((qh & 7) << 8)]);
        const __m256i delta = _mm256_set1_epi8((qh & 0x8000) ? -1 : 1);
        const __m256i g2 = _mm256_add_epi8(grid, grid), g4 = _mm256_add_epi8(g2, g2);
        *s0 = *s1 = 2 * (int)((qh >> 12) & 7) + 1;
        return _mm256_add_epi8(_mm256_add_epi8(g4, g4), delta);
    }
    // IQ1_M: qs[32], qh[16] (the high 3 index bits and the sign of the 1/8 shift, a nibble per 8 values), scales[8]
    const uint8_t *q = blk + 4 * g;
    const uint8_t *h = blk + 32 + 2 * g;
    uint16_t sc;
    memcpy(&sc, blk + 48 + 2 * (g / 2), 2);
    const __m256i grid = _mm256_set_epi64x((long long)iq1s_grid[q[3] | ((h[1] << 4) & 0x700)], (long long)iq1s_grid[q[2] | ((h[1] << 8) & 0x700)],
                                           (long long)iq1s_grid[q[1] | ((h[0] << 4) & 0x700)], (long long)iq1s_grid[q[0] | ((h[0] << 8) & 0x700)]);
    const __m256i delta = _mm256_set_epi64x(h[1] & 0x80 ? -1 : 0x0101010101010101ll, h[1] & 0x08 ? -1 : 0x0101010101010101ll,
                                            h[0] & 0x80 ? -1 : 0x0101010101010101ll, h[0] & 0x08 ? -1 : 0x0101010101010101ll);
    const __m256i g2 = _mm256_add_epi8(grid, grid), g4 = _mm256_add_epi8(g2, g2);
    *s0 = 2 * ((sc >> (6 * (g % 2))) & 7) + 1;
    *s1 = 2 * ((sc >> (6 * (g % 2) + 3)) & 7) + 1;
    return _mm256_add_epi8(_mm256_add_epi8(g4, g4), delta);
}

static inline __attribute__((always_inline)) void low_dot(uint32_t type, size_t block_bytes, int n, const void *row, const void *const *inputs, int n_in, float *out) {
    const uint8_t *x = row;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < n / QK_K; i++, x += block_bytes) {
        __m256i sum[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
        for (int g = 0; g < QK_K / 32; g++) {
            int s0, s1;
            const __m256i w = low_values(type, x, g, &s0, &s1);
            const __m256i s = _mm256_setr_epi32(s0, s0, s0, s0, s1, s1, s1, s1);
            for (int j = 0; j < n_in; j++) {
                const int8_t *q8 = ((const block_q8_k *)inputs[j])[i].qs + 32 * g;
                const __m256i p = dp_i8_i8(_mm256_setzero_si256(), w, _mm256_loadu_si256((const __m256i *)q8));
                sum[j] = _mm256_add_epi32(sum[j], _mm256_mullo_epi32(p, s));
            }
        }
        const float d = low_factor(type, x);
        for (int j = 0; j < n_in; j++)
            acc[j] = _mm256_fmadd_ps(_mm256_set1_ps(d * ((const block_q8_k *)inputs[j])[i].d), _mm256_cvtepi32_ps(sum[j]), acc[j]);
    }
    for (int j = 0; j < n_in; j++) out[j] = hsum8(acc[j]);
}

static void low_decode_row(uint32_t type, size_t block_bytes, const void *row, float *out, int n) {
    const uint8_t *x = row;
    for (int i = 0; i < n / QK_K; i++, x += block_bytes) {
        const float d = low_factor(type, x);
        for (int g = 0; g < QK_K / 32; g++) {
            int s0, s1;
            int8_t w[32];
            _mm256_storeu_si256((__m256i *)w, low_values(type, x, g, &s0, &s1));
            for (int j = 0; j < 32; j++) *out++ = d * (float)(j < 16 ? s0 : s1) * (float)w[j];
        }
    }
}

#define LOW_TYPE(name, TYPE, BYTES)                                                                                            \
    static float dot_##name(int n, const void *row, const void *input) {                                                       \
        float out;                                                                                                             \
        low_dot(TYPE, BYTES, n, row, &input, 1, &out);                                                                         \
        return out;                                                                                                            \
    }                                                                                                                          \
    static void dot4_##name(int n, const void *row, const void *const *inputs, float *out) { low_dot(TYPE, BYTES, n, row, inputs, 4, out); }
LOW_TYPE(iq1_s, T_IQ1_S, LOW_BYTES_IQ1_S)
LOW_TYPE(iq1_m, T_IQ1_M, LOW_BYTES_IQ1_M)
LOW_TYPE(iq2_xxs, T_IQ2_XXS, LOW_BYTES_IQ2_XXS)
LOW_TYPE(iq2_xs, T_IQ2_XS, LOW_BYTES_IQ2_XS)
LOW_TYPE(iq2_s, T_IQ2_S, LOW_BYTES_IQ2_S)
LOW_TYPE(iq3_xxs, T_IQ3_XXS, LOW_BYTES_IQ3_XXS)
#undef LOW_TYPE

// MXFP4 (32-weight blocks, 17 bytes: E8M0 scale + 16 bytes of split-half E2M1 nibbles), Q8_0 input.
static const int8_t kvalues_mxfp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

static inline float e8m0_to_fp32_half(uint8_t x) {
    const uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t)(x - 1u) << 23);
    float r;
    memcpy(&r, &bits, 4);
    return r;
}

static inline __attribute__((always_inline)) void mxfp4_dot(int n, const void *row, const void *const *inputs, int n_in, float *out) {
    const block_mxfp4 *x = row;
    const int nb = n / 32;
    const __m128i lut = _mm_loadu_si128((const __m128i *)kvalues_mxfp4);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; i++) {
        const __m128i b = _mm_loadu_si128((const __m128i *)x[i].qs);
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(b, m4));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(b, 4), m4));
        const __m256i w = _mm256_set_m128i(hi, lo);
        const float dx = e8m0_to_fp32_half(x[i].e);
        for (int j = 0; j < n_in; j++) {
            const block_q8_0 *y = (const block_q8_0 *)inputs[j] + i;
            const __m256i p = _mm256_dpbssd_epi32(_mm256_setzero_si256(), w, _mm256_loadu_si256((const __m256i *)y->qs));
            acc[j] = _mm256_fmadd_ps(_mm256_set1_ps(dx * fp16_to_f32(y->d)), _mm256_cvtepi32_ps(p), acc[j]);
        }
    }
    for (int j = 0; j < n_in; j++) out[j] = hsum8(acc[j]);
}

static float dot_mxfp4(int n, const void *row, const void *input) {
    float out;
    mxfp4_dot(n, row, &input, 1, &out);
    return out;
}
static void dot4_mxfp4(int n, const void *row, const void *const *inputs, float *out) { mxfp4_dot(n, row, inputs, 4, out); }

quant_dot4_fn quant_dot4_for(uint32_t weight_type) {
    switch (weight_type) {
        case T_Q8_0: return dot4_q8_0;
        case T_MXFP4: return dot4_mxfp4;
        case T_IQ3_S: return dot4_iq3_s;
        case T_IQ4_XS: return dot4_iq4_xs;
        case T_IQ1_S: return dot4_iq1_s;
        case T_IQ1_M: return dot4_iq1_m;
        case T_IQ2_XXS: return dot4_iq2_xxs;
        case T_IQ2_XS: return dot4_iq2_xs;
        case T_IQ2_S: return dot4_iq2_s;
        case T_IQ3_XXS: return dot4_iq3_xxs;
    }
    return NULL;
}

static inline __m256 bf16_load(const uint16_t *p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p)), 16));
}

// Same accumulator order as ggml's AVX2 path.
static float dot_bf16(int n, const void *row, const void *input) {
    const uint16_t *x = row, *y = input;
    __m256 c1 = _mm256_setzero_ps(), c2 = c1, c3 = c1, c4 = c1;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        c1 = _mm256_add_ps(_mm256_mul_ps(bf16_load(x + i), bf16_load(y + i)), c1);
        c2 = _mm256_add_ps(_mm256_mul_ps(bf16_load(x + i + 8), bf16_load(y + i + 8)), c2);
        c3 = _mm256_add_ps(_mm256_mul_ps(bf16_load(x + i + 16), bf16_load(y + i + 16)), c3);
        c4 = _mm256_add_ps(_mm256_mul_ps(bf16_load(x + i + 24), bf16_load(y + i + 24)), c4);
    }
    double sum = (double)hsum8(_mm256_add_ps(_mm256_add_ps(c1, c3), _mm256_add_ps(c2, c4)));
    for (; i < n; i++) {
        uint32_t a = (uint32_t)x[i] << 16, b = (uint32_t)y[i] << 16;
        float fa, fb;
        memcpy(&fa, &a, 4);
        memcpy(&fb, &b, 4);
        sum += (double)(fa * fb);
    }
    return (float)sum;
}

static inline __m256i scale_shuffle_q3k(int i) {
    static const uint8_t k[128] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    };
    return _mm256_loadu_si256((const __m256i *)k + i);
}

static float dot_q3_k(int n, const void *row, const void *input) {
    const block_q3_k *x = row;
    const block_q8_k *y = input;
    const int nb = n / QK_K;
    const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
    const __m256i m3 = _mm256_set1_epi8(3), mone = _mm256_set1_epi8(1);
    const __m128i m32 = _mm_set1_epi8(32);
    __m256 acc = _mm256_setzero_ps();
    uint32_t aux[3];

    for (int i = 0; i < nb; i++) {
        const float d = y[i].d * fp16_to_f32(x[i].d);
        const uint8_t *q3 = x[i].qs;
        const int8_t *q8 = y[i].qs;
        memcpy(aux, x[i].scales, 12);
        __m128i scales128 = _mm_set_epi32(
            (int)(((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
            (int)(((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
            (int)((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),
            (int)((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));
        scales128 = _mm_sub_epi8(scales128, m32);
        const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
        const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
        const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
        const __m256i scales[2] = {_mm256_set_m128i(l_scales, l_scales), _mm256_set_m128i(h_scales, h_scales)};
        const __m256i hbits = _mm256_loadu_si256((const __m256i *)x[i].hmask);
        __m256i sumi = _mm256_setzero_si256();
        int bit = 0;

        for (int j = 0; j < QK_K / 128; j++) {
            const __m256i q3bits = _mm256_loadu_si256((const __m256i *)q3); q3 += 32;
            __m256i parts[4];
            for (int k = 0; k < 4; k++) {
                const __m256i q3l = _mm256_and_si256(_mm256_srli_epi16(q3bits, 2 * k), m3);
                const __m256i q3h = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
                bit++;
                const __m256i q8v = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
                const __m256i p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(q3l, q8v), _mm256_maddubs_epi16(q3h, q8v));
                parts[k] = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], scale_shuffle_q3k(k)), p16);
            }
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(parts[0], parts[1]), _mm256_add_epi32(parts[2], parts[3])));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum8(acc);
}

static inline __m256i scale_shuffle_k4(int i) {
    static const uint8_t k[256] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
         2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
         6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
        14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    };
    return _mm256_loadu_si256((const __m256i *)k + i);
}

static float dot_q4_k(int n, const void *row, const void *input) {
    const block_q4_k *x = row;
    const block_q8_k *y = input;
    const int nb = n / QK_K;
    const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();
    uint32_t utmp[4];

    for (int i = 0; i < nb; i++) {
        const float d = y[i].d * fp16_to_f32(x[i].d);
        const float dmin = -y[i].d * fp16_to_f32(x[i].dmin);
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8_t *q4 = x[i].qs;
        const int8_t *q8 = y[i].qs;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int)utmp[3], (int)utmp[2], (int)utmp[1], (int)utmp[0]));
        const __m256i q8sums = _mm256_loadu_si256((const __m256i *)y[i].bsums);
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_set_m128i(sc128, sc128);
        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < QK_K / 64; j++) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j + 0));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j + 1));
            const __m256i q4bits = _mm256_loadu_si256((const __m256i *)q4); q4 += 32;
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            const __m256i q8l = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8h = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l));
            const __m256i p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
    return hsum8(acc) + _mm_cvtss_f32(acc_m);
}

// Q5_K (the Q4_K layout plus a fifth bit a value in qh): the accumulation order of ggml's AVX2 ggml_vec_dot_q5_K_q8_K, the minimum term summed apart.
static float dot_q5_k(int n, const void *row, const void *input) {
    const block_q5_k *x = row;
    const block_q8_k *y = input;
    const int nb = n / QK_K;
    const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    const __m256i mone = _mm256_set1_epi8(1);
    __m256 acc = _mm256_setzero_ps();
    float summs = 0.f;
    uint32_t utmp[4];

    for (int i = 0; i < nb; i++) {
        const uint8_t *q5 = x[i].qs;
        const int8_t *q8 = y[i].qs;
        const float d = y[i].d * fp16_to_f32(x[i].d);
        const float dmin = -y[i].d * fp16_to_f32(x[i].dmin);
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int)utmp[3], (int)utmp[2], (int)utmp[1], (int)utmp[0]));
        const __m256i q8sums = _mm256_loadu_si256((const __m256i *)y[i].bsums);
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
        summs += dmin * (float)_mm_extract_epi32(hsum, 0);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_set_m128i(sc128, sc128);
        const __m256i hbits = _mm256_loadu_si256((const __m256i *)x[i].qh);
        __m256i hmask = mone;
        __m256i sumi = _mm256_setzero_si256();
        int bit = 0;
        for (int j = 0; j < QK_K / 64; j++) {
            const __m256i scale_0 = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j + 0));
            const __m256i scale_1 = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j + 1));
            const __m256i q5bits = _mm256_loadu_si256((const __m256i *)q5); q5 += 32;
            const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
            const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_0 = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);
            const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_1 = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);
            const __m256i q8_0 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i p16_0 = _mm256_madd_epi16(scale_0, _mm256_maddubs_epi16(q5_0, q8_0));
            const __m256i p16_1 = _mm256_madd_epi16(scale_1, _mm256_maddubs_epi16(q5_1, q8_1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum8(acc) + summs;
}

quant_dot_fn quant_dot_for(uint32_t weight_type) {
    switch (weight_type) {
        case T_F32: return dot_f32;
        case T_BF16: return dot_bf16;
        case T_Q3_K: return dot_q3_k;
        case T_Q4_K: return dot_q4_k;
        case T_Q5_K: return dot_q5_k;
        case T_Q8_0: return dot_q8_0;
        case T_MXFP4: return dot_mxfp4;
        case T_IQ3_S: return dot_iq3_s;
        case T_IQ4_XS: return dot_iq4_xs;
        case T_IQ1_S: return dot_iq1_s;
        case T_IQ1_M: return dot_iq1_m;
        case T_IQ2_XXS: return dot_iq2_xxs;
        case T_IQ2_XS: return dot_iq2_xs;
        case T_IQ2_S: return dot_iq2_s;
        case T_IQ3_XXS: return dot_iq3_xxs;
        case T_Q6_K: return dot_q6_k;
        case T_XE2_Q8: case T_XE2_Q4: case T_XE2_Q3: case T_XE2_Q2: return NULL;
    }
    die("no dot product for weight type %u", weight_type);
}

//
// F32 helpers
//

float vec_dot(int n, const float *a, const float *b) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    float r = hsum8(_mm256_add_ps(s0, s1));
    for (; i < n; i++) r += a[i] * b[i];
    return r;
}

void vec_mad(int n, float *y, const float *x, float a) {
    const __m256 va = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    for (; i < n; i++) y[i] += a * x[i];
}

void vec_scale(int n, float *y, float a) {
    const __m256 va = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_mul_ps(va, _mm256_loadu_ps(y + i)));
    for (; i < n; i++) y[i] *= a;
}

static void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// Row of n values of a tensor of any type that has a decoder, as floats: the formulas of ggml's dequantize_row_* (the F16, BF16 and F32 ones are exact).
void quant_decode_row(uint32_t type, const void *row, float *out, int n) {
    switch (type) {
        case T_F32: memcpy(out, row, (size_t)n * 4); return;
        case T_F16: f16_to_f32(n, out, row); return;
        case T_BF16: {
            const uint16_t *x = row;
            for (int i = 0; i < n; i++) { const uint32_t u = (uint32_t)x[i] << 16; memcpy(out + i, &u, 4); }
            return;
        }
        case T_Q8_0: q8_0_decode_row(row, out, n); return;
        case T_XE2_Q8: case T_XE2_Q4: case T_XE2_Q3: case T_XE2_Q2: {
            const uint8_t *p0 = row;
            const uint8_t *p1 = p0 + xe2_plane_row_bytes(type, 0, n);
            const uint8_t *p2 = type == T_XE2_Q3 ? p1 + xe2_plane_row_bytes(type, 1, n) : NULL;
            xe2_decode_row(type, p0, p1, p2, out, n);
            return;
        }
        case T_MXFP4: {
            const block_mxfp4 *x = row;
            for (int i = 0; i < n / 32; i++) {
                const float d = e8m0_to_fp32_half(x[i].e);
                for (int j = 0; j < 16; j++) {
                    out[i * 32 + j] = (float)kvalues_mxfp4[x[i].qs[j] & 0x0f] * d;
                    out[i * 32 + j + 16] = (float)kvalues_mxfp4[x[i].qs[j] >> 4] * d;
                }
            }
            return;
        }
        case T_IQ1_S: low_decode_row(T_IQ1_S, LOW_BYTES_IQ1_S, row, out, n); return;
        case T_IQ1_M: low_decode_row(T_IQ1_M, LOW_BYTES_IQ1_M, row, out, n); return;
        case T_IQ2_XXS: low_decode_row(T_IQ2_XXS, LOW_BYTES_IQ2_XXS, row, out, n); return;
        case T_IQ2_XS: low_decode_row(T_IQ2_XS, LOW_BYTES_IQ2_XS, row, out, n); return;
        case T_IQ2_S: low_decode_row(T_IQ2_S, LOW_BYTES_IQ2_S, row, out, n); return;
        case T_IQ3_XXS: low_decode_row(T_IQ3_XXS, LOW_BYTES_IQ3_XXS, row, out, n); return;
        case T_IQ4_NL: {
            const block_iq4_nl *x = row;
            for (int i = 0; i < n / 32; i++) {
                const float d = fp16_to_f32(x[i].d);
                for (int j = 0; j < 16; j++) {
                    out[i * 32 + j] = d * (float)kvalues_iq4nl[x[i].qs[j] & 0xf];
                    out[i * 32 + j + 16] = d * (float)kvalues_iq4nl[x[i].qs[j] >> 4];
                }
            }
            return;
        }
        case T_Q5_K: {
            const block_q5_k *x = row;
            for (int i = 0; i < n / QK_K; i++) {
                const uint8_t *ql = x[i].qs, *qh = x[i].qh;
                const float d = fp16_to_f32(x[i].d), min = fp16_to_f32(x[i].dmin);
                int is = 0;
                uint8_t sc, m, u1 = 1, u2 = 2;
                float *y = out + i * QK_K;
                for (int j = 0; j < QK_K; j += 64) {
                    get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                    const float d1 = d * sc, m1 = min * m;
                    get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                    const float d2 = d * sc, m2 = min * m;
                    for (int l = 0; l < 32; l++) *y++ = d1 * (float)((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; l++) *y++ = d2 * (float)((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
                    ql += 32;
                    is += 2;
                    u1 = (uint8_t)(u1 << 2);
                    u2 = (uint8_t)(u2 << 2);
                }
            }
            return;
        }
    }
    die("no row decoder for weight type %u", type);
}

void q8_0_decode_row(const void *row, float *out, int n) {
    const block_q8_0 *x = row;
    for (int i = 0; i < n / 32; i++) {
        const float d = fp16_to_f32(x[i].d);
        for (int j = 0; j < 32; j++) out[i * 32 + j] = (float)x[i].qs[j] * d;
    }
}

static inline __m256 v_exp(__m256 x) {
    const __m256 r = _mm256_set1_ps(0x1.8p23f);
    const __m256 z = _mm256_fmadd_ps(x, _mm256_set1_ps(0x1.715476p+0f), r);
    const __m256 n = _mm256_sub_ps(z, r);
    const __m256 b = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f), _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x));
    const __m256i e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    const __m256 k = _mm256_castsi256_ps(_mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1))));
    const __m256i c = _mm256_castps_si256(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(126), _CMP_GT_OQ));
    const __m256 u = _mm256_mul_ps(b, b);
    const __m256 j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b, _mm256_set1_ps(0x1.573e2ep-5f)), u,
                        _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b, _mm256_set1_ps(0x1.fffdb6p-2f))),
        u, _mm256_mul_ps(_mm256_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm256_movemask_ps(_mm256_castsi256_ps(c))) return _mm256_fmadd_ps(j, k, k);
    const __m256i g = _mm256_and_si256(_mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)), _mm256_set1_epi32((int)0x82000000u));
    const __m256 s1 = _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f000000)));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
    const __m256i d = _mm256_castps_si256(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(192), _CMP_GT_OQ));
    return _mm256_or_ps(
        _mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
        _mm256_andnot_ps(_mm256_castsi256_ps(d),
                         _mm256_or_ps(_mm256_and_ps(_mm256_castsi256_ps(c), _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
                                      _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)))));
}

void vec_silu(int n, float *y, const float *x) {
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 e = v_exp(_mm256_sub_ps(zero, v));
        _mm256_storeu_ps(y + i, _mm256_div_ps(v, _mm256_add_ps(one, e)));
    }
    for (; i < n; i++) y[i] = x[i] / (1.0f + expf(-x[i]));
}

// Scalar on purpose: ggml uses libm's expf here, and the polynomial fails the reference test.
void vec_sigmoid(int n, float *y, const float *x) {
    for (int i = 0; i < n; i++) y[i] = 1.0f / (1.0f + expf(-x[i]));
}

void vec_softmax(int n, float *y, const float *x) {
    float m = -INFINITY;
    for (int i = 0; i < n; i++) if (x[i] > m) m = x[i];
    const __m256 vm = _mm256_set1_ps(m), neg_inf = _mm256_set1_ps(-INFINITY);
    double sum = 0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 e = _mm256_andnot_ps(_mm256_cmp_ps(v, neg_inf, _CMP_EQ_OQ), v_exp(_mm256_sub_ps(v, vm)));
        _mm256_storeu_ps(y + i, e);
        sum += (double)hsum8(e);
    }
    for (; i < n; i++) {
        float v = x[i] == -INFINITY ? 0.0f : expf(x[i] - m);
        y[i] = v;
        sum += v;
    }
    vec_scale(n, y, (float)(1.0 / sum));
}

void f32_to_f16(int n, uint16_t *y, const float *x) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128((__m128i *)(y + i), _mm256_cvtps_ph(_mm256_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT));
    for (; i < n; i++) y[i] = f32_to_fp16(x[i]);
}

void f16_to_f32(int n, float *y, const uint16_t *x) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x + i))));
    for (; i < n; i++) y[i] = fp16_to_f32(x[i]);
}

float dot_f16_f32(int n, const uint16_t *k, const float *q) {
    __m256 s = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        s = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + i))), _mm256_loadu_ps(q + i), s);
    float r = hsum8(s);
    for (; i < n; i++) r += fp16_to_f32(k[i]) * q[i];
    return r;
}

void mad_f16(int n, float *y, const uint16_t *x, float a) {
    const __m256 va = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x + i))), _mm256_loadu_ps(y + i)));
    for (; i < n; i++) y[i] += a * fp16_to_f32(x[i]);
}

void dot_f16_f32_x8(int n, const uint16_t *k, const float *q, int q_stride, float *out) {
    __m256 s[8];
    for (int j = 0; j < 8; j++) s[j] = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + i)));
        for (int j = 0; j < 8; j++) s[j] = _mm256_fmadd_ps(kv, _mm256_loadu_ps(q + j * q_stride + i), s[j]);
    }
    for (int j = 0; j < 8; j++) {
        float r = hsum8(s[j]);
        for (int t = i; t < n; t++) r += fp16_to_f32(k[t]) * q[j * q_stride + t];
        out[j] = r;
    }
}

// libm expf, not the polynomial, which fails the reference test here (see results.md, Phase 5).
void softmax_cells_x8(int n, float *s, const float *max, double *sums) {
    for (int r = 0; r < n; r++, s += 8) {
        for (int j = 0; j < 8; j++) {
            s[j] = expf(s[j] - max[j]);
            sums[j] += s[j];
        }
    }
}

void mad_f16_x8(int n, float *y, int y_stride, const uint16_t *x, const float *a) {
    __m256 va[8];
    for (int j = 0; j < 8; j++) va[j] = _mm256_broadcast_ss(a + j);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 xv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x + i)));
        for (int j = 0; j < 8; j++) {
            float *p = y + j * y_stride + i;
            _mm256_storeu_ps(p, _mm256_fmadd_ps(va[j], xv, _mm256_loadu_ps(p)));
        }
    }
    for (; i < n; i++) {
        const float v = fp16_to_f32(x[i]);
        for (int j = 0; j < 8; j++) y[j * y_stride + i] += a[j] * v;
    }
}
