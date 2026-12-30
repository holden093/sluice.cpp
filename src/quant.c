// CPU kernels for F32/F16/BF16 weights, Q8_0 activation quantization (for XE2_* weights),
// attention, and elementwise operations. Legacy GGUF block quant formats are removed;
// split-plane XE2_* dequantization and dot products live in src/quant_xe2.c.
#include "quant.h"
#include "quant_xe2.h"
#include "gguf.h"
#include "util.h"

#include <immintrin.h>
#include <math.h>
#include <string.h>

typedef struct { uint16_t d; int8_t qs[32]; } __attribute__((packed)) block_q8_0;
_Static_assert(sizeof(block_q8_0) == 34, "q8_0");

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
        case T_XE2_Q8: case T_XE2_Q4: case T_XE2_Q3: case T_XE2_Q2: return (size_t)(n / 32) * sizeof(block_q8_0);
    }
    die("no input quantization for weight type %u", weight_type);
}

void quant_input(uint32_t weight_type, const float *x, void *out, int n) {
    switch (weight_type) {
        case T_F32: memcpy(out, x, (size_t)n * 4); return;
        case T_BF16: f32_to_bf16(x, out, n); return;
        case T_XE2_Q8: case T_XE2_Q4: case T_XE2_Q3: case T_XE2_Q2: quant_q8_0(x, out, n); return;
    }
    die("no input quantization for weight type %u", weight_type);
}

//
// Dot products
//

static float dot_f32(int n, const void *row, const void *input) { return vec_dot(n, row, input); }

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

quant_dot_fn quant_dot_for(uint32_t weight_type) {
    switch (weight_type) {
        case T_F32: return dot_f32;
        case T_BF16: return dot_bf16;
        case T_XE2_Q8: case T_XE2_Q4: case T_XE2_Q3: case T_XE2_Q2: return NULL;
    }
    die("no dot product for weight type %u", weight_type);
}

quant_dot4_fn quant_dot4_for(uint32_t weight_type) {
    (void)weight_type;
    return NULL;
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

// Row of n values of a tensor of type F32, F16, BF16, or packed XE2_* as floats.
void quant_decode_row(uint32_t type, const void *row, float *out, int n) {
    switch (type) {
        case T_F32: memcpy(out, row, (size_t)n * 4); return;
        case T_F16: f16_to_f32(n, out, row); return;
        case T_BF16: {
            const uint16_t *x = row;
            for (int i = 0; i < n; i++) { const uint32_t u = (uint32_t)x[i] << 16; memcpy(out + i, &u, 4); }
            return;
        }
        case T_XE2_Q8: case T_XE2_Q4: case T_XE2_Q3: case T_XE2_Q2: {
            const uint8_t *p0 = row;
            const uint8_t *p1 = p0 + xe2_plane_row_bytes(type, 0, n);
            const uint8_t *p2 = type == T_XE2_Q3 ? p1 + xe2_plane_row_bytes(type, 1, n) : NULL;
            xe2_decode_row(type, p0, p1, p2, out, n);
            return;
        }
    }
    die("no row decoder for weight type %u", type);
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
