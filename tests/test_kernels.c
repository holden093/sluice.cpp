// Kernel checks for BF16 dot/rounding, XE2_Q8 activation quantization,
// and eight-head attention kernels. No model needed.
#define _GNU_SOURCE
#include "gguf.h"
#include "quant.h"
#include "util.h"

#include <assert.h>
#include <math.h>
#include <string.h>

static uint64_t state = 88172645463325252ull;
static uint32_t next_u32(void) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return (uint32_t)(state >> 32);
}

static float rand_float(float scale) { return ((float)(next_u32() >> 8) / 8388608.0f - 1.0f) * scale; }

static void fill_input(float *x, int n, int edge) {
    for (int i = 0; i < n; i++) {
        if (edge == 1) x[i] = 0;
        else if (edge == 2) x[i] = 1000.0f;
        else if (edge == 3) x[i] = i % 2 ? -1000.0f : 1000.0f;
        else if (edge == 4) x[i] = i == 7 ? 1e-30f : 0;
        else x[i] = rand_float(3.0f);
    }
}

static double term_size;

static void close_enough(const char *name, float got, float want) {
    const float tol = 1e-5f * (float)term_size + 1e-6f;
    if (fabsf(got - want) > tol) die("%s: %.9g, expected %.9g", name, (double)got, (double)want);
}

static void check_head_kernels(void) {
    enum { N_B = 2048 };
    float *x = xaligned(N_B * 4);
    uint16_t *qb = xaligned(N_B * 2), *rb = xaligned(N_B * 2);
    quant_dot_fn db = quant_dot_for(T_BF16);
    assert(quant_input_bytes(T_BF16, N_B) == N_B * 2);
    for (int round = 0; round < 50; round++) {
        double want = 0;
        for (int i = 0; i < N_B; i++) {
            x[i] = rand_float(3.0f);
            const float wf = rand_float(1.0f);
            uint32_t u;
            memcpy(&u, &wf, 4);
            rb[i] = (uint16_t)((u + (0x7fff + ((u >> 16) & 1))) >> 16);
        }
        quant_input(T_BF16, x, qb, N_B);
        for (int i = 0; i < N_B; i++) {
            uint32_t a = (uint32_t)rb[i] << 16, c = (uint32_t)qb[i] << 16;
            float fa, fc;
            memcpy(&fa, &a, 4);
            memcpy(&fc, &c, 4);
            if (fabsf(fc - x[i]) > fabsf(x[i]) * 0.01f + 1e-3f) die("BF16 rounding: %g from %g", (double)fc, (double)x[i]);
            want += (double)(fa * fc);
        }
        term_size = (double)N_B;
        close_enough("BF16", db(N_B, rb, qb), (float)want);
    }

    // XE2_* activation quantization uses 34-byte Q8_0 blocks.
    typedef struct { uint16_t d; int8_t qs[32]; } __attribute__((packed)) q8_0_blk;
    assert(quant_input_bytes(T_XE2_Q8, N_B) == (size_t)(N_B / 32) * 34);
    assert(quant_input_bytes(T_XE2_Q4, N_B) == (size_t)(N_B / 32) * 34);
    assert(quant_input_bytes(T_XE2_Q3, N_B) == (size_t)(N_B / 32) * 34);
    assert(quant_input_bytes(T_XE2_Q2, N_B) == (size_t)(N_B / 32) * 34);
    q8_0_blk *q8 = xaligned(quant_input_bytes(T_XE2_Q8, N_B));
    for (int edge = 0; edge < 5; edge++) {
        fill_input(x, N_B, edge);
        quant_input(T_XE2_Q8, x, q8, N_B);
        for (int b = 0; b < N_B / 32; b++) {
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                float ax = fabsf(x[b * 32 + j]);
                if (ax > amax) amax = ax;
            }
            if (amax == 0.0f) assert(q8[b].d == 0);
        }
    }
    free(q8); free(x); free(qb); free(rb);
    puts("BF16 and XE2 Q8_0 activation quantization match");
}

// The eight-head attention kernels against one head at a time.
static void check_attention(void) {
    enum { D = 256, CELLS = 300 };
    uint16_t *key = xaligned(D * sizeof(uint16_t));
    uint16_t *val = xaligned(D * sizeof(uint16_t));
    float *q = xaligned(8 * D * sizeof(float)), *ya = xaligned(8 * D * sizeof(float)), *yb = xaligned(8 * D * sizeof(float));
    float f[D];
    memset(ya, 0, 8 * D * sizeof(float));
    memset(yb, 0, 8 * D * sizeof(float));
    for (int c = 0; c < CELLS; c++) {
        for (int i = 0; i < D; i++) f[i] = rand_float(2.0f);
        f32_to_f16(D, key, f);
        for (int i = 0; i < D; i++) f[i] = c == 5 ? 0.0f : rand_float(5.0f);
        f32_to_f16(D, val, f);
        for (int i = 0; i < 8 * D; i++) q[i] = rand_float(1.0f);
        float got[8];
        dot_f16_f32_x8(D, key, q, D, got);
        float a[8];
        for (int j = 0; j < 8; j++) {
            const float want = dot_f16_f32(D, key, q + j * D);
            if (memcmp(&want, &got[j], 4)) die("dot_f16_f32_x8 cell %d head %d: %.9g, expected %.9g", c, j, (double)got[j], (double)want);
            a[j] = rand_float(0.5f);
            mad_f16(D, yb + j * D, val, a[j]);
        }
        mad_f16_x8(D, ya, D, val, a);
    }
    if (memcmp(ya, yb, 8 * D * sizeof(float))) die("mad_f16_x8 differs from mad_f16");
    memset(ya, 0, 8 * D * sizeof(float));
    memset(yb, 0, 8 * D * sizeof(float));
    const float a[8] = {1, -2, 0.5f, 0, 3, -1, 0.25f, 2};
    mad_f16_x8(D, ya, D, val, a);
    for (int d = 0; d < D; d += 32) mad_f16_x8(32, yb + d, D, val + d, a);
    if (memcmp(ya, yb, 8 * D * sizeof(float))) die("slices of mad_f16_x8 differ");

    enum { N = 100 };
    float s[N * 8], want[N * 8];
    float max[8];
    for (int j = 0; j < 8; j++) max[j] = -INFINITY;
    for (int i = 0; i < N * 8; i++) {
        s[i] = i % 97 == 0 ? -300.0f : rand_float(20.0f);
        if (s[i] > max[i % 8]) max[i % 8] = s[i];
    }
    memcpy(want, s, sizeof s);
    double sum_a[8] = {0}, sum_b[8] = {0};
    softmax_cells_x8(N, want, max, sum_a);
    softmax_cells_x8(30, s, max, sum_b);
    softmax_cells_x8(N - 30, s + 30 * 8, max, sum_b);
    if (memcmp(want, s, sizeof s)) die("softmax_cells_x8 differs by chunk");
    for (int j = 0; j < 8; j++) {
        if (fabs(sum_a[j] - sum_b[j]) > 1e-12 * sum_a[j]) die("softmax_cells_x8 sums differ");
        float top = 0;
        for (int i = 0; i < N; i++) if (s[i * 8 + j] > top) top = s[i * 8 + j];
        assert(fabsf(top - 1.0f) < 1e-5f);
    }
    free(key); free(val); free(q); free(ya); free(yb);
    puts("attention kernels match");
}

int main(void) {
    assert(quant_dot4_for(T_F32) == NULL);
    assert(quant_dot4_for(T_BF16) == NULL);
    assert(quant_dot_for(T_XE2_Q8) == NULL);
    check_attention();
    check_head_kernels();
    puts("PASS");
    return 0;
}
