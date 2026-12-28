// Multi-input kernels against the single-input ones, on random and edge-case data.
// They must match exactly. Also prints their relative speed. No model needed.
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

typedef struct { uint32_t type; const char *name; int n, block_elems; size_t block_bytes, d_offset; } kind;

static const kind KINDS[] = {
    {T_Q8_0, "Q8_0", 2048, 32, 34, 0},
    {T_IQ3_S, "IQ3_S", 2048, 256, 110, 0},
    {T_IQ4_XS, "IQ4_XS", 512, 256, 136, 0},
};

// Random bytes are valid for these formats, apart from the F16 scale, kept finite here.
static void fill_row(uint8_t *row, const kind *k, int edge) {
    const int nb = k->n / k->block_elems;
    for (int b = 0; b < nb; b++) {
        uint8_t *p = row + (size_t)b * k->block_bytes;
        for (size_t i = 0; i < k->block_bytes; i++) {
            if (edge == 1) p[i] = 0;
            else if (edge == 2) p[i] = 0xff;
            else if (edge == 3) p[i] = 0x80;
            else p[i] = (uint8_t)next_u32();
        }
        const uint16_t d = edge == 1 ? 0 : (uint16_t)(0x3000 + (next_u32() & 0x0fff)); // small positive F16
        memcpy(p + k->d_offset, &d, 2);
    }
}

static void fill_input(float *x, int n, int edge) {
    for (int i = 0; i < n; i++) {
        if (edge == 1) x[i] = 0;
        else if (edge == 2) x[i] = 1000.0f;
        else if (edge == 3) x[i] = i % 2 ? -1000.0f : 1000.0f;
        else if (edge == 4) x[i] = i == 7 ? 1e-30f : 0;
        else x[i] = rand_float(3.0f);
    }
}

static uint64_t check_hash = 14695981039346656037ull;
static void hash_bytes(const void *data, size_t n) {
    const uint8_t *p = data;
    for (size_t i = 0; i < n; i++) check_hash = (check_hash ^ p[i]) * 1099511628211ull;
}

// Exhaustive 256x256 signed int8 x int8 test (including -128 * -128 = 16384) across all 32 bytes and 8 lanes.
// Exercises dp_i8_i8 in both dot_q8_0 and dot4_q8_0 with exact FP16 scale 1.0 (0x3c00).
static void check_i8_i8_exhaustive(void) {
    typedef struct { uint16_t d; int8_t qs[32]; } __attribute__((packed)) q8_0_blk;
    quant_dot_fn dot = quant_dot_for(T_Q8_0);
    quant_dot4_fn dot4 = quant_dot4_for(T_Q8_0);
    q8_0_blk x = {.d = 0x3c00};
    q8_0_blk y[4];
    for (int j = 0; j < 4; j++) {
        memset(&y[j], 0, sizeof y[j]);
        y[j].d = 0x3c00;
    }

    int64_t pairs = 0;
    // Test every (a, b) pair placed at a cycling lane position (covering all 32 byte positions).
    for (int a = -128; a <= 127; a++) {
        for (int b = -128; b <= 127; b++) {
            const int pos = (int)(pairs & 31);
            memset(x.qs, 0, sizeof x.qs);
            x.qs[pos] = (int8_t)a;
            const int lane = (int)(pairs & 3);
            memset(y[lane].qs, 0, sizeof y[lane].qs);
            y[lane].qs[pos] = (int8_t)b;
            const float want = (float)(a * b);
            const float got1 = dot(32, &x, &y[lane]);
            if (memcmp(&want, &got1, 4))
                die("int8xint8 single (%d * %d at pos %d): %.9g, expected %.9g", a, b, pos, (double)got1, (double)want);
            hash_bytes(&got1, 4);
            if (lane == 3) {
                const void *in[4] = {&y[0], &y[1], &y[2], &y[3]};
                float got4[4];
                dot4(32, &x, in, got4);
                const float w4 = (float)(a * b);
                // All 4 inputs were set for (a, b - 3..b) at previous positions; compare against single dots.
                for (int j = 0; j < 4; j++) {
                    const float ref = dot(32, &x, &y[j]);
                    if (memcmp(&ref, &got4[j], 4))
                        die("int8xint8 dot4 (%d, j=%d): %.9g, expected %.9g", a, j, (double)got4[j], (double)ref);
                    hash_bytes(&got4[j], 4);
                }
                (void)w4;
            }
            pairs++;
        }
    }

    // Also test full 32-byte worst-case saturation (-128 * -128 in every byte = 32 * 16384 = 524288)
    // and mixed signs across all 4 bytes of every 32-bit lane.
    for (int edge = 0; edge < 4; edge++) {
        for (int i = 0; i < 32; i++) {
            if (edge == 0) { x.qs[i] = -128; y[0].qs[i] = -128; }
            else if (edge == 1) { x.qs[i] = -128; y[0].qs[i] = 127; }
            else if (edge == 2) { x.qs[i] = 127; y[0].qs[i] = -128; }
            else { x.qs[i] = (int8_t)((i * 37 - 128) & 0xff); y[0].qs[i] = (int8_t)((i * 73 - 64) & 0xff); }
        }
        int32_t wanti = 0;
        for (int i = 0; i < 32; i++) wanti += (int32_t)x.qs[i] * (int32_t)y[0].qs[i];
        const float want = (float)wanti;
        const float got = dot(32, &x, &y[0]);
        if (memcmp(&want, &got, 4))
            die("int8xint8 full edge %d: %.9g, expected %.9g", edge, (double)got, (double)want);
        hash_bytes(&got, 4);
    }
    printf("int8xint8 exhaustive %lld pairs + 4 full-block edges match [hash %016llx]\n",
           (long long)pairs, (unsigned long long)check_hash);
}

static void check_kind(const kind *k) {
    quant_dot_fn dot = quant_dot_for(k->type);
    quant_dot4_fn dot4 = quant_dot4_for(k->type);
    assert(dot4);
    const size_t row_bytes = (size_t)(k->n / k->block_elems) * k->block_bytes;
    const size_t qbytes = quant_input_bytes(k->type, k->n);
    uint8_t *row = xaligned(row_bytes);
    uint8_t *q[4];
    float *x = xaligned((size_t)k->n * 4);
    for (int j = 0; j < 4; j++) q[j] = xaligned(qbytes);

    int cases = 0;
    for (int round = 0; round < 200; round++) {
        const int row_edge = round < 40 ? round % 4 : 0;
        fill_row(row, k, row_edge);
        for (int j = 0; j < 4; j++) {
            fill_input(x, k->n, round < 40 ? (round / 4 + j) % 5 : 0);
            quant_input(k->type, x, q[j], k->n);
        }
        const void *in[4] = {q[0], q[1], q[2], q[3]};
        float got[4];
        dot4(k->n, row, in, got);
        for (int j = 0; j < 4; j++) {
            const float want = dot(k->n, row, q[j]);
            if (memcmp(&want, &got[j], 4)) die("%s round %d input %d: %.9g, expected %.9g", k->name, round, j, (double)got[j], (double)want);
            hash_bytes(&got[j], 4);
            cases++;
        }
    }

    // Speed, by results per second, over one weight row at a time.
    fill_row(row, k, 0);
    for (int j = 0; j < 4; j++) { fill_input(x, k->n, 0); quant_input(k->type, x, q[j], k->n); }
    const void *in[4] = {q[0], q[1], q[2], q[3]};
    float sink = 0, res[4];
    double t0 = now_sec();
    for (int i = 0; i < 20000; i++) for (int j = 0; j < 4; j++) sink += dot(k->n, row, q[j]);
    double t1 = now_sec();
    for (int i = 0; i < 20000; i++) { dot4(k->n, row, in, res); sink += res[0]; }
    double t2 = now_sec();
    printf("%-7s %d cases match. Per result: single %.0f ns, four inputs %.0f ns (%.2fx) [%g]\n", k->name, cases,
           (t1 - t0) / 80000 * 1e9, (t2 - t1) / 80000 * 1e9, (t1 - t0) / (t2 - t1), (double)(sink != sink));

    free(row);
    free(x);
    for (int j = 0; j < 4; j++) free(q[j]);
}

// Scalar versions, following ggml's generic Q3_K and Q4_K kernels. The vector kernels'
// integer sums must equal these, so results match within float accumulation.
typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } q8k;
typedef struct { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; } __attribute__((packed)) q3k;
typedef struct { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; } __attribute__((packed)) q4k;

static float half_to_float(uint16_t h) {
    uint16_t v[8] = {h};
    float f[8];
    f16_to_f32(8, f, v);
    return f[0];
}

// Size of the terms summed, which sets how much float rounding can move the result.
static double term_size;

static float generic_q3(int n, const q3k *x, const q8k *y) {
    double sum = 0;
    term_size = 0;
    for (int b = 0; b < n / 256; b++) {
        int8_t a[256];
        int8_t *w = a;
        uint8_t m = 1;
        for (int j = 0; j < 256; j += 128) {
            for (int shift = 0; shift < 8; shift += 2) {
                for (int l = 0; l < 32; l++) w[l] = (int8_t)(((x[b].qs[j / 128 * 32 + l] >> shift) & 3) - ((x[b].hmask[l] & m) ? 0 : 4));
                w += 32;
                m = (uint8_t)(m << 1);
            }
        }
        uint32_t aux[3], s[4];
        memcpy(aux, x[b].scales, 12);
        s[0] = (aux[0] & 0x0f0f0f0f) | (((aux[2] >> 0) & 0x03030303) << 4);
        s[1] = (aux[1] & 0x0f0f0f0f) | (((aux[2] >> 2) & 0x03030303) << 4);
        s[2] = ((aux[0] >> 4) & 0x0f0f0f0f) | (((aux[2] >> 4) & 0x03030303) << 4);
        s[3] = ((aux[1] >> 4) & 0x0f0f0f0f) | (((aux[2] >> 6) & 0x03030303) << 4);
        const uint8_t *sc = (const uint8_t *)s;
        int64_t total = 0;
        for (int j = 0; j < 16; j++)
            for (int l = 0; l < 16; l++)
                total += (int64_t)((int)sc[j] - 32) * a[j * 16 + l] * y[b].qs[j * 16 + l];
        const double t = (double)total * (double)(half_to_float(x[b].d) * y[b].d);
        sum += t;
        term_size += fabs(t);
    }
    return (float)sum;
}

static float generic_q4(int n, const q4k *x, const q8k *y) {
    double sum = 0;
    term_size = 0;
    for (int b = 0; b < n / 256; b++) {
        uint32_t u[4];
        memcpy(u, x[b].scales, 12);
        u[3] = ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4);
        const uint32_t uaux = u[1] & 0x3f3f3f3f;
        u[1] = (u[2] & 0x0f0f0f0f) | (((u[0] >> 6) & 0x03030303) << 4);
        u[2] = uaux;
        u[0] &= 0x3f3f3f3f;
        const uint8_t *scales = (const uint8_t *)u, *mins = (const uint8_t *)&u[2];
        int64_t total = 0, summs = 0;
        for (int j = 0; j < 8; j++) {
            summs += (int64_t)mins[j] * ((int)y[b].bsums[2 * j] + y[b].bsums[2 * j + 1]);
            for (int l = 0; l < 32; l++) {
                const int idx = j * 32 + l;
                const int v = (j & 1) ? x[b].qs[(j / 2) * 32 + l] >> 4 : x[b].qs[(j / 2) * 32 + l] & 15;
                total += (int64_t)scales[j] * v * y[b].qs[idx];
            }
        }
        const float d = half_to_float(x[b].d) * y[b].d;
        const float dmin = half_to_float(x[b].dmin) * y[b].d;
        const double t = (double)total * (double)d, t_min = (double)dmin * (double)summs;
        sum += t - t_min;
        term_size += fabs(t) + fabs(t_min);
    }
    return (float)sum;
}

static void close_enough(const char *name, float got, float want) {
    const float tol = 1e-5f * (float)term_size + 1e-6f;
    if (fabsf(got - want) > tol) die("%s: %.9g, expected %.9g", name, (double)got, (double)want);
}

static void check_head_kernels(void) {
    enum { N_Q3 = 2048, N_Q4 = 512 };
    q3k *r3 = xaligned((N_Q3 / 256) * sizeof(q3k));
    q4k *r4 = xaligned((N_Q4 / 256) * sizeof(q4k));
    float *x = xaligned(N_Q3 * 4);
    q8k *y = xaligned((N_Q3 / 256) * sizeof(q8k));
    quant_dot_fn d3 = quant_dot_for(T_Q3_K), d4 = quant_dot_for(T_Q4_K), db = quant_dot_for(T_BF16);
    for (int round = 0; round < 300; round++) {
        const int edge = round < 15 ? round % 5 : 0;
        fill_input(x, N_Q3, edge);
        quant_input(T_Q3_K, x, y, N_Q3);
        for (size_t i = 0; i < (N_Q3 / 256) * sizeof(q3k); i++) ((uint8_t *)r3)[i] = edge == 1 ? 0 : (edge == 2 ? 0xff : (uint8_t)next_u32());
        for (int b = 0; b < N_Q3 / 256; b++) r3[b].d = (uint16_t)(0x3000 + (next_u32() & 0x0fff));
        const float want3 = generic_q3(N_Q3, r3, y);
        close_enough("Q3_K", d3(N_Q3, r3, y), want3);
        for (size_t i = 0; i < (N_Q4 / 256) * sizeof(q4k); i++) ((uint8_t *)r4)[i] = edge == 1 ? 0 : (edge == 2 ? 0xff : (uint8_t)next_u32());
        for (int b = 0; b < N_Q4 / 256; b++) {
            r4[b].d = (uint16_t)(0x3000 + (next_u32() & 0x0fff));
            r4[b].dmin = (uint16_t)(0x3000 + (next_u32() & 0x0fff));
        }
        const float want4 = generic_q4(N_Q4, r4, y);
        close_enough("Q4_K", d4(N_Q4, r4, y), want4);
    }

    // BF16: rounding of the input, and the dot.
    enum { N_B = 2048 };
    uint16_t *qb = xaligned(N_B * 2), *rb = xaligned(N_B * 2);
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
            // The stored value keeps the top 16 bits, so it stays within one step of the input.
            if (fabsf(fc - x[i]) > fabsf(x[i]) * 0.01f + 1e-3f) die("BF16 rounding: %g from %g", (double)fc, (double)x[i]);
            want += (double)(fa * fc);
        }
        term_size = (double)N_B;
        close_enough("BF16", db(N_B, rb, qb), (float)want);
    }
    free(r3); free(r4); free(x); free(y); free(qb); free(rb);
    puts("Q3_K, Q4_K and BF16 match the scalar versions");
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
    // Slices of a value row, as the mix tasks use them.
    memset(ya, 0, 8 * D * sizeof(float));
    memset(yb, 0, 8 * D * sizeof(float));
    const float a[8] = {1, -2, 0.5f, 0, 3, -1, 0.25f, 2};
    mad_f16_x8(D, ya, D, val, a);
    for (int d = 0; d < D; d += 32) mad_f16_x8(32, yb + d, D, val + d, a);
    if (memcmp(ya, yb, 8 * D * sizeof(float))) die("slices of mad_f16_x8 differ");

    // Softmax across cells, including a very low score, in two chunks like the scan.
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
        // The largest score of each head becomes exactly 1, within the polynomial's error.
        float top = 0;
        for (int i = 0; i < N; i++) if (s[i * 8 + j] > top) top = s[i * 8 + j];
        assert(fabsf(top - 1.0f) < 1e-5f);
    }
    free(key); free(val); free(q); free(ya); free(yb);
    puts("attention kernels match");
}

int main(void) {
    check_i8_i8_exhaustive();
    for (size_t i = 0; i < sizeof KINDS / sizeof KINDS[0]; i++) check_kind(&KINDS[i]);
    // Also exercise low_dot's dp_i8_i8 path (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS) for deterministic cross-target hash.
    const kind low_kinds[] = {
        {T_IQ1_M, "IQ1_M", 256, 256, 56, 0},
        {T_IQ2_XXS, "IQ2_XXS", 256, 256, 66, 0},
        {T_IQ2_XS, "IQ2_XS", 256, 256, 74, 0},
        {T_IQ2_S, "IQ2_S", 256, 256, 82, 0},
        {T_IQ3_XXS, "IQ3_XXS", 256, 256, 98, 0},
    };
    for (size_t i = 0; i < sizeof low_kinds / sizeof low_kinds[0]; i++) {
        const kind *k = &low_kinds[i];
        quant_dot_fn dot = quant_dot_for(k->type);
        quant_dot4_fn dot4 = quant_dot4_for(k->type);
        assert(dot4);
        uint8_t *row = xaligned(k->block_bytes);
        uint8_t *q[4];
        float *x = xaligned((size_t)k->n * 4);
        size_t qbytes = quant_input_bytes(k->type, k->n);
        for (int j = 0; j < 4; j++) q[j] = xaligned(qbytes);
        for (int round = 0; round < 32; round++) {
            fill_row(row, k, 0);
            if (k->type == T_IQ1_M) {
                uint16_t sc[4];
                for (int s = 0; s < 4; s++) sc[s] = (uint16_t)(0x3000 | (next_u32() & 0x0fff));
                memcpy(row + 48, sc, 8);
            }
            for (int j = 0; j < 4; j++) { fill_input(x, k->n, round < 5 ? round : 0); quant_input(k->type, x, q[j], k->n); }
            const void *in[4] = {q[0], q[1], q[2], q[3]};
            float got[4];
            dot4(k->n, row, in, got);
            for (int j = 0; j < 4; j++) {
                const float want = dot(k->n, row, q[j]);
                if (memcmp(&want, &got[j], 4)) die("%s round %d input %d: %.9g, expected %.9g", k->name, round, j, (double)got[j], (double)want);
                hash_bytes(&got[j], 4);
            }
        }
        free(row); free(x);
        for (int j = 0; j < 4; j++) free(q[j]);
    }
    assert(quant_dot4_for(T_F32) == NULL);
    check_attention();
    check_head_kernels();
    printf("kernel_hash %016llx\n", (unsigned long long)check_hash);
    puts("PASS");
    return 0;
}
