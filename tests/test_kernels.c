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
    for (size_t i = 0; i < sizeof KINDS / sizeof KINDS[0]; i++) check_kind(&KINDS[i]);
    assert(quant_dot4_for(T_F32) == NULL);
    check_attention();
    puts("PASS");
    return 0;
}
