// Q4.4: unit tests of the qwen4exp operators of src/model_qwen4.c on random data against the formulas of the reference graph (llama.cpp
// src/models/qwen4exp.cpp: build_hc_mix, build_hc_combine, the head mixer) written out in double precision, and of the split of the merged projections. No model.
// Tolerance: the operators run in float with the matrix product in the quantized-input dot (F32 weights here: the input is rounded as the router's is), so the result
// differs from the double-precision formula by float noise: a relative 1e-5 of the largest value of the tensor for the mixers (their matrix products sum 384 to
// 8192 terms in float), 1e-6 for the combine (no matrix product). A wrong stream index, a wrong sigmoid or a wrong split is a deviation of order 1.
#define _GNU_SOURCE
#include "../src/model_impl.h"
#include "../src/util.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static int checks, failures;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); failures++; } } while (0)

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static float rnd(void) { // [-1, 1)
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (float)((double)(rng >> 11) / 9007199254740992.0 * 2.0 - 1.0);
}
static void fill(float *p, size_t n, float scale) { for (size_t i = 0; i < n; i++) p[i] = rnd() * scale; }

static const gguf_tensor f32_tensor = {.type = T_F32};
static matrix f32_matrix(int n_in, int n_out, float scale) {
    matrix w = {.t = &f32_tensor, .n_in = n_in, .n_out = n_out, .row_bytes = (size_t)n_in * 4, .dot = quant_dot_for(T_F32), .dot4 = quant_dot4_for(T_F32)};
    float *d = xmalloc((size_t)n_in * (size_t)n_out * 4);
    fill(d, (size_t)n_in * (size_t)n_out, scale);
    w.data = (uint8_t *)d;
    return w;
}

static double sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }
static double silu(double x) { return x * sigmoid(x); }

static double max_abs_diff(const float *a, const double *ref, size_t n, double *ref_max) {
    double d = 0, mx = 0;
    for (size_t i = 0; i < n; i++) { d = fmax(d, fabs((double)a[i] - ref[i])); mx = fmax(mx, fabs(ref[i])); }
    *ref_max = mx;
    return d;
}

// build_hc_mix of the reference, in double: grouped rms norm (reduce over one stream, scale with the [hc][D] weight), one product with the down (+ inject) rows, the
// scale by 1/hc, silu on the bottleneck rows, the up product, mean over the streams of xn * sigmoid(gate).
static void ref_mix(const float *x, int n, int hc, int D, int R, int n_inject, const float *wn, const float *down, const float *up, double eps, double *mixed, double *inject) {
    for (int t = 0; t < n; t++) {
        double *xn = malloc(sizeof(double) * (size_t)hc * (size_t)D);
        for (int s = 0; s < hc; s++) {
            const float *v = x + ((size_t)t * (size_t)hc + (size_t)s) * (size_t)D;
            double ss = 0;
            for (int i = 0; i < D; i++) ss += (double)v[i] * v[i];
            const double scale = 1.0 / sqrt(ss / D + eps);
            for (int i = 0; i < D; i++) xn[(size_t)s * (size_t)D + (size_t)i] = v[i] * scale * wn[(size_t)s * (size_t)D + (size_t)i];
        }
        double lo[1024];
        for (int k = 0; k < R + n_inject; k++) {
            double a = 0;
            for (int j = 0; j < hc * D; j++) a += down[(size_t)k * (size_t)hc * (size_t)D + (size_t)j] * xn[j];
            a /= hc;
            if (k < R) lo[k] = silu(a);
            else inject[(size_t)t * (size_t)n_inject + (size_t)(k - R)] = a;
        }
        double *gate = malloc(sizeof(double) * (size_t)hc * (size_t)D);
        for (int r = 0; r < hc * D; r++) {
            double a = 0;
            for (int k = 0; k < R; k++) a += up[(size_t)r * (size_t)R + (size_t)k] * lo[k];
            gate[r] = a;
        }
        for (int i = 0; i < D; i++) {
            double acc = 0;
            for (int s = 0; s < hc; s++) acc += xn[(size_t)s * (size_t)D + (size_t)i] * sigmoid(gate[(size_t)s * (size_t)D + (size_t)i]);
            mixed[(size_t)t * (size_t)D + (size_t)i] = acc / hc;
        }
        free(xn);
        free(gate);
    }
}

static model *fake_model(int hc, int D, int R) {
    model *m = calloc(1, sizeof *m);
    m->n_threads = 3;
    m->pool = pool_create(3);
    m->n_embd = D;
    m->hc = hc;
    m->hc_rank = R;
    m->rms_eps = 1e-6f;
    m->arena_cap = (size_t)1 << 28;
    m->arena = mmap(NULL, m->arena_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m->arena == MAP_FAILED) die("mmap");
    return m;
}

static void free_fake_model(model *m) {
    if (m->pool) pool_destroy(m->pool);
    if (m->arena) munmap(m->arena, m->arena_cap);
    free(m);
}

static void test_mix(int n_inject, int hc, int D, int R, int n) {
    model *m = fake_model(hc, D, R);
    float *x = xmalloc(sizeof(float) * (size_t)n * (size_t)hc * (size_t)D);
    fill(x, (size_t)n * (size_t)hc * (size_t)D, 2.0f);
    float *wn = xmalloc(sizeof(float) * (size_t)hc * (size_t)D);
    for (int i = 0; i < hc * D; i++) wn[i] = 1.0f + 0.3f * rnd(); // the converter stores 1 + w
    matrix down = f32_matrix(hc * D, R + n_inject, 0.08f), up = f32_matrix(R, hc * D, 0.5f);
    float *mixed = xmalloc(sizeof(float) * (size_t)n * (size_t)D), *inject = xmalloc(sizeof(float) * (size_t)n * (size_t)hc);
    model_q4_hc_mix(m, 3, x, n, wn, &down, &up, n_inject, mixed, inject, NULL, NULL);
    double *rm = malloc(sizeof(double) * (size_t)n * (size_t)D), *ri = malloc(sizeof(double) * (size_t)n * (size_t)hc);
    ref_mix(x, n, hc, D, R, n_inject, wn, (const float *)down.data, (const float *)up.data, m->rms_eps, rm, ri);
    double mx, d = max_abs_diff(mixed, rm, (size_t)n * (size_t)D, &mx);
    CHECK(d <= 1e-5 * mx, "mixed (n_inject %d): max difference %.3e, largest value %.3e", n_inject, d, mx);
    if (n_inject) {
        d = max_abs_diff(inject, ri, (size_t)n * (size_t)hc, &mx);
        CHECK(d <= 1e-5 * mx, "inject: max difference %.3e, largest value %.3e", d, mx);
    }
    printf("hc_mix n_inject %d: mixed within %.2e of %.2e\n", n_inject, d, mx);
    free(x); free(wn); free((void *)down.data); free((void *)up.data); free(mixed); free(inject); free(rm); free(ri);
    free_fake_model(m);
}

static void test_combine(int hc, int D, int n) {
    model *m = fake_model(hc, D, 8);
    float *res = xmalloc(sizeof(float) * (size_t)n * (size_t)hc * (size_t)D), *res0 = xmalloc(sizeof(float) * (size_t)n * (size_t)hc * (size_t)D);
    float *block = xmalloc(sizeof(float) * (size_t)n * (size_t)D), *inject = xmalloc(sizeof(float) * (size_t)n * (size_t)hc);
    fill(res, (size_t)n * (size_t)hc * (size_t)D, 3.0f);
    memcpy(res0, res, sizeof(float) * (size_t)n * (size_t)hc * (size_t)D);
    fill(block, (size_t)n * (size_t)D, 2.0f);
    fill(inject, (size_t)n * (size_t)hc, 3.0f);
    model_q4_hc_combine(m, res, block, inject, n);
    double *ref = malloc(sizeof(double) * (size_t)n * (size_t)hc * (size_t)D);
    for (int t = 0; t < n; t++)
        for (int s = 0; s < hc; s++) {
            const double w = 2.0 * sigmoid(inject[(size_t)t * (size_t)hc + (size_t)s]);
            for (int i = 0; i < D; i++) {
                const size_t k = ((size_t)t * (size_t)hc + (size_t)s) * (size_t)D + (size_t)i;
                ref[k] = res0[k] + (double)block[(size_t)t * (size_t)D + (size_t)i] * w;
            }
        }
    double mx, d = max_abs_diff(res, ref, (size_t)n * (size_t)hc * (size_t)D, &mx);
    CHECK(d <= 1e-6 * mx, "combine: max difference %.3e, largest value %.3e", d, mx);
    // The streams differ: the weight is the stream's own (a zero inject gives 2 * 0.5 = a plain residual add).
    float zero[4] = {0, 0, 0, 0};
    memcpy(res, res0, sizeof(float) * (size_t)hc * (size_t)D);
    model_q4_hc_combine(m, res, block, zero, 1);
    for (int s = 0; s < hc; s++)
        for (int i = 0; i < D; i++) CHECK(fabs(res[(size_t)s * (size_t)D + (size_t)i] - (res0[(size_t)s * (size_t)D + (size_t)i] + block[i])) <= 1e-6 * (1 + fabs(res0[(size_t)s * (size_t)D + (size_t)i])), "zero inject is a plain residual add (stream %d, i %d)", s, i);
    printf("hc_combine: within %.2e of %.2e\n", d, mx);
    free(res); free(res0); free(block); free(inject); free(ref);
    free_fake_model(m);
}

static void test_split(void) {
    model *m = fake_model(4, 64, 8);
    matrix both = f32_matrix(64, 24, 1.0f), a, b;
    model_q4_split_rows(&both, 16, &a, &b);
    CHECK(a.n_out == 16 && b.n_out == 8 && a.n_in == 64 && b.n_in == 64, "the split has %d + %d rows", a.n_out, b.n_out);
    float *x = xmalloc(sizeof(float) * 3 * 64), *full = xmalloc(sizeof(float) * 3 * 24), *oa = xmalloc(sizeof(float) * 3 * 16), *ob = xmalloc(sizeof(float) * 3 * 8);
    fill(x, 3 * 64, 1.0f);
    model_mat_mul(m, &both, x, 3, full);
    model_mat_mul(m, &a, x, 3, oa);
    model_mat_mul(m, &b, x, 3, ob);
    for (int t = 0; t < 3; t++) {
        CHECK(!memcmp(oa + t * 16, full + t * 24, 16 * 4), "the first part of the split is the first rows (token %d)", t);
        CHECK(!memcmp(ob + t * 8, full + t * 24 + 16, 8 * 4), "the second part of the split is the last rows (token %d)", t);
    }
    printf("split: ok\n");
    free(x); free(full); free(oa); free(ob); free((void *)both.data);
    free_fake_model(m);
}

// The Gated DeltaNet output norm against its formula in double precision, for both gates (qwen4exp: sigmoid(z), default: silu(z)): o = rms_norm(o) * w * gate(z) per head.
static void test_gated_norm(int sigmoid_gate) {
    const int S = 32, V = 3, n = 4;
    model *m = fake_model(4, 64, 8);
    m->ssm_state = S; m->ssm_vheads = V; m->ssm_inner = S * V;
    m->gdn_gate_sigmoid = sigmoid_gate;
    float *o = xmalloc(sizeof(float) * (size_t)n * (size_t)V * (size_t)S), *z = xmalloc(sizeof(float) * (size_t)n * (size_t)V * (size_t)S), *w = xmalloc(sizeof(float) * S);
    fill(o, (size_t)n * V * S, 3.0f);
    fill(z, (size_t)n * V * S, 4.0f);
    for (int i = 0; i < S; i++) w[i] = 1.0f + 0.3f * rnd();
    double *ref = malloc(sizeof(double) * (size_t)n * V * S);
    for (int r = 0; r < n * V; r++) {
        double ss = 0;
        for (int j = 0; j < S; j++) ss += (double)o[r * S + j] * o[r * S + j];
        const double scale = 1.0 / sqrt(ss / S + m->rms_eps);
        for (int j = 0; j < S; j++) ref[r * S + j] = o[r * S + j] * scale * w[j] * (sigmoid_gate ? sigmoid(z[r * S + j]) : silu(z[r * S + j]));
    }
    model_gdn_gated_norm(m, w, o, z, n);
    double mx, d = max_abs_diff(o, ref, (size_t)n * V * S, &mx);
    CHECK(d <= 1e-5 * mx, "gated norm (%s gate): max difference %.3e, largest value %.3e", sigmoid_gate ? "sigmoid" : "silu", d, mx);
    printf("gated norm (%s gate): within %.2e of %.2e\n", sigmoid_gate ? "sigmoid" : "silu", d, mx);
    free(o); free(z); free(w); free(ref);
    free_fake_model(m);
}

int main(void) {
    test_mix(4, 4, 96, 16, 5);  // a block mixer: bottleneck rows then one inject row per stream
    test_mix(4, 4, 160, 24, 3);
    test_mix(0, 4, 96, 16, 4);  // the head mixer: no inject rows
    test_combine(4, 96, 6);
    test_split();
    test_gated_norm(1);
    test_gated_norm(0);
    printf(failures ? "q4_ops: %d of %d checks FAILED\n" : "q4_ops: %d checks, PASS\n", failures ? failures : checks, checks);
    return failures ? 1 : 0;
}
