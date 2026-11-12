// Y1: SYCL kernels against the CPU on real model weights, mirroring gpu_check_kernels (src/gpu.c) for n = 1:
// the same dense and routed-expert cases, the same CPU reference (src/quant.c), the same compare (max diff / max
// value <= 1e-5, quantized inputs exact). Also a float exactness self-test (device division and sqrt equal the
// CPU's bit for bit). SYCL_CHECK_TIME=1 times every kernel layout. Needs a Level Zero GPU and a model
// (skips with 77 without). Usage: test_sycl_kernels model.gguf
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <immintrin.h>
#include <vector>

extern "C" {
#include "expert_cache.h"
#include "gguf.h"
#include "model_impl.h"
#include "quant.h"
#include "util.h"
}
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"

struct check_diff { double max_abs, max_ref; };

// x holds up to CHECK_ROW floats, as in gpu.c.
#define CHECK_ROW 16384

static void fill_inputs(float *x, int n, int n_in, unsigned seed) {
    for (int i = 0; i < n * n_in; i++) x[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * (i % 97 == 0 ? 8.0f : 1.0f);
}

static int report(const char *what, int n, const check_diff &d, long bad_q) {
    const double rel = d.max_ref > 0 ? d.max_abs / d.max_ref : d.max_abs;
    const int ok = rel <= 1e-5 && bad_q == 0;
    fprintf(stderr, "%-44s n=%d  max diff / max value %.2e  quantized values differing %ld  %s\n", what, n, rel, bad_q, ok ? "ok" : "FAIL");
    return ok;
}

struct bufs { float *x, *y, *d; int8_t *q; };

// The CPU quantizes x into cq (qb bytes); returns how many of the device's values and scales (q, d) differ.
static long check_quant(uint32_t type, const float *x, int n_in, const int8_t *q, const float *d, uint8_t *cq) {
    quant_input(type, x, cq, n_in);
    if (type == T_F32) return 0;
    const int blk = type == T_Q8_0 ? 32 : 256;
    long bad = 0;
    for (int b = 0; b < n_in / blk; b++) {
        const uint8_t *cb = cq + (size_t)b * (type == T_Q8_0 ? 34 : 292);
        float cd;
        int8_t vals[256];
        if (type == T_Q8_0) {
            uint16_t h;
            memcpy(&h, cb, 2);
            cd = _cvtsh_ss(h);
            memcpy(vals, cb + 2, 32);
        } else {
            memcpy(&cd, cb, 4);
            memcpy(vals, cb + 4, 256);
        }
        if (memcmp(&cd, &d[b], 4)) {
            if (getenv("SYCL_CHECK_VERBOSE") && bad < 3) fprintf(stderr, "  block %d scale cpu %a device %a\n", b, (double)cd, (double)d[b]);
            bad++;
        }
        for (int i = 0; i < blk; i++) {
            if (vals[i] != q[b * blk + i] && getenv("SYCL_CHECK_VERBOSE") && bad < 3)
                fprintf(stderr, "  value %d cpu %d device %d x %.9g\n", b * blk + i, vals[i], q[b * blk + i], (double)x[b * blk + i]);
            bad += vals[i] != q[b * blk + i];
        }
    }
    return bad;
}

static void enqueue_quant(uint32_t type, const bufs &b, int n_in) {
    if (type == T_Q8_0) sk_quant_q8_0(b.x, b.q, b.d, n_in);
    else sk_quant_q8_k(b.x, b.q, b.d, n_in);
}

// Wall time of the last of several submissions of `reps` dispatches, per dispatch, after a warm-up.
template <class F> static double time_us(F enqueue, int reps) {
    for (int i = 0; i < reps; i++) enqueue();
    sk_wait();
    double last = 0;
    for (int k = 0; k < 6; k++) {
        const double t0 = now_sec();
        for (int i = 0; i < reps; i++) enqueue();
        sk_wait();
        last = now_sec() - t0;
    }
    return last / reps * 1e6;
}

static const char *type_name(uint32_t t) {
    switch (t) {
        case T_F32: return "f32";
        case T_Q8_0: return "q8_0";
        case T_IQ3_S: return "iq3_s";
        case T_IQ4_XS: return "iq4_xs";
        case T_Q6_K: return "q6_k";
    }
    return "?";
}

static int check_case(const bufs &b, const char *what, uint32_t type, const uint8_t *w_host, int n_in, int n_rows, int n) {
    if (n != 1 || n_in > CHECK_ROW || n_rows > CHECK_ROW) die("sycl check: %d rows of %d x %d", n, n_in, n_rows);
    const size_t row_bytes = gguf_row_bytes(type, n_in);
    if (sy_usable_bytes(w_host) < row_bytes * (size_t)n_rows) die("sycl check: weights of %s are not device memory (%zu usable bytes)", what, sy_usable_bytes(w_host));
    fill_inputs(b.x, n, n_in, (unsigned)(n_in * 31 + n_rows + n));
    const int timing = getenv("SYCL_CHECK_TIME") != nullptr;
    const size_t qb = quant_input_bytes(type, n_in);
    uint8_t *cq = (uint8_t *)aligned_alloc(64, (qb + 63) & ~(size_t)63);
    int ok = 1;

    // Input quantization: bytes and scales equal the CPU's.
    long bad_q = 0;
    if (type != T_F32) {
        for (int i = 0; i < n_in; i++) b.q[i] = 99;
        for (int i = 0; i < n_in / 32; i++) b.d[i] = NAN;
        enqueue_quant(type, b, n_in);
        sk_wait();
    }
    bad_q = check_quant(type, b.x, n_in, b.q, b.d, cq);
    {
        char nm[96];
        snprintf(nm, sizeof nm, "%s quantization (%s)", type_name(type), what);
        check_diff z = {0, 0};
        if (type != T_F32) ok &= report(nm, n, z, bad_q);
        else ok &= bad_q == 0;
    }

    // The matrix kernel in every layout, on the device's own quantized input.
    quant_dot_fn dot = quant_dot_for(type);
    std::vector<double> ref((size_t)n_rows);
    double max_ref = 0;
    for (int r = 0; r < n_rows; r++) {
        ref[(size_t)r] = dot(n_in, w_host + (size_t)r * row_bytes, cq);
        if (fabs(ref[(size_t)r]) > max_ref) max_ref = fabs(ref[(size_t)r]);
    }
    const int nv = sk_mv_variants(type);
    for (int v = 0; v < nv; v++) {
        for (int r = 0; r < n_rows; r++) b.y[r] = NAN;
        sk_mv_variant(type, v, w_host, row_bytes, b.x, b.q, b.d, b.y, n_in, n_rows);
        sk_wait();
        check_diff d = {0, max_ref};
        for (int r = 0; r < n_rows; r++) {
            const double got = b.y[r];
            if (fabs(got - ref[(size_t)r]) > d.max_abs || !std::isfinite(got)) d.max_abs = std::isfinite(got) ? fabs(got - ref[(size_t)r]) : INFINITY;
        }
        char nm[128];
        snprintf(nm, sizeof nm, "%s [%s]%s", what, sk_mv_variant_name(type, v), v == sk_mv_default(type) ? "*" : "");
        ok &= report(nm, n, d, 0);
        if (timing) {
            const double us = time_us([&] { sk_mv_variant(type, v, w_host, row_bytes, b.x, b.q, b.d, b.y, n_in, n_rows); }, 100);
            fprintf(stderr, "  TIME mv %s %s [%s]: %.1f us, %.1f GB/s of weights\n", type_name(type), what, sk_mv_variant_name(type, v), us,
                    (double)row_bytes * n_rows / us * 1e-3);
        }
    }
    if (timing && type != T_F32) {
        const double us = time_us([&] { enqueue_quant(type, b, n_in); }, 100);
        fprintf(stderr, "  TIME quant %s n_in=%d: %.1f us\n", type_name(type), n_in, us);
    }
    free(cq);
    return ok;
}

// Quantization of crafted blocks: values on exact halves (round-half-even against round-half-away), the largest
// magnitude tied between a negative and a positive value (the lowest index decides the scale's sign), and the
// largest value alone at 127 so the scale is exactly 1.
static int quant_ties(const bufs &b) {
    int ok = 1;
    for (int kind = 0; kind < 2; kind++) {
        const uint32_t type = kind ? T_Q8_0 : T_IQ4_XS; // IQ4_XS stands for Q8_K input
        const int blk = kind ? 32 : 256, n = 2 * blk;
        for (int i = 0; i < n; i++) b.x[i] = (float)((i * 37) % 251 - 125) * 0.5f;
        b.x[0] = kind ? 127.0f : -127.0f; // block 0: the largest value first, the opposite sign tied at index 1
        b.x[1] = kind ? -127.0f : 127.0f;
        b.x[blk + 3] = kind ? -127.0f : 127.0f; // block 1: a single largest value
        for (int i = 0; i < n; i++) b.q[i] = 99;
        for (int i = 0; i < 2; i++) b.d[i] = NAN;
        enqueue_quant(type, b, n);
        sk_wait();
        uint8_t *cq = (uint8_t *)aligned_alloc(64, ((quant_input_bytes(type, n)) + 63) & ~(size_t)63);
        const long bad = check_quant(type, b.x, n, b.q, b.d, cq);
        free(cq);
        check_diff z = {0, 0};
        ok &= report(kind ? "q8_0 quantization, ties and halves" : "q8_k quantization, ties and halves", 1, z, bad);
    }
    return ok;
}

// Device division and sqrt equal the CPU's bit for bit on 2^20 random normal floats plus the forms the quantizers
// use (a / 127, 127 / b, 1 / b). Fails when -foffload-fp32-prec-div / -foffload-fp32-prec-sqrt are missing.
static int fp_selftest() {
    const int n = 1 << 20;
    float *a = (float *)sy_alloc_shared((size_t)n * 4), *bb = (float *)sy_alloc_shared((size_t)n * 4);
    float *dv = (float *)sy_alloc_shared((size_t)n * 4), *sq = (float *)sy_alloc_shared((size_t)n * 4);
    float *r127 = (float *)sy_alloc_shared((size_t)n * 4), *d127 = (float *)sy_alloc_shared((size_t)n * 4);
    unsigned seed = 4242;
    for (int i = 0; i < n; i++) {
        const float ma = 1.0f + (float)rand_r(&seed) / (float)RAND_MAX, mb = 1.0f + (float)rand_r(&seed) / (float)RAND_MAX;
        a[i] = ldexpf(ma, (int)(rand_r(&seed) % 40) - 20);
        bb[i] = ldexpf(mb, (int)(rand_r(&seed) % 40) - 20);
        if (rand_r(&seed) & 1) bb[i] = -bb[i];
    }
    sk_fp_selftest(a, bb, dv, sq, r127, d127, n);
    sk_wait();
    long bad_div = 0, bad_sqrt = 0, bad_rcp = 0, bad_d127 = 0;
    for (int i = 0; i < n; i++) {
        volatile float va = a[i], vb = bb[i], c127 = 127.0f;
        const float cdiv = va / vb, csq = sqrtf(va), crcp = c127 / vb, cd127 = va / c127;
        bad_div += memcmp(&cdiv, &dv[i], 4) != 0;
        bad_sqrt += memcmp(&csq, &sq[i], 4) != 0;
        bad_rcp += memcmp(&crcp, &r127[i], 4) != 0;
        bad_d127 += memcmp(&cd127, &d127[i], 4) != 0;
    }
    const int ok = !(bad_div | bad_sqrt | bad_rcp | bad_d127);
    fprintf(stderr, "fp self-test (2^20 floats): a/b differing %ld, sqrt %ld, 127/b %ld, a/127 %ld  %s\n", bad_div, bad_sqrt, bad_rcp, bad_d127, ok ? "ok" : "FAIL");
    sy_free(a); sy_free(bb); sy_free(dv); sy_free(sq); sy_free(r127); sy_free(d127);
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: test_sycl_kernels model.gguf\n");
        return 2;
    }
    if (!sy_available()) {
        printf("no Level Zero GPU (%s): skipped\n", sy_error());
        return 77;
    }
    printf("device %s\n", sy_device_name());
    int ok = fp_selftest();

    gguf *g = gguf_open(argv[1]);
    model_params mp = {.n_ctx = 64, .n_ubatch = 16, .expert_cache_bytes = (size_t)2048 << 20, .n_threads = 4, .mtp = 0, .gpu = 0};
    model *m = model_load(argv[1], g, &mp);

    bufs b;
    b.x = (float *)sy_alloc_shared((size_t)CHECK_ROW * 4);
    b.y = (float *)sy_alloc_shared((size_t)CHECK_ROW * 4);
    b.d = (float *)sy_alloc_shared((size_t)CHECK_ROW / 32 * 4);
    b.q = (int8_t *)sy_alloc_shared((size_t)CHECK_ROW);
    if (!b.x || !b.y || !b.d || !b.q) die("sycl check: buffers: %s", sy_error());

    const int n = 1; // single tokens: the mv kernels
    const layer *l0 = &m->layers[0], *l3 = &m->layers[3];
#define DENSE(what, mat, rows) ok &= check_case(b, what, (mat).t->type, (mat).data, (mat).n_in, rows, n)
    DENSE("q8_0 attn_qkv, layer 0", l0->wqkv, l0->wqkv.n_out);
    DENSE("q8_0 ssm_out, layer 0", l0->ssm_out, l0->ssm_out.n_out);
    DENSE("q8_0 ffn_down_shexp, layer 0", l0->down_shexp, l0->down_shexp.n_out);
    DENSE("q8_0 attn_k, layer 3", l3->wk, l3->wk.n_out);
    DENSE("f32 router, layer 0", l0->gate_inp, l0->gate_inp.n_out);
    DENSE("f32 ssm_alpha, layer 0", l0->ssm_alpha, l0->ssm_alpha.n_out);
    DENSE("f32 shared expert gate, layer 0", l0->gate_inp_shexp, l0->gate_inp_shexp.n_out);
    DENSE("q6_k output, first 4099 rows", m->output, 4099);
#undef DENSE
    // Routed experts, read into the cache as decoding reads them.
    const int layers[3] = {0, 34, 39};
    for (int i = 0; i < 3; i++) {
        const int il = layers[i], e = 5 + i;
        const layer *l = &m->layers[il];
        expert_cache *cache = m->caches[m->layer_cache[il]];
        expert_ptrs ptr;
        ec_acquire(cache, m->layer_local[il], &e, 1, 0, &ptr);
        char what[64];
        snprintf(what, sizeof what, "expert gate type %u, layer %d", l->type_gate, il);
        ok &= check_case(b, what, l->type_gate, ptr.gate, m->n_embd, m->n_ff, n);
        snprintf(what, sizeof what, "expert down type %u, layer %d", l->type_down, il);
        ok &= check_case(b, what, l->type_down, ptr.down, m->n_ff, m->n_embd, n);
        ec_release(cache);
    }

    ok &= quant_ties(b);

    sy_free(b.x); sy_free(b.y); sy_free(b.d); sy_free(b.q);
    model_free(m);
    gguf_close(g);
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
