// Y1/Y2: SYCL kernels against the CPU on real model weights, mirroring the removed Vulkan backend's self-check: the same dense
// and routed-expert cases, the same CPU reference (src/quant.c), the same compare (max diff / max value <= 1e-5,
// quantized inputs exact). n = 1 runs the single-token kernels (Y1); n = 1, 13, 64, 97, 512 and 2048 run the batch
// kernels (Y2, every configuration), dense and as routed-expert tiles (experts {5, 17, 60, 101}, members {1, 40, 7, 70}
// of 97 inputs, scattered in_idx and out_idx, NaN-filled output). Also a float exactness self-test (device division
// and sqrt equal the CPU's bit for bit). SYCL_CHECK_TIME=1 times every kernel layout (n = 512 and 2048 and the expert
// tiles for the batch kernels); SYCL_CHECK_NMAX=n skips sizes above n. Y3a (rmsnorm, ew, conv, gdn, rope, route, combine): SYCL_CHECK_CASE=text
// runs only kernels whose name contains it, SYCL_CHECK_Y3A_ONLY=1 skips the Y1/Y2 cases. Needs a Level Zero GPU and a model
// (skips with 77 without). The BF16 path cases of sk_mm (check_bf16_path: T1 path and accuracy on the own path, the default, and on the in-house path, SLUICE_BF16_OWN=0; T2 bit for bit against
// sk_mm_variant with the batch default, on both paths; T3 own the own path's rounding; T4 determinism on the default path); SYCL_CHECK_BF16_PATH_ONLY=1 runs them alone. Usage: test_sycl_kernels model.gguf
#include <algorithm>
#include <functional>
#include <immintrin.h>
#include <cmath>
#include <cstdio>
#include <string>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <immintrin.h>
#include <thread>
#include <vector>

extern "C" {
#include "expert_cache.h"
#include "gguf.h"
#include "model_impl.h"
#include "quant.h"
#include "quant_xe2.h"
#include "util.h"
}
#include "sycl/sycl_kernels.h"
#include "sycl/kernels_xe2.h"
#include "sycl/sycl_mem.h"
#include "sycl/sycl_pack.h"
#include "lowiq_shapes.h" // Q4.12k-b1 round 3: the check_lowiq shapes and their rule

struct check_diff { double max_abs, max_ref; };

// x holds up to CHECK_ROW floats, as in the removed Vulkan backend's gpu.c.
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
#define MAX_N 2048
#define MAX_ROWS 8192

static inline bool in_q80(uint32_t t) { return t == T_Q8_0 || t == T_MXFP4; }

// The CPU quantizes x into cq (qb bytes); returns how many of the device's values and scales (q, d) differ.
static long check_quant(uint32_t type, const float *x, int n_in, const int8_t *q, const float *d, uint8_t *cq) {
    quant_input(type, x, cq, n_in);
    if (type == T_F32) return 0;
    const int blk = in_q80(type) ? 32 : 256;
    long bad = 0;
    for (int b = 0; b < n_in / blk; b++) {
        const uint8_t *cb = cq + (size_t)b * (in_q80(type) ? 34 : 292);
        float cd;
        int8_t vals[256];
        if (in_q80(type)) {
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
    if (in_q80(type)) sk_quant_q8_0(b.x, b.q, b.d, n_in);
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
        case T_BF16: return "bf16";
        case T_Q5_K: return "q5_k";
        case T_Q4_K: return "q4_k";
        case T_F32: return "f32";
        case T_Q8_0: return "q8_0";
        case T_IQ3_S: return "iq3_s";
        case T_IQ4_XS: return "iq4_xs";
        case T_Q6_K: return "q6_k";
        case T_IQ3_XXS: return "iq3_xxs"; // Q4.12k-b1: the low-bit IQ types (hook of the test)
        case T_IQ2_XXS: return "iq2_xxs";
        case T_IQ2_XS: return "iq2_xs";
        case T_IQ2_S: return "iq2_s";
        case T_IQ1_M: return "iq1_m";
        case T_IQ1_S: return "iq1_s";
        case T_MXFP4: return "mxfp4";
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


// ---- Y2: batch kernels -------------------------------------------------------------------------------------------

struct bigbufs {
    float *x, *y, *d;
    int8_t *q;
    uint32_t *tiles, *in_idx, *out_idx;
    const void **table;
};

// As the removed gpu.c: all inputs while n <= 128, else the first and last 16 (a batch of more than 128 inputs costs the CPU reference one dot product a row and input). g_compare_all: every input
// (the cases that call check_dense with it set: check_bf16_batch's "all tokens" ones; Q4.10h-a, so that a wrong token in the middle of a batch cannot pass).
static bool g_compare_all;
static bool compared(int t, int n) { return g_compare_all || n <= 128 || t < 16 || t >= n - 16; }

static long check_quant_n(uint32_t type, const float *x, int n, int n_in, const int8_t *q, const float *d, uint8_t *cq) {
    long bad = 0;
    const size_t qb = quant_input_bytes(type, n_in);
    const int blk = in_q80(type) ? 32 : 256, nb = n_in / blk;
    for (int t = 0; t < n; t++) bad += check_quant(type, x + (size_t)t * n_in, n_in, q + (size_t)t * n_in, d + (size_t)t * nb, cq + (size_t)t * qb);
    return bad;
}

// Quantizes all n inputs at once on the device (rows are blocks of one array), as sluice will.
static void quant_batch(uint32_t type, const bigbufs &b, int n, int n_in) {
    if (in_q80(type)) sk_quant_q8_0(b.x, b.q, b.d, n * n_in);
    else sk_quant_q8_k(b.x, b.q, b.d, n * n_in);
}

static double compare_rows(const double *ref, const float *y, int n, int n_rows, check_diff *d) {
    for (int t = 0; t < n; t++) {
        if (!compared(t, n)) continue;
        for (int r = 0; r < n_rows; r++) {
            const double got = y[(size_t)t * n_rows + r], want = ref[(size_t)t * n_rows + r];
            if (fabs(got - want) > d->max_abs || !std::isfinite(got)) d->max_abs = std::isfinite(got) ? fabs(got - want) : INFINITY;
            if (fabs(want) > d->max_ref) d->max_ref = fabs(want);
        }
    }
    return d->max_abs;
}

// Dense: y[t * n_rows + r] for n inputs against every row, every configuration of the type and sk_mm itself.
static int check_dense(const bigbufs &b, const char *what, uint32_t type, const uint8_t *w_host, int n_in, int n_rows, int n) {
    if (getenv("SYCL_CHECK_CASE") && !strstr(what, getenv("SYCL_CHECK_CASE"))) return 1;
    if ((size_t)n * n_in > (size_t)MAX_N * 4096 || (size_t)n * n_rows > (size_t)MAX_N * MAX_ROWS) die("sycl check: %d x %d x %d too big", n, n_in, n_rows);
    const size_t row_bytes = gguf_row_bytes(type, n_in);
    if (sy_usable_bytes(w_host) < row_bytes * (size_t)n_rows) die("sycl check: weights of %s are not device memory", what);
    fill_inputs(b.x, n, n_in, (unsigned)(n_in * 31 + n_rows + n));
    const bool timing = getenv("SYCL_CHECK_TIME") != nullptr;
    const size_t qb = quant_input_bytes(type, n_in);
    uint8_t *cq = (uint8_t *)aligned_alloc(64, ((qb * (size_t)n) + 63) & ~(size_t)63);
    int ok = 1;
    long bad_q = 0;
    const bool float_in = type == T_F32 || type == T_BF16;
    if (!float_in) {
        for (size_t i = 0; i < (size_t)n * n_in; i++) b.q[i] = 99;
        for (size_t i = 0; i < (size_t)n * n_in / 32; i++) b.d[i] = NAN;
        quant_batch(type, b, n, n_in);
        sk_wait();
        bad_q = check_quant_n(type, b.x, n, n_in, b.q, b.d, cq);
    } else if (type == T_BF16) {
        for (int t = 0; t < n; t++) quant_input(type, b.x + (size_t)t * n_in, cq + (size_t)t * qb, n_in);
    }
    {
        char nm[160];
        snprintf(nm, sizeof nm, "%s quantization (%s)", type_name(type), what);
        check_diff z = {0, 0};
        if (!float_in) ok &= report(nm, n, z, bad_q);
    }
    quant_dot_fn dot = quant_dot_for(type);
    std::vector<double> ref((size_t)n * n_rows, 0.0);
    double max_ref = 0;
    if (type == T_F32) {
        for (int t = 0; t < n; t++)
            if (compared(t, n))
                for (int r = 0; r < n_rows; r++) ref[(size_t)t * n_rows + r] = dot(n_in, w_host + (size_t)r * row_bytes, (const uint8_t *)(b.x + (size_t)t * n_in));
    } else {
        for (int t = 0; t < n; t++)
            if (compared(t, n))
                for (int r = 0; r < n_rows; r++) ref[(size_t)t * n_rows + r] = dot(n_in, w_host + (size_t)r * row_bytes, cq + (size_t)t * qb);
    }
    (void)max_ref;
    const int nv = sk_mm_variants(type);
    for (int v = -1; v < nv; v++) { // -1: sk_mm (single-token kernels below SK_MM_MIN_N)
        for (size_t i = 0; i < (size_t)n * n_rows; i++) b.y[i] = NAN;
        if (v < 0) sk_mm(type, w_host, row_bytes, b.x, b.q, b.d, b.y, n_in, n_rows, n);
        else sk_mm_variant(type, v, w_host, row_bytes, b.x, b.q, b.d, b.y, n_in, n_rows, n);
        sk_wait();
        check_diff d = {0, 0};
        compare_rows(ref.data(), b.y, n, n_rows, &d);
        char nm[200];
        if (v < 0) snprintf(nm, sizeof nm, "%s [sk_mm]", what);
        else snprintf(nm, sizeof nm, "%s [%s]%s", what, sk_mm_variant_name(type, v), v == sk_mm_default(type) ? "*" : "");
        ok &= report(nm, n, d, 0);
        if (timing && n < 512 && v >= 0) { // small batches: every batch kernel against one sk_mv per input
            const double bt = time_us([&] { sk_mm_variant(type, v, w_host, row_bytes, b.x, b.q, b.d, b.y, n_in, n_rows, n); }, 12);
            const size_t dstride = in_q80(type) ? n_in / 32 : n_in / 256;
            const double mt = v != 0 ? 0.0 : time_us([&] {
                for (int t = 0; t < n; t++)
                    sk_mv(type, w_host, row_bytes, b.x + (size_t)t * n_in, b.q + (size_t)t * n_in, b.d + t * dstride, b.y + (size_t)t * n_rows, n_in, n_rows);
            }, 12);
            fprintf(stderr, "  TIME small %s %s n=%d: batch kernel [%s] %.1f us, %d x sk_mv %.1f us\n", type_name(type), what, n, sk_mm_variant_name(type, v), bt, n, v == 0 ? mt : 0.0);
        }
        if (timing && n >= 512) {
            auto run = [&] {
                if (v < 0) sk_mm(type, w_host, row_bytes, b.x, b.q, b.d, b.y, n_in, n_rows, n);
                else sk_mm_variant(type, v, w_host, row_bytes, b.x, b.q, b.d, b.y, n_in, n_rows, n);
            };
            const double single = time_us(run, 1);
            const double back = time_us(run, 12);
            fprintf(stderr, "  TIME mm %s %s [%s] n=%d: %.1f us single, %.1f us back-to-back, %.2f TOPS\n", type_name(type), what, v < 0 ? "default (sk_mm)" : sk_mm_variant_name(type, v), n, single, back,
                    2.0 * n_rows * (double)n * n_in / back * 1e-6);
        }
    }
    free(cq);
    return ok;
}

// Splits each expert's members into tiles as the handoff does (the removed gpu.c's build_tiles).
static uint32_t build_tiles(uint32_t *tiles, const int *start, int n_groups, int nt) {
    uint32_t n_tiles = 0;
    for (int i = 0; i < n_groups; i++)
        for (int m0 = start[i]; m0 < start[i + 1]; m0 += nt, n_tiles++) {
            tiles[4 * n_tiles] = (uint32_t)i;
            tiles[4 * n_tiles + 1] = (uint32_t)m0;
            tiles[4 * n_tiles + 2] = (uint32_t)(start[i + 1] - m0 < nt ? start[i + 1] - m0 : nt);
            tiles[4 * n_tiles + 3] = 0;
        }
    return n_tiles;
}

// Routed experts as the removed gpu.c's check_experts: ne experts with cnt[e] members each, n_inputs input rows; member m reads input
// in_idx[m] and writes output row out_idx[m] (a permutation); the output is NaN-filled and a guard of NaN rows after it,
// where out_idx points the unused tile columns' members, must stay NaN.
static int check_experts(const bigbufs &b, const char *what, uint32_t type, int n_in, int n_rows, int ne, const void *const *w_host, const int *cnt, int n_inputs) {
    int start[17] = {0}, total = 0;
    for (int e = 0; e < ne; e++) start[e + 1] = total += cnt[e];
    const size_t row_bytes = gguf_row_bytes(type, n_in);
    const int guard = SK_TILE;
    fill_inputs(b.x, n_inputs, n_in, (unsigned)(n_in * 37 + n_rows + total));
    for (int mb = 0; mb < total + guard; mb++) {
        b.in_idx[mb] = (uint32_t)((mb * 7 + 3) % n_inputs);
        b.out_idx[mb] = mb < total ? (uint32_t)((mb * 5 + 1) % total) : (uint32_t)mb;
    }
    for (int e = 0; e < ne; e++) b.table[e] = w_host[e];
    const uint32_t n_tiles = build_tiles(b.tiles, start, ne, SK_TILE);
    for (size_t i = 0; i < (size_t)(total + guard) * n_rows; i++) b.y[i] = NAN;
    const size_t qb = quant_input_bytes(type, n_in);
    uint8_t *cq = (uint8_t *)aligned_alloc(64, ((qb * (size_t)n_inputs) + 63) & ~(size_t)63);
    long bad_q = 0;
    if (type != T_F32) {
        for (size_t i = 0; i < (size_t)n_inputs * n_in; i++) b.q[i] = 99;
        for (size_t i = 0; i < (size_t)n_inputs * n_in / 32; i++) b.d[i] = NAN;
        if (in_q80(type)) sk_quant_q8_0(b.x, b.q, b.d, n_inputs * n_in);
        else sk_quant_q8_k(b.x, b.q, b.d, n_inputs * n_in);
        sk_wait();
        bad_q = check_quant_n(type, b.x, n_inputs, n_in, b.q, b.d, cq);
    }
    quant_dot_fn dot = quant_dot_for(type);
    std::vector<double> ref((size_t)total * n_rows);
    for (int e = 0; e < ne; e++)
        for (int mb = start[e]; mb < start[e + 1]; mb++)
            for (int r = 0; r < n_rows; r++) {
                const uint8_t *wr = (const uint8_t *)w_host[e] + (size_t)r * row_bytes;
                ref[(size_t)mb * n_rows + r] = type == T_F32 ? dot(n_in, wr, (const uint8_t *)(b.x + (size_t)b.in_idx[mb] * n_in)) : dot(n_in, wr, cq + (size_t)b.in_idx[mb] * qb);
            }
    int ok = 1;
    if (type != T_F32) {
        check_diff z = {0, 0};
        char nm[200];
        snprintf(nm, sizeof nm, "%s quantization", what);
        ok &= report(nm, n_inputs, z, bad_q);
    }
    const int nv = sk_mm_variants(type);
    for (int v = -1; v < nv; v++) { // -1: sk_mm_experts
        for (size_t i = 0; i < (size_t)(total + guard) * n_rows; i++) b.y[i] = NAN;
        if (v < 0) sk_mm_experts(type, b.table, b.tiles, (int)n_tiles, b.in_idx, b.out_idx, row_bytes, b.x, b.q, b.d, b.y, n_in, n_rows, n_rows);
        else sk_mm_experts_variant(type, v, b.table, b.tiles, (int)n_tiles, b.in_idx, b.out_idx, row_bytes, b.x, b.q, b.d, b.y, n_in, n_rows, n_rows);
        sk_wait();
        check_diff d = {0, 0};
        for (int mb = 0; mb < total; mb++)
            for (int r = 0; r < n_rows; r++) {
                const double got = b.y[(size_t)b.out_idx[mb] * n_rows + r], want = ref[(size_t)mb * n_rows + r];
                if (fabs(got - want) > d.max_abs || !std::isfinite(got)) d.max_abs = std::isfinite(got) ? fabs(got - want) : INFINITY;
                if (fabs(want) > d.max_ref) d.max_ref = fabs(want);
            }
        long guard_bad = 0;
        for (size_t i = (size_t)total * n_rows; i < (size_t)(total + guard) * n_rows; i++) guard_bad += !std::isnan(b.y[i]);
        char nm[200];
        if (v < 0) snprintf(nm, sizeof nm, "%s [sk_mm_experts]", what);
        else snprintf(nm, sizeof nm, "%s [%s]%s", what, sk_mm_variant_name(type, v), v == sk_mm_default(type) ? "*" : "");
        ok &= report(nm, total, d, guard_bad);
        if (getenv("SYCL_CHECK_TIME")) {
            auto run = [&] {
                if (v < 0) sk_mm_experts(type, b.table, b.tiles, (int)n_tiles, b.in_idx, b.out_idx, row_bytes, b.x, b.q, b.d, b.y, n_in, n_rows, n_rows);
                else sk_mm_experts_variant(type, v, b.table, b.tiles, (int)n_tiles, b.in_idx, b.out_idx, row_bytes, b.x, b.q, b.d, b.y, n_in, n_rows, n_rows);
            };
            const double single = time_us(run, 1);
            const double back = time_us(run, 12);
            fprintf(stderr, "  TIME mm-experts %s %s [%s] %d tiles: %.1f us single, %.1f us back-to-back, %.2f TOPS (members x rows x n_in)\n", type_name(type), what,
                    v < 0 ? "default (sk_mm_experts)" : sk_mm_variant_name(type, v), (int)n_tiles, single, back, 2.0 * n_rows * (double)total * n_in / back * 1e-6);
        }
    }
    free(cq);
    return ok;
}


// ---- A whole layer's routed experts at the real member counts ------------------------------------------------------------
// Sluice's --dump-experts file (raw int32, layers 0..38 of a prompt batch of n tokens with 8 ids each) gives the experts a
// token routes to; the members of the layer's present experts are built as the handoff builds them (members sorted by expert,
// tokens ascending), the tiles with build_tiles, one matrix (gate, up or down) at a time with the layer's real tensors.
// SYCL_LAYER_DUMP=file SYCL_LAYER_N=1314 SYCL_LAYER_IL=18 (defaults: n 1314, layer 18); SYCL_LAYER_ALL=1 times every layer 0..38.
struct layer_members {
    int n_present = 0, total = 0, n_tokens = 0;
    std::vector<int> ids, start, tok, pos; // present expert ids, member ranges, per member token and id slot position (token * 8 + slot)
};

static layer_members build_members(const int *rows, int n) {
    layer_members lm;
    lm.n_tokens = n;
    std::vector<int> count(256, 0);
    for (int i = 0; i < n * 8; i++) count[rows[i]]++;
    lm.start.push_back(0);
    for (int e = 0; e < 256; e++) {
        if (!count[e]) continue;
        lm.ids.push_back(e);
        lm.total += count[e];
        lm.start.push_back(lm.total);
    }
    lm.n_present = (int)lm.ids.size();
    lm.tok.resize((size_t)lm.total);
    lm.pos.resize((size_t)lm.total);
    std::vector<int> fill(256, 0), first(256, 0);
    for (int g = 0; g < lm.n_present; g++) first[lm.ids[g]] = lm.start[g];
    for (int i = 0; i < n * 8; i++) {
        const int e = rows[i], at = first[e] + fill[e]++;
        lm.tok[(size_t)at] = i / 8;
        lm.pos[(size_t)at] = i;
    }
    return lm;
}

// One matrix of the layer: type, n_in, n_rows, per-present-expert weights; down takes one input row per member (n * 8 rows).
static const void *const *g_up_table; // check_layer: the layer's up tables while the gate matrix runs (times sk_mm_experts2 against two launches)

// Times sk_mm_experts and every configuration when timing; checks a sample of members against the CPU when sample is set.
static int run_layer_matrix(const bigbufs &b, const char *what, uint32_t type, int n_in, int n_rows, const layer_members &lm, const void *const *w_host, bool down, bool sample,
                            bool all_variants, double *default_us) {
    const size_t row_bytes = gguf_row_bytes(type, n_in);
    const int n_inputs = down ? lm.n_tokens * 8 : lm.n_tokens;
    if ((size_t)n_inputs * n_in > (size_t)MAX_N * 4096 || (size_t)lm.total * n_rows > (size_t)MAX_N * MAX_ROWS * 2 || lm.total > (1 << 15) || lm.n_present > 256) die("layer case too big");
    for (int mb = 0; mb < lm.total; mb++) {
        b.in_idx[mb] = (uint32_t)(down ? lm.pos[(size_t)mb] : lm.tok[(size_t)mb]);
        b.out_idx[mb] = (uint32_t)lm.pos[(size_t)mb];
    }
    for (int g = 0; g < lm.n_present; g++) b.table[g] = w_host[g];
    const uint32_t n_tiles = build_tiles(b.tiles, lm.start.data(), lm.n_present, SK_TILE);
    fill_inputs(b.x, n_inputs, n_in, (unsigned)(n_in * 41 + n_rows + lm.total));
    if (in_q80(type)) sk_quant_q8_0(b.x, b.q, b.d, n_inputs * n_in);
    else sk_quant_q8_k(b.x, b.q, b.d, n_inputs * n_in);
    sk_wait();
    int ok = 1;
    std::vector<int> picked;
    if (sample) {
        for (int g = 0; g < lm.n_present; g++) {
            picked.push_back(lm.start[g]);
            picked.push_back(lm.start[g + 1] - 1);
        }
        for (int mb = 0; mb < lm.total; mb += 61) picked.push_back(mb);
    }
    std::vector<int> grp_of((size_t)lm.total);
    for (int g = 0; g < lm.n_present; g++)
        for (int mb = lm.start[g]; mb < lm.start[g + 1]; mb++) grp_of[(size_t)mb] = g;
    std::vector<double> ref;
    uint8_t *cq = nullptr;
    const size_t qb = quant_input_bytes(type, n_in);
    if (sample) {
        cq = (uint8_t *)aligned_alloc(64, ((qb * (size_t)n_inputs) + 63) & ~(size_t)63);
        const long bad_q = check_quant_n(type, b.x, n_inputs, n_in, b.q, b.d, cq);
        check_diff z = {0, 0};
        char nm[160];
        snprintf(nm, sizeof nm, "%s quantization", what);
        ok &= report(nm, n_inputs, z, bad_q);
        quant_dot_fn dot = quant_dot_for(type);
        ref.resize(picked.size() * (size_t)n_rows);
        for (size_t k = 0; k < picked.size(); k++) {
            const int mb = picked[k];
            for (int r = 0; r < n_rows; r++) ref[k * n_rows + r] = dot(n_in, (const uint8_t *)w_host[grp_of[(size_t)mb]] + (size_t)r * row_bytes, cq + (size_t)b.in_idx[mb] * qb);
        }
    }
    const int nv = all_variants ? sk_mm_variants(type) : 0;
    for (int v = -1; v < nv; v++) {
        for (size_t i = 0; i < (size_t)lm.total * n_rows; i++) b.y[i] = NAN;
        // SYCL_LAYER_VARIANT=k: the default row runs configuration k of the type instead of sk_mm_experts' own pick (sweeps)
        const int forced = getenv("SYCL_LAYER_VARIANT") ? atoi(getenv("SYCL_LAYER_VARIANT")) : -1;
        auto run = [&] {
            if (v < 0 && forced < 0) sk_mm_experts(type, b.table, b.tiles, (int)n_tiles, b.in_idx, b.out_idx, row_bytes, b.x, b.q, b.d, b.y, n_in, n_rows, n_rows);
            else sk_mm_experts_variant(type, v < 0 ? forced : v, b.table, b.tiles, (int)n_tiles, b.in_idx, b.out_idx, row_bytes, b.x, b.q, b.d, b.y, n_in, n_rows, n_rows);
        };
        run();
        sk_wait();
        if (sample) {
            check_diff d = {0, 0};
            for (size_t k = 0; k < picked.size(); k++)
                for (int r = 0; r < n_rows; r++) {
                    const double got = b.y[(size_t)b.out_idx[picked[k]] * n_rows + r], want = ref[k * n_rows + r];
                    if (fabs(got - want) > d.max_abs || !std::isfinite(got)) d.max_abs = std::isfinite(got) ? fabs(got - want) : INFINITY;
                    if (fabs(want) > d.max_ref) d.max_ref = fabs(want);
                }
            // every member's rows must have been written
            long unwritten = 0;
            for (int mb = 0; mb < lm.total; mb += 7) unwritten += std::isnan(b.y[(size_t)b.out_idx[mb] * n_rows + n_rows - 1]);
            char nm[200];
            if (v < 0) snprintf(nm, sizeof nm, "%s [sk_mm_experts]", what);
            else snprintf(nm, sizeof nm, "%s [%s]", what, sk_mm_variant_name(type, v));
            ok &= report(nm, lm.total, d, unwritten);
        }
        if (getenv("SYCL_CHECK_TIME")) {
            const double single = time_us(run, 1);
            const double back = time_us(run, 6);
            if (v < 0 && default_us) *default_us = back;
            fprintf(stderr, "  TIME layer %s %s [%s] %d members %d experts %d tiles: %.1f us single, %.1f us back-to-back, %.2f TOPS\n", type_name(type), what,
                    v < 0 ? "default (sk_mm_experts)" : sk_mm_variant_name(type, v), lm.total, lm.n_present, (int)n_tiles, single, back, 2.0 * n_rows * (double)lm.total * n_in / back * 1e-6);
        }
    }
    if (g_up_table && getenv("SYCL_CHECK_TIME")) { // Y5b: gate + up in one launch against two launches, on this matrix's inputs and tiles
        for (int e = 0; e < lm.n_present; e++) b.table[e] = w_host[e];
        for (int e = 0; e < lm.n_present; e++) b.table[lm.n_present + e] = g_up_table[e];
        float *yb = b.y + (size_t)MAX_N * MAX_ROWS;
        auto two = [&] {
            sk_mm_experts(type, b.table, b.tiles, (int)n_tiles, b.in_idx, b.out_idx, row_bytes, b.x, b.q, b.d, b.y, n_in, n_rows, n_rows);
            sk_mm_experts(type, b.table + lm.n_present, b.tiles, (int)n_tiles, b.in_idx, b.out_idx, row_bytes, b.x, b.q, b.d, yb, n_in, n_rows, n_rows);
        };
        auto one = [&] { sk_mm_experts2(type, type, b.table, b.table + lm.n_present, b.tiles, (int)n_tiles, b.in_idx, b.out_idx, row_bytes, row_bytes, b.x, b.q, b.d, b.y, yb, n_in, n_rows, n_rows); };
        const double t2 = time_us(two, 6), t1 = time_us(one, 6);
        fprintf(stderr, "  TIME layer gate+up %s: two sk_mm_experts launches %.1f us, sk_mm_experts2 %.1f us\n", type_name(type), t2, t1);
    }
    free(cq);
    return ok;
}

static int check_layer(const bigbufs &b, model *m, const int *rows_layer, int n, int il, bool sample, bool all_variants, double *sum_us) {
    const layer *l = &m->layers[il];
    const layer_members lm = build_members(rows_layer, n);
    expert_cache *cache = m->caches[m->layer_cache[il]];
    std::vector<expert_ptrs> ptr((size_t)lm.n_present);
    ec_acquire(cache, m->layer_local[il], lm.ids.data(), lm.n_present, 0, ptr.data());
    std::vector<const void *> gw((size_t)lm.n_present), uw((size_t)lm.n_present), dw((size_t)lm.n_present);
    for (int g = 0; g < lm.n_present; g++) {
        gw[(size_t)g] = ptr[(size_t)g].gate;
        uw[(size_t)g] = ptr[(size_t)g].up;
        dw[(size_t)g] = ptr[(size_t)g].down;
    }
    char what[96];
    int ok = 1;
    double t[3] = {0, 0, 0};
    snprintf(what, sizeof what, "layer %d gate type %u", il, l->type_gate);
    g_up_table = uw.data();
    ok &= run_layer_matrix(b, what, l->type_gate, m->n_embd, m->n_ff, lm, gw.data(), false, sample, all_variants, &t[0]);
    g_up_table = nullptr;
    snprintf(what, sizeof what, "layer %d up type %u", il, l->type_up);
    ok &= run_layer_matrix(b, what, l->type_up, m->n_embd, m->n_ff, lm, uw.data(), false, sample, all_variants, &t[1]);
    snprintf(what, sizeof what, "layer %d down type %u", il, l->type_down);
    ok &= run_layer_matrix(b, what, l->type_down, m->n_ff, m->n_embd, lm, dw.data(), true, sample, all_variants, &t[2]);
    ec_release(cache);
    if (getenv("SYCL_CHECK_TIME"))
        fprintf(stderr, "  TIME layer-sum layer %d types %u/%u/%u %d members %d experts: gate %.1f up %.1f down %.1f total %.1f us (sk_mm_experts)\n", il, l->type_gate, l->type_up, l->type_down, lm.total,
                lm.n_present, t[0], t[1], t[2], t[0] + t[1] + t[2]);
    if (sum_us) *sum_us += t[0] + t[1] + t[2];
    return ok;
}

// ---- Y3a: the remaining non-attention kernels (kernels_misc.cpp) against the CPU --------------------------------------------
// Real shapes of the model (D, head_dim, DeltaNet S/G/V/channels, F, experts), real norm / conv / dt / a weights, random
// activations with fixed seeds, NaN-filled outputs. Tolerance max diff / max value <= 1e-5 (as report()), except where stated:
// ops that must equal the CPU bit for bit (ew silu, quantized bytes) count every differing value. SYCL_CHECK_CASE=text runs only
// the kernels whose name contains it; SYCL_CHECK_Y3A_ONLY=1 skips the Y1/Y2 cases.


// ---- Y4 round 2: batch/single invariance below 64 rows. For a batch of n < 64 inputs every row equals, bit for bit, the row
// sk_mv (the single-token path) computes for that input, so a token's result does not depend on how the tokens were chunked.
static int check_inv_dense(const bigbufs &b, const char *what, uint32_t type, const uint8_t *w, int n_in, int n_rows, int n) {
    const size_t row_bytes = gguf_row_bytes(type, n_in);
    fill_inputs(b.x, n, n_in, (unsigned)(n_in * 29 + n_rows + n));
    if (type != T_F32) quant_batch(type, b, n, n_in);
    float *y2 = b.y + (size_t)MAX_N * MAX_ROWS;
    for (size_t i = 0; i < (size_t)n * n_rows; i++) b.y[i] = y2[i] = NAN;
    sk_mm(type, w, row_bytes, b.x, type == T_F32 ? nullptr : b.q, type == T_F32 ? nullptr : b.d, b.y, n_in, n_rows, n);
    const size_t dstride = in_q80(type) ? n_in / 32 : n_in / 256;
    for (int t = 0; t < n; t++)
        sk_mv(type, w, row_bytes, type == T_F32 ? b.x + (size_t)t * n_in : nullptr, type == T_F32 ? nullptr : b.q + (size_t)t * n_in, type == T_F32 ? nullptr : b.d + t * dstride,
              y2 + (size_t)t * n_rows, n_in, n_rows);
    sk_wait();
    long bad = 0;
    for (size_t i = 0; i < (size_t)n * n_rows; i++) bad += memcmp(&b.y[i], &y2[i], 4) != 0;
    fprintf(stderr, "%-44s n=%d  rows differing from sk_mv in any bit %ld  %s\n", what, n, bad, bad ? "FAIL" : "ok");
    if (getenv("SYCL_CHECK_TIME")) { // Y4 round 3: the small-batch path's time per call (SYCL_CHECK_TIME=1 SYCL_CHECK_INV_ONLY=1)
        auto run = [&] { sk_mm(type, w, row_bytes, b.x, type == T_F32 ? nullptr : b.q, type == T_F32 ? nullptr : b.d, b.y, n_in, n_rows, n); };
        const double us = time_us(run, 8);
        fprintf(stderr, "  TIME small-batch %s n=%d: %.1f us, %.1f GB/s of weights read once\n", what, n, us, (double)row_bytes * n_rows / us * 1e-3);
    }
    return bad == 0;
}

// Routed experts: a batch (members of several experts in tiles) against every member run alone as a one-member tile.
static int check_inv_experts(const bigbufs &b, const char *what, uint32_t type, int n_in, int n_rows, int ne, const void *const *w_host, const int *cnt) {
    int start[17] = {0}, total = 0;
    for (int e = 0; e < ne; e++) start[e + 1] = total += cnt[e];
    const size_t row_bytes = gguf_row_bytes(type, n_in);
    fill_inputs(b.x, total, n_in, (unsigned)(n_in * 41 + n_rows + total));
    quant_batch(type, b, total, n_in);
    for (int mb = 0; mb < total; mb++) { b.in_idx[mb] = (uint32_t)mb; b.out_idx[mb] = (uint32_t)mb; }
    for (int e = 0; e < ne; e++) b.table[e] = w_host[e];
    float *y2 = b.y + (size_t)MAX_N * MAX_ROWS;
    for (size_t i = 0; i < (size_t)total * n_rows; i++) b.y[i] = y2[i] = NAN;
    const uint32_t n_tiles = build_tiles(b.tiles, start, ne, SK_TILE);
    sk_mm_experts(type, b.table, b.tiles, (int)n_tiles, b.in_idx, b.out_idx, row_bytes, b.x, b.q, b.d, b.y, n_in, n_rows, n_rows);
    sk_wait();
    for (int e = 0; e < ne; e++)
        for (int mb = start[e]; mb < start[e + 1]; mb++) {
            uint32_t tile[4] = {0, (uint32_t)mb, 1, 0};
            // group 0 = this expert; the member's input row and output row are its own
            const void *tab[1] = {w_host[e]};
            memcpy(b.tiles + 4 * 400, tile, sizeof tile);
            memcpy(b.table + 200, tab, sizeof tab);
            sk_mm_experts(type, b.table + 200, b.tiles + 4 * 400, 1, b.in_idx, b.out_idx, row_bytes, b.x, b.q, b.d, y2, n_in, n_rows, n_rows);
            sk_wait();
        }
    long bad = 0;
    for (size_t i = 0; i < (size_t)total * n_rows; i++) bad += memcmp(&b.y[i], &y2[i], 4) != 0;
    fprintf(stderr, "%-44s %d members: values differing from one-member calls in any bit %ld  %s\n", what, total, bad, bad ? "FAIL" : "ok");
    return bad == 0;
}


// Y5b: (1) every member's output row is bit-identical however an expert's members are split into tiles (64, 17, 40, 3), (2)
// sk_mm_experts2 (gate and up in one launch) writes exactly what two sk_mm_experts calls write.
static int check_y5b(const bigbufs &b, const char *what, uint32_t type, int n_in, int n_rows, int ne, const void *const *wa_host, const void *const *wb_host, const int *cnt) {
    int start[17] = {0}, total = 0;
    for (int e = 0; e < ne; e++) start[e + 1] = total += cnt[e];
    const size_t row_bytes = gguf_row_bytes(type, n_in);
    const int n_inputs = 97;
    fill_inputs(b.x, n_inputs, n_in, (unsigned)(n_in * 43 + n_rows + total));
    quant_batch(type, b, n_inputs, n_in);
    for (int mb = 0; mb < total; mb++) {
        b.in_idx[mb] = (uint32_t)((mb * 7 + 3) % n_inputs);
        b.out_idx[mb] = (uint32_t)((mb * 5 + 1) % total);
    }
    const size_t plane = (size_t)MAX_N * MAX_ROWS / 2;
    float *y0 = b.y, *y1 = b.y + plane, *y2 = b.y + 2 * plane, *y3 = b.y + 3 * plane;
    int ok = 1;
    const int splits[4] = {SK_TILE, 17, 40, 3};
    const void *tab_a[16], *tab_b[16];
    for (int e = 0; e < ne; e++) { tab_a[e] = wa_host[e]; tab_b[e] = wb_host[e]; }
    for (int e = 0; e < ne; e++) b.table[e] = tab_a[e];
    for (int k = 0; k < 4; k++) {
        const uint32_t n_tiles = build_tiles(b.tiles, start, ne, splits[k]);
        if (n_tiles > 512) die("sycl check: %u tiles", n_tiles);
        float *y = k == 0 ? y0 : y1;
        for (size_t i = 0; i < (size_t)total * n_rows; i++) y[i] = NAN;
        sk_mm_experts(type, b.table, b.tiles, (int)n_tiles, b.in_idx, b.out_idx, row_bytes, b.x, b.q, b.d, y, n_in, n_rows, n_rows);
        sk_wait();
        if (k == 0) continue;
        long bad = 0;
        for (size_t i = 0; i < (size_t)total * n_rows; i++) bad += memcmp(&y0[i], &y[i], 4) != 0;
        fprintf(stderr, "%-44s %d members: tiles of %d vs tiles of %d, values differing in any bit %ld  %s\n", what, total, SK_TILE, splits[k], bad, bad ? "FAIL" : "ok");
        ok &= bad == 0;
    }
    // gate + up in one launch against two launches (tiles of SK_TILE)
    const uint32_t n_tiles = build_tiles(b.tiles, start, ne, SK_TILE);
    for (int e = 0; e < ne; e++) b.table[e] = tab_b[e];
    for (size_t i = 0; i < (size_t)total * n_rows; i++) y1[i] = NAN;
    sk_mm_experts(type, b.table, b.tiles, (int)n_tiles, b.in_idx, b.out_idx, row_bytes, b.x, b.q, b.d, y1, n_in, n_rows, n_rows);
    sk_wait();
    for (int e = 0; e < ne; e++) { b.table[e] = tab_a[e]; b.table[ne + e] = tab_b[e]; }
    for (size_t i = 0; i < (size_t)total * n_rows; i++) y2[i] = y3[i] = NAN;
    sk_mm_experts2(type, type, b.table, b.table + ne, b.tiles, (int)n_tiles, b.in_idx, b.out_idx, row_bytes, row_bytes, b.x, b.q, b.d, y2, y3, n_in, n_rows, n_rows);
    sk_wait();
    long bad_a = 0, bad_b = 0;
    for (size_t i = 0; i < (size_t)total * n_rows; i++) {
        bad_a += memcmp(&y0[i], &y2[i], 4) != 0;
        bad_b += memcmp(&y1[i], &y3[i], 4) != 0;
    }
    fprintf(stderr, "%-44s %d members: fused gate+up vs two launches, values differing in any bit: first %ld second %ld  %s\n", what, total, bad_a, bad_b, bad_a || bad_b ? "FAIL" : "ok");
    return ok && !bad_a && !bad_b;
}

// Y5b round 2: two tables of different types (the case runs gate/down pairs 21/23 on layer 0, 21/14 on layer 34, 23/14 on layer 39; same n_in and rows) through sk_mm_experts2 equal two sk_mm_experts calls bit for bit.
// The weights are real expert tensors read with their own row strides (the first n_in values of the first n_rows rows).
static int check_y5b_mixed(const bigbufs &b, const char *what, uint32_t type_a, const void *const *wa_host, size_t stride_a, uint32_t type_b, const void *const *wb_host, size_t stride_b,
                           int n_in, int n_rows, int ne, const int *cnt) {
    int start[17] = {0}, total = 0;
    for (int e = 0; e < ne; e++) start[e + 1] = total += cnt[e];
    const int n_inputs = 97;
    fill_inputs(b.x, n_inputs, n_in, (unsigned)(n_in * 47 + n_rows + total));
    quant_batch(type_a, b, n_inputs, n_in); // IQ3_S, IQ4_XS and Q6_K all read Q8_K inputs (only Q8_0 reads Q8_0; the case passes for the 21/14 and 23/14 pairs)
    for (int mb = 0; mb < total; mb++) {
        b.in_idx[mb] = (uint32_t)((mb * 7 + 3) % n_inputs);
        b.out_idx[mb] = (uint32_t)((mb * 5 + 1) % total);
    }
    const size_t plane = (size_t)MAX_N * MAX_ROWS / 2;
    float *y0 = b.y, *y1 = b.y + plane, *y2 = b.y + 2 * plane, *y3 = b.y + 3 * plane;
    const uint32_t n_tiles = build_tiles(b.tiles, start, ne, SK_TILE);
    for (int e = 0; e < ne; e++) { b.table[e] = wa_host[e]; b.table[ne + e] = wb_host[e]; }
    for (size_t i = 0; i < (size_t)total * n_rows; i++) y0[i] = y1[i] = y2[i] = y3[i] = NAN;
    sk_mm_experts(type_a, b.table, b.tiles, (int)n_tiles, b.in_idx, b.out_idx, stride_a, b.x, b.q, b.d, y0, n_in, n_rows, n_rows);
    sk_mm_experts(type_b, b.table + ne, b.tiles, (int)n_tiles, b.in_idx, b.out_idx, stride_b, b.x, b.q, b.d, y1, n_in, n_rows, n_rows);
    sk_mm_experts2(type_a, type_b, b.table, b.table + ne, b.tiles, (int)n_tiles, b.in_idx, b.out_idx, stride_a, stride_b, b.x, b.q, b.d, y2, y3, n_in, n_rows, n_rows);
    sk_wait();
    long bad_a = 0, bad_b = 0, nan_a = 0;
    for (size_t i = 0; i < (size_t)total * n_rows; i++) {
        bad_a += memcmp(&y0[i], &y2[i], 4) != 0;
        bad_b += memcmp(&y1[i], &y3[i], 4) != 0;
        nan_a += std::isnan(y0[i]) || std::isnan(y1[i]);
    }
    fprintf(stderr, "%-44s %d members: types %u/%u through sk_mm_experts2 vs two launches, values differing in any bit: first %ld second %ld (unwritten %ld)  %s\n", what, total, type_a, type_b, bad_a, bad_b, nan_a,
            bad_a || bad_b || nan_a ? "FAIL" : "ok");
    return !bad_a && !bad_b && !nan_a;
}

static int check_invariance(model *m, const bigbufs &bb) {
    int ok = 1;
    const layer *l0 = &m->layers[0], *l3 = &m->layers[3];
    const int ns[7] = {2, 3, 8, 17, 32, 48, 63};
    for (int k = 0; k < 7; k++) {
        const int n = ns[k];
#define INV(what, mat, rows) ok &= check_inv_dense(bb, what, (mat).t->type, (mat).data, (mat).n_in, rows, n)
        INV("inv q8_0 attn_qkv, layer 0", l0->wqkv, l0->wqkv.n_out);
        INV("inv q8_0 ssm_out, layer 0", l0->ssm_out, l0->ssm_out.n_out);
        INV("inv q8_0 ffn_down_shexp, layer 0", l0->down_shexp, l0->down_shexp.n_out);
        INV("inv q8_0 attn_k, layer 3", l3->wk, l3->wk.n_out);
        INV("inv f32 router, layer 0", l0->gate_inp, l0->gate_inp.n_out);
        INV("inv f32 ssm_alpha, layer 0", l0->ssm_alpha, l0->ssm_alpha.n_out);
        INV("inv f32 shared expert gate, layer 0", l0->gate_inp_shexp, l0->gate_inp_shexp.n_out);
        INV("inv q6_k output, first 4099 rows", m->output, 4099);
#undef INV
        const int layers[3] = {0, 34, 39};
        for (int i = 0; i < 3; i++) {
            const int il = layers[i], e = 5 + i;
            const layer *l = &m->layers[il];
            expert_cache *cache = m->caches[m->layer_cache[il]];
            expert_ptrs ptr;
            ec_acquire(cache, m->layer_local[il], &e, 1, 0, &ptr);
            char what[64];
            snprintf(what, sizeof what, "inv expert gate type %u, layer %d", l->type_gate, il);
            ok &= check_inv_dense(bb, what, l->type_gate, ptr.gate, m->n_embd, m->n_ff, n);
            snprintf(what, sizeof what, "inv expert down type %u, layer %d", l->type_down, il);
            ok &= check_inv_dense(bb, what, l->type_down, ptr.down, m->n_ff, m->n_embd, n);
            ec_release(cache);
        }
    }
    // routed experts of a batch below 64 tokens (8 ids a token): members of 4 experts, 1 to 70 each
    const int ids[4] = {5, 17, 60, 101};
    const int cnts[3][4] = {{7, 5, 3, 1}, {40, 7, 1, 16}, {63, 63, 20, 9}};
    for (int il : {0, 34, 39}) {
        const layer *l = &m->layers[il];
        expert_cache *cache = m->caches[m->layer_cache[il]];
        expert_ptrs ptr[4];
        ec_acquire(cache, m->layer_local[il], ids, 4, 0, ptr);
        const void *gh[4], *dh[4];
        for (int e = 0; e < 4; e++) { gh[e] = ptr[e].gate; dh[e] = ptr[e].down; }
        for (int c = 0; c < 3; c++) {
            char what[96];
            snprintf(what, sizeof what, "inv experts gate type %u, layer %d, set %d", l->type_gate, il, c);
            ok &= check_inv_experts(bb, what, l->type_gate, m->n_embd, m->n_ff, 4, gh, cnts[c]);
            snprintf(what, sizeof what, "inv experts down type %u, layer %d, set %d", l->type_down, il, c);
            ok &= check_inv_experts(bb, what, l->type_down, m->n_ff, m->n_embd, 4, dh, cnts[c]);
        }
        ec_release(cache);
    }
    return ok;
}

// ---- Y5d: the few-member expert kernel (decode: 8 members, 8 experts; 2-3 token verify: up to 24 members). Every row equals, bit for bit,
// what the joint_matrix expert kernel (mm_expert, "expert 1x4 x1 tiles", the base's pick for these calls) writes, for gate+up (sk_mm_experts2)
// and down (sk_mm_experts) on real layers (IQ3_S gate/up with IQ4_XS down, IQ3_S with Q6_K, IQ4_XS with Q6_K), random expert ids with
// overlap between the tokens, scattered input and output rows, NaN-filled outputs. The path taken is checked with sk_experts_last().
static int find_variant(uint32_t type, const char *name) {
    for (int v = 0; v < sk_mm_variants(type); v++)
        if (strcmp(sk_mm_variant_name(type, v), name) == 0) return v;
    die("sycl check: no batch configuration '%s' for type %u", name, type);
}

static long bits_differ(const float *a, const float *c, size_t n) {
    long bad = 0;
    for (size_t i = 0; i < n; i++) bad += memcmp(&a[i], &c[i], 4) != 0;
    return bad;
}

static int check_y5d_layer(model *m, const bigbufs &bb, int il, int n_tok, unsigned seed, bool expect_mv, int pool = 11) {
    // IQ3_S gate/up with a tile of several members keeps the joint_matrix kernels (sk_mm_experts: the few-member kernel loses there); everything else small takes the few-member kernel
    bool expect_gu = expect_mv;
    const layer *l = &m->layers[il];
    const int D = m->n_embd, F = m->n_ff, nm = n_tok * 8;
    int rows[8 * 8];
    unsigned rs = seed;
    for (int t = 0; t < n_tok; t++)
        for (int s = 0; s < 8;) { // 8 distinct ids a token from a pool of 11 (the tokens share experts), or from all 256
            const int e = (20 + (int)(rand_r(&rs) % (unsigned)pool) * 13) % 256;
            bool dup = false;
            for (int k = 0; k < s; k++) dup |= rows[t * 8 + k] == e;
            if (!dup) rows[t * 8 + s++] = e;
        }
    const layer_members lm = build_members(rows, n_tok);
    for (int g = 0; g < lm.n_present; g++)
        if (l->type_gate == T_IQ3_S && lm.start[g + 1] - lm.start[g] > 1) expect_gu = false;
    expert_cache *cache = m->caches[m->layer_cache[il]];
    std::vector<expert_ptrs> ptr((size_t)lm.n_present);
    ec_acquire(cache, m->layer_local[il], lm.ids.data(), lm.n_present, 0, ptr.data());
    const int np = lm.n_present;
    for (int g = 0; g < np; g++) {
        bb.table[g] = ptr[(size_t)g].gate;
        bb.table[np + g] = ptr[(size_t)g].up;
        bb.table[2 * np + g] = ptr[(size_t)g].down;
    }
    for (int mb = 0; mb < lm.total; mb++) {
        bb.in_idx[mb] = (uint32_t)lm.tok[(size_t)mb];
        bb.out_idx[mb] = (uint32_t)lm.pos[(size_t)mb];
        bb.in_idx[1024 + mb] = (uint32_t)lm.pos[(size_t)mb];
    }
    const uint32_t n_tiles = build_tiles(bb.tiles, lm.start.data(), np, SK_TILE);
    const size_t plane = 1 << 18;
    float *y[6];
    for (int k = 0; k < 6; k++) {
        y[k] = bb.y + k * plane;
        for (size_t i = 0; i < (size_t)nm * (k < 4 ? F : D); i++) y[k][i] = NAN;
    }
    int ok = 1;
    char what[120];
    // gate + up
    fill_inputs(bb.x, n_tok, D, (unsigned)(seed * 7 + 1));
    quant_batch(l->type_gate, bb, n_tok, D);
    const size_t rb_g = gguf_row_bytes(l->type_gate, D), rb_u = gguf_row_bytes(l->type_up, D), rb_d = gguf_row_bytes(l->type_down, F);
    sk_mm_experts2(l->type_gate, l->type_up, bb.table, bb.table + np, bb.tiles, (int)n_tiles, bb.in_idx, bb.out_idx, rb_g, rb_u, nullptr, bb.q, bb.d, y[0], y[1], D, F, F);
    const int last_gu = sk_experts_last();
    sk_wait();
    const int vg = find_variant(l->type_gate, "expert 1x4 x1 tiles kb4 wg16x1");
    sk_mm_experts_variant(l->type_gate, vg, bb.table, bb.tiles, (int)n_tiles, bb.in_idx, bb.out_idx, rb_g, nullptr, bb.q, bb.d, y[2], D, F, F);
    sk_mm_experts_variant(l->type_up, vg, bb.table + np, bb.tiles, (int)n_tiles, bb.in_idx, bb.out_idx, rb_u, nullptr, bb.q, bb.d, y[3], D, F, F);
    sk_wait();
    long bad_g = bits_differ(y[0], y[2], (size_t)nm * F), bad_u = bits_differ(y[1], y[3], (size_t)nm * F);
    long nan_g = 0;
    for (size_t i = 0; i < (size_t)nm * F; i++) nan_g += std::isnan(y[0][i]) || std::isnan(y[1][i]);
    snprintf(what, sizeof what, "y5d layer %d gate/up types %u/%u, %d tokens", il, l->type_gate, l->type_up, n_tok);
    fprintf(stderr, "%-52s %d members %d experts: values differing from mm_expert in any bit gate %ld up %ld (NaN %ld), kernel %s  %s\n", what, lm.total, np, bad_g, bad_u, nan_g,
            last_gu == SK_EXP_MV ? "mv" : "mm", bad_g || bad_u || nan_g || (last_gu == SK_EXP_MV) != expect_gu ? "FAIL" : "ok");
    ok &= !bad_g && !bad_u && !nan_g && (last_gu == SK_EXP_MV) == expect_gu;
    // informational: rows that differ from sk_mv's lane-strided sum order (the experts sum sub-block by sub-block)
    {
        float *ys = y[4];
        long diff_mv = 0;
        const int mb = lm.start[0];
        sk_mv(l->type_gate, ptr[0].gate, rb_g, nullptr, bb.q + (size_t)bb.in_idx[mb] * D, bb.d + (size_t)bb.in_idx[mb] * (D / 256), ys, D, F);
        sk_wait();
        for (int r = 0; r < F; r++) diff_mv += memcmp(&ys[r], &y[0][(size_t)bb.out_idx[mb] * F + r], 4) != 0;
        fprintf(stderr, "  (info) member %d gate rows differing from sk_mv: %ld of %d\n", mb, diff_mv, F);
    }
    // down: one input row a member (the activated hidden values)
    fill_inputs(bb.x, nm, F, (unsigned)(seed * 11 + 3));
    quant_batch(l->type_down, bb, nm, F);
    sk_mm_experts(l->type_down, bb.table + 2 * np, bb.tiles, (int)n_tiles, bb.in_idx + 1024, bb.out_idx, rb_d, nullptr, bb.q, bb.d, y[4], F, D, D);
    const int last_dn = sk_experts_last();
    sk_wait();
    const int vd = find_variant(l->type_down, "expert 1x4 x1 tiles kb4 wg16x1");
    sk_mm_experts_variant(l->type_down, vd, bb.table + 2 * np, bb.tiles, (int)n_tiles, bb.in_idx + 1024, bb.out_idx, rb_d, nullptr, bb.q, bb.d, y[5], F, D, D);
    sk_wait();
    const long bad_d = bits_differ(y[4], y[5], (size_t)nm * D);
    long nan_d = 0;
    for (size_t i = 0; i < (size_t)nm * D; i++) nan_d += std::isnan(y[4][i]);
    snprintf(what, sizeof what, "y5d layer %d down type %u, %d tokens", il, l->type_down, n_tok);
    fprintf(stderr, "%-52s %d members %d experts: values differing from mm_expert in any bit %ld (NaN %ld), kernel %s  %s\n", what, lm.total, np, bad_d, nan_d, last_dn == SK_EXP_MV ? "mv" : "mm",
            bad_d || nan_d || (last_dn == SK_EXP_MV) != expect_mv ? "FAIL" : "ok");
    ok &= !bad_d && !nan_d && (last_dn == SK_EXP_MV) == expect_mv;
    if (getenv("SYCL_CHECK_TIME")) { // per call: the pick (few-member kernel) against the joint_matrix kernel, back to back; GB/s of the weights read
        auto gu_new = [&] { sk_mm_experts2(l->type_gate, l->type_up, bb.table, bb.table + np, bb.tiles, (int)n_tiles, bb.in_idx, bb.out_idx, rb_g, rb_u, nullptr, bb.q, bb.d, y[0], y[1], D, F, F); };
        auto dn_new = [&] { sk_mm_experts(l->type_down, bb.table + 2 * np, bb.tiles, (int)n_tiles, bb.in_idx + 1024, bb.out_idx, rb_d, nullptr, bb.q, bb.d, y[4], F, D, D); };
        auto gu_mm = [&] {
            sk_mm_experts_variant(l->type_gate, vg, bb.table, bb.tiles, (int)n_tiles, bb.in_idx, bb.out_idx, rb_g, nullptr, bb.q, bb.d, y[2], D, F, F);
            sk_mm_experts_variant(l->type_up, vg, bb.table + np, bb.tiles, (int)n_tiles, bb.in_idx, bb.out_idx, rb_u, nullptr, bb.q, bb.d, y[3], D, F, F);
        };
        auto dn_mm = [&] { sk_mm_experts_variant(l->type_down, vd, bb.table + 2 * np, bb.tiles, (int)n_tiles, bb.in_idx + 1024, bb.out_idx, rb_d, nullptr, bb.q, bb.d, y[5], F, D, D); };
        const double mb_gu = (double)np * F * static_cast<double>(rb_g + rb_u), mb_dn = (double)np * D * static_cast<double>(rb_d); // each present expert's matrix read once
        fill_inputs(bb.x, n_tok, D, (unsigned)(seed * 7 + 1));
        quant_batch(l->type_gate, bb, n_tok, D);
        const double a1 = time_us(gu_new, 20), a2 = time_us(gu_mm, 20);
        fill_inputs(bb.x, nm, F, (unsigned)(seed * 11 + 3));
        quant_batch(l->type_down, bb, nm, F);
        const double b1 = time_us(dn_new, 20), b2 = time_us(dn_mm, 20);
        fprintf(stderr, "  TIME y5d layer %d %d tokens: gate+up few-member %.1f us (%.1f GB/s) vs mm_expert x2 %.1f us (%.1f GB/s); down few-member %.1f us (%.1f GB/s) vs mm_expert %.1f us (%.1f GB/s)\n",
                il, n_tok, a1, mb_gu / a1 * 1e-3, a2, mb_gu / a2 * 1e-3, b1, mb_dn / b1 * 1e-3, b2, mb_dn / b2 * 1e-3);
    }
    ec_release(cache);
    return ok;
}


// ---- Q4.9a: rows of any length the GGUF types give. Q6_K (210 bytes a block of 256) and IQ3_S (110) rows are only 2-byte aligned when they hold an odd number of blocks, as
// the 256-input up matrix of qwen4exp's hyper-connections does. Random blocks (any bytes are valid once the scales are small and finite), dense at 64+ inputs through sk_mm
// and every batch configuration, and the routed-expert kernels, which read such rows too. SYCL_CHECK_ROWLEN_ONLY=1 runs only these.
static uint8_t *random_weights(uint32_t type, int n_in, int rows, unsigned seed) {
    const size_t bytes = gguf_row_bytes(type, n_in) * (size_t)rows;
    uint8_t *w = (uint8_t *)sy_alloc_shared(bytes);
    if (!w) die("sycl check: weights: %s", sy_error());
    for (size_t i = 0; i < bytes; i++) w[i] = (uint8_t)rand_r(&seed);
    auto small = [&] { return (uint16_t)(0x2000 + rand_r(&seed) % 0x0800); }; // a positive half below 0.02
    if (type == T_F32) {
        for (size_t i = 0; i < bytes / 4; i++) ((float *)w)[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * 0.1f;
    } else if (type == T_BF16) {
        for (size_t i = 0; i < bytes / 2; i++) ((uint16_t *)w)[i] = (uint16_t)((rand_r(&seed) & 1 ? 0x8000 : 0) | (0x3c00 + rand_r(&seed) % 0x0300));
    } else {
        const size_t blk = type == T_Q8_0 ? 34 : type == T_MXFP4 ? 17 : type == T_Q6_K ? 210 : type == T_IQ3_S ? 110 : type == T_IQ4_XS ? 136 : type == T_Q4_K ? 144 : type == T_IQ3_XXS ? 98 : type == T_IQ2_XXS ? 66 : type == T_IQ2_XS ? 74 : type == T_IQ2_S ? 82 : type == T_IQ1_M ? 56 : type == T_IQ1_S ? 50 : 176;
        for (size_t at = 0; at + blk <= bytes; at += blk) {
            if (type == T_MXFP4) { w[at] = (uint8_t)(120 + rand_r(&seed) % 5); continue; } // small finite E8M0 scale
            const uint16_t d = small(), dmin = small();
            if (type == T_IQ1_M) { // the half d is spread over the top nibbles of the four 16-bit scale words at byte 48 (qdecode.h)
                for (int k = 0; k < 4; k++) w[at + 48 + 2 * k + 1] = (uint8_t)((w[at + 48 + 2 * k + 1] & 0x0f) | (((d >> (4 * k)) & 15u) << 4));
                continue;
            }
            memcpy(w + at + (type == T_Q6_K ? 208 : 0), &d, 2);
            if (type == T_Q4_K || type == T_Q5_K) memcpy(w + at + 2, &dmin, 2);
        }
    }
    return w;
}

static int check_row_lengths(const bigbufs &bb) {
    int ok = 1;
    const uint32_t types[] = {T_Q6_K, T_IQ3_S, T_Q8_0, T_IQ4_XS, T_Q4_K, T_Q5_K, T_BF16, T_F32};
    // hc_up's shape (256 inputs, 8192 rows) and a row count that fills no row group; 768 inputs is another odd number of 256-blocks
    const struct { int n_in, rows, n; } shapes[] = {{256, 8192, 64}, {256, 8192, 97}, {256, 8192, 512}, {256, 261, 64}, {256, 261, 97}, {768, 133, 97}, {256, 261, 13}};
    for (const auto &sh : shapes)
        for (uint32_t type : types) {
            if (sh.rows == 8192 && sh.n != 97 && type != T_Q6_K && type != T_Q8_0 && type != T_BF16) continue; // the other sizes: the types of the mixers
            uint8_t *w = random_weights(type, sh.n_in, sh.rows, (unsigned)(type * 17 + sh.n_in + sh.rows));
            char what[96];
            snprintf(what, sizeof what, "rowlen %s %d x %d (rows of %zu bytes)", type_name(type), sh.n_in, sh.rows, gguf_row_bytes(type, sh.n_in));
            ok &= check_dense(bb, what, type, w, sh.n_in, sh.rows, sh.n);
            sy_free(w);
        }
    for (uint32_t type : {(uint32_t)T_Q6_K, (uint32_t)T_IQ3_S}) { // routed experts: the batch kernels and the few-member kernel
        const void *w[4];
        for (int e = 0; e < 4; e++) w[e] = random_weights(type, 256, 261, (unsigned)(type * 29 + e));
        const int cnt[4] = {1, 40, 7, 70}, few[4] = {1, 3, 2, 1};
        char what[96];
        snprintf(what, sizeof what, "rowlen %s experts 256 x 261", type_name(type));
        ok &= check_experts(bb, what, type, 256, 261, 4, w, cnt, 97);
        snprintf(what, sizeof what, "rowlen %s experts 256 x 261, few members", type_name(type));
        ok &= check_experts(bb, what, type, 256, 261, 4, w, few, 11);
        for (int e = 0; e < 4; e++) sy_free((void *)w[e]);
    }
    return ok;
}

// ---- Q4.12k-b1: the routed-expert kernels of the low-bit IQ types (IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M) against the CPU's dots, on random blocks: sk_mm_experts and every batch configuration of
// the type (check_experts), and the few-member kernel (members 1 to 3 a tile). First run on a GPU in Q4.12k-b2; registered as ctest sycl_lowiq. SYCL_LOWIQ=1 runs
// it first and alone (SYCL_LOWIQ_ONLY=1); the real blocks of both DASLab files are the next step of the test plan (docs/dev/sycl-kernels.md, "Low-bit IQ experts").
static int check_lowiq(const bigbufs &bb) {
    int ok = 1;
    const uint32_t types[] = {T_IQ3_XXS, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ1_M, T_IQ1_S};
    const lowiq_shape *shapes = LOWIQ_SHAPES; // tests/lowiq_shapes.h: n_in a multiple of 256 (2-byte aligned rows, incl. 768 = 3 * 256), checked on the host by test_qdecode
    for (uint32_t type : types)
        for (int k = 0; k < LOWIQ_NSHAPES; k++)
            if (!lowiq_row_ok((int)type, shapes[k].n_in)) die("check_lowiq: shape %d x %d is not legal for type %u", shapes[k].n_in, shapes[k].rows, type);
    for (uint32_t type : types)
        for (int k = 0; k < LOWIQ_NSHAPES; k++) {
            const lowiq_shape &sh = shapes[k];
            const void *w[4];
            for (int e = 0; e < 4; e++) w[e] = random_weights(type, sh.n_in, sh.rows, (unsigned)(type * 31 + sh.n_in + e));
            const int cnt[4] = {1, 40, 7, 70}, few[4] = {1, 3, 2, 1};
            char what[96];
            snprintf(what, sizeof what, "lowiq %s experts %d x %d", type_name(type), sh.n_in, sh.rows);
            ok &= check_experts(bb, what, type, sh.n_in, sh.rows, 4, w, cnt, 97);
            snprintf(what, sizeof what, "lowiq %s experts %d x %d, few members", type_name(type), sh.n_in, sh.rows);
            ok &= check_experts(bb, what, type, sh.n_in, sh.rows, 4, w, few, 11);
            for (int e = 0; e < 4; e++) sy_free((void *)w[e]);
        }
    // Dense paths (sk_mv, sk_mv_small, sk_mm) at odd-block latent width 768 x 64 for all 6 low-bit IQ types + MXFP4
    for (uint32_t type : {T_IQ3_XXS, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ1_M, T_IQ1_S, T_MXFP4}) {
        uint8_t *w = random_weights(type, 768, 64, (unsigned)(type * 43 + 768));
        for (int n : {1, 7, 70}) {
            char what[96];
            snprintf(what, sizeof what, "lowiq dense %s 768 x 64 n=%d", type_name(type), n);
            ok &= check_dense(bb, what, type, w, 768, 64, n);
        }
        sy_free(w);
    }
    {
        const void *w[4];
        for (int e = 0; e < 4; e++) w[e] = random_weights(T_MXFP4, 768, 64, (unsigned)(T_MXFP4 * 31 + 768 + e));
        const int cnt[4] = {1, 40, 7, 70}, few[4] = {1, 3, 2, 1};
        ok &= check_experts(bb, "lowiq mxfp4 experts 768 x 64", T_MXFP4, 768, 64, 4, w, cnt, 97);
        ok &= check_experts(bb, "lowiq mxfp4 experts 768 x 64, few members", T_MXFP4, 768, 64, 4, w, few, 11);
        for (int e = 0; e < 4; e++) sy_free((void *)w[e]);
    }
    return ok;
}

// ---- Q4.10b-b: the BF16 single-token matvec on the shapes the engine calls (q4_deltanet, q4_attention, q4_moe, q4_hc_mix: wqkv 8192 x 2048, wqkv_gate 4096 x 2048, the 32-row alpha and beta,
// wk and wv 512 rows, wo and ssm_out 2048 x 4096, the shared expert, the mixers' 260 x 8192 and 8192 x 256). Random BF16 weights (the shapes, not the model, are the point).
//   1. the default layout is the fast one, A r1 sg16 (Q4.10b-a measured 82 to 100 GB/s for it against 66 to 89 for the former default A r2): the name is pinned;
//   2. sk_mv equals the CPU within 1e-5 (check_dense) on every shape;
//   3. the three layouts r1, r2 and r4 give the same result in every bit: the lane mapping over the sub-blocks and the sub-group's reduction fix the summation order of a row, the rows a
//      sub-group takes do not (so the default can change without a changed result);
//   4. batch invariance: sk_mm with 2 to 63 inputs gives every input, in every bit, what sk_mv gives it.
// BF16 weights with a wide exponent range (2^-10 to 2^3, any mantissa): the products and the partial sums of a row then span many binades, so a float sum rounds and depends on the order
// of its additions. The narrow weights of random_weights (2^-7 to 2^-2) leave nearly every sum exact, which no change of summation order would show (two lane-rotation mutants passed on them).
static uint8_t *wide_bf16_weights(int n_in, int rows, unsigned seed) {
    const size_t n = (size_t)n_in * rows;
    uint16_t *w = (uint16_t *)sy_alloc_shared(n * 2);
    if (!w) die("sycl check: weights: %s", sy_error());
    for (size_t i = 0; i < n; i++) w[i] = (uint16_t)((rand_r(&seed) & 1 ? 0x8000 : 0) | ((117 + rand_r(&seed) % 14) << 7) | (rand_r(&seed) & 0x7f));
    return (uint8_t *)w;
}
static int check_bf16_shapes(const bigbufs &bb) {
    int ok = 1;
    const char *name = sk_mv_variant_name(T_BF16, sk_mv_default(T_BF16));
    const int named = !strcmp(name, "A r1 sg16");
    fprintf(stderr, "%-44s default BF16 matvec layout [%s]  %s\n", "bf16 default layout", name, named ? "ok" : "FAIL");
    ok &= named;
    // the other types keep their defaults (Q4.10b-b changed BF16 only): the layouts are pinned by name, so a default moved by mistake fails here
    const struct { uint32_t type; const char *name; } pins[] = {{T_F32, "A r2 sg16"}, {T_Q8_0, "r1 sg32"}, {T_IQ3_S, "r1 sg32"}, {T_IQ4_XS, "r4 sg16"}, {T_Q6_K, "r4 sg16"}, {T_Q4_K, "r4 sg16"}, {T_Q5_K, "r4 sg16"}};
    for (const auto &pin : pins) {
        const char *got = sk_mv_variant_name(pin.type, sk_mv_default(pin.type));
        const int same = !strcmp(got, pin.name);
        fprintf(stderr, "%-44s default %s matvec layout [%s]  %s\n", "other types keep their defaults", type_name(pin.type), got, same ? "ok" : "FAIL");
        ok &= same;
    }
    const struct { const char *what; int n_in, rows; } shapes[] = {
        {"wqkv", 2048, 8192}, {"wqkv_gate", 2048, 4096}, {"alpha/beta", 2048, 32}, {"wk/wv", 2048, 512}, {"ssm_out/wo", 4096, 2048}, {"shared down", 512, 2048},
        {"hc down", 8192, 260}, {"head hc down", 8192, 256}, {"hc up", 256, 8192}, {"odd rows", 2048, 37}};
    const int ns[7] = {2, 3, 8, 17, 32, 48, 63};
    float *y2 = bb.y + (size_t)MAX_N * MAX_ROWS;
    for (const auto &sh : shapes) {
        uint8_t *w = wide_bf16_weights(sh.n_in, sh.rows, (unsigned)(sh.n_in * 7 + sh.rows));
        const size_t row_bytes = gguf_row_bytes(T_BF16, sh.n_in);
        char what[96];
        snprintf(what, sizeof what, "bf16 %s %d x %d", sh.what, sh.rows, sh.n_in);
        ok &= check_dense(bb, what, T_BF16, w, sh.n_in, sh.rows, 1);
        // 3. the layouts agree in every bit
        fill_inputs(bb.x, 1, sh.n_in, (unsigned)(sh.n_in * 13 + sh.rows));
        for (int v = 0; v < sk_mv_variants(T_BF16); v++) {
            for (int r = 0; r < sh.rows; r++) bb.y[r] = y2[r] = NAN;
            sk_mv_variant(T_BF16, 0, w, row_bytes, bb.x, nullptr, nullptr, bb.y, sh.n_in, sh.rows);
            sk_mv_variant(T_BF16, v, w, row_bytes, bb.x, nullptr, nullptr, y2, sh.n_in, sh.rows);
            sk_wait();
            long bad = 0;
            for (int r = 0; r < sh.rows; r++) bad += memcmp(&bb.y[r], &y2[r], 4) != 0;
            fprintf(stderr, "%-44s layout [%s] against [%s]: values differing in any bit %ld  %s\n", what, sk_mv_variant_name(T_BF16, v), sk_mv_variant_name(T_BF16, 0), bad, bad ? "FAIL" : "ok");
            ok &= bad == 0;
        }
        // 4. 2 to 63 inputs against sk_mv, every input
        for (int n : ns) {
            fill_inputs(bb.x, n, sh.n_in, (unsigned)(sh.n_in * 29 + sh.rows + n));
            for (size_t i = 0; i < (size_t)n * sh.rows; i++) bb.y[i] = y2[i] = NAN;
            sk_mm(T_BF16, w, row_bytes, bb.x, nullptr, nullptr, bb.y, sh.n_in, sh.rows, n);
            for (int t = 0; t < n; t++) sk_mv(T_BF16, w, row_bytes, bb.x + (size_t)t * sh.n_in, nullptr, nullptr, y2 + (size_t)t * sh.rows, sh.n_in, sh.rows);
            sk_wait();
            long bad = 0;
            for (size_t i = 0; i < (size_t)n * sh.rows; i++) bad += memcmp(&bb.y[i], &y2[i], 4) != 0;
            fprintf(stderr, "%-44s n=%d  rows differing from sk_mv in any bit %ld  %s\n", what, n, bad, bad ? "FAIL" : "ok");
            ok &= bad == 0;
        }
        sy_free(w);
    }
    return ok;
}

// ---- Q4.10b-d: the BF16 batch kernel on the matrix engines (sk_mm with 64 or more inputs). Every batch configuration (check_dense runs all sk_mm_variants and the sk_mm default) against the CPU
// within 1e-5 on the engine's BF16 shapes at 64, 128 and 512 inputs, and on shapes that are not tile multiples: 37 and 261 rows (the 8-row tiles overlap), 97 and 127 inputs (the 16-input
// blocks are padded), K = 192 and 320 (n_in is a multiple of 64 but not of the kernel's larger steps). The inputs are rounded to BF16 as the CPU rounds them (`quant_input`) by the pack pass,
// the products are exact in FP32 and the sums differ from the CPU's only by their order. The batch-invariance rule below 64 inputs is another path and is not touched (check_bf16_shapes).
static int check_bf16_batch(const bigbufs &bb) {
    int ok = 1;
    // the batch default runs on the matrix engines; the SIMT kernel stays as variant 0 for comparison
    {
        const char *def = sk_mm_variant_name(T_BF16, sk_mm_default(T_BF16)), *old = sk_mm_variant_name(T_BF16, 0);
        const int xmx = !strncmp(def, "xmx", 3) && strncmp(old, "xmx", 3) != 0 && sk_mm_variants(T_BF16) > 1;
        fprintf(stderr, "%-44s batch default [%s], variant 0 [%s], %d configurations  %s\n", "bf16 batch default", def, old, sk_mm_variants(T_BF16), xmx ? "ok" : "FAIL");
        ok &= xmx;
    }
    const struct { const char *what; int n_in, rows; } shapes[] = {
        {"wqkv", 2048, 8192}, {"wqkv_gate", 2048, 4096}, {"ssm_out/wo", 4096, 2048}, {"shared down", 512, 2048}, {"hc down", 8192, 260}, {"hc up", 256, 8192},
        {"37 rows", 2048, 37}, {"261 rows", 2048, 261}, {"K 192", 192, 520}, {"K 320", 320, 100}};
    for (const auto &sh : shapes) {
        uint8_t *w = wide_bf16_weights(sh.n_in, sh.rows, (unsigned)(sh.n_in * 11 + sh.rows));
        for (int n : {64, 97, 127, 128, 512}) {
            if ((size_t)n * sh.rows > (size_t)MAX_N * MAX_ROWS || (size_t)n * sh.n_in > (size_t)MAX_N * 4096) continue;
            if (n == 97 || n == 127) { if (sh.rows > 520) continue; } // the odd input counts on the small shapes only
            char what[96];
            snprintf(what, sizeof what, "bf16 batch %s %d x %d", sh.what, sh.rows, sh.n_in);
            ok &= check_dense(bb, what, T_BF16, w, sh.n_in, sh.rows, n);
        }
        sy_free(w);
    }
    // every token compared (no sampling of the first and last 16): batches of more than 128 inputs on a small and a large shape; a wrong result of one token in the middle fails here
    g_compare_all = true;
    {
        uint8_t *w = wide_bf16_weights(2048, 37, 2048 * 11 + 37);
        for (int n : {256, 512}) ok &= check_dense(bb, "bf16 batch ALL TOKENS 37 x 2048", T_BF16, w, 2048, 37, n);
        sy_free(w);
        w = wide_bf16_weights(256, 8192, 256 * 11 + 8192);
        ok &= check_dense(bb, "bf16 batch ALL TOKENS 8192 x 256", T_BF16, w, 256, 8192, 512);
        sy_free(w);
    }
    g_compare_all = false;
    return ok;
}

// ---- The BF16 path of sk_mm (Q4.10k-a; since KO-BF16-SWITCH W2 the own kernels and the in-house kernel only; SYCL_CHECK_BF16_ONLY=1 runs this with the other BF16 cases).
// The path that sk_mm must take for a BF16 product of n inputs and `rows` rows: sk_mv below SK_MM_MIN_N, the SIMT kernel under 8 rows, else sluice's own kernels (SK_MMPATH_OWN) unless
// SLUICE_BF16_OWN is exactly "0" (mm_pick's BF16 variant is not 0 from SK_MM_MIN_N inputs and 8 rows), and with it "0" the in-house matrix-engine kernel (SK_MMPATH_XMX). switch_on: the case sets
// SLUICE_BF16_OWN=0.
static int expected_bf16_path(int n, int rows, bool switch_on) {
    if (n < SK_MM_MIN_N) return SK_MMPATH_MV;
    if (rows < 8) return SK_MMPATH_SIMT;
    const char *own = getenv("SLUICE_BF16_OWN");
    if (!switch_on && !(own && strcmp(own, "0") == 0)) return SK_MMPATH_OWN;
    return SK_MMPATH_XMX;
}
static const char *path_name(int p) {
    return p == SK_MMPATH_MV ? "sk_mv" : p == SK_MMPATH_SIMT ? "simt" : p == SK_MMPATH_XMX ? "xmx" : p == SK_MMPATH_OWN ? "own" : p == SK_MMPATH_NONE ? "none" : "unknown";
}
// One case: weights w (rows x n_in, BF16), n inputs of unit scale, Y pre-filled with NaN. T1: the default (or, with the switch, the in-house) path against the CPU within 1e-5 and the path counter.
// T2, from SK_MM_MIN_N inputs on the own path and in every case with the switch set (the SIMT shape too, against sk_mm_variant's variant 0 there): the same Y bit for bit as sk_mm_variant with the
// batch default (variant 0 under 8 rows), except on the own path when the configuration that ran (sk_bf16_own_last) is split-K:
// there within the test's 1e-5 of the largest value of sk_mm_variant's result. With the switch set, sk_mm's in-house path is sk_mm_variant with mm_pick's variant, so there T2 holds by construction
// when the path is right: it guards the path decision (that SLUICE_BF16_OWN=0 runs the batch default and nothing else, which a split-K own configuration would break) next to the path counter.
// On the own path the configuration that ran must be one of sk_bf16_own_variants() and the one the pick names. The caller's SLUICE_BF16_OWN is restored after the call.
static int bf16_path_case(const char *what, const uint8_t *w, int n_in, int rows, int n, bool switch_on, bool all_tokens) {
    const size_t row_bytes = gguf_row_bytes(T_BF16, n_in);
    float *x = (float *)sy_alloc_shared((size_t)n * n_in * 4), *y = (float *)sy_alloc_shared((size_t)n * rows * 4), *y2 = (float *)sy_alloc_shared((size_t)n * rows * 4);
    if (!x || !y || !y2) die("sycl check: bf16 path case %s: %s", what, sy_error());
    fill_inputs(x, n, n_in, (unsigned)(n_in * 31 + rows + n));
    const size_t qb = quant_input_bytes(T_BF16, n_in);
    uint8_t *cq = (uint8_t *)aligned_alloc(64, ((qb * (size_t)n) + 63) & ~(size_t)63);
    for (int t = 0; t < n; t++) quant_input(T_BF16, x + (size_t)t * n_in, cq + (size_t)t * qb, n_in);
    quant_dot_fn dot = quant_dot_for(T_BF16);
    g_compare_all = all_tokens;
    std::vector<double> ref((size_t)n * rows, 0.0);
    for (int t = 0; t < n; t++)
        if (compared(t, n))
            for (int r = 0; r < rows; r++) ref[(size_t)t * rows + r] = dot(n_in, w + (size_t)r * row_bytes, cq + (size_t)t * qb);
    for (size_t i = 0; i < (size_t)n * rows; i++) y[i] = NAN;
    const char *user_own = getenv("SLUICE_BF16_OWN");
    const std::string user_own_val = user_own ? user_own : "";
    if (switch_on) setenv("SLUICE_BF16_OWN", "0", 1);
    sk_mm(T_BF16, w, row_bytes, x, nullptr, nullptr, y, n_in, rows, n);
    sk_wait();
    if (user_own) setenv("SLUICE_BF16_OWN", user_own_val.c_str(), 1);
    else unsetenv("SLUICE_BF16_OWN");
    const int path = sk_mm_bf16_last(), want = expected_bf16_path(n, rows, switch_on);
    // KO-BF16-TUNE K0: on the own path, the configuration that this sk_mm call ran (read before anything else runs; never read off the own path)
    const int own_last = want == SK_MMPATH_OWN ? sk_bf16_own_last() : -1;
    check_diff d = {0, 0};
    compare_rows(ref.data(), y, n, rows, &d);
    char nm[220];
    snprintf(nm, sizeof nm, "%s%s [%s]", what, switch_on ? " OWN=0" : "", path_name(path));
    int ok = report(nm, n, d, 0);
    if (path != want) {
        fprintf(stderr, "%-44s n=%d  path %s, expected %s  FAIL\n", nm, n, path_name(path), path_name(want));
        ok = 0;
    }
    if (want == SK_MMPATH_OWN && (own_last < 0 || own_last >= sk_bf16_own_variants())) {
        fprintf(stderr, "%-44s n=%d  %d x %d: sk_bf16_own_last() = %d, not a configuration of the own path (0 to %d)  FAIL\n", nm, n, rows, n_in, own_last, sk_bf16_own_variants() - 1);
        ok = 0;
    }
    // K0: on the own path, what ran is what the pick names (a wrong or stale configuration fails here instead of being judged by the rule of another one; the rule below still follows what ran)
    if (want == SK_MMPATH_OWN && own_last != sk_bf16_own_pick(rows, n_in)) {
        fprintf(stderr, "%-44s n=%d  %d x %d: sk_mm ran configuration %d, the pick names %d  FAIL\n", nm, n, rows, n_in, own_last, sk_bf16_own_pick(rows, n_in));
        ok = 0;
    }
    if ((switch_on || want == SK_MMPATH_OWN) && n >= SK_MM_MIN_N) { // T2: bit-identical to sk_mm_variant (batch default), except a split-K pick of the own path: within the test's 1e-5 (below)
        for (size_t i = 0; i < (size_t)n * rows; i++) y2[i] = NAN;
        sk_mm_variant(T_BF16, rows >= 8 ? sk_mm_default(T_BF16) : 0, w, row_bytes, x, nullptr, nullptr, y2, n_in, rows, n);
        sk_wait();
        // KO-BF16: on the own path, a split-K configuration adds its partial sums in another order: within the kernel tolerance of sk_mm_variant (report's 1e-5 of the largest value, every
        // token), not bit for bit. Every other configuration of the own path, and every other path, stays bit for bit. Which configuration ran is what sk_bf16_own_last() said after the sk_mm
        // call (KO-BF16-TUNE K0), not what sk_bf16_own_pick says: a pick that differs from what ran cannot hide behind it.
        const bool split = want == SK_MMPATH_OWN && own_last >= 0 && own_last < sk_bf16_own_variants() && strncmp(sk_bf16_own_variant_name(own_last), "splitk", 6) == 0;
        if (split) {
            std::vector<double> ref2((size_t)n * rows);
            for (size_t i = 0; i < (size_t)n * rows; i++) ref2[i] = y2[i];
            check_diff d2 = {0, 0};
            g_compare_all = true;
            compare_rows(ref2.data(), y, n, rows, &d2);
            g_compare_all = all_tokens;
            char nm2[260];
            snprintf(nm2, sizeof nm2, "%s split-K against sk_mm_variant (batch default)", nm);
            ok &= report(nm2, n, d2, 0);
        } else {
            const long bad = memcmp(y, y2, (size_t)n * rows * 4) != 0 ? 1 : 0;
            fprintf(stderr, "%-44s n=%d  bits differing from sk_mm_variant (batch default): %s  %s\n", nm, n, bad ? "yes" : "none", bad ? "FAIL" : "ok");
            ok &= bad == 0;
        }
    }
    g_compare_all = false;
    free(cq);
    sy_free(x);
    sy_free(y);
    sy_free(y2);
    return ok;
}

static int check_bf16_path(const bigbufs &) {
    int ok = 1;
    const struct { const char *what; int n_in, rows; } shapes[] = {
        {"wqkv", 2048, 8192}, {"wqkv_gate", 2048, 4096}, {"ssm_out/wo", 4096, 2048}, {"alpha/beta", 2048, 32}, {"wk/wv", 2048, 512}, {"hc down", 8192, 260}, {"hc up", 256, 8192},
        {"shared down", 512, 2048}, {"37 rows", 2048, 37}, {"261 rows", 2048, 261}, {"K 192", 192, 520}, {"K 320", 320, 100}, {"4 rows", 2048, 4}};
    for (const auto &sh : shapes) {
        uint8_t *w = wide_bf16_weights(sh.n_in, sh.rows, (unsigned)(sh.n_in * 13 + sh.rows));
        char what[96];
        snprintf(what, sizeof what, "bf16 %s %d x %d", sh.what, sh.rows, sh.n_in);
        for (int n : {SK_MM_MIN_N - 1, 64, 100, 512, 1313, 1314, 2048}) { // just below SK_MM_MIN_N, then 64 and 100 and the engine's batch sizes
            if (sh.rows == 4 && n > 512) continue; // the SIMT kernel: slow, and not an engine shape
            ok &= bf16_path_case(what, w, sh.n_in, sh.rows, n, false, false);
            ok &= bf16_path_case(what, w, sh.n_in, sh.rows, n, true, false); // the same cases with the switch set (SLUICE_BF16_OWN=0, the in-house kernel; env read per call)
        }
        sy_free(w);
    }
    // T3 own (KO-BF16-TUNE K2): the rounding of the own path's E5 (sk_bf16_round_into, the pack's own rounding, src/sycl/kernels_pack.cpp) equals the CPU's f32_to_bf16 bit for bit on 25 edge patterns
    // (ties to even in both directions, values that round up into the next binade, the largest finite value, denormals, infinities, the NaNs: ggml's rule) and random bits (65,536 values, 1,024
    // inputs of 64). It runs in every SYCL build.
    {
        std::vector<uint32_t> bits = {0x3f808000u, 0x3f818000u, 0x3f808001u, 0x3f817fffu, 0xbf808000u, 0xbf818000u, 0x3fff8000u, 0x3fffffffu, 0x7f7f8000u, 0x7f7fffffu, 0xff7fffffu, 0x00000001u, 0x00008000u, 0x00018000u,
                                      0x007fffffu, 0x80008000u, 0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0x7f800001u, 0xffffffffu, 0xff800001u, 0x7fbfffffu};
        unsigned seed = 99;
        while (bits.size() < 65536) bits.push_back((uint32_t)rand_r(&seed) ^ ((uint32_t)rand_r(&seed) << 16));
        const size_t cnt = bits.size();
        float *x = (float *)sy_alloc_shared(cnt * 4);
        uint16_t *out = (uint16_t *)sy_alloc_shared(cnt * 2);
        memcpy(x, bits.data(), cnt * 4);
        for (size_t i = 0; i < cnt; i++) out[i] = 0x5a5a;
        sk_bf16_round_into(x, 64, (int)(cnt / 64), out);
        sk_wait();
        std::vector<uint16_t> cpu(cnt);
        quant_input(T_BF16, x, cpu.data(), (int)cnt);
        long bad = 0;
        for (size_t i = 0; i < cnt; i++) {
            if (out[i] != cpu[i]) {
                if (bad < 4) fprintf(stderr, "  T3 own: %08x -> device %04x, cpu %04x\n", bits[i], out[i], cpu[i]);
                bad++;
            }
        }
        fprintf(stderr, "%-44s %zu values (edge cases and random bits), device rounding differing from the CPU's: %ld  %s\n", "own T3 rounding (sk_bf16_round_into)", cnt, bad, bad ? "FAIL" : "ok");
        ok &= bad == 0;
        sy_free(x);
        sy_free(out);
    }
    // T4: two identical sk_mm calls on the default path give identical bits (the own kernels' path unless SLUICE_BF16_OWN=0, then the in-house kernel's; the line names the path that ran)
    {
        uint8_t *w = wide_bf16_weights(2048, 8192, 2048 * 17 + 8192);
        const int n = 1314;
        float *x = (float *)sy_alloc_shared((size_t)n * 2048 * 4), *ya = (float *)sy_alloc_shared((size_t)n * 8192 * 4), *yb = (float *)sy_alloc_shared((size_t)n * 8192 * 4);
        fill_inputs(x, n, 2048, 4242);
        for (size_t i = 0; i < (size_t)n * 8192; i++) ya[i] = yb[i] = NAN;
        sk_mm(T_BF16, w, gguf_row_bytes(T_BF16, 2048), x, nullptr, nullptr, ya, 2048, 8192, n);
        sk_mm(T_BF16, w, gguf_row_bytes(T_BF16, 2048), x, nullptr, nullptr, yb, 2048, 8192, n);
        sk_wait();
        const bool same = memcmp(ya, yb, (size_t)n * 8192 * 4) == 0;
        fprintf(stderr, "%-44s 8192 x 2048 at %d: two identical calls (path %s) give the same bits: %s  %s\n", "T4 determinism (default path)", n, path_name(sk_mm_bf16_last()), same ? "yes" : "no", same ? "ok" : "FAIL");
        ok &= same;
        sy_free(x);
        sy_free(ya);
        sy_free(yb);
        sy_free(w);
    }
    // every token compared: a dropped tail or a wrong ldc fails here
    {
        uint8_t *w = wide_bf16_weights(8192, 260, 8192 * 13 + 260);
        ok &= bf16_path_case("bf16 ALL TOKENS 260 x 8192", w, 8192, 260, 1313, false, true);
        sy_free(w);
        w = wide_bf16_weights(2048, 37, 2048 * 13 + 37);
        ok &= bf16_path_case("bf16 ALL TOKENS 37 x 2048", w, 2048, 37, 2048, false, true);
        sy_free(w);
    }
    return ok;
}

// ---- E5.10 scout (SYCL_CHECK_E510_SCOUT=1, timing only): why do the decode's routed-expert kernels read below the bus rate? One decode's gate+up (sk_mm_experts2, 8 members of 8
// experts, planar IQ3_S) and down (sk_mm_experts, IQ4_XS) on copies of real slots, 37 layers (IQ3_S gate/up, IQ4_XS down), each matrix its own allocation (scattered, as the slots are):
//   warm    the same layer again and again (what the Y5d timing does: the weights stay in the GPU's caches)
//   cycle   layer after layer, the weights of 37 layers (about 400 MB) between two uses of one: cold caches, as in a generated token
// and the dense reference at the same bytes and the same shape of chain: sk_mv on slices of the Q6_K output matrix (a different 7 MB slice every call), plus its size curve, and an
// almost empty sk_mv for the cost of a launch in a chain.
static void scout_e510(model *m, const bigbufs &bb) {
    const int D = m->n_embd, F = m->n_ff;
    std::vector<int> ls;
    for (int il = 0; il < m->n_layer; il++)
        if (m->layers[il].type_gate == T_IQ3_S && m->layers[il].type_up == T_IQ3_S && m->layers[il].type_down == T_IQ4_XS) ls.push_back(il);
    const size_t rb_g = gguf_row_bytes(T_IQ3_S, D), rb_d = gguf_row_bytes(T_IQ4_XS, F), mat_g = rb_g * (size_t)F, mat_d = rb_d * (size_t)D;
    const int ne = 8, nl = (int)ls.size();
    std::vector<std::vector<const void *>> tg(nl), tu(nl), td(nl);
    for (int k = 0; k < nl; k++) {
        const int il = ls[(size_t)k];
        expert_cache *cache = m->caches[m->layer_cache[il]];
        int ids[8];
        for (int g = 0; g < ne; g++) ids[g] = (7 + g * 29 + il * 11) % 256;
        std::sort(ids, ids + 8);
        std::vector<expert_ptrs> ptr((size_t)ne);
        ec_acquire(cache, m->layer_local[il], ids, ne, 0, ptr.data());
        for (int g = 0; g < ne; g++) {
            uint8_t *a = (uint8_t *)sy_alloc_shared(mat_g), *b = (uint8_t *)sy_alloc_shared(mat_g), *c = (uint8_t *)sy_alloc_shared(mat_d);
            if (!a || !b || !c) die("scout: alloc: %s", sy_error());
            memcpy(a, ptr[(size_t)g].gate, mat_g);
            memcpy(b, ptr[(size_t)g].up, mat_g);
            memcpy(c, ptr[(size_t)g].down, mat_d);
            sk_iq3s_repack(a, (size_t)F, (uint32_t)D);
            sk_iq3s_repack(b, (size_t)F, (uint32_t)D);
            tg[(size_t)k].push_back(a);
            tu[(size_t)k].push_back(b);
            td[(size_t)k].push_back(c);
        }
        ec_release(cache);
    }
    int start[9];
    for (int g = 0; g <= ne; g++) start[g] = g;
    for (int mb = 0; mb < ne; mb++) bb.in_idx[mb] = bb.out_idx[mb] = (uint32_t)mb, bb.in_idx[1024 + mb] = (uint32_t)mb;
    const uint32_t n_tiles = build_tiles(bb.tiles, start, ne, SK_TILE);
    fill_inputs(bb.x, ne, D, 5);
    quant_batch(T_IQ3_S, bb, 1, D);
    // all 8 members read the same quantized input row 0 for gate/up (a decode has one token); down has one input row a member
    for (int mb = 0; mb < ne; mb++) bb.in_idx[mb] = 0;
    std::vector<const void *> table(3 * (size_t)ne);
    float *y0 = bb.y, *y1 = bb.y + (size_t)ne * F, *y2 = bb.y + 2 * (size_t)ne * F;
    auto set_layer = [&](int k) {
        for (int g = 0; g < ne; g++) { bb.table[g] = tg[(size_t)k][(size_t)g]; bb.table[ne + g] = tu[(size_t)k][(size_t)g]; bb.table[2 * ne + g] = td[(size_t)k][(size_t)g]; }
    };
    // the tables must stay valid while calls are queued: one table per layer
    std::vector<std::vector<const void *>> tabs((size_t)nl, std::vector<const void *>(3 * (size_t)ne));
    (void)tabs;
    const double mb_gu = (double)ne * 2 * static_cast<double>(mat_g), mb_dn = (double)ne * static_cast<double>(mat_d);
    // The calls take their table at launch: build it once for every layer in shared memory.
    const void **tabs_dev = (const void **)sy_alloc_shared((size_t)nl * 3 * (size_t)ne * sizeof(void *));
    for (int k = 0; k < nl; k++) {
        for (int g = 0; g < ne; g++) {
            tabs_dev[(size_t)k * 3 * ne + g] = tg[(size_t)k][(size_t)g];
            tabs_dev[(size_t)k * 3 * ne + ne + g] = tu[(size_t)k][(size_t)g];
            tabs_dev[(size_t)k * 3 * ne + 2 * ne + g] = td[(size_t)k][(size_t)g];
        }
    }
    (void)set_layer;
    std::function<void(int, int)> meta_fwd = [](int, int) {};
    auto gu = [&](int k) { meta_fwd(k, 0); const void **t = tabs_dev + (size_t)k * 3 * ne; sk_mm_experts2(T_IQ3_S | SK_PLANAR, T_IQ3_S | SK_PLANAR, t, t + ne, bb.tiles, (int)n_tiles, bb.in_idx, bb.out_idx, rb_g, rb_g, nullptr, bb.q, bb.d, y0, y1, D, F, F); };
    // down: quantize an F-wide input row a member (IQ4_XS: Q8_K input)
    fill_inputs(bb.x, ne, F, 9);
    quant_batch(T_IQ4_XS, bb, ne, F);
    int8_t *qd = bb.q;
    (void)qd;
    auto dn = [&](int k) { meta_fwd(k, 1); const void **t = tabs_dev + (size_t)k * 3 * ne + 2 * ne; sk_mm_experts(T_IQ4_XS, t, bb.tiles, (int)n_tiles, bb.in_idx + 1024, bb.out_idx, rb_d, nullptr, bb.q, bb.d, y2, F, D, D); };
    auto per_call = [&](auto &&call, bool cycle, int reps) {
        for (int i = 0; i < nl; i++) call(cycle ? i : 0);
        sk_wait();
        double best = 1e9;
        for (int r = 0; r < 5; r++) {
            const double t0 = now_sec();
            for (int i = 0; i < reps; i++) call(cycle ? i % nl : 0);
            sk_wait();
            best = std::min(best, (now_sec() - t0) / reps * 1e6);
        }
        return best;
    };
    const int reps = nl * 3;
    // The decode writes the tiles, the pointer table and the row indices on the CPU right before every launch. SCOUT_META=1 does the same here (the same values, written again before each call),
    // SCOUT_META=2 also flushes those lines from the CPU cache (clflush + sfence): does the GPU's first read of lines that are modified in the CPU cache cost time?
    static const int meta_mode = getenv("SCOUT_META") ? atoi(getenv("SCOUT_META")) : 0;
    auto meta = [&](int k, int which) { // which 0: gate+up, 1: down
        if (!meta_mode) return;
        const void **t = tabs_dev + (size_t)k * 3 * ne;
        volatile uint32_t *tl = (volatile uint32_t *)bb.tiles;
        for (uint32_t i = 0; i < n_tiles * 4; i++) tl[i] = tl[i];
        for (int mb = 0; mb < ne; mb++) { ((volatile uint32_t *)bb.in_idx)[mb] = which ? (uint32_t)mb : 0u; ((volatile uint32_t *)bb.out_idx)[mb] = (uint32_t)mb; ((volatile uint32_t *)bb.in_idx)[1024 + mb] = (uint32_t)mb; }
        for (int i = 0; i < 3 * ne; i++) ((volatile const void **)t)[i] = t[i];
        if (meta_mode == 2) {
            for (uint32_t i = 0; i < n_tiles * 4; i += 16) _mm_clflush((const void *)(bb.tiles + i));
            _mm_clflush(bb.in_idx); _mm_clflush(bb.in_idx + 1024); _mm_clflush(bb.out_idx);
            for (int i = 0; i < 3 * ne; i += 8) _mm_clflush(t + i);
            _mm_sfence();
        }
    };
    meta_fwd = meta;
    const double gu_w = per_call(gu, false, reps), gu_c = per_call(gu, true, reps);
    const double dn_w = per_call(dn, false, reps), dn_c = per_call(dn, true, reps);
    fprintf(stderr, "SCOUT gate+up (%.2f MB a call, planar IQ3_S): warm %.1f us (%.1f GB/s), cycle over %d layers %.1f us (%.1f GB/s)\n", mb_gu / 1e6, gu_w, mb_gu / gu_w * 1e-3, nl, gu_c, mb_gu / gu_c * 1e-3);
    fprintf(stderr, "SCOUT down (%.2f MB a call, IQ4_XS): warm %.1f us (%.1f GB/s), cycle %.1f us (%.1f GB/s)\n", mb_dn / 1e6, dn_w, mb_dn / dn_w * 1e-3, dn_c, mb_dn / dn_c * 1e-3);
    // the same bytes laid out differently: (a) one allocation a layer (the 8 experts' gate, up and down together), (b) one slab for all layers
    for (int layout = 0; layout < 2; layout++) {
        const size_t per_layer = (size_t)ne * (2 * mat_g + mat_d);
        uint8_t *slab = (uint8_t *)sy_alloc_shared(layout ? per_layer * (size_t)nl : per_layer);
        std::vector<uint8_t *> base((size_t)nl);
        if (!layout) {
            std::vector<uint8_t *> own((size_t)nl);
            for (int k = 0; k < nl; k++) own[(size_t)k] = (uint8_t *)sy_alloc_shared(per_layer);
            base = own;
        } else {
            for (int k = 0; k < nl; k++) base[(size_t)k] = slab + (size_t)k * per_layer;
        }
        const void **t2 = (const void **)sy_alloc_shared((size_t)nl * 3 * (size_t)ne * sizeof(void *));
        for (int k = 0; k < nl; k++) {
            uint8_t *p = base[(size_t)k];
            for (int g = 0; g < ne; g++) {
                memcpy(p, tg[(size_t)k][(size_t)g], mat_g); t2[(size_t)k * 3 * ne + g] = p; p += mat_g;
                memcpy(p, tu[(size_t)k][(size_t)g], mat_g); t2[(size_t)k * 3 * ne + ne + g] = p; p += mat_g;
                memcpy(p, td[(size_t)k][(size_t)g], mat_d); t2[(size_t)k * 3 * ne + 2 * ne + g] = p; p += mat_d;
            }
        }
        auto gu2 = [&](int k) { const void **t = t2 + (size_t)k * 3 * ne; sk_mm_experts2(T_IQ3_S | SK_PLANAR, T_IQ3_S | SK_PLANAR, t, t + ne, bb.tiles, (int)n_tiles, bb.in_idx, bb.out_idx, rb_g, rb_g, nullptr, bb.q, bb.d, y0, y1, D, F, F); };
        auto dn2 = [&](int k) { const void **t = t2 + (size_t)k * 3 * ne + 2 * ne; sk_mm_experts(T_IQ4_XS, t, bb.tiles, (int)n_tiles, bb.in_idx + 1024, bb.out_idx, rb_d, nullptr, bb.q, bb.d, y2, F, D, D); };
        fill_inputs(bb.x, ne, F, 9);
        quant_batch(T_IQ4_XS, bb, ne, F);
        const double g2 = per_call(gu2, true, reps), d2 = per_call(dn2, true, reps);
        fprintf(stderr, "SCOUT layout %s, cycle: gate+up %.1f us (%.1f GB/s), down %.1f us (%.1f GB/s)\n", layout ? "one slab for all layers" : "one allocation a layer", g2, mb_gu / g2 * 1e-3, d2, mb_dn / d2 * 1e-3);
    }
    // what a lane-strided dense kernel (sk_mv, whose sum order is not the experts') reaches on the same bytes: the 8 down matrices of a layer laid out as one IQ4_XS matrix of 8 x 2048 rows
    {
        std::vector<uint8_t *> dn_slab((size_t)nl);
        for (int k = 0; k < nl; k++) {
            dn_slab[(size_t)k] = (uint8_t *)sy_alloc_shared((size_t)ne * mat_d);
            for (int g = 0; g < ne; g++) memcpy(dn_slab[(size_t)k] + (size_t)g * mat_d, td[(size_t)k][(size_t)g], mat_d);
        }
        fill_inputs(bb.x, 1, F, 11);
        quant_batch(T_IQ4_XS, bb, 1, F);
        auto call = [&](int k) { sk_mv(T_IQ4_XS, dn_slab[(size_t)k], rb_d, nullptr, bb.q, bb.d, bb.y, F, ne * D); };
        const double us = per_call(call, true, reps);
        fprintf(stderr, "SCOUT sk_mv IQ4_XS on the 8 down matrices as one matrix (%.2f MB a call): cycle %.1f us (%.1f GB/s)\n", mb_dn / 1e6, us, mb_dn / us * 1e-3);
    }
    // the size curve of the expert kernels: 2, 4, 8, 16, 32 members (experts of consecutive layers), cycling the start layer: a fixed cost a launch or a tail would show as a rate that rises with the size
    for (int members : {2, 4, 8, 16, 32}) {
        std::vector<const void *> tgu(2 * (size_t)members), tdn((size_t)members);
        std::vector<std::vector<const void *>> per_start((size_t)nl);
        const void **dev = (const void **)sy_alloc_shared((size_t)nl * 3 * (size_t)members * sizeof(void *));
        for (int k = 0; k < nl; k++)
            for (int g = 0; g < members; g++) {
                const int kk = (k + g / 8) % nl;
                dev[(size_t)k * 3 * members + g] = tg[(size_t)kk][(size_t)(g % 8)];
                dev[(size_t)k * 3 * members + members + g] = tu[(size_t)kk][(size_t)(g % 8)];
                dev[(size_t)k * 3 * members + 2 * members + g] = td[(size_t)kk][(size_t)(g % 8)];
            }
        int st[40];
        for (int g = 0; g <= members; g++) st[g] = g;
        uint32_t *tiles2 = bb.tiles;
        const uint32_t nt2 = build_tiles(tiles2, st, members, SK_TILE);
        for (int mb = 0; mb < members; mb++) { bb.in_idx[mb] = 0; bb.out_idx[mb] = (uint32_t)mb; bb.in_idx[1024 + mb] = (uint32_t)mb; }
        float *ya = bb.y, *yb = bb.y + (size_t)members * F, *yc = bb.y + 2 * (size_t)members * F;
        fill_inputs(bb.x, 1, D, 5);
        quant_batch(T_IQ3_S, bb, 1, D);
        auto g3 = [&](int k) { const void **t = dev + (size_t)k * 3 * members; sk_mm_experts2(T_IQ3_S | SK_PLANAR, T_IQ3_S | SK_PLANAR, t, t + members, tiles2, (int)nt2, bb.in_idx, bb.out_idx, rb_g, rb_g, nullptr, bb.q, bb.d, ya, yb, D, F, F); };
        const double tg3 = per_call(g3, true, reps);
        fill_inputs(bb.x, members, F, 9);
        quant_batch(T_IQ4_XS, bb, members, F);
        auto d3 = [&](int k) { const void **t = dev + (size_t)k * 3 * members + 2 * members; sk_mm_experts(T_IQ4_XS, t, tiles2, (int)nt2, bb.in_idx + 1024, bb.out_idx, rb_d, nullptr, bb.q, bb.d, yc, F, D, D); };
        const double td3 = per_call(d3, true, reps);
        const double bg = (double)members * 2 * static_cast<double>(mat_g), bd = (double)members * static_cast<double>(mat_d);
        fprintf(stderr, "SCOUT members %2d: gate+up %.2f MB %.1f us (%.1f GB/s), down %.2f MB %.1f us (%.1f GB/s)\n", members, bg / 1e6, tg3, bg / tg3 * 1e-3, bd / 1e6, td3, bd / td3 * 1e-3);
    }
    const int total_rows = m->output.n_out;
    // the cold-read ceiling at the sizes of one decode launch: sk_mv on slices of the output matrix read as F32 rows (a plain read and a multiply-add) and as Q8_0 rows (the type of the
    // dense layers of E5.8), a different slice each call; the bytes are the same as the gate+up (7.21 MB) and down (4.46 MB) launches and a large one
    for (int t = 0; t < 2; t++) {
        const uint32_t ty = t ? T_Q8_0 : T_F32;
        const size_t rb = gguf_row_bytes(ty, D);
        fill_inputs(bb.x, 1, D, 3);
        quant_batch(ty, bb, 1, D);
        for (double mbytes : {1.8, 4.46, 7.21, 14.4, 28.8, 115.0}) {
            const int rows = (int)(mbytes * 1e6 / (double)rb);
            const size_t span = (size_t)rows * rb;
            const size_t nslices = std::max<size_t>(1, (size_t)total_rows * gguf_row_bytes(T_Q6_K, D) / span);
            auto call = [&](int k) { sk_mv(ty, (const uint8_t *)m->output.data + (size_t)(k % (int)std::min<size_t>(nslices, 4096)) * span, rb, ty == T_F32 ? bb.x : nullptr, ty == T_F32 ? nullptr : bb.q, ty == T_F32 ? nullptr : bb.d, bb.y, D, rows); };
            const double us = per_call(call, true, 60);
            fprintf(stderr, "SCOUT cold read %s sk_mv %6d rows (%7.2f MB a call, a different slice each call): %.1f us (%.1f GB/s)\n", t ? "Q8_0" : "F32 ", rows, (double)span / 1e6, us, (double)span / us * 1e-3);
        }
    }
    // control: the same dense F32 read kernel on memory from sy_alloc_shared (what the copies above live in), 430 MB cycled, against the model's own matrix above
    {
        const size_t span_total = (size_t)430 << 20;
        uint8_t *mem = (uint8_t *)sy_alloc_shared(span_total);
        if (!mem) die("scout: alloc: %s", sy_error());
        memset(mem, 0x3c, span_total);
        const size_t rb = gguf_row_bytes(T_F32, D);
        fill_inputs(bb.x, 1, D, 3);
        for (double mbytes : {4.46, 7.21, 28.8}) {
            const int rows = (int)(mbytes * 1e6 / (double)rb);
            const size_t span = (size_t)rows * rb;
            const int nslices = (int)(span_total / span);
            auto call = [&](int k) { sk_mv(T_F32, mem + (size_t)(k % nslices) * span, rb, bb.x, nullptr, nullptr, bb.y, D, rows); };
            const double us = per_call(call, true, 60);
            fprintf(stderr, "SCOUT control F32 on sy_alloc_shared memory %6d rows (%7.2f MB a call): %.1f us (%.1f GB/s)\n", rows, (double)span / 1e6, us, (double)span / us * 1e-3);
        }
    }
    // dense reference: Q6_K output matrix, n_in = 2048
    const size_t rb_o = gguf_row_bytes(T_Q6_K, D);
    fill_inputs(bb.x, 1, D, 3);
    quant_batch(T_Q6_K, bb, 1, D);
    for (int rows : {1, 64, 512, 2048, 4300, 8192, 16384, 65536, 131072}) {
        const double bytes = (double)rows * static_cast<double>(rb_o);
        auto call = [&](int k) {
            const int slices = std::max(1, total_rows / rows);
            const size_t off = (size_t)(k % slices) * (size_t)rows * rb_o;
            sk_mv(T_Q6_K, (const uint8_t *)m->output.data + off, rb_o, nullptr, bb.q, bb.d, bb.y, D, rows);
        };
        const double t = per_call(call, true, 60);
        fprintf(stderr, "SCOUT dense Q6_K sk_mv %6d rows (%7.2f MB a call, a different slice each call): %.1f us (%.1f GB/s)\n", rows, bytes / 1e6, t, bytes / t * 1e-3);
    }
}


// ---- E5.11 scout (SYCL_CHECK_E511_SCOUT=1, timing only): what the router step of a decode costs. The step of a_tail (gpu_sycl.cpp): the router matrix-vector (F32 2048 x 256, 2 MiB), the two input
// quantizations of the post-normed hidden state (Q8_K for the routed experts' type, Q8_0 for the shared expert), the shared-expert gate (F32, one row) and sk_route (softmax, top 8). Each kernel
// alone, then the group in sequence, on the weights of 40 layers (cold: layer after layer, 80 MiB of router matrices between two uses of one) and warm (one layer again and again), against a
// dense F32 sk_mv of the same bytes. SYCL_CHECK_TIME is not needed.
static void scout_e511(model *m, const bigbufs &bb) {
    const int D = m->n_embd, E = m->n_expert, nl = m->n_layer;
    uint32_t *ids = (uint32_t *)sy_alloc_shared((size_t)8 * 4 * 8);
    float *wts = (float *)sy_alloc_shared((size_t)8 * 4 * 8);
    float *logits = bb.y, *shg = bb.y + 4096;
    fill_inputs(bb.x, 1, D, 3);
    const size_t rb = gguf_row_bytes(T_F32, D);
    const int8_t *q8k = bb.q;
    (void)q8k;
    int8_t *q0 = bb.q + 65536;
    float *d0 = bb.d + 65536;
    auto router = [&](int k) { const layer *l = &m->layers[k % nl]; sk_mm(T_F32, l->gate_inp.data, rb, bb.x, nullptr, nullptr, logits, D, E, 1); };
    auto quantk = [&](int) { sk_quant_q8_k(bb.x, bb.q, bb.d, D); };
    auto quant0 = [&](int) { sk_quant_q8_0(bb.x, q0, d0, D); };
    auto shexp = [&](int k) { const layer *l = &m->layers[k % nl]; sk_mm(T_F32, l->gate_inp_shexp.data, rb, bb.x, nullptr, nullptr, shg, D, 1, 1); };
    auto route = [&](int) { sk_route(logits, ids, wts, 1, E); };
    auto group = [&](int k) { router(k); quantk(k); quant0(k); shexp(k); route(k); };
    auto per_call = [&](auto &&call, bool cycle, int reps) {
        for (int i = 0; i < nl; i++) call(cycle ? i : 0);
        sk_wait();
        double best = 1e9;
        for (int r = 0; r < 7; r++) {
            const double t0 = now_sec();
            for (int i = 0; i < reps; i++) call(cycle ? i % nl : 0);
            sk_wait();
            best = std::min(best, (now_sec() - t0) / reps * 1e6);
        }
        return best;
    };
    const int reps = nl * 4;
    const double bytes = (double)D * E * 4;
    struct { const char *name; double us_c, us_w; } r[] = {
        {"router mm F32 2048x256 (2.10 MB)", per_call(router, true, reps), per_call(router, false, reps)},
        {"quant Q8_K (2048 values)", per_call(quantk, true, reps), per_call(quantk, false, reps)},
        {"quant Q8_0 (2048 values)", per_call(quant0, true, reps), per_call(quant0, false, reps)},
        {"shared expert gate mm F32 1 row", per_call(shexp, true, reps), per_call(shexp, false, reps)},
        {"sk_route (softmax, top 8)", per_call(route, true, reps), per_call(route, false, reps)},
        {"the 5 in sequence (one layer's step)", per_call(group, true, reps), per_call(group, false, reps)},
    };
    for (auto &x : r) fprintf(stderr, "SCOUT11 %-40s cold %6.1f us, warm %6.1f us\n", x.name, x.us_c, x.us_w);
    fprintf(stderr, "SCOUT11 router bytes %.2f MB: cold %.1f GB/s, warm %.1f GB/s\n", bytes / 1e6, bytes / r[0].us_c * 1e-3, bytes / r[0].us_w * 1e-3);
    // the dense reference: F32 sk_mv on slices of the output matrix (a different 2.10 MB slice each call), the cold read floor at this size
    {
        const int rows = 256;
        const size_t span = (size_t)rows * rb, total = (size_t)m->output.n_out * gguf_row_bytes(T_Q6_K, D);
        const size_t n_sl = std::min<size_t>(total / span, 4096);
        auto dense = [&](int k) { sk_mv(T_F32, (const uint8_t *)m->output.data + (size_t)(k % (int)n_sl) * span, rb, bb.x, nullptr, nullptr, logits, D, rows); };
        const double c = per_call(dense, true, reps);
        fprintf(stderr, "SCOUT11 dense F32 sk_mv, same bytes, cold: %.1f us (%.1f GB/s)\n", c, bytes / c * 1e-3);
    }
    // 40 layers of the group: per token
    fprintf(stderr, "SCOUT11 per token (40 layers): router mm %.2f ms, the 5 kernels %.2f ms, cold\n", r[0].us_c * 40 / 1000, r[5].us_c * 40 / 1000);
}

static int check_y5d(model *m, const bigbufs &bb) {
    int ok = 1;
    for (int il : {0, 34, 39})
        for (int n_tok = 1; n_tok <= 3; n_tok++) ok &= check_y5d_layer(m, bb, il, n_tok, (unsigned)(il * 17 + n_tok), true);
    // control: an 8-token batch (about 50 experts, more than SK_EXP_MV_TILES tiles) keeps the joint_matrix kernels and gives the same bits
    ok &= check_y5d_layer(m, bb, 0, 8, 777, false, 256);
    // control: an expert with 70 members (two tiles) takes the batch kernels
    {
        const int il = 0;
        const layer *l = &m->layers[il];
        const int D = m->n_embd, F = m->n_ff, e = 41;
        expert_cache *cache = m->caches[m->layer_cache[il]];
        expert_ptrs ptr;
        ec_acquire(cache, m->layer_local[il], &e, 1, 0, &ptr);
        bb.table[0] = ptr.gate;
        const int start[2] = {0, 70};
        fill_inputs(bb.x, 70, D, 4242);
        quant_batch(l->type_gate, bb, 70, D);
        for (int mb = 0; mb < 70; mb++) bb.in_idx[mb] = bb.out_idx[mb] = (uint32_t)mb;
        const uint32_t nt = build_tiles(bb.tiles, start, 1, SK_TILE);
        sk_mm_experts(l->type_gate, bb.table, bb.tiles, (int)nt, bb.in_idx, bb.out_idx, gguf_row_bytes(l->type_gate, D), nullptr, bb.q, bb.d, bb.y, D, F, F);
        const int last = sk_experts_last();
        sk_wait();
        ec_release(cache);
        fprintf(stderr, "%-52s kernel %s  %s\n", "y5d control: 70 members of one expert", last == SK_EXP_MV ? "mv" : "mm", last == SK_EXP_MM ? "ok" : "FAIL");
        ok &= last == SK_EXP_MM;
    }
    return ok;
}

static float *shf(size_t n) {
    float *p = (float *)sy_alloc_shared(n * 4 + 64);
    if (!p) die("sycl check: %zu floats: %s", n, sy_error());
    return p;
}
static void fillr(float *p, size_t n, unsigned seed, float scale, bool spikes) {
    for (size_t i = 0; i < n; i++) p[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * 2.0f * scale * (spikes && i % 97 == 0 ? 8.0f : 1.0f);
}
static void nanfill(float *p, size_t n) {
    for (size_t i = 0; i < n; i++) p[i] = NAN;
}
static float *copy_dev(const float *host, size_t n) {
    float *p = shf(n);
    memcpy(p, host, n * 4);
    return p;
}

struct cmpacc { double max_abs = 0, max_ref = 0, max_rel = 0; long bits = 0, count = 0; }; // max_rel: largest |dev - ref| / |ref| over values with |ref| >= 1e-30
static void cmp_add(cmpacc &c, const float *dev, const float *ref, size_t n) {
    for (size_t i = 0; i < n; i++) {
        c.count++;
        if (memcmp(&dev[i], &ref[i], 4) != 0) c.bits++;
        const double a = dev[i], r = ref[i];
        if (std::isnan(a) && std::isnan(r)) continue;
        double d = fabs(a - r);
        if (std::isnan(a) != std::isnan(r) || !(d <= INFINITY)) d = INFINITY;
        if (a == r) d = 0;
        if (d > c.max_abs) c.max_abs = d;
        if (std::isfinite(r) && fabs(r) > c.max_ref) c.max_ref = fabs(r);
        if (std::isfinite(r) && fabs(r) >= 1e-30 && d / fabs(r) > c.max_rel) c.max_rel = d / fabs(r);
    }
}
// Relative bound of the kernels that use the exp_acc port (sigmoid, softplus): within 1 ulp of expf, measured 1.3e-7 at most.
static const double EXP_ACC_TOL = 5e-7, EXP_ACC_ELEM = 8e-7; // and per element: 8e-7 is 13 ulp; sycl::native::exp is off by up to 64
static bool y3a_case(const char *what) {
    const char *f = getenv("SYCL_CHECK_CASE");
    return !f || strstr(what, f) != nullptr;
}
// bad: values that must be bit-exact and are not. tol: the relative bound.
static int y3a_rep(const char *what, const char *var, int n, const cmpacc &c, double tol, long bad, double elem_tol = INFINITY) {
    const double rel = c.max_ref > 0 ? c.max_abs / c.max_ref : c.max_abs;
    const int ok = rel <= tol && c.max_rel <= elem_tol && bad == 0;
    fprintf(stderr, "%-30s %-22s n=%-5d max diff / max value %.2e  worst element %.2e  not bit-equal %ld of %ld  must-be-exact violations %ld  %s\n", what, var, n, rel, c.max_rel, c.bits, c.count, bad, ok ? "ok" : "FAIL");
    return ok;
}
static bool y3a_time() { return getenv("SYCL_CHECK_TIME") != nullptr; }
template <class F> static void y3a_timing(const char *kernel, const char *shape, const char *var, F enqueue, int reps) {
    if (!y3a_time()) return;
    fprintf(stderr, "  TIME y3a %s %s %s: %.1f us\n", kernel, shape, var, time_us(enqueue, reps));
}

// ---- CPU references (src/model.c's static functions, copied) ----
static void cpu_rms_norm_mul(int dim, float *y, const float *x, const float *w, float eps) {
    double sum = 0;
    for (int i = 0; i < dim; i++) sum += (double)(x[i] * x[i]);
    const float scale = 1.0f / sqrtf((float)(sum / dim) + eps);
    if (w) for (int i = 0; i < dim; i++) y[i] = x[i] * scale * w[i];
    else for (int i = 0; i < dim; i++) y[i] = x[i] * scale;
}
static float cpu_softplus(float x) { return x > 20.0f ? x : logf(1.0f + expf(x)); }

// ---- rmsnorm ----
struct rmscfg {
    const char *what;
    int n, inner, x_outer, x_inner, y_outer, y_inner;
    int rows_per_token; // rows = ntok * rows_per_token
    const float *w;     // device copy of the weights or null
    bool add, mul, inplace;
    float eps, post;
    size_t x_per_token, y_per_token;
    bool mul_silu;
};

static int check_rms(const rmscfg &c, int v, int ntok) {
    const int rows = ntok * c.rows_per_token;
    const size_t xlen = c.x_per_token * (size_t)ntok, ylen = c.y_per_token * (size_t)ntok;
    float *x = shf(xlen), *add = shf(xlen), *sum = shf(xlen), *mul = shf(ylen), *y = shf(ylen);
    fillr(x, xlen, 77u + (unsigned)ntok, 2.0f, true);
    fillr(add, xlen, 5u + (unsigned)ntok, 3.0f, false);
    fillr(mul, ylen, 9u, 1.0f, false);
    nanfill(sum, xlen);
    nanfill(y, ylen);
    float *xdev = x;
    if (c.inplace) {
        memcpy(y, x, xlen * 4); // y has the layout of x here
        xdev = y;
    }
    sk_rms p = {xdev, y, c.w, c.add ? add : nullptr, c.add ? sum : nullptr, c.mul ? mul : nullptr, c.n, c.inner, c.x_outer, c.x_inner, c.y_outer, c.y_inner, rows, c.eps, c.post, c.mul_silu ? 1 : 0};
    auto run = [&] { if (v < 0) sk_rmsnorm(&p); else sk_rmsnorm_variant(v, &p); };
    run();
    sk_wait();
    // reference
    std::vector<float> yref(ylen, NAN), sref(xlen, NAN), tmp(c.n), zs(c.mul ? ylen : 0);
    if (c.mul_silu) vec_silu((int)ylen, zs.data(), mul);
    if (c.inplace) memcpy(yref.data(), x, xlen * 4); // channels no row covers keep their values
    for (int r = 0; r < rows; r++) {
        const size_t xo = (size_t)(r / c.inner) * c.x_outer + (size_t)(r % c.inner) * c.x_inner, yo = (size_t)(r / c.inner) * c.y_outer + (size_t)(r % c.inner) * c.y_inner;
        for (int i = 0; i < c.n; i++) {
            tmp[i] = c.add ? x[xo + i] + add[xo + i] : x[xo + i];
            if (c.add) sref[xo + i] = tmp[i];
        }
        double s = 0;
        for (int i = 0; i < c.n; i++) s += (double)(tmp[i] * tmp[i]);
        const float scale = 1.0f / sqrtf((float)(s / c.n) + c.eps);
        for (int i = 0; i < c.n; i++) {
            float f = tmp[i] * scale;
            if (c.w) f *= c.w[i];
            if (c.post != 1.0f) f *= c.post;
            if (c.mul) f *= c.mul_silu ? zs[yo + i] : mul[yo + i];
            yref[yo + i] = f;
        }
    }
    cmpacc d;
    cmp_add(d, y, yref.data(), ylen);
    if (c.add) cmp_add(d, sum, sref.data(), xlen);
    char var[48];
    snprintf(var, sizeof var, "%s", v < 0 ? "default" : sk_rmsnorm_variant_name(v));
    // The compensated sum and the CPU's double sum each round, so a scale can be 1 ulp off in rare rows (check_rms_real counts them on real data). On these fixed, seeded inputs
    // the compensated layouts were measured to give 0 differing floats, which is deterministic and pinned here (mutation NV1, a plain float sum, fails it); the plain float
    // layout (the Vulkan sum order) is only held to 1e-5.
    const bool exact = v < 0 || strstr(var, "compensated") != nullptr;
    char what_nm[80];
    snprintf(what_nm, sizeof what_nm, "%s%s", c.what, exact ? " [0 differing, measured]" : "");
    int ok = y3a_rep(what_nm, var, ntok, d, 1e-5, exact ? d.bits : 0);
    // sums of the residual are plain float adds: exact
    if (c.add) {
        cmpacc e;
        cmp_add(e, sum, sref.data(), xlen);
        if (e.bits) { fprintf(stderr, "  residual sum not bit-equal: %ld  FAIL\n", e.bits); ok = 0; }
    }
    // Fused quantization (rows of D only: contiguous y, no add/mul variants needed)
    if (v < 0 && c.inner == 1 && c.y_outer == c.n && !c.inplace && c.n % 256 == 0 && !c.mul) {
        for (int k = 0; k < 2; k++) {
            const uint32_t wt = k == 0 ? T_Q8_0 : T_IQ3_S;
            const int blk = k == 0 ? 32 : 256;
            int8_t *q = (int8_t *)sy_alloc_shared(ylen + 64);
            float *dd = shf(ylen / blk);
            float *y2 = shf(ylen);
            memset(q, 99, ylen);
            nanfill(dd, ylen / blk);
            nanfill(y2, ylen);
            sk_rms p2 = p;
            p2.y = y2;
            sk_rmsnorm_quant(wt, &p2, q, dd);
            sk_wait();
            cmpacc f;
            cmp_add(f, y2, y, ylen);
            uint8_t *cq = (uint8_t *)aligned_alloc(64, ((quant_input_bytes(wt, c.n) * (size_t)rows) + 63) & ~(size_t)63);
            const long bad = check_quant_n(wt, y2, rows, c.n, q, dd, cq) + (long)f.bits;
            char nm[64];
            snprintf(nm, sizeof nm, "%s +quant %s", c.what, k == 0 ? "q8_0" : "q8_k");
            ok &= y3a_rep(nm, var, ntok, f, 0.0, bad);
            if (y3a_time() && (ntok == 1 || ntok == 1314 || ntok == 2048)) {
                char shape[80];
                snprintf(shape, sizeof shape, "%s n=%d", nm, ntok);
                y3a_timing("rmsnorm", shape, "fused", [&] { sk_rmsnorm_quant(wt, &p2, q, dd); }, ntok > 100 ? 20 : 200);
                y3a_timing("rmsnorm", shape, "norm then sk_quant (two kernels)", [&] { sk_rmsnorm(&p2); if (k == 0) sk_quant_q8_0(y2, q, dd, (int)ylen); else sk_quant_q8_k(y2, q, dd, (int)ylen); }, ntok > 100 ? 20 : 200);
            }
            free(cq);
            sy_free(q); sy_free(dd); sy_free(y2);
        }
    }
    if (y3a_time() && (ntok == 1 || ntok == 1314 || ntok == 2048)) {
        char shape[64];
        snprintf(shape, sizeof shape, "%s n=%d", c.what, ntok);
        y3a_timing("rmsnorm", shape, var, [&] { run(); }, ntok > 100 ? 20 : 200);
    }
    sy_free(x); sy_free(add); sy_free(sum); sy_free(mul); sy_free(y);
    return ok;
}

static long ulp_dist(float a, float b) {
    if (a == b) return 0;
    if (std::isnan(a) || std::isnan(b)) return 1 << 30;
    int32_t x, y;
    memcpy(&x, &a, 4);
    memcpy(&y, &b, 4);
    if (x < 0) x = (int32_t)0x80000000 - x;
    if (y < 0) y = (int32_t)0x80000000 - y;
    return labs((long)x - (long)y);
}
// Real data (optional, SYCL_CHECK_LAYERS=<--dump-layers file of the 1,314-token prompt from a CPU run>, SYCL_CHECK_LAYERS_N rows a layer, default 1314): the output of layer il
// (il = 0..38) through the device rmsnorm (default layout) with the attn_norm weights of layer il + 1, against the CPU's rms_norm_mul on every row. The compensated float sum and
// the CPU's double sum each round, so the scale is within 1 ulp of the CPU's by construction; this counts the rows where it is not equal. A scale one ulp off changes many of the
// 2,048 products, so "row has a differing output" = "row's scale differs", and the largest output difference in ulp bounds the scale difference.
static int check_rms_real(model *m) {
    const char *path = getenv("SYCL_CHECK_LAYERS");
    if (!path || !y3a_case("rmsnorm")) return 1;
    const int D = m->n_embd, n = getenv("SYCL_CHECK_LAYERS_N") ? atoi(getenv("SYCL_CHECK_LAYERS_N")) : 1314;
    FILE *f = fopen(path, "rb");
    if (!f) die("sycl check: cannot open %s", path);
    float *x = shf((size_t)n * D), *y = shf((size_t)n * D);
    std::vector<float> ref(D);
    long rows = 0;
    long rows_bad[2] = {0, 0}, max_ulp[2] = {0, 0};
    for (int il = 0; il < 39; il++) {
        if (fread(x, 4, (size_t)n * D, f) != (size_t)n * D) die("sycl check: %s is short at layer %d", path, il);
        float *w = copy_dev(m->layers[il + 1].attn_norm, D);
        for (int pass = 0; pass < 2; pass++) { // with the real weights, and without (y = x * scale)
            nanfill(y, (size_t)n * D);
            sk_rms p = {x, y, pass == 0 ? w : nullptr, nullptr, nullptr, nullptr, D, 1, D, 0, D, 0, n, m->rms_eps, 1.0f, 0};
            sk_rmsnorm(&p);
            sk_wait();
            for (int r = 0; r < n; r++) {
                cpu_rms_norm_mul(D, ref.data(), x + (size_t)r * D, pass == 0 ? m->layers[il + 1].attn_norm : nullptr, m->rms_eps);
                long worst = 0;
                for (int i = 0; i < D; i++) worst = std::max(worst, ulp_dist(y[(size_t)r * D + i], ref[i]));
                rows_bad[pass] += worst != 0;
                max_ulp[pass] = std::max(max_ulp[pass], worst);
            }
        }
        rows += n;
        sy_free(w);
    }
    fclose(f);
    fprintf(stderr, "rmsnorm real data (%s): %ld rows (39 layers x %d), real attn_norm weights: rows with a differing output (scale differs) %ld, largest output difference %ld ulp; without weights: rows %ld, %ld ulp  %s\n",
            path, rows, n, rows_bad[0], max_ulp[0], rows_bad[1], max_ulp[1], max_ulp[0] <= 2 && max_ulp[1] <= 1 ? "ok" : "FAIL");
    sy_free(x); sy_free(y);
    return max_ulp[0] <= 2 && max_ulp[1] <= 1;
}

static int check_rmsnorm_all(model *m, const std::vector<int> &ns) {
    if (!y3a_case("rmsnorm")) return 1;
    const int D = m->n_embd, H = m->n_head, HK = m->n_head_kv, HD = m->head_dim, S = m->ssm_state, G = m->ssm_groups, V = m->ssm_vheads, ch = m->ssm_inner + 2 * G * S;
    const layer *l0 = &m->layers[0], *l3 = &m->layers[3];
    float *w_attn = copy_dev(l0->attn_norm, D), *w_post = copy_dev(l0->post_norm, D), *w_q = copy_dev(l3->q_norm, HD), *w_k = copy_dev(l3->k_norm, HD), *w_ssm = copy_dev(l0->ssm_norm, S);
    const float eps = m->rms_eps;
    int ok = 1;
    const int nv = sk_rmsnorm_variants();
    for (int v = -1; v < nv; v++)
        for (int n : ns) {
            ok &= check_rms({"rmsnorm attn D", D, 1, D, 0, D, 0, 1, w_attn, false, false, false, eps, 1.0f, (size_t)D, (size_t)D, false}, v, n);
            ok &= check_rms({"rmsnorm post +residual", D, 1, D, 0, D, 0, 1, w_post, true, false, false, eps, 1.0f, (size_t)D, (size_t)D, false}, v, n);
            ok &= check_rms({"rmsnorm q_norm strided", HD, H, H * 2 * HD, 2 * HD, H * HD, HD, H, w_q, false, false, false, eps, 1.0f, (size_t)H * 2 * HD, (size_t)H * HD, false}, v, n);
            ok &= check_rms({"rmsnorm k_norm in place", HD, 1, HD, 0, HD, 0, HK, w_k, false, false, true, eps, 1.0f, (size_t)HK * HD, (size_t)HK * HD, false}, v, n);
            ok &= check_rms({"rmsnorm L2 q,k in place", S, 2 * G, ch, S, ch, S, 2 * G, nullptr, false, false, true, eps / (float)S, 1.0f / sqrtf((float)S), (size_t)ch, (size_t)ch, false}, v, n);
            ok &= check_rms({"rmsnorm gated ssm *z", S, 1, S, 0, S, 0, V, w_ssm, false, true, false, eps, 1.0f, (size_t)V * S, (size_t)V * S, false}, v, n);
            ok &= check_rms({"rmsnorm gated ssm *silu(z)", S, 1, S, 0, S, 0, V, w_ssm, false, true, false, eps, 1.0f, (size_t)V * S, (size_t)V * S, true}, v, n);
        }
    sy_free(w_attn); sy_free(w_post); sy_free(w_q); sy_free(w_k); sy_free(w_ssm);
    return ok;
}

// ---- fused gated norm + quantization (Y5c): the kernel sk_rmsnorm_quant picks and launches, and its result bit-exact with the CPU ----
struct gqcase {
    const char *what;
    uint32_t wt;
    int n;
    bool gated, add, inplace;
    int misalign; // 0 none, 1 x (and y) one float off 16 bytes, 2 q one 8 bytes off
    int want;     // the kernel the pick and the launch must be (SK_RMSQ_*)
};
static int check_gated_quant_case(const gqcase &c, int rows, const float *wdev) {
    const int n = c.n;
    const size_t len = (size_t)rows * n;
    const int blk = c.wt == T_Q8_0 ? 32 : 256;
    float *xb = shf(len + 8), *z = shf(len), *yb = shf(len + 8), *ad = shf(len), *sum = shf(len), *dd = shf(len / blk);
    int8_t *qb = (int8_t *)sy_alloc_shared(len + 64);
    float *x = xb + (c.misalign == 1 ? 1 : 0);
    float *y = c.inplace ? x : yb + (c.misalign == 1 ? 1 : 0);
    int8_t *q = qb + (c.misalign == 2 ? 8 : 0);
    fillr(x, len, 31u + (unsigned)n, 2.0f, true);
    fillr(z, len, 7u + (unsigned)n, 1.0f, false);
    fillr(ad, len, 11u + (unsigned)n, 3.0f, false);
    std::vector<float> xin(x, x + len);
    if (!c.inplace) nanfill(y, len);
    nanfill(sum, len);
    nanfill(dd, len / blk);
    memset(q, 99, len);
    sk_rms p = {x, y, wdev, c.add ? ad : nullptr, c.add ? sum : nullptr, c.gated ? z : nullptr, n, 1, n, 0, n, 0, rows, 1e-6f, 1.0f, c.gated ? 1 : 0};
    int ok = 1;
    const int pick = sk_rmsnorm_quant_pick(c.wt, &p, q, dd);
    sk_rmsnorm_quant(c.wt, &p, q, dd);
    sk_wait();
    const int last = sk_rmsnorm_quant_last();
    if (pick != c.want || last != c.want) {
        fprintf(stderr, "%-34s n=%-5d kernel: pick %d, launched %d, want %d  FAIL\n", c.what, n, pick, last, c.want);
        ok = 0;
    }
    std::vector<float> yref(len), sref(len), zs(c.gated ? len : 0), tmp(n);
    if (c.gated) vec_silu((int)len, zs.data(), z);
    for (int r = 0; r < rows; r++) {
        for (int i = 0; i < n; i++) {
            tmp[i] = c.add ? xin[(size_t)r * n + i] + ad[(size_t)r * n + i] : xin[(size_t)r * n + i];
            sref[(size_t)r * n + i] = tmp[i];
        }
        double s = 0;
        for (int i = 0; i < n; i++) s += (double)(tmp[i] * tmp[i]);
        const float scale = 1.0f / sqrtf((float)(s / n) + 1e-6f);
        for (int i = 0; i < n; i++) {
            float f = tmp[i] * scale;
            if (wdev) f *= wdev[i];
            if (c.gated) f *= zs[(size_t)r * n + i];
            yref[(size_t)r * n + i] = f;
        }
    }
    cmpacc f;
    cmp_add(f, y, yref.data(), len);
    long bad_sum = 0;
    if (c.add) {
        cmpacc e;
        cmp_add(e, sum, sref.data(), len);
        bad_sum = e.bits;
    }
    uint8_t *cq = (uint8_t *)aligned_alloc(64, ((quant_input_bytes(c.wt, n) * (size_t)rows) + 63) & ~(size_t)63);
    // the CPU quantizes its own normalized rows; quantized bytes and scales must be equal
    const long bad = check_quant_n(c.wt, yref.data(), rows, n, q, dd, cq);
    char nm[96];
    snprintf(nm, sizeof nm, "%s%s%s%s", c.what, c.inplace ? " in place" : "", c.add ? " +add" : "", c.misalign ? " misaligned" : "");
    ok &= y3a_rep(nm, c.wt == T_Q8_0 ? "q8_0" : "q8_k", n, f, 1e-5, f.bits + bad + bad_sum);
    free(cq);
    sy_free(xb); sy_free(z); sy_free(yb); sy_free(ad); sy_free(sum); sy_free(dd); sy_free(qb);
    return ok;
}

static int check_gated_quant(model *m) {
    if (!y3a_case("gatedquant")) return 1;
    const int S = m->ssm_state, V = m->ssm_vheads;
    float *w_ssm = copy_dev(m->layers[0].ssm_norm, S);
    float *w_rnd = shf(2048);
    fillr(w_rnd, 2048, 3u, 1.5f, false);
    int ok = 1;
    for (int ntok : {1, 3, 64, 1314}) {
        // sluice's call (gpu_sycl.cpp record_a): 128-value Q8_0 rows, gated, in place, aligned
        ok &= check_gated_quant_case({"gated ssm norm*silu(z) +quant", T_Q8_0, S, true, false, true, 0, SK_RMSQ_ROW128}, ntok * V, w_ssm);
        ok &= check_gated_quant_case({"gated ssm norm*silu(z) +quant", T_Q8_0, S, true, false, false, 0, SK_RMSQ_ROW128}, ntok * V, w_ssm);
        ok &= check_gated_quant_case({"gated ssm norm*silu(z) +quant", T_Q8_0, S, true, false, true, 1, SK_RMSQ_WG16}, ntok * V, w_ssm);
        ok &= check_gated_quant_case({"gated ssm norm*silu(z) +quant", T_Q8_0, S, true, false, true, 2, SK_RMSQ_WG16}, ntok * V, w_ssm);
        ok &= check_gated_quant_case({"norm n=128 +quant", T_Q8_0, S, false, true, false, 0, SK_RMSQ_WG16}, ntok * V, w_ssm);
        ok &= check_gated_quant_case({"gated ssm norm*silu(z) +quant", T_Q8_0, S, true, true, false, 0, SK_RMSQ_WG16}, ntok * V, w_ssm);
        ok &= check_gated_quant_case({"norm n=256 +quant", T_Q8_0, 256, false, false, false, 0, SK_RMSQ_WG16}, ntok * 4, w_rnd);
        ok &= check_gated_quant_case({"norm n=512 +quant", T_Q8_0, 512, false, false, false, 0, SK_RMSQ_WG256}, ntok * 4, w_rnd);
        ok &= check_gated_quant_case({"norm n=2048 +quant", T_Q8_0, 2048, false, false, false, 0, SK_RMSQ_WG256}, ntok * 2, w_rnd);
        ok &= check_gated_quant_case({"norm n=256 +quant", T_IQ3_S, 256, false, false, false, 0, SK_RMSQ_WG256_K}, ntok * 4, w_rnd);
        ok &= check_gated_quant_case({"norm n=512 +quant", T_IQ3_S, 512, false, false, false, 0, SK_RMSQ_WG256_K}, ntok * 4, w_rnd);
    }
    sy_free(w_ssm); sy_free(w_rnd);
    return ok;
}

// ---- ew ----
static int check_ew_op(int op, int v, size_t nvals, int d, const float *dt, const float *aa, const char *what, int ntok) {
    const bool inplace = op == 0 || op == 2 || op == 4;
    float *x = shf(nvals), *y = shf(nvals), *b = shf(op == 0 ? 2 * nvals + 2 * (size_t)d : nvals), *c = shf(d > 0 ? d : 1);
    fillr(x, nvals, 31u + (unsigned)op, 3.0f, true);
    x[0] = 1.5f;
    if (nvals > 8) { x[1] = 100.0f; x[2] = -100.0f; x[3] = 25.0f; x[4] = -30.0f; x[5] = 0.0f; x[6] = 88.0f; x[7] = -88.0f; }
    fillr(b, op == 0 ? 2 * nvals + 2 * (size_t)d : nvals, 17u, 4.0f, false);
    if (op == 0) { b[nvals + d] = 100.0f; b[d + 3] = -100.0f; }
    if (op == 3) { memcpy(b, dt, (size_t)d * 4); memcpy(c, aa, (size_t)d * 4); } else fillr(c, d > 0 ? d : 1, 3u, 1.0f, false);
    nanfill(y, nvals);
    std::vector<float> xin(x, x + nvals), ref(nvals);
    if (inplace) memcpy(y, x, nvals * 4);
    float *xd = inplace ? y : x;
    auto run = [&] { if (v < 0) sk_ew(op, xd, y, b, c, nvals, d); else sk_ew_variant(v, op, xd, y, b, c, nvals, d); };
    run();
    sk_wait();
    switch (op) {
        case 0: for (size_t i = 0; i < nvals; i++) ref[i] = xin[i] * (1.0f / (1.0f + expf(-b[i + (i / d + 1) * d]))); break;
        case 1: { std::vector<float> t(nvals); vec_silu((int)nvals, t.data(), xin.data()); for (size_t i = 0; i < nvals; i++) ref[i] = t[i] * b[i]; break; }
        case 2: vec_sigmoid((int)nvals, ref.data(), xin.data()); break;
        case 3: for (size_t i = 0; i < nvals; i++) ref[i] = cpu_softplus(xin[i] + b[i % d]) * c[i % d]; break;
        default: vec_silu((int)nvals, ref.data(), xin.data()); break;
    }
    cmpacc cm;
    cmp_add(cm, y, ref.data(), nvals);
    char var[48];
    snprintf(var, sizeof var, "%s", v < 0 ? "default" : sk_ew_variant_name(v));
    char nm[64];
    snprintf(nm, sizeof nm, "ew op%d %s", op, what);
    // the polynomial exp port is bit-exact with the CPU's vec_silu on its vector part (multiples of 8 values; its tail uses expf)
    long bad = 0;
    if (op == 1 || op == 4)
        for (size_t i = 0; i < nvals / 8 * 8; i++) bad += memcmp(&y[i], &ref[i], 4) != 0;
    // exp_acc is within 1 ulp of expf: measured 1.3e-7 at most; 5e-7 still rejects sycl::native::exp (up to 64 ulp)
    int ok = y3a_rep(nm, var, ntok, cm, (op == 1 || op == 4) ? 1e-5 : EXP_ACC_TOL, bad, (op == 0 || op == 2) ? EXP_ACC_ELEM : INFINITY); // per element only for the sigmoids; softplus and the combine's sums amplify a 1-ulp exp error
    if (y3a_time() && !inplace && (ntok == 1 || ntok == 1314 || ntok == 2048)) {
        char shape[64];
        snprintf(shape, sizeof shape, "ew op%d %s n=%d", op, what, ntok);
        y3a_timing("ew", shape, var, [&] { run(); }, ntok > 100 ? 20 : 200);
    }
    sy_free(x); sy_free(y); sy_free(b); sy_free(c);
    return ok;
}

static int check_ew_all(model *m, const std::vector<int> &ns) {
    if (!y3a_case("ew")) return 1;
    const int H = m->n_head, HD = m->head_dim, V = m->ssm_vheads, F = m->n_ff, FS = m->layers[0].up_shexp.n_out;
    const layer *l0 = &m->layers[0];
    float *dt = copy_dev(l0->ssm_dt, V), *aa = copy_dev(l0->ssm_a, V);
    int ok = 1;
    for (int v = -1; v < sk_ew_variants(); v++)
        for (int n : ns) {
            ok &= check_ew_op(0, v, (size_t)n * H * HD, HD, dt, aa, "attn gate", n);
            ok &= check_ew_op(1, v, (size_t)n * 8 * F, 1, dt, aa, "routed hidden", n);
            ok &= check_ew_op(1, v, (size_t)n * FS, 1, dt, aa, "shared hidden", n);
            ok &= check_ew_op(2, v, (size_t)n * V, V, dt, aa, "beta", n);
            ok &= check_ew_op(3, v, (size_t)n * V, V, dt, aa, "gamma", n);
            ok &= check_ew_op(4, v, (size_t)n * m->ssm_inner, 1, dt, aa, "z silu", n);
        }
    // odd sizes: the vector layouts must not read or write past n
    for (int v = -1; v < sk_ew_variants(); v++)
        for (size_t nv : {(size_t)1, (size_t)3, (size_t)37, (size_t)1023})
            for (int op : {1, 2, 4}) ok &= check_ew_op(op, v, nv, 1, dt, aa, "odd size", (int)nv);
    sy_free(dt); sy_free(aa);
    return ok;
}

// ew_ssm (ops 2, 3, 4 of one DeltaNet layer in one launch) and the ew + quantization fusions.
static int check_ew_fused(model *m, const std::vector<int> &ns) {
    if (!y3a_case("ew")) return 1;
    const int H = m->n_head, HD = m->head_dim, V = m->ssm_vheads, F = m->n_ff, FS = m->layers[0].up_shexp.n_out;
    const layer *l0 = &m->layers[0];
    float *dt = copy_dev(l0->ssm_dt, V), *aa = copy_dev(l0->ssm_a, V);
    int ok = 1;
    for (int n : ns) {
        const size_t nv = (size_t)n * V, nz = (size_t)n * m->ssm_inner;
        float *beta = shf(nv), *alpha = shf(nv), *gamma = shf(nv), *z = shf(nz);
        fillr(beta, nv, 1, 3.0f, false);
        fillr(alpha, nv, 2, 3.0f, false);
        fillr(z, nz, 3, 3.0f, true);
        nanfill(gamma, nv);
        std::vector<float> rb(nv), rg(nv), rz(nz);
        vec_sigmoid((int)nv, rb.data(), beta);
        for (size_t i = 0; i < nv; i++) rg[i] = cpu_softplus(alpha[i] + l0->ssm_dt[i % V]) * l0->ssm_a[i % V];
        vec_silu((int)nz, rz.data(), z);
        auto run = [&] { sk_ew_ssm(beta, alpha, gamma, dt, aa, z, nv, V, nz); };
        std::vector<float> b0(beta, beta + nv), z0(z, z + nz);
        run();
        sk_wait();
        cmpacc c1, c2, c3;
        cmp_add(c1, beta, rb.data(), nv);
        cmp_add(c2, gamma, rg.data(), nv);
        cmp_add(c3, z, rz.data(), nz);
        ok &= y3a_rep("ew_ssm beta", "fused", n, c1, EXP_ACC_TOL, 0, EXP_ACC_ELEM);
        ok &= y3a_rep("ew_ssm gamma", "fused", n, c2, EXP_ACC_TOL, 0);
        ok &= y3a_rep("ew_ssm z (exact)", "fused", n, c3, 1e-5, c3.bits);
        if (y3a_time() && (n == 1 || n == 1314 || n == 2048)) {
            memcpy(beta, b0.data(), nv * 4);
            memcpy(z, z0.data(), nz * 4);
            char shape[48];
            snprintf(shape, sizeof shape, "ew_ssm n=%d", n);
            y3a_timing("ew", shape, "fused", [&] { run(); }, n > 100 ? 20 : 200);
        }
        sy_free(beta); sy_free(alpha); sy_free(gamma); sy_free(z);
    }
    // op 0 / op 1 followed by quantization: q and d equal the CPU quantization of the unfused device result (bit for bit); op 1 also equals the
    // CPU quantization of the CPU result, since the polynomial exp is bit-exact.
    struct qc { int op; uint32_t wt; size_t per; int dd; const char *what; } qcs[3] = {{0, T_Q8_0, (size_t)H * HD, HD, "attn gate +q8_0"},
                                                                               {1, T_IQ3_S, (size_t)8 * F, 1, "routed hidden +q8_k"},
                                                                               {1, T_Q8_0, (size_t)FS, 1, "shared hidden +q8_0"}};
    for (int n : ns)
        for (auto &c : qcs) {
            const size_t nv = (size_t)n * c.per, blk = c.wt == T_Q8_0 ? 32 : 256;
            float *x = shf(nv), *b = shf(c.op == 0 ? 2 * nv + 2 * (size_t)c.dd : nv), *y = shf(nv), *cc = shf(1);
            fillr(x, nv, 41, 3.0f, true);
            fillr(b, c.op == 0 ? 2 * nv + 2 * (size_t)c.dd : nv, 43, 4.0f, true);
            int8_t *q = (int8_t *)sy_alloc_shared(nv + 64);
            float *d = shf(nv / blk);
            memset(q, 99, nv);
            nanfill(d, nv / blk);
            sk_ew_quant(c.op, c.wt, x, b, q, d, nv, c.dd);
            sk_ew(c.op, x, y, b, cc, nv, c.dd);
            sk_wait();
            uint8_t *cq = (uint8_t *)aligned_alloc(64, (quant_input_bytes(c.wt, (int)blk) * (nv / blk) + 63) & ~(size_t)63);
            // quant rows of blk values: check_quant_n over nv / blk rows of blk values
            long bad = check_quant_n(c.wt, y, (int)(nv / blk), (int)blk, q, d, cq);
            long bad_cpu = 0;
            if (c.op == 1) {
                std::vector<float> t(nv), r(nv);
                vec_silu((int)nv, t.data(), x);
                for (size_t i = 0; i < nv; i++) r[i] = t[i] * b[i];
                bad_cpu = check_quant_n(c.wt, r.data(), (int)(nv / blk), (int)blk, q, d, cq);
            }
            cmpacc z;
            fprintf(stderr, "%-30s %-22s n=%-5d quantized values differing from the CPU quantization of the unfused device result %ld, of the CPU result %ld  %s\n", c.what, "fused", n, bad,
                    bad_cpu, bad == 0 && bad_cpu == 0 ? "ok" : "FAIL");
            ok &= bad == 0 && bad_cpu == 0;
            if (y3a_time() && (n == 1 || n == 1314 || n == 2048)) {
                char shape[64];
                snprintf(shape, sizeof shape, "%s n=%d", c.what, n);
                y3a_timing("ew", shape, "fused", [&] { sk_ew_quant(c.op, c.wt, x, b, q, d, nv, c.dd); }, n > 100 ? 20 : 200);
                y3a_timing("ew", shape, "unfused ew only", [&] { sk_ew(c.op, x, y, b, cc, nv, c.dd); }, n > 100 ? 20 : 200);
                y3a_timing("ew", shape, "unfused ew + sk_quant", [&] {
                    sk_ew(c.op, x, y, b, cc, nv, c.dd);
                    if (c.wt == T_Q8_0) sk_quant_q8_0(y, q, d, (int)nv); else sk_quant_q8_k(y, q, d, (int)nv);
                }, n > 100 ? 20 : 200);
            }
            (void)z;
            free(cq);
            sy_free(x); sy_free(b); sy_free(y); sy_free(cc); sy_free(q); sy_free(d);
        }
    sy_free(dt); sy_free(aa);
    return ok;
}

// ---- conv (+ L2 norm of q and k) ----
static int check_conv(model *m, int v, int n, int l2) {
    const int S = m->ssm_state, G = m->ssm_groups, ch = m->ssm_inner + 2 * G * S, K = m->ssm_kernel;
    const layer *l0 = &m->layers[0];
    float *w = copy_dev(l0->ssm_conv1d, (size_t)ch * K);
    const size_t nq = (size_t)n * ch;
    float *qkv = shf(nq), *out = shf(nq), *state = shf((size_t)ch * (K - 1));
    fillr(qkv, nq, 101u + (unsigned)n, 2.0f, true);
    fillr(state, (size_t)ch * (K - 1), 202, 1.0f, false);
    nanfill(out, nq);
    std::vector<float> st0(state, state + (size_t)ch * (K - 1));
    const float eps_l2 = m->rms_eps / (float)S, l2s = 1.0f / sqrtf((float)S);
    auto run = [&] {
        if (v < 0) sk_conv(qkv, state, w, out, n, ch, K, l2 ? 2 * G : 0, S, eps_l2, l2s);
        else sk_conv_variant(v, qkv, state, w, out, n, ch, K, l2 ? 2 * G : 0, S, eps_l2, l2s);
    };
    run();
    sk_wait();
    // reference: model.c attn_linear
    const int cols = K - 1 + n;
    std::vector<float> in((size_t)ch * cols), conv(nq), sref((size_t)ch * (K - 1));
    for (int c = 0; c < ch; c++) {
        float *row = in.data() + (size_t)c * cols;
        memcpy(row, st0.data() + (size_t)c * (K - 1), (size_t)(K - 1) * 4);
        for (int t = 0; t < n; t++) row[K - 1 + t] = qkv[(size_t)t * ch + c];
        memcpy(sref.data() + (size_t)c * (K - 1), row + n, (size_t)(K - 1) * 4);
        for (int t = 0; t < n; t++) {
            float sum = 0;
            for (int i = 0; i < K; i++) sum += row[t + i] * l0->ssm_conv1d[(size_t)c * K + i];
            conv[(size_t)t * ch + c] = sum;
        }
    }
    vec_silu((int)nq, conv.data(), conv.data());
    if (l2)
        for (int t = 0; t < n; t++)
            for (int h = 0; h < 2 * G; h++) {
                float *hd = conv.data() + (size_t)t * ch + (size_t)h * S;
                cpu_rms_norm_mul(S, hd, hd, nullptr, eps_l2);
                vec_scale(S, hd, l2s);
            }
    cmpacc d, s;
    cmp_add(d, out, conv.data(), nq);
    cmp_add(s, state, sref.data(), sref.size());
    char var[48];
    snprintf(var, sizeof var, "%s", v < 0 ? "default" : sk_conv_variant_name(v));
    char nm[48];
    snprintf(nm, sizeof nm, l2 ? "conv+silu+L2 (K=%d)" : "conv+silu (K=%d)", K);
    int ok = y3a_rep(nm, var, n, d, 0.0, d.bits); // silu is the bit-exact polynomial and the products are summed in the CPU's order
    ok &= y3a_rep("conv state (exact)", var, n, s, 0.0, s.bits);
    if (y3a_time() && (n == 1 || n == 1314 || n == 2048)) {
        char shape[64];
        snprintf(shape, sizeof shape, "%s n=%d", nm, n);
        y3a_timing("conv", shape, var, [&] { run(); }, n > 100 ? 20 : 200);
    }
    sy_free(w); sy_free(qkv); sy_free(out); sy_free(state);
    return ok;
}

static int check_conv_all(model *m, const std::vector<int> &ns) {
    if (!y3a_case("conv")) return 1;
    int ok = 1;
    for (int v = -1; v < sk_conv_variants(); v++)
        for (int n : ns)
            for (int l2 = 0; l2 < 2; l2++) ok &= check_conv(m, v, n, l2);
    for (int n : {2, 3}) ok &= check_conv(m, -1, n, 1); // fewer tokens than K - 1 or equal: the state mixes into the window
    return ok;
}

// ---- gdn ----
static void gdn_ref(const model *m, const float *conv, const float *gamma, const float *beta, float *state, float *out, int n) {
    const int S = m->ssm_state, G = m->ssm_groups, V = m->ssm_vheads, row = m->ssm_inner + 2 * G * S;
    const float scale = 1.0f / sqrtf((float)S);
    auto head = [&](int h) {
        float *st = state + (size_t)h * S * S;
        float delta[128];
        for (int t = 0; t < n; t++) {
            const float *base = conv + (size_t)t * row;
            const float *q = base + (h % G) * S, *k = base + G * S + (h % G) * S, *vv = base + 2 * G * S + h * S;
            float *o = out + ((size_t)t * V + h) * S;
            vec_scale(S * S, st, expf(gamma[(size_t)t * V + h]));
            const float b = beta[(size_t)t * V + h];
            for (int j = 0; j < S; j++) delta[j] = (vv[j] - vec_dot(S, st + j * S, k)) * b;
            for (int j = 0; j < S; j++) vec_mad(S, st + j * S, k, delta[j]);
            for (int j = 0; j < S; j++) o[j] = vec_dot(S, st + j * S, q) * scale;
        }
    };
    std::vector<std::thread> th;
    for (int w = 0; w < 4; w++) th.emplace_back([&, w] { for (int h = w; h < V; h += 4) head(h); });
    for (auto &t : th) t.join();
}

static int check_gdn_all(model *m, const std::vector<int> &ns_in) {
    if (!y3a_case("gdn")) return 1;
    const int S = m->ssm_state, G = m->ssm_groups, V = m->ssm_vheads, ch = m->ssm_inner + 2 * G * S;
    if (S != 128) die("sycl check: DeltaNet state of %d", S);
    std::vector<int> ns = ns_in;
    for (int n : {2, 3, 4}) ns.push_back(n);
    const int nmax = 2048;
    float *conv = shf((size_t)nmax * ch), *gamma = shf((size_t)nmax * V), *beta = shf((size_t)nmax * V);
    unsigned seed = 12345;
    const float inv = 1.0f / (float)RAND_MAX;
    const layer *l0 = &m->layers[0];
    for (int t = 0; t < nmax; t++) {
        float *row = conv + (size_t)t * ch;
        for (int i = 0; i < ch; i++) row[i] = ((float)rand_r(&seed) * inv - 0.5f) * 2.0f;
        for (int part = 0; part < 2 * G; part++) {
            float *p = row + part * S, sum = 0;
            for (int i = 0; i < S; i++) sum += p[i] * p[i];
            const float s = 1.0f / sqrtf(sum);
            for (int i = 0; i < S; i++) p[i] *= s;
        }
        for (int h = 0; h < V; h++) { // the model's gamma: softplus(alpha + dt) * a, with the real dt and a
            const float alpha = ((float)rand_r(&seed) * inv - 0.5f) * 4.0f;
            gamma[(size_t)t * V + h] = cpu_softplus(alpha + l0->ssm_dt[h]) * l0->ssm_a[h];
            beta[(size_t)t * V + h] = (float)rand_r(&seed) * inv;
        }
    }
    float *state = shf((size_t)V * S * S), *out = shf((size_t)nmax * V * S);
    std::vector<float> state0((size_t)V * S * S), rstate((size_t)V * S * S), rout((size_t)nmax * V * S);
    for (auto &x : state0) x = ((float)rand_r(&seed) * inv - 0.5f) * 0.2f;
    int ok = 1;
    for (int n : ns) {
        rstate = state0;
        gdn_ref(m, conv, gamma, beta, rstate.data(), rout.data(), n);
        for (int v = -1; v < sk_gdn_variants(); v++) {
            // large batches: the default, the gdn.comp port and the slow gdn2.comp port only (all layouts run at n <= 97, and when timing)
            if (n > 97 && !y3a_time() && v != -1 && v != 0 && v != 1 && v != 3) continue;
            memcpy(state, state0.data(), state0.size() * 4);
            nanfill(out, (size_t)n * V * S);
            auto run = [&] { if (v < 0) sk_gdn(state, conv, gamma, beta, out, n, G, V, ch); else sk_gdn_variant(v, state, conv, gamma, beta, out, n, G, V, ch); };
            run();
            sk_wait();
            cmpacc d, s;
            cmp_add(d, out, rout.data(), (size_t)n * V * S);
            cmp_add(s, state, rstate.data(), rstate.size());
            char var[48];
            snprintf(var, sizeof var, "%s", v < 0 ? "default" : sk_gdn_variant_name(v));
            ok &= y3a_rep("gdn output", var, n, d, 1e-5, 0);
            ok &= y3a_rep("gdn final state", var, n, s, 1e-5, 0);
            if (y3a_time() && (n == 1 || n == 4 || n == 97 || n == 512 || n == 1314 || n == 2048)) {
                char shape[48];
                snprintf(shape, sizeof shape, "gdn n=%d", n);
                y3a_timing("gdn", shape, var, [&] { run(); }, n > 100 ? 4 : 50);
            }
        }
    }
    if (y3a_time()) { // the 1314-token prompt: not a power of two, not a multiple of anything
        const int n = 1314;
        for (int v = -1; v < sk_gdn_variants(); v++) {
            char var[48];
            snprintf(var, sizeof var, "%s", v < 0 ? "default" : sk_gdn_variant_name(v));
            char shape[48];
            snprintf(shape, sizeof shape, "gdn n=%d", n);
            y3a_timing("gdn", shape, var, [&] { if (v < 0) sk_gdn(state, conv, gamma, beta, out, n, G, V, ch); else sk_gdn_variant(v, state, conv, gamma, beta, out, n, G, V, ch); }, 4);
        }
    }
    sy_free(conv); sy_free(gamma); sy_free(beta); sy_free(state); sy_free(out);
    return ok;
}

// ---- rope ----
static int check_rope(model *m, int v, int n, int pos0) {
    const int H = m->n_head, HK = m->n_head_kv, D = m->head_dim, nr = m->n_rot, n_ctx = pos0 + n + 5;
    const size_t nq = (size_t)n * H * D, nk = (size_t)n * HK * D;
    float *q = shf(nq), *k = shf(nk), *vv = shf(nk), *rope = shf((size_t)n * nr);
    fillr(q, nq, 1, 2.0f, false);
    fillr(k, nk, 2, 2.0f, false);
    fillr(vv, nk, 3, 2.0f, false);
    for (int t = 0; t < n; t++) model_rope_table(m, pos0 + t, rope + (size_t)t * nr);
    const size_t kvn = (size_t)HK * n_ctx * D;
    uint16_t *kk = (uint16_t *)sy_alloc_shared(kvn * 2 + 64), *kv = (uint16_t *)sy_alloc_shared(kvn * 2 + 64);
    memset(kk, 0xff, kvn * 2);
    memset(kv, 0xff, kvn * 2);
    std::vector<float> q0(q, q + nq), k0(k, k + nk);
    auto run = [&] {
        if (v < 0) sk_rope(q, k, vv, rope, kk, kv, n, H, HK, D, nr, n_ctx, pos0);
        else sk_rope_variant(v, q, k, vv, rope, kk, kv, n, H, HK, D, nr, n_ctx, pos0);
    };
    run();
    sk_wait();
    // reference: rope_apply (separate multiplies; volatile stops contraction), then f32_to_f16 into the key / value layout
    auto apply = [&](float *head, const float *tab) {
        const int half = nr / 2;
        for (int i = 0; i < half; i++) {
            volatile float a = head[i] * tab[2 * i], b = head[i + half] * tab[2 * i + 1], c = head[i] * tab[2 * i + 1], d = head[i + half] * tab[2 * i];
            head[i] = a - b;
            head[i + half] = c + d;
        }
    };
    std::vector<float> qr(q0), kr(k0);
    std::vector<uint16_t> kkr(kvn, 0xffff), kvr(kvn, 0xffff);
    const int slices = D / 32;
    for (int t = 0; t < n; t++) {
        const float *tab = rope + (size_t)t * nr;
        for (int h = 0; h < H; h++) apply(qr.data() + ((size_t)t * H + h) * D, tab);
        for (int h = 0; h < HK; h++) {
            float *kh = kr.data() + ((size_t)t * HK + h) * D;
            apply(kh, tab);
            f32_to_f16(D, kkr.data() + ((size_t)h * n_ctx + pos0 + t) * D, kh);
            for (int sl = 0; sl < slices; sl++) f32_to_f16(32, kvr.data() + (((size_t)h * slices + sl) * n_ctx + pos0 + t) * 32, vv + ((size_t)t * HK + h) * D + sl * 32);
        }
    }
    cmpacc dq;
    cmp_add(dq, q, qr.data(), nq);
    long bad_kv = 0;
    for (size_t i = 0; i < kvn; i++) bad_kv += kk[i] != kkr[i] || kv[i] != kvr[i];
    char var[48];
    snprintf(var, sizeof var, "%s", v < 0 ? "default" : sk_rope_variant_name(v));
    int ok = y3a_rep("rope q (exact)", var, n, dq, 0.0, dq.bits);
    fprintf(stderr, "%-30s %-22s n=%-5d pos0=%d F16 key / value cache words differing from the CPU's (all cells, untouched ones included) %ld  %s\n", "rope k, v -> kv cache", var, n, pos0, bad_kv,
            bad_kv == 0 ? "ok" : "FAIL");
    ok &= bad_kv == 0;
    if (y3a_time() && (n == 1 || n == 1314 || n == 2048)) {
        char shape[48];
        snprintf(shape, sizeof shape, "rope n=%d", n);
        y3a_timing("rope", shape, var, [&] { run(); }, n > 100 ? 20 : 200);
    }
    sy_free(q); sy_free(k); sy_free(vv); sy_free(rope); sy_free(kk); sy_free(kv);
    return ok;
}

static int check_rope_all(model *m, const std::vector<int> &ns) {
    if (!y3a_case("rope")) return 1;
    int ok = 1;
    for (int v = -1; v < sk_rope_variants(); v++)
        for (int n : ns) ok &= check_rope(m, v, n, n == 1 ? 12345 : 37);
    return ok;
}

// ---- route ----
static int check_route(model *m, int v, int n) {
    const int E = m->n_expert;
    float *lg = shf((size_t)n * E);
    uint32_t *ids = (uint32_t *)sy_alloc_shared((size_t)n * 8 * 4 + 64);
    float *w = shf((size_t)n * 8);
    unsigned seed = 999u + (unsigned)n;
    for (size_t i = 0; i < (size_t)n * E; i++) lg[i] = (((float)rand_r(&seed) / (float)RAND_MAX) + ((float)rand_r(&seed) / (float)RAND_MAX) - 1.0f) * 6.0f;
    // ties: all equal; pairs; 6 levels; ties across the 8th place; a clear maximum at the last id
    for (int t = 0; t < n && t < 64; t++) {
        float *r = lg + (size_t)t * E;
        switch (t % 8) {
            case 0: for (int e = 0; e < E; e++) r[e] = 1.5f; break;
            case 1: for (int e = 0; e < E; e++) r[e] = (float)(e / 2) * 0.01f; break;
            case 2: for (int e = 0; e < E; e++) r[e] = (float)(rand_r(&seed) % 6) * 0.5f; break;
            case 3: for (int e = 0; e < E; e++) r[e] = e < 7 ? 3.0f : (e % 3 == 0 ? 2.0f : -1.0f); break; // 7 clear, then ties for place 8
            case 4: for (int e = 0; e < E; e++) r[e] = e == E - 1 ? 9.0f : (float)(rand_r(&seed) % 3); break;
            case 5: for (int e = 0; e < E; e++) r[e] = e % 2 ? 4.0f : 4.0f; break;
            case 6: for (int e = 0; e < E; e++) r[e] = -80.0f - (float)(e % 5); break; // tiny probabilities after the max
            default: break;
        }
    }
    memset(ids, 0xff, (size_t)n * 8 * 4);
    nanfill(w, (size_t)n * 8);
    auto run = [&] { if (v < 0) sk_route(lg, ids, w, n, E); else sk_route_variant(v, lg, ids, w, n, E); };
    run();
    sk_wait();
    std::vector<float> probs(E), wref((size_t)n * 8);
    long bad_ids = 0;
    for (int t = 0; t < n; t++) {
        vec_softmax(E, probs.data(), lg + (size_t)t * E);
        int top[8];
        int found = 0;
        for (int e = 0; e < E; e++) {
            if (found == 8 && !(probs[e] > probs[top[7]])) continue;
            int j = found < 8 ? found++ : 7;
            for (; j > 0 && probs[e] > probs[top[j - 1]]; j--) top[j] = top[j - 1];
            top[j] = e;
        }
        float sum = 0;
        for (int i = 0; i < 8; i++) sum += probs[top[i]];
        if (sum < 6.103515625e-5f) sum = 6.103515625e-5f;
        for (int i = 0; i < 8; i++) {
            wref[(size_t)t * 8 + i] = probs[top[i]] / sum;
            bad_ids += ids[(size_t)t * 8 + i] != (uint32_t)top[i];
        }
    }
    cmpacc d;
    cmp_add(d, w, wref.data(), (size_t)n * 8);
    char var[48];
    snprintf(var, sizeof var, "%s", v < 0 ? "default" : sk_route_variant_name(v));
    int ok = y3a_rep("route weights (+ids exact)", var, n, d, EXP_ACC_TOL, bad_ids);
    if (y3a_time() && (n == 1 || n == 1314 || n == 2048)) {
        char shape[48];
        snprintf(shape, sizeof shape, "route n=%d", n);
        y3a_timing("route", shape, var, [&] { run(); }, n > 100 ? 20 : 200);
    }
    sy_free(lg); sy_free(ids); sy_free(w);
    return ok;
}

static int check_route_all(model *m, const std::vector<int> &ns) {
    if (!y3a_case("route")) return 1;
    int ok = 1;
    for (int v = -1; v < sk_route_variants(); v++)
        for (int n : ns) ok &= check_route(m, v, n);
    return ok;
}

// ---- combine ----
static int check_combine(model *m, int v, int n) {
    const int D = m->n_embd;
    float *down = shf((size_t)n * 8 * D), *w = shf((size_t)n * 8), *sd = shf((size_t)n * D), *sg = shf(n), *sa = shf((size_t)n * D), *out = shf((size_t)n * D);
    fillr(down, (size_t)n * 8 * D, 1, 2.0f, true);
    fillr(w, (size_t)n * 8, 2, 0.2f, false);
    fillr(sd, (size_t)n * D, 3, 2.0f, false);
    fillr(sg, n, 4, 6.0f, false);
    fillr(sa, (size_t)n * D, 5, 3.0f, false);
    nanfill(out, (size_t)n * D);
    auto run = [&] { if (v < 0) sk_combine(down, w, sd, sg, sa, out, n, D); else sk_combine_variant(v, down, w, sd, sg, sa, out, n, D); };
    run();
    sk_wait();
    std::vector<float> ref((size_t)n * D);
    for (int t = 0; t < n; t++) {
        const float sig = 1.0f / (1.0f + expf(-sg[t]));
        for (int i = 0; i < D; i++) {
            float o = 0;
            for (int s = 0; s < 8; s++) o = fmaf(w[t * 8 + s], down[((size_t)t * 8 + s) * D + i], o);
            o = fmaf(sig, sd[(size_t)t * D + i], o);
            ref[(size_t)t * D + i] = o + sa[(size_t)t * D + i];
        }
    }
    cmpacc d;
    cmp_add(d, out, ref.data(), (size_t)n * D);
    char var[48];
    snprintf(var, sizeof var, "%s", v < 0 ? "default" : sk_combine_variant_name(v));
    int ok = y3a_rep("combine", var, n, d, EXP_ACC_TOL, 0);
    if (y3a_time() && (n == 1 || n == 1314 || n == 2048)) {
        char shape[48];
        snprintf(shape, sizeof shape, "combine n=%d", n);
        y3a_timing("combine", shape, var, [&] { run(); }, n > 100 ? 20 : 200);
    }
    sy_free(down); sy_free(w); sy_free(sd); sy_free(sg); sy_free(sa); sy_free(out);
    return ok;
}

static int check_combine_all(model *m, const std::vector<int> &ns) {
    if (!y3a_case("combine")) return 1;
    int ok = 1;
    for (int v = -1; v < sk_combine_variants(); v++)
        for (int n : ns) ok &= check_combine(m, v, n);
    return ok;
}

// ---- Y3a round 2: which exp each kernel uses ----------------------------------------------------------------------------------
// exp_acc and exp_poly are both within 1-2 ulp of exp, so a tolerance cannot tell them apart. These cases are bit-exact against a CPU reference built with the
// same port, on inputs where the two ports give different results (the count is logged and must be > 0), so swapping the port at any call site fails one.
static float exp_acc_host(float x) { // the shader's exp_acc (the removed shaders/common.glsl), as the SYCL port
    if (x > 88.72283935546875f) return INFINITY;
    if (x < -103.97207641601562f) return 0.0f;
    const float n = rintf(x * 1.4426950408889634f);
    float r = fmaf(n, -0.693145751953125f, x);
    r = fmaf(n, -1.4286067653302226e-06f, r);
    float p = 1.9841270e-4f;
    p = fmaf(p, r, 1.3888889e-3f);
    p = fmaf(p, r, 8.3333333e-3f);
    p = fmaf(p, r, 4.1666667e-2f);
    p = fmaf(p, r, 1.6666667e-1f);
    p = fmaf(p, r, 0.5f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    const int ni = (int)n;
    return ldexpf(ldexpf(p, ni / 2), ni - ni / 2);
}
static float f_bits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t u_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float exp_poly_host(float x) { // a scalar copy of v_exp (src/quant.c), checked against vec_silu below
    const float z = fmaf(x, f_bits(0x3fb8aa3bu), f_bits(0x4b400000u));
    const float n = z - f_bits(0x4b400000u);
    const float b = fmaf(-n, f_bits(0x35bfbe8eu), fmaf(-n, f_bits(0x3f317200u), x));
    const uint32_t e = u_bits(z) << 23;
    const float k = f_bits(e + 0x3f800000u);
    const float u = b * b;
    const float j = fmaf(fmaf(fmaf(f_bits(0x3c072010u), b, f_bits(0x3d2b9f17u)), u, fmaf(f_bits(0x3e2aaf33u), b, f_bits(0x3efffedbu))), u, f_bits(0x3f7ffff6u) * b);
    if (!(fabsf(n) > 126.0f)) return fmaf(j, k, k);
    const uint32_t g = n <= 0.0f ? 0x82000000u : 0u;
    const float s1 = f_bits(g + 0x7f000000u), s2 = f_bits(e - g);
    if (fabsf(n) > 192.0f) return s1 * s1;
    return fmaf(s2, j, s2) * s1;
}
static int pin_rep(const char *what, const char *var, int n, long bad, long differ) {
    const int ok = bad == 0 && differ > 0;
    fprintf(stderr, "%-34s %-30s n=%-5d device vs same-port CPU reference not bit-equal %ld; values where the two ports differ %ld  %s\n", what, var, n, bad, differ, ok ? "ok" : "FAIL");
    return ok;
}

static int check_exp_sweep() {
    if (!y3a_case("exp")) return 1;
    const size_t n = (size_t)4 << 20;
    float *x = shf(n), *yp = shf(n), *ya = shf(n), *yl = shf(n);
    unsigned seed = 2026;
    size_t k = 0;
    for (; k < n - 64; k++) x[k] = -104.0f + 193.0f * ((float)rand_r(&seed) / (float)RAND_MAX);
    const float edges[] = {0.0f, -0.0f, 1e-30f, -1e-30f, 1e-8f, -1e-8f, 87.3f, -87.3f, 88.72283935546875f, -103.97207641601562f, 126 * 0.6931472f, -126 * 0.6931472f, 133.0f, -133.0f,
                           -150.0f, -200.0f, 100.0f, 1.0f, -1.0f, 0.5f, -0.5f, 20.0f, -20.0f};
    for (float e : edges) {
        x[k++] = e;
        x[k++] = nextafterf(e, 1e30f);
        x[k++] = nextafterf(e, -1e30f);
    }
    while (k < n) x[k++] = 0.0f;
    sk_exp_ports(0, x, yp, n);
    sk_exp_ports(1, x, ya, n);
    sk_wait();
    long bad_poly = 0, bad_acc = 0, bad_silu = 0, far = 0, differ = 0, acc_vs_exp_max = 0;
    std::vector<float> silu(n), sref(n);
    for (size_t i = 0; i < n; i++) {
        const float hp = exp_poly_host(x[i]), ha = exp_acc_host(x[i]);
        bad_poly += u_bits(hp) != u_bits(yp[i]);
        bad_acc += u_bits(ha) != u_bits(ya[i]);
        differ += u_bits(hp) != u_bits(ha);
        const long u = ulp_dist(ha, expf(x[i]));
        if (u > acc_vs_exp_max) acc_vs_exp_max = u;
        far += u > 1;
        sref[i] = x[i] / (1.0f + hp);
    }
    vec_silu((int)n, silu.data(), x);
    // the CPU's v_exp: vec_silu(x) = x / (1 + v_exp(-x)), so the scalar copy is checked at -x
    std::vector<float> xn(n), sn(n);
    for (size_t i = 0; i < n; i++) xn[i] = -x[i];
    for (size_t i = 0; i < n; i++) sn[i] = x[i] / (1.0f + exp_poly_host(xn[i]));
    for (size_t i = 0; i < n; i++) bad_silu += u_bits(sn[i]) != u_bits(silu[i]);
    fprintf(stderr, "exp sweep: %zu inputs in [-104, 89] plus edges; device exp_poly vs host v_exp copy not bit-equal %ld; host v_exp copy vs vec_silu not bit-equal %ld; device exp_acc vs host copy "
                    "not bit-equal %ld; host exp_acc vs glibc expf: max %ld ulp, %ld inputs more than 1 ulp off; inputs where exp_poly and exp_acc differ: %ld (%.1f%%)  %s\n",
            n, bad_poly, bad_silu, bad_acc, acc_vs_exp_max, far, differ, 100.0 * (double)differ / (double)n, bad_poly + bad_silu + bad_acc + far == 0 && differ > 0 ? "ok" : "FAIL");
    int ok = bad_poly + bad_silu + bad_acc + far == 0 && differ > 0;
    // sycl::log against glibc logf on 1 + exp_acc(a), a in [-30, 20] (softplus): measured, not required equal
    float *a = shf(1 << 20), *l = shf(1 << 20);
    for (int i = 0; i < (1 << 20); i++) a[i] = 1.0f + exp_acc_host(-30.0f + 50.0f * ((float)rand_r(&seed) / (float)RAND_MAX));
    sk_exp_ports(2, a, l, 1 << 20);
    sk_wait();
    long log_diff = 0, log_max = 0;
    for (int i = 0; i < (1 << 20); i++) {
        const long u = ulp_dist(l[i], logf(a[i]));
        log_diff += u != 0;
        if (u > log_max) log_max = u;
    }
    fprintf(stderr, "log probe: device sycl::log vs glibc logf on 1 + exp_acc(a), 2^20 inputs: %ld not bit-equal, max %ld ulp\n", log_diff, log_max);
    sy_free(x); sy_free(yp); sy_free(ya); sy_free(yl); sy_free(a); sy_free(l);
    return ok;
}

// ew ops 0, 2 (sigmoid_acc), op 3 (softplus_dev), ew_ssm beta and gamma, combine's sigmoid
static int check_exp_sites_ew(model *m) {
    if (!y3a_case("exp")) return 1;
    int ok = 1;
    const size_t n = (size_t)1 << 20;
    const int d = 256;
    for (int v = -1; v < sk_ew_variants(); v++) {
        char var[48];
        snprintf(var, sizeof var, "%s", v < 0 ? "default" : sk_ew_variant_name(v));
        float *x = shf(n), *y = shf(n), *b = shf(2 * n + 2 * d), *c = shf(d);
        fillr(x, n, 11, 12.0f, false);
        fillr(b, 2 * n + 2 * d, 13, 12.0f, false);
        for (int i = 0; i < d; i++) c[i] = 1.0f;
        // op 2: sigmoid
        {
            std::vector<float> xs(x, x + n);
            memcpy(y, x, n * 4);
            if (v < 0) sk_ew(2, y, y, b, c, n, d); else sk_ew_variant(v, 2, y, y, b, c, n, d);
            sk_wait();
            long bad = 0, differ = 0;
            for (size_t i = 0; i < n; i++) {
                const float ra = 1.0f / (1.0f + exp_acc_host(-xs[i])), rp = 1.0f / (1.0f + exp_poly_host(-xs[i]));
                bad += u_bits(ra) != u_bits(y[i]);
                differ += u_bits(ra) != u_bits(rp);
            }
            ok &= pin_rep("ew op2 sigmoid (exp_acc)", var, (int)(n / 1024), bad, differ);
        }
        // op 0: x * sigmoid(gate)
        {
            memcpy(y, x, n * 4);
            if (v < 0) sk_ew(0, y, y, b, c, n, d); else sk_ew_variant(v, 0, y, y, b, c, n, d);
            sk_wait();
            long bad = 0, differ = 0;
            for (size_t i = 0; i < n; i++) {
                const float g = b[i + (i / d + 1) * d];
                const float ra = x[i] * (1.0f / (1.0f + exp_acc_host(-g))), rp = x[i] * (1.0f / (1.0f + exp_poly_host(-g)));
                bad += u_bits(ra) != u_bits(y[i]);
                differ += u_bits(ra) != u_bits(rp);
            }
            ok &= pin_rep("ew op0 gate sigmoid (exp_acc)", var, (int)(n / 1024), bad, differ);
        }
        // op 3: softplus(x + 0) * 1 : logf(1 + exp_acc(a)) when a <= 20
        {
            for (int i = 0; i < d; i++) b[i] = 0.0f;
            for (size_t i = 0; i < n; i++) x[i] = x[i] * 1.8f; // [-21.6, 21.6]: both branches
            if (v < 0) sk_ew(3, x, y, b, c, n, d); else sk_ew_variant(v, 3, x, y, b, c, n, d);
            sk_wait();
            long bad = 0, differ = 0;
            for (size_t i = 0; i < n; i++) {
                const float a = x[i];
                const float ra = a > 20.0f ? a : logf(1.0f + exp_acc_host(a)), rp = a > 20.0f ? a : logf(1.0f + exp_poly_host(a));
                // sycl::log is not bit-equal to logf (1 ulp on 1.7% of inputs, log probe above), so softplus is pinned on the inputs where the 1-ulp exp difference is amplified
                // by the rounding of 1 + e into 8 or more ulp of the result: there the device must be within 1 ulp of the exp_acc result, and so 7 or more ulp from the exp_poly one
                if (ulp_dist(ra, rp) >= 8) {
                    differ++;
                    bad += ulp_dist(ra, y[i]) > 1;
                }
            }
            ok &= pin_rep("ew op3 softplus (exp_acc, <=1 ulp)", var, (int)(n / 1024), bad, differ);
        }
        sy_free(x); sy_free(y); sy_free(b); sy_free(c);
    }
    // ew_ssm: beta (sigmoid) and gamma (softplus * a) in one launch
    {
        const int V = m->ssm_vheads;
        const size_t nv = (size_t)V * 4096;
        float *beta = shf(nv), *alpha = shf(nv), *gamma = shf(nv), *dt = shf(V), *aa = shf(V), *z = shf(8);
        fillr(beta, nv, 21, 12.0f, false);
        fillr(alpha, nv, 22, 22.0f, false);
        for (int i = 0; i < V; i++) { dt[i] = 0.0f; aa[i] = 1.0f; }
        std::vector<float> b0(beta, beta + nv);
        sk_ew_ssm(beta, alpha, gamma, dt, aa, z, nv, V, 0);
        sk_wait();
        long bad_b = 0, diff_b = 0, bad_g = 0, diff_g = 0;
        for (size_t i = 0; i < nv; i++) {
            const float ra = 1.0f / (1.0f + exp_acc_host(-b0[i])), rp = 1.0f / (1.0f + exp_poly_host(-b0[i]));
            bad_b += u_bits(ra) != u_bits(beta[i]);
            diff_b += u_bits(ra) != u_bits(rp);
            const float a = alpha[i] + 0.0f;
            const float ga = a > 20.0f ? a : logf(1.0f + exp_acc_host(a)), gp = a > 20.0f ? a : logf(1.0f + exp_poly_host(a));
            if (ulp_dist(ga, gp) >= 8) { // as ew op3: pinned where the exp difference is amplified
                diff_g++;
                bad_g += ulp_dist(ga, gamma[i]) > 1;
            }
        }
        ok &= pin_rep("ew_ssm beta sigmoid (exp_acc)", "fused", (int)(nv / 1024), bad_b, diff_b);
        ok &= pin_rep("ew_ssm gamma softplus (exp_acc, <=1ulp)", "fused", (int)(nv / 1024), bad_g, diff_g);
        sy_free(beta); sy_free(alpha); sy_free(gamma); sy_free(dt); sy_free(aa); sy_free(z);
    }
    // combine: routed weights 0, shared_down 1, sa 0: the output is sigmoid(shared_gate)
    for (int v = -1; v < sk_combine_variants(); v++) {
        const int D = m->n_embd, nt = 2048;
        float *down = shf((size_t)nt * 8 * D), *w = shf((size_t)nt * 8), *sd = shf((size_t)nt * D), *sg = shf(nt), *sa = shf((size_t)nt * D), *out = shf((size_t)nt * D);
        fillr(down, (size_t)nt * 8 * D, 1, 2.0f, false);
        for (size_t i = 0; i < (size_t)nt * 8; i++) w[i] = 0.0f;
        for (size_t i = 0; i < (size_t)nt * D; i++) { sd[i] = 1.0f; sa[i] = 0.0f; }
        fillr(sg, nt, 5, 12.0f, false);
        nanfill(out, (size_t)nt * D);
        if (v < 0) sk_combine(down, w, sd, sg, sa, out, nt, D); else sk_combine_variant(v, down, w, sd, sg, sa, out, nt, D);
        sk_wait();
        long bad = 0, differ = 0;
        for (int t = 0; t < nt; t++) {
            const float ra = 1.0f / (1.0f + exp_acc_host(-sg[t])), rp = 1.0f / (1.0f + exp_poly_host(-sg[t]));
            differ += u_bits(ra) != u_bits(rp);
            for (int i = 0; i < D; i++) bad += u_bits(ra) != u_bits(out[(size_t)t * D + i]);
        }
        char var[48];
        snprintf(var, sizeof var, "%s", v < 0 ? "default" : sk_combine_variant_name(v));
        ok &= pin_rep("combine sigmoid (exp_acc)", var, nt, bad, differ);
        sy_free(down); sy_free(w); sy_free(sd); sy_free(sg); sy_free(sa); sy_free(out);
    }
    return ok;
}

// route: both layouts; per token one expert at the max, one at max - d in the same 8-aligned group (so the CPU's double sum adds one float), the rest at max - 200.
static int check_exp_route(model *m) {
    if (!y3a_case("exp")) return 1;
    const int E = m->n_expert, n = 4096;
    int ok = 1;
    float *lg = shf((size_t)n * E);
    uint32_t *ids = (uint32_t *)sy_alloc_shared((size_t)n * 8 * 4 + 64);
    float *w = shf((size_t)n * 8);
    unsigned seed = 4242;
    for (int t = 0; t < n; t++) {
        const float mx = (((float)rand_r(&seed) / (float)RAND_MAX) - 0.5f) * 10.0f, dd = 0.05f + 12.0f * ((float)rand_r(&seed) / (float)RAND_MAX);
        float *r = lg + (size_t)t * E;
        for (int e = 0; e < E; e++) r[e] = mx - 200.0f;
        const int grp = (int)(rand_r(&seed) % (unsigned)(E / 8)), i1 = (int)(rand_r(&seed) % 8), i2 = (i1 + 1 + (int)(rand_r(&seed) % 7)) % 8;
        r[grp * 8 + i1] = mx;
        r[grp * 8 + i2] = mx - dd;
    }
    // references: vec_softmax (the CPU), and the same softmax with each port in float
    auto top8 = [&](const float *probs, float *wt, int *tid) {
        int top[8], found = 0;
        for (int e = 0; e < E; e++) {
            if (found == 8 && !(probs[e] > probs[top[7]])) continue;
            int j = found < 8 ? found++ : 7;
            for (; j > 0 && probs[e] > probs[top[j - 1]]; j--) top[j] = top[j - 1];
            top[j] = e;
        }
        float sum = 0;
        for (int i = 0; i < 8; i++) sum += probs[top[i]];
        if (sum < 6.103515625e-5f) sum = 6.103515625e-5f;
        for (int i = 0; i < 8; i++) { wt[i] = probs[top[i]] / sum; tid[i] = top[i]; }
    };
    std::vector<float> cpu((size_t)n * 8), pol((size_t)n * 8), acc((size_t)n * 8), probs(E);
    std::vector<int> cid((size_t)n * 8);
    long midpoints = 0, differ = 0;
    for (int t = 0; t < n; t++) {
        const float *r = lg + (size_t)t * E;
        vec_softmax(E, probs.data(), r);
        top8(probs.data(), &cpu[(size_t)t * 8], &cid[(size_t)t * 8]);
        for (int pass = 0; pass < 2; pass++) {
            float mx = -INFINITY, s = 0;
            for (int e = 0; e < E; e++) mx = fmaxf(mx, r[e]);
            for (int e = 0; e < E; e++) { probs[e] = pass ? exp_acc_host(r[e] - mx) : exp_poly_host(r[e] - mx); s += probs[e]; }
            const float inv = 1.0f / s;
            for (int e = 0; e < E; e++) probs[e] *= inv;
            int tid[8];
            top8(probs.data(), pass ? &acc[(size_t)t * 8] : &pol[(size_t)t * 8], tid);
        }
        for (int i = 0; i < 8; i++) {
            midpoints += u_bits(pol[(size_t)t * 8 + i]) != u_bits(cpu[(size_t)t * 8 + i]);
            differ += u_bits(acc[(size_t)t * 8 + i]) != u_bits(cpu[(size_t)t * 8 + i]);
        }
    }
    fprintf(stderr, "route pin inputs: %d tokens; the CPU's double-sum vec_softmax weights vs the float-sum exp_poly emulation: %ld of %d not bit-equal (double-rounding midpoints; must be 0); exp_acc emulation vs CPU: %ld not bit-equal\n",
            n, midpoints, n * 8, differ);
    ok &= midpoints == 0;
    for (int v = 0; v < sk_route_variants(); v++) {
        memset(ids, 0xff, (size_t)n * 8 * 4);
        nanfill(w, (size_t)n * 8);
        sk_route_variant(v, lg, ids, w, n, E);
        sk_wait();
        long bad = 0;
        for (size_t i = 0; i < (size_t)n * 8; i++) bad += u_bits(w[i]) != u_bits(cpu[i]) || ids[i] != (uint32_t)cid[i];
        char nm[64];
        snprintf(nm, sizeof nm, "route softmax (%s)", v == 0 ? "route.comp layout, exp_poly" : "sub-group layout, exp_poly");
        ok &= pin_rep(nm, sk_route_variant_name(v), n, bad, differ);
    }
    sy_free(lg); sy_free(ids); sy_free(w);
    return ok;
}

// gdn decay of every layout: beta 0 leaves the state at state * exp_acc(gamma) per token
static int check_exp_gdn(model *m) {
    if (!y3a_case("exp")) return 1;
    const int S = m->ssm_state, G = m->ssm_groups, V = m->ssm_vheads, ch = m->ssm_inner + 2 * G * S, n = 8;
    int ok = 1;
    float *conv = shf((size_t)n * ch), *gamma = shf((size_t)n * V), *beta = shf((size_t)n * V), *out = shf((size_t)n * V * S), *state = shf((size_t)V * S * S);
    fillr(conv, (size_t)n * ch, 31, 1.0f, false);
    fillr(gamma, (size_t)n * V, 32, 1.5f, false);
    for (size_t i = 0; i < (size_t)n * V; i++) beta[i] = 0.0f;
    std::vector<float> st0((size_t)V * S * S), ra((size_t)V * S * S), rp((size_t)V * S * S);
    unsigned seed = 77;
    for (auto &x : st0) { do x = (((float)rand_r(&seed) / (float)RAND_MAX) - 0.5f) * 2.0f; while (x == 0.0f); }
    ra = st0;
    rp = st0;
    for (int t = 0; t < n; t++)
        for (int h = 0; h < V; h++) {
            const float da = exp_acc_host(gamma[(size_t)t * V + h]), dp = exp_poly_host(gamma[(size_t)t * V + h]);
            for (int i = 0; i < S * S; i++) {
                ra[(size_t)h * S * S + i] *= da;
                rp[(size_t)h * S * S + i] *= dp;
            }
        }
    long differ = 0;
    for (size_t i = 0; i < ra.size(); i++) differ += u_bits(ra[i]) != u_bits(rp[i]);
    for (int v = -1; v < sk_gdn_variants(); v++) {
        memcpy(state, st0.data(), st0.size() * 4);
        if (v < 0) sk_gdn(state, conv, gamma, beta, out, n, G, V, ch); else sk_gdn_variant(v, state, conv, gamma, beta, out, n, G, V, ch);
        sk_wait();
        long bad = 0;
        for (size_t i = 0; i < ra.size(); i++) bad += u_bits(ra[i]) != u_bits(state[i]);
        char var[64];
        snprintf(var, sizeof var, "%s", v < 0 ? "default" : sk_gdn_variant_name(v));
        ok &= pin_rep("gdn decay (exp_acc), state", var, n, bad, differ);
    }
    sy_free(conv); sy_free(gamma); sy_free(beta); sy_free(out); sy_free(state);
    return ok;
}

static int check_y3a(model *m) {
    std::vector<int> ns = {1, 13, 97, 512, 2048};
    if (y3a_time()) ns.push_back(1314);
    const int nmax = getenv("SYCL_CHECK_NMAX") ? atoi(getenv("SYCL_CHECK_NMAX")) : MAX_N;
    std::vector<int> use;
    for (int n : ns) if (n <= nmax) use.push_back(n);
    int ok = 1;
    ok &= check_exp_sweep();
    ok &= check_exp_sites_ew(m);
    ok &= check_exp_route(m);
    ok &= check_exp_gdn(m);
    ok &= check_rmsnorm_all(m, use);
    ok &= check_gated_quant(m);
    ok &= check_rms_real(m);
    ok &= check_ew_all(m, use);
    ok &= check_ew_fused(m, use);
    ok &= check_conv_all(m, use);
    ok &= check_gdn_all(m, use);
    ok &= check_rope_all(m, use);
    ok &= check_route_all(m, use);
    ok &= check_combine_all(m, use);
    return ok;
}

// ---- Y3b: attention (kernels_attn.cpp) against the CPU's scan (src/model.c scan_cells / softmax_cells / mix_dims, copied with the quant.c kernels) ----
// Real-shaped random data (fixed seed): K, V in sluice's F16 KV layout, q floats; score std about 2 with spikes (the running max moves), so the
// online softmax rescales. Contexts (pos0 + n) 64, 1314, 8192, 32768, 131072 for n = 1, 13, 97, 512, 2048 (n <= context), plus prefix-0 batches. A few
// tokens per case are checked against the CPU (all outputs are checked finite: the output starts NaN-filled), cells past the last valid one hold NaN.
// The error is max over (token, head) of max |dev - ref| / max |ref| of that head; the Vulkan path's math (float, 256-cell chunks, vec4 lanes)
// is reimplemented on the host and measured on the same inputs.
// Bound of the SYCL kernel's error against the CPU's, growing with the context (float sums over the cells; measured in results.md SYCL Y3b): the Vulkan
// path's math has the same growth. And at most ATTN_VK_SLACK times the Vulkan emulation's error on the same case, plus 2e-6.
static double attn_tol(int ctx) { return 4e-6 + 1e-9 * ctx; }
static const double ATTN_VK_SLACK = 1.5; // measured worst ratio 1.5 (1,314 cells, n 13: 3.6e-6 vs 2.4e-6), plus the 2e-6
// Long contexts (>= 32,768 cells) also against the exact double result: SYCL <= ATTN_X_F x (Vulkan math vs exact) + ATTN_X_A, with the default split and with one split.
static const double ATTN_X_F = 2.5, ATTN_X_A = 2e-6;

static void cpu_attn_scan(const uint16_t *kk, const uint16_t *kv, int n_ctx, int D, int kh, const float *q, int ncells, float *out) { // q: 8 rows of D
    std::vector<float> s((size_t)ncells * 8);
    const uint16_t *K = kk + (size_t)kh * n_ctx * D;
    const float kq_scale = 1.0f / sqrtf((float)D);
    float mx[8];
    for (int j = 0; j < 8; j++) mx[j] = -INFINITY;
    for (int r = 0; r < ncells; r++) {
        float *sr = s.data() + (size_t)r * 8;
        dot_f16_f32_x8(D, K + (size_t)r * D, q, D, sr);
        for (int j = 0; j < 8; j++) {
            sr[j] *= kq_scale;
            if (sr[j] > mx[j]) mx[j] = sr[j];
        }
    }
    const int chunks = (ncells + 1023) / 1024;
    std::vector<double> cs((size_t)chunks * 8, 0.0);
    for (int c = 0; c < chunks; c++) {
        const int r0 = c * 1024, r1 = std::min(r0 + 1024, ncells);
        softmax_cells_x8(r1 - r0, s.data() + (size_t)r0 * 8, mx, cs.data() + (size_t)c * 8);
    }
    float isum[8];
    for (int j = 0; j < 8; j++) {
        double sum = 0;
        for (int c = 0; c < chunks; c++) sum += cs[(size_t)c * 8 + j];
        isum[j] = (float)(1.0 / sum);
    }
    memset(out, 0, 8 * (size_t)D * 4);
    for (int sl = 0; sl < D / 32; sl++) {
        const uint16_t *V = kv + (((size_t)kh * (D / 32) + sl) * n_ctx) * 32;
        for (int r = 0; r < ncells; r++) {
            float a[8];
            for (int j = 0; j < 8; j++) a[j] = s[(size_t)r * 8 + j] * isum[j];
            mad_f16_x8(32, out + sl * 32, D, V + (size_t)r * 32, a);
        }
    }
}

static float h2f(uint16_t h) { return _cvtsh_ss(h); }
// Host emulation of the math of the removed Vulkan backend's shaders (attn_score, attn_reduce, attn_softmax, attn_mix), in float: a test
// oracle only (no Vulkan code is built or linked), kept because the SYCL error bounds below are stated against it.
static void vk_attn_scan(const uint16_t *kk, const uint16_t *kv, int n_ctx, int D, int kh, const float *q, int ncells, float *out) {
    std::vector<float> s((size_t)ncells * 8);
    const uint16_t *K = kk + (size_t)kh * n_ctx * D;
    const float scale = 1.0f / sqrtf((float)D);
    const int R = (ncells + 255) / 256;
    for (int r = 0; r < ncells; r++) {
        for (int j = 0; j < 8; j++) {
            float acc[4] = {0, 0, 0, 0};
            for (int d = 0; d < D / 8; d++)
                for (int i = 0; i < 4; i++) {
                    acc[i] = fmaf(h2f(K[(size_t)r * D + 8 * d + i]), q[j * D + 8 * d + i], acc[i]);
                    acc[i] = fmaf(h2f(K[(size_t)r * D + 8 * d + 4 + i]), q[j * D + 8 * d + 4 + i], acc[i]);
                }
            s[(size_t)r * 8 + j] = (acc[0] + acc[1] + acc[2] + acc[3]) * scale;
        }
    }
    float top[8], isum[8];
    for (int j = 0; j < 8; j++) {
        top[j] = -INFINITY;
        for (int r = 0; r < ncells; r++) top[j] = std::max(top[j], s[(size_t)r * 8 + j]);
    }
    for (size_t i = 0; i < s.size(); i++) s[i] = exp_acc_host(s[i] - top[i % 8]);
    auto tree = [](float *v) { // red[t] += red[t + k], k = 128 .. 1
        for (int k = 128; k > 0; k >>= 1)
            for (int t = 0; t < k; t++) v[t] += v[t + k];
        return v[0];
    };
    for (int j = 0; j < 8; j++) {
        std::vector<float> cs(R);
        for (int g = 0; g < R; g++) {
            float v[256];
            for (int t = 0; t < 256; t++) v[t] = g * 256 + t < ncells ? s[(size_t)(g * 256 + t) * 8 + j] : 0.0f;
            cs[g] = tree(v);
        }
        float v[256];
        for (int t = 0; t < 256; t++) {
            v[t] = 0;
            for (int g = t; g < R; g += 256) v[t] += cs[g];
        }
        isum[j] = 1.0f / tree(v);
    }
    for (int j = 0; j < 8; j++)
        for (int d = 0; d < D; d++) {
            const uint16_t *V = kv + (((size_t)kh * (D / 32) + d / 32) * n_ctx) * 32 + d % 32;
            float tot = 0;
            for (int g = 0; g < R; g++) {
                float acc = 0;
                for (int r = g * 256; r < std::min(g * 256 + 256, ncells); r++) acc = fmaf(s[(size_t)r * 8 + j] * isum[j], h2f(V[(size_t)r * 32]), acc);
                tot += acc;
            }
            out[j * D + d] = tot;
        }
}

// Double-precision attention of one scan (exact up to the F16 inputs): shows how far the CPU's own float result is from the truth.
static void exact_attn_scan(const uint16_t *kk, const uint16_t *kv, int n_ctx, int D, int kh, const float *q, int ncells, float *out) {
    std::vector<double> s((size_t)ncells * 8);
    const uint16_t *K = kk + (size_t)kh * n_ctx * D;
    std::vector<float> kf(D);
    for (int r = 0; r < ncells; r++) {
        f16_to_f32(D, kf.data(), K + (size_t)r * D);
        for (int j = 0; j < 8; j++) {
            double a = 0;
            for (int d = 0; d < D; d++) a += (double)kf[d] * (double)q[j * D + d];
            s[(size_t)r * 8 + j] = a / 16.0 * (D == 256 ? 1.0 : 16.0 / sqrt((double)D));
        }
    }
    for (int j = 0; j < 8; j++) {
        double mx = -INFINITY, sum = 0;
        for (int r = 0; r < ncells; r++) mx = std::max(mx, s[(size_t)r * 8 + j]);
        for (int r = 0; r < ncells; r++) { s[(size_t)r * 8 + j] = exp(s[(size_t)r * 8 + j] - mx); sum += s[(size_t)r * 8 + j]; }
        for (int r = 0; r < ncells; r++) s[(size_t)r * 8 + j] /= sum;
    }
    std::vector<double> acc((size_t)8 * D, 0.0);
    std::vector<float> vf(32);
    for (int sl = 0; sl < D / 32; sl++) {
        const uint16_t *V = kv + (((size_t)kh * (D / 32) + sl) * n_ctx) * 32;
        for (int r = 0; r < ncells; r++) {
            f16_to_f32(32, vf.data(), V + (size_t)r * 32);
            for (int j = 0; j < 8; j++)
                for (int i = 0; i < 32; i++) acc[(size_t)j * D + sl * 32 + i] += s[(size_t)r * 8 + j] * (double)vf[i];
        }
    }
    for (size_t i = 0; i < acc.size(); i++) out[i] = (float)acc[i];
}

struct attn_data {
    int n_ctx, D, HK, H;
    uint16_t *kk, *kv;
};

static attn_data attn_make(int n_ctx) {
    attn_data a = {n_ctx, 256, 2, 16, nullptr, nullptr};
    const size_t kvn = (size_t)a.HK * n_ctx * a.D;
    a.kk = (uint16_t *)sy_alloc_shared(kvn * 2 + 64);
    a.kv = (uint16_t *)sy_alloc_shared(kvn * 2 + 64);
    if (!a.kk || !a.kv) die("sycl check: attention KV of %d cells: %s", n_ctx, sy_error());
    std::vector<float> tmp(256);
    unsigned seed = 12345;
    for (int kh = 0; kh < a.HK; kh++)
        for (int c = 0; c < n_ctx; c++) {
            const float sp = c % 331 == 7 ? 3.0f : 1.0f;
            for (int i = 0; i < 256; i++) tmp[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * 5.0f * sp;
            f32_to_f16(256, a.kk + ((size_t)kh * n_ctx + c) * 256, tmp.data());
            for (int sl = 0; sl < 8; sl++) {
                for (int i = 0; i < 32; i++) tmp[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * 2.0f;
                f32_to_f16(32, a.kv + (((size_t)kh * 8 + sl) * n_ctx + c) * 32, tmp.data());
            }
        }
    return a;
}

struct attn_err { double sycl = 0, vk = 0, elem = 0; };

// One case: pos0, n. Returns ok. variants: all (or only the default when all_var is false).
static int check_attn_case(const attn_data &a, int pos0, int n, bool all_var, int nsplit) {
    const int D = a.D, H = a.H, HK = a.HK, ctx = pos0 + n;
    float *q = shf((size_t)n * H * D), *out = shf((size_t)n * H * D);
    fillr(q, (size_t)n * H * D, 777u + (unsigned)n, 2.5f, true);
    // cells past the last valid one: NaN halves (not for a context that fills the cache)
    const uint16_t nanh = 0x7e00;
    std::vector<uint16_t> save_k, save_v;
    const int pad = std::min(a.n_ctx - ctx, 80);
    for (int kh = 0; kh < HK && pad > 0; kh++) {
        for (int c = ctx; c < ctx + pad; c++) {
            for (int i = 0; i < 256; i++) { save_k.push_back(a.kk[((size_t)kh * a.n_ctx + c) * 256 + i]); a.kk[((size_t)kh * a.n_ctx + c) * 256 + i] = nanh; }
            for (int sl = 0; sl < 8; sl++)
                for (int i = 0; i < 32; i++) { const size_t o = (((size_t)kh * 8 + sl) * a.n_ctx + c) * 32 + i; save_v.push_back(a.kv[o]); a.kv[o] = nanh; }
        }
    }
    // tokens to check
    std::vector<int> toks;
    const int ns = ctx > 4096 ? 4 : 10;
    for (int i = 0; i < ns; i++) toks.push_back(i == 0 ? 0 : i == 1 ? n - 1 : (int)((long)(i - 1) * (n - 1) / (ns - 1)));
    std::sort(toks.begin(), toks.end());
    toks.erase(std::unique(toks.begin(), toks.end()), toks.end());
    std::vector<float> ref((size_t)toks.size() * HK * 8 * D), vkr(ref.size());
    std::vector<float> exa(ref.size());
    for (size_t ti = 0; ti < toks.size(); ti++)
        for (int kh = 0; kh < HK; kh++) exact_attn_scan(a.kk, a.kv, a.n_ctx, D, kh, q + ((size_t)toks[ti] * H + (size_t)kh * 8) * D, pos0 + toks[ti] + 1, exa.data() + ((size_t)ti * HK + kh) * 8 * D);
    attn_err e;
    for (size_t ti = 0; ti < toks.size(); ti++)
        for (int kh = 0; kh < HK; kh++) {
            const float *qr = q + ((size_t)toks[ti] * H + (size_t)kh * 8) * D;
            cpu_attn_scan(a.kk, a.kv, a.n_ctx, D, kh, qr, pos0 + toks[ti] + 1, ref.data() + ((size_t)ti * HK + kh) * 8 * D);
            if (ti < (ctx > 4096 ? 2u : 4u) || ti + 1 == toks.size())
                vk_attn_scan(a.kk, a.kv, a.n_ctx, D, kh, qr, pos0 + toks[ti] + 1, vkr.data() + ((size_t)ti * HK + kh) * 8 * D);
            else
                memcpy(vkr.data() + ((size_t)ti * HK + kh) * 8 * D, ref.data() + ((size_t)ti * HK + kh) * 8 * D, 8 * (size_t)D * 4);
        }
    const float *refp = ref.data();
    auto rel = [&](const float *dev, size_t ti, int kh, double *elem) { // max over heads of max|dev-ref| / max|ref|
        double worst = 0;
        for (int j = 0; j < 8; j++) {
            const float *r = refp + (((size_t)ti * HK + kh) * 8 + j) * D;
            double mr = 0, md = 0;
            for (int d = 0; d < D; d++) mr = std::max(mr, (double)fabsf(r[d]));
            for (int d = 0; d < D; d++) {
                double df = fabs((double)dev[j * D + d] - r[d]);
                if (std::isnan(dev[j * D + d])) df = INFINITY;
                md = std::max(md, df);
                if (fabs(r[d]) > 0.05 * mr) *elem = std::max(*elem, df / fabs(r[d]));
            }
            worst = std::max(worst, md / mr);
        }
        return worst;
    };
    for (size_t ti = 0; ti < toks.size(); ti++)
        for (int kh = 0; kh < HK; kh++) {
            double el = 0;
            e.vk = std::max(e.vk, rel(vkr.data() + ((size_t)ti * HK + kh) * 8 * D, ti, kh, &el));
        }
    int ok = 1;
    // errors against the exact (double) result: the CPU's float path, the Vulkan math, and below the SYCL kernel
    double cpu_x = 0, vk_x = 0;
    {
        const float *save = refp;
        refp = exa.data();
        for (size_t ti = 0; ti < toks.size(); ti++)
            for (int kh = 0; kh < HK; kh++) {
                double el = 0;
                cpu_x = std::max(cpu_x, rel(save + ((size_t)ti * HK + kh) * 8 * D, ti, kh, &el));
                vk_x = std::max(vk_x, rel(vkr.data() + ((size_t)ti * HK + kh) * 8 * D, ti, kh, &el));
            }
        refp = save;
    }
    const sk_attn_args p = {q, a.kk, a.kv, out, n, pos0, H, HK, D, a.n_ctx};
    const int nv = all_var ? sk_attn_variants() : 1;
    for (int vi = -1; vi < nv; vi++) {
        if (vi >= 0 && !all_var) break;
        if (all_var && vi < 0) continue;
        nanfill(out, (size_t)n * H * D);
        auto run = [&] {
            if (vi < 0 && nsplit < 0) sk_attn(&p);
            else sk_attn_variant(vi < 0 ? sk_attn_default(n) : vi, &p, nsplit < 0 ? 0 : nsplit);
        };
        run();
        sk_wait();
        size_t nonfinite = 0;
        for (size_t i = 0; i < (size_t)n * H * D; i++) nonfinite += !std::isfinite(out[i]);
        attn_err ev;
        ev.vk = e.vk;
        double sy_x = 0;
        {
            const float *save = refp;
            refp = exa.data();
            for (size_t ti = 0; ti < toks.size(); ti++)
                for (int kh = 0; kh < HK; kh++) {
                    double el = 0;
                    sy_x = std::max(sy_x, rel(out + ((size_t)toks[ti] * H + (size_t)kh * 8) * D, ti, kh, &el));
                }
            refp = save;
        }
        for (size_t ti = 0; ti < toks.size(); ti++)
            for (int kh = 0; kh < HK; kh++) ev.sycl = std::max(ev.sycl, rel(out + ((size_t)toks[ti] * H + (size_t)kh * 8) * D, ti, kh, &ev.elem));
        const bool good = nonfinite == 0 && ev.sycl <= attn_tol(ctx) && ev.sycl <= ATTN_VK_SLACK * ev.vk + 2e-6 && (ctx < 32768 || sy_x <= ATTN_X_F * vk_x + ATTN_X_A);
        char var[64];
        snprintf(var, sizeof var, "%s%s", vi < 0 || !all_var ? "default" : sk_attn_variant_name(vi), nsplit >= 0 ? " split" : "");
        fprintf(stderr, "attention %-26s pos0=%-6d n=%-5d split=%-3d  sycl err %.2e  vulkan-math err %.2e  worst element(>5%% of max) %.2e  non-finite %zu  | vs exact(double): sycl %.2e cpu %.2e vulkan-math %.2e  %s\n", var, pos0, n, nsplit, ev.sycl, ev.vk, ev.elem, nonfinite, sy_x, cpu_x, vk_x,
                good ? "ok" : "FAIL");
        ok &= good;
        if (!good && getenv("SYCL_CHECK_DEBUG")) for (int j = 0; j < 8; j++) {
            fprintf(stderr, "  head %d:", j);
            for (int d = 0; d < 6; d++) fprintf(stderr, " %.4f/%.4f", out[((size_t)toks[0] * H) * D + (size_t)j * D + d], ref[(size_t)j * D + d]);
            fprintf(stderr, "\n");
        }
        if (y3a_time() && (n == 1 || n == 2048 || ctx == 1314) && (nsplit < 0)) {
            char shape[64];
            snprintf(shape, sizeof shape, "attention ctx=%d n=%d", ctx, n);
            y3a_timing("attention", shape, var, run, n > 100 ? (ctx > 20000 ? 3 : 10) : 50);
        }
    }
    // restore the cells
    size_t ik = 0, iv = 0;
    for (int kh = 0; kh < HK && pad > 0; kh++)
        for (int c = ctx; c < ctx + pad; c++) {
            for (int i = 0; i < 256; i++) a.kk[((size_t)kh * a.n_ctx + c) * 256 + i] = save_k[ik++];
            for (int sl = 0; sl < 8; sl++)
                for (int i = 0; i < 32; i++) a.kv[(((size_t)kh * 8 + sl) * a.n_ctx + c) * 32 + i] = save_v[iv++];
        }
    sy_free(q);
    sy_free(out);
    return ok;
}

// SYCL_CHECK_ATTN_BENCH="ctx,n[,variant[,nsplit]]": times the kernel only (no reference) on random data of that shape; variant -1: every variant, -2: the
// default selection (sk_attn). The repetitions fill about 1.5 s of GPU time, so a 20 ms clock sampler sees the clock state of the measurement.
static void attn_bench(const char *spec) {
    int ctx = 8192, n = 2048, var = -1, ns = 0;
    sscanf(spec, "%d,%d,%d,%d", &ctx, &n, &var, &ns);
    const attn_data a = attn_make(ctx);
    float *q = shf((size_t)n * a.H * a.D), *out = shf((size_t)n * a.H * a.D);
    fillr(q, (size_t)n * a.H * a.D, 5u, 2.5f, true);
    const sk_attn_args p = {q, a.kk, a.kv, out, n, ctx - n, a.H, a.HK, a.D, a.n_ctx};
    for (int v = (var == -1 ? 0 : var == -2 ? -2 : var); v < (var == -1 ? sk_attn_variants() : var == -2 ? -1 : var + 1); v++) {
        auto run = [&] {
            if (v == -2) sk_attn(&p);
            else sk_attn_variant(v, &p, ns);
        };
        run();
        sk_wait();
        const double est = time_us(run, 5);
        const int reps = (int)std::min(2000.0, std::max(5.0, 1.5e6 / est));
        const double us = time_us(run, reps);
        fprintf(stderr, "BENCH ctx=%d n=%d split=%d %-18s %.1f us (%d reps)\n", ctx, n, ns, v == -2 ? "default" : sk_attn_variant_name(v), us, reps);
    }
}

// The softmax's exp must be the exp_acc port bit for bit (not exp_poly, not native::exp): a sweep over the whole range, with the number of inputs where
// the two ports differ (the pin: a kernel using exp_poly fails here).
static int check_attn_exp() {
    const size_t n = 1 << 20;
    float *x = shf(n), *y = shf(n);
    unsigned seed = 99;
    for (size_t i = 0; i < n; i++) {
        float v = ((float)rand_r(&seed) / (float)RAND_MAX) * -110.0f;
        if (i % 7 == 0) v = -((float)rand_r(&seed) / (float)RAND_MAX) * 20.0f;
        if (i % 1000 == 0) v = -0.0f - (float)(i / 1000) * 0.0625f;
        x[i] = v;
    }
    nanfill(y, n);
    sk_attn_exp(x, y, n);
    sk_wait();
    long bad = 0, differ = 0;
    for (size_t i = 0; i < n; i++) {
        const float r = exp_acc_host(x[i]), pl = exp_poly_host(x[i]);
        bad += memcmp(&r, &y[i], 4) != 0;
        differ += memcmp(&r, &pl, 4) != 0;
    }
    const int ok = bad == 0 && differ > 1000;
    fprintf(stderr, "attention softmax exp = exp_acc port bit for bit: %ld of %zu inputs differ; inputs where exp_poly differs from exp_acc (pin) %ld  %s\n", bad, n, differ, ok ? "ok" : "FAIL");
    sy_free(x);
    sy_free(y);
    return ok;
}

static int check_y3b(model *m) {
    (void)m;
    if (getenv("SYCL_CHECK_ATTN_BENCH")) { attn_bench(getenv("SYCL_CHECK_ATTN_BENCH")); return 1; }
    if (!y3a_case("attention")) return 1;
    const int ctxmax = getenv("SYCL_CHECK_CTXMAX") ? atoi(getenv("SYCL_CHECK_CTXMAX")) : 131072;
    const int nmax = getenv("SYCL_CHECK_NMAX") ? atoi(getenv("SYCL_CHECK_NMAX")) : MAX_N;
    const attn_data a = attn_make(ctxmax);
    int ok = 1;
    if (getenv("SYCL_CHECK_ONE")) { int p0 = 0, n1 = 1, ns = -1, v = -1; sscanf(getenv("SYCL_CHECK_ONE"), "%d,%d,%d,%d", &p0, &n1, &ns, &v); ok &= check_attn_case(a, p0, n1, v >= 0, ns); return ok; }
    ok &= check_attn_exp();
    const bool all_var = !getenv("SYCL_CHECK_ATTN_DEFAULT_ONLY");
    for (int ctx : {64, 1314, 8192, 32768, 131072}) {
        if (ctx > ctxmax) continue;
        for (int n : {1, 13, 97, 512, 2048}) {
            if (n > ctx || n > nmax) continue;
            // the full variant sweep on the small and medium contexts; the largest only the default, to bound the run time
            ok &= check_attn_case(a, ctx - n, n, all_var && ctx <= 8192, -1);
            if (ctx > 8192 || (n > 13 && ctx > 1314)) continue;
        }
    }
    // prefix 0 (the batch starts the cache), partial tiles, forced splits
    for (int n : {97, 512, 2048})
        if (n <= ctxmax && n <= nmax) ok &= check_attn_case(a, 0, n, n <= 512 && all_var, -1);
    if (getenv("SYCL_CHECK_DEBUG")) { int c = atoi(getenv("SYCL_CHECK_DEBUG")); ok &= check_attn_case(a, c - 1, 1, true, -1); return ok; }
    for (int ctx : {32768, 131072})
        for (int n : {1, 13, 97, 512, 2048})
            if (ctx <= ctxmax && n <= nmax) ok &= check_attn_case(a, ctx - n, n, false, 1);
    ok &= check_attn_case(a, 1301, 13, false, 1);
    ok &= check_attn_case(a, 1301, 13, false, 3);
    ok &= check_attn_case(a, 1313, 1, false, 7);
    ok &= check_attn_case(a, 0, 1, false, 4);
    ok &= check_attn_case(a, 63, 1, false, 2);
    if (ctxmax >= 8192) ok &= check_attn_case(a, 8191, 1, false, 16);
    sy_free(a.kk);
    sy_free(a.kv);
    return ok;
}

// Y5f: planar IQ3_S routed-expert rows (sk_iq3s_repack, SK_PLANAR). (1) The repack is a permutation and unpack is its exact inverse. (2) Every sk_mm_experts2 /
// sk_mm_experts_variant call on planar copies of a real layer's gate/up slots writes the same bits as the call on the GGUF-layout slots: the decode (1-3 tokens,
// the few-member kernel), 70 members of one expert, 300 members of each of three experts, and every configuration up to "expert hybrid" (the pre and fused
// kernels). (3) The planar path really ran (sk_experts_planar_last), and the GGUF-layout call did not report it.
static int check_y5f_layer(model *m, const bigbufs &bb, int il, const char *what, const int *eids, const int *cnt, int ne, bool few) {
    const layer *l = &m->layers[il];
    const int D = m->n_embd, F = m->n_ff;
    expert_cache *cache = m->caches[m->layer_cache[il]];
    std::vector<expert_ptrs> ptr((size_t)ne);
    ec_acquire(cache, m->layer_local[il], eids, ne, 0, ptr.data());
    const size_t rb = gguf_row_bytes(T_IQ3_S, D), mat = rb * (size_t)F;
    const void *tab_o[2][8], *tab_p[2][8];
    for (int g = 0; g < ne; g++)
        for (int w = 0; w < 2; w++) {
            const uint8_t *src = w ? ptr[(size_t)g].up : ptr[(size_t)g].gate;
            uint8_t *o = (uint8_t *)sy_alloc_shared(mat), *p = (uint8_t *)sy_alloc_shared(mat);
            if (!o || !p) die("sycl check: y5f copies: %s", sy_error());
            memcpy(o, src, mat);
            memcpy(p, src, mat);
            sk_iq3s_repack(p, (size_t)F, (uint32_t)D);
            std::vector<uint8_t> back(p, p + mat);
            sk_iq3s_unpack(back.data(), (size_t)F, (uint32_t)D);
            if (memcmp(back.data(), o, mat) != 0 || memcmp(p, o, mat) == 0) {
                fprintf(stderr, "%-52s repack round trip / permutation FAIL (expert %d %s)\n", what, eids[g], w ? "up" : "gate");
                ec_release(cache);
                return 0;
            }
            tab_o[w][g] = o;
            tab_p[w][g] = p;
        }
    int start[9] = {0}, total = 0;
    for (int g = 0; g < ne; g++) start[g + 1] = total += cnt[g];
    const int n_in_rows = total;
    for (int mb = 0; mb < total; mb++) bb.in_idx[mb] = bb.out_idx[mb] = (uint32_t)mb;
    for (int g = 0; g < ne; g++) {
        bb.table[g] = tab_o[0][g];
        bb.table[ne + g] = tab_o[1][g];
        bb.table[2 * ne + g] = tab_p[0][g];
        bb.table[3 * ne + g] = tab_p[1][g];
    }
    fill_inputs(bb.x, n_in_rows, D, (unsigned)(il * 31 + total));
    quant_batch(T_IQ3_S, bb, n_in_rows, D);
    const uint32_t n_tiles = build_tiles(bb.tiles, start, ne, SK_TILE);
    const size_t plane = (size_t)total * F;
    float *y[4];
    for (int k = 0; k < 4; k++) {
        y[k] = bb.y + k * plane;
        for (size_t i = 0; i < plane; i++) y[k][i] = NAN;
    }
    int ok = 1;
    // the default pick, gate + up in one call
    sk_mm_experts2(T_IQ3_S, T_IQ3_S, bb.table, bb.table + ne, bb.tiles, (int)n_tiles, bb.in_idx, bb.out_idx, rb, rb, nullptr, bb.q, bb.d, y[0], y[1], D, F, F);
    const int last_o = sk_experts_last(), pl_o = sk_experts_planar_last();
    sk_wait();
    sk_mm_experts2(T_IQ3_S | SK_PLANAR, T_IQ3_S | SK_PLANAR, bb.table + 2 * ne, bb.table + 3 * ne, bb.tiles, (int)n_tiles, bb.in_idx, bb.out_idx, rb, rb, nullptr, bb.q, bb.d, y[2], y[3], D, F, F);
    const int last_p = sk_experts_last(), pl_p = sk_experts_planar_last();
    sk_wait();
    const long bad = bits_differ(y[0], y[2], plane) + bits_differ(y[1], y[3], plane);
    long nan = 0;
    for (size_t i = 0; i < plane; i++) nan += std::isnan(y[2][i]) || std::isnan(y[3][i]);
    const bool kernel_ok = last_p == last_o && (last_p == SK_EXP_MV) == few;
    fprintf(stderr, "%-52s %d members %d experts: bits differing from the GGUF layout %ld (NaN %ld), kernel %s, planar ran %d (GGUF call %d)  %s\n", what, total, ne, bad, nan,
            last_p == SK_EXP_MV ? "mv" : "mm", pl_p, pl_o, bad || nan || !kernel_ok || pl_p != 1 || pl_o != 0 ? "FAIL" : "ok");
    ok &= !bad && !nan && kernel_ok && pl_p == 1 && pl_o == 0;
    if (getenv("SYCL_CHECK_TIME") && few) { // Y5f: gate+up of the decode, GGUF layout against planar, back to back, GB/s of the weights read
        auto go = [&] { sk_mm_experts2(T_IQ3_S, T_IQ3_S, bb.table, bb.table + ne, bb.tiles, (int)n_tiles, bb.in_idx, bb.out_idx, rb, rb, nullptr, bb.q, bb.d, y[0], y[1], D, F, F); };
        auto gp = [&] { sk_mm_experts2(T_IQ3_S | SK_PLANAR, T_IQ3_S | SK_PLANAR, bb.table + 2 * ne, bb.table + 3 * ne, bb.tiles, (int)n_tiles, bb.in_idx, bb.out_idx, rb, rb, nullptr, bb.q, bb.d, y[2], y[3], D, F, F); };
        double a1 = 1e9, a2 = 1e9;
        for (int r = 0; r < 5; r++) { a1 = std::min(a1, time_us(go, 20)); a2 = std::min(a2, time_us(gp, 20)); }
        const double bytes = (double)ne * 2 * static_cast<double>(mat);
        fprintf(stderr, "  TIME y5f layer %d gate+up of %d experts: GGUF layout %.1f us (%.1f GB/s), planar %.1f us (%.1f GB/s)\n", il, ne, a1, bytes / a1 * 1e-3, a2, bytes / a2 * 1e-3);
    }
    // every configuration through the matrix unit's kernels (sweep-only designs past "expert hybrid" excluded)
    const int nv = find_variant(T_IQ3_S, "expert hybrid: single-tile 1x4 + shared decode 4 rows x 4 tiles") + 1;
    for (int v = 0; v < nv; v++) {
        for (int k = 0; k < 4; k++)
            for (size_t i = 0; i < plane; i++) y[k][i] = NAN;
        // "pre" configurations decode every group 0..groups-1 (all have tiles here)
        sk_mm_experts_variant(T_IQ3_S, v, bb.table, bb.tiles, (int)n_tiles, bb.in_idx, bb.out_idx, rb, nullptr, bb.q, bb.d, y[0], D, F, F);
        const int pl0 = sk_experts_planar_last();
        sk_wait();
        sk_mm_experts_variant(T_IQ3_S | SK_PLANAR, v, bb.table + 2 * ne, bb.tiles, (int)n_tiles, bb.in_idx, bb.out_idx, rb, nullptr, bb.q, bb.d, y[2], D, F, F);
        const int pl1 = sk_experts_planar_last();
        sk_wait();
        const long b2 = bits_differ(y[0], y[2], plane);
        long nan2 = 0;
        for (size_t i = 0; i < plane; i++) nan2 += std::isnan(y[2][i]);
        if (b2 || nan2 || pl1 != 1 || pl0 != 0) {
            fprintf(stderr, "%-52s configuration '%s': bits differing %ld (NaN %ld), planar ran %d (GGUF call %d)  FAIL\n", what, sk_mm_variant_name(T_IQ3_S, v), b2, nan2, pl1, pl0);
            ok = 0;
        }
    }
    ec_release(cache);
    (void)l;
    return ok;
}

static int check_y5f(model *m, const bigbufs &bb) {
    int ok = 1;
    for (int il : {0, 34}) {
        char what[96];
        const int e8[8] = {20, 33, 46, 59, 72, 85, 98, 111}, c8[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        snprintf(what, sizeof what, "y5f layer %d few-member (8 experts, 1 member each)", il);
        ok &= check_y5f_layer(m, bb, il, what, e8, c8, 8, true);
        const int e1[1] = {41}, c70[1] = {70};
        snprintf(what, sizeof what, "y5f layer %d 70 members of one expert", il);
        ok &= check_y5f_layer(m, bb, il, what, e1, c70, 1, false);
        const int e3[3] = {5, 17, 60}, c300[3] = {300, 300, 300};
        snprintf(what, sizeof what, "y5f layer %d 300 members of 3 experts", il);
        ok &= check_y5f_layer(m, bb, il, what, e3, c300, 3, false);
    }
    return ok;
}

// Y5f part 2: the output head (Q6_K, 248,320 rows) with 4 rows a sub-group ("r4 sg16") against the layout it replaced as the default ("r1 sg16"): the lane mapping, and so each
// row's summation order, is the same, so every logit has the same bits. Also checks that the default is that layout.
static int check_y5f_head(model *m, const bufs &b) {
    const int n_in = m->output.n_in, n_rows = m->output.n_out;
    int v_old = -1, v_new = -1;
    for (int v = 0; v < sk_mv_variants(T_Q6_K); v++) {
        if (!strcmp(sk_mv_variant_name(T_Q6_K, v), "r1 sg16")) v_old = v;
        if (!strcmp(sk_mv_variant_name(T_Q6_K, v), "r4 sg16")) v_new = v;
    }
    float *y0 = (float *)sy_alloc_shared((size_t)n_rows * 4), *y1 = (float *)sy_alloc_shared((size_t)n_rows * 4);
    if (!y0 || !y1 || v_old < 0 || v_new < 0) die("sycl check: head buffers");
    int ok = 1;
    for (unsigned seed : {5u, 6u}) {
        fill_inputs(b.x, 1, n_in, seed);
        sk_quant_q8_k(b.x, b.q, b.d, n_in);
        for (int i = 0; i < n_rows; i++) y0[i] = y1[i] = NAN;
        sk_mv_variant(T_Q6_K, v_old, m->output.data, gguf_row_bytes(T_Q6_K, n_in), nullptr, b.q, b.d, y0, n_in, n_rows);
        sk_mv_variant(T_Q6_K, v_new, m->output.data, gguf_row_bytes(T_Q6_K, n_in), nullptr, b.q, b.d, y1, n_in, n_rows);
        sk_wait();
        const long bad = bits_differ(y0, y1, (size_t)n_rows);
        fprintf(stderr, "%-52s %d rows, seed %u: logits differing in any bit between 'r1 sg16' and 'r4 sg16': %ld  %s\n", "y5f head Q6_K", n_rows, seed, bad, bad ? "FAIL" : "ok");
        ok &= !bad;
        sk_mv(T_Q6_K, m->output.data, gguf_row_bytes(T_Q6_K, n_in), nullptr, b.q, b.d, y0, n_in, n_rows); // the default
        sk_wait();
        const long bad_def = bits_differ(y0, y1, (size_t)n_rows);
        fprintf(stderr, "%-52s default layout is '%s': %ld logits differ from 'r4 sg16'  %s\n", "y5f head Q6_K", sk_mv_variant_name(T_Q6_K, sk_mv_default(T_Q6_K)), bad_def, bad_def || sk_mv_default(T_Q6_K) != v_new ? "FAIL" : "ok");
        ok &= !bad_def && sk_mv_default(T_Q6_K) == v_new;
    }
    return ok;
}

// Q4.12k-b2-b: the batch kernel of the dense products of the hyper-connection shapes. Only Q8_0 (the type both were measured on) changes: from 128 inputs a down matrix (260 rows of 8192) and
// an up matrix (8192 rows of 256) take the fused rowwise kernel below 768 inputs; the pre-decoded 4x2 kernel from 1024 for the down, from 768 for the up. Every other type, every other shape and
// Q8_0 below 128 inputs keep the table's choice, pinned here per type so that no type's kernel changes unnoticed.
static bool check_mm_pick() {
    struct Case { uint32_t type; int n, n_in, rows; const char *want; };
    const char *fused = "fused 1x4 kb4 wg4x1 prefetch rowwise", *pre4 = "pre 4x2 wg4x1", *def = "pre 2x2 wg4x2", *small = "fused 1x4 kb4 wg4x2";
    std::vector<Case> cases = {
        {T_Q8_0, 128, 8192, 260, fused}, {T_Q8_0, 290, 8192, 260, fused}, {T_Q8_0, 512, 8192, 260, fused}, {T_Q8_0, 767, 8192, 260, fused}, {T_Q8_0, 768, 8192, 260, def},
        {T_Q8_0, 1023, 8192, 260, def}, {T_Q8_0, 1024, 8192, 260, pre4}, {T_Q8_0, 1314, 8192, 260, pre4}, {T_Q8_0, 100, 8192, 260, small},
        {T_Q8_0, 128, 256, 8192, fused}, {T_Q8_0, 512, 256, 8192, fused}, {T_Q8_0, 768, 256, 8192, pre4}, {T_Q8_0, 1314, 256, 8192, pre4},
        {T_Q8_0, 512, 2048, 8192, def}, {T_Q8_0, 1314, 2048, 512, def}, {T_Q4_K, 1314, 2048, 12288, def}, {T_Q6_K, 1314, 2048, 4096, def}};
    // the types the rule was not measured on (or lost on): the table's choice on both hyper-connection shapes (Q6_K's up is Unsloth UD-IQ4_XS's; the new pick was 3x slower there)
    for (uint32_t type : {(uint32_t)T_Q4_K, (uint32_t)T_Q5_K, (uint32_t)T_Q6_K, (uint32_t)T_IQ4_XS})
        for (int n : {290, 512, 1314}) {
            cases.push_back({type, n, 8192, 260, def});
            cases.push_back({type, n, 256, 8192, def});
        }
    bool ok = true;
    for (const Case &c : cases) {
        const char *got = sk_mm_variant_name(c.type, sk_mm_pick_dense(c.type, c.n, c.n_in, c.rows));
        const bool good = !strcmp(got, c.want);
        printf("mm pick type %u n=%-4d %d rows of %d: %s (want %s) %s\n", c.type, c.n, c.rows, c.n_in, got, c.want, good ? "ok" : "FAIL");
        ok &= good;
    }
    return ok;
}

// ---- XE2_* (XE2_Q8/Q4/Q3/Q2) standalone SYCL checks: bit-exact Q8_0 input quant, <= 1e-5 vs CPU on real Qwen4 shapes
// (including 8192 x 260 non-multiple-of-8 tail), bit-exact batch invariance across n = 1..63, split-row sub-matrix offset check,
// mv_experts vs mm_expert bit-exactness, fused same-type sk_xe2_mm_experts2, and mixed-type XE2_Q2+XE2_Q3 sk_xe2_mm_experts2.
static void fill_xe2_planes(uint32_t type, int n_in, int n_rows, unsigned seed, uint8_t **out_buf,
                            const uint8_t **p0, const uint8_t **p1, const uint8_t **p2,
                            size_t *rp0, size_t *rp1, size_t *rp2, bool include_neg_zero_scale) {
    *rp0 = xe2_plane_row_bytes(type, 0, n_in);
    *rp1 = xe2_plane_row_bytes(type, 1, n_in);
    *rp2 = xe2_plane_row_bytes(type, 2, n_in);
    const size_t o1 = (size_t)xe2_align_up((uint64_t)n_rows * (*rp0), 64);
    const size_t o2 = o1 + (size_t)xe2_align_up((uint64_t)n_rows * (*rp1), 64);
    const size_t total = (*rp2 ? o2 + (size_t)n_rows * (*rp2) : o1 + (size_t)n_rows * (*rp1));
    uint8_t *buf = (uint8_t *)sy_alloc_shared(total ? total : 64);
    if (!buf) die("xe2 check: sy_alloc_shared(%zu) failed: %s", total, sy_error());
    memset(buf, 0, total);
    uint8_t *b0 = buf, *b1 = buf + o1, *b2 = (*rp2 ? buf + o2 : nullptr);
    for (size_t i = 0; i < (size_t)n_rows * (*rp0); i++) b0[i] = (uint8_t)(rand_r(&seed) & 255u);
    if (type == T_XE2_Q3) {
        for (size_t i = 0; i < (size_t)n_rows * (*rp1); i++) b1[i] = (uint8_t)(rand_r(&seed) & 255u);
    }
    uint8_t *dp = (type == T_XE2_Q3) ? b2 : b1;
    const int subs = n_in / 32;
    for (int r = 0; r < n_rows; r++) {
        for (int sb = 0; sb < subs; sb++) {
            uint16_t h;
            if (include_neg_zero_scale && r == 0 && sb == 0) h = 0x8000u; // -0.0 FP16 scale
            else if (include_neg_zero_scale && r == 0 && sb == 1) h = 0x0000u; // +0.0 FP16 scale
            else h = _cvtss_sh((float)(rand_r(&seed) % 400 + 1) * 1e-4f, _MM_FROUND_TO_NEAREST_INT);
            memcpy(dp + ((size_t)r * (size_t)subs + (size_t)sb) * 2, &h, 2);
        }
    }
    if (include_neg_zero_scale && n_rows > 0) memset(b0, 0, *rp0); // exercises u == 0 for Q4/Q3/Q2
    *out_buf = buf;
    *p0 = b0; *p1 = b1; *p2 = b2;
}

static int check_xe2_standalone() {
    int ok = 1;
    const uint32_t types[4] = {T_XE2_Q8, T_XE2_Q4, T_XE2_Q3, T_XE2_Q2};
    const char *tnames[4] = {"XE2_Q8", "XE2_Q4", "XE2_Q3", "XE2_Q2"};

    // 1. Bit-exact Q8_0 input quantizer vs CPU
    {
        const int n_tok = 8, n_in = 2048, subs = n_in / 32;
        float *x = (float *)sy_alloc_shared((size_t)n_tok * n_in * 4);
        int8_t *q = (int8_t *)sy_alloc_shared((size_t)n_tok * n_in);
        float *d = (float *)sy_alloc_shared((size_t)n_tok * subs * 4);
        fill_inputs(x, n_tok, n_in, 12345u);
        x[0] = -0.0f; x[1] = 0.0f; x[2] = 1e-7f; x[3] = -1e-7f;
        sk_quant_q8_0(x, q, d, n_tok * n_in);
        sk_wait();
        const size_t qb = quant_input_bytes(T_XE2_Q8, n_in);
        std::vector<uint8_t> cq(qb * (size_t)n_tok);
        long bad = 0;
        for (int t = 0; t < n_tok; t++) {
            quant_input(T_XE2_Q8, x + (size_t)t * n_in, cq.data() + (size_t)t * qb, n_in);
            for (int sb = 0; sb < subs; sb++) {
                uint16_t dh; memcpy(&dh, cq.data() + (size_t)t * qb + (size_t)sb * 34, 2);
                const float df = _cvtsh_ss(dh);
                if (memcmp(&df, &d[(size_t)t * subs + sb], 4) != 0) bad++;
                if (memcmp(cq.data() + (size_t)t * qb + (size_t)sb * 34 + 2, q + (size_t)t * n_in + (size_t)sb * 32, 32) != 0) bad++;
            }
        }
        fprintf(stderr, "%-48s diffs=%ld  %s\n", "xe2 Q8_0 input quant bit-exact vs CPU", bad, bad ? "FAIL" : "ok");
        ok &= bad == 0;
        sy_free(x); sy_free(q); sy_free(d);
    }

    // 2. Dense real Qwen4 shapes: mv/mvn bit-exact 1..63, mm <= 1e-5 vs CPU, split-row offset check
    const struct { int n_in, n_rows; } shapes[] = {{2048, 256}, {8192, 260}, {256, 512}, {2048, 32}};
    for (int ti = 0; ti < 4; ti++) {
        const uint32_t t = types[ti];
        for (const auto &sh : shapes) {
            uint8_t *wbuf = nullptr;
            const uint8_t *p0, *p1, *p2;
            size_t rp0, rp1, rp2;
            fill_xe2_planes(t, sh.n_in, sh.n_rows, (unsigned)(t * 101 + sh.n_in + sh.n_rows), &wbuf, &p0, &p1, &p2, &rp0, &rp1, &rp2, true);
            const int max_n = 512;
            const int subs = sh.n_in / 32;
            float *x = (float *)sy_alloc_shared((size_t)max_n * sh.n_in * 4);
            int8_t *q = (int8_t *)sy_alloc_shared((size_t)max_n * sh.n_in);
            float *d = (float *)sy_alloc_shared((size_t)max_n * subs * 4);
            float *y = (float *)sy_alloc_shared((size_t)max_n * sh.n_rows * 4);
            float *y1 = (float *)sy_alloc_shared((size_t)max_n * sh.n_rows * 4);
            fill_inputs(x, max_n, sh.n_in, (unsigned)(t * 17 + sh.n_rows));
            sk_quant_q8_0(x, q, d, max_n * sh.n_in);
            sk_wait();
            const size_t qb = quant_input_bytes(t, sh.n_in);
            std::vector<uint8_t> cq(qb * (size_t)max_n);
            for (int k = 0; k < max_n; k++) quant_input(t, x + (size_t)k * sh.n_in, cq.data() + (size_t)k * qb, sh.n_in);

            // Bit-exact batch invariance across 1..63
            for (int k = 0; k < 63; k++)
                sk_xe2_mv(t, p0, p1, p2, q + (size_t)k * sh.n_in, d + (size_t)k * subs, y1 + (size_t)k * sh.n_rows, sh.n_in, sh.n_rows);
            sk_wait();
            for (int n : {2, 3, 7, 17, 32, 63}) {
                for (size_t i = 0; i < (size_t)n * sh.n_rows; i++) y[i] = NAN;
                sk_xe2_mm(t, p0, p1, p2, q, d, y, sh.n_in, sh.n_rows, n);
                sk_wait();
                const long bad = bits_differ(y, y1, (size_t)n * sh.n_rows);
                if (bad) {
                    fprintf(stderr, "xe2 %s %dx%d inv n=%d: %ld bits differ  FAIL\n", tnames[ti], sh.n_rows, sh.n_in, n, bad);
                    ok = 0;
                }
            }
            // Accuracy <= 1e-5 vs CPU at n = 1, 7, 64, 97, 128 (2x2 pre) and 256, 512 (4x2 pre)
            for (int n : {1, 7, 64, 97, 128, 256, 512}) {
                for (size_t i = 0; i < (size_t)n * sh.n_rows; i++) y[i] = NAN;
                sk_xe2_mm(t, p0, p1, p2, q, d, y, sh.n_in, sh.n_rows, n);
                sk_wait();
                double max_abs = 0.0, max_ref = 0.0;
                for (int k = 0; k < n; k++) {
                    if (n > 16 && k >= 8 && k < n - 8 && k != n / 2) continue;
                    const uint8_t *cqk = cq.data() + (size_t)k * qb;
                    for (int r = 0; r < sh.n_rows; r++) {
                        const double ref = (double)xe2_dot(t, sh.n_in, p0 + (size_t)r * rp0, p1 + (size_t)r * rp1, p2 ? p2 + (size_t)r * rp2 : nullptr, cqk);
                        const double got = (double)y[(size_t)k * sh.n_rows + r];
                        if (std::isnan(got)) max_abs = INFINITY;
                        max_abs = std::max(max_abs, fabs(got - ref));
                        max_ref = std::max(max_ref, fabs(ref));
                    }
                }
                const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
                if (!(rel <= 1e-5)) {
                    fprintf(stderr, "xe2 %s %dx%d n=%d: rel=%.3e (abs=%.3e ref=%.3e)  FAIL\n", tnames[ti], sh.n_rows, sh.n_in, n, rel, max_abs, max_ref);
                    ok = 0;
                }
            }
            // Split-row sub-matrix check on second half of rows
            if (sh.n_rows >= 32) {
                const int r0 = sh.n_rows / 2, sub_rows = sh.n_rows - r0;
                sk_xe2_mm(t, p0 + (size_t)r0 * rp0, p1 + (size_t)r0 * rp1, p2 ? p2 + (size_t)r0 * rp2 : nullptr,
                          q, d, y, sh.n_in, sub_rows, 64);
                sk_wait();
                double max_abs = 0.0, max_ref = 0.0;
                for (int r = 0; r < sub_rows; r++) {
                    const double ref = (double)xe2_dot(t, sh.n_in, p0 + (size_t)(r0 + r) * rp0, p1 + (size_t)(r0 + r) * rp1,
                                                       p2 ? p2 + (size_t)(r0 + r) * rp2 : nullptr, cq.data());
                    max_abs = std::max(max_abs, fabs((double)y[r] - ref));
                    max_ref = std::max(max_ref, fabs(ref));
                }
                if (!(max_ref > 0.0 ? max_abs / max_ref <= 1e-5 : max_abs <= 1e-5)) {
                    fprintf(stderr, "xe2 %s split %dx%d: FAIL\n", tnames[ti], sub_rows, sh.n_in);
                    ok = 0;
                }
            }
            fprintf(stderr, "%-48s ok\n", (std::string("xe2 dense ") + tnames[ti] + " " + std::to_string(sh.n_rows) + "x" + std::to_string(sh.n_in)).c_str());
            sy_free(wbuf); sy_free(x); sy_free(q); sy_free(d); sy_free(y); sy_free(y1);
        }
    }

    // 3. Routed experts: same-type mv_experts vs mm_expert bit-exact, <= 1e-5 vs CPU, fused experts2, and mixed XE2_Q2+XE2_Q3
    const int E = 4, D = 2048, F = 512, subs = D / 32;
    auto run_exp_case = [&](const char *label, uint32_t ta, uint32_t tb, const int cnt[4], bool expect_mv) {
        std::vector<uint8_t *> bufa(E), bufb(E);
        std::vector<const uint8_t *> a0(E), a1(E), a2(E), b0(E), b1(E), b2(E);
        size_t ar0, ar1, ar2, br0, br1, br2;
        for (int e = 0; e < E; e++) {
            fill_xe2_planes(ta, D, F, (unsigned)(ta * 37 + e * 13 + 1), &bufa[e], &a0[e], &a1[e], &a2[e], &ar0, &ar1, &ar2, false);
            fill_xe2_planes(tb, D, F, (unsigned)(tb * 53 + e * 19 + 7), &bufb[e], &b0[e], &b1[e], &b2[e], &br0, &br1, &br2, false);
        }
        int start[E + 1] = {0};
        for (int e = 0; e < E; e++) start[e + 1] = start[e] + cnt[e];
        const int total = start[E];
        uint32_t *tiles = (uint32_t *)sy_alloc_shared(256 * 4 * sizeof(uint32_t));
        uint32_t *in_idx = (uint32_t *)sy_alloc_shared((size_t)total * sizeof(uint32_t));
        uint32_t *out_idx = (uint32_t *)sy_alloc_shared((size_t)total * sizeof(uint32_t));
        const void **tab = (const void **)sy_alloc_shared((size_t)E * 2 * sizeof(void *));
        for (int e = 0; e < E; e++) { tab[e] = bufa[e]; tab[E + e] = bufb[e]; }
        for (int m = 0; m < total; m++) { in_idx[m] = (uint32_t)m; out_idx[m] = (uint32_t)((total - 1) - m); }
        const uint32_t n_tiles = build_tiles(tiles, start, E, SK_TILE);

        float *x = (float *)sy_alloc_shared((size_t)total * D * 4);
        int8_t *q = (int8_t *)sy_alloc_shared((size_t)total * D);
        float *d = (float *)sy_alloc_shared((size_t)total * subs * 4);
        float *ya_mv = (float *)sy_alloc_shared((size_t)total * F * 4);
        float *yb_mv = (float *)sy_alloc_shared((size_t)total * F * 4);
        float *ya_mm = (float *)sy_alloc_shared((size_t)total * F * 4);
        float *yb_mm = (float *)sy_alloc_shared((size_t)total * F * 4);
        fill_inputs(x, total, D, 777u + ta + tb);
        sk_quant_q8_0(x, q, d, total * D);
        sk_wait();
        for (size_t i = 0; i < (size_t)total * F; i++) ya_mv[i] = yb_mv[i] = ya_mm[i] = yb_mm[i] = NAN;

        sk_xe2_experts_allow_mv(1);
        sk_xe2_mm_experts2(ta, tb, tab, tab + E, tiles, (int)n_tiles, in_idx, out_idx, q, d, ya_mv, yb_mv, D, F, F);
        const int last_mv = sk_xe2_experts_last();
        sk_wait();

        sk_xe2_experts_allow_mv(0);
        sk_xe2_mm_experts2(ta, tb, tab, tab + E, tiles, (int)n_tiles, in_idx, out_idx, q, d, ya_mm, yb_mm, D, F, F);
        const int last_mm = sk_xe2_experts_last();
        sk_wait();
        sk_xe2_experts_allow_mv(1);

        const long bad_a = bits_differ(ya_mv, ya_mm, (size_t)total * F);
        const long bad_b = bits_differ(yb_mv, yb_mm, (size_t)total * F);
        if ((last_mv == SK_EXP_MV) != expect_mv || last_mm != SK_EXP_MM || bad_a || bad_b) {
            fprintf(stderr, "%-48s mv=%d(want %d) mm=%d bad_a=%ld bad_b=%ld  FAIL\n", label, last_mv, expect_mv ? SK_EXP_MV : SK_EXP_MM, last_mm, bad_a, bad_b);
            ok = 0;
        }
        // Verify fused experts2 is bit-exact against separate single-type calls.
        if (ta != tb) {
            sk_xe2_experts_allow_mv(expect_mv ? 1 : 0);
            sk_xe2_mm_experts(ta, tab, tiles, (int)n_tiles, in_idx, out_idx, q, d, ya_mv, D, F, F);
            sk_xe2_mm_experts(tb, tab + E, tiles, (int)n_tiles, in_idx, out_idx, q, d, yb_mv, D, F, F);
            sk_wait();
            sk_xe2_experts_allow_mv(1);
            const long sep_a = bits_differ(ya_mv, ya_mm, (size_t)total * F);
            const long sep_b = bits_differ(yb_mv, yb_mm, (size_t)total * F);
            if (sep_a || sep_b) {
                fprintf(stderr, "%-48s fused vs separate sep_a=%ld sep_b=%ld  FAIL\n", label, sep_a, sep_b);
                ok = 0;
            }
        }
        // Check accuracy vs CPU for first member of each expert
        const size_t qb = quant_input_bytes(ta, D);
        std::vector<uint8_t> cq(qb);
        double max_abs = 0.0, max_ref = 0.0;
        for (int e = 0; e < E; e++) {
            const int m = start[e], orow = (int)out_idx[m];
            quant_input(ta, x + (size_t)in_idx[m] * D, cq.data(), D);
            for (int r = 0; r < F; r++) {
                const double ra = (double)xe2_dot(ta, D, a0[e] + (size_t)r * ar0, a1[e] + (size_t)r * ar1, a2[e] ? a2[e] + (size_t)r * ar2 : nullptr, cq.data());
                const double rb = (double)xe2_dot(tb, D, b0[e] + (size_t)r * br0, b1[e] + (size_t)r * br1, b2[e] ? b2[e] + (size_t)r * br2 : nullptr, cq.data());
                max_abs = std::max({max_abs, fabs((double)ya_mm[(size_t)orow * F + r] - ra), fabs((double)yb_mm[(size_t)orow * F + r] - rb)});
                max_ref = std::max({max_ref, fabs(ra), fabs(rb)});
            }
        }
        const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
        fprintf(stderr, "%-48s rel=%.3e  %s\n", label, rel, rel <= 1e-5 ? "ok" : "FAIL");
        ok &= rel <= 1e-5;
        for (int e = 0; e < E; e++) { sy_free(bufa[e]); sy_free(bufb[e]); }
        sy_free(tiles); sy_free(in_idx); sy_free(out_idx); sy_free(tab);
        sy_free(x); sy_free(q); sy_free(d); sy_free(ya_mv); sy_free(yb_mv); sy_free(ya_mm); sy_free(yb_mm);
    };
    const int few[4] = {1, 3, 2, 1}, batch[4] = {1, 40, 7, 70};
    for (int ti = 0; ti < 4; ti++) {
        run_exp_case((std::string("xe2 exp few ") + tnames[ti]).c_str(), types[ti], types[ti], few, true);
        run_exp_case((std::string("xe2 exp batch ") + tnames[ti]).c_str(), types[ti], types[ti], batch, false);
    }
    run_exp_case("xe2 exp mixed few Q2+Q3", T_XE2_Q2, T_XE2_Q3, few, true);
    run_exp_case("xe2 exp mixed batch Q2+Q3", T_XE2_Q2, T_XE2_Q3, batch, false);
    run_exp_case("xe2 exp mixed few Q3+Q2", T_XE2_Q3, T_XE2_Q2, few, true);
    run_exp_case("xe2 exp mixed batch Q3+Q2", T_XE2_Q3, T_XE2_Q2, batch, false);
    run_exp_case("xe2 exp mixed few Q3+Q4", T_XE2_Q3, T_XE2_Q4, few, true);
    run_exp_case("xe2 exp mixed batch Q3+Q4", T_XE2_Q3, T_XE2_Q4, batch, false);
    run_exp_case("xe2 exp mixed few Q4+Q3", T_XE2_Q4, T_XE2_Q3, few, true);
    run_exp_case("xe2 exp mixed batch Q4+Q3", T_XE2_Q4, T_XE2_Q3, batch, false);
    // 4. Staged dense pack_once (sk_xe2_pack_stage + sk_xe2_mm_pk) bit-exact vs sk_xe2_mm
    {
        const int n_in = 256, n_rows = 64, n_max = 256, psubs = n_in / 32;
        float *x = (float *)sy_alloc_shared((size_t)n_max * n_in * 4);
        int8_t *q = (int8_t *)sy_alloc_shared((size_t)n_max * n_in);
        float *d = (float *)sy_alloc_shared((size_t)n_max * psubs * 4);
        float *y0 = (float *)sy_alloc_shared((size_t)n_max * n_rows * 4);
        float *y1 = (float *)sy_alloc_shared((size_t)n_max * n_rows * 4);
        fill_inputs(x, n_max, n_in, 9911u);
        sk_quant_q8_0(x, q, d, n_max * n_in);
        sk_wait();
        for (int ti = 0; ti < 4; ti++) {
            const uint32_t t = types[ti];
            uint8_t *wbuf = nullptr; const uint8_t *p0, *p1, *p2; size_t rp0, rp1, rp2;
            fill_xe2_planes(t, n_in, n_rows, 500u + t, &wbuf, &p0, &p1, &p2, &rp0, &rp1, &rp2, true);
            for (int n : {64, 128, 256}) {
                sk_xe2_pack pk = sk_xe2_pack_stage(q, d, n_in, n);
                sk_xe2_mm_pk(t, &pk, p0, p1, p2, y1, n_in, n_rows, n);
                sk_xe2_mm(t, p0, p1, p2, q, d, y0, n_in, n_rows, n);
                sk_wait();
                const long bad = bits_differ(y0, y1, (size_t)n * n_rows);
                if (bad) { fprintf(stderr, "xe2 pack_stage %s n=%d: %ld bits differ  FAIL\n", tnames[ti], n, bad); ok = 0; }
            }
            sy_free(wbuf);
        }
        fprintf(stderr, "%-48s ok\n", "xe2 pack_stage bit-exact (Q8..Q2, n=64/128/256)");
        sy_free(x); sy_free(q); sy_free(d); sy_free(y0); sy_free(y1);
    }

    // 5. Fused silu+quant+pack (sk_xe2_ew_quant_pack + sk_xe2_mm_experts_pk) bit-exact vs unfused (including n_in % 256 != 0)
    for (int f_in : {512, 96}) {
        const int f_rows = 64, ne = 4, f_subs = f_in / 32;
        const uint32_t t = f_in == 512 ? T_XE2_Q4 : T_XE2_Q3;
        std::vector<uint8_t *> bufs(ne);
        const void **tab = (const void **)sy_alloc_shared((size_t)ne * sizeof(void *));
        for (int e = 0; e < ne; e++) {
            const uint8_t *p0, *p1, *p2; size_t r0, r1, r2;
            fill_xe2_planes(t, f_in, f_rows, 800u + (unsigned)f_in + (unsigned)e, &bufs[e], &p0, &p1, &p2, &r0, &r1, &r2, false);
            tab[e] = bufs[e];
        }
        for (int is_batch = 0; is_batch < 2; is_batch++) {
            const int cnt[4] = {is_batch ? 1 : 1, is_batch ? 40 : 2, is_batch ? 7 : 3, is_batch ? 70 : 1};
            int start[5] = {0};
            for (int e = 0; e < ne; e++) start[e + 1] = start[e] + cnt[e];
            const int total = start[ne];
            uint32_t *tiles = (uint32_t *)sy_alloc_shared(256 * 4 * sizeof(uint32_t));
            uint32_t *mem_row = (uint32_t *)sy_alloc_shared((size_t)total * sizeof(uint32_t));
            for (int m = 0; m < total; m++) mem_row[m] = (uint32_t)((total - 1) - m);
            const uint32_t n_tiles = build_tiles(tiles, start, ne, SK_TILE);
            float *gt = (float *)sy_alloc_shared((size_t)total * f_in * 4);
            float *up = (float *)sy_alloc_shared((size_t)total * f_in * 4);
            float *hid = (float *)sy_alloc_shared((size_t)total * f_in * 4);
            int8_t *q0 = (int8_t *)sy_alloc_shared((size_t)total * f_in);
            int8_t *q1 = (int8_t *)sy_alloc_shared((size_t)total * f_in);
            float *d0 = (float *)sy_alloc_shared((size_t)total * f_subs * 4);
            float *d1 = (float *)sy_alloc_shared((size_t)total * f_subs * 4);
            float *y0 = (float *)sy_alloc_shared((size_t)total * f_rows * 4);
            float *y1 = (float *)sy_alloc_shared((size_t)total * f_rows * 4);
            fill_inputs(gt, total, f_in, 31337u + (unsigned)is_batch);
            fill_inputs(up, total, f_in, 73313u + (unsigned)is_batch);
            sk_ew(1, gt, hid, up, nullptr, (size_t)total * f_in, 1);
            sk_quant_q8_0(hid, q0, d0, total * f_in);
            sk_xe2_mm_experts(t, tab, tiles, (int)n_tiles, mem_row, mem_row, q0, d0, y0, f_in, f_rows, f_rows);
            sk_wait();
            const int pk = sk_xe2_ew_quant_pack(t, gt, up, tiles, (int)n_tiles, mem_row, q1, d1, f_in, f_rows, (size_t)total);
            if (pk) sk_xe2_mm_experts_pk(t, tab, tiles, (int)n_tiles, mem_row, mem_row, q1, d1, y1, f_in, f_rows, f_rows);
            else sk_xe2_mm_experts(t, tab, tiles, (int)n_tiles, mem_row, mem_row, q1, d1, y1, f_in, f_rows, f_rows);
            sk_wait();
            const long bad_q = memcmp(q0, q1, (size_t)total * f_in) != 0;
            const long bad_d = bits_differ(d0, d1, (size_t)total * f_subs);
            const long bad_y = bits_differ(y0, y1, (size_t)total * f_rows);
            const int want_pk = is_batch ? 1 : 0;
            if (pk != want_pk || bad_q || bad_d || bad_y) {
                fprintf(stderr, "xe2 ew_quant_pack n_in=%d batch=%d: pk=%d(want %d) q=%ld d=%ld y=%ld  FAIL\n", f_in, is_batch, pk, want_pk, bad_q, bad_d, bad_y);
                ok = 0;
            }
            sy_free(tiles); sy_free(mem_row); sy_free(gt); sy_free(up); sy_free(hid);
            sy_free(q0); sy_free(q1); sy_free(d0); sy_free(d1); sy_free(y0); sy_free(y1);
        }
        for (int e = 0; e < ne; e++) sy_free(bufs[e]);
        sy_free(tab);
        fprintf(stderr, "%-48s ok\n", (std::string("xe2 ew_quant_pack bit-exact n_in=") + std::to_string(f_in)).c_str());
    }

    // 6. GSQ v2 2's-complement boundary parity: Q8=-128, Q4=-8 (u=0), Q3=-4 (u=0), Q2=-2 (u=0)
    //    paired with int8=-128 activations across sk_xe2_mv, sk_xe2_mm (n=7,64,256),
    //    sk_xe2_mm_experts (few/batch), and sk_xe2_mm_experts2 (same & mixed, few/batch).
    {
        const int n_in = 128, n_rows = 32, bsubs = n_in / 32, bE = 4;
        const int max_n = 256;
        const uint16_t one_h = 0x3c00u;
        const int min_q[4] = {-128, -8, -4, -2};

        auto fill_boundary_planes = [&](uint32_t t, int ti, uint8_t **out_buf,
                                        const uint8_t **p0, const uint8_t **p1, const uint8_t **p2,
                                        size_t *rp0, size_t *rp1, size_t *rp2) {
            *rp0 = xe2_plane_row_bytes(t, 0, n_in);
            *rp1 = xe2_plane_row_bytes(t, 1, n_in);
            *rp2 = xe2_plane_row_bytes(t, 2, n_in);
            const size_t o1 = (size_t)xe2_align_up((uint64_t)n_rows * (*rp0), 64);
            const size_t o2 = o1 + (size_t)xe2_align_up((uint64_t)n_rows * (*rp1), 64);
            const size_t total = (*rp2 ? o2 + (size_t)n_rows * (*rp2) : o1 + (size_t)n_rows * (*rp1));
            uint8_t *buf = (uint8_t *)sy_alloc_shared(total ? total : 64);
            if (!buf) die("xe2 boundary: sy_alloc_shared(%zu) failed: %s", total, sy_error());
            memset(buf, 0, total);
            uint8_t *b0 = buf, *b1 = buf + o1, *b2 = (*rp2 ? buf + o2 : nullptr);
            uint8_t *dp = (t == T_XE2_Q3) ? b2 : b1;
            for (int r = 0; r < n_rows; r++) {
                uint8_t *row0 = b0 + (size_t)r * (*rp0);
                if (r == 0) {
                    // All minimum grid values: -128 (Q8), u==0 -> -8 (Q4), -4 (Q3), -2 (Q2)
                    memset(row0, t == T_XE2_Q8 ? 0x80u : 0x00u, *rp0);
                    if (t == T_XE2_Q3) memset(b1 + (size_t)r * (*rp1), 0x00u, *rp1);
                } else if (r == 1) {
                    // Repeating full grid sweep (hits min, zero, and max values)
                    if (t == T_XE2_Q8) {
                        const int8_t pat[4] = {-128, -127, 0, 127};
                        for (size_t i = 0; i < *rp0; i++) row0[i] = (uint8_t)pat[i & 3];
                    } else if (t == T_XE2_Q4) {
                        for (size_t i = 0; i < *rp0; i++) row0[i] = (uint8_t)((i & 1) ? 0xf8u : 0x70u); // u=0,7,8,15
                    } else if (t == T_XE2_Q3) {
                        for (size_t i = 0; i < *rp0; i++) row0[i] = 0xe4u; // lo2 = 0,1,2,3
                        for (size_t i = 0; i < *rp1; i++) b1[(size_t)r * (*rp1) + i] = (uint8_t)((i & 1) ? 0xf0u : 0x0fu);
                    } else {
                        for (size_t i = 0; i < *rp0; i++) row0[i] = 0xe4u; // u = 0,1,2,3 -> q = -2,-1,0,+1
                    }
                } else {
                    unsigned s = (unsigned)(t * 313 + r * 29 + ti * 7);
                    for (size_t i = 0; i < *rp0; i++) row0[i] = (uint8_t)(rand_r(&s) & 255u);
                    if (t == T_XE2_Q3) {
                        for (size_t i = 0; i < *rp1; i++) b1[(size_t)r * (*rp1) + i] = (uint8_t)(rand_r(&s) & 255u);
                    }
                }
                for (int sb = 0; sb < bsubs; sb++)
                    memcpy(dp + ((size_t)r * (size_t)bsubs + (size_t)sb) * 2, &one_h, 2);
            }
            *out_buf = buf;
            *p0 = b0; *p1 = b1; *p2 = b2;
        };

        // Raw Q8_0 activations with int8=-128 on token 0 (hits -128 * -128 in GPU dot4 & XMX dpas)
        int8_t *q = (int8_t *)sy_alloc_shared((size_t)max_n * n_in);
        float *d = (float *)sy_alloc_shared((size_t)max_n * bsubs * 4);
        const size_t qb = quant_input_bytes(T_XE2_Q8, n_in);
        std::vector<uint8_t> cq(qb * (size_t)max_n);
        for (int tok = 0; tok < max_n; tok++) {
            for (int sb = 0; sb < bsubs; sb++) {
                d[(size_t)tok * bsubs + sb] = 1.0f;
                memcpy(cq.data() + (size_t)tok * qb + (size_t)sb * 34, &one_h, 2);
            }
            unsigned s = (unsigned)(4242u + tok * 17);
            for (int i = 0; i < n_in; i++) {
                int8_t v;
                if (tok == 0) v = -128;
                else if (tok == 1) v = (i & 1) ? 127 : -128;
                else v = (int8_t)((int)(rand_r(&s) % 256) - 128);
                q[(size_t)tok * n_in + i] = v;
                cq[(size_t)tok * qb + (size_t)(i / 32) * 34 + 2 + (i % 32)] = (uint8_t)v;
            }
        }

        // Dense checks: sk_xe2_mv and sk_xe2_mm (n=7, 64, 256)
        float *y = (float *)sy_alloc_shared((size_t)max_n * n_rows * 4);
        for (int ti = 0; ti < 4; ti++) {
            const uint32_t t = types[ti];
            uint8_t *wbuf = nullptr; const uint8_t *p0, *p1, *p2; size_t rp0, rp1, rp2;
            fill_boundary_planes(t, ti, &wbuf, &p0, &p1, &p2, &rp0, &rp1, &rp2);
            const double exact_min = (double)(n_in * min_q[ti] * (-128));

            for (size_t i = 0; i < (size_t)n_rows; i++) y[i] = NAN;
            sk_xe2_mv(t, p0, p1, p2, q, d, y, n_in, n_rows);
            sk_wait();
            int bad = 0;
            for (int r = 0; r < n_rows; r++) {
                const double ref = (double)xe2_dot(t, n_in, p0 + (size_t)r * rp0, p1 + (size_t)r * rp1, p2 ? p2 + (size_t)r * rp2 : nullptr, cq.data());
                if (r == 0 && ref != exact_min) bad++;
                if (!std::isfinite(y[r]) || (double)y[r] != ref) bad++;
            }
            if (bad) { fprintf(stderr, "xe2 boundary mv %s: %d diffs  FAIL\n", tnames[ti], bad); ok = 0; }

            for (int n : {7, 64, 256}) {
                for (size_t i = 0; i < (size_t)n * n_rows; i++) y[i] = NAN;
                sk_xe2_mm(t, p0, p1, p2, q, d, y, n_in, n_rows, n);
                sk_wait();
                int mm_bad = 0;
                for (int tok = 0; tok < n; tok++) {
                    if (n > 16 && tok >= 4 && tok < n - 4) continue;
                    const uint8_t *cqk = cq.data() + (size_t)tok * qb;
                    for (int r = 0; r < n_rows; r++) {
                        const double ref = (double)xe2_dot(t, n_in, p0 + (size_t)r * rp0, p1 + (size_t)r * rp1, p2 ? p2 + (size_t)r * rp2 : nullptr, cqk);
                        if (tok == 0 && r == 0 && ref != exact_min) mm_bad++;
                        const float got = y[(size_t)tok * n_rows + r];
                        if (!std::isfinite(got) || (double)got != ref) mm_bad++;
                    }
                }
                if (mm_bad) { fprintf(stderr, "xe2 boundary mm %s n=%d: %d diffs  FAIL\n", tnames[ti], n, mm_bad); ok = 0; }
            }
            sy_free(wbuf);
        }
        sy_free(y);

        // Routed expert checks: sk_xe2_mm_experts and sk_xe2_mm_experts2 (same & mixed Q2+Q3, Q3+Q4)
        auto run_boundary_exp = [&](const char *label, int tia, int tib, const int cnt[4], bool expect_mv) {
            const uint32_t ta = types[tia], tb = types[tib];
            std::vector<uint8_t *> bufa(bE), bufb(bE);
            std::vector<const uint8_t *> a0(bE), a1(bE), a2(bE), b0(bE), b1(bE), b2(bE);
            size_t ar0, ar1, ar2, br0, br1, br2;
            for (int e = 0; e < bE; e++) {
                fill_boundary_planes(ta, tia, &bufa[e], &a0[e], &a1[e], &a2[e], &ar0, &ar1, &ar2);
                fill_boundary_planes(tb, tib, &bufb[e], &b0[e], &b1[e], &b2[e], &br0, &br1, &br2);
            }
            int start[bE + 1] = {0};
            for (int e = 0; e < bE; e++) start[e + 1] = start[e] + cnt[e];
            const int total = start[bE];
            uint32_t *tiles = (uint32_t *)sy_alloc_shared(256 * 4 * sizeof(uint32_t));
            uint32_t *in_idx = (uint32_t *)sy_alloc_shared((size_t)total * sizeof(uint32_t));
            uint32_t *out_idx = (uint32_t *)sy_alloc_shared((size_t)total * sizeof(uint32_t));
            const void **tab = (const void **)sy_alloc_shared((size_t)bE * 2 * sizeof(void *));
            for (int e = 0; e < bE; e++) { tab[e] = bufa[e]; tab[bE + e] = bufb[e]; }
            for (int m = 0; m < total; m++) { in_idx[m] = (uint32_t)m; out_idx[m] = (uint32_t)((total - 1) - m); }
            const uint32_t n_tiles = build_tiles(tiles, start, bE, SK_TILE);

            float *ya = (float *)sy_alloc_shared((size_t)total * n_rows * 4);
            float *yb = (float *)sy_alloc_shared((size_t)total * n_rows * 4);
            const double exact_a = (double)(n_in * min_q[tia] * (-128));
            const double exact_b = (double)(n_in * min_q[tib] * (-128));

            auto check_out = [&](const char *fn) {
                int fn_bad = 0;
                for (int e = 0; e < bE; e++) {
                    const int m = start[e], tok = (int)in_idx[m], orow = (int)out_idx[m];
                    const uint8_t *cqk = cq.data() + (size_t)tok * qb;
                    for (int r = 0; r < n_rows; r++) {
                        const double ra = (double)xe2_dot(ta, n_in, a0[e] + (size_t)r * ar0, a1[e] + (size_t)r * ar1, a2[e] ? a2[e] + (size_t)r * ar2 : nullptr, cqk);
                        const double rb = (double)xe2_dot(tb, n_in, b0[e] + (size_t)r * br0, b1[e] + (size_t)r * br1, b2[e] ? b2[e] + (size_t)r * br2 : nullptr, cqk);
                        if (e == 0 && r == 0 && (ra != exact_a || rb != exact_b)) fn_bad++;
                        const float ga = ya[(size_t)orow * n_rows + r], gb = yb[(size_t)orow * n_rows + r];
                        if (!std::isfinite(ga) || (double)ga != ra || !std::isfinite(gb) || (double)gb != rb) fn_bad++;
                    }
                }
                if (fn_bad) { fprintf(stderr, "%s (%s): %d diffs  FAIL\n", label, fn, fn_bad); ok = 0; }
            };

            sk_xe2_experts_allow_mv(expect_mv ? 1 : 0);
            for (size_t i = 0; i < (size_t)total * n_rows; i++) ya[i] = yb[i] = NAN;
            sk_xe2_mm_experts(ta, tab, tiles, (int)n_tiles, in_idx, out_idx, q, d, ya, n_in, n_rows, n_rows);
            sk_xe2_mm_experts(tb, tab + bE, tiles, (int)n_tiles, in_idx, out_idx, q, d, yb, n_in, n_rows, n_rows);
            sk_wait();
            check_out("experts");

            for (size_t i = 0; i < (size_t)total * n_rows; i++) ya[i] = yb[i] = NAN;
            sk_xe2_mm_experts2(ta, tb, tab, tab + bE, tiles, (int)n_tiles, in_idx, out_idx, q, d, ya, yb, n_in, n_rows, n_rows);
            sk_wait();
            check_out("experts2");
            sk_xe2_experts_allow_mv(1);

            for (int e = 0; e < bE; e++) { sy_free(bufa[e]); sy_free(bufb[e]); }
            sy_free(tiles); sy_free(in_idx); sy_free(out_idx); sy_free(tab);
            sy_free(ya); sy_free(yb);
        };
        const int bfew[4] = {1, 2, 1, 1}, bbatch[4] = {1, 17, 1, 65};
        for (int ti = 0; ti < 4; ti++) {
            run_boundary_exp((std::string("xe2 boundary exp few ") + tnames[ti]).c_str(), ti, ti, bfew, true);
            run_boundary_exp((std::string("xe2 boundary exp batch ") + tnames[ti]).c_str(), ti, ti, bbatch, false);
        }
        run_boundary_exp("xe2 boundary exp mixed few Q2+Q3", 3, 2, bfew, true);
        run_boundary_exp("xe2 boundary exp mixed batch Q2+Q3", 3, 2, bbatch, false);
        run_boundary_exp("xe2 boundary exp mixed few Q3+Q4", 2, 1, bfew, true);
        run_boundary_exp("xe2 boundary exp mixed batch Q3+Q4", 2, 1, bbatch, false);
        sy_free(q); sy_free(d);
        fprintf(stderr, "%-48s %s\n", "xe2 GSQ v2 boundary parity (-128,-8,-4,-2)", ok ? "ok" : "FAIL");
    }

    sk_xe2_reset_scratch();
    return ok;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--xe2-only") == 0) {
        if (!sy_available()) {
            printf("no Level Zero GPU (%s): skipped\n", sy_error());
            return 77;
        }
        printf("device %s\n", sy_device_name());
        int ok = fp_selftest();
        ok &= check_xe2_standalone();
        printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (argc != 2) {
        fprintf(stderr, "usage: test_sycl_kernels model.gguf | --xe2-only\n");
        return 2;
    }
    if (!sy_available()) {
        printf("no Level Zero GPU (%s): skipped (ctest gpu_present fails on a machine that should have the GPU; SLUICE_TEST_ALLOW_NO_GPU=1 accepts none)\n", sy_error());
        return 77;
    }
    printf("device %s\n", sy_device_name());
    int ok = fp_selftest();

    gguf *g = gguf_open(argv[1]);
    model_params mp = {.n_ctx = 64, .n_ubatch = 16, .expert_cache_bytes = (size_t)2048 << 20, .n_threads = 4, .mtp = 0, .draft_max = 0, .draft_model = nullptr, .gpu = 0, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
    model *m = model_load(argv[1], g, &mp);

    if (getenv("SYCL_CHECK_PICK_ONLY")) {
        ok &= check_mm_pick();
        model_free(m);
        gguf_close(g);
        printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (getenv("SYCL_CHECK_Y3B_ONLY")) {
        ok &= check_y3b(m);
        model_free(m);
        gguf_close(g);
        printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (getenv("SYCL_CHECK_Y3A_ONLY")) {
        ok &= check_y3a(m);
        model_free(m);
        gguf_close(g);
        printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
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

    if (!getenv("SYCL_LAYER_ONLY")) ok &= quant_ties(b);

    // Y2: the batch kernels.
    bigbufs bb;
    bb.x = (float *)sy_alloc_shared((size_t)MAX_N * 4096 * 4);
    bb.y = (float *)sy_alloc_shared((size_t)MAX_N * MAX_ROWS * 4 * 2);
    bb.d = (float *)sy_alloc_shared((size_t)MAX_N * 4096 / 32 * 4);
    bb.q = (int8_t *)sy_alloc_shared((size_t)MAX_N * 4096);
    bb.tiles = (uint32_t *)sy_alloc_shared(4 * 4 * 4096);
    bb.in_idx = (uint32_t *)sy_alloc_shared(4 << 15);
    bb.out_idx = (uint32_t *)sy_alloc_shared(4 << 15);
    bb.table = (const void **)sy_alloc_shared(8 * 1024);
    if (!bb.x || !bb.y || !bb.d || !bb.q || !bb.tiles || !bb.in_idx || !bb.out_idx || !bb.table) die("sycl check: batch buffers: %s", sy_error());
    if (getenv("SYCL_CHECK_E511_SCOUT")) {
        scout_e511(m, bb);
        model_free(m);
        gguf_close(g);
        return 0;
    }
    if (getenv("SYCL_CHECK_E510_SCOUT")) {
        scout_e510(m, bb);
        model_free(m);
        gguf_close(g);
        return 0;
    }
    if (getenv("SYCL_CHECK_Y5F_ONLY")) {
        ok &= check_y5f_head(m, b);
        ok &= check_y5f(m, bb);
        model_free(m);
        gguf_close(g);
        printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (getenv("SYCL_CHECK_BF16_PATH_ONLY")) { // the BF16 path cases of sk_mm alone (T1, T2, T3 own, T4)
        ok &= check_bf16_path(bb);
        model_free(m);
        gguf_close(g);
        printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (getenv("SYCL_LOWIQ")) ok &= check_lowiq(bb); // Q4.12k-b1; ctest sycl_lowiq (Q4.12k-b2, cmake/q4_daslab.cmake)
    if (getenv("SYCL_LOWIQ_ONLY")) {
        printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (!getenv("SYCL_LAYER_ONLY")) ok &= check_row_lengths(bb);
    if (!getenv("SYCL_LAYER_ONLY")) ok &= check_bf16_shapes(bb);
    if (!getenv("SYCL_LAYER_ONLY")) ok &= check_bf16_batch(bb);
    if (!getenv("SYCL_LAYER_ONLY")) ok &= check_bf16_path(bb);
    if (getenv("SYCL_CHECK_BF16_ONLY")) { // the BF16 matrix cases alone (the mutants of the all-tokens comparison run this)
        model_free(m);
        gguf_close(g);
        printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (getenv("SYCL_CHECK_ROWLEN_ONLY")) {
        model_free(m);
        gguf_close(g);
        printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (!getenv("SYCL_LAYER_ONLY")) ok &= check_invariance(m, bb);
    if (!getenv("SYCL_LAYER_ONLY")) ok &= check_y5d(m, bb);
    if (!getenv("SYCL_LAYER_ONLY")) ok &= check_y5f(m, bb);
    if (getenv("SYCL_CHECK_Y5D_ONLY")) {
        model_free(m);
        gguf_close(g);
        printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (!getenv("SYCL_LAYER_ONLY")) {
    if (getenv("SYCL_CHECK_INV_ONLY")) { // only the batch/single invariance cases (Y4 round 2)
        model_free(m);
        gguf_close(g);
        printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    const int nmax = getenv("SYCL_CHECK_NMAX") ? atoi(getenv("SYCL_CHECK_NMAX")) : MAX_N;
    const int ns[13] = {1, 2, 4, 8, 13, 16, 32, 64, 97, 128, 256, 512, 2048};
    for (int k = 0; k < 13; k++) {
        const int nb = ns[k];
        if (nb > nmax) continue;
        if (!getenv("SYCL_CHECK_TIME") && (nb == 2 || nb == 4 || nb == 8 || nb == 16 || nb == 32 || nb == 128 || nb == 256)) continue; // sizes only for the small-batch timing
#define DENSE_N(what, mat, rows) ok &= check_dense(bb, what, (mat).t->type, (mat).data, (mat).n_in, rows, nb)
        DENSE_N("q8_0 attn_qkv, layer 0", l0->wqkv, l0->wqkv.n_out);
        DENSE_N("q8_0 ssm_out, layer 0", l0->ssm_out, l0->ssm_out.n_out);
        DENSE_N("q8_0 ffn_down_shexp, layer 0", l0->down_shexp, l0->down_shexp.n_out);
        DENSE_N("q8_0 attn_k, layer 3", l3->wk, l3->wk.n_out);
        DENSE_N("f32 router, layer 0", l0->gate_inp, l0->gate_inp.n_out);
        DENSE_N("f32 ssm_alpha, layer 0", l0->ssm_alpha, l0->ssm_alpha.n_out);
        DENSE_N("f32 shared expert gate, layer 0", l0->gate_inp_shexp, l0->gate_inp_shexp.n_out);
        DENSE_N("q6_k output, first 4099 rows", m->output, 4099);
#undef DENSE_N
        if (nb == 97 || nb == 512) {
            // n_rows % 32 in 1..24 (and 8 rows alone): the last row group of every pre configuration must read inside the decoded
            // rows; the scratch is freed first so the call allocates exactly what it needs.
            const int pad_rows[3] = {8, 4101, 4120};
            for (int r = 0; r < 3; r++) {
                sk_mm_reset_scratch();
                char what[64];
                snprintf(what, sizeof what, "q6_k output, first %d rows", pad_rows[r]);
                ok &= check_dense(bb, what, m->output.t->type, m->output.data, m->output.n_in, pad_rows[r], nb);
            }
        }
        for (int i = 0; i < 3; i++) {
            const int il = layers[i], e = 5 + i;
            const layer *l = &m->layers[il];
            expert_cache *cache = m->caches[m->layer_cache[il]];
            expert_ptrs ptr;
            ec_acquire(cache, m->layer_local[il], &e, 1, 0, &ptr);
            char what[64];
            snprintf(what, sizeof what, "expert gate type %u, layer %d", l->type_gate, il);
            ok &= check_dense(bb, what, l->type_gate, ptr.gate, m->n_embd, m->n_ff, nb);
            snprintf(what, sizeof what, "expert down type %u, layer %d", l->type_down, il);
            ok &= check_dense(bb, what, l->type_down, ptr.down, m->n_ff, m->n_embd, nb);
            ec_release(cache);
        }
    }
    // Routed-expert tiles, as the handoff builds them: four experts with 1, 40, 7 and 70 members (70 is a whole tile and a
    // partial one) of 97 inputs.
    {
        const int ids[4] = {5, 17, 60, 101}, cnt[4] = {1, 40, 7, 70}, cnt_big[4] = {130, 70, 64, 9}, cnt_huge[4] = {512, 448, 320, 256};
        for (int i = 0; i < 3; i++) {
            const int il = layers[i];
            const layer *l = &m->layers[il];
            expert_cache *cache = m->caches[m->layer_cache[il]];
            expert_ptrs ptr[4];
            ec_acquire(cache, m->layer_local[il], ids, 4, 0, ptr);
            const void *gh[4], *dh[4];
            for (int e = 0; e < 4; e++) {
                gh[e] = ptr[e].gate;
                dh[e] = ptr[e].down;
            }
            char what[96];
            snprintf(what, sizeof what, "experts gate type %u, layer %d", l->type_gate, il);
            ok &= check_experts(bb, what, l->type_gate, m->n_embd, m->n_ff, 4, gh, cnt, 97);
            snprintf(what, sizeof what, "experts down type %u, layer %d", l->type_down, il);
            ok &= check_experts(bb, what, l->type_down, m->n_ff, m->n_embd, 4, dh, cnt, 97);
            // 273 members of the same 4 experts (68 a matrix) and, for layer 0, 1,536 (384 a matrix: sk_mm_experts takes the decode-pass design)
            snprintf(what, sizeof what, "experts gate type %u, layer %d, 273 members", l->type_gate, il);
            ok &= check_experts(bb, what, l->type_gate, m->n_embd, m->n_ff, 4, gh, cnt_big, 97);
            snprintf(what, sizeof what, "experts down type %u, layer %d, 273 members", l->type_down, il);
            ok &= check_experts(bb, what, l->type_down, m->n_ff, m->n_embd, 4, dh, cnt_big, 97);
            {
                const void *uh[4];
                for (int e = 0; e < 4; e++) uh[e] = ptr[e].up;
                const int cnt_multi[4] = {200, 150, 129, 77};
                snprintf(what, sizeof what, "y5b tile split+fused, layer %d, 273 members", il);
                ok &= check_y5b(bb, what, l->type_gate, m->n_embd, m->n_ff, 4, gh, uh, cnt_big);
                snprintf(what, sizeof what, "y5b tile split+fused, layer %d, 556 members", il);
                ok &= check_y5b(bb, what, l->type_gate, m->n_embd, m->n_ff, 4, gh, uh, cnt_multi);
                if (l->type_gate != l->type_down) { // gate and down tensors (21/23 on layer 0, 21/14 on layer 34, 23/14 on layer 39) as two matrices of different types, 512 inputs, 512 rows
                    snprintf(what, sizeof what, "y5b mixed types, layer %d, 273 members", il);
                    ok &= check_y5b_mixed(bb, what, l->type_gate, gh, gguf_row_bytes(l->type_gate, m->n_embd), l->type_down, dh, gguf_row_bytes(l->type_down, m->n_ff), 512, 512, 4, cnt_big);
                }
            }
            if (i == 0) {
                snprintf(what, sizeof what, "experts gate type %u, layer %d, 1536 members", l->type_gate, il);
                ok &= check_experts(bb, what, l->type_gate, m->n_embd, m->n_ff, 4, gh, cnt_huge, 97);
                snprintf(what, sizeof what, "experts down type %u, layer %d, 1536 members", l->type_down, il);
                ok &= check_experts(bb, what, l->type_down, m->n_ff, m->n_embd, 4, dh, cnt_huge, 97);
            }
            ec_release(cache);
        }
    }
    // n_in = 2112 (66 sub-blocks, not a multiple of the KB = 4 stage): synthetic Q8_0 experts through sk_mm_experts and every
    // configuration, so the next-stage prefetch of the fused kernels meets a partial last stage. The prefetch has no visible
    // result: that it stays inside the block is shown by reading its guard (sb0 + 2 * KB <= subs), no mutation kills it.
    {
        const int pn_in = 2112, pn_rows = 96, pne = 4;
        const size_t prow = gguf_row_bytes(T_Q8_0, pn_in);
        std::vector<void *> pw;
        unsigned seed = 77;
        for (int e = 0; e < pne; e++) {
            uint8_t *w = (uint8_t *)sy_alloc_shared(prow * pn_rows);
            if (!w) die("sycl check: weights: %s", sy_error());
            for (int r = 0; r < pn_rows; r++)
                for (int sb = 0; sb < pn_in / 32; sb++) {
                    uint8_t *blk = w + (size_t)r * prow + (size_t)sb * 34;
                    const uint16_t h = _cvtss_sh(0.002f + 0.0001f * (float)(rand_r(&seed) % 40), 0);
                    memcpy(blk, &h, 2);
                    for (int i = 0; i < 32; i++) blk[2 + i] = (uint8_t)(rand_r(&seed) & 255);
                }
            pw.push_back(w);
        }
        const int pcnt[4] = {70, 9, 33, 1};
        ok &= check_experts(bb, "q8_0 experts, n_in 2112 (66 sub-blocks)", T_Q8_0, pn_in, pn_rows, pne, (const void *const *)pw.data(), pcnt, 97);
        for (void *w : pw) sy_free(w);
    }
    }
    // A whole layer at the real member counts. SYCL_LAYER_DUMP is either the committed fixture (one layer, n x 8 ids; layer
    // SYCL_LAYER_IL, default 18, for the tensors) or a full 39-layer sluice --dump-experts file (layer SYCL_LAYER_IL; with
    // SYCL_LAYER_ALL=1 all of them are timed). A missing or short file fails the test.
    {
        const char *dump = getenv("SYCL_LAYER_DUMP");
        if (!dump) dump = "tests/data/experts-l18-1314.i32";
        const int ln = getenv("SYCL_LAYER_N") ? atoi(getenv("SYCL_LAYER_N")) : 1314;
        const int lil = getenv("SYCL_LAYER_IL") ? atoi(getenv("SYCL_LAYER_IL")) : 18;
        FILE *f = fopen(dump, "rb");
        if (!f) {
            fprintf(stderr, "layer case FAIL: cannot open the expert dump %s\n", dump);
            ok = 0;
        } else {
            fseek(f, 0, SEEK_END);
            const long bytes = ftell(f);
            fseek(f, 0, SEEK_SET);
            const size_t one = (size_t)ln * 8, full = (size_t)39 * ln * 8;
            if ((size_t)bytes < one * 4) {
                fprintf(stderr, "layer case FAIL: %s has %ld bytes, one layer of %d tokens needs %zu\n", dump, bytes, ln, one * 4);
                ok = 0;
            } else {
                const bool is_full = (size_t)bytes >= full * 4;
                std::vector<int> rows(is_full ? full : one);
                if (fread(rows.data(), 4, rows.size(), f) != rows.size()) die("sycl check: cannot read %s", dump);
                const int *layer_rows = rows.data() + (is_full ? (size_t)lil * one : 0);
                const bool all = getenv("SYCL_LAYER_ALL") != nullptr;
                if (all && !is_full) {
                    fprintf(stderr, "layer case FAIL: SYCL_LAYER_ALL needs a full 39-layer dump, %s has one layer\n", dump);
                    ok = 0;
                } else if (!all) {
                    ok &= check_layer(bb, m, layer_rows, ln, lil, !getenv("SYCL_LAYER_NOSAMPLE"), getenv("SYCL_LAYER_VARIANTS") != nullptr, nullptr);
                } else {
                    double sum = 0;
                    for (int il = 0; il < 39; il++) ok &= check_layer(bb, m, rows.data() + (size_t)il * one, ln, il, false, false, &sum);
                    fprintf(stderr, "  TIME layer-total layers 0..38 at %d tokens: %.1f us (gate+up+down)\n", ln, sum);
                }
            }
            fclose(f);
        }
    }
    sy_free(bb.x); sy_free(bb.y); sy_free(bb.d); sy_free(bb.q); sy_free(bb.tiles); sy_free(bb.in_idx); sy_free(bb.out_idx); sy_free(bb.table);
    if (getenv("SYCL_LAYER_ONLY")) { // only the layer case (timing): tools/sycl/y5b_layer.sh
        printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }

    sy_free(b.x); sy_free(b.y); sy_free(b.d); sy_free(b.q);
    ok &= check_mm_pick();
    ok &= check_y3a(m);
    ok &= check_y3b(m);
    model_free(m);
    gguf_close(g);
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
