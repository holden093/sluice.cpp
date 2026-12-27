// Functional tests for all NemoChonk SYCL kernels (src/sycl/kernels_nemochonk.cpp & kernels_dsa.cpp)
// on the device selected by tests/lp_cpu_dev.cpp (OpenCL CPU device on carl, or Level Zero GPU).
// Uses plain scalar C/C++ references (no AVX-VNNI-INT8 required) so it runs natively at full speed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "sycl/kernels_nemochonk.h"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"
extern "C" {
#include "gguf.h"
}

namespace {

uint64_t g_rng = 0x123456789abcdef0ull;
uint64_t rng_u64() {
    uint64_t x = g_rng;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return g_rng = x;
}
float rng_f(float lo = -2.0f, float hi = 2.0f) {
    const double u = static_cast<double>(rng_u64() >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
}

template <typename T>
T *alloc_u(size_t n) {
    return static_cast<T *>(sy_alloc_shared(std::max<size_t>(1, n) * sizeof(T)));
}

void fill_f(float *p, size_t n, float lo = -2.0f, float hi = 2.0f) {
    for (size_t i = 0; i < n; i++) p[i] = rng_f(lo, hi);
}

float max_abs(const float *a, const float *b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

float f16_to_f32_scalar(uint16_t h) {
    _Float16 f;
    memcpy(&f, &h, 2);
    return static_cast<float>(f);
}
uint16_t f32_to_f16_scalar(float x) {
    _Float16 f = static_cast<_Float16>(x);
    uint16_t h;
    memcpy(&h, &f, 2);
    return h;
}

// Scalar Q8_0 / Q8_K reference (matches src/quant.c bit-for-bit)
void ref_q8_0(const float *x, int8_t *q, float *d, size_t n) {
    for (size_t b = 0; b < n / 32; b++) {
        const float *xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) amax = std::max(amax, std::fabs(xb[i]));
        const float mul = amax != 0.0f ? 127.0f / amax : 0.0f;
        for (int i = 0; i < 32; i++) {
            const float v = std::rintf(xb[i] * mul);
            q[b * 32 + i] = static_cast<int8_t>(std::max(-128.0f, std::min(127.0f, v)));
        }
        d[b] = f16_to_f32_scalar(f32_to_f16_scalar(amax / 127.0f));
    }
}

void ref_q8_k(const float *x, int8_t *q, float *d, size_t n) {
    for (size_t b = 0; b < n / 256; b++) {
        const float *xb = x + b * 256;
        float amax = 0.0f;
        int idx = 0;
        for (int i = 0; i < 256; i++) {
            const float ax = std::fabs(xb[i]);
            if (ax > amax) { amax = ax; idx = i; }
        }
        if (amax == 0.0f) {
            memset(q + b * 256, 0, 256);
            d[b] = 0.0f;
            continue;
        }
        const float iscale = -127.0f / xb[idx];
        for (int i = 0; i < 256; i++) {
            const int qi = static_cast<int>(std::rintf(iscale * xb[i]));
            q[b * 256 + i] = static_cast<int8_t>(qi < 127 ? qi : 127);
        }
        d[b] = 1.0f / iscale;
    }
}

void check_quant_exact(const char *tag, uint32_t wtype, const float *y, const int8_t *q, const float *dq, size_t n) {
    const size_t blk = (wtype == T_Q8_0 || wtype == T_MXFP4) ? 32 : 256;
    std::vector<int8_t> rq(n);
    std::vector<float> rd(n / blk);
    if (blk == 32) ref_q8_0(y, rq.data(), rd.data(), n);
    else ref_q8_k(y, rq.data(), rd.data(), n);
    if (memcmp(q, rq.data(), n) != 0) {
        for (size_t i = 0; i < n; i++) {
            if (q[i] != rq[i]) {
                fprintf(stderr, "FAIL [%s] quant q[%zu]: got %d want %d\n", tag, i, q[i], rq[i]);
                exit(1);
            }
        }
    }
    if (memcmp(dq, rd.data(), (n / blk) * 4) != 0) {
        for (size_t i = 0; i < n / blk; i++) {
            if (dq[i] != rd[i]) {
                fprintf(stderr, "FAIL [%s] quant d[%zu]: got %.9g want %.9g\n", tag, i, dq[i], rd[i]);
                exit(1);
            }
        }
    }
}

void ref_rmsnorm(const float *x, const float *w, float *y, int dim, float eps) {
    double s = 0.0;
    for (int i = 0; i < dim; i++) s += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(s / dim) + eps);
    for (int i = 0; i < dim; i++) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

float ref_silu(float x) { return x / (1.0f + std::exp(-x)); }
float ref_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float ref_softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }
float ref_relu_sqr(float x, float limit) {
    if (x <= 0.0f) return 0.0f;
    const float c = limit > 0.0f ? limit * std::tanh(x / limit) : x;
    return c * c;
}

void check_tol(const char *tag, float err, float tol) {
    if (!(err <= tol)) {
        fprintf(stderr, "FAIL [%s]: max_abs=%g > tol=%g\n", tag, err, tol);
        exit(1);
    }
    printf("PASS [%-32s] max_abs=%.3e\n", tag, err);
}

// 1. sk_nc_hc_read_norm
void test_hc_read_norm(int n, int E) {
    const float eps = 1e-6f;
    float *st = alloc_u<float>(static_cast<size_t>(n) * 3 * E);
    float *wr = alloc_u<float>(3), *wn = alloc_u<float>(E), *y = alloc_u<float>(static_cast<size_t>(n) * E);
    int8_t *q = alloc_u<int8_t>(static_cast<size_t>(n) * E);
    float *dq = alloc_u<float>(static_cast<size_t>(n) * (E / 32));
    fill_f(st, static_cast<size_t>(n) * 3 * E);
    fill_f(wr, 3, -1.0f, 1.0f);
    fill_f(wn, E, 0.5f, 1.5f);
    std::vector<float> ref(static_cast<size_t>(n) * E), tmp(E);
    for (int t = 0; t < n; t++) {
        for (int j = 0; j < E; j++)
            tmp[j] = wr[0] * st[t * 3 * E + j] + wr[1] * st[t * 3 * E + E + j] + wr[2] * st[t * 3 * E + 2 * E + j];
        ref_rmsnorm(tmp.data(), wn, ref.data() + static_cast<size_t>(t) * E, E, eps);
    }
    for (uint32_t wt : {uint32_t(0), uint32_t(T_Q8_0), uint32_t(T_MXFP4), uint32_t(T_IQ3_S)}) {
        sk_nc_hc_read_norm(wt, st, wr, wn, y, q, dq, n, E, eps);
        sk_wait();
        char tag[64];
        snprintf(tag, sizeof tag, "hc_read_norm n=%d E=%d t=%u", n, E, wt);
        check_tol(tag, max_abs(y, ref.data(), ref.size()), 1e-5f);
        if (wt != 0) check_quant_exact(tag, wt, y, q, dq, ref.size());
    }
    sy_free(st); sy_free(wr); sy_free(wn); sy_free(y); sy_free(q); sy_free(dq);
}

// 2. sk_nc_hc_write
void test_hc_write(int n, int E) {
    float *st = alloc_u<float>(static_cast<size_t>(n) * 3 * E);
    float *mx = alloc_u<float>(9), *ww = alloc_u<float>(3), *up = alloc_u<float>(static_cast<size_t>(n) * E);
    fill_f(st, static_cast<size_t>(n) * 3 * E);
    fill_f(mx, 9, -1.0f, 1.0f);
    fill_f(ww, 3, -1.0f, 1.0f);
    fill_f(up, static_cast<size_t>(n) * E);
    std::vector<float> ref(st, st + static_cast<size_t>(n) * 3 * E);
    for (int t = 0; t < n; t++) {
        for (int j = 0; j < E; j++) {
            const float a0 = ref[t * 3 * E + j], a1 = ref[t * 3 * E + E + j], a2 = ref[t * 3 * E + 2 * E + j];
            const float u = up[t * E + j];
            ref[t * 3 * E + j] = mx[0] * a0 + mx[1] * a1 + mx[2] * a2 + ww[0] * u;
            ref[t * 3 * E + E + j] = mx[3] * a0 + mx[4] * a1 + mx[5] * a2 + ww[1] * u;
            ref[t * 3 * E + 2 * E + j] = mx[6] * a0 + mx[7] * a1 + mx[8] * a2 + ww[2] * u;
        }
    }
    sk_nc_hc_write(st, mx, ww, up, n, E);
    sk_wait();
    char tag[64];
    snprintf(tag, sizeof tag, "hc_write n=%d E=%d", n, E);
    check_tol(tag, max_abs(st, ref.data(), ref.size()), 1e-5f);
    sy_free(st); sy_free(mx); sy_free(ww); sy_free(up);
}

// 3. sk_nc_layernorm
void test_layernorm(int n, int dim) {
    const float eps = 1e-6f;
    float *x = alloc_u<float>(static_cast<size_t>(n) * dim);
    float *w = alloc_u<float>(dim), *b = alloc_u<float>(dim), *y = alloc_u<float>(static_cast<size_t>(n) * dim);
    int8_t *q = alloc_u<int8_t>(static_cast<size_t>(n) * dim);
    float *dq = alloc_u<float>(static_cast<size_t>(n) * std::max(1, dim / 32));
    fill_f(x, static_cast<size_t>(n) * dim, -5.0f, 5.0f);
    fill_f(w, dim, 0.5f, 1.5f);
    fill_f(b, dim, -0.5f, 0.5f);
    std::vector<float> ref(static_cast<size_t>(n) * dim);
    for (int t = 0; t < n; t++) {
        const float *xr = x + static_cast<size_t>(t) * dim;
        double sum = 0.0, var = 0.0;
        for (int i = 0; i < dim; i++) sum += xr[i];
        const double mean = sum / dim;
        for (int i = 0; i < dim; i++) { const double d = xr[i] - mean; var += d * d; }
        const float inv = 1.0f / std::sqrt(static_cast<float>(var / dim) + eps);
        for (int i = 0; i < dim; i++) ref[t * dim + i] = static_cast<float>(xr[i] - mean) * inv * w[i] + b[i];
    }
    const std::vector<uint32_t> types = (dim % 256 == 0)
        ? std::vector<uint32_t>{0, T_Q8_0, T_Q4_K}
        : std::vector<uint32_t>{0, T_Q8_0};
    for (uint32_t wt : types) {
        sk_nc_layernorm(wt, x, w, b, y, q, dq, n, dim, eps);
        sk_wait();
        char tag[64];
        snprintf(tag, sizeof tag, "layernorm n=%d d=%d t=%u", n, dim, wt);
        check_tol(tag, max_abs(y, ref.data(), ref.size()), 1e-5f);
        if (wt != 0) check_quant_exact(tag, wt, y, q, dq, ref.size());
    }
    // in-place x == y check
    memcpy(y, x, ref.size() * 4);
    sk_nc_layernorm(0, y, w, b, y, nullptr, nullptr, n, dim, eps);
    sk_wait();
    char tag[64];
    snprintf(tag, sizeof tag, "layernorm_inplace n=%d d=%d", n, dim);
    check_tol(tag, max_abs(y, ref.data(), ref.size()), 1e-5f);
    sy_free(x); sy_free(w); sy_free(b); sy_free(y); sy_free(q); sy_free(dq);
}

// 4. sk_nc_relu_sqr_clamp (+ fused quant)
void test_relu_sqr(size_t n) {
    const float limit = 16.0f;
    float *x = alloc_u<float>(n), *y = alloc_u<float>(n);
    int8_t *q = alloc_u<int8_t>(n);
    float *dq = alloc_u<float>(n / 32);
    fill_f(x, n, -40.0f, 40.0f);
    x[0] = 0.0f; x[1] = -1e-6f; x[2] = 1e-6f; x[3] = 200.0f;
    std::vector<float> ref(n);
    for (size_t i = 0; i < n; i++) ref[i] = ref_relu_sqr(x[i], limit);
    sk_nc_relu_sqr_clamp(x, y, n, limit);
    sk_wait();
    char tag[64];
    snprintf(tag, sizeof tag, "relu_sqr_clamp n=%zu", n);
    check_tol(tag, max_abs(y, ref.data(), n), 1e-4f);
    for (uint32_t wt : {uint32_t(T_Q8_0), uint32_t(T_MXFP4), uint32_t(T_IQ2_XS)}) {
        memset(q, 0, n); memset(dq, 0, (n / 32) * 4);
        sk_nc_relu_sqr_clamp_quant(wt, x, y, q, dq, n, limit);
        sk_wait();
        snprintf(tag, sizeof tag, "relu_sqr_quant n=%zu t=%u", n, wt);
        check_tol(tag, max_abs(y, ref.data(), n), 1e-4f);
        check_quant_exact(tag, wt, y, q, dq, n);
    }
    sy_free(x); sy_free(y); sy_free(q); sy_free(dq);
}

// 5. sk_nc_route (including exact tie-breaking!)
void test_route(int n, int E, int K, int bias_on_logits) {
    const float scale = 3.16f;
    float *lg = alloc_u<float>(static_cast<size_t>(n) * E), *pb = alloc_u<float>(E);
    uint32_t *ids = alloc_u<uint32_t>(static_cast<size_t>(n) * K);
    float *ws = alloc_u<float>(static_cast<size_t>(n) * K);
    fill_f(lg, static_cast<size_t>(n) * E, -4.0f, 4.0f);
    fill_f(pb, E, -0.5f, 0.5f);
    // Inject exact ties on token 0
    for (int e = 0; e < std::min(E, 32); e++) { lg[e] = 1.5f; pb[e] = 0.0f; }
    sk_nc_route(lg, pb, ids, ws, n, E, K, bias_on_logits, 1, scale);
    sk_wait();
    float max_werr = 0.0f;
    for (int t = 0; t < n; t++) {
        std::vector<float> p(E), sc(E);
        for (int e = 0; e < E; e++) {
            p[e] = ref_sigmoid(lg[t * E + e]);
            sc[e] = (bias_on_logits ? lg[t * E + e] : p[e]) + pb[e];
        }
        std::vector<int> order(E);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
            if (sc[a] != sc[b]) return sc[a] > sc[b];
            return a < b;
        });
        float sum = 0.0f;
        for (int k = 0; k < K; k++) sum += p[order[k]];
        const float inv = scale / std::max(sum, 6.103515625e-5f);
        for (int k = 0; k < K; k++) {
            const uint32_t want_id = static_cast<uint32_t>(order[k]);
            if (ids[t * K + k] != want_id) {
                fprintf(stderr, "FAIL [route n=%d E=%d K=%d bl=%d] t=%d k=%d id=%u want=%u (sc=%.7g vs %.7g)\n",
                        n, E, K, bias_on_logits, t, k, ids[t * K + k], want_id, sc[ids[t * K + k]], sc[want_id]);
                exit(1);
            }
            max_werr = std::max(max_werr, std::fabs(ws[t * K + k] - p[want_id] * inv));
        }
    }
    char tag[64];
    snprintf(tag, sizeof tag, "route E=%d K=%d bl=%d", E, K, bias_on_logits);
    check_tol(tag, max_werr, 1e-5f);
    sy_free(lg); sy_free(pb); sy_free(ids); sy_free(ws);
}

// 6. sk_nc_combine_norm
void test_combine_norm(int n, int K, int d_lat) {
    const float eps = 1e-6f;
    float *eo = alloc_u<float>(static_cast<size_t>(n) * K * d_lat);
    float *ws = alloc_u<float>(static_cast<size_t>(n) * K), *nw = alloc_u<float>(d_lat);
    float *y = alloc_u<float>(static_cast<size_t>(n) * d_lat);
    int8_t *q = alloc_u<int8_t>(static_cast<size_t>(n) * d_lat);
    float *dq = alloc_u<float>(static_cast<size_t>(n) * (d_lat / 32));
    fill_f(eo, static_cast<size_t>(n) * K * d_lat);
    fill_f(ws, static_cast<size_t>(n) * K, 0.0f, 1.0f);
    fill_f(nw, d_lat, 0.5f, 1.5f);
    std::vector<float> ref(static_cast<size_t>(n) * d_lat), tmp(d_lat);
    for (int t = 0; t < n; t++) {
        std::fill(tmp.begin(), tmp.end(), 0.0f);
        for (int k = 0; k < K; k++)
            for (int j = 0; j < d_lat; j++)
                tmp[j] += ws[t * K + k] * eo[(t * K + k) * d_lat + j];
        ref_rmsnorm(tmp.data(), nw, ref.data() + static_cast<size_t>(t) * d_lat, d_lat, eps);
    }
    for (uint32_t wt : {uint32_t(0), uint32_t(T_Q8_0), uint32_t(T_IQ4_XS)}) {
        sk_nc_combine_norm(wt, eo, ws, nw, y, q, dq, n, K, d_lat, eps);
        sk_wait();
        char tag[64];
        snprintf(tag, sizeof tag, "combine_norm d=%d t=%u", d_lat, wt);
        check_tol(tag, max_abs(y, ref.data(), ref.size()), 1e-5f);
        if (wt != 0) check_quant_exact(tag, wt, y, q, dq, ref.size());
    }
    sy_free(eo); sy_free(ws); sy_free(nw); sy_free(y); sy_free(q); sy_free(dq);
}

// 7. sk_nc_eh_concat
void test_eh_concat(int n, int E) {
    const float eps = 1e-6f;
    float *e = alloc_u<float>(static_cast<size_t>(n) * E), *h = alloc_u<float>(static_cast<size_t>(n) * E);
    float *en = alloc_u<float>(E), *hn = alloc_u<float>(E), *y = alloc_u<float>(static_cast<size_t>(n) * 2 * E);
    int8_t *q = alloc_u<int8_t>(static_cast<size_t>(n) * 2 * E);
    float *dq = alloc_u<float>(static_cast<size_t>(n) * (2 * E / 32));
    fill_f(e, static_cast<size_t>(n) * E); fill_f(h, static_cast<size_t>(n) * E);
    fill_f(en, E, 0.5f, 1.5f); fill_f(hn, E, 0.5f, 1.5f);
    std::vector<float> ref(static_cast<size_t>(n) * 2 * E);
    for (int t = 0; t < n; t++) {
        ref_rmsnorm(e + t * E, en, ref.data() + t * 2 * E, E, eps);
        ref_rmsnorm(h + t * E, hn, ref.data() + t * 2 * E + E, E, eps);
    }
    for (uint32_t wt : {uint32_t(0), uint32_t(T_Q8_0), uint32_t(T_Q4_K)}) {
        sk_nc_eh_concat(wt, e, h, en, hn, y, q, dq, n, E, eps);
        sk_wait();
        char tag[64];
        snprintf(tag, sizeof tag, "eh_concat n=%d E=%d t=%u", n, E, wt);
        check_tol(tag, max_abs(y, ref.data(), ref.size()), 1e-5f);
        if (wt != 0) check_quant_exact(tag, wt, y, q, dq, ref.size());
    }
    sy_free(e); sy_free(h); sy_free(en); sy_free(hn); sy_free(y); sy_free(q); sy_free(dq);
}

// 8-11. GDP suite (conv_silu_l2, decay, update + snapshots, gate_norm)
void test_gdp(int n, int n_keep, int h, int d, int v, int r, int K) {
    const int hd = h * d, hv = h * v, ch = h * (d + r * (d + v)), Km1 = K - 1;
    const float l2_eps = 1e-6f, rms_eps = 1e-6f;
    float *qo = alloc_u<float>(static_cast<size_t>(n) * hd);
    float *ko = alloc_u<float>(static_cast<size_t>(n) * r * hd);
    float *vo = alloc_u<float>(static_cast<size_t>(n) * r * hv);
    float *cs = alloc_u<float>(static_cast<size_t>(ch) * Km1);
    float *csnap = alloc_u<float>(static_cast<size_t>(std::max(1, n_keep)) * ch * Km1);
    float *cw = alloc_u<float>(static_cast<size_t>(ch) * K);
    float *conv = alloc_u<float>(static_cast<size_t>(n) * ch);
    fill_f(qo, static_cast<size_t>(n) * hd);
    fill_f(ko, static_cast<size_t>(n) * r * hd);
    fill_f(vo, static_cast<size_t>(n) * r * hv);
    fill_f(cs, static_cast<size_t>(ch) * Km1);
    fill_f(cw, static_cast<size_t>(ch) * K, -0.5f, 0.5f);

    std::vector<float> ref_cs(cs, cs + static_cast<size_t>(ch) * Km1);
    std::vector<float> ref_csnap(static_cast<size_t>(std::max(1, n_keep)) * ch * Km1, 0.0f);
    std::vector<float> ref_conv(static_cast<size_t>(n) * ch);
    std::vector<float> row(Km1 + n);
    for (int c = 0; c < ch; c++) {
        for (int i = 0; i < Km1; i++) row[i] = ref_cs[c * Km1 + i];
        for (int t = 0; t < n; t++) {
            float val = (c < hd) ? qo[t * hd + c] : (c < hd * (1 + r) ? ko[t * r * hd + (c - hd)] : vo[t * r * hv + (c - hd * (1 + r))]);
            row[Km1 + t] = val;
        }
        for (int t = 0; t < n; t++) {
            float acc = 0.0f;
            for (int j = 0; j < K; j++) acc += row[t + j] * cw[c * K + j];
            ref_conv[t * ch + c] = ref_silu(acc);
        }
        for (int i = 0; i < Km1; i++) ref_cs[c * Km1 + i] = row[n + i];
        for (int k = 1; k <= n_keep; k++)
            for (int i = 0; i < Km1; i++) ref_csnap[((k - 1) * ch + c) * Km1 + i] = row[n - k + i];
    }
    for (int t = 0; t < n; t++) {
        for (int idx = 0; idx < (1 + r) * h; idx++) {
            float *p = ref_conv.data() + t * ch + idx * d;
            double s = 0.0;
            for (int i = 0; i < d; i++) s += static_cast<double>(p[i]) * p[i];
            const float inv = 1.0f / std::sqrt(static_cast<float>(s) + l2_eps);
            for (int i = 0; i < d; i++) p[i] *= inv;
        }
    }
    sk_nc_gdp_conv_silu_l2(qo, ko, vo, cs, n_keep ? csnap : nullptr, cw, conv, n, n_keep, h, d, v, r, K, l2_eps);
    sk_wait();
    char tag[64];
    snprintf(tag, sizeof tag, "gdp_conv h=%d n=%d", h, n);
    check_tol(tag, max_abs(conv, ref_conv.data(), ref_conv.size()), 1e-5f);
    check_tol("gdp_conv_state", max_abs(cs, ref_cs.data(), ref_cs.size()), 1e-5f);
    if (n_keep) check_tol("gdp_conv_snap", max_abs(csnap, ref_csnap.data(), ref_csnap.size()), 1e-5f);

    // 9. decay & beta
    float *alpha_r = alloc_u<float>(static_cast<size_t>(n) * h), *dt = alloc_u<float>(h), *sa = alloc_u<float>(h);
    float *gamma = alloc_u<float>(static_cast<size_t>(n) * h);
    float *beta_r = alloc_u<float>(static_cast<size_t>(n) * r * h), *beta = alloc_u<float>(static_cast<size_t>(n) * r * h);
    fill_f(alpha_r, static_cast<size_t>(n) * h, -5.0f, 5.0f);
    fill_f(dt, h, -2.0f, 2.0f);
    fill_f(sa, h, -3.0f, -0.1f);
    fill_f(beta_r, static_cast<size_t>(n) * r * h, -4.0f, 4.0f);
    std::vector<float> ref_g(static_cast<size_t>(n) * h), ref_b(static_cast<size_t>(n) * r * h);
    const float decay_min = -4.0f;
    for (int t = 0; t < n; t++)
        for (int head = 0; head < h; head++)
            ref_g[t * h + head] = std::max(decay_min, std::min(0.0f, ref_softplus(alpha_r[t * h + head] + dt[head]) * sa[head]));
    for (size_t i = 0; i < ref_b.size(); i++) ref_b[i] = ref_sigmoid(beta_r[i]);
    sk_nc_gdp_decay(alpha_r, dt, sa, gamma, beta_r, beta, n, h, r, decay_min);
    sk_wait();
    check_tol("gdp_decay_gamma", max_abs(gamma, ref_g.data(), ref_g.size()), 1e-5f);
    check_tol("gdp_decay_beta", max_abs(beta, ref_b.data(), ref_b.size()), 1e-5f);

    // 10. update + snapshots
    const size_t hvd = static_cast<size_t>(h) * v * d;
    float *ds = alloc_u<float>(hvd), *dsnap = alloc_u<float>(static_cast<size_t>(std::max(1, n_keep)) * hvd);
    float *out = alloc_u<float>(static_cast<size_t>(n) * hv);
    fill_f(ds, hvd, -0.2f, 0.2f);
    std::vector<float> ref_ds(ds, ds + hvd);
    std::vector<float> ref_dsnap(static_cast<size_t>(std::max(1, n_keep)) * hvd, 0.0f);
    std::vector<float> ref_out(static_cast<size_t>(n) * hv);
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    if (n_keep == n) memcpy(ref_dsnap.data() + static_cast<size_t>(n - 1) * hvd, ref_ds.data(), hvd * 4);
    for (int t = 0; t < n; t++) {
        const float *crow = conv + static_cast<size_t>(t) * ch;
        for (int head = 0; head < h; head++) {
            float *S = ref_ds.data() + static_cast<size_t>(head) * v * d;
            const float dec = std::exp(gamma[t * h + head]);
            for (int i = 0; i < v * d; i++) S[i] *= dec;
            for (int u = 0; u < r; u++) {
                const float *ku = crow + hd + static_cast<size_t>(u * h + head) * d;
                const float *vu = crow + hd * (1 + r) + static_cast<size_t>(u * h + head) * v;
                const float bu = beta[(t * r + u) * h + head];
                for (int j = 0; j < v; j++) {
                    float dot = 0.0f;
                    for (int i = 0; i < d; i++) dot += S[j * d + i] * ku[i];
                    const float delta = (vu[j] - dot) * bu;
                    for (int i = 0; i < d; i++) S[j * d + i] += ku[i] * delta;
                }
            }
            const float *qt = crow + static_cast<size_t>(head) * d;
            for (int j = 0; j < v; j++) {
                float dot = 0.0f;
                for (int i = 0; i < d; i++) dot += S[j * d + i] * qt[i];
                ref_out[(t * h + head) * v + j] = dot * scale;
            }
        }
        const int undo = n - 1 - t;
        if (undo >= 1 && undo <= n_keep)
            memcpy(ref_dsnap.data() + static_cast<size_t>(undo - 1) * hvd, ref_ds.data(), hvd * 4);
    }
    sk_nc_gdp_update(ds, n_keep ? dsnap : nullptr, conv, gamma, beta, out, n, n_keep, h, d, v, r);
    sk_wait();
    snprintf(tag, sizeof tag, "gdp_update h=%d n=%d", h, n);
    check_tol(tag, max_abs(out, ref_out.data(), ref_out.size()), 1e-5f);
    check_tol("gdp_update_state", max_abs(ds, ref_ds.data(), ref_ds.size()), 1e-5f);
    if (n_keep) check_tol("gdp_update_snap", max_abs(dsnap, ref_dsnap.data(), ref_dsnap.size()), 1e-5f);

    // 11. gate_norm
    float *z = alloc_u<float>(static_cast<size_t>(n) * hv), *sn = alloc_u<float>(hv);
    float *y = alloc_u<float>(static_cast<size_t>(n) * hv);
    int8_t *q = alloc_u<int8_t>(static_cast<size_t>(n) * hv);
    float *dq = alloc_u<float>(static_cast<size_t>(n) * (hv / 32));
    fill_f(z, static_cast<size_t>(n) * hv, -3.0f, 3.0f);
    fill_f(sn, hv, 0.5f, 1.5f);
    std::vector<float> ref_gn(static_cast<size_t>(n) * hv), tmp(v);
    for (int t = 0; t < n; t++) {
        for (int head = 0; head < h; head++) {
            const size_t off = static_cast<size_t>(t * h + head) * v;
            for (int j = 0; j < v; j++) tmp[j] = out[off + j] * ref_silu(z[off + j]);
            ref_rmsnorm(tmp.data(), sn + head * v, ref_gn.data() + off, v, rms_eps);
        }
    }
    for (uint32_t wt : {uint32_t(0), uint32_t(T_Q8_0), uint32_t(T_Q4_K)}) {
        sk_nc_gdp_gate_norm(wt, out, z, sn, y, q, dq, n, h, v, rms_eps);
        sk_wait();
        snprintf(tag, sizeof tag, "gdp_gate_norm h=%d t=%u", h, wt);
        check_tol(tag, max_abs(y, ref_gn.data(), ref_gn.size()), 1e-5f);
        if (wt != 0) check_quant_exact(tag, wt, y, q, dq, ref_gn.size());
    }

    sy_free(qo); sy_free(ko); sy_free(vo); sy_free(cs); sy_free(csnap); sy_free(cw); sy_free(conv);
    sy_free(alpha_r); sy_free(dt); sy_free(sa); sy_free(gamma); sy_free(beta_r); sy_free(beta);
    sy_free(ds); sy_free(dsnap); sy_free(out); sy_free(z); sy_free(sn); sy_free(y); sy_free(q); sy_free(dq);
}

// 12-15. KV store, DSA score, DSA radix top-K, MQA-16 flash attention (dense + split-K + sparse)
void test_dsa_and_mqa16(int n_ctx, int pos0, int n, int top_k, int sparse) {
    constexpr int H = 16, D = 256, IH = 4, ID = 128;
    const float wscale = 1.0f / std::sqrt(static_cast<float>(IH * ID));
    const float ascale = 1.0f / std::sqrt(static_cast<float>(D));

    uint16_t *kv_k = alloc_u<uint16_t>(static_cast<size_t>(n_ctx) * D);
    uint16_t *kv_v = alloc_u<uint16_t>(static_cast<size_t>(n_ctx) * D);
    uint16_t *idx_raw = alloc_u<uint16_t>(static_cast<size_t>(n_ctx) * ID);
    float *k_in = alloc_u<float>(static_cast<size_t>(pos0 + n) * D);
    float *v_in = alloc_u<float>(static_cast<size_t>(pos0 + n) * D);
    float *ik_in = alloc_u<float>(static_cast<size_t>(pos0 + n) * ID);
    fill_f(k_in, static_cast<size_t>(pos0 + n) * D, -1.0f, 1.0f);
    fill_f(v_in, static_cast<size_t>(pos0 + n) * D, -1.0f, 1.0f);
    fill_f(ik_in, static_cast<size_t>(pos0 + n) * ID, -1.0f, 1.0f);

    // 12. kv_store
    sk_nc_kv_store(k_in, v_in, ik_in, kv_k, kv_v, idx_raw, pos0 + n, 0, n_ctx, D, ID);
    sk_wait();
    for (int t = 0; t < pos0 + n; t++) {
        for (int d = 0; d < D; d++) {
            const uint16_t wk = f32_to_f16_scalar(k_in[t * D + d]);
            const uint16_t wv = f32_to_f16_scalar(v_in[t * D + d]);
            if (kv_k[t * D + d] != wk || kv_v[(static_cast<size_t>(d / 32) * n_ctx + t) * 32 + d % 32] != wv) {
                fprintf(stderr, "FAIL [kv_store] t=%d d=%d\n", t, d);
                exit(1);
            }
        }
        for (int d = 0; d < ID; d++) {
            if (idx_raw[t * ID + d] != f32_to_f16_scalar(ik_in[t * ID + d])) {
                fprintf(stderr, "FAIL [kv_store ik] t=%d d=%d\n", t, d);
                exit(1);
            }
        }
    }
    printf("PASS [kv_store ctx=%d n=%d           ] exact\n", n_ctx, pos0 + n);

    // 13 & 14. DSA score + top-K
    const int ld = pos0 + n;
    int *cells = nullptr, *cnt = nullptr;
    if (sparse) {
        float *iq = alloc_u<float>(static_cast<size_t>(n) * IH * ID);
        float *iw = alloc_u<float>(static_cast<size_t>(n) * IH);
        float *scores = alloc_u<float>(static_cast<size_t>(n) * ld);
        cells = alloc_u<int>(static_cast<size_t>(n) * top_k);
        cnt = alloc_u<int>(n);
        fill_f(iq, static_cast<size_t>(n) * IH * ID, -1.0f, 1.0f);
        fill_f(iw, static_cast<size_t>(n) * IH, -1.0f, 1.0f);
        sk_nc_dsa_score(iq, iw, idx_raw, scores, n, pos0, ld, ld, IH, ID, wscale);
        sk_wait();
        float max_serr = 0.0f;
        for (int t = 0; t < n; t++) {
            const int nv = std::min(pos0 + t + 1, ld);
            for (int c = 0; c < ld; c++) {
                if (c >= nv) {
                    if (scores[t * ld + c] != -INFINITY) { fprintf(stderr, "FAIL [dsa_score mask]\n"); exit(1); }
                    continue;
                }
                float ref = 0.0f;
                for (int hh = 0; hh < IH; hh++) {
                    float qk = 0.0f;
                    for (int i = 0; i < ID; i++) qk += iq[(t * IH + hh) * ID + i] * f16_to_f32_scalar(idx_raw[c * ID + i]);
                    if (qk > 0.0f) ref += qk * (iw[t * IH + hh] * wscale);
                }
                max_serr = std::max(max_serr, std::fabs(scores[t * ld + c] - ref));
            }
        }
        char tag[64];
        snprintf(tag, sizeof tag, "dsa_score ld=%d", ld);
        check_tol(tag, max_serr, 1e-4f);

        // Inject exact ties (and -0.0f) into token 0 to verify tie-breaking by lowest cell ID
        if (pos0 + 1 > top_k) {
            for (int c = 0; c < 40 && c < pos0 + 1; c++) scores[c] = (c & 1) ? -0.0f : 0.0f;
        }
        sk_nc_dsa_topk(scores, cells, cnt, n, pos0, ld, top_k);
        sk_wait();
        for (int t = 0; t < n; t++) {
            const int nv = std::min(pos0 + t + 1, ld);
            const int want_cnt = std::min(nv, top_k);
            if (cnt[t] != want_cnt) { fprintf(stderr, "FAIL [dsa_topk cnt] t=%d got=%d want=%d\n", t, cnt[t], want_cnt); exit(1); }
            std::vector<int> ord(nv);
            std::iota(ord.begin(), ord.end(), 0);
            auto norm0 = [](float x) { return x == 0.0f ? 0.0f : x; };
            std::partial_sort(ord.begin(), ord.begin() + want_cnt, ord.end(), [&](int a, int b) {
                const float sa = norm0(scores[t * ld + a]), sb = norm0(scores[t * ld + b]);
                if (sa != sb) return sa > sb;
                return a < b;
            });
            ord.resize(want_cnt);
            std::sort(ord.begin(), ord.end());
            for (int i = 0; i < want_cnt; i++) {
                if (cells[t * top_k + i] != ord[i]) {
                    fprintf(stderr, "FAIL [dsa_topk] t=%d i=%d got=%d want=%d\n", t, i, cells[t * top_k + i], ord[i]);
                    exit(1);
                }
            }
        }
        printf("PASS [dsa_topk ld=%d k=%d             ] exact\n", ld, top_k);
        sy_free(iq); sy_free(iw); sy_free(scores);
    }

    // 15. MQA-16 flash attention (dense or sparse)
    float *q = alloc_u<float>(static_cast<size_t>(n) * H * D);
    float *out = alloc_u<float>(static_cast<size_t>(n) * H * D);
    fill_f(q, static_cast<size_t>(n) * H * D, -1.0f, 1.0f);
    const int max_len = sparse ? top_k : (pos0 + n);
    const size_t wsb = sk_nc_attn_ws_bytes(n, max_len);
    float *ws = wsb ? static_cast<float *>(sy_alloc_shared(wsb)) : nullptr;
    sk_nc_attn_mqa16(q, kv_k, kv_v, cells, cnt, out, ws, n, pos0, n_ctx, top_k);
    sk_wait();

    float max_aerr = 0.0f;
    for (int t = 0; t < n; t++) {
        const int len = sparse ? cnt[t] : (pos0 + t + 1);
        for (int head = 0; head < H; head++) {
            const float *qh = q + (static_cast<size_t>(t) * H + head) * D;
            std::vector<double> sc(len);
            double mx = -std::numeric_limits<double>::infinity();
            for (int j = 0; j < len; j++) {
                const int c = sparse ? cells[t * top_k + j] : j;
                double dot = 0.0;
                for (int d = 0; d < D; d++) dot += static_cast<double>(qh[d]) * f16_to_f32_scalar(kv_k[c * D + d]);
                sc[j] = dot * ascale;
                mx = std::max(mx, sc[j]);
            }
            double den = 0.0;
            double acc[D] = {};
            for (int j = 0; j < len; j++) {
                const int c = sparse ? cells[t * top_k + j] : j;
                const double w = std::exp(sc[j] - mx);
                den += w;
                for (int d = 0; d < D; d++)
                    acc[d] += w * f16_to_f32_scalar(kv_v[(static_cast<size_t>(d / 32) * n_ctx + c) * 32 + d % 32]);
            }
            for (int d = 0; d < D; d++) {
                const float ref = static_cast<float>(acc[d] / den);
                max_aerr = std::max(max_aerr, std::fabs(out[(static_cast<size_t>(t) * H + head) * D + d] - ref));
            }
        }
    }
    char tag[64];
    snprintf(tag, sizeof tag, "mqa16 %s p0=%d n=%d k=%d", sparse ? "sparse" : "dense", pos0, n, max_len);
    check_tol(tag, max_aerr, 5e-4f);

    if (ws) sy_free(ws);
    if (cells) sy_free(cells);
    if (cnt) sy_free(cnt);
    sy_free(q); sy_free(out);
    sy_free(kv_k); sy_free(kv_v); sy_free(idx_raw);
    sy_free(k_in); sy_free(v_in); sy_free(ik_in);
}

} // namespace

int main() {
    test_hc_read_norm(4, 512);
    test_hc_read_norm(3, 3072);
    test_hc_write(4, 3072);
    test_layernorm(5, 128);
    test_layernorm(3, 3072);
    test_relu_sqr(4096);
    test_relu_sqr(12288);
    test_route(4, 32, 10, 0);
    test_route(4, 512, 10, 0);
    test_route(3, 512, 10, 1);
    test_combine_norm(4, 10, 768);
    test_eh_concat(3, 512);
    test_eh_concat(2, 3072);
    test_gdp(5, 3, 4, 128, 64, 3, 4);
    test_gdp(3, 2, 24, 128, 64, 3, 4);
    test_dsa_and_mqa16(64, 16, 4, 16, 0);       // short dense causal
    test_dsa_and_mqa16(64, 24, 4, 16, 1);       // short sparse (nc_tiny top_k=16)
    test_dsa_and_mqa16(1200, 1100, 2, 2048, 0); // split-K dense causal (ns > 1)
    test_dsa_and_mqa16(2600, 2500, 2, 2048, 1); // full NemoChonk top_k=2048 sparse + split-K
    puts("sycl_nc_kernels: PASS");
    return 0;
}
