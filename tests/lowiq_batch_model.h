// Q4.12k-b1 round 3: the host model of what the BATCH (prompt-path) kernels of the low-bit IQ types compute for one sub-block of 32 weights (src/sycl/kernels.cpp: mm_quant, mm_expert,
// the decode-once pass and its matrix kernel), driven by the same decode function (qd_decode, via kernels_lowiq.h's decode_lowiq) and the same combination function
// (src/sycl/two_scale.h: two_scale_combine, the function the kernels call). The XMX kernels cannot run without a GPU; their arithmetic per sub-block is only this:
//   weight tile A_lo = the 32 decoded values with the weights 16..31 zeroed, A_hi = the weights 0..15 zeroed (the kernels build both, as for Q6_K), the activations a (int8);
//   a step is the exact int32 sum of 32 products (one dpas row/column), so q_lo = sum A_lo[i] a[i], q_hi = sum A_hi[i] a[i];
//   types with a scale per 16 weights (two_scale_type): v = two_scale_combine(q_lo, q_hi, isc[0], isc[1]); the others (equal halves) take one step on the whole tile, v = (q_lo + q_hi) * isc[0];
//   the kernel adds (dscale * dx) * (float) v to its float accumulator (dx = the activation block's scale).
// The check: dscale * v, as an exact real number, equals the exact sum of ggml's float weights w[i] times a[i] (the real weights of ggml's dequantize_row_<type>).
// Result: 0 equal, 1 differs (or the integer is not exact in a float), 2 not representable in the 128-bit model, 3 not applicable (a type with a minimum: Q4_K).
#pragma once
#include "qdecode_exact.h"
#include "../src/sycl/two_scale.h"

static int lowiq_batch_one(int type, const qd_sub *o, const int8_t *a, const float *w) {
    int8_t wl[32], wh[32];
    for (int i = 0; i < 32; i++) {
        wl[i] = i < 16 ? o->q[i] : (int8_t)0;
        wh[i] = i >= 16 ? o->q[i] : (int8_t)0;
    }
    int ql = 0, qh = 0;
    for (int i = 0; i < 32; i++) { ql += (int)wl[i] * (int)a[i]; qh += (int)wh[i] * (int)a[i]; }
    int v;
    if (two_scale_type((uint32_t)type)) {
        v = two_scale_combine(ql, qh, o->isc[0], o->isc[1]);
    } else {
        if (o->isc[0] != o->isc[1]) return 1;     // a one-step type must have equal halves
        v = (ql + qh) * (int)o->isc[0];
    }
    if (v >= (1 << 24) || v <= -(1 << 24)) return 1;   // float((float)v) must be exact
    int64_t m[40];
    int ex[40];
    int n = 0, r;
    for (int i = 0; i < 32; i++) {
        if ((r = qx_term(w[i], a[i], &m[n], &ex[n])) < 0) return 2;
        n += r;
    }
    qx_num lhs, rhs;
    if (qx_sum(n, m, ex, &lhs)) return 2;
    n = 0;
    if ((r = qx_term(o->dscale, v, &m[n], &ex[n])) < 0) return 2;
    n += r;
    if (qx_sum(n, m, ex, &rhs)) return 2;
    double d;
    int eq;
    if (qx_diff(lhs, rhs, &d, &eq)) return 2;
    return eq ? 0 : 1;
}

// The caller's activations and the two extremes (all -128, all 127), whose sums are the largest the int8 tile can give.
static inline int lowiq_batch_sub(int type, const qd_sub *o, const int8_t *a, const float *w) {
    if (type == QD_Q4_K) return 3;
    int8_t lo[32], hi[32];
    for (int i = 0; i < 32; i++) { lo[i] = (int8_t)-128; hi[i] = (int8_t)(i & 1 ? 127 : -128); }
    int worst = 0;
    const int8_t *set[3] = {a, lo, hi};
    for (int k = 0; k < 3; k++) {
        const int r = lowiq_batch_one(type, o, set[k], w);
        if (r == 1) return 1;
        if (r == 2) worst = 2;
    }
    return worst;
}
