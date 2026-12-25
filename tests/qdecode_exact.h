// Q4.12k-a round 2: the exact model of an int8 dpas kernel's dot product with the block decoders, host only (128-bit integers, gcc/clang), shared by
// tests/test_qdecode.c and tools/qdecode_check.c.
//   qx_check_sub(type, o, a, w):   o the decoded sub-block (qd_decode), a the 32 int8 activations, w the 32 float weights of ggml (or, in the test, qd_value, which
//   its hash pins). The left side is the EXACT real number sum_i w[i] a[i] (every float is a mantissa and a power of two). The right side is the dpas model: the
//   int32 sums Q_h of qd_dpas_sub (one dpas, or two with the masked activations), then the exact float scales: c_0 Q_0 + c_1 Q_1 - (dmin imin) A, c_h = dscale isc[h]
//   (a float product, exact), Q_h and A integers. Types without a min must be EQUAL as real numbers (return 0); for Q4_K the float weights carry one more rounding
//   (the subtraction), so the difference may be at most 2^-24 sum |w a| (return 0 within it, 1 beyond it). Returns 2 when a number is not finite, or the binary exponents
//   are too far apart for 128 bits (not counted as a pass).
#pragma once
#include <math.h>
#include <stdint.h>
#include "sycl/qdecode.h"

typedef __int128 qx_i128;
typedef struct { qx_i128 v; int e; } qx_num;   // v * 2^e

// term: f * k (float times integer) as m * 2^ex; returns 0 when the term is zero, -1 when f is not finite.
static int qx_term(float f, int64_t k, int64_t *m, int *ex) {
    if (!isfinite(f)) return -1;
    if (f == 0.0f || k == 0) return 0;
    int e;
    const float fr = frexpf(f, &e);
    *m = (int64_t)ldexpf(fr, 24) * k;
    *ex = e - 24;
    return 1;
}

// the exact sum of n terms; 0 on success, 2 when not representable
static int qx_sum(int n, const int64_t *m, const int *ex, qx_num *out) {
    int mn = 1 << 30;
    for (int i = 0; i < n; i++) if (m[i] && ex[i] < mn) mn = ex[i];
    out->v = 0;
    out->e = mn == (1 << 30) ? 0 : mn;
    for (int i = 0; i < n; i++) {
        if (!m[i]) continue;
        if (ex[i] - mn > 70) return 2;
        out->v += (qx_i128)m[i] << (ex[i] - mn);
    }
    return 0;
}

// x - y as a double (exact up to the double conversion); sets *eq when they are equal; returns 2 when the exponents are too far apart
static int qx_diff(qx_num x, qx_num y, double *d, int *eq) {
    int e = x.e < y.e ? x.e : y.e;
    if (x.v == 0) e = y.e;
    if (y.v == 0) e = x.e;
    if (x.v == 0 && y.v == 0) { *d = 0; *eq = 1; return 0; }
    if ((x.v != 0 && x.e - e > 70) || (y.v != 0 && y.e - e > 70)) return 2;
    const qx_i128 xv = x.v == 0 ? 0 : x.v << (x.e - e), yv = y.v == 0 ? 0 : y.v << (y.e - e);
    *eq = xv == yv;
    *d = ldexp((double)(xv - yv), e);
    return 0;
}

static inline int qx_check_sub(int type, const qd_sub *o, const int8_t *a, const float *w) {
    int64_t m[40];
    int ex[40];
    int n = 0;
    double mag = 0;
    for (int i = 0; i < 32; i++) {
        const int r = qx_term(w[i], a[i], &m[n], &ex[n]);
        if (r < 0) return 2;
        if (r) n++;
        mag += fabs((double)w[i] * a[i]);
    }
    qx_num lhs, rhs;
    if (qx_sum(n, m, ex, &lhs)) return 2;
    int32_t Q[2];
    qd_dpas_sub(type, o, a, Q);
    int asum = 0;
    for (int i = 0; i < 32; i++) asum += a[i];
    n = 0;
    const float c0 = o->dscale * (float)o->isc[0], c1 = o->dscale * (float)o->isc[1], cm = o->dmin * (float)o->imin;
    int r;
    if ((r = qx_term(c0, Q[0], &m[n], &ex[n])) < 0) return 2; else n += r;
    if ((r = qx_term(c1, Q[1], &m[n], &ex[n])) < 0) return 2; else n += r;
    if ((r = qx_term(-cm, asum, &m[n], &ex[n])) < 0) return 2; else n += r;
    if (qx_sum(n, m, ex, &rhs)) return 2;
    double d;
    int eq;
    if (qx_diff(lhs, rhs, &d, &eq)) return 2;
    if (eq) return 0;
    if (type == QD_Q4_K && fabs(d) <= ldexp(mag, -24) * (1.0 + 1e-9)) return 0;
    return 1;
}
