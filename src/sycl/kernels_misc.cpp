// SYCL kernels Y3a: rmsnorm, elementwise steps, DeltaNet conv, gated DeltaNet update, rope, routing and the layer combine. Each follows the earlier
// GPU shader of the same name and its CPU twin in src/model.c; tests/test_sycl_kernels.cpp checks every layout against the CPU.
//
// Device math: division and sqrt are IEEE-exact with the flags of CMakeLists.txt (-fp-model=precise, -foffload-fp32-prec-div and
// -foffload-fp32-prec-sqrt at the compile; the last two at the link too, where a JIT build needs them), so 1.0f / sqrt(x) equals the CPU's 1.0f / sqrtf(x). exp_poly is a bit-exact port of ggml's AVX2
// polynomial (src/quant.c v_exp, where sluice uses it: vec_silu, vec_softmax); exp_acc is the port of the shader's expf stand-in (within
// 1 ulp of glibc expf, where sluice uses expf). sycl::native::exp and rsqrt are never used.
//
// Sums of squares (rmsnorm, the L2 norm of the conv, routing) are compensated float sums (error-free additions, ~2^-44 relative) because
// the CPU sums in double; the "f32" layout sums plain floats as the earlier shader did.
#include "sycl_kernels.h"
#include "sycl_dev.hpp"
#include "sycl_mem.h"
#include "sycl_pack.h" // Q4.10k-d hook M0

#include <algorithm>
#include <cmath>

extern "C" {
#include "gguf.h"
#include "sycl_guard.h"
#include "util.h"
}

namespace {

inline sycl::queue &Q() { return sk_queue(); }

static inline bool is_q80_wtype(uint32_t wtype) {
    return wtype == T_Q8_0 || wtype == T_MXFP4 || gguf_is_xe2(wtype);
}

inline float bits_f(uint32_t u) { return sycl::bit_cast<float>(u); }

// ---- exp ports -------------------------------------------------------------------------------------------------------------
inline float exp_acc(float x) {
    if (x > 88.72283935546875f) return bits_f(0x7f800000u);
    if (x < -103.97207641601562f) return 0.0f;
    const float n = sycl::rint(x * 1.4426950408889634f);
    float r = sycl::fma(n, -0.693145751953125f, x);
    r = sycl::fma(n, -1.4286067653302226e-06f, r);
    float p = 1.9841270e-4f;
    p = sycl::fma(p, r, 1.3888889e-3f);
    p = sycl::fma(p, r, 8.3333333e-3f);
    p = sycl::fma(p, r, 4.1666667e-2f);
    p = sycl::fma(p, r, 1.6666667e-1f);
    p = sycl::fma(p, r, 0.5f);
    p = sycl::fma(p, r, 1.0f);
    p = sycl::fma(p, r, 1.0f);
    const int ni = static_cast<int>(n);
    return sycl::ldexp(sycl::ldexp(p, ni / 2), ni - ni / 2);
}

inline float exp_poly(float x) {
    const float z = sycl::fma(x, bits_f(0x3fb8aa3bu), bits_f(0x4b400000u));
    const float n = z - bits_f(0x4b400000u);
    const float b = sycl::fma(-n, bits_f(0x35bfbe8eu), sycl::fma(-n, bits_f(0x3f317200u), x));
    const uint32_t e = sycl::bit_cast<uint32_t>(z) << 23;
    const float k = bits_f(e + 0x3f800000u);
    const float u = b * b;
    const float j = sycl::fma(sycl::fma(sycl::fma(bits_f(0x3c072010u), b, bits_f(0x3d2b9f17u)), u, sycl::fma(bits_f(0x3e2aaf33u), b, bits_f(0x3efffedbu))), u,
                              bits_f(0x3f7ffff6u) * b);
    if (!(sycl::fabs(n) > 126.0f)) return sycl::fma(j, k, k);
    const uint32_t g = n <= 0.0f ? 0x82000000u : 0u;
    const float s1 = bits_f(g + 0x7f000000u), s2 = bits_f(e - g);
    if (sycl::fabs(n) > 192.0f) return s1 * s1;
    return sycl::fma(s2, j, s2) * s1;
}

inline float silu_poly(float x) { return x / (1.0f + exp_poly(-x)); }
inline float sigmoid_acc(float x) { return 1.0f / (1.0f + exp_acc(-x)); }

// ---- compensated float sums --------------------------------------------------------------------------------------------------
struct FF { float hi, lo; };
inline FF ff_add_f(FF a, float v, bool comp) {
    const float s = a.hi + v;
    if (!comp) return {s, 0.0f};
    const float bb = s - a.hi;
    return {s, a.lo + ((a.hi - (s - bb)) + (v - bb))};
}
inline FF ff_merge(FF a, FF b, bool comp) {
    const float s = a.hi + b.hi;
    if (!comp) return {s, 0.0f};
    const float bb = s - a.hi;
    const float e = (a.hi - (s - bb)) + (b.hi - bb);
    const float t = e + (a.lo + b.lo);
    const float h = s + t;
    return {h, t - (h - s)};
}
inline float ff_val(FF a) { return a.hi + a.lo; }
inline FF sg_sum(sycl::sub_group sg, FF a, bool comp) {
    for (int m = 8; m >= 1; m >>= 1) {
        const FF b = {sycl::permute_group_by_xor(sg, a.hi, m), sycl::permute_group_by_xor(sg, a.lo, m)};
        a = ff_merge(a, b, comp);
    }
    return a;
}

// ---- quantization of 32 / 256 values held in a sub-group (as sk_quant_q8_0 / sk_quant_q8_k) --------------------------------
inline void quant32(sycl::sub_group sg, uint32_t lane, float v0, float v1, int8_t *qb, float *d) {
    const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
    const float mul = amax != 0.0f ? 127.0f / amax : 0.0f;
    const float a0 = sycl::rint(v0 * mul), a1 = sycl::rint(v1 * mul);
    qb[lane] = static_cast<int8_t>(sycl::clamp(a0, -128.0f, 127.0f));
    qb[lane + 16] = static_cast<int8_t>(sycl::clamp(a1, -128.0f, 127.0f));
    if (lane == 0) *d = static_cast<float>(static_cast<sycl::half>(amax / 127.0f));
}
// v[i] is value lane + 16 * i of the block.
inline void quant256(sycl::sub_group sg, uint32_t lane, const float (&v)[16], int8_t *qb, float *d) {
    float amax = 0.0f;
    uint32_t idx = 0;
    for (uint32_t i = 0; i < 16; i++) {
        const float ax = sycl::fabs(v[i]);
        if (ax > amax) { amax = ax; idx = lane + 16 * i; }
    }
    for (uint32_t m = 8; m >= 1; m >>= 1) {
        const float oa = sycl::permute_group_by_xor(sg, amax, m);
        const uint32_t oi = sycl::permute_group_by_xor(sg, idx, m);
        if (oa > amax || (oa == amax && oi < idx)) { amax = oa; idx = oi; }
    }
    if (amax == 0.0f) {
        for (uint32_t i = 0; i < 16; i++) qb[lane + 16 * i] = 0;
        if (lane == 0) *d = 0.0f;
        return;
    }
    // the value at idx, from the lane that holds it
    float vi = 0.0f;
    for (uint32_t i = 0; i < 16; i++)
        if (idx % 16 == lane && idx / 16 == i) vi = v[i];
    vi = sycl::reduce_over_group(sg, (idx % 16 == lane) ? vi : 0.0f, sycl::plus<float>());
    const float iscale = -127.0f / vi;
    for (uint32_t i = 0; i < 16; i++) {
        const int q = static_cast<int>(sycl::rint(iscale * v[i]));
        qb[lane + 16 * i] = static_cast<int8_t>(q < 127 ? q : 127);
    }
    if (lane == 0) *d = 1.0f / iscale;
}

// ==== rmsnorm ================================================================================================================
inline size_t row_off(uint32_t r, uint32_t inner, uint32_t outer, uint32_t in_) { return static_cast<size_t>(r / inner) * outer + static_cast<size_t>(r % inner) * in_; }

// The kernel sk_rmsnorm_quant called last: each launcher below records its own ID (sk_rmsnorm_quant_last), so a swapped launch is seen by the tests.
static int rmsq_last = 0;

struct RmsArgs {
    const float *x, *w, *add, *mul;
    float *y, *sum;
    int8_t *q;
    float *dq;
    uint32_t n, inner, x_outer, x_inner, y_outer, y_inner, rows;
    float eps, post;
    int mul_silu;
    // Q4.10h-a (rms_wg with HC != 0 only): hc streams a token; row r = token * hc + stream uses the weight w + (r % hc) * n. HC 2 also adds the layer's block to the row first:
    // x += cb[r / hc][i] * (2 * sigmoid(ci[r])), written back to x (the residual, in place), then the norm of that sum (sk_hc_combine_norm).
    const float *cb, *ci;
    float *x_w; // x as writable memory (HC 2: the sum is written back to it)
    float *sc;  // optional [rows] output: writes the row rms scale when non-null (used when WRITE_Y == false)
    uint32_t hc;
};

// One work-group of WG threads per row. VW values per access (1 or 4). Values of up to KMAX groups per thread stay in registers between the two passes.
// QK 32 / 256 fuses the quantization of the row into the kernel (the row goes through local memory).
template <int WG, int VW, bool COMP, int QK, int KM = 0, int HC = 0, bool WRITE_Y = true> void rms_wg(const RmsArgs &a) {
    if constexpr (QK == 32 && WG == 16) rmsq_last = SK_RMSQ_WG16;
    else if constexpr (QK == 32 && WG == 256) rmsq_last = SK_RMSQ_WG256;
    else if constexpr (QK == 256 && WG == 256) rmsq_last = SK_RMSQ_WG256_K;
    constexpr int KMAX = KM ? KM : (2048 / (WG * VW) > 0 ? 2048 / (WG * VW) : 1);
    constexpr int NSG = WG / 16;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<FF, 1> red(sycl::range<1>(NSG), h);
        sycl::local_accessor<float, 1> rowbuf(sycl::range<1>(QK == 32 ? 2048 + 64 : (QK ? 2048 : 1)), h);
        const RmsArgs c = a;
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(c.rows) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t t = static_cast<uint32_t>(it.get_local_linear_id()), r = static_cast<uint32_t>(it.get_group(0));
            const size_t xo = row_off(r, c.inner, c.x_outer, c.x_inner), yo = row_off(r, c.inner, c.y_outer, c.y_inner);
            const size_t wofs = HC ? static_cast<size_t>(r % c.hc) * c.n : 0; // the stream's own weight row
            const uint32_t ng = c.n / VW; // groups of VW values (the host only picks VW 4 when n % 4 == 0)
            const bool regs = ng <= static_cast<uint32_t>(KMAX) * WG;
            float v[KMAX][VW];
            FF acc = {0.0f, 0.0f};
            auto load = [&](uint32_t g, float (&o)[VW]) {
                if constexpr (VW == 4) {
                    sycl::float4 xv = *reinterpret_cast<const sycl::float4 *>(c.x + xo + g * 4);
                    if constexpr (HC == 2) { // the combine of hc_combine_launch (p = block * w; x += p), then the norm reads the sum
                        const float wgt = 2.0f * sigmoid_acc(c.ci[r]);
                        const float *bp = c.cb + static_cast<size_t>(r / c.hc) * c.n + g * 4;
                        const float p0 = bp[0] * wgt, p1 = bp[1] * wgt, p2 = bp[2] * wgt, p3 = bp[3] * wgt;
                        xv = sycl::float4(xv.x() + p0, xv.y() + p1, xv.z() + p2, xv.w() + p3);
                        *reinterpret_cast<sycl::float4 *>(c.x_w + xo + g * 4) = xv;
                    } else if (c.add) {
                        const sycl::float4 av = *reinterpret_cast<const sycl::float4 *>(c.add + xo + g * 4);
                        xv = xv + av;
                        *reinterpret_cast<sycl::float4 *>(c.sum + xo + g * 4) = xv;
                    }
                    o[0] = xv.x(); o[1] = xv.y(); o[2] = xv.z(); o[3] = xv.w();
                } else {
                    float xv = c.x[xo + g];
                    if constexpr (HC == 2) {
                        const float wgt = 2.0f * sigmoid_acc(c.ci[r]);
                        const float p = c.cb[static_cast<size_t>(r / c.hc) * c.n + g] * wgt;
                        xv = xv + p;
                        c.x_w[xo + g] = xv;
                    } else if (c.add) {
                        xv = xv + c.add[xo + g];
                        c.sum[xo + g] = xv;
                    }
                    o[0] = xv;
                }
            };
            if (regs) {
#pragma unroll
                for (int k = 0; k < KMAX; k++) {
                    const uint32_t g = t + static_cast<uint32_t>(k) * WG;
                    if (g < ng) {
                        load(g, v[k]);
                        for (int e = 0; e < VW; e++) {
                            const float sq = v[k][e] * v[k][e];
                            acc = ff_add_f(acc, sq, COMP);
                        }
                    }
                }
            } else {
                for (uint32_t g = t; g < ng; g += WG) {
                    float tmp[VW];
                    load(g, tmp);
                    for (int e = 0; e < VW; e++) {
                        const float sq = tmp[e] * tmp[e];
                        acc = ff_add_f(acc, sq, COMP);
                    }
                }
            }
            acc = sg_sum(sg, acc, COMP);
            if (sg.get_local_linear_id() == 0) red[sg.get_group_linear_id()] = acc;
            it.barrier(sycl::access::fence_space::local_space);
            FF tot = red[0];
            for (int i = 1; i < NSG; i++) tot = ff_merge(tot, red[i], COMP);
            const float scale = 1.0f / sycl::sqrt(ff_val(tot) / static_cast<float>(c.n) + c.eps);
            if constexpr (!WRITE_Y) {
                if (t == 0) c.sc[r] = scale;
            }
            auto finish = [&](uint32_t g, const float (&in)[VW]) {
                float o[VW];
                for (int e = 0; e < VW; e++) {
                    float f = in[e] * scale;
                    if (c.w) f *= c.w[wofs + g * VW + e];
                    if (c.post != 1.0f) f *= c.post;
                    if (c.mul) f *= c.mul_silu ? silu_poly(c.mul[yo + g * VW + e]) : c.mul[yo + g * VW + e];
                    o[e] = f;
                }
                if constexpr (WRITE_Y) {
                    if constexpr (VW == 4) *reinterpret_cast<sycl::float4 *>(c.y + yo + g * 4) = sycl::float4(o[0], o[1], o[2], o[3]);
                    else c.y[yo + g] = o[0];
                }
                if constexpr (QK != 0)
                    for (int e = 0; e < VW; e++) rowbuf[QK == 32 ? (g * VW + e) / 32 * 33 + (g * VW + e) % 32 : g * VW + e] = o[e];
            };
            if (regs) {
#pragma unroll
                for (int k = 0; k < KMAX; k++) {
                    const uint32_t g = t + static_cast<uint32_t>(k) * WG;
                    if (g < ng) finish(g, v[k]);
                }
            } else {
                for (uint32_t g = t; g < ng; g += WG) {
                    float tmp[VW];
                    if constexpr (VW == 4) {
                        const sycl::float4 xv = *reinterpret_cast<const sycl::float4 *>((c.add ? c.sum : c.x) + xo + g * 4);
                        tmp[0] = xv.x(); tmp[1] = xv.y(); tmp[2] = xv.z(); tmp[3] = xv.w();
                    } else {
                        tmp[0] = (c.add ? c.sum : c.x)[xo + g];
                    }
                    finish(g, tmp);
                }
            }
            if constexpr (QK == 32) {
                // a thread a block: the row buffer has a pad float every 32 so the threads of a sub-group read different banks
                it.barrier(sycl::access::fence_space::local_space);
                const uint32_t nblk = c.n / 32;
                const size_t qo = static_cast<size_t>(r) * c.n;
                for (uint32_t blk = t; blk < nblk; blk += WG) {
                    const float *rb = &rowbuf[0] + blk * 33;
                    float amax = 0.0f;
                    float vals[32];
                    for (int i = 0; i < 32; i++) {
                        vals[i] = rb[i];
                        amax = sycl::fmax(amax, sycl::fabs(vals[i]));
                    }
                    const float mul = amax != 0.0f ? 127.0f / amax : 0.0f;
                    uint32_t words[8];
                    for (int i = 0; i < 8; i++) {
                        uint32_t wv = 0;
                        for (int e = 0; e < 4; e++) {
                            const float a0 = sycl::rint(vals[4 * i + e] * mul);
                            wv |= (static_cast<uint32_t>(static_cast<int8_t>(sycl::clamp(a0, -128.0f, 127.0f))) & 255u) << (8 * e);
                        }
                        words[i] = wv;
                    }
                    uint32_t *qw = reinterpret_cast<uint32_t *>(c.q + qo + blk * 32);
                    for (int i = 0; i < 8; i++) qw[i] = words[i];
                    c.dq[static_cast<size_t>(r) * nblk + blk] = static_cast<float>(static_cast<sycl::half>(amax / 127.0f));
                }
            } else if constexpr (QK == 256) {
                it.barrier(sycl::access::fence_space::local_space);
                const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
                const uint32_t nblk = c.n / 256;
                const size_t qo = static_cast<size_t>(r) * c.n;
                for (uint32_t blk = sgi; blk < nblk; blk += NSG) {
                    const float *rb = &rowbuf[0] + blk * 256;
                    float vv[16];
                    for (int i = 0; i < 16; i++) vv[i] = rb[lane + 16 * i];
                    quant256(sg, lane, vv, c.q + qo + blk * 256, c.dq + static_cast<size_t>(r) * nblk + blk);
                }
            }
        });
    });
}

// One sub-group per row (RPW rows a work-group), no barriers; for short rows. Lane handles groups of VW values lane, lane + 16, ... Registers hold up to KMAX
// groups per lane.
template <bool COMP, int VW> void rms_sg(const RmsArgs &a) {
    constexpr int RPW = 8, KMAX = VW == 4 ? 4 : 16;
    const RmsArgs c = a;
    const size_t groups = (c.rows + RPW - 1) / RPW;
    Q().parallel_for(sycl::nd_range<1>(groups * RPW * 16, RPW * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const uint32_t r = static_cast<uint32_t>(it.get_group(0) * RPW + sg.get_group_linear_id());
        if (r >= c.rows) return;
        const size_t xo = row_off(r, c.inner, c.x_outer, c.x_inner), yo = row_off(r, c.inner, c.y_outer, c.y_inner);
        const uint32_t ng = c.n / VW;
        const bool regs = ng <= static_cast<uint32_t>(KMAX) * 16;
        float v[KMAX][VW];
        FF acc = {0.0f, 0.0f};
        auto load = [&](uint32_t g, float (&o)[VW]) {
            if constexpr (VW == 4) {
                sycl::float4 xv = *reinterpret_cast<const sycl::float4 *>(c.x + xo + g * 4);
                if (c.add) {
                    xv = xv + *reinterpret_cast<const sycl::float4 *>(c.add + xo + g * 4);
                    *reinterpret_cast<sycl::float4 *>(c.sum + xo + g * 4) = xv;
                }
                o[0] = xv.x(); o[1] = xv.y(); o[2] = xv.z(); o[3] = xv.w();
            } else {
                float xv = c.x[xo + g];
                if (c.add) {
                    xv = xv + c.add[xo + g];
                    c.sum[xo + g] = xv;
                }
                o[0] = xv;
            }
        };
        if (regs) {
#pragma unroll
            for (int k = 0; k < KMAX; k++) {
                const uint32_t g = lane + 16u * k;
                if (g < ng) {
                    load(g, v[k]);
                    for (int e = 0; e < VW; e++) {
                        const float sq = v[k][e] * v[k][e];
                        acc = ff_add_f(acc, sq, COMP);
                    }
                }
            }
        } else {
            for (uint32_t g = lane; g < ng; g += 16) {
                float tmp[VW];
                load(g, tmp);
                for (int e = 0; e < VW; e++) {
                    const float sq = tmp[e] * tmp[e];
                    acc = ff_add_f(acc, sq, COMP);
                }
            }
        }
        acc = sg_sum(sg, acc, COMP);
        const float scale = 1.0f / sycl::sqrt(ff_val(acc) / static_cast<float>(c.n) + c.eps);
        auto finish = [&](uint32_t g, const float (&in)[VW]) {
            float o[VW];
            for (int e = 0; e < VW; e++) {
                float f = in[e] * scale;
                if (c.w) f *= c.w[g * VW + e];
                if (c.post != 1.0f) f *= c.post;
                if (c.mul) f *= c.mul_silu ? silu_poly(c.mul[yo + g * VW + e]) : c.mul[yo + g * VW + e];
                o[e] = f;
            }
            if constexpr (VW == 4) *reinterpret_cast<sycl::float4 *>(c.y + yo + g * 4) = sycl::float4(o[0], o[1], o[2], o[3]);
            else c.y[yo + g] = o[0];
        };
        if (regs) {
#pragma unroll
            for (int k = 0; k < KMAX; k++) {
                const uint32_t g = lane + 16u * k;
                if (g < ng) finish(g, v[k]);
            }
        } else {
            for (uint32_t g = lane; g < ng; g += 16) {
                float tmp[VW];
                if constexpr (VW == 4) {
                    const sycl::float4 xv = *reinterpret_cast<const sycl::float4 *>((c.add ? c.sum : c.x) + xo + g * 4);
                    tmp[0] = xv.x(); tmp[1] = xv.y(); tmp[2] = xv.z(); tmp[3] = xv.w();
                } else {
                    tmp[0] = (c.add ? c.sum : c.x)[xo + g];
                }
                finish(g, tmp);
            }
        }
    });
}

// Rows of 128 values with Q8_0 fusion (the DeltaNet gated norm): a sub-group a row (8 rows a work-group), a lane owns 8 contiguous values, 4 lanes a 32-value block,
// no local memory and no barriers. Same math as rms_wg<.., 32>: compensated sum of squares, y = x * scale * w * silu(z), the block quantization of sk_quant_q8_0.
// The host calls it only when every pointer is 16-byte aligned.
void rms_row128_q8(const RmsArgs &a) {
    rmsq_last = SK_RMSQ_ROW128;
    constexpr int RPW = 8;
    const RmsArgs c = a;
    const size_t groups = (c.rows + RPW - 1) / RPW;
    Q().parallel_for(sycl::nd_range<1>(groups * RPW * 16, RPW * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const uint32_t r = static_cast<uint32_t>(it.get_group(0) * RPW + sg.get_group_linear_id());
        if (r >= c.rows) return;
        const size_t xo = static_cast<size_t>(r) * 128 + lane * 8;
        float v[8];
        {
            const sycl::float4 x0 = *reinterpret_cast<const sycl::float4 *>(c.x + xo), x1 = *reinterpret_cast<const sycl::float4 *>(c.x + xo + 4);
            v[0] = x0.x(); v[1] = x0.y(); v[2] = x0.z(); v[3] = x0.w(); v[4] = x1.x(); v[5] = x1.y(); v[6] = x1.z(); v[7] = x1.w();
        }
        FF acc = {0.0f, 0.0f};
        for (int e = 0; e < 8; e++) acc = ff_add_f(acc, v[e] * v[e], true);
        acc = sg_sum(sg, acc, true);
        const float scale = 1.0f / sycl::sqrt(ff_val(acc) / 128.0f + c.eps);
        float o[8], amax = 0.0f;
        for (int e = 0; e < 8; e++) {
            float f = v[e] * scale;
            if (c.w) f *= c.w[lane * 8 + e];
            if (c.post != 1.0f) f *= c.post;
            if (c.mul) f *= c.mul_silu ? silu_poly(c.mul[xo + e]) : c.mul[xo + e];
            o[e] = f;
            amax = sycl::fmax(amax, sycl::fabs(f));
        }
        *reinterpret_cast<sycl::float4 *>(c.y + xo) = sycl::float4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<sycl::float4 *>(c.y + xo + 4) = sycl::float4(o[4], o[5], o[6], o[7]);
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
        const float mul = amax != 0.0f ? 127.0f / amax : 0.0f;
        uint32_t words[2];
        for (int i = 0; i < 2; i++) {
            uint32_t wv = 0;
            for (int e = 0; e < 4; e++) {
                const float a0 = sycl::rint(o[4 * i + e] * mul);
                wv |= (static_cast<uint32_t>(static_cast<int8_t>(sycl::clamp(a0, -128.0f, 127.0f))) & 255u) << (8 * e);
            }
            words[i] = wv;
        }
        uint32_t *qw = reinterpret_cast<uint32_t *>(c.q + xo);
        qw[0] = words[0];
        qw[1] = words[1];
        if ((lane & 3) == 0) c.dq[static_cast<size_t>(r) * 4 + lane / 4] = static_cast<float>(static_cast<sycl::half>(amax / 127.0f));
    });
}

struct RmsVariant { const char *name; void (*fn)(const RmsArgs &); bool vec; };
const RmsVariant rms_variants[] = {
    {"wg256 compensated", rms_wg<256, 1, true, 0>, false},
    {"wg128 float4 compensated", rms_wg<128, 4, true, 0>, true},
    {"sg16 row compensated", rms_sg<true, 1>, false},
    {"wg256 plain float", rms_wg<256, 1, false, 0>, false},
    {"wg64 float4 compensated", rms_wg<64, 4, true, 0>, true},
    {"wg128 compensated", rms_wg<128, 1, true, 0>, false},
    {"sg16 row float4 compensated", rms_sg<true, 4>, true},
};
constexpr int N_RMS = sizeof rms_variants / sizeof rms_variants[0];

RmsArgs rms_args(const sk_rms *p) {
    RmsArgs a = {};
    a.x = p->x; a.w = p->w; a.add = p->add; a.mul = p->mul; a.y = p->y; a.sum = p->sum;
    a.n = p->n; a.inner = p->inner ? p->inner : 1; a.x_outer = p->x_outer; a.x_inner = p->x_inner; a.y_outer = p->y_outer; a.y_inner = p->y_inner; a.rows = p->rows;
    a.eps = p->eps; a.post = p->post == 0.0f ? 1.0f : p->post; a.mul_silu = p->mul_silu;
    if (p->add && !p->sum) die("sycl kernels: rmsnorm with add needs sum");
    return a;
}

// The launch guard of the norm kernels: row r is n values at (r / inner) * outer + (r % inner) * in_.
void rms_guard(const RmsArgs &a) {
    if (a.rows == 0) return;
    const uint32_t last = a.rows - 1, hc = a.hc ? a.hc : 1;
    const size_t xn = (row_off(last, a.inner, a.x_outer, a.x_inner) + a.n) * 4, yn = (row_off(last, a.inner, a.y_outer, a.y_inner) + a.n) * 4;
    sk_guard("x", a.x, xn);
    sk_guard("y", a.y, yn);
    if (a.w) sk_guard("w", a.w, static_cast<size_t>(hc) * a.n * 4);
    if (a.add) sk_guard("add", a.add, xn), sk_guard("sum", a.sum, xn);
    if (a.mul) sk_guard("mul", a.mul, yn);
    if (a.cb) sk_guard("block", a.cb, static_cast<size_t>(a.rows / hc) * a.n * 4), sk_guard("inject", a.ci, static_cast<size_t>(a.rows) * 4);
    if (a.q) sk_guard("q", a.q, static_cast<size_t>(a.rows) * a.n), sk_guard("d", a.dq, static_cast<size_t>(a.rows) * a.n / 256 * 4);
}

bool aligned16(const void *p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }
bool rms_can_vec(const RmsArgs &a) {
    return a.n % 4 == 0 && a.x_outer % 4 == 0 && a.x_inner % 4 == 0 && a.y_outer % 4 == 0 && a.y_inner % 4 == 0 && aligned16(a.x) && aligned16(a.y) &&
           (!a.add || (aligned16(a.add) && aligned16(a.sum))) && (!a.mul || aligned16(a.mul));
}

int rms_pick(const RmsArgs &a) { return a.n <= 256 ? 2 : 1; }

// ==== elementwise ===============================================================================================================
inline float softplus_dev(float a) { return a > 20.0f ? a : sycl::log(1.0f + exp_acc(a)); }

// value i of op `op`
template <int OP> inline float ew_one(const float *x, const float *b, const float *c, size_t i, uint32_t d) {
    const float v = x[i];
    if constexpr (OP == 0) return v * sigmoid_acc(b[i + (i / d + 1) * d]);
    else if constexpr (OP == 1) return silu_poly(v) * b[i];
    else if constexpr (OP == 2) return sigmoid_acc(v);
    else if constexpr (OP == 3) {
        const float a = v + b[i % d];
        return softplus_dev(a) * c[i % d];
    } else return silu_poly(v);
}

// VEC elements a thread.
template <int OP, int VEC> void ew_launch(const float *x, float *y, const float *b, const float *c, size_t n, uint32_t d) {
    const size_t threads = (n + VEC - 1) / VEC, groups = (threads + 255) / 256;
    Q().parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t t = it.get_global_linear_id();
        if (t >= threads) return;
        if constexpr (VEC == 1) {
            y[t] = ew_one<OP>(x, b, c, t, d);
        } else if (t * VEC + VEC <= n) {
            float r[VEC];
            for (int e = 0; e < VEC; e++) r[e] = ew_one<OP>(x, b, c, t * VEC + e, d);
            *reinterpret_cast<sycl::float4 *>(y + t * VEC) = sycl::float4(r[0], r[1], r[2], r[3]);
        } else {
            for (size_t i = t * VEC; i < n; i++) y[i] = ew_one<OP>(x, b, c, i, d);
        }
    });
}

using EwFn = void (*)(const float *, float *, const float *, const float *, size_t, uint32_t);
const EwFn ew_fns[2][5] = {{ew_launch<0, 1>, ew_launch<1, 1>, ew_launch<2, 1>, ew_launch<3, 1>, ew_launch<4, 1>},
                           {ew_launch<0, 4>, ew_launch<1, 4>, ew_launch<2, 4>, ew_launch<3, 4>, ew_launch<4, 4>}};
const char *const ew_names[2] = {"1 value a thread", "4 values a thread"};

// op 0 or 1 followed by quantization: a sub-group a block.
template <int OP, int QK> void ew_quant_launch(const float *x, const float *b, int8_t *q, float *dq, size_t n, uint32_t d) {
    const size_t nb = n / QK, groups = (nb + 3) / 4;
    Q().parallel_for(sycl::nd_range<1>(groups * 64, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const size_t blk = static_cast<size_t>(it.get_group(0)) * 4 + sg.get_group_linear_id();
        if (blk >= nb) return;
        const size_t base = blk * QK;
        if constexpr (QK == 32) {
            quant32(sg, lane, ew_one<OP>(x, b, nullptr, base + lane, d), ew_one<OP>(x, b, nullptr, base + lane + 16, d), q + base, dq + blk);
        } else {
            float v[16];
            for (int i = 0; i < 16; i++) v[i] = ew_one<OP>(x, b, nullptr, base + lane + 16 * i, d);
            quant256(sg, lane, v, q + base, dq + blk);
        }
    });
}

// ops 2, 3 and 4 of one DeltaNet layer in one launch.
void ew_ssm_launch(float *beta, const float *alpha, float *gamma, const float *dt, const float *a, float *z, size_t n_vh, uint32_t V, size_t n_z, bool z_sigmoid) {
    const size_t total = 2 * n_vh + n_z, groups = (total + 255) / 256;
    Q().parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t t = it.get_global_linear_id();
        if (t < n_vh) beta[t] = sigmoid_acc(beta[t]);
        else if (t < 2 * n_vh) {
            const size_t i = t - n_vh;
            gamma[i] = softplus_dev(alpha[i] + dt[i % V]) * a[i % V];
        } else if (t < total) {
            const size_t i = t - 2 * n_vh;
            z[i] = z_sigmoid ? sigmoid_acc(z[i]) : silu_poly(z[i]);
        }
    });
}

// ==== conv =====================================================================================================================
// Variant 0: a thread for every (token, channel); the window is read from the state for the first K - 1 rows. The state is written by a second kernel after all
// reads. The L2 norm is the separate rmsnorm.
void conv_plain(const float *qkv, const float *state, const float *w, float *out, uint32_t n, uint32_t channels, uint32_t K) {
    const size_t total = static_cast<size_t>(n) * channels, groups = (total + 255) / 256;
    Q().parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t g = it.get_global_linear_id();
        if (g >= total) return;
        const uint32_t t = static_cast<uint32_t>(g / channels), ch = static_cast<uint32_t>(g % channels);
        float s = 0.0f;
        for (uint32_t i = 0; i < K; i++) {
            const uint32_t r = t + i; // row index in [state (K - 1) | tokens]
            const float v = r < K - 1 ? state[static_cast<size_t>(ch) * (K - 1) + r] : qkv[static_cast<size_t>(r - (K - 1)) * channels + ch];
            s += v * w[static_cast<size_t>(ch) * K + i];
        }
        out[g] = silu_poly(s);
    });
}

void conv_state_update(const float *qkv, float *state, uint32_t n, uint32_t channels, uint32_t K) {
    Q().parallel_for(sycl::nd_range<1>((channels + 63) / 64 * 64, 64), [=](sycl::nd_item<1> it) {
        const uint32_t ch = static_cast<uint32_t>(it.get_global_linear_id());
        if (ch >= channels) return;
        float nw[7];
        for (uint32_t i = 0; i + 1 < K; i++) {
            const uint32_t r = n + i; // row index
            nw[i] = r < K - 1 ? state[static_cast<size_t>(ch) * (K - 1) + r] : qkv[static_cast<size_t>(r - (K - 1)) * channels + ch];
        }
        for (uint32_t i = 0; i + 1 < K; i++) state[static_cast<size_t>(ch) * (K - 1) + i] = nw[i];
    });
}

// Variants 1 and 2: a sub-group owns the 128 channels of one head (lane: channels lane + 16 i) for a tile of TT tokens, slides the window along the tokens, applies
// silu and (when the head is one of the first l2_heads) the L2 norm without leaving registers. K = 4.
template <int TT, bool COMP> void conv_tile(const float *qkv, const float *state, const float *w, float *out, uint32_t n, uint32_t channels, uint32_t l2_heads, float l2_eps,
                                            float l2_post) {
    constexpr uint32_t K = 4, S = 128;
    const uint32_t cg = channels / S, tiles = (n + TT - 1) / TT;
    const size_t units = static_cast<size_t>(cg) * tiles, groups = (units + 3) / 4;
    Q().parallel_for(sycl::nd_range<1>(groups * 64, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const size_t u = static_cast<size_t>(it.get_group(0)) * 4 + sg.get_group_linear_id();
        if (u >= units) return;
        const uint32_t head = static_cast<uint32_t>(u % cg), t0 = static_cast<uint32_t>(u / cg) * TT;
        const uint32_t t1 = sycl::min(t0 + TT, n);
        float win[8][K], wt[8][K];
        for (uint32_t i = 0; i < 8; i++) {
            const uint32_t ch = head * S + lane + 16 * i;
            for (uint32_t k = 0; k < K; k++) wt[i][k] = w[static_cast<size_t>(ch) * K + k];
            for (uint32_t j = 0; j + 1 < K; j++) {
                const uint32_t r = t0 + j;
                win[i][j] = r < K - 1 ? state[static_cast<size_t>(ch) * (K - 1) + r] : qkv[static_cast<size_t>(r - (K - 1)) * channels + ch];
            }
        }
        const bool l2 = head < l2_heads;
        for (uint32_t t = t0; t < t1; t++) {
            float o[8];
            FF acc = {0.0f, 0.0f};
            for (uint32_t i = 0; i < 8; i++) {
                const uint32_t ch = head * S + lane + 16 * i;
                win[i][K - 1] = qkv[static_cast<size_t>(t) * channels + ch];
                float s = 0.0f;
                for (uint32_t k = 0; k < K; k++) s += win[i][k] * wt[i][k];
                o[i] = silu_poly(s);
                for (uint32_t k = 0; k + 1 < K; k++) win[i][k] = win[i][k + 1];
                const float sq = o[i] * o[i];
                acc = ff_add_f(acc, sq, COMP);
            }
            if (l2) {
                acc = sg_sum(sg, acc, COMP);
                const float scale = 1.0f / sycl::sqrt(ff_val(acc) / static_cast<float>(S) + l2_eps);
                for (uint32_t i = 0; i < 8; i++) {
                    const float f = o[i] * scale;
                    o[i] = f * l2_post;
                }
            }
            for (uint32_t i = 0; i < 8; i++) out[static_cast<size_t>(t) * channels + head * S + lane + 16 * i] = o[i];
        }
    });
}

constexpr int N_CONV = 3;
const char *const conv_names[N_CONV] = {"thread per value + separate L2", "head tile 8 tokens fused", "head tile 32 tokens fused"};

// ==== gated DeltaNet ===========================================================================================================
// Per head h and state row j, for every token in order (gdn_task of src/model.c):
//   row *= exp(gamma); delta = (v[j] - dot(row, k)) * beta; row += k * delta; o[j] = dot(row, q) / sqrt(S)
// A sub-group of 16 owns RPS whole rows (lane: 8 columns, CONTIG: lane * 8 + i, else i * 16 + lane); a dot is a sum in the lane, then one sub-group sum. No local
// memory, no barrier. SGS sub-groups a work-group. PF: the next token's q, k, v row, gamma and beta are loaded before the current token's arithmetic.
// snap (SNAP variants, Y5e): rollback points. After token t the state is also stored to snap[undo - 1] with undo = n - 1 - t when 1 <= undo <= n_keep (and the state
// before the batch to snap[n - 1] when n_keep == n), the layout of dn_snap in src/model.c: [undo - 1][heads][S][S].
struct GdnArgs { float *state; const float *conv, *gamma, *beta; float *out; uint32_t n, groups, heads, channels; float scale; float *snap = nullptr; uint32_t n_keep = 0; };

template <int SGS, int RPS, bool CONTIG, bool PF, bool BFLY = false, bool SNAP = false> void gdn_sg(const GdnArgs &a) {
    constexpr uint32_t S = 128, COLS = 8;
    static_assert(S % (SGS * RPS) == 0);
    constexpr uint32_t NY = S / (SGS * RPS);
    const GdnArgs c = a;
    Q().parallel_for(sycl::nd_range<1>(static_cast<size_t>(c.heads) * NY * SGS * 16, SGS * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const uint32_t h = static_cast<uint32_t>(it.get_group(0) / NY), yb = static_cast<uint32_t>(it.get_group(0) % NY);
        const uint32_t j0 = (yb * SGS + sg.get_group_linear_id()) * RPS;
        const uint32_t G = c.groups;
        float *St = c.state + static_cast<size_t>(h) * S * S;
        auto col = [&](uint32_t i) { return CONTIG ? lane * COLS + i : i * 16 + lane; };
        float row[RPS][COLS];
        for (uint32_t r = 0; r < RPS; r++) {
            if constexpr (CONTIG) {
                const sycl::float4 *P = reinterpret_cast<const sycl::float4 *>(St + static_cast<size_t>(j0 + r) * S + lane * COLS);
                const sycl::float4 a0 = P[0], a1 = P[1];
                row[r][0] = a0.x(); row[r][1] = a0.y(); row[r][2] = a0.z(); row[r][3] = a0.w();
                row[r][4] = a1.x(); row[r][5] = a1.y(); row[r][6] = a1.z(); row[r][7] = a1.w();
            } else {
                for (uint32_t i = 0; i < COLS; i++) row[r][i] = St[static_cast<size_t>(j0 + r) * S + col(i)];
            }
        }
        const float *qbase = c.conv + (h % G) * S, *kbase = c.conv + G * S + (h % G) * S, *vbase = c.conv + 2 * G * S + h * S + j0;
        float q[COLS], k[COLS], vv[RPS], gam = 0.0f, bet = 0.0f, dec = 0.0f;
        auto load_tok = [&](uint32_t t) {
            const size_t base = static_cast<size_t>(t) * c.channels;
            if constexpr (CONTIG) {
                const sycl::float4 *Q4 = reinterpret_cast<const sycl::float4 *>(qbase + base + lane * COLS), *K4 = reinterpret_cast<const sycl::float4 *>(kbase + base + lane * COLS);
                const sycl::float4 q0 = Q4[0], q1 = Q4[1], k0 = K4[0], k1 = K4[1];
                q[0] = q0.x(); q[1] = q0.y(); q[2] = q0.z(); q[3] = q0.w(); q[4] = q1.x(); q[5] = q1.y(); q[6] = q1.z(); q[7] = q1.w();
                k[0] = k0.x(); k[1] = k0.y(); k[2] = k0.z(); k[3] = k0.w(); k[4] = k1.x(); k[5] = k1.y(); k[6] = k1.z(); k[7] = k1.w();
            } else {
                for (uint32_t i = 0; i < COLS; i++) {
                    q[i] = qbase[base + col(i)];
                    k[i] = kbase[base + col(i)];
                }
            }
            for (uint32_t r = 0; r < RPS; r++) vv[r] = vbase[base + r];
            gam = c.gamma[static_cast<size_t>(t) * c.heads + h];
            bet = c.beta[static_cast<size_t>(t) * c.heads + h];
            dec = exp_acc(gam); // in PF mode this runs while the previous token's arithmetic is in flight
        };
        // the state rows of this sub-group to one rollback point
        auto store_point = [&](uint32_t undo) {
            float *Sn = c.snap + (static_cast<size_t>(undo - 1) * c.heads + h) * S * S;
            for (uint32_t r = 0; r < RPS; r++) {
                sycl::float4 *P = reinterpret_cast<sycl::float4 *>(Sn + static_cast<size_t>(j0 + r) * S + lane * COLS);
                P[0] = sycl::float4(row[r][0], row[r][1], row[r][2], row[r][3]);
                P[1] = sycl::float4(row[r][4], row[r][5], row[r][6], row[r][7]);
            }
        };
        if constexpr (SNAP) {
            static_assert(CONTIG);
            if (c.n <= c.n_keep) store_point(c.n);
        }
        if (c.n > 0) load_tok(0);
        for (uint32_t t = 0; t < c.n; t++) {
            float qc[COLS], kc[COLS], vc[RPS];
            for (uint32_t i = 0; i < COLS; i++) { qc[i] = q[i]; kc[i] = k[i]; }
            for (uint32_t r = 0; r < RPS; r++) vc[r] = vv[r];
            const float decay = dec, b = bet;
            if (PF && t + 1 < c.n) load_tok(t + 1);
            float d[RPS];
            for (uint32_t r = 0; r < RPS; r++) {
                float s = 0.0f;
                for (uint32_t i = 0; i < COLS; i++) {
                    row[r][i] *= decay;
                    s += row[r][i] * kc[i];
                }
                d[r] = s;
            }
            if constexpr (BFLY) {
                for (int m = 8; m >= 1; m >>= 1)
                    for (uint32_t r = 0; r < RPS; r++) d[r] += sycl::permute_group_by_xor(sg, d[r], m);
            } else {
                for (uint32_t r = 0; r < RPS; r++) d[r] = sycl::reduce_over_group(sg, d[r], sycl::plus<float>());
            }
            float o[RPS];
            for (uint32_t r = 0; r < RPS; r++) {
                const float delta = (vc[r] - d[r]) * b;
                float s = 0.0f;
                for (uint32_t i = 0; i < COLS; i++) {
                    row[r][i] = sycl::fma(kc[i], delta, row[r][i]);
                    s += row[r][i] * qc[i];
                }
                o[r] = s;
            }
            if constexpr (BFLY) {
                for (int m = 8; m >= 1; m >>= 1)
                    for (uint32_t r = 0; r < RPS; r++) o[r] += sycl::permute_group_by_xor(sg, o[r], m);
            } else {
                for (uint32_t r = 0; r < RPS; r++) o[r] = sycl::reduce_over_group(sg, o[r], sycl::plus<float>());
            }
            float mine = 0.0f;
            for (uint32_t r = 0; r < RPS; r++)
                if (lane == r) mine = o[r];
            if (lane < RPS) c.out[(static_cast<size_t>(t) * c.heads + h) * S + j0 + lane] = mine * c.scale;
            if constexpr (SNAP) {
                const uint32_t undo = c.n - 1 - t;
                if (undo >= 1 && undo <= c.n_keep) store_point(undo);
            }
            if (!PF && t + 1 < c.n) load_tok(t + 1);
        }
        for (uint32_t r = 0; r < RPS; r++) {
            if constexpr (CONTIG) {
                sycl::float4 *P = reinterpret_cast<sycl::float4 *>(St + static_cast<size_t>(j0 + r) * S + lane * COLS);
                P[0] = sycl::float4(row[r][0], row[r][1], row[r][2], row[r][3]);
                P[1] = sycl::float4(row[r][4], row[r][5], row[r][6], row[r][7]);
            } else {
                for (uint32_t i = 0; i < COLS; i++) St[static_cast<size_t>(j0 + r) * S + col(i)] = row[r][i];
            }
        }
    });
}

// gdn.comp: a work-group of 128 holds ROWS = 16 rows a head, thread c column c of each; the dots are sub-group sums combined through local memory.
void gdn_wg(const GdnArgs &a) {
    constexpr uint32_t S = 128, ROWS = 16;
    const GdnArgs c = a;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 2> part(sycl::range<2>(ROWS, 8), h);
        sycl::local_accessor<float, 1> tot(sycl::range<1>(ROWS), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(c.heads) * (S / ROWS) * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t hh = static_cast<uint32_t>(it.get_group(0) / (S / ROWS)), j0 = static_cast<uint32_t>((it.get_group(0) % (S / ROWS)) * ROWS), cc = static_cast<uint32_t>(it.get_local_linear_id());
            const uint32_t G = c.groups;
            float *St = c.state + static_cast<size_t>(hh) * S * S;
            float row[ROWS], v[ROWS];
            for (uint32_t r = 0; r < ROWS; r++) row[r] = St[static_cast<size_t>(j0 + r) * S + cc];
            auto reduce_rows = [&](float (&x)[ROWS]) {
                for (uint32_t r = 0; r < ROWS; r++) {
                    const float s = sycl::reduce_over_group(sg, x[r], sycl::plus<float>());
                    if (sg.get_local_linear_id() == 0) part[r][sg.get_group_linear_id()] = s;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (cc < ROWS) {
                    float s = 0.0f;
                    for (uint32_t i = 0; i < 8; i++) s += part[cc][i];
                    tot[cc] = s;
                }
                it.barrier(sycl::access::fence_space::local_space);
                for (uint32_t r = 0; r < ROWS; r++) x[r] = tot[r];
                it.barrier(sycl::access::fence_space::local_space);
            };
            for (uint32_t t = 0; t < c.n; t++) {
                const size_t base = static_cast<size_t>(t) * c.channels;
                const float q = c.conv[base + (hh % G) * S + cc], k = c.conv[base + G * S + (hh % G) * S + cc];
                const float decay = exp_acc(c.gamma[static_cast<size_t>(t) * c.heads + hh]), b = c.beta[static_cast<size_t>(t) * c.heads + hh];
                for (uint32_t r = 0; r < ROWS; r++) {
                    row[r] *= decay;
                    v[r] = row[r] * k;
                }
                reduce_rows(v);
                for (uint32_t r = 0; r < ROWS; r++) {
                    const float delta = (c.conv[base + 2 * G * S + hh * S + j0 + r] - v[r]) * b;
                    row[r] = sycl::fma(k, delta, row[r]);
                    v[r] = row[r] * q;
                }
                reduce_rows(v);
                if (cc < ROWS) c.out[(static_cast<size_t>(t) * c.heads + hh) * S + j0 + cc] = v[cc] * c.scale;
            }
            for (uint32_t r = 0; r < ROWS; r++) St[static_cast<size_t>(j0 + r) * S + cc] = row[r];
        });
    });
}

struct GdnVariant { const char *name; void (*fn)(const GdnArgs &); };
const GdnVariant gdn_variants[] = {
    {"wg128 16 rows (gdn.comp)", gdn_wg},
    {"sg16 8 rows x4 strided cols (gdn2.comp)", gdn_sg<4, 8, false, false>},
    {"sg16 4 rows x8 contiguous", gdn_sg<8, 4, true, false>},
    {"sg16 4 rows x4 contiguous", gdn_sg<4, 4, true, false>},
    {"sg16 4 rows x4 contiguous pipelined", gdn_sg<4, 4, true, true>},
    {"sg16 4 rows x4 contiguous butterfly", gdn_sg<4, 4, true, false, true>},
    {"sg16 4 rows x4 contiguous pipelined butterfly", gdn_sg<4, 4, true, true, true>},
    {"sg16 4 rows x2 contiguous", gdn_sg<2, 4, true, false>},
    {"sg16 4 rows x2 contiguous pipelined butterfly", gdn_sg<2, 4, true, true, true>},
    {"sg16 2 rows x8 contiguous pipelined butterfly", gdn_sg<8, 2, true, true, true>},
    {"sg16 4 rows x16 contiguous", gdn_sg<16, 4, true, false>},
};
constexpr int N_GDN = sizeof gdn_variants / sizeof gdn_variants[0];
constexpr int GDN_DEFAULT = 3; // sg16 4 rows x4 contiguous

// ==== rope =====================================================================================================================
struct RopeArgs { float *q; const float *k, *v, *rope; uint16_t *kv_k, *kv_v; uint32_t n, heads, kv_heads, dim, n_rot, n_ctx, pos0; };

inline uint16_t f16_bits(float f) { return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(f)); }

// One work-group of 256 a token (rope.comp).
void rope_wg(const RopeArgs &a) {
    const RopeArgs c = a;
    Q().parallel_for(sycl::nd_range<1>(static_cast<size_t>(c.n) * 256, 256), [=](sycl::nd_item<1> it) {
        const uint32_t t = static_cast<uint32_t>(it.get_group(0)), l = static_cast<uint32_t>(it.get_local_linear_id());
        const uint32_t D = c.dim, half_rot = c.n_rot / 2;
        const float *R = c.rope + static_cast<size_t>(t) * half_rot * 2;
        for (uint32_t j = l; j < c.heads * half_rot; j += 256) {
            const size_t base = (static_cast<size_t>(t) * c.heads + j / half_rot) * D;
            const uint32_t i = j % half_rot;
            const float cs = R[2 * i], sn = R[2 * i + 1];
            const float x0 = c.q[base + i], x1 = c.q[base + i + half_rot];
            const float p0 = x0 * cs, p1 = x1 * sn, p2 = x0 * sn, p3 = x1 * cs;
            c.q[base + i] = p0 - p1;
            c.q[base + i + half_rot] = p2 + p3;
        }
        const size_t cell = c.pos0 + t;
        const uint32_t slices = D / 32;
        for (uint32_t j = l; j < c.kv_heads * D; j += 256) {
            const uint32_t h = j / D, d = j % D;
            const size_t src = (static_cast<size_t>(t) * c.kv_heads + h) * D, key = (h * static_cast<size_t>(c.n_ctx) + cell) * D;
            if (d < half_rot) {
                const float cs = R[2 * d], sn = R[2 * d + 1];
                const float x0 = c.k[src + d], x1 = c.k[src + d + half_rot];
                const float p0 = x0 * cs, p1 = x1 * sn, p2 = x0 * sn, p3 = x1 * cs;
                c.kv_k[key + d] = f16_bits(p0 - p1);
                c.kv_k[key + d + half_rot] = f16_bits(p2 + p3);
            } else if (d >= c.n_rot) {
                c.kv_k[key + d] = f16_bits(c.k[src + d]);
            }
            c.kv_v[((h * static_cast<size_t>(slices) + d / 32) * c.n_ctx + cell) * 32 + d % 32] = f16_bits(c.v[src + d]);
        }
    });
}

// A flat grid: a thread a rotated q pair, then a thread a k / v element of every token.
void rope_flat(const RopeArgs &a) {
    const RopeArgs c = a;
    const uint32_t half_rot = c.n_rot / 2;
    const size_t nq = static_cast<size_t>(c.n) * c.heads * half_rot, nkv = static_cast<size_t>(c.n) * c.kv_heads * c.dim, total = nq + nkv, groups = (total + 255) / 256;
    Q().parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t g = it.get_global_linear_id();
        if (g >= total) return;
        const uint32_t D = c.dim;
        if (g < nq) {
            const uint32_t t = static_cast<uint32_t>(g / (c.heads * half_rot)), j = static_cast<uint32_t>(g % (c.heads * half_rot));
            const size_t base = (static_cast<size_t>(t) * c.heads + j / half_rot) * D;
            const uint32_t i = j % half_rot;
            const float cs = c.rope[(static_cast<size_t>(t) * half_rot + i) * 2], sn = c.rope[(static_cast<size_t>(t) * half_rot + i) * 2 + 1];
            const float x0 = c.q[base + i], x1 = c.q[base + i + half_rot];
            const float p0 = x0 * cs, p1 = x1 * sn, p2 = x0 * sn, p3 = x1 * cs;
            c.q[base + i] = p0 - p1;
            c.q[base + i + half_rot] = p2 + p3;
            return;
        }
        const size_t e = g - nq;
        const uint32_t t = static_cast<uint32_t>(e / (c.kv_heads * D)), j = static_cast<uint32_t>(e % (c.kv_heads * D)), h = j / D, d = j % D;
        const size_t cell = c.pos0 + t, src = (static_cast<size_t>(t) * c.kv_heads + h) * D, key = (h * static_cast<size_t>(c.n_ctx) + cell) * D;
        if (d < half_rot) {
            const float cs = c.rope[(static_cast<size_t>(t) * half_rot + d) * 2], sn = c.rope[(static_cast<size_t>(t) * half_rot + d) * 2 + 1];
            const float x0 = c.k[src + d], x1 = c.k[src + d + half_rot];
            const float p0 = x0 * cs, p1 = x1 * sn, p2 = x0 * sn, p3 = x1 * cs;
            c.kv_k[key + d] = f16_bits(p0 - p1);
            c.kv_k[key + d + half_rot] = f16_bits(p2 + p3);
        } else if (d >= c.n_rot) {
            c.kv_k[key + d] = f16_bits(c.k[src + d]);
        }
        c.kv_v[((h * static_cast<size_t>(D / 32) + d / 32) * c.n_ctx + cell) * 32 + d % 32] = f16_bits(c.v[src + d]);
    });
}
const char *const rope_names[2] = {"work-group a token (rope.comp)", "flat grid"};

// ==== route ====================================================================================================================
// route.comp: a work-group of 256 a token, tree sums through local memory.
void route_wg(const float *logits, uint32_t *ids, float *weights, uint32_t n, uint32_t E) {
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(256), h), best_v(sycl::range<1>(256), h), prob(sycl::range<1>(256), h);
        sycl::local_accessor<uint32_t, 1> best_i(sycl::range<1>(256), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * 256, 256), [=](sycl::nd_item<1> it) {
            const uint32_t t = static_cast<uint32_t>(it.get_local_linear_id()), tok = static_cast<uint32_t>(it.get_group(0));
            const float v = t < E ? logits[static_cast<size_t>(tok) * E + t] : -INFINITY;
            red[t] = v;
            it.barrier(sycl::access::fence_space::local_space);
            for (uint32_t k = 128; k > 0; k >>= 1) {
                if (t < k) red[t] = sycl::fmax(red[t], red[t + k]);
                it.barrier(sycl::access::fence_space::local_space);
            }
            const float mx = red[0];
            it.barrier(sycl::access::fence_space::local_space);
            const float e = t < E ? exp_poly(v - mx) : 0.0f;
            red[t] = e;
            it.barrier(sycl::access::fence_space::local_space);
            for (uint32_t k = 128; k > 0; k >>= 1) {
                if (t < k) red[t] += red[t + k];
                it.barrier(sycl::access::fence_space::local_space);
            }
            const float inv = 1.0f / red[0];
            prob[t] = t < E ? e * inv : -1.0f;
            it.barrier(sycl::access::fence_space::local_space);
            float sum = 0.0f;
            uint32_t my_id = 0;
            float my_v = 0.0f;
            for (uint32_t r = 0; r < 8; r++) {
                best_v[t] = prob[t];
                best_i[t] = t;
                it.barrier(sycl::access::fence_space::local_space);
                for (uint32_t k = 128; k > 0; k >>= 1) {
                    if (t < k) {
                        const float a = best_v[t], b = best_v[t + k];
                        if (b > a || (b == a && best_i[t + k] < best_i[t])) {
                            best_v[t] = b;
                            best_i[t] = best_i[t + k];
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const uint32_t id = best_i[0];
                const float pv = best_v[0];
                sum += pv;
                if (t == r) {
                    my_id = id;
                    my_v = pv;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (t == id) prob[t] = -1.0f;
                it.barrier(sycl::access::fence_space::local_space);
            }
            if (t < 8) {
                ids[static_cast<size_t>(tok) * 8 + t] = my_id;
                weights[static_cast<size_t>(tok) * 8 + t] = my_v / sycl::fmax(sum, 6.103515625e-5f);
            }
        });
    });
}

// A sub-group of 16 a token (8 tokens a work-group), 16 experts a lane, no barriers; the sum of the exponentials is compensated.
void route_sg(const float *logits, uint32_t *ids, float *weights, uint32_t n, uint32_t E) {
    constexpr int TPW = 8, EPL = 16;
    const size_t groups = (n + TPW - 1) / TPW;
    Q().parallel_for(sycl::nd_range<1>(groups * TPW * 16, TPW * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const uint32_t tok = static_cast<uint32_t>(it.get_group(0) * TPW + sg.get_group_linear_id());
        if (tok >= n) return;
        const float *L = logits + static_cast<size_t>(tok) * E;
        float p[EPL];
        float mx = -INFINITY;
        for (int i = 0; i < EPL; i++) {
            const uint32_t e = lane + 16u * i;
            p[i] = e < E ? L[e] : -INFINITY;
            mx = sycl::fmax(mx, p[i]);
        }
        mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
        FF acc = {0.0f, 0.0f};
        for (int i = 0; i < EPL; i++) {
            const uint32_t e = lane + 16u * i;
            p[i] = e < E ? exp_poly(p[i] - mx) : 0.0f;
            acc = ff_add_f(acc, p[i], true);
        }
        acc = sg_sum(sg, acc, true);
        const float inv = 1.0f / ff_val(acc);
        for (int i = 0; i < EPL; i++) p[i] = (lane + 16u * i) < E ? p[i] * inv : -1.0f;
        float sum = 0.0f;
        uint32_t rid[8];
        float rv[8];
        for (int r = 0; r < 8; r++) {
            float bv = p[0];
            uint32_t bi = lane;
            for (int i = 1; i < EPL; i++)
                if (p[i] > bv) { bv = p[i]; bi = lane + 16u * i; }
            for (uint32_t m = 8; m >= 1; m >>= 1) {
                const float ov = sycl::permute_group_by_xor(sg, bv, m);
                const uint32_t oi = sycl::permute_group_by_xor(sg, bi, m);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            rid[r] = bi;
            rv[r] = bv;
            sum += bv;
            for (int i = 0; i < EPL; i++)
                if (lane + 16u * i == bi) p[i] = -1.0f;
        }
        const float den = sycl::fmax(sum, 6.103515625e-5f);
        if (lane < 8) {
            uint32_t mi = 0;
            float mw = 0.0f;
            for (int r = 0; r < 8; r++)
                if (lane == static_cast<uint32_t>(r)) { mi = rid[r]; mw = rv[r]; }
            ids[static_cast<size_t>(tok) * 8 + lane] = mi;
            weights[static_cast<size_t>(tok) * 8 + lane] = mw / den;
        }
    });
}
const char *const route_names[2] = {"work-group a token (route.comp)", "sub-group a token compensated"};

// ==== combine ==================================================================================================================
template <int VEC> void combine_launch(const float *down, const float *weights, const float *sdown, const float *sgate, const float *sa, float *out, uint32_t n_tok, uint32_t D) {
    const size_t per = D / VEC, total = static_cast<size_t>(n_tok) * per, groups = (total + 255) / 256;
    Q().parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t g = it.get_global_linear_id();
        if (g >= total) return;
        const uint32_t t = static_cast<uint32_t>(g / per), i = static_cast<uint32_t>(g % per) * VEC;
        const float sig = sigmoid_acc(sgate[t]);
        if constexpr (VEC == 1) {
            float o = 0.0f;
            for (uint32_t s = 0; s < 8; s++) o = sycl::fma(weights[t * 8 + s], down[(static_cast<size_t>(t) * 8 + s) * D + i], o);
            o = sycl::fma(sig, sdown[static_cast<size_t>(t) * D + i], o);
            out[static_cast<size_t>(t) * D + i] = sa ? o + sa[static_cast<size_t>(t) * D + i] : o;
        } else {
            sycl::float4 o(0.0f);
            for (uint32_t s = 0; s < 8; s++) {
                const float w = weights[t * 8 + s];
                const sycl::float4 dv = *reinterpret_cast<const sycl::float4 *>(down + (static_cast<size_t>(t) * 8 + s) * D + i);
                o = sycl::float4(sycl::fma(w, dv.x(), o.x()), sycl::fma(w, dv.y(), o.y()), sycl::fma(w, dv.z(), o.z()), sycl::fma(w, dv.w(), o.w()));
            }
            const sycl::float4 sv = *reinterpret_cast<const sycl::float4 *>(sdown + static_cast<size_t>(t) * D + i);
            o = sycl::float4(sycl::fma(sig, sv.x(), o.x()), sycl::fma(sig, sv.y(), o.y()), sycl::fma(sig, sv.z(), o.z()), sycl::fma(sig, sv.w(), o.w()));
            if (sa) o = o + *reinterpret_cast<const sycl::float4 *>(sa + static_cast<size_t>(t) * D + i);
            *reinterpret_cast<sycl::float4 *>(out + static_cast<size_t>(t) * D + i) = o;
        }
    });
}
const char *const combine_names[2] = {"1 value a thread (combine.comp)", "4 values a thread"};

// ==== hyper-connections (qwen4exp; src/model_qwen4.c) ==========================================================================
// One thread a value, in work-groups of 256.
template <typename F> void hc_launch(size_t total, F f) {
    if (total == 0) return;
    Q().parallel_for(sycl::nd_range<1>((total + 255) / 256 * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t g = it.get_global_linear_id();
        if (g < total) f(g);
    });
}

void hc_split_launch(const float *rows, float *lo, float *inject, size_t n, uint32_t R, uint32_t n_inject, float inv) {
    const uint32_t width = R + n_inject;
    hc_launch(n * width, [=](size_t g) {
        const size_t t = g / width;
        const uint32_t k = static_cast<uint32_t>(g % width);
        const float v = rows[g] * inv;
        if (k < R) lo[t * R + k] = silu_poly(v);
        else inject[t * n_inject + (k - R)] = v;
    });
}

// The products are summed stream by stream, then scaled, as hc_mix_task does.
void hc_gate_mix_launch(const float *xn, const float *gate, float *mixed, size_t n, uint32_t hc, uint32_t D) {
    const float inv = 1.0f / static_cast<float>(hc);
    hc_launch(n * D, [=](size_t g) {
        const size_t t = g / D, i = g % D, at = t * hc * D + i;
        float acc = xn[at] * sigmoid_acc(gate[at]);
        for (uint32_t s = 1; s < hc; s++) {
            const float p = xn[at + static_cast<size_t>(s) * D] * sigmoid_acc(gate[at + static_cast<size_t>(s) * D]);
            acc += p;
        }
        mixed[g] = acc * inv;
    });
}

// Same math as hc_gate_mix_launch, reconstructing xn[s][i] = (res[s][i] * sc[t*hc+s]) * w[s*D+i] on the fly (avoids writing 64 MiB xn).
void hc_gate_mix_res_launch(const float *res, const float *w, const float *sc, const float *gate, float *mixed, size_t n, uint32_t hc, uint32_t D) {
    const float inv = 1.0f / static_cast<float>(hc);
    hc_launch(n * D, [=](size_t g) {
        const size_t t = g / D, i = g % D, at = t * hc * D + i;
        float acc = ((res[at] * sc[t * hc]) * w[i]) * sigmoid_acc(gate[at]);
        for (uint32_t s = 1; s < hc; s++) {
            const size_t off = at + static_cast<size_t>(s) * D;
            const float xn_s = (res[off] * sc[t * hc + s]) * w[static_cast<size_t>(s) * D + i];
            const float p = xn_s * sigmoid_acc(gate[off]);
            acc += p;
        }
        mixed[g] = acc * inv;
    });
}

void hc_combine_launch(float *res, const float *block, const float *inject, size_t n, uint32_t hc, uint32_t D) {
    hc_launch(n * hc * D, [=](size_t g) {
        const size_t stream = g / D, i = g % D, t = stream / hc;
        const float w = 2.0f * sigmoid_acc(inject[stream]);
        const float p = block[t * D + i] * w;
        res[g] += p;
    });
}

// ---- the n-gram (PLE) layer's GPU part (Q4.10n; model_qwen4.c q4_ple is the CPU twin) -----------------------------------------------------------------------------
// One work-group of 256 threads a row (token t, stream s) of the key: kn = rmsnorm(key row) * wk[s], qn = rmsnorm(res row) * wq[s], sc = dot(kn, qn) / sqrt(D), z = sigmoid(sign(sc) * sqrt(max(|sc|, 1e-6))),
// gated = value[t] * z, and out = rmsnorm(gated) * wc[s]. The key row is read before out is written, so out may be the key's own memory. The CPU sums the squares and the dot in double; the sums here are
// float, reduced over the work-group (the kernel rule is 1e-5). The row may be at most 8 * 256 values.
inline float bf16_round_dev(float x) {
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
    const uint32_t h = (u & 0x7fffffffu) > 0x7f800000u ? (u >> 16) | 64u : (u + (0x7fffu + ((u >> 16) & 1u))) >> 16;
    return sycl::bit_cast<float>(h << 16);
}

void ple_gate_launch(const float *key, const float *res, const float *value, const float *wk, const float *wq, const float *wc, float *z_out, float *out, size_t n, uint32_t hc, uint32_t D, float eps) {
    constexpr int WG = 256, PER = 8;
    Q().parallel_for(sycl::nd_range<1>(n * hc * WG, WG), [=](sycl::nd_item<1> it) {
        const size_t row = it.get_group(0), t = row / hc, s = row % hc;
        const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
        const float *kr = key + row * D, *rr = res + row * D, *vr = value + t * D;
        const float *wks = wk + static_cast<size_t>(s) * D, *wqs = wq + static_cast<size_t>(s) * D, *wcs = wc + static_cast<size_t>(s) * D;
        float kv[PER], qv[PER];
        float sk = 0, sq = 0;
        for (int e = 0; e < PER; e++) {
            const uint32_t i = lid + e * WG;
            kv[e] = i < D ? kr[i] : 0.0f;
            qv[e] = i < D ? rr[i] : 0.0f;
            sk += kv[e] * kv[e];
            sq += qv[e] * qv[e];
        }
        sk = sycl::reduce_over_group(it.get_group(), sk, sycl::plus<float>());
        sq = sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>());
        const float scale_k = 1.0f / sycl::sqrt(sk / static_cast<float>(D) + eps), scale_q = 1.0f / sycl::sqrt(sq / static_cast<float>(D) + eps);
        float dot = 0;
        for (int e = 0; e < PER; e++) {
            const uint32_t i = lid + e * WG;
            if (i < D) dot += (kv[e] * scale_k * wks[i]) * (qv[e] * scale_q * wqs[i]);
        }
        dot = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>());
        const float sc = dot * (1.0f / sycl::sqrt(static_cast<float>(D)));
        const float sgn = sc > 0 ? 1.0f : sc < 0 ? -1.0f : 0.0f;
        const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(sc), 1e-6f));
        const float z = sigmoid_acc(sgn * mag);
        float g[PER];
        float sg = 0;
        for (int e = 0; e < PER; e++) {
            const uint32_t i = lid + e * WG;
            g[e] = i < D ? vr[i] * z : 0.0f;
            sg += g[e] * g[e];
        }
        sg = sycl::reduce_over_group(it.get_group(), sg, sycl::plus<float>());
        const float scale_g = 1.0f / sycl::sqrt(sg / static_cast<float>(D) + eps);
        float *orow = out + row * D;
        for (int e = 0; e < PER; e++) {
            const uint32_t i = lid + e * WG;
            if (i < D) orow[i] = g[e] * scale_g * wcs[i];
        }
        if (lid == 0) z_out[row] = z;
    });
}

// One thread a channel c = s * D + i (adjacent threads, adjacent channels): the depthwise causal convolution over the tokens, dilated by dil, with the history of the earlier batches (hist [ch][H]) in front,
// out[t] = sum over k of w[k] * x[t + k * dil], x(j) = hist[j] for j < H else norm[j - H] (rounded to BF16 first when the weights are BF16: the CPU rounds the whole padded row);
// then res[t][c] += value[t][i] * z[t][s] + silu(out[t]). The history is then advanced to the last H values of the padded row, in place (the source index n + j is always ahead of j).
// Q4.9f: with n_keep > 0 the rollback points are stored first (snap [n_keep][ch][H], the layout of m->ple_snap in src/model_qwen4.c): snap[k - 1] is the history after undoing k tokens, the H values at
// padded positions n - k .. n - k + H - 1 of [hist | norm] (the raw normalized values, not BF16-rounded: the CPU's pad row), read before the history is advanced. n_keep <= n.
void ple_conv_launch(float *res, const float *norm, const float *value, const float *z, float *hist, const float *w, size_t n, uint32_t hc, uint32_t D, uint32_t K, uint32_t dil, uint32_t H, bool bf16,
                     float *snap, uint32_t n_keep) {
    const size_t ch = static_cast<size_t>(hc) * D;
    Q().parallel_for(sycl::nd_range<1>((ch + 63) / 64 * 64, 64), [=](sycl::nd_item<1> it) {
        const size_t c = it.get_global_linear_id();
        if (c >= ch) return;
        const uint32_t s = static_cast<uint32_t>(c / D), i = static_cast<uint32_t>(c % D);
        float *h = hist + c * H;
        const float *wc = w + c * K;
        auto at = [&](size_t j) {
            const float v = j < H ? h[j] : norm[(j - H) * ch + c];
            return bf16 ? bf16_round_dev(v) : v;
        };
        for (size_t t = 0; t < n; t++) {
            float sum = 0;
            for (uint32_t k = 0; k < K; k++) sum += wc[k] * at(t + static_cast<size_t>(k) * dil);
            const float gated = value[t * D + i] * z[t * hc + s];
            const float add = gated + silu_poly(sum);
            res[t * ch + c] += add;
        }
        for (uint32_t k = 1; k <= n_keep; k++) {
            float *dst = snap + (static_cast<size_t>(k - 1) * ch + c) * H;
            for (uint32_t j = 0; j < H; j++) {
                const size_t src = n - k + j;
                dst[j] = src < H ? h[src] : norm[(src - H) * ch + c];
            }
        }
        for (uint32_t j = 0; j < H; j++) {
            const size_t src = n + j;
            h[j] = src < H ? h[src] : norm[(src - H) * ch + c];
        }
    });
}


// ---- the indexer's keys of qwen4exp (Q4.10i; model_idx_prepare in src/model_idx.c is the CPU twin; the arithmetic is the CPU's, bit for bit) ----------------------------------------------------
// idx_keys_launch: the raw keys. One work-group of 32 work-items for each (token, key value): the CPU's dot_bf16 (src/quant.c) on the input rounded to BF16 (f32_to_bf16, ggml's rounding with its NaN rule):
// lane L of 32 adds w[32b + L] * x[32b + L] for b = 0, 1, .. in order (the product of two BF16 values is exact in float, so this is the CPU's multiply and add whether it was fused or not); then
// (c1 + c3) + (c2 + c4) over the four groups of 8 lanes, then hsum8: r[k] = v[k + 4] + v[k] for k < 4, (r0 + r2) + (r1 + r3). The result is stored as F16 with round to nearest even.
void idx_keys_launch(const float *x, const uint16_t *w, uint16_t *out, size_t n, uint32_t n_in, uint32_t D) {
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>(n * D * 32, 32), [=](sycl::nd_item<1> it) {
            const size_t g = it.get_group(0), t = g / D, o = g % D;
            const uint32_t L = static_cast<uint32_t>(it.get_local_id(0));
            const float *xr = x + t * n_in;
            const uint16_t *wr = w + o * n_in;
            float acc = 0.0f;
            for (uint32_t b = 0; b < n_in / 32; b++) {
                const uint32_t i = b * 32 + L;
                const float wv = sycl::bit_cast<float>(static_cast<uint32_t>(wr[i]) << 16);
                const float xv = bf16_round_dev(xr[i]);
                const float p = wv * xv;
                acc = p + acc;
            }
            part[L] = acc;
            it.barrier(sycl::access::fence_space::local_space);
            if (L == 0) {
                float v[8], r[4];
                for (int k = 0; k < 8; k++) v[k] = (part[k] + part[16 + k]) + (part[8 + k] + part[24 + k]);
                for (int k = 0; k < 4; k++) r[k] = v[k + 4] + v[k];
                const float s = (r[0] + r[2]) + (r[1] + r[3]);
                out[g] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(s));
            }
        });
    });
}

// idx_pool_launch: the pooled keys of nb blocks b0 .. b0 + nb - 1 (pool_block of model_idx.c). One work-group of D work-items a block: the four raw keys (F16) summed in order j = 0..3 in float and
// scaled by 1 / C; the norm: the CPU sums the float squares in DOUBLE, in order, then scale = 1.0f / sqrtf((float)(sum / D) + eps): one work-item does that sum (double adds in the same order),
// so the bits are the CPU's; y = x * scale * w (two roundings); the rope with the table row of the block's first position (rope[b - b0][n_rot], from model_rope_table on the host) as gcc fused it in rope_at
// (the disassembly of model_idx.c.o, docs/roadmap/epic-evidence/Q4/10i/numbers.md): lo = fma(x0, c, -(x1 * s)), hi = fma(x0, s, x1 * c); the result as F16 (round to nearest even).
void idx_pool_launch(const uint16_t *raw, uint16_t *pool, const float *wn, const float *rope, uint32_t b0, uint32_t nb, uint32_t D, uint32_t C, uint32_t n_rot, float eps) {
    constexpr uint32_t MAXD = 256;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> xs(sycl::range<1>(MAXD), h), ys(sycl::range<1>(MAXD), h), sc(sycl::range<1>(1), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nb) * D, D), [=](sycl::nd_item<1> it) {
            const uint32_t blk = static_cast<uint32_t>(it.get_group(0)), b = b0 + blk, i = static_cast<uint32_t>(it.get_local_id(0));
            const uint16_t *rb = raw + static_cast<size_t>(b) * C * D;
            float acc = static_cast<float>(sycl::bit_cast<sycl::half>(rb[i]));
            for (uint32_t j = 1; j < C; j++) acc = acc + static_cast<float>(sycl::bit_cast<sycl::half>(rb[static_cast<size_t>(j) * D + i]));
            const float inv = 1.0f / static_cast<float>(C);
            acc = acc * inv;
            xs[i] = acc;
            it.barrier(sycl::access::fence_space::local_space);
            if (i == 0) {
                double sum = 0;
                for (uint32_t k = 0; k < D; k++) {
                    const float sq = xs[k] * xs[k];
                    sum += static_cast<double>(sq);
                }
                sc[0] = 1.0f / sycl::sqrt(static_cast<float>(sum / static_cast<double>(D)) + eps);
            }
            it.barrier(sycl::access::fence_space::local_space);
            const float q = xs[i] * sc[0];
            ys[i] = q * wn[i];
            it.barrier(sycl::access::fence_space::local_space);
            const uint32_t half = n_rot / 2;
            uint16_t *po = pool + static_cast<size_t>(b) * D;
            if (i < half) {
                const float *tb = rope + static_cast<size_t>(blk) * n_rot;
                const float c = tb[2 * i], s = tb[2 * i + 1];
                const float x0 = ys[i], x1 = ys[i + half];
                const float p1 = x1 * s, p2 = x1 * c;
                const float lo = sycl::fma(x0, c, -p1), hi = sycl::fma(x0, s, p2);
                po[i] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(lo));
                po[i + half] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(hi));
            } else if (i >= n_rot) {
                po[i] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(ys[i]));
            }
        });
    });
}

} // namespace

// =============================================================================================================================
extern "C" {

int sk_rmsnorm_variants(void) { return N_RMS; }
const char *sk_rmsnorm_variant_name(int v) {
    if (v < 0 || v >= N_RMS) die("sycl kernels: rmsnorm layout %d of %d", v, N_RMS);
    return rms_variants[v].name;
}
int sk_rmsnorm_default(void) { return 0; }

void sk_rmsnorm_variant(int v, const sk_rms *p) {
    sk_enter("sk_rmsnorm_variant");
    if (v < 0 || v >= N_RMS) die("sycl kernels: rmsnorm layout %d of %d", v, N_RMS);
    const RmsArgs a = rms_args(p);
    if (a.rows == 0) return;
    if (rms_variants[v].vec && !rms_can_vec(a)) v = 0;
    rms_guard(a);
    rms_variants[v].fn(a);
}

void sk_rmsnorm(const sk_rms *p) {
    sk_enter("sk_rmsnorm");
    const RmsArgs a = rms_args(p);
    if (a.rows == 0) return;
    int v = rms_pick(a);
    if (rms_variants[v].vec && !rms_can_vec(a)) v = 0;
    rms_guard(a);
    rms_variants[v].fn(a);
}

// The kernel sk_rmsnorm_quant launches, from the one rule here (tests call it and read sk_rmsnorm_quant_last): Q8_0 rows of 128 values with no residual add, x == the row
// stride, all pointers 16-byte aligned (the DeltaNet gated norm, in place): rms_row128_q8; other Q8_0 rows of up to 256 values: rms_wg<16>; longer Q8_0 rows: 256 threads;
// Q8_K rows: 256 threads.
int sk_rmsnorm_quant_pick(uint32_t wtype, const sk_rms *p, const int8_t *q, const float *d) {
    const RmsArgs a = rms_args(p);
    if (is_q80_wtype(wtype) && a.n == 128 && a.x_outer == 128 && !a.add && rms_can_vec(a) && aligned16(q) && aligned16(d)) return SK_RMSQ_ROW128;
    if (is_q80_wtype(wtype)) return a.n <= 256 ? SK_RMSQ_WG16 : SK_RMSQ_WG256;
    return SK_RMSQ_WG256_K;
}

int sk_rmsnorm_quant_last(void) { return rmsq_last; }

void sk_rmsnorm_quant(uint32_t wtype, const sk_rms *p, int8_t *q, float *d) {
    sk_enter("sk_rmsnorm_quant");
    RmsArgs a = rms_args(p);
    a.q = q;
    a.dq = d;
    const int qk = is_q80_wtype(wtype) ? 32 : 256;
    if (a.rows == 0) return;
    if (a.n % qk != 0 || a.n > 2048 || a.inner != 1 || a.y_outer != a.n) die("sycl kernels: rmsnorm_quant of rows of %u values (y_outer %u, inner %u)", a.n, a.y_outer, a.inner);
    const int kind = sk_rmsnorm_quant_pick(wtype, p, q, d);
    sk_guard("q", q, 1);
    sk_guard("d", d, 1);
    rms_guard(a);
    switch (kind) {
        case SK_RMSQ_ROW128: rms_row128_q8(a); break;
        case SK_RMSQ_WG16: rms_wg<16, 1, true, 32, 16>(a); break;
        case SK_RMSQ_WG256: rms_wg<256, 1, true, 32>(a); break;
        default: rms_wg<256, 1, true, 256>(a); break;
    }
}

int sk_ew_variants(void) { return 2; }
const char *sk_ew_variant_name(int v) {
    if (v < 0 || v >= 2) die("sycl kernels: ew layout %d of 2", v);
    return ew_names[v];
}
void sk_ew_variant(int v, int op, const float *x, float *y, const float *b, const float *c, size_t n, int d) {
    sk_enter("sk_ew_variant");
    if (v < 0 || v >= 2 || op < 0 || op > 4) die("sycl kernels: ew layout %d op %d", v, op);
    if (n == 0) return;
    if (v == 1 && (!aligned16(x) || !aligned16(y))) v = 0;
    if ((op == 0 || op == 3) && d <= 0) die("sycl kernels: ew op %d with d %d", op, d);
    sk_guard("x", x, n * 4);
    sk_guard("y", y, n * 4);
    if (op == 0) sk_guard("b", b, n * 8);
    if (op == 1) sk_guard("b", b, n * 4);
    if (op == 3) sk_guard("b", b, static_cast<size_t>(d) * 4), sk_guard("c", c, static_cast<size_t>(d) * 4);
    ew_fns[v][op](x, y, b, c, n, static_cast<uint32_t>(d > 0 ? d : 1));
}
void sk_ew(int op, const float *x, float *y, const float *b, const float *c, size_t n, int d) {
    sk_enter("sk_ew"); sk_ew_variant(1, op, x, y, b, c, n, d); }

void sk_test_spin(int *word, int iters) {
    sk_enter("sk_test_spin");
    Q().single_task([=]() {
        volatile int *w = word;
        unsigned x = 0; // unsigned: the sum wraps, which is defined
        for (int i = 0; i < iters; i++) x += (unsigned)*w + (unsigned)i;
        if (x == 12345678u) *word = (int)x;
    });
}
void sk_ew_ssm_gate(float *beta, const float *alpha, float *gamma, const float *dt, const float *a, float *z, size_t n_vh, int V, size_t n_z, int z_sigmoid) {
    sk_enter("sk_ew_ssm");
    if (n_vh + n_z == 0) return;
    if (n_vh) {
        sk_guard("beta", beta, n_vh * 4);
        sk_guard("alpha", alpha, n_vh * 4);
        sk_guard("gamma", gamma, n_vh * 4);
        sk_guard("dt", dt, static_cast<size_t>(V) * 4);
        sk_guard("a", a, static_cast<size_t>(V) * 4);
    }
    if (n_z) sk_guard("z", z, n_z * 4);
    ew_ssm_launch(beta, alpha, gamma, dt, a, z, n_vh, static_cast<uint32_t>(V), n_z, z_sigmoid != 0);
}
void sk_ew_ssm(float *beta, const float *alpha, float *gamma, const float *dt, const float *a, float *z, size_t n_vh, int V, size_t n_z) {
    sk_ew_ssm_gate(beta, alpha, gamma, dt, a, z, n_vh, V, n_z, 0);
}

void sk_ew_quant(int op, uint32_t wtype, const float *x, const float *b, int8_t *q, float *d, size_t n, int dd) {
    sk_enter("sk_ew_quant");
    const int qk = is_q80_wtype(wtype) ? 32 : 256;
    if (n % qk != 0 || (op != 0 && op != 1) || (op == 0 && dd <= 0)) die("sycl kernels: ew_quant op %d of %zu values", op, n);
    if (n) {
        sk_guard("x", x, n * 4);
        sk_guard("b", b, op == 0 ? n * 8 : n * 4);
        sk_guard("q", q, n);
        sk_guard("d", d, n / qk * 4);
    }
    const uint32_t du = static_cast<uint32_t>(dd > 0 ? dd : 1);
    if (op == 0) {
        if (qk == 32) ew_quant_launch<0, 32>(x, b, q, d, n, du);
        else ew_quant_launch<0, 256>(x, b, q, d, n, du);
    } else {
        if (qk == 32) ew_quant_launch<1, 32>(x, b, q, d, n, du);
        else ew_quant_launch<1, 256>(x, b, q, d, n, du);
    }
}

int sk_conv_variants(void) { return N_CONV; }
const char *sk_conv_variant_name(int v) {
    if (v < 0 || v >= N_CONV) die("sycl kernels: conv layout %d of %d", v, N_CONV);
    return conv_names[v];
}
void sk_conv_variant(int v, const float *qkv, float *state, const float *w, float *out, int n, int channels, int K, int l2_heads, int S, float l2_eps, float l2_post) {
    sk_enter("sk_conv_variant");
    if (v < 0 || v >= N_CONV || K < 2 || K > 8 || n < 0) die("sycl kernels: conv layout %d, K %d, n %d", v, K, n);
    if (n == 0) return;
    const bool tile_ok = K == 4 && S == 128 && channels % 128 == 0 && l2_heads * S <= channels;
    if (v > 0 && !tile_ok) v = 0;
    {
        const size_t ch = static_cast<size_t>(channels), values = static_cast<size_t>(n) * ch;
        sk_guard("qkv", qkv, values * 4);
        sk_guard("state", state, ch * (K - 1) * 4);
        sk_guard("w", w, ch * K * 4);
        sk_guard("out", out, values * 4);
    }
    if (v == 0) {
        conv_plain(qkv, state, w, out, n, channels, K);
        if (l2_heads > 0) {
            sk_rms r = {};
            r.x = out; r.y = out; r.n = S; r.inner = l2_heads; r.x_outer = channels; r.x_inner = S; r.y_outer = channels; r.y_inner = S; r.rows = n * l2_heads;
            r.eps = l2_eps; r.post = l2_post;
            sk_rmsnorm(&r);
        }
    } else if (v == 1) {
        conv_tile<8, true>(qkv, state, w, out, n, channels, l2_heads, l2_eps, l2_post);
    } else {
        conv_tile<32, true>(qkv, state, w, out, n, channels, l2_heads, l2_eps, l2_post);
    }
    conv_state_update(qkv, state, n, channels, K);
}
void sk_conv(const float *qkv, float *state, const float *w, float *out, int n, int channels, int K, int l2_heads, int S, float l2_eps, float l2_post) {
    sk_enter("sk_conv");
    sk_conv_variant(1, qkv, state, w, out, n, channels, K, l2_heads, S, l2_eps, l2_post);
}

int sk_gdn_variants(void) { return N_GDN; }
const char *sk_gdn_variant_name(int v) {
    if (v < 0 || v >= N_GDN) die("sycl kernels: gdn layout %d of %d", v, N_GDN);
    return gdn_variants[v].name;
}
void sk_gdn_variant(int v, float *state, const float *conv, const float *gamma, const float *beta, float *out, int n, int groups, int heads, int channels) {
    sk_enter("sk_gdn_variant");
    if (v < 0 || v >= N_GDN || n < 0) die("sycl kernels: gdn layout %d, n %d", v, n);
    if (n == 0) return;
    if (reinterpret_cast<uintptr_t>(state) % 16 != 0 || channels % 4 != 0 || reinterpret_cast<uintptr_t>(conv) % 16 != 0) die("sycl kernels: gdn state or conv not 16-byte aligned");
    sk_guard("state", state, static_cast<size_t>(heads) * 128 * 128 * 4);
    sk_guard("conv", conv, static_cast<size_t>(n) * channels * 4);
    sk_guard("gamma", gamma, static_cast<size_t>(n) * heads * 4);
    sk_guard("beta", beta, static_cast<size_t>(n) * heads * 4);
    sk_guard("out", out, static_cast<size_t>(n) * heads * 128 * 4);
    GdnArgs a = {state, conv, gamma, beta, out, static_cast<uint32_t>(n), static_cast<uint32_t>(groups), static_cast<uint32_t>(heads), static_cast<uint32_t>(channels), 0.0f};
    a.scale = 1.0f / sqrtf(128.0f);
    gdn_variants[v].fn(a);
}
void sk_gdn(float *state, const float *conv, const float *gamma, const float *beta, float *out, int n, int groups, int heads, int channels) {
    sk_enter("sk_gdn");
    sk_gdn_variant(GDN_DEFAULT, state, conv, gamma, beta, out, n, groups, heads, channels);
}
// The default layout (sg16 4 rows x4 contiguous, the same arithmetic) that also stores the rollback points; snap holds n_keep states of heads * 128 * 128 floats.
void sk_gdn_snap(float *state, const float *conv, const float *gamma, const float *beta, float *out, int n, int groups, int heads, int channels, float *snap, int n_keep) {
    sk_enter("sk_gdn_snap");
    static_assert(GDN_DEFAULT == 3);
    if (n < 0 || n_keep < 0 || (n_keep > 0 && !snap)) die("sycl kernels: gdn snap n %d keep %d", n, n_keep);
    if (n == 0) return;
    if (n_keep == 0) { sk_gdn(state, conv, gamma, beta, out, n, groups, heads, channels); return; }
    if (reinterpret_cast<uintptr_t>(state) % 16 != 0 || reinterpret_cast<uintptr_t>(snap) % 16 != 0 || channels % 4 != 0 || reinterpret_cast<uintptr_t>(conv) % 16 != 0) die("sycl kernels: gdn state, snap or conv not 16-byte aligned");
    sk_guard("state", state, static_cast<size_t>(heads) * 128 * 128 * 4);
    sk_guard("conv", conv, static_cast<size_t>(n) * channels * 4);
    sk_guard("gamma", gamma, static_cast<size_t>(n) * heads * 4);
    sk_guard("beta", beta, static_cast<size_t>(n) * heads * 4);
    sk_guard("out", out, static_cast<size_t>(n) * heads * 128 * 4);
    sk_guard("snap", snap, static_cast<size_t>(n_keep) * heads * 128 * 128 * 4);
    GdnArgs a = {state, conv, gamma, beta, out, static_cast<uint32_t>(n), static_cast<uint32_t>(groups), static_cast<uint32_t>(heads), static_cast<uint32_t>(channels), 0.0f, snap, static_cast<uint32_t>(n_keep)};
    a.scale = 1.0f / sqrtf(128.0f);
    gdn_sg<4, 4, true, false, false, true>(a);
}

// Rollback points of the conv state (Y5e): snap[k - 1] (k = 1..n_keep) is the state after undoing k tokens: the K - 1 columns n - k.. of [old state | this batch's qkv]
// of every channel (the loop in attn_linear, src/model.c). Run before sk_conv, which updates the state.
void sk_conv_snap(const float *qkv, const float *state, float *snap, int n, int channels, int K, int n_keep) {
    sk_enter("sk_conv_snap");
    if (n <= 0 || n_keep <= 0) return;
    if (K < 2 || K > 8 || n_keep > n) die("sycl kernels: conv snap n %d keep %d K %d", n, n_keep, K);
    sk_guard("qkv", qkv, static_cast<size_t>(n) * channels * 4);
    sk_guard("state", state, static_cast<size_t>(channels) * (K - 1) * 4);
    sk_guard("snap", snap, static_cast<size_t>(n_keep) * channels * (K - 1) * 4);
    const uint32_t Ku = static_cast<uint32_t>(K), nu = static_cast<uint32_t>(n), ch_n = static_cast<uint32_t>(channels);
    const size_t total = static_cast<size_t>(n_keep) * ch_n, groups = (total + 255) / 256;
    Q().parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t g = it.get_global_linear_id();
        if (g >= total) return;
        const uint32_t k = static_cast<uint32_t>(g / ch_n) + 1, ch = static_cast<uint32_t>(g % ch_n);
        float *dst = snap + (static_cast<size_t>(k - 1) * ch_n + ch) * (Ku - 1);
        for (uint32_t i = 0; i + 1 < Ku; i++) {
            const uint32_t col = nu - k + i;
            dst[i] = col < Ku - 1 ? state[static_cast<size_t>(ch) * (Ku - 1) + col] : qkv[static_cast<size_t>(col - (Ku - 1)) * ch_n + ch];
        }
    });
}

int sk_rope_variants(void) { return 2; }
const char *sk_rope_variant_name(int v) {
    if (v < 0 || v >= 2) die("sycl kernels: rope layout %d of 2", v);
    return rope_names[v];
}
void sk_rope_variant(int v, float *q, float *k, const float *vv, const float *rope, uint16_t *kv_k, uint16_t *kv_v, int n, int heads, int kv_heads, int dim, int n_rot, int n_ctx, int pos0) {
    sk_enter("sk_rope_variant");
    if (v < 0 || v >= 2 || n < 0 || dim % 32 != 0 || n_rot % 2 != 0 || n_rot > dim) die("sycl kernels: rope layout %d, dim %d, n_rot %d", v, dim, n_rot);
    if (n == 0) return;
    {
        const size_t t = static_cast<size_t>(n), kv = static_cast<size_t>(kv_heads) * n_ctx * dim * 2;
        sk_guard("q", q, t * heads * dim * 4);
        sk_guard("k", k, t * kv_heads * dim * 4);
        sk_guard("v", vv, t * kv_heads * dim * 4);
        if (n_rot) sk_guard("rope", rope, t * n_rot * 4);
        sk_guard("kv_k", kv_k, kv);
        sk_guard("kv_v", kv_v, kv);
    }
    RopeArgs a = {q, k, vv, rope, kv_k, kv_v, static_cast<uint32_t>(n), static_cast<uint32_t>(heads), static_cast<uint32_t>(kv_heads), static_cast<uint32_t>(dim), static_cast<uint32_t>(n_rot),
                  static_cast<uint32_t>(n_ctx), static_cast<uint32_t>(pos0)};
    if (v == 0) rope_wg(a);
    else rope_flat(a);
}
void sk_rope(float *q, float *k, const float *vv, const float *rope, uint16_t *kv_k, uint16_t *kv_v, int n, int heads, int kv_heads, int dim, int n_rot, int n_ctx, int pos0) {
    sk_enter("sk_rope");
    sk_rope_variant(1, q, k, vv, rope, kv_k, kv_v, n, heads, kv_heads, dim, n_rot, n_ctx, pos0);
}

int sk_route_variants(void) { return 2; }
const char *sk_route_variant_name(int v) {
    if (v < 0 || v >= 2) die("sycl kernels: route layout %d of 2", v);
    return route_names[v];
}
void sk_route_variant(int v, const float *logits, uint32_t *ids, float *weights, int n, int n_expert) {
    sk_enter("sk_route_variant");
    if (v < 0 || v >= 2 || n_expert < 8 || n_expert > 256 || n < 0) die("sycl kernels: route layout %d, %d experts", v, n_expert);
    if (n == 0) return;
    sk_guard("logits", logits, static_cast<size_t>(n) * n_expert * 4);
    sk_guard("ids", ids, static_cast<size_t>(n) * 8 * 4);
    sk_guard("weights", weights, static_cast<size_t>(n) * 8 * 4);
    if (v == 0) route_wg(logits, ids, weights, n, n_expert);
    else route_sg(logits, ids, weights, n, n_expert);
}
void sk_route(const float *logits, uint32_t *ids, float *weights, int n, int n_expert) {
    sk_enter("sk_route"); sk_route_variant(1, logits, ids, weights, n, n_expert); }

int sk_combine_variants(void) { return 2; }
const char *sk_combine_variant_name(int v) {
    if (v < 0 || v >= 2) die("sycl kernels: combine layout %d of 2", v);
    return combine_names[v];
}
void sk_combine_variant(int v, const float *down, const float *weights, const float *shared_down, const float *shared_gate, const float *sa, float *out, int n_tok, int D) {
    sk_enter("sk_combine_variant");
    if (v < 0 || v >= 2 || n_tok < 0) die("sycl kernels: combine layout %d", v);
    if (n_tok == 0) return;
    {
        const size_t values = static_cast<size_t>(n_tok) * D * 4;
        sk_guard("down", down, values * 8);
        sk_guard("weights", weights, static_cast<size_t>(n_tok) * 8 * 4);
        sk_guard("shared_down", shared_down, values);
        sk_guard("shared_gate", shared_gate, static_cast<size_t>(n_tok) * 4);
        if (sa) sk_guard("sa", sa, values);
        sk_guard("out", out, values);
    }
    if (v == 1 && (D % 4 != 0 || !aligned16(down) || !aligned16(shared_down) || !aligned16(sa) || !aligned16(out))) v = 0;
    if (v == 0) combine_launch<1>(down, weights, shared_down, shared_gate, sa, out, n_tok, D);
    else combine_launch<4>(down, weights, shared_down, shared_gate, sa, out, n_tok, D);
}
void sk_combine(const float *down, const float *weights, const float *shared_down, const float *shared_gate, const float *sa, float *out, int n_tok, int D) {
    sk_enter("sk_combine");
    sk_combine_variant(1, down, weights, shared_down, shared_gate, sa, out, n_tok, D);
}

void sk_hc_norm(const float *x, float *y, const float *w, int n, int hc, int D, float eps) {
    for (int s = 0; s < hc; s++) { // the norm reduces over one stream and the weight is the stream's own
        sk_rms p = {};
        p.x = x + static_cast<size_t>(s) * D;
        p.y = y + static_cast<size_t>(s) * D;
        p.w = w + static_cast<size_t>(s) * D;
        p.n = D;
        p.x_outer = p.y_outer = hc * D;
        p.rows = n;
        p.eps = eps;
        sk_rmsnorm(&p);
    }
}

// Q4.10h-a: the same norm in ONE launch for all hc streams (row r = token * hc + stream, its weight w + stream * D), and with the quantization of the rows fused (the
// Q8_0 or Q8_K form of the matrix that reads them: wtype T_Q8_0 or another quantized type), and the combine in front of it.
static RmsArgs hc_rms_args(const float *x, float *y, const float *w, int n, int hc, int D, float eps) {
    RmsArgs a = {};
    a.x = x;
    a.y = y;
    a.w = w;
    a.n = static_cast<uint32_t>(D);
    a.inner = 1;
    a.x_outer = a.y_outer = static_cast<uint32_t>(D);
    a.rows = static_cast<uint32_t>(n) * static_cast<uint32_t>(hc);
    a.eps = eps;
    a.post = 1.0f;
    a.hc = static_cast<uint32_t>(hc);
    return a;
}

void sk_hc_norm_one(const float *x, float *y, const float *w, int n, int hc, int D, float eps) {
    sk_enter("sk_hc_norm_one");
    if (n <= 0) return;
    const RmsArgs a = hc_rms_args(x, y, w, n, hc, D, eps);
    rms_guard(a);
    if (rms_can_vec(a) && D % 4 == 0) rms_wg<128, 4, true, 0, 0, 1>(a);
    else rms_wg<256, 1, true, 0, 0, 1>(a);
}

static void hc_quant_check(uint32_t wtype, int D) {
    const int qk = is_q80_wtype(wtype) ? 32 : 256;
    if (D % qk != 0 || D > 2048) die("sycl kernels: the hc norm with quantization takes rows of up to 2048 values in blocks of %d (%d)", qk, D);
}

void sk_hc_norm_quant(uint32_t wtype, const float *x, float *y, const float *w, int n, int hc, int D, float eps, int8_t *q, float *d) {
    sk_enter("sk_hc_norm_quant");
    hc_quant_check(wtype, D);
    if (n <= 0) return;
    RmsArgs a = hc_rms_args(x, y, w, n, hc, D, eps);
    a.q = q;
    a.dq = d;
    sk_guard("q", q, 1);
    sk_guard("d", d, 1);
    rms_guard(a);
    if (is_q80_wtype(wtype)) rms_wg<256, 1, true, 32, 0, 1>(a);
    else rms_wg<256, 1, true, 256, 0, 1>(a);
}

void sk_hc_norm_quant_sc(uint32_t wtype, const float *x, const float *w, int n, int hc, int D, float eps, int8_t *q, float *d, float *sc) {
    sk_enter("sk_hc_norm_quant_sc");
    hc_quant_check(wtype, D);
    if (n <= 0) return;
    RmsArgs a = hc_rms_args(x, nullptr, w, n, hc, D, eps);
    a.q = q;
    a.dq = d;
    a.sc = sc;
    const int qk = is_q80_wtype(wtype) ? 32 : 256;
    sk_guard("x", a.x, static_cast<size_t>(a.rows) * a.n * 4);
    sk_guard("w", a.w, static_cast<size_t>(a.hc) * a.n * 4);
    sk_guard("q", q, static_cast<size_t>(a.rows) * a.n);
    sk_guard("d", d, static_cast<size_t>(a.rows) * a.n / qk * 4);
    sk_guard("sc", sc, static_cast<size_t>(a.rows) * 4);
    if (is_q80_wtype(wtype) && aligned16(a.x) && D % 4 == 0) rms_wg<256, 4, true, 32, 0, 1, false>(a);
    else if (is_q80_wtype(wtype)) rms_wg<256, 1, true, 32, 0, 1, false>(a);
    else rms_wg<256, 1, true, 256, 0, 1, false>(a);
}

void sk_hc_combine_norm(uint32_t wtype, float *res, const float *block, const float *inject, float *y, const float *w, int n, int crop, int hc, int D, float eps, int8_t *q, float *d) {
    sk_enter("sk_hc_combine_norm");
    if (crop < 0 || crop > n) die("sycl kernels: the combine and norm with %d rows and a crop of %d", n, crop);
    if (wtype) hc_quant_check(wtype, D);
    if (crop > 0) {
        const size_t rows = static_cast<size_t>(crop) * hc;
        sk_guard("res", res, rows * D * 4);
        sk_guard("block", block, static_cast<size_t>(crop) * D * 4);
        sk_guard("inject", inject, rows * 4);
    }
    if (crop > 0) hc_combine_launch(res, block, inject, static_cast<size_t>(crop), static_cast<uint32_t>(hc), static_cast<uint32_t>(D)); // rows before the crop: combined only
    const int m = n - crop;
    if (m <= 0) return;
    float *r = res + static_cast<size_t>(crop) * hc * D;
    RmsArgs a = hc_rms_args(r, y, w, m, hc, D, eps);
    a.x_w = r;
    a.cb = block + static_cast<size_t>(crop) * D;
    a.ci = inject + static_cast<size_t>(crop) * hc;
    a.q = q;
    a.dq = d;
    if (wtype) sk_guard("q", q, 1), sk_guard("d", d, 1);
    rms_guard(a);
    if (is_q80_wtype(wtype)) rms_wg<256, 1, true, 32, 0, 2>(a);
    else if (wtype) rms_wg<256, 1, true, 256, 0, 2>(a);
    else if (rms_can_vec(a) && aligned16(a.cb) && D % 4 == 0) rms_wg<128, 4, true, 0, 0, 2>(a);
    else rms_wg<256, 1, true, 0, 0, 2>(a);
}

void sk_hc_combine_norm_sc(uint32_t wtype, float *res, const float *block, const float *inject, const float *w, int n, int crop, int hc, int D, float eps, int8_t *q, float *d, float *sc) {
    sk_enter("sk_hc_combine_norm_sc");
    if (crop < 0 || crop > n) die("sycl kernels: the combine and norm with %d rows and a crop of %d", n, crop);
    hc_quant_check(wtype, D);
    if (crop > 0) {
        const size_t rows = static_cast<size_t>(crop) * hc;
        sk_guard("res", res, rows * D * 4);
        sk_guard("block", block, static_cast<size_t>(crop) * D * 4);
        sk_guard("inject", inject, rows * 4);
        hc_combine_launch(res, block, inject, static_cast<size_t>(crop), static_cast<uint32_t>(hc), static_cast<uint32_t>(D));
    }
    const int m = n - crop;
    if (m <= 0) return;
    float *r = res + static_cast<size_t>(crop) * hc * D;
    RmsArgs a = hc_rms_args(r, nullptr, w, m, hc, D, eps);
    a.x_w = r;
    a.cb = block + static_cast<size_t>(crop) * D;
    a.ci = inject + static_cast<size_t>(crop) * hc;
    a.q = q;
    a.dq = d;
    a.sc = sc;
    const int qk = is_q80_wtype(wtype) ? 32 : 256;
    sk_guard("x", a.x, static_cast<size_t>(a.rows) * a.n * 4);
    sk_guard("w", a.w, static_cast<size_t>(a.hc) * a.n * 4);
    sk_guard("cb", a.cb, static_cast<size_t>(m) * D * 4);
    sk_guard("ci", a.ci, static_cast<size_t>(a.rows) * 4);
    sk_guard("q", q, static_cast<size_t>(a.rows) * a.n);
    sk_guard("d", d, static_cast<size_t>(a.rows) * a.n / qk * 4);
    sk_guard("sc", sc, static_cast<size_t>(a.rows) * 4);
    if (is_q80_wtype(wtype) && aligned16(a.x) && aligned16(a.cb) && D % 4 == 0) rms_wg<256, 4, true, 32, 0, 2, false>(a);
    else if (is_q80_wtype(wtype)) rms_wg<256, 1, true, 32, 0, 2, false>(a);
    else rms_wg<256, 1, true, 256, 0, 2, false>(a);
}

void sk_hc_split(const float *rows, float *lo, float *inject, int n, int R, int n_inject, int hc) {
    sk_enter("sk_hc_split");
    if (n_inject && !inject) die("sycl kernels: sk_hc_split with %d inject rows needs inject", n_inject);
    if (n > 0) {
        sk_guard("rows", rows, static_cast<size_t>(n) * (R + n_inject) * 4);
        sk_guard("lo", lo, static_cast<size_t>(n) * R * 4);
        if (n_inject) sk_guard("inject", inject, static_cast<size_t>(n) * n_inject * 4);
    }
    hc_split_launch(rows, lo, inject, static_cast<size_t>(n), static_cast<uint32_t>(R), static_cast<uint32_t>(n_inject), 1.0f / static_cast<float>(hc));
}

void sk_hc_gate_mix(const float *xn, const float *gate, float *mixed, int n, int hc, int D) {
    sk_enter("sk_hc_gate_mix");
    if (n > 0) {
        const size_t mixed_bytes = static_cast<size_t>(n) * D * 4;
        sk_guard("xn", xn, mixed_bytes * hc);
        sk_guard("gate", gate, mixed_bytes * hc);
        sk_guard("mixed", mixed, mixed_bytes);
    }
    hc_gate_mix_launch(xn, gate, mixed, static_cast<size_t>(n), static_cast<uint32_t>(hc), static_cast<uint32_t>(D));
}

void sk_hc_gate_mix_res(const float *res, const float *w, const float *sc, const float *gate, float *mixed, int n, int hc, int D) {
    sk_enter("sk_hc_gate_mix_res");
    if (n > 0) {
        const size_t mixed_bytes = static_cast<size_t>(n) * D * 4;
        sk_guard("res", res, mixed_bytes * hc);
        sk_guard("w", w, static_cast<size_t>(hc) * D * 4);
        sk_guard("sc", sc, static_cast<size_t>(n) * hc * 4);
        sk_guard("gate", gate, mixed_bytes * hc);
        sk_guard("mixed", mixed, mixed_bytes);
    }
    hc_gate_mix_res_launch(res, w, sc, gate, mixed, static_cast<size_t>(n), static_cast<uint32_t>(hc), static_cast<uint32_t>(D));
}

void sk_hc_combine(float *res, const float *block, const float *inject, int n, int hc, int D) {
    sk_enter("sk_hc_combine");
    if (n > 0) {
        const size_t rows = static_cast<size_t>(n) * hc;
        sk_guard("res", res, rows * D * 4);
        sk_guard("block", block, static_cast<size_t>(n) * D * 4);
        sk_guard("inject", inject, rows * 4);
    }
    hc_combine_launch(res, block, inject, static_cast<size_t>(n), static_cast<uint32_t>(hc), static_cast<uint32_t>(D));
}

void sk_ple_gate(const float *key, const float *res, const float *value, const float *wk, const float *wq, const float *wc, float *z, float *out, int n, int hc, int D, float eps) {
    sk_enter("sk_ple_gate");
    if (D % 256 != 0 || D > 2048 || D < 256) die("sycl kernels: the n-gram gate kernel takes rows of 256 to 2048 values in steps of 256 (%d)", D);
    if (n <= 0) return;
    {
        const size_t row = static_cast<size_t>(D) * 4, rows = static_cast<size_t>(n) * hc;
        sk_guard("key", key, rows * row);
        sk_guard("res", res, rows * row);
        sk_guard("value", value, static_cast<size_t>(n) * row);
        sk_guard("wk", wk, static_cast<size_t>(hc) * row);
        sk_guard("wq", wq, static_cast<size_t>(hc) * row);
        sk_guard("wc", wc, static_cast<size_t>(hc) * row);
        sk_guard("z", z, rows * 4);
        sk_guard("out", out, rows * row);
    }
    ple_gate_launch(key, res, value, wk, wq, wc, z, out, static_cast<size_t>(n), static_cast<uint32_t>(hc), static_cast<uint32_t>(D), eps);
}

void sk_ple_conv(float *res, const float *norm, const float *value, const float *z, float *hist, const float *w, int n, int hc, int D, int K, int dil, int H, int bf16) {
    sk_enter("sk_ple_conv");
    sk_ple_conv_snap(res, norm, value, z, hist, w, n, hc, D, K, dil, H, bf16, nullptr, 0);
}

void sk_ple_conv_snap(float *res, const float *norm, const float *value, const float *z, float *hist, const float *w, int n, int hc, int D, int K, int dil, int H, int bf16, float *snap, int n_keep) {
    sk_enter("sk_ple_conv_snap");
    if (n_keep < 0 || n_keep > n || (n_keep > 0 && !snap)) die("sycl kernels: the n-gram conv keeps %d rollback points of a batch of %d", n_keep, n);
    if (K < 1 || dil < 1 || H != (K - 1) * dil) die("sycl kernels: the n-gram conv has %d taps, dilation %d and a history of %d (expected %d)", K, dil, H, (K - 1) * dil);
    if (n <= 0) return;
    {
        const size_t ch = static_cast<size_t>(hc) * D, t = static_cast<size_t>(n);
        sk_guard("res", res, t * ch * 4);
        sk_guard("norm", norm, t * ch * 4);
        sk_guard("value", value, t * D * 4);
        sk_guard("z", z, t * hc * 4);
        if (H) sk_guard("hist", hist, ch * H * 4);
        sk_guard("w", w, ch * K * 4);
        if (n_keep && H) sk_guard("snap", snap, static_cast<size_t>(n_keep) * ch * H * 4);
    }
    ple_conv_launch(res, norm, value, z, hist, w, static_cast<size_t>(n), static_cast<uint32_t>(hc), static_cast<uint32_t>(D), static_cast<uint32_t>(K), static_cast<uint32_t>(dil), static_cast<uint32_t>(H), bf16 != 0, snap, static_cast<uint32_t>(n_keep));
}

void sk_idx_keys(const float *x, const uint16_t *w, uint16_t *out, int n, int n_in, int D) {
    sk_enter("sk_idx_keys");
    if (n_in % 32 != 0 || n_in <= 0 || D <= 0) die("sycl kernels: the indexer keys take rows of a multiple of 32 values (%d) and %d outputs", n_in, D);
    if (n <= 0) return;
    sk_guard("x", x, static_cast<size_t>(n) * n_in * 4);
    sk_guard("w", w, static_cast<size_t>(D) * n_in * 2);
    sk_guard("out", out, static_cast<size_t>(n) * D * 2);
    idx_keys_launch(x, w, out, static_cast<size_t>(n), static_cast<uint32_t>(n_in), static_cast<uint32_t>(D));
}

void sk_idx_pool(const uint16_t *raw, uint16_t *pool, const float *wn, const float *rope, int b0, int nb, int D, int C, int n_rot, float eps) {
    sk_enter("sk_idx_pool");
    if (D <= 0 || D > 256 || C < 1 || n_rot < 0 || n_rot > D || n_rot % 2) die("sycl kernels: the indexer pool takes rows of up to 256 values (%d), %d cells a block and a rotation of %d", D, C, n_rot);
    if (nb <= 0) return;
    sk_guard("raw", raw, (static_cast<size_t>(b0) + nb) * C * D * 2);
    sk_guard("pool", pool, (static_cast<size_t>(b0) + nb) * D * 2);
    sk_guard("wn", wn, static_cast<size_t>(D) * 4);
    if (n_rot) sk_guard("rope", rope, static_cast<size_t>(nb) * n_rot * 4);
    idx_pool_launch(raw, pool, wn, rope, static_cast<uint32_t>(b0), static_cast<uint32_t>(nb), static_cast<uint32_t>(D), static_cast<uint32_t>(C), static_cast<uint32_t>(n_rot), eps);
}

void sk_exp_ports(int port, const float *x, float *y, size_t n) {
    sk_enter("sk_exp_ports");
    if (port < 0 || port > 2) die("sycl kernels: exp port %d", port);
    if (n == 0) return;
    const size_t groups = (n + 255) / 256;
    Q().parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_linear_id();
        if (i >= n) return;
        y[i] = port == 0 ? exp_poly(x[i]) : port == 1 ? exp_acc(x[i]) : sycl::log(x[i]);
    });
}

} // extern "C"

// ---- Q4.10k-d hook M1: the fused silu * up -> quantize -> pack of the routed experts' down input (sycl_pack.h, sk_ew_quant_pack) ---------------------------------------------------------
// One sub-group a (tile slot, column): the 16 sub-groups of a work-group are the 16 columns of one block of a tile, so the packed words of adjacent columns are adjacent in memory (pack_inputs'
// order). Each block of the column's row is computed as ew_quant_launch computes it (ew_one<1>, then quant32 / quant256: the same code, so q and d are equal), into local memory; q and dq go
// out as sk_ew_quant writes them, and the packed form as pack_inputs makes it (bp [blk][sub-block][8 words][16 members], dp, and for Q4_K / Q5_K xs). Columns past the tile's count in a live block
// are zeros, as in pack_inputs; blocks with no member are not written (the kernels never read them).
template <int QK, bool MIN>
static void ew_quant_pack_run(const float *x, const float *b, int8_t *q, float *dq, uint32_t n_in, const uint32_t *tiles, uint32_t n_tiles, const uint32_t *in_idx, uint32_t *bp, float *dp, int *xs) {
    const uint32_t subs = n_in / 32, nblk = n_in / QK;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<int8_t, 1> lq(16 * 256, h);
        sycl::local_accessor<float, 1> ld(16, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_tiles) * 4 * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id(), c = sg.get_group_linear_id();
            const uint32_t blk = static_cast<uint32_t>(it.get_group(0)), g = blk >> 2;
            const uint32_t m0 = tiles[4 * g + 1], count = tiles[4 * g + 2];
            if ((blk & 3u) * 16 >= count) return;
            const uint32_t col = (blk & 3u) * 16 + c;
            const size_t pb = static_cast<size_t>(blk) * subs; // the first sub-block of this block in bp / dp / xs
            if (col >= count) {
                for (uint32_t u = lane; u < subs * 8; u += 16) bp[(pb + u / 8) * 128 + (u % 8) * 16 + c] = 0;
                for (uint32_t s = lane; s < subs; s += 16) {
                    dp[(pb + s) * 16 + c] = 0.0f;
                    if constexpr (MIN) xs[(pb + s) * 16 + c] = 0;
                }
                return;
            }
            const size_t row = in_idx[m0 + col];
            int8_t *qs = lq.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(c) * 256;
            float *ds = ld.template get_multi_ptr<sycl::access::decorated::no>().get() + c;
            for (uint32_t j = 0; j < nblk; j++) {
                const size_t base = row * n_in + static_cast<size_t>(j) * QK;
                if constexpr (QK == 32) {
                    quant32(sg, lane, ew_one<1>(x, b, nullptr, base + lane, 1), ew_one<1>(x, b, nullptr, base + lane + 16, 1), qs, ds);
                } else {
                    float v[16];
                    for (int i = 0; i < 16; i++) v[i] = ew_one<1>(x, b, nullptr, base + lane + 16 * i, 1);
                    quant256(sg, lane, v, qs, ds);
                }
                sycl::group_barrier(sg);
                // q and dq as sk_ew_quant writes them
                for (uint32_t w = lane; w < QK / 4; w += 16) {
                    const uint32_t word = static_cast<uint32_t>(static_cast<uint8_t>(qs[4 * w])) | (static_cast<uint32_t>(static_cast<uint8_t>(qs[4 * w + 1])) << 8) |
                                          (static_cast<uint32_t>(static_cast<uint8_t>(qs[4 * w + 2])) << 16) | (static_cast<uint32_t>(static_cast<uint8_t>(qs[4 * w + 3])) << 24);
                    *reinterpret_cast<uint32_t *>(q + base + 4 * w) = word;
                }
                if (lane == 0) dq[row * nblk + j] = *ds;
                // the packed form: sub-block sb = j * (QK / 32) + s, word kg of its 32 bytes at [(pb + sb) * 128 + kg * 16 + c]
                constexpr uint32_t SPB = QK / 32;
                for (uint32_t u = lane; u < SPB * 8; u += 16) {
                    const uint32_t s = u / 8, kg = u % 8;
                    const uint32_t word = static_cast<uint32_t>(static_cast<uint8_t>(qs[s * 32 + 4 * kg])) | (static_cast<uint32_t>(static_cast<uint8_t>(qs[s * 32 + 4 * kg + 1])) << 8) |
                                          (static_cast<uint32_t>(static_cast<uint8_t>(qs[s * 32 + 4 * kg + 2])) << 16) | (static_cast<uint32_t>(static_cast<uint8_t>(qs[s * 32 + 4 * kg + 3])) << 24);
                    bp[(pb + j * SPB + s) * 128 + kg * 16 + c] = word;
                }
                if (lane < SPB) {
                    dp[(pb + j * SPB + lane) * 16 + c] = *ds;
                    if constexpr (MIN) {
                        int sum = 0;
                        for (int k = 0; k < 32; k++) sum += qs[lane * 32 + k];
                        xs[(pb + j * SPB + lane) * 16 + c] = sum;
                    }
                }
                sycl::group_barrier(sg); // qs and ds are rewritten by the next block
            }
        });
    });
}

void sk_ew_quant_pack_launch(uint32_t wtype, const float *x, const float *b, int8_t *q, float *dq, uint32_t n_in, const uint32_t *tiles, uint32_t n_tiles, const uint32_t *in_idx, uint32_t *bp,
                             float *dp, int *xs) {
    const uint32_t qk = is_q80_wtype(wtype) ? 32u : 256u;
    if (n_in % qk != 0 || n_tiles == 0) die("sycl kernels: ew_quant_pack of %u values, %u tiles", n_in, n_tiles);
    if (is_q80_wtype(wtype)) ew_quant_pack_run<32, false>(x, b, q, dq, n_in, tiles, n_tiles, in_idx, bp, dp, xs);
    else if (wtype == T_Q4_K || wtype == T_Q5_K) ew_quant_pack_run<256, true>(x, b, q, dq, n_in, tiles, n_tiles, in_idx, bp, dp, xs);
    else ew_quant_pack_run<256, false>(x, b, q, dq, n_in, tiles, n_tiles, in_idx, bp, dp, xs);
}
