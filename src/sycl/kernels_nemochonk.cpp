// SYCL kernels for NemoChonk (Mistral 5 Nano Preview): static 3-stream residual,
// LayerNorm, clamped ReLU^2, 512/top-10 sigmoid router, latent combine+norm,
// MTP eh_concat, and rectangular [h][v][d] 3-step GDP.
// Follows the exact device-math conventions of kernels_misc.cpp:
// IEEE division and sqrt (-fp-model=precise -foffload-fp32-prec-div -foffload-fp32-prec-sqrt),
// compensated float sums, exp_acc / exp_poly / silu_poly / sigmoid_acc, sub-group size 16.
#include "kernels_nemochonk.h"
#include "sycl_kernels.h"
#include "sycl_dev.hpp"

#include <cmath>
#include <cstdint>

extern "C" {
#include "gguf.h"
#include "sycl_guard.h"
#include "util.h"
}

namespace {

inline sycl::queue &Q() { return sk_queue(); }
inline float bits_f(uint32_t u) { return sycl::bit_cast<float>(u); }

// ---- exp ports (bit-identical to kernels_misc.cpp) -------------------------------------------------------------------------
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
    const float j = sycl::fma(sycl::fma(sycl::fma(bits_f(0x3c072010u), b, bits_f(0x3d2b9f17u)), u,
                                        sycl::fma(bits_f(0x3e2aaf33u), b, bits_f(0x3efffedbu))), u,
                              bits_f(0x3f7ffff6u) * b);
    if (!(sycl::fabs(n) > 126.0f)) return sycl::fma(j, k, k);
    const uint32_t g = n <= 0.0f ? 0x82000000u : 0u;
    const float s1 = bits_f(g + 0x7f000000u), s2 = bits_f(e - g);
    if (sycl::fabs(n) > 192.0f) return s1 * s1;
    return sycl::fma(s2, j, s2) * s1;
}

inline float silu_poly(float x) { return x / (1.0f + exp_poly(-x)); }
inline float sigmoid_acc(float x) { return 1.0f / (1.0f + exp_acc(-x)); }
inline float softplus_acc(float z) { return z > 20.0f ? z : sycl::log1p(exp_acc(z)); }
inline float relu_sqr_clamped(float x, float limit) {
    if (x <= 0.0f) return 0.0f;
    const float c = limit > 0.0f ? limit * sycl::tanh(x / limit) : x;
    return c * c;
}

// ---- compensated float sums ------------------------------------------------------------------------------------------------
struct FF { float hi, lo; };
inline FF ff_add_f(FF a, float v) {
    const float s = a.hi + v;
    const float bb = s - a.hi;
    return {s, a.lo + ((a.hi - (s - bb)) + (v - bb))};
}
inline FF ff_merge(FF a, FF b) {
    const float s = a.hi + b.hi;
    const float bb = s - a.hi;
    const float e = (a.hi - (s - bb)) + (b.hi - bb);
    const float t = e + (a.lo + b.lo);
    const float h = s + t;
    return {h, t - (h - s)};
}
inline float ff_val(FF a) { return a.hi + a.lo; }
inline FF sg_sum(sycl::sub_group sg, FF a) {
    for (int m = 8; m >= 1; m >>= 1) {
        const FF b = {sycl::permute_group_by_xor(sg, a.hi, m), sycl::permute_group_by_xor(sg, a.lo, m)};
        a = ff_merge(a, b);
    }
    return a;
}

// ---- quantization helpers (matching src/quant.c & kernels_misc.cpp bit-for-bit) --------------------------------------------
inline int wtype_qmode(uint32_t wtype) {
    if (wtype == 0 || wtype == T_F32 || wtype == T_BF16 || wtype == T_F16) return 0;
    if (wtype == T_Q8_0 || wtype == T_MXFP4) return 32;
    return 256;
}

inline void quant32_block(const float *rb, int8_t *q_out, float *d_out) {
    float vals[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) {
        vals[i] = rb[i];
        amax = sycl::fmax(amax, sycl::fabs(vals[i]));
    }
    const float mul = amax != 0.0f ? 127.0f / amax : 0.0f;
    for (int i = 0; i < 32; i++) {
        const float a0 = sycl::rint(vals[i] * mul);
        q_out[i] = static_cast<int8_t>(sycl::clamp(a0, -128.0f, 127.0f));
    }
    *d_out = static_cast<float>(static_cast<sycl::half>(amax / 127.0f));
}

inline void quant32_sg(sycl::sub_group sg, uint32_t lane, float v0, float v1, int8_t *qb, float *d) {
    const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
    const float mul = amax != 0.0f ? 127.0f / amax : 0.0f;
    const float a0 = sycl::rint(v0 * mul), a1 = sycl::rint(v1 * mul);
    qb[lane] = static_cast<int8_t>(sycl::clamp(a0, -128.0f, 127.0f));
    qb[lane + 16] = static_cast<int8_t>(sycl::clamp(a1, -128.0f, 127.0f));
    if (lane == 0) *d = static_cast<float>(static_cast<sycl::half>(amax / 127.0f));
}

// v[i] holds element (lane + 16 * i) of the 256-value block.
inline void quant256_sg(sycl::sub_group sg, uint32_t lane, const float (&v)[16], int8_t *qb, float *d) {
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
    float vi = 0.0f;
    for (uint32_t i = 0; i < 16; i++)
        if (idx % 16 == lane && idx / 16 == i) vi = v[i];
    vi = sycl::reduce_over_group(sg, (idx % 16 == lane) ? vi : 0.0f, sycl::plus<float>());
    const float iscale = -127.0f / vi;
    for (uint32_t i = 0; i < 16; i++) {
        const int qi = static_cast<int>(sycl::rint(iscale * v[i]));
        qb[lane + 16 * i] = static_cast<int8_t>(qi < 127 ? qi : 127);
    }
    if (lane == 0) *d = 1.0f / iscale;
}

template <int QK>
inline void rowbuf_quant(sycl::nd_item<1> it, uint32_t t, uint32_t r, uint32_t dim, const float *rowbuf, int8_t *q, float *dq) {
    constexpr int WG = 256;
    constexpr int NSG = WG / 16;
    if constexpr (QK == 32) {
        it.barrier(sycl::access::fence_space::local_space);
        const uint32_t nblk = dim / 32;
        const size_t qo = static_cast<size_t>(r) * dim;
        for (uint32_t blk = t; blk < nblk; blk += WG)
            quant32_block(rowbuf + blk * 33, q + qo + blk * 32, dq + static_cast<size_t>(r) * nblk + blk);
    } else if constexpr (QK == 256) {
        it.barrier(sycl::access::fence_space::local_space);
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
        const uint32_t nblk = dim / 256;
        const size_t qo = static_cast<size_t>(r) * dim;
        for (uint32_t blk = sgi; blk < nblk; blk += NSG) {
            const float *rb = rowbuf + blk * 256;
            float vv[16];
            for (int i = 0; i < 16; i++) vv[i] = rb[lane + 16 * i];
            quant256_sg(sg, lane, vv, q + qo + blk * 256, dq + static_cast<size_t>(r) * nblk + blk);
        }
    }
}

inline void check_quant_args(int qmode, int dim, const int8_t *q, const float *dq, const char *who) {
    if (qmode == 0) return;
    if (dim % qmode != 0) die("%s: dim %d not divisible by quant block %d", who, dim, qmode);
    if (!q || !dq) die("%s: null quant output buffer", who);
}

constexpr int NC_MAX_EMBD = 3072;

// ==== 1. sk_nc_hc_read_norm =================================================================================================
template <int QK>
void hc_read_norm_launch(const float *streams, const float *w_read, const float *w_norm, float *y, int8_t *q, float *dq,
                         int n, int E, float eps) {
    constexpr int WG = 256, NSG = WG / 16;
    constexpr size_t RB_LEN = QK == 32 ? (NC_MAX_EMBD + NC_MAX_EMBD / 32) : (QK == 256 ? NC_MAX_EMBD : 1);
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<FF, 1> red(sycl::range<1>(NSG), h);
        sycl::local_accessor<float, 1> rowbuf(sycl::range<1>(RB_LEN), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t t = static_cast<uint32_t>(it.get_local_linear_id()), r = static_cast<uint32_t>(it.get_group(0));
            const float *s0 = streams + static_cast<size_t>(r) * 3 * E;
            const float *s1 = s0 + E;
            const float *s2 = s1 + E;
            const float w0 = w_read[0], w1 = w_read[1], w2 = w_read[2];
            FF acc = {0.0f, 0.0f};
            for (uint32_t j = t; j < static_cast<uint32_t>(E); j += WG) {
                const float v = w0 * s0[j] + w1 * s1[j] + w2 * s2[j];
                acc = ff_add_f(acc, v * v);
            }
            acc = sg_sum(sg, acc);
            if (sg.get_local_linear_id() == 0) red[sg.get_group_linear_id()] = acc;
            it.barrier(sycl::access::fence_space::local_space);
            FF tot = red[0];
            for (int i = 1; i < NSG; i++) tot = ff_merge(tot, red[i]);
            const float inv = 1.0f / sycl::sqrt(ff_val(tot) / static_cast<float>(E) + eps);
            float *yo = y + static_cast<size_t>(r) * E;
            for (uint32_t j = t; j < static_cast<uint32_t>(E); j += WG) {
                const float v = (w0 * s0[j] + w1 * s1[j] + w2 * s2[j]) * inv * w_norm[j];
                yo[j] = v;
                if constexpr (QK == 32) rowbuf[j / 32 * 33 + j % 32] = v;
                else if constexpr (QK == 256) rowbuf[j] = v;
            }
            rowbuf_quant<QK>(it, t, r, static_cast<uint32_t>(E), &rowbuf[0], q, dq);
        });
    });
}

// ==== 3. sk_nc_layernorm ====================================================================================================
template <int QK>
void layernorm_launch(const float *x, const float *w, const float *b, float *y, int8_t *q, float *dq, int n, int dim, float eps) {
    constexpr int WG = 256, NSG = WG / 16;
    constexpr size_t RB_LEN = QK == 32 ? (NC_MAX_EMBD + NC_MAX_EMBD / 32) : NC_MAX_EMBD;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<FF, 1> red(sycl::range<1>(NSG), h);
        sycl::local_accessor<float, 1> rowbuf(sycl::range<1>(RB_LEN), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t t = static_cast<uint32_t>(it.get_local_linear_id()), r = static_cast<uint32_t>(it.get_group(0));
            const float *xr = x + static_cast<size_t>(r) * dim;
            float *yr = y + static_cast<size_t>(r) * dim;
            FF sum = {0.0f, 0.0f};
            for (uint32_t j = t; j < static_cast<uint32_t>(dim); j += WG) {
                const float v = xr[j];
                rowbuf[QK == 32 ? j / 32 * 33 + j % 32 : j] = v;
                sum = ff_add_f(sum, v);
            }
            sum = sg_sum(sg, sum);
            if (sg.get_local_linear_id() == 0) red[sg.get_group_linear_id()] = sum;
            it.barrier(sycl::access::fence_space::local_space);
            FF tot = red[0];
            for (int i = 1; i < NSG; i++) tot = ff_merge(tot, red[i]);
            const float mean = ff_val(tot) / static_cast<float>(dim);
            it.barrier(sycl::access::fence_space::local_space);
            FF var = {0.0f, 0.0f};
            for (uint32_t j = t; j < static_cast<uint32_t>(dim); j += WG) {
                const float d = rowbuf[QK == 32 ? j / 32 * 33 + j % 32 : j] - mean;
                var = ff_add_f(var, d * d);
            }
            var = sg_sum(sg, var);
            if (sg.get_local_linear_id() == 0) red[sg.get_group_linear_id()] = var;
            it.barrier(sycl::access::fence_space::local_space);
            FF vtot = red[0];
            for (int i = 1; i < NSG; i++) vtot = ff_merge(vtot, red[i]);
            const float inv = 1.0f / sycl::sqrt(ff_val(vtot) / static_cast<float>(dim) + eps);
            for (uint32_t j = t; j < static_cast<uint32_t>(dim); j += WG) {
                const uint32_t idx = QK == 32 ? j / 32 * 33 + j % 32 : j;
                const float v = (rowbuf[idx] - mean) * inv * w[j] + b[j];
                yr[j] = v;
                if constexpr (QK != 0) rowbuf[idx] = v;
            }
            rowbuf_quant<QK>(it, t, r, static_cast<uint32_t>(dim), &rowbuf[0], q, dq);
        });
    });
}

// ==== 6. sk_nc_combine_norm =================================================================================================
template <int QK>
void combine_norm_launch(const float *exp_out, const float *weights, const float *norm_w, float *y, int8_t *q, float *dq,
                         int n, int K, int d_lat, float eps) {
    constexpr int WG = 256, NSG = WG / 16;
    constexpr size_t RB_LEN = QK == 32 ? (NC_MAX_EMBD + NC_MAX_EMBD / 32) : NC_MAX_EMBD;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<FF, 1> red(sycl::range<1>(NSG), h);
        sycl::local_accessor<float, 1> rowbuf(sycl::range<1>(RB_LEN), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t t = static_cast<uint32_t>(it.get_local_linear_id()), r = static_cast<uint32_t>(it.get_group(0));
            const float *wr = weights + static_cast<size_t>(r) * K;
            const float *eb = exp_out + static_cast<size_t>(r) * K * d_lat;
            FF acc = {0.0f, 0.0f};
            for (uint32_t j = t; j < static_cast<uint32_t>(d_lat); j += WG) {
                float s = 0.0f;
                for (int k = 0; k < K; k++) s = sycl::fma(wr[k], eb[static_cast<size_t>(k) * d_lat + j], s);
                rowbuf[QK == 32 ? j / 32 * 33 + j % 32 : j] = s;
                acc = ff_add_f(acc, s * s);
            }
            acc = sg_sum(sg, acc);
            if (sg.get_local_linear_id() == 0) red[sg.get_group_linear_id()] = acc;
            it.barrier(sycl::access::fence_space::local_space);
            FF tot = red[0];
            for (int i = 1; i < NSG; i++) tot = ff_merge(tot, red[i]);
            const float inv = 1.0f / sycl::sqrt(ff_val(tot) / static_cast<float>(d_lat) + eps);
            float *yr = y + static_cast<size_t>(r) * d_lat;
            for (uint32_t j = t; j < static_cast<uint32_t>(d_lat); j += WG) {
                const uint32_t idx = QK == 32 ? j / 32 * 33 + j % 32 : j;
                const float v = rowbuf[idx] * inv * norm_w[j];
                yr[j] = v;
                if constexpr (QK != 0) rowbuf[idx] = v;
            }
            rowbuf_quant<QK>(it, t, r, static_cast<uint32_t>(d_lat), &rowbuf[0], q, dq);
        });
    });
}

// ==== 11. sk_nc_gdp_gate_norm ===============================================================================================
template <int QK>
void gdp_gate_norm_launch(const float *attn, const float *z, const float *ssm_norm, float *y, int8_t *q, float *dq,
                          int n, int h, int v, float eps) {
    constexpr int WG = 256, NSG = WG / 16;
    constexpr size_t RB_LEN = QK == 32 ? (NC_MAX_EMBD + NC_MAX_EMBD / 32) : (QK == 256 ? NC_MAX_EMBD : 1);
    const uint32_t hv = static_cast<uint32_t>(h * v);
    const uint32_t h_u = static_cast<uint32_t>(h), v_u = static_cast<uint32_t>(v);
    if constexpr (QK == 0) {
        // One sub-group per (token, head) — no SLM or work-group barriers needed.
        const size_t total_heads = static_cast<size_t>(n) * h_u;
        constexpr int RPW = 8;
        const size_t groups = (total_heads + RPW - 1) / RPW;
        Q().parallel_for(sycl::nd_range<1>(groups * RPW * 16, RPW * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id();
            const uint32_t th = static_cast<uint32_t>(it.get_group(0) * RPW + sg.get_group_linear_id());
            if (th >= total_heads) return;
            const uint32_t head = th % h_u;
            const size_t base = static_cast<size_t>(th) * v_u;
            const float *sw = ssm_norm + static_cast<size_t>(head) * v_u;
            FF acc = {0.0f, 0.0f};
            for (uint32_t j = lane; j < v_u; j += 16) {
                const float g = attn[base + j] * silu_poly(z[base + j]);
                acc = ff_add_f(acc, g * g);
            }
            acc = sg_sum(sg, acc);
            const float inv = 1.0f / sycl::sqrt(ff_val(acc) / static_cast<float>(v_u) + eps);
            for (uint32_t j = lane; j < v_u; j += 16) {
                const float g = attn[base + j] * silu_poly(z[base + j]);
                y[base + j] = g * inv * sw[j];
            }
        });
    } else {
        // One work-group per token: norm each head independently inside a sub-group, stage row in SLM, then quantize.
        Q().submit([&](sycl::handler &hd) {
            sycl::local_accessor<float, 1> rowbuf(sycl::range<1>(RB_LEN), hd);
            hd.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                sycl::sub_group sg = it.get_sub_group();
                const uint32_t t = static_cast<uint32_t>(it.get_local_linear_id()), r = static_cast<uint32_t>(it.get_group(0));
                const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
                const size_t base = static_cast<size_t>(r) * hv;
                for (uint32_t head = sgi; head < h_u; head += NSG) {
                    const uint32_t off = head * v_u;
                    FF acc = {0.0f, 0.0f};
                    for (uint32_t j = lane; j < v_u; j += 16) {
                        const float g = attn[base + off + j] * silu_poly(z[base + off + j]);
                        acc = ff_add_f(acc, g * g);
                    }
                    acc = sg_sum(sg, acc);
                    const float inv = 1.0f / sycl::sqrt(ff_val(acc) / static_cast<float>(v_u) + eps);
                    for (uint32_t j = lane; j < v_u; j += 16) {
                        const uint32_t col = off + j;
                        const float g = attn[base + col] * silu_poly(z[base + col]);
                        const float val = g * inv * ssm_norm[col];
                        y[base + col] = val;
                        rowbuf[QK == 32 ? col / 32 * 33 + col % 32 : col] = val;
                    }
                }
                rowbuf_quant<QK>(it, t, r, hv, &rowbuf[0], q, dq);
            });
        });
    }
}

} // namespace

extern "C" {

void sk_nc_hc_read_norm(uint32_t wtype, const float *streams, const float *w_read, const float *w_norm,
                        float *y, int8_t *q, float *dq, int n, int E, float eps) {
    sk_enter("sk_nc_hc_read_norm");
    if (n <= 0) return;
    if (E <= 0 || E > NC_MAX_EMBD) die("sk_nc_hc_read_norm: E %d out of range [1, %d]", E, NC_MAX_EMBD);
    const int qm = wtype_qmode(wtype);
    check_quant_args(qm, E, q, dq, "sk_nc_hc_read_norm");
    sk_guard("streams", streams, static_cast<size_t>(n) * 3 * E * 4);
    sk_guard("w_read", w_read, 3 * 4);
    sk_guard("w_norm", w_norm, static_cast<size_t>(E) * 4);
    sk_guard("y", y, static_cast<size_t>(n) * E * 4);
    if (qm) {
        sk_guard("q", q, static_cast<size_t>(n) * E);
        sk_guard("dq", dq, static_cast<size_t>(n) * (E / qm) * 4);
    }
    if (qm == 32) hc_read_norm_launch<32>(streams, w_read, w_norm, y, q, dq, n, E, eps);
    else if (qm == 256) hc_read_norm_launch<256>(streams, w_read, w_norm, y, q, dq, n, E, eps);
    else hc_read_norm_launch<0>(streams, w_read, w_norm, y, nullptr, nullptr, n, E, eps);
}

void sk_nc_hc_write(float *streams, const float *mix, const float *w_write, const float *update, int n, int E) {
    sk_enter("sk_nc_hc_write");
    if (n <= 0 || E <= 0) return;
    sk_guard("streams", streams, static_cast<size_t>(n) * 3 * E * 4);
    sk_guard("mix", mix, 9 * 4);
    sk_guard("w_write", w_write, 3 * 4);
    sk_guard("update", update, static_cast<size_t>(n) * E * 4);
    const size_t total = static_cast<size_t>(n) * E;
    Q().parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
        const size_t g = id[0];
        const size_t t = g / static_cast<size_t>(E), j = g % static_cast<size_t>(E);
        float *s0 = streams + t * 3 * static_cast<size_t>(E) + j;
        float *s1 = s0 + E;
        float *s2 = s1 + E;
        const float a0 = *s0, a1 = *s1, a2 = *s2, uj = update[g];
        *s0 = mix[0] * a0 + mix[1] * a1 + mix[2] * a2 + w_write[0] * uj;
        *s1 = mix[3] * a0 + mix[4] * a1 + mix[5] * a2 + w_write[1] * uj;
        *s2 = mix[6] * a0 + mix[7] * a1 + mix[8] * a2 + w_write[2] * uj;
    });
}

void sk_nc_layernorm(uint32_t wtype, const float *x, const float *w, const float *b,
                     float *y, int8_t *q, float *dq, int n, int dim, float eps) {
    sk_enter("sk_nc_layernorm");
    if (n <= 0) return;
    if (dim <= 0 || dim > NC_MAX_EMBD) die("sk_nc_layernorm: dim %d out of range [1, %d]", dim, NC_MAX_EMBD);
    const int qm = wtype_qmode(wtype);
    check_quant_args(qm, dim, q, dq, "sk_nc_layernorm");
    sk_guard("x", x, static_cast<size_t>(n) * dim * 4);
    sk_guard("w", w, static_cast<size_t>(dim) * 4);
    sk_guard("b", b, static_cast<size_t>(dim) * 4);
    sk_guard("y", y, static_cast<size_t>(n) * dim * 4);
    if (qm) {
        sk_guard("q", q, static_cast<size_t>(n) * dim);
        sk_guard("dq", dq, static_cast<size_t>(n) * (dim / qm) * 4);
    }
    if (qm == 32) layernorm_launch<32>(x, w, b, y, q, dq, n, dim, eps);
    else if (qm == 256) layernorm_launch<256>(x, w, b, y, q, dq, n, dim, eps);
    else layernorm_launch<0>(x, w, b, y, nullptr, nullptr, n, dim, eps);
}

void sk_nc_relu_sqr_clamp(const float *x, float *y, size_t n, float limit) {
    sk_enter("sk_nc_relu_sqr_clamp");
    if (n == 0) return;
    sk_guard("x", x, n * 4);
    sk_guard("y", y, n * 4);
    Q().parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const size_t i = id[0];
        y[i] = relu_sqr_clamped(x[i], limit);
    });
}

void sk_nc_relu_sqr_clamp_quant(uint32_t wtype, const float *x, float *y, int8_t *q, float *dq, size_t n, float limit) {
    sk_enter("sk_nc_relu_sqr_clamp_quant");
    if (n == 0) return;
    const int qm = wtype_qmode(wtype);
    if (qm == 0) {
        if (!y) die("sk_nc_relu_sqr_clamp_quant: float output y is NULL with float wtype");
        sk_nc_relu_sqr_clamp(x, y, n, limit);
        return;
    }
    if (n % 256 != 0) die("sk_nc_relu_sqr_clamp_quant: n %zu not a multiple of 256", n);
    if (!q || !dq) die("sk_nc_relu_sqr_clamp_quant: null quant output buffer");
    sk_guard("x", x, n * 4);
    if (y) sk_guard("y", y, n * 4);
    sk_guard("q", q, n);
    sk_guard("dq", dq, (n / static_cast<size_t>(qm)) * 4);
    if (qm == 32) {
        const size_t nblk = n / 32;
        constexpr int RPW = 8;
        const size_t groups = (nblk + RPW - 1) / RPW;
        Q().parallel_for(sycl::nd_range<1>(groups * RPW * 16, RPW * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id();
            const size_t blk = static_cast<size_t>(it.get_group(0)) * RPW + sg.get_group_linear_id();
            if (blk >= nblk) return;
            const size_t off = blk * 32;
            const float v0 = relu_sqr_clamped(x[off + lane], limit);
            const float v1 = relu_sqr_clamped(x[off + lane + 16], limit);
            if (y) { y[off + lane] = v0; y[off + lane + 16] = v1; }
            quant32_sg(sg, lane, v0, v1, q + off, dq + blk);
        });
    } else {
        const size_t nblk = n / 256;
        Q().parallel_for(sycl::nd_range<1>(nblk * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id();
            const size_t blk = it.get_group(0);
            const size_t off = blk * 256;
            float vv[16];
            for (int i = 0; i < 16; i++) {
                vv[i] = relu_sqr_clamped(x[off + lane + 16 * i], limit);
                if (y) y[off + lane + 16 * i] = vv[i];
            }
            quant256_sg(sg, lane, vv, q + off, dq + blk);
        });
    }
}

void sk_nc_route(const float *logits, const float *exp_probs_b, uint32_t *ids, float *weights,
                 int n, int n_expert, int K, int bias_on_logits, int renorm, float scale) {
    sk_enter("sk_nc_route");
    if (n <= 0) return;
    if (n_expert <= 0 || n_expert > 512) die("sk_nc_route: n_expert %d out of range [1, 512]", n_expert);
    if (K <= 0 || K > 16 || K > n_expert) die("sk_nc_route: K %d invalid for n_expert %d", K, n_expert);
    sk_guard("logits", logits, static_cast<size_t>(n) * n_expert * 4);
    sk_guard("exp_probs_b", exp_probs_b, static_cast<size_t>(n_expert) * 4);
    sk_guard("ids", ids, static_cast<size_t>(n) * K * 4);
    sk_guard("weights", weights, static_cast<size_t>(n) * K * 4);
    constexpr int RPW = 4;
    const size_t groups = (static_cast<size_t>(n) + RPW - 1) / RPW;
    Q().parallel_for(sycl::nd_range<1>(groups * RPW * 16, RPW * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const int tok = static_cast<int>(it.get_group(0) * RPW + sg.get_group_linear_id());
        if (tok >= n) return;
        const float *lg = logits + static_cast<size_t>(tok) * n_expert;
        float prob[32], score[32];
        for (int i = 0; i < 32; i++) {
            const int e = static_cast<int>(lane) + i * 16;
            if (e < n_expert) {
                const float l = lg[e];
                const float p = sigmoid_acc(l);
                prob[i] = p;
                score[i] = (bias_on_logits ? l : p) + exp_probs_b[e];
            } else {
                prob[i] = 0.0f;
                score[i] = -INFINITY;
            }
        }
        float wsum = 0.0f;
        for (int k = 0; k < K; k++) {
            float best_s = -INFINITY;
            int best_e = n_expert;
            for (int i = 0; i < 32; i++) {
                const int e = static_cast<int>(lane) + i * 16;
                if (e < n_expert && score[i] > best_s) { best_s = score[i]; best_e = e; }
            }
            for (int m = 8; m >= 1; m >>= 1) {
                const float os = sycl::permute_group_by_xor(sg, best_s, m);
                const int oe = sycl::permute_group_by_xor(sg, best_e, m);
                if (os > best_s || (os == best_s && oe < best_e)) { best_s = os; best_e = oe; }
            }
            float w_pick = 0.0f;
            for (int i = 0; i < 32; i++) {
                const int e = static_cast<int>(lane) + i * 16;
                if (e == best_e) { w_pick = prob[i]; score[i] = -INFINITY; }
            }
            w_pick = sycl::reduce_over_group(sg, w_pick, sycl::plus<float>());
            wsum += w_pick;
            if (lane == 0) {
                ids[static_cast<size_t>(tok) * K + k] = static_cast<uint32_t>(best_e);
                weights[static_cast<size_t>(tok) * K + k] = w_pick;
            }
        }
        if (lane == 0) {
            const float inv = renorm ? (scale / sycl::fmax(wsum, 6.103515625e-5f)) : scale;
            for (int k = 0; k < K; k++) weights[static_cast<size_t>(tok) * K + k] *= inv;
        }
    });
}

void sk_nc_combine_norm(uint32_t wtype, const float *exp_out, const float *weights, const float *norm_w,
                        float *y, int8_t *q, float *dq, int n, int K, int d_lat, float eps) {
    sk_enter("sk_nc_combine_norm");
    if (n <= 0) return;
    if (d_lat <= 0 || d_lat > NC_MAX_EMBD) die("sk_nc_combine_norm: d_lat %d out of range [1, %d]", d_lat, NC_MAX_EMBD);
    const int qm = wtype_qmode(wtype);
    check_quant_args(qm, d_lat, q, dq, "sk_nc_combine_norm");
    sk_guard("exp_out", exp_out, static_cast<size_t>(n) * K * d_lat * 4);
    sk_guard("weights", weights, static_cast<size_t>(n) * K * 4);
    sk_guard("norm_w", norm_w, static_cast<size_t>(d_lat) * 4);
    sk_guard("y", y, static_cast<size_t>(n) * d_lat * 4);
    if (qm) {
        sk_guard("q", q, static_cast<size_t>(n) * d_lat);
        sk_guard("dq", dq, static_cast<size_t>(n) * (d_lat / qm) * 4);
    }
    if (qm == 32) combine_norm_launch<32>(exp_out, weights, norm_w, y, q, dq, n, K, d_lat, eps);
    else if (qm == 256) combine_norm_launch<256>(exp_out, weights, norm_w, y, q, dq, n, K, d_lat, eps);
    else combine_norm_launch<0>(exp_out, weights, norm_w, y, nullptr, nullptr, n, K, d_lat, eps);
}

void sk_nc_eh_concat(uint32_t wtype, const float *e, const float *h, const float *enorm, const float *hnorm,
                     float *y, int8_t *q, float *dq, int n, int E, float eps) {
    sk_enter("sk_nc_eh_concat");
    if (n <= 0) return;
    if (E <= 0 || E > NC_MAX_EMBD) die("sk_nc_eh_concat: E %d out of range [1, %d]", E, NC_MAX_EMBD);
    const int qm = wtype_qmode(wtype);
    check_quant_args(qm, 2 * E, q, dq, "sk_nc_eh_concat");
    sk_guard("e", e, static_cast<size_t>(n) * E * 4);
    sk_guard("h", h, static_cast<size_t>(n) * E * 4);
    sk_guard("enorm", enorm, static_cast<size_t>(E) * 4);
    sk_guard("hnorm", hnorm, static_cast<size_t>(E) * 4);
    sk_guard("y", y, static_cast<size_t>(n) * 2 * E * 4);
    constexpr int WG = 256, NSG = WG / 16;
    // Two work-groups per token: even group normalizes e into y[t][0..E), odd group normalizes h into y[t][E..2*E).
    Q().submit([&](sycl::handler &hd) {
        sycl::local_accessor<FF, 1> red(sycl::range<1>(NSG), hd);
        hd.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * 2 * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t t = static_cast<uint32_t>(it.get_local_linear_id()), g = static_cast<uint32_t>(it.get_group(0));
            const uint32_t tok = g / 2, half_idx = g % 2;
            const float *src = (half_idx == 0 ? e : h) + static_cast<size_t>(tok) * E;
            const float *nw = (half_idx == 0 ? enorm : hnorm);
            float *dst = y + static_cast<size_t>(tok) * 2 * E + static_cast<size_t>(half_idx) * E;
            FF acc = {0.0f, 0.0f};
            for (uint32_t j = t; j < static_cast<uint32_t>(E); j += WG) {
                const float v = src[j];
                acc = ff_add_f(acc, v * v);
            }
            acc = sg_sum(sg, acc);
            if (sg.get_local_linear_id() == 0) red[sg.get_group_linear_id()] = acc;
            it.barrier(sycl::access::fence_space::local_space);
            FF tot = red[0];
            for (int i = 1; i < NSG; i++) tot = ff_merge(tot, red[i]);
            const float inv = 1.0f / sycl::sqrt(ff_val(tot) / static_cast<float>(E) + eps);
            for (uint32_t j = t; j < static_cast<uint32_t>(E); j += WG) dst[j] = src[j] * inv * nw[j];
        });
    });
    if (qm == 32) sk_quant_q8_0(y, q, dq, n * 2 * E);
    else if (qm == 256) sk_quant_q8_k(y, q, dq, n * 2 * E);
}

void sk_nc_gdp_conv_silu_l2(const float *qo, const float *ko, const float *vo, float *conv_state, float *conv_snap,
                            const float *w, float *out, int n, int n_keep, int h, int d, int v, int r, int K, float l2_eps) {
    sk_enter("sk_nc_gdp_conv_silu_l2");
    if (n <= 0) return;
    if (K < 2 || K > 8) die("sk_nc_gdp_conv_silu_l2: conv kernel K %d out of range [2, 8]", K);
    if (n_keep < 0 || n_keep > n) die("sk_nc_gdp_conv_silu_l2: n_keep %d out of range [0, %d]", n_keep, n);
    const int hd = h * d, hv = h * v, channels = h * (d + r * (d + v));
    const int Km1 = K - 1;
    sk_guard("qo", qo, static_cast<size_t>(n) * hd * 4);
    sk_guard("ko", ko, static_cast<size_t>(n) * r * hd * 4);
    sk_guard("vo", vo, static_cast<size_t>(n) * r * hv * 4);
    sk_guard("conv_state", conv_state, static_cast<size_t>(channels) * Km1 * 4);
    if (conv_snap && n_keep > 0) sk_guard("conv_snap", conv_snap, static_cast<size_t>(n_keep) * channels * Km1 * 4);
    sk_guard("w", w, static_cast<size_t>(channels) * K * 4);
    sk_guard("out", out, static_cast<size_t>(n) * channels * 4);

    // Pass 1: causal conv1d + SiLU + conv_state update + rollback snapshots
    const int ch_u = channels, rhd = r * hd, rhv = r * hv, khd = hd * (1 + r);
    Q().parallel_for(sycl::range<1>(static_cast<size_t>(channels)), [=](sycl::id<1> id) {
        const int ch = static_cast<int>(id[0]);
        float init_s[7];
        for (int i = 0; i < Km1; i++) init_s[i] = conv_state[static_cast<size_t>(ch) * Km1 + i];
        float wt[8];
        for (int i = 0; i < K; i++) wt[i] = w[static_cast<size_t>(ch) * K + i];

        auto read_row = [&](int pos) -> float {
            if (pos < Km1) return init_s[pos];
            const size_t t = static_cast<size_t>(pos - Km1);
            if (ch < hd) return qo[t * hd + ch];
            if (ch < khd) return ko[t * rhd + (ch - hd)];
            return vo[t * rhv + (ch - khd)];
        };

        for (int t = 0; t < n; t++) {
            float acc = 0.0f;
            for (int j = 0; j < K; j++) acc += read_row(t + j) * wt[j];
            out[static_cast<size_t>(t) * ch_u + ch] = silu_poly(acc);
        }
        for (int i = 0; i < Km1; i++) conv_state[static_cast<size_t>(ch) * Km1 + i] = read_row(n + i);
        if (conv_snap) {
            for (int k = 1; k <= n_keep; k++) {
                float *dst = conv_snap + (static_cast<size_t>(k - 1) * ch_u + ch) * Km1;
                for (int i = 0; i < Km1; i++) dst[i] = read_row(n - k + i);
            }
        }
    });

    // Pass 2: L2-normalize q (h heads) and k[0..r-1] (r*h heads), each of width d
    const int n_l2 = (1 + r) * h;
    const size_t total_l2 = static_cast<size_t>(n) * n_l2;
    constexpr int RPW = 8;
    const size_t groups = (total_l2 + RPW - 1) / RPW;
    Q().parallel_for(sycl::nd_range<1>(groups * RPW * 16, RPW * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const size_t g = static_cast<size_t>(it.get_group(0)) * RPW + sg.get_group_linear_id();
        if (g >= total_l2) return;
        const size_t t = g / static_cast<size_t>(n_l2);
        const int idx = static_cast<int>(g % static_cast<size_t>(n_l2));
        float *row = out + t * ch_u + static_cast<size_t>(idx) * d;
        FF acc = {0.0f, 0.0f};
        for (int i = static_cast<int>(lane); i < d; i += 16) {
            const float x = row[i];
            acc = ff_add_f(acc, x * x);
        }
        acc = sg_sum(sg, acc);
        const float inv = 1.0f / sycl::sqrt(ff_val(acc) + l2_eps);
        for (int i = static_cast<int>(lane); i < d; i += 16) row[i] *= inv;
    });
}

void sk_nc_gdp_decay(const float *alpha_raw, const float *dt, const float *ssm_a, float *gamma,
                     const float *beta_raw, float *beta, int n, int h, int r, float decay_min) {
    sk_enter("sk_nc_gdp_decay");
    if (n <= 0) return;
    const size_t ng = static_cast<size_t>(n) * h;
    const size_t nb = static_cast<size_t>(n) * r * h;
    sk_guard("alpha_raw", alpha_raw, ng * 4);
    sk_guard("dt", dt, static_cast<size_t>(h) * 4);
    sk_guard("ssm_a", ssm_a, static_cast<size_t>(h) * 4);
    sk_guard("gamma", gamma, ng * 4);
    sk_guard("beta_raw", beta_raw, nb * 4);
    sk_guard("beta", beta, nb * 4);
    const size_t total = ng + nb;
    Q().parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
        const size_t i = id[0];
        if (i < ng) {
            const int head = static_cast<int>(i % static_cast<size_t>(h));
            float g = softplus_acc(alpha_raw[i] + dt[head]) * ssm_a[head];
            if (decay_min < 0.0f) g = sycl::clamp(g, decay_min, 0.0f);
            gamma[i] = g;
        } else {
            const size_t bi = i - ng;
            beta[bi] = sigmoid_acc(beta_raw[bi]);
        }
    });
}

void sk_nc_gdp_update(float *dn_state, float *dn_snap, const float *conv, const float *gamma, const float *beta,
                      float *out, int n, int n_keep, int h, int d, int v, int r) {
    sk_enter("sk_nc_gdp_update");
    if (n <= 0) return;
    if (d != 128) die("sk_nc_gdp_update: d %d != 128", d);
    if (n_keep < 0 || n_keep > n) die("sk_nc_gdp_update: n_keep %d out of range [0, %d]", n_keep, n);
    const int hd = h * d, ch = h * (d + r * (d + v));
    const size_t hvd = static_cast<size_t>(h) * v * d;
    sk_guard("dn_state", dn_state, hvd * 4);
    if (dn_snap && n_keep > 0) sk_guard("dn_snap", dn_snap, static_cast<size_t>(n_keep) * hvd * 4);
    sk_guard("conv", conv, static_cast<size_t>(n) * ch * 4);
    sk_guard("gamma", gamma, static_cast<size_t>(n) * h * 4);
    sk_guard("beta", beta, static_cast<size_t>(n) * r * h * 4);
    sk_guard("out", out, static_cast<size_t>(n) * h * v * 4);

    const float scale = 1.0f / sycl::sqrt(128.0f);
    const size_t rows = static_cast<size_t>(h) * v;
    constexpr int RPW = 4;
    const size_t groups = (rows + RPW - 1) / RPW;
    Q().parallel_for(sycl::nd_range<1>(groups * RPW * 16, RPW * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const size_t row_id = static_cast<size_t>(it.get_group(0)) * RPW + sg.get_group_linear_id();
        if (row_id >= rows) return;
        const int head = static_cast<int>(row_id / static_cast<size_t>(v));
        const int j = static_cast<int>(row_id % static_cast<size_t>(v));
        const size_t state_off = row_id * 128;
        float st[8];
        for (int i = 0; i < 8; i++) st[i] = dn_state[state_off + lane + 16 * i];

        if (dn_snap && n_keep == n) {
            float *sdst = dn_snap + static_cast<size_t>(n - 1) * hvd + state_off;
            for (int i = 0; i < 8; i++) sdst[lane + 16 * i] = st[i];
        }

        for (int t = 0; t < n; t++) {
            const float *crow = conv + static_cast<size_t>(t) * ch;
            // Decay applied ONLY on step 0
            const float dec = exp_acc(gamma[static_cast<size_t>(t) * h + head]);
            for (int i = 0; i < 8; i++) st[i] *= dec;
            for (int u = 0; u < r; u++) {
                const float *ku = crow + hd + static_cast<size_t>(u * h + head) * 128;
                const float vu = crow[hd * (1 + r) + static_cast<size_t>(u * h + head) * v + j];
                const float bu = beta[(static_cast<size_t>(t) * r + u) * h + head];
                float kv[8], part = 0.0f;
                for (int i = 0; i < 8; i++) {
                    kv[i] = ku[lane + 16 * i];
                    part = sycl::fma(st[i], kv[i], part);
                }
                const float dot = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                const float delta = (vu - dot) * bu;
                for (int i = 0; i < 8; i++) st[i] = sycl::fma(kv[i], delta, st[i]);
            }
            // Query read ONLY after final step r - 1
            const float *qt = crow + static_cast<size_t>(head) * 128;
            float qpart = 0.0f;
            for (int i = 0; i < 8; i++) qpart = sycl::fma(st[i], qt[lane + 16 * i], qpart);
            const float qdot = sycl::reduce_over_group(sg, qpart, sycl::plus<float>());
            if (lane == 0) out[(static_cast<size_t>(t) * h + head) * v + j] = qdot * scale;

            const int undo = n - 1 - t;
            if (dn_snap && undo >= 1 && undo <= n_keep) {
                float *sdst = dn_snap + static_cast<size_t>(undo - 1) * hvd + state_off;
                for (int i = 0; i < 8; i++) sdst[lane + 16 * i] = st[i];
            }
        }
        for (int i = 0; i < 8; i++) dn_state[state_off + lane + 16 * i] = st[i];
    });
}

void sk_nc_gdp_gate_norm(uint32_t wtype, const float *attn, const float *z, const float *ssm_norm,
                         float *y, int8_t *q, float *dq, int n, int h, int v, float eps) {
    sk_enter("sk_nc_gdp_gate_norm");
    if (n <= 0) return;
    const int hv = h * v;
    if (hv <= 0 || hv > NC_MAX_EMBD) die("sk_nc_gdp_gate_norm: h*v %d out of range [1, %d]", hv, NC_MAX_EMBD);
    const int qm = wtype_qmode(wtype);
    check_quant_args(qm, hv, q, dq, "sk_nc_gdp_gate_norm");
    sk_guard("attn", attn, static_cast<size_t>(n) * hv * 4);
    sk_guard("z", z, static_cast<size_t>(n) * hv * 4);
    sk_guard("ssm_norm", ssm_norm, static_cast<size_t>(hv) * 4);
    sk_guard("y", y, static_cast<size_t>(n) * hv * 4);
    if (qm) {
        sk_guard("q", q, static_cast<size_t>(n) * hv);
        sk_guard("dq", dq, static_cast<size_t>(n) * (hv / qm) * 4);
    }
    if (qm == 32) gdp_gate_norm_launch<32>(attn, z, ssm_norm, y, q, dq, n, h, v, eps);
    else if (qm == 256) gdp_gate_norm_launch<256>(attn, z, ssm_norm, y, q, dq, n, h, v, eps);
    else gdp_gate_norm_launch<0>(attn, z, ssm_norm, y, nullptr, nullptr, n, h, v, eps);
}

void sk_nc_add(const float *a, const float *b, float *out, size_t n) {
    sk_enter("sk_nc_add");
    if (n == 0) return;
    sk_guard("a", a, n * 4);
    sk_guard("b", b, n * 4);
    sk_guard("out", out, n * 4);
    Q().parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const size_t i = id[0];
        out[i] = a[i] + b[i];
    });
}

} // extern "C"
