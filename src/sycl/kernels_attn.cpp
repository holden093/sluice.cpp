// SYCL kernels Y3b: attention (the scan of attn_full in src/model.c, the earlier multi-shader GPU version) as one flash-style kernel.
//
// A work-group owns a tile of TQ consecutive tokens x the 8 query heads of one KV head (NQ = 8 * TQ query columns) and, in split-K mode, a range of
// cells. It streams the F16 KV in blocks of BK cells, once per tile:
//   pre-pass  attn_packq: q = hi + lo (two halves, 22 bits) packed as the B operand (Q^T) in global scratch, so local memory holds no Q.
//   phase 1   S^T[cell][query] = K[cell][:] . q[query][:]  joint_matrix half 16x16x16, fp32 accumulate: A = 16 cells x 16 dims straight from the KV, B = Q^T
//             hi, then lo. One (16 cells x 16 queries) tile per sub-group and unit; K is exact F16, so the product is exact up to the fp32 accumulation.
//   phase 2   online softmax per query column (running max m, sum l): p = exp(s * scale - m) with the bit-identical copy of the exp_acc port (sluice's
//             GPU expf stand-in; the CPU uses libm expf), masked per query to cells <= pos0 + t. 2048 p is stored as two halves (hi + lo).
//   phase 3   O[query][dim] = alpha * O + P V  joint_matrix half, A = P (hi and lo) from local memory, B = V straight from the KV (row-major 16 cells x 16 dims of
//             a 32-dim slice, VNNI by the load); the accumulator is rescaled by alpha = exp(m_old - m_new) through a local-memory tile when the max moves
//             (get_wi_data writes to a matrix that later feeds joint_matrix_mad were wrong in the compiler used, so the rescale is a store / scale / load).
// The output is O / (2048 * l). With nsplit > 1 each work-group handles a BK-aligned chunk of cells and writes (m, l, O) partials; attn_reduce combines them
// (decode and small batches, where there are too few tiles to fill the GPU). The softmax denominator l is summed with Kahan compensation (the plain fp32 sum
// over thousands of blocks gave 1e-4 against the exact result at 130K cells; with it one serial scan is as accurate as the earlier shaders' math). Rows past the last valid cell are staged
// with zero fill (K rows in local memory, V tiles likewise), so the kernel never reads a cell >= pos0 + n. 256 GRFs per thread (no spills for the defaults).
// Device math: see kernels_misc.cpp (division/sqrt IEEE-exact with the flags of CMakeLists.txt; never native::exp).
#include "sycl_kernels.h"
#include "sycl_dev.hpp"
#include "sycl_mem.h"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>

extern "C" {
#include "sycl_guard.h"
#include "util.h"
}

namespace {

namespace mxe = sycl::ext::oneapi::experimental::matrix;
using half = sycl::half;

inline sycl::queue &Q() { return sk_queue(); }

inline float exp_acc(float x) {
    if (x > 88.72283935546875f) return sycl::bit_cast<float>(0x7f800000u);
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

// Bit-identical to exp_acc where the result is a normal float (n >= -125: p is in [0.7, 1.5], so adding n to its exponent field is exact scaling);
// the rare rest falls back to exp_acc.
inline float exp_fast(float x) {
    if (!(x > -86.0f)) return exp_acc(x);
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
    return sycl::bit_cast<float>(sycl::bit_cast<int>(p) + (static_cast<int>(n) << 23));
}

constexpr int D = 256;      // head_dim (checked at the call)
constexpr float PSCALE = 2048.0f; // p is split as halves of 2048 * p, so the low half stays normal

using jA = mxe::joint_matrix<sycl::sub_group, half, mxe::use::a, 16, 16, mxe::layout::row_major>;
using jBr = mxe::joint_matrix<sycl::sub_group, half, mxe::use::b, 16, 16, mxe::layout::row_major>;
using jBp = mxe::joint_matrix<sycl::sub_group, half, mxe::use::b, 16, 16, mxe::layout::ext_intel_packed>;
using jC = mxe::joint_matrix<sycl::sub_group, float, mxe::use::accumulator, 16, 16>;

template <class T> inline auto GP(const T *p) { return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p); }
template <class T> inline auto LP(T *p) { return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p); }

struct AttnArgs {
    const float *q;
    const half *kk, *kv, *qp; // qp: Q^T hi / lo packed by attn_packq
    float *out, *ws;
    int n, pos0, heads, HK, n_ctx, nsplit, tiles;
};

struct AttnVariant {
    const char *name;
    void (*packq)(const AttnArgs &);
    void (*launch)(const AttnArgs &);
    void (*reduce)(const AttnArgs &);
    int tq;
};

template <int TQ, int BK, int SGS> struct Cfg {
    static constexpr int NQ = 8 * TQ, NT = NQ / 16, MT = NQ / 16, T = SGS * 16, CG = T / NQ, DPS = D / SGS, NN = DPS / 16, GR = BK / 16, CPT = BK / CG, PLD = BK + 2;
    static_assert(NQ % 16 == 0 && T % NQ == 0 && BK % CG == 0 && BK % 16 == 0 && D % SGS == 0 && DPS % 16 == 0 && 32 % 16 == 0, "tile");
    static constexpr size_t al(size_t b) { return (b + 63) / 64 * 64; }
    static constexpr size_t o_s = 0, sz_s = static_cast<size_t>(BK) * NQ * 4;
    static constexpr size_t o_phi = al(o_s + sz_s), sz_p = static_cast<size_t>(NQ) * PLD * 2;
    static constexpr size_t o_plo = al(o_phi + sz_p);
    static constexpr size_t o_mx = al(o_plo + sz_p), sz_cg = static_cast<size_t>(CG) * NQ * 4;
    static constexpr size_t o_sum = al(o_mx + sz_cg);
    static constexpr size_t o_m = al(o_sum + sz_cg), o_l = al(o_m + NQ * 4), o_al = al(o_l + NQ * 4);
    // the output stage (float [16][D]) reuses S and P after the last block
    static_assert(o_mx - o_s >= 16ull * D * 4, "output stage");
    // per sub-group scratch: the rescale tile (16 x 16 floats), then the staged V tail tiles (NN x 16 x 16 halves), in turn; before the last block the same
    // memory holds the staged K tail rows (16 x D halves for each of the NT query tiles that share a cell group)
    static constexpr size_t scr = NN * 512 > 1024 ? NN * 512 : 1024;
    static constexpr size_t sz_vst = SGS * scr > NT * 16ull * D * 2 ? SGS * scr : NT * 16ull * D * 2;
    static constexpr size_t o_vst = al(o_al + NQ * 4);
    static constexpr size_t total = al(o_vst + sz_vst);
    static_assert(total <= 131072 - 4096, "local memory");
};


// Q^T hi / lo packed for the B operand of phase 1: per (tile, kv head) two arrays of D x NQ halves, element (dim d, query j) at (d / 2) * 2NQ + 2j + (d & 1).
template <int TQ> void attn_packq(const AttnArgs &a) {
    constexpr int NQ = 8 * TQ;
    const size_t total = static_cast<size_t>(a.tiles) * a.HK * NQ * D;
    Q().parallel_for(sycl::nd_range<1>((total + 255) / 256 * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= total) return;
        const int d = static_cast<int>(i % D);
        const size_t r = i / D;
        const int j = static_cast<int>(r % NQ);
        const size_t tk = r / NQ; // tile * HK + kh
        const int kh = static_cast<int>(tk % a.HK), t = static_cast<int>(tk / a.HK) * TQ + j / 8;
        float v = 0.0f;
        if (t < a.n) v = a.q[(static_cast<size_t>(t) * a.heads + static_cast<size_t>(kh) * 8 + j % 8) * D + d];
        const half hi = static_cast<half>(v);
        const half lo = static_cast<half>(v - static_cast<float>(hi));
        half *o = const_cast<half *>(a.qp) + tk * 2 * D * NQ + (d / 2) * 2 * NQ + 2 * j + (d & 1);
        o[0] = hi;
        o[D * NQ] = lo;
    });
}

template <int TQ, int BK, int SGS, int GRF = 256> void attn_flash(const AttnArgs &a) {
    using C = Cfg<TQ, BK, SGS>;
    const size_t groups = static_cast<size_t>(a.tiles) * a.HK * a.nsplit;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<uint8_t, 1> lm(C::total, h);
        h.parallel_for(sycl::nd_range<1>(groups * C::T, C::T), sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>},
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            constexpr int NQ = C::NQ, T = C::T, CG = C::CG, CPT = C::CPT, PLD = C::PLD;
            sycl::sub_group sg = it.get_sub_group();
            const int tid = static_cast<int>(it.get_local_id(0)), sgi = tid / 16, lane = tid % 16;
            uint8_t *base = lm.get_multi_ptr<sycl::access::decorated::no>().get();
            float *S = reinterpret_cast<float *>(base + C::o_s);
            half *Phi = reinterpret_cast<half *>(base + C::o_phi), *Plo = reinterpret_cast<half *>(base + C::o_plo);
            float *mxs = reinterpret_cast<float *>(base + C::o_mx), *sums = reinterpret_cast<float *>(base + C::o_sum);
            float *mrun = reinterpret_cast<float *>(base + C::o_m), *lrun = reinterpret_cast<float *>(base + C::o_l), *alph = reinterpret_cast<float *>(base + C::o_al);
                        half *kst = reinterpret_cast<half *>(base + C::o_vst), *vst = reinterpret_cast<half *>(base + C::o_vst + static_cast<size_t>(sgi) * C::scr);
            float *rst = reinterpret_cast<float *>(vst);
            float *Ost = S;

            const int g = static_cast<int>(it.get_group(0));
            const int tile = a.tiles - 1 - g / (a.HK * a.nsplit); // longest tiles first
            const int kh = (g / a.nsplit) % a.HK, sp = g % a.nsplit;
            const int t0 = tile * TQ, tmax = sycl::min(t0 + TQ - 1, a.n - 1);
            const int lim = a.pos0 + tmax + 1;
            const int chunk = ((lim + a.nsplit - 1) / a.nsplit + BK - 1) / BK * BK;
            const int c_begin = sp * chunk, c_end = sycl::min(lim, c_begin + chunk);
            const int nblk = c_end > c_begin ? (c_end - c_begin + BK - 1) / BK : 0;
            const float scale = 1.0f / sycl::sqrt(static_cast<float>(D));

            const half *Qh = a.qp + (static_cast<size_t>(tile) * a.HK + kh) * 2 * D * NQ, *Ql = Qh + D * NQ; // Q^T hi / lo, packed for the B operand
            if (tid < NQ) {
                mrun[tid] = -INFINITY;
                lrun[tid] = 0.0f;
            }
            const int jq = tid % NQ, cgi = tid / NQ; // phase 2 owner of query column jq, cells cgi * CPT ..
            const int tq = sycl::min(t0 + jq / 8, a.n - 1);
            const int lq = a.pos0 + tq + 1;
            const half *Kb = a.kk + static_cast<size_t>(kh) * a.n_ctx * D;

            float lcomp = 0.0f; // Kahan compensation of lrun, owned by the cgi == 0 threads
            jC acc[C::MT][C::NN];
            _Pragma("unroll") for (int i = 0; i < C::MT; i++)
                _Pragma("unroll") for (int j = 0; j < C::NN; j++) mxe::joint_matrix_fill(sg, acc[i][j], 0.0f);
            sycl::group_barrier(it.get_group());

            for (int b = 0; b < nblk; b++) {
                const int cb = c_begin + b * BK;
                // ---- phase 1
                for (int u = sgi; u < C::GR * C::NT; u += SGS) {
                    const int gr = u / C::NT, nt = u % C::NT;
                    const int cell0 = cb + gr * 16;
                    if (cell0 >= c_end) continue;
                    jC cs;
                    mxe::joint_matrix_fill(sg, cs, 0.0f);
                    const bool tail = cell0 + 16 > lim;
                    half *ks_st = kst + nt * (16 * D);
                    if (tail) {
                        for (int idx = lane; idx < 16 * D; idx += 16) {
                            const int r = idx / D;
                            ks_st[idx] = cell0 + r < lim ? Kb[static_cast<size_t>(cell0 + r) * D + idx % D] : half(0.0f);
                        }
                        sycl::group_barrier(sg);
                    }
                    for (int ks = 0; ks < D / 16; ks++) {
                        jA ka;
                        if (tail) mxe::joint_matrix_load(sg, ka, LP(ks_st + ks * 16), D);
                        else mxe::joint_matrix_load(sg, ka, GP(Kb + static_cast<size_t>(cell0) * D + ks * 16), D);
                        jBp bh, bl;
                        mxe::joint_matrix_load(sg, bh, GP(Qh + (ks * 8) * 2 * NQ + nt * 32), 2 * NQ);
                        mxe::joint_matrix_load(sg, bl, GP(Ql + (ks * 8) * 2 * NQ + nt * 32), 2 * NQ);
                        mxe::joint_matrix_mad(sg, cs, ka, bh, cs);
                        mxe::joint_matrix_mad(sg, cs, ka, bl, cs);
                    }
                    mxe::joint_matrix_store(sg, cs, LP(S + (gr * 16) * NQ + nt * 16), NQ, mxe::layout::row_major);
                }
                sycl::group_barrier(it.get_group());
                // ---- phase 2
                const int cend_q = sycl::min(lq, c_end);
                float sv[CPT];
                float ml = -INFINITY;
                for (int i = 0; i < CPT; i++) {
                    const int c = cgi * CPT + i;
                    const float v = S[c * NQ + jq] * scale;
                    sv[i] = v;
                    if (cb + c < cend_q) ml = sycl::fmax(ml, v);
                }
                mxs[cgi * NQ + jq] = ml;
                sycl::group_barrier(it.get_group());
                float mnew = mrun[jq];
                const float mold = mnew;
                for (int c2 = 0; c2 < CG; c2++) mnew = sycl::fmax(mnew, mxs[c2 * NQ + jq]);
                float sum = 0.0f;
                for (int i = 0; i < CPT; i++) {
                    const int c = cgi * CPT + i;
                    const float p = cb + c < cend_q ? exp_fast(sv[i] - mnew) : 0.0f;
                    sum += p;
                    const float ps = p * PSCALE;
                    const half hi = static_cast<half>(ps);
                    Phi[jq * PLD + c] = hi;
                    Plo[jq * PLD + c] = static_cast<half>(ps - static_cast<float>(hi));
                }
                sums[cgi * NQ + jq] = sum;
                sycl::group_barrier(it.get_group());
                if (cgi == 0) {
                    const float al = mnew == -INFINITY ? 1.0f : exp_acc(mold - mnew);
                    float l = lrun[jq] * al;
                    lcomp *= al;
                    for (int c2 = 0; c2 < CG; c2++) {
                        const float y = sums[c2 * NQ + jq] - lcomp, t = l + y;
                        lcomp = (t - l) - y;
                        l = t;
                    }
                    lrun[jq] = l;
                    mrun[jq] = mnew;
                    alph[jq] = al;
                }
                sycl::group_barrier(it.get_group());
                // ---- phase 3
                if (b > 0) {
                    _Pragma("unroll") for (int mt = 0; mt < C::MT; mt++)
                        _Pragma("unroll") for (int nn = 0; nn < C::NN; nn++) {
                            mxe::joint_matrix_store(sg, acc[mt][nn], LP(rst), 16, mxe::layout::row_major);
                            sycl::group_barrier(sg);
                            for (int i = 0; i < 16; i++) rst[i * 16 + lane] *= alph[mt * 16 + i];
                            sycl::group_barrier(sg);
                            mxe::joint_matrix_load(sg, acc[mt][nn], LP(rst), 16, mxe::layout::row_major);
                            sycl::group_barrier(sg);
                        }
                }
                const int nks = (sycl::min(c_end, cb + BK) - cb + 15) / 16;
                for (int ks = 0; ks < nks; ks++) {
                    const int cell0 = cb + ks * 16;
                    const bool tail = cell0 + 16 > lim;
                    _Pragma("unroll") for (int nn = 0; nn < C::NN; nn++) {
                        const int dim0 = sgi * C::DPS + nn * 16;
                        const size_t slice = static_cast<size_t>(dim0 / 32), off = static_cast<size_t>(dim0 % 32);
                        const half *Vb = a.kv + (static_cast<size_t>(kh) * (D / 32) + slice) * a.n_ctx * 32;
                        jBr bv;
                        if (tail) {
                            for (int idx = lane; idx < 256; idx += 16) {
                                const int r = idx / 16;
                                vst[nn * 256 + idx] = cell0 + r < lim ? Vb[static_cast<size_t>(cell0 + r) * 32 + off + idx % 16] : half(0.0f);
                            }
                            sycl::group_barrier(sg);
                            mxe::joint_matrix_load(sg, bv, LP(vst + nn * 256), 16);
                        } else {
                            mxe::joint_matrix_load(sg, bv, GP(Vb + static_cast<size_t>(cell0) * 32 + off), 32);
                        }
                        _Pragma("unroll") for (int mt = 0; mt < C::MT; mt++) {
                            jA ph, pl;
                            mxe::joint_matrix_load(sg, ph, LP(Phi + mt * 16 * PLD + ks * 16), PLD);
                            mxe::joint_matrix_load(sg, pl, LP(Plo + mt * 16 * PLD + ks * 16), PLD);
                            mxe::joint_matrix_mad(sg, acc[mt][nn], ph, bv, acc[mt][nn]);
                            mxe::joint_matrix_mad(sg, acc[mt][nn], pl, bv, acc[mt][nn]);
                        }
                    }
                }
                if (b + 2 == nblk) sycl::group_barrier(it.get_group()); // the scratch holds V/rescale tiles now; the next block stages K rows there
            }
            // ---- epilogue: 16 queries at a time through the output stage
            if (a.nsplit > 1) {
                float *w = a.ws + (static_cast<size_t>(tile * a.HK + kh) * a.nsplit + sp) * (NQ * (D + 2));
                if (tid < NQ) {
                    w[tid] = mrun[tid];
                    w[NQ + tid] = lrun[tid];
                }
            }
            _Pragma("unroll") for (int mt = 0; mt < C::MT; mt++) {
                sycl::group_barrier(it.get_group());
                _Pragma("unroll") for (int nn = 0; nn < C::NN; nn++) mxe::joint_matrix_store(sg, acc[mt][nn], LP(Ost + sgi * C::DPS + nn * 16), D, mxe::layout::row_major);
                sycl::group_barrier(it.get_group());
                for (int idx = tid; idx < 16 * D; idx += T) {
                    const int j = mt * 16 + idx / D, d = idx % D, t = t0 + j / 8;
                    if (a.nsplit == 1) {
                        if (t < a.n) a.out[(static_cast<size_t>(t) * a.heads + static_cast<size_t>(kh) * 8 + j % 8) * D + d] = Ost[idx] / (lrun[j] * PSCALE);
                    } else {
                        a.ws[(static_cast<size_t>(tile * a.HK + kh) * a.nsplit + sp) * (NQ * (D + 2)) + 2 * NQ + static_cast<size_t>(j) * D + d] = Ost[idx] / PSCALE;
                    }
                }
            }
        });
    });
}

// Split-K reduction: out = sum_s w_s O_s / sum_s w_s l_s, w_s = exp(m_s - max m). One work-group per (tile, kv head, query column), a thread per dim.
template <int TQ> void attn_reduce(const AttnArgs &a) {
    constexpr int NQ = 8 * TQ;
    const size_t groups = static_cast<size_t>(a.tiles) * a.HK * NQ;
    Q().parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) {
        const int g = static_cast<int>(it.get_group(0)), tid = static_cast<int>(it.get_local_id(0));
        const int j = g % NQ, tk = g / NQ, tile = tk / a.HK, kh = tk % a.HK;
        const int t = tile * TQ + j / 8;
        if (t >= a.n) return;
        const float *w0 = a.ws + static_cast<size_t>(tk) * a.nsplit * (NQ * (D + 2));
        float M = -INFINITY;
        for (int s = 0; s < a.nsplit; s++) M = sycl::fmax(M, w0[static_cast<size_t>(s) * (NQ * (D + 2)) + j]);
        float num = 0.0f, den = 0.0f;
        for (int s = 0; s < a.nsplit; s++) {
            const float *w = w0 + static_cast<size_t>(s) * (NQ * (D + 2));
            const float ms = w[j];
            const float wt = ms == -INFINITY ? 0.0f : exp_acc(ms - M);
            den += wt * w[NQ + j];
            num += wt * w[2 * NQ + j * D + tid];
        }
        a.out[(static_cast<size_t>(t) * a.heads + static_cast<size_t>(kh) * 8 + j % 8) * D + tid] = num / den;
    });
}

#define VAR(TQ, BK, SGS, ...) {"tq" #TQ " bk" #BK " sg" #SGS #__VA_ARGS__, attn_packq<TQ>, attn_flash<TQ, BK, SGS, ##__VA_ARGS__>, attn_reduce<TQ>, TQ}
const AttnVariant variants[] = {
    VAR(2, 128, 8), VAR(4, 128, 8), VAR(4, 128, 16), VAR(2, 128, 16), VAR(4, 256, 16), VAR(2, 256, 16), VAR(8, 64, 16), VAR(8, 128, 16),
};
constexpr int N_VAR = sizeof variants / sizeof variants[0];

float *g_ws = nullptr;
size_t g_ws_floats = 0;
half *g_qp = nullptr;
size_t g_qp_halves = 0;

half *qp_get(size_t halves) {
    if (halves > g_qp_halves) {
        sk_wait();
        if (g_qp) sycl::free(g_qp, Q()), sk_guard_forget();
        g_qp = sycl::malloc_device<half>(halves, Q());
        if (!g_qp) die("sycl attention: Q scratch of %zu halves", halves);
        g_qp_halves = halves;
    }
    return g_qp;
}

float *ws_get(size_t floats) {
    if (floats > g_ws_floats) {
        sk_wait();
        if (g_ws) sycl::free(g_ws, Q()), sk_guard_forget();
        g_ws = sycl::malloc_device<float>(floats, Q());
        if (!g_ws) die("sycl attention: scratch of %zu floats", floats);
        g_ws_floats = floats;
    }
    return g_ws;
}

// Splits (cells over work-groups) for a small batch: enough work-groups to fill the GPU, at least 512 cells each, at most 16 (measured, results.md SYCL Y3b).
int pick_split(int tiles, int HK, int lim) {
    const int per = tiles * HK;
    const int want = (256 + per - 1) / per;
    return std::max(1, std::min(want, std::min(16, lim / 512)));
}

void run_variant(int v, const sk_attn_args *p, int nsplit_force) {
    if (v < 0 || v >= N_VAR) die("sycl attention: variant %d of %d", v, N_VAR);
    if (p->dim != D || p->heads != 8 * p->kv_heads) die("sycl attention: dim %d heads %d kv_heads %d (need dim 256, 8 query heads per KV head)", p->dim, p->heads, p->kv_heads);
    if (p->n <= 0) return;
    {
        const size_t values = static_cast<size_t>(p->n) * p->heads * D * 4;
        const size_t kv = (static_cast<size_t>(p->kv_heads - 1) * p->n_ctx + p->pos0 + p->n) * D * 2;
        sk_guard("q", p->q, values);
        sk_guard("out", p->out, values);
        sk_guard("kv_k", p->kv_k, kv);
        sk_guard("kv_v", p->kv_v, kv);
    }
    AttnArgs a = {p->q, reinterpret_cast<const half *>(p->kv_k), reinterpret_cast<const half *>(p->kv_v), nullptr, p->out, nullptr, p->n, p->pos0, p->heads, p->kv_heads, p->n_ctx, 1, 0};
    const int tq = variants[v].tq;
    a.tiles = (p->n + tq - 1) / tq;
    const int lim = p->pos0 + p->n;
    a.nsplit = nsplit_force > 0 ? nsplit_force : pick_split(a.tiles, a.HK, lim);
    if (a.nsplit > 1) a.ws = ws_get(static_cast<size_t>(a.tiles) * a.HK * a.nsplit * (8 * tq) * (D + 2));
    a.qp = qp_get(static_cast<size_t>(a.tiles) * a.HK * 2 * D * (8 * tq));
    variants[v].packq(a);
    variants[v].launch(a);
    if (a.nsplit > 1) variants[v].reduce(a);
}

} // namespace

extern "C" {

int sk_attn_variants(void) { return N_VAR; }
const char *sk_attn_variant_name(int v) {
    if (v < 0 || v >= N_VAR) die("sycl attention: variant %d of %d", v, N_VAR);
    return variants[v].name;
}
int sk_attn_default(int n) { return n <= 4 ? 3 : 2; }
void sk_attn_variant(int v, const sk_attn_args *p, int nsplit) {
    sk_enter("sk_attn_variant"); run_variant(v, p, nsplit); }
// Below 64 tokens (SK_MM_MIN_N) every token runs as a single-token call at its own position: the variant and the split-K
// choice depend on the batch size, and they change the summation order, so a batch would not give a token the result a single-token decode gives.
void sk_attn(const sk_attn_args *p) {
    sk_enter("sk_attn");
    if (p->n > 1 && p->n < SK_MM_MIN_N) {
        for (int t = 0; t < p->n; t++) {
            sk_attn_args one = *p;
            one.q = p->q + static_cast<size_t>(t) * p->heads * p->dim;
            one.out = p->out + static_cast<size_t>(t) * p->heads * p->dim;
            one.n = 1;
            one.pos0 = p->pos0 + t;
            run_variant(sk_attn_default(1), &one, 0);
        }
        return;
    }
    run_variant(sk_attn_default(p->n), p, 0);
}
void sk_attn_exp(const float *x, float *y, size_t n) {
    sk_enter("sk_attn_exp");
    Q().parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { y[i] = exp_fast(x[i]); });
}
void sk_attn_reset_scratch(void) {
    sk_wait();
    if (g_ws) sycl::free(g_ws, Q()), sk_guard_forget();
    g_ws = nullptr;
    g_ws_floats = 0;
    if (g_qp) sycl::free(g_qp, Q()), sk_guard_forget();
    g_qp = nullptr;
    g_qp_halves = 0;
}

size_t sk_attn_scratch_bytes(void) {
    return g_ws_floats * sizeof(float) + g_qp_halves * sizeof(half);
}

} // extern "C"
