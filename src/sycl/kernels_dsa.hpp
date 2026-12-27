// NemoChonk MQA-16 (16 query heads, 1 KV head, head_dim=256) NoPE flash attention
// and token-level DSA lightning indexer kernels.
// Mirrors the dual Xmx / Emu architecture of kernels_lp_flash.hpp:
// - Xmx uses Intel Xe2 joint_matrix 16x16x16 with grf_size<256> on GPU devices.
// - Emu uses plain-loop equivalents for functional checks on OpenCL CPU devices.
// Supports both dense causal (cells == nullptr) and sparse cell-list (cells != nullptr)
// in one source, with online softmax (exp_fast / exp_acc), Kahan denominator compensation,
// and split-K reduction over all 16 query heads.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace nc_dsa {

using half = sycl::half;
namespace mxe = sycl::ext::oneapi::experimental::matrix;

constexpr int SG = 16;
constexpr int D = 256, NQ = 16, BK = 128, SGS = 8, T = SGS * 16, CG = T / NQ, CPT = BK / CG;
constexpr int GR = BK / 16, DPS = D / SGS, NN = DPS / 16, PLD = BK + 2, NSMAX = 4;
constexpr float PSCALE = 2048.0f;
static_assert(T % NQ == 0 && BK % CG == 0 && BK % 16 == 0 && D % SGS == 0 && DPS % 16 == 0 && PLD % 2 == 0, "tile");

constexpr size_t al(size_t b) { return (b + 63) / 64 * 64; }
constexpr size_t o_s = 0, sz_s = static_cast<size_t>(BK) * NQ * 4;
constexpr size_t o_phi = al(o_s + sz_s), sz_p = static_cast<size_t>(NQ) * PLD * 2;
constexpr size_t o_plo = al(o_phi + sz_p);
constexpr size_t o_mx = al(o_plo + sz_p), sz_cg = static_cast<size_t>(CG) * NQ * 4;
constexpr size_t o_sum = al(o_mx + sz_cg);
constexpr size_t o_m = al(o_sum + sz_cg), o_l = al(o_m + NQ * 4), o_al = al(o_l + NQ * 4);
constexpr size_t o_q = al(o_al + NQ * 4), sz_q = static_cast<size_t>(D) * NQ * 2;
constexpr size_t o_kst = al(o_q + 2 * sz_q), sz_kst = static_cast<size_t>(16) * D * 2;
constexpr size_t o_vst = al(o_kst + SGS * sz_kst), sz_vst = static_cast<size_t>(NN) * 256 * 2 > 1024 ? static_cast<size_t>(NN) * 512 : 1024;
constexpr size_t LOCAL = al(o_vst + SGS * sz_vst);
static_assert(o_mx - o_s >= 16ull * D * 4, "output stage");
static_assert(LOCAL <= 131072 - 4096, "local memory");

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

// Order-preserving float -> uint32 map (normalizes -0.0f to +0.0f).
inline uint32_t key_of(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline int splits(int len, int nsmax) { return sycl::max(1, sycl::min(nsmax, len / 512)); }
inline int nsplit_max(int max_len) { return max_len / 512 < 1 ? 1 : (max_len / 512 > NSMAX ? NSMAX : max_len / 512); }
inline size_t ws_floats(int n, int nsmax) { return nsmax > 1 ? static_cast<size_t>(n) * nsmax * NQ * (D + 2) : 0; }

// ---- KV + optional token-level indexer key store ---------------------------------------------------------------------------
inline void kv_store(sycl::queue &q, const float *k, const float *v, const float *ik,
                     uint16_t *kv_k, uint16_t *kv_v, uint16_t *idx_raw,
                     int n, int pos0, int n_ctx, int head_dim, int idx_dim) {
    const int n_ik = (ik && idx_raw) ? idx_dim : 0;
    const int width = head_dim + n_ik;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(n) * width), [=](sycl::id<1> id) {
        const size_t g = id[0];
        const int t = static_cast<int>(g / static_cast<size_t>(width));
        const int d = static_cast<int>(g % static_cast<size_t>(width));
        const size_t pos = static_cast<size_t>(pos0 + t);
        if (d < head_dim) {
            kv_k[pos * head_dim + d] = sycl::bit_cast<uint16_t>(static_cast<half>(k[static_cast<size_t>(t) * head_dim + d]));
            const int sl = d / 32, off = d % 32;
            kv_v[(static_cast<size_t>(sl) * n_ctx + pos) * 32 + off] =
                sycl::bit_cast<uint16_t>(static_cast<half>(v[static_cast<size_t>(t) * head_dim + d]));
        } else {
            const int c = d - head_dim;
            idx_raw[pos * idx_dim + c] = sycl::bit_cast<uint16_t>(static_cast<half>(ik[static_cast<size_t>(t) * idx_dim + c]));
        }
    });
}

// ---- Token-level DSA lightning indexer score (id == 128) -------------------------------------------------------------------
inline void dsa_score(sycl::queue &q, const float *iq, const float *iw, const uint16_t *idx_raw, float *scores,
                      int n, int pos0, int n_kv_max, int ld, int ih, float wscale) {
    constexpr int SGS_S = 8;
    const int cgroups = (ld + SGS_S - 1) / SGS_S;
    q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * cgroups * SGS_S * SG, SGS_S * SG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                           sycl::sub_group sg = it.get_sub_group();
                           const int lane = static_cast<int>(sg.get_local_linear_id());
                           const size_t g = it.get_group(0);
                           const int t = static_cast<int>(g / static_cast<size_t>(cgroups));
                           const int c = static_cast<int>(g % static_cast<size_t>(cgroups)) * SGS_S + static_cast<int>(sg.get_group_linear_id());
                           if (c >= ld) return;
                           const int nv = sycl::min(pos0 + t + 1, n_kv_max);
                           float score = -INFINITY;
                           if (c < nv) {
                               const half *kp = reinterpret_cast<const half *>(idx_raw) + static_cast<size_t>(c) * 128 + lane * 8;
                               float k8[8];
                               for (int i = 0; i < 8; i++) k8[i] = static_cast<float>(kp[i]);
                               score = 0.0f;
                               for (int hh = 0; hh < ih; hh++) {
                                   const float *qp = iq + (static_cast<size_t>(t) * ih + hh) * 128 + lane * 8;
                                   float part = 0.0f;
                                   for (int i = 0; i < 8; i++) part = sycl::fma(qp[i], k8[i], part);
                                   const float qk = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                                   if (qk > 0.0f) score += qk * (iw[static_cast<size_t>(t) * ih + hh] * wscale);
                               }
                           }
                           if (lane == 0) scores[static_cast<size_t>(t) * ld + c] = score;
                       });
    });
}

// ---- Token-level DSA radix top-K (lowest cell ID breaks ties; output ascending) --------------------------------------------
inline void dsa_topk(sycl::queue &q, const float *scores, int *cells, int *cnt, int n, int pos0, int ld, int top_k) {
    constexpr int WG = 256;
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(256), h);
        sycl::local_accessor<uint32_t, 1> sh(sycl::range<1>(4), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * WG, WG), [=](sycl::nd_item<1> it) {
            const int t = static_cast<int>(it.get_group(0)), tid = static_cast<int>(it.get_local_id(0));
            const int nv = sycl::min(pos0 + t + 1, ld);
            const int need0 = sycl::min(top_k, nv);
            int *dst = cells + static_cast<size_t>(t) * top_k;
            if (nv <= top_k) {
                for (int c = tid; c < nv; c += WG) dst[c] = c;
                if (tid == 0) cnt[t] = nv;
                return;
            }
            const float *row = scores + static_cast<size_t>(t) * ld;
            sycl::group<1> grp = it.get_group();
            if (tid == 0) {
                sh[0] = 0;
                sh[1] = 0;
                sh[2] = static_cast<uint32_t>(need0);
            }
            sycl::group_barrier(grp);
            for (int pass = 0; pass < 4; pass++) {
                const int shift = 24 - 8 * pass;
                hist[tid] = 0;
                sycl::group_barrier(grp);
                const uint32_t prefix = sh[0], mask = sh[1];
                for (int c = tid; c < nv; c += WG) {
                    const uint32_t key = key_of(row[c]);
                    if ((key & mask) == prefix)
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(hist[(key >> shift) & 255]).fetch_add(1u);
                }
                sycl::group_barrier(grp);
                if (tid == 0) {
                    uint32_t need = sh[2], above = 0;
                    int d = 255;
                    for (; d > 0 && above + hist[d] < need; d--) above += hist[d];
                    sh[2] = need - above;
                    sh[0] = prefix | (static_cast<uint32_t>(d) << shift);
                    sh[1] = mask | (255u << shift);
                }
                sycl::group_barrier(grp);
            }
            const uint32_t Tkey = sh[0];
            const int ties_left = static_cast<int>(sh[2]);
            const int chunk = (nv + WG - 1) / WG, lo = sycl::min(tid * chunk, nv), hi = sycl::min(lo + chunk, nv);
            int above = 0, tie = 0;
            for (int c = lo; c < hi; c++) {
                const uint32_t key = key_of(row[c]);
                above += key > Tkey;
                tie += key == Tkey;
            }
            const int tie_before = sycl::exclusive_scan_over_group(grp, tie, sycl::plus<int>());
            const int take = sycl::max(0, sycl::min(tie, ties_left - tie_before));
            const int out_before = sycl::exclusive_scan_over_group(grp, above + take, sycl::plus<int>());
            int o = out_before, seen = 0;
            for (int c = lo; c < hi; c++) {
                const uint32_t key = key_of(row[c]);
                if (key > Tkey) dst[o++] = c;
                else if (key == Tkey && seen++ < take) dst[o++] = c;
            }
            if (tid == 0) cnt[t] = need0;
        });
    });
}

// ---- Matrix policies for MQA-16 flash attention ----------------------------------------------------------------------------
template <class U> inline auto GP(const U *p) { return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p); }
template <class U> inline auto LP(U *p) { return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p); }

struct Xmx {
    static constexpr bool LARGE_GRF = true;
    using A = mxe::joint_matrix<sycl::sub_group, half, mxe::use::a, 16, 16, mxe::layout::row_major>;
    using Br = mxe::joint_matrix<sycl::sub_group, half, mxe::use::b, 16, 16, mxe::layout::row_major>;
    using Bp = mxe::joint_matrix<sycl::sub_group, half, mxe::use::b, 16, 16, mxe::layout::ext_intel_packed>;
    using C = mxe::joint_matrix<sycl::sub_group, float, mxe::use::accumulator, 16, 16>;
    static void zero(sycl::sub_group sg, C &c) { mxe::joint_matrix_fill(sg, c, 0.0f); }
    static void a_global(sycl::sub_group sg, A &a, const half *p, int st) { mxe::joint_matrix_load(sg, a, GP(p), st); }
    static void a_local(sycl::sub_group sg, A &a, const half *p, int st) { mxe::joint_matrix_load(sg, a, LP(const_cast<half *>(p)), st); }
    static void bp_local(sycl::sub_group sg, Bp &b, const half *p, int st) { mxe::joint_matrix_load(sg, b, LP(const_cast<half *>(p)), st); }
    static void br_global(sycl::sub_group sg, Br &b, const half *p, int st) { mxe::joint_matrix_load(sg, b, GP(p), st); }
    static void br_local(sycl::sub_group sg, Br &b, const half *p, int st) { mxe::joint_matrix_load(sg, b, LP(const_cast<half *>(p)), st); }
    template <class B> static void mad(sycl::sub_group sg, C &c, const A &a, const B &b) { mxe::joint_matrix_mad(sg, c, a, b, c); }
    static void store(sycl::sub_group sg, C &c, float *p, int st) { mxe::joint_matrix_store(sg, c, LP(p), st, mxe::layout::row_major); }
    static void load(sycl::sub_group sg, C &c, float *p, int st) { mxe::joint_matrix_load(sg, c, LP(p), st, mxe::layout::row_major); }
};

struct Emu {
    static constexpr bool LARGE_GRF = false;
    struct A { const half *p; int st; };
    struct Br { const half *p; int st; };
    struct Bp { const half *p; int st; };
    struct C { float v[16]; };
    static void zero(sycl::sub_group, C &c) { for (int i = 0; i < 16; i++) c.v[i] = 0.0f; }
    static void a_global(sycl::sub_group, A &a, const half *p, int st) { a = {p, st}; }
    static void a_local(sycl::sub_group, A &a, const half *p, int st) { a = {p, st}; }
    static void bp_local(sycl::sub_group, Bp &b, const half *p, int st) { b = {p, st}; }
    static void br_global(sycl::sub_group, Br &b, const half *p, int st) { b = {p, st}; }
    static void br_local(sycl::sub_group, Br &b, const half *p, int st) { b = {p, st}; }
    static void mad(sycl::sub_group sg, C &c, const A &a, const Bp &b) {
        const int n = static_cast<int>(sg.get_local_linear_id());
        for (int i = 0; i < 16; i++)
            for (int k = 0; k < 16; k++) c.v[i] += static_cast<float>(a.p[i * a.st + k]) * static_cast<float>(b.p[(k / 2) * b.st + 2 * n + (k & 1)]);
    }
    static void mad(sycl::sub_group sg, C &c, const A &a, const Br &b) {
        const int n = static_cast<int>(sg.get_local_linear_id());
        for (int i = 0; i < 16; i++)
            for (int k = 0; k < 16; k++) c.v[i] += static_cast<float>(a.p[i * a.st + k]) * static_cast<float>(b.p[k * b.st + n]);
    }
    static void store(sycl::sub_group sg, C &c, float *p, int st) { for (int i = 0; i < 16; i++) p[i * st + sg.get_local_linear_id()] = c.v[i]; }
    static void load(sycl::sub_group sg, C &c, float *p, int st) { for (int i = 0; i < 16; i++) c.v[i] = p[i * st + sg.get_local_linear_id()]; }
};

// MQA-16 flash attention: 16 query heads, 1 KV head, head_dim = 256.
// Dense causal when cells == nullptr (len = pos0 + t + 1, cell j = j).
// Sparse cell-list when cells != nullptr (len = cnt[t], cell j = cells[t * max_cells + j]).
template <class M>
inline void attn_mqa16(sycl::queue &q, const float *qv, const half *kk, const half *kv,
                       const int *cells, const int *cnt, float *out, float *ws,
                       int n, int pos0, int n_ctx, int max_cells, int nsmax) {
    const size_t groups = static_cast<size_t>(n) * nsmax;
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint8_t, 1> lm(LOCAL, h);
        const auto kernel = [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const int tid = static_cast<int>(it.get_local_id(0)), sgi = tid / 16, lane = tid % 16;
            const int g = static_cast<int>(it.get_group(0));
            const int t = g / nsmax, sp = g % nsmax;
            const int len = cells ? cnt[t] : (pos0 + t + 1);
            const int ns = splits(len, nsmax);
            if (sp >= ns) return;
            const int chunk = ((len + ns - 1) / ns + BK - 1) / BK * BK;
            const int c_begin = sp * chunk, c_end = sycl::min(len, c_begin + chunk);
            const int nblk = c_end > c_begin ? (c_end - c_begin + BK - 1) / BK : 0;
            const float scale = 1.0f / sycl::sqrt(static_cast<float>(D));
            const int *cl = cells ? (cells + static_cast<size_t>(t) * max_cells) : nullptr;
            auto cell_at = [&](int idx) -> int { return cl ? cl[idx] : idx; };

            uint8_t *base = lm.get_multi_ptr<sycl::access::decorated::no>().get();
            float *S = reinterpret_cast<float *>(base + o_s);
            half *Phi = reinterpret_cast<half *>(base + o_phi), *Plo = reinterpret_cast<half *>(base + o_plo);
            float *mxs = reinterpret_cast<float *>(base + o_mx), *sums = reinterpret_cast<float *>(base + o_sum);
            float *mrun = reinterpret_cast<float *>(base + o_m), *lrun = reinterpret_cast<float *>(base + o_l), *alph = reinterpret_cast<float *>(base + o_al);
            half *Qh = reinterpret_cast<half *>(base + o_q), *Ql = Qh + D * NQ;
            half *kst = reinterpret_cast<half *>(base + o_kst + static_cast<size_t>(sgi) * sz_kst);
            half *vst = reinterpret_cast<half *>(base + o_vst + static_cast<size_t>(sgi) * sz_vst);
            float *rst = reinterpret_cast<float *>(vst);

            for (int idx = tid; idx < D * NQ; idx += T) {
                const int j = idx / D, d = idx % D;
                const float val = qv[(static_cast<size_t>(t) * NQ + j) * D + d];
                const half hi = static_cast<half>(val);
                const int at = (d / 2) * 2 * NQ + 2 * j + (d & 1);
                Qh[at] = hi;
                Ql[at] = static_cast<half>(val - static_cast<float>(hi));
            }
            if (tid < NQ) { mrun[tid] = -INFINITY; lrun[tid] = 0.0f; }
            const int jq = tid % NQ, cgi = tid / NQ;
            float lcomp = 0.0f;
            typename M::C acc[NN];
            _Pragma("unroll") for (int i = 0; i < NN; i++) M::zero(sg, acc[i]);
            sycl::group_barrier(it.get_group());

            for (int b = 0; b < nblk; b++) {
                const int cb = c_begin + b * BK;
                // ---- Phase 1: S^T[entry][qhead] = K[cell] . q
                for (int u = sgi; u < GR; u += SGS) {
                    const int j0 = cb + u * 16;
                    if (j0 >= c_end) continue;
                    const bool run = j0 + 16 <= len && (!cl || cl[j0 + 15] - cl[j0] == 15);
                    if (!run) {
                        const bool live = j0 + lane < len;
                        const int cell = live ? cell_at(j0 + lane) : 0;
                        const uint32_t *src = reinterpret_cast<const uint32_t *>(kk + static_cast<size_t>(cell) * D);
                        uint32_t *dst = reinterpret_cast<uint32_t *>(kst + lane * D);
                        for (int w = 0; w < D / 16; w++) {
                            sycl::vec<uint32_t, 8> x(0u);
                            if (live) x.load(w, GP(src));
                            x.store(w, LP(dst));
                        }
                        sycl::group_barrier(sg);
                    }
                    typename M::C cs;
                    M::zero(sg, cs);
                    for (int ks = 0; ks < D / 16; ks++) {
                        typename M::A ka;
                        if (run) M::a_global(sg, ka, kk + static_cast<size_t>(cell_at(j0)) * D + ks * 16, D);
                        else M::a_local(sg, ka, kst + ks * 16, D);
                        typename M::Bp bh, bl;
                        M::bp_local(sg, bh, Qh + (ks * 8) * 2 * NQ, 2 * NQ);
                        M::bp_local(sg, bl, Ql + (ks * 8) * 2 * NQ, 2 * NQ);
                        M::mad(sg, cs, ka, bh);
                        M::mad(sg, cs, ka, bl);
                    }
                    M::store(sg, cs, S + (u * 16) * NQ, NQ);
                }
                sycl::group_barrier(it.get_group());
                // ---- Phase 2: online softmax over all 16 query heads
                float sv[CPT], ml = -INFINITY;
                for (int i = 0; i < CPT; i++) {
                    const int c = cgi * CPT + i;
                    const float val = S[c * NQ + jq] * scale;
                    sv[i] = val;
                    if (cb + c < c_end) ml = sycl::fmax(ml, val);
                }
                mxs[cgi * NQ + jq] = ml;
                sycl::group_barrier(it.get_group());
                float mnew = mrun[jq];
                const float mold = mnew;
                for (int c2 = 0; c2 < CG; c2++) mnew = sycl::fmax(mnew, mxs[c2 * NQ + jq]);
                float sum = 0.0f;
                for (int i = 0; i < CPT; i++) {
                    const int c = cgi * CPT + i;
                    const float p = cb + c < c_end ? exp_fast(sv[i] - mnew) : 0.0f;
                    sum += p;
                    const float ps = p * PSCALE;
                    const half hi = static_cast<half>(ps);
                    Phi[jq * PLD + c] = hi;
                    Plo[jq * PLD + c] = static_cast<half>(ps - static_cast<float>(hi));
                }
                sums[cgi * NQ + jq] = sum;
                sycl::group_barrier(it.get_group());
                if (cgi == 0) {
                    const float alpha = mnew == -INFINITY ? 1.0f : exp_acc(mold - mnew);
                    float l = lrun[jq] * alpha;
                    lcomp *= alpha;
                    for (int c2 = 0; c2 < CG; c2++) {
                        const float yy = sums[c2 * NQ + jq] - lcomp, tt = l + yy;
                        lcomp = (tt - l) - yy;
                        l = tt;
                    }
                    lrun[jq] = l;
                    mrun[jq] = mnew;
                    alph[jq] = alpha;
                }
                sycl::group_barrier(it.get_group());
                // ---- Phase 3: O = alpha * O + P V for all 16 query heads
                if (b > 0) {
                    _Pragma("unroll") for (int nn = 0; nn < NN; nn++) {
                        M::store(sg, acc[nn], rst, 16);
                        sycl::group_barrier(sg);
                        for (int i = 0; i < 16; i++) rst[i * 16 + lane] *= alph[i];
                        sycl::group_barrier(sg);
                        M::load(sg, acc[nn], rst, 16);
                        sycl::group_barrier(sg);
                    }
                }
                const int nks = (sycl::min(c_end, cb + BK) - cb + 15) / 16;
                for (int ks = 0; ks < nks; ks++) {
                    const int j0 = cb + ks * 16;
                    const bool run = j0 + 16 <= len && (!cl || cl[j0 + 15] - cl[j0] == 15);
                    _Pragma("unroll") for (int nn = 0; nn < NN; nn++) {
                        const int dim0 = sgi * DPS + nn * 16;
                        const size_t slice = static_cast<size_t>(dim0 / 32), off = static_cast<size_t>(dim0 % 32);
                        const half *Vb = kv + slice * n_ctx * 32;
                        typename M::Br bv;
                        if (!run) {
                            const bool live = j0 + lane < len;
                            sycl::vec<uint32_t, 8> x(0u);
                            if (live) x.load(0, GP(reinterpret_cast<const uint32_t *>(Vb + static_cast<size_t>(cell_at(j0 + lane)) * 32 + off)));
                            x.store(0, LP(reinterpret_cast<uint32_t *>(vst + nn * 256 + lane * 16)));
                            sycl::group_barrier(sg);
                            M::br_local(sg, bv, vst + nn * 256, 16);
                        } else {
                            M::br_global(sg, bv, Vb + static_cast<size_t>(cell_at(j0)) * 32 + off, 32);
                        }
                        typename M::A ph, pl;
                        M::a_local(sg, ph, Phi + ks * 16, PLD);
                        M::a_local(sg, pl, Plo + ks * 16, PLD);
                        M::mad(sg, acc[nn], ph, bv);
                        M::mad(sg, acc[nn], pl, bv);
                    }
                    sycl::group_barrier(it.get_group());
                }
            }
            // ---- Epilogue: 16 query heads -> out or split-K partial buffer
            float *w = ns > 1 ? ws + (static_cast<size_t>(t) * nsmax + sp) * (NQ * (D + 2)) : nullptr;
            if (ns > 1 && tid < NQ) { w[tid] = mrun[tid]; w[NQ + tid] = lrun[tid]; }
            float *Ost = S;
            sycl::group_barrier(it.get_group());
            _Pragma("unroll") for (int nn = 0; nn < NN; nn++) M::store(sg, acc[nn], Ost + sgi * DPS + nn * 16, D);
            sycl::group_barrier(it.get_group());
            for (int idx = tid; idx < NQ * D; idx += T) {
                const int j = idx / D, d = idx % D;
                if (ns == 1) out[(static_cast<size_t>(t) * NQ + j) * D + d] = lrun[j] > 0.0f ? Ost[idx] / (lrun[j] * PSCALE) : 0.0f;
                else w[2 * NQ + static_cast<size_t>(j) * D + d] = Ost[idx] / PSCALE;
            }
        };
        if constexpr (M::LARGE_GRF)
            h.parallel_for(sycl::nd_range<1>(groups * T, T),
                           sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>}, kernel);
        else
            h.parallel_for(sycl::nd_range<1>(groups * T, T), kernel);
    });
}

inline void reduce_mqa16(sycl::queue &q, const float *ws, const int *cnt, float *out, int n, int pos0, int nsmax) {
    const size_t groups = static_cast<size_t>(n) * NQ;
    q.parallel_for(sycl::nd_range<1>(groups * D, D), [=](sycl::nd_item<1> it) {
        const int g = static_cast<int>(it.get_group(0)), d = static_cast<int>(it.get_local_id(0));
        const int j = g % NQ, t = g / NQ;
        const int len = cnt ? cnt[t] : (pos0 + t + 1);
        const int ns = splits(len, nsmax);
        if (ns == 1) return;
        const float *w0 = ws + static_cast<size_t>(t) * nsmax * (NQ * (D + 2));
        float M = -INFINITY;
        for (int s = 0; s < ns; s++) M = sycl::fmax(M, w0[static_cast<size_t>(s) * (NQ * (D + 2)) + j]);
        float num = 0.0f, den = 0.0f;
        for (int s = 0; s < ns; s++) {
            const float *w = w0 + static_cast<size_t>(s) * (NQ * (D + 2));
            const float ms = w[j];
            const float wt = ms == -INFINITY ? 0.0f : exp_acc(ms - M);
            den += wt * w[NQ + j];
            num += wt * w[2 * NQ + static_cast<size_t>(j) * D + d];
        }
        out[(static_cast<size_t>(t) * NQ + j) * D + d] = num / den;
    });
}

} // namespace nc_dsa
