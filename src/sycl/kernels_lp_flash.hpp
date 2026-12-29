// LP-B2 (draft): the attention of the long prompts over a cell list, flash style: the split-K / online-softmax design of kernels_attn.cpp's attn_flash (docs/dev/sycl-attention.md) with the K, V loads going through
// the token's list cells[t][0 .. cnt[t]) (the picked blocks and the token's own incomplete block, kernels_lp.hpp's idx_cells). Same arguments and layouts as lp::attn_list, which is its plain reference.
//
// A work-group owns ONE token, one KV head (its 8 query heads) and, in split-K mode, a range of the LIST. The tile is one token (TQ = 1): every token has its own list, so no K load is shared between tokens. In
// phase 1 the query heads are the columns of a 4 x 16 x 16 half product and the device refuses B operands with 8 and with 32 columns, so phases 1 and 2 compute 16 query columns, the 8 heads twice (columns 8..15 repeat
// 0..7). In phase 3 the query heads are the rows of P, so phase 3 uses 8 x 16 x 16 products on rows 0..7 only (the A operand and the accumulators have 8 rows). Per block of BK = 128 list entries, 8 sub-groups:
//   phase 1   S^T[entry][query] = K[cells[entry]][:] . q[:]   a 16-entry group a sub-group, as four products of 4 rows. 4 cells that are consecutive (the list is ascending and distinct, so first and last differ
//             by 3; every picked block is) are loaded in place, without a copy. Others (the token's last 1 to 3 cells, and lists that are not made of blocks) are staged in the sub-group's tile of phase 3, half a row
//             at a time. Keys::GATHER is the kernel of before, kept as the reference: 16 rows a product, in place when all 16 cells are consecutive, else copied into 8 KiB of local memory a sub-group first. A score
//             is the same sum of the same products in both, so the outputs are bit-equal; without the copies' 64 KiB two work-groups fit in the local memory of a core, which is most of what the change gains.
//   phase 2   online softmax per query column, masked to the entries of this split (all of which are < cnt[t]).
//   phase 3   O = alpha * O + P V for the 8 heads (rows 0..7 of P), the V rows of a 16-entry group in place when its 16 cells are consecutive, else gathered into local memory (one load a lane).
// The splits of a token depend on its own list alone (max(1, min(NSMAX, cnt / 512))), so a token's result does not depend on the other tokens of the batch. Q^T is packed into local memory by the work-group
// itself (no pre-pass). The matrix operations are a policy: XMX (joint_matrix, the laptop's GPU) and Emu (the same element layouts in plain loops, for a device with no matrix engine: carl's OpenCL CPU
// device). Everything else (lists, offsets, staging, softmax, rescale, splits, reduction) is the one source for both.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "kernels_lp.hpp"

namespace lp {
namespace flash {

namespace mxe = sycl::ext::oneapi::experimental::matrix;

constexpr int D = 256, NQ = 16, BK = 128, SGS = 8, T = SGS * 16, CG = T / NQ, CPT = BK / CG, GR = BK / 16, DPS = D / SGS, NN = DPS / 16, PLD = BK + 2, NSMAX = 4;
constexpr float PSCALE = 2048.0f; // p is split as halves of 2048 * p, so the low half stays normal
static_assert(T % NQ == 0 && BK % CG == 0 && BK % 16 == 0 && D % SGS == 0 && DPS % 16 == 0 && PLD % 2 == 0, "tile");

constexpr size_t al(size_t b) { return (b + 63) / 64 * 64; }
constexpr size_t o_s = 0, sz_s = static_cast<size_t>(BK) * NQ * 4;
constexpr size_t o_phi = al(o_s + sz_s), sz_p = static_cast<size_t>(NQ) * PLD * 2;
constexpr size_t o_plo = al(o_phi + sz_p);
constexpr size_t o_mx = al(o_plo + sz_p), sz_cg = static_cast<size_t>(CG) * NQ * 4;
constexpr size_t o_sum = al(o_mx + sz_cg);
constexpr size_t o_m = al(o_sum + sz_cg), o_l = al(o_m + NQ * 4), o_al = al(o_l + NQ * 4);
constexpr size_t o_q = al(o_al + NQ * 4), sz_q = static_cast<size_t>(D) * NQ * 2;       // Q^T hi, then lo
constexpr size_t o_kst = al(o_q + 2 * sz_q), sz_kst = static_cast<size_t>(16) * D * 2;  // a sub-group's gathered K rows (Keys::GATHER only)
constexpr size_t sz_vst = static_cast<size_t>(NN) * 256 * 2 > 1024 ? static_cast<size_t>(NN) * 512 : 1024; // gathered V tiles, and in turn the rescale tile and (Keys::BLOCKS) 4 staged half rows of K
enum class Keys { BLOCKS, GATHER }; // how phase 1 reads the keys (above)
constexpr size_t o_vst(Keys k) { return k == Keys::GATHER ? al(o_kst + SGS * sz_kst) : o_kst; }
constexpr size_t local_bytes(Keys k) { return al(o_vst(k) + SGS * sz_vst); }
static_assert(o_mx - o_s >= 16ull * D * 4, "output stage");
static_assert(local_bytes(Keys::GATHER) <= 131072 - 4096, "local memory");
static_assert(local_bytes(Keys::BLOCKS) < 65536, "two work-groups must fit in the local memory of a core");
static_assert(sz_vst >= 4ull * (D / 2) * 2 && D % 32 == 0, "4 half rows of K fit a sub-group's tile");

inline int splits(int len, int nsmax) { return sycl::max(1, sycl::min(nsmax, len / 512)); }

inline float exp_fast(float x) { // bit-identical to exp_acc where the result is a normal float (kernels_attn.cpp)
    if (!(x > -86.0f)) return lp::exp_acc(x);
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

template <class U> inline auto GP(const U *p) { return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p); }
template <class U> inline auto LP(U *p) { return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p); }

// The matrix unit. A: 16 rows x 16 half, row-major with a row stride. Bp: a 16 x 16 half B operand whose memory is already packed (element (k, n) at (k / 2) * stride + 2n + (k & 1)). Br: a 16 x 16 half B
// operand in row-major memory (element (k, n) at k * stride + n). C: the 16 x 16 fp32 accumulator. A8 and C8: the same with 8 rows (phase 3: the 8 query heads). A4 and C4: with 4 rows (phase 1: a block of 4 cells). Strides are in elements.
struct Xmx {
    static constexpr bool LARGE_GRF = true;
    using A = mxe::joint_matrix<sycl::sub_group, half, mxe::use::a, 16, 16, mxe::layout::row_major>;
    using Br = mxe::joint_matrix<sycl::sub_group, half, mxe::use::b, 16, 16, mxe::layout::row_major>;
    using Bp = mxe::joint_matrix<sycl::sub_group, half, mxe::use::b, 16, 16, mxe::layout::ext_intel_packed>;
    using C = mxe::joint_matrix<sycl::sub_group, float, mxe::use::accumulator, 16, 16>;
    using A8 = mxe::joint_matrix<sycl::sub_group, half, mxe::use::a, 8, 16, mxe::layout::row_major>;
    using C8 = mxe::joint_matrix<sycl::sub_group, float, mxe::use::accumulator, 8, 16>;
    using A4 = mxe::joint_matrix<sycl::sub_group, half, mxe::use::a, 4, 16, mxe::layout::row_major>;
    using C4 = mxe::joint_matrix<sycl::sub_group, float, mxe::use::accumulator, 4, 16>;
    static void zero(sycl::sub_group sg, C &c) { mxe::joint_matrix_fill(sg, c, 0.0f); }
    static void zero(sycl::sub_group sg, C8 &c) { mxe::joint_matrix_fill(sg, c, 0.0f); }
    static void zero(sycl::sub_group sg, C4 &c) { mxe::joint_matrix_fill(sg, c, 0.0f); }
    static void a_global(sycl::sub_group sg, A &a, const half *p, int st) { mxe::joint_matrix_load(sg, a, GP(p), st); }
    static void a_global(sycl::sub_group sg, A4 &a, const half *p, int st) { mxe::joint_matrix_load(sg, a, GP(p), st); }
    static void a_local(sycl::sub_group sg, A4 &a, const half *p, int st) { mxe::joint_matrix_load(sg, a, LP(const_cast<half *>(p)), st); }
    static void a_local(sycl::sub_group sg, A &a, const half *p, int st) { mxe::joint_matrix_load(sg, a, LP(const_cast<half *>(p)), st); }
    static void a_local(sycl::sub_group sg, A8 &a, const half *p, int st) { mxe::joint_matrix_load(sg, a, LP(const_cast<half *>(p)), st); }
    static void bp_local(sycl::sub_group sg, Bp &b, const half *p, int st) { mxe::joint_matrix_load(sg, b, LP(const_cast<half *>(p)), st); }
    static void br_global(sycl::sub_group sg, Br &b, const half *p, int st) { mxe::joint_matrix_load(sg, b, GP(p), st); }
    static void br_local(sycl::sub_group sg, Br &b, const half *p, int st) { mxe::joint_matrix_load(sg, b, LP(const_cast<half *>(p)), st); }
    template <class B> static void mad(sycl::sub_group sg, C &c, const A &a, const B &b) { mxe::joint_matrix_mad(sg, c, a, b, c); }
    template <class B> static void mad(sycl::sub_group sg, C8 &c, const A8 &a, const B &b) { mxe::joint_matrix_mad(sg, c, a, b, c); }
    template <class B> static void mad(sycl::sub_group sg, C4 &c, const A4 &a, const B &b) { mxe::joint_matrix_mad(sg, c, a, b, c); }
    static void store(sycl::sub_group sg, C4 &c, float *p, int st) { mxe::joint_matrix_store(sg, c, LP(p), st, mxe::layout::row_major); }
    static void store(sycl::sub_group sg, C &c, float *p, int st) { mxe::joint_matrix_store(sg, c, LP(p), st, mxe::layout::row_major); }
    static void store(sycl::sub_group sg, C8 &c, float *p, int st) { mxe::joint_matrix_store(sg, c, LP(p), st, mxe::layout::row_major); }
    static void load(sycl::sub_group sg, C &c, float *p, int st) { mxe::joint_matrix_load(sg, c, LP(p), st, mxe::layout::row_major); }
    static void load(sycl::sub_group sg, C8 &c, float *p, int st) { mxe::joint_matrix_load(sg, c, LP(p), st, mxe::layout::row_major); }
};

// The same operations in plain loops: lane n of the sub-group keeps column n of the accumulator.
struct Emu {
    static constexpr bool LARGE_GRF = false;
    struct A { const half *p; int st; };
    struct Br { const half *p; int st; };
    struct Bp { const half *p; int st; };
    struct C { float v[16]; };
    struct A8 { const half *p; int st; };
    struct C8 { float v[8]; };
    struct A4 { const half *p; int st; };
    struct C4 { float v[4]; };
    static void zero(sycl::sub_group, C4 &c) { for (int i = 0; i < 4; i++) c.v[i] = 0.0f; }
    static void a_global(sycl::sub_group, A4 &a, const half *p, int st) { a = {p, st}; }
    static void a_local(sycl::sub_group, A4 &a, const half *p, int st) { a = {p, st}; }
    static void mad(sycl::sub_group sg, C4 &c, const A4 &a, const Bp &b) {
        const int n = static_cast<int>(sg.get_local_linear_id());
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < 16; k++) c.v[i] += static_cast<float>(a.p[i * a.st + k]) * static_cast<float>(b.p[(k / 2) * b.st + 2 * n + (k & 1)]);
    }
    static void store(sycl::sub_group sg, C4 &c, float *p, int st) { for (int i = 0; i < 4; i++) p[i * st + sg.get_local_linear_id()] = c.v[i]; }
    static void zero(sycl::sub_group, C &c) { for (int i = 0; i < 16; i++) c.v[i] = 0.0f; }
    static void zero(sycl::sub_group, C8 &c) { for (int i = 0; i < 8; i++) c.v[i] = 0.0f; }
    static void a_global(sycl::sub_group, A &a, const half *p, int st) { a = {p, st}; }
    static void a_local(sycl::sub_group, A &a, const half *p, int st) { a = {p, st}; }
    static void a_local(sycl::sub_group, A8 &a, const half *p, int st) { a = {p, st}; }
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
    static void mad(sycl::sub_group sg, C8 &c, const A8 &a, const Br &b) {
        const int n = static_cast<int>(sg.get_local_linear_id());
        for (int i = 0; i < 8; i++)
            for (int k = 0; k < 16; k++) c.v[i] += static_cast<float>(a.p[i * a.st + k]) * static_cast<float>(b.p[k * b.st + n]);
    }
    static void store(sycl::sub_group sg, C &c, float *p, int st) { for (int i = 0; i < 16; i++) p[i * st + sg.get_local_linear_id()] = c.v[i]; }
    static void store(sycl::sub_group sg, C8 &c, float *p, int st) { for (int i = 0; i < 8; i++) p[i * st + sg.get_local_linear_id()] = c.v[i]; }
    static void load(sycl::sub_group sg, C &c, float *p, int st) { for (int i = 0; i < 16; i++) c.v[i] = p[i * st + sg.get_local_linear_id()]; }
    static void load(sycl::sub_group sg, C8 &c, float *p, int st) { for (int i = 0; i < 8; i++) c.v[i] = p[i * st + sg.get_local_linear_id()]; }
};

// Floats of split partials for n tokens: per (token, KV head, split) 8 x (m, l) and 8 x D values of O.
inline size_t ws_floats(int n, int kv_heads, int nsmax) { return nsmax > 1 ? static_cast<size_t>(n) * kv_heads * nsmax * 8 * (D + 2) : 0; }
// The most splits a token of a model with lists of at most max_cells entries can have.
inline int nsplit_max(int max_cells) { return max_cells / 512 < 1 ? 1 : max_cells / 512 > NSMAX ? NSMAX : max_cells / 512; }

template <class M, Keys KEYS> inline void attn_tokens(sycl::queue &q, const float *qv, const half *kk, const half *kv, const int *cells, const int *cnt, float *out, float *ws, int n, int kv_heads, int n_ctx, int max_cells,
                                           int nsmax) {
    const size_t groups = static_cast<size_t>(n) * kv_heads * nsmax;
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint8_t, 1> lm(local_bytes(KEYS), h);
        const auto kernel = [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const int tid = static_cast<int>(it.get_local_id(0)), sgi = tid / 16, lane = tid % 16;
            const int g = static_cast<int>(it.get_group(0));
            const int t = g / (kv_heads * nsmax), kh = (g / nsmax) % kv_heads, sp = g % nsmax;
            const int len = cnt[t], ns = splits(len, nsmax);
            if (sp >= ns) return; // the whole group: no barrier is left behind
            const int chunk = ((len + ns - 1) / ns + BK - 1) / BK * BK;
            const int c_begin = sp * chunk, c_end = sycl::min(len, c_begin + chunk);
            const int nblk = c_end > c_begin ? (c_end - c_begin + BK - 1) / BK : 0;
            const float scale = 1.0f / sycl::sqrt(static_cast<float>(D));
            const int heads = 8 * kv_heads;
            const int *cl = cells + static_cast<size_t>(t) * max_cells;
            const half *Kb = kk + static_cast<size_t>(kh) * n_ctx * D;

            uint8_t *base = lm.get_multi_ptr<sycl::access::decorated::no>().get();
            float *S = reinterpret_cast<float *>(base + o_s);
            half *Phi = reinterpret_cast<half *>(base + o_phi), *Plo = reinterpret_cast<half *>(base + o_plo);
            float *mxs = reinterpret_cast<float *>(base + o_mx), *sums = reinterpret_cast<float *>(base + o_sum);
            float *mrun = reinterpret_cast<float *>(base + o_m), *lrun = reinterpret_cast<float *>(base + o_l), *alph = reinterpret_cast<float *>(base + o_al);
            half *Qh = reinterpret_cast<half *>(base + o_q), *Ql = Qh + D * NQ;
            [[maybe_unused]] half *kst = reinterpret_cast<half *>(base + o_kst + static_cast<size_t>(sgi) * sz_kst); // Keys::GATHER only: Keys::BLOCKS has no such memory
            half *vst = reinterpret_cast<half *>(base + o_vst(KEYS) + static_cast<size_t>(sgi) * sz_vst);
            float *rst = reinterpret_cast<float *>(vst);

            for (int idx = tid; idx < D * NQ; idx += T) { // Q^T hi / lo, packed for the B operand of phase 1: query column j is head j % 8 (columns 8..15 repeat 0..7)
                const int j = idx / D, d = idx % D;
                const float v = qv[(static_cast<size_t>(t) * heads + static_cast<size_t>(kh) * 8 + j % 8) * D + d];
                const half hi = static_cast<half>(v);
                const int at = (d / 2) * 2 * NQ + 2 * j + (d & 1);
                Qh[at] = hi;
                Ql[at] = static_cast<half>(v - static_cast<float>(hi));
            }
            if (tid < NQ) {
                mrun[tid] = -INFINITY;
                lrun[tid] = 0.0f;
            }
            const int jq = tid % NQ, cgi = tid / NQ; // phase 2 owner of query column jq, entries cgi * CPT ..

            float lcomp = 0.0f; // Kahan compensation of lrun, owned by the cgi == 0 threads
            typename M::C8 acc[NN]; // O of the 8 query heads: rows 0..7 of P
            _Pragma("unroll") for (int i = 0; i < NN; i++) M::zero(sg, acc[i]);
            sycl::group_barrier(it.get_group());

            for (int b = 0; b < nblk; b++) {
                const int cb = c_begin + b * BK; // list index of the block's first entry
                // ---- phase 1
                for (int u = sgi; u < GR; u += SGS) {
                    const int j0 = cb + u * 16;
                    if (j0 >= c_end) continue;
                    if constexpr (KEYS == Keys::BLOCKS) {
                        const int own = j0 + lane < len ? cl[j0 + lane] : -1; // the cell of this lane's entry
                        int first[4]; // of each 4 entries: the first cell, and whether the 4 are consecutive cells of the list
                        bool block[4];
                        _Pragma("unroll") for (int i = 0; i < 4; i++) {
                            first[i] = sycl::select_from_group(sg, own, i * 4);
                            block[i] = sycl::select_from_group(sg, own, i * 4 + 3) - first[i] == 3;
                        }
                        float *Su = S + (u * 16) * NQ;
                        if (block[0] && block[1] && block[2] && block[3]) {
                            typename M::C4 cs[4];
                            _Pragma("unroll") for (int i = 0; i < 4; i++) M::zero(sg, cs[i]);
                            for (int ks = 0; ks < D / 16; ks++) {
                                typename M::Bp bh, bl;
                                M::bp_local(sg, bh, Qh + (ks * 8) * 2 * NQ, 2 * NQ);
                                M::bp_local(sg, bl, Ql + (ks * 8) * 2 * NQ, 2 * NQ);
                                typename M::A4 ka[4];
                                _Pragma("unroll") for (int i = 0; i < 4; i++) M::a_global(sg, ka[i], Kb + static_cast<size_t>(first[i]) * D + ks * 16, D);
                                _Pragma("unroll") for (int i = 0; i < 4; i++) {
                                    M::mad(sg, cs[i], ka[i], bh);
                                    M::mad(sg, cs[i], ka[i], bl);
                                }
                            }
                            _Pragma("unroll") for (int i = 0; i < 4; i++) M::store(sg, cs[i], Su + i * 4 * NQ, NQ);
                            continue;
                        }
                        for (int i = 0; i < 4 && j0 + i * 4 < len; i++) { // one product after the other; rows of S past the list stay unwritten or hold products of zero rows: phase 2 masks them
                            const int at = sycl::select_from_group(sg, own, i * 4), row = lane / 4, cell = sycl::select_from_group(sg, own, i * 4 + row);
                            const bool in = sycl::select_from_group(sg, own, i * 4 + 3) - at == 3;
                            typename M::C4 cs;
                            M::zero(sg, cs);
                            for (int hd = 0; hd < 2; hd++) { // the halves of a row
                                if (!in) { // lane r copies 32 halves (64 bytes, in two loads) of row r / 4; a row past the list is zero and is not read. A deliberate word copy of half data, as the gather's below
                                    const bool live = cell >= 0;
                                    const uint32_t *src = reinterpret_cast<const uint32_t *>(Kb + static_cast<size_t>(live ? cell : 0) * D + hd * (D / 2) + lane % 4 * (D / 8));
                                    uint32_t *dst = reinterpret_cast<uint32_t *>(vst + row * (D / 2) + lane % 4 * (D / 8));
                                    for (int w = 0; w < D / 128; w++) {
                                        sycl::vec<uint32_t, 8> x(0u);
                                        if (live) x.load(w, GP(src));
                                        x.store(w, LP(dst));
                                    }
                                    sycl::group_barrier(sg);
                                }
                                for (int k = 0; k < D / 32; k++) {
                                    const int ks = hd * (D / 32) + k;
                                    typename M::A4 ka;
                                    if (in) M::a_global(sg, ka, Kb + static_cast<size_t>(at) * D + ks * 16, D);
                                    else M::a_local(sg, ka, vst + k * 16, D / 2);
                                    typename M::Bp bh, bl;
                                    M::bp_local(sg, bh, Qh + (ks * 8) * 2 * NQ, 2 * NQ);
                                    M::bp_local(sg, bl, Ql + (ks * 8) * 2 * NQ, 2 * NQ);
                                    M::mad(sg, cs, ka, bh);
                                    M::mad(sg, cs, ka, bl);
                                }
                                sycl::group_barrier(sg); // the tile is used again
                            }
                            M::store(sg, cs, Su + i * 4 * NQ, NQ);
                        }
                    } else {
                        const bool run = j0 + 16 <= len && cl[j0 + 15] - cl[j0] == 15; // 16 consecutive cells
                        if (!run) { // lane r copies row r, 16 halves (8 words) a load; a row past the list is zero. A deliberate word copy of half data: K and the local staging memory must be 4-byte aligned (USM allocations and the local accessor are)
                            const bool live = j0 + lane < len; // key row
                            int cell = 0;
                            if (live) cell = cl[j0 + lane];
                            const uint32_t *src = reinterpret_cast<const uint32_t *>(Kb + static_cast<size_t>(cell) * D);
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
                            if (run) M::a_global(sg, ka, Kb + static_cast<size_t>(cl[j0]) * D + ks * 16, D);
                            else M::a_local(sg, ka, kst + ks * 16, D);
                            typename M::Bp bh, bl;
                            M::bp_local(sg, bh, Qh + (ks * 8) * 2 * NQ, 2 * NQ);
                            M::bp_local(sg, bl, Ql + (ks * 8) * 2 * NQ, 2 * NQ);
                            M::mad(sg, cs, ka, bh);
                            M::mad(sg, cs, ka, bl);
                        }
                        M::store(sg, cs, S + (u * 16) * NQ, NQ);
                    }
                }
                sycl::group_barrier(it.get_group());
                // ---- phase 2
                float sv[CPT];
                float ml = -INFINITY;
                for (int i = 0; i < CPT; i++) {
                    const int c = cgi * CPT + i;
                    const float v = S[c * NQ + jq] * scale;
                    sv[i] = v;
                    if (cb + c < c_end) ml = sycl::fmax(ml, v);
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
                    const float alpha = mnew == -INFINITY ? 1.0f : lp::exp_acc(mold - mnew);
                    float l = lrun[jq] * alpha;
                    lcomp *= alpha;
                    for (int c2 = 0; c2 < CG; c2++) {
                        const float y = sums[c2 * NQ + jq] - lcomp, tt = l + y;
                        lcomp = (tt - l) - y;
                        l = tt;
                    }
                    lrun[jq] = l;
                    mrun[jq] = mnew;
                    alph[jq] = alpha;
                }
                sycl::group_barrier(it.get_group());
                // ---- phase 3
                if (b > 0) { // the maximum moved: rescale the accumulator (store / scale / load, as attn_flash)
                    _Pragma("unroll") for (int nn = 0; nn < NN; nn++) {
                        M::store(sg, acc[nn], rst, 16);
                        sycl::group_barrier(sg);
                        for (int i = 0; i < 8; i++) rst[i * 16 + lane] *= alph[i];
                        sycl::group_barrier(sg);
                        M::load(sg, acc[nn], rst, 16);
                        sycl::group_barrier(sg);
                    }
                }
                const int nks = (sycl::min(c_end, cb + BK) - cb + 15) / 16;
                for (int ks = 0; ks < nks; ks++) {
                    const int j0 = cb + ks * 16;
                    const bool run = j0 + 16 <= len && cl[j0 + 15] - cl[j0] == 15;
                    _Pragma("unroll") for (int nn = 0; nn < NN; nn++) {
                        const int dim0 = sgi * DPS + nn * 16;
                        const size_t slice = static_cast<size_t>(dim0 / 32), off = static_cast<size_t>(dim0 % 32);
                        const half *Vb = kv + (static_cast<size_t>(kh) * (D / 32) + slice) * n_ctx * 32;
                        typename M::Br bv;
                        if (!run) { // lane r copies the 16 halves of row r in one load; a row past the list is zero. A deliberate word copy of half data: V and the local staging memory must be 4-byte aligned (USM allocations and the local accessor are)
                            const bool live = j0 + lane < len; // value row
                            sycl::vec<uint32_t, 8> x(0u);
                            if (live) x.load(0, GP(reinterpret_cast<const uint32_t *>(Vb + static_cast<size_t>(cl[j0 + lane]) * 32 + off)));
                            x.store(0, LP(reinterpret_cast<uint32_t *>(vst + nn * 256 + lane * 16)));
                            sycl::group_barrier(sg);
                            M::br_local(sg, bv, vst + nn * 256, 16);
                        } else {
                            M::br_global(sg, bv, Vb + static_cast<size_t>(cl[j0]) * 32 + off, 32);
                        }
                        typename M::A8 ph, pl; // rows 0..7 of P: the 8 query heads
                        M::a_local(sg, ph, Phi + ks * 16, PLD);
                        M::a_local(sg, pl, Plo + ks * 16, PLD);
                        M::mad(sg, acc[nn], ph, bv);
                        M::mad(sg, acc[nn], pl, bv);
                    }
                    sycl::group_barrier(sg); // the next group reuses the gathered tiles
                }
            }
            // ---- epilogue: the 8 heads through the output stage (S .. Plo, 8 x D floats)
            float *w = ns > 1 ? ws + (static_cast<size_t>(t * kv_heads + kh) * nsmax + sp) * (8 * (D + 2)) : nullptr;
            if (ns > 1 && tid < 8) {
                w[tid] = mrun[tid];
                w[8 + tid] = lrun[tid];
            }
            float *Ost = S;
            sycl::group_barrier(it.get_group());
            _Pragma("unroll") for (int nn = 0; nn < NN; nn++) M::store(sg, acc[nn], Ost + sgi * DPS + nn * 16, D);
            sycl::group_barrier(it.get_group());
            for (int idx = tid; idx < 8 * D; idx += T) {
                const int j = idx / D, d = idx % D;
                if (ns == 1) out[(static_cast<size_t>(t) * heads + static_cast<size_t>(kh) * 8 + j) * D + d] = lrun[j] > 0.0f ? Ost[idx] / (lrun[j] * PSCALE) : 0.0f;
                else w[16 + static_cast<size_t>(j) * D + d] = Ost[idx] / PSCALE;
            }
        };
        // the large register file is a GPU build option: a CPU device refuses to build a kernel that asks for it
        if constexpr (M::LARGE_GRF)
            h.parallel_for(sycl::nd_range<1>(groups * T, T), sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>}, kernel);
        else
            h.parallel_for(sycl::nd_range<1>(groups * T, T), kernel);
    });
}

// out = sum_s w_s O_s / sum_s w_s l_s, w_s = exp(m_s - max m), for the tokens with more than one split (attn_reduce of kernels_attn.cpp). One work-group a (token, KV head, query head), a lane a dim.
inline void reduce(sycl::queue &q, const float *ws, const int *cnt, float *out, int n, int kv_heads, int nsmax) {
    const size_t groups = static_cast<size_t>(n) * kv_heads * 8;
    q.parallel_for(sycl::nd_range<1>(groups * D, D), [=](sycl::nd_item<1> it) {
        const int g = static_cast<int>(it.get_group(0)), d = static_cast<int>(it.get_local_id(0));
        const int j = g % 8, tk = g / 8, t = tk / kv_heads, kh = tk % kv_heads;
        const int ns = splits(cnt[t], nsmax);
        if (ns == 1) return;
        const float *w0 = ws + static_cast<size_t>(tk) * nsmax * (8 * (D + 2));
        float M = -INFINITY;
        for (int s = 0; s < ns; s++) M = sycl::fmax(M, w0[static_cast<size_t>(s) * (8 * (D + 2)) + j]);
        float num = 0.0f, den = 0.0f;
        for (int s = 0; s < ns; s++) {
            const float *w = w0 + static_cast<size_t>(s) * (8 * (D + 2));
            const float ms = w[j];
            const float wt = ms == -INFINITY ? 0.0f : lp::exp_acc(ms - M);
            den += wt * w[8 + j];
            num += wt * w[16 + j * D + d];
        }
        out[(static_cast<size_t>(t) * (8 * kv_heads) + static_cast<size_t>(kh) * 8 + j) * D + d] = num / den;
    });
}

}  // namespace flash
}  // namespace lp
