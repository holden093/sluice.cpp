// Unified Intel Xe2 SYCL kernels for XE2_Q8 (101), XE2_Q4 (102), XE2_Q3 (103), XE2_Q2 (104).
// Compiled ahead-of-time for intel_gpu_lnl_m with:
//   -fp-model=precise -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
//   -Xspirv-translator -spirv-ext=+SPV_KHR_integer_dot_product
// All kernels submit onto sluice's single in-order queue (sk_queue()).
#include "kernels_xe2.h"
#include "sycl_dev.hpp"
#include "sycl_kernels.h"
#include "sycl_pack.h"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

extern "C" {
#include "gguf.h"
#include "sycl_guard.h"
#include "util.h"
}

namespace {

namespace mxe = sycl::ext::oneapi::experimental::matrix;
using jm_a  = mxe::joint_matrix<sycl::sub_group, int8_t,  mxe::use::a, 8, 32, mxe::layout::row_major>;
using jm_b  = mxe::joint_matrix<sycl::sub_group, int8_t,  mxe::use::b, 32, 16, mxe::layout::ext_intel_packed>;
using jm_ci = mxe::joint_matrix<sycl::sub_group, int32_t, mxe::use::accumulator, 8, 16>;
using jm_cf = mxe::joint_matrix<sycl::sub_group, float,   mxe::use::accumulator, 8, 16>;

inline sycl::queue &Q() { return sk_queue(); }

#if defined(__SYCL_DEVICE_ONLY__)
extern "C" SYCL_EXTERNAL int __spirv_SDotKHR(int, int, int);
inline int dot4(uint32_t a, uint32_t b) { return __spirv_SDotKHR(static_cast<int>(a), static_cast<int>(b), 0); }
#else
inline int dot4(uint32_t a, uint32_t b) {
    int acc = 0;
    for (int i = 0; i < 4; i++)
        acc += static_cast<int>(static_cast<int8_t>((a >> (8 * i)) & 0xffu)) *
               static_cast<int>(static_cast<int8_t>((b >> (8 * i)) & 0xffu));
    return acc;
}
#endif

// Normalize -0.0 FP16 scale to +0.0f so device matches CPU xe2_fp16_scale bit-for-bit.
inline float half_f_norm(uint16_t h) {
    return (h & 0x7fffu) == 0 ? 0.0f : static_cast<float>(sycl::bit_cast<sycl::half>(h));
}

// Spec 3.3 / GSQ v2 branchless 2's-complement unpackers:
//   XE2_Q8 [-128..+127], XE2_Q4 [-8..+7] (u=q+8), XE2_Q3 [-4..+3] (u=q+4), XE2_Q2 [-2..+1] (u=q+2).
// All formats accept -128 (Q8) and u == 0 (Q4/Q3/Q2).
inline uint32_t unpack_q4_lo16(uint32_t raw16) {
    const uint32_t t = (raw16 & 0x000000ffu) | ((raw16 & 0x0000ff00u) << 8);
    const uint32_t x = (t & 0x000f000fu) | ((t & 0x00f000f0u) << 4);
    return (x + 0x78787878u) ^ 0x80808080u;
}
inline uint32_t unpack_q3_4(uint32_t b, uint32_t h4) {
    const uint32_t t = (b & 0x0fu) | ((b & 0xf0u) << 12);
    const uint32_t lo = (t & 0x00030003u) | ((t & 0x000c000cu) << 6);
    const uint32_t hi = (h4 * 0x00810204u) & 0x04040404u;
    return ((lo | hi) + 0x7c7c7c7cu) ^ 0x80808080u;
}
inline uint32_t unpack_q2_4(uint32_t b) {
    const uint32_t t = (b & 0x0fu) | ((b & 0xf0u) << 12);
    const uint32_t x = (t & 0x00030003u) | ((t & 0x000c000cu) << 6);
    return (x + 0x7e7e7e7eu) ^ 0x80808080u;
}

template <uint32_t T> struct Xe2Sub {
    uint32_t w[8];
    float d;
};

constexpr uint32_t xe2_rpb0(uint32_t T, uint32_t n_in) {
    return T == T_XE2_Q8 ? n_in : T == T_XE2_Q4 ? (n_in >> 1) : (n_in >> 2);
}
constexpr uint32_t xe2_rpb1(uint32_t T, uint32_t n_in) {
    return T == T_XE2_Q3 ? (n_in >> 3) : ((n_in >> 5) << 1);
}
constexpr uint64_t align64(uint64_t x) { return (x + 63ull) & ~63ull; }

template <uint32_t T>
inline void xe2_exp_planes(const uint8_t *base, uint32_t n_in, uint32_t n_rows,
                           const uint8_t *&p0, const uint8_t *&p1, const uint8_t *&p2) {
    p0 = base;
    const uint64_t o1 = align64(static_cast<uint64_t>(n_rows) * xe2_rpb0(T, n_in));
    p1 = base + o1;
    p2 = (T == T_XE2_Q3) ? (p1 + align64(static_cast<uint64_t>(n_rows) * xe2_rpb1(T, n_in))) : nullptr;
}

template <uint32_t T>
inline Xe2Sub<T> xe2_decode_sb(const uint8_t *p0, const uint8_t *p1, const uint8_t *p2,
                               uint32_t row, uint32_t sb, uint32_t n_in) {
    const uint32_t subs = n_in >> 5;
    Xe2Sub<T> r;
    if constexpr (T == T_XE2_Q8) {
        const sycl::uint4 *src = reinterpret_cast<const sycl::uint4 *>(p0 + static_cast<size_t>(row) * n_in + static_cast<size_t>(sb) * 32);
        const sycl::uint4 v0 = src[0], v1 = src[1];
        r.w[0] = v0.x(); r.w[1] = v0.y(); r.w[2] = v0.z(); r.w[3] = v0.w();
        r.w[4] = v1.x(); r.w[5] = v1.y(); r.w[6] = v1.z(); r.w[7] = v1.w();
        r.d = half_f_norm(reinterpret_cast<const uint16_t *>(p1)[static_cast<size_t>(row) * subs + sb]);
    } else if constexpr (T == T_XE2_Q4) {
        const sycl::uint4 raw = *reinterpret_cast<const sycl::uint4 *>(p0 + static_cast<size_t>(row) * (n_in >> 1) + static_cast<size_t>(sb) * 16);
        r.w[0] = unpack_q4_lo16(raw.x() & 0xffffu);
        r.w[1] = unpack_q4_lo16(raw.x() >> 16);
        r.w[2] = unpack_q4_lo16(raw.y() & 0xffffu);
        r.w[3] = unpack_q4_lo16(raw.y() >> 16);
        r.w[4] = unpack_q4_lo16(raw.z() & 0xffffu);
        r.w[5] = unpack_q4_lo16(raw.z() >> 16);
        r.w[6] = unpack_q4_lo16(raw.w() & 0xffffu);
        r.w[7] = unpack_q4_lo16(raw.w() >> 16);
        r.d = half_f_norm(reinterpret_cast<const uint16_t *>(p1)[static_cast<size_t>(row) * subs + sb]);
    } else if constexpr (T == T_XE2_Q3) {
        const sycl::uint2 lo = *reinterpret_cast<const sycl::uint2 *>(p0 + static_cast<size_t>(row) * (n_in >> 2) + static_cast<size_t>(sb) * 8);
        const uint32_t hi = *reinterpret_cast<const uint32_t *>(p1 + static_cast<size_t>(row) * (n_in >> 3) + static_cast<size_t>(sb) * 4);
        const uint32_t l0 = lo.x(), l1 = lo.y();
        r.w[0] = unpack_q3_4(l0 & 0xffu,          (hi)       & 0xfu);
        r.w[1] = unpack_q3_4((l0 >> 8) & 0xffu,   (hi >> 4)  & 0xfu);
        r.w[2] = unpack_q3_4((l0 >> 16) & 0xffu,  (hi >> 8)  & 0xfu);
        r.w[3] = unpack_q3_4((l0 >> 24) & 0xffu,  (hi >> 12) & 0xfu);
        r.w[4] = unpack_q3_4(l1 & 0xffu,          (hi >> 16) & 0xfu);
        r.w[5] = unpack_q3_4((l1 >> 8) & 0xffu,   (hi >> 20) & 0xfu);
        r.w[6] = unpack_q3_4((l1 >> 16) & 0xffu,  (hi >> 24) & 0xfu);
        r.w[7] = unpack_q3_4((l1 >> 24) & 0xffu,  (hi >> 28) & 0xfu);
        r.d = half_f_norm(reinterpret_cast<const uint16_t *>(p2)[static_cast<size_t>(row) * subs + sb]);
    } else { // T_XE2_Q2
        const sycl::uint2 q = *reinterpret_cast<const sycl::uint2 *>(p0 + static_cast<size_t>(row) * (n_in >> 2) + static_cast<size_t>(sb) * 8);
        const uint32_t q0 = q.x(), q1 = q.y();
        r.w[0] = unpack_q2_4(q0 & 0xffu);
        r.w[1] = unpack_q2_4((q0 >> 8) & 0xffu);
        r.w[2] = unpack_q2_4((q0 >> 16) & 0xffu);
        r.w[3] = unpack_q2_4((q0 >> 24) & 0xffu);
        r.w[4] = unpack_q2_4(q1 & 0xffu);
        r.w[5] = unpack_q2_4((q1 >> 8) & 0xffu);
        r.w[6] = unpack_q2_4((q1 >> 16) & 0xffu);
        r.w[7] = unpack_q2_4((q1 >> 24) & 0xffu);
        r.d = half_f_norm(reinterpret_cast<const uint16_t *>(p1)[static_cast<size_t>(row) * subs + sb]);
    }
    return r;
}

// ---- Device scratch for packed Q8_0 B tiles & pre-decoded dense weights ----------------------
struct Scratch {
    void *p = nullptr;
    size_t bytes = 0;
};
Scratch g_xe2_bp, g_xe2_dp, g_xe2_apre, g_xe2_wdpre;
Scratch g_xe2_stage_bp, g_xe2_stage_dp;
unsigned g_xe2_stage_gen = 0;
struct Xe2ExpPk {
    bool valid = false;
    uint32_t type = 0, n_in = 0, n_tiles = 0;
    const uint32_t *tiles = nullptr, *in_idx = nullptr;
};
Xe2ExpPk g_xe2_exp_pk;
int g_xe2_experts_last = SK_EXP_NONE;
int g_xe2_experts_mv = getenv("SK_EXP_NOMV") == nullptr;

constexpr uint32_t XE2_PRE_ROWS = 32;
constexpr size_t XE2_PRE_MAX_BYTES = 64u << 20;
constexpr size_t XE2_SCL_MAX_BYTES = 16u << 20;
inline uint32_t xe2_pre_rows_pad(uint32_t n_rows) { return (n_rows + XE2_PRE_ROWS - 1u) & ~(XE2_PRE_ROWS - 1u); }

void *scratch_get(Scratch &s, size_t bytes) {
    if (bytes > s.bytes) {
        if (s.p) sycl::free(s.p, Q());
        sk_guard_forget();
        s.bytes = bytes;
        s.p = sycl::malloc_device(s.bytes, Q());
        if (!s.p) die("sycl xe2: device scratch of %zu bytes failed", s.bytes);
    }
    return s.p;
}

struct TileDesc { uint32_t group, m0, count; };
inline TileDesc tile_of(const uint32_t *tiles, uint32_t n, uint32_t g) {
    if (tiles) return {tiles[4 * g], tiles[4 * g + 1], tiles[4 * g + 2]};
    const uint32_t m0 = g * SK_TILE;
    return {0, m0, n - m0 < SK_TILE ? n - m0 : SK_TILE};
}

template <class WI>
__attribute__((always_inline)) inline void store8(float *yp, WI &wa, uint32_t row_first, uint32_t n_rows) {
    if (row_first + 8 <= n_rows && (reinterpret_cast<uintptr_t>(yp) & 15u) == 0) {
        sycl::float8 v;
        for (int e = 0; e < 8; e++) v[e] = static_cast<float>(wa[e]);
        *reinterpret_cast<sycl::float8 *>(yp) = v;
    } else {
        for (int e = 0; e < 8; e++)
            if (row_first + e < n_rows) yp[e] = static_cast<float>(wa[e]);
    }
}

// Pack Q8_0 activations into VNNI B tiles ([tile][block16][sb], 512 B + 16 x float dp).
void xe2_pack_inputs(const uint32_t *tiles, uint32_t n_tiles, const uint32_t *in_idx, uint32_t n,
                     const int8_t *q, const float *d, uint32_t n_in, uint8_t *bp_raw, float *dp) {
    const uint32_t subs = n_in >> 5;
    uint32_t *bp = reinterpret_cast<uint32_t *>(bp_raw);
    const size_t items = static_cast<size_t>(n_tiles) * 4 * subs * 16;
    Q().parallel_for(sycl::nd_range<1>(items, 64), [=](sycl::nd_item<1> it) {
        const size_t id = it.get_global_id(0);
        const uint32_t c = static_cast<uint32_t>(id & 15u);
        const size_t blk_sb = id >> 4;
        const uint32_t sb = static_cast<uint32_t>(blk_sb % subs);
        const size_t blk = blk_sb / subs;
        const TileDesc t = tile_of(tiles, n, static_cast<uint32_t>(blk >> 2));
        if ((static_cast<uint32_t>(blk) & 3u) * 16 >= t.count) return;
        const uint32_t col = (static_cast<uint32_t>(blk) & 3u) * 16 + c;
        uint32_t w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float dx = 0.0f;
        if (col < t.count) {
            const uint32_t m = t.m0 + col, row = in_idx ? in_idx[m] : m;
            const sycl::uint4 *src = reinterpret_cast<const sycl::uint4 *>(q + static_cast<size_t>(row) * n_in + static_cast<size_t>(sb) * 32);
            const sycl::uint4 v0 = src[0], v1 = src[1];
            w[0] = v0.x(); w[1] = v0.y(); w[2] = v0.z(); w[3] = v0.w();
            w[4] = v1.x(); w[5] = v1.y(); w[6] = v1.z(); w[7] = v1.w();
            dx = d[static_cast<size_t>(row) * subs + sb];
        }
        uint32_t *out = bp + blk_sb * 128;
        for (int kg = 0; kg < 8; kg++) out[kg * 16 + c] = w[kg];
        dp[blk_sb * 16 + c] = dx;
    });
}

// ---- Kernel 1 & 2: Single-token mv and batch-invariant 2..63 mvn -----------------------------
// Fixed per-matrix SGS lane mapping & accumulation order guarantees bit-exact results across n = 1..63.
// Wide matrices (n_in >= 1024) use r1 sg32 for coalesced DRAM bandwidth and high occupancy;
// narrow matrices (n_in < 1024, e.g. hc_up 8192x256) use r2 sg16 so short rows do not waste lanes.
template <uint32_t T, int R, int SGS, int SPW, int NI>
void xe2_mvn(const uint8_t *p0, const uint8_t *p1, const uint8_t *p2,
             const int8_t *xq, const float *xd, float *y, uint32_t n_in, uint32_t n_rows, uint32_t n) {
    const uint32_t subs = n_in >> 5;
    const uint32_t n_rg = (n_rows + R - 1) / R;
    const uint32_t n_wg = (n_rg + SPW - 1) / SPW;
    const uint32_t n_slices = (n + NI - 1) / NI;
    Q().parallel_for(sycl::nd_range<2>({n_slices, static_cast<size_t>(n_wg) * SPW * SGS}, {1, SPW * SGS}),
                     [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SGS)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const uint32_t row0 = (static_cast<uint32_t>(it.get_group(1)) * SPW + sg.get_group_linear_id()) * R;
        const uint32_t t0 = static_cast<uint32_t>(it.get_group(0)) * NI;
        if (row0 >= n_rows) return;
        float acc[R][NI];
        _Pragma("unroll")
        for (int r = 0; r < R; r++)
            _Pragma("unroll")
            for (int k = 0; k < NI; k++) acc[r][k] = 0.0f;

        for (uint32_t sb = lane; sb < subs; sb += SGS) {
            uint32_t xw[NI][8];
            float dx[NI];
            _Pragma("unroll")
            for (int k = 0; k < NI; k++) {
                if constexpr (NI == 1) {
                    const sycl::uint4 *xp = reinterpret_cast<const sycl::uint4 *>(xq + static_cast<size_t>(t0) * n_in + static_cast<size_t>(sb) * 32);
                    const sycl::uint4 v0 = xp[0], v1 = xp[1];
                    xw[0][0] = v0.x(); xw[0][1] = v0.y(); xw[0][2] = v0.z(); xw[0][3] = v0.w();
                    xw[0][4] = v1.x(); xw[0][5] = v1.y(); xw[0][6] = v1.z(); xw[0][7] = v1.w();
                    dx[0] = xd[static_cast<size_t>(t0) * subs + sb];
                } else if (t0 + k < n) {
                    const sycl::uint4 *xp = reinterpret_cast<const sycl::uint4 *>(xq + static_cast<size_t>(t0 + k) * n_in + static_cast<size_t>(sb) * 32);
                    const sycl::uint4 v0 = xp[0], v1 = xp[1];
                    xw[k][0] = v0.x(); xw[k][1] = v0.y(); xw[k][2] = v0.z(); xw[k][3] = v0.w();
                    xw[k][4] = v1.x(); xw[k][5] = v1.y(); xw[k][6] = v1.z(); xw[k][7] = v1.w();
                    dx[k] = xd[static_cast<size_t>(t0 + k) * subs + sb];
                } else {
                    for (int j = 0; j < 8; j++) xw[k][j] = 0;
                    dx[k] = 0.0f;
                }
            }
            _Pragma("unroll")
            for (int r = 0; r < R; r++) {
                if (row0 + r < n_rows) {
                    const Xe2Sub<T> ws = xe2_decode_sb<T>(p0, p1, p2, row0 + r, sb, n_in);
                    _Pragma("unroll")
                    for (int k = 0; k < NI; k++) {
                        int s = 0;
                        _Pragma("unroll")
                        for (int j = 0; j < 8; j++) s += dot4(ws.w[j], xw[k][j]);
                        acc[r][k] = acc[r][k] + (ws.d * dx[k]) * static_cast<float>(s);
                    }
                }
            }
        }
        _Pragma("unroll")
        for (int r = 0; r < R; r++) {
            _Pragma("unroll")
            for (int k = 0; k < NI; k++) {
                const float v = sycl::reduce_over_group(sg, acc[r][k], sycl::plus<float>());
                if (lane == 0 && row0 + r < n_rows && (NI == 1 || t0 + k < n))
                    y[static_cast<size_t>(t0 + k) * n_rows + row0 + r] = v;
            }
        }
    });
}

template <uint32_t T>
void launch_mv_small(const uint8_t *p0, const uint8_t *p1, const uint8_t *p2,
                     const int8_t *q, const float *d, float *y, uint32_t n_in, uint32_t n_rows, uint32_t n) {
    if (n_in >= 1024) {
        if (n == 1) xe2_mvn<T, 1, 32, 2, 1>(p0, p1, p2, q, d, y, n_in, n_rows, 1);
        else        xe2_mvn<T, 1, 32, 2, 2>(p0, p1, p2, q, d, y, n_in, n_rows, n);
    } else {
        if (n == 1)      xe2_mvn<T, 2, 16, 4, 1>(p0, p1, p2, q, d, y, n_in, n_rows, 1);
        else if (n <= 3) xe2_mvn<T, 2, 16, 4, 2>(p0, p1, p2, q, d, y, n_in, n_rows, n);
        else             xe2_mvn<T, 2, 16, 4, 4>(p0, p1, p2, q, d, y, n_in, n_rows, n);
    }
}

// ---- Kernel 3: Few-member routed experts (bit-exact with mm_expert) --------------------------
constexpr int MVX_SGW = 4;
constexpr int MVX_ROWS = 4;

template <uint32_t TA, uint32_t TB, int NI, int R>
void xe2_mv_experts(const void *const *table, const void *const *table2, const uint32_t *tiles, uint32_t n_tiles,
                    const uint32_t *in_idx, const uint32_t *out_idx,
                    const int8_t *xq, const float *xd, float *y, float *y2,
                    uint32_t n_in, uint32_t n_rows, uint32_t y_stride) {
    constexpr uint32_t RWG = R * MVX_SGW, TERMS = R * NI * 16;
    const uint32_t n_wgr = (n_rows + RWG - 1) / RWG, sets = table2 ? 2u : 1u;
    const uint32_t subs = n_in >> 5;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> lp(static_cast<size_t>(MVX_SGW) * TERMS, h);
        sycl::local_accessor<int,   1> lv(static_cast<size_t>(MVX_SGW) * TERMS, h);
        h.parallel_for(sycl::nd_range<2>({n_tiles, static_cast<size_t>(n_wgr) * sets * MVX_SGW * 16}, {1, MVX_SGW * 16}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
            const uint32_t g = static_cast<uint32_t>(it.get_group(0));
            const uint32_t wgr = static_cast<uint32_t>(it.get_group(1)), set = wgr / n_wgr;
            const uint32_t row0 = (wgr % n_wgr) * RWG + sgi * R;
            if (row0 >= n_rows) return;
            const TileDesc t = tile_of(tiles, 0, g);
            const uint8_t *base = static_cast<const uint8_t *>((set ? table2 : table)[t.group]);
            const uint8_t *p0, *p1, *p2;
            if constexpr (TA == TB) {
                xe2_exp_planes<TA>(base, n_in, n_rows, p0, p1, p2);
            } else {
                if (set == 0) xe2_exp_planes<TA>(base, n_in, n_rows, p0, p1, p2);
                else          xe2_exp_planes<TB>(base, n_in, n_rows, p0, p1, p2);
            }
            float *const yo = set ? y2 : y;
            float *P = lp.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(sgi) * TERMS;
            int   *V = lv.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(sgi) * TERMS;

            const int8_t *xqp[NI];
            const float  *xdp[NI];
            for (int k = 0; k < NI; k++) {
                const uint32_t m = t.m0 + (static_cast<uint32_t>(k) < t.count ? static_cast<uint32_t>(k) : 0u);
                const uint32_t xr = in_idx ? in_idx[m] : m;
                xqp[k] = xq + static_cast<size_t>(xr) * n_in;
                xdp[k] = xd + static_cast<size_t>(xr) * subs;
            }
            float acc[NI];
            for (int k = 0; k < NI; k++) acc[k] = 0.0f;

            for (uint32_t base_sb = 0; base_sb < subs; base_sb += 16) {
                const uint32_t sb = base_sb + lane;
                const bool live = sb < subs;
                uint32_t xw[NI][8];
                float dx[NI];
                for (int k = 0; k < NI; k++) {
                    if (live && static_cast<uint32_t>(k) < t.count) {
                        const sycl::uint4 *xp = reinterpret_cast<const sycl::uint4 *>(xqp[k] + static_cast<size_t>(sb) * 32);
                        const sycl::uint4 v0 = xp[0], v1 = xp[1];
                        xw[k][0] = v0.x(); xw[k][1] = v0.y(); xw[k][2] = v0.z(); xw[k][3] = v0.w();
                        xw[k][4] = v1.x(); xw[k][5] = v1.y(); xw[k][6] = v1.z(); xw[k][7] = v1.w();
                        dx[k] = xdp[k][sb];
                    } else {
                        for (int j = 0; j < 8; j++) xw[k][j] = 0;
                        dx[k] = 0.0f;
                    }
                }
                for (int r = 0; r < R; r++) {
                    float pr[NI];
                    int iv[NI];
                    if (live && row0 + r < n_rows) {
                        uint32_t ww[8];
                        float wd;
                        if constexpr (TA == TB) {
                            const Xe2Sub<TA> ws = xe2_decode_sb<TA>(p0, p1, p2, row0 + r, sb, n_in);
                            for (int j = 0; j < 8; j++) ww[j] = ws.w[j];
                            wd = ws.d;
                        } else if (set == 0) {
                            const Xe2Sub<TA> ws = xe2_decode_sb<TA>(p0, p1, p2, row0 + r, sb, n_in);
                            for (int j = 0; j < 8; j++) ww[j] = ws.w[j];
                            wd = ws.d;
                        } else {
                            const Xe2Sub<TB> ws = xe2_decode_sb<TB>(p0, p1, p2, row0 + r, sb, n_in);
                            for (int j = 0; j < 8; j++) ww[j] = ws.w[j];
                            wd = ws.d;
                        }
                        for (int k = 0; k < NI; k++) {
                            int s = 0;
                            for (int j = 0; j < 8; j++) s += dot4(ww[j], xw[k][j]);
                            pr[k] = wd * dx[k];
                            iv[k] = s;
                        }
                    } else {
                        for (int k = 0; k < NI; k++) { pr[k] = 0.0f; iv[k] = 0; }
                    }
                    for (int k = 0; k < NI; k++) {
                        P[(r * NI + k) * 16 + lane] = pr[k];
                        V[(r * NI + k) * 16 + lane] = iv[k];
                    }
                }
                sycl::group_barrier(sg);
                if (lane < R) {
                    const uint32_t nlive = subs - base_sb < 16 ? subs - base_sb : 16;
                    for (int k = 0; k < NI; k++) {
                        const sycl::float4 *p4 = reinterpret_cast<const sycl::float4 *>(P + (lane * NI + k) * 16);
                        const sycl::int4   *v4 = reinterpret_cast<const sycl::int4   *>(V + (lane * NI + k) * 16);
                        float c = acc[k];
                        _Pragma("unroll")
                        for (uint32_t j4 = 0; j4 < 4; j4++) {
                            const sycl::float4 pp = p4[j4];
                            const sycl::int4   vv = v4[j4];
                            _Pragma("unroll")
                            for (uint32_t e = 0; e < 4; e++)
                                if (j4 * 4 + e < nlive) c = c + pp[e] * static_cast<float>(vv[e]);
                        }
                        acc[k] = c;
                    }
                }
                sycl::group_barrier(sg);
            }
            if (lane < R && row0 + lane < n_rows)
                for (int k = 0; k < NI; k++)
                    if (static_cast<uint32_t>(k) < t.count) {
                        const uint32_t m = t.m0 + static_cast<uint32_t>(k), orow = out_idx ? out_idx[m] : m;
                        yo[static_cast<size_t>(orow) * y_stride + row0 + lane] = acc[k];
                    }
        });
    });
}

// ---- Kernel 4: XE2_Q8 Direct-Load joint_matrix (ZERO SLM decode, ZERO barriers in K loop) ----
template <int TM, int TN, int WR, int WC>
void xe2_mm_q8_direct(const uint8_t *p0, const uint8_t *p1, const uint8_t *bp, const float *dp,
                      const uint32_t *tiles, uint32_t n_tiles, const uint32_t *out_idx,
                      float *y, uint32_t n_in, uint32_t n_rows, uint32_t n, uint32_t y_stride) {
    constexpr int CSPT = 4 / TN, RR = 8 * TM, WGC = WR * WC;
    static_assert(4 % TN == 0, "tile is 4 blocks of 16 members");
    const uint32_t subs = n_in >> 5;
    const uint32_t n_cs = n_tiles * CSPT;
    const uint32_t n_rg = (n_rows + RR - 1) / RR;
    const uint32_t n_wgc = (n_cs + WC - 1) / WC, n_wgr = (n_rg + WR - 1) / WR;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<int8_t, 1> tail_a(static_cast<size_t>(WGC) * 256, h);
        h.parallel_for(sycl::nd_range<2>({n_wgr, static_cast<size_t>(n_wgc) * WGC * 16}, {1, static_cast<size_t>(WGC) * 16}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
            const uint32_t cs = static_cast<uint32_t>(it.get_group(1)) * WC + sgi / WR;
            const uint32_t rg = static_cast<uint32_t>(it.get_group(0)) * WR + sgi % WR;
            if (cs >= n_cs || rg >= n_rg) return;
            const uint32_t g = cs / CSPT, cb0 = (cs % CSPT) * TN;
            const TileDesc t = tile_of(tiles, n, g);
            if (cb0 * 16 >= t.count) return;
            const uint32_t nlive = sycl::min(static_cast<uint32_t>(TN), (t.count + 15) / 16 - cb0);
            const uint32_t row0 = rg * RR;
            const uint16_t *dp1 = reinterpret_cast<const uint16_t *>(p1);
            auto tslm = tail_a.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sgi) * 256;

            jm_cf acc[TM][TN];
            for (int i = 0; i < TM; i++)
                for (int j = 0; j < TN; j++) mxe::joint_matrix_fill(sg, acc[i][j], 0.0f);

            for (uint32_t sb = 0; sb < subs; sb++) {
                jm_a am[TM];
                for (int i = 0; i < TM; i++) {
                    const uint32_t ri = row0 + i * 8;
                    if (ri + 8 <= n_rows) {
                        mxe::joint_matrix_load(sg, am[i],
                            sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                reinterpret_cast<const int8_t *>(p0) + static_cast<size_t>(ri) * n_in + static_cast<size_t>(sb) * 32),
                            n_in);
                    } else {
                        uint32_t *tw = reinterpret_cast<uint32_t *>(tslm.get());
                        for (uint32_t u = lane; u < 64; u += 16) {
                            const uint32_t rr = u >> 3, cc = u & 7u;
                            tw[u] = (ri + rr < n_rows)
                                ? *reinterpret_cast<const uint32_t *>(p0 + static_cast<size_t>(ri + rr) * n_in + static_cast<size_t>(sb) * 32 + cc * 4)
                                : 0u;
                        }
                        sycl::group_barrier(sg);
                        mxe::joint_matrix_load(sg, am[i], tslm, 32);
                        sycl::group_barrier(sg);
                    }
                }
                for (int j = 0; j < TN; j++) {
                    if (static_cast<uint32_t>(j) >= nlive) continue;
                    const size_t blk = static_cast<size_t>(g) * 4 + cb0 + j;
                    jm_b bj;
                    mxe::joint_matrix_load(sg, bj,
                        sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                            reinterpret_cast<const int8_t *>(bp) + (blk * subs + sb) * 512),
                        64);
                    const float dx = dp[(blk * subs + sb) * 16 + lane];
                    for (int i = 0; i < TM; i++) {
                        jm_ci mc;
                        mxe::joint_matrix_fill(sg, mc, 0);
                        mxe::joint_matrix_mad(sg, mc, am[i], bj, mc);
                        auto wm = sycl::ext::oneapi::detail::get_wi_data(sg, mc);
                        auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[i][j]);
                        const uint32_t ri = row0 + i * 8;
                        for (int e = 0; e < 8; e++) {
                            const float dw = (ri + e < n_rows) ? half_f_norm(dp1[static_cast<size_t>(ri + e) * subs + sb]) : 0.0f;
                            wa[e] = static_cast<float>(wa[e]) + (dw * dx) * static_cast<float>(wm[e]);
                        }
                    }
                }
            }
            for (int j = 0; j < TN; j++) {
                if (static_cast<uint32_t>(j) >= nlive) continue;
                const uint32_t col = (cb0 + j) * 16 + lane;
                if (col >= t.count) continue;
                const uint32_t m = t.m0 + col, orow = out_idx ? out_idx[m] : m;
                for (int i = 0; i < TM; i++) {
                    auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[i][j]);
                    store8(y + static_cast<size_t>(orow) * y_stride + row0 + i * 8, wa, row0 + i * 8, n_rows);
                }
            }
        });
    });
}

// Direct-load routed-expert kernel for XE2_Q8 (zero SLM decode, zero barriers in K loop).
void xe2_mm_expert_q8_direct(const void *const *table, const void *const *table2, const uint8_t *bp, const float *dp,
                             const uint32_t *tiles, uint32_t n_tiles, const uint32_t *out_idx,
                             float *y, float *y2, uint32_t n_in, uint32_t n_rows, uint32_t y_stride) {
    constexpr int TN = 4, WR = 8, RR = 8;
    const uint32_t subs = n_in >> 5;
    const uint32_t n_rg = (n_rows + RR - 1) / RR, n_wgr = (n_rg + WR - 1) / WR, sets = table2 ? 2u : 1u;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<int8_t, 1> tail_a(static_cast<size_t>(WR) * 256, h);
        h.parallel_for(sycl::nd_range<2>({n_wgr * sets, static_cast<size_t>(n_tiles) * WR * 16}, {1, static_cast<size_t>(WR) * 16}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
            const uint32_t g = static_cast<uint32_t>(it.get_group(1));
            const uint32_t set = static_cast<uint32_t>(it.get_group(0)) / n_wgr;
            const uint32_t rg = (static_cast<uint32_t>(it.get_group(0)) % n_wgr) * WR + sgi;
            if (rg >= n_rg) return;
            const TileDesc td = tile_of(tiles, 0, g);
            const uint8_t *base = static_cast<const uint8_t *>((set ? table2 : table)[td.group]);
            const uint8_t *p0, *p1, *p2;
            xe2_exp_planes<T_XE2_Q8>(base, n_in, n_rows, p0, p1, p2);
            const uint16_t *dp1 = reinterpret_cast<const uint16_t *>(p1);
            float *const yo = set ? y2 : y;
            const uint32_t row0 = rg * RR;
            const uint32_t nl = sycl::min(static_cast<uint32_t>(TN), (td.count + 15) / 16);
            auto tslm = tail_a.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sgi) * 256;

            jm_cf acc[TN];
            for (int j = 0; j < TN; j++) mxe::joint_matrix_fill(sg, acc[j], 0.0f);

            for (uint32_t sb = 0; sb < subs; sb++) {
                jm_a am;
                if (row0 + 8 <= n_rows) {
                    mxe::joint_matrix_load(sg, am,
                        sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                            reinterpret_cast<const int8_t *>(p0) + static_cast<size_t>(row0) * n_in + static_cast<size_t>(sb) * 32),
                        n_in);
                } else {
                    uint32_t *tw = reinterpret_cast<uint32_t *>(tslm.get());
                    for (uint32_t u = lane; u < 64; u += 16) {
                        const uint32_t rr = u >> 3, cc = u & 7u;
                        tw[u] = (row0 + rr < n_rows)
                            ? *reinterpret_cast<const uint32_t *>(p0 + static_cast<size_t>(row0 + rr) * n_in + static_cast<size_t>(sb) * 32 + cc * 4)
                            : 0u;
                    }
                    sycl::group_barrier(sg);
                    mxe::joint_matrix_load(sg, am, tslm, 32);
                    sycl::group_barrier(sg);
                }
                for (uint32_t j = 0; j < nl; j++) {
                    const size_t blk = static_cast<size_t>(g) * 4 + j;
                    jm_b bj;
                    mxe::joint_matrix_load(sg, bj,
                        sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                            reinterpret_cast<const int8_t *>(bp) + (blk * subs + sb) * 512),
                        64);
                    const float dx = dp[(blk * subs + sb) * 16 + lane];
                    jm_ci mc;
                    mxe::joint_matrix_fill(sg, mc, 0);
                    mxe::joint_matrix_mad(sg, mc, am, bj, mc);
                    auto wm = sycl::ext::oneapi::detail::get_wi_data(sg, mc);
                    auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[j]);
                    for (int e = 0; e < 8; e++) {
                        const float dw = (row0 + e < n_rows) ? half_f_norm(dp1[static_cast<size_t>(row0 + e) * subs + sb]) : 0.0f;
                        wa[e] = static_cast<float>(wa[e]) + (dw * dx) * static_cast<float>(wm[e]);
                    }
                }
            }
            for (uint32_t j = 0; j < nl; j++) {
                const uint32_t col = j * 16 + lane;
                if (col >= td.count) continue;
                const uint32_t m = td.m0 + col, orow = out_idx ? out_idx[m] : m;
                auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[j]);
                store8(yo + static_cast<size_t>(orow) * y_stride + row0, wa, row0, n_rows);
            }
        });
    });
}

// ---- Kernel 4b: Pre-decoded dense XE2_Q8/Q4/Q3/Q2 (zero SLM decode, zero barriers) ----------
// Transposes XE2_Q8 FP16 scales into [rows_pad/8][subs][8] so p0 is read directly with zero copy.
void xe2_transpose_scales_q8(const uint8_t *p1, float *wdpre, uint32_t n_in, uint32_t n_rows) {
    const uint32_t subs = n_in >> 5, rows_pad = xe2_pre_rows_pad(n_rows);
    const size_t items = static_cast<size_t>(rows_pad) * subs;
    const uint16_t *src = reinterpret_cast<const uint16_t *>(p1);
    Q().parallel_for(sycl::nd_range<1>((items + 63) / 64 * 64, 64), [=](sycl::nd_item<1> it) {
        const size_t id = it.get_global_id(0);
        if (id >= items) return;
        const uint32_t sb = static_cast<uint32_t>(id % subs);
        const uint32_t row = static_cast<uint32_t>(id / subs);
        const size_t si = (static_cast<size_t>(row >> 3) * subs + sb) * 8 + (row & 7u);
        wdpre[si] = (row < n_rows) ? half_f_norm(src[static_cast<size_t>(row) * subs + sb]) : 0.0f;
    });
}

// Decodes dense XE2_* weights once per call into [rows_pad][n_in] int8 + [rows_pad/8][subs][8] fp32 scales.
template <uint32_t T>
void xe2_decode_weights(const uint8_t *p0, const uint8_t *p1, const uint8_t *p2,
                        int8_t *apre, float *wdpre, uint32_t n_in, uint32_t n_rows) {
    const uint32_t subs = n_in >> 5, rows_pad = xe2_pre_rows_pad(n_rows);
    const size_t items = static_cast<size_t>(rows_pad) * subs;
    Q().parallel_for(sycl::nd_range<1>((items + 63) / 64 * 64, 64), [=](sycl::nd_item<1> it) {
        const size_t id = it.get_global_id(0);
        if (id >= items) return;
        const uint32_t sb = static_cast<uint32_t>(id % subs);
        const uint32_t row = static_cast<uint32_t>(id / subs);
        uint32_t *o = reinterpret_cast<uint32_t *>(apre + static_cast<size_t>(row) * n_in + static_cast<size_t>(sb) * 32);
        const size_t si = (static_cast<size_t>(row >> 3) * subs + sb) * 8 + (row & 7u);
        if (row < n_rows) {
            const Xe2Sub<T> d = xe2_decode_sb<T>(p0, p1, p2, row, sb, n_in);
            for (int k = 0; k < 8; k++) o[k] = d.w[k];
            wdpre[si] = d.d;
        } else {
            for (int k = 0; k < 8; k++) o[k] = 0u;
            wdpre[si] = 0.0f;
        }
    });
}

// Holds TN B tiles per sub-block and streams A tiles one at a time across TM row blocks:
// keeps <4,2,4,1> and <2,2,4,2,4> at numGRF=128 spill=0 with zero SLM and zero barriers.
template <int TM, int TN, int WR, int WC, int UN = 1>
void xe2_mm_pre(const int8_t *apre, const float *wdpre, const uint8_t *bp, const float *dp,
                float *y, uint32_t n_in, uint32_t n_rows, uint32_t n, uint32_t nt) {
    constexpr int CSPT = 4 / TN, RR = 8 * TM, WGC = WR * WC;
    static_assert(4 % TN == 0, "tile is 4 blocks of 16 members");
    const uint32_t subs = n_in >> 5;
    const uint32_t n_cs = nt * CSPT;
    const uint32_t n_rg = (n_rows + RR - 1) / RR;
    const uint32_t n_wgc = (n_cs + WC - 1) / WC, n_wgr = (n_rg + WR - 1) / WR;
    Q().parallel_for(sycl::nd_range<2>({n_wgr, static_cast<size_t>(n_wgc) * WGC * 16}, {1, static_cast<size_t>(WGC) * 16}),
                     [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
        const uint32_t cs = static_cast<uint32_t>(it.get_group(1)) * WC + sgi / WR;
        const uint32_t rg = static_cast<uint32_t>(it.get_group(0)) * WR + sgi % WR;
        if (cs >= n_cs || rg >= n_rg) return;
        const uint32_t g = cs / CSPT, cb0 = (cs % CSPT) * TN;
        const TileDesc t = tile_of(nullptr, n, g);
        if (cb0 * 16 >= t.count) return;
        const uint32_t nlive = sycl::min(static_cast<uint32_t>(TN), (t.count + 15) / 16 - cb0);
        const uint32_t row0 = rg * RR;

        jm_cf acc[TM][TN];
        for (int i = 0; i < TM; i++)
            for (int j = 0; j < TN; j++) mxe::joint_matrix_fill(sg, acc[i][j], 0.0f);

        auto step = [&](uint32_t sb, bool full) {
            jm_b bj[TN];
            float dxj[TN];
            for (int j = 0; j < TN; j++) {
                if (!full && static_cast<uint32_t>(j) >= nlive) { dxj[j] = 0.0f; continue; }
                const size_t blk = static_cast<size_t>(g) * 4 + cb0 + j;
                mxe::joint_matrix_load(sg, bj[j],
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        reinterpret_cast<const int8_t *>(bp) + (blk * subs + sb) * 512),
                    64);
                dxj[j] = dp[(blk * subs + sb) * 16 + lane];
            }
            for (int i = 0; i < TM; i++) {
                jm_a am;
                mxe::joint_matrix_load(sg, am,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        apre + static_cast<size_t>(row0 + i * 8) * n_in + static_cast<size_t>(sb) * 32),
                    n_in);
                const float *Ds = wdpre + (static_cast<size_t>((row0 >> 3) + i) * subs + sb) * 8;
                for (int j = 0; j < TN; j++) {
                    if (!full && static_cast<uint32_t>(j) >= nlive) continue;
                    jm_ci mc;
                    mxe::joint_matrix_fill(sg, mc, 0);
                    mxe::joint_matrix_mad(sg, mc, am, bj[j], mc);
                    auto wm = sycl::ext::oneapi::detail::get_wi_data(sg, mc);
                    auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[i][j]);
                    for (int e = 0; e < 8; e++)
                        wa[e] = static_cast<float>(wa[e]) + (Ds[e] * dxj[j]) * static_cast<float>(wm[e]);
                }
            }
        };

        if (nlive == TN) {
            for (uint32_t sb0 = 0; sb0 < subs; sb0 += UN) {
                _Pragma("unroll")
                for (uint32_t u = 0; u < UN; u++)
                    if (sb0 + u < subs) step(sb0 + u, true);
            }
        } else {
            for (uint32_t sb = 0; sb < subs; sb++) step(sb, false);
        }

        for (int j = 0; j < TN; j++) {
            if (static_cast<uint32_t>(j) >= nlive) continue;
            const uint32_t col = (cb0 + j) * 16 + lane;
            if (col >= t.count) continue;
            const uint32_t m = t.m0 + col;
            for (int i = 0; i < TM; i++) {
                auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[i][j]);
                store8(y + static_cast<size_t>(m) * n_rows + row0 + i * 8, wa, row0 + i * 8, n_rows);
            }
        }
    });
}

// ---- Kernel 5: Unified XE2_Q4 / Q3 / Q2 joint_matrix (0 LUT, 0 HASMIN, 0 TWO_SCALE) --------
template <uint32_t T, int TM, int TN, int KB, int WR, int WC>
void xe2_mm_quant(const uint8_t *p0, const uint8_t *p1, const uint8_t *p2,
                  const uint8_t *bp, const float *dp,
                  const uint32_t *tiles, uint32_t n_tiles, const uint32_t *out_idx,
                  float *y, uint32_t n_in, uint32_t n_rows, uint32_t n, uint32_t y_stride) {
    constexpr int CSPT = 4 / TN, RR = 8 * TM, SCN = KB * RR, WSW = SCN * 8, WGC = WR * WC;
    static_assert(4 % TN == 0, "tile is 4 blocks of 16 members");
    const uint32_t subs = n_in >> 5;
    const uint32_t n_cs = n_tiles * CSPT;
    const uint32_t n_rg = (n_rows + RR - 1) / RR, n_wgc = (n_cs + WC - 1) / WC, n_wgr = (n_rg + WR - 1) / WR;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<int8_t, 1> wsb(static_cast<size_t>(WGC) * WSW * 4, h);
        sycl::local_accessor<float,  1> wsd(static_cast<size_t>(WGC) * SCN, h);
        h.parallel_for(sycl::nd_range<2>({n_wgr, static_cast<size_t>(n_wgc) * WGC * 16}, {1, static_cast<size_t>(WGC) * 16}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
            const uint32_t cs = static_cast<uint32_t>(it.get_group(1)) * WC + sgi / WR;
            const uint32_t rg = static_cast<uint32_t>(it.get_group(0)) * WR + sgi % WR;
            if (cs >= n_cs || rg >= n_rg) return;
            const uint32_t g = cs / CSPT, cb0 = (cs % CSPT) * TN;
            const TileDesc t = tile_of(tiles, n, g);
            if (cb0 * 16 >= t.count) return;
            const uint32_t nlive = sycl::min(static_cast<uint32_t>(TN), (t.count + 15) / 16 - cb0);
            const uint32_t row0 = rg * RR;

            auto wsp = wsb.template get_multi_ptr<sycl::access::decorated::no>();
            uint32_t *W32 = reinterpret_cast<uint32_t *>(wsp.get()) + static_cast<size_t>(sgi) * WSW;
            float *D = wsd.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(sgi) * SCN;

            jm_cf acc[TM][TN];
            for (int i = 0; i < TM; i++)
                for (int j = 0; j < TN; j++) mxe::joint_matrix_fill(sg, acc[i][j], 0.0f);

            for (uint32_t sb0 = 0; sb0 < subs; sb0 += KB) {
                for (uint32_t uu = lane; uu < static_cast<uint32_t>(SCN); uu += 16) {
                    const uint32_t r = uu / KB, s = uu % KB, u = s * RR + r, sbi = sb0 + s, gr = row0 + r;
                    uint32_t *o = W32 + static_cast<size_t>(u) * 8;
                    if (gr < n_rows && sbi < subs) {
                        const Xe2Sub<T> d = xe2_decode_sb<T>(p0, p1, p2, gr, sbi, n_in);
                        for (int k = 0; k < 8; k++) o[k] = d.w[k];
                        D[u] = d.d;
                    } else {
                        for (int k = 0; k < 8; k++) o[k] = 0u;
                        D[u] = 0.0f;
                    }
                }
                if (sb0 + 2 * KB <= subs) {
                    for (int j = 0; j < TN; j++) {
                        if (static_cast<uint32_t>(j) >= nlive) continue;
                        const size_t blk = static_cast<size_t>(g) * 4 + cb0 + j;
                        mxe::joint_matrix_prefetch<KB * 8, 64>(sg,
                            reinterpret_cast<const int8_t *>(bp) + (blk * subs + sb0 + KB) * 512, 64, mxe::layout::row_major,
                            sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::prefetch_hint_L1});
                    }
                }
                sycl::group_barrier(sg);
                const uint32_t nsb = sycl::min(static_cast<uint32_t>(KB), subs - sb0);
                for (uint32_t s = 0; s < nsb; s++) {
                    const uint32_t sb = sb0 + s;
                    jm_a am[TM];
                    for (int i = 0; i < TM; i++)
                        mxe::joint_matrix_load(sg, am[i], wsp + (static_cast<size_t>(sgi) * WSW + static_cast<size_t>(s * RR + i * 8) * 8) * 4, 32);
                    jm_b bj[TN];
                    float dxj[TN];
                    for (int j = 0; j < TN; j++) {
                        if (static_cast<uint32_t>(j) >= nlive) continue;
                        const size_t blk = static_cast<size_t>(g) * 4 + cb0 + j;
                        mxe::joint_matrix_load(sg, bj[j],
                            sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                reinterpret_cast<const int8_t *>(bp) + (blk * subs + sb) * 512),
                            64);
                        dxj[j] = dp[(blk * subs + sb) * 16 + lane];
                    }
                    for (int j = 0; j < TN; j++) {
                        if (static_cast<uint32_t>(j) >= nlive) continue;
                        const float dx = dxj[j];
                        for (int i = 0; i < TM; i++) {
                            jm_ci mc;
                            mxe::joint_matrix_fill(sg, mc, 0);
                            mxe::joint_matrix_mad(sg, mc, am[i], bj[j], mc);
                            auto wm = sycl::ext::oneapi::detail::get_wi_data(sg, mc);
                            auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[i][j]);
                            const float *Ds = D + s * RR + i * 8;
                            for (int e = 0; e < 8; e++)
                                wa[e] = static_cast<float>(wa[e]) + (Ds[e] * dx) * static_cast<float>(wm[e]);
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
            for (int j = 0; j < TN; j++) {
                if (static_cast<uint32_t>(j) >= nlive) continue;
                const uint32_t col = (cb0 + j) * 16 + lane;
                if (col >= t.count) continue;
                const uint32_t m = t.m0 + col, orow = out_idx ? out_idx[m] : m;
                for (int i = 0; i < TM; i++) {
                    auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[i][j]);
                    store8(y + static_cast<size_t>(orow) * y_stride + row0 + i * 8, wa, row0 + i * 8, n_rows);
                }
            }
        });
    });
}

// Routed-expert joint_matrix kernel for XE2_Q4/Q3/Q2 (fused table2 optional, same or mixed type).
template <uint32_t TA, uint32_t TB>
void xe2_mm_expert(const void *const *table, const void *const *table2, const uint8_t *bp, const float *dp,
                   const uint32_t *tiles, uint32_t n_tiles, const uint32_t *out_idx,
                   float *y, float *y2, uint32_t n_in, uint32_t n_rows, uint32_t y_stride) {
    constexpr int TN = 4, KB = 4, WR = 16, RR = 8, SCN = KB * RR, WSW = SCN * 8;
    const uint32_t subs = n_in >> 5;
    const uint32_t n_rg = (n_rows + RR - 1) / RR, n_wgr = (n_rg + WR - 1) / WR, sets = table2 ? 2u : 1u;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<int8_t, 1> wsb(static_cast<size_t>(WR) * WSW * 4, h);
        sycl::local_accessor<float,  1> wsd(static_cast<size_t>(WR) * SCN, h);
        h.parallel_for(sycl::nd_range<2>({n_wgr * sets, static_cast<size_t>(n_tiles) * WR * 16}, {1, static_cast<size_t>(WR) * 16}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
            const uint32_t g = static_cast<uint32_t>(it.get_group(1));
            const uint32_t set = static_cast<uint32_t>(it.get_group(0)) / n_wgr;
            const uint32_t rg = (static_cast<uint32_t>(it.get_group(0)) % n_wgr) * WR + sgi;
            if (rg >= n_rg) return;
            const TileDesc td = tile_of(tiles, 0, g);
            const uint8_t *base = static_cast<const uint8_t *>((set ? table2 : table)[td.group]);
            const uint8_t *p0, *p1, *p2;
            if constexpr (TA == TB) {
                xe2_exp_planes<TA>(base, n_in, n_rows, p0, p1, p2);
            } else {
                if (set == 0) xe2_exp_planes<TA>(base, n_in, n_rows, p0, p1, p2);
                else          xe2_exp_planes<TB>(base, n_in, n_rows, p0, p1, p2);
            }
            float *const yo = set ? y2 : y;
            const uint32_t row0 = rg * RR;
            const uint32_t nl = sycl::min(static_cast<uint32_t>(TN), (td.count + 15) / 16);

            auto wsp = wsb.template get_multi_ptr<sycl::access::decorated::no>();
            uint32_t *W32 = reinterpret_cast<uint32_t *>(wsp.get()) + static_cast<size_t>(sgi) * WSW;
            float *D = wsd.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(sgi) * SCN;

            jm_cf acc[TN];
            for (int j = 0; j < TN; j++) mxe::joint_matrix_fill(sg, acc[j], 0.0f);

            for (uint32_t sb0 = 0; sb0 < subs; sb0 += KB) {
                for (uint32_t uu = lane; uu < static_cast<uint32_t>(SCN); uu += 16) {
                    const uint32_t r = uu / KB, s = uu % KB, u = s * RR + r, sbi = sb0 + s, gr = row0 + r;
                    uint32_t *o = W32 + static_cast<size_t>(u) * 8;
                    if (gr < n_rows && sbi < subs) {
                        if constexpr (TA == TB) {
                            const Xe2Sub<TA> d = xe2_decode_sb<TA>(p0, p1, p2, gr, sbi, n_in);
                            for (int k = 0; k < 8; k++) o[k] = d.w[k];
                            D[u] = d.d;
                        } else if (set == 0) {
                            const Xe2Sub<TA> d = xe2_decode_sb<TA>(p0, p1, p2, gr, sbi, n_in);
                            for (int k = 0; k < 8; k++) o[k] = d.w[k];
                            D[u] = d.d;
                        } else {
                            const Xe2Sub<TB> d = xe2_decode_sb<TB>(p0, p1, p2, gr, sbi, n_in);
                            for (int k = 0; k < 8; k++) o[k] = d.w[k];
                            D[u] = d.d;
                        }
                    } else {
                        for (int k = 0; k < 8; k++) o[k] = 0u;
                        D[u] = 0.0f;
                    }
                }
                if (sb0 + 2 * KB <= subs) {
                    for (uint32_t j = 0; j < nl; j++) {
                        const size_t blk = static_cast<size_t>(g) * 4 + j;
                        mxe::joint_matrix_prefetch<KB * 8, 64>(sg,
                            reinterpret_cast<const int8_t *>(bp) + (blk * subs + sb0 + KB) * 512, 64, mxe::layout::row_major,
                            sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::prefetch_hint_L1});
                    }
                }
                sycl::group_barrier(sg);
                const uint32_t nsb = sycl::min(static_cast<uint32_t>(KB), subs - sb0);
                for (uint32_t s = 0; s < nsb; s++) {
                    const uint32_t sb = sb0 + s;
                    jm_a am;
                    mxe::joint_matrix_load(sg, am, wsp + (static_cast<size_t>(sgi) * WSW + static_cast<size_t>(s * RR) * 8) * 4, 32);
                    jm_b bj[TN];
                    float dxj[TN];
                    for (uint32_t j = 0; j < nl; j++) {
                        const size_t blk = static_cast<size_t>(g) * 4 + j;
                        mxe::joint_matrix_load(sg, bj[j],
                            sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                reinterpret_cast<const int8_t *>(bp) + (blk * subs + sb) * 512),
                            64);
                        dxj[j] = dp[(blk * subs + sb) * 16 + lane];
                    }
                    for (uint32_t j = 0; j < nl; j++) {
                        const float dx = dxj[j];
                        jm_ci mc;
                        mxe::joint_matrix_fill(sg, mc, 0);
                        mxe::joint_matrix_mad(sg, mc, am, bj[j], mc);
                        auto wm = sycl::ext::oneapi::detail::get_wi_data(sg, mc);
                        auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[j]);
                        const float *Ds = D + s * RR;
                        for (int e = 0; e < 8; e++)
                            wa[e] = static_cast<float>(wa[e]) + (Ds[e] * dx) * static_cast<float>(wm[e]);
                    }
                }
                sycl::group_barrier(sg);
            }
            for (uint32_t j = 0; j < nl; j++) {
                const uint32_t col = j * 16 + lane;
                if (col >= td.count) continue;
                const uint32_t m = td.m0 + col, orow = out_idx ? out_idx[m] : m;
                auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[j]);
                store8(yo + static_cast<size_t>(orow) * y_stride + row0, wa, row0, n_rows);
            }
        });
    });
}

void guard_xe2_planes(uint32_t type, const void *p0, const void *p1, const void *p2, int n_in, int n_rows) {
    sk_guard("p0", p0, static_cast<size_t>(n_rows) * xe2_plane_row_bytes(type, 0, n_in));
    sk_guard("p1", p1, static_cast<size_t>(n_rows) * xe2_plane_row_bytes(type, 1, n_in));
    if (type == T_XE2_Q3) sk_guard("p2", p2, static_cast<size_t>(n_rows) * xe2_plane_row_bytes(type, 2, n_in));
}

void check_xe2_args(uint32_t type, int n_in) {
    if (!gguf_is_xe2(type)) die("sycl xe2: not an XE2 type (%u)", type);
    if (n_in <= 0 || n_in % 32 != 0) die("sycl xe2: n_in=%d must be a positive multiple of 32", n_in);
}

void launch_dense_mm(uint32_t type, const uint8_t *b0, const uint8_t *b1, const uint8_t *b2,
                     const uint8_t *bp, const float *dp, float *y, uint32_t ni, uint32_t nr, uint32_t nu, uint32_t nt) {
    const uint32_t subs = ni >> 5;
    const uint32_t rows_pad = xe2_pre_rows_pad(nr);
    const size_t apre_bytes = static_cast<size_t>(rows_pad) * ni;
    const size_t wdpre_bytes = static_cast<size_t>(rows_pad) * subs * sizeof(float);
    const bool use_4x2 = (nu >= 256);
    const uint32_t align_rows = use_4x2 ? 32u : 16u;
    const bool can_q8_zero_copy = (type == T_XE2_Q8) && (nr % align_rows == 0) && (wdpre_bytes <= XE2_SCL_MAX_BYTES);
    const bool can_pre = can_q8_zero_copy || (apre_bytes <= XE2_PRE_MAX_BYTES && wdpre_bytes <= XE2_SCL_MAX_BYTES);
    if (can_pre) {
        float *wdpre = static_cast<float *>(scratch_get(g_xe2_wdpre, wdpre_bytes));
        const int8_t *apre = nullptr;
        if (can_q8_zero_copy) {
            xe2_transpose_scales_q8(b1, wdpre, ni, nr);
            apre = reinterpret_cast<const int8_t *>(b0);
        } else {
            int8_t *dst = static_cast<int8_t *>(scratch_get(g_xe2_apre, apre_bytes));
            switch (type) {
                case T_XE2_Q8: xe2_decode_weights<T_XE2_Q8>(b0, b1, b2, dst, wdpre, ni, nr); break;
                case T_XE2_Q4: xe2_decode_weights<T_XE2_Q4>(b0, b1, b2, dst, wdpre, ni, nr); break;
                case T_XE2_Q3: xe2_decode_weights<T_XE2_Q3>(b0, b1, b2, dst, wdpre, ni, nr); break;
                case T_XE2_Q2: xe2_decode_weights<T_XE2_Q2>(b0, b1, b2, dst, wdpre, ni, nr); break;
            }
            apre = dst;
        }
        if (use_4x2) xe2_mm_pre<4, 2, 4, 1, 1>(apre, wdpre, bp, dp, y, ni, nr, nu, nt);
        else         xe2_mm_pre<2, 2, 4, 2, 4>(apre, wdpre, bp, dp, y, ni, nr, nu, nt);
        return;
    }
    switch (type) {
        case T_XE2_Q8: xe2_mm_q8_direct<1, 4, 16, 1>(b0, b1, bp, dp, nullptr, nt, nullptr, y, ni, nr, nu, nr); break;
        case T_XE2_Q4: xe2_mm_quant<T_XE2_Q4, 1, 4, 4, 16, 1>(b0, b1, b2, bp, dp, nullptr, nt, nullptr, y, ni, nr, nu, nr); break;
        case T_XE2_Q3: xe2_mm_quant<T_XE2_Q3, 1, 4, 4, 16, 1>(b0, b1, b2, bp, dp, nullptr, nt, nullptr, y, ni, nr, nu, nr); break;
        case T_XE2_Q2: xe2_mm_quant<T_XE2_Q2, 1, 4, 4, 16, 1>(b0, b1, b2, bp, dp, nullptr, nt, nullptr, y, ni, nr, nu, nr); break;
    }
}

void launch_expert_mm(uint32_t type, const void *const *table, const void *const *table2,
                      const uint8_t *bp, const float *dp, const uint32_t *tiles, uint32_t n_tiles,
                      const uint32_t *out_idx, float *y, float *y2, uint32_t n_in, uint32_t n_rows, uint32_t y_stride) {
    switch (type) {
        case T_XE2_Q8: xe2_mm_expert_q8_direct(table, table2, bp, dp, tiles, n_tiles, out_idx, y, y2, n_in, n_rows, y_stride); break;
        case T_XE2_Q4: xe2_mm_expert<T_XE2_Q4, T_XE2_Q4>(table, table2, bp, dp, tiles, n_tiles, out_idx, y, y2, n_in, n_rows, y_stride); break;
        case T_XE2_Q3: xe2_mm_expert<T_XE2_Q3, T_XE2_Q3>(table, table2, bp, dp, tiles, n_tiles, out_idx, y, y2, n_in, n_rows, y_stride); break;
        case T_XE2_Q2: xe2_mm_expert<T_XE2_Q2, T_XE2_Q2>(table, table2, bp, dp, tiles, n_tiles, out_idx, y, y2, n_in, n_rows, y_stride); break;
    }
}

// Canonicalize supported fused mixed-type expert pairs: (Q2, Q3) and (Q3, Q4).
bool canonical_mixed_pair(uint32_t &ta, uint32_t &tb, const void *const *&taba, const void *const *&tabb,
                          float *&ya, float *&yb) {
    if ((ta == T_XE2_Q2 && tb == T_XE2_Q3) || (ta == T_XE2_Q3 && tb == T_XE2_Q4)) return true;
    if ((ta == T_XE2_Q3 && tb == T_XE2_Q2) || (ta == T_XE2_Q4 && tb == T_XE2_Q3)) {
        std::swap(ta, tb); std::swap(taba, tabb); std::swap(ya, yb);
        return true;
    }
    return false;
}

bool launch_expert_mv_if_few(uint32_t type, const void *const *table, const void *const *table2,
                             const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, const uint32_t *out_idx,
                             const int8_t *q, const float *d, float *y, float *y2, int n_in, int n_rows, int y_stride) {
    if (!g_xe2_experts_mv || !tiles || n_tiles <= 0 || n_tiles > SK_EXP_MV_TILES) return false;
    uint32_t most = 0;
    for (int i = 0; i < n_tiles; i++) most = std::max(most, tiles[4 * i + 2]);
    if (most > static_cast<uint32_t>(SK_EXP_MV_MEMBERS)) return false;

    const uint32_t ni = static_cast<uint32_t>(n_in), nr = static_cast<uint32_t>(n_rows), ys = static_cast<uint32_t>(y_stride);
    const uint32_t nt = static_cast<uint32_t>(n_tiles);
    const uint32_t es = xe2_expert_stride(type, n_in, n_rows, 64);
    sk_guard_table("table", table, tiles, n_tiles, es, 1);
    if (table2) sk_guard_table("table2", table2, tiles, n_tiles, es, 1);
    sk_guard("q", q, 1);
    sk_guard("d", d, 1);
    sk_guard("y", y, 1);
    if (y2) sk_guard("y2", y2, 1);
    g_xe2_experts_last = SK_EXP_MV;
    switch (type) {
        case T_XE2_Q8:
            if (most == 1) xe2_mv_experts<T_XE2_Q8, T_XE2_Q8, 1, MVX_ROWS>(table, table2, tiles, nt, in_idx, out_idx, q, d, y, y2, ni, nr, ys);
            else           xe2_mv_experts<T_XE2_Q8, T_XE2_Q8, SK_EXP_MV_MEMBERS, MVX_ROWS>(table, table2, tiles, nt, in_idx, out_idx, q, d, y, y2, ni, nr, ys);
            break;
        case T_XE2_Q4:
            if (most == 1) xe2_mv_experts<T_XE2_Q4, T_XE2_Q4, 1, MVX_ROWS>(table, table2, tiles, nt, in_idx, out_idx, q, d, y, y2, ni, nr, ys);
            else           xe2_mv_experts<T_XE2_Q4, T_XE2_Q4, SK_EXP_MV_MEMBERS, MVX_ROWS>(table, table2, tiles, nt, in_idx, out_idx, q, d, y, y2, ni, nr, ys);
            break;
        case T_XE2_Q3:
            if (most == 1) xe2_mv_experts<T_XE2_Q3, T_XE2_Q3, 1, MVX_ROWS>(table, table2, tiles, nt, in_idx, out_idx, q, d, y, y2, ni, nr, ys);
            else           xe2_mv_experts<T_XE2_Q3, T_XE2_Q3, SK_EXP_MV_MEMBERS, MVX_ROWS>(table, table2, tiles, nt, in_idx, out_idx, q, d, y, y2, ni, nr, ys);
            break;
        case T_XE2_Q2:
            if (most == 1) xe2_mv_experts<T_XE2_Q2, T_XE2_Q2, 1, MVX_ROWS>(table, table2, tiles, nt, in_idx, out_idx, q, d, y, y2, ni, nr, ys);
            else           xe2_mv_experts<T_XE2_Q2, T_XE2_Q2, SK_EXP_MV_MEMBERS, MVX_ROWS>(table, table2, tiles, nt, in_idx, out_idx, q, d, y, y2, ni, nr, ys);
            break;
    }
    return true;
}

} // namespace

extern "C" {

void sk_xe2_mv(uint32_t type, const void *p0, const void *p1, const void *p2,
               const int8_t *q, const float *d, float *y, int n_in, int n_rows) {
    sk_enter("sk_xe2_mv");
    check_xe2_args(type, n_in);
    if (n_rows <= 0) return;
    guard_xe2_planes(type, p0, p1, p2, n_in, n_rows);
    sk_guard("q", q, static_cast<size_t>(n_in));
    sk_guard("d", d, static_cast<size_t>(n_in / 32) * 4);
    sk_guard("y", y, static_cast<size_t>(n_rows) * 4);
    const uint8_t *b0 = static_cast<const uint8_t *>(p0), *b1 = static_cast<const uint8_t *>(p1), *b2 = static_cast<const uint8_t *>(p2);
    switch (type) {
        case T_XE2_Q8: launch_mv_small<T_XE2_Q8>(b0, b1, b2, q, d, y, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_rows), 1); break;
        case T_XE2_Q4: launch_mv_small<T_XE2_Q4>(b0, b1, b2, q, d, y, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_rows), 1); break;
        case T_XE2_Q3: launch_mv_small<T_XE2_Q3>(b0, b1, b2, q, d, y, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_rows), 1); break;
        case T_XE2_Q2: launch_mv_small<T_XE2_Q2>(b0, b1, b2, q, d, y, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_rows), 1); break;
    }
}

void sk_xe2_mm(uint32_t type, const void *p0, const void *p1, const void *p2,
               const int8_t *q, const float *d, float *y, int n_in, int n_rows, int n) {
    sk_enter("sk_xe2_mm");
    check_xe2_args(type, n_in);
    if (n_rows <= 0 || n <= 0) return;
    if (n < SK_MM_MIN_N || n_rows < 8) {
        guard_xe2_planes(type, p0, p1, p2, n_in, n_rows);
        sk_guard("q", q, static_cast<size_t>(n) * static_cast<size_t>(n_in));
        sk_guard("d", d, static_cast<size_t>(n) * static_cast<size_t>(n_in / 32) * 4);
        sk_guard("y", y, static_cast<size_t>(n) * static_cast<size_t>(n_rows) * 4);
        const uint8_t *b0 = static_cast<const uint8_t *>(p0), *b1 = static_cast<const uint8_t *>(p1), *b2 = static_cast<const uint8_t *>(p2);
        switch (type) {
            case T_XE2_Q8: launch_mv_small<T_XE2_Q8>(b0, b1, b2, q, d, y, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_rows), static_cast<uint32_t>(n)); break;
            case T_XE2_Q4: launch_mv_small<T_XE2_Q4>(b0, b1, b2, q, d, y, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_rows), static_cast<uint32_t>(n)); break;
            case T_XE2_Q3: launch_mv_small<T_XE2_Q3>(b0, b1, b2, q, d, y, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_rows), static_cast<uint32_t>(n)); break;
            case T_XE2_Q2: launch_mv_small<T_XE2_Q2>(b0, b1, b2, q, d, y, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_rows), static_cast<uint32_t>(n)); break;
        }
        return;
    }
    guard_xe2_planes(type, p0, p1, p2, n_in, n_rows);
    sk_guard("q", q, static_cast<size_t>(n) * static_cast<size_t>(n_in));
    sk_guard("d", d, static_cast<size_t>(n) * static_cast<size_t>(n_in / 32) * 4);
    sk_guard("y", y, static_cast<size_t>(n) * static_cast<size_t>(n_rows) * 4);
    const uint32_t nt = (static_cast<uint32_t>(n) + SK_TILE - 1) / SK_TILE;
    const uint32_t subs = static_cast<uint32_t>(n_in) >> 5;
    uint8_t *bp = static_cast<uint8_t *>(scratch_get(g_xe2_bp, static_cast<size_t>(nt) * 4 * subs * 512));
    float   *dp = static_cast<float   *>(scratch_get(g_xe2_dp, static_cast<size_t>(nt) * 4 * subs * 16 * 4));
    xe2_pack_inputs(nullptr, nt, nullptr, static_cast<uint32_t>(n), q, d, static_cast<uint32_t>(n_in), bp, dp);
    const uint8_t *b0 = static_cast<const uint8_t *>(p0), *b1 = static_cast<const uint8_t *>(p1), *b2 = static_cast<const uint8_t *>(p2);
    const uint32_t ni = static_cast<uint32_t>(n_in), nr = static_cast<uint32_t>(n_rows), nu = static_cast<uint32_t>(n);
    launch_dense_mm(type, b0, b1, b2, bp, dp, y, ni, nr, nu, nt);
}

void sk_xe2_mm_experts(uint32_t type, const void *const *table, const uint32_t *tiles, int n_tiles,
                       const uint32_t *in_idx, const uint32_t *out_idx,
                       const int8_t *q, const float *d, float *y, int n_in, int n_rows, int y_stride) {
    sk_enter("sk_xe2_mm_experts");
    check_xe2_args(type, n_in);
    if (n_tiles <= 0 || n_rows <= 0) return;
    if (launch_expert_mv_if_few(type, table, nullptr, tiles, n_tiles, in_idx, out_idx, q, d, y, nullptr, n_in, n_rows, y_stride)) return;
    const uint32_t es = xe2_expert_stride(type, n_in, n_rows, 64);
    sk_guard_table("table", table, tiles, n_tiles, es, 1);
    sk_guard("q", q, 1); sk_guard("d", d, 1); sk_guard("y", y, 1);
    g_xe2_experts_last = SK_EXP_MM;
    const uint32_t nt = static_cast<uint32_t>(n_tiles), subs = static_cast<uint32_t>(n_in) >> 5;
    uint8_t *bp = static_cast<uint8_t *>(scratch_get(g_xe2_bp, static_cast<size_t>(nt) * 4 * subs * 512));
    float   *dp = static_cast<float   *>(scratch_get(g_xe2_dp, static_cast<size_t>(nt) * 4 * subs * 16 * 4));
    xe2_pack_inputs(tiles, nt, in_idx, 0, q, d, static_cast<uint32_t>(n_in), bp, dp);
    launch_expert_mm(type, table, nullptr, bp, dp, tiles, nt, out_idx, y, nullptr, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_rows), static_cast<uint32_t>(y_stride));
}

void sk_xe2_mm_experts2(uint32_t type_a, uint32_t type_b, const void *const *table_a, const void *const *table_b,
                        const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, const uint32_t *out_idx,
                        const int8_t *q, const float *d, float *y_a, float *y_b, int n_in, int n_rows, int y_stride) {
    sk_enter("sk_xe2_mm_experts2");
    check_xe2_args(type_a, n_in);
    check_xe2_args(type_b, n_in);
    if (n_tiles <= 0 || n_rows <= 0) return;
    if (type_a == type_b) {
        if (launch_expert_mv_if_few(type_a, table_a, table_b, tiles, n_tiles, in_idx, out_idx, q, d, y_a, y_b, n_in, n_rows, y_stride)) return;
        const uint32_t es = xe2_expert_stride(type_a, n_in, n_rows, 64);
        sk_guard_table("table_a", table_a, tiles, n_tiles, es, 1);
        sk_guard_table("table_b", table_b, tiles, n_tiles, es, 1);
        sk_guard("q", q, 1); sk_guard("d", d, 1); sk_guard("y_a", y_a, 1); sk_guard("y_b", y_b, 1);
        g_xe2_experts_last = SK_EXP_MM;
        const uint32_t nt = static_cast<uint32_t>(n_tiles), subs = static_cast<uint32_t>(n_in) >> 5;
        uint8_t *bp = static_cast<uint8_t *>(scratch_get(g_xe2_bp, static_cast<size_t>(nt) * 4 * subs * 512));
        float   *dp = static_cast<float   *>(scratch_get(g_xe2_dp, static_cast<size_t>(nt) * 4 * subs * 16 * 4));
        xe2_pack_inputs(tiles, nt, in_idx, 0, q, d, static_cast<uint32_t>(n_in), bp, dp);
        launch_expert_mm(type_a, table_a, table_b, bp, dp, tiles, nt, out_idx, y_a, y_b, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_rows), static_cast<uint32_t>(y_stride));
        return;
    }
    // Mixed XE2 types: fuse (Q2, Q3) / (Q3, Q2) and (Q3, Q4) / (Q4, Q3) into one work-group-uniform launch.
    const bool fused_pair = canonical_mixed_pair(type_a, type_b, table_a, table_b, y_a, y_b);
    if (g_xe2_experts_mv && tiles && n_tiles <= SK_EXP_MV_TILES) {
        uint32_t most = 0;
        for (int i = 0; i < n_tiles; i++) most = std::max(most, tiles[4 * i + 2]);
        if (most <= static_cast<uint32_t>(SK_EXP_MV_MEMBERS)) {
            if (fused_pair) {
                const uint32_t ni = static_cast<uint32_t>(n_in), nr = static_cast<uint32_t>(n_rows), ys = static_cast<uint32_t>(y_stride), nt = static_cast<uint32_t>(n_tiles);
                sk_guard_table("table_a", table_a, tiles, n_tiles, xe2_expert_stride(type_a, n_in, n_rows, 64), 1);
                sk_guard_table("table_b", table_b, tiles, n_tiles, xe2_expert_stride(type_b, n_in, n_rows, 64), 1);
                sk_guard("q", q, 1); sk_guard("d", d, 1); sk_guard("y_a", y_a, 1); sk_guard("y_b", y_b, 1);
                g_xe2_experts_last = SK_EXP_MV;
                if (type_a == T_XE2_Q2) {
                    if (most == 1) xe2_mv_experts<T_XE2_Q2, T_XE2_Q3, 1, MVX_ROWS>(table_a, table_b, tiles, nt, in_idx, out_idx, q, d, y_a, y_b, ni, nr, ys);
                    else           xe2_mv_experts<T_XE2_Q2, T_XE2_Q3, SK_EXP_MV_MEMBERS, MVX_ROWS>(table_a, table_b, tiles, nt, in_idx, out_idx, q, d, y_a, y_b, ni, nr, ys);
                } else {
                    if (most == 1) xe2_mv_experts<T_XE2_Q3, T_XE2_Q4, 1, MVX_ROWS>(table_a, table_b, tiles, nt, in_idx, out_idx, q, d, y_a, y_b, ni, nr, ys);
                    else           xe2_mv_experts<T_XE2_Q3, T_XE2_Q4, SK_EXP_MV_MEMBERS, MVX_ROWS>(table_a, table_b, tiles, nt, in_idx, out_idx, q, d, y_a, y_b, ni, nr, ys);
                }
                return;
            }
            launch_expert_mv_if_few(type_a, table_a, nullptr, tiles, n_tiles, in_idx, out_idx, q, d, y_a, nullptr, n_in, n_rows, y_stride);
            launch_expert_mv_if_few(type_b, table_b, nullptr, tiles, n_tiles, in_idx, out_idx, q, d, y_b, nullptr, n_in, n_rows, y_stride);
            return;
        }
    }
    sk_guard_table("table_a", table_a, tiles, n_tiles, xe2_expert_stride(type_a, n_in, n_rows, 64), 1);
    sk_guard_table("table_b", table_b, tiles, n_tiles, xe2_expert_stride(type_b, n_in, n_rows, 64), 1);
    sk_guard("q", q, 1); sk_guard("d", d, 1); sk_guard("y_a", y_a, 1); sk_guard("y_b", y_b, 1);
    g_xe2_experts_last = SK_EXP_MM;
    const uint32_t nt = static_cast<uint32_t>(n_tiles), subs = static_cast<uint32_t>(n_in) >> 5;
    uint8_t *bp = static_cast<uint8_t *>(scratch_get(g_xe2_bp, static_cast<size_t>(nt) * 4 * subs * 512));
    float   *dp = static_cast<float   *>(scratch_get(g_xe2_dp, static_cast<size_t>(nt) * 4 * subs * 16 * 4));
    xe2_pack_inputs(tiles, nt, in_idx, 0, q, d, static_cast<uint32_t>(n_in), bp, dp);
    if (fused_pair) {
        const uint32_t ni = static_cast<uint32_t>(n_in), nr = static_cast<uint32_t>(n_rows), ys = static_cast<uint32_t>(y_stride);
        if (type_a == T_XE2_Q2) xe2_mm_expert<T_XE2_Q2, T_XE2_Q3>(table_a, table_b, bp, dp, tiles, nt, out_idx, y_a, y_b, ni, nr, ys);
        else                    xe2_mm_expert<T_XE2_Q3, T_XE2_Q4>(table_a, table_b, bp, dp, tiles, nt, out_idx, y_a, y_b, ni, nr, ys);
        return;
    }
    launch_expert_mm(type_a, table_a, nullptr, bp, dp, tiles, nt, out_idx, y_a, nullptr, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_rows), static_cast<uint32_t>(y_stride));
    launch_expert_mm(type_b, table_b, nullptr, bp, dp, tiles, nt, out_idx, y_b, nullptr, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_rows), static_cast<uint32_t>(y_stride));
}

int sk_xe2_experts_few(uint32_t type, const uint32_t *tiles, int n_tiles, int n_in) {
    if (!gguf_is_xe2(type) || !g_xe2_experts_mv || !tiles || n_tiles <= 0 || n_tiles > SK_EXP_MV_TILES || n_in % 32 != 0) return 0;
    uint32_t most = 0;
    for (int i = 0; i < n_tiles; i++) most = std::max(most, tiles[4 * i + 2]);
    return most <= static_cast<uint32_t>(SK_EXP_MV_MEMBERS) ? 1 : 0;
}

int sk_xe2_experts_last(void) { return g_xe2_experts_last; }
void sk_xe2_experts_allow_mv(int on) { g_xe2_experts_mv = on ? 1 : 0; }

sk_xe2_pack sk_xe2_pack_stage(const int8_t *q, const float *d, int n_in, int n) {
    sk_enter("sk_xe2_pack_stage");
    if (n_in <= 0 || n_in % 32 != 0 || n <= 0) die("sycl xe2: pack_stage of %d inputs of %d values", n, n_in);
    const uint32_t nt = (static_cast<uint32_t>(n) + SK_TILE - 1) / SK_TILE;
    const uint32_t subs = static_cast<uint32_t>(n_in) >> 5;
    sk_guard("q", q, static_cast<size_t>(n) * static_cast<size_t>(n_in));
    sk_guard("d", d, static_cast<size_t>(n) * subs * 4);
    uint8_t *bp = static_cast<uint8_t *>(scratch_get(g_xe2_stage_bp, static_cast<size_t>(nt) * 4 * subs * 512));
    float   *dp = static_cast<float   *>(scratch_get(g_xe2_stage_dp, static_cast<size_t>(nt) * 4 * subs * 16 * 4));
    xe2_pack_inputs(nullptr, nt, nullptr, static_cast<uint32_t>(n), q, d, static_cast<uint32_t>(n_in), bp, dp);
    return {bp, dp, n_in, n, ++g_xe2_stage_gen};
}

void sk_xe2_mm_pk(uint32_t type, const sk_xe2_pack *pk, const void *p0, const void *p1, const void *p2,
                  float *y, int n_in, int n_rows, int n) {
    sk_enter("sk_xe2_mm_pk");
    check_xe2_args(type, n_in);
    if (n_rows <= 0 || n <= 0) return;
    if (!pk || pk->gen != g_xe2_stage_gen || pk->n_in != n_in || pk->n != n)
        die("sycl xe2: stale or mismatched packed input (gen %u/%u, n_in %d/%d, n %d/%d)",
            pk ? pk->gen : 0u, g_xe2_stage_gen, pk ? pk->n_in : -1, n_in, pk ? pk->n : -1, n);
    if (n < SK_MM_MIN_N || n_rows < 8)
        die("sycl xe2: sk_xe2_mm_pk requires n >= %d and n_rows >= 8 (got n=%d, n_rows=%d)", SK_MM_MIN_N, n, n_rows);
    guard_xe2_planes(type, p0, p1, p2, n_in, n_rows);
    sk_guard("bp", pk->bp, 1);
    sk_guard("dp", pk->dp, 1);
    sk_guard("y", y, static_cast<size_t>(n) * static_cast<size_t>(n_rows) * 4);
    const uint32_t nt = (static_cast<uint32_t>(n) + SK_TILE - 1) / SK_TILE;
    launch_dense_mm(type, static_cast<const uint8_t *>(p0), static_cast<const uint8_t *>(p1), static_cast<const uint8_t *>(p2),
                    pk->bp, pk->dp, y, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_rows), static_cast<uint32_t>(n), nt);
}

int sk_xe2_ew_quant_pack(uint32_t type, const float *gate, const float *up,
                         const uint32_t *tiles, int n_tiles, const uint32_t *in_idx,
                         int8_t *q, float *d, int n_in, int n_rows, size_t rows) {
    sk_enter("sk_xe2_ew_quant_pack");
    (void)n_rows;
    check_xe2_args(type, n_in);
    g_xe2_exp_pk.valid = false;
    const bool can_pack = tiles && in_idx && n_tiles > 0 && !sk_xe2_experts_few(type, tiles, n_tiles, n_in);
    if (!can_pack) {
        sk_ew_quant(1, type, gate, up, q, d, rows * static_cast<size_t>(n_in), 1);
        return 0;
    }
    const size_t subs = static_cast<size_t>(n_in) >> 5, nt = static_cast<size_t>(n_tiles);
    const size_t values = rows * static_cast<size_t>(n_in);
    sk_guard("gate", gate, values * 4);
    sk_guard("up", up, values * 4);
    sk_guard("q", q, values);
    sk_guard("d", d, subs * rows * 4);
    sk_guard("tiles", tiles, nt * 16);
    sk_guard("in_idx", in_idx, 4);
    uint8_t *bp = static_cast<uint8_t *>(scratch_get(g_xe2_bp, nt * 4 * subs * 512));
    float   *dp = static_cast<float   *>(scratch_get(g_xe2_dp, nt * 4 * subs * 16 * 4));
    sk_ew_quant_pack_launch(type, gate, up, q, d, static_cast<uint32_t>(n_in), tiles, static_cast<uint32_t>(n_tiles), in_idx,
                            reinterpret_cast<uint32_t *>(bp), dp, nullptr);
    g_xe2_exp_pk = {true, type, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_tiles), tiles, in_idx};
    return 1;
}

void sk_xe2_mm_experts_pk(uint32_t type, const void *const *table, const uint32_t *tiles, int n_tiles,
                          const uint32_t *in_idx, const uint32_t *out_idx,
                          const int8_t *q, const float *d, float *y, int n_in, int n_rows, int y_stride) {
    sk_enter("sk_xe2_mm_experts_pk");
    check_xe2_args(type, n_in);
    const Xe2ExpPk &s = g_xe2_exp_pk;
    if (!s.valid || s.type != type || s.n_in != static_cast<uint32_t>(n_in) ||
        s.n_tiles != static_cast<uint32_t>(n_tiles) || s.tiles != tiles || s.in_idx != in_idx)
        die("sycl xe2: sk_xe2_mm_experts_pk does not match sk_xe2_ew_quant_pack (type %u/%u, n_in %d/%u, tiles %d/%u)",
            type, s.type, n_in, s.n_in, n_tiles, s.n_tiles);
    g_xe2_exp_pk.valid = false;
    if (n_tiles <= 0 || n_rows <= 0) return;
    sk_guard_table("table", table, tiles, n_tiles, xe2_expert_stride(type, n_in, n_rows, 64), 1);
    sk_guard("q", q, 1); sk_guard("d", d, 1); sk_guard("y", y, 1);
    g_xe2_experts_last = SK_EXP_MM;
    launch_expert_mm(type, table, nullptr, static_cast<const uint8_t *>(g_xe2_bp.p), static_cast<const float *>(g_xe2_dp.p),
                     tiles, static_cast<uint32_t>(n_tiles), out_idx, y, nullptr,
                     static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_rows), static_cast<uint32_t>(y_stride));
}

void sk_xe2_reset_scratch(void) {
    if (g_xe2_bp.p) sycl::free(g_xe2_bp.p, Q());
    if (g_xe2_dp.p) sycl::free(g_xe2_dp.p, Q());
    if (g_xe2_apre.p) sycl::free(g_xe2_apre.p, Q());
    if (g_xe2_wdpre.p) sycl::free(g_xe2_wdpre.p, Q());
    if (g_xe2_stage_bp.p) sycl::free(g_xe2_stage_bp.p, Q());
    if (g_xe2_stage_dp.p) sycl::free(g_xe2_stage_dp.p, Q());
    g_xe2_bp = {};
    g_xe2_dp = {};
    g_xe2_apre = {};
    g_xe2_wdpre = {};
    g_xe2_stage_bp = {};
    g_xe2_stage_dp = {};
    g_xe2_exp_pk = {};
}
size_t sk_xe2_scratch_bytes(void) {
    return g_xe2_bp.bytes + g_xe2_dp.bytes + g_xe2_apre.bytes + g_xe2_wdpre.bytes + g_xe2_stage_bp.bytes + g_xe2_stage_dp.bytes;
}

} // extern "C"
