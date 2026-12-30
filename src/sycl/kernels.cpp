// SYCL kernels: queue management, Q8_0 input quantization, F32/BF16 MV/MM kernels (including the
// matrix-engine BF16 fallback for SLUICE_BF16_OWN=0), and dispatch for XE2_* (kernels_xe2.cpp).
//
// Floating-point flags (CMakeLists.txt): -foffload-fp32-prec-div and -foffload-fp32-prec-sqrt act where the device image is
// finished (at compile for -fno-sycl-rdc AOT, at link for JIT); -fp-model=precise is required at compile.
#include "sycl_kernels.h"
#include "kernels_xe2.h"
#include "sycl_dev.hpp"
#include "sycl_mem.h"
#include "sycl_pack.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>

extern "C" {
#include "gguf.h"
#include "sycl_guard.h"
#include "util.h"
}

namespace {

void async_handler(sycl::exception_list errors) {
    for (const std::exception_ptr &p : errors) {
        try {
            std::rethrow_exception(p);
        } catch (const std::exception &e) {
            sk_record_async(e.what());
        }
    }
}

void on_terminate() {
    try {
        std::exception_ptr p = std::current_exception();
        if (p) std::rethrow_exception(p);
    } catch (const std::exception &e) {
        fprintf(stderr, "error: uncaught exception outside a guarded GPU entry (last kernel %s): %s\n", sk_where, e.what());
        exit(1);
    } catch (...) {
    }
    abort();
}

sycl::queue &Q() {
    static sycl::queue *q = nullptr;
    if (!q) {
        sycl::queue &base = sy_queue();
        q = new sycl::queue(base.get_context(), base.get_device(), async_handler, sycl::property_list{sycl::property::queue::in_order()});
        std::set_terminate(on_terminate);
    }
    return *q;
}

// BF16: the weight is the top half of a float; the input is rounded to BF16 as the CPU's quant_input does (ggml_compute_fp32_to_bf16).
inline float bf_round(float x) {
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
    const uint32_t h = (u & 0x7fffffffu) > 0x7f800000u ? (u >> 16) | 64u : (u + (0x7fffu + ((u >> 16) & 1u))) >> 16;
    return sycl::bit_cast<float>(h << 16);
}
inline sycl::float4 bf_round4(sycl::float4 v) { return sycl::float4(bf_round(v.x()), bf_round(v.y()), bf_round(v.z()), bf_round(v.w())); }

template <bool BF> inline sycl::float4 wload(const uint8_t *row, size_t i) {
    if constexpr (BF) {
        const uint32_t *p = reinterpret_cast<const uint32_t *>(row) + 2 * i;
        const uint32_t a = p[0], b = p[1];
        return sycl::float4(sycl::bit_cast<float>(a << 16), sycl::bit_cast<float>(a & 0xffff0000u), sycl::bit_cast<float>(b << 16), sycl::bit_cast<float>(b & 0xffff0000u));
    } else {
        return reinterpret_cast<const sycl::float4 *>(row)[i];
    }
}

struct MvArgs {
    const uint8_t *w;
    size_t row_bytes;
    const float *x;
    float *y;
    int n_in, n_rows;
};
typedef void (*MvFn)(const MvArgs &);

template <int R, int SGS, int SPW, bool BF = false> void mv_f32_a(const MvArgs &a) {
    const size_t groups = (static_cast<size_t>(a.n_rows) + R * SPW - 1) / (R * SPW);
    const uint8_t *w = a.w;
    const size_t row_bytes = a.row_bytes;
    const float *x = a.x;
    float *y = a.y;
    const uint32_t subs = static_cast<uint32_t>(a.n_in) / 32, n_rows = static_cast<uint32_t>(a.n_rows);
    Q().parallel_for(sycl::nd_range<1>(groups * SPW * SGS, SPW * SGS), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGS)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const uint32_t row0 = (static_cast<uint32_t>(it.get_group(0)) * SPW + sg.get_group_linear_id()) * R;
        float acc[R];
        for (int r = 0; r < R; r++) acc[r] = 0.0f;
        for (uint32_t sb = lane; sb < subs; sb += SGS) {
            const sycl::float4 *X = reinterpret_cast<const sycl::float4 *>(x) + static_cast<size_t>(sb) * 8;
            sycl::float4 xv[8];
            for (int k = 0; k < 8; k++) {
                if constexpr (BF) xv[k] = bf_round4(X[k]);
                else xv[k] = X[k];
            }
            for (int r = 0; r < R; r++) {
                if (row0 + r >= n_rows) continue;
                const uint8_t *W = w + static_cast<size_t>(row0 + r) * row_bytes;
                float s = 0.0f;
                for (int k = 0; k < 8; k++) s += sycl::dot(wload<BF>(W, static_cast<size_t>(sb) * 8 + k), xv[k]);
                acc[r] += s;
            }
        }
        for (int r = 0; r < R; r++) {
            const float v = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
            if (lane == 0 && row0 + r < n_rows) y[row0 + r] = v;
        }
    });
}

template <int R, int SGS, int SPW> void mv_f32_b(const MvArgs &a) {
    const size_t groups = (static_cast<size_t>(a.n_rows) + R * SPW - 1) / (R * SPW);
    const uint8_t *w = a.w;
    const size_t row_bytes = a.row_bytes;
    const float *x = a.x;
    float *y = a.y;
    const uint32_t n4 = static_cast<uint32_t>(a.n_in) / 4, n_rows = static_cast<uint32_t>(a.n_rows);
    Q().parallel_for(sycl::nd_range<1>(groups * SPW * SGS, SPW * SGS), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGS)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const uint32_t row0 = (static_cast<uint32_t>(it.get_group(0)) * SPW + sg.get_group_linear_id()) * R;
        float acc[R];
        for (int r = 0; r < R; r++) acc[r] = 0.0f;
        const sycl::float4 *X = reinterpret_cast<const sycl::float4 *>(x);
        for (uint32_t i = lane; i < n4; i += SGS) {
            const sycl::float4 xv = X[i];
            for (int r = 0; r < R; r++) {
                if (row0 + r >= n_rows) continue;
                const sycl::float4 *W = reinterpret_cast<const sycl::float4 *>(w + static_cast<size_t>(row0 + r) * row_bytes);
                acc[r] += sycl::dot(W[i], xv);
            }
        }
        for (int r = 0; r < R; r++) {
            const float v = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
            if (lane == 0 && row0 + r < n_rows) y[row0 + r] = v;
        }
    });
}

struct MvnArgs {
    const uint8_t *w;
    size_t row_bytes;
    const float *x;
    float *y;
    int n_in, n_rows, n;
    int slice;
};

#ifndef MVN_GROUPS
#define MVN_GROUPS 256
#endif
#ifndef MVN_MIN_SLICE
#define MVN_MIN_SLICE 16
#endif
int mvn_slice(int n, size_t row_groups, int NI) {
    size_t want = (MVN_GROUPS + row_groups - 1) / row_groups;
    size_t max_slices = static_cast<size_t>((n + MVN_MIN_SLICE - 1) / MVN_MIN_SLICE);
    size_t slices = std::max<size_t>(1, std::min(want, max_slices));
    int per = static_cast<int>((static_cast<size_t>(n) + slices - 1) / slices);
    return (per + NI - 1) / NI * NI;
}

template <int R, int SGS, int SPW, int NI, bool BF = false> void mvn_f32_a(const MvnArgs &a) {
    const size_t groups = (static_cast<size_t>(a.n_rows) + R * SPW - 1) / (R * SPW);
    const uint8_t *w = a.w;
    const size_t row_bytes = a.row_bytes;
    const float *x = a.x;
    float *y = a.y;
    const uint32_t subs = static_cast<uint32_t>(a.n_in) / 32, n_rows = static_cast<uint32_t>(a.n_rows), n_in = static_cast<uint32_t>(a.n_in), n_all = static_cast<uint32_t>(a.n);
    const uint32_t slice = static_cast<uint32_t>(a.slice), n_slices = (n_all + slice - 1) / slice;
    Q().parallel_for(sycl::nd_range<1>(groups * n_slices * SPW * SGS, SPW * SGS), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGS)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const uint32_t wg = static_cast<uint32_t>(it.get_group(0));
        const uint32_t rg = wg % static_cast<uint32_t>(groups), sl = wg / static_cast<uint32_t>(groups);
        const uint32_t row0 = (rg * SPW + sg.get_group_linear_id()) * R;
        const uint32_t lo_in = sl * slice, hi_in = lo_in + slice < n_all ? lo_in + slice : n_all;
        auto chunk = [&](auto ni, uint32_t i0) {
            constexpr int N = decltype(ni)::value;
            float acc[R][N];
            for (int r = 0; r < R; r++)
                for (int k = 0; k < N; k++) acc[r][k] = 0.0f;
            for (uint32_t sb = lane; sb < subs; sb += SGS) {
                sycl::float4 xv[N][8];
                for (int k = 0; k < N; k++) {
                    const sycl::float4 *X = reinterpret_cast<const sycl::float4 *>(x + static_cast<size_t>(i0 + k) * n_in) + static_cast<size_t>(sb) * 8;
                    for (int j = 0; j < 8; j++) {
                        if constexpr (BF) xv[k][j] = bf_round4(X[j]);
                        else xv[k][j] = X[j];
                    }
                }
                for (int r = 0; r < R; r++) {
                    if (row0 + r >= n_rows) continue;
                    const uint8_t *W = w + static_cast<size_t>(row0 + r) * row_bytes;
                    for (int k = 0; k < N; k++) {
                        float sum = 0.0f;
                        for (int j = 0; j < 8; j++) sum += sycl::dot(wload<BF>(W, static_cast<size_t>(sb) * 8 + j), xv[k][j]);
                        acc[r][k] += sum;
                    }
                }
            }
            for (int r = 0; r < R; r++)
                for (int k = 0; k < N; k++) {
                    const float v = sycl::reduce_over_group(sg, acc[r][k], sycl::plus<float>());
                    if (lane == 0 && row0 + r < n_rows) y[static_cast<size_t>(i0 + k) * n_rows + row0 + r] = v;
                }
        };
        uint32_t i0 = lo_in;
        for (; i0 + NI <= hi_in; i0 += NI) chunk(std::integral_constant<int, NI>(), i0);
        if (hi_in - i0 >= 2) { chunk(std::integral_constant<int, 2>(), i0); i0 += 2; }
        if (hi_in - i0 >= 1) chunk(std::integral_constant<int, 1>(), i0);
    });
}

struct Variant { const char *name; MvFn fn; };

const Variant v_bf16[] = {{"A r1 sg16", mv_f32_a<1, 16, 4, true>}, {"A r2 sg16", mv_f32_a<2, 16, 4, true>}, {"A r4 sg16", mv_f32_a<4, 16, 4, true>}};
const Variant v_f32[] = {
    {"A r1 sg16", mv_f32_a<1, 16, 4>}, {"A r2 sg16", mv_f32_a<2, 16, 4>}, {"A r4 sg16", mv_f32_a<4, 16, 4>},
    {"B r1 sg16", mv_f32_b<1, 16, 4>}, {"B r2 sg16", mv_f32_b<2, 16, 4>}, {"B r4 sg16", mv_f32_b<4, 16, 4>},
    {"B r1 sg32", mv_f32_b<1, 32, 2>}, {"B r2 sg32", mv_f32_b<2, 32, 2>},
};
constexpr int DEF_F32 = 1, DEF_BF16 = 0;

const Variant *table(uint32_t type, int *n, int *def) {
    switch (type) {
        case T_F32: *n = sizeof v_f32 / sizeof *v_f32; *def = DEF_F32; return v_f32;
        case T_BF16: *n = sizeof v_bf16 / sizeof *v_bf16; *def = DEF_BF16; return v_bf16;
    }
    die("sycl kernels: no matrix kernel for weight type %u", type);
}

// ---- Batch products (F32 & BF16) ---------------------------------------------------------------------------------
namespace mxe = sycl::ext::oneapi::experimental::matrix;
using jm_cf = mxe::joint_matrix<sycl::sub_group, float, mxe::use::accumulator, 8, 16>;
using jm_bfa = mxe::joint_matrix<sycl::sub_group, sycl::ext::oneapi::bfloat16, mxe::use::a, 8, 16, mxe::layout::row_major>;
using jm_bfb = mxe::joint_matrix<sycl::sub_group, sycl::ext::oneapi::bfloat16, mxe::use::b, 16, 16, mxe::layout::ext_intel_packed>;

struct MmArgs {
    const uint8_t *w;
    const uint8_t *const *table;
    const uint32_t *tiles;
    const uint32_t *in_idx, *out_idx;
    const float *x;
    const uint8_t *bp;
    uint8_t *bp32;
    float *y;
    size_t row_bytes;
    uint32_t n_in, n_rows, n, y_stride;
    const uint8_t *w2;
    uint32_t n_rows2;
    float *y2;
};
typedef void (*MmFn)(const MmArgs &, uint32_t n_tiles);

struct Scratch { void *p = nullptr; size_t bytes = 0; };
Scratch g_bp;

void *scratch(Scratch &s, size_t bytes) {
    if (bytes > s.bytes) {
        Q().wait();
        if (s.p) sycl::free(s.p, Q());
        sk_guard_forget();
        s.bytes = bytes;
        s.p = sycl::malloc_device(s.bytes, Q());
        if (!s.p) die("sycl kernels: scratch of %zu bytes failed", s.bytes);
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

template <bool BF> void mm_f32(const MmArgs &a, uint32_t n_tiles) {
    constexpr int BM = 64, BN = 64, KT = 16;
    const uint32_t n_rg = (a.n_rows + BM - 1) / BM;
    const MmArgs ar = a;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> As(KT * BM, h), Bs(KT * BN, h);
        h.parallel_for(sycl::nd_range<2>({n_rg, static_cast<size_t>(n_tiles) * 256}, {1, 256}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            const uint32_t t = static_cast<uint32_t>(it.get_local_id(1)), tx = t & 15u, ty = t >> 4;
            const uint32_t g = static_cast<uint32_t>(it.get_group(1));
            const TileDesc td = tile_of(ar.tiles, ar.n, g);
            const uint8_t *wbase = ar.table ? ar.table[td.group] : ar.w;
            const uint32_t row0 = static_cast<uint32_t>(it.get_group(0)) * BM, n_rows = ar.n_rows, n_in = ar.n_in;
            float *as = As.template get_multi_ptr<sycl::access::decorated::no>().get(), *bs = Bs.template get_multi_ptr<sycl::access::decorated::no>().get();
            const uint32_t lr = t >> 2, kq = t & 3u;
            const bool arow = row0 + lr < n_rows, bcol = lr < td.count;
            const uint32_t m = td.m0 + lr, xrow = ar.in_idx ? ar.in_idx[bcol ? m : 0] : m;
            const uint8_t *wp = wbase + static_cast<size_t>(sycl::min(row0 + lr, n_rows - 1)) * ar.row_bytes;
            const sycl::float4 *xp = reinterpret_cast<const sycl::float4 *>(ar.x + static_cast<size_t>(xrow) * n_in) + kq;
            float acc[4][4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
            for (uint32_t k0 = 0; k0 < n_in; k0 += KT) {
                sycl::group_barrier(it.get_group());
                const sycl::float4 av = arow ? wload<BF>(wp, k0 / 4 + kq) : sycl::float4(0.0f);
                sycl::float4 bv = bcol ? xp[k0 / 4] : sycl::float4(0.0f);
                if constexpr (BF) bv = bf_round4(bv);
                for (int k = 0; k < 4; k++) {
                    as[(kq * 4 + k) * BM + lr] = av[k];
                    bs[(kq * 4 + k) * BN + lr] = bv[k];
                }
                sycl::group_barrier(it.get_group());
                for (int kk = 0; kk < KT; kk++) {
                    const sycl::float4 av4 = *reinterpret_cast<const sycl::float4 *>(as + kk * BM + ty * 4), bv4 = *reinterpret_cast<const sycl::float4 *>(bs + kk * BN + tx * 4);
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++) acc[i][j] = sycl::fma(av4[i], bv4[j], acc[i][j]);
                }
            }
            for (int j = 0; j < 4; j++) {
                const uint32_t col = tx * 4 + j;
                if (col >= td.count) continue;
                const uint32_t mm = td.m0 + col, orow = ar.out_idx ? ar.out_idx[mm] : mm;
                for (int i = 0; i < 4; i++)
                    if (row0 + ty * 4 + i < n_rows) ar.y[static_cast<size_t>(orow) * ar.y_stride + row0 + ty * 4 + i] = acc[i][j];
            }
        });
    });
}

void mm_f32_thin(const MmArgs &a, uint32_t n_tiles) {
    constexpr int R = 8;
    const uint32_t n_rg = (a.n_rows + R - 1) / R;
    const MmArgs ar = a;
    Q().parallel_for(sycl::nd_range<2>({n_rg, static_cast<size_t>(n_tiles) * 256}, {1, 256}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
        const TileDesc td = tile_of(ar.tiles, ar.n, static_cast<uint32_t>(it.get_group(1)));
        const uint8_t *wbase = ar.table ? ar.table[td.group] : ar.w;
        const uint32_t row0 = static_cast<uint32_t>(it.get_group(0)) * R, n4 = ar.n_in / 4;
        for (uint32_t col = sgi; col < td.count; col += 16) {
            const uint32_t m = td.m0 + col, xr = ar.in_idx ? ar.in_idx[m] : m, orow = ar.out_idx ? ar.out_idx[m] : m;
            const sycl::float4 *xp = reinterpret_cast<const sycl::float4 *>(ar.x + static_cast<size_t>(xr) * ar.n_in);
            float acc[R];
            for (int r = 0; r < R; r++) acc[r] = 0.0f;
            for (uint32_t k = lane; k < n4; k += 16) {
                const sycl::float4 xv = xp[k];
                for (int r = 0; r < R; r++) {
                    const uint32_t row = sycl::min(row0 + r, ar.n_rows - 1);
                    acc[r] += sycl::dot(reinterpret_cast<const sycl::float4 *>(wbase + static_cast<size_t>(row) * ar.row_bytes)[k], xv);
                }
            }
            for (int r = 0; r < R; r++) {
                const float v = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                if (lane == 0 && row0 + r < ar.n_rows) ar.y[static_cast<size_t>(orow) * ar.y_stride + row0 + r] = v;
            }
        }
    });
}

void pack_bf16(const MmArgs &a, uint32_t n_tiles) {
    const MmArgs ar = a;
    const uint32_t kp = a.n_in / 2;
    const size_t items = static_cast<size_t>(n_tiles) * 4 * kp * 16;
    Q().parallel_for(sycl::nd_range<1>((items + 63) / 64 * 64, 64), [=](sycl::nd_item<1> it) {
        const size_t id = it.get_global_id(0);
        if (id >= items) return;
        const uint32_t mem = id % 16, k2 = (id / 16) % kp;
        const size_t blk = id / (16 * static_cast<size_t>(kp));
        const TileDesc td = tile_of(ar.tiles, ar.n, static_cast<uint32_t>(blk >> 2));
        const uint32_t col = static_cast<uint32_t>(blk & 3u) * 16 + mem;
        uint32_t v = 0;
        if (col < td.count) {
            const uint32_t m = td.m0 + col, xrow = ar.in_idx ? ar.in_idx[m] : m;
            const sycl::float2 f = *reinterpret_cast<const sycl::float2 *>(ar.x + static_cast<size_t>(xrow) * ar.n_in + 2 * k2);
            v = (sycl::bit_cast<uint32_t>(bf_round(f.x())) >> 16) | (sycl::bit_cast<uint32_t>(bf_round(f.y())) & 0xffff0000u);
        }
        reinterpret_cast<uint32_t *>(ar.bp32)[id] = v;
    });
}

template <int TM, bool P = false> void mm_bf16_xmx(const MmArgs &a, uint32_t n_tiles) {
    const uint32_t n_rg1 = (a.n_rows + 8 * TM - 1) / (8 * TM);
    const uint32_t n_rg = P ? n_rg1 + (a.n_rows2 + 8 * TM - 1) / (8 * TM) : n_rg1;
    const MmArgs ar = a;
    Q().submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<2>({n_rg, static_cast<size_t>(n_tiles) * 16}, {1, 16}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = static_cast<uint32_t>(sg.get_local_id()[0]);
            const uint32_t g = static_cast<uint32_t>(it.get_group(1));
            const TileDesc td = tile_of(ar.tiles, ar.n, g);
            const bool sec = P && static_cast<uint32_t>(it.get_group(0)) >= n_rg1;
            const uint32_t rg = static_cast<uint32_t>(it.get_group(0)) - (sec ? n_rg1 : 0);
            const uint32_t n_rows = sec ? ar.n_rows2 : ar.n_rows, n_in = ar.n_in;
            const size_t ws = ar.row_bytes / 2;
            const sycl::ext::oneapi::bfloat16 *wb = reinterpret_cast<const sycl::ext::oneapi::bfloat16 *>(sec ? ar.w2 : ar.table ? ar.table[td.group] : ar.w);
            const sycl::ext::oneapi::bfloat16 *bb = reinterpret_cast<const sycl::ext::oneapi::bfloat16 *>(ar.bp) + static_cast<size_t>(g) * 4 * (n_in / 2) * 32;
            uint32_t r[TM];
            for (int i = 0; i < TM; i++) r[i] = sycl::min(rg * 8 * TM + i * 8, n_rows - 8);
            jm_cf acc[TM][4];
            for (int i = 0; i < TM; i++)
                for (int j = 0; j < 4; j++) mxe::joint_matrix_fill(sg, acc[i][j], 0.0f);
            for (uint32_t k0 = 0; k0 < n_in; k0 += 16) {
                jm_bfb b[4];
                for (int j = 0; j < 4; j++)
                    mxe::joint_matrix_load(sg, b[j], sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(bb + (static_cast<size_t>(j) * (n_in / 2) + k0 / 2) * 32), 32);
                for (int i = 0; i < TM; i++) {
                    jm_bfa am;
                    mxe::joint_matrix_load(sg, am, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(wb + static_cast<size_t>(r[i]) * ws + k0), ws);
                    for (int j = 0; j < 4; j++) mxe::joint_matrix_mad(sg, acc[i][j], am, b[j], acc[i][j]);
                }
            }
            for (int j = 0; j < 4; j++) {
                const uint32_t col = static_cast<uint32_t>(j) * 16 + lane;
                if (col >= td.count) continue;
                const uint32_t m = td.m0 + col, orow = ar.out_idx ? ar.out_idx[m] : m;
                for (int i = 0; i < TM; i++) {
                    auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[i][j]);
                    store8((sec ? ar.y2 : ar.y) + static_cast<size_t>(orow) * (sec ? ar.n_rows2 : ar.y_stride) + r[i], wa, r[i], n_rows);
                }
            }
        });
    });
}

int g_experts_last = SK_EXP_NONE;
int g_bf16_last = SK_MMPATH_NONE;

struct MmVariant { const char *name; MmFn fn; };
const MmVariant mv_f32b[] = {{"64x64 k16 4x4", mm_f32<false>}, {"thin 8 rows a sub-group", mm_f32_thin}};
constexpr int MM_DEF_F32 = 0, MM_DEF_BF16 = 2;
const MmVariant mv_bf16b[] = {
    {"64x64 k16 4x4", mm_f32<true>},
    {"xmx bf16 8x16x16, 1 row block x 4 tiles", mm_bf16_xmx<1>},
    {"xmx bf16 8x16x16, 2 row blocks x 4 tiles", mm_bf16_xmx<2>},
    {"xmx bf16 8x16x16, 4 row blocks x 4 tiles", mm_bf16_xmx<4>},
};

const MmVariant *mm_table(uint32_t type, int *n, int *def) {
    switch (type) {
        case T_F32: *n = sizeof mv_f32b / sizeof *mv_f32b; *def = MM_DEF_F32; return mv_f32b;
        case T_BF16: *n = sizeof mv_bf16b / sizeof *mv_bf16b; *def = MM_DEF_BF16; return mv_bf16b;
    }
    die("sycl kernels: no batch kernel for weight type %u", type);
}

int mm_pick(uint32_t type, uint32_t n_rows) {
    if (type == T_F32) return n_rows <= 8 ? 1 : MM_DEF_F32;
    if (type == T_BF16) return n_rows >= 8 ? MM_DEF_BF16 : 0;
    die("sycl kernels: no batch kernel for weight type %u", type);
}

void mm_guard(const MmArgs &a, uint32_t n_tiles, bool packed) {
    if (n_tiles == 0) return;
    size_t in_rows = a.n, out_end = static_cast<size_t>(a.n) * a.y_stride;
    if (a.tiles) {
        sk_guard_table("table", reinterpret_cast<const void *const *>(a.table), a.tiles, static_cast<int>(n_tiles), a.row_bytes, a.n_rows);
        size_t members = 0;
        for (uint32_t i = 0; i < n_tiles; i++) members = std::max<size_t>(members, a.tiles[4 * i + 1] + a.tiles[4 * i + 2]);
        if (a.in_idx) sk_guard("in_idx", a.in_idx, members * 4);
        if (a.out_idx) sk_guard("out_idx", a.out_idx, members * 4);
        uint32_t in_top = 0, out_top = 0;
        for (uint32_t i = 0; i < n_tiles; i++)
            for (uint32_t m = a.tiles[4 * i + 1], k = 0; k < a.tiles[4 * i + 2]; k++, m++) {
                in_top = std::max(in_top, a.in_idx ? a.in_idx[m] : m);
                out_top = std::max(out_top, a.out_idx ? a.out_idx[m] : m);
            }
        in_rows = static_cast<size_t>(in_top) + 1;
        out_end = static_cast<size_t>(out_top) * a.y_stride + a.n_rows;
    } else {
        sk_guard("w", a.w, a.row_bytes * a.n_rows);
        if (a.w2) sk_guard("w2", a.w2, a.row_bytes * a.n_rows2);
    }
    if (packed) sk_guard("bp", a.bp, 1);
    else sk_guard("x", a.x, in_rows * a.n_in * 4);
    sk_guard("y", a.y, out_end * 4);
    if (a.y2) sk_guard("y2", a.y2, (a.tiles ? out_end : static_cast<size_t>(a.n) * a.n_rows2) * 4);
}

void mm_run(uint32_t type, int v, MmArgs a, uint32_t n_tiles) {
    if (a.tiles) g_experts_last = SK_EXP_MM;
    int n, def;
    const MmVariant *t = mm_table(type, &n, &def);
    if (v < 0 || v >= n) die("sycl kernels: batch kernel %d of %d", v, n);
    if (a.n_in % 64 != 0) die("sycl kernels: n_in %u is not a multiple of 64", a.n_in);
    if (n_tiles == 0) return;
    mm_guard(a, n_tiles, a.bp != nullptr && a.x == nullptr);
    if (reinterpret_cast<uintptr_t>(a.x) % 16 != 0 || a.row_bytes % 16 != 0) die("sycl kernels: f32/bf16 batch weights or inputs are not 16-byte aligned");
    if (type == T_BF16 && v != 0) {
        if (a.n_rows < 8) die("sycl kernels: the BF16 matrix-engine kernel needs 8 rows (%u)", a.n_rows);
        if (!a.bp) {
            a.bp = static_cast<const uint8_t *>(scratch(g_bp, static_cast<size_t>(n_tiles) * 4 * a.n_in * 32));
            a.bp32 = const_cast<uint8_t *>(a.bp);
            pack_bf16(a, n_tiles);
        }
    }
    static const bool nokernel = getenv("SK_MM_NOKERNEL") != nullptr;
    if (!nokernel) t[v].fn(a, n_tiles);
}

static void sk_mv_small(uint32_t type, const void *w, size_t row_bytes, const float *x, float *y, int n_in, int n_rows, int n) {
    const uint8_t *wp = static_cast<const uint8_t *>(w);
    if (n_in % 64 != 0) die("sycl kernels: n_in %d is not a multiple of 64", n_in);
    if (reinterpret_cast<uintptr_t>(wp) % 16 != 0 || row_bytes % 16 != 0 || reinterpret_cast<uintptr_t>(x) % 16 != 0)
        die("sycl kernels: f32/bf16 weights or input are not 16-byte aligned");
    sk_guard("w", w, row_bytes * static_cast<size_t>(n_rows));
    sk_guard("x", x, static_cast<size_t>(n) * n_in * 4);
    sk_guard("y", y, static_cast<size_t>(n) * n_rows * 4);
    MvnArgs a = {wp, row_bytes, x, y, n_in, n_rows, n, 0};
    switch (type) {
        case T_F32: a.slice = mvn_slice(n, (n_rows + 7) / 8, 2); mvn_f32_a<2, 16, 4, 2>(a); break;
        case T_BF16: a.slice = mvn_slice(n, (n_rows + 3) / 4, 2); mvn_f32_a<1, 16, 4, 2, true>(a); break;
        default: die("sycl kernels: no matrix kernel for weight type %u", type);
    }
}

} // namespace

extern "C" {

int sk_experts_last(void) { return g_experts_last; }

int sk_mm_experts_few(uint32_t type, const uint32_t *tiles, int n_tiles, int n_in) {
    if (gguf_is_xe2(type)) return sk_xe2_experts_few(type, tiles, n_tiles, n_in);
    return 0;
}

void sk_experts_allow_mv(int on) { sk_xe2_experts_allow_mv(on); }

void sk_mm_reset_scratch(void) {
    Q().wait();
    sk_bf16_own_reset();
    sk_xe2_reset_scratch();
    if (g_bp.p) sycl::free(g_bp.p, Q()), sk_guard_forget();
    g_bp = Scratch();
}

size_t sk_mm_scratch_bytes(void) { return sk_xe2_scratch_bytes() + g_bp.bytes; }

int sk_mm_variants(uint32_t type) {
    int n, def;
    mm_table(type, &n, &def);
    return n;
}

int sk_mm_default(uint32_t type) {
    int n, def;
    mm_table(type, &n, &def);
    return def;
}

const char *sk_mm_variant_name(uint32_t type, int v) {
    int n, def;
    const MmVariant *t = mm_table(type, &n, &def);
    if (v < 0 || v >= n) die("sycl kernels: batch kernel %d of %d", v, n);
    return t[v].name;
}

void sk_mm_variant(uint32_t type, int v, const void *w, size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows, int n) {
    (void)q; (void)d;
    sk_enter("sk_mm_variant");
    MmArgs a = {};
    a.w = static_cast<const uint8_t *>(w);
    a.x = x; a.y = y;
    a.row_bytes = row_bytes;
    a.n_in = n_in; a.n_rows = n_rows; a.n = n; a.y_stride = n_rows;
    mm_run(type, v, a, (static_cast<uint32_t>(n) + SK_TILE - 1) / SK_TILE);
}

void sk_mm_experts_variant(uint32_t type, int v, const void *const *table, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, const uint32_t *out_idx,
                           size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows, int y_stride) {
    (void)q; (void)d;
    sk_enter("sk_mm_experts_variant");
    MmArgs a = {};
    a.table = reinterpret_cast<const uint8_t *const *>(table);
    a.tiles = tiles; a.in_idx = in_idx; a.out_idx = out_idx;
    a.x = x; a.y = y;
    a.row_bytes = row_bytes;
    a.n_in = n_in; a.n_rows = n_rows; a.y_stride = y_stride;
    mm_run(type, v, a, static_cast<uint32_t>(n_tiles));
}

int sk_mm_bf16_last(void) { return g_bf16_last; }

int sk_mm_pick_dense(uint32_t type, int n, int n_in, int n_rows) {
    (void)n; (void)n_in;
    return mm_pick(type, static_cast<uint32_t>(n_rows));
}

void sk_mm(uint32_t type, const void *w, size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows, int n) {
    sk_enter("sk_mm");
    if (gguf_is_xe2(type)) {
        const uint8_t *base = static_cast<const uint8_t *>(w);
        const uint64_t o1 = xe2_align_up((uint64_t)n_rows * xe2_plane_row_bytes(type, 0, n_in), 64);
        const uint8_t *p1 = base + o1;
        const uint8_t *p2 = type == T_XE2_Q3 ? p1 + xe2_align_up((uint64_t)n_rows * xe2_plane_row_bytes(type, 1, n_in), 64) : nullptr;
        sk_xe2_mm(type, base, p1, p2, q, d, y, n_in, n_rows, n);
        return;
    }
    if (n == 1) {
        if (type == T_BF16) g_bf16_last = SK_MMPATH_MV;
        sk_mv(type, w, row_bytes, x, q, d, y, n_in, n_rows);
        return;
    }
    if (n < SK_MM_MIN_N) {
        if (type == T_BF16) g_bf16_last = SK_MMPATH_MV;
        sk_mv_small(type, w, row_bytes, x, y, n_in, n_rows, n);
        return;
    }
    const int v = mm_pick(type, static_cast<uint32_t>(n_rows));
    if (type == T_BF16 && v != 0 && sk_bf16_own_on()) {
        g_bf16_last = SK_MMPATH_OWN;
        sk_guard("w", w, row_bytes * static_cast<size_t>(n_rows));
        sk_guard("y", y, static_cast<size_t>(n) * n_rows * 4);
        sk_bf16_own_variant(sk_bf16_own_pick(n_rows, n_in), w, row_bytes, x, y, n_in, n_rows, n);
        return;
    }
    if (type == T_BF16) g_bf16_last = v == 0 ? SK_MMPATH_SIMT : SK_MMPATH_XMX;
    sk_mm_variant(type, v, w, row_bytes, x, q, d, y, n_in, n_rows, n);
}

void sk_mm_experts(uint32_t type, const void *const *table, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, const uint32_t *out_idx,
                   size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows, int y_stride) {
    sk_enter("sk_mm_experts");
    if (gguf_is_xe2(type)) {
        sk_xe2_mm_experts(type, table, tiles, n_tiles, in_idx, out_idx, q, d, y, n_in, n_rows, y_stride);
        g_experts_last = sk_xe2_experts_last();
        return;
    }
    sk_mm_experts_variant(type, mm_pick(type, static_cast<uint32_t>(n_rows)), table, tiles, n_tiles, in_idx, out_idx, row_bytes, x, q, d, y, n_in, n_rows, y_stride);
}

void sk_mm_experts2(uint32_t type_a, uint32_t type_b, const void *const *table_a, const void *const *table_b, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx,
                    const uint32_t *out_idx, size_t row_bytes_a, size_t row_bytes_b, const float *x, const int8_t *q, const float *d, float *y_a, float *y_b, int n_in, int n_rows, int y_stride) {
    sk_enter("sk_mm_experts2");
    if (gguf_is_xe2(type_a) || gguf_is_xe2(type_b)) {
        sk_xe2_mm_experts2(type_a, type_b, table_a, table_b, tiles, n_tiles, in_idx, out_idx, q, d, y_a, y_b, n_in, n_rows, y_stride);
        g_experts_last = sk_xe2_experts_last();
        return;
    }
    sk_mm_experts(type_a, table_a, tiles, n_tiles, in_idx, out_idx, row_bytes_a, x, q, d, y_a, n_in, n_rows, y_stride);
    sk_mm_experts(type_b, table_b, tiles, n_tiles, in_idx, out_idx, row_bytes_b, x, q, d, y_b, n_in, n_rows, y_stride);
}

int sk_mv_variants(uint32_t type) {
    int n, def;
    table(type, &n, &def);
    return n;
}

int sk_mv_default(uint32_t type) {
    int n, def;
    table(type, &n, &def);
    return def;
}

const char *sk_mv_variant_name(uint32_t type, int v) {
    int n, def;
    const Variant *t = table(type, &n, &def);
    if (v < 0 || v >= n) die("sycl kernels: layout %d of %d", v, n);
    return t[v].name;
}

void sk_mv_variant(uint32_t type, int v, const void *w, size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows) {
    (void)q; (void)d;
    sk_enter("sk_mv_variant");
    int n, def;
    const Variant *t = table(type, &n, &def);
    if (v < 0 || v >= n) die("sycl kernels: layout %d of %d", v, n);
    const uint8_t *wp = static_cast<const uint8_t *>(w);
    if (n_in % 64 != 0) die("sycl kernels: n_in %d is not a multiple of 64", n_in);
    if (reinterpret_cast<uintptr_t>(wp) % 16 != 0 || row_bytes % 16 != 0 || reinterpret_cast<uintptr_t>(x) % 16 != 0)
        die("sycl kernels: f32/bf16 weights or input are not 16-byte aligned");
    sk_guard("w", wp, row_bytes * static_cast<size_t>(n_rows));
    sk_guard("x", x, static_cast<size_t>(n_in) * 4);
    sk_guard("y", y, static_cast<size_t>(n_rows) * 4);
    MvArgs a = {wp, row_bytes, x, y, n_in, n_rows};
    t[v].fn(a);
}

void sk_mv(uint32_t type, const void *w, size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows) {
    sk_enter("sk_mv");
    if (gguf_is_xe2(type)) {
        const uint8_t *base = static_cast<const uint8_t *>(w);
        const uint64_t o1 = xe2_align_up((uint64_t)n_rows * xe2_plane_row_bytes(type, 0, n_in), 64);
        const uint8_t *p1 = base + o1;
        const uint8_t *p2 = type == T_XE2_Q3 ? p1 + xe2_align_up((uint64_t)n_rows * xe2_plane_row_bytes(type, 1, n_in), 64) : nullptr;
        sk_xe2_mv(type, base, p1, p2, q, d, y, n_in, n_rows);
        return;
    }
    sk_mv_variant(type, sk_mv_default(type), w, row_bytes, x, q, d, y, n_in, n_rows);
}

void sk_wait(void) {
    try {
        Q().wait_and_throw();
    } catch (const sycl::exception &e) {
        sk_fail(e.what(), "");
    }
    sk_check_async();
}

// Q8_0: one sub-group per 32-value block, two values a lane. The scale is the float of the f16 amax / 127.
void sk_quant_q8_0(const float *x, int8_t *q, float *d, int n) {
    sk_enter("sk_quant_q8_0");
    if (n > 0) sk_guard("x", x, static_cast<size_t>(n) * 4), sk_guard("q", q, n), sk_guard("d", d, n / 32 * 4);
    if (n % 32 != 0) die("sycl kernels: quant_q8_0 of %d values", n);
    constexpr int SPW = 4;
    const uint32_t nb = static_cast<uint32_t>(n) / 32;
    const size_t groups = (nb + SPW - 1) / SPW;
    Q().parallel_for(sycl::nd_range<1>(groups * SPW * 16, SPW * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const uint32_t blk = static_cast<uint32_t>(it.get_group(0)) * SPW + sg.get_group_linear_id();
        if (blk >= nb) return;
        const float *xb = x + static_cast<size_t>(blk) * 32;
        int8_t *qb = q + static_cast<size_t>(blk) * 32;
        const float v0 = xb[lane], v1 = xb[lane + 16];
        const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
        const float mul = amax != 0.0f ? 127.0f / amax : 0.0f;
        const float a0 = sycl::rint(v0 * mul), a1 = sycl::rint(v1 * mul);
        qb[lane] = static_cast<int8_t>(sycl::clamp(a0, -128.0f, 127.0f));
        qb[lane + 16] = static_cast<int8_t>(sycl::clamp(a1, -128.0f, 127.0f));
        if (lane == 0) d[blk] = static_cast<float>(static_cast<sycl::half>(amax / 127.0f));
    });
}

void sk_fp_selftest(const float *a, const float *b, float *div, float *sq, float *rcp127, float *d127, int n) {
    sk_enter("sk_fp_selftest");
    Q().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> i) {
        div[i] = a[i] / b[i];
        sq[i] = sycl::sqrt(a[i]);
        rcp127[i] = 127.0f / b[i];
        d127[i] = a[i] / 127.0f;
    });
}

int sk_bf16_pk_ok(int n_in, int n_rows, int n) { return n >= SK_MM_MIN_N && n_rows >= 8 && n_in % 64 == 0; }

static void bf16_pk_check(const sk_bfpack *pk, int n_in, int n, int rows) {
    if (pk->gen != sk_pack_stage_gen()) die("sycl kernels: a packed BF16 input of stage %u is used in stage %u (its lifetime ended at the next sk_bf16_pack_stage)", pk->gen, sk_pack_stage_gen());
    if (pk->n_in != n_in || pk->n != n || !sk_bf16_pk_ok(n_in, rows, n)) die("sycl kernels: packed BF16 input of %d x %d used for %d x %d, %d rows", pk->n, pk->n_in, n, n_in, rows);
}

void sk_mm_bf16_pk(const sk_bfpack *pk, const void *w, size_t row_bytes, float *y, int n_in, int n_rows, int n) {
    sk_enter("sk_mm_bf16_pk");
    bf16_pk_check(pk, n_in, n, n_rows);
    MmArgs a = {};
    a.w = static_cast<const uint8_t *>(w);
    a.y = y;
    a.row_bytes = row_bytes;
    a.n_in = n_in; a.n_rows = n_rows; a.n = n; a.y_stride = n_rows;
    a.bp = pk->bp;
    mm_run(T_BF16, MM_DEF_BF16, a, (static_cast<uint32_t>(n) + SK_TILE - 1) / SK_TILE);
}

void sk_mm_bf16_pk2(const sk_bfpack *pk, const void *w0, float *y0, int rows0, const void *w1, float *y1, int rows1, size_t row_bytes, int n_in, int n) {
    sk_enter("sk_mm_bf16_pk2");
    bf16_pk_check(pk, n_in, n, rows0);
    bf16_pk_check(pk, n_in, n, rows1);
    if (reinterpret_cast<uintptr_t>(w0) % 16 != 0 || reinterpret_cast<uintptr_t>(w1) % 16 != 0 || row_bytes % 16 != 0) die("sycl kernels: BF16 pair weights are not 16-byte aligned");
    MmArgs a = {};
    a.w = static_cast<const uint8_t *>(w0);
    a.w2 = static_cast<const uint8_t *>(w1);
    a.y = y0; a.y2 = y1;
    a.row_bytes = row_bytes;
    a.n_in = n_in; a.n_rows = rows0; a.n_rows2 = rows1; a.n = n; a.y_stride = rows0;
    a.bp = pk->bp;
    g_experts_last = SK_EXP_NONE;
    mm_guard(a, (static_cast<uint32_t>(n) + SK_TILE - 1) / SK_TILE, true);
    mm_bf16_xmx<2, true>(a, (static_cast<uint32_t>(n) + SK_TILE - 1) / SK_TILE);
}

} // extern "C"

sycl::queue &sk_queue() { return Q(); }
