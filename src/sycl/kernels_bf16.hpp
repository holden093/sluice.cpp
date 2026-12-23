#pragma once
// KO-BF16: sluice's own BF16 GEMM for the large prompt products (64 inputs or more and 8 rows or more: docs/dev/sycl-kernels.md, "Our own BF16 kernels"), as templates over the queue.
//   y[n][n_rows] = round_bf16(x[n][n_in]) . w[n_rows][n_in]^T,  w BF16 rows row_bytes apart, x rounded and packed by sk_bf16_pack_into (the matrix unit's B layout of pack_bf16); for E5
//   (configurations 9 and 10) x rounded by sk_bf16_round_into instead, row-major [n][n_in], and the operands swapped.
// The templates take the matrix operations as a parameter: XmxOps is joint_matrix (the engine), EmuOps the same operand layouts and indexing in plain loops, for a device without a matrix
// engine (tests/test_sycl_bf16.cpp on the OpenCL CPU device). One table of configurations, run_variant, serves both, so the test runs the very instantiations' parameters.
//
// Order of additions: the direct and the shared-local-memory kernels add the products of one output in increasing k, one 16-value matrix step after the other (as mm_bf16_xmx in kernels.cpp);
// the split-K kernels add S partial sums in slice order, so their last bits differ. The configuration never depends on the number of inputs, so a member's result does not depend on the batch.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <cstdint>

namespace skbf {

namespace mxe = sycl::ext::oneapi::experimental::matrix;
using bf = sycl::ext::oneapi::bfloat16;

constexpr uint32_t TILE = 64; // members of a packed tile (SK_TILE); a tile is 4 blocks of 16 members, each block [n_in / 2 row pairs][16 members] words

struct Args {
    const uint8_t *w;    // BF16 rows
    size_t row_bytes;
    const uint32_t *bp;  // the packed inputs, device memory (E5: the inputs rounded to BF16, row-major [n][n_in], 2 bytes a value)
    float *y;            // [n][n_rows]
    float *part;         // split-K: [S][n][n_rows]
    uint32_t n_in, n_rows, n;
};

struct XmxOps {
    using A = mxe::joint_matrix<sycl::sub_group, bf, mxe::use::a, 8, 16, mxe::layout::row_major>;
    using B = mxe::joint_matrix<sycl::sub_group, bf, mxe::use::b, 16, 16, mxe::layout::ext_intel_packed>;
    using C = mxe::joint_matrix<sycl::sub_group, float, mxe::use::accumulator, 8, 16>;
    template <class T> static auto gp(const T *p) { return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(const_cast<T *>(p)); }
    template <class T> static auto lp(const T *p) { return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(const_cast<T *>(p)); }
    static void zero(sycl::sub_group sg, C &c) { mxe::joint_matrix_fill(sg, c, 0.0f); }
    static void load_a(sycl::sub_group sg, A &a, const bf *p, size_t stride) { mxe::joint_matrix_load(sg, a, gp(p), stride); }
    static void load_b(sycl::sub_group sg, B &b, const bf *p) { mxe::joint_matrix_load(sg, b, gp(p), 32); }
    static void load_b_local(sycl::sub_group sg, B &b, const bf *p) { mxe::joint_matrix_load(sg, b, lp(p), 32); }
    static void mad(sycl::sub_group sg, C &c, A &a, B &b) { mxe::joint_matrix_mad(sg, c, a, b, c); }
    static void store_c_local(sycl::sub_group sg, C &c, float *p) { mxe::joint_matrix_store(sg, c, lp(p), 16, mxe::layout::row_major); } // row r at p + 16 r
    // E5 (KO-BF16-TUNE K2): B in col_major, 16 values x 16 rows of the weights (element (k, j) at p[j * stride + k]); the accumulator stored row-major to global memory (row r at p + stride r),
    // which the device does right only for the strides and bases of the host rule (kernels_bf16.cpp, e5_block_ok)
    using Bc = mxe::joint_matrix<sycl::sub_group, bf, mxe::use::b, 16, 16, mxe::layout::col_major>;
    static void load_bc(sycl::sub_group sg, Bc &b, const bf *p, size_t stride) { mxe::joint_matrix_load(sg, b, gp(p), stride); }
    static void mad(sycl::sub_group sg, C &c, A &a, Bc &b) { mxe::joint_matrix_mad(sg, c, a, b, c); }
    static void store_c(sycl::sub_group sg, C &c, float *p, size_t stride) { mxe::joint_matrix_store(sg, c, gp(p), stride, mxe::layout::row_major); }
    static void get(sycl::sub_group sg, C &c, float *v) {
        auto wi = sycl::ext::oneapi::detail::get_wi_data(sg, c);
        for (int e = 0; e < 8; e++) v[e] = static_cast<float>(wi[e]);
    }
    static void prefetch_a(sycl::sub_group sg, const bf *p, size_t stride) {
        mxe::joint_matrix_prefetch<8, 16>(sg, const_cast<bf *>(p), stride, mxe::layout::row_major,
                                          sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::prefetch_hint_L1});
    }
};

// What the matrix unit does, in plain values: a work-item (lane L of 16) holds column L of an accumulator (8 rows), as get_wi_data gives it. It does not show how the hardware reads the
// packed operands, its register use or its speed.
struct EmuOps {
    struct A { float v[8][16]; };
    struct B { float v[16]; }; // column L of the 16 x 16 B tile: its 16 k values
    struct C { float v[8]; };
    static void zero(sycl::sub_group, C &c) { for (int r = 0; r < 8; r++) c.v[r] = 0.0f; }
    static void load_a(sycl::sub_group, A &a, const bf *p, size_t stride) {
        for (int r = 0; r < 8; r++)
            for (int k = 0; k < 16; k++) a.v[r][k] = static_cast<float>(p[static_cast<size_t>(r) * stride + k]);
    }
    static void load_b(sycl::sub_group sg, B &b, const bf *p) { // packed: row pair k / 2 (32 elements), column, then the two k of the pair
        const uint32_t lane = sg.get_local_linear_id();
        for (int k = 0; k < 16; k++) b.v[k] = static_cast<float>(p[static_cast<size_t>(k / 2) * 32 + lane * 2 + (k & 1)]);
    }
    static void load_b_local(sycl::sub_group sg, B &b, const bf *p) { load_b(sg, b, p); }
    static void mad(sycl::sub_group, C &c, A &a, B &b) {
        for (int r = 0; r < 8; r++) {
            float s = c.v[r];
            for (int k = 0; k < 16; k++) s += a.v[r][k] * b.v[k];
            c.v[r] = s;
        }
    }
    static void get(sycl::sub_group, C &c, float *v) { for (int e = 0; e < 8; e++) v[e] = c.v[e]; }
    static void store_c_local(sycl::sub_group sg, C &c, float *p) { // as XmxOps: row-major, row r at p + 16 r; the lane writes its column
        const uint32_t lane = sg.get_local_linear_id();
        for (int r = 0; r < 8; r++) p[r * 16 + lane] = c.v[r];
    }
    // E5: col_major B, element (k, j) at p[j * stride + k]; lane L holds column L, its 16 k values (the form of B above, so mad serves both)
    using Bc = B;
    static void load_bc(sycl::sub_group sg, Bc &b, const bf *p, size_t stride) {
        const uint32_t lane = sg.get_local_linear_id();
        for (int k = 0; k < 16; k++) b.v[k] = static_cast<float>(p[static_cast<size_t>(lane) * stride + k]);
    }
    static void store_c(sycl::sub_group sg, C &c, float *p, size_t stride) { // row-major to global memory, row r at p + stride r; the lane writes its column (always right: plain stores)
        const uint32_t lane = sg.get_local_linear_id();
        for (int r = 0; r < 8; r++) p[static_cast<size_t>(r) * stride + lane] = c.v[r];
    }
    static void prefetch_a(sycl::sub_group, const bf *, size_t) {}
};

// GRF 0: the device's default register file (and what a device without the property gets)
template <int GRF, class Range, class Kern> inline void launch(sycl::handler &h, const Range &r, const Kern &k) {
    if constexpr (GRF == 0) h.parallel_for(r, k);
    else h.parallel_for(r, sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>}, k);
}

// The 8 values of one column of an accumulator into y at rows row0 .. row0 + 7 (row0 + 8 <= n_rows: the callers clamp the rows).
__attribute__((always_inline)) inline void store_col(float *yp, const float *v) {
    if ((reinterpret_cast<uintptr_t>(yp) & 15u) == 0) {
        sycl::float8 f;
        for (int e = 0; e < 8; e++) f[e] = v[e];
        *reinterpret_cast<sycl::float8 *>(yp) = f;
    } else {
        for (int e = 0; e < 8; e++) yp[e] = v[e];
    }
}

// Direct loads of both operands. A sub-group owns TM tiles of 8 weight rows and TN blocks of 16 inputs, and runs over all of K. S > 1: split-K, one sub-group a slice, partials to a.part.
template <class Ops, int TM, int TN, int GRF, int PF> sycl::event gemm_direct(sycl::queue &q, const Args &a, uint32_t S) {
    const Args ar = a;
    const uint32_t n_rg = (a.n_rows + 8 * TM - 1) / (8 * TM), n_mg = (a.n + 16 * TN - 1) / (16 * TN);
    const uint32_t n_blk = 4 * ((a.n + TILE - 1) / TILE); // the blocks that are packed (those past the last member are zero)
    const uint32_t slice = ((a.n_in + S - 1) / S + 15) / 16 * 16;
    return q.submit([&](sycl::handler &h) {
        const sycl::nd_range<3> range({S, n_rg, static_cast<size_t>(n_mg) * 16}, {1, 1, 16});
        launch<GRF>(h, range, [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id();
            const uint32_t s = static_cast<uint32_t>(it.get_group(0)), rg = static_cast<uint32_t>(it.get_group(1)), mg = static_cast<uint32_t>(it.get_group(2));
            const uint32_t n_in = ar.n_in, n_rows = ar.n_rows, kp = n_in / 2;
            const size_t ws = ar.row_bytes / 2;
            const bf *wb = reinterpret_cast<const bf *>(ar.w), *bb = reinterpret_cast<const bf *>(ar.bp);
            const auto row_of = [&](int i) { return sycl::min(rg * 8 * TM + i * 8, n_rows - 8); }; // the last tiles overlap: they write the same values again
            const auto blk_of = [&](int j) { return sycl::min(mg * TN + j, n_blk - 1); };            // blocks past the last are not packed: theirs are discarded
            typename Ops::C acc[TM][TN];
            _Pragma("unroll")
            for (int i = 0; i < TM; i++)
                _Pragma("unroll")
                for (int j = 0; j < TN; j++) Ops::zero(sg, acc[i][j]);
            const uint32_t k_end = sycl::min(n_in, (s + 1) * slice);
            for (uint32_t k0 = s * slice; k0 < k_end; k0 += 16) {
                typename Ops::B b[TN];
                _Pragma("unroll")
                for (int j = 0; j < TN; j++) Ops::load_b(sg, b[j], bb + (static_cast<size_t>(blk_of(j)) * kp + k0 / 2) * 32);
                if constexpr (PF) {
                    if (k0 + 16 < k_end)
                        _Pragma("unroll")
                        for (int i = 0; i < TM; i++) Ops::prefetch_a(sg, wb + static_cast<size_t>(row_of(i)) * ws + k0 + 16, ws);
                }
                _Pragma("unroll")
                for (int i = 0; i < TM; i++) {
                    typename Ops::A am;
                    Ops::load_a(sg, am, wb + static_cast<size_t>(row_of(i)) * ws + k0, ws);
                    _Pragma("unroll")
                    for (int j = 0; j < TN; j++) Ops::mad(sg, acc[i][j], am, b[j]);
                }
            }
            float *out = S == 1 ? ar.y : ar.part + static_cast<size_t>(s) * ar.n * n_rows;
            _Pragma("unroll")
            for (int j = 0; j < TN; j++) {
                const uint32_t col = (mg * TN + j) * 16 + lane;
                if (col >= ar.n) continue;
                _Pragma("unroll")
                for (int i = 0; i < TM; i++) {
                    float v[8];
                    Ops::get(sg, acc[i][j], v);
                    store_col(out + static_cast<size_t>(col) * n_rows + row_of(i), v);
                }
            }
        });
    });
}

// E3 (KO-BF16-TUNE K1): gemm_direct's tile and K loop at S = 1, with the accumulators written to y through local memory. Per block j: the TM accumulators stored row_major into a local buffer
// of 8*TM x 16 floats (tile i at rows 8i .. 8i+7), a sub-group barrier, then for each of the block's 16 inputs c (skipped, uniformly, past n) the 16 lanes write column c's 8*TM rows: lane l rows
// l*RPL .. l*RPL+RPL-1 (RPL = TM/2; at TM = 4 rows 2l and 2l+1, as one float2 when 8-byte aligned), so one store instruction writes one column's 8*TM contiguous floats (shifted-back tiles aside);
// a barrier before the next block. Local memory 8*TM*16*4 bytes a work-group (2048 at TM = 4). The same additions in the same order as gemm_direct: bit for bit its result.
template <class Ops, int TM, int TN, int GRF> sycl::event gemm_e3(sycl::queue &q, const Args &a) {
    static_assert(TM % 2 == 0, "16 lanes share 8*TM rows");
    constexpr int RPL = TM / 2;
    const Args ar = a;
    const uint32_t n_rg = (a.n_rows + 8 * TM - 1) / (8 * TM), n_mg = (a.n + 16 * TN - 1) / (16 * TN);
    const uint32_t n_blk = 4 * ((a.n + TILE - 1) / TILE);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> lc(sycl::range<1>(8 * TM * 16), h);
        const sycl::nd_range<2> range({n_rg, static_cast<size_t>(n_mg) * 16}, {1, 16});
        launch<GRF>(h, range, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id();
            const uint32_t rg = static_cast<uint32_t>(it.get_group(0)), mg = static_cast<uint32_t>(it.get_group(1));
            const uint32_t n_in = ar.n_in, n_rows = ar.n_rows, kp = n_in / 2;
            const size_t ws = ar.row_bytes / 2;
            const bf *wb = reinterpret_cast<const bf *>(ar.w), *bb = reinterpret_cast<const bf *>(ar.bp);
            float *slm = lc.template get_multi_ptr<sycl::access::decorated::no>().get();
            const auto row_of = [&](int i) { return sycl::min(rg * 8 * TM + i * 8, n_rows - 8); };
            const auto blk_of = [&](int j) { return sycl::min(mg * TN + j, n_blk - 1); };
            typename Ops::C acc[TM][TN];
            _Pragma("unroll")
            for (int i = 0; i < TM; i++)
                _Pragma("unroll")
                for (int j = 0; j < TN; j++) Ops::zero(sg, acc[i][j]);
            for (uint32_t k0 = 0; k0 < n_in; k0 += 16) {
                typename Ops::B b[TN];
                _Pragma("unroll")
                for (int j = 0; j < TN; j++) Ops::load_b(sg, b[j], bb + (static_cast<size_t>(blk_of(j)) * kp + k0 / 2) * 32);
                _Pragma("unroll")
                for (int i = 0; i < TM; i++) {
                    typename Ops::A am;
                    Ops::load_a(sg, am, wb + static_cast<size_t>(row_of(i)) * ws + k0, ws);
                    _Pragma("unroll")
                    for (int j = 0; j < TN; j++) Ops::mad(sg, acc[i][j], am, b[j]);
                }
            }
            float *out = ar.y;
            _Pragma("unroll")
            for (int j = 0; j < TN; j++) {
                const uint32_t col0 = (mg * TN + j) * 16;
                if (col0 >= ar.n) break; // uniform over the sub-group; later blocks are past n too
                _Pragma("unroll")
                for (int i = 0; i < TM; i++) Ops::store_c_local(sg, acc[i][j], slm + 8 * i * 16);
                sycl::group_barrier(sg);
                for (uint32_t c = 0; c < 16; c++) {
                    if (col0 + c >= ar.n) break; // uniform
                    float *yc = out + static_cast<size_t>(col0 + c) * n_rows;
                    if constexpr (RPL == 2) {
                        const uint32_t r = 2 * lane;
                        float *p = yc + row_of(static_cast<int>(r / 8)) + r % 8;
                        const float v0 = slm[r * 16 + c], v1 = slm[(r + 1) * 16 + c];
                        if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0) *reinterpret_cast<sycl::float2 *>(p) = sycl::float2(v0, v1);
                        else { p[0] = v0; p[1] = v1; }
                    } else {
                        _Pragma("unroll")
                        for (int e = 0; e < RPL; e++) {
                            const uint32_t r = lane * RPL + e;
                            yc[row_of(static_cast<int>(r / 8)) + r % 8] = slm[r * 16 + c];
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
        });
    });
}

// E5 (KO-BF16-TUNE K2): the operands swapped. A = the inputs rounded to BF16 (a.bp: row-major [n][n_in], from sk_bf16_round_into), 8 inputs x 16 values a tile; B = the weights in col_major,
// 16 values x 16 rows (element (k, j) = w[r0 + j][k0 + k]); C = 8 inputs x 16 rows, which is y's own layout. A sub-group takes 4 tiles of 8 inputs and 4 blocks of 16 rows (32 inputs x 64 rows,
// 16 accumulators), input tiles shifted back to end at n - 8 and row blocks at n_rows - 16 (the overlaps write the same values again), so it needs n >= 8 and n_rows >= 16 (the caller runs E3
// below). S = 1, no local memory, no barrier. Store: BLOCK, the row-major block store of each tile (stride n_rows), which the device does right only where the host's rule allows it
// (kernels_bf16.cpp, e5_block_ok: the probe matrix of KO-BF16-TUNE T2); else per lane: lane l writes row r0 + l of the tile, its 8 values = inputs m0 .. m0 + 7. Each output adds its products
// in increasing k, one 16-value matrix step after the other, as gemm_direct: bit for bit its result.
template <class Ops, int GRF, bool BLOCK> sycl::event gemm_e5(sycl::queue &q, const Args &a) {
    constexpr int TM = 4, TN = 4;
    const Args ar = a;
    const uint32_t n_rg = (a.n_rows + 16 * TN - 1) / (16 * TN), n_ig = (a.n + 8 * TM - 1) / (8 * TM);
    return q.submit([&](sycl::handler &h) {
        const sycl::nd_range<2> range({n_rg, static_cast<size_t>(n_ig) * 16}, {1, 16});
        launch<GRF>(h, range, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id();
            const uint32_t rg = static_cast<uint32_t>(it.get_group(0)), ig = static_cast<uint32_t>(it.get_group(1));
            const uint32_t n_in = ar.n_in, n_rows = ar.n_rows, n = ar.n;
            const size_t ws = ar.row_bytes / 2;
            const bf *wb = reinterpret_cast<const bf *>(ar.w), *xb = reinterpret_cast<const bf *>(ar.bp);
            const auto in_of = [&](int i) { return sycl::min(ig * 8 * TM + i * 8, n - 8); };
            const auto row_of = [&](int j) { return sycl::min(rg * 16 * TN + j * 16, n_rows - 16); };
            typename Ops::C acc[TM][TN];
            _Pragma("unroll")
            for (int i = 0; i < TM; i++)
                _Pragma("unroll")
                for (int j = 0; j < TN; j++) Ops::zero(sg, acc[i][j]);
            for (uint32_t k0 = 0; k0 < n_in; k0 += 16) {
                typename Ops::Bc b[TN];
                _Pragma("unroll")
                for (int j = 0; j < TN; j++) Ops::load_bc(sg, b[j], wb + static_cast<size_t>(row_of(j)) * ws + k0, ws);
                _Pragma("unroll")
                for (int i = 0; i < TM; i++) {
                    typename Ops::A am;
                    Ops::load_a(sg, am, xb + static_cast<size_t>(in_of(i)) * n_in + k0, n_in);
                    _Pragma("unroll")
                    for (int j = 0; j < TN; j++) Ops::mad(sg, acc[i][j], am, b[j]);
                }
            }
            _Pragma("unroll")
            for (int i = 0; i < TM; i++)
                _Pragma("unroll")
                for (int j = 0; j < TN; j++) {
                    float *t = ar.y + static_cast<size_t>(in_of(i)) * n_rows + row_of(j);
                    if constexpr (BLOCK) Ops::store_c(sg, acc[i][j], t, n_rows);
                    else {
                        float v[8];
                        Ops::get(sg, acc[i][j], v);
                        _Pragma("unroll")
                        for (int e = 0; e < 8; e++) t[static_cast<size_t>(e) * n_rows + lane] = v[e];
                    }
                }
        });
    });
}

// The split-K partials added in slice order.
inline void reduce_parts(sycl::queue &q, const Args &a, uint32_t S) {
    const Args ar = a;
    const size_t count = static_cast<size_t>(a.n) * a.n_rows;
    q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
        float v = ar.part[id];
        for (uint32_t s = 1; s < S; s++) v += ar.part[s * count + id];
        ar.y[id] = v;
    });
}

// The inputs staged in local memory, double buffered. The W sub-groups of a work-group take the same TN blocks of inputs and W different row groups. For each K block of KB values the
// group reads the next block from global memory (each item a few words) before the matrix steps of the current one, and writes it to the other buffer after them.
template <class Ops, int TM, int TN, int W, int KB, int GRF> sycl::event gemm_slm(sycl::queue &q, const Args &a) {
    static_assert(KB % 16 == 0, "a K block holds whole matrix steps");
    constexpr uint32_t BLKW = KB / 2 * 16, BUF = TN * BLKW, LI = W * 16, PW = (BUF + LI - 1) / LI; // words: a block's K block, a buffer, the items, an item's share
    const Args ar = a;
    const uint32_t n_rg = (a.n_rows + 8 * TM - 1) / (8 * TM), n_wg = (n_rg + W - 1) / W, n_mg = (a.n + 16 * TN - 1) / (16 * TN);
    const uint32_t n_blk = 4 * ((a.n + TILE - 1) / TILE);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint32_t, 1> lb(2 * BUF, h);
        const sycl::nd_range<2> range({n_wg, static_cast<size_t>(n_mg) * LI}, {1, LI});
        launch<GRF>(h, range, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id(), li = static_cast<uint32_t>(it.get_local_id(1));
            const uint32_t mg = static_cast<uint32_t>(it.get_group(1)), rg = static_cast<uint32_t>(it.get_group(0)) * W + sg.get_group_linear_id();
            const uint32_t n_in = ar.n_in, n_rows = ar.n_rows, kp = n_in / 2;
            const size_t ws = ar.row_bytes / 2;
            const bf *wb = reinterpret_cast<const bf *>(ar.w);
            uint32_t *slm = lb.template get_multi_ptr<sycl::access::decorated::no>().get();
            const bool live = rg < n_rg; // the last work-group may have fewer row groups; its idle sub-groups still stage and meet the barriers
            const auto row_of = [&](int i) { return sycl::min(rg * 8 * TM + i * 8, n_rows - 8); };
            typename Ops::C acc[TM][TN];
            _Pragma("unroll")
            for (int i = 0; i < TM; i++)
                _Pragma("unroll")
                for (int j = 0; j < TN; j++) Ops::zero(sg, acc[i][j]);
            uint32_t priv[PW];
            auto load = [&](uint32_t kb) {
                _Pragma("unroll")
                for (uint32_t p = 0; p < PW; p++) {
                    const uint32_t idx = p * LI + li;
                    if (idx >= BUF) continue;
                    const uint32_t j = idx / BLKW, rest = idx % BLKW, pair = kb * (KB / 2) + rest / 16;
                    const uint32_t blk = sycl::min(mg * TN + j, n_blk - 1);
                    priv[p] = pair < kp ? ar.bp[(static_cast<size_t>(blk) * kp + pair) * 16 + rest % 16] : 0u;
                }
            };
            auto put = [&](uint32_t slot) {
                _Pragma("unroll")
                for (uint32_t p = 0; p < PW; p++) {
                    const uint32_t idx = p * LI + li;
                    if (idx < BUF) slm[slot * BUF + idx] = priv[p];
                }
            };
            const uint32_t n_kb = (n_in + KB - 1) / KB;
            load(0);
            put(0);
            sycl::group_barrier(it.get_group());
            for (uint32_t kb = 0; kb < n_kb; kb++) {
                const bool more = kb + 1 < n_kb;
                if (more) load(kb + 1);
                if (live) {
                    const bf *stage = reinterpret_cast<const bf *>(slm + (kb & 1u) * BUF);
                    for (uint32_t k0 = kb * KB; k0 < sycl::min(n_in, (kb + 1) * KB); k0 += 16) {
                        const uint32_t step = (k0 - kb * KB) / 16;
                        typename Ops::B b[TN];
                        _Pragma("unroll")
                        for (int j = 0; j < TN; j++) Ops::load_b_local(sg, b[j], stage + (static_cast<size_t>(j) * BLKW + step * 8 * 16) * 2);
                        _Pragma("unroll")
                        for (int i = 0; i < TM; i++) {
                            typename Ops::A am;
                            Ops::load_a(sg, am, wb + static_cast<size_t>(row_of(i)) * ws + k0, ws);
                            _Pragma("unroll")
                            for (int j = 0; j < TN; j++) Ops::mad(sg, acc[i][j], am, b[j]);
                        }
                    }
                }
                if (more) put((kb + 1) & 1u);
                sycl::group_barrier(it.get_group());
            }
            if (!live) return;
            _Pragma("unroll")
            for (int j = 0; j < TN; j++) {
                const uint32_t col = (mg * TN + j) * 16 + lane;
                if (col >= ar.n) continue;
                _Pragma("unroll")
                for (int i = 0; i < TM; i++) {
                    float v[8];
                    Ops::get(sg, acc[i][j], v);
                    store_col(ar.y + static_cast<size_t>(col) * n_rows + row_of(i), v);
                }
            }
        });
    });
}

// The configurations. parts(v) > 1: split-K with that many slices, which needs a.part of parts * n * n_rows floats.
constexpr int N_VARIANTS = 11;
inline const char *variant_name(int v) {
    static const char *const names[N_VARIANTS] = {"direct 2x4", "direct 4x4 grf256", "direct 2x8 grf256", "direct 4x4 grf256 prefetch",
                                                  "slm 4x4 w4 kb64 grf256", "slm 4x4 w4 kb128 grf256", "splitk4 4x4 grf256", "splitk8 4x4 grf256",
                                                  "e3 4x4 grf256", "e5 swapped 4x4 grf256", "e5 swapped lane 4x4 grf256"};
    return names[v];
}
inline uint32_t variant_parts(int v) { return v == 6 ? 4u : v == 7 ? 8u : 1u; }

// BIG: the large register file (256) for the configurations that name it; false where the device has no such property (the emulation).
template <class Ops, bool BIG> void run_variant(sycl::queue &q, int v, const Args &a) {
    constexpr int G = BIG ? 256 : 0;
    switch (v) {
        case 0: gemm_direct<Ops, 2, 4, 0, 0>(q, a, 1); break;
        case 1: gemm_direct<Ops, 4, 4, G, 0>(q, a, 1); break;
        case 2: gemm_direct<Ops, 2, 8, G, 0>(q, a, 1); break;
        case 3: gemm_direct<Ops, 4, 4, G, 1>(q, a, 1); break;
        case 4: gemm_slm<Ops, 4, 4, 4, 64, G>(q, a); break;
        case 5: gemm_slm<Ops, 4, 4, 4, 128, G>(q, a); break;
        case 8: gemm_e3<Ops, 4, 4, G>(q, a); break;
        case 9: gemm_e5<Ops, G, true>(q, a); break;   // the block store: only where the caller's host rule allows it (sk_bf16_own_variant)
        case 10: gemm_e5<Ops, G, false>(q, a); break; // the per-lane store
        default: gemm_direct<Ops, 4, 4, G, 0>(q, a, variant_parts(v)); reduce_parts(q, a, variant_parts(v)); break; // 6 and 7: split-K
    }
}

// Which configuration a shape takes. It reads the weight's shape only, never the batch. The two split-K branches are still the starting rule from the shapes' classes. Weights of 256 values a
// row or fewer take E5 since KO-BF16-TUNE K2 (from its T2 and T3 on hc_up, 8192 x 256; E5 was slower than the pick on every measured key with 2,048 values a row or more); E5's limit of 16
// rows always holds there, because every weight of 64 rows or fewer takes the first split-K branch. The other direct shapes take E3 since K1 (measured in its T2: never slower than
// configuration 1 on any shape and number of inputs, and bit for bit its result).
// It names only kernels that the lnl_m compiler keeps in registers: "direct 2x8" and the two local-memory kernels still hold 64 bytes a lane in memory (zeInfo private_space).
inline int pick(uint32_t n_rows, uint32_t n_in) {
    if (n_rows <= 64) return 7;                        // DeltaNet alpha / beta (32 rows): too few row groups for the threads without split-K
    if (n_in >= 4096 && n_rows <= 512) return 6;       // tall and skinny (hc_down, 260 x 8192): split-K
    if (n_in <= 256) return 9;                         // hc_up (8192 x 256): E5, the operands swapped
    return 8;                                          // everything else (wqkv, wq, ssm_out, wo, the shared expert): E3
}

} // namespace skbf
