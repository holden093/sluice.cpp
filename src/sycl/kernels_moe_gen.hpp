// Q4.10k-b-draft: the format-generic routed-expert prompt kernel, first version. One shared kernel, and per weight type only the decode of one 32-weight sub-block (qdecode.h: int8
// values, integer scales, the float scale, and for Q4_K the minimum). Written as functions of a sycl::queue so that it runs on any SYCL device (the laptop's GPU; the OpenCL CPU
// device of carl, in mode EMU) and compiles ahead of time for intel_gpu_lnl_m (kernels_moe_gen.cpp).
//
// WHAT IT COMPUTES. The same product as sk_mm_experts (kernels.cpp, mm_expert): for every tile of up to 64 members (inputs) of one expert, y[out_idx[m]][r] = sum over the row's
// 32-weight sub-blocks sb of the sub-block term of the dot product of weight row r of the expert with the Q8_K-quantized input m. The inputs are exactly what sluice's GPU path quantizes
// today (q [member][n_in] int8 and d [member][n_in / 256] float: the Q8_K form that the CPU's quant_input makes), repacked for the matrix unit by pack_inputs below (the layout of
// kernels.cpp's pack_inputs: per tile, 4 blocks of 16 members, per sub-block a 512-byte VNNI B operand [k / 4][member][4 bytes], the members' scales and the sums of their 32 values).
// The sub-block term, in float, in this order (sub-blocks ascending, one accumulator a (row, member)):
//   equal halves (Q4_K, IQ3_S, IQ3_XXS, IQ2_XXS, IQ1_S):  v = Q * isc          Q = the int32 dpas sum of the 32 products q[k] * a[k]
//   a scale per 16 weights (IQ2_XS, IQ2_S, IQ1_M):          v = Q_0 * isc0 + Q_1 * isc1   two dpas with the SAME B operand and the weights' other half zeroed (qdecode.h, "THE DOT PRODUCT FORM")
//   Q4_K:   acc += (dscale * dx) * float(v) - (dmin * imin * dx) * float(xs)       (kterm of kernels.cpp: the activation-sum trick for the minimum)
//   others: acc += (dscale * dx) * float(v)
// dx is the input's scale, xs the sum of the member's 32 values of the sub-block. v is an exact int32 (< 2^24 for every type), so the float conversion is exact.
// For Q4_K this is the expression and the order of mm_expert<T_Q4_K>, so the two give the same bits for the same inputs (to be checked on the laptop; on carl against sluice's CPU
// product, where only the float summation order differs).
//
// STRUCTURE (the design of mm_expert, with the decode through qdecode.h). A work-group is WR = 16 sub-groups of 16 lanes, each owning 8 weight rows (a row group); the work-group
// grid is (row-group blocks) x (tiles). A sub-group takes up to NT consecutive tiles of one expert (the leader rule of mm_expert) and, per stage of KB = 4 sub-blocks, decodes the
// 8 rows x 4 sub-blocks of weights ONCE into local memory (one item each: 32 decodes over the 16 lanes, 2 a lane) and then runs the matrix step of each of its NT tiles x TN = 4 blocks of 16
// members against the same decoded A operands (8 x 32 int8 each). B operands come straight from global memory (prefetched one stage ahead on the matrix unit). GRF 256 for NT > 1.
// Modes: XMX = joint_matrix int8 8x16x32 (compile-checked ahead of time for Lunar Lake; carl cannot run it); EMU = the same code with the matrix step done by 16 lanes of scalar int32 (lane =
// member column, 8 accumulator rows a lane, exactly the data layout of the XMX step): carl runs everything but the matrix instruction itself, with the same staging, decode, scales and
// epilogue.
// What carl can and cannot test: everything of the algorithm (decode, local staging and indexing, tile chains, B operand addressing, the integer products, the float epilogue, the output
// stores) in EMU; not joint_matrix's own semantics (the shape/layout arguments are copied from mm_expert, which runs on the laptop), prefetch, GRF mode, spills, and speed.
// First version, not tuned: the decode reads bytes (qdecode.h is byte-wise, endian free); a word-wise Q4_K decode (as kernels.cpp's decode<T_Q4_K>) is the first thing to try.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "qdecode.h"

namespace kb {

namespace mxe = sycl::ext::oneapi::experimental::matrix;
using jm_a = mxe::joint_matrix<sycl::sub_group, int8_t, mxe::use::a, 8, 32, mxe::layout::row_major>;
using jm_b = mxe::joint_matrix<sycl::sub_group, int8_t, mxe::use::b, 32, 16, mxe::layout::ext_intel_packed>;
using jm_ci = mxe::joint_matrix<sycl::sub_group, int32_t, mxe::use::accumulator, 8, 16>;

enum Mode { XMX = 0, EMU = 1 };

constexpr int WR = 16, RR = 8, TN = 4, KB = 4, SCN = KB * RR;  // sub-groups a work-group, rows a row group, 16-member blocks a tile, sub-blocks a stage, decode items a stage
constexpr uint32_t TILE = 64;                                   // members of a tile (SK_TILE)

constexpr bool split16(int T) { return T == QD_IQ2_XS || T == QD_IQ2_S || T == QD_IQ1_M; }
constexpr int block_bytes(int T) {
    return T == QD_Q4_K ? 144 : T == QD_IQ3_S ? 110 : T == QD_IQ3_XXS ? 98 : T == QD_IQ2_S ? 82 : T == QD_IQ2_XS ? 74 : T == QD_IQ2_XXS ? 66 : T == QD_IQ1_M ? 56 : 50;
}

struct Args {
    const uint8_t *const *table;  // weights of each group (expert), rows row_bytes apart
    const uint32_t *tiles;        // (group, first member, members, 0) per tile
    const uint8_t *bp;            // the packed inputs (pack_inputs)
    const float *dp;              // their scales, one per (block, sub-block, lane)
    const int *xs;                // Q4_K: the sums of the 32 input values
    float *y;
    const uint32_t *out_idx;      // member -> output row; NULL: the member itself
    size_t row_bytes;
    uint32_t n_in, n_rows, y_stride;
    qd_tables tab;                // the grid tables of the IQ types (device pointers); unused by Q4_K
};

template <int T> constexpr bool HASMIN = T == QD_Q4_K;
template <int T> constexpr int NA = split16(T) ? 2 : 1;  // A operands a sub-block: two masked halves for a scale per 16 weights

// one sub-block of one row through the type's decoder
template <int T> inline void decode_sub(const uint8_t *row, uint32_t sb, const qd_tables &tab, qd_sub &o) {
    const uint8_t *blk = row + static_cast<size_t>(sb >> 3) * block_bytes(T);
    const int s = static_cast<int>(sb & 7u);
    if constexpr (T == QD_Q4_K) qd_decode_q4_k(blk, s, &tab, &o);
    else if constexpr (T == QD_IQ3_S) qd_decode_iq3_s(blk, s, &tab, &o);
    else if constexpr (T == QD_IQ3_XXS) qd_decode_iq3_xxs(blk, s, &tab, &o);
    else if constexpr (T == QD_IQ2_XXS) qd_decode_iq2_xxs(blk, s, &tab, &o);
    else if constexpr (T == QD_IQ2_XS) qd_decode_iq2_xs(blk, s, &tab, &o);
    else if constexpr (T == QD_IQ2_S) qd_decode_iq2_s(blk, s, &tab, &o);
    else if constexpr (T == QD_IQ1_S) qd_decode_iq1_s(blk, s, &tab, &o);
    else qd_decode_iq1_m(blk, s, &tab, &o);
}

inline float kterm(float d, float dm, float dx, int v, int xs) { return (d * dx) * static_cast<float>(v) - (dm * dx) * static_cast<float>(xs); }

// ---- the inputs for the matrix unit: pack_inputs of kernels.cpp for the Q8_K format (8 sub-blocks a scale), nb = 1 -----------------------------------------------------------
// q [row][n_in] int8, d [row][n_in / 256]; block (g, cb) of tile g holds its members cb * 16 ..; bp [(blk * subs + sb) * 512 bytes], dp and xs [(blk * subs + sb) * 16 + lane].
inline void pack_inputs(sycl::queue &q_, const uint32_t *tiles, uint32_t n_tiles, const uint32_t *in_idx, const int8_t *q, const float *d, uint32_t n_in, uint8_t *bp, float *dp, int *xs) {
    const uint32_t subs = n_in / 32;
    const size_t items = static_cast<size_t>(n_tiles) * 4 * subs * 16;
    q_.parallel_for(sycl::nd_range<1>(items, 64), [=](sycl::nd_item<1> it) {
        const size_t id = it.get_global_id(0);
        const uint32_t c = id & 15u;
        const size_t blk_sb = id >> 4;
        const uint32_t sb = static_cast<uint32_t>(blk_sb % subs);
        const size_t blk = blk_sb / subs;
        const uint32_t g = static_cast<uint32_t>(blk >> 2);
        const uint32_t m0 = tiles[4 * g + 1], count = tiles[4 * g + 2];
        const uint32_t col = (static_cast<uint32_t>(blk) & 3u) * 16 + c;
        if ((static_cast<uint32_t>(blk) & 3u) * 16 >= count) return;  // a block with no member: never read
        uint32_t w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float dx = 0.0f;
        int sum = 0;
        if (col < count) {
            const uint32_t m = m0 + col, row = in_idx ? in_idx[m] : m;
            const int8_t *src = q + static_cast<size_t>(row) * n_in + static_cast<size_t>(sb) * 32;
            for (int k = 0; k < 8; k++) {
                uint32_t v = 0;
                for (int b = 0; b < 4; b++) {
                    const int8_t x = src[4 * k + b];
                    v |= static_cast<uint32_t>(static_cast<uint8_t>(x)) << (8 * b);
                    sum += x;
                }
                w[k] = v;
            }
            dx = d[static_cast<size_t>(row) * (subs / 8) + sb / 8];
        }
        uint32_t *out = reinterpret_cast<uint32_t *>(bp) + blk_sb * 128;
        for (int kg = 0; kg < 8; kg++) out[kg * 16 + c] = w[kg];
        dp[blk_sb * 16 + c] = dx;
        xs[blk_sb * 16 + c] = sum;
    });
}

// ---- the kernel ----------------------------------------------------------------------------------------------------------------------------------------------------------------
template <int T, int NT, int MODE> void experts(sycl::queue &q_, const Args &a, uint32_t n_tiles) {
    constexpr int NAT = NA<T>, WSW = NAT * SCN * 8;  // staged A operands: NAT x SCN units of 32 int8, as uint32 words
    constexpr int DS = SCN * (HASMIN<T> ? 2 : 1);
    constexpr int GRF = NT == 1 ? 0 : 256;
    const uint32_t n_rg = (a.n_rows + RR - 1) / RR, n_wgr = (n_rg + WR - 1) / WR;
    const Args ar = a;
    q_.submit([&](sycl::handler &h) {
        sycl::local_accessor<int8_t, 1> wsb(sycl::range<1>(static_cast<size_t>(WR) * WSW * 4), h);
        sycl::local_accessor<float, 1> wsd(sycl::range<1>(static_cast<size_t>(WR) * DS), h);
        sycl::local_accessor<int, 1> wsc(sycl::range<1>(static_cast<size_t>(WR) * SCN * NAT), h);
        const sycl::nd_range<2> range({n_wgr, static_cast<size_t>(n_tiles) * WR * 16}, {1, static_cast<size_t>(WR) * 16});
        auto kern = [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
            const uint32_t g = static_cast<uint32_t>(it.get_group(1));
            const uint32_t rg = static_cast<uint32_t>(it.get_group(0)) * WR + sgi;
            if (rg >= n_rg) return;
            const uint32_t grp0 = ar.tiles[4 * g];
            uint32_t before = 0;  // tiles of this expert just before g
            while (before < g && ar.tiles[4 * (g - 1 - before)] == grp0) before++;
            if (before % NT != 0) return;
            uint32_t nt = 0;
            uint32_t tm0[NT], tcount[NT];
            for (; nt < NT && g + nt < n_tiles; nt++) {
                if (nt > 0 && ar.tiles[4 * (g + nt)] != grp0) break;
                tm0[nt] = ar.tiles[4 * (g + nt) + 1];
                tcount[nt] = ar.tiles[4 * (g + nt) + 2];
            }
            const uint8_t *wbase = ar.table[grp0];
            const uint32_t row0 = rg * RR, n_rows = ar.n_rows, subs = ar.n_in / 32;
            int8_t *Wb = wsb.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(sgi) * WSW * 4;
            float *D = wsd.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(sgi) * DS;
            int *C = wsc.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(sgi) * SCN * NAT;

            float accv[NT][TN][8];  // the float accumulators: column = lane, row e of the 8
            for (int u = 0; u < NT; u++)
                for (int j = 0; j < TN; j++)
                    for (int e = 0; e < 8; e++) accv[u][j][e] = 0.0f;

            for (uint32_t sb0 = 0; sb0 < subs; sb0 += KB) {
                // decode the stage: item uu = (row r, stage sub-block s), unit u = s * RR + r (the A operand of sub-block s is units s * RR .. s * RR + 7, 8 rows of 32 int8)
                for (uint32_t uu = lane; uu < static_cast<uint32_t>(SCN); uu += 16) {
                    const uint32_t r = uu / KB, s = uu % KB, u = s * RR + r, sbi = sb0 + s, gr = row0 + r;
                    qd_sub o;
                    if (gr < n_rows && sbi < subs) {
                        decode_sub<T>(wbase + static_cast<size_t>(gr) * ar.row_bytes, sbi, ar.tab, o);
                    } else {
                        for (int k = 0; k < 32; k++) o.q[k] = 0;
                        o.isc[0] = o.isc[1] = 0;
                        o.imin = 0;
                        o.dscale = o.dmin = 0.0f;
                    }
                    D[u] = o.dscale;
                    if constexpr (HASMIN<T>) D[SCN + u] = o.dmin * static_cast<float>(o.imin);
                    if constexpr (NAT == 2) {  // the first operand has the second 16 weights zeroed, the second the first 16
                        int8_t *lo = Wb + static_cast<size_t>(u) * 32, *hi = lo + static_cast<size_t>(SCN) * 32;
                        for (int k = 0; k < 16; k++) { lo[k] = o.q[k]; lo[16 + k] = 0; hi[k] = 0; hi[16 + k] = o.q[16 + k]; }
                        C[u] = o.isc[0];
                        C[SCN + u] = o.isc[1];
                    } else {
                        int8_t *dst = Wb + static_cast<size_t>(u) * 32;
                        for (int k = 0; k < 32; k++) dst[k] = o.q[k];
                        C[u] = o.isc[0];
                    }
                }
                if constexpr (MODE == XMX) {
                    if (sb0 + 2 * KB <= subs) {
                        for (uint32_t u = 0; u < static_cast<uint32_t>(NT); u++) {
                            if (u >= nt) continue;
                            const uint32_t nl = sycl::min(static_cast<uint32_t>(TN), (tcount[u] + 15) / 16);
                            for (uint32_t j = 0; j < nl; j++) {
                                const size_t blk = static_cast<size_t>(g + u) * 4 + j;
                                mxe::joint_matrix_prefetch<KB * 8, 64>(sg, reinterpret_cast<const int8_t *>(ar.bp) + (blk * subs + sb0 + KB) * 512, 64, mxe::layout::row_major,
                                                                       sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::prefetch_hint_L1});
                            }
                        }
                    }
                }
                sycl::group_barrier(sg);
                const uint32_t nsb = sycl::min(static_cast<uint32_t>(KB), subs - sb0);
                for (uint32_t s = 0; s < nsb; s++) {
                    const uint32_t sb = sb0 + s;
                    for (uint32_t u = 0; u < static_cast<uint32_t>(NT); u++) {
                        if (u >= nt) continue;
                        const uint32_t nl = sycl::min(static_cast<uint32_t>(TN), (tcount[u] + 15) / 16);
                        for (int j = 0; j < TN; j++) {
                            if (static_cast<uint32_t>(j) >= nl) continue;
                            const size_t blk = static_cast<size_t>(g + u) * 4 + j;
                            const uint8_t *bptr = ar.bp + (blk * subs + sb) * 512;
                            const float dx = ar.dp[(blk * subs + sb) * 16 + lane];
                            int xsj = 0;
                            if constexpr (HASMIN<T>) xsj = ar.xs[(blk * subs + sb) * 16 + lane];
                            int wm[8], wh[8];  // the int32 matrix results of this lane's column: the first operand's and, for a scale per 16 weights, the second's
                            for (int na = 0; na < NAT; na++) {
                                const int8_t *Aop = Wb + static_cast<size_t>((na * KB + s) * RR) * 32;  // 8 rows x 32 int8
                                int *res = na == 0 ? wm : wh;
                                if constexpr (MODE == XMX) {
                                    jm_a am;
                                    jm_b bm;
                                    jm_ci mc;
                                    mxe::joint_matrix_load(sg, am, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(Aop), 32);
                                    mxe::joint_matrix_load(sg, bm, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(reinterpret_cast<const int8_t *>(bptr)), 64);
                                    mxe::joint_matrix_fill(sg, mc, 0);
                                    mxe::joint_matrix_mad(sg, mc, am, bm, mc);
                                    auto wi = sycl::ext::oneapi::detail::get_wi_data(sg, mc);
                                    for (int e = 0; e < 8; e++) res[e] = static_cast<int>(wi[e]);
                                } else {  // the matrix step in scalar form: B[k][member = lane] is byte (k % 4) of word (k / 4) of the lane's column in the VNNI block
                                    for (int e = 0; e < 8; e++) {
                                        int sum = 0;
                                        for (int k = 0; k < 32; k++) sum += static_cast<int>(Aop[e * 32 + k]) * static_cast<int>(reinterpret_cast<const int8_t *>(bptr)[(k / 4) * 64 + lane * 4 + (k % 4)]);
                                        res[e] = sum;
                                    }
                                }
                            }
                            const float *Ds = D + s * RR;
                            const int *Cs = C + s * RR;
                            for (int e = 0; e < 8; e++) {
                                int v = wm[e] * Cs[e];
                                if constexpr (NAT == 2) v += wh[e] * Cs[SCN + e];
                                if constexpr (HASMIN<T>) accv[u][j][e] = accv[u][j][e] + kterm(Ds[e], Ds[SCN + e], dx, v, xsj);
                                else accv[u][j][e] = accv[u][j][e] + (Ds[e] * dx) * static_cast<float>(v);
                            }
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
            for (uint32_t u = 0; u < static_cast<uint32_t>(NT); u++) {
                if (u >= nt) continue;
                const uint32_t nl = sycl::min(static_cast<uint32_t>(TN), (tcount[u] + 15) / 16);
                for (int j = 0; j < TN; j++) {
                    if (static_cast<uint32_t>(j) >= nl) continue;
                    const uint32_t col = j * 16 + lane;
                    if (col >= tcount[u]) continue;
                    const uint32_t m = tm0[u] + col, orow = ar.out_idx ? ar.out_idx[m] : m;
                    float *yp = ar.y + static_cast<size_t>(orow) * ar.y_stride + row0;
                    for (int e = 0; e < 8; e++)
                        if (row0 + e < n_rows) yp[e] = accv[u][j][e];
                }
            }
        };
        if constexpr (GRF == 0 || MODE == EMU) h.parallel_for(range, kern);  // the large-GRF property is for the Xe GPU: the OpenCL CPU device rejects it
        else h.parallel_for(range, sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>}, kern);
    });
}

}  // namespace kb
