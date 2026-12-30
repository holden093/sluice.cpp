// Q4.12k-b1: the routed-expert types of the GSQ-RCO files that the SYCL kernels did not read: IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M and IQ1_S. checked on the GPU in Q4.12k-b2 (test_sycl_moegen and sycl_lowiq).
// The engine takes these batch kernels only in tests and benches (a prompt uses kernels_moe_gen); the few-member form runs the decode step. Included by kernels.cpp (after `struct Sub`), in the kernels' anonymous namespace.
//
// The one hook the kernels need is `decode<T>`: a sub-block of 32 weights of a row as int8 values and two integer scales (kernels.cpp, struct Sub). For these types it is
// qdecode.h's qd_decode (src/sycl/qdecode.h, bit-exact with ggml's dequantization on the host: docs/dev/sycl-kernels.md, "Block decoders"), with the grids read from one device
// copy (LowIqTables) that kernels.cpp passes where IQ3_S passes its grid (the `grid` argument, as a pointer to words: the argument structs are unchanged).
//   Sub.w   the 32 int8 values, 4 to a word, in row order (q[0] in the low byte)
//   Sub.lo  qd_sub.isc[0] (weights 0..15), Sub.hi qd_sub.isc[1] (weights 16..31): they differ for IQ2_XS, IQ2_S and IQ1_M (a scale per 16 weights). The generation-path kernels sum the two halves with their own
//           scales (lo * s.lo + hi * s.hi); every batch kernel runs two matrix steps for these types, as for Q6_K (TWO_SCALE<T> in kernels.cpp, two_scale.h), and they are equal for IQ3_XXS and IQ2_XXS
//   Sub.d   qd_sub.dscale: the block's float scale with the power of two of the type (d/4 for IQ3_XXS, d/8 for the others), so that weight = (d * isc) * q exactly as ggml's
//   Sub.dm  0 (no minimum)
// The value of every weight equals ggml's dequantize_row_<type> bit for bit (qdecode); the kernels' sums differ from the CPU's only by the order of the float additions, as for
// the other types. Rows are read byte by byte (the types' blocks are 56 to 98 bytes, even, so a row is only 2-byte aligned at worst): slow, and the first thing b2 may tune
// (a planar layout like Y5f's IQ3_S, or word loads of the aligned fields).
#pragma once
#include "qdecode.h"

template <uint32_t T> constexpr bool LOWIQ = T == T_IQ3_XXS || T == T_IQ2_XXS || T == T_IQ2_XS || T == T_IQ2_S || T == T_IQ1_M || T == T_IQ1_S;

// The runtime form of LOWIQ<T>.
inline bool LOWIQ_TYPE(uint32_t t) { return t == T_IQ3_XXS || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ1_M || t == T_IQ1_S; }

// The grids and the sign table of the six types, in one block of device memory (31,872 bytes).
struct LowIqTables {
    uint8_t ksigns[128];
    uint64_t iq2xxs[256], iq2xs[512], iq2s[1024], iq1s[2048];
    uint32_t iq3xxs[256];
};

template <uint32_t T> inline Sub decode_lowiq(const uint8_t *row, uint32_t sb, const uint32_t *grid) {
    const LowIqTables *lt = reinterpret_cast<const LowIqTables *>(grid);
    const qd_tables t = {lt->ksigns, lt->iq2xxs, lt->iq2xs, lt->iq2s, lt->iq1s, lt->iq3xxs, nullptr};
    constexpr int QT = static_cast<int>(T); // the type ids are ggml's, as qdecode.h's
    qd_sub o;
    qd_decode(QT, row + static_cast<size_t>(sb >> 3) * static_cast<size_t>(qd_block_bytes(QT)), static_cast<int>(sb & 7u), &t, &o);
    Sub r;
    for (uint32_t g = 0; g < 8; g++)
        r.w[g] = static_cast<uint32_t>(static_cast<uint8_t>(o.q[4 * g])) | (static_cast<uint32_t>(static_cast<uint8_t>(o.q[4 * g + 1])) << 8) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(o.q[4 * g + 2])) << 16) | (static_cast<uint32_t>(static_cast<uint8_t>(o.q[4 * g + 3])) << 24);
    r.lo = o.isc[0];
    r.hi = o.isc[1];
    r.d = o.dscale;
    r.dm = 0.0f;
    return r;
}

// The device copy, made once (like grid_dev for IQ3_S). The host tables are src/tables.c's.
inline const uint32_t *lowiq_dev(sycl::queue &q) {
    static LowIqTables *g = nullptr;
    if (!g) {
        g = sycl::malloc_device<LowIqTables>(1, q);
        if (!g) die("sycl kernels: device allocation for the low-bit IQ grids failed");
        LowIqTables h;
        memcpy(h.ksigns, ksigns_iq2xs, sizeof h.ksigns);
        memcpy(h.iq2xxs, iq2xxs_grid, sizeof h.iq2xxs);
        memcpy(h.iq2xs, iq2xs_grid, sizeof h.iq2xs);
        memcpy(h.iq2s, iq2s_grid, sizeof h.iq2s);
        memcpy(h.iq1s, iq1s_grid, sizeof h.iq1s);
        memcpy(h.iq3xxs, iq3xxs_grid, sizeof h.iq3xxs);
        q.memcpy(g, &h, sizeof h).wait();
    }
    return reinterpret_cast<const uint32_t *>(g);
}
