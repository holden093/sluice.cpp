// SYCL kernels (Y1, Y2). See sycl_kernels.h. The math follows src/quant.c (quantization) and the CPU quant_dot_*
// functions per 32-value sub-block, as the earlier GPU matrix shader did: an exact integer dot product of 32 values, scaled by
// the weight's and the input's block scales; only the order of float additions differs from the CPU.
//
// Floating-point flags (CMakeLists.txt): -foffload-fp32-prec-div and -foffload-fp32-prec-sqrt act where the device image is
// finished: at this file's compile in an ahead-of-time build, at the link in a JIT build, so both get them (the quantization
// scales use float division, which must equal the CPU's bit for bit). -fp-model=precise is required at the compile.
#include "sycl_kernels.h"
#include "kernels_xe2.h"
#include "sycl_dev.hpp"
#include "sycl_mem.h"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <type_traits>
#include <vector>
#include <sycl/ext/oneapi/dot_product.hpp>
#include <cstring>
#include "qdecode.h" // Q4.12k-b1 (hook 1 of 7): the block decoders of the low-bit IQ types
#include "sycl_pack.h" // Q4.10k-d hook K0: the packed-input API (kernels_pack.cpp)

extern "C" {
#include "gguf.h"
#include "tables.h"
#include "sycl_guard.h"
#include "util.h"
}

namespace {

// Kernels run on their own in-order queue of the same device and context as the memory layer's, so successive
// kernels run in order without events.
// Asynchronous errors are recorded by the queue's handler and reported by the next sk_wait (sycl_guard.h).
void async_handler(sycl::exception_list errors) {
    for (const std::exception_ptr &p : errors) {
        try {
            std::rethrow_exception(p);
        } catch (const std::exception &e) {
            sk_record_async(e.what());
        }
    }
}

// Backstop: a SYCL exception that escaped every guarded entry point (an sk_* called outside gpu_create/gpu_decode_rows) is reported as one line and exits,
// not an abort with a core dump. The guarded entries report with the kernel name and never get here.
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

// iq3s_grid in device memory (the host table is not visible to device code), copied once.
const uint32_t *grid_dev() {
    static uint32_t *g = nullptr;
    if (!g) {
        g = sycl::malloc_device<uint32_t>(512, Q());
        if (!g) die("sycl kernels: device allocation for iq3s_grid failed");
        Q().memcpy(g, iq3s_grid, 512 * sizeof(uint32_t)).wait();
    }
    return g;
}

inline float half_f(uint32_t h) { return static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(h))); }
inline uint32_t ld16(const uint16_t *p) { return *p; }
// The 32-bit word at an even byte offset a, built from the aligned words around it (the weights start on a word).
inline uint32_t ldw2(const uint8_t *a) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(a);
    const uint32_t *p = reinterpret_cast<const uint32_t *>(u & ~static_cast<uintptr_t>(3));
    return (u & 2) != 0 ? (p[0] >> 16) | (p[1] << 16) : p[0];
}
#if defined(__SYCL_DEVICE_ONLY__)
extern "C" SYCL_EXTERNAL int __spirv_SDotKHR(int, int, int);
inline int dot4(uint32_t a, uint32_t b) { return __spirv_SDotKHR(static_cast<int>(a), static_cast<int>(b), 0); }
#else
inline int dot4(uint32_t a, uint32_t b) { return sycl::ext::oneapi::dot_acc(static_cast<int32_t>(a), static_cast<int32_t>(b), 0); }
#endif
// The sum of the 32 int8 values packed in w.
inline int sum32(const uint32_t *w) {
    int s = 0;
    for (int k = 0; k < 8; k++) s += dot4(0x01010101u, w[k]);
    return s;
}

// kvalues_iq4nl as bytes: -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113.
inline uint32_t kbyte(uint32_t q) {
    constexpr uint32_t kv[4] = {0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u};
    return (kv[q >> 2] >> (8 * (q & 3u))) & 255u;
}

// Internal type of planar IQ3_S rows (SK_PLANAR | T_IQ3_S): the kernels' T.
constexpr uint32_t T_IQ3_S_P = SK_PLANAR | T_IQ3_S;

// One sub-block of a weight row: 32 int8 values packed in w, integer scales for the first and second 16 values,
// and the block's float scale.
struct Sub { uint32_t w[8]; int lo, hi; float d, dm; }; // dm: Q4_K and Q5_K only (the block's minimum times the sub-block's)
#include "kernels_lowiq.h" // Q4.12k-b1 (hook 2): LOWIQ<T>, decode_lowiq<T>, lowiq_dev
#include "two_scale.h"     // Q4.12k-b1 round 3: two_scale_type, two_scale_combine (the batch kernels of the types with a scale per 16 weights)

// Input format shared with Q8_0 (32-element blocks, one scale per sub-block): Q8_0 and MXFP4.
template <uint32_t T> constexpr bool IN_Q80 = T == T_Q8_0 || T == T_MXFP4;
inline bool IN_Q80_TYPE(uint32_t t) { return t == T_Q8_0 || t == T_MXFP4; }

// Q4_K and Q5_K weights are d * scale * q - dmin * min (scale and min per 32 values), so a sub-block's term needs the sum of its 32 input values too. Every kernel adds
// the same expression (kterm), which keeps the bit identities between the kernel families.
template <uint32_t T> constexpr bool HASMIN = T == T_Q4_K || T == T_Q5_K;
// A scale per 16 weights (Q6_K, IQ2_XS, IQ2_S, IQ1_M: Sub.lo != Sub.hi): the batch kernels run two matrix steps per sub-block, A with the weights 16..31 zeroed and with 0..15 zeroed,
// and combine the two sums with two_scale_combine (src/sycl/two_scale.h). Every other type has lo == hi and takes one step.
template <uint32_t T> constexpr bool TWO_SCALE = two_scale_type(T) != 0;
static_assert(TWO_SCALE<T_Q6_K> && TWO_SCALE<T_IQ2_XS> && TWO_SCALE<T_IQ2_S> && TWO_SCALE<T_IQ1_M> && !TWO_SCALE<T_IQ3_XXS> && !TWO_SCALE<T_IQ2_XXS> && !TWO_SCALE<T_IQ3_S> && !TWO_SCALE<T_IQ1_S> && !TWO_SCALE<T_MXFP4> && !TWO_SCALE<T_Q4_K>, "two_scale_type");
inline float kterm(float d, float dm, float dx, int v, int xs) { return (d * dx) * static_cast<float>(v) - (dm * dx) * static_cast<float>(xs); }

template <uint32_t T> inline Sub decode(const uint8_t *row, uint32_t sb, const uint32_t *grid) {
    Sub r;
    if constexpr (LOWIQ<T>) { // Q4.12k-b1 (hook 3)
        r = decode_lowiq<T>(row, sb, grid);
    } else if constexpr (T == T_MXFP4) {
        const uint8_t *mb = row + static_cast<size_t>(sb) * 17;
        for (uint32_t i = 0; i < 4; i++) {
            uint32_t lo = 0, hi = 0;
            for (uint32_t k = 0; k < 4; k++) {
                const uint8_t q = mb[1 + i * 4 + k];
                lo |= (static_cast<uint32_t>(static_cast<uint8_t>(qd_mxfp4_val(q & 0x0fu)))) << (8 * k);
                hi |= (static_cast<uint32_t>(static_cast<uint8_t>(qd_mxfp4_val(q >> 4)))) << (8 * k);
            }
            r.w[i] = lo;
            r.w[4 + i] = hi;
        }
        r.d = qd_e8m0_half(mb[0]);
        r.lo = r.hi = 1;
        r.dm = 0.0f;
    } else if constexpr (T == T_Q8_0) {
        // 34-byte blocks: an even block starts on a word, an odd one 2 bytes into one. Rows are word aligned
        // (n_in % 64 == 0), so 9 word loads cover a block either way.
        const uint32_t *B = reinterpret_cast<const uint32_t *>(row);
        const uint32_t k = (sb * 34) >> 2;
        if ((sb & 1u) == 0) {
            uint32_t w0 = B[k];
            r.d = half_f(w0 & 0xffffu);
            for (uint32_t i = 0; i < 8; i++) {
                const uint32_t w1 = B[k + 1 + i];
                r.w[i] = (w0 >> 16) | (w1 << 16);
                w0 = w1;
            }
        } else {
            r.d = half_f(B[k] >> 16);
            for (uint32_t i = 0; i < 8; i++) r.w[i] = B[k + 1 + i];
        }
        r.lo = r.hi = 1;
    } else if constexpr (T == T_IQ3_S) {
        const uint16_t *B = reinterpret_cast<const uint16_t *>(row);
        const uint32_t ib = sb & 7u, o = (sb >> 3) * 55; // 110-byte blocks
        const uint32_t qh = (ld16(B + o + 33 + ib / 2) >> (8 * (ib & 1u))) & 255u;
        const uint32_t sc = (ld16(B + o + 53 + ib / 4) >> (8 * ((ib / 2) & 1u))) & 255u;
        const uint32_t ls = (ib & 1u) != 0 ? sc >> 4 : sc & 15u;
        const uint32_t signs = ld16(B + o + 37 + ib * 2) | (ld16(B + o + 38 + ib * 2) << 16);
        for (uint32_t g2 = 0; g2 < 4; g2++) {
            const uint32_t qs = ld16(B + o + 1 + ib * 4 + g2);
            for (uint32_t h = 0; h < 2; h++) {
                const uint32_t g = g2 * 2 + h;
                const uint32_t gv = grid[((qs >> (8 * h)) & 255u) | ((qh << (8 - g)) & 256u)];
                uint32_t word = 0;
                for (uint32_t k = 0; k < 4; k++) {
                    const int mag = static_cast<int>((gv >> (8 * k)) & 255u);
                    const int v = ((signs >> (g * 4 + k)) & 1u) != 0 ? -mag : mag;
                    word |= (static_cast<uint32_t>(v) & 255u) << (8 * k);
                }
                r.w[g] = word;
            }
        }
        r.lo = r.hi = static_cast<int>(1 + 2 * ls);
        r.d = half_f(ld16(B + o));
    } else if constexpr (T == T_IQ3_S_P) {
        const uint32_t *B = reinterpret_cast<const uint32_t *>(row) + (sb >> 4) * 55; // 220-byte planar chunks of 16 sub-blocks, in words
        const uint32_t i = sb & 15u;
        const uint32_t qh = (B[32 + (i >> 2)] >> (8 * (i & 3u))) & 255u;
        const uint32_t sc = (B[52 + (i >> 3)] >> (8 * ((i >> 1) & 3u))) & 255u;
        const uint32_t ls = (i & 1u) != 0 ? sc >> 4 : sc & 15u;
        const uint32_t signs = B[36 + i];
        for (uint32_t g2 = 0; g2 < 4; g2++) {
            const uint32_t qs = (B[i * 2 + (g2 >> 1)] >> (16 * (g2 & 1u))) & 0xffffu;
            for (uint32_t h = 0; h < 2; h++) {
                const uint32_t g = g2 * 2 + h;
                const uint32_t gv = grid[((qs >> (8 * h)) & 255u) | ((qh << (8 - g)) & 256u)];
                uint32_t word = 0;
                for (uint32_t k = 0; k < 4; k++) {
                    const int mag = static_cast<int>((gv >> (8 * k)) & 255u);
                    const int v = ((signs >> (g * 4 + k)) & 1u) != 0 ? -mag : mag;
                    word |= (static_cast<uint32_t>(v) & 255u) << (8 * k);
                }
                r.w[g] = word;
            }
        }
        r.lo = r.hi = static_cast<int>(1 + 2 * ls);
        r.d = half_f((B[54] >> (16 * (i >> 3))) & 0xffffu);
    } else if constexpr (T == T_IQ4_XS) {
        const uint32_t *B = reinterpret_cast<const uint32_t *>(row);
        const uint32_t ib = sb & 7u, o = (sb >> 3) * 34; // 136-byte blocks, in words
        const uint32_t head = B[o];
        const uint32_t sh = head >> 16;
        const uint32_t sl = (B[o + 1] >> (8 * (ib / 2))) >> (4 * (ib & 1u));
        for (uint32_t i = 0; i < 4; i++) {
            const uint32_t q = B[o + 2 + ib * 4 + i];
            uint32_t lo = 0, hi = 0;
            for (uint32_t b = 0; b < 4; b++) {
                const uint32_t v = (q >> (8 * b)) & 255u;
                lo |= kbyte(v & 15u) << (8 * b);
                hi |= kbyte(v >> 4) << (8 * b);
            }
            r.w[i] = lo;
            r.w[4 + i] = hi;
        }
        r.lo = r.hi = static_cast<int>((sl & 15u) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        r.d = half_f(head & 0xffffu);
    } else if constexpr (HASMIN<T>) {
        // 256 values a block: d, dmin, 12 scale bytes, (Q5_K: 32 bytes of fifth bits,) 128 bytes of nibbles. Sub-block sb takes the low or high nibbles of 32 bytes.
        const uint32_t *B = reinterpret_cast<const uint32_t *>(row) + (sb >> 3) * (T == T_Q4_K ? 36 : 44);
        const uint32_t j = sb & 7u, k = j & 3u, shift = 4u * (j & 1u);
        const uint32_t b0 = (B[1] >> (8 * k)) & 255u, b1 = (B[2] >> (8 * k)) & 255u, b2 = (B[3] >> (8 * k)) & 255u;
        const uint32_t sc = j < 4 ? b0 & 63u : (b2 & 15u) | ((b0 >> 6) << 4);
        const uint32_t mn = j < 4 ? b1 & 63u : (b2 >> 4) | ((b1 >> 6) << 4);
        const uint32_t *qs = B + (T == T_Q4_K ? 4 : 12) + (j >> 1) * 8;
        for (uint32_t i = 0; i < 8; i++) {
            uint32_t v = (qs[i] >> shift) & 0x0F0F0F0Fu;
            if constexpr (T == T_Q5_K) v |= ((B[4 + i] >> j) & 0x01010101u) << 4;
            r.w[i] = v;
        }
        r.lo = r.hi = static_cast<int>(sc);
        r.d = half_f(B[0] & 0xffffu);
        r.dm = half_f(B[0] >> 16) * static_cast<float>(mn);
    } else { // T_Q6_K
        // 210-byte blocks start on a word or 2 bytes into one. A 32-bit word at any even byte offset is built from the
        // aligned words around it; the 6-bit values of 4 bytes are rebuilt together and the 32 offset removed per byte.
        const uint8_t *blk = row + static_cast<size_t>(sb >> 3) * 210;
        const uint32_t ib = sb & 7u, n = ib >> 2, qd = ib & 3u;
        const uint32_t ql = n * 64 + ((qd & 1u) != 0 ? 32 : 0), qh = 128 + n * 32;
        const uint32_t nshift = qd >= 2 ? 4 : 0, hshift = 2 * qd;
        for (uint32_t i = 0; i < 8; i++) {
            const uint32_t lw = ldw2(blk + ql + 4 * i), hw = ldw2(blk + qh + 4 * i);
            const uint32_t v = ((lw >> nshift) & 0x0F0F0F0Fu) | (((hw >> hshift) & 0x03030303u) << 4);
            r.w[i] = ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
        const uint32_t sc = ld16(reinterpret_cast<const uint16_t *>(blk + 192 + n * 8 + qd * 2));
        r.lo = static_cast<int8_t>(sc & 255u);
        r.hi = static_cast<int8_t>((sc >> 8) & 255u);
        r.d = half_f(ld16(reinterpret_cast<const uint16_t *>(blk + 208)));
    }
    return r;
}

struct MvArgs {
    const uint8_t *w;
    size_t row_bytes;
    const float *x;
    const int8_t *q;
    const float *d;
    float *y;
    int n_in, n_rows;
    const uint32_t *grid;
};
typedef void (*MvFn)(const MvArgs &);

// Quantized weights on quantized input. A sub-group of SGS lanes takes R weight rows; lane i handles sub-blocks
// i, i + SGS, ...; SPW sub-groups make a work-group. The lanes' sums are added with a sub-group reduction.
template <uint32_t T, int R, int SGS, int SPW> void mv_quant(const MvArgs &a) {
    constexpr uint32_t xblk = IN_Q80<T> ? 32 : 256;
    const size_t groups = (static_cast<size_t>(a.n_rows) + R * SPW - 1) / (R * SPW);
    const uint8_t *w = a.w;
    const size_t row_bytes = a.row_bytes;
    const int8_t *xq = a.q;
    const float *xd = a.d;
    float *y = a.y;
    const uint32_t subs = static_cast<uint32_t>(a.n_in) / 32, n_rows = static_cast<uint32_t>(a.n_rows);
    const uint32_t *grid = a.grid;
    Q().parallel_for(sycl::nd_range<1>(groups * SPW * SGS, SPW * SGS), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGS)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const uint32_t row0 = (static_cast<uint32_t>(it.get_group(0)) * SPW + sg.get_group_linear_id()) * R;
        float acc[R];
        for (int r = 0; r < R; r++) acc[r] = 0.0f;
        for (uint32_t sb = lane; sb < subs; sb += SGS) {
            const uint32_t *X = reinterpret_cast<const uint32_t *>(xq + static_cast<size_t>(sb) * 32);
            uint32_t xw[8];
            for (int k = 0; k < 8; k++) xw[k] = X[k];
            const float dx = xd[sb * 32 / xblk];
            int xs = 0;
            if constexpr (HASMIN<T>) xs = sum32(xw);
            for (int r = 0; r < R; r++) {
                if (row0 + r >= n_rows) continue;
                const Sub s = decode<T>(w + static_cast<size_t>(row0 + r) * row_bytes, sb, grid);
                int lo = 0, hi = 0;
                for (int k = 0; k < 4; k++) lo += dot4(s.w[k], xw[k]);
                for (int k = 4; k < 8; k++) hi += dot4(s.w[k], xw[k]);
                if constexpr (HASMIN<T>) acc[r] += kterm(s.d, s.dm, dx, lo * s.lo + hi * s.hi, xs);
                else acc[r] += (s.d * dx) * static_cast<float>(lo * s.lo + hi * s.hi);
            }
        }
        for (int r = 0; r < R; r++) {
            const float v = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
            if (lane == 0 && row0 + r < n_rows) y[row0 + r] = v;
        }
    });
}

// BF16: the weight is the top half of a float; the input is rounded to BF16 as the CPU's quant_input does (ggml_compute_fp32_to_bf16).
inline float bf_round(float x) {
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
    const uint32_t h = (u & 0x7fffffffu) > 0x7f800000u ? (u >> 16) | 64u : (u + (0x7fffu + ((u >> 16) & 1u))) >> 16;
    return sycl::bit_cast<float>(h << 16);
}
inline sycl::float4 bf_round4(sycl::float4 v) { return sycl::float4(bf_round(v.x()), bf_round(v.y()), bf_round(v.z()), bf_round(v.w())); }
// Float4 i of a weight row of floats or of BF16 values.
template <bool BF> inline sycl::float4 wload(const uint8_t *row, size_t i) {
    if constexpr (BF) {
        const uint32_t *p = reinterpret_cast<const uint32_t *>(row) + 2 * i;
        const uint32_t a = p[0], b = p[1];
        return sycl::float4(sycl::bit_cast<float>(a << 16), sycl::bit_cast<float>(a & 0xffff0000u), sycl::bit_cast<float>(b << 16), sycl::bit_cast<float>(b & 0xffff0000u));
    } else {
        return reinterpret_cast<const sycl::float4 *>(row)[i];
    }
}

// F32 weights on float input. Layout A: lane i handles 32-value sub-blocks i, i + SGS, ... (8 float4 loads each), as
// mm.comp does. Layout B: consecutive lanes read consecutive float4s of the row (coalesced).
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


// ---- Small batches (Y4 rounds 2 and 3): n inputs with sk_mv's summation order. The batch of a sluice decode below 64 tokens must give every
// token the result a single-token decode gives (the CPU's dot4/x8 equal its single dot, the earlier GPU matrix shader equalled mv for n < 64), so a token's
// logits do not depend on how the tokens were chunked. These are the default sk_mv layouts (mv_quant, mv_f32_a) for several inputs: the lane
// mapping over the sub-blocks, each lane's adds and the sub-group reduction are sk_mv's, so every input's result is bit-identical to sk_mv's
// whatever else is in the batch. The rows' sub-group takes its R rows' weights through the cache once for all the inputs: one launch, and each
// sub-group goes over the inputs in chunks of NI (4, then 2 and 1 for the rest), so the weights come from memory once (round 2 launched a kernel
// per chunk and read them n / NI times). The weight block of a sub-block is decoded once per chunk and used for NI inputs.
struct MvnArgs {
    const uint8_t *w;
    size_t row_bytes;
    const float *x;
    const int8_t *q;
    const float *d;
    float *y;
    int n_in, n_rows, n;
    int slice;   // inputs a work-group covers (a multiple of the kernel's NI); slices = ceil(n / slice) share the row groups
    const uint32_t *grid;
};

#ifndef MVN_GROUPS
#define MVN_GROUPS 256 // work-groups to aim for
#endif
#ifndef MVN_MIN_SLICE
#define MVN_MIN_SLICE 16 // inputs a slice has at least
#endif
// Work-group slices of the inputs: enough work-groups to fill the GPU (rows alone give few for the small F32 matrices), but each slice has at least
// MVN_MIN_SLICE inputs so the weights are still read from memory about once. Returns the inputs a slice covers, a multiple of NI.
int mvn_slice(int n, size_t row_groups, int NI) {
    size_t want = (MVN_GROUPS + row_groups - 1) / row_groups;
    size_t max_slices = static_cast<size_t>((n + MVN_MIN_SLICE - 1) / MVN_MIN_SLICE);
    size_t slices = std::max<size_t>(1, std::min(want, max_slices));
    int per = static_cast<int>((static_cast<size_t>(n) + slices - 1) / slices);
    return (per + NI - 1) / NI * NI;
}

template <uint32_t T, int R, int SGS, int SPW, int NI> void mvn_quant(const MvnArgs &a) {
    constexpr uint32_t xblk = IN_Q80<T> ? 32 : 256;
    const size_t groups = (static_cast<size_t>(a.n_rows) + R * SPW - 1) / (R * SPW);
    const uint8_t *w = a.w;
    const size_t row_bytes = a.row_bytes;
    const int8_t *xq = a.q;
    const float *xd = a.d;
    float *y = a.y;
    const uint32_t subs = static_cast<uint32_t>(a.n_in) / 32, n_rows = static_cast<uint32_t>(a.n_rows), n_in = static_cast<uint32_t>(a.n_in), n_all = static_cast<uint32_t>(a.n);
    const uint32_t *grid = a.grid;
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
                uint32_t xw[N][8];
                float dx[N];
                int xs[N];
                for (int k = 0; k < N; k++) {
                    const uint32_t *X = reinterpret_cast<const uint32_t *>(xq + static_cast<size_t>(i0 + k) * n_in + static_cast<size_t>(sb) * 32);
                    for (int j = 0; j < 8; j++) xw[k][j] = X[j];
                    dx[k] = xd[static_cast<size_t>(i0 + k) * (n_in / xblk) + sb * 32 / xblk];
                    if constexpr (HASMIN<T>) xs[k] = sum32(xw[k]);
                }
                for (int r = 0; r < R; r++) {
                    if (row0 + r >= n_rows) continue;
                    const Sub s = decode<T>(w + static_cast<size_t>(row0 + r) * row_bytes, sb, grid);
                    for (int k = 0; k < N; k++) {
                        int lo = 0, hi = 0;
                        for (int j = 0; j < 4; j++) lo += dot4(s.w[j], xw[k][j]);
                        for (int j = 4; j < 8; j++) hi += dot4(s.w[j], xw[k][j]);
                        if constexpr (HASMIN<T>) acc[r][k] += kterm(s.d, s.dm, dx[k], lo * s.lo + hi * s.hi, xs[k]);
                        else acc[r][k] += (s.d * dx[k]) * static_cast<float>(lo * s.lo + hi * s.hi);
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
        if (NI >= 4 && hi_in - i0 >= 2) { chunk(std::integral_constant<int, 2>(), i0); i0 += 2; }
        if (hi_in - i0 >= 2) { chunk(std::integral_constant<int, 2>(), i0); i0 += 2; }
        if (hi_in - i0 >= 1) chunk(std::integral_constant<int, 1>(), i0);
    });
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

#define QUANT_VARIANTS(T) \
    {"r1 sg16", mv_quant<T, 1, 16, 4>}, {"r2 sg16", mv_quant<T, 2, 16, 4>}, {"r4 sg16", mv_quant<T, 4, 16, 4>}, \
    {"r1 sg32", mv_quant<T, 1, 32, 2>}, {"r2 sg32", mv_quant<T, 2, 32, 2>}
const Variant v_q8_0[] = {QUANT_VARIANTS(T_Q8_0)};
const Variant v_mxfp4[] = {QUANT_VARIANTS(T_MXFP4)};
const Variant v_iq3_s[] = {QUANT_VARIANTS(T_IQ3_S)};
const Variant v_iq4_xs[] = {QUANT_VARIANTS(T_IQ4_XS)};
const Variant v_q6_k[] = {QUANT_VARIANTS(T_Q6_K)};
const Variant v_q4_k[] = {QUANT_VARIANTS(T_Q4_K)};
const Variant v_q5_k[] = {QUANT_VARIANTS(T_Q5_K)};
// Dense low-bit IQ (SG16 only to match DEF_LOWIQ and avoid SIMD32 spills/bloat).
#define LOWIQ_MV_VARIANTS(T) \
    {"r1 sg16", mv_quant<T, 1, 16, 4>}, {"r2 sg16", mv_quant<T, 2, 16, 4>}, {"r4 sg16", mv_quant<T, 4, 16, 4>}
const Variant v_iq3_xxs[] = {LOWIQ_MV_VARIANTS(T_IQ3_XXS)};
const Variant v_iq2_xxs[] = {LOWIQ_MV_VARIANTS(T_IQ2_XXS)};
const Variant v_iq2_xs[]  = {LOWIQ_MV_VARIANTS(T_IQ2_XS)};
const Variant v_iq2_s[]   = {LOWIQ_MV_VARIANTS(T_IQ2_S)};
const Variant v_iq1_m[]   = {LOWIQ_MV_VARIANTS(T_IQ1_M)};
const Variant v_iq1_s[]   = {LOWIQ_MV_VARIANTS(T_IQ1_S)};
const Variant v_bf16[] = {{"A r1 sg16", mv_f32_a<1, 16, 4, true>}, {"A r2 sg16", mv_f32_a<2, 16, 4, true>}, {"A r4 sg16", mv_f32_a<4, 16, 4, true>}};
const Variant v_f32[] = {
    {"A r1 sg16", mv_f32_a<1, 16, 4>}, {"A r2 sg16", mv_f32_a<2, 16, 4>}, {"A r4 sg16", mv_f32_a<4, 16, 4>},
    {"B r1 sg16", mv_f32_b<1, 16, 4>}, {"B r2 sg16", mv_f32_b<2, 16, 4>}, {"B r4 sg16", mv_f32_b<4, 16, 4>},
    {"B r1 sg32", mv_f32_b<1, 32, 2>}, {"B r2 sg32", mv_f32_b<2, 32, 2>},
};

// Default layout per type (index into the table), the fastest measured (results.md, SYCL Y1). BF16 (Q4.10b): A r1 sg16, one row a sub-group: it reads the weights of Qwen4's matrices at 82 to 100
// GB/s where A r2 sg16 (the earlier default) read 66 to 89 (docs/roadmap/epic-evidence/Q4/10b-a/numbers.md). The layouts give the same result in every bit (a row's summation order is fixed by
// the lane mapping over the sub-blocks and the sub-group's reduction, not by how many rows a sub-group takes), so no result changes and the multi-input path keeps every input equal to sk_mv.
constexpr int DEF_Q8_0 = 3, DEF_MXFP4 = 3, DEF_IQ3_S = 3, DEF_IQ4_XS = 2, DEF_Q6_K = 2, DEF_F32 = 1, DEF_Q4_K = 2, DEF_Q5_K = 2, DEF_BF16 = 0, DEF_LOWIQ = 2;

const Variant *table(uint32_t type, int *n, int *def) {
    switch (type) {
        case T_F32: *n = sizeof v_f32 / sizeof *v_f32; *def = DEF_F32; return v_f32;
        case T_Q8_0: *n = sizeof v_q8_0 / sizeof *v_q8_0; *def = DEF_Q8_0; return v_q8_0;
        case T_MXFP4: *n = sizeof v_mxfp4 / sizeof *v_mxfp4; *def = DEF_MXFP4; return v_mxfp4;
        case T_IQ3_S: *n = sizeof v_iq3_s / sizeof *v_iq3_s; *def = DEF_IQ3_S; return v_iq3_s;
        case T_IQ4_XS: *n = sizeof v_iq4_xs / sizeof *v_iq4_xs; *def = DEF_IQ4_XS; return v_iq4_xs;
        case T_Q6_K: *n = sizeof v_q6_k / sizeof *v_q6_k; *def = DEF_Q6_K; return v_q6_k;
        case T_Q4_K: *n = sizeof v_q4_k / sizeof *v_q4_k; *def = DEF_Q4_K; return v_q4_k;
        case T_Q5_K: *n = sizeof v_q5_k / sizeof *v_q5_k; *def = DEF_Q5_K; return v_q5_k;
        case T_IQ3_XXS: *n = sizeof v_iq3_xxs / sizeof *v_iq3_xxs; *def = DEF_LOWIQ; return v_iq3_xxs;
        case T_IQ2_XXS: *n = sizeof v_iq2_xxs / sizeof *v_iq2_xxs; *def = DEF_LOWIQ; return v_iq2_xxs;
        case T_IQ2_XS: *n = sizeof v_iq2_xs / sizeof *v_iq2_xs; *def = DEF_LOWIQ; return v_iq2_xs;
        case T_IQ2_S: *n = sizeof v_iq2_s / sizeof *v_iq2_s; *def = DEF_LOWIQ; return v_iq2_s;
        case T_IQ1_M: *n = sizeof v_iq1_m / sizeof *v_iq1_m; *def = DEF_LOWIQ; return v_iq1_m;
        case T_IQ1_S: *n = sizeof v_iq1_s / sizeof *v_iq1_s; *def = DEF_LOWIQ; return v_iq1_s;
        case T_BF16: *n = sizeof v_bf16 / sizeof *v_bf16; *def = DEF_BF16; return v_bf16;
    }
    die("sycl kernels: no matrix kernel for weight type %u", type);
}

// ---- Batch products (Y2) -----------------------------------------------------------------------------------------
namespace mxe = sycl::ext::oneapi::experimental::matrix;
using jm_a = mxe::joint_matrix<sycl::sub_group, int8_t, mxe::use::a, 8, 32, mxe::layout::row_major>;
using jm_b = mxe::joint_matrix<sycl::sub_group, int8_t, mxe::use::b, 32, 16, mxe::layout::ext_intel_packed>;
using jm_ci = mxe::joint_matrix<sycl::sub_group, int32_t, mxe::use::accumulator, 8, 16>;
using jm_cf = mxe::joint_matrix<sycl::sub_group, float, mxe::use::accumulator, 8, 16>;

struct MmArgs {
    const uint8_t *w;                 // dense: the weights; experts: null
    const uint8_t *const *table;      // experts: weights of each group
    const uint32_t *tiles;            // experts: (group, first member, members, 0) per tile; dense: null
    const uint32_t *in_idx, *out_idx; // null: the member itself
    const float *x;                   // F32 inputs
    const int8_t *q;                  // quantized inputs and their scales
    const float *d;
    const uint8_t *bp;                // inputs packed for the matrix unit (pack_inputs)
    uint8_t *bp32;                    // the same buffer, written by pack_bf16
    const float *dp;                  // scales of the packed inputs
    float *y;
    size_t row_bytes;
    uint32_t n_in, n_rows, n, y_stride;
    const uint32_t *grid;
    int8_t *apre;                     // decoded weights [group][row][n_in], rows padded to PRE_ROWS = 32 (decode_weights)
    float *wdpre;                     // their scales [group][row / 8][sub-block][8]
    int *lopre, *hipre;               // integer scales (first and second 16 values)
    uint32_t n_groups;
    const uint8_t *const *table2;     // experts, mm_expert only: a second weight table; the work-groups past the first set write y2 with it
    float *y2;
    int *xs;                          // Q4_K, Q5_K: the sum of each member's 32 input values per sub-block, indexed as dp
    float *wmpre;                     // Q4_K, Q5_K decoded weights: the minimum term, indexed as wdpre
    const uint8_t *w2;                // Q4.10k-d hook K1: mm_bf16_xmx<TM, true> only: a second dense matrix (n_rows2 rows) that shares the packed input; its output is y2 (row stride n_rows2)
    uint32_t n_rows2;
};
typedef void (*MmFn)(const MmArgs &, uint32_t n_tiles);

// Device scratch for the packed inputs, grown when a call needs more. A wait precedes the free, so no kernel still reads it.
struct Scratch { void *p = nullptr; size_t bytes = 0; };
Scratch g_bp, g_dp, g_ap, g_wd, g_lo, g_hi, g_xs, g_wm;
void *scratch(Scratch &s, size_t bytes) {
    if (bytes > s.bytes) {
        Q().wait();
        if (s.p) sycl::free(s.p, Q());
        sk_guard_forget();
        s.bytes = bytes; // exact: no slack that could hide an out-of-bounds read
        s.p = sycl::malloc_device(s.bytes, Q());
        if (!s.p) die("sycl kernels: scratch of %zu bytes failed", s.bytes);
    }
    return s.p;
}

// The members of tile g: dense tiles are SK_TILE consecutive members, expert tiles are read from the table.
struct TileDesc { uint32_t group, m0, count; };
inline TileDesc tile_of(const uint32_t *tiles, uint32_t n, uint32_t g) {
    if (tiles) return {tiles[4 * g], tiles[4 * g + 1], tiles[4 * g + 2]};
    const uint32_t m0 = g * SK_TILE;
    return {0, m0, n - m0 < SK_TILE ? n - m0 : SK_TILE};
}


// Stores the 8 rows of a tile column (one lane's elements): one 32-byte vector store when the destination is 16-byte
// aligned and whole, else element by element.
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

// Inputs for the matrix unit: block (g, cb) holds the 16 members cb * 16.. of tile g; per 32-value sub-block sb a
// 512-byte B operand ([k / 4][member][4 bytes], VNNI) and the 16 members' scales. Members beyond the count are zero.
void pack_inputs(uint32_t type, const MmArgs &a, uint32_t n_tiles, int nb) {
    const uint32_t subs = a.n_in / 32, n_in = a.n_in, n = a.n;
    const uint32_t dsub = IN_Q80_TYPE(type) ? 1 : 8; // sub-blocks per input scale
    const int8_t *q = a.q;
    const float *d = a.d;
    const uint32_t *tiles = a.tiles, *in_idx = a.in_idx;
    uint32_t *bp = reinterpret_cast<uint32_t *>(const_cast<uint8_t *>(a.bp));
    float *dp = const_cast<float *>(a.dp);
    int *xs = a.xs;
    const size_t items = static_cast<size_t>(n_tiles) * 4 * subs * 16;
    Q().parallel_for(sycl::nd_range<1>(items, 64), [=](sycl::nd_item<1> it) {
        const size_t id = it.get_global_id(0);
        const uint32_t c = id & 15u;
        const size_t blk_sb = id >> 4;
        const uint32_t sb = blk_sb % subs;
        const size_t blk = blk_sb / subs;
        const TileDesc t = tile_of(tiles, n, static_cast<uint32_t>(blk >> 2));
        if ((static_cast<uint32_t>(blk) & 3u) * 16 >= t.count) return; // a block with no member: the kernels never read it
        const uint32_t col = (static_cast<uint32_t>(blk) & 3u) * 16 + c;
        uint32_t w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float dx = 0.0f;
        if (col < t.count) {
            const uint32_t m = t.m0 + col, row = in_idx ? in_idx[m] : m;
            const sycl::uint4 *src = reinterpret_cast<const sycl::uint4 *>(q + static_cast<size_t>(row) * n_in + static_cast<size_t>(sb) * 32);
            const sycl::uint4 v0 = src[0], v1 = src[1];
            w[0] = v0.x(); w[1] = v0.y(); w[2] = v0.z(); w[3] = v0.w();
            w[4] = v1.x(); w[5] = v1.y(); w[6] = v1.z(); w[7] = v1.w();
            dx = d[static_cast<size_t>(row) * (subs / dsub) + sb / dsub];
        }
        uint32_t *out = bp + blk_sb * 128 * nb;
        for (int kg = 0; kg < 8; kg++) out[kg * 16 + c] = nb == 2 ? (kg < 4 ? w[kg] : 0u) : w[kg];
        if (nb == 2) // the second operand has the first 16 values zeroed
            for (int kg = 0; kg < 8; kg++) out[128 + kg * 16 + c] = kg >= 4 ? w[kg] : 0u;
        dp[blk_sb * 16 + c] = dx;
        if (xs) xs[blk_sb * 16 + c] = sum32(w);
    });
}

// Fused kernel: quantized weights on quantized input, joint_matrix int8 8x16x32. A sub-group owns 8 * TM weight rows and TN
// blocks of 16 members of one tile (SK_TILE members = 4 blocks, so 4 / TN sub-groups share a tile); WR x WC sub-groups make a
// work-group but are independent (no work-group barriers). Per stage of KB sub-blocks the sub-group's lanes decode their weight
// rows into int8 in local memory; the B operands come from the packed inputs by 2D block loads. One matrix step is exactly one
// 32-value sub-block: its s32 tile is scaled before it joins the float accumulator. The types with a scale per 16 weights
// (TWO_SCALE: Q6_K, IQ2_XS, IQ2_S, IQ1_M) run two steps, A with the first or the second 16 values zeroed, and combine the two sums with their two scales (two_scale_combine).
template <uint32_t T, int TM, int TN, int KB, int WR, int WC, int MAP = 0, int PF = 0> void mm_quant(const MmArgs &a, uint32_t n_tiles) {
    constexpr bool TWO = TWO_SCALE<T>, Q80 = IN_Q80<T>;
    constexpr int CSPT = 4 / TN, RR = 8 * TM, NA = TWO ? 2 : 1, SCN = KB * RR, WSW = NA * SCN * 8, WGC = WR * WC;
    static_assert(4 % TN == 0, "a tile is 4 blocks of 16 members");
    const uint32_t n_cs = n_tiles * CSPT;
    const uint32_t n_rg = (a.n_rows + RR - 1) / RR, n_wgc = (n_cs + WC - 1) / WC, n_wgr = (n_rg + WR - 1) / WR;
    const MmArgs ar = a;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<int8_t, 1> wsb(static_cast<size_t>(WGC) * WSW * 4, h);
        constexpr int DS = SCN * (HASMIN<T> ? 2 : 1); // the scales, then (Q4_K, Q5_K) the minimum terms
        sycl::local_accessor<float, 1> wsd(static_cast<size_t>(WGC) * DS, h);
        sycl::local_accessor<int, 1> wsc(static_cast<size_t>(WGC) * SCN * (Q80 ? 1 : NA), h);
        h.parallel_for(sycl::nd_range<2>({n_wgr, static_cast<size_t>(n_wgc) * WGC * 16}, {1, static_cast<size_t>(WGC) * 16}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
            const uint32_t cs = static_cast<uint32_t>(it.get_group(1)) * WC + sgi / WR;
            const uint32_t rg = static_cast<uint32_t>(it.get_group(0)) * WR + sgi % WR;
            if (cs >= n_cs || rg >= n_rg) return;
            const uint32_t g = cs / CSPT, cb0 = (cs % CSPT) * TN;
            const TileDesc t = tile_of(ar.tiles, ar.n, g);
            if (cb0 * 16 >= t.count) return;
            const uint32_t nlive = sycl::min(static_cast<uint32_t>(TN), (t.count + 15) / 16 - cb0);
            const uint8_t *wbase = ar.table ? ar.table[t.group] : ar.w;
            const uint32_t row0 = rg * RR, n_rows = ar.n_rows;
            const uint32_t subs = ar.n_in / 32;
            const size_t row_bytes = ar.row_bytes;

            auto wsp = wsb.template get_multi_ptr<sycl::access::decorated::no>();
            uint32_t *W32 = reinterpret_cast<uint32_t *>(wsp.get()) + static_cast<size_t>(sgi) * WSW;
            float *D = wsd.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(sgi) * DS;
            int *C = wsc.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(sgi) * SCN * (Q80 ? 1 : NA);

            jm_cf acc[TM][TN];
            for (int i = 0; i < TM; i++)
                for (int j = 0; j < TN; j++) mxe::joint_matrix_fill(sg, acc[i][j], 0.0f);

            for (uint32_t sb0 = 0; sb0 < subs; sb0 += KB) {
                for (uint32_t uu = lane; uu < static_cast<uint32_t>(SCN); uu += 16) {
                    // MAP 0: consecutive lanes take consecutive rows of one sub-block; MAP 1: consecutive sub-blocks of one row
                    // (their bytes are adjacent, so a lane group's loads touch few cache lines)
                    const uint32_t r = MAP ? uu / KB : uu % RR, s = MAP ? uu % KB : uu / RR, u = s * RR + r, sbi = sb0 + s, gr = row0 + r;
                    Sub d;
                    if (gr < n_rows && sbi < subs) {
                        d = decode<T>(wbase + static_cast<size_t>(gr) * row_bytes, sbi, ar.grid);
                    } else {
                        for (int k = 0; k < 8; k++) d.w[k] = 0;
                        d.lo = d.hi = 0;
                        d.d = d.dm = 0.0f;
                    }
                    D[u] = d.d;
                    if constexpr (HASMIN<T>) D[SCN + u] = d.dm;
                    if constexpr (TWO) {
                        uint32_t *lo = W32 + static_cast<size_t>(s * RR + r) * 8, *hi = lo + static_cast<size_t>(SCN) * 8;
                        for (int k = 0; k < 4; k++) { lo[k] = d.w[k]; lo[4 + k] = 0; hi[k] = 0; hi[4 + k] = d.w[4 + k]; }
                        C[u] = d.lo;
                        C[SCN + u] = d.hi;
                    } else {
                        uint32_t *o = W32 + static_cast<size_t>(u) * 8; // u = s * RR + r
                        for (int k = 0; k < 8; k++) o[k] = d.w[k];
                        if constexpr (!Q80) C[u] = d.lo;
                    }
                }
                if constexpr (PF) {
                    // the next stage's B operands of this sub-group's live blocks go into the cache while this stage computes; only a
                    // whole next stage (the prefetch has a constant KB * 8 rows), so nothing past the block is addressed
                    if (sb0 + 2 * KB <= subs) {
                        for (int j = 0; j < TN; j++) {
                            if (static_cast<uint32_t>(j) >= nlive) continue;
                            const size_t blk = static_cast<size_t>(g) * 4 + cb0 + j;
                            mxe::joint_matrix_prefetch<KB * 8, 64>(sg, reinterpret_cast<const int8_t *>(ar.bp) + (blk * subs + sb0 + KB) * 512, 64, mxe::layout::row_major,
                                                                   sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::prefetch_hint_L1});
                        }
                    }
                }
                sycl::group_barrier(sg);
                const uint32_t nsb = sycl::min(static_cast<uint32_t>(KB), subs - sb0);
                for (uint32_t s = 0; s < nsb; s++) {
                    const uint32_t sb = sb0 + s;
                    jm_a am[TM][NA];
                    for (int i = 0; i < TM; i++)
                        for (int na = 0; na < NA; na++)
                            mxe::joint_matrix_load(sg, am[i][na], wsp + (static_cast<size_t>(sgi) * WSW + static_cast<size_t>((na * KB + s) * RR + i * 8) * 8) * 4, 32);
                    // all the live blocks' B operands and scales are requested before any is used
                    jm_b bj[TN];
                    float dxj[TN];
                    int xsj[TN];
                    for (int j = 0; j < TN; j++) {
                        if (static_cast<uint32_t>(j) >= nlive) continue;
                        const size_t blk = static_cast<size_t>(g) * 4 + cb0 + j;
                        mxe::joint_matrix_load(sg, bj[j], sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(reinterpret_cast<const int8_t *>(ar.bp) + (blk * subs + sb) * 512), 64);
                        dxj[j] = ar.dp[(blk * subs + sb) * 16 + lane];
                        if constexpr (HASMIN<T>) xsj[j] = ar.xs[(blk * subs + sb) * 16 + lane];
                    }
                    for (int j = 0; j < TN; j++) {
                        if (static_cast<uint32_t>(j) >= nlive) continue;
                        jm_b &b = bj[j];
                        const float dx = dxj[j];
                        for (int i = 0; i < TM; i++) {
                            jm_ci mc;
                            mxe::joint_matrix_fill(sg, mc, 0);
                            mxe::joint_matrix_mad(sg, mc, am[i][0], b, mc);
                            auto wm = sycl::ext::oneapi::detail::get_wi_data(sg, mc);
                            auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[i][j]);
                            const float *Ds = D + s * RR + i * 8;
                            if constexpr (TWO) {
                                jm_ci mh;
                                mxe::joint_matrix_fill(sg, mh, 0);
                                mxe::joint_matrix_mad(sg, mh, am[i][1], b, mh);
                                auto wh = sycl::ext::oneapi::detail::get_wi_data(sg, mh);
                                const int *Cs = C + s * RR + i * 8;
                                for (int e = 0; e < 8; e++) {
                                    const int v = two_scale_combine(static_cast<int>(wm[e]), static_cast<int>(wh[e]), Cs[e], Cs[SCN + e]);
                                    wa[e] = static_cast<float>(wa[e]) + (Ds[e] * dx) * static_cast<float>(v);
                                }
                            } else {
                                const int *Cs = C + s * RR + i * 8;
                                for (int e = 0; e < 8; e++) {
                                    int v = static_cast<int>(wm[e]);
                                    if constexpr (!Q80) v *= Cs[e];
                                    if constexpr (HASMIN<T>) wa[e] = static_cast<float>(wa[e]) + kterm(Ds[e], Ds[SCN + e], dx, v, xsj[j]);
                                    else wa[e] = static_cast<float>(wa[e]) + (Ds[e] * dx) * static_cast<float>(v);
                                }
                            }
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
            for (int j = 0; j < TN; j++) {
                if (static_cast<uint32_t>(j) >= nlive) continue;
                const uint32_t col = (cb0 + j) * 16 + lane;
                if (col >= t.count) continue;
                const uint32_t m = t.m0 + col, orow = ar.out_idx ? ar.out_idx[m] : m;
                for (int i = 0; i < TM; i++) {
                    auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[i][j]);
                    store8(ar.y + static_cast<size_t>(orow) * ar.y_stride + row0 + i * 8, wa, row0 + i * 8, n_rows);
                }
            }
        });
    });
}

// Routed-expert kernel (Y5b): mm_quant with TM = 1, TN = 4, KB = 4, 16 sub-groups of 8 rows, row-wise decode and prefetch, but a
// sub-group takes up to NT consecutive tiles of one expert and decodes each stage's weights once for all of them (mm_quant
// decoded them again for every tile). A tile is a leader when the count of tiles of its expert before it is a multiple of NT; the
// others return. Every output column still sums its 32-value sub-blocks in the same order, so a row does not depend on how the
// members were split into tiles. With table2 set the launch has twice the row groups: the second half runs the second table into y2.
template <uint32_t T, int NT, bool SINGLE_ONLY = false, int GRF = (NT == 1 ? 0 : 256)> void mm_expert(const MmArgs &a, uint32_t n_tiles) {
    constexpr bool TWO = TWO_SCALE<T>, Q80 = IN_Q80<T>;
    constexpr int TN = 4, KB = 4, WR = 16, RR = 8, NA = TWO ? 2 : 1, SCN = KB * RR, WSW = NA * SCN * 8;
    const uint32_t n_rg = (a.n_rows + RR - 1) / RR, n_wgr = (n_rg + WR - 1) / WR, sets = a.table2 ? 2 : 1;
    const MmArgs ar = a;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<int8_t, 1> wsb(static_cast<size_t>(WR) * WSW * 4, h);
        constexpr int DS = SCN * (HASMIN<T> ? 2 : 1); // the scales, then (Q4_K, Q5_K) the minimum terms
        sycl::local_accessor<float, 1> wsd(static_cast<size_t>(WR) * DS, h);
        sycl::local_accessor<int, 1> wsc(static_cast<size_t>(WR) * SCN * (Q80 ? 1 : NA), h);
        const sycl::nd_range<2> range({n_wgr * sets, static_cast<size_t>(n_tiles) * WR * 16}, {1, static_cast<size_t>(WR) * 16});
        auto kern = [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
            const uint32_t g = static_cast<uint32_t>(it.get_group(1));
            const uint32_t set = static_cast<uint32_t>(it.get_group(0)) / n_wgr;
            const uint32_t rg = (static_cast<uint32_t>(it.get_group(0)) % n_wgr) * WR + sgi;
            if (rg >= n_rg) return;
            const TileDesc t0 = tile_of(ar.tiles, ar.n, g);
            uint32_t before = 0; // tiles of this expert just before g
            while (ar.tiles && before < g && ar.tiles[4 * (g - 1 - before)] == t0.group) before++;
            if (before % NT != 0) return;
            if constexpr (SINGLE_ONLY) // only the tiles of experts with one tile (the others belong to mm_expert_shared)
                if (ar.tiles && (before != 0 || (g + 1 < n_tiles && ar.tiles[4 * (g + 1)] == t0.group))) return;
            TileDesc td[NT];
            uint32_t nt = 0;
            _Pragma("unroll")
            for (; nt < NT && g + nt < n_tiles; nt++) {
                td[nt] = tile_of(ar.tiles, ar.n, g + nt);
                if (nt > 0 && (!ar.tiles || td[nt].group != t0.group)) break;
            }
            const uint8_t *wbase = ar.table ? (set ? ar.table2 : ar.table)[t0.group] : ar.w;
            float *const yo = set ? ar.y2 : ar.y;
            const uint32_t row0 = rg * RR, n_rows = ar.n_rows;
            const uint32_t subs = ar.n_in / 32;
            const size_t row_bytes = ar.row_bytes;

            auto wsp = wsb.template get_multi_ptr<sycl::access::decorated::no>();
            uint32_t *W32 = reinterpret_cast<uint32_t *>(wsp.get()) + static_cast<size_t>(sgi) * WSW;
            float *D = wsd.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(sgi) * DS;
            int *C = wsc.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(sgi) * SCN * (Q80 ? 1 : NA);

            jm_cf acc[NT][TN];
            for (int u = 0; u < NT; u++)
                for (int j = 0; j < TN; j++) mxe::joint_matrix_fill(sg, acc[u][j], 0.0f);

            for (uint32_t sb0 = 0; sb0 < subs; sb0 += KB) {
                for (uint32_t uu = lane; uu < static_cast<uint32_t>(SCN); uu += 16) {
                    const uint32_t r = uu / KB, s = uu % KB, u = s * RR + r, sbi = sb0 + s, gr = row0 + r;
                    Sub d;
                    if (gr < n_rows && sbi < subs) {
                        d = decode<T>(wbase + static_cast<size_t>(gr) * row_bytes, sbi, ar.grid);
                    } else {
                        for (int k = 0; k < 8; k++) d.w[k] = 0;
                        d.lo = d.hi = 0;
                        d.d = d.dm = 0.0f;
                    }
                    D[u] = d.d;
                    if constexpr (HASMIN<T>) D[SCN + u] = d.dm;
                    if constexpr (TWO) {
                        uint32_t *lo = W32 + static_cast<size_t>(s * RR + r) * 8, *hi = lo + static_cast<size_t>(SCN) * 8;
                        for (int k = 0; k < 4; k++) { lo[k] = d.w[k]; lo[4 + k] = 0; hi[k] = 0; hi[4 + k] = d.w[4 + k]; }
                        C[u] = d.lo;
                        C[SCN + u] = d.hi;
                    } else {
                        uint32_t *o = W32 + static_cast<size_t>(u) * 8;
                        for (int k = 0; k < 8; k++) o[k] = d.w[k];
                        if constexpr (!Q80) C[u] = d.lo;
                    }
                }
                if (sb0 + 2 * KB <= subs) {
                    _Pragma("unroll")
                    for (uint32_t u = 0; u < NT; u++) {
                        if (u >= nt) continue;
                        const uint32_t nl = sycl::min(static_cast<uint32_t>(TN), (td[u].count + 15) / 16);
                        for (uint32_t j = 0; j < nl; j++) {
                            const size_t blk = static_cast<size_t>(g + u) * 4 + j;
                            mxe::joint_matrix_prefetch<KB * 8, 64>(sg, reinterpret_cast<const int8_t *>(ar.bp) + (blk * subs + sb0 + KB) * 512, 64, mxe::layout::row_major,
                                                                   sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::prefetch_hint_L1});
                        }
                    }
                }
                sycl::group_barrier(sg);
                const uint32_t nsb = sycl::min(static_cast<uint32_t>(KB), subs - sb0);
                for (uint32_t s = 0; s < nsb; s++) {
                    const uint32_t sb = sb0 + s;
                    jm_a am[NA];
                    for (int na = 0; na < NA; na++)
                        mxe::joint_matrix_load(sg, am[na], wsp + (static_cast<size_t>(sgi) * WSW + static_cast<size_t>((na * KB + s) * RR) * 8) * 4, 32);
                    _Pragma("unroll")
                    for (uint32_t u = 0; u < NT; u++) {
                        if (u >= nt) continue;
                        const uint32_t nl = sycl::min(static_cast<uint32_t>(TN), (td[u].count + 15) / 16);
                        jm_b bj[TN];
                        float dxj[TN];
                    int xsj[TN];
                        for (int j = 0; j < TN; j++) {
                            if (static_cast<uint32_t>(j) >= nl) continue;
                            const size_t blk = static_cast<size_t>(g + u) * 4 + j;
                            mxe::joint_matrix_load(sg, bj[j], sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(reinterpret_cast<const int8_t *>(ar.bp) + (blk * subs + sb) * 512), 64);
                            dxj[j] = ar.dp[(blk * subs + sb) * 16 + lane];
                            if constexpr (HASMIN<T>) xsj[j] = ar.xs[(blk * subs + sb) * 16 + lane];
                        }
                        for (int j = 0; j < TN; j++) {
                            if (static_cast<uint32_t>(j) >= nl) continue;
                            jm_b &b = bj[j];
                            const float dx = dxj[j];
                            jm_ci mc;
                            mxe::joint_matrix_fill(sg, mc, 0);
                            mxe::joint_matrix_mad(sg, mc, am[0], b, mc);
                            auto wm = sycl::ext::oneapi::detail::get_wi_data(sg, mc);
                            auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[u][j]);
                            const float *Ds = D + s * RR;
                            if constexpr (TWO) {
                                jm_ci mh;
                                mxe::joint_matrix_fill(sg, mh, 0);
                                mxe::joint_matrix_mad(sg, mh, am[1], b, mh);
                                auto wh = sycl::ext::oneapi::detail::get_wi_data(sg, mh);
                                const int *Cs = C + s * RR;
                                for (int e = 0; e < 8; e++) {
                                    const int v = two_scale_combine(static_cast<int>(wm[e]), static_cast<int>(wh[e]), Cs[e], Cs[SCN + e]);
                                    wa[e] = static_cast<float>(wa[e]) + (Ds[e] * dx) * static_cast<float>(v);
                                }
                            } else {
                                const int *Cs = C + s * RR;
                                for (int e = 0; e < 8; e++) {
                                    int v = static_cast<int>(wm[e]);
                                    if constexpr (!Q80) v *= Cs[e];
                                    if constexpr (HASMIN<T>) wa[e] = static_cast<float>(wa[e]) + kterm(Ds[e], Ds[SCN + e], dx, v, xsj[j]);
                                    else wa[e] = static_cast<float>(wa[e]) + (Ds[e] * dx) * static_cast<float>(v);
                                }
                            }
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
            _Pragma("unroll")
                    for (uint32_t u = 0; u < NT; u++) {
                        if (u >= nt) continue;
                const uint32_t nl = sycl::min(static_cast<uint32_t>(TN), (td[u].count + 15) / 16);
                for (int j = 0; j < TN; j++) {
                    if (static_cast<uint32_t>(j) >= nl) continue;
                    const uint32_t col = j * 16 + lane;
                    if (col >= td[u].count) continue;
                    const uint32_t m = td[u].m0 + col, orow = ar.out_idx ? ar.out_idx[m] : m;
                    auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[u][j]);
                    store8(yo + static_cast<size_t>(orow) * ar.y_stride + row0, wa, row0, n_rows);
                }
            }
        };
        // GRF 0: the default register file (128 GRFs of 64 bytes on Xe2: the 4 accumulators of a tile are 4 x 8 = 32 GRFs, NT tiles 32 x NT);
        // else the large-GRF mode with that many registers a thread (half the resident threads at 256).
        if constexpr (GRF == 0) h.parallel_for(range, kern);
        else h.parallel_for(range, sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>}, kern);
    });
}

// Routed experts with several tiles (Y5b): a work-group of 16 sub-groups = RGS = 4 row groups (32 rows) x up to NTS = 4 tiles of one
// expert. The 256 threads decode a stage's weights of the 32 rows once into local memory (one item each), a work-group barrier,
// then the sub-group (row group, tile) runs the matrix steps for its tile with the shared A operands; so an expert's weights are
// decoded once per chain of 4 tiles instead of once per tile. Handles the chains of experts with more than one tile
// (mm_expert<T, 1, true> takes the others); a dense call (no tiles) is left to it. Same per-column math as mm_expert.
template <uint32_t T, int KB> void mm_expert_shared(const MmArgs &a, uint32_t n_tiles) {
    constexpr bool TWO = TWO_SCALE<T>, Q80 = IN_Q80<T>;
    constexpr int RGS = 4, NTS = 4, TN = 4, RR = 8, NA = TWO ? 2 : 1, SCN = KB * RR, WSW = NA * SCN * 8, WG = RGS * NTS * 16;
    static_assert(RGS * SCN == 256, "one decode item a thread");
    if (!a.tiles) return;
    const uint32_t n_rg = (a.n_rows + RR - 1) / RR, n_wgr = (n_rg + RGS - 1) / RGS, sets = a.table2 ? 2 : 1;
    const MmArgs ar = a;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<int8_t, 1> wsb(static_cast<size_t>(RGS) * WSW * 4, h);
        sycl::local_accessor<float, 1> wsd(static_cast<size_t>(RGS) * SCN, h);
        sycl::local_accessor<int, 1> wsc(static_cast<size_t>(RGS) * SCN * (Q80 ? 1 : NA), h);
        h.parallel_for(sycl::nd_range<2>({n_wgr * sets, static_cast<size_t>(n_tiles) * WG}, {1, static_cast<size_t>(WG)}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id(), tid = static_cast<uint32_t>(it.get_local_linear_id());
            const uint32_t g = static_cast<uint32_t>(it.get_group(1));
            const uint32_t set = static_cast<uint32_t>(it.get_group(0)) / n_wgr, rgbase = (static_cast<uint32_t>(it.get_group(0)) % n_wgr) * RGS;
            const TileDesc t0 = tile_of(ar.tiles, ar.n, g);
            uint32_t before = 0; // tiles of this expert just before g
            while (before < g && ar.tiles[4 * (g - 1 - before)] == t0.group) before++;
            const bool next_same = g + 1 < n_tiles && ar.tiles[4 * (g + 1)] == t0.group;
            if (before % NTS != 0 || (before == 0 && !next_same)) return; // a follower, or an expert with one tile; uniform over the work-group
            uint32_t nt = 1;
            while (nt < NTS && g + nt < n_tiles && ar.tiles[4 * (g + nt)] == t0.group) nt++;
            const uint32_t rgi = sgi % RGS, ti = sgi / RGS, rg = rgbase + rgi;
            const bool act = ti < nt && rg < n_rg;
            const TileDesc td = tile_of(ar.tiles, ar.n, g + (ti < nt ? ti : 0));
            const uint32_t nl = sycl::min(static_cast<uint32_t>(TN), (td.count + 15) / 16);
            const uint8_t *wbase = (set ? ar.table2 : ar.table)[t0.group];
            float *const yo = set ? ar.y2 : ar.y;
            const uint32_t row0 = rg * RR, n_rows = ar.n_rows, subs = ar.n_in / 32;
            const size_t row_bytes = ar.row_bytes;

            auto wsp = wsb.template get_multi_ptr<sycl::access::decorated::no>();
            uint32_t *Wall = reinterpret_cast<uint32_t *>(wsp.get());
            float *Dall = wsd.template get_multi_ptr<sycl::access::decorated::no>().get();
            int *Call = wsc.template get_multi_ptr<sycl::access::decorated::no>().get();
            const uint32_t dg = tid / SCN, du = tid % SCN, dr = du / KB, ds = du % KB, dgr = (rgbase + dg) * RR + dr; // this thread's decode item

            jm_cf acc[TN];
            for (int j = 0; j < TN; j++) mxe::joint_matrix_fill(sg, acc[j], 0.0f);

            for (uint32_t sb0 = 0; sb0 < subs; sb0 += KB) {
                {
                    const uint32_t u = ds * RR + dr, sbi = sb0 + ds;
                    Sub d;
                    if (dgr < n_rows && sbi < subs) {
                        d = decode<T>(wbase + static_cast<size_t>(dgr) * row_bytes, sbi, ar.grid);
                    } else {
                        for (int k = 0; k < 8; k++) d.w[k] = 0;
                        d.lo = d.hi = 0;
                        d.d = 0.0f;
                    }
                    uint32_t *W32 = Wall + static_cast<size_t>(dg) * WSW;
                    Dall[dg * SCN + u] = d.d;
                    int *C = Call + static_cast<size_t>(dg) * SCN * (Q80 ? 1 : NA);
                    if constexpr (TWO) {
                        uint32_t *lo = W32 + static_cast<size_t>(u) * 8, *hi = lo + static_cast<size_t>(SCN) * 8;
                        for (int k = 0; k < 4; k++) { lo[k] = d.w[k]; lo[4 + k] = 0; hi[k] = 0; hi[4 + k] = d.w[4 + k]; }
                        C[u] = d.lo;
                        C[SCN + u] = d.hi;
                    } else {
                        uint32_t *o = W32 + static_cast<size_t>(u) * 8;
                        for (int k = 0; k < 8; k++) o[k] = d.w[k];
                        if constexpr (!Q80) C[u] = d.lo;
                    }
                }
                if (act && sb0 + 2 * KB <= subs) {
                    for (uint32_t j = 0; j < nl; j++) {
                        const size_t blk = static_cast<size_t>(g + ti) * 4 + j;
                        for (int pr = 0; pr < KB * 8; pr += 32) // at most 32 rows a prefetch
                            mxe::joint_matrix_prefetch<32, 64>(sg, reinterpret_cast<const int8_t *>(ar.bp) + (blk * subs + sb0 + KB) * 512 + pr * 64, 64, mxe::layout::row_major,
                                                               sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::prefetch_hint_L1});
                    }
                }
                sycl::group_barrier(it.get_group());
                if (act) {
                    const float *D = Dall + rgi * SCN;
                    const int *C = Call + static_cast<size_t>(rgi) * SCN * (Q80 ? 1 : NA);
                    const uint32_t nsb = sycl::min(static_cast<uint32_t>(KB), subs - sb0);
                    for (uint32_t s = 0; s < nsb; s++) {
                        const uint32_t sb = sb0 + s;
                        jm_a am[NA];
                        for (int na = 0; na < NA; na++)
                            mxe::joint_matrix_load(sg, am[na], wsp + (static_cast<size_t>(rgi) * WSW + static_cast<size_t>((na * KB + s) * RR) * 8) * 4, 32);
                        jm_b bj[TN];
                        float dxj[TN];
                        for (int j = 0; j < TN; j++) {
                            if (static_cast<uint32_t>(j) >= nl) continue;
                            const size_t blk = static_cast<size_t>(g + ti) * 4 + j;
                            mxe::joint_matrix_load(sg, bj[j], sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(reinterpret_cast<const int8_t *>(ar.bp) + (blk * subs + sb) * 512), 64);
                            dxj[j] = ar.dp[(blk * subs + sb) * 16 + lane];
                        }
                        for (int j = 0; j < TN; j++) {
                            if (static_cast<uint32_t>(j) >= nl) continue;
                            jm_b &b = bj[j];
                            const float dx = dxj[j];
                            jm_ci mc;
                            mxe::joint_matrix_fill(sg, mc, 0);
                            mxe::joint_matrix_mad(sg, mc, am[0], b, mc);
                            auto wm = sycl::ext::oneapi::detail::get_wi_data(sg, mc);
                            auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[j]);
                            const float *Ds = D + s * RR;
                            if constexpr (TWO) {
                                jm_ci mh;
                                mxe::joint_matrix_fill(sg, mh, 0);
                                mxe::joint_matrix_mad(sg, mh, am[1], b, mh);
                                auto wh = sycl::ext::oneapi::detail::get_wi_data(sg, mh);
                                const int *Cs = C + s * RR;
                                for (int e = 0; e < 8; e++) {
                                    const int v = two_scale_combine(static_cast<int>(wm[e]), static_cast<int>(wh[e]), Cs[e], Cs[SCN + e]);
                                    wa[e] = static_cast<float>(wa[e]) + (Ds[e] * dx) * static_cast<float>(v);
                                }
                            } else {
                                const int *Cs = C + s * RR;
                                for (int e = 0; e < 8; e++) {
                                    int v = static_cast<int>(wm[e]);
                                    if constexpr (!Q80) v *= Cs[e];
                                    wa[e] = static_cast<float>(wa[e]) + (Ds[e] * dx) * static_cast<float>(v);
                                }
                            }
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            if (act) {
                for (int j = 0; j < TN; j++) {
                    if (static_cast<uint32_t>(j) >= nl) continue;
                    const uint32_t col = j * 16 + lane;
                    if (col >= td.count) continue;
                    const uint32_t m = td.m0 + col, orow = ar.out_idx ? ar.out_idx[m] : m;
                    auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[j]);
                    store8(yo + static_cast<size_t>(orow) * ar.y_stride + row0, wa, row0, n_rows);
                }
            }
        });
    });
}

// Sweep-only variant (not the default, which is mm_expert<T, 1>): single-tile experts and multi-tile chains in two launches.
template <uint32_t T> void mm_expert_hybrid(const MmArgs &a, uint32_t n_tiles) {
    mm_expert<T, 1, true>(a, n_tiles);
    mm_expert_shared<T, 8>(a, n_tiles);
}

// Decode-once for the down projection (Y5b round 2): a work-group of WR independent sub-groups, each owning 8 weight rows. A sub-group
// decodes its rows over the whole K (n_in) once into its own local memory (no work-group barrier), then runs EVERY tile of the expert
// one after the other (tile loop outside the K loop, one tile's 4 accumulators = 32 GRFs live, default register file), so the decode is
// paid once per expert instead of once per tile. Local memory a sub-group: NA * subs * 8 rows * 32 B of int8 + subs * 8 * 4 B of scales
// + NA * subs * 8 * 4 B of integer scales (n_in = 512, IQ4_XS: 4096 + 512 + 512 = 5,120 B; Q6_K, two A halves: 8,192 + 512 + 1,024 B; the
// gate/up K of 2,048 is four times that). Per column the math is mm_expert's (the same 32-value sub-blocks in the same order), so rows
// do not depend on the tile split. MULTI_ONLY: only experts with more than one tile (mm_expert<T, 1, true> takes the others); a dense
// call (no tiles) is then left to it. Same fused-table support as mm_expert.
template <uint32_t T, int WR, bool MULTI_ONLY> void mm_expert_down(const MmArgs &a, uint32_t n_tiles) {
    constexpr bool TWO = TWO_SCALE<T>, Q80 = IN_Q80<T>;
    constexpr int RR = 8, NA = TWO ? 2 : 1, TN = 4;
    if (MULTI_ONLY && !a.tiles) return;
    const uint32_t subs = a.n_in / 32, SCN = subs * RR;
    const uint32_t n_rg = (a.n_rows + RR - 1) / RR, n_wgr = (n_rg + WR - 1) / WR, sets = a.table2 ? 2 : 1;
    const size_t a_bytes = static_cast<size_t>(NA) * SCN * 32, d_n = SCN, c_n = Q80 ? 1 : static_cast<size_t>(NA) * SCN;
    const MmArgs ar = a;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<int8_t, 1> wsb(WR * a_bytes, h);
        sycl::local_accessor<float, 1> wsd(WR * d_n, h);
        sycl::local_accessor<int, 1> wsc(WR * c_n, h);
        h.parallel_for(sycl::nd_range<2>({n_wgr * sets, static_cast<size_t>(n_tiles) * WR * 16}, {1, static_cast<size_t>(WR) * 16}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
            const uint32_t g = static_cast<uint32_t>(it.get_group(1));
            const uint32_t set = static_cast<uint32_t>(it.get_group(0)) / n_wgr;
            const uint32_t rg = (static_cast<uint32_t>(it.get_group(0)) % n_wgr) * WR + sgi;
            if (rg >= n_rg) return;
            const TileDesc t0 = tile_of(ar.tiles, ar.n, g);
            uint32_t before = 0;
            while (ar.tiles && before < g && ar.tiles[4 * (g - 1 - before)] == t0.group) before++;
            if (before != 0) return; // only the first tile of an expert starts its chain
            uint32_t nt = 1;
            while (ar.tiles && g + nt < n_tiles && ar.tiles[4 * (g + nt)] == t0.group) nt++;
            if (MULTI_ONLY && nt < 2) return;
            const uint8_t *wbase = ar.table ? (set ? ar.table2 : ar.table)[t0.group] : ar.w;
            float *const yo = set ? ar.y2 : ar.y;
            const uint32_t row0 = rg * RR, n_rows = ar.n_rows;
            const size_t row_bytes = ar.row_bytes;

            auto wsp = wsb.template get_multi_ptr<sycl::access::decorated::no>();
            uint32_t *W32 = reinterpret_cast<uint32_t *>(wsp.get()) + static_cast<size_t>(sgi) * (a_bytes / 4);
            float *D = wsd.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(sgi) * d_n;
            int *C = wsc.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(sgi) * c_n;
            for (uint32_t uu = lane; uu < SCN; uu += 16) { // row-wise: consecutive lanes take consecutive sub-blocks of one row
                const uint32_t r = uu / subs, s = uu % subs, u = s * RR + r, gr = row0 + r;
                Sub d;
                if (gr < n_rows) {
                    d = decode<T>(wbase + static_cast<size_t>(gr) * row_bytes, s, ar.grid);
                } else {
                    for (int k = 0; k < 8; k++) d.w[k] = 0;
                    d.lo = d.hi = 0;
                    d.d = 0.0f;
                }
                D[u] = d.d;
                if constexpr (TWO) {
                    uint32_t *lo = W32 + static_cast<size_t>(u) * 8, *hi = lo + static_cast<size_t>(SCN) * 8;
                    for (int k = 0; k < 4; k++) { lo[k] = d.w[k]; lo[4 + k] = 0; hi[k] = 0; hi[4 + k] = d.w[4 + k]; }
                    C[u] = d.lo;
                    C[SCN + u] = d.hi;
                } else {
                    uint32_t *o = W32 + static_cast<size_t>(u) * 8;
                    for (int k = 0; k < 8; k++) o[k] = d.w[k];
                    if constexpr (!Q80) C[u] = d.lo;
                }
            }
            sycl::group_barrier(sg);
            for (uint32_t tt = 0; tt < nt; tt++) {
                const TileDesc td = tile_of(ar.tiles, ar.n, g + tt);
                const uint32_t nl = sycl::min(static_cast<uint32_t>(TN), (td.count + 15) / 16);
                jm_cf acc[TN];
                for (int j = 0; j < TN; j++) mxe::joint_matrix_fill(sg, acc[j], 0.0f);
                for (uint32_t s = 0; s < subs; s++) {
                    jm_a am[NA];
                    for (int na = 0; na < NA; na++)
                        mxe::joint_matrix_load(sg, am[na], wsp + (static_cast<size_t>(sgi) * (a_bytes / 4) + static_cast<size_t>(na * subs + s) * RR * 8) * 4, 32);
                    jm_b bj[TN];
                    float dxj[TN];
                    for (int j = 0; j < TN; j++) {
                        if (static_cast<uint32_t>(j) >= nl) continue;
                        const size_t blk = static_cast<size_t>(g + tt) * 4 + j;
                        mxe::joint_matrix_load(sg, bj[j], sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(reinterpret_cast<const int8_t *>(ar.bp) + (blk * subs + s) * 512), 64);
                        dxj[j] = ar.dp[(blk * subs + s) * 16 + lane];
                    }
                    for (int j = 0; j < TN; j++) {
                        if (static_cast<uint32_t>(j) >= nl) continue;
                        jm_b &b = bj[j];
                        const float dx = dxj[j];
                        jm_ci mc;
                        mxe::joint_matrix_fill(sg, mc, 0);
                        mxe::joint_matrix_mad(sg, mc, am[0], b, mc);
                        auto wm = sycl::ext::oneapi::detail::get_wi_data(sg, mc);
                        auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[j]);
                        const float *Ds = D + s * RR;
                        if constexpr (TWO) {
                            jm_ci mh;
                            mxe::joint_matrix_fill(sg, mh, 0);
                            mxe::joint_matrix_mad(sg, mh, am[1], b, mh);
                            auto wh = sycl::ext::oneapi::detail::get_wi_data(sg, mh);
                            const int *Cs = C + s * RR;
                            for (int e = 0; e < 8; e++) {
                                const int v = two_scale_combine(static_cast<int>(wm[e]), static_cast<int>(wh[e]), Cs[e], Cs[SCN + e]);
                                wa[e] = static_cast<float>(wa[e]) + (Ds[e] * dx) * static_cast<float>(v);
                            }
                        } else {
                            const int *Cs = C + s * RR;
                            for (int e = 0; e < 8; e++) {
                                int v = static_cast<int>(wm[e]);
                                if constexpr (!Q80) v *= Cs[e];
                                wa[e] = static_cast<float>(wa[e]) + (Ds[e] * dx) * static_cast<float>(v);
                            }
                        }
                    }
                }
                for (int j = 0; j < TN; j++) {
                    if (static_cast<uint32_t>(j) >= nl) continue;
                    const uint32_t col = j * 16 + lane;
                    if (col >= td.count) continue;
                    const uint32_t m = td.m0 + col, orow = ar.out_idx ? ar.out_idx[m] : m;
                    auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[j]);
                    store8(yo + static_cast<size_t>(orow) * ar.y_stride + row0, wa, row0, n_rows);
                }
            }
        });
    });
}

// Sweep-only: single-tile experts with mm_expert<T, 1, true>, the others with the decode-once-over-K kernel.
template <uint32_t T, int WR> void mm_expert_down_hybrid(const MmArgs &a, uint32_t n_tiles) {
    mm_expert<T, 1, true>(a, n_tiles);
    mm_expert_down<T, WR, true>(a, n_tiles);
}


// F32 weights on float input: a classic register-tiled product, 64 rows by 64 members a work-group of 256 threads (a 4 x 4
// block each), the k loop in fma order per output, K stepping 16 through local memory.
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
            // loader: thread t takes row t / 4 of A and member t / 4 of B, floats kq * 4 .. kq * 4 + 3 of each K step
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


// ---- BF16 batch kernel on the matrix engines (Q4.10b-d). Xe2 accepts joint_matrix A/B bfloat16 with a float accumulator at 8 rows x 16 columns x K 16
// (jm_probe, docs/roadmap/epic-evidence/Q4/10b-d/probe.log; 32 rows are refused by the compiler for intel_gpu_lnl_m, 16 were not built: only 8 rows are proven). C[row][member] = sum over k of W[row][k] * X[member][k]:
// A is 8 rows of the weights read straight from memory (a BF16 weight is the top half of a float), B is the 16 members x 16 values of the inputs, packed by
// pack_bf16 (rounded to BF16 as the CPU's quant_input rounds them, pairs of consecutive values interleaved: [k / 2][member][2]). The products are exact in FP32; the sum
// is the matrix unit's order of additions, not the CPU's, so the limit against the CPU is the usual 1e-5. A sub-group computes TM x 8 rows of a whole tile of 64 members
// (TM x 4 accumulators); the last row block is shifted back to end at the last row (the rows it shares are computed twice, to the same bits).
using jm_bfa = mxe::joint_matrix<sycl::sub_group, sycl::ext::oneapi::bfloat16, mxe::use::a, 8, 16, mxe::layout::row_major>;
using jm_bfb = mxe::joint_matrix<sycl::sub_group, sycl::ext::oneapi::bfloat16, mxe::use::b, 16, 16, mxe::layout::ext_intel_packed>;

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

template <int TM, bool P = false> void mm_bf16_xmx(const MmArgs &a, uint32_t n_tiles) { // Q4.10k-d hook K2: P = two matrices in one launch (w, w2); P = false is the kernel as it was
    const uint32_t n_rg1 = (a.n_rows + 8 * TM - 1) / (8 * TM);
    const uint32_t n_rg = P ? n_rg1 + (a.n_rows2 + 8 * TM - 1) / (8 * TM) : n_rg1;
    const MmArgs ar = a;
    Q().submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<2>({n_rg, static_cast<size_t>(n_tiles) * 16}, {1, 16}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = static_cast<uint32_t>(sg.get_local_id()[0]);
            const uint32_t g = static_cast<uint32_t>(it.get_group(1));
            const TileDesc td = tile_of(ar.tiles, ar.n, g);
            const bool sec = P && static_cast<uint32_t>(it.get_group(0)) >= n_rg1; // the work-groups past the first matrix's row groups take the second
            const uint32_t rg = static_cast<uint32_t>(it.get_group(0)) - (sec ? n_rg1 : 0);
            const uint32_t n_rows = sec ? ar.n_rows2 : ar.n_rows, n_in = ar.n_in;
            const size_t ws = ar.row_bytes / 2; // weight row stride in BF16 elements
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


// Rows of the decoded weights and their scale records are padded to a multiple of 32, the tallest row group (RR = 8 * TM) of
// any mm_pre configuration, so the last row group reads inside the decoded region.
constexpr uint32_t PRE_ROWS = 32;
inline uint32_t pre_rows_pad(uint32_t n_rows) { return (n_rows + PRE_ROWS - 1) / PRE_ROWS * PRE_ROWS; }

// Decodes the weights of every group of the call into int8 values and scales, so the matrix kernel reads them by 2D block
// loads: a[g][row][k], scales [g][row / 8][sub-block][row % 8]. Rows beyond n_rows (the padding to PRE_ROWS = 32) decode as zeros.
template <uint32_t T> void decode_weights(const MmArgs &a) {
    const uint32_t subs = a.n_in / 32, rows_pad = pre_rows_pad(a.n_rows);
    const size_t items = static_cast<size_t>(a.n_groups) * rows_pad * subs;
    const MmArgs ar = a;
    Q().parallel_for(sycl::nd_range<1>((items + 63) / 64 * 64, 64), [=](sycl::nd_item<1> it) {
        const size_t id = it.get_global_id(0);
        if (id >= items) return;
        const uint32_t sb = id % subs;
        const size_t rr = id / subs;
        const uint32_t row = rr % rows_pad, grp = static_cast<uint32_t>(rr / rows_pad);
        Sub d;
        if (row < ar.n_rows) {
            const uint8_t *wbase = ar.table ? ar.table[grp] : ar.w;
            d = decode<T>(wbase + static_cast<size_t>(row) * ar.row_bytes, sb, ar.grid);
        } else {
            for (int k = 0; k < 8; k++) d.w[k] = 0;
            d.lo = d.hi = 0;
            d.d = d.dm = 0.0f;
        }
        uint32_t *o = reinterpret_cast<uint32_t *>(ar.apre + (static_cast<size_t>(grp) * rows_pad + row) * ar.n_in + static_cast<size_t>(sb) * 32);
        for (int k = 0; k < 8; k++) o[k] = d.w[k];
        const size_t si = ((static_cast<size_t>(grp) * (rows_pad / 8) + row / 8) * subs + sb) * 8 + row % 8;
        ar.wdpre[si] = d.d;
        if constexpr (HASMIN<T>) ar.wmpre[si] = d.dm;
        if constexpr (!IN_Q80<T>) ar.lopre[si] = d.lo;
        if constexpr (TWO_SCALE<T>) ar.hipre[si] = d.hi;
    });
}

// Matrix kernel on decoded weights: no local memory and no barriers. A sub-group owns 8 * TM weight rows and TN blocks of 16
// members of one tile; per 32-value sub-block it loads the A and B operands by 2D block loads, runs one matrix step per (A, B)
// pair (the TWO_SCALE types: two, with B's second or first 16 values zeroed, combined by two_scale_combine) and adds the scaled s32 tile to its float accumulators.
struct PreCtx {
    const int8_t *Ag;       // decoded weights of the tile's group
    const uint8_t *bp;
    const float *dp, *wdpre;
    const int *lopre, *hipre;
    const float *wmpre;
    const int *xs;
    size_t sbase;           // first scale record row of the group
    uint32_t row0, n_in, subs, g, cb0, nlive, lane;
};

// One sub-block of one sub-group: GUARD false means all TN blocks are live.
template <uint32_t T, int TM, int TN, bool GUARD>
__attribute__((always_inline)) inline void pre_step(sycl::sub_group sg, jm_cf (&acc)[TM][TN], const PreCtx &c, uint32_t sb) {
    constexpr bool TWO = TWO_SCALE<T>, Q80 = IN_Q80<T>;
    constexpr int NB = TWO ? 2 : 1;
    jm_a am[TM];
    for (int i = 0; i < TM; i++)
        mxe::joint_matrix_load(sg, am[i], sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(c.Ag + static_cast<size_t>(c.row0 + i * 8) * c.n_in + static_cast<size_t>(sb) * 32), c.n_in);
    for (int j = 0; j < TN; j++) {
        if (GUARD && static_cast<uint32_t>(j) >= c.nlive) continue;
        const size_t blk = static_cast<size_t>(c.g) * 4 + c.cb0 + j;
        const int8_t *bptr = reinterpret_cast<const int8_t *>(c.bp) + (blk * c.subs + sb) * 512 * NB;
        jm_b b;
        mxe::joint_matrix_load(sg, b, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(bptr), 64);
        jm_b b2;
        if constexpr (TWO) mxe::joint_matrix_load(sg, b2, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(bptr + 512), 64);
        const float dx = c.dp[(blk * c.subs + sb) * 16 + c.lane];
        for (int i = 0; i < TM; i++) {
            jm_ci mc;
            mxe::joint_matrix_fill(sg, mc, 0);
            mxe::joint_matrix_mad(sg, mc, am[i], b, mc);
            auto wm = sycl::ext::oneapi::detail::get_wi_data(sg, mc);
            auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[i][j]);
            const size_t si = ((c.sbase + (c.row0 / 8 + i)) * c.subs + sb) * 8;
            const float *Ds = c.wdpre + si;
            if constexpr (TWO) {
                jm_ci mh;
                mxe::joint_matrix_fill(sg, mh, 0);
                mxe::joint_matrix_mad(sg, mh, am[i], b2, mh);
                auto wh = sycl::ext::oneapi::detail::get_wi_data(sg, mh);
                const int *Lo = c.lopre + si, *Hi = c.hipre + si;
                for (int e = 0; e < 8; e++) {
                    const int v = two_scale_combine(static_cast<int>(wm[e]), static_cast<int>(wh[e]), Lo[e], Hi[e]);
                    wa[e] = static_cast<float>(wa[e]) + (Ds[e] * dx) * static_cast<float>(v);
                }
            } else if constexpr (HASMIN<T>) {
                const int *Lo = c.lopre + si;
                const float *Ms = c.wmpre + si;
                const int xs = c.xs[(blk * c.subs + sb) * 16 + c.lane];
                for (int e = 0; e < 8; e++) wa[e] = static_cast<float>(wa[e]) + kterm(Ds[e], Ms[e], dx, static_cast<int>(wm[e]) * Lo[e], xs);
            } else {
                const int *Lo = c.lopre + si;
                for (int e = 0; e < 8; e++) {
                    int v = static_cast<int>(wm[e]);
                    if constexpr (!Q80) v *= Lo[e];
                    wa[e] = static_cast<float>(wa[e]) + (Ds[e] * dx) * static_cast<float>(v);
                }
            }
        }
    }
}

template <uint32_t T, int TM, int TN, int WR, int WC, int UN = 1> void mm_pre(const MmArgs &a, uint32_t n_tiles) {
    constexpr int CSPT = 4 / TN, RR = 8 * TM, WGC = WR * WC;
    static_assert(4 % TN == 0, "a tile is 4 blocks of 16 members");
    const uint32_t n_cs = n_tiles * CSPT;
    const uint32_t n_rg = (a.n_rows + RR - 1) / RR, n_wgc = (n_cs + WC - 1) / WC, n_wgr = (n_rg + WR - 1) / WR;
    const MmArgs ar = a;
    Q().submit([&](sycl::handler &h) {
        const sycl::nd_range<2> range({n_wgr, static_cast<size_t>(n_wgc) * WGC * 16}, {1, static_cast<size_t>(WGC) * 16});
        auto kern = [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
            const uint32_t cs = static_cast<uint32_t>(it.get_group(1)) * WC + sgi / WR;
            const uint32_t rg = static_cast<uint32_t>(it.get_group(0)) * WR + sgi % WR;
            if (cs >= n_cs || rg >= n_rg) return;
            const uint32_t g = cs / CSPT, cb0 = (cs % CSPT) * TN;
            const TileDesc t = tile_of(ar.tiles, ar.n, g);
            if (cb0 * 16 >= t.count) return;
            PreCtx c;
            c.nlive = sycl::min(static_cast<uint32_t>(TN), (t.count + 15) / 16 - cb0);
            const uint32_t n_rows = ar.n_rows;
            c.row0 = rg * RR;
            c.n_in = ar.n_in;
            c.subs = ar.n_in / 32;
            const uint32_t rows_pad = pre_rows_pad(n_rows);
            c.Ag = ar.apre + static_cast<size_t>(t.group) * rows_pad * c.n_in;
            c.sbase = static_cast<size_t>(t.group) * (rows_pad / 8);
            c.bp = ar.bp; c.dp = ar.dp; c.wdpre = ar.wdpre; c.lopre = ar.lopre; c.hipre = ar.hipre;
            c.wmpre = ar.wmpre; c.xs = ar.xs;
            c.g = g; c.cb0 = cb0; c.lane = lane;

            jm_cf acc[TM][TN];
            for (int i = 0; i < TM; i++)
                for (int j = 0; j < TN; j++) mxe::joint_matrix_fill(sg, acc[i][j], 0.0f);
            if (c.nlive == TN) {
                for (uint32_t sb0 = 0; sb0 < c.subs; sb0 += UN) {
                    _Pragma("unroll")
                    for (uint32_t u = 0; u < UN; u++)
                        if (sb0 + u < c.subs) pre_step<T, TM, TN, false>(sg, acc, c, sb0 + u);
                }
            } else {
                for (uint32_t sb = 0; sb < c.subs; sb++) pre_step<T, TM, TN, true>(sg, acc, c, sb);
            }
            for (int j = 0; j < TN; j++) {
                if (static_cast<uint32_t>(j) >= c.nlive) continue;
                const uint32_t col = (cb0 + j) * 16 + lane;
                if (col >= t.count) continue;
                const uint32_t m = t.m0 + col, orow = ar.out_idx ? ar.out_idx[m] : m;
                for (int i = 0; i < TM; i++) {
                    auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[i][j]);
                    store8(ar.y + static_cast<size_t>(orow) * ar.y_stride + c.row0 + i * 8, wa, c.row0 + i * 8, n_rows);
                }
            }
        };
        h.parallel_for(range, kern);
    });
}

// F32 weights with few rows (the shared-expert gate has one): a sub-group takes a member and 8 rows, its lanes stride over
// the row in float4s and the lanes' partial sums are added with a sub-group reduction. A work-group of 16 sub-groups takes the
// 64 members of a tile.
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

// decode<T> for the few-member expert kernel, the same Sub bit for bit with less arithmetic where the plain decode is ALU-heavy (the kernel
// reads each weight once and is bound by the decode, not by memory). IQ3_S: the signs of 4 values (4 bits) become a byte mask in one
// multiply (bit i to byte i), and the four magnitudes (odd, 1 to 15, so no byte is zero and the +1 of the two's complement does not carry
// between bytes) are negated together: (m ^ mask) + (mask & 0x01010101).
template <uint32_t T> inline Sub decode_x(const uint8_t *row, uint32_t sb, const uint32_t *grid, const uint16_t *k4) {
    if constexpr (T == T_IQ3_S) {
        Sub r;
        const uint16_t *B = reinterpret_cast<const uint16_t *>(row);
        const uint32_t ib = sb & 7u, o = (sb >> 3) * 55;
        const uint32_t qh = (ld16(B + o + 33 + ib / 2) >> (8 * (ib & 1u))) & 255u;
        const uint32_t sc = (ld16(B + o + 53 + ib / 4) >> (8 * ((ib / 2) & 1u))) & 255u;
        const uint32_t ls = (ib & 1u) != 0 ? sc >> 4 : sc & 15u;
        const uint32_t signs = ld16(B + o + 37 + ib * 2) | (ld16(B + o + 38 + ib * 2) << 16);
        for (uint32_t g2 = 0; g2 < 4; g2++) {
            const uint32_t qs = ld16(B + o + 1 + ib * 4 + g2);
            for (uint32_t h = 0; h < 2; h++) {
                const uint32_t g = g2 * 2 + h;
                const uint32_t gv = grid[((qs >> (8 * h)) & 255u) | ((qh << (8 - g)) & 256u)];
                const uint32_t mask = (((signs >> (g * 4)) & 15u) * 0x00204081u & 0x01010101u) * 255u;
                r.w[g] = (gv ^ mask) + (mask & 0x01010101u);
            }
        }
        r.lo = r.hi = static_cast<int>(1 + 2 * ls);
        r.d = half_f(ld16(B + o));
        return r;
    } else if constexpr (T == T_IQ3_S_P) {
        Sub r;
        const uint32_t *B = reinterpret_cast<const uint32_t *>(row) + (sb >> 4) * 55;
        const uint32_t i = sb & 15u;
        const uint32_t qh = (B[32 + (i >> 2)] >> (8 * (i & 3u))) & 255u;
        const uint32_t sc = (B[52 + (i >> 3)] >> (8 * ((i >> 1) & 3u))) & 255u;
        const uint32_t ls = (i & 1u) != 0 ? sc >> 4 : sc & 15u;
        const uint32_t signs = B[36 + i];
        for (uint32_t g2 = 0; g2 < 4; g2++) {
            const uint32_t qs = (B[i * 2 + (g2 >> 1)] >> (16 * (g2 & 1u))) & 0xffffu;
            for (uint32_t h = 0; h < 2; h++) {
                const uint32_t g = g2 * 2 + h;
                const uint32_t gv = grid[((qs >> (8 * h)) & 255u) | ((qh << (8 - g)) & 256u)];
                const uint32_t mask = (((signs >> (g * 4)) & 15u) * 0x00204081u & 0x01010101u) * 255u;
                r.w[g] = (gv ^ mask) + (mask & 0x01010101u);
            }
        }
        r.lo = r.hi = static_cast<int>(1 + 2 * ls);
        r.d = half_f((B[54] >> (16 * (i >> 3))) & 0xffffu);
        return r;
    } else if constexpr (T == T_IQ4_XS) {
        // k4[b] = kvalues_iq4nl[b & 15] | kvalues_iq4nl[b >> 4] << 8 (local memory): four lookups give the low and the high nibbles' values of a word
        Sub r;
        const uint32_t *B = reinterpret_cast<const uint32_t *>(row);
        const uint32_t ib = sb & 7u, o = (sb >> 3) * 34;
        const uint32_t head = B[o];
        const uint32_t sh = head >> 16;
        const uint32_t sl = (B[o + 1] >> (8 * (ib / 2))) >> (4 * (ib & 1u));
        for (uint32_t i = 0; i < 4; i++) {
            const uint32_t q = B[o + 2 + ib * 4 + i];
            const uint32_t a = k4[q & 255u] | (static_cast<uint32_t>(k4[(q >> 16) & 255u]) << 16);
            const uint32_t b = k4[(q >> 8) & 255u] | (static_cast<uint32_t>(k4[q >> 24]) << 16);
            r.w[i] = (a & 0x00FF00FFu) | ((b & 0x00FF00FFu) << 8);
            r.w[4 + i] = ((a >> 8) & 0x00FF00FFu) | (b & 0xFF00FF00u);
        }
        r.lo = r.hi = static_cast<int>((sl & 15u) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        r.d = half_f(head & 0xffffu);
        return r;
    } else {
        return decode<T>(row, sb, grid);
    }
}

// Few-member routed experts (Y5d): the decode (8 experts, one member each) and the 2-3 token verify (tiles of 1-3 members). A sub-group of
// 16 lanes owns R weight rows of one tile. Per chunk of 16 sub-blocks lane j decodes sub-block 16 c + j of each of the R rows (consecutive
// lanes read consecutive bytes of a row, as sk_mv's layouts do) and takes its integer dot with each member's input; the terms (d_w * d_x and
// the int dot) go to the sub-group's local memory, and then lane r (r < R) adds row r's 16 terms into the row's single float accumulator one
// after the other. That is the order and the expression of mm_expert's accumulators, acc = acc + (d_w * d_x) * float(int dot), sub-block by
// sub-block, so every value equals what the joint_matrix kernel writes, without its 16-member matrix steps, its local-memory decode stages
// with work-group barriers or the separate pack_inputs launch. The terms are not summed as sk_mv sums them (lane-strided partial sums, then a
// reduction): the experts' order is the sequential one, which is why the outputs of a decode do not change. With table2 set the launch has
// twice the row groups: the second half runs the second table into y2. Integer part as sk_mv: lo * scale_lo + hi * scale_hi (IQ3_S and
// IQ4_XS: equal scales, which is mm_expert's sum * scale).
int g_experts_planar = 0; // the last expert call read planar IQ3_S rows (sk_experts_planar_last)
int g_experts_last = SK_EXP_NONE; // the kernel family of the last expert call (sk_experts_last)
int g_bf16_last = SK_MMPATH_NONE; // the path of the last BF16 sk_mm (sk_mm_bf16_last)
int g_experts_mv = getenv("SK_EXP_NOMV") == nullptr; // SK_EXP_NOMV=1 or sk_experts_allow_mv(0): always the joint_matrix kernels (diagnostic, tests)
constexpr int MVX_SGW = 4; // sub-groups a work-group
#ifndef MVX_ROWS
#define MVX_ROWS 4 // rows a sub-group takes (measured: 2 and 8 were slower, 16 slower still; results.md SYCL Y5d)
#endif
template <uint32_t T, int NI, int R> void mv_experts(const MmArgs &a, uint32_t n_tiles) {
    static_assert(T != T_F32, "few-member kernel: quantized types only");
    static_assert(R <= 16, "one lane a row in the sum");
    constexpr uint32_t RWG = R * MVX_SGW, TERMS = R * NI * 16;
    const uint32_t n_wgr = (a.n_rows + RWG - 1) / RWG, sets = a.table2 ? 2 : 1;
    const MmArgs ar = a;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> lp(static_cast<size_t>(MVX_SGW) * TERMS, h);
        sycl::local_accessor<int, 1> lv(static_cast<size_t>(MVX_SGW) * TERMS, h);
        sycl::local_accessor<uint16_t, 1> lk(T == T_IQ4_XS ? 256 : 1, h);
        h.parallel_for(sycl::nd_range<2>({n_tiles, static_cast<size_t>(n_wgr) * sets * MVX_SGW * 16}, {1, MVX_SGW * 16}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const uint16_t *k4 = lk.template get_multi_ptr<sycl::access::decorated::no>().get();
            if constexpr (T == T_IQ4_XS) { // before any return: the work-group barrier
                uint16_t *kw = lk.template get_multi_ptr<sycl::access::decorated::no>().get();
                for (uint32_t b = static_cast<uint32_t>(it.get_local_id(1)); b < 256; b += MVX_SGW * 16) kw[b] = static_cast<uint16_t>(kbyte(b & 15u) | (kbyte(b >> 4) << 8));
                sycl::group_barrier(it.get_group());
            }
            const uint32_t lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
            const uint32_t g = static_cast<uint32_t>(it.get_group(0));
            const uint32_t wgr = static_cast<uint32_t>(it.get_group(1)), set = wgr / n_wgr;
            const uint32_t row0 = (wgr % n_wgr) * RWG + sgi * R;
            if (row0 >= ar.n_rows) return;
            const TileDesc t = tile_of(ar.tiles, ar.n, g);
            const uint8_t *wbase = (set ? ar.table2 : ar.table)[t.group];
            float *const yo = set ? ar.y2 : ar.y;
            const uint32_t subs = ar.n_in / 32, nsc = ar.n_in / (IN_Q80<T> ? 32 : 256), n_in = ar.n_in, n_rows = ar.n_rows;
            float *P = lp.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(sgi) * TERMS;
            int *V = lv.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(sgi) * TERMS;
            const int8_t *xq[NI];
            const float *xd[NI];
            for (int k = 0; k < NI; k++) {
                const uint32_t m = t.m0 + (static_cast<uint32_t>(k) < t.count ? static_cast<uint32_t>(k) : 0u);
                const uint32_t xr = ar.in_idx ? ar.in_idx[m] : m;
                xq[k] = ar.q + static_cast<size_t>(xr) * n_in;
                xd[k] = ar.d + static_cast<size_t>(xr) * nsc;
            }
            float acc[NI];
            for (int k = 0; k < NI; k++) acc[k] = 0.0f;
            for (uint32_t base = 0; base < subs; base += 16) {
                const uint32_t sb = base + lane;
                const bool live = sb < subs;
                uint32_t xw[NI][8];
                float dx[NI];
                int xs[NI];
                for (int k = 0; k < NI; k++) {
                    if (live && static_cast<uint32_t>(k) < t.count) {
                        const uint32_t *X = reinterpret_cast<const uint32_t *>(xq[k] + static_cast<size_t>(sb) * 32);
                        for (int j = 0; j < 8; j++) xw[k][j] = X[j];
                        dx[k] = xd[k][IN_Q80<T> ? sb : (sb >> 3)];
                    } else {
                        for (int j = 0; j < 8; j++) xw[k][j] = 0;
                        dx[k] = 0.0f;
                    }
                    if constexpr (HASMIN<T>) xs[k] = sum32(xw[k]);
                }
                for (int r = 0; r < R; r++) {
                    float pr[NI];
                    int iv[NI];
                    if (live && row0 + r < n_rows) {
                        const Sub s = decode_x<T>(wbase + static_cast<size_t>(row0 + r) * ar.row_bytes, sb, ar.grid, k4);
                        for (int k = 0; k < NI; k++) {
                            int lo = 0, hi = 0;
                            for (int j = 0; j < 4; j++) lo += dot4(s.w[j], xw[k][j]);
                            for (int j = 4; j < 8; j++) hi += dot4(s.w[j], xw[k][j]);
                            if constexpr (HASMIN<T>) { // the whole term: the sum below adds it as it is
                                pr[k] = kterm(s.d, s.dm, dx[k], lo * s.lo + hi * s.hi, xs[k]);
                                iv[k] = 1;
                            } else {
                                pr[k] = s.d * dx[k];
                                iv[k] = lo * s.lo + hi * s.hi;
                            }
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
                    const uint32_t nlive = subs - base < 16 ? subs - base : 16;
                    for (int k = 0; k < NI; k++) {
                        const sycl::float4 *p4 = reinterpret_cast<const sycl::float4 *>(P + (lane * NI + k) * 16);
                        const sycl::int4 *v4 = reinterpret_cast<const sycl::int4 *>(V + (lane * NI + k) * 16);
                        float c = acc[k];
                        _Pragma("unroll")
                        for (uint32_t j4 = 0; j4 < 4; j4++) {
                            const sycl::float4 pp = p4[j4];
                            const sycl::int4 vv = v4[j4];
                            _Pragma("unroll")
                            for (uint32_t e = 0; e < 4; e++)
                                if (j4 * 4 + e < nlive) {
                                    if constexpr (HASMIN<T>) c = c + pp[e];
                                    else c = c + pp[e] * static_cast<float>(vv[e]);
                                }
                        }
                        acc[k] = c;
                    }
                }
                sycl::group_barrier(sg);
            }
            if (lane < R && row0 + lane < n_rows)
                for (int k = 0; k < NI; k++)
                    if (static_cast<uint32_t>(k) < t.count) {
                        const uint32_t m = t.m0 + static_cast<uint32_t>(k), orow = ar.out_idx ? ar.out_idx[m] : m;
                        yo[static_cast<size_t>(orow) * ar.y_stride + row0 + lane] = acc[k];
                    }
        });
    });
}

// The kernel for these arguments, or nullptr: K and IQ weights, every tile at most SK_EXP_MV_MEMBERS members (the tiles are host-readable).
// Tiles of one member each (the decode) take the one-member kernel.
using ExpFn = void (*)(const MmArgs &, uint32_t);
ExpFn mv_experts_pick(uint32_t type, const MmArgs &a, uint32_t n_tiles) {
    if (!g_experts_mv || !a.tiles || n_tiles == 0 || a.n_in % (IN_Q80_TYPE(type) ? 64 : 256) != 0) return nullptr;
    // the decode (8 tiles) and a verify of up to 3 tokens (24); larger batches exceed these limits (at most 9 tokens can fit 24 tiles of 3 members) and keep the joint_matrix kernels; a 2-3 token prompt batch takes this kernel with identical bits
    if (n_tiles > static_cast<uint32_t>(SK_EXP_MV_TILES)) return nullptr;
    uint32_t most = 0;
    for (uint32_t i = 0; i < n_tiles; i++) most = std::max(most, a.tiles[4 * i + 2]);
    if (most > static_cast<uint32_t>(SK_EXP_MV_MEMBERS)) return nullptr;
    // IQ3_S with several members a tile: its grid-lookup decode is paid per member here, and the matrix unit's kernel wins (gate+up of 2-3 tokens, layers 0 and 34: 318-354 us with the old fused kernel, Y5d round-1 logs/time-y5d-summary.txt; a run with this kernel there, about 500-620 us, was taken before the rule and its log was not kept);
    // one member a tile (the decode) and the other types win with this kernel (results.md SYCL Y5d)
    if ((type & ~SK_PLANAR) == T_IQ3_S && most > 1) return nullptr;
    switch (type) {
        case T_IQ3_S_P: return most == 1 ? mv_experts<T_IQ3_S_P, 1, MVX_ROWS> : mv_experts<T_IQ3_S_P, SK_EXP_MV_MEMBERS, MVX_ROWS>;
        case T_IQ3_S: return most == 1 ? mv_experts<T_IQ3_S, 1, MVX_ROWS> : mv_experts<T_IQ3_S, SK_EXP_MV_MEMBERS, MVX_ROWS>;
        case T_IQ4_XS: return most == 1 ? mv_experts<T_IQ4_XS, 1, MVX_ROWS> : mv_experts<T_IQ4_XS, SK_EXP_MV_MEMBERS, MVX_ROWS>;
        case T_Q6_K: return most == 1 ? mv_experts<T_Q6_K, 1, MVX_ROWS> : mv_experts<T_Q6_K, SK_EXP_MV_MEMBERS, MVX_ROWS>;
        case T_Q4_K: return most == 1 ? mv_experts<T_Q4_K, 1, MVX_ROWS> : mv_experts<T_Q4_K, SK_EXP_MV_MEMBERS, MVX_ROWS>;
        case T_Q5_K: return most == 1 ? mv_experts<T_Q5_K, 1, MVX_ROWS> : mv_experts<T_Q5_K, SK_EXP_MV_MEMBERS, MVX_ROWS>;
        // Q4.12k-b1 (hook 6): the generation path of the low-bit IQ types (one member a tile: the decode; several: a verify). Checked on the GPU in Q4.12k-b2; the member count and the rows a tile
        case T_IQ3_XXS: return most == 1 ? mv_experts<T_IQ3_XXS, 1, MVX_ROWS> : mv_experts<T_IQ3_XXS, SK_EXP_MV_MEMBERS, MVX_ROWS>;
        case T_IQ2_XXS: return most == 1 ? mv_experts<T_IQ2_XXS, 1, MVX_ROWS> : mv_experts<T_IQ2_XXS, SK_EXP_MV_MEMBERS, MVX_ROWS>;
        case T_IQ2_XS: return most == 1 ? mv_experts<T_IQ2_XS, 1, MVX_ROWS> : mv_experts<T_IQ2_XS, SK_EXP_MV_MEMBERS, MVX_ROWS>;
        case T_IQ2_S: return most == 1 ? mv_experts<T_IQ2_S, 1, MVX_ROWS> : mv_experts<T_IQ2_S, SK_EXP_MV_MEMBERS, MVX_ROWS>;
        case T_IQ1_M: return most == 1 ? mv_experts<T_IQ1_M, 1, MVX_ROWS> : mv_experts<T_IQ1_M, SK_EXP_MV_MEMBERS, MVX_ROWS>;
        case T_IQ1_S: return most == 1 ? mv_experts<T_IQ1_S, 1, MVX_ROWS> : mv_experts<T_IQ1_S, SK_EXP_MV_MEMBERS, MVX_ROWS>;
        case T_MXFP4: return most == 1 ? mv_experts<T_MXFP4, 1, MVX_ROWS> : mv_experts<T_MXFP4, SK_EXP_MV_MEMBERS, MVX_ROWS>;
    }
    return nullptr;
}

struct MmVariant { const char *name; MmFn fn; bool pre; uint32_t rr; }; // rr: rows a sub-group's row group covers (pre)
// "pre": the decode_weights pass and mm_pre; "fused": mm_quant. TM x TN accumulator tiles a sub-group, WR x WC sub-groups a
// work-group, UN sub-blocks unrolled a loop step, KB sub-blocks a decode stage.
#define MMR(T, TM, TN, WR, WC) {"pre " #TM "x" #TN " wg" #WR "x" #WC, mm_pre<T, TM, TN, WR, WC>, true, 8 * TM}
#define MMU(T, TM, TN, WR, WC, UN) {"pre " #TM "x" #TN " wg" #WR "x" #WC " unroll" #UN, mm_pre<T, TM, TN, WR, WC, UN>, true, 8 * TM}
#define MMF(T, TM, TN, WR, WC) {"fused " #TM "x" #TN " kb4 wg" #WR "x" #WC, mm_quant<T, TM, TN, 4, WR, WC>, false, 0}
// P: the next stage's B operands are prefetched; K: consecutive lanes decode consecutive sub-blocks of one row
#define MMFP(T, TM, TN, KB, WR, WC) {"fused " #TM "x" #TN " kb" #KB " wg" #WR "x" #WC " prefetch", mm_quant<T, TM, TN, KB, WR, WC, 0, 1>, false, 0}
#define MMFK(T, TM, TN, KB, WR, WC) {"fused " #TM "x" #TN " kb" #KB " wg" #WR "x" #WC " prefetch rowwise", mm_quant<T, TM, TN, KB, WR, WC, 1, 1>, false, 0}
// R: row-wise decode without the prefetch
#define MMFR(T, TM, TN, KB, WR, WC) {"fused " #TM "x" #TN " kb" #KB " wg" #WR "x" #WC " rowwise", mm_quant<T, TM, TN, KB, WR, WC, 1, 0>, false, 0}
#define MMN(T, NT) {"expert 1x4 x" #NT " tiles kb4 wg16x1", mm_expert<T, NT>, false, 0}
#define MMN2(T, GRF) {"expert 1x4 x2 tiles kb4 wg16x1 grf" #GRF " (sweep only)", mm_expert<T, 2, false, GRF>, false, 0}
#define MMD(T, WR) {"expert decode-once over K, wg" #WR " (sweep only)", mm_expert_down<T, WR, false>, false, 0}
#define MMDH(T, WR) {"expert single-tile 1x4 + decode-once over K wg" #WR " (sweep only)", mm_expert_down_hybrid<T, WR>, false, 0}
#define MMH(T) {"expert hybrid: single-tile 1x4 + shared decode 4 rows x 4 tiles", mm_expert_hybrid<T>, false, 0}
#define MM_QUANT_VARIANTS(T) MMR(T, 1, 4, 8, 1), MMR(T, 2, 2, 4, 2), MMU(T, 2, 2, 4, 2, 4), MMR(T, 2, 4, 4, 1), MMR(T, 4, 2, 4, 1), \
    MMF(T, 1, 4, 4, 2), MMF(T, 1, 4, 16, 1), MMFP(T, 1, 4, 4, 16, 1), MMFP(T, 1, 4, 2, 16, 1), MMFK(T, 1, 4, 4, 16, 1), MMF(T, 2, 2, 4, 2), MMF(T, 2, 4, 4, 1), \
    MMFK(T, 1, 4, 4, 8, 1), MMFK(T, 1, 4, 4, 4, 1), MMFK(T, 1, 4, 2, 16, 1), MMFR(T, 1, 4, 4, 16, 1), MMN(T, 1), MMH(T), MMN2(T, 256), MMN2(T, 128), MMD(T, 1), MMD(T, 2), MMDH(T, 1), MMDH(T, 2)
const MmVariant mv_q8_0[] = {MM_QUANT_VARIANTS(T_Q8_0)};
const MmVariant mv_iq3_s[] = {MM_QUANT_VARIANTS(T_IQ3_S)};
// planar IQ3_S: the configurations up to "expert hybrid" (same indices as mv_iq3_s; the sweep-only designs after it are not instantiated)
#define MM_QUANT_VARIANTS_P(T) MMR(T, 1, 4, 8, 1), MMR(T, 2, 2, 4, 2), MMU(T, 2, 2, 4, 2, 4), MMR(T, 2, 4, 4, 1), MMR(T, 4, 2, 4, 1), \
    MMF(T, 1, 4, 4, 2), MMF(T, 1, 4, 16, 1), MMFP(T, 1, 4, 4, 16, 1), MMFP(T, 1, 4, 2, 16, 1), MMFK(T, 1, 4, 4, 16, 1), MMF(T, 2, 2, 4, 2), MMF(T, 2, 4, 4, 1), \
    MMFK(T, 1, 4, 4, 8, 1), MMFK(T, 1, 4, 4, 4, 1), MMFK(T, 1, 4, 2, 16, 1), MMFR(T, 1, 4, 4, 16, 1), MMN(T, 1), MMH(T)
const MmVariant mv_iq3_s_p[] = {MM_QUANT_VARIANTS_P(T_IQ3_S_P)};
const MmVariant mv_iq4_xs[] = {MM_QUANT_VARIANTS(T_IQ4_XS)};
const MmVariant mv_q6_k[] = {MM_QUANT_VARIANTS(T_Q6_K)};
const MmVariant mv_f32b[] = {{"64x64 k16 4x4", mm_f32<false>, false, 0}, {"thin 8 rows a sub-group", mm_f32_thin, false, 0}};
constexpr int MM_DEF_BF16 = 2; // the matrix-engine kernel with 2 row blocks: the table's default and what mm_pick returns (the test pins its name)
// variant 0 is the SIMT kernel; the others (index >= 1) run on the matrix engines behind pack_bf16 (mm_run), 8 rows x 16 members x 16 values a step, TM row blocks a sub-group
const MmVariant mv_bf16b[] = {{"64x64 k16 4x4", mm_f32<true>, false, 0}, {"xmx bf16 8x16x16, 1 row block x 4 tiles", mm_bf16_xmx<1>, false, 0},
                              {"xmx bf16 8x16x16, 2 row blocks x 4 tiles", mm_bf16_xmx<2>, false, 0}, {"xmx bf16 8x16x16, 4 row blocks x 4 tiles", mm_bf16_xmx<4>, false, 0}};
// Q4_K, Q5_K: the configurations up to "expert 1x4 x1" (same indices as the other types; the defaults are among them)
#define MM_QUANT_VARIANTS_K(T) MMR(T, 1, 4, 8, 1), MMR(T, 2, 2, 4, 2), MMU(T, 2, 2, 4, 2, 4), MMR(T, 2, 4, 4, 1), MMR(T, 4, 2, 4, 1), \
    MMF(T, 1, 4, 4, 2), MMF(T, 1, 4, 16, 1), MMFP(T, 1, 4, 4, 16, 1), MMFP(T, 1, 4, 2, 16, 1), MMFK(T, 1, 4, 4, 16, 1), MMF(T, 2, 2, 4, 2), MMF(T, 2, 4, 4, 1), \
    MMFK(T, 1, 4, 4, 8, 1), MMFK(T, 1, 4, 4, 4, 1), MMFK(T, 1, 4, 2, 16, 1), MMFR(T, 1, 4, 4, 16, 1), MMN(T, 1)
const MmVariant mv_q4_k[] = {MM_QUANT_VARIANTS_K(T_Q4_K)};
const MmVariant mv_q5_k[] = {MM_QUANT_VARIANTS_K(T_Q5_K)};
// Q4.12k-b1 (hook 5): the low-bit IQ types take the Q4_K / Q5_K configurations (same indices, so MM_PRE_DEF, MM_FUSED_DEF and MM_FUSED_EXPERT_DEF mean the same); checked on the GPU in Q4.12k-b2 (the engine's prompt path takes the format-generic kernel instead)
const MmVariant mv_iq3_xxs[] = {MM_QUANT_VARIANTS_K(T_IQ3_XXS)};
const MmVariant mv_iq2_xxs[] = {MM_QUANT_VARIANTS_K(T_IQ2_XXS)};
const MmVariant mv_iq2_xs[] = {MM_QUANT_VARIANTS_K(T_IQ2_XS)};
const MmVariant mv_iq2_s[] = {MM_QUANT_VARIANTS_K(T_IQ2_S)};
const MmVariant mv_iq1_m[] = {MM_QUANT_VARIANTS_K(T_IQ1_M)};
const MmVariant mv_iq1_s[] = {MM_QUANT_VARIANTS_K(T_IQ1_S)};
const MmVariant mv_mxfp4[] = {MM_QUANT_VARIANTS_K(T_MXFP4)};
// Defaults (index into the tables above): the "pre" kernel for large batches, the "fused" one for small ones. The table's first
// five entries are "pre", the last three "fused" for every quantized type.
constexpr int MM_PRE_DEF = 1, MM_FUSED_DEF = 5, MM_FUSED_EXPERT_DEF = 16, MM_DEF_F32 = 0;
constexpr int MM_PRE_4x2 = 4, MM_FUSED_WIDE = 13; // "pre 4x2 wg4x1" and "fused 1x4 kb4 wg4x1 prefetch rowwise": Q8_0 on the hyper-connection shapes (mm_pick)

const MmVariant *mm_table(uint32_t type, int *n, int *def) {
    switch (type) {
        case T_IQ3_S_P: *n = sizeof mv_iq3_s_p / sizeof *mv_iq3_s_p; *def = MM_PRE_DEF; return mv_iq3_s_p;
        case T_F32: *n = sizeof mv_f32b / sizeof *mv_f32b; *def = MM_DEF_F32; return mv_f32b;
        case T_Q8_0: *n = sizeof mv_q8_0 / sizeof *mv_q8_0; *def = MM_PRE_DEF; return mv_q8_0;
        case T_IQ3_S: *n = sizeof mv_iq3_s / sizeof *mv_iq3_s; *def = MM_PRE_DEF; return mv_iq3_s;
        case T_IQ4_XS: *n = sizeof mv_iq4_xs / sizeof *mv_iq4_xs; *def = MM_PRE_DEF; return mv_iq4_xs;
        case T_Q6_K: *n = sizeof mv_q6_k / sizeof *mv_q6_k; *def = MM_PRE_DEF; return mv_q6_k;
        case T_Q4_K: *n = sizeof mv_q4_k / sizeof *mv_q4_k; *def = MM_PRE_DEF; return mv_q4_k;
        case T_Q5_K: *n = sizeof mv_q5_k / sizeof *mv_q5_k; *def = MM_PRE_DEF; return mv_q5_k;
        case T_IQ3_XXS: *n = sizeof mv_iq3_xxs / sizeof *mv_iq3_xxs; *def = MM_PRE_DEF; return mv_iq3_xxs;
        case T_IQ2_XXS: *n = sizeof mv_iq2_xxs / sizeof *mv_iq2_xxs; *def = MM_PRE_DEF; return mv_iq2_xxs;
        case T_IQ2_XS: *n = sizeof mv_iq2_xs / sizeof *mv_iq2_xs; *def = MM_PRE_DEF; return mv_iq2_xs;
        case T_IQ2_S: *n = sizeof mv_iq2_s / sizeof *mv_iq2_s; *def = MM_PRE_DEF; return mv_iq2_s;
        case T_IQ1_M: *n = sizeof mv_iq1_m / sizeof *mv_iq1_m; *def = MM_PRE_DEF; return mv_iq1_m;
        case T_IQ1_S: *n = sizeof mv_iq1_s / sizeof *mv_iq1_s; *def = MM_PRE_DEF; return mv_iq1_s;
        case T_MXFP4: *n = sizeof mv_mxfp4 / sizeof *mv_mxfp4; *def = MM_PRE_DEF; return mv_mxfp4;
        case T_BF16: *n = sizeof mv_bf16b / sizeof *mv_bf16b; *def = MM_DEF_BF16; return mv_bf16b;
    }
    die("sycl kernels: no batch kernel for weight type %u", type);
}


// The configuration sk_mm and sk_mm_experts run. The decode pass of "pre" costs about as much as reading the weights, which
// "fused" avoids; "fused" decodes each weight again for every tile of SK_TILE members, so "pre" wins once a weight serves enough
// members (measured, results.md SYCL Y2). Dense: per type the least members for "pre". Routed experts: a layer has up to 256
// experts with a median of about 12 and a mean of 41 members each, and the decode pass of every present expert (the tiles' groups)
// is what "pre" would add to each call, so "fused" (the prefetching, row-wise, 16-sub-group configuration) is chosen unless a group
// averages SK_PRE_MEMBERS_EXPERTS members or more.
constexpr uint32_t SK_PRE_MEMBERS_EXPERTS = 256;
int mm_pick(uint32_t type, uint32_t members_per_matrix, size_t matrix_bytes, uint32_t n_rows, bool experts, uint32_t n_in = 0) {
    if (type == T_F32) return n_rows <= 8 ? 1 : MM_DEF_F32;
    if (type == T_BF16) return n_rows >= 8 ? MM_DEF_BF16 : 0; // the matrix-engine kernel needs 8 rows; the SIMT kernel (variant 0) takes the rest
    if (experts) return members_per_matrix >= SK_PRE_MEMBERS_EXPERTS ? MM_PRE_DEF : MM_FUSED_EXPERT_DEF;
    // Q4.12k-b2-b: the hyper-connection shapes of qwen4exp (the down: 260 rows of 8192; the up: 8192 rows of 256), for Q8_0 only, the one type both were measured faster on (Unsloth's Q6_K up
    // matrices ran 3x slower on the same pick): from 128 inputs the fused rowwise kernel below 768; the pre-decoded 4x2 kernel from 1024 for the down and from 768 for the up. Every other case
    // takes the table's choice below (docs/dev/sycl-kernels.md; check_mm_pick pins it per type).
    const bool hc_down = n_rows <= 512 && n_in >= 4096, hc_up = n_in != 0 && n_in <= 256 && n_rows >= 4096;
    if (type == T_Q8_0 && (hc_down || hc_up) && members_per_matrix >= 128) {
        if (members_per_matrix < 768) return MM_FUSED_WIDE;
        if (hc_up || members_per_matrix >= 1024) return MM_PRE_4x2;
    }
    uint32_t min_n = 64;
    if (type == T_Q8_0) min_n = matrix_bytes > (4u << 20) ? 384 : 128;
    return members_per_matrix >= min_n ? MM_PRE_DEF : MM_FUSED_DEF;
}

// What a row of the batch and routed-expert kernels must be a multiple of. Q6_K (210 bytes a block of 256) and IQ3_S (110) rows are only 2-byte aligned when they hold an
// odd number of blocks; their decoders use 16-bit loads and ldw2, which read at any even address. LOWIQ_TYPE decoders (qdecode.h) read bytes and all their block sizes are
// even (50..98 bytes), and MXFP4 blocks are 17 bytes (34 per pair, even for n_in % 64 == 0), so odd-block rows like n_in = 768 (3 * 256) are 2-byte aligned and safe.
// Every other quantized decoder loads 32-bit words from the row's start (planar IQ3_S too); their rows are word aligned for any n_in the kernels take.
inline size_t row_align(uint32_t type_in) { return type_in == T_Q6_K || type_in == T_IQ3_S || type_in == T_MXFP4 || LOWIQ_TYPE(type_in) ? 2 : 4; }

// Q4.10k-d hook K3: sk_mm_experts_pk makes the next mm_run take the packed inputs sk_ew_quant_pack wrote (g_pkstage) instead of packing q again; the stage must be exactly what this call reads.
bool g_pk_active = false;
bool pk_take(uint32_t type, MmArgs &a, uint32_t n_tiles, int nb) {
    if (!g_pk_active) return false;
    g_pk_active = false;
    SkPkStage &s = g_pkstage;
    if (!s.valid || nb != 1 || s.type != type || s.n_in != a.n_in || s.n_tiles != n_tiles || s.tiles != a.tiles || s.in_idx != a.in_idx)
        die("sycl kernels: sk_mm_experts_pk does not match the inputs sk_ew_quant_pack packed (type %u/%u, n_in %u/%u, tiles %u/%u)", type, s.type, a.n_in, s.n_in, n_tiles, s.n_tiles);
    a.bp = reinterpret_cast<const uint8_t *>(s.bp);
    a.dp = s.dp;
    a.xs = (type == T_Q4_K || type == T_Q5_K) ? s.xs : nullptr;
    return true;
}

// The launch guard over the arguments of one expert or dense matmul (before the pack and decode passes, which read them already).
void mm_guard(uint32_t type, const MmArgs &a, uint32_t n_tiles, bool packed) {
    if (n_tiles == 0) return;
    const bool flt = type == T_F32 || type == T_BF16;
    size_t in_rows = a.n, out_end = static_cast<size_t>(a.n) * a.y_stride;
    if (a.tiles) {
        sk_guard_table("table", reinterpret_cast<const void *const *>(a.table), a.tiles, static_cast<int>(n_tiles), a.row_bytes, a.n_rows);
        if (a.table2) sk_guard_table("table2", reinterpret_cast<const void *const *>(a.table2), a.tiles, static_cast<int>(n_tiles), a.row_bytes, a.n_rows);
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
    else if (flt) sk_guard("x", a.x, in_rows * a.n_in * 4);
    else {
        sk_guard("q", a.q, in_rows * a.n_in);
        sk_guard("d", a.d, in_rows * (a.n_in / (IN_Q80_TYPE(type) ? 32 : 256)) * 4);
    }
    sk_guard("y", a.y, out_end * 4);
    if (a.y2) sk_guard("y2", a.y2, (a.tiles ? out_end : static_cast<size_t>(a.n) * a.n_rows2) * 4);
}

void mm_run(uint32_t type_in, int v, MmArgs a, uint32_t n_tiles) {
    if (a.tiles) g_experts_last = SK_EXP_MM;
    const bool planar = (type_in & SK_PLANAR) != 0;
    if (planar && (type_in & ~SK_PLANAR) != T_IQ3_S) die("sycl kernels: SK_PLANAR is for IQ3_S only (type %u)", type_in & ~SK_PLANAR);
    if (planar && !a.tiles) die("sycl kernels: planar IQ3_S rows are for the routed-expert kernels");
    g_experts_planar = planar;
    const uint32_t type = type_in & ~SK_PLANAR;
    int n, def;
    const MmVariant *t = mm_table(type_in, &n, &def);
    if (v < 0 || v >= n) die("sycl kernels: batch kernel %d of %d", v, n);
    if (a.n_in % 64 != 0) die("sycl kernels: n_in %u is not a multiple of 64", a.n_in);
    if (n_tiles == 0) return;
    mm_guard(type, a, n_tiles, a.bp != nullptr && a.x == nullptr && a.q == nullptr);
    if (type == T_F32 || type == T_BF16) {
        if (reinterpret_cast<uintptr_t>(a.x) % 16 != 0 || a.row_bytes % 16 != 0) die("sycl kernels: f32 batch weights or inputs are not 16-byte aligned");
        if (type == T_BF16 && v != 0) {
            if (a.n_rows < 8) die("sycl kernels: the BF16 matrix-engine kernel needs 8 rows (%u)", a.n_rows);
            if (!a.bp) { // Q4.10k-d hook K3: a caller that packed the input once (sk_bf16_pack_stage) sets bp
                a.bp = static_cast<const uint8_t *>(scratch(g_bp, static_cast<size_t>(n_tiles) * 4 * a.n_in * 32));
                a.bp32 = const_cast<uint8_t *>(a.bp);
                pack_bf16(a, n_tiles);
            }
        }
    } else {
        if (a.row_bytes % row_align(type_in) != 0) die("sycl kernels: rows of %zu bytes are not %zu-byte aligned", a.row_bytes, row_align(type_in));
        const uint32_t subs = a.n_in / 32;
        const bool pre = t[v].pre;
        const int nb = pre && two_scale_type(type) ? 2 : 1;
        const bool prepacked = pk_take(type, a, n_tiles, nb); // Q4.10k-d hook K3: the fused silu+quant+pack made the packed inputs (sk_mm_experts_pk)
        if (!prepacked) a.bp = static_cast<const uint8_t *>(scratch(g_bp, static_cast<size_t>(n_tiles) * 4 * subs * 512 * nb));
        if (!prepacked) a.dp = static_cast<const float *>(scratch(g_dp, static_cast<size_t>(n_tiles) * 4 * subs * 16 * 4));
        a.grid = type == T_IQ3_S ? grid_dev() : LOWIQ_TYPE(type) ? lowiq_dev(Q()) : nullptr; // Q4.12k-b1 (hook 4)
        const bool has_min = type == T_Q4_K || type == T_Q5_K;
        if (!prepacked) a.xs = has_min ? static_cast<int *>(scratch(g_xs, static_cast<size_t>(n_tiles) * 4 * subs * 16 * 4)) : nullptr;
        static const bool nopack = getenv("SK_MM_NOPACK") != nullptr; // timing diagnostic: reuse the packed inputs of the last call
        if (!nopack && !prepacked) pack_inputs(type, a, n_tiles, nb);
        if (pre) {
            uint32_t groups = 1;
            if (a.tiles)
                for (uint32_t i = 0; i < n_tiles; i++) groups = std::max(groups, a.tiles[4 * i] + 1);
            const uint32_t rows_pad = pre_rows_pad(a.n_rows);
            if (static_cast<uint64_t>((a.n_rows + t[v].rr - 1) / t[v].rr) * t[v].rr > rows_pad)
                die("sycl kernels: configuration '%s' reads rows up to %u of %u decoded rows", t[v].name, (a.n_rows + t[v].rr - 1) / t[v].rr * t[v].rr, rows_pad);
            a.n_groups = groups;
            a.apre = static_cast<int8_t *>(scratch(g_ap, static_cast<size_t>(groups) * rows_pad * a.n_in));
            const size_t ns = static_cast<size_t>(groups) * (rows_pad / 8) * subs * 8;
            a.wdpre = static_cast<float *>(scratch(g_wd, ns * 4));
            a.lopre = IN_Q80_TYPE(type) ? nullptr : static_cast<int *>(scratch(g_lo, ns * 4));
            a.hipre = two_scale_type(type) ? static_cast<int *>(scratch(g_hi, ns * 4)) : nullptr;
            a.wmpre = has_min ? static_cast<float *>(scratch(g_wm, ns * 4)) : nullptr;
            switch (type) {
                case T_Q8_0: decode_weights<T_Q8_0>(a); break;
                case T_MXFP4: decode_weights<T_MXFP4>(a); break;
                case T_IQ3_S: if (planar) decode_weights<T_IQ3_S_P>(a); else decode_weights<T_IQ3_S>(a); break;
                case T_IQ4_XS: decode_weights<T_IQ4_XS>(a); break;
                case T_Q4_K: decode_weights<T_Q4_K>(a); break;
                case T_Q5_K: decode_weights<T_Q5_K>(a); break;
                case T_IQ3_XXS: decode_weights<T_IQ3_XXS>(a); break; // Q4.12k-b1 (hook 7)
                case T_IQ2_XXS: decode_weights<T_IQ2_XXS>(a); break;
                case T_IQ2_XS: decode_weights<T_IQ2_XS>(a); break;
                case T_IQ2_S: decode_weights<T_IQ2_S>(a); break;
                case T_IQ1_M: decode_weights<T_IQ1_M>(a); break;
                case T_IQ1_S: decode_weights<T_IQ1_S>(a); break;
                default: decode_weights<T_Q6_K>(a); break;
            }
        }
    }
    static const bool nokernel = getenv("SK_MM_NOKERNEL") != nullptr; // timing diagnostic: only the pack and decode passes
    if (!nokernel) t[v].fn(a, n_tiles);
}

} // namespace

extern "C" {

int sk_experts_last(void) { return g_experts_last; }
int sk_mm_experts_few(uint32_t type, const uint32_t *tiles, int n_tiles, int n_in) {
    MmArgs a = {};
    a.tiles = tiles;
    a.n_in = n_in;
    return mv_experts_pick(type, a, static_cast<uint32_t>(n_tiles)) != nullptr;
}
int sk_experts_planar_last(void) { return g_experts_planar; }

// Planar IQ3_S rows (sk_iq3s_repack): every 512 values (two 110-byte GGUF blocks, 220 bytes) become the streams qs (2 x 64 bytes), qh (2 x 8), signs (2 x 32),
// scales (2 x 4) and d (2 x 2), in that order and in block order (the GGUF block is d, qs[64], qh[8], signs[32], scales[4]). A chunk starts on a word, and the
// layout of a sub-block depends on its chunk only, not on the row length.
static void iq3s_permute(uint8_t *data, size_t rows, uint32_t n_in, bool pack) {
    if (n_in % 512 != 0) die("sycl kernels: planar IQ3_S rows need n_in %% 512 == 0 (%u)", n_in);
    const size_t nc = n_in / 512;
    uint8_t tmp[220];
    for (size_t c = 0; c < rows * nc; c++) {
        uint8_t *ch = data + c * 220;
        memcpy(tmp, ch, 220);
        for (size_t b = 0; b < 2; b++) {
            uint8_t *g = pack ? tmp + b * 110 : ch + b * 110; // the GGUF block: source when packing, destination when unpacking
            uint8_t *pl = pack ? ch : tmp;                    // the planar chunk: destination when packing, source when unpacking
            const struct { size_t gof, pof, n; } part[5] = {{0, 216 + 2 * b, 2}, {2, 64 * b, 64}, {66, 128 + 8 * b, 8}, {74, 144 + 32 * b, 32}, {106, 208 + 4 * b, 4}};
            for (const auto &pt : part) {
                if (pack) memcpy(pl + pt.pof, g + pt.gof, pt.n);
                else memcpy(g + pt.gof, pl + pt.pof, pt.n);
            }
        }
    }
}
void sk_iq3s_repack(uint8_t *data, size_t rows, uint32_t n_in) { iq3s_permute(data, rows, n_in, true); }
void sk_iq3s_unpack(uint8_t *data, size_t rows, uint32_t n_in) { iq3s_permute(data, rows, n_in, false); }
void sk_experts_allow_mv(int on) { g_experts_mv = on != 0; sk_xe2_experts_allow_mv(on); }

void sk_mm_reset_scratch(void) {
    Q().wait();
    sk_bf16_own_reset();
    sk_xe2_reset_scratch();
    for (Scratch *sc : {&g_bp, &g_dp, &g_ap, &g_wd, &g_lo, &g_hi, &g_xs, &g_wm}) {
        if (sc->p) sycl::free(sc->p, Q()), sk_guard_forget();
        *sc = Scratch();
    }
}

size_t sk_mm_scratch_bytes(void) {
    size_t total = sk_xe2_scratch_bytes();
    for (const Scratch *sc : {&g_bp, &g_dp, &g_ap, &g_wd, &g_lo, &g_hi, &g_xs, &g_wm}) total += sc->bytes;
    return total;
}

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
    sk_enter("sk_mm_variant");
    MmArgs a = {};
    a.w = static_cast<const uint8_t *>(w);
    a.x = x; a.q = q; a.d = d; a.y = y;
    a.row_bytes = row_bytes;
    a.n_in = n_in; a.n_rows = n_rows; a.n = n; a.y_stride = n_rows;
    mm_run(type, v, a, (static_cast<uint32_t>(n) + SK_TILE - 1) / SK_TILE);
}

void sk_mm_experts_variant(uint32_t type, int v, const void *const *table, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, const uint32_t *out_idx,
                           size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows, int y_stride) {
    sk_enter("sk_mm_experts_variant");
    MmArgs a = {};
    a.table = reinterpret_cast<const uint8_t *const *>(table);
    a.tiles = tiles; a.in_idx = in_idx; a.out_idx = out_idx;
    a.x = x; a.q = q; a.d = d; a.y = y;
    a.row_bytes = row_bytes;
    a.n_in = n_in; a.n_rows = n_rows; a.y_stride = y_stride;
    mm_run(type, v, a, static_cast<uint32_t>(n_tiles));
}

static void sk_mv_small(uint32_t type, const void *w, size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows, int n);

int sk_mm_bf16_last(void) { return g_bf16_last; }
int sk_mm_pick_dense(uint32_t type, int n, int n_in, int n_rows) {
    return mm_pick(type, static_cast<uint32_t>(n), gguf_row_bytes(type, n_in) * static_cast<size_t>(n_rows), static_cast<uint32_t>(n_rows), false, static_cast<uint32_t>(n_in));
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
        sk_mv_small(type, w, row_bytes, x, q, d, y, n_in, n_rows, n);
        return;
    }
    const int v = mm_pick(type, static_cast<uint32_t>(n), row_bytes * static_cast<size_t>(n_rows), static_cast<uint32_t>(n_rows), false, static_cast<uint32_t>(n_in));
    // KO-BF16: sluice's own kernels for the large BF16 products (from SK_MM_MIN_N inputs with the 8 rows of the matrix-engine kernel: mm_pick gives the SIMT kernel, variant 0, under 8 rows;
    // kernels_bf16.cpp); the default since KO-BF16-SWITCH W1, off with SLUICE_BF16_OWN=0 (then the in-house kernel, below)
    if (type == T_BF16 && v != 0 && sk_bf16_own_on()) {
        g_bf16_last = SK_MMPATH_OWN;
        sk_guard("w", w, row_bytes * static_cast<size_t>(n_rows));
        // "x" is guarded once, by sk_bf16_pack_into or, for E5, sk_bf16_round_into (kernels_pack.cpp): every sk_bf16_own_variant call runs one of the two.
        sk_guard("y", y, static_cast<size_t>(n) * n_rows * 4);
        sk_bf16_own_variant(sk_bf16_own_pick(n_rows, n_in), w, row_bytes, x, y, n_in, n_rows, n);
        return;
    }
    if (type == T_BF16) g_bf16_last = v == 0 ? SK_MMPATH_SIMT : SK_MMPATH_XMX;
    sk_mm_variant(type, v, w, row_bytes, x, q, d, y, n_in, n_rows, n);
}

// Launches the few-member kernel when the arguments allow it (tiles of at most SK_EXP_MV_MEMBERS members): returns true.
static bool experts_mv(uint32_t type, MmArgs a, uint32_t n_tiles) {
    const ExpFn f = mv_experts_pick(type, a, n_tiles);
    if (!f) return false;
    if (a.row_bytes % row_align(type) != 0) die("sycl kernels: rows of %zu bytes are not %zu-byte aligned", a.row_bytes, row_align(type));
    a.grid = (type & ~SK_PLANAR) == T_IQ3_S ? grid_dev() : LOWIQ_TYPE(type) ? lowiq_dev(Q()) : nullptr; // Q4.12k-b1 (hook 4)
    g_experts_last = SK_EXP_MV;
    g_experts_planar = (type & SK_PLANAR) != 0;
    mm_guard(type & ~SK_PLANAR, a, n_tiles, false);
    if (a.grid) sk_guard("grid", a.grid, 1);
    f(a, n_tiles);
    return true;
}

// Q4.10k-d hook K4 (moved out of sk_mm_experts unchanged so that sk_ew_quant_pack makes the same choice): the configuration of the matrix-engine expert product.
// The table must hold the groups the tiles use (group g = table[g]); groups = highest group + 1. "pre" decodes every group
// 0..groups - 1, so it is only picked when each of them has a tile (the handoff's table is compact: present experts only).
static int experts_pick(uint32_t type, const uint32_t *tiles, int n_tiles, size_t row_bytes, int n_rows) {
    uint32_t members = 0, groups = 1;
    for (int i = 0; i < n_tiles; i++) {
        members += tiles[4 * i + 2];
        groups = std::max(groups, tiles[4 * i] + 1);
    }
    std::vector<char> used(groups, 0);
    for (int i = 0; i < n_tiles; i++) used[tiles[4 * i]] = 1;
    const bool compact = static_cast<uint32_t>(std::count(used.begin(), used.end(), 1)) == groups;
    int v = mm_pick(type, members / groups, row_bytes * static_cast<size_t>(n_rows), static_cast<uint32_t>(n_rows), true);
    if (!compact && type != T_F32 && type != T_BF16 && v == MM_PRE_DEF) v = MM_FUSED_EXPERT_DEF;
    return v;
}

void sk_mm_experts(uint32_t type, const void *const *table, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, const uint32_t *out_idx,
                   size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows, int y_stride) {
    sk_enter("sk_mm_experts");
    if (gguf_is_xe2(type & ~SK_PLANAR)) {
        sk_xe2_mm_experts(type & ~SK_PLANAR, table, tiles, n_tiles, in_idx, out_idx, q, d, y, n_in, n_rows, y_stride);
        g_experts_last = sk_xe2_experts_last();
        return;
    }
    const uint32_t type_full = type;
    type &= ~SK_PLANAR;
    {
        MmArgs a = {};
        a.table = reinterpret_cast<const uint8_t *const *>(table);
        a.tiles = tiles; a.in_idx = in_idx; a.out_idx = out_idx;
        a.x = x; a.q = q; a.d = d; a.y = y;
        a.row_bytes = row_bytes;
        a.n_in = n_in; a.n_rows = n_rows; a.y_stride = y_stride;
        if (experts_mv(type_full, a, static_cast<uint32_t>(n_tiles))) return;
    }
    sk_mm_experts_variant(type_full, experts_pick(type, tiles, n_tiles, row_bytes, n_rows), table, tiles, n_tiles, in_idx, out_idx, row_bytes, x, q, d, y, n_in, n_rows, y_stride);
}

void sk_mm_experts2(uint32_t type_a, uint32_t type_b, const void *const *table_a, const void *const *table_b, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx,
                    const uint32_t *out_idx, size_t row_bytes_a, size_t row_bytes_b, const float *x, const int8_t *q, const float *d, float *y_a, float *y_b, int n_in, int n_rows, int y_stride) {
    sk_enter("sk_mm_experts2");
    if (gguf_is_xe2(type_a & ~SK_PLANAR) || gguf_is_xe2(type_b & ~SK_PLANAR)) {
        sk_xe2_mm_experts2(type_a & ~SK_PLANAR, type_b & ~SK_PLANAR, table_a, table_b, tiles, n_tiles, in_idx, out_idx, q, d, y_a, y_b, n_in, n_rows, y_stride);
        g_experts_last = sk_xe2_experts_last();
        return;
    }
    const uint32_t full_a = type_a, full_b = type_b;
    if ((full_a & SK_PLANAR) != (full_b & SK_PLANAR)) die("sycl kernels: gate and up must both be planar or both not");
    type_a &= ~SK_PLANAR;
    type_b &= ~SK_PLANAR;
    uint32_t members = 0, groups = 1;
    for (int i = 0; i < n_tiles; i++) {
        members += tiles[4 * i + 2];
        groups = std::max(groups, tiles[4 * i] + 1);
    }
    if (type_a == type_b && row_bytes_a == row_bytes_b) { // gate and up of the few-member kernel: one launch
        MmArgs a = {};
        a.table = reinterpret_cast<const uint8_t *const *>(table_a);
        a.table2 = reinterpret_cast<const uint8_t *const *>(table_b);
        a.tiles = tiles; a.in_idx = in_idx; a.out_idx = out_idx;
        a.x = x; a.q = q; a.d = d; a.y = y_a; a.y2 = y_b;
        a.row_bytes = row_bytes_a;
        a.n_in = n_in; a.n_rows = n_rows; a.y_stride = y_stride;
        if (experts_mv(full_a, a, static_cast<uint32_t>(n_tiles))) return;
    }
    const int v = mm_pick(type_a, members / groups, row_bytes_a * static_cast<size_t>(n_rows), static_cast<uint32_t>(n_rows), true);
    // two launches unless both tables are one type and row size and the fused-expert kernel is the pick (not the decoded-weights design or F32)
    if (type_a != type_b || row_bytes_a != row_bytes_b || type_a == T_F32 || v != MM_FUSED_EXPERT_DEF) {
        sk_mm_experts(full_a, table_a, tiles, n_tiles, in_idx, out_idx, row_bytes_a, x, q, d, y_a, n_in, n_rows, y_stride);
        sk_mm_experts(full_b, table_b, tiles, n_tiles, in_idx, out_idx, row_bytes_b, x, q, d, y_b, n_in, n_rows, y_stride);
        return;
    }
    MmArgs a = {};
    a.table = reinterpret_cast<const uint8_t *const *>(table_a);
    a.table2 = reinterpret_cast<const uint8_t *const *>(table_b);
    a.tiles = tiles; a.in_idx = in_idx; a.out_idx = out_idx;
    a.x = x; a.q = q; a.d = d; a.y = y_a; a.y2 = y_b;
    a.row_bytes = row_bytes_a;
    a.n_in = n_in; a.n_rows = n_rows; a.y_stride = y_stride;
    mm_run(full_a, v, a, static_cast<uint32_t>(n_tiles));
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

// The launch guard of the matrix-vector and few-input products: n inputs of n_in values, n rows of outputs.
static void mv_guard(uint32_t type, const void *w, size_t row_bytes, const float *x, const int8_t *q, const float *d, const float *y, int n_in, int n_rows, int n) {
    const size_t in = static_cast<size_t>(n) * n_in;
    sk_guard("w", w, row_bytes * static_cast<size_t>(n_rows));
    if (type == T_F32 || type == T_BF16) sk_guard("x", x, in * 4);
    else {
        sk_guard("q", q, in);
        sk_guard("d", d, in / (IN_Q80_TYPE(type) ? 32 : 256) * 4);
    }
    sk_guard("y", y, static_cast<size_t>(n) * n_rows * 4);
}

void sk_mv_variant(uint32_t type, int v, const void *w, size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows) {
    sk_enter("sk_mv_variant");
    int n, def;
    const Variant *t = table(type, &n, &def);
    if (v < 0 || v >= n) die("sycl kernels: layout %d of %d", v, n);
    const uint8_t *wp = static_cast<const uint8_t *>(w);
    if (n_in % 64 != 0) die("sycl kernels: n_in %d is not a multiple of 64", n_in);
    if (reinterpret_cast<uintptr_t>(wp) % 4 != 0 || row_bytes % 2 != 0) die("sycl kernels: weights are not word aligned");
    if ((type == T_F32 || type == T_BF16) && (reinterpret_cast<uintptr_t>(wp) % 16 != 0 || row_bytes % 16 != 0 || reinterpret_cast<uintptr_t>(x) % 16 != 0))
        die("sycl kernels: f32 weights or input are not 16-byte aligned");
    MvArgs a = {wp, row_bytes, x, q, d, y, n_in, n_rows, type == T_IQ3_S ? grid_dev() : LOWIQ_TYPE(type) ? lowiq_dev(Q()) : nullptr};
    mv_guard(type, wp, row_bytes, x, q, d, y, n_in, n_rows, 1);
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

#ifndef MVN_F32_R
#define MVN_F32_R 2
#endif
#ifndef MVN_F32_N
#define MVN_F32_N 2
#endif
#ifndef MVN_BF16_R
#define MVN_BF16_R 1 // rows a sub-group takes in the BF16 multi-input kernel (the result does not depend on it: the summation order is fixed by the lane mapping)
#endif
#ifndef MVN_ROWS
#define MVN_ROWS 4
#endif
// n inputs (1 < n < SK_MM_MIN_N) with sk_mv's default layout and summation order (see mvn_quant). Inputs and outputs as sk_mm.
static void sk_mv_small(uint32_t type, const void *w, size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows, int n) {
    const uint8_t *wp = static_cast<const uint8_t *>(w);
    if (n_in % 64 != 0) die("sycl kernels: n_in %d is not a multiple of 64", n_in);
    if (reinterpret_cast<uintptr_t>(wp) % 4 != 0 || row_bytes % 2 != 0) die("sycl kernels: weights are not word aligned");
    if ((type == T_F32 || type == T_BF16) && (reinterpret_cast<uintptr_t>(wp) % 16 != 0 || row_bytes % 16 != 0 || reinterpret_cast<uintptr_t>(x) % 16 != 0))
        die("sycl kernels: f32 weights or input are not 16-byte aligned");
    MvnArgs a = {wp, row_bytes, x, q, d, y, n_in, n_rows, n, 0, type == T_IQ3_S ? grid_dev() : LOWIQ_TYPE(type) ? lowiq_dev(Q()) : nullptr};
    mv_guard(type, wp, row_bytes, x, q, d, y, n_in, n_rows, n);
    // The lane mapping of the defaults of table() (Q8_0 and IQ3_S sg32, IQ4_XS, Q6_K, Q4_K, Q5_K and low-bit IQ sg16, F32 "A" sg16) fixes each row's summation order; the rows a
    // sub-group takes do not, so the quantized types take MVN_ROWS rows (the inputs are loaded once for all of them) where sk_mv takes 1 (Q8_0, IQ3_S, Q6_K).
    switch (type) {
        case T_Q8_0: a.slice = mvn_slice(n, (n_rows + 7) / 8, 2); mvn_quant<T_Q8_0, 4, 32, 2, 2>(a); break;
        case T_MXFP4: a.slice = mvn_slice(n, (n_rows + 7) / 8, 2); mvn_quant<T_MXFP4, 4, 32, 2, 2>(a); break;
        case T_IQ3_S: { // no dense IQ3_S matrix in the model (its routed experts take sk_mm_experts); the multi-input kernel spills at SIMD32, so each input runs sk_mv
            for (int t = 0; t < n; t++) sk_mv(type, w, row_bytes, nullptr, q + static_cast<size_t>(t) * n_in, d + static_cast<size_t>(t) * (n_in / 256), y + static_cast<size_t>(t) * n_rows, n_in, n_rows);
            break;
        }
        case T_IQ4_XS: a.slice = mvn_slice(n, (n_rows + 15) / 16, 4); mvn_quant<T_IQ4_XS, 4, 16, 4, 4>(a); break;
        case T_Q6_K: a.slice = mvn_slice(n, (n_rows + 15) / 16, 4); mvn_quant<T_Q6_K, MVN_ROWS, 16, 4, 4>(a); break;
        case T_F32: a.slice = mvn_slice(n, (n_rows + 4 * MVN_F32_R - 1) / (4 * MVN_F32_R), MVN_F32_N); mvn_f32_a<MVN_F32_R, 16, 4, MVN_F32_N>(a); break;
        case T_BF16: a.slice = mvn_slice(n, (n_rows + 4 * MVN_BF16_R - 1) / (4 * MVN_BF16_R), MVN_F32_N); mvn_f32_a<MVN_BF16_R, 16, 4, MVN_F32_N, true>(a); break;
        case T_Q4_K: a.slice = mvn_slice(n, (n_rows + 15) / 16, 4); mvn_quant<T_Q4_K, 4, 16, 4, 4>(a); break;
        case T_Q5_K: a.slice = mvn_slice(n, (n_rows + 15) / 16, 4); mvn_quant<T_Q5_K, 4, 16, 4, 4>(a); break;
        case T_IQ3_XXS: a.slice = mvn_slice(n, (n_rows + 15) / 16, 2); mvn_quant<T_IQ3_XXS, 4, 16, 4, 2>(a); break;
        case T_IQ2_XXS: a.slice = mvn_slice(n, (n_rows + 15) / 16, 2); mvn_quant<T_IQ2_XXS, 4, 16, 4, 2>(a); break;
        case T_IQ2_XS: a.slice = mvn_slice(n, (n_rows + 15) / 16, 2); mvn_quant<T_IQ2_XS, 4, 16, 4, 2>(a); break;
        case T_IQ2_S: a.slice = mvn_slice(n, (n_rows + 15) / 16, 2); mvn_quant<T_IQ2_S, 4, 16, 4, 2>(a); break;
        case T_IQ1_M: a.slice = mvn_slice(n, (n_rows + 15) / 16, 2); mvn_quant<T_IQ1_M, 4, 16, 4, 2>(a); break;
        case T_IQ1_S: a.slice = mvn_slice(n, (n_rows + 15) / 16, 2); mvn_quant<T_IQ1_S, 4, 16, 4, 2>(a); break;
        default: die("sycl kernels: no matrix kernel for weight type %u", type);
    }
}

void sk_wait(void) {
    try {
        Q().wait_and_throw();
    } catch (const sycl::exception &e) {
        sk_fail(e.what(), "");
    }
    sk_check_async();
}

// Q8_K: one sub-group per 256-value block. Lane i takes values i, i + 16, ...; the value of largest magnitude
// (the lowest index on ties, as the CPU's strict > scan) is found with a butterfly exchange of (magnitude, index).
void sk_quant_q8_k(const float *x, int8_t *q, float *d, int n) {
    sk_enter("sk_quant_q8_k");
    if (n > 0) sk_guard("x", x, static_cast<size_t>(n) * 4), sk_guard("q", q, n), sk_guard("d", d, n / 256 * 4);
    if (n % 256 != 0) die("sycl kernels: quant_q8_k of %d values", n);
    constexpr int SPW = 4;
    const uint32_t nb = static_cast<uint32_t>(n) / 256;
    const size_t groups = (nb + SPW - 1) / SPW;
    Q().parallel_for(sycl::nd_range<1>(groups * SPW * 16, SPW * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const uint32_t blk = static_cast<uint32_t>(it.get_group(0)) * SPW + sg.get_group_linear_id();
        if (blk >= nb) return;
        const float *xb = x + static_cast<size_t>(blk) * 256;
        int8_t *qb = q + static_cast<size_t>(blk) * 256;
        float amax = 0.0f;
        uint32_t idx = 0;
        for (uint32_t i = 0; i < 16; i++) {
            const float ax = sycl::fabs(xb[lane + 16 * i]);
            if (ax > amax) { amax = ax; idx = lane + 16 * i; }
        }
        for (uint32_t m = 8; m >= 1; m >>= 1) {
            const float oa = sycl::permute_group_by_xor(sg, amax, m);
            const uint32_t oi = sycl::permute_group_by_xor(sg, idx, m);
            if (oa > amax || (oa == amax && oi < idx)) { amax = oa; idx = oi; }
        }
        if (amax == 0.0f) {
            for (uint32_t i = 0; i < 16; i++) qb[lane + 16 * i] = 0;
            if (lane == 0) d[blk] = 0.0f;
            return;
        }
        const float iscale = -127.0f / xb[idx];
        for (uint32_t i = 0; i < 16; i++) {
            const int v = static_cast<int>(sycl::rint(iscale * xb[lane + 16 * i]));
            qb[lane + 16 * i] = static_cast<int8_t>(v < 127 ? v : 127);
        }
        if (lane == 0) d[blk] = 1.0f / iscale;
    });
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

} // extern "C"

sycl::queue &sk_queue() { return Q(); }

// ---- Q4.10k-d hooks K5: the packed-input API of sycl_pack.h that needs this file's private kernels ------------------------------------------------------------------------
extern "C" {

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
    mm_guard(T_BF16, a, (static_cast<uint32_t>(n) + SK_TILE - 1) / SK_TILE, true);
    mm_bf16_xmx<2, true>(a, (static_cast<uint32_t>(n) + SK_TILE - 1) / SK_TILE); // MM_DEF_BF16 = 2 row blocks
}

int sk_ew_quant_pack(uint32_t type_full, const float *gate, const float *up, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, int8_t *q, float *d, int n_in, size_t row_bytes, int n_rows,
                     size_t rows) {
    sk_enter("sk_ew_quant_pack");
    g_pkstage.valid = false;
    const uint32_t type = type_full & ~SK_PLANAR;
    bool pack = tiles && in_idx && n_tiles > 0 && n_in % 256 == 0 && type != T_F32 && type != T_BF16 && !LOWIQ_TYPE(type) && !IN_Q80_TYPE(type);
    if (pack) {
        MmArgs a = {};
        a.tiles = tiles; a.in_idx = in_idx; a.n_in = n_in;
        if (mv_experts_pick(type_full, a, static_cast<uint32_t>(n_tiles))) pack = false; // the few-member kernels read q and d directly
    }
    int nbt = 0, def = 0;
    const MmVariant *t = pack ? mm_table(type_full, &nbt, &def) : nullptr;
    if (pack) {
        const int v = experts_pick(type, tiles, n_tiles, row_bytes, n_rows);
        if (t[v].pre && two_scale_type(type)) pack = false; // two operands a block (nb 2): the unfused chain
    }
    if (!pack) {
        sk_ew_quant(1, type, gate, up, q, d, rows * static_cast<size_t>(n_in), 1);
        return 0;
    }
    const size_t subs = static_cast<size_t>(n_in) / 32, nt = static_cast<size_t>(n_tiles);
    const bool has_min = type == T_Q4_K || type == T_Q5_K;
    {
        const size_t values = rows * static_cast<size_t>(n_in);
        sk_guard("gate", gate, values * 4);
        sk_guard("up", up, values * 4);
        sk_guard("q", q, values);
        sk_guard("d", d, values / 256 * 4);
        sk_guard("tiles", tiles, nt * 16);
        sk_guard("in_idx", in_idx, 4);
    }
    sk_pk_reserve(g_pkstage, nt * 4 * subs * 512, nt * 4 * subs * 16 * 4, has_min ? nt * 4 * subs * 16 * 4 : 0);
    sk_ew_quant_pack_launch(type, gate, up, q, d, static_cast<uint32_t>(n_in), tiles, static_cast<uint32_t>(n_tiles), in_idx, g_pkstage.bp, g_pkstage.dp, has_min ? g_pkstage.xs : nullptr);
    SkPkStage &s = g_pkstage;
    s.valid = true; s.type = type; s.n_in = static_cast<uint32_t>(n_in); s.n_tiles = static_cast<uint32_t>(n_tiles); s.tiles = tiles; s.in_idx = in_idx;
    return 1;
}

void sk_mm_experts_pk(uint32_t type, const void *const *table, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, const uint32_t *out_idx, size_t row_bytes, const int8_t *q, const float *d,
                      float *y, int n_in, int n_rows, int y_stride) {
    sk_enter("sk_mm_experts_pk");
    if (!g_pkstage.valid) die("sycl kernels: sk_mm_experts_pk without a sk_ew_quant_pack that made the packed form");
    g_pk_active = true;
    sk_mm_experts(type, table, tiles, n_tiles, in_idx, out_idx, row_bytes, nullptr, q, d, y, n_in, n_rows, y_stride);
    g_pk_active = false;
    g_pkstage.valid = false;
}

const void *sk_test_pack_scratch(int which, size_t *bytes) {
    const Scratch &s = which == 0 ? g_bp : which == 1 ? g_dp : g_xs;
    if (bytes) *bytes = s.bytes;
    return s.p;
}

} // extern "C"
