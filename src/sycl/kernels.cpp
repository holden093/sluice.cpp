// SYCL kernels (Y1). See sycl_kernels.h. The math follows src/quant.c (quantization) and the CPU quant_dot_*
// functions per 32-value sub-block, as src/shaders/mm.comp does: an exact integer dot product of 32 values, scaled by
// the weight's and the input's block scales; only the order of float additions differs from the CPU.
//
// Compiled with -foffload-fp32-prec-div -foffload-fp32-prec-sqrt (CMakeLists.txt): the quantization scales use float
// division, which must equal the CPU's bit for bit.
#include "sycl_kernels.h"
#include "sycl_dev.hpp"
#include "sycl_mem.h"

#include <sycl/ext/oneapi/dot_product.hpp>

extern "C" {
#include "gguf.h"
#include "tables.h"
#include "util.h"
}

namespace {

// Kernels run on their own in-order queue of the same device and context as the memory layer's, so successive
// kernels run in order without events.
sycl::queue &Q() {
    static sycl::queue *q = nullptr;
    if (!q) {
        sycl::queue &base = sy_queue();
        q = new sycl::queue(base.get_context(), base.get_device(), sycl::property_list{sycl::property::queue::in_order()});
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
// The 32-bit word at an even byte offset a (the row is word aligned).
inline uint32_t ldw2(const uint8_t *a) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(a);
    const uint32_t *p = reinterpret_cast<const uint32_t *>(u & ~static_cast<uintptr_t>(3));
    return (u & 2) != 0 ? (p[0] >> 16) | (p[1] << 16) : p[0];
}
inline int dot4(uint32_t a, uint32_t b) { return sycl::ext::oneapi::dot_acc(static_cast<int32_t>(a), static_cast<int32_t>(b), 0); }

// kvalues_iq4nl as bytes: -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113.
inline uint32_t kbyte(uint32_t q) {
    constexpr uint32_t kv[4] = {0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u};
    return (kv[q >> 2] >> (8 * (q & 3u))) & 255u;
}

// One sub-block of a weight row: 32 int8 values packed in w, integer scales for the first and second 16 values,
// and the block's float scale.
struct Sub { uint32_t w[8]; int lo, hi; float d; };

template <uint32_t T> inline Sub decode(const uint8_t *row, uint32_t sb, const uint32_t *grid) {
    Sub r;
    if constexpr (T == T_Q8_0) {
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
    constexpr uint32_t xblk = T == T_Q8_0 ? 32 : 256;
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
            for (int r = 0; r < R; r++) {
                if (row0 + r >= n_rows) continue;
                const Sub s = decode<T>(w + static_cast<size_t>(row0 + r) * row_bytes, sb, grid);
                int lo = 0, hi = 0;
                for (int k = 0; k < 4; k++) lo += dot4(s.w[k], xw[k]);
                for (int k = 4; k < 8; k++) hi += dot4(s.w[k], xw[k]);
                acc[r] += (s.d * dx) * static_cast<float>(lo * s.lo + hi * s.hi);
            }
        }
        for (int r = 0; r < R; r++) {
            const float v = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
            if (lane == 0 && row0 + r < n_rows) y[row0 + r] = v;
        }
    });
}

// F32 weights on float input. Layout A: lane i handles 32-value sub-blocks i, i + SGS, ... (8 float4 loads each), as
// mm.comp does. Layout B: consecutive lanes read consecutive float4s of the row (coalesced).
template <int R, int SGS, int SPW> void mv_f32_a(const MvArgs &a) {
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
            for (int k = 0; k < 8; k++) xv[k] = X[k];
            for (int r = 0; r < R; r++) {
                if (row0 + r >= n_rows) continue;
                const sycl::float4 *W = reinterpret_cast<const sycl::float4 *>(w + static_cast<size_t>(row0 + r) * row_bytes) + static_cast<size_t>(sb) * 8;
                float s = 0.0f;
                for (int k = 0; k < 8; k++) s += sycl::dot(W[k], xv[k]);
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

struct Variant { const char *name; MvFn fn; };

#define QUANT_VARIANTS(T) \
    {"r1 sg16", mv_quant<T, 1, 16, 4>}, {"r2 sg16", mv_quant<T, 2, 16, 4>}, {"r4 sg16", mv_quant<T, 4, 16, 4>}, \
    {"r1 sg32", mv_quant<T, 1, 32, 2>}, {"r2 sg32", mv_quant<T, 2, 32, 2>}
const Variant v_q8_0[] = {QUANT_VARIANTS(T_Q8_0)};
const Variant v_iq3_s[] = {QUANT_VARIANTS(T_IQ3_S)};
const Variant v_iq4_xs[] = {QUANT_VARIANTS(T_IQ4_XS)};
const Variant v_q6_k[] = {QUANT_VARIANTS(T_Q6_K)};
const Variant v_f32[] = {
    {"A r1 sg16", mv_f32_a<1, 16, 4>}, {"A r2 sg16", mv_f32_a<2, 16, 4>}, {"A r4 sg16", mv_f32_a<4, 16, 4>},
    {"B r1 sg16", mv_f32_b<1, 16, 4>}, {"B r2 sg16", mv_f32_b<2, 16, 4>}, {"B r4 sg16", mv_f32_b<4, 16, 4>},
    {"B r1 sg32", mv_f32_b<1, 32, 2>}, {"B r2 sg32", mv_f32_b<2, 32, 2>},
};

// Default layout per type (index into the table), the fastest measured (results.md, SYCL Y1).
constexpr int DEF_Q8_0 = 3, DEF_IQ3_S = 3, DEF_IQ4_XS = 2, DEF_Q6_K = 0, DEF_F32 = 1;

const Variant *table(uint32_t type, int *n, int *def) {
    switch (type) {
        case T_F32: *n = sizeof v_f32 / sizeof *v_f32; *def = DEF_F32; return v_f32;
        case T_Q8_0: *n = sizeof v_q8_0 / sizeof *v_q8_0; *def = DEF_Q8_0; return v_q8_0;
        case T_IQ3_S: *n = sizeof v_iq3_s / sizeof *v_iq3_s; *def = DEF_IQ3_S; return v_iq3_s;
        case T_IQ4_XS: *n = sizeof v_iq4_xs / sizeof *v_iq4_xs; *def = DEF_IQ4_XS; return v_iq4_xs;
        case T_Q6_K: *n = sizeof v_q6_k / sizeof *v_q6_k; *def = DEF_Q6_K; return v_q6_k;
    }
    die("sycl kernels: no matrix kernel for weight type %u", type);
}

} // namespace

extern "C" {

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
    int n, def;
    const Variant *t = table(type, &n, &def);
    if (v < 0 || v >= n) die("sycl kernels: layout %d of %d", v, n);
    const uint8_t *wp = static_cast<const uint8_t *>(w);
    if (n_in % 64 != 0) die("sycl kernels: n_in %d is not a multiple of 64", n_in);
    if (reinterpret_cast<uintptr_t>(wp) % 4 != 0 || row_bytes % 2 != 0) die("sycl kernels: weights are not word aligned");
    if (type == T_F32 && (reinterpret_cast<uintptr_t>(wp) % 16 != 0 || row_bytes % 16 != 0 || reinterpret_cast<uintptr_t>(x) % 16 != 0))
        die("sycl kernels: f32 weights or input are not 16-byte aligned");
    MvArgs a = {wp, row_bytes, x, q, d, y, n_in, n_rows, type == T_IQ3_S ? grid_dev() : nullptr};
    t[v].fn(a);
}

void sk_mv(uint32_t type, const void *w, size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows) {
    sk_mv_variant(type, sk_mv_default(type), w, row_bytes, x, q, d, y, n_in, n_rows);
}

void sk_wait(void) {
    try {
        Q().wait_and_throw();
    } catch (const sycl::exception &e) {
        die("sycl kernel failed: %s", e.what());
    }
}

// Q8_K: one sub-group per 256-value block. Lane i takes values i, i + 16, ...; the value of largest magnitude
// (the lowest index on ties, as the CPU's strict > scan) is found with a butterfly exchange of (magnitude, index).
void sk_quant_q8_k(const float *x, int8_t *q, float *d, int n) {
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
    Q().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> i) {
        div[i] = a[i] / b[i];
        sq[i] = sycl::sqrt(a[i]);
        rcp127[i] = 127.0f / b[i];
        d127[i] = a[i] / 127.0f;
    });
}

} // extern "C"
