// Q4.10k-d-draft: the BF16 input packed once, coalesced (sycl_pack.h). The layout and the bits are those of pack_bf16 (kernels.cpp) for dense inputs; tests/test_sycl_pack.cpp compares them.
#include "sycl_pack.h"
#include "sycl_dev.hpp"
#include "sycl_guard.h"
#include "sycl_kernels.h"
extern "C" {
#include "util.h"
}

#include <algorithm>
#include <stdlib.h>

namespace {

sycl::queue &Q() { return sk_queue(); }

// The BF16 rounding of the CPU's quant_input (ggml_compute_fp32_to_bf16), as bf_round in kernels.cpp (a copy: that one is private to its file; the test pins the equality).
inline float bf_round(float x) {
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
    const uint32_t h = (u & 0x7fffffffu) > 0x7f800000u ? (u >> 16) | 64u : (u + (0x7fffu + ((u >> 16) & 1u))) >> 16;
    return sycl::bit_cast<float>(h << 16);
}

void *g_stage = nullptr;
size_t g_stage_bytes = 0;
unsigned g_gen = 0;

} // namespace

SkPkStage g_pkstage;

// Grows a buffer of the fused stage to exactly `bytes` (the queue is drained first: no kernel still reads the old one).
static void grow(void *&p, size_t &have, size_t bytes) {
    if (bytes <= have) return;
    Q().wait();
    if (p) sycl::free(p, Q()), sk_guard_forget();
    p = sycl::malloc_device(bytes, Q());
    if (!p) die("sycl kernels: stage buffer of %zu bytes failed", bytes);
    have = bytes;
}

void sk_pk_reserve(SkPkStage &s, size_t bp_bytes, size_t dp_bytes, size_t xs_bytes) {
    void *p = s.bp;
    grow(p, s.bp_bytes, bp_bytes);
    s.bp = static_cast<uint32_t *>(p);
    p = s.dp;
    grow(p, s.dp_bytes, dp_bytes);
    s.dp = static_cast<float *>(p);
    p = s.xs;
    grow(p, s.xs_bytes, xs_bytes);
    s.xs = static_cast<int *>(p);
}

extern "C" {

// Work-group (blk, chunk): 16 members x 16 pairs of values. Load: work-item (m, kk) reads the pair k2 = chunk * 16 + kk of member m's row (adjacent work-items read adjacent 8-byte pairs of one
// row: 128 contiguous bytes); the pairs go through local memory and are stored member-fastest (16 consecutive words a pair, 256 words contiguous).
void sk_bf16_pack_into(const float *x, int n_in, int n, uint32_t *bp) {
    sk_enter("sk_bf16_pack_into");
    if (n_in % 64 != 0 || n <= 0) die("sycl kernels: BF16 pack of %d inputs of %d values", n, n_in);
    if (reinterpret_cast<uintptr_t>(x) % 16 != 0) die("sycl kernels: the BF16 pack's inputs are not 16-byte aligned");
    sk_guard("x", x, static_cast<size_t>(n) * n_in * 4);
    const uint32_t n_tiles = (static_cast<uint32_t>(n) + SK_TILE - 1) / SK_TILE;
    const uint32_t kp = static_cast<uint32_t>(n_in) / 2, chunks = kp / 16, un = static_cast<uint32_t>(n), ni = static_cast<uint32_t>(n_in);
    const size_t groups = static_cast<size_t>(n_tiles) * 4 * chunks;
    Q().submit([&](sycl::handler &h) {
        sycl::local_accessor<uint32_t, 1> tl(256, h);
        h.parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) {
            const size_t gid = it.get_group(0);
            const uint32_t li = static_cast<uint32_t>(it.get_local_id(0));
            const uint32_t blk = static_cast<uint32_t>(gid / chunks), ch = static_cast<uint32_t>(gid % chunks);
            const uint32_t g = blk >> 2, m0 = g * SK_TILE, count = un - m0 < SK_TILE ? un - m0 : SK_TILE;
            const uint32_t m = li >> 4, kk = li & 15u;
            const uint32_t col = (blk & 3u) * 16 + m;
            uint32_t v = 0;
            if (col < count) {
                const sycl::float2 f = *reinterpret_cast<const sycl::float2 *>(x + static_cast<size_t>(m0 + col) * ni + 2 * (ch * 16 + kk));
                v = (sycl::bit_cast<uint32_t>(bf_round(f.x())) >> 16) | (sycl::bit_cast<uint32_t>(bf_round(f.y())) & 0xffff0000u);
            }
            tl[li] = v;
            sycl::group_barrier(it.get_group());
            const uint32_t k2l = li >> 4, m2 = li & 15u;
            bp[(static_cast<size_t>(blk) * kp + ch * 16 + k2l) * 16 + m2] = tl[m2 * 16 + k2l];
        });
    });
}

// KO-BF16-TUNE K2: x [n][n_in] rounded to BF16 by the pack's rounding (bf_round above), row-major [n][n_in], 2 bytes a value: the A operand of the own path's E5. One work-item a value.
void sk_bf16_round_into(const float *x, int n_in, int n, uint16_t *dst) {
    sk_enter("sk_bf16_round_into");
    if (n_in <= 0 || n <= 0) die("sycl kernels: BF16 rounding of %d inputs of %d values", n, n_in);
    const size_t count = static_cast<size_t>(n) * static_cast<size_t>(n_in);
    sk_guard("x", x, count * 4);
    Q().parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) { dst[i] = static_cast<uint16_t>(sycl::bit_cast<uint32_t>(bf_round(x[i])) >> 16); });
}

sk_bfpack sk_bf16_pack_stage(const float *x, int n_in, int n) {
    sk_enter("sk_bf16_pack_stage");
    if (n_in % 64 != 0 || n <= 0) die("sycl kernels: BF16 pack of %d inputs of %d values", n, n_in);
    grow(g_stage, g_stage_bytes, ((static_cast<size_t>(n) + SK_TILE - 1) / SK_TILE) * 4 * n_in * 32);
    sk_bf16_pack_into(x, n_in, n, static_cast<uint32_t *>(g_stage));
    sk_bfpack r;
    r.bp = reinterpret_cast<const uint8_t *>(g_stage);
    r.n_in = n_in;
    r.n = n;
    r.gen = ++g_gen;
    return r;
}

const void *sk_pack_stage_peek(size_t *bytes) {
    if (bytes) *bytes = g_stage_bytes;
    return g_stage;
}

unsigned sk_pack_stage_gen(void) { return g_gen; }

} // extern "C"
