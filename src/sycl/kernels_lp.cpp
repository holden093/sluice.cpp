// LP-B0 (draft): the C entry points of kernels_lp.hpp on sluice's kernel queue (sk_queue(), in order). Compiled ahead of time for intel_gpu_lnl_m with the flags of
// kernels_misc.cpp (-fsycl -fsycl-targets=intel_gpu_lnl_m -fp-model=precise -foffload-fp32-prec-div -foffload-fp32-prec-sqrt); not run on a GPU yet.
#include <cstdint>

#include "kernels_lp.h"
#include "kernels_lp.hpp"
#include "kernels_lp_flash.hpp"
#include "sycl_kernels.h"
#include "sycl_dev.hpp"

extern "C" {
#include "sycl_guard.h"
#include "util.h"
}

constexpr int FLASH_SLICE = 256; // tokens a launch of the flash list attention: bounds its split partials

static sk_lp_stage_fn lp_stage_fn = nullptr;
static void *lp_stage_ctx = nullptr;

static void list_guard(const float *q, const uint16_t *kk, const uint16_t *vv, const int *cells, const int *cnt, const float *out, int n, int kv_heads, int n_ctx, int max_cells) {
    const size_t values = static_cast<size_t>(n) * kv_heads * 8 * 256 * 4, kv = (static_cast<size_t>(kv_heads - 1) * n_ctx + 1) * 256 * 2;
    sk_guard("q", q, values);
    sk_guard("kk", kk, kv);
    sk_guard("vv", vv, kv);
    sk_guard("cells", cells, static_cast<size_t>(n) * max_cells * 4);
    sk_guard("cnt", cnt, static_cast<size_t>(n) * 4);
    sk_guard("out", out, values);
}

extern "C" {
void sk_lp_stage_hook(sk_lp_stage_fn fn, void *ctx) { lp_stage_fn = fn; lp_stage_ctx = fn ? ctx : nullptr; }
void sk_lp_stage(const char *name) { if (lp_stage_fn) lp_stage_fn(lp_stage_ctx, name); }
void sk_lp_idx_rope(float *q, const float *rope, int n, int H, int D, int n_rot) {
    sk_enter("sk_lp_idx_rope");
    if (n > 0 && n_rot > 0) {
        sk_guard("q", q, static_cast<size_t>(n) * H * D * 4);
        sk_guard("rope", rope, static_cast<size_t>(n) * n_rot * 4);
    }
    lp::idx_rope(sk_queue(), q, rope, n, H, D, n_rot);
}
void sk_lp_idx_score(const float *q, const uint16_t *pool, float *scores, int n, int pos0, int C, int nb, int ld, int H, int D) {
    sk_enter("sk_lp_idx_score");
    sk_guard("q", q, static_cast<size_t>(n) * H * D * 4);
    if (nb > 0) sk_guard("pool", pool, static_cast<size_t>(nb) * D * 2);
    sk_guard("scores", scores, static_cast<size_t>(n) * ld * 4);
    lp::idx_score(sk_queue(), q, pool, scores, n, pos0, C, nb, ld, H, D);
}
void sk_lp_idx_topk(const float *scores, int *blocks, int *count, int n, int pos0, int C, int ld, int K) {
    sk_enter("sk_lp_idx_topk");
    sk_guard("scores", scores, static_cast<size_t>(n) * ld * 4);
    sk_guard("blocks", blocks, static_cast<size_t>(n) * K * 4);
    sk_guard("count", count, static_cast<size_t>(n) * 4);
    lp::idx_topk(sk_queue(), scores, blocks, count, n, pos0, C, ld, K);
}
void sk_lp_idx_cells(const int *blocks, const int *count, int *cells, int *cnt, int n, int pos0, int C, int K) {
    sk_enter("sk_lp_idx_cells");
    sk_guard("blocks", blocks, static_cast<size_t>(n) * K * 4);
    sk_guard("count", count, static_cast<size_t>(n) * 4);
    sk_guard("cells", cells, static_cast<size_t>(n) * (K * C + C - 1) * 4);
    sk_guard("cnt", cnt, static_cast<size_t>(n) * 4);
    lp::idx_cells(sk_queue(), blocks, count, cells, cnt, n, pos0, C, K);
}
void sk_lp_attn_list(const float *q, const uint16_t *kk, const uint16_t *vv, const int *cells, const int *cnt, float *out, int n, int kv_heads, int n_ctx, int max_cells) {
    sk_enter("sk_lp_attn_list");
    list_guard(q, kk, vv, cells, cnt, out, n, kv_heads, n_ctx, max_cells);
    lp::attn_list(sk_queue(), q, kk, vv, cells, cnt, out, n, kv_heads, n_ctx, max_cells);
}
size_t sk_lp_attn_ws_bytes(int n, int kv_heads, int max_cells) {
    return lp::flash::ws_floats(n < FLASH_SLICE ? n : FLASH_SLICE, kv_heads, lp::flash::nsplit_max(max_cells)) * sizeof(float);
}
void sk_lp_attn_flash(const float *q, const uint16_t *kk, const uint16_t *vv, const int *cells, const int *cnt, float *out, int n, int kv_heads, int n_ctx, int max_cells, float *ws) {
    sk_enter("sk_lp_attn_flash");
    sycl::queue &Q = sk_queue();
    namespace fl = lp::flash;
    using half = sycl::half;
    // the matrix-engine kernel on a GPU; the same source with plain-loop matrix operations on a device without one (the OpenCL CPU device of the functional checks)
    static const bool xmx = Q.get_device().is_gpu();
    const int nsmax = fl::nsplit_max(max_cells);
    if (nsmax > 1 && !ws) die("sycl list attention: a list of %d cells is split and no scratch was given", max_cells);
    list_guard(q, kk, vv, cells, cnt, out, n, kv_heads, n_ctx, max_cells);
    if (nsmax > 1) sk_guard("ws", ws, sk_lp_attn_ws_bytes(n, kv_heads, max_cells));
    for (int t0 = 0; t0 < n; t0 += FLASH_SLICE) {
        const int nt = n - t0 < FLASH_SLICE ? n - t0 : FLASH_SLICE;
        const float *qt = q + (size_t)t0 * kv_heads * 8 * fl::D;
        float *ot = out + (size_t)t0 * kv_heads * 8 * fl::D;
        const int *ct = cells + (size_t)t0 * max_cells;
        const half *k = reinterpret_cast<const half *>(kk), *v = reinterpret_cast<const half *>(vv);
        if (xmx) fl::attn_tokens<fl::Xmx>(Q, qt, k, v, ct, cnt + t0, ot, ws, nt, kv_heads, n_ctx, max_cells, nsmax);
        else fl::attn_tokens<fl::Emu>(Q, qt, k, v, ct, cnt + t0, ot, ws, nt, kv_heads, n_ctx, max_cells, nsmax);
        sk_lp_stage("lp_attn_tokens");
        if (nsmax > 1) {
            fl::reduce(Q, ws, cnt + t0, ot, nt, kv_heads, nsmax);
            sk_lp_stage("lp_attn_reduce");
        }
    }
}
}
