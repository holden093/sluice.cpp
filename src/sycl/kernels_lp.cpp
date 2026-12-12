// LP-B0 (draft): the C entry points of kernels_lp.hpp on sluice's kernel queue (sk_queue(), in order). Compiled ahead of time for intel_gpu_lnl_m with the flags of
// kernels_misc.cpp (-fsycl -fsycl-targets=intel_gpu_lnl_m -fp-model=precise -foffload-fp32-prec-div -foffload-fp32-prec-sqrt); not run on a GPU yet.
#include <cstdint>

#include "kernels_lp.h"
#include "kernels_lp.hpp"
#include "sycl_dev.hpp"

extern "C" {
#include "sycl_guard.h"
}

extern "C" {
void sk_lp_idx_rope(float *q, const float *rope, int n, int H, int D, int n_rot) { sk_enter("sk_lp_idx_rope"); lp::idx_rope(sk_queue(), q, rope, n, H, D, n_rot); }
void sk_lp_idx_score(const float *q, const uint16_t *pool, float *scores, int n, int pos0, int C, int nb, int ld, int H, int D) {
    sk_enter("sk_lp_idx_score");
    lp::idx_score(sk_queue(), q, pool, scores, n, pos0, C, nb, ld, H, D);
}
void sk_lp_idx_topk(const float *scores, int *blocks, int *count, int n, int pos0, int C, int ld, int K) {
    sk_enter("sk_lp_idx_topk");
    lp::idx_topk(sk_queue(), scores, blocks, count, n, pos0, C, ld, K);
}
void sk_lp_idx_cells(const int *blocks, const int *count, int *cells, int *cnt, int n, int pos0, int C, int K) {
    sk_enter("sk_lp_idx_cells");
    lp::idx_cells(sk_queue(), blocks, count, cells, cnt, n, pos0, C, K);
}
void sk_lp_attn_list(const float *q, const uint16_t *kk, const uint16_t *vv, const int *cells, const int *cnt, float *out, int n, int kv_heads, int n_ctx, int max_cells) {
    sk_enter("sk_lp_attn_list");
    lp::attn_list(sk_queue(), q, kk, vv, cells, cnt, out, n, kv_heads, n_ctx, max_cells);
}
}
