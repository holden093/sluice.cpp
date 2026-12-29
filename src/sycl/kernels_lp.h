// C entry points of the long-prompt kernels of kernels_lp.hpp, kernels_lp_flash.hpp and kernels_lp.cpp (see there for what each does). lp_sparse.cpp calls them.
#ifndef SLUICE_KERNELS_LP_H
#define SLUICE_KERNELS_LP_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Stage hook of the sparse path (SLUICE_GPU_PROFILE): called after a stage's kernels are enqueued, in order; NULL by default and NULL clears it.
// sk_lp_stage(name) calls the hook if one is set, else does nothing. The hook does not wait inside these files.
typedef void (*sk_lp_stage_fn)(void *ctx, const char *name);
void sk_lp_stage_hook(sk_lp_stage_fn fn, void *ctx);
void sk_lp_stage(const char *name);
void sk_lp_idx_rope(float *q, const float *rope, int n, int H, int D, int n_rot);
void sk_lp_idx_score(const float *q, const uint16_t *pool, float *scores, int n, int pos0, int C, int nb, int ld, int H, int D);
// The same scores (same arguments, same layouts) on the matrix engine: H 4 and D 128 only. A score depends on its query, its key and the kernel's own order of the sums, not on the other tokens and blocks of the call.
void sk_lp_idx_score_mx(const float *q, const uint16_t *pool, float *scores, int n, int pos0, int C, int nb, int ld, int H, int D);
void sk_lp_idx_topk(const float *scores, int *blocks, int *count, int n, int pos0, int C, int ld, int K);
void sk_lp_idx_cells(const int *blocks, const int *count, int *cells, int *cnt, int n, int pos0, int C, int K);
void sk_lp_attn_list(const float *q, const uint16_t *kk, const uint16_t *vv, const int *cells, const int *cnt, float *out, int n, int kv_heads, int n_ctx, int max_cells);
// The same attention as sk_lp_attn_list (same arguments, same layouts) by the flash-style kernel of kernels_lp_flash.hpp, with the split-K partials in ws; no wait.
void sk_lp_attn_flash(const float *q, const uint16_t *kk, const uint16_t *vv, const int *cells, const int *cnt, float *out, int n, int kv_heads, int n_ctx, int max_cells, float *ws);
// The kernel of before (the same arguments; bit-equal outputs): phase 1 copies the keys of 16 cells that are not consecutive into local memory instead of loading each block of 4 in place. The reference of the kernel
// above and SLUICE_LP_FLASH_GATHER=1.
void sk_lp_attn_flash_gather(const float *q, const uint16_t *kk, const uint16_t *vv, const int *cells, const int *cnt, float *out, int n, int kv_heads, int n_ctx, int max_cells, float *ws);
// For tests: the launches of sk_lp_attn_flash (0) or of sk_lp_attn_flash_gather (1) so far in this process. Their outputs are bit-equal, so only this tells which one ran.
unsigned long sk_lp_flash_launches(int gather);
// The bytes of ws for calls of up to n tokens (0 when a list of max_cells entries is never split); ws is device memory of the caller.
size_t sk_lp_attn_ws_bytes(int n, int kv_heads, int max_cells);
#ifdef __cplusplus
}
#endif
#endif
