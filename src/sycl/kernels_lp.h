// LP-B0 (draft): C entry points of the long-prompt kernels of kernels_lp.hpp (see there for what each does). Not included by any build yet; the laptop's step B1/B2 adds
// the file to CMakeLists.txt (SYCL_SOURCES with the other kernels*.cpp, same COMPILE_OPTIONS as kernels_misc.cpp) and calls these from gpu_sycl.cpp.
#ifndef SLUICE_KERNELS_LP_H
#define SLUICE_KERNELS_LP_H
#ifdef __cplusplus
extern "C" {
#endif
void sk_lp_idx_rope(float *q, const float *rope, int n, int H, int D, int n_rot);
void sk_lp_idx_score(const float *q, const uint16_t *pool, float *scores, int n, int pos0, int C, int nb, int ld, int H, int D);
void sk_lp_idx_topk(const float *scores, int *blocks, int *count, int n, int pos0, int C, int ld, int K);
void sk_lp_idx_cells(const int *blocks, const int *count, int *cells, int *cnt, int n, int pos0, int C, int K);
void sk_lp_attn_list(const float *q, const uint16_t *kk, const uint16_t *vv, const int *cells, const int *cnt, float *out, int n, int kv_heads, int n_ctx, int max_cells);
#ifdef __cplusplus
}
#endif
#endif
