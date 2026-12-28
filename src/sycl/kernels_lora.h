#pragma once
// SYCL kernels for runtime LoRA adapters:
//   y[t][o] += scale * sum_r B[o][r] * (sum_i A[r][i] * x[t][i])
// Layout matches ggml / src/lora.c: A is row-major [rank][n_in], B is row-major [n_out][rank].
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Applies one LoRA pair to n_rows vectors x [n_rows][n_in], adding into y [n_rows][n_out_sel].
// When row_ids is NULL, all n_out_sel contiguous rows [0..n_out_sel) of B are used.
// When row_ids is non-NULL, output column o reads row row_ids[o] of B (for reduced-vocab MTP output.weight).
// tmp must hold at least (size_t)n_rows * (size_t)rank floats in device-visible memory.
void sk_lora_apply_rows(const float *x, float *y, int n_rows, int n_in, int n_out_sel, int rank, float scale,
                        const float *a, const float *b, const int *row_ids, float *tmp);

static inline void sk_lora_apply(const float *x, float *y, int n_rows, int n_in, int n_out, int rank, float scale,
                                 const float *a, const float *b, float *tmp) {
    sk_lora_apply_rows(x, y, n_rows, n_in, n_out, rank, scale, a, b, nullptr, tmp);
}

#ifdef __cplusplus
}
#endif
