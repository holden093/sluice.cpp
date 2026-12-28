#pragma once
// SYCL activation steering kernels (src/sycl/kernels_steer.cpp).
// Both kernels operate in place on h ([n_rows][n_embd]) using device-readable vector v ([n_embd]).
// sk_steer_project uses the exact STEER_DOT_LANES summation order of steer_apply_cpu (src/steer.c).
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void sk_steer_add(const float *vec, float scale, float *h, int n_rows, int n_embd);
void sk_steer_project(const float *vec, float scale, float *h, int n_rows, int n_embd);
void sk_steer_apply(const float *vec, int mode, float scale, float *h, int n_rows, int n_embd);

#ifdef __cplusplus
}
#endif
