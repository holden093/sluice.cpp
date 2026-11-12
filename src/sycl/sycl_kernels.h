#pragma once
// SYCL kernels (Y1): input quantization and single-token matrix-vector products, checked against the CPU by
// tests/test_sycl_kernels.cpp. Only compiled with ENGINE_SYCL. Every pointer must be memory the device can read
// (and, for outputs, write) at that address: malloc_shared/host memory, imported regions (map_shared) or
// expert cache pieces. Calls only enqueue on an in-order queue; sk_wait() waits for them.
//
// The kernels need -foffload-fp32-prec-div -foffload-fp32-prec-sqrt (CMakeLists.txt): without them device
// division and sqrt differ from the CPU's by up to 2 ulp, and a scale one ulp off changes quantized values.
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// Quantizes x (n floats) as the CPU's quant_q8_k (256-value blocks, n % 256 == 0) or quant_q8_0 (32-value blocks,
// n % 32 == 0): int8 values in q[n] and one float scale per block in d[n / block] (for Q8_0 the float of the f16
// scale). Bit-exact with src/quant.c (the CPU's Q8_K bsums are not produced).
void sk_quant_q8_k(const float *x, int8_t *q, float *d, int n);
void sk_quant_q8_0(const float *x, int8_t *q, float *d, int n);

// y[r] = dot(weight row r, input) for n_rows rows of a weight tensor of `type` (gguf type), rows row_bytes apart,
// n_in values each. T_F32 reads the float input x; T_Q8_0 reads Q8_0 input (q, d), T_IQ3_S, T_IQ4_XS and T_Q6_K
// read Q8_K input. Uses the default (fastest measured) layout for the type.
void sk_mv(uint32_t type, const void *w, size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows);
// The same with layout v, 0 <= v < sk_mv_variants(type); the name describes rows per sub-group and sub-group size.
int sk_mv_variants(uint32_t type);
const char *sk_mv_variant_name(uint32_t type, int v);
int sk_mv_default(uint32_t type);
void sk_mv_variant(uint32_t type, int v, const void *w, size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows);

// Waits for all enqueued kernels; dies with the SYCL error if one failed.
void sk_wait(void);

// Float exactness self-test: div[i] = a[i] / b[i], sq[i] = sqrtf(a[i]), rcp127[i] = 127 / b[i], d127[i] = a[i] / 127 on the device.
void sk_fp_selftest(const float *a, const float *b, float *div, float *sq, float *rcp127, float *d127, int n);

#ifdef __cplusplus
}
#endif
