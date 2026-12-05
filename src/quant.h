#pragma once
#include <stddef.h>
#include <stdint.h>

// Bytes of the quantized form of an n-element input vector, for a weight type.
size_t quant_input_bytes(uint32_t weight_type, int n);

// Quantizes a float vector into the form the weight type's dot product expects.
void quant_input(uint32_t weight_type, const float *x, void *out, int n);

// Dot of one n-element quantized weight row with a quantized input.
typedef float (*quant_dot_fn)(int n, const void *row, const void *input);
quant_dot_fn quant_dot_for(uint32_t weight_type);

// Dots of one weight row with four inputs, decoding the row once. Results equal
// four single dots exactly. NULL for types without one.
typedef void (*quant_dot4_fn)(int n, const void *row, const void *const *inputs, float *out);
quant_dot4_fn quant_dot4_for(uint32_t weight_type);

// F32 dot products and scaling.
float vec_dot(int n, const float *a, const float *b);
void vec_mad(int n, float *y, const float *x, float a);
void vec_scale(int n, float *y, float a);

// Row of n values of a tensor of type F32, F16, BF16, Q8_0, Q5_K or IQ4_NL as floats (aborts on another type).
void quant_decode_row(uint32_t type, const void *row, float *out, int n);

// Row n floats of a Q8_0 tensor.
void q8_0_decode_row(const void *row, float *out, int n);

// Elementwise functions. Accuracy matches the reference: exp is its AVX2 polynomial.
void vec_silu(int n, float *y, const float *x);
void vec_sigmoid(int n, float *y, const float *x);
void vec_softmax(int n, float *y, const float *x);

void f32_to_f16(int n, uint16_t *y, const float *x);
void f16_to_f32(int n, float *y, const uint16_t *x);

// dot(F16 key, F32 query)
float dot_f16_f32(int n, const uint16_t *k, const float *q);
// y += a * F16 x
void mad_f16(int n, float *y, const uint16_t *x, float a);

// Attention kernels for eight query heads sharing one F16 key or value head.
// out[j] = dot(k, q + j * q_stride)
void dot_f16_f32_x8(int n, const uint16_t *k, const float *q, int q_stride, float *out);
// For each of n cells of 8 scores: s = exp(s - max), and sums[j] += s[j].
void softmax_cells_x8(int n, float *s, const float *max, double *sums);
// (y + j * y_stride)[i] += a[j] * x[i]
void mad_f16_x8(int n, float *y, int y_stride, const uint16_t *x, const float *a);
