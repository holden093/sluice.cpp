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

// F32 dot products and scaling.
float vec_dot(int n, const float *a, const float *b);
void vec_mad(int n, float *y, const float *x, float a);
void vec_scale(int n, float *y, float a);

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
