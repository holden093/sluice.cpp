// Xe2-native symmetric group-32 quantization formats (XE2_Q8=101, XE2_Q4=102, XE2_Q3=103, XE2_Q2=104).
// All formats use split planes (aligned to 64 B per tensor/expert part), a single IEEE FP16 scale d per
// 32 weights (zero-point 0, -0.0 normalized to +0.0f), and Q8_0 activations (32-element int8 blocks).
// Unpackers use the branchless Spec 3.3 / GSQ v2 full 2's-complement formulas:
//   XE2_Q8: signed int8 [-128..+127]
//   XE2_Q4: [-8..+7], u = q + 8 in [0..15]
//   XE2_Q3: [-4..+3], u = q + 4 in [0..7]
//   XE2_Q2: [-2..+1], u = q + 2 in [0..3]
// All formats accept -128 (Q8) and u == 0 (Q4/Q3/Q2).
#pragma once
#include <stddef.h>
#include <stdint.h>

// Exact float32(d) * q row dequantizer for n elements (n % 32 == 0).
// p2 is used only for XE2_Q3 (d plane); for Q8/Q4/Q2, p1 is the d plane and p2 may be NULL.
void xe2_decode_row(uint32_t type, const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, float *out, int n);

// Single-row dot product against a Q8_0-quantized input vector (n/32 blocks of block_q8_0, 34 B each).
float xe2_dot(uint32_t type, int n, const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const void *q8_0_in);

// Four-input dot product decoding each weight sub-block once. Bit-identical to four xe2_dot() calls.
void xe2_dot4(uint32_t type, int n, const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const void *const *q8_0_ins, float *out);

// Inline Spec 3.3 branchless word unpackers (shared by CPU reference and tests).
static inline uint32_t xe2_unpack_q4_lo16(uint32_t raw16) {
    const uint32_t t = (raw16 & 0x000000ffu) | ((raw16 & 0x0000ff00u) << 8);
    const uint32_t x = (t & 0x000f000fu) | ((t & 0x00f000f0u) << 4);
    return (x + 0x78787878u) ^ 0x80808080u;
}

static inline uint32_t xe2_unpack_q3_4(uint32_t b, uint32_t h4) {
    const uint32_t t = (b & 0x0fu) | ((b & 0xf0u) << 12);
    const uint32_t lo = (t & 0x00030003u) | ((t & 0x000c000cu) << 6);
    const uint32_t hi = (h4 * 0x00810204u) & 0x04040404u;
    return ((lo | hi) + 0x7c7c7c7cu) ^ 0x80808080u;
}

static inline uint32_t xe2_unpack_q2_4(uint32_t b) {
    const uint32_t t = (b & 0x0fu) | ((b & 0xf0u) << 12);
    const uint32_t x = (t & 0x00030003u) | ((t & 0x000c000cu) << 6);
    return (x + 0x7e7e7e7eu) ^ 0x80808080u;
}
