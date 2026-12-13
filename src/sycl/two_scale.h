// Q4.12k-b1 round 3: the batch (prompt-path) kernels of the types whose integer scale covers 16 weights, not 32 (Q6_K, IQ2_XS, IQ2_S, IQ1_M). Plain C/C++, no SYCL, so that a host
// model (tests/lowiq_batch_model.h, run by tools/qdecode_check.c) runs the very function the kernels run.
//   One matrix step (one int8 dpas) gives ONE int32 sum of 32 products and cannot tell the two 16-weight halves apart. These types therefore run two steps per sub-block on the
//   same activations: the weight tile with the weights 16..31 zeroed (sum q_lo) and the one with the weights 0..15 zeroed (sum q_hi); the sub-block's integer value is
//   q_lo * s_lo + q_hi * s_hi (s_lo the integer scale of the weights 0..15, s_hi of 16..31). It is exact in int32 and below 2^24 in magnitude for every decoded block (|q_h| <= 16 * 127 * 128,
//   |s| <= 31), so its float conversion is exact too. The kernels then add (d * dx) * (float) v to the float accumulator, as for every type.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
#define TWO_SCALE_CE constexpr
#else
#define TWO_SCALE_CE
#endif

static inline int two_scale_combine(int q_lo, int q_hi, int s_lo, int s_hi) { return q_lo * s_lo + q_hi * s_hi; }

// ggml type ids (gguf.h): Q6_K 14, IQ2_XS 17, IQ2_S 22, IQ1_M 29. The kernels' T values are the same numbers.
static TWO_SCALE_CE int two_scale_type(uint32_t t) { return t == 14 || t == 17 || t == 22 || t == 29; }
