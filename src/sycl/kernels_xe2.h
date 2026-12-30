#pragma once
// Unified Intel Xe2 SYCL kernels for XE2_Q8 (101), XE2_Q4 (102), XE2_Q3 (103), XE2_Q2 (104).
// All four formats read Q8_0 activations (32-element int8 blocks + float32 scale), use symmetric
// zero-point 0, single FP16 scale d per 32 weights, zero LUTs, zero HASMIN, and zero TWO_SCALE.
// Uses Spec 3.3 / GSQ v2 branchless 2's-complement unpackers:
//   XE2_Q8 [-128..+127], XE2_Q4 [-8..+7], XE2_Q3 [-4..+3], XE2_Q2 [-2..+1] (accepts -128 and u == 0).
// XE2_Q8 batch/expert paths load 8x32 int8 weights directly via joint_matrix_load (zero SLM decode).
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// Single-token matrix-vector product (n == 1). Reads Q8_0 input (q, d).
void sk_xe2_mv(uint32_t type, const void *p0, const void *p1, const void *p2,
               const int8_t *q, const float *d, float *y, int n_in, int n_rows);

// Staged packed Q8_0 input for dense XE2 products sharing one block input.
// Lifetime: valid until the next sk_xe2_pack_stage call (separate from routed-expert scratch).
typedef struct sk_xe2_pack {
    const uint8_t *bp;
    const float *dp;
    int n_in, n;
    unsigned gen;
} sk_xe2_pack;

sk_xe2_pack sk_xe2_pack_stage(const int8_t *q, const float *d, int n_in, int n);
void sk_xe2_mm_pk(uint32_t type, const sk_xe2_pack *pk, const void *p0, const void *p1, const void *p2,
                  float *y, int n_in, int n_rows, int n);

// Fused silu(gate) * up -> Q8_0 quantize -> optional VNNI pack for routed XE2 experts' down input.
// Returns 1 when packed (caller must invoke sk_xe2_mm_experts_pk next), 0 when only q/d were written.
int sk_xe2_ew_quant_pack(uint32_t type, const float *gate, const float *up,
                         const uint32_t *tiles, int n_tiles, const uint32_t *in_idx,
                         int8_t *q, float *d, int n_in, int n_rows, size_t rows);
void sk_xe2_mm_experts_pk(uint32_t type, const void *const *table, const uint32_t *tiles, int n_tiles,
                          const uint32_t *in_idx, const uint32_t *out_idx,
                          const int8_t *q, const float *d, float *y, int n_in, int n_rows, int y_stride);

// Dense batch product (n >= 1). Bit-exact across n = 1..63; joint_matrix 8x16x32 for n >= 64.
void sk_xe2_mm(uint32_t type, const void *p0, const void *p1, const void *p2,
               const int8_t *q, const float *d, float *y, int n_in, int n_rows, int n);

// Routed expert product. Each table[g] points to expert g's contiguous split-plane buffer.
void sk_xe2_mm_experts(uint32_t type, const void *const *table, const uint32_t *tiles, int n_tiles,
                       const uint32_t *in_idx, const uint32_t *out_idx,
                       const int8_t *q, const float *d, float *y, int n_in, int n_rows, int y_stride);

// Dual routed expert product (gate + up). Supports both same-type (fused 1-launch) and mixed-type
// (e.g. XE2_Q2 gate + XE2_Q3 up: packs Q8_0 inputs once, runs both kernels reusing packed B tiles).
void sk_xe2_mm_experts2(uint32_t type_a, uint32_t type_b, const void *const *table_a, const void *const *table_b,
                        const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, const uint32_t *out_idx,
                        const int8_t *q, const float *d, float *y_a, float *y_b, int n_in, int n_rows, int y_stride);

// 1 when sk_xe2_mm_experts would select the few-member kernel for these tiles.
int sk_xe2_experts_few(uint32_t type, const uint32_t *tiles, int n_tiles, int n_in);

// Returns SK_EXP_MM / SK_EXP_MV / SK_EXP_NONE from the last sk_xe2_mm_experts* call.
int sk_xe2_experts_last(void);

// Frees / queries device scratch owned by the XE2 batch kernels.
void sk_xe2_reset_scratch(void);
size_t sk_xe2_scratch_bytes(void);

// Controls whether the few-member kernel is allowed (synced with sk_experts_allow_mv).
void sk_xe2_experts_allow_mv(int on);

#ifdef __cplusplus
}
#endif
