#pragma once
// Packed BF16 input stage for the matrix-engine fallback (SLUICE_BF16_OWN=0), shared BF16 helpers
// used by kernels_bf16.cpp (sk_bf16_pack_into, sk_bf16_round_into), and the fused silu*up -> Q8_0
// quant + VNNI pack launcher reused by kernels_xe2.cpp (sk_ew_quant_pack_launch).
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sk_bfpack {
    const uint8_t *bp; // device: [tile][4 blocks][n_in / 2][16 members] words (two BF16 values each)
    int n_in, n;
    unsigned gen;      // the stage generation this handle was made in
} sk_bfpack;

sk_bfpack sk_bf16_pack_stage(const float *x, int n_in, int n);
// The same packed form into the caller's device buffer of ((n + 63) / 64) * 4 * n_in * 32 bytes.
void sk_bf16_pack_into(const float *x, int n_in, int n, uint32_t *bp);
// x [n][n_in] rounded to BF16 as the pack rounds it (round to nearest even, ggml's NaN rule), row-major into dst (n * n_in * 2 bytes).
void sk_bf16_round_into(const float *x, int n_in, int n, uint16_t *dst);
// y[t][row] = BF16 weight row . packed input t, as sk_mm for a BF16 matrix with n_rows >= 8 and n >= SK_MM_MIN_N members.
void sk_mm_bf16_pk(const sk_bfpack *pk, const void *w, size_t row_bytes, float *y, int n_in, int n_rows, int n);
// The same for two matrices with the same row length (row_bytes) and input: y0 [n][rows0], y1 [n][rows1], one launch.
void sk_mm_bf16_pk2(const sk_bfpack *pk, const void *w0, float *y0, int rows0, const void *w1, float *y1, int rows1, size_t row_bytes, int n_in, int n);
// True when sk_mm_bf16_pk can serve a matrix of this shape for a batch of n members (else sk_mm's own path must).
int sk_bf16_pk_ok(int n_in, int n_rows, int n);

// The BF16 stage buffer (size in *bytes) and its generation.
const void *sk_pack_stage_peek(size_t *bytes);
unsigned sk_pack_stage_gen(void);

#ifdef __cplusplus
}
// The launcher in kernels_misc.cpp reused by kernels_xe2.cpp: silu * up -> Q8_0 (32-element blocks) -> q, dq and packed bp, dp (xs is unused / may be null).
void sk_ew_quant_pack_launch(uint32_t wtype, const float *x, const float *b, int8_t *q, float *dq, uint32_t n_in, const uint32_t *tiles, uint32_t n_tiles, const uint32_t *in_idx, uint32_t *bp,
                             float *dp, int *xs);
#endif
