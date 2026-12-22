#pragma once
// Q4.10k-d-draft: fewer, fused launches on the prompt path (docs/dev/sycl-kernels.md, "Packed inputs"). New code in kernels_pack.cpp, hooks in kernels.cpp and kernels_misc.cpp are marked "Q4.10k-d hook".
//
// 1. A BF16 input packed ONCE for every product that reads it (the matrix-engine kernel's B operand, pack_bf16's layout): sk_bf16_pack_stage packs x [n][n_in] into a library-owned stage buffer
//    (adjacent work-items read adjacent elements, the stores go through local memory so they are coalesced too) and returns a handle; sk_mm_bf16_pk runs a dense BF16 product from it.
//    LIFETIME: the handle is valid from the pack until the next sk_bf16_pack_stage call (one stage in flight: the block input of a layer; the in-order queue orders the next stage's pack after
//    every product of this one). A stale handle is an error (die), not a wrong answer.
// 2. sk_mm_bf16_pk2: two BF16 products that share the packed input in ONE launch (DeltaNet's alpha and beta, 32 rows each).
// 3. sk_ew_quant_pack: the routed experts' activation silu(gate) * up, its quantization (the unfused chain's sk_ew(1) and sk_quant_*) and the packing of the quantized inputs for the matrix
//    unit (pack_inputs) in one launch; sk_mm_experts_pk consumes the packed form. q and d are written too (the few-member kernels and the taps read them).
// Everything is bit-identical to the unfused chain (tests/test_sycl_pack.cpp on the OpenCL CPU device; the product kernels themselves need the matrix engine).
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
// The same packed form into the caller's device buffer of ((n + 63) / 64) * 4 * n_in * 32 bytes (KO-BF16's own scratch: it leaves the stage and its handles alone).
void sk_bf16_pack_into(const float *x, int n_in, int n, uint32_t *bp);
// KO-BF16-TUNE K2: x [n][n_in] rounded to BF16 as the pack rounds it (round to nearest even, ggml's NaN rule), row-major into the caller's device buffer of n * n_in * 2 bytes (the own path's E5).
void sk_bf16_round_into(const float *x, int n_in, int n, uint16_t *dst);
// y[t][row] = BF16 weight row . packed input t, as sk_mm for a BF16 matrix with n_rows >= 8 and n >= SK_MM_MIN_N members.
void sk_mm_bf16_pk(const sk_bfpack *pk, const void *w, size_t row_bytes, float *y, int n_in, int n_rows, int n);
// The same for two matrices with the same row length (row_bytes) and input: y0 [n][rows0], y1 [n][rows1], one launch.
void sk_mm_bf16_pk2(const sk_bfpack *pk, const void *w0, float *y0, int rows0, const void *w1, float *y1, int rows1, size_t row_bytes, int n_in, int n);
// True when sk_mm_bf16_pk can serve a matrix of this shape for a batch of n members (else sk_mm's own path must).
int sk_bf16_pk_ok(int n_in, int n_rows, int n);

// gate, up [rows][n_in] floats (rows = the members of the routed down product, in_idx maps member -> row), down type `type` (the quantization of the product's input follows it).
// Returns 1 when the packed form was made (then sk_mm_experts_pk must run the product next), 0 when only q and d were (the same as sk_ew_quant(1, ...); the caller runs sk_mm_experts).
int sk_ew_quant_pack(uint32_t type, const float *gate, const float *up, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, int8_t *q, float *d, int n_in, size_t row_bytes, int n_rows,
                     size_t rows);
void sk_mm_experts_pk(uint32_t type, const void *const *table, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, const uint32_t *out_idx, size_t row_bytes, const int8_t *q, const float *d,
                      float *y, int n_in, int n_rows, int y_stride);

// Tests only (tests/test_sycl_pack.cpp): the scratch buffers of the last sk_mm / sk_mm_experts call that ran with SK_MM_NOKERNEL=1 (the pack and decode passes only): which 0 bp, 1 dp, 2 xs; the
// buffer's size in bytes in *bytes.
const void *sk_test_pack_scratch(int which, size_t *bytes);
// The BF16 stage buffer (size in *bytes) and its generation.
const void *sk_pack_stage_peek(size_t *bytes);
unsigned sk_pack_stage_gen(void);

#ifdef __cplusplus
}
// kernels_pack.cpp's stage of the fused pass, read by kernels.cpp (not part of the C API).
struct SkPkStage {
    uint32_t *bp = nullptr;
    float *dp = nullptr;
    int *xs = nullptr;
    size_t bp_bytes = 0, dp_bytes = 0, xs_bytes = 0;
    // what sk_ew_quant_pack made: the next sk_mm_experts_pk must match it
    bool valid = false;
    uint32_t type = 0, n_in = 0, n_tiles = 0;
    const uint32_t *tiles = nullptr, *in_idx = nullptr;
};
extern SkPkStage g_pkstage;
void sk_pk_reserve(SkPkStage &s, size_t bp_bytes, size_t dp_bytes, size_t xs_bytes);
// The launcher in kernels_misc.cpp: silu * up -> quantize (wtype: Q8_0 blocks of 32, else 256) -> q, dq (as sk_ew_quant) and the packed form into bp, dp, xs (xs may be null).
void sk_ew_quant_pack_launch(uint32_t wtype, const float *x, const float *b, int8_t *q, float *dq, uint32_t n_in, const uint32_t *tiles, uint32_t n_tiles, const uint32_t *in_idx, uint32_t *bp,
                             float *dp, int *xs);
#endif
