// LP-B12: the indexer's sparse selection and the attention over the picked cells of one qwen4exp full-attention layer, on the device (the draft kernels of kernels_lp.* in one call). The
// forward pass of gpu_sycl.cpp calls lp_sparse_attn when SLUICE_GPU_SPARSE=1 (q4_attention); tests/test_sycl_lp.cpp calls the same function from the CPU forward's test hooks with the
// same kinds of arguments, on the OpenCL CPU device. Plain C interface; the memory the arguments point to must be device-readable (shared, imported or USM memory).
//
// The sequence, for a batch of n tokens at positions pos0 .. pos0 + n - 1 (docs/dev/gpu-backend.md, "The sparse path"):
//   1. rms norm of the n * H indexer query heads with the layer's indexer.q_norm (sk_rmsnorm), in place;
//   2. the rotation of the first n_rot values of each head by the token's rope table (sk_lp_idx_rope), in place;
//   3. in chunks of tokens (the score buffer is chunk * nb * 4 bytes: 164 MB per layer for a whole 8,192-token batch at 5,000 blocks, so the chunk is what a byte budget allows):
//      block scores (sk_lp_idx_score_mx, or sk_lp_idx_score with SLUICE_LP_SCORE_MX=0), the K best blocks of every token with ties by block id (sk_lp_idx_topk), their cells and the token's own incomplete block (sk_lp_idx_cells),
//      and the attention of each token over exactly that list (sk_lp_attn_flash; one token a work-group: a token's result does not depend on the other tokens of the batch).
// A token that sees no more blocks than the budget gets all of them (the dense case of the top-k): its list is every cell up to itself, and it takes the same path.
#ifndef SLUICE_LP_SPARSE_H
#define SLUICE_LP_SPARSE_H
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct lp_scratch lp_scratch;

// The scratch of the chunks: scores (at most max(score_budget, one token's row) bytes), the picked blocks, the cell lists (max_cells ints a token). chunk_cap is the most tokens a chunk
// holds. The sixth buffer is the split partials of the list attention (kv_heads KV heads). alloc returns device-readable memory (NULL on failure), release gives it back. Dies on failure.
lp_scratch *lp_scratch_new(int top_blocks, int compress, int max_blocks, size_t score_budget, int chunk_cap, void *(*alloc)(size_t), void (*release)(void *, size_t), int kv_heads);
void lp_scratch_free(lp_scratch *s);
// The bytes the scratch holds (for the memory report) and the most tokens the next chunk of a batch with nb blocks holds.
size_t lp_scratch_bytes(const lp_scratch *s);
int lp_scratch_chunk(const lp_scratch *s, int nb);

typedef struct {
    float *iq;                // [n][idx_heads][idx_dim]: index_q_proj products on entry; normed and rotated on exit
    const float *q_norm;      // [idx_dim] indexer.q_norm
    const float *rope;        // [n][n_rot] the batch's rope tables (cos, sin pairs of token t at rope + t * n_rot)
    const uint16_t *pool;     // [blocks][idx_dim] F16 pooled keys, the blocks complete after the batch are valid
    const float *q;           // [n][heads][head_dim] the attention queries (rotated)
    float *out;               // [n][heads][head_dim]
    const uint16_t *kv_k, *kv_v;
    int n, pos0, layer;
    int idx_heads, idx_dim, compress, top_blocks, n_rot, heads, kv_heads, head_dim, n_ctx;
    float eps;
    // test hook (NULL: none): called after every chunk, after the device has finished it, with the chunk's first token t0 and its nt tokens: blocks [nt][top_blocks] and count [nt] (the picks, ascending),
    // cells [nt][max_cells] and cnt [nt] (the lists), scores [nt][ld]
    void (*on_chunk)(void *ctx, int t0, int nt, const int *blocks, const int *count, const int *cells, const int *cnt, const float *scores, int ld, int max_cells);
    void *ctx;
    FILE *dump_idx, *dump_scores; // test hooks (NULL: none): the picks (SLUICE_TEST_DUMP_IDX format) and the visible scores (SLUICE_TEST_DUMP_IDX_SCORES format) of the sparse tokens
} lp_args;

// The kernel of the block scores: the matrix-engine kernel (sk_lp_idx_score_mx) by default, the plain kernel (sk_lp_idx_score) with SLUICE_LP_SCORE_MX=0 (only the exact value 0; read once, at the first batch).
// lp_score_mx_set (tests: both kernels in one process) overrides the variable: 1 the matrix kernel, 0 the plain one. lp_score_mx_from is the rule for a value of the variable (NULL: unset).
int lp_score_mx_from(const char *value);
void lp_score_mx_set(int on);

// The kernel of the list attention: each block of 4 keys loaded in place (sk_lp_attn_flash) by default, the kernel of before (sk_lp_attn_flash_gather, bit-equal outputs) with SLUICE_LP_FLASH_GATHER=1 (only the exact
// value 1; read once, at the first batch). lp_flash_gather_set (tests) overrides the variable: 1 the kernel of before, 0 the default one. lp_flash_gather_from is the rule for a value of the variable (NULL: unset).
int lp_flash_gather_from(const char *value);
void lp_flash_gather_set(int on);

// Enqueues the sequence on the kernel queue (waits only when a dump is asked for). Dies on dimensions the kernels do not handle (idx_dim 128, head_dim 256, heads = 8 * kv_heads, K <= 512).
void lp_sparse_attn(lp_scratch *s, const lp_args *a);

#ifdef __cplusplus
}
#endif
#endif
