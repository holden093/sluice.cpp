// Test access to the SYCL GPU backend's state (SLUICE_SYCL builds only; implemented in gpu_sycl.cpp).
#ifndef GPU_SYCL_TEST_H
#define GPU_SYCL_TEST_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
struct model;
// The ordering key the backend holds for expert e of layer il, and the session heat it was built from (0 and 0 without a GPU backend).
uint64_t gpu_sycl_order_key(const struct model *m, int il, int e, uint32_t *heat);
// 1 when, in the last decode, layer 0's reads were queued before the CPU first waited for the GPU (0 if they were not queued or after).
int gpu_sycl_layer0_prefetch_first(const struct model *m);
// Bytes of the activation region of a model with these counts (n_used experts routed per token, ...) and widest shared expert fs; no device needed.
size_t gpu_sycl_act_bytes(const struct model *m, int fs);
// Elements of the handoff's per-expert arrays and of the prefetch candidate list the backend allocates for this model.
typedef struct { size_t count, group_of, uniq, start, fill, cand, ptrs; } gpu_scratch_sizes;
gpu_scratch_sizes gpu_sycl_scratch_sizes(const struct model *m);
// The arrays themselves, as the backend allocates them at load (the test checks that each is as long as its size says), and their release. ptrs holds expert_ptrs.
typedef struct { gpu_scratch_sizes sz; int *count, *group_of, *uniq, *start, *fill, *cand; void *ptrs; } gpu_scratch;
gpu_scratch gpu_sycl_scratch_new(const struct model *m);
void gpu_sycl_scratch_free(gpu_scratch *s);
// LP-B12: why the sparse path (SLUICE_GPU_SPARSE=1) cannot take this model, or NULL when it can (the text gpu_create dies with): the indexer's query heads (idx_heads * idx_dim values a token) are written
// into the activation buffer big4, which is max(2 * n_head * head_dim, the DeltaNet's channels) wide.
const char *gpu_sycl_lp_refusal(const struct model *m);
// Q4.9c: one qwen4exp layer on the GPU, through the backend's own layer code, for tests/test_sycl_q4layer.cpp (since Q4.9e the normal decode runs qwen4exp too; this hook stays for the
// tests' taps). res_in [n][hc][n_embd] is the layer's input residual, res_out its output (l_last); the layer's state (KV cells or
// conv and DeltaNet state) is m->slots[...] as the CPU path uses it, pos0 the first position of the batch. Every tensor the CPU path taps is offered to `tap` after its stage has
// finished (the host waits only when a tap is given): name, layer, the data (device-visible host memory), tokens, width. A tap may OVERWRITE the data: the next stage then starts from
// the written values, which is how a test gives each stage the CPU's own input. Names: hc_norm, hc_down, hc_inject, hc_gate, hc_mixed (twice, attention then FFN mixer), blk_out, hc_combine,
// l_last; dn_qkv, dn_beta, dn_gamma, dn_zgate, dn_conv, dn_out, dn_normed; at_qfull, at_kraw, at_v, at_q, at_kv (no data: the KV cells of the batch are final), at_scan, at_gated; ffn_logits, ffn_shg,
// ffn_ids (the uint32 ids [n][n_used], read through the float pointer), ffn_weights, ffn_hidden, ffn_down, ffn_shhid, ffn_shdown.
typedef void (*gpu_q4_tap_fn)(void *ctx, const char *name, int il, float *data, int n, int width);
void gpu_sycl_q4_layer(struct model *m, int il, const float *res_in, int n, int pos0, float *res_out, gpu_q4_tap_fn tap, void *ctx);
// Q4.9d: the whole qwen4exp forward on the GPU for a batch of n tokens at position pos0 (the test hook, with taps; since Q4.9e the normal decode runs the same code, q4_run): the
// embedding on the four streams, the n-gram layer (since Q4.10n the rows are fetched on the E-cores and the rest runs as GPU kernels; on the CPU only with SLUICE_PLE_CPU=1), 40 layers through the layer code of gpu_sycl_q4_layer (the indexer's keys as GPU kernels since Q4.10i, on the CPU with SLUICE_IDX_CPU=1), the last layer's MoE on the output rows
// only, the head mixer and the output head. logits receives [n_output][n_vocab] floats (the last n_output rows; NULL: none). tap (may be NULL) is offered, besides the stage tensors of
// gpu_sycl_q4_layer, "ple_out" (the residual after the n-gram layer, [n][hc*D]) and "head_h" (the head mixer's output [n_output][D]); the layer taps use the layer number and "l_last" has the
// rows of the output only for the last layer. Returns 0, or -1 when the batch is refused (a context of more than 2,051 tokens with SLUICE_GPU_SPARSE=0; by default the sparse selection answers it), with
// the reason in why. The model's position (n_past) advances by n.
// Q4.10h-a, the fused hyper-connection kernels and the taps: where no tap sits on a boundary the backend fuses the norm of all streams (and its quantization) and, between the attention block and the FFN mixer
// and between the FFN block and the next layer's mixer, the combine with the norm that follows it (sk_hc_combine_norm). A fused kernel still writes every tensor the unfused chain tapped, but it cannot stop between
// the combine and the norm, and a tap may OVERWRITE a tensor (the forced tests do): so a boundary with a tap offered on either side runs the unfused chain. hc_combine and hc_norm select it within a layer,
// l_last and hc_norm across layers, hc_norm for the norm's own quantization. tap_names that leave them out (and tap == NULL) run the fused chain; a tap on every name (NULL) runs the unfused one, as does
// SLUICE_HC_UNFUSED=1 (the comparison switch). The fused chain is exercised by the forward's own code in the passes that offer only l_last and ple_out (the forced pass fuses within each layer) or nothing.
// tap_names (may be NULL = every tensor): a comma-separated list of the tap names to offer, e.g. "l_last,ple_out"; a tensor not listed is not offered and the host does not wait for it, so the
// waits that are left are the forward's own. SLUICE_TEST_Q4_DELAY_ITERS=N (tests only) enqueues a kernel that spins for N iterations twice in every layer: at its start, and before its last kernel (the final
// hc_combine, or its fusion with the next layer's norm since Q4.10h-a). A missing wait before the CPU reads a device result then reads a stale one every time. The first spin alone is not enough: the waits inside the layer (the router's, the MoE's) absorb it,
// and the residual is complete when the layer returns, so a missing wait before the n-gram layer is invisible; the second spin leaves the residual unfinished.
// Q4.10n: the n-gram layer alone on the GPU (the test hook of the code the forward runs at the n-gram layer): res [n][hc][n_embd] (host memory) is the residual entering layer il (the model's ple_layer),
// updated in place; the batch's tokens are m->kv_tokens[pos0 .. pos0 + n); the conv history (m->ple_hist) is read and advanced as model_q4_ple_op does (without rollback points). The rows are fetched by the
// E-core worker as in the forward. Returns after the GPU has finished.
void gpu_sycl_q4_ple(struct model *m, int il, float *res, int n, int pos0);
// Q4.10i: the indexer's keys of layer il for n rows x [n][n_embd] (the attention mixer's output; host memory) at position pos0: exactly the code the forward runs at an indexer layer between the mixer and the
// attention (the GPU kernels when the layer's idx_k is BF16 and SLUICE_IDX_CPU is unset, else model_idx_prepare after a wait), on the slot's key cache (idx_raw, idx_pool, idx_pooled). Returns after the GPU has finished.
void gpu_sycl_q4_idx_keys(struct model *m, int il, const float *x, int n, int pos0);
void gpu_sycl_q4_mtp_tap(gpu_q4_tap_fn fn, void *ctx); // the head's stages (tests): mtp_eh, mtp_layer, mtp_head_h, mtp_logits, see gpu_q4_mtp.inc
// Q4.9f-c-draft: the token ids (ascending) of this model's MTP head's reduced vocabulary (SLUICE_Q4_MTP_VOCAB), at most cap of them; 0 when it is off or not built yet.
int gpu_sycl_q4_mtp_subset(const struct model *m, int *ids, int cap);
// Test-only: number of live GPU backends sharing global sk_mm / sk_attn scratch.
int gpu_sycl_live_count(void);
int gpu_sycl_q4_forward(struct model *m, const int *tokens, int n, int n_output, int pos0, float *logits, gpu_q4_tap_fn tap, const char *tap_names, void *ctx, char *why, size_t cap);
// What the last forward did, for the tests that count work: the rows the last layer's MoE computed, the batches that waited for the GPU before the n-gram layer (SLUICE_PLE_CPU=1) and before the indexer (only
// SLUICE_IDX_CPU=1 or a layer whose idx_k is not BF16: since Q4.10i the keys are GPU kernels), and idx_batches: the indexer layers' key batches, counted on both paths.
typedef struct { int last_moe_rows, ple_waits, idx_waits, idx_batches; } gpu_q4_stats;
gpu_q4_stats gpu_sycl_q4_stats(const struct model *m);
// 1 when the SYCL matrix kernels read this weight type (check_type): Q8_0, IQ3_S, IQ4_XS, Q4_K, Q5_K, Q6_K, F32, BF16.
int gpu_sycl_type_ok(uint32_t weight_type);
// Q4.9c: why the routed experts of these weight types (gate, up, down) cannot run on the GPU, or NULL when they can (the text gpu_create dies with).
const char *gpu_sycl_expert_refusal(uint32_t gate, uint32_t up, uint32_t down);
// Q4.9b: the backend's own dense path and embedding decode, for tests/test_sycl_dense.cpp. The input format of a weight type (GPU_IN_*): the pairing of quant_input in src/quant.c.
enum { GPU_IN_FLOAT = 0, GPU_IN_Q8_0, GPU_IN_Q8_K };
int gpu_sycl_input_format(uint32_t weight_type);
// y[n][n_out] = the n input rows of x (n_in floats each) against a weight (device-readable memory; rows row_bytes apart), the input quantized as the backend does for the type's
// format. q (n * n_in int8) and d (n * n_in / 32 floats) receive a copy of the quantized input (either may be NULL; unused for the float formats). Returns the format used.
int gpu_sycl_dense(uint32_t weight_type, const void *w, size_t row_bytes, int n_in, int n_out, const float *x, int n, float *y, int8_t *q, float *d);
// The rows of `tokens` of a token-embedding tensor (type, the file descriptor of its file, its offset there, bytes a row) as floats, out[n][dim]: what the decode loop puts in the residual.
void gpu_sycl_embed(uint32_t type, int fd, uint64_t offset, size_t row_bytes, const int *tokens, int n, int dim, float *out);
#ifdef __cplusplus
}
#endif
#endif
