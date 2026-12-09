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
// Q4.9c: one qwen4exp layer on the GPU, through the backend's own layer code, for tests/test_sycl_q4layer.cpp (the GPU still refuses qwen4exp in a decode: the forward pass is Q4.9d to
// Q4.9f; a model loads for it only with SLUICE_TEST_Q4_GPU=1). res_in [n][hc][n_embd] is the layer's input residual, res_out its output (l_last); the layer's state (KV cells or
// conv and DeltaNet state) is m->slots[...] as the CPU path uses it, pos0 the first position of the batch. Every tensor the CPU path taps is offered to `tap` after its stage has
// finished (the host waits only when a tap is given): name, layer, the data (device-visible host memory), tokens, width. A tap may OVERWRITE the data: the next stage then starts from
// the written values, which is how a test gives each stage the CPU's own input. Names: hc_norm, hc_down, hc_inject, hc_gate, hc_mixed (twice, attention then FFN mixer), blk_out, hc_combine,
// l_last; dn_qkv, dn_beta, dn_gamma, dn_zgate, dn_conv, dn_out, dn_normed; at_qfull, at_kraw, at_v, at_q, at_kv (no data: the KV cells of the batch are final), at_scan, at_gated; ffn_logits, ffn_shg,
// ffn_ids (the uint32 ids [n][n_used], read through the float pointer), ffn_weights, ffn_hidden, ffn_down, ffn_shhid, ffn_shdown.
typedef void (*gpu_q4_tap_fn)(void *ctx, const char *name, int il, float *data, int n, int width);
void gpu_sycl_q4_layer(struct model *m, int il, const float *res_in, int n, int pos0, float *res_out, gpu_q4_tap_fn tap, void *ctx);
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
