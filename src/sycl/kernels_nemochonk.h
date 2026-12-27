#pragma once
// SYCL kernels for NemoChonk (Mistral 5 Nano Preview): static 3-stream residual,
// LayerNorm, clamped ReLU^2 (+ fused Q8_0/Q8_K quant), 512/top-10 sigmoid router,
// latent combine+norm, MTP eh_concat, rectangular GDP, MQA-16 NoPE attention,
// and token-level DSA lightning indexer.
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// Fused quantization rule across all sk_nc_* kernels taking `wtype`:
//   wtype == 0, T_F32, T_BF16, T_F16 -> float output only (q, dq ignored)
//   wtype == T_Q8_0, T_MXFP4         -> Q8_0 (32-value blocks)
//   all other quantized types        -> Q8_K (256-value blocks)

// 1. Static 3-stream weighted read + RMSNorm (+ optional fused quant).
// streams [n][3][E], w_read [3], w_norm [E], y [n][E]. E <= 3072.
void sk_nc_hc_read_norm(uint32_t wtype, const float *streams, const float *w_read, const float *w_norm,
                        float *y, int8_t *q, float *dq, int n, int E, float eps);

// 2. Static 3-stream in-place residual mix + write.
// streams [n][3][E], mix [3][3] (row-major), w_write [3], update [n][E].
void sk_nc_hc_write(float *streams, const float *mix, const float *w_write, const float *update, int n, int E);

// 3. LayerNorm with weight + bias (+ optional fused quant).
// x, y [n][dim], w, b [dim]. dim <= 3072. x == y allowed.
void sk_nc_layernorm(uint32_t wtype, const float *x, const float *w, const float *b,
                     float *y, int8_t *q, float *dq, int n, int dim, float eps);

// 4. Non-gated clamped ReLU^2: (max(0, limit * tanh(x / limit)))^2 (unclamped if limit <= 0).
// In _quant, y may be NULL (skip float write); n must be a multiple of 256 when quantized.
void sk_nc_relu_sqr_clamp(const float *x, float *y, size_t n, float limit);
void sk_nc_relu_sqr_clamp_quant(uint32_t wtype, const float *x, float *y, int8_t *q, float *dq, size_t n, float limit);

// 5. Sigmoid top-K router (n_expert <= 512, K <= 16). Lowest expert ID breaks ties.
// logits [n][n_expert], exp_probs_b [n_expert], ids [n][K], weights [n][K].
void sk_nc_route(const float *logits, const float *exp_probs_b, uint32_t *ids, float *weights,
                 int n, int n_expert, int K, int bias_on_logits, int renorm, float scale);

// 6. Latent weighted combine + RMSNorm (+ optional fused quant).
// exp_out [n * K][d_lat], weights [n][K], norm_w [d_lat], y [n][d_lat]. d_lat <= 3072.
void sk_nc_combine_norm(uint32_t wtype, const float *exp_out, const float *weights, const float *norm_w,
                        float *y, int8_t *q, float *dq, int n, int K, int d_lat, float eps);

// 7. MTP eh_concat: y[t] = concat(RMSNorm(e[t], enorm), RMSNorm(h[t], hnorm)) (+ optional quant).
// e, h [n][E], enorm, hnorm [E], y [n][2*E]. E <= 3072. y must be non-NULL.
void sk_nc_eh_concat(uint32_t wtype, const float *e, const float *h, const float *enorm, const float *hnorm,
                     float *y, int8_t *q, float *dq, int n, int E, float eps);

// 8. GDP causal depthwise conv1d + SiLU + L2-norm of q and k[0..r-1] (channels = h*(d + r*(d + v))).
// Reads qo [n][h*d], ko [n][r*h*d], vo [n][r*h*v]; updates conv_state [channels][K-1];
// stores rollback snapshots into conv_snap [n_keep][channels][K-1] if non-NULL (K <= 8, 0 <= n_keep <= n).
void sk_nc_gdp_conv_silu_l2(const float *qo, const float *ko, const float *vo, float *conv_state, float *conv_snap,
                            const float *w, float *out, int n, int n_keep, int h, int d, int v, int r, int K, float l2_eps);

// 9. GDP decay & beta: gamma = clamp(softplus(alpha_raw + dt) * ssm_a, decay_min, 0) (when decay_min < 0);
// beta = sigmoid(beta_raw). In-place (gamma == alpha_raw, beta == beta_raw) allowed.
void sk_nc_gdp_decay(const float *alpha_raw, const float *dt, const float *ssm_a, float *gamma,
                     const float *beta_raw, float *beta, int n, int h, int r, float decay_min);

// 10. Rectangular [h][v][d] 3-step rank-1 Gated DeltaNet update (decay step 0 only, query read last step only).
// dn_state [h][v][d], dn_snap [n_keep][h][v][d] (may be NULL), conv [n][channels], gamma [n][h], beta [n][r][h], out [n][h][v].
void sk_nc_gdp_update(float *dn_state, float *dn_snap, const float *conv, const float *gamma, const float *beta,
                      float *out, int n, int n_keep, int h, int d, int v, int r);

// 11. GDP output gate (attn * silu(z)), per-head unweighted RMSNorm over v, * ssm_norm (+ optional fused quant).
// attn, z, y [n][h*v], ssm_norm [h*v]. h*v <= 3072. y == attn allowed.
void sk_nc_gdp_gate_norm(uint32_t wtype, const float *attn, const float *z, const float *ssm_norm,
                         float *y, int8_t *q, float *dq, int n, int h, int v, float eps);

// 12. Store F16 MQA-1 (kv_heads=1) K, V (MIX_DIMS_PER_TASK=32 sliced) and optional token-level indexer raw key ik.
void sk_nc_kv_store(const float *k, const float *v, const float *ik, uint16_t *kv_k, uint16_t *kv_v, uint16_t *idx_raw,
                    int n, int pos0, int n_ctx, int head_dim, int idx_dim);

// 13. Token-level DSA lightning indexer scores: scores [n][ld]. id == 128.
// score = sum_{hh=0..ih-1} max(dot(iq[t][hh], F16(idx_raw[c])), 0) * (iw[t][hh] * wscale), else -inf.
void sk_nc_dsa_score(const float *iq, const float *iw, const uint16_t *idx_raw, float *scores,
                     int n, int pos0, int n_kv_max, int ld, int ih, int id, float wscale);

// 14. Token-level DSA radix top-K (lowest cell ID breaks ties; outputs ascending cells [n][top_k], cnt [n]).
void sk_nc_dsa_topk(const float *scores, int *cells, int *cnt, int n, int pos0, int ld, int top_k);

// 15. MQA-16 (16 query heads, 1 KV head, head_dim=256) NoPE flash attention (dense causal if cells==NULL, else sparse cell-list).
size_t sk_nc_attn_ws_bytes(int n, int max_len);
void sk_nc_attn_mqa16(const float *q, const uint16_t *kv_k, const uint16_t *kv_v, const int *cells, const int *cnt,
                      float *out, float *ws, int n, int pos0, int n_ctx, int max_cells);

// 16. Elementwise residual add: out[i] = a[i] + b[i] (in-place allowed).
void sk_nc_add(const float *a, const float *b, float *out, size_t n);

#ifdef __cplusplus
}
#endif
