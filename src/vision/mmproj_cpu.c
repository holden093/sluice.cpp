#define _POSIX_C_SOURCE 200809L
#include "mmproj_internal.h"
#include "util.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- LayerNorm (mean/var accumulated in double for numerical stability) ---- */

typedef struct {
    const float *x;
    const float *w;
    const float *b;
    float *y;
    int M;
    int D;
    float eps;
} ln_ctx;

static void ln_task(void *ctx_, int task, int thread) {
    (void)thread;
    const ln_ctx *c = (const ln_ctx *)ctx_;
    const int D = c->D;
    const float *xr = c->x + (size_t)task * (size_t)D;
    float *yr = c->y + (size_t)task * (size_t)D;

    double sum = 0.0;
    for (int d = 0; d < D; d++) sum += (double)xr[d];
    const double mean = sum / (double)D;

    double var = 0.0;
    for (int d = 0; d < D; d++) {
        double diff = (double)xr[d] - mean;
        var += diff * diff;
    }
    const float inv = 1.0f / sqrtf((float)(var / (double)D) + c->eps);
    const float mean_f = (float)mean;
    for (int d = 0; d < D; d++) {
        yr[d] = (xr[d] - mean_f) * inv * c->w[d] + c->b[d];
    }
}

void mmproj_layernorm_cpu(pool *p, const float *x, const float *w, const float *b,
                          float *y, int M, int D, float eps) {
    ln_ctx c = { x, w, b, y, M, D, eps };
    if (p && M >= 8) {
        pool_run(p, ln_task, &c, M);
    } else {
        for (int m = 0; m < M; m++) ln_task(&c, m, 0);
    }
}

/* ---- Linear: Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] (F32 or BF16 weights) ---- */

#define MM_TILE_N 16

typedef struct {
    const float *x;
    const mmproj_tensor_ref *w;
    const float *b;
    float *y;
    int M;
    int K;
    int N;
    int gelu;
} lin_ctx;

static void lin_task(void *ctx_, int task, int thread) {
    (void)thread;
    const lin_ctx *c = (const lin_ctx *)ctx_;
    const int n0 = task * MM_TILE_N;
    const int n1 = (n0 + MM_TILE_N < c->N) ? (n0 + MM_TILE_N) : c->N;
    const int M = c->M;
    const int K = c->K;
    const int N = c->N;
    const int is_bf16 = (c->w->type == MMPROJ_GGUF_BF16);

    int m = 0;
    for (; m + 4 <= M; m += 4) {
        const float *x0 = c->x + (size_t)(m + 0) * (size_t)K;
        const float *x1 = c->x + (size_t)(m + 1) * (size_t)K;
        const float *x2 = c->x + (size_t)(m + 2) * (size_t)K;
        const float *x3 = c->x + (size_t)(m + 3) * (size_t)K;
        float *y0 = c->y + (size_t)(m + 0) * (size_t)N;
        float *y1 = c->y + (size_t)(m + 1) * (size_t)N;
        float *y2 = c->y + (size_t)(m + 2) * (size_t)N;
        float *y3 = c->y + (size_t)(m + 3) * (size_t)N;

        for (int n = n0; n < n1; n++) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (is_bf16) {
                const uint16_t *wr = (const uint16_t *)c->w->data + (size_t)n * (size_t)K;
                for (int k = 0; k < K; k++) {
                    float wv = mmproj_bf16_to_f32(wr[k]);
                    a0 += x0[k] * wv;
                    a1 += x1[k] * wv;
                    a2 += x2[k] * wv;
                    a3 += x3[k] * wv;
                }
            } else {
                const float *wr = (const float *)c->w->data + (size_t)n * (size_t)K;
                for (int k = 0; k < K; k++) {
                    float wv = wr[k];
                    a0 += x0[k] * wv;
                    a1 += x1[k] * wv;
                    a2 += x2[k] * wv;
                    a3 += x3[k] * wv;
                }
            }
            const float bv = c->b ? c->b[n] : 0.0f;
            a0 += bv; a1 += bv; a2 += bv; a3 += bv;
            if (c->gelu) {
                a0 = mmproj_gelu_f32(a0);
                a1 = mmproj_gelu_f32(a1);
                a2 = mmproj_gelu_f32(a2);
                a3 = mmproj_gelu_f32(a3);
            }
            y0[n] = a0; y1[n] = a1; y2[n] = a2; y3[n] = a3;
        }
    }

    for (; m < M; m++) {
        const float *xm = c->x + (size_t)m * (size_t)K;
        float *ym = c->y + (size_t)m * (size_t)N;
        for (int n = n0; n < n1; n++) {
            float acc = 0.0f;
            if (is_bf16) {
                const uint16_t *wr = (const uint16_t *)c->w->data + (size_t)n * (size_t)K;
                for (int k = 0; k < K; k++) acc += xm[k] * mmproj_bf16_to_f32(wr[k]);
            } else {
                const float *wr = (const float *)c->w->data + (size_t)n * (size_t)K;
                for (int k = 0; k < K; k++) acc += xm[k] * wr[k];
            }
            if (c->b) acc += c->b[n];
            if (c->gelu) acc = mmproj_gelu_f32(acc);
            ym[n] = acc;
        }
    }
}

static void linear_cpu(pool *p, const float *x, const mmproj_tensor_ref *w,
                       const float *b, float *y, int M, int K, int N, int gelu) {
    lin_ctx c = { x, w, b, y, M, K, N, gelu };
    const int n_tasks = (N + MM_TILE_N - 1) / MM_TILE_N;
    if (p && n_tasks > 1 && M * K >= 4096) {
        pool_run(p, lin_task, &c, n_tasks);
    } else {
        for (int t = 0; t < n_tasks; t++) lin_task(&c, t, 0);
    }
}

/* ---- RoPE + Full Bidirectional Multi-Head Attention ---- */

typedef struct {
    float *qkv;         /* [n_pos, 3*D], Q and K rotated in-place before attn */
    const float *cos_t; /* [n_pos, d_head/2] */
    const float *sin_t; /* [n_pos, d_head/2] */
    int n_pos;
    int n_head;
    int d_head;
    int D;
} rope_ctx;

static void rope_task(void *ctx_, int task, int thread) {
    (void)thread;
    const rope_ctx *c = (const rope_ctx *)ctx_;
    const int d_head = c->d_head;
    const int n_dims = d_head / 2;
    const int D = c->D;
    const float *cr = c->cos_t + (size_t)task * (size_t)n_dims;
    const float *sr = c->sin_t + (size_t)task * (size_t)n_dims;
    float *q_base = c->qkv + (size_t)task * (size_t)(3 * D);
    float *k_base = q_base + D;

    for (int h = 0; h < c->n_head; h++) {
        float *qh = q_base + (size_t)h * (size_t)d_head;
        float *kh = k_base + (size_t)h * (size_t)d_head;
        mmproj_rope_rotate_vec(qh, qh, d_head, cr, sr);
        mmproj_rope_rotate_vec(kh, kh, d_head, cr, sr);
    }
}

typedef struct {
    const float *qkv;   /* [n_pos, 3*D] */
    float *out;         /* [n_pos, D] */
    float *scores;      /* [n_threads, n_pos] */
    int n_pos;
    int n_head;
    int d_head;
    int D;
    float scale;
} attn_ctx;

static void attn_task(void *ctx_, int task, int thread) {
    const attn_ctx *c = (const attn_ctx *)ctx_;
    const int h = task;
    const int n_pos = c->n_pos;
    const int d_head = c->d_head;
    const int D = c->D;
    const int stride = 3 * D;
    const float scale = c->scale;
    float *sc = c->scores + (size_t)thread * (size_t)n_pos;

    for (int q = 0; q < n_pos; q++) {
        const float *qh = c->qkv + (size_t)q * (size_t)stride + (size_t)h * (size_t)d_head;
        float max_s = -INFINITY;
        for (int k = 0; k < n_pos; k++) {
            const float *kh = c->qkv + (size_t)k * (size_t)stride + (size_t)D + (size_t)h * (size_t)d_head;
            float dot = 0.0f;
            for (int d = 0; d < d_head; d++) dot += qh[d] * kh[d];
            float s = dot * scale;
            sc[k] = s;
            if (s > max_s) max_s = s;
        }
        float sum = 0.0f;
        for (int k = 0; k < n_pos; k++) {
            float e = expf(sc[k] - max_s);
            sc[k] = e;
            sum += e;
        }
        const float inv_sum = 1.0f / sum;
        for (int k = 0; k < n_pos; k++) sc[k] *= inv_sum;

        float *oh = c->out + (size_t)q * (size_t)D + (size_t)h * (size_t)d_head;
        for (int d = 0; d < d_head; d++) oh[d] = 0.0f;
        for (int k = 0; k < n_pos; k++) {
            const float w = sc[k];
            const float *vh = c->qkv + (size_t)k * (size_t)stride + (size_t)(2 * D) + (size_t)h * (size_t)d_head;
            for (int d = 0; d < d_head; d++) oh[d] += w * vh[d];
        }
    }
}

/* ---- ViT Forward & Merger ---- */

int mmproj_vit_cpu(const mmproj *mp, const mmproj_preproc *pp, float *vit_out,
                   char *err, size_t errsz) {
    if (!mp || !pp || !vit_out) {
        mmproj_set_err(err, errsz, "invalid mmproj_vit_cpu arguments");
        return -1;
    }

    const mmproj_hparams *hp = &mp->hp;
    const int n_pos = pp->n_pos;
    const int D = hp->n_embd;
    const int n_ff = hp->n_ff;
    const int n_head = hp->n_head;
    const int d_head = hp->d_head;
    const int n_threads = mp->work_pool ? pool_threads(mp->work_pool) : 1;
    const size_t hidden_el = (size_t)n_pos * (size_t)D;

    float *norm_buf = (float *)malloc(hidden_el * sizeof(float));
    float *qkv_buf  = (float *)malloc(hidden_el * 3u * sizeof(float));
    float *attn_buf = (float *)malloc(hidden_el * sizeof(float));
    float *proj_buf = (float *)malloc(hidden_el * sizeof(float));
    float *ffn_buf  = (float *)malloc((size_t)n_pos * (size_t)n_ff * sizeof(float));
    float *scores   = (float *)malloc((size_t)n_threads * (size_t)n_pos * sizeof(float));
    if (!norm_buf || !qkv_buf || !attn_buf || !proj_buf || !ffn_buf || !scores) {
        mmproj_set_err(err, errsz, "out of memory allocating ViT scratch buffers");
        free(norm_buf);
        free(qkv_buf);
        free(attn_buf);
        free(proj_buf);
        free(ffn_buf);
        free(scores);
        return -1;
    }

    /* Copy patch+pos input into residual buffer (vit_out) */
    memcpy(vit_out, pp->patch_inp, hidden_el * sizeof(float));

    const float kq_scale = 1.0f / sqrtf((float)d_head);
    for (int il = 0; il < hp->n_layer; il++) {
        const mmproj_layer *l = &mp->layers[il];

        /* LN1 -> QKV */
        mmproj_layernorm_cpu(mp->work_pool, vit_out, l->ln1_w, l->ln1_b, norm_buf, n_pos, D, hp->eps);
        linear_cpu(mp->work_pool, norm_buf, &l->qkv_w, l->qkv_b, qkv_buf, n_pos, D, 3 * D, 0);

        /* 2D Vision RoPE on Q and K */
        {
            rope_ctx rc = { qkv_buf, pp->rope_cos, pp->rope_sin, n_pos, n_head, d_head, D };
            if (mp->work_pool && n_pos >= 8) {
                pool_run(mp->work_pool, rope_task, &rc, n_pos);
            } else {
                for (int p = 0; p < n_pos; p++) rope_task(&rc, p, 0);
            }
        }

        /* Full bidirectional attention */
        {
            attn_ctx ac = { qkv_buf, attn_buf, scores, n_pos, n_head, d_head, D, kq_scale };
            if (mp->work_pool && n_head > 1) {
                pool_run(mp->work_pool, attn_task, &ac, n_head);
            } else {
                for (int h = 0; h < n_head; h++) attn_task(&ac, h, 0);
            }
        }

        /* Output projection + residual 1 */
        linear_cpu(mp->work_pool, attn_buf, &l->o_w, l->o_b, proj_buf, n_pos, D, D, 0);
        for (size_t i = 0; i < hidden_el; i++) vit_out[i] += proj_buf[i];

        /* LN2 -> FFN up (with GELU) -> FFN down + residual 2 */
        mmproj_layernorm_cpu(mp->work_pool, vit_out, l->ln2_w, l->ln2_b, norm_buf, n_pos, D, hp->eps);
        linear_cpu(mp->work_pool, norm_buf, &l->ffn_up_w, l->ffn_up_b, ffn_buf, n_pos, D, n_ff, 1);
        linear_cpu(mp->work_pool, ffn_buf, &l->ffn_down_w, l->ffn_down_b, proj_buf, n_pos, n_ff, D, 0);
        for (size_t i = 0; i < hidden_el; i++) vit_out[i] += proj_buf[i];
    }

    /* Post-LayerNorm in place (through norm_buf) */
    mmproj_layernorm_cpu(mp->work_pool, vit_out, mp->post_ln_w, mp->post_ln_b, norm_buf, n_pos, D, hp->eps);
    memcpy(vit_out, norm_buf, hidden_el * sizeof(float));

    free(norm_buf);
    free(qkv_buf);
    free(attn_buf);
    free(proj_buf);
    free(ffn_buf);
    free(scores);
    return 0;
}

int mmproj_merger_cpu(const mmproj *mp, const float *vit_out, int n_pos,
                      float *emb_out, char *err, size_t errsz) {
    if (!mp || !vit_out || !emb_out || n_pos <= 0) {
        mmproj_set_err(err, errsz, "invalid mmproj_merger_cpu arguments");
        return -1;
    }
    const mmproj_hparams *hp = &mp->hp;
    const int merge_factor = hp->merge_size * hp->merge_size;
    if (n_pos % merge_factor != 0) {
        mmproj_set_err(err, errsz, "n_pos %d not divisible by merge factor %d", n_pos, merge_factor);
        return -1;
    }
    const int n_tokens = n_pos / merge_factor;
    const int merged_d = hp->n_embd * merge_factor;

    float *mm0_out = (float *)malloc((size_t)n_tokens * (size_t)merged_d * sizeof(float));
    if (!mm0_out) {
        mmproj_set_err(err, errsz, "out of memory allocating merger scratch");
        return -1;
    }

    /* vit_out is already ordered in 2x2 spatial blocks (ty, tx, dy, dx),
     * so reinterpreting [n_pos, D] as [n_tokens, 4*D] is zero-copy. */
    linear_cpu(mp->work_pool, vit_out, &mp->mm0_w, mp->mm0_b, mm0_out,
               n_tokens, merged_d, merged_d, 1);
    linear_cpu(mp->work_pool, mm0_out, &mp->mm2_w, mp->mm2_b, emb_out,
               n_tokens, merged_d, hp->projection_dim, 0);

    free(mm0_out);
    return 0;
}

int mmproj_encode_cpu(mmproj *mp, const mmproj_preproc *pp,
                      mmproj_img_emb *out, char *err, size_t errsz) {
    const mmproj_hparams *hp = &mp->hp;
    const int n_tokens = pp->grid_h * pp->grid_w;
    const size_t vit_el = (size_t)pp->n_pos * (size_t)hp->n_embd;

    float *vit_out = (float *)malloc(vit_el * sizeof(float));
    if (!vit_out) {
        mmproj_set_err(err, errsz, "out of memory allocating vit_out");
        return -1;
    }
    if (mmproj_emb_alloc_mmap(out, n_tokens, hp->projection_dim, err, errsz) != 0) {
        free(vit_out);
        return -1;
    }

    double t0 = now_sec();
    if (mmproj_vit_cpu(mp, pp, vit_out, err, errsz) != 0) {
        free(vit_out);
        mmproj_img_emb_free(out);
        return -1;
    }
    double t1 = now_sec();
    if (mmproj_merger_cpu(mp, vit_out, pp->n_pos, out->data, err, errsz) != 0) {
        free(vit_out);
        mmproj_img_emb_free(out);
        return -1;
    }
    double t2 = now_sec();

    free(vit_out);
    out->grid_h = pp->grid_h;
    out->grid_w = pp->grid_w;
    out->patch_h = pp->patch_h;
    out->patch_w = pp->patch_w;
    snprintf(out->dev_used, sizeof(out->dev_used), "cpu");
    out->encode_ms = (t1 - t0) * 1000.0;
    out->merge_ms = (t2 - t1) * 1000.0;
    return 0;
}
