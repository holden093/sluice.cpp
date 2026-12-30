// NemoChonk (Mistral 5 Nano Preview) layer/MTP loader, CPU forward pass, and draft hooks.
// Follows llama.cpp's src/models/nemochonk.cpp exactly: static 3-stream wide residual,
// GDP (rectangular [h][v][d] 3-step rank-1 Gated DeltaNet), NoPE MQA with token-level DSA
// lightning indexer, Shortcut Latent MoE with clamped ReLU^2, and dense FFN blocks.
#define _GNU_SOURCE
#include "model_impl.h"
#include "gpu.h"
#include "quant.h"
#include "quant_xe2.h"
#include "util.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const gguf_tensor *nc_need(const gguf *g, const char *name) {
    const gguf_tensor *t = gguf_find_tensor(g, name);
    if (!t) die("nemochonk: missing tensor %s", name);
    return t;
}

static void nc_load_mqa_dsa(model *m, layer *l, const gguf *g, int fd_ov, int il) {
    char buf[160];
#define F32(field, t) (arch_tensor_name(m->arch, buf, sizeof buf, il, t), l->field = model_load_f32_from(m, g, fd_ov, buf))
#define MAT(field, t) (arch_tensor_name(m->arch, buf, sizeof buf, il, t), model_load_matrix_from(m, g, fd_ov, buf, &l->field))
    MAT(wq, ARCH_T_ATTN_Q);
    MAT(wk, ARCH_T_ATTN_K);
    MAT(wv, ARCH_T_ATTN_V);
    MAT(wo, ARCH_T_ATTN_OUT);
    F32(idx_q_norm, ARCH_T_IDX_Q_NORM);
    F32(idx_q_norm_b, ARCH_T_IDX_Q_NORM_B);
    F32(idx_k_norm, ARCH_T_IDX_K_NORM);
    F32(idx_k_norm_b, ARCH_T_IDX_K_NORM_B);
    MAT(idx_q, ARCH_T_IDX_ATTN_Q_B);
    MAT(idx_k, ARCH_T_IDX_ATTN_K);
    MAT(idx_proj, ARCH_T_IDX_PROJ);
#undef F32
#undef MAT
}

static void nc_load_moe_dense(model *m, layer *l, const gguf *g, int fd_ov, int il, int draft) {
    char buf[160];
#define F32(field, t) (arch_tensor_name(m->arch, buf, sizeof buf, il, t), l->field = model_load_f32_from(m, g, fd_ov, buf))
#define MAT(field, t) (arch_tensor_name(m->arch, buf, sizeof buf, il, t), model_load_matrix_from(m, g, fd_ov, buf, &l->field))
    if (!draft) {
        F32(hc_moe_read, ARCH_T_HC_MOE_READ);
        F32(ffn_pre_exp_norm, ARCH_T_FFN_PRE_EXP_NORM);
    } else {
        arch_tensor_name(m->arch, buf, sizeof buf, il, ARCH_T_FFN_PRE_EXP_NORM);
        if (gguf_find_tensor(g, buf)) l->ffn_pre_exp_norm = model_load_f32_from(m, g, fd_ov, buf);
    }
    MAT(gate_inp, ARCH_T_GATE_INP);
    F32(exp_probs_b, ARCH_T_EXP_PROBS_B);
    MAT(ffn_latent_down, ARCH_T_FFN_LATENT_DOWN);
    MAT(ffn_latent_up, ARCH_T_FFN_LATENT_UP);
    F32(ffn_routed_norm, ARCH_T_FFN_ROUTED_NORM);
    MAT(up_shexp, ARCH_T_UP_SHEXP);
    MAT(down_shexp, ARCH_T_DOWN_SHEXP);
#undef F32
#undef MAT
}

static void nc_fill_exps_meta(model *m, layer *l, const gguf *g, int il, expert_layer_spec *spec) {
    char buf[160];
    const gguf_tensor *u_e = nc_need(g, arch_tensor_name(m->arch, buf, sizeof buf, il, ARCH_T_UP_EXPS));
    const gguf_tensor *d_e = nc_need(g, arch_tensor_name(m->arch, buf, sizeof buf, il, ARCH_T_DOWN_EXPS));
    l->type_gate = 0;
    l->type_up = u_e->type;
    l->type_down = d_e->type;
    l->row_gate = 0;
    l->row_up = gguf_row_bytes(u_e->type, u_e->ne[0]);
    l->row_down = gguf_row_bytes(d_e->type, d_e->ne[0]);
    l->dot_gate = NULL;
    l->dot_up = quant_dot_for(u_e->type);
    l->dot_down = quant_dot_for(d_e->type);
    l->dot4_gate = NULL;
    l->dot4_up = quant_dot4_for(u_e->type);
    l->dot4_down = quant_dot4_for(d_e->type);
    if (spec) {
        *spec = (expert_layer_spec){
            .gate_off = 0, .gate_bytes = 0,
            .up_off = ec_file_offset(u_e->part, u_e->offset),
            .up_bytes = u_e->expert_stride ? u_e->expert_stride : (uint32_t)(u_e->size / (uint64_t)m->n_expert),
            .down_off = ec_file_offset(d_e->part, d_e->offset),
            .down_bytes = d_e->expert_stride ? d_e->expert_stride : (uint32_t)(d_e->size / (uint64_t)m->n_expert),
        };
    }
}

void model_nc_load_layers(model *m, const gguf *g, const arch_params *ap, expert_layer_spec *specs) {
    char buf[160];
    for (int il = 0; il < m->n_layer; il++) {
        layer *l = &m->layers[il];
        l->recurrent = !ap->nc.is_attn[il];
#define F32(field, t) (arch_tensor_name(m->arch, buf, sizeof buf, il, t), l->field = model_load_f32_from(m, g, -1, buf))
#define MAT(field, t) (arch_tensor_name(m->arch, buf, sizeof buf, il, t), model_load_matrix_from(m, g, -1, buf, &l->field))
        F32(attn_norm, ARCH_T_ATTN_NORM);
        F32(hc_attn_read, ARCH_T_HC_ATTN_READ);
        F32(hc_attn_write, ARCH_T_HC_ATTN_WRITE);
        F32(hc_attn_mix, ARCH_T_HC_ATTN_MIX);

        if (l->recurrent) {
            MAT(wq, ARCH_T_ATTN_Q);
            MAT(wk, ARCH_T_ATTN_K);
            MAT(wv, ARCH_T_ATTN_V);
            MAT(ssm_out, ARCH_T_SSM_OUT);
            MAT(wqkv_gate, ARCH_T_SSM_GATE);
            F32(ssm_conv1d, ARCH_T_SSM_CONV1D);
            MAT(ssm_alpha, ARCH_T_SSM_ALPHA);
            MAT(ssm_beta, ARCH_T_SSM_BETA);
            F32(ssm_a, ARCH_T_SSM_A);
            F32(ssm_dt, ARCH_T_SSM_DT);
            F32(ssm_norm, ARCH_T_SSM_NORM);
        } else {
            nc_load_mqa_dsa(m, l, g, -1, il);
        }

        if (ap->nc.n_ff_dense[il] > 0 || ap->nc.n_ff_exp[il] > 0) {
            l->nc_has_ffn = 1;
            F32(ffn_norm, ARCH_T_FFN_NORM);
            F32(hc_ffn_read, ARCH_T_HC_FFN_READ);
            F32(hc_ffn_write, ARCH_T_HC_FFN_WRITE);
            F32(hc_ffn_mix, ARCH_T_HC_FFN_MIX);
            if (ap->nc.n_ff_exp[il] > 0) {
                l->nc_is_moe = 1;
                nc_load_moe_dense(m, l, g, -1, il, 0);
                nc_fill_exps_meta(m, l, g, il, &specs[il]);
            } else {
                MAT(ffn_up, ARCH_T_FFN_UP);
                MAT(ffn_down, ARCH_T_FFN_DOWN);
            }
        }
#undef F32
#undef MAT
    }
}

// ---- Math helpers ---------------------------------------------------------------------------------------------------------

static inline float nc_softplus(float z) { return z > 20.0f ? z : log1pf(expf(z)); }

static inline float nc_relu_sqr_clamped(float x, float limit) {
    if (x <= 0.0f) return 0.0f;
    const float c = limit > 0.0f ? limit * tanhf(x / limit) : x;
    return c * c;
}

static void nc_layer_norm(int dim, float *y, const float *x, const float *w, const float *b, float eps) {
    double sum = 0.0;
    for (int i = 0; i < dim; i++) sum += (double)x[i];
    const double mean = sum / (double)dim;
    double var = 0.0;
    for (int i = 0; i < dim; i++) {
        const double d = (double)x[i] - mean;
        var += d * d;
    }
    const float inv = 1.0f / sqrtf((float)(var / (double)dim) + eps);
    for (int i = 0; i < dim; i++) y[i] = ((float)((double)x[i] - mean)) * inv * w[i] + b[i];
}

static void nc_l2_norm(int dim, float *x, float eps) {
    double sum = 0.0;
    for (int i = 0; i < dim; i++) sum += (double)(x[i] * x[i]);
    const float inv = 1.0f / sqrtf((float)sum + eps);
    for (int i = 0; i < dim; i++) x[i] *= inv;
}

// ---- Static 3-stream wide residual ----------------------------------------------------------------------------------------

typedef struct {
    const float *streams; // [n][3][E]
    const float *w_read;  // [3]
    const float *w_norm;  // [E]
    float *out;           // [n][E]
    int E;
    float eps;
} hc_read_ctx;

static void hc_read_task(void *arg, int t, int thread) {
    (void)thread;
    hc_read_ctx *c = arg;
    const int E = c->E;
    const float *s0 = c->streams + (size_t)t * 3 * (size_t)E;
    const float *s1 = s0 + E;
    const float *s2 = s1 + E;
    float *o = c->out + (size_t)t * (size_t)E;
    const float w0 = c->w_read[0], w1 = c->w_read[1], w2 = c->w_read[2];
    for (int j = 0; j < E; j++) o[j] = w0 * s0[j] + w1 * s1[j] + w2 * s2[j];
    model_rms_norm_mul(E, o, o, c->w_norm, c->eps);
}

static void nc_hc_read_norm(model *m, const float *streams, int n, const float *w_read, const float *w_norm, float *out) {
    hc_read_ctx c = {streams, w_read, w_norm, out, m->n_embd, m->rms_eps};
    if (n > 1) pool_run(m->pool, hc_read_task, &c, n);
    else hc_read_task(&c, 0, 0);
}

typedef struct {
    float *streams;        // [n][3][E]
    const float *mix;      // [3][3], row-major: mix[out_s * 3 + in_k]
    const float *w_write;  // [3]
    const float *update;   // [n][E]
    int E;
} hc_write_ctx;

static void hc_write_task(void *arg, int t, int thread) {
    (void)thread;
    hc_write_ctx *c = arg;
    const int E = c->E;
    float *s0 = c->streams + (size_t)t * 3 * (size_t)E;
    float *s1 = s0 + E;
    float *s2 = s1 + E;
    const float *u = c->update + (size_t)t * (size_t)E;
    const float *mx = c->mix;
    const float ww0 = c->w_write[0], ww1 = c->w_write[1], ww2 = c->w_write[2];
    for (int j = 0; j < E; j++) {
        const float a0 = s0[j], a1 = s1[j], a2 = s2[j], uj = u[j];
        s0[j] = mx[0] * a0 + mx[1] * a1 + mx[2] * a2 + ww0 * uj;
        s1[j] = mx[3] * a0 + mx[4] * a1 + mx[5] * a2 + ww1 * uj;
        s2[j] = mx[6] * a0 + mx[7] * a1 + mx[8] * a2 + ww2 * uj;
    }
}

static void nc_hc_write(model *m, float *streams, int n, const float *mix, const float *w_write, const float *update) {
    hc_write_ctx c = {streams, mix, w_write, update, m->n_embd};
    if (n > 1) pool_run(m->pool, hc_write_task, &c, n);
    else hc_write_task(&c, 0, 0);
}

// ---- GDP (3-step rank-1 Gated DeltaNet on rectangular [h][v][d] state) ----------------------------------------------------

typedef struct {
    const float *ssm_conv1d; // [channels][K]
    const float *in;         // [channels][K - 1 + n]
    float *out;              // [n][channels]
    int n, K, channels;
} nc_conv_ctx;

static void nc_conv_task(void *arg, int task, int thread) {
    (void)thread;
    nc_conv_ctx *c = arg;
    const int cols = c->K - 1 + c->n;
    const int c0 = task * 256;
    const int c1 = c0 + 256 < c->channels ? c0 + 256 : c->channels;
    for (int ch = c0; ch < c1; ch++) {
        const float *w = c->ssm_conv1d + (size_t)ch * (size_t)c->K;
        const float *s = c->in + (size_t)ch * (size_t)cols;
        for (int t = 0; t < c->n; t++) {
            float acc = 0.0f;
            for (int k = 0; k < c->K; k++) acc += s[t + k] * w[k];
            c->out[(size_t)t * (size_t)c->channels + (size_t)ch] = acc;
        }
    }
}

typedef struct {
    model *m;
    slot_state *st;
    int n, n_keep, h, d, v, r, channels;
    const float *conv;  // [n][channels], after silu and L2 norm
    const float *gamma; // [n][h]
    const float *beta;  // [n][r][h]
    float *out;         // [n][h][v]
} nc_gdp_ctx;

static void nc_gdp_head_task(void *arg, int head, int thread) {
    (void)thread;
    nc_gdp_ctx *c = arg;
    const int h = c->h, d = c->d, v = c->v, r = c->r, ch = c->channels;
    const size_t state_bytes = (size_t)v * (size_t)d * sizeof(float);
    const size_t snap_head = (size_t)head * state_bytes;
    float *state = c->st->dn_state + (size_t)head * (size_t)v * (size_t)d;
    const float scale = 1.0f / sqrtf((float)d);
    float delta[64]; // v == 64

    if (c->n_keep == c->n && c->st->dn_snap)
        memcpy((char *)c->st->dn_snap + (size_t)(c->n - 1) * c->m->dn_bytes + snap_head, state, state_bytes);

    for (int t = 0; t < c->n; t++) {
        const float *row = c->conv + (size_t)t * (size_t)ch;
        // Decay applied ONLY on step 0
        vec_scale(v * d, state, expf(c->gamma[(size_t)t * (size_t)h + (size_t)head]));
        for (int u = 0; u < r; u++) {
            const float *ku = row + (size_t)h * (size_t)d + (size_t)(u * h + head) * (size_t)d;
            const float *vu = row + (size_t)h * (size_t)d * (size_t)(1 + r) + (size_t)(u * h + head) * (size_t)v;
            const float bu = c->beta[((size_t)t * (size_t)r + (size_t)u) * (size_t)h + (size_t)head];
            for (int j = 0; j < v; j++) delta[j] = (vu[j] - vec_dot(d, state + (size_t)j * (size_t)d, ku)) * bu;
            for (int j = 0; j < v; j++) vec_mad(d, state + (size_t)j * (size_t)d, ku, delta[j]);
        }
        // Query read ONLY after final step r - 1
        const float *qt = row + (size_t)head * (size_t)d;
        float *o = c->out + ((size_t)t * (size_t)h + (size_t)head) * (size_t)v;
        for (int j = 0; j < v; j++) o[j] = vec_dot(d, state + (size_t)j * (size_t)d, qt) * scale;

        const int undo = c->n - 1 - t;
        if (undo >= 1 && undo <= c->n_keep && c->st->dn_snap)
            memcpy((char *)c->st->dn_snap + (size_t)(undo - 1) * c->m->dn_bytes + snap_head, state, state_bytes);
    }
}

static void nc_gdp(model *m, layer *l, slot_state *st, const float *x, int n, int n_keep, float *out) {
    const size_t mark = m->arena_used;
    const int h = m->ssm_groups, d = m->ssm_state, v = m->ssm_inner / h, r = m->nc.n_householder, K = m->ssm_kernel;
    const int hd = h * d, hv = h * v, channels = h * (d + r * (d + v));

    float *qo = model_arena_alloc(m, (size_t)n * (size_t)hd * 4);
    float *ko = model_arena_alloc(m, (size_t)n * (size_t)hd * (size_t)r * 4);
    float *vo = model_arena_alloc(m, (size_t)n * (size_t)hv * (size_t)r * 4);
    model_mat_mul(m, &l->wq, x, n, qo);
    model_mat_mul(m, &l->wk, x, n, ko);
    model_mat_mul(m, &l->wv, x, n, vo);

    float *qkv = model_arena_alloc(m, (size_t)n * (size_t)channels * 4);
    for (int t = 0; t < n; t++) {
        float *dst = qkv + (size_t)t * (size_t)channels;
        memcpy(dst, qo + (size_t)t * (size_t)hd, (size_t)hd * 4);
        memcpy(dst + hd, ko + (size_t)t * (size_t)hd * (size_t)r, (size_t)hd * (size_t)r * 4);
        memcpy(dst + hd * (1 + r), vo + (size_t)t * (size_t)hv * (size_t)r, (size_t)hv * (size_t)r * 4);
    }

    const int cols = K - 1 + n;
    float *conv_in = model_arena_alloc(m, (size_t)channels * (size_t)cols * 4);
    for (int ch = 0; ch < channels; ch++) {
        float *row = conv_in + (size_t)ch * (size_t)cols;
        memcpy(row, st->conv_state + (size_t)ch * (size_t)(K - 1), (size_t)(K - 1) * 4);
        for (int t = 0; t < n; t++) row[K - 1 + t] = qkv[(size_t)t * (size_t)channels + (size_t)ch];
        memcpy(st->conv_state + (size_t)ch * (size_t)(K - 1), row + n, (size_t)(K - 1) * 4);
        for (int k = 1; k <= n_keep; k++)
            memcpy((char *)st->conv_snap + (size_t)(k - 1) * m->conv_bytes + (size_t)ch * (size_t)(K - 1) * 4, row + n - k, (size_t)(K - 1) * 4);
    }

    float *conv = model_arena_alloc(m, (size_t)n * (size_t)channels * 4);
    nc_conv_ctx cc = {l->ssm_conv1d, conv_in, conv, n, K, channels};
    pool_run(m->pool, nc_conv_task, &cc, (channels + 255) / 256);
    vec_silu(n * channels, conv, conv);

    // L2-normalize q and each k[u] with eps = 1e-6f
    for (int t = 0; t < n; t++) {
        float *row = conv + (size_t)t * (size_t)channels;
        for (int head = 0; head < h; head++) nc_l2_norm(d, row + (size_t)head * (size_t)d, 1e-6f);
        for (int u = 0; u < r; u++)
            for (int head = 0; head < h; head++)
                nc_l2_norm(d, row + (size_t)hd + (size_t)(u * h + head) * (size_t)d, 1e-6f);
    }

    float *beta = model_arena_alloc(m, (size_t)n * (size_t)h * (size_t)r * 4);
    model_mat_mul(m, &l->ssm_beta, x, n, beta);
    vec_sigmoid(n * h * r, beta, beta);

    float *gamma = model_arena_alloc(m, (size_t)n * (size_t)h * 4);
    model_mat_mul(m, &l->ssm_alpha, x, n, gamma);
    for (int t = 0; t < n; t++) {
        for (int head = 0; head < h; head++) {
            float g = nc_softplus(gamma[t * h + head] + l->ssm_dt[head]) * l->ssm_a[head];
            if (m->nc.ssm_decay_min < 0.0f) {
                if (g < m->nc.ssm_decay_min) g = m->nc.ssm_decay_min;
                if (g > 0.0f) g = 0.0f;
            }
            gamma[t * h + head] = g;
        }
    }

    float *attn = model_arena_alloc(m, (size_t)n * (size_t)hv * 4);
    nc_gdp_ctx gc = {m, st, n, n_keep, h, d, v, r, channels, conv, gamma, beta, attn};
    pool_run(m->pool, nc_gdp_head_task, &gc, h);

    float *z = model_arena_alloc(m, (size_t)n * (size_t)hv * 4);
    model_mat_mul(m, &l->wqkv_gate, x, n, z);
    vec_silu(n * hv, z, z);
    for (int i = 0; i < n * hv; i++) attn[i] *= z[i];

    for (int t = 0; t < n; t++) {
        for (int head = 0; head < h; head++) {
            float *ah = attn + ((size_t)t * (size_t)h + (size_t)head) * (size_t)v;
            model_rms_norm_mul(v, ah, ah, NULL, m->rms_eps);
            const float *sw = l->ssm_norm + (size_t)head * (size_t)v;
            for (int j = 0; j < v; j++) ah[j] *= sw[j];
        }
    }
    model_mat_mul(m, &l->ssm_out, attn, n, out);
    m->arena_used = mark;
}

// ---- NoPE MQA + token-level DSA lightning indexer -------------------------------------------------------------------------

typedef struct {
    float score;
    int idx;
} nc_score_item;

static int cmp_score_desc(const void *a, const void *b) {
    const nc_score_item *x = a, *y = b;
    if (x->score > y->score) return -1;
    if (x->score < y->score) return 1;
    return x->idx - y->idx;
}

static int cmp_int_asc(const void *a, const void *b) {
    const int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

static void nc_mqa_dsa(model *m, layer *l, slot_state *st, const float *x, int n, int pos0, float *out) {
    const size_t mark = m->arena_used;
    const int E = m->n_embd, H = m->n_head, D = m->head_dim, id = m->idx_dim, ih = m->idx_heads;
    const int top_k = m->nc.idx_top_k;

    float *q = model_arena_alloc(m, (size_t)n * (size_t)H * (size_t)D * 4);
    float *k = model_arena_alloc(m, (size_t)n * (size_t)D * 4);
    float *v = model_arena_alloc(m, (size_t)n * (size_t)D * 4);
    model_mat_mul(m, &l->wq, x, n, q);
    model_mat_mul(m, &l->wk, x, n, k);
    model_mat_mul(m, &l->wv, x, n, v);

    for (int t = 0; t < n; t++) {
        f32_to_f16(D, kv_key(m, st, 0, pos0 + t), k + (size_t)t * (size_t)D);
        for (int sl = 0; sl < D / MIX_DIMS_PER_TASK; sl++)
            f32_to_f16(MIX_DIMS_PER_TASK, kv_value(m, st, 0, sl, pos0 + t), v + (size_t)t * (size_t)D + (size_t)sl * MIX_DIMS_PER_TASK);
    }

    // Store token-level normalized indexer keys (F16) into st->idx_raw
    float *ik = model_arena_alloc(m, (size_t)n * (size_t)id * 4);
    model_mat_mul(m, &l->idx_k, x, n, ik);
    for (int t = 0; t < n; t++) {
        float *row = ik + (size_t)t * (size_t)id;
        nc_layer_norm(id, row, row, l->idx_k_norm, l->idx_k_norm_b, m->nc.ln_eps);
        f32_to_f16(id, st->idx_raw + (size_t)(pos0 + t) * (size_t)id, row);
    }

    float *iq = NULL, *iw = NULL;
    nc_score_item *scores = NULL;
    int *cells = NULL;
    float *krow = NULL;
    const int need_sparse = (pos0 + n) > top_k;
    if (need_sparse) {
        float *xln = model_arena_alloc(m, (size_t)n * (size_t)E * 4);
        for (int t = 0; t < n; t++)
            nc_layer_norm(E, xln + (size_t)t * (size_t)E, x + (size_t)t * (size_t)E, l->idx_q_norm, l->idx_q_norm_b, m->nc.ln_eps);
        iq = model_arena_alloc(m, (size_t)n * (size_t)ih * (size_t)id * 4);
        iw = model_arena_alloc(m, (size_t)n * (size_t)ih * 4);
        model_mat_mul(m, &l->idx_q, xln, n, iq);
        model_mat_mul(m, &l->idx_proj, x, n, iw);
        const float wscale = 1.0f / sqrtf((float)(ih * id));
        for (int i = 0; i < n * ih; i++) iw[i] *= wscale;
        scores = model_arena_alloc(m, (size_t)(pos0 + n) * sizeof(nc_score_item));
        cells = model_arena_alloc(m, (size_t)top_k * sizeof(int));
        krow = model_arena_alloc(m, (size_t)id * 4);
    }

    float *a = model_arena_alloc(m, (size_t)n * (size_t)H * (size_t)D * 4);
    for (int t = 0; t < n; t++) {
        const int pos = pos0 + t;
        const int n_kv = pos + 1;
        if (!need_sparse || n_kv <= top_k) {
            model_attn_scan(m, st, q + (size_t)t * (size_t)H * (size_t)D, pos, NULL, 0, a + (size_t)t * (size_t)H * (size_t)D);
        } else {
            const float *q_t = iq + (size_t)t * (size_t)ih * (size_t)id;
            const float *w_t = iw + (size_t)t * (size_t)ih;
            for (int c = 0; c < n_kv; c++) {
                f16_to_f32(id, krow, st->idx_raw + (size_t)c * (size_t)id);
                float sc = 0.0f;
                for (int head = 0; head < ih; head++) {
                    const float qk = vec_dot(id, q_t + (size_t)head * (size_t)id, krow);
                    if (qk > 0.0f) sc += qk * w_t[head];
                }
                scores[c] = (nc_score_item){sc, c};
            }
            qsort(scores, (size_t)n_kv, sizeof(nc_score_item), cmp_score_desc);
            for (int i = 0; i < top_k; i++) cells[i] = scores[i].idx;
            qsort(cells, (size_t)top_k, sizeof(int), cmp_int_asc);
            model_attn_scan(m, st, q + (size_t)t * (size_t)H * (size_t)D, pos, cells, top_k, a + (size_t)t * (size_t)H * (size_t)D);
        }
    }
    model_mat_mul(m, &l->wo, a, n, out);
    m->arena_used = mark;
}

// ---- Dense FFN & Shortcut Latent MoE (non-gated clamped ReLU^2) -----------------------------------------------------------

static void nc_dense_ffn(model *m, layer *l, const float *x, int n, float *out) {
    const size_t mark = m->arena_used;
    const int F = l->ffn_up.n_out;
    float *h = model_arena_alloc(m, (size_t)n * (size_t)F * 4);
    model_mat_mul(m, &l->ffn_up, x, n, h);
    const float limit = m->nc.relu_clamp;
    for (int i = 0; i < n * F; i++) h[i] = nc_relu_sqr_clamped(h[i], limit);
    model_mat_mul(m, &l->ffn_down, h, n, out);
    m->arena_used = mark;
}

typedef struct {
    int token, slot;
} nc_moe_entry;

typedef struct {
    const layer *l;
    const expert_ptrs *ptrs;
    const int *exp_pos;
    const int *exp_off;
    const int *exp_cnt;
    const nc_moe_entry *entries;
    const uint8_t *xq;
    size_t q_up, q_down;
    int d_lat, f_exp, K;
    float limit;
    float *exp_out; // [n * K][d_lat]
} nc_moe_work;

static inline void nc_xe2_split_expert(uint32_t type, const uint8_t *base, int n_in, int n_rows,
                                       const uint8_t **p0, const uint8_t **p1, const uint8_t **p2,
                                       size_t *r0, size_t *r1, size_t *r2) {
    *r0 = xe2_plane_row_bytes(type, 0, n_in);
    *r1 = xe2_plane_row_bytes(type, 1, n_in);
    *r2 = xe2_plane_row_bytes(type, 2, n_in);
    const uint64_t o1 = xe2_align_up((uint64_t)n_rows * *r0, 64);
    const uint64_t o2 = o1 + xe2_align_up((uint64_t)n_rows * *r1, 64);
    *p0 = base;
    *p1 = *r1 ? base + o1 : NULL;
    *p2 = *r2 ? base + o2 : NULL;
}

static void nc_moe_expert_task(void *arg, int ei, int thread) {
    (void)thread;
    nc_moe_work *w = arg;
    const int off = w->exp_off[ei], cnt = w->exp_cnt[ei];
    const layer *l = w->l;
    const expert_ptrs *e = &w->ptrs[ei];
    const int d_lat = w->d_lat, f = w->f_exp;
    const int up_xe2 = gguf_is_xe2(l->type_up), dn_xe2 = gguf_is_xe2(l->type_down);
    const uint8_t *up0 = NULL, *up1 = NULL, *up2 = NULL, *dn0 = NULL, *dn1 = NULL, *dn2 = NULL;
    size_t ur0 = 0, ur1 = 0, ur2 = 0, dr0 = 0, dr1 = 0, dr2 = 0;
    if (up_xe2) nc_xe2_split_expert(l->type_up, e->up, d_lat, f, &up0, &up1, &up2, &ur0, &ur1, &ur2);
    if (dn_xe2) nc_xe2_split_expert(l->type_down, e->down, f, d_lat, &dn0, &dn1, &dn2, &dr0, &dr1, &dr2);
    float *hbuf = xmalloc((size_t)f * 4);
    uint8_t *qdown = xmalloc(w->q_down);

    for (int i = 0; i < cnt; i++) {
        const nc_moe_entry me = w->entries[off + i];
        const uint8_t *qx = w->xq + (size_t)me.token * w->q_up;
        for (int r = 0; r < f; r++) {
            const float u = up_xe2
                ? xe2_dot(l->type_up, d_lat, up0 + (size_t)r * ur0, up1 ? up1 + (size_t)r * ur1 : NULL, up2 ? up2 + (size_t)r * ur2 : NULL, qx)
                : l->dot_up(d_lat, e->up + (size_t)r * l->row_up, qx);
            hbuf[r] = nc_relu_sqr_clamped(u, w->limit);
        }
        quant_input(l->type_down, hbuf, qdown, f);
        float *dst = w->exp_out + ((size_t)me.token * (size_t)w->K + (size_t)me.slot) * (size_t)d_lat;
        for (int r = 0; r < d_lat; r++)
            dst[r] = dn_xe2
                ? xe2_dot(l->type_down, f, dn0 + (size_t)r * dr0, dn1 ? dn1 + (size_t)r * dr1 : NULL, dn2 ? dn2 + (size_t)r * dr2 : NULL, qdown)
                : l->dot_down(f, e->down + (size_t)r * l->row_down, qdown);
    }
    free(qdown);
    free(hbuf);
}

static void nc_moe(model *m, layer *l, int il, int si, const float *x_shared, const float *x_routed, int n, float *out) {
    const size_t mark = m->arena_used;
    const int E = m->n_embd, E_exp = m->n_expert, K = m->n_used, d_lat = m->nc.moe_latent, f = l->up_shexp.n_out;
    const float limit = m->nc.relu_clamp;

    // 1. Router logits -> sigmoid -> score/logit bias -> top-K -> gather unbiased -> renorm -> scale
    float *logits = model_arena_alloc(m, (size_t)n * (size_t)E_exp * 4);
    model_mat_mul(m, &l->gate_inp, x_routed, n, logits);

    int *ids = model_arena_alloc(m, (size_t)n * (size_t)K * sizeof(int));
    float *ws = model_arena_alloc(m, (size_t)n * (size_t)K * 4);
    float *probs = model_arena_alloc(m, (size_t)E_exp * 4);
    int *seen = model_arena_alloc(m, (size_t)E_exp * sizeof(int));
    memset(seen, 0, (size_t)E_exp * sizeof(int));

    for (int t = 0; t < n; t++) {
        const float *lg = logits + (size_t)t * (size_t)E_exp;
        vec_sigmoid(E_exp, probs, lg);
        int chosen[64]; // K <= 64
        for (int k = 0; k < K; k++) {
            int best = -1;
            float best_v = -INFINITY;
            for (int e = 0; e < E_exp; e++) {
                int dup = 0;
                for (int j = 0; j < k; j++) if (chosen[j] == e) { dup = 1; break; }
                if (dup) continue;
                const float sv = (m->nc.router_bias_on_logits ? lg[e] : probs[e]) + l->exp_probs_b[e];
                if (sv > best_v) { best_v = sv; best = e; }
            }
            chosen[k] = best;
            ids[t * K + k] = best;
            ws[t * K + k] = probs[best];
            seen[best] = 1;
            if (il < m->n_layer) m->expert_counts[(size_t)il * (size_t)E_exp + (size_t)best]++;
            else m->head_used[best] = 1;
        }
        if (m->nc.exp_weights_norm) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) sum += ws[t * K + k];
            if (sum < 6.103515625e-5f) sum = 6.103515625e-5f;
            for (int k = 0; k < K; k++) ws[t * K + k] /= sum;
        }
        for (int k = 0; k < K; k++) ws[t * K + k] *= m->nc.exp_weights_scale;
        if (m->dbg_experts && il < m->n_layer) fwrite(ids + t * K, sizeof(int), (size_t)K, m->dbg_experts);
    }

    // 2. Latent down projection + quantize for routed experts
    float *lat_in = model_arena_alloc(m, (size_t)n * (size_t)d_lat * 4);
    model_mat_mul(m, &l->ffn_latent_down, x_routed, n, lat_in);

    const size_t q_up = quant_input_bytes(l->type_up, d_lat);
    const size_t q_down = quant_input_bytes(l->type_down, f);
    uint8_t *xq = model_arena_alloc(m, q_up * (size_t)n);
    for (int t = 0; t < n; t++) quant_input(l->type_up, lat_in + (size_t)t * (size_t)d_lat, xq + (size_t)t * q_up, d_lat);

    // 3. Group active experts
    int *unique_ids = model_arena_alloc(m, (size_t)E_exp * sizeof(int));
    int *exp_idx = model_arena_alloc(m, (size_t)E_exp * sizeof(int));
    int n_active = 0;
    for (int e = 0; e < E_exp; e++) {
        if (seen[e]) { exp_idx[e] = n_active; unique_ids[n_active++] = e; }
        else exp_idx[e] = -1;
    }
    int *exp_cnt = model_arena_alloc(m, (size_t)n_active * sizeof(int));
    int *exp_off = model_arena_alloc(m, (size_t)n_active * sizeof(int));
    memset(exp_cnt, 0, (size_t)n_active * sizeof(int));
    for (int i = 0; i < n * K; i++) exp_cnt[exp_idx[ids[i]]]++;
    int cur_off = 0;
    for (int ei = 0; ei < n_active; ei++) { exp_off[ei] = cur_off; cur_off += exp_cnt[ei]; }
    int *fill = model_arena_alloc(m, (size_t)n_active * sizeof(int));
    memcpy(fill, exp_off, (size_t)n_active * sizeof(int));
    nc_moe_entry *entries = model_arena_alloc(m, (size_t)(n * K) * sizeof(nc_moe_entry));
    for (int t = 0; t < n; t++) {
        for (int k = 0; k < K; k++) {
            const int ei = exp_idx[ids[t * K + k]];
            entries[fill[ei]++] = (nc_moe_entry){t, k};
        }
    }

    expert_ptrs *ptrs = model_arena_alloc(m, (size_t)n_active * sizeof(expert_ptrs));
    expert_cache *cache = NULL;
    if (il == m->head) {
        for (int ei = 0; ei < n_active; ei++) {
            const int e = unique_ids[ei];
            ptrs[ei] = (expert_ptrs){.gate = NULL, .up = l->mem_up + (size_t)e * l->expert_bytes_up, .down = l->mem_down + (size_t)e * l->expert_bytes_down};
        }
    } else {
        cache = m->caches[m->layer_cache[il]];
        ec_acquire(cache, m->visit_local[si], unique_ids, n_active, n >= SCAN_MIN_TOKENS, ptrs);
    }

    float *exp_out = model_arena_alloc(m, (size_t)n * (size_t)K * (size_t)d_lat * 4);
    nc_moe_work work = {l, ptrs, unique_ids, exp_off, exp_cnt, entries, xq, q_up, q_down, d_lat, f, K, limit, exp_out};
    if (n_active > 1) pool_run(m->pool, nc_moe_expert_task, &work, n_active);
    else if (n_active == 1) nc_moe_expert_task(&work, 0, 0);
    if (cache) ec_release(cache);

    // 4. Weighted combine in latent space -> RMSNorm -> latent up
    float *lat_out = model_arena_alloc(m, (size_t)n * (size_t)d_lat * 4);
    for (int t = 0; t < n; t++) {
        float *dst = lat_out + (size_t)t * (size_t)d_lat;
        memset(dst, 0, (size_t)d_lat * 4);
        for (int k = 0; k < K; k++) {
            const float wk = ws[t * K + k];
            const float *src = exp_out + ((size_t)t * (size_t)K + (size_t)k) * (size_t)d_lat;
            vec_mad(d_lat, dst, src, wk);
        }
        model_rms_norm_mul(d_lat, dst, dst, l->ffn_routed_norm, m->rms_eps);
    }
    float *routed = model_arena_alloc(m, (size_t)n * (size_t)E * 4);
    model_mat_mul(m, &l->ffn_latent_up, lat_out, n, routed);

    // 5. Shared expert on x_shared (post-mixer residual)
    float *sh = model_arena_alloc(m, (size_t)n * (size_t)f * 4);
    model_mat_mul(m, &l->up_shexp, x_shared, n, sh);
    for (int i = 0; i < n * f; i++) sh[i] = nc_relu_sqr_clamped(sh[i], limit);
    model_mat_mul(m, &l->down_shexp, sh, n, out);
    for (int i = 0; i < n * E; i++) out[i] += routed[i];
    m->arena_used = mark;
}

// ---- Trunk forward --------------------------------------------------------------------------------------------------------

float *model_nc_forward(struct model *m, const float *emb, int n, int n_output, int n_keep, int pos0) {
    const int E = m->n_embd, S = m->nc.n_stream;
    float *streams = model_arena_alloc(m, (size_t)n * (size_t)S * (size_t)E * 4);
    for (int t = 0; t < n; t++)
        for (int s = 0; s < S; s++)
            memcpy(streams + ((size_t)t * (size_t)S + (size_t)s) * (size_t)E, emb + (size_t)t * (size_t)E, (size_t)E * 4);

    const size_t mark_layer = m->arena_used;
    for (int il = 0; il < m->n_layer; il++) {
        m->arena_used = mark_layer;
        layer *l = &m->layers[il];
        slot_state *st = &m->slots[m->sched[il].slot];
        float *cur = model_arena_alloc(m, (size_t)n * (size_t)E * 4);
        float *blk = model_arena_alloc(m, (size_t)n * (size_t)E * 4);
        nc_hc_read_norm(m, streams, n, l->hc_attn_read, l->attn_norm, cur);

        // Shortcut MoE reads from the PRE-mixer residual streams
        float *shortcut = NULL;
        if (l->nc_is_moe) {
            shortcut = model_arena_alloc(m, (size_t)n * (size_t)E * 4);
            nc_hc_read_norm(m, streams, n, l->hc_moe_read, l->ffn_pre_exp_norm, shortcut);
        }

        if (l->recurrent) nc_gdp(m, l, st, cur, n, n_keep, blk);
        else nc_mqa_dsa(m, l, st, cur, n, pos0, blk);
        nc_hc_write(m, streams, n, l->hc_attn_mix, l->hc_attn_write, blk);

        if (l->nc_has_ffn) {
            nc_hc_read_norm(m, streams, n, l->hc_ffn_read, l->ffn_norm, cur);
            if (l->nc_is_moe) nc_moe(m, l, il, il, cur, shortcut, n, blk);
            else nc_dense_ffn(m, l, cur, n, blk);
            nc_hc_write(m, streams, n, l->hc_ffn_mix, l->hc_ffn_write, blk);
        }

        if (m->dbg_layer) {
            // llama.cpp stores streams as [n_stream=3, n_embd * n_tokens] -> [t][j][s]
            for (int t = 0; t < n; t++) {
                const float *st_t = streams + (size_t)t * (size_t)S * (size_t)E;
                for (int j = 0; j < E; j++) {
                    float vals[3] = {st_t[j], st_t[E + j], st_t[2 * E + j]};
                    fwrite(vals, sizeof(float), 3, m->dbg_layer);
                }
            }
        }
    }

    m->arena_used = mark_layer;
    float *out = model_arena_alloc(m, (size_t)n_output * (size_t)E * 4);
    nc_hc_read_norm(m, streams + (size_t)(n - n_output) * (size_t)S * (size_t)E, n_output, m->hc_head_read, m->output_norm, out);
    return out;
}

// ---- MTP draft head (loaded from companion --draft-model or combined file) ------------------------------------------------

static void nc_mtp_load(model *m, const gguf *g, int n_ubatch) {
    const gguf *dg = m->draft_g ? m->draft_g : g;
    const int fd_ov = m->draft_g ? m->draft_fd : -1;
    const int il = m->nc.mtp_il;
    layer *l = &m->layers[m->head];
    char buf[160];

    l->recurrent = 0;
    l->nc_has_ffn = 1;
    l->nc_is_moe = 1;
    l->attn_norm = model_load_f32_from(m, dg, fd_ov, arch_tensor_name(m->arch, buf, sizeof buf, il, ARCH_T_ATTN_NORM));
    l->ffn_norm = model_load_f32_from(m, dg, fd_ov, arch_tensor_name(m->arch, buf, sizeof buf, il, ARCH_T_FFN_NORM));
    model_load_matrix_from(m, dg, fd_ov, arch_tensor_name(m->arch, buf, sizeof buf, il, ARCH_T_MTP_EH_PROJ), &m->eh_proj);
    m->enorm = model_load_f32_from(m, dg, fd_ov, arch_tensor_name(m->arch, buf, sizeof buf, il, ARCH_T_MTP_ENORM));
    m->hnorm = model_load_f32_from(m, dg, fd_ov, arch_tensor_name(m->arch, buf, sizeof buf, il, ARCH_T_MTP_HNORM));
    m->shared_head_norm = model_load_f32_from(m, dg, fd_ov, arch_tensor_name(m->arch, buf, sizeof buf, il, ARCH_T_MTP_SHARED_HEAD_NORM));

    nc_load_mqa_dsa(m, l, dg, fd_ov, il);
    nc_load_moe_dense(m, l, dg, fd_ov, il, 1);
    nc_fill_exps_meta(m, l, dg, il, NULL);

    const gguf_tensor *u_e = nc_need(dg, arch_tensor_name(m->arch, buf, sizeof buf, il, ARCH_T_UP_EXPS));
    const gguf_tensor *d_e = nc_need(dg, arch_tensor_name(m->arch, buf, sizeof buf, il, ARCH_T_DOWN_EXPS));
    l->expert_bytes_gate = 0;
    l->expert_bytes_up = u_e->expert_stride ? u_e->expert_stride : (size_t)(u_e->size / (uint64_t)m->n_expert);
    l->expert_bytes_down = d_e->expert_stride ? d_e->expert_stride : (size_t)(d_e->size / (uint64_t)m->n_expert);
    l->mem_gate = NULL;
    l->mem_up = map_shared(u_e->size);
    l->mem_down = map_shared(d_e->size);
    l->mem_bytes[0] = 0;
    l->mem_bytes[1] = u_e->size;
    l->mem_bytes[2] = d_e->size;
    model_load_read_bytes(m, fd_ov >= 0 ? fd_ov : m->part_fd[u_e->part], l->mem_up, u_e->size, u_e->offset);
    model_load_read_bytes(m, fd_ov >= 0 ? fd_ov : m->part_fd[d_e->part], l->mem_down, d_e->size, d_e->offset);
    m->resident += u_e->size + d_e->size;

    m->mtp_pending = xcalloc((size_t)m->h_width, sizeof(float));
    m->mtp_rows = xmalloc((size_t)(n_ubatch + 1) * (size_t)m->h_width * sizeof(float));
    m->mtp_batch_tokens = xmalloc((size_t)n_ubatch * sizeof(int));
}

static void nc_mtp_free(model *m) {
    free(m->mtp_pending);
    free(m->mtp_rows);
    free(m->mtp_batch_tokens);
    m->mtp_pending = m->mtp_rows = NULL;
    m->mtp_batch_tokens = NULL;
}

static void nc_mtp_reset(model *m) {
    m->mtp_past = 0;
    m->mtp_epoch++;
    if (m->mtp_pending) memset(m->mtp_pending, 0, (size_t)m->h_width * sizeof(float));
}

static size_t nc_mtp_state_bytes(const model *m) { return (size_t)m->h_width * sizeof(float); }
static void nc_mtp_state_save(const model *m, void *dst) { memcpy(dst, m->mtp_pending, nc_mtp_state_bytes(m)); }
static void nc_mtp_state_load(model *m, const void *src, int n_past) {
    memcpy(m->mtp_pending, src, nc_mtp_state_bytes(m));
    m->mtp_past = n_past;
    m->mtp_epoch++;
}
static void nc_mtp_rollback(model *m) { m->mtp_past = m->n_past; }
static void nc_mtp_fill(model *m, int n_cells) {
    m->mtp_past = n_cells;
    m->mtp_epoch++;
}

static void nc_mtp_forward(model *m, const int *tokens, const float *h_in, int n, float *h_out, float *logits) {
    if (!m->mtp) die("the MTP head is not loaded");
    if (m->mtp_past + n > m->n_ctx) die("MTP context full: %d + %d > %d", m->mtp_past, n, m->n_ctx);
    if (m->gpu && gpu_nc_mtp(m, tokens, h_in, n, h_out, logits)) return;
    const int E = m->n_embd;
    layer *l = &m->layers[m->head];
    const model_timers saved = m->t;
    const double t0 = now_sec();

    m->arena_used = 0;
    float *concat = model_arena_alloc(m, (size_t)n * (size_t)E * 2 * 4);
    float *embd = model_arena_alloc(m, (size_t)E * 4);
    for (int t = 0; t < n; t++) {
        model_read_embed_row(m, tokens[t], embd);
        float *row = concat + (size_t)t * (size_t)E * 2;
        model_rms_norm_mul(E, row, embd, m->enorm, m->rms_eps);
        model_rms_norm_mul(E, row + E, h_in + (size_t)t * (size_t)E, m->hnorm, m->rms_eps);
    }
    float *x = model_arena_alloc(m, (size_t)n * (size_t)E * 4);
    model_mat_mul(m, &m->eh_proj, concat, n, x);

    float *cur = model_arena_alloc(m, (size_t)n * (size_t)E * 4);
    for (int t = 0; t < n; t++)
        model_rms_norm_mul(E, cur + (size_t)t * (size_t)E, x + (size_t)t * (size_t)E, l->attn_norm, m->rms_eps);
    float *attn = model_arena_alloc(m, (size_t)n * (size_t)E * 4);
    nc_mqa_dsa(m, l, &m->slots[m->head_slot], cur, n, m->mtp_past, attn);

    float *residual = model_arena_alloc(m, (size_t)n * (size_t)E * 4);
    for (int i = 0; i < n * E; i++) residual[i] = x[i] + attn[i];

    for (int t = 0; t < n; t++)
        model_rms_norm_mul(E, cur + (size_t)t * (size_t)E, residual + (size_t)t * (size_t)E, l->ffn_norm, m->rms_eps);
    const float *routed = cur;
    if (l->ffn_pre_exp_norm) {
        float *rb = model_arena_alloc(m, (size_t)n * (size_t)E * 4);
        for (int t = 0; t < n; t++)
            model_rms_norm_mul(E, rb + (size_t)t * (size_t)E, x + (size_t)t * (size_t)E, l->ffn_pre_exp_norm, m->rms_eps);
        routed = rb;
    }
    float *ff = model_arena_alloc(m, (size_t)n * (size_t)E * 4);
    nc_moe(m, l, m->head, -1, cur, routed, n, ff);

    float *tmp = model_arena_alloc(m, (size_t)E * 4);
    for (int t = 0; t < n; t++) {
        const float *r = residual + (size_t)t * (size_t)E;
        const float *f = ff + (size_t)t * (size_t)E;
        for (int i = 0; i < E; i++) tmp[i] = r[i] + f[i];
        model_rms_norm_mul(E, h_out + (size_t)t * (size_t)E, tmp, m->shared_head_norm, m->rms_eps);
    }
    if (logits) model_mat_mul(m, &m->output, h_out + (size_t)(n - 1) * (size_t)E, 1, logits);

    m->mtp_past += n;
    m->n_h = 0;
    m->t = saved;
    m->t.mtp += now_sec() - t0;
}

static void nc_mtp_step(model *m, int tok, const float *h_in, float *logits, float *h_out) {
    float *in = xaligned((size_t)m->h_width * sizeof(float));
    memcpy(in, h_in, (size_t)m->h_width * sizeof(float));
    nc_mtp_forward(m, &tok, in, 1, h_out, logits);
    free(in);
}

static void nc_mtp_rewind(model *m) { m->mtp_past = m->n_past; }

static void nc_mtp_catchup(model *m, const int *tokens, const float *h_in, int n, const float *h_next) {
    m->mtp_past = m->n_past - n;
    float *h_out = xaligned((size_t)n * (size_t)m->h_width * sizeof(float));
    nc_mtp_forward(m, tokens, h_in, n, h_out, NULL);
    free(h_out);
    memcpy(m->mtp_pending, h_next, (size_t)m->h_width * sizeof(float));
}

static const float *nc_mtp_pending(const model *m) { return m->mtp_pending; }

static void nc_mtp_decode(model *m, const int *tokens, int n, float *logits_out) {
    const size_t D = (size_t)m->h_width;
    model_decode_rows(m, tokens, n, n, 0);
    model_row_logits(m, n - 1, logits_out);
    memcpy(m->mtp_rows, m->mtp_pending, D * sizeof(float));
    for (int t = 0; t < n; t++) memcpy(m->mtp_rows + (size_t)(t + 1) * D, model_row_h(m, t), D * sizeof(float));
    nc_mtp_catchup(m, tokens, m->mtp_rows, n, m->mtp_rows + (size_t)n * D);
}

const draft_ops draft_mtp_nc_ops = {
    .name = "mtp-nemochonk",
    .blocks = 1,
    .load = nc_mtp_load,
    .free = nc_mtp_free,
    .reset = nc_mtp_reset,
    .state_bytes = nc_mtp_state_bytes,
    .state_save = nc_mtp_state_save,
    .state_load = nc_mtp_state_load,
    .rollback = nc_mtp_rollback,
    .fill = nc_mtp_fill,
    .forward = nc_mtp_forward,
    .step = nc_mtp_step,
    .rewind = nc_mtp_rewind,
    .catchup = nc_mtp_catchup,
    .pending = nc_mtp_pending,
    .decode = nc_mtp_decode,
};
