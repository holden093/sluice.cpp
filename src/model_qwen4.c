// Forward pass of qwen4exp (GGUF arch qwen4exp), the CPU trunk: hyper-connections around every block, the Gated DeltaNet and attention of qwen35moe, its MoE.
// The math follows llama.cpp's src/models/qwen4exp.cpp (build_hc_mix, build_hc_combine, the trunk loop). Not yet here: the n-gram (PLE) layer, which is a
// stub that leaves its layer's residual alone, and the sparse-attention indexer (attention stays dense, which is exact below 2,051 tokens).
//
// The residual of a token is hc streams of n_embd floats: [n][hc][n_embd]. A block reads the mean of its streams after a gated mixer (hc_mix) and adds its
// output back into every stream with a weight of its own (hc_combine). The head mixer takes the place of the output norm.
#define _GNU_SOURCE
#include "model_impl.h"
#include "quant.h"
#include "util.h"

#include <math.h>
#include <string.h>

typedef struct {
    const float *x;      // [n][hc][D]
    float *xn;           // [n][hc][D]
    const float *w;      // [hc][D]
    int rows, hc, D;     // rows = n * hc
    float eps;
} norm_ctx;

#define NORM_ROWS_PER_TASK 8

// xn = rms_norm(x) * w, one stream of one token at a time (the norm reduces over one stream, the weight differs per stream).
static void hc_norm_task(void *arg, int task, int thread) {
    (void)thread;
    norm_ctx *c = arg;
    const int r0 = task * NORM_ROWS_PER_TASK, r1 = r0 + NORM_ROWS_PER_TASK < c->rows ? r0 + NORM_ROWS_PER_TASK : c->rows;
    for (int r = r0; r < r1; r++) {
        const int s = r % c->hc;
        model_rms_norm_mul(c->D, c->xn + (size_t)r * (size_t)c->D, c->x + (size_t)r * (size_t)c->D, c->w + (size_t)s * (size_t)c->D, c->eps);
    }
}

typedef struct {
    const float *xn, *gate; // [n][hc][D]
    float *mixed;           // [n][D]
    int n, hc, D;
} mix_ctx;

// mixed = mean over the streams of xn * sigmoid(gate). The products are summed stream by stream, then scaled, as the reference does.
static void hc_mix_task(void *arg, int t, int thread) {
    (void)thread;
    mix_ctx *c = arg;
    const size_t span = (size_t)c->hc * (size_t)c->D;
    float sg[span];
    vec_sigmoid((int)span, sg, c->gate + (size_t)t * span);
    const float *xn = c->xn + (size_t)t * span;
    float *out = c->mixed + (size_t)t * (size_t)c->D;
    const float inv = 1.0f / (float)c->hc;
    for (int i = 0; i < c->D; i++) {
        float acc = xn[i] * sg[i];
        for (int s = 1; s < c->hc; s++) {
            const float p = xn[(size_t)s * (size_t)c->D + (size_t)i] * sg[(size_t)s * (size_t)c->D + (size_t)i];
            acc += p;
        }
        out[i] = acc * inv;
    }
}

// The hyper-connection mixer (src/model_impl.h). x [n][hc][D] -> mixed [n][D]; with n_inject = hc also inject [n][hc] (the per-stream scatter logits, already scaled by 1/hc);
// n_inject = 0 is the head mixer (down has only the bottleneck rows). Taps get hc_norm, hc_gate, hc_mixed and hc_inject.
void model_q4_hc_mix(model *m, int il, const float *x, int n, const float *w_norm, const matrix *down, const matrix *up, int n_inject, float *mixed, float *inject, q4_tap_fn tap, void *tap_ctx) {
    const int hc = m->hc, D = m->n_embd, R = m->hc_rank;
    const size_t mark = m->arena_used;
    float *xn = model_arena_alloc(m, (size_t)n * (size_t)hc * (size_t)D * 4);
    norm_ctx nc = {x, xn, w_norm, n * hc, hc, D, m->rms_eps};
    pool_run(m->pool, hc_norm_task, &nc, (n * hc + NORM_ROWS_PER_TASK - 1) / NORM_ROWS_PER_TASK);
    if (tap) tap(tap_ctx, "hc_norm", il, xn, n, hc * D);

    // One matmul gives the bottleneck rows and the inject rows; both are scaled by 1/hc.
    const int n_rows = R + n_inject;
    if (down->n_out != n_rows) die("hyper-connection mixer of layer %d has %d rows, expected %d", il, down->n_out, n_rows);
    float *lo_inject = model_arena_alloc(m, (size_t)n * (size_t)n_rows * 4);
    model_mat_mul(m, down, xn, n, lo_inject);
    const float inv = 1.0f / (float)hc;
    float *lo = model_arena_alloc(m, (size_t)n * (size_t)R * 4);
    for (int t = 0; t < n; t++) {
        const float *row = lo_inject + (size_t)t * (size_t)n_rows;
        float *l = lo + (size_t)t * (size_t)R;
        for (int k = 0; k < R; k++) l[k] = row[k] * inv;
        vec_silu(R, l, l);
        for (int s = 0; s < n_inject; s++) inject[(size_t)t * (size_t)n_inject + (size_t)s] = row[R + s] * inv;
    }
    float *gate = model_arena_alloc(m, (size_t)n * (size_t)hc * (size_t)D * 4);
    model_mat_mul(m, up, lo, n, gate);
    if (tap) tap(tap_ctx, "hc_gate", il, gate, n, hc * D);

    mix_ctx mc = {xn, gate, mixed, n, hc, D};
    pool_run(m->pool, hc_mix_task, &mc, n);
    if (tap) {
        tap(tap_ctx, "hc_mixed", il, mixed, n, D);
        if (n_inject) tap(tap_ctx, "hc_inject", il, inject, n, n_inject);
    }
    m->arena_used = mark;
}

typedef struct {
    float *res;           // [n][hc][D], updated in place
    const float *block;   // [n][D]
    const float *inject;  // [n][hc]
    int hc, D;
} comb_ctx;

// res[s] += block * 2 * sigmoid(inject[s]): the mixing between the streams is the identity.
static void hc_combine_task(void *arg, int t, int thread) {
    (void)thread;
    comb_ctx *c = arg;
    float w[c->hc];
    vec_sigmoid(c->hc, w, c->inject + (size_t)t * (size_t)c->hc);
    for (int s = 0; s < c->hc; s++) w[s] *= 2.0f;
    const float *b = c->block + (size_t)t * (size_t)c->D;
    for (int s = 0; s < c->hc; s++) {
        float *r = c->res + ((size_t)t * (size_t)c->hc + (size_t)s) * (size_t)c->D;
        for (int i = 0; i < c->D; i++) {
            const float p = b[i] * w[s];
            r[i] += p;
        }
    }
}

void model_q4_hc_combine(model *m, float *res, const float *block, const float *inject, int n) {
    comb_ctx c = {res, block, inject, m->hc, m->n_embd};
    pool_run(m->pool, hc_combine_task, &c, n);
}

void model_q4_run_layer(model *m, int il, float *res, int n, int pos0, int crop, q4_tap_fn tap, void *tap_ctx) {
    const int hc = m->hc, D = m->n_embd;
    int si = -1;
    for (int i = 0; i < m->n_sched; i++) if (m->sched[i].physical == il) si = i;
    if (si < 0) die("qwen4exp has no layer %d", il);
    layer *l = &m->layers[il];
    slot_state *st = &m->slots[m->sched[si].slot];
    const size_t mark = m->arena_used;

    float *mixed = model_arena_alloc(m, (size_t)n * (size_t)D * 4);
    float *inject = model_arena_alloc(m, (size_t)n * (size_t)hc * 4);
    float *out = model_arena_alloc(m, (size_t)n * (size_t)D * 4);

    // The attention (or Gated DeltaNet) block.
    model_q4_hc_mix(m, il, res, n, l->hc_attn_norm, &l->hc_attn_down, &l->hc_attn_up, hc, mixed, inject, tap, tap_ctx);
    const double t_stage = now_sec();
    if (l->recurrent) {
        model_attn_linear(m, l, st, mixed, n, 0, out);
        m->t.deltanet += now_sec() - t_stage;
    } else {
        model_attn_full(m, l, st, mixed, n, pos0, out);
        m->t.attention += now_sec() - t_stage;
    }
    model_q4_hc_combine(m, res, out, inject, n);
    if (tap) tap(tap_ctx, "hc_combine", il, res, n, hc * D);

    // The MoE block, on the rows that produce an output (the last layer of a batch drops the others, as the reference's graph does; the attention above needed them all).
    float *res_f = res + (size_t)crop * (size_t)hc * (size_t)D;
    const int nf = n - crop;
    model_q4_hc_mix(m, il, res_f, nf, l->hc_ffn_norm, &l->hc_ffn_down, &l->hc_ffn_up, hc, mixed, inject, tap, tap_ctx);
    model_ffn(m, l, il, si, mixed, nf, out);
    model_q4_hc_combine(m, res_f, out, inject, nf);
    if (tap) tap(tap_ctx, "l_last", il, res_f, nf, hc * D);
    m->arena_used = mark;
}

// A merged projection (qkv rows then z rows, beta rows then alpha rows) as two matrices over the same weights: the rows [0, n_first) and the rest. No copy.
void model_q4_split_rows(const matrix *both, int n_first, matrix *first, matrix *second) {
    if (n_first < 1 || n_first >= both->n_out) die("a merged projection of %d rows cannot be split after %d", both->n_out, n_first);
    *first = *second = *both;
    first->n_out = n_first;
    second->n_out = both->n_out - n_first;
    second->data = both->data + (size_t)n_first * both->row_bytes;
}

void model_q4_embed_rows(model *m, const int *tokens, int n, float *out) {
    const int hc = m->hc, D = m->n_embd;
    uint8_t *row = xmalloc(m->embd_row);
    for (int t = 0; t < n; t++) {
        float *first = out + (size_t)t * (size_t)hc * (size_t)D;
        read_full(m->embd_fd, row, m->embd_row, m->embd_off + (uint64_t)tokens[t] * m->embd_row);
        quant_decode_row(m->embd_type, row, first, D);
        for (int s = 1; s < hc; s++) memcpy(first + (size_t)s * (size_t)D, first, (size_t)D * 4);
    }
    free(row);
}

float *model_q4_forward(model *m, const float *emb, int n, int n_output, int n_keep, int pos0) {
    const int hc = m->hc, D = m->n_embd;
    float *res = model_arena_alloc(m, (size_t)n * (size_t)hc * (size_t)D * 4);
    for (int t = 0; t < n; t++)
        for (int s = 0; s < hc; s++) memcpy(res + ((size_t)t * (size_t)hc + (size_t)s) * (size_t)D, emb + (size_t)t * (size_t)D, (size_t)D * 4);
    float *h = model_arena_alloc(m, (size_t)n_output * (size_t)D * 4);
    const size_t keep = m->arena_used; // res and h stay; each layer's scratch is released after it
    (void)n_keep; // rollback points of the qwen4exp state come with the runnable model (Q4.5)

    for (int si = 0; si < m->n_sched; si++) {
        const int il = m->sched[si].physical;
        m->arena_used = keep;
        if (m->tick) m->tick(m->tick_ctx);
        // The n-gram layer: a stub that leaves the residual unchanged (Q4.5 adds it).
        if (il == m->ple_layer) { /* stub */ }
        const int crop = si == m->n_sched - 1 ? n - n_output : 0; // the reference's last layer keeps the output rows only
        model_q4_run_layer(m, il, res, n, pos0, crop, NULL, NULL);
        if (m->dbg_layer) {
            fwrite(res + (size_t)crop * (size_t)hc * (size_t)D, 4, (size_t)(n - crop) * (size_t)hc * (size_t)D, m->dbg_layer);
        }
    }

    // The head mixer is the output norm: its result is what output.weight reads.
    const double t_stage = now_sec();
    m->arena_used = keep;
    const float *x = res + (size_t)(n - n_output) * (size_t)hc * (size_t)D;
    model_q4_hc_mix(m, -1, x, n_output, m->out_hc_norm, &m->out_hc_down, &m->out_hc_up, 0, h, NULL, NULL, NULL);
    m->arena_used = keep;
    m->t.lm_head += now_sec() - t_stage;
    return h;
}
