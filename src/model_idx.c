// The indexer of qwen4exp (sparse attention). The reference (llama.cpp src/models/qwen4exp.cpp build_qsa_sel, ggml lightning_indexer and top_k) is the spec:
//   - a raw indexer key (index_k_proj of the layer's input, 128 values) is kept for every cell, rounded to F16 as the reference's cache holds it;
//   - the cells come in blocks of idx_compress (4); a complete block has a pooled key: the mean of its raw keys, rms-normed with indexer.k_norm, rotated to the
//     position of the block's first cell, stored F16;
//   - a token's query heads are index_q_proj of its input, rms-normed per head with indexer.q_norm and rotated to its position;
//   - the score of a block is sum over heads of max(q . pooled, 0) * (1 / sqrt(dim)), for the blocks complete before the token (the others are -inf);
//   - the reference scores an array of n_pool = max(64, round_up(blocks + 1, 64)) entries (the blocks complete after the batch, padded; the invisible ones -inf) and
//     takes the top min(n_pool, idx_top_blocks) of them with std::partial_sort; a pick whose score is -inf is dropped;
//   - the attention reads the cells of the picked blocks and the cells of the token's own incomplete block (itself included), nothing else.
// A token that sees no more blocks than the budget picks all of them: the dense scan. The tie rule is the one of std::partial_sort in libstdc++ (a heap of the
// k best, the rest compared with its root), replicated here step by step: equal scores at the boundary of the selection keep the entry that algorithm keeps.
#define _GNU_SOURCE
#include "model_impl.h"
#include "model_topk.h"
#include "quant.h"
#include "util.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

model_test_hooks_t model_test_hooks;

int model_idx_pool_pad(int nblocks) {
    const int r = (nblocks + 1 + 63) / 64 * 64;
    return r > 64 ? r : 64;
}

// ---- keys, pooling, scoring -------------------------------------------------------------------------------------------------------------------------------

// The rotation of the first n_rot values of a head by the table of one position (the same pairs as the attention's rope).
static void rope_at(const model *m, int pos, float *head) {
    float tbl[512];
    model_rope_table(m, pos, tbl);
    const int half = m->n_rot / 2;
    for (int i = 0; i < half; i++) {
        const float c = tbl[2 * i], s = tbl[2 * i + 1];
        const float x0 = head[i], x1 = head[i + half];
        head[i] = x0 * c - x1 * s;
        head[i + half] = x0 * s + x1 * c;
    }
}

// The pooled key of block b: mean of the raw keys of its cells (summed in order, then scaled), normed, rotated to the block's first position, stored as F16.
static void pool_block(const model *m, const layer *l, slot_state *st, int b) {
    const int D = m->idx_dim, C = m->idx_compress;
    float acc[256], tmp[256];
    f16_to_f32(D, acc, st->idx_raw + (size_t)b * (size_t)C * (size_t)D);
    for (int j = 1; j < C; j++) {
        f16_to_f32(D, tmp, st->idx_raw + ((size_t)b * (size_t)C + (size_t)j) * (size_t)D);
        for (int i = 0; i < D; i++) acc[i] += tmp[i];
    }
    const float inv = 1.0f / (float)C;
    for (int i = 0; i < D; i++) acc[i] *= inv;
    model_rms_norm_mul(D, tmp, acc, l->idx_k_norm, m->rms_eps);
    rope_at(m, b * C, tmp);
    f32_to_f16(D, st->idx_pool + (size_t)b * (size_t)D, tmp);
}

void model_idx_score(const model *m, const slot_state *st, const float *q, int b0, int b1, float *out) {
    const int D = m->idx_dim, H = m->idx_heads;
    const float w = 1.0f / sqrtf((float)D);
    float k[256];
    for (int b = b0; b < b1; b++) {
        f16_to_f32(D, k, st->idx_pool + (size_t)b * (size_t)D);
        float score = 0.0f;
        for (int h = 0; h < H; h++) {
            const float qk = vec_dot(D, q + (size_t)h * (size_t)D, k);
            score += (qk > 0.0f ? qk : 0.0f) * w;
        }
        out[b - b0] = score;
    }
}

typedef struct {
    const model *m;
    const slot_state *st;
    const float *q;  // [n][heads][dim]
    int pos0, n, nb_total, n_pool, c, top;
    int *count, **cells;
    int max_cells;
    int layer;
    FILE *scores_dump;  // SLUICE_TEST_DUMP_IDX_SCORES, or NULL
} sel_ctx;

static pthread_mutex_t scores_dump_lock = PTHREAD_MUTEX_INITIALIZER;

// qsort_r order of the by-id tie rule: score descending, block id ascending
static int cmp_score_id(const void *a, const void *b, void *arg) {
    const float *s = arg;
    const int x = *(const int *)a, y = *(const int *)b;
    if (s[x] > s[y]) return -1;
    if (s[x] < s[y]) return 1;
    return x < y ? -1 : x > y;
}

// The selection of one token, from its scores: the blocks below nv are visible.
static void select_token(const sel_ctx *c, int t, const float *score_vis, float *scores, int *tmp) {
    const int nv = (c->pos0 + t + 1) / c->c;
    const int n_pool = c->n_pool;
    if (c->scores_dump) {  // LP-B0 test hook: int32 layer, position, number of visible blocks, then their scores (float32, vec_dot order), one record per sparse token
        const int head[3] = {c->layer, c->pos0 + t, nv};
        pthread_mutex_lock(&scores_dump_lock);
        fwrite(head, sizeof(int), 3, c->scores_dump);
        fwrite(score_vis, sizeof(float), (size_t)nv, c->scores_dump);
        pthread_mutex_unlock(&scores_dump_lock);
    }
    memcpy(scores, score_vis, (size_t)nv * sizeof(float));
    for (int b = nv; b < n_pool; b++) scores[b] = -INFINITY;
    const int k = n_pool < c->top ? n_pool : c->top;
    // LP-B12 test switch SLUICE_TEST_IDX_TIE=id: the tie rule of the GPU's selection (the lower block id wins at equal scores: the total order score descending, id ascending) instead of
    // libstdc++'s partial_sort order; the set is otherwise the same
    static int by_id = -1;
    if (by_id < 0) { const char *e = getenv("SLUICE_TEST_IDX_TIE"); by_id = e && !strcmp(e, "id"); }
    if (by_id) {
        for (int j = 0; j < n_pool; j++) tmp[j] = j;
        qsort_r(tmp, (size_t)n_pool, sizeof(int), cmp_score_id, scores);
    } else {
        model_topk(scores, n_pool, k, tmp);
    }
    // the visible picks, as blocks in ascending order
    int nk = 0;
    for (int j = 0; j < k; j++) if (scores[tmp[j]] > -INFINITY) tmp[nk++] = tmp[j];
    int *blocks = tmp;
    // sort ascending (small: at most `top` entries)
    for (int i = 1; i < nk; i++) {
        const int v = blocks[i];
        int j = i - 1;
        while (j >= 0 && blocks[j] > v) { blocks[j + 1] = blocks[j]; j--; }
        blocks[j + 1] = v;
    }
    int *out = c->cells[t];
    int n_out = 0;
    for (int j = 0; j < nk; j++)
        for (int i = 0; i < c->c; i++) out[n_out++] = blocks[j] * c->c + i;
    for (int cell = nv * c->c; cell <= c->pos0 + t; cell++) out[n_out++] = cell; // the tail: the token's own incomplete block, itself included
    c->count[t] = n_out;
}

typedef struct {
    sel_ctx *c;
    float *scores;       // [n_tasks][n_pool] scratch
    float *vis;          // [n_tasks][nb_total]
    int *tmp;            // [n_tasks][n_pool]
} tok_ctx;

static void token_task(void *arg, int t, int thread) {
    tok_ctx *tc = arg;
    sel_ctx *c = tc->c;
    const int nv = (c->pos0 + t + 1) / c->c;
    if (nv <= c->top) return; // dense
    float *vis = tc->vis + (size_t)thread * (size_t)c->nb_total; // scratch of the worker
    float *scores = tc->scores + (size_t)thread * (size_t)c->n_pool;
    int *tmp = tc->tmp + (size_t)thread * (size_t)c->n_pool;
    model_idx_score(c->m, c->st, c->q + (size_t)t * (size_t)c->m->idx_heads * (size_t)c->m->idx_dim, 0, nv, vis);
    select_token(c, t, vis, scores, tmp);
}

typedef struct { sel_ctx *c; int t; float *vis; } chunk_ctx;
#define SCORE_BLOCKS_PER_TASK 512
static void chunk_task(void *arg, int task, int thread) {
    (void)thread;
    chunk_ctx *cc = arg;
    const sel_ctx *c = cc->c;
    const int nv = (c->pos0 + cc->t + 1) / c->c;
    const int b0 = task * SCORE_BLOCKS_PER_TASK, b1 = b0 + SCORE_BLOCKS_PER_TASK < nv ? b0 + SCORE_BLOCKS_PER_TASK : nv;
    model_idx_score(c->m, c->st, c->q + (size_t)cc->t * (size_t)c->m->idx_heads * (size_t)c->m->idx_dim, b0, b1, cc->vis + b0);
}

int model_idx_keys(model *m, const layer *l, slot_state *st, const float *x, int n, int pos0) {
    const int D = m->idx_dim, C = m->idx_compress;
    const size_t mark = m->arena_used;

    // 1. the raw keys of the batch, as the cache holds them (F16)
    float *kraw = model_arena_alloc(m, (size_t)n * (size_t)D * 4);
    model_mat_mul(m, &l->idx_k, x, n, kraw);
    for (int t = 0; t < n; t++) f32_to_f16(D, st->idx_raw + (size_t)(pos0 + t) * (size_t)D, kraw + (size_t)t * (size_t)D);

    // 2. the pooled keys of the blocks that are complete now and have none: a block is stale when a cell of it was written after it was pooled (a rollback or a
    // restored prompt cache moved the position back), so everything from the first block the position cuts is made again
    const int first_new = st->idx_pooled < pos0 / C ? st->idx_pooled : pos0 / C;
    const int nb_total = (pos0 + n) / C;
    for (int b = first_new; b < nb_total; b++) pool_block(m, l, st, b);
    st->idx_pooled = nb_total;
    m->arena_used = mark; // the raw keys of the batch are in the cache now
    return nb_total;
}

void model_idx_prepare_q(model *m, const layer *l, slot_state *st, const float *x, const float *attn_q, int n, int pos0, idx_sel *sel) {
    const double t0 = now_sec();
    const int D = m->idx_dim, H = m->idx_heads, C = m->idx_compress;
    const size_t mark = m->arena_used;
    sel->count = model_arena_alloc(m, (size_t)n * sizeof(int));
    sel->cells = model_arena_alloc(m, (size_t)n * sizeof(int *));
    const int nb_total = model_idx_keys(m, l, st, x, n, pos0); // 1. the raw keys and 2. the pooled keys 

    // 3. the queries of the batch: per head rms norm and rotation
    int n_sparse = 0;
    for (int t = 0; t < n; t++) {
        sel->count[t] = -1;
        sel->cells[t] = NULL;
        if ((pos0 + t + 1) / C > m->idx_top_blocks) n_sparse++;
    }
    if (n_sparse) {
        float *q = model_arena_alloc(m, (size_t)n * (size_t)H * (size_t)D * 4);
        model_mat_mul(m, &l->idx_q, x, n, q);
        for (int t = 0; t < n; t++) {
            if ((pos0 + t + 1) / C <= m->idx_top_blocks) continue;
            for (int h = 0; h < H; h++) {
                float *qh = q + ((size_t)t * (size_t)H + (size_t)h) * (size_t)D;
                model_rms_norm_mul(D, qh, qh, l->idx_q_norm, m->rms_eps);
                rope_at(m, pos0 + t, qh);
            }
        }
        // 4. scores and selection of every sparse token
        const int n_pool = model_idx_pool_pad(nb_total);
        const int max_cells = m->idx_top_blocks * C + C - 1;
        // Test hook SLUICE_TEST_DUMP_IDX_SCORES=FILE (read once): the visible scores of every sparse token (see select_token), for the selection comparison of LP-B0.
        static FILE *sdump = (FILE *)1;
        if (sdump == (FILE *)1) sdump = getenv("SLUICE_TEST_DUMP_IDX_SCORES") ? fopen(getenv("SLUICE_TEST_DUMP_IDX_SCORES"), "wb") : NULL;
        sel_ctx c = {m, st, q, pos0, n, nb_total, n_pool, C, m->idx_top_blocks, sel->count, sel->cells, max_cells, (int)(l - m->layers), sdump};
        for (int t = 0; t < n; t++)
            if ((pos0 + t + 1) / C > m->idx_top_blocks) sel->cells[t] = model_arena_alloc(m, (size_t)max_cells * sizeof(int));
        if (n >= m->n_threads) {
            const int nt = m->n_threads;
            tok_ctx tc = {&c, model_arena_alloc(m, (size_t)nt * (size_t)n_pool * 4), model_arena_alloc(m, (size_t)nt * (size_t)nb_total * 4),
                          model_arena_alloc(m, (size_t)nt * (size_t)n_pool * sizeof(int))};
            pool_run(m->pool, token_task, &tc, n);
        } else {
            float *vis = model_arena_alloc(m, (size_t)nb_total * 4), *scores = model_arena_alloc(m, (size_t)n_pool * 4);
            int *tmp = model_arena_alloc(m, (size_t)n_pool * sizeof(int));
            for (int t = 0; t < n; t++) {
                const int nv = (pos0 + t + 1) / C;
                if (nv <= m->idx_top_blocks) continue;
                chunk_ctx cc = {&c, t, vis};
                pool_run(m->pool, chunk_task, &cc, (nv + SCORE_BLOCKS_PER_TASK - 1) / SCORE_BLOCKS_PER_TASK);
                select_token(&c, t, vis, scores, tmp);
            }
        }
    }
    if (model_test_hooks.selected) model_test_hooks.selected(m, l, st, x, attn_q, n, pos0, sel);
    // Test hook SLUICE_TEST_DUMP_IDX=FILE (read once): for every sparse token, int32 layer, position, number of picked blocks, the blocks in ascending order
    // (tools/idx_sets.cpp compares them with the blocks the reference's scores pick).
    static FILE *dump = (FILE *)1;
    if (dump == (FILE *)1) dump = getenv("SLUICE_TEST_DUMP_IDX") ? fopen(getenv("SLUICE_TEST_DUMP_IDX"), "wb") : NULL;
    if (dump) {
        for (int t = 0; t < n; t++) {
            if (sel->count[t] < 0) continue;
            const int nv = (pos0 + t + 1) / C, nbk = (sel->count[t] - ((pos0 + t + 1) - nv * C)) / C;
            int head[3] = {(int)(l - m->layers), pos0 + t, nbk};
            fwrite(head, sizeof(int), 3, dump);
            for (int j = 0; j < nbk; j++) { const int blk = sel->cells[t][j * C] / C; fwrite(&blk, sizeof(int), 1, dump); }
        }
        fflush(dump);
    }
    (void)mark; // the arena stays: the rows of sel live until the layer's attention is done
    m->t.idx += now_sec() - t0;
}

void model_idx_prepare(model *m, const layer *l, slot_state *st, const float *x, int n, int pos0, idx_sel *sel) { model_idx_prepare_q(m, l, st, x, NULL, n, pos0, sel); }
