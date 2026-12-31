// Q4.6: the qwen4exp indexer without a model, on small random data: the pooled keys against their formula in double precision (mean of the raw keys, rms norm, the rotation of
// the block's first position, F16), the selection against a brute-force ranking (top blocks by score, the open tail, ascending cells, dense while the budget covers all), the
// same result for one batch and split batches, after a rollback (the cache is made again from the position) and after a copy of the cells (the prompt cache), and the gathered
// attention against its formula and against the dense scan (a list of all the cells is the dense scan). The tie rule is tests/test_q4_topk.sh.
// Tolerances: the keys and the scores run in float against a double-precision formula, and the keys are rounded to F16 (1e-3 relative): a relative 4e-3 of the largest value for
// a pooled key; a block whose double-precision score is within 1e-4 (relative) of the boundary may be picked either way.
#define _GNU_SOURCE
#include "../src/model_impl.h"
#include "../src/util.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static int checks, failures;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); failures++; } } while (0)

#define E 64
#define DIM 32
#define NH 2
#define C 4
#define TOP 3
#define NROT 16
#define NCTX 128
#define NTOK 40

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static float rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (float)((double)(rng >> 11) / 9007199254740992.0 * 2.0 - 1.0); }
static void fill(float *p, size_t n, float sc) { for (size_t i = 0; i < n; i++) p[i] = rnd() * sc; }

static const gguf_tensor f32_tensor = {.type = T_F32};
static matrix f32_matrix(int n_in, int n_out, float scale) {
    matrix w = {.t = &f32_tensor, .n_in = n_in, .n_out = n_out, .row_bytes = (size_t)n_in * 4, .dot = quant_dot_for(T_F32), .dot4 = quant_dot4_for(T_F32)};
    float *d = xmalloc((size_t)n_in * (size_t)n_out * 4);
    fill(d, (size_t)n_in * (size_t)n_out, scale);
    w.data = (uint8_t *)d;
    return w;
}

static model *make_model(void) {
    model *m = calloc(1, sizeof *m);
    m->n_threads = 3;
    m->pool = pool_create(3);
    m->n_embd = E;
    m->n_ctx = NCTX;
    m->n_head = 16;
    m->n_head_kv = 2;
    m->head_dim = 64;
    m->n_rot = NROT;
    m->freq_base = 10000.0f;
    m->rms_eps = 1e-6f;
    m->idx_dim = DIM; m->idx_heads = NH; m->idx_compress = C; m->idx_top_blocks = TOP;
    m->arena_cap = (size_t)1 << 28;
    m->arena = mmap(NULL, m->arena_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    m->attn_scores = calloc((size_t)m->n_threads, sizeof *m->attn_scores);
    for (int i = 0; i < m->n_threads; i++) m->attn_scores[i] = xaligned((size_t)NCTX * 16 * sizeof(float));
    m->rope_table = xaligned((size_t)NROT * sizeof(float));
    return m;
}

static layer make_layer(void) {
    layer l;
    memset(&l, 0, sizeof l);
    l.idx_k = f32_matrix(E, DIM, 0.4f);
    l.idx_q = f32_matrix(E, NH * DIM, 0.4f);
    l.idx_q_norm = xmalloc(DIM * 4); l.idx_k_norm = xmalloc(DIM * 4);
    for (int i = 0; i < DIM; i++) { l.idx_q_norm[i] = 1.0f + 0.3f * rnd(); l.idx_k_norm[i] = 1.0f + 0.3f * rnd(); }
    return l;
}

static void free_model(model *m) {
    if (m->attn_scores) {
        for (int i = 0; i < m->n_threads; i++) free(m->attn_scores[i]);
        free(m->attn_scores);
    }
    free(m->rope_table);
    if (m->pool) pool_destroy(m->pool);
    if (m->arena) munmap(m->arena, m->arena_cap);
    free(m);
}

static void free_layer(layer *l) {
    free((void *)l->idx_k.data);
    free((void *)l->idx_q.data);
    free(l->idx_q_norm);
    free(l->idx_k_norm);
}

static slot_state make_slot(model *m) {
    slot_state s;
    memset(&s, 0, sizeof s);
    s.kind = ARCH_KIND_ATTN;
    state_ops_for(ARCH_KIND_ATTN)->alloc(m, &s);
    return s;
}

static void free_slot(model *m, slot_state *s) {
    state_ops_for(ARCH_KIND_ATTN)->free(m, s);
}

// ---- the formulas in double --------------------------------------------------------------------------------------------------------------------------------

static void rope_d(int pos, double *head) {
    const int half = NROT / 2;
    const double scale = pow(10000.0, -2.0 / NROT);
    double theta = pos;
    for (int i = 0; i < half; i++) {
        const double c = cos(theta), s = sin(theta), x0 = head[i], x1 = head[i + half];
        head[i] = x0 * c - x1 * s;
        head[i + half] = x0 * s + x1 * c;
        theta *= scale;
    }
}

static void f16_d(const uint16_t *h, double *out) { float f[DIM]; f16_to_f32(DIM, f, h); for (int i = 0; i < DIM; i++) out[i] = f[i]; }

// The pooled key of block b in double from the raw keys the slot holds.
static void pooled_d(const layer *l, const slot_state *st, int b, double *out) {
    double acc[DIM] = {0};
    for (int j = 0; j < C; j++) {
        double r[DIM];
        f16_d(st->idx_raw + ((size_t)b * C + (size_t)j) * DIM, r);
        for (int i = 0; i < DIM; i++) acc[i] += r[i];
    }
    double ss = 0;
    for (int i = 0; i < DIM; i++) { acc[i] /= C; ss += acc[i] * acc[i]; }
    const double sc = 1.0 / sqrt(ss / DIM + 1e-6);
    for (int i = 0; i < DIM; i++) out[i] = acc[i] * sc * l->idx_k_norm[i];
    rope_d(b * C, out);
}

static void query_d(const layer *l, const float *x, int pos, double *q /* [NH][DIM] */) {
    for (int h = 0; h < NH; h++) {
        double *qh = q + h * DIM, ss = 0;
        for (int i = 0; i < DIM; i++) {
            double a = 0;
            for (int j = 0; j < E; j++) a += (double)((const float *)l->idx_q.data)[(size_t)(h * DIM + i) * E + (size_t)j] * x[j];
            qh[i] = a;
            ss += a * a;
        }
        const double sc = 1.0 / sqrt(ss / DIM + 1e-6);
        for (int i = 0; i < DIM; i++) qh[i] *= sc * l->idx_q_norm[i];
        rope_d(pos, qh);
    }
}

static double score_d(const double *q, const double *k) {
    double s = 0;
    for (int h = 0; h < NH; h++) {
        double a = 0;
        for (int i = 0; i < DIM; i++) a += q[h * DIM + i] * k[i];
        s += (a > 0 ? a : 0) / sqrt((double)DIM);
    }
    return s;
}

// ---- tests -------------------------------------------------------------------------------------------------------------------------------------------------

static void run_prepare(model *m, const layer *l, slot_state *st, const float *x, int pos0, int n, idx_sel *sel) {
    m->arena_used = 0;
    model_idx_prepare(m, l, st, x + (size_t)pos0 * E, n, pos0, sel);
}

typedef struct { int count[NTOK + 1]; int cells[NTOK + 1][TOP * C + C]; } saved_sel;
static void save_sel(const idx_sel *sel, int n, saved_sel *out) {
    for (int t = 0; t < n; t++) {
        out->count[t] = sel->count[t];
        if (sel->count[t] > 0) memcpy(out->cells[t], sel->cells[t], sizeof(int) * (size_t)sel->count[t]);
    }
}
static int saved_equal(const saved_sel *a, int ia, const saved_sel *b, int ib) {
    return a->count[ia] == b->count[ib] && (a->count[ia] <= 0 || !memcmp(a->cells[ia], b->cells[ib], sizeof(int) * (size_t)a->count[ia]));
}

// Checks the selection of token pos against the brute-force ranking from the cache.
static void check_selection(const layer *l, const slot_state *st, const float *x, int pos, int count, const int *cells, const char *what) {
    const int nv = (pos + 1) / C;
    if (nv <= TOP) { CHECK(count == -1, "%s: token %d sees %d blocks (budget %d): dense, got count %d", what, pos, nv, TOP, count); return; }
    CHECK(count >= 0, "%s: token %d is sparse", what, pos);
    if (count < 0) return;
    double q[NH * DIM];
    query_d(l, x + (size_t)pos * E, pos, q);
    double score[64];
    int order[64];
    for (int b = 0; b < nv; b++) { double k[DIM]; f16_d(st->idx_pool + (size_t)b * DIM, k); score[b] = score_d(q, k); order[b] = b; }
    // the tail: the cells of the incomplete block, itself included
    const int tail = (pos + 1) - nv * C;
    CHECK(count == TOP * C + tail, "%s: token %d: %d cells, expected %d blocks of %d and a tail of %d", what, pos, count, TOP, C, tail);
    if (count != TOP * C + tail) return;
    for (int j = 0; j < tail; j++) CHECK(cells[TOP * C + j] == nv * C + j, "%s: token %d: tail cell %d is %d, expected %d", what, pos, j, cells[TOP * C + j], nv * C + j);
    for (int j = 1; j < count; j++) CHECK(cells[j] > cells[j - 1], "%s: token %d: the cells are not ascending", what, pos);
    // the picked blocks must be the best three, except for blocks within 1e-4 of the boundary
    for (int i = 0; i < nv; i++) for (int j = i + 1; j < nv; j++) if (score[order[j]] > score[order[i]]) { const int t = order[i]; order[i] = order[j]; order[j] = t; }
    const double boundary = score[order[TOP - 1]], next = score[order[TOP]];
    for (int j = 0; j < TOP; j++) {
        const int b = cells[j * C] / C;
        CHECK(cells[j * C + 1] == b * C + 1 && cells[j * C + 3] == b * C + 3, "%s: token %d: a picked block is not four consecutive cells", what, pos);
        int ok = 0;
        for (int i = 0; i < TOP; i++) ok |= order[i] == b;
        ok |= fabs(score[b] - boundary) <= 1e-4 * (fabs(boundary) + 1e-9) || fabs(score[b] - next) <= 1e-4 * (fabs(next) + 1e-9);
        CHECK(ok, "%s: token %d picked block %d (score %.6f), not among the best %d (boundary %.6f)", what, pos, b, score[b], TOP, boundary);
    }
}

static void test_indexer(void) {
    model *m = make_model();
    layer l = make_layer();
    float *x = xmalloc(sizeof(float) * NTOK * E);
    fill(x, (size_t)NTOK * E, 1.0f);
    slot_state st = make_slot(m);
    idx_sel sel;
    run_prepare(m, &l, &st, x, 0, NTOK, &sel);

    // pooled keys against the formula (F16 keys: 4e-3 of the largest value)
    CHECK(st.idx_pooled == NTOK / C, "%d blocks pooled, expected %d", st.idx_pooled, NTOK / C);
    for (int b = 0; b < NTOK / C; b++) {
        double want[DIM], got[DIM], mx = 0, d = 0;
        pooled_d(&l, &st, b, want);
        f16_d(st.idx_pool + (size_t)b * DIM, got);
        for (int i = 0; i < DIM; i++) { mx = fmax(mx, fabs(want[i])); d = fmax(d, fabs(want[i] - got[i])); }
        CHECK(d <= 4e-3 * mx, "pooled key of block %d: max difference %.3e, largest %.3e", b, d, mx);
    }
    // the raw keys: the F16 of the projection
    for (int t = 0; t < NTOK; t += 7) {
        double want[DIM], got[DIM], mx = 0, d = 0;
        for (int i = 0; i < DIM; i++) { double a = 0; for (int j = 0; j < E; j++) a += (double)((const float *)l.idx_k.data)[(size_t)i * E + (size_t)j] * x[(size_t)t * E + (size_t)j]; want[i] = a; }
        f16_d(st.idx_raw + (size_t)t * DIM, got);
        for (int i = 0; i < DIM; i++) { mx = fmax(mx, fabs(want[i])); d = fmax(d, fabs(want[i] - got[i])); }
        CHECK(d <= 4e-3 * mx, "raw key of token %d: max difference %.3e, largest %.3e", t, d, mx);
    }
    // the selection of every token
    int n_sparse = 0;
    for (int t = 0; t < NTOK; t++) {
        check_selection(&l, &st, x, t, sel.count[t], sel.cells[t], "one batch");
        n_sparse += sel.count[t] >= 0;
    }
    CHECK(n_sparse == NTOK - (TOP + 1) * C + 1 && n_sparse > 20, "%d sparse tokens", n_sparse);
    // keep a copy to compare with the other ways of getting here
    int *cnt0 = xmalloc(sizeof(int) * NTOK), *cells0 = xmalloc(sizeof(int) * NTOK * (TOP * C + C));
    for (int t = 0; t < NTOK; t++) { cnt0[t] = sel.count[t]; if (sel.count[t] > 0) memcpy(cells0 + (size_t)t * (TOP * C + C), sel.cells[t], sizeof(int) * (size_t)sel.count[t]); }
    uint16_t *pool0 = xmalloc(idx_pool_bytes(m));
    memcpy(pool0, st.idx_pool, idx_pool_bytes(m));

    // split batches: the same selection and the same pooled keys
    slot_state sp = make_slot(m);
    const int cuts[4] = {7, 16, 21, NTOK};
    int pos = 0;
    for (int k = 0; k < 4; k++) {
        const int n = cuts[k] - pos;
        run_prepare(m, &l, &sp, x, pos, n, &sel);
        for (int t = 0; t < n; t++) {
            CHECK(sel.count[t] == cnt0[pos + t] && (sel.count[t] <= 0 || !memcmp(sel.cells[t], cells0 + (size_t)(pos + t) * (TOP * C + C), sizeof(int) * (size_t)sel.count[t])),
                  "split batches: token %d differs from the one-batch selection", pos + t);
        }
        pos = cuts[k];
    }
    CHECK(!memcmp(sp.idx_pool, pool0, (size_t)(NTOK / C) * DIM * 2), "split batches: the pooled keys are the one-batch ones");

    // a rollback: positions from 18 on are written again, with other inputs; the cache must be made again from the position (not kept from the first pass)
    float *x2 = xmalloc(sizeof(float) * NTOK * E);
    memcpy(x2, x, sizeof(float) * NTOK * E);
    fill(x2 + (size_t)18 * E, (size_t)(NTOK - 18) * E, 1.0f);
    static saved_sel after, fresh_sel;
    run_prepare(m, &l, &st, x2, 18, NTOK - 18, &sel); // the slot has blocks 0..9 pooled from the first pass; blocks 4.. are now different
    save_sel(&sel, NTOK - 18, &after);
    slot_state fresh = make_slot(m);
    run_prepare(m, &l, &fresh, x2, 0, NTOK, &sel);
    save_sel(&sel, NTOK, &fresh_sel);
    CHECK(!memcmp(st.idx_pool, fresh.idx_pool, (size_t)(NTOK / C) * DIM * 2), "after a rollback to 18 and other tokens the pooled keys are those of a fresh run");
    for (int t = 18; t < NTOK; t++) CHECK(saved_equal(&after, t - 18, &fresh_sel, t), "after a rollback: token %d", t);

    // the prompt cache: the cells of a slot copied into another one (its pooled keys are made again): the next token selects the same
    slot_state cp = make_slot(m);
    const state_ops *ops = state_ops_for(ARCH_KIND_ATTN);
    char *cell = xmalloc(ops->cell_bytes(m));
    run_prepare(m, &l, &cp, x2, 0, NTOK, &sel); // the destination has pooled keys already (made from other cells it holds): the writes must invalidate them
    CHECK(cp.idx_pooled == NTOK / C, "the destination slot has its pooled keys before the copy (%d)", cp.idx_pooled);
    for (int c = 0; c < NTOK; c++) { ops->cell_read(m, &fresh, c, cell); ops->cell_write(m, &cp, c, cell); }
    CHECK(cp.idx_pooled == 0, "writing cells invalidates the pooled keys (%d valid)", cp.idx_pooled);
    float *x3 = xmalloc(sizeof(float) * (NTOK + 1) * E);
    memcpy(x3, x2, sizeof(float) * NTOK * E);
    fill(x3 + (size_t)NTOK * E, E, 1.0f);
    static saved_sel s_a, s_b;
    run_prepare(m, &l, &fresh, x3, NTOK, 1, &sel);
    save_sel(&sel, 1, &s_a);
    run_prepare(m, &l, &cp, x3, NTOK, 1, &sel);
    save_sel(&sel, 1, &s_b);
    CHECK(s_a.count[0] > 0 && saved_equal(&s_a, 0, &s_b, 0), "cells copied into another slot select what the original does");
    CHECK(!memcmp(cp.idx_pool, fresh.idx_pool, (size_t)(NTOK / C) * DIM * 2), "cells copied into another slot: the pooled keys are made again identically");
    CHECK(ops->cell_bytes(m) == 2 * 2 * 64 * 2 + DIM * 2, "a cell holds the K and V of the layer and the raw indexer key: %zu bytes", ops->cell_bytes(m));
    printf("indexer: %d tokens (%d sparse), pooled keys, selection, split batches, rollback, cell copy\n", NTOK, n_sparse);
    free(x); free(cnt0); free(cells0); free(pool0); free(x2); free(cell); free(x3);
    free_slot(m, &st); free_slot(m, &sp); free_slot(m, &fresh); free_slot(m, &cp);
    free_layer(&l);
    free_model(m);
}

// ---- the gathered attention --------------------------------------------------------------------------------------------------------------------------------

static void test_scan(void) {
    model *m = make_model();
    slot_state st = make_slot(m);
    const int D = m->head_dim, H = m->n_head, HK = m->n_head_kv, pos = 77;
    // random keys and values of cells 0..pos
    float *kf = xmalloc(sizeof(float) * (pos + 1) * HK * D), *vf = xmalloc(sizeof(float) * (pos + 1) * HK * D);
    fill(kf, (size_t)(pos + 1) * HK * D, 1.0f);
    fill(vf, (size_t)(pos + 1) * HK * D, 1.0f);
    for (int c = 0; c <= pos; c++)
        for (int kh = 0; kh < HK; kh++) {
            f32_to_f16(D, kv_key(m, &st, kh, c), kf + ((size_t)c * HK + (size_t)kh) * D);
            for (int sl = 0; sl < D / MIX_DIMS_PER_TASK; sl++) f32_to_f16(MIX_DIMS_PER_TASK, kv_value(m, &st, kh, sl, c), vf + ((size_t)c * HK + (size_t)kh) * D + (size_t)sl * MIX_DIMS_PER_TASK);
        }
    float q[16 * 64], dense[16 * 64], all[16 * 64], sub[16 * 64];
    fill(q, (size_t)H * D, 1.0f);
    int cells_all[NCTX];
    for (int c = 0; c <= pos; c++) cells_all[c] = c;
    model_attn_scan(m, &st, q, pos, NULL, 0, dense);
    model_attn_scan(m, &st, q, pos, cells_all, pos + 1, all);
    CHECK(!memcmp(dense, all, sizeof dense), "a list of every cell is the dense scan, bit for bit");
    // a subset against its formula in double (the keys and values as the F16 cells hold them)
    const int subset[] = {0, 1, 2, 3, 20, 21, 22, 23, 40, 44, 45, 46, 47, 70, 75, 76, 77};
    const int ns = sizeof subset / sizeof *subset;
    model_attn_scan(m, &st, q, pos, subset, ns, sub);
    double worst = 0, mx = 0;
    for (int h = 0; h < H; h++) {
        const int kh = h / (H / HK);
        double s[32], mxs = -1e30, sum = 0;
        for (int i = 0; i < ns; i++) {
            float k[64];
            f16_to_f32(D, k, kv_key(m, &st, kh, subset[i]));
            double a = 0;
            for (int j = 0; j < D; j++) a += (double)q[h * D + j] * k[j];
            s[i] = a / sqrt((double)D);
            mxs = fmax(mxs, s[i]);
        }
        for (int i = 0; i < ns; i++) { s[i] = exp(s[i] - mxs); sum += s[i]; }
        for (int j = 0; j < D; j++) {
            double o = 0;
            for (int i = 0; i < ns; i++) {
                uint16_t *v = kv_value(m, &st, kh, j / MIX_DIMS_PER_TASK, subset[i]);
                float vv[MIX_DIMS_PER_TASK];
                f16_to_f32(MIX_DIMS_PER_TASK, vv, v);
                o += s[i] / sum * vv[j % MIX_DIMS_PER_TASK];
            }
            worst = fmax(worst, fabs(o - sub[h * D + j]));
            mx = fmax(mx, fabs(o));
        }
    }
    CHECK(worst <= 1e-4 * mx, "the gathered scan against its formula: max difference %.3e, largest %.3e", worst, mx);
    CHECK(memcmp(sub, dense, sizeof sub) != 0, "a subset is not the dense result");
    printf("gathered attention: the list of all cells is the dense scan; a subset within %.2e of %.2e\n", worst, mx);
    free(kf); free(vf);
    free_slot(m, &st);
    free_model(m);
}

int main(void) {
    test_indexer();
    test_scan();
    printf(failures ? "q4_idx: %d of %d checks FAILED\n" : "q4_idx: %d checks, PASS\n", failures ? failures : checks, checks);
    return failures ? 1 : 0;
}
