// LP-B12: see lp_sparse.h. Host code only (the kernels are kernels_lp.cpp's and sk_rmsnorm); compiled with -fsycl like the other units of the backend, because it is linked into the same library.
#include "lp_sparse.h"

#include <stdlib.h>
#include <string.h>

#include "kernels_lp.h"
#include "sycl_kernels.h"
extern "C" {
#include "util.h"
}

struct lp_scratch {
    int K, C, cap, max_cells;
    size_t score_floats, score_bytes, total;
    float *scores;
    int *blocks, *count, *cells, *cnt;
    float *ws; // the split partials of the list attention (NULL when no list of this model is split)
    size_t sizes[6];
    void (*release)(void *, size_t);
};

lp_scratch *lp_scratch_new(int K, int C, int max_blocks, size_t score_budget, int chunk_cap, void *(*alloc)(size_t), void (*release)(void *, size_t), int kv_heads) {
    if (K < 1 || K > 512) die("lp: %d blocks are more than the selection kernel takes (512)", K);
    lp_scratch *s = (lp_scratch *)xcalloc(1, sizeof *s);
    s->K = K; s->C = C; s->cap = chunk_cap; s->max_cells = K * C + C - 1; s->release = release;
    s->score_floats = score_budget / 4 > (size_t)max_blocks ? score_budget / 4 : (size_t)max_blocks; // at least one token's row
    s->sizes[0] = s->score_floats * 4;
    s->sizes[1] = (size_t)chunk_cap * (size_t)K * sizeof(int);
    s->sizes[2] = (size_t)chunk_cap * sizeof(int);
    s->sizes[3] = (size_t)chunk_cap * (size_t)s->max_cells * sizeof(int);
    s->sizes[4] = (size_t)chunk_cap * sizeof(int);
    s->sizes[5] = sk_lp_attn_ws_bytes(chunk_cap, kv_heads, s->max_cells);
    void **p[6] = {(void **)&s->scores, (void **)&s->blocks, (void **)&s->count, (void **)&s->cells, (void **)&s->cnt, (void **)&s->ws};
    for (int i = 0; i < 6; i++) {
        if (!s->sizes[i]) continue;
        *p[i] = alloc(s->sizes[i]);
        if (!*p[i]) die("lp: no device memory for the selection scratch (%zu bytes)", s->sizes[i]);
        s->total += s->sizes[i];
    }
    return s;
}

void lp_scratch_free(lp_scratch *s) {
    if (!s) return;
    void *p[6] = {s->scores, s->blocks, s->count, s->cells, s->cnt, s->ws};
    for (int i = 0; i < 6; i++) if (p[i]) s->release(p[i], s->sizes[i]);
    free(s);
}

size_t lp_scratch_bytes(const lp_scratch *s) { return s->total; }

int lp_scratch_chunk(const lp_scratch *s, int nb) {
    const size_t row = (size_t)(nb > 0 ? nb : 1);
    size_t c = s->score_floats / row;
    if (c > (size_t)s->cap) c = (size_t)s->cap;
    return c < 1 ? 1 : (int)c;
}

// SLUICE_TEST_LP_PLAIN=1 (a test hook): the plain list kernel runs in place of the flash kernel.
static bool plain_list_kernel() {
    static const bool plain = getenv("SLUICE_TEST_LP_PLAIN") && atoi(getenv("SLUICE_TEST_LP_PLAIN")) != 0;
    return plain;
}

static int score_mx_set = -1; // lp_score_mx_set's choice; -1: the variable's
int lp_score_mx_from(const char *v) { return !(v && v[0] == '0' && v[1] == 0); }
void lp_score_mx_set(int on) { score_mx_set = on != 0; }
static bool score_mx() {
    static const bool env = lp_score_mx_from(getenv("SLUICE_LP_SCORE_MX"));
    return score_mx_set < 0 ? env : score_mx_set != 0;
}

static int flash_gather_set = -1; // lp_flash_gather_set's choice; -1: the variable's
int lp_flash_gather_from(const char *v) { return v && v[0] == '1' && v[1] == 0; }
void lp_flash_gather_set(int on) { flash_gather_set = on != 0; }
static bool flash_gather() {
    static const bool env = lp_flash_gather_from(getenv("SLUICE_LP_FLASH_GATHER"));
    return flash_gather_set < 0 ? env : flash_gather_set != 0;
}

void lp_sparse_attn(lp_scratch *s, const lp_args *a) {
    const int n = a->n, H = a->idx_heads, D = a->idx_dim, C = a->compress, K = a->top_blocks;
    if (D != 128 || a->head_dim != 256 || a->heads != 8 * a->kv_heads || K != s->K || C != s->C)
        die("lp: dimensions the sparse kernels do not handle (idx_dim %d, head_dim %d, heads %d / %d, blocks %d / %d, compress %d / %d)", D, a->head_dim, a->heads, a->kv_heads, K, s->K, C, s->C);
    const int nb = (a->pos0 + n) / C; // blocks complete after the batch (their pooled keys are valid)
    const int ld = nb > 0 ? nb : 1;
    {
        sk_rms p = {};
        p.x = a->iq; p.y = a->iq; p.w = a->q_norm; p.n = D; p.inner = 1; p.x_outer = D; p.y_outer = D; p.rows = n * H; p.eps = a->eps;
        sk_rmsnorm(&p);
    }
    sk_lp_stage("lp_q_norm");
    sk_lp_idx_rope(a->iq, a->rope, n, H, D, a->n_rot);
    sk_lp_stage("lp_idx_rope");
    const int chunk = lp_scratch_chunk(s, ld);
    for (int t0 = 0; t0 < n; t0 += chunk) {
        const int nt = n - t0 < chunk ? n - t0 : chunk;
        const int pos = a->pos0 + t0;
        (score_mx() ? sk_lp_idx_score_mx : sk_lp_idx_score)(a->iq + (size_t)t0 * (size_t)H * (size_t)D, a->pool, s->scores, nt, pos, C, nb, ld, H, D);
        sk_lp_stage("lp_idx_score");
        sk_lp_idx_topk(s->scores, s->blocks, s->count, nt, pos, C, ld, K);
        sk_lp_stage("lp_idx_topk");
        sk_lp_idx_cells(s->blocks, s->count, s->cells, s->cnt, nt, pos, C, K);
        sk_lp_stage("lp_idx_cells");
        if (plain_list_kernel()) { // test hook: the plain list kernel of LP-B0 instead of the flash kernel (tells a kernel's deviation from its inputs', docs/dev/testing.md)
            sk_lp_attn_list(a->q + (size_t)t0 * (size_t)a->heads * (size_t)a->head_dim, a->kv_k, a->kv_v, s->cells, s->cnt, a->out + (size_t)t0 * (size_t)a->heads * (size_t)a->head_dim, nt,
                            a->kv_heads, a->n_ctx, s->max_cells);
            sk_lp_stage("lp_attn_list");
        } else
            (flash_gather() ? sk_lp_attn_flash_gather : sk_lp_attn_flash)(a->q + (size_t)t0 * (size_t)a->heads * (size_t)a->head_dim, a->kv_k, a->kv_v, s->cells, s->cnt, a->out + (size_t)t0 * (size_t)a->heads * (size_t)a->head_dim, nt,
                                                                          a->kv_heads, a->n_ctx, s->max_cells, s->ws);
        if (a->on_chunk || a->dump_idx || a->dump_scores) {
            sk_wait();
            if (a->on_chunk) a->on_chunk(a->ctx, t0, nt, s->blocks, s->count, s->cells, s->cnt, s->scores, ld, s->max_cells);
            for (int t = 0; t < nt; t++) {
                const int nv = (pos + t + 1) / C;
                if (nv <= K) continue; // the dense tokens are not recorded: the CPU's dump has the sparse tokens only
                if (a->dump_scores) {
                    const int head[3] = {a->layer, pos + t, nv};
                    fwrite(head, sizeof(int), 3, a->dump_scores);
                    fwrite(s->scores + (size_t)t * (size_t)ld, sizeof(float), (size_t)nv, a->dump_scores);
                }
                if (a->dump_idx) {
                    const int head[3] = {a->layer, pos + t, s->count[t]};
                    fwrite(head, sizeof(int), 3, a->dump_idx);
                    fwrite(s->blocks + (size_t)t * (size_t)K, sizeof(int), (size_t)s->count[t], a->dump_idx);
                }
            }
        }
    }
    if (a->dump_idx) fflush(a->dump_idx);
    if (a->dump_scores) fflush(a->dump_scores);
}
