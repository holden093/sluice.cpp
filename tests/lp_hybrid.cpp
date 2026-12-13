// LP-B12: the sparse path of the GPU forward (src/sycl/lp_sparse.cpp: selection and list attention on the device) in the loop of the CPU forward, on the OpenCL CPU device. Linked into sluice_lp
// (src/main.c, this file, tests/lp_cpu_dev.cpp), it installs the test hooks of model_idx.c / model.c when SLUICE_TEST_LP_HYBRID is set:
//   check  the device selects and attends for every sparse token of every batch of every indexer layer, with the batch's arguments (the indexer products from the CPU's own matrix kernels, as the CPU
//          computes them: the matrix products are the one part of the GPU forward that XMX-only kernels keep from this machine); the picks are compared with the CPU's (the number identical,
//          the overlap), and the attention output with the CPU's scan over the same list where the two lists are the same. The CPU forward goes on with its own picks and outputs.
//   sel    as check, and the CPU's cells are REPLACED by the device's picks: the forward goes on with the device's selection (the CPU's scan over the device's lists, so the attention output compared is
//          the CPU's over the device's list, for every sparse token).
//   full   as sel, and the CPU's attention output of the sparse tokens is replaced by the device's: the forward goes on with the device's selection and the device's list attention.
//   noise  no device: the CPU's attention output of every sparse token is multiplied by 1 + SLUICE_TEST_LP_NOISE (default 1.5e-6, the size of the device's deviation from the CPU's) times a seeded
//          uniform number in [-1, 1] (SLUICE_TEST_LP_NOISE_SEED): what a perturbation of the size of float rounding does to the forward, whatever its source (the evidence for rule 5).
// SLUICE_TEST_LP_STATS=FILE: the summary (also printed to stderr at exit); SLUICE_TEST_LP_DUMP_IDX / SLUICE_TEST_LP_DUMP_IDX_SCORES: the device's picks and scores in the formats of
// SLUICE_TEST_DUMP_IDX / SLUICE_TEST_DUMP_IDX_SCORES (for tools/sel_compare.py); SLUICE_LP_SCORE_MB / SLUICE_LP_CHUNK: the chunking of the scratch (lp_sparse.h). The model must not be loaded with a GPU.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

#include "lp_sparse.h"
extern "C" {
#include "model_impl.h"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"
#include "util.h"
}

namespace {

enum { M_OFF = 0, M_CHECK, M_SEL, M_FULL, M_NOISE };
int mode = M_OFF;

struct LayerStats { long tokens = 0, identical = 0; double overlap_sum = 0, min_overlap = 1; };
struct Stats {
    std::map<int, LayerStats> layers;
    long batches = 0, sparse_tokens = 0, attn_compared = 0, attn_skipped = 0, attn_bad = 0;
    double attn_worst = 0;
    int attn_worst_layer = -1, attn_worst_pos = -1;
    long max_list = 0;
} S;

lp_scratch *scratch;
// shared buffers, grown on demand
struct Buf { void *p = nullptr; size_t n = 0; };
Buf b_iq, b_qn, b_rope, b_pool, b_kk, b_kv, b_q, b_out;
void *shared(Buf &b, size_t n) {
    if (n > b.n) {
        if (b.p) sy_free(b.p);
        b.p = sy_alloc_shared(n);
        if (!b.p) die("lp_hybrid: no shared memory for %zu bytes", n);
        b.n = n;
    }
    return b.p;
}
void *alloc_fn(size_t n) { return sy_alloc_shared(n); }
void release_fn(void *p, size_t) { sy_free(p); }

std::vector<float> gpu_out; // [n][heads][head_dim] of the last selected call
std::vector<char> gpu_valid; // the token was sparse in it
int gpu_n = 0;

struct Cap {
    idx_sel *sel;
    int pos0, C, K;
    int layer;
    const model *m;
};

std::vector<char> same_list; // per token of the last batch: the device's picks are the CPU's (always true once the CPU's cells were replaced by the device's)

void on_chunk(void *ctx, int t0, int nt, const int *blocks, const int *count, const int *cells, const int *cnt, const float *, int, int max_cells) {
    Cap *c = (Cap *)ctx;
    LayerStats &ls = S.layers[c->layer];
    for (int t = 0; t < nt; t++) {
        const int tok = t0 + t, nv = (c->pos0 + tok + 1) / c->C;
        if (nv <= c->K) continue;
        const std::vector<int> g(blocks + (size_t)t * c->K, blocks + (size_t)t * c->K + count[t]);
        // the CPU's picks of this token, from its cells (before the device's replace them)
        const int tail = c->pos0 + tok + 1 - nv * c->C, nbk = (c->sel->count[tok] - tail) / c->C;
        std::vector<int> cpu;
        for (int j = 0; j < nbk; j++) cpu.push_back(c->sel->cells[tok][j * c->C] / c->C);
        std::sort(cpu.begin(), cpu.end());
        int inter = 0;
        for (size_t i = 0, j = 0; i < cpu.size() && j < g.size();) {
            if (cpu[i] == g[j]) { inter++; i++; j++; }
            else if (cpu[i] < g[j]) i++;
            else j++;
        }
        const double ov = cpu.empty() ? 1.0 : (double)inter / (double)cpu.size();
        ls.tokens++;
        ls.identical += cpu == g;
        ls.overlap_sum += ov;
        ls.min_overlap = std::min(ls.min_overlap, ov);
        S.sparse_tokens++;
        same_list[(size_t)tok] = cpu == g || mode >= M_SEL;
        gpu_valid[(size_t)tok] = 1;
        if (mode >= M_SEL) {
            memcpy(c->sel->cells[tok], cells + (size_t)t * max_cells, (size_t)cnt[t] * sizeof(int));
            c->sel->count[tok] = cnt[t];
        }
        if (cnt[t] > S.max_list) S.max_list = cnt[t];
    }
}

uint64_t noise_rng = 88172645463325252ull;
double noise_eps = 1.5e-6;

void selected(model *m, const layer *l, slot_state *st, const float *x, const float *q, int n, int pos0, idx_sel *sel) {
    if (mode == M_NOISE) return;
    const int C = m->idx_compress, K = m->idx_top_blocks, H = m->idx_heads, D = m->idx_dim, HK = m->n_head_kv, HD = m->head_dim, NH = m->n_head;
    const int nb = (pos0 + n) / C;
    gpu_n = 0;
    if (nb <= K) return; // every token of the batch is dense: the dense kernel's case, not the sparse path's
    static FILE *dump_idx = (FILE *)1, *dump_scores = (FILE *)1;
    if (dump_idx == (FILE *)1) dump_idx = getenv("SLUICE_TEST_LP_DUMP_IDX") ? fopen(getenv("SLUICE_TEST_LP_DUMP_IDX"), "wb") : nullptr;
    if (dump_scores == (FILE *)1) dump_scores = getenv("SLUICE_TEST_LP_DUMP_IDX_SCORES") ? fopen(getenv("SLUICE_TEST_LP_DUMP_IDX_SCORES"), "wb") : nullptr;
    if (!scratch) {
        const char *mb = getenv("SLUICE_LP_SCORE_MB"), *ck = getenv("SLUICE_LP_CHUNK");
        scratch = lp_scratch_new(K, C, m->n_ctx / C + 1, (size_t)(mb ? atoi(mb) : 32) << 20, ck ? atoi(ck) : 1024, alloc_fn, release_fn, m->n_head_kv);
    }
    float *iq = (float *)shared(b_iq, (size_t)n * H * D * 4);
    float *qn = (float *)shared(b_qn, (size_t)D * 4);
    float *rope = (float *)shared(b_rope, (size_t)n * m->n_rot * 4);
    uint16_t *pool = (uint16_t *)shared(b_pool, (size_t)(nb > 0 ? nb : 1) * D * 2);
    uint16_t *kk = (uint16_t *)shared(b_kk, (size_t)HK * m->n_ctx * HD * 2);
    uint16_t *vv = (uint16_t *)shared(b_kv, (size_t)HK * m->n_ctx * HD * 2);
    float *qa = (float *)shared(b_q, (size_t)n * NH * HD * 4);
    float *out = (float *)shared(b_out, (size_t)n * NH * HD * 4);
    model_mat_mul(m, &l->idx_q, x, n, iq);
    memcpy(qn, l->idx_q_norm, (size_t)D * 4);
    for (int t = 0; t < n; t++) model_rope_table(m, pos0 + t, rope + (size_t)t * m->n_rot);
    memcpy(pool, st->idx_pool, (size_t)nb * D * 2);
    memcpy(kk, st->kv_k, (size_t)HK * m->n_ctx * HD * 2);
    memcpy(vv, st->kv_v, (size_t)HK * m->n_ctx * HD * 2);
    memcpy(qa, q, (size_t)n * NH * HD * 4);
    Cap cap = {sel, pos0, C, K, (int)(l - m->layers), m};
    gpu_valid.assign((size_t)n, 0);
    same_list.assign((size_t)n, 0);
    lp_args a = {};
    a.iq = iq; a.q_norm = qn; a.rope = rope; a.pool = pool; a.q = qa; a.out = out; a.kv_k = kk; a.kv_v = vv;
    a.n = n; a.pos0 = pos0; a.layer = cap.layer; a.idx_heads = H; a.idx_dim = D; a.compress = C; a.top_blocks = K; a.n_rot = m->n_rot; a.heads = NH; a.kv_heads = HK; a.head_dim = HD; a.n_ctx = m->n_ctx;
    a.eps = m->rms_eps; a.on_chunk = on_chunk; a.ctx = &cap; a.dump_idx = dump_idx; a.dump_scores = dump_scores;
    lp_sparse_attn(scratch, &a);
    sk_wait();
    S.batches++;
    gpu_out.assign(out, out + (size_t)n * NH * HD);
    gpu_n = n;
}

// In check mode the lists the CPU scanned are its own; in sel and full mode they are the device's
void attended(model *m, const layer *l, slot_state *, int n, int pos0, const idx_sel *sel, float *a) {
    if (mode == M_NOISE) {
        const int NHD = m->n_head * m->head_dim;
        for (int t = 0; t < n; t++) {
            if (sel->count[t] < 0) continue;
            for (int i = 0; i < NHD; i++) {
                noise_rng ^= noise_rng << 13; noise_rng ^= noise_rng >> 7; noise_rng ^= noise_rng << 17;
                a[(size_t)t * NHD + i] *= (float)(1.0 + noise_eps * (2.0 * (double)(noise_rng >> 11) / 9007199254740992.0 - 1.0));
            }
            S.sparse_tokens++;
        }
        return;
    }
    if (!gpu_n || gpu_n != n) return;
    const int NH = m->n_head, HD = m->head_dim;
    for (int t = 0; t < n; t++) {
        if (!gpu_valid[(size_t)t] || sel->count[t] < 0) continue;
        const float *g = gpu_out.data() + (size_t)t * NH * HD;
        float *c = a + (size_t)t * NH * HD;
        if (!same_list[(size_t)t]) { S.attn_skipped++; continue; } // check mode: the CPU scanned its own list, which is not the device's
        double mx = 0, mxd = 0;
        for (int i = 0; i < NH * HD; i++) { mx = std::max(mx, (double)std::fabs(c[i])); mxd = std::max(mxd, (double)std::fabs(c[i] - g[i])); }
        S.attn_compared++;
        const double rel = mx > 0 ? mxd / mx : mxd;
        if (rel > S.attn_worst) { S.attn_worst = rel; S.attn_worst_layer = (int)(l - m->layers); S.attn_worst_pos = pos0 + t; }
        if (rel > 1e-4) S.attn_bad++;
        if (mode == M_FULL) memcpy(c, g, (size_t)NH * HD * 4);
    }
}

void summary() {
    if (mode == M_OFF) return;
    FILE *fs = getenv("SLUICE_TEST_LP_STATS") ? fopen(getenv("SLUICE_TEST_LP_STATS"), "w") : nullptr;
    for (FILE *f : {stderr, fs}) {
        if (!f) continue;
        fprintf(f, "lp_hybrid mode %s: %ld batches, %ld sparse tokens, longest list %ld cells\n", mode == M_CHECK ? "check" : mode == M_SEL ? "sel" : mode == M_NOISE ? "noise" : "full", S.batches, S.sparse_tokens, S.max_list);
        for (auto &kv : S.layers)
            fprintf(f, "lp_hybrid layer %d: %ld tokens, identical picks %ld (%.2f%%), mean overlap %.5f, min overlap %.3f\n", kv.first, kv.second.tokens, kv.second.identical,
                    kv.second.tokens ? 100.0 * (double)kv.second.identical / (double)kv.second.tokens : 0.0, kv.second.tokens ? kv.second.overlap_sum / (double)kv.second.tokens : 0.0, kv.second.min_overlap);
        fprintf(f, "lp_hybrid attention: %ld tokens compared, worst max|cpu - device| / max|cpu| %.3e (layer %d, position %d), %ld above 1e-4\n", S.attn_compared, S.attn_worst, S.attn_worst_layer, S.attn_worst_pos, S.attn_bad);
    }
    if (fs) fclose(fs);
}

struct Init {
    Init() {
        const char *e = getenv("SLUICE_TEST_LP_HYBRID");
        if (!e) return;
        mode = !strcmp(e, "check") ? M_CHECK : !strcmp(e, "sel") ? M_SEL : !strcmp(e, "full") ? M_FULL : !strcmp(e, "noise") ? M_NOISE : M_OFF;
        if (mode == M_OFF) die("SLUICE_TEST_LP_HYBRID=%s: check, sel, full or noise", e);
        if (getenv("SLUICE_TEST_LP_NOISE")) noise_eps = atof(getenv("SLUICE_TEST_LP_NOISE"));
        if (getenv("SLUICE_TEST_LP_NOISE_SEED")) noise_rng ^= (uint64_t)atoll(getenv("SLUICE_TEST_LP_NOISE_SEED")) * 0x9e3779b97f4a7c15ull;
        model_test_hooks.selected = selected;
        model_test_hooks.attended = attended;
        atexit(summary);
    }
} init [[maybe_unused]];

} // namespace
