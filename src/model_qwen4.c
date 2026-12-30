// Forward pass of qwen4exp (GGUF arch qwen4exp), the CPU trunk: hyper-connections around every block, Gated DeltaNet, attention, and MoE.
// The math follows llama.cpp's src/models/qwen4exp.cpp (build_hc_mix, build_hc_combine, the trunk loop). The n-gram (PLE) layer is q4_ple below; the sparse-attention
// indexer, which chooses the cells an attention layer reads once the context is longer than its budget, is src/model_idx.c (called from attn_full in model.c).
//
// The residual of a token is hc streams of n_embd floats: [n][hc][n_embd]. A block reads the mean of its streams after a gated mixer (hc_mix) and adds its
// output back into every stream with a weight of its own (hc_combine). The head mixer takes the place of the output norm.
#define _GNU_SOURCE
#include "gpu.h"
#include "model_impl.h"
#include "quant.h"
#include "steer.h"
#include "util.h"

#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <string.h>
#include <unistd.h>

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
    if (tap && m->q4_inner_taps) tap(tap_ctx, "hc_down", il, lo_inject, n, n_rows);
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


// ---- the n-gram (PLE) layer ---------------------------------------------------------------------------------------------------------------------------------

typedef struct {
    model *m;
    layer *l;
    const float *key, *value; // [n][hc * D], [n][D]
    float *res;               // [n][hc][D]
    float *gate;              // [n][hc]
    float *gated, *normalized; // [n][hc][D]
    int n;
} ple_ctx;

// Per token: the gate of every stream from the key and the layer's residual, the value scaled by it, and its grouped norm.
static void ple_token_task(void *arg, int t, int thread) {
    (void)thread;
    ple_ctx *c = arg;
    const model *m = c->m;
    const layer *l = c->l;
    const int hc = m->hc, D = m->n_embd;
    float kn[D], qn[D];
    const float inv_sqrt = 1.0f / sqrtf((float)D);
    for (int s = 0; s < hc; s++) {
        const size_t row = (size_t)t * (size_t)hc + (size_t)s;
        model_rms_norm_mul(D, kn, c->key + row * (size_t)D, l->ple_norm_key + (size_t)s * (size_t)D, m->rms_eps);
        model_rms_norm_mul(D, qn, c->res + row * (size_t)D, l->ple_norm_query + (size_t)s * (size_t)D, m->rms_eps);
        double dot = 0;
        for (int i = 0; i < D; i++) dot += (double)(kn[i] * qn[i]);
        const float sc = (float)dot * inv_sqrt;
        const float sgn = sc > 0 ? 1.0f : sc < 0 ? -1.0f : 0.0f;
        const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
        float z = sgn * mag;
        vec_sigmoid(1, &z, &z);
        c->gate[row] = z;
        float *g = c->gated + row * (size_t)D;
        const float *v = c->value + (size_t)t * (size_t)D;
        for (int i = 0; i < D; i++) g[i] = v[i] * z;
        model_rms_norm_mul(D, c->normalized + row * (size_t)D, g, l->ple_norm_conv + (size_t)s * (size_t)D, m->rms_eps);
    }
}

typedef struct {
    model *m;
    const layer *l;
    const float *x; // [n][channels]
    float *out;     // [n][channels], the conv before silu
    int n, channels, n_keep;
} conv_ple_ctx;

// Depthwise causal conv over the tokens, dilated by the n-gram size: out[t] = sum_k w[k] * x[t - (K - 1 - k) * dilation], the history of the earlier batches in front.
// The weights are half precision, converted to float at load. As in ggml's matrix product, the inputs follow the weights' type: float for F16 weights (rounding them to half precision
// first deviates from the oracle by 6e-9 in 1 - cosine, 1e-14 without), rounded to BF16 for BF16 weights (without it a file with BF16 weights was off its reference by 5e-7); the history stays float. Also: the new history (the last hist columns of
// history + batch) and the rollback points (the history after the first n - k tokens, for k = 1..n_keep).
static void ple_conv_task(void *arg, int task, int thread) {
    (void)thread;
    conv_ple_ctx *c = arg;
    model *m = c->m;
    const int K = m->ple_conv_kernel, dil = m->ple.ngram, H = m->ple_hist_len, n = c->n, ch = c->channels;
    const size_t stride = (size_t)ch * (size_t)H; // floats of one history
    const int c0 = task * 64, c1 = c0 + 64 < ch ? c0 + 64 : ch;
    float *pad = xmalloc(((size_t)H + (size_t)n) * sizeof(float));
    const int bf16 = m->ple_conv_type == T_BF16;
    float *rounded = bf16 ? xmalloc(((size_t)H + (size_t)n) * sizeof(float)) : NULL;
    uint16_t *half = bf16 ? xmalloc(((size_t)H + (size_t)n) * sizeof(uint16_t)) : NULL;
    for (int cc = c0; cc < c1; cc++) {
        float *hist = m->ple_hist + (size_t)cc * (size_t)H;
        memcpy(pad, hist, (size_t)H * sizeof(float));
        for (int t = 0; t < n; t++) pad[H + t] = c->x[(size_t)t * (size_t)ch + (size_t)cc]; // the state keeps the normalized values as floats
        const float *w = c->l->ple_conv + (size_t)cc * (size_t)K;
        const float *x = pad;
        if (bf16) {
            quant_input(T_BF16, pad, half, H + n);
            quant_decode_row(T_BF16, half, rounded, H + n);
            x = rounded;
        }
        for (int t = 0; t < n; t++) {
            float sum = 0;
            for (int k = 0; k < K; k++) sum += w[k] * x[t + k * dil];
            c->out[(size_t)t * (size_t)ch + (size_t)cc] = sum;
        }
        for (int k = 1; k <= c->n_keep; k++) memcpy(m->ple_snap + (size_t)(k - 1) * stride + (size_t)cc * (size_t)H, pad + (n - k), (size_t)H * sizeof(float));
        memcpy(hist, pad + n, (size_t)H * sizeof(float));
    }
    free(pad);
    free(rounded);
    free(half);
}

// The token-only part of the n-gram layer (Q4.10n): the table's rows of the batch (the hash of each token and its predecessors, the reads) decoded to floats, emb [n][n_heads][ple_row].
// It reads nothing of the residual, so the GPU backend runs it on the E-cores while layer 0 runs. p is the pool of the reads; *seconds gets the hash and read time. seq[t] is the id at
// position pos0 + t, for t from -(ngram - 1) where that position is 0 or more: m->kv_tokens + pos0 for a batch that q4_run wrote there, or an ahead job's own copy (N1).
static void ple_rows_seq(model *m, pool *p, int n, int pos0, const int *seq, float *emb, double *seconds) {
    const int nh = m->ple.n_heads;
    const double t0 = now_sec();
    int64_t *rows = xmalloc((size_t)n * (size_t)nh * sizeof(int64_t));
    for (int t = 0; t < n; t++) {
        int prev[8];
        for (int k = 0; k < m->ple.ngram - 1; k++) prev[k] = pos0 + t - 1 - k >= 0 ? seq[t - 1 - k] : -1;
        ple_hash_rows(&m->ple, seq[t], prev, rows + (size_t)t * (size_t)nh);
    }
    const int row_vals = m->ple_row;
    const size_t rb = gguf_row_bytes(m->ple_type, row_vals);
    uint8_t *raw = xmalloc((size_t)n * (size_t)nh * rb);
    char err[256];
    if (ple_reader_get(m->ple_rd, p, rows, n * nh, raw, err, sizeof err) < 0) die("the n-gram table: %s", err);
    if (seconds) *seconds = now_sec() - t0;
    for (int i = 0; i < n * nh; i++) quant_decode_row(m->ple_type, raw + (size_t)i * rb, emb + (size_t)i * (size_t)row_vals, row_vals);
    free(raw);
    free(rows);
}

void model_q4_ple_rows(model *m, pool *p, int n, int pos0, float *emb, double *seconds) { ple_rows_seq(m, p, n, pos0, m->kv_tokens + pos0, emb, seconds); }

// The E-core worker (Q4.10n): one thread pinned to the first E-core with a pool of E-cores for the reads, started lazily (at the model's first job or hint); a job is a batch's rows. The CPUs
// are the upper half of the online ones (cpu4-7 of the Core Ultra 7 258V: the P-cores keep cpu0-3). SLUICE_TEST_PLE_PRE_DELAY_MS (tests only): the worker waits this long before every job
// (the current batch's and an ahead job), so a reader that does not wait for it sees stale rows.
// N1, the read-ahead: two jobs, run one after the other by the one thread (the table reader and its row cache have no lock): the current batch's job (cur) first, then the ahead job, the rows
// of the batch that a hint (model_q4_ple_pre_hint) announced, read while the current batch runs on the GPU. An ahead job carries its own copy of the ids it hashes from (the ngram - 1 ids
// before its batch, -1 before position 0, then its n ids): m->kv_tokens changes under it (rollback, model_set_history). All counters of m->t are written by the calling thread only.
typedef struct ple_job {
    int state; // 0 none, 1 pending, 2 running, 3 done
    int n, pos0;
    float *emb;
    int *ids; // NULL: the current batch's job, which hashes from m->kv_tokens as before N1; an ahead job: its copy, [ngram - 1 + n]
    double seconds;
} ple_job;

typedef struct ple_pre {
    pthread_t thread;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int quit;
    model *m;
    ple_job cur, ahead;
    int *ahead_ids; // the ahead job's copy: ngram - 1 + n_ubatch ids
    int *hint, hint_n; // the pending hint: its ids (n_ubatch), 0: none
    int first_cpu, n_cpus;
} ple_pre;

static void *ple_pre_main(void *arg) {
    ple_pre *w = arg;
    pool *p = pool_create_on(w->n_cpus, w->first_cpu); // this thread is worker 0 of the pool, pinned to first_cpu
    for (;;) {
        pthread_mutex_lock(&w->mu);
        while (!w->quit && w->cur.state != 1 && w->ahead.state != 1) pthread_cond_wait(&w->cv, &w->mu);
        if (w->quit) { pthread_mutex_unlock(&w->mu); break; }
        ple_job *j = w->cur.state == 1 ? &w->cur : &w->ahead; // the current batch's job first
        j->state = 2;
        pthread_mutex_unlock(&w->mu);
        const char *delay = getenv("SLUICE_TEST_PLE_PRE_DELAY_MS");
        if (delay) usleep((useconds_t)atoi(delay) * 1000);
        const model *m = w->m;
        if (j->ids) ple_rows_seq(w->m, p, j->n, j->pos0, j->ids + (m->ple.ngram - 1), j->emb, &j->seconds);
        else model_q4_ple_rows(w->m, p, j->n, j->pos0, j->emb, &j->seconds);
        pthread_mutex_lock(&w->mu);
        j->state = 3;
        pthread_cond_broadcast(&w->cv);
        pthread_mutex_unlock(&w->mu);
    }
    pool_destroy(p);
    return NULL;
}

static ple_pre *ple_pre_get(model *m) {
    if (m->ple_pre) return m->ple_pre;
    ple_pre *w = xcalloc(1, sizeof *w);
    pthread_mutex_init(&w->mu, NULL);
    pthread_cond_init(&w->cv, NULL);
    w->m = m;
    const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    w->first_cpu = ncpu >= 2 ? (int)(ncpu / 2) : 0;
    w->n_cpus = ncpu >= 2 ? (int)(ncpu - ncpu / 2) : 1;
    if (w->n_cpus > pool_threads(m->pool)) w->n_cpus = pool_threads(m->pool); // the reader has a buffer a thread of the main pool
    w->hint = xmalloc((size_t)(m->n_ubatch > 0 ? m->n_ubatch : 1) * sizeof(int));
    w->ahead_ids = xmalloc(((size_t)m->ple.ngram + (size_t)(m->n_ubatch > 0 ? m->n_ubatch : 1)) * sizeof(int));
    if (pthread_create(&w->thread, NULL, ple_pre_main, w)) die_errno("pthread_create n-gram prefetch");
    m->ple_pre = w;
    return w;
}

// With w->mu held: blocks while job j is pending or running; the time goes to the --stats "(n-gram wait)" line.
static void job_wait_locked(model *m, ple_pre *w, ple_job *j) {
    if (j->state != 1 && j->state != 2) return;
    const double t0 = now_sec();
    while (j->state == 1 || j->state == 2) pthread_cond_wait(&w->cv, &w->mu);
    m->t.ple_wait += now_sec() - t0;
}

// With w->mu held: the ahead job stops (a pending one is taken back before it starts, a running one is waited for) and its rows are dropped; counted as a dropped read-ahead. Its seconds of
// work, if it ran, go to m->t.ple ("(n-gram reads)").
static void ahead_drop_locked(model *m, ple_pre *w) {
    if (!w->ahead.state) return;
    if (w->ahead.state == 1) w->ahead.state = 0;
    job_wait_locked(m, w, &w->ahead);
    if (w->ahead.state == 3) m->t.ple += w->ahead.seconds;
    w->ahead.state = 0;
    m->t.ple_ahead_dropped++;
}

// Settle (N1): before anything that changes what an ahead job assumes (the position, the history, the state) and before the caller frees a row buffer or reads the table itself. Waits for
// every job of the worker to stop, drops the ahead job and the pending hint. A no-op without a worker.
void model_q4_ple_pre_settle(model *m) {
    ple_pre *w = m->ple_pre;
    if (!w) return;
    pthread_mutex_lock(&w->mu);
    w->hint_n = 0;
    ahead_drop_locked(m, w);
    job_wait_locked(m, w, &w->cur);
    pthread_mutex_unlock(&w->mu);
}

// The qwen4exp part of model_decode_hint (src/model.c checks the backend first): the ids of the batch after the next one, copied. Ignored without an n-gram layer, with SLUICE_PLE_AHEAD=0
// (read at the model's first hint) and for fewer than 64 or more than n_ubatch tokens; a later hint replaces an earlier one that no batch has taken yet.
void model_q4_ple_pre_hint(model *m, const int *ids, int n) {
    if (m->ple_layer < 0 || !m->ple_rd) return;
    if (!m->ple_ahead) {
        const char *v = getenv("SLUICE_PLE_AHEAD");
        m->ple_ahead = v && !strcmp(v, "0") ? 2 : 1;
    }
    if (m->ple_ahead != 1 || !ids || n < 64 || n > m->n_ubatch) return;
    ple_pre *w = ple_pre_get(m);
    pthread_mutex_lock(&w->mu);
    memcpy(w->hint, ids, (size_t)n * sizeof(int));
    w->hint_n = n;
    pthread_mutex_unlock(&w->mu);
}

// The ahead job holds exactly the arriving batch: the same position, the same count, every id the same, and the ngram - 1 ids before the position (m->kv_tokens, -1 before 0) the same as its copy.
static int ahead_matches(const model *m, const ple_pre *w, const int *tokens, int n, int pos0) {
    const ple_job *j = &w->ahead;
    if (j->pos0 != pos0 || j->n != n) return 0;
    const int c = m->ple.ngram - 1;
    for (int i = 0; i < c; i++) {
        const int pos = pos0 - c + i;
        if (j->ids[i] != (pos >= 0 ? m->kv_tokens[pos] : -1)) return 0;
    }
    for (int t = 0; t < n; t++)
        if (j->ids[c + t] != tokens[t]) return 0;
    return 1;
}

// A batch starts (q4_run, after it wrote tokens into m->kv_tokens[pos0 ..]): returns the buffer that holds, or will hold once model_q4_ple_pre_wait returns, this batch's rows: emb or, when
// an ahead job read exactly this batch, emb_ahead (the caller swaps its two buffers then). An ahead job that does not match is dropped after it stopped, and the current job is started into emb.
// A pending hint then becomes the next ahead job, into the buffer that does not hold this batch's rows, unless its batch would end past the context.
float *model_q4_ple_pre_batch(model *m, const int *tokens, int n, int pos0, float *emb, float *emb_ahead) {
    ple_pre *w = ple_pre_get(m);
    pthread_mutex_lock(&w->mu);
    if (w->cur.state == 1 || w->cur.state == 2) die("n-gram prefetch: a job is still running");
    float *rows = emb;
    int matched = 0;
    if (w->ahead.state) {
        if (ahead_matches(m, w, tokens, n, pos0)) {
            if (w->ahead.emb != emb_ahead) die("n-gram read-ahead: the rows are not in the ahead buffer");
            job_wait_locked(m, w, &w->ahead);
            m->t.ple += w->ahead.seconds;
            w->ahead.state = 0;
            m->t.ple_ahead_used++;
            rows = emb_ahead;
            matched = 1;
        } else {
            ahead_drop_locked(m, w);
        }
    }
    if (!matched) w->cur = (ple_job){.state = 1, .n = n, .pos0 = pos0, .emb = emb};
    else w->cur.state = 0;
    if (w->hint_n) {
        const int nn = w->hint_n, p1 = pos0 + n, c = m->ple.ngram - 1;
        w->hint_n = 0;
        if (p1 + nn <= m->n_ctx) {
            int *ids = w->ahead_ids;
            for (int i = 0; i < c; i++) {
                const int pos = p1 - c + i;
                ids[i] = pos >= 0 ? m->kv_tokens[pos] : -1;
            }
            memcpy(ids + c, w->hint, (size_t)nn * sizeof(int));
            w->ahead = (ple_job){.state = 1, .n = nn, .pos0 = p1, .emb = rows == emb ? emb_ahead : emb, .ids = ids};
        }
    }
    pthread_cond_broadcast(&w->cv);
    pthread_mutex_unlock(&w->mu);
    return rows;
}

// The current batch's job alone (the test hook gpu_sycl_q4_ple): an ahead job is settled first.
void model_q4_ple_pre_start(model *m, int n, int pos0, float *emb) {
    model_q4_ple_pre_settle(m);
    ple_pre *w = ple_pre_get(m);
    pthread_mutex_lock(&w->mu);
    if (w->cur.state == 1 || w->cur.state == 2) die("n-gram prefetch: a job is still running");
    w->cur = (ple_job){.state = 1, .n = n, .pos0 = pos0, .emb = emb};
    pthread_cond_broadcast(&w->cv);
    pthread_mutex_unlock(&w->mu);
}

// Blocks until the current batch's job is done (an ahead job goes on); returns the seconds of its hash and reads, 0 when the batch started none (no worker, or its rows came from the
// read-ahead). The time blocked goes to m->t.ple_wait.
double model_q4_ple_pre_wait(model *m) {
    ple_pre *w = m->ple_pre;
    if (!w) return 0;
    pthread_mutex_lock(&w->mu);
    job_wait_locked(m, w, &w->cur);
    double s = 0;
    if (w->cur.state == 3) {
        w->cur.state = 0;
        s = w->cur.seconds;
    }
    pthread_mutex_unlock(&w->mu);
    return s;
}

// Tests: blocks until the worker has no job pending or running, and changes nothing else (a done ahead job stays for its batch).
void model_q4_ple_pre_idle(model *m) {
    ple_pre *w = m->ple_pre;
    if (!w) return;
    pthread_mutex_lock(&w->mu);
    while (w->cur.state == 1 || w->cur.state == 2 || w->ahead.state == 1 || w->ahead.state == 2) pthread_cond_wait(&w->cv, &w->mu);
    pthread_mutex_unlock(&w->mu);
}

void model_q4_ple_pre_free(model *m) {
    ple_pre *w = m->ple_pre;
    if (!w) return;
    model_q4_ple_pre_settle(m);
    pthread_mutex_lock(&w->mu);
    w->quit = 1;
    pthread_cond_broadcast(&w->cv);
    pthread_mutex_unlock(&w->mu);
    pthread_join(w->thread, NULL);
    pthread_mutex_destroy(&w->mu);
    pthread_cond_destroy(&w->cv);
    free(w->hint);
    free(w->ahead_ids);
    free(w);
    m->ple_pre = NULL;
}

// build_ple: the layer's input residual gets the n-gram embedding's contribution. See src/model_ple.h for the rows.
static void q4_ple(model *m, int il, float *res, int n, int pos0, int n_keep, q4_tap_fn tap, void *tap_ctx) {
    layer *l = &m->layers[il];
    const int hc = m->hc, D = m->n_embd, nh = m->ple.n_heads, ch = hc * D;
    const size_t mark = m->arena_used;
    const int row_vals = m->ple_row;
    float *emb = model_arena_alloc(m, (size_t)n * (size_t)nh * (size_t)row_vals * 4);
    double secs = 0;
    model_q4_ple_pre_settle(m); // N1: the reader has one user; the CPU path reads on this thread
    model_q4_ple_rows(m, m->pool, n, pos0, emb, &secs);
    m->t.ple += secs;
    if (tap) tap(tap_ctx, "ple_embd", -1, emb, n, nh * row_vals);

    float *key = model_arena_alloc(m, (size_t)n * (size_t)ch * 4), *value = model_arena_alloc(m, (size_t)n * (size_t)D * 4);
    model_mat_mul(m, &l->ple_key, emb, n, key);
    model_mat_mul(m, &l->ple_value, emb, n, value);
    float *gate = model_arena_alloc(m, (size_t)n * (size_t)hc * 4), *gated = model_arena_alloc(m, (size_t)n * (size_t)ch * 4), *normalized = model_arena_alloc(m, (size_t)n * (size_t)ch * 4);
    ple_ctx pc = {m, l, key, value, res, gate, gated, normalized, n};
    pool_run(m->pool, ple_token_task, &pc, n);
    if (m->ple_probe) {
        memcpy(m->ple_probe->key, key, (size_t)n * (size_t)ch * 4);
        memcpy(m->ple_probe->value, value, (size_t)n * (size_t)D * 4);
        memcpy(m->ple_probe->gate, gate, (size_t)n * (size_t)hc * 4);
        memcpy(m->ple_probe->normalized, normalized, (size_t)n * (size_t)ch * 4);
    }
    if (tap) {
        tap(tap_ctx, "ple_gate", il, gate, n, hc);
        tap(tap_ctx, "ple_gated_value", il, gated, n, ch);
    }
    float *conv = model_arena_alloc(m, (size_t)n * (size_t)ch * 4);
    conv_ple_ctx cc = {m, l, normalized, conv, n, ch, n_keep};
    pool_run(m->pool, ple_conv_task, &cc, (ch + 63) / 64);
    vec_silu(n * ch, conv, conv);
    if (tap) tap(tap_ctx, "ple_conv_out", il, conv, n, ch);
    for (size_t i = 0; i < (size_t)n * (size_t)ch; i++) {
        const float add = gated[i] + conv[i];
        res[i] += add;
    }
    m->arena_used = mark;
}

// The conv history of the n-gram layer as the state the core carries (arch_desc.extra): [channels][hist] floats.
static size_t ple_hist_bytes(const model *m) { return (size_t)m->hc * (size_t)m->n_embd * (size_t)m->ple_hist_len * sizeof(float); }
static void ple_alloc(model *m) {
    m->ple_hist = model_res_alloc(m, ple_hist_bytes(m));
    memset(m->ple_hist, 0, ple_hist_bytes(m));
    m->resident += ple_hist_bytes(m);
}
static void ple_reset(model *m) { memset(m->ple_hist, 0, ple_hist_bytes(m)); }
static void ple_save(const model *m, void *dst) { memcpy(dst, m->ple_hist, ple_hist_bytes(m)); }
static void ple_load(model *m, const void *src) { memcpy(m->ple_hist, src, ple_hist_bytes(m)); }
// The rollback points [n_keep][hc * D][hist]: with a GPU backend that keeps rollback points (Q4.9f) shared memory (page-rounded: map_shared, like the conv and DeltaNet snapshots in src/state.c), else the heap.
static size_t ple_snap_map_bytes(const model *m, int n_keep) { return ((size_t)n_keep * ple_hist_bytes(m) + 4095) & ~(size_t)4095; }
static void ple_snap_alloc(model *m, int n_keep) {
    if (m->gpu_rollback) {
        m->ple_snap = map_shared(ple_snap_map_bytes(m, n_keep));
    } else {
        free(m->ple_snap);
        m->ple_snap = xaligned((size_t)n_keep * ple_hist_bytes(m));
    }
}
static void ple_snap_free(model *m) {
    if (m->ple_snap && m->gpu_rollback) unmap_shared(m->ple_snap, ple_snap_map_bytes(m, m->snap_cap)); // snap_cap: the size it was allocated with (ensure_snapshots frees before it changes it)
    else free(m->ple_snap);
    m->ple_snap = NULL;
}
static void ple_restore(model *m, int n) { memcpy(m->ple_hist, (char *)m->ple_snap + (size_t)(n - 1) * ple_hist_bytes(m), ple_hist_bytes(m)); }

const extra_ops q4_extra_ops = {.name = "qwen4exp n-gram conv history", .alloc = ple_alloc, .state_bytes = ple_hist_bytes, .reset = ple_reset, .save = ple_save, .load = ple_load,
                                .snap_alloc = ple_snap_alloc, .snap_free = ple_snap_free, .restore = ple_restore};

void model_q4_ple_op(model *m, int il, float *res, int n, int pos0, int n_keep) { q4_ple(m, il, res, n, pos0, n_keep, NULL, NULL); }

static void q4_run_step(model *m, int il, int si, float *res, int n, int pos0, int crop, int n_keep, q4_tap_fn tap, void *tap_ctx) {
    const int hc = m->hc, D = m->n_embd;
    const int is_head = m->mtp && il == m->head; // the MTP block: not in the schedule, its own slot and no cache visit
    if (si < 0 && !is_head) die("qwen4exp has no layer %d", il);
    layer *l = &m->layers[il];
    slot_state *st = is_head ? &m->slots[m->head_slot] : &m->slots[m->sched[si].slot];
    const size_t mark = m->arena_used;

    float *mixed = model_arena_alloc(m, (size_t)n * (size_t)D * 4);
    float *inject = model_arena_alloc(m, (size_t)n * (size_t)hc * 4);
    float *out = model_arena_alloc(m, (size_t)n * (size_t)D * 4);

    if (il == m->ple_layer) q4_ple(m, il, res, n, pos0, n_keep, tap, tap_ctx); // the n-gram embedding enters the residual before the layer's first mixer

    m->q4_tap = m->q4_inner_taps ? tap : NULL; // the taps inside the blocks (dn_*, at_*, ffn_*)
    m->q4_tap_ctx = tap_ctx;

    // The attention (or Gated DeltaNet) block.
    model_q4_hc_mix(m, il, res, n, l->hc_attn_norm, &l->hc_attn_down, &l->hc_attn_up, hc, mixed, inject, tap, tap_ctx);
    const double t_stage = now_sec();
    if (l->recurrent) {
        model_attn_linear(m, l, st, mixed, n, n_keep, out);
        m->t.deltanet += now_sec() - t_stage;
    } else {
        model_attn_full(m, l, st, mixed, n, pos0, out);
        m->t.attention += now_sec() - t_stage;
    }
    if (tap && m->q4_inner_taps) tap(tap_ctx, "blk_out", il, out, n, D);
    model_q4_hc_combine(m, res, out, inject, n);
    if (tap) tap(tap_ctx, "hc_combine", il, res, n, hc * D);

    // The MoE block, on the rows that produce an output (the last layer of a batch drops the others, as the reference's graph does; the attention above needed them all).
    float *res_f = res + (size_t)crop * (size_t)hc * (size_t)D;
    const int nf = n - crop;
    model_q4_hc_mix(m, il, res_f, nf, l->hc_ffn_norm, &l->hc_ffn_down, &l->hc_ffn_up, hc, mixed, inject, tap, tap_ctx);
    model_ffn(m, l, il, si, mixed, nf, out);
    if (tap && m->q4_inner_taps) tap(tap_ctx, "blk_out", il, out, nf, D);
    model_q4_hc_combine(m, res_f, out, inject, nf);
    if (!is_head && steer_layer_active(m->steer, il, m->steer_scale))
        steer_apply_cpu(steer_layer_vec(m->steer, il), steer_mode(m->steer), m->steer_scale, res_f, nf * hc, D);
    if (tap) tap(tap_ctx, "l_last", il, res_f, nf, hc * D);
    m->q4_tap = NULL;
    m->q4_tap_ctx = NULL;
    m->arena_used = mark;
}

void model_q4_run_layer(model *m, int il, float *res, int n, int pos0, int crop, int n_keep, q4_tap_fn tap, void *tap_ctx) {
    int si = -1;
    for (int i = 0; i < m->n_sched; i++) if (m->sched[i].physical == il) si = i;
    q4_run_step(m, il, si, res, n, pos0, crop, n_keep, tap, tap_ctx);
}

// A merged projection (qkv rows then z rows, beta rows then alpha rows) as two matrices over the same weights: the rows [0, n_first) and the rest. No copy.
void model_q4_split_rows(const matrix *both, int n_first, matrix *first, matrix *second) {
    if (n_first < 1 || n_first >= both->n_out) die("a merged projection of %d rows cannot be split after %d", both->n_out, n_first);
    *first = *second = *both;
    first->n_out = n_first;
    second->n_out = both->n_out - n_first;
    if (both->t && gguf_is_xe2(both->t->type)) {
        for (int p = 0; p < 3; p++)
            second->plane[p] = both->plane[p] ? both->plane[p] + (size_t)n_first * xe2_plane_row_bytes(both->t->type, p, both->n_in) : NULL;
        second->data = (uint8_t *)second->plane[0];
    } else {
        second->data = both->data + (size_t)n_first * both->row_bytes;
        second->plane[0] = second->data;
    }
}

void model_q4_embed_rows(model *m, const int *tokens, int n, float *out) {
    const int hc = m->hc, D = m->n_embd;
    for (int t = 0; t < n; t++) {
        float *first = out + (size_t)t * (size_t)hc * (size_t)D;
        model_read_embed_row(m, tokens[t], first);
        for (int s = 1; s < hc; s++) memcpy(first + (size_t)s * (size_t)D, first, (size_t)D * 4);
    }
}

float *model_q4_forward(model *m, const float *emb, int n, int n_output, int n_keep, int pos0) {
    const int hc = m->hc, D = m->n_embd;
    float *res = model_arena_alloc(m, (size_t)n * (size_t)hc * (size_t)D * 4);
    for (int t = 0; t < n; t++)
        for (int s = 0; s < hc; s++) memcpy(res + ((size_t)t * (size_t)hc + (size_t)s) * (size_t)D, emb + (size_t)t * (size_t)D, (size_t)D * 4);
    float *h = model_arena_alloc(m, (size_t)n_output * (size_t)D * 4);
    const size_t keep = m->arena_used; // res and h stay; each layer's scratch is released after it

    for (int si = 0; si < m->n_sched; si++) {
        const int il = m->sched[si].physical;
        m->arena_used = keep;
        if (m->tick) m->tick(m->tick_ctx);
        const int crop = si == m->n_sched - 1 ? n - n_output : 0; // the reference's last layer keeps the output rows only
        q4_run_step(m, il, si, res, n, pos0, crop, n_keep, NULL, NULL);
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
    m->hid = res + (size_t)(n - n_output) * (size_t)hc * (size_t)D; // the draft head reads the residual before the head mixer, flat
    return h;
}

// ---- the MTP head ---------------------------------------------------------------------------------------------------------------------------------------------
// One block like a trunk layer (hyper-connection mixers, attention with an indexer and its own KV, MoE), entered with the embedding of the token and the
// main model's residual: per stream, eh_proj(concat(rms(embedding) * enorm, rms(h of the stream) * hnorm[stream])); its own residual is the next step's h; its logits come
// from its own head mixer (nextn.hc_head_*) and output.weight. The reference is graph_mtp in qwen4exp.cpp.

void model_q4_mtp_load(model *m, const gguf *g) {
    char buf[128];
    const int hc = m->hc, D = m->n_embd;
#define NAME(t) arch_tensor_name(m->arch, buf, sizeof buf, m->head, (t))
    model_load_matrix(m, g, NAME(ARCH_T_MTP_EH_PROJ), &m->eh_proj);
    m->enorm = model_load_f32(m, g, NAME(ARCH_T_MTP_ENORM));
    m->hnorm = model_load_f32(m, g, NAME(ARCH_T_MTP_HNORM));
    m->mtp_hc_norm = model_load_f32(m, g, NAME(ARCH_T_MTP_HC_HEAD_NORM));
    model_load_matrix(m, g, NAME(ARCH_T_MTP_HC_HEAD_DOWN), &m->mtp_hc_down);
    model_load_matrix(m, g, NAME(ARCH_T_MTP_HC_HEAD_UP), &m->mtp_hc_up);
#undef NAME
    if (m->eh_proj.n_in != 2 * D || m->eh_proj.n_out != D || m->mtp_hc_down.n_in != hc * D || m->mtp_hc_down.n_out != m->hc_rank || m->mtp_hc_up.n_in != m->hc_rank || m->mtp_hc_up.n_out != hc * D)
        die("the MTP head has projections of shapes %d x %d, %d x %d and %d x %d, expected %d x %d, %d x %d and %d x %d", m->eh_proj.n_in, m->eh_proj.n_out, m->mtp_hc_down.n_in, m->mtp_hc_down.n_out, m->mtp_hc_up.n_in,
            m->mtp_hc_up.n_out, 2 * D, D, hc * D, m->hc_rank, m->hc_rank, hc * D);
}

void model_q4_mtp_forward(model *m, const int *tokens, const float *h_in, int n, float *h_out, float *logits) {
    if (!m->mtp) die("the MTP head is not loaded");
    if (m->mtp_past + n > m->n_ctx) die("MTP context full: %d + %d > %d", m->mtp_past, n, m->n_ctx);
    if (m->gpu && gpu_q4_mtp(m, tokens, h_in, n, h_out, logits)) return; // Q4.9f: with the GPU backend the head runs on the device (SLUICE_Q4_MTP_GPU=0: here); 0: this pass runs here
    const int hc = m->hc, D = m->n_embd;
    const model_timers saved = m->t;
    const double t0 = now_sec();
    m->arena_used = 0;

    // the input of each stream: the token's normed embedding, then the stream's normed hidden state
    float *concat = model_arena_alloc(m, (size_t)n * (size_t)hc * (size_t)D * 2 * 4);
    float *embd = model_arena_alloc(m, (size_t)D * 4), *en = model_arena_alloc(m, (size_t)D * 4);
    for (int t = 0; t < n; t++) {
        model_read_embed_row(m, tokens[t], embd);
        model_rms_norm_mul(D, en, embd, m->enorm, m->rms_eps);
        for (int s = 0; s < hc; s++) {
            float *row = concat + ((size_t)t * (size_t)hc + (size_t)s) * (size_t)D * 2;
            memcpy(row, en, (size_t)D * 4);
            model_rms_norm_mul(D, row + D, h_in + ((size_t)t * (size_t)hc + (size_t)s) * (size_t)D, m->hnorm + (size_t)s * (size_t)D, m->rms_eps);
        }
    }
    float *res = model_arena_alloc(m, (size_t)n * (size_t)hc * (size_t)D * 4);
    model_mat_mul(m, &m->eh_proj, concat, n * hc, res);

    q4_run_step(m, m->head, -1, res, n, m->mtp_past, 0, 0, NULL, NULL);
    memcpy(h_out, res, (size_t)n * (size_t)hc * (size_t)D * 4);

    if (logits) {
        float *mixed = model_arena_alloc(m, (size_t)D * 4);
        model_q4_hc_mix(m, -1, res + (size_t)(n - 1) * (size_t)hc * (size_t)D, 1, m->mtp_hc_norm, &m->mtp_hc_down, &m->mtp_hc_up, 0, mixed, NULL, NULL, NULL);
        model_mat_mul(m, &m->output, mixed, 1, logits);
    }
    m->mtp_past += n;
    m->n_h = 0; // the scratch that held the main model's rows was reused
    m->hid = NULL;
    m->t = saved;
    m->t.mtp += now_sec() - t0;
}
