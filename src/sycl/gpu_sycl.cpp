// SYCL GPU backend (Y4): the forward pass with the sk_* kernels. The steps and their order are record_a,
// handoff, record_b and record_head (they follow model_decode_rows, attn_linear, attn_full and ffn in src/model.c).
// Weights, KV, recurrent state and the expert cache pieces are sluice's own imported memory, so the kernels take
// the host pointers directly. The activations are one map_shared region (locked, in RSS, so the governor counts them).
//
// Per layer: part A (attention or DeltaNet, post norm, routing) is enqueued and the CPU waits for it with sk_wait. With the default Level Zero v2
// adapter a host wait on any event of the in-order queue returns only when everything enqueued so far has finished (the legacy adapter,
// SYCL_UR_USE_LEVEL_ZERO_V2=0, returns after the event's own kernel: Y4 round 2 review, logs/ev-legacy-adapter.log; not used here, a Y5 option), so a
// wait for the routing alone is not available and the shared expert is enqueued after the handoff, not before the wait. The CPU reads the routed
// ids, pins the experts (ec_acquire), writes the pointer tables and tiles, and enqueues the shared expert, part B (routed experts and the layer's
// output) and the next layer's part A. SLUICE_SYCL_HANDOFF=drain enqueues the shared expert with part A instead (the wait then covers it).
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "gpu.h"
#include "model_impl.h"
#include "quant.h"
#include "util.h"
}
#include "sycl/gpu_sycl_test.h"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_guard.h"
#include "sycl/sycl_mem.h"

extern "C" int model_gpu_always(const model *m); // src/model.c: no decode falls back to the CPU

namespace {

// Activation buffers, sized for n_ubatch tokens.
struct Acts {
    float *cur, *sa, *norm, *attn, *post, *big1, *big2, *big3, *big4, *k, *v, *alpha, *beta, *gamma;
    float *logits_r, *weights, *gate, *up, *hid, *down, *sh_gate, *sh_up, *sh_hid, *sh_down, *sh_g;
    float *rope, *hout, *logits;
    uint32_t *ids;
    int8_t *qx, *qx0, *qbig, *qhid, *qshid, *qh, *qk0;
    float *qxd, *qx0d, *qbigd, *qhidd, *qshidd, *qhd, *qk0d; // qk0: the Q8_K form of a layer's norm output (and of the post norm), for the matrices that read Q8_K
    const void **tab_gate, **tab_up, **tab_down;
    uint32_t *tiles, *mem_tok, *mem_row;
};

}

// ec_set_repack context of one cache (Y5f): which of its cache-local layers hold planar IQ3_S gate/up rows, and their geometry.
struct RepackCtx {
    const char *planar; // [cache-local layer]
    uint32_t n_in;
    size_t row_gate, row_up;
};

struct gpu {
    model *m;
    // The handoff's scratch, sized from the model's expert count at load: per expert and per prefetch candidate
    gpu_scratch sc;
    char *planar;      // [layer]: the layer's gate/up slots are stored planar (SK_PLANAR), see ec_set_repack
    RepackCtx *repack; // [cache]
    uint8_t *act;
    size_t act_bytes;
    Acts a;
    uint32_t *heat; // [layer * n_expert + expert]: tokens routed to the expert in the batches of this session (saturating)
    uint64_t *key;  // [layer * n_expert + expert]: THE ordering key, (m->expert_counts << 32) | heat: the persistent counts first (a loaded --expert-counts / --prompt-cache file counts, as in Y4), the session's token counts to break ties. The read-ahead candidates are ordered by it (descending, then id) and the cache's quota takes the lowest key of an over-quota layer first (ec_set_key)
    int ahead; // SLUICE_PREFETCH_AHEAD: upper bound of the layers read ahead of the layer being handed off (default PREFETCH_AHEAD)
    int cache_depth[8]; // per cache, chosen at the start of a decode from its size (cache_policy): 0 = one layer ahead with ec_prefetch (the Y4 pattern), else the depth of ec_prefetch_ahead
    int cache_quota[8]; // per cache: the per-layer quota is on
    char *issued;       // [schedule position]: the read of the visit has been queued in this decode
    int quota_env;      // SLUICE_SYCL_QUOTA: -1 rule, 0 off, 1 on (tuning)
    double classic_below; // SLUICE_SYCL_CLASSIC_BELOW (tuning): caches with fewer layers' worth of slots than this use ec_prefetch
    uint64_t seq, pf0_seq, wait0_seq; // order marks of the last decode: the queueing of layer 0's reads and the CPU's first wait for the GPU (gpu_sycl_layer0_prefetch_first)
    int no_prefetch; // SLUICE_SYCL_NO_PREFETCH=1: no prefetch at all (to time what it costs the CPU side; the handoff test, which needs the CPU to wait right after the enqueue)
    int drain;  // SLUICE_SYCL_HANDOFF=drain: the CPU waits for all enqueued work at each handoff
    int timing; // SLUICE_GPU_TIMING=1: a CPU-side time split after every batch of 1024 rows or more; 2: also a per-layer table
    // SLUICE_GPU_PROFILE=1: every step waits for the GPU (sk_wait) and its wall time is added to its kind; totals per kind at exit.
    // The steps run one at a time, so the totals are a little above the unprofiled GPU time. Handoffs are not counted.
    int profile;
    const char *pname[24];
    double ptime[24];
    uint64_t pruns[24];
    int np;
    double plast;
};

namespace {

void prof(gpu *g, const char *name) {
    if (!g->profile) return;
    sk_wait();
    const double t = now_sec();
    int i = 0;
    while (i < g->np && g->pname[i] != name) i++;
    if (i == g->np) { if (g->np == 24) die("gpu profile: too many step kinds"); g->pname[g->np++] = name; }
    g->ptime[i] += t - g->plast;
    g->pruns[i]++;
    g->plast = now_sec();
}

// The input format of a weight type (Q4.9b): the pairing of quant_input in src/quant.c. Q8_0 weights read Q8_0 input, the K-quants and IQ types read Q8_K (256-value blocks),
// BF16 and F32 weights read the float input (the BF16 kernels round it as the CPU does).
int in_format(uint32_t wtype) { return wtype == T_F32 || wtype == T_BF16 ? GPU_IN_FLOAT : wtype == T_Q8_0 ? GPU_IN_Q8_0 : GPU_IN_Q8_K; }
unsigned fmt_bit(int fmt) { return 1u << fmt; }

// The formats the matrices of one input need (bit per GPU_IN_*); matrices a layer kind does not have (no tensor) count for nothing.
unsigned fmt_mask(std::initializer_list<const matrix *> ms) {
    unsigned mask = 0;
    for (const matrix *w : ms)
        if (w->t) mask |= fmt_bit(in_format(w->t->type));
    return mask;
}

// Quantizes `rows` rows of dim floats in the format (Q8_0 or Q8_K) into q and d.
void quant_fmt(int fmt, const float *x, int rows, int dim, int8_t *q, float *d) {
    if (fmt == GPU_IN_Q8_0) sk_quant_q8_0(x, q, d, rows * dim);
    else if (fmt == GPU_IN_Q8_K) sk_quant_q8_k(x, q, d, rows * dim);
    else die("gpu: the float format is not quantized");
}

// Input quantization for a weight type: Q8_0, or Q8_K for the K and IQ types.
void quant(uint32_t wtype, const float *x, int rows, int dim, int8_t *q, float *d) { quant_fmt(in_format(wtype), x, rows, dim, q, d); }

// What one input holds: the float rows and, for each quantized format, its quantized form (null where it was not made).
struct In {
    const float *x;
    const int8_t *q8;
    const float *d8;
    const int8_t *qk;
    const float *dk;
};
In in_one(int fmt, const float *x, const int8_t *q, const float *d) { return {x, fmt == GPU_IN_Q8_0 ? q : nullptr, fmt == GPU_IN_Q8_0 ? d : nullptr, fmt == GPU_IN_Q8_K ? q : nullptr, fmt == GPU_IN_Q8_K ? d : nullptr}; }

// out[t][row] = weight row . input row t, the input in the weight type's format.
void mm_raw(uint32_t type, const void *w, size_t row_bytes, const In &in, float *y, int n_in, int n_rows, int n) {
    const int fmt = in_format(type);
    const float *x = fmt == GPU_IN_FLOAT ? in.x : nullptr;
    const int8_t *q = fmt == GPU_IN_Q8_0 ? in.q8 : fmt == GPU_IN_Q8_K ? in.qk : nullptr;
    const float *d = fmt == GPU_IN_Q8_0 ? in.d8 : fmt == GPU_IN_Q8_K ? in.dk : nullptr;
    if (fmt == GPU_IN_FLOAT ? x == nullptr : q == nullptr) die("gpu: a matrix of weight type %u has no input in format %d", type, fmt);
    sk_mm(type, w, row_bytes, x, q, d, y, n_in, n_rows, n);
}
void mm(const matrix *w, const In &in, float *y, int n) { mm_raw(w->t->type, w->data, gguf_row_bytes(w->t->type, w->n_in), in, y, w->n_in, w->n_out, n); }

sk_rms rms_rows(const float *x, float *y, const float *w, int n, float eps, int rows) {
    sk_rms p = {};
    p.x = x; p.y = y; p.w = w; p.n = n; p.inner = 1; p.x_outer = n; p.y_outer = n; p.rows = rows; p.eps = eps;
    return p;
}

// Attention or DeltaNet, the residual and post norm, routing, and the shared expert. The mark after the routing is where the CPU
// waits; the shared expert kernels enqueued after it overlap the handoff.
void record_shared(gpu *g, int il, int n);

// Every kind starts with the attention norm and its quantization.
// mask: the formats the layer's matrices read the norm in (fmt_mask). Q8_0 is the fused norm and quantization; Q8_K a second pass over the norm's output; the float is the output itself.
void a_head(gpu *g, int il, int n, unsigned mask) {
    sk_layer = il;
    model *m = g->m;
    const layer *l = &m->layers[il];
    Acts *a = &g->a;
    sk_rms p = rms_rows(a->cur, a->norm, l->attn_norm, m->n_embd, m->rms_eps, n);
    if (mask & fmt_bit(GPU_IN_Q8_0)) sk_rmsnorm_quant(T_Q8_0, &p, a->qx0, a->qx0d);
    else sk_rmsnorm(&p);
    if (mask & fmt_bit(GPU_IN_Q8_K)) sk_quant_q8_k(a->norm, a->qk0, a->qk0d, n * m->n_embd);
    prof(g, "attn_norm+quant");
}

// The layer's norm output in every form a_head made.
In norm_in(const Acts *a) { return {a->norm, a->qx0, a->qx0d, a->qk0, a->qk0d}; }
In post_in(const Acts *a) { return {a->post, a->qx0, a->qx0d, a->qk0, a->qk0d}; }

// Every kind ends with the residual and post norm, the router, and (in drain mode) the shared expert.
void a_tail(gpu *g, int il, int n) {
    model *m = g->m;
    const layer *l = &m->layers[il];
    Acts *a = &g->a;
    const int D = m->n_embd;
    {
        sk_rms p = rms_rows(a->attn, a->post, l->post_norm, D, m->rms_eps, n);
        p.add = a->cur;
        p.sum = a->sa;
        sk_rmsnorm(&p);
    }
    prof(g, "post norm");
    const In post = post_in(a);
    mm(&l->gate_inp, post, a->logits_r, n);
    quant(l->type_up, a->post, n, D, a->qx, a->qxd);
    const unsigned shexp = fmt_mask({&l->gate_shexp, &l->up_shexp});
    if (shexp & fmt_bit(GPU_IN_Q8_0)) quant_fmt(GPU_IN_Q8_0, a->post, n, D, a->qx0, a->qx0d);
    if (shexp & fmt_bit(GPU_IN_Q8_K)) quant_fmt(GPU_IN_Q8_K, a->post, n, D, a->qk0, a->qk0d);
    mm(&l->gate_inp_shexp, post, a->sh_g, n);
    prof(g, "router matrices+quant");
    sk_route(a->logits_r, a->ids, a->weights, n, m->n_expert);
    prof(g, "route");
    if (g->drain) record_shared(g, il, n); // drain mode: everything of part A is enqueued before the wait
}

// ARCH_KIND_GDN: part A of a Gated DeltaNet layer.
void record_a_gdn(gpu *g, int il, int slot, int n, int pos0) {
    (void)pos0;
    model *m = g->m;
    const layer *l = &m->layers[il];
    const slot_state *st = &m->slots[slot]; // the visit's conv and DeltaNet state
    Acts *a = &g->a;
    a_head(g, il, n, fmt_mask({&l->wqkv, &l->wqkv_gate, &l->ssm_alpha, &l->ssm_beta}));
    {
        const int S = m->ssm_state, G = m->ssm_groups, V = m->ssm_vheads, ch = m->ssm_inner + 2 * G * S;
        const In in = norm_in(a);
        mm(&l->wqkv, in, a->big1, n);
        mm(&l->wqkv_gate, in, a->big2, n);
        mm(&l->ssm_alpha, in, a->alpha, n);
        mm(&l->ssm_beta, in, a->beta, n);
        prof(g, "deltanet matrices");
        // beta = sigmoid(beta), gamma, z = silu(z) (the gated norm below then multiplies by z as it is)
        sk_ew_ssm(a->beta, a->alpha, a->gamma, l->ssm_dt, l->ssm_a, a->big2, (size_t)n * V, V, (size_t)n * m->ssm_inner);
        prof(g, "deltanet elementwise");
        if (m->ssm_kernel > 8) die("gpu: conv kernel of %d", m->ssm_kernel);
        // conv, then the L2 norm of each q and k head: rms_norm with eps / S, then 1 / sqrt(S)
        const int keep = m->gpu_keep; // Y5e: rollback points (a verify batch)
        if (keep > 0) sk_conv_snap(a->big1, st->conv_state, st->conv_snap, n, ch, m->ssm_kernel, keep);
        sk_conv(a->big1, st->conv_state, l->ssm_conv1d, a->big4, n, ch, m->ssm_kernel, 2 * G, S, m->rms_eps / (float)S, 1.0f / sqrtf((float)S));
        prof(g, "deltanet conv+l2");
        if (S != 128) die("gpu: DeltaNet state of %d", S);
        if (keep > 0) sk_gdn_snap(st->dn_state, a->big4, a->gamma, a->beta, a->big3, n, G, V, ch, st->dn_snap, keep);
        else sk_gdn(st->dn_state, a->big4, a->gamma, a->beta, a->big3, n, G, V, ch);
        prof(g, "deltanet update");
        {
            const int fo = in_format(l->ssm_out.t->type);
            sk_rms p = rms_rows(a->big3, a->big3, l->ssm_norm, S, m->rms_eps, n * V);
            p.mul = a->big2;
            if (fo == GPU_IN_Q8_0) {
                sk_rmsnorm_quant(T_Q8_0, &p, a->qbig, a->qbigd);
            } else { // rows of 128 values are not whole Q8_K blocks: the norm first, then the quantization of all rows
                sk_rmsnorm(&p);
                if (fo == GPU_IN_Q8_K) sk_quant_q8_k(a->big3, a->qbig, a->qbigd, n * V * S);
            }
        }
        prof(g, "deltanet gated norm+quant");
        mm(&l->ssm_out, in_one(in_format(l->ssm_out.t->type), a->big3, a->qbig, a->qbigd), a->attn, n);
        prof(g, "deltanet matrices");
    }
    a_tail(g, il, n);
}

// ARCH_KIND_ATTN: part A of a full-attention layer.
void record_a_attn(gpu *g, int il, int slot, int n, int pos0) {
    model *m = g->m;
    const layer *l = &m->layers[il];
    const slot_state *st = &m->slots[slot]; // the visit's KV cells
    Acts *a = &g->a;
    a_head(g, il, n, fmt_mask({&l->wq, &l->wk, &l->wv}));
    {
        const int H = m->n_head, HK = m->n_head_kv, HD = m->head_dim;
        const In in = norm_in(a);
        mm(&l->wq, in, a->big1, n);
        mm(&l->wk, in, a->k, n);
        mm(&l->wv, in, a->v, n);
        prof(g, "attention matrices");
        {
            sk_rms p = {};
            p.x = a->big1; p.y = a->big2; p.w = l->q_norm; p.n = HD; p.inner = H; p.x_outer = H * 2 * HD; p.x_inner = 2 * HD;
            p.y_outer = H * HD; p.y_inner = HD; p.rows = n * H; p.eps = m->rms_eps;
            sk_rmsnorm(&p);
            sk_rms pk = rms_rows(a->k, a->k, l->k_norm, HD, m->rms_eps, n * HK);
            sk_rmsnorm(&pk);
        }
        prof(g, "attention norms");
        sk_rope(a->big2, a->k, a->v, a->rope, st->kv_k, st->kv_v, n, H, HK, HD, m->n_rot, m->n_ctx, pos0);
        prof(g, "attention rope+kv");
        sk_attn_args ap = {};
        ap.q = a->big2; ap.kv_k = st->kv_k; ap.kv_v = st->kv_v; ap.out = a->big3;
        ap.n = n; ap.pos0 = pos0; ap.heads = H; ap.kv_heads = HK; ap.dim = HD; ap.n_ctx = m->n_ctx;
        sk_attn(&ap);
        prof(g, "attention scan");
        const int fo = in_format(l->wo.t->type);
        if (fo == GPU_IN_FLOAT) sk_ew(0, a->big3, a->big3, a->big1, nullptr, (size_t)n * H * HD, HD); // in place
        else sk_ew_quant(0, l->wo.t->type, a->big3, a->big1, a->qbig, a->qbigd, (size_t)n * H * HD, HD);
        prof(g, "attention gate+quant");
        mm(&l->wo, in_one(fo, a->big3, a->qbig, a->qbigd), a->attn, n);
        prof(g, "attention matrices");
    }
    a_tail(g, il, n);
}

// The shared expert, enqueued after the handoff in the default mode (the CPU's wait covers the kernels enqueued so far, see the top of the file).
void record_shared(gpu *g, int il, int n) {
    model *m = g->m;
    const layer *l = &m->layers[il];
    Acts *a = &g->a;
    const In post = post_in(a);
    mm(&l->gate_shexp, post, a->sh_gate, n);
    mm(&l->up_shexp, post, a->sh_up, n);
    const int FS = l->up_shexp.n_out, fd = in_format(l->down_shexp.t->type);
    if (fd == GPU_IN_FLOAT) sk_ew(1, a->sh_gate, a->sh_hid, a->sh_up, nullptr, (size_t)n * FS, 1);
    else sk_ew_quant(1, l->down_shexp.t->type, a->sh_gate, a->sh_up, a->qshid, a->qshidd, (size_t)n * FS, 1);
    mm(&l->down_shexp, in_one(fd, a->sh_hid, a->qshid, a->qshidd), a->sh_down, n);
    prof(g, "shared expert");
}

// ec_set_repack hook: the gate and up parts of a planar layer's expert (IQ3_S rows of n_in values) become the planar layout right after their read.
void repack_hook(void *ctx, int layer, int part, uint8_t *data, size_t bytes) {
    const RepackCtx *r = (const RepackCtx *)ctx;
    if (part > 1 || !r->planar[layer]) return;
    const size_t row = part ? r->row_up : r->row_gate;
    if (bytes % row != 0) die("gpu: expert part of %zu bytes is not whole rows of %zu", bytes, row);
    sk_iq3s_repack(data, bytes / row, r->n_in);
}

// Routed experts, then the layer's output into cur.
void record_b(gpu *g, int il, int n, int n_tiles) {
    sk_layer = il;
    model *m = g->m;
    const layer *l = &m->layers[il];
    Acts *a = &g->a;
    const int D = m->n_embd, F = m->n_ff;
    const uint32_t pl = g->planar[il] ? SK_PLANAR : 0;
    sk_mm_experts2(l->type_gate | pl, l->type_up | pl, a->tab_gate, a->tab_up, a->tiles, n_tiles, a->mem_tok, a->mem_row, l->row_gate, l->row_up, nullptr, a->qx, a->qxd, a->gate, a->up, D, F, F);
    prof(g, "experts gate+up");
    sk_ew_quant(1, l->type_down, a->gate, a->up, a->qhid, a->qhidd, (size_t)n * m->n_used * F, 1);
    prof(g, "experts silu+quant");
    sk_mm_experts(l->type_down, a->tab_down, a->tiles, n_tiles, a->mem_row, a->mem_row, l->row_down, nullptr, a->qhid, a->qhidd, a->down, F, D, D);
    prof(g, "experts down");
    sk_combine(a->down, a->weights, a->sh_down, a->sh_g, a->sa, a->cur, n, D);
    prof(g, "combine");
}

// Output norm of the last n_output rows, and their logits when there are few.
void record_head(gpu *g, int n, int n_output) {
    model *m = g->m;
    Acts *a = &g->a;
    const int D = m->n_embd;
    sk_rms p = rms_rows(a->cur + (size_t)(n - n_output) * (size_t)D, a->hout, m->output_norm, D, m->rms_eps, n_output);
    sk_rmsnorm(&p);
    if (n_output <= GPU_LOGIT_ROWS) {
        const int fmt = in_format(m->output.t->type);
        if (fmt != GPU_IN_FLOAT) quant_fmt(fmt, a->hout, n_output, D, a->qh, a->qhd);
        mm(&m->output, in_one(fmt, a->hout, a->qh, a->qhd), a->logits, n_output);
    }
    prof(g, "output head");
}

size_t act_take(size_t *at, size_t bytes) {
    const size_t r = *at;
    *at = (*at + bytes + 255) & ~(size_t)255;
    return r;
}

// Offsets of the activation buffers in the activation region, from the model's counts (n_used experts routed per token, n_expert experts, ...) and FS, the
// widest shared expert. Returns the region's bytes, rounded up to a page. The routed buffers are n_ubatch * n_used wide, so a model that routes more
// experts per token gets larger ones.
// Elements of the handoff's per-expert arrays and of the prefetch candidate list (the model's expert count; the start offsets of the groups need one more).
gpu_scratch_sizes gpu_scratch_lengths(const model *m) {
    const size_t E = (size_t)m->n_expert;
    return {E, E, E, E + 1, E, E, E};
}

size_t act_layout(const model *m, int FS, size_t off[64]) {
    size_t at = 0;
    int k = 0;
    const int N = m->n_ubatch, D = m->n_embd, F = m->n_ff, E = m->n_expert, R = m->n_used, H = m->n_head, HK = m->n_head_kv, HD = m->head_dim;
    const int ch = m->ssm_inner + 2 * m->ssm_groups * m->ssm_state, V = m->ssm_vheads;
    const int big = H * 2 * HD > ch ? H * 2 * HD : ch;
#define TAKE(count, size) (off[k++] = act_take(&at, (size_t)(count) * (size)))
    TAKE(N * D, 4); TAKE(N * D, 4); TAKE(N * D, 4); TAKE(N * D, 4); TAKE(N * D, 4);                           // cur sa norm attn post
    TAKE(N * big, 4); TAKE(N * big, 4); TAKE(N * big, 4); TAKE(N * big, 4);                                    // big1..4
    TAKE(N * HK * HD, 4); TAKE(N * HK * HD, 4); TAKE(N * V, 4); TAKE(N * V, 4); TAKE(N * V, 4);                // k v alpha beta gamma
    TAKE(N * E, 4); TAKE(N * R, 4); TAKE(N * R, 4);                                              // logits_r ids weights
    TAKE(N * R * F, 4); TAKE(N * R * F, 4); TAKE(N * R * F, 4); TAKE(N * R * D, 4); // gate up hid down
    TAKE(N * FS, 4); TAKE(N * FS, 4); TAKE(N * FS, 4); TAKE(N * D, 4); TAKE(N, 4);                             // sh_gate sh_up sh_hid sh_down sh_g
    TAKE(N * m->n_rot, 4); TAKE(N * D, 4); TAKE((size_t)GPU_LOGIT_ROWS * m->n_vocab, 4);                        // rope hout logits
    TAKE(N * D, 1); TAKE(N * D / 32, 4); TAKE(N * D, 1); TAKE(N * D / 32, 4);                                  // qx qxd qx0 qx0d
    TAKE(N * big, 1); TAKE(N * big / 32, 4); TAKE(N * R * F, 1); TAKE(N * R * F / 32, 4);       // qbig qbigd qhid qhidd
    TAKE(N * FS, 1); TAKE(N * FS / 32, 4); TAKE(GPU_LOGIT_ROWS * D, 1); TAKE(GPU_LOGIT_ROWS * D / 32, 4);      // qshid qshidd qh qhd
    TAKE(N * D, 1); TAKE(N * D / 32, 4);                                                                         // qk0 qk0d
    TAKE(E, sizeof(void *)); TAKE(E, sizeof(void *)); TAKE(E, sizeof(void *));                                 // tab_gate tab_up tab_down
    TAKE(N * R + E, 16); TAKE(N * R, 4); TAKE(N * R, 4);                                   // tiles mem_tok mem_row
#undef TAKE
    return (at + 4095) & ~(size_t)4095;
}

// The weight types the SYCL matrix kernels read (sk_mm and sk_mm_experts: Q8_0, IQ3_S, IQ4_XS, Q4_K, Q5_K, Q6_K, F32 and BF16).
bool type_ok(uint32_t type) {
    return type == T_F32 || type == T_Q8_0 || type == T_IQ3_S || type == T_IQ4_XS || type == T_Q6_K || type == T_Q4_K || type == T_Q5_K || type == T_BF16;
}
void check_type(uint32_t type, const char *what) {
    if (!type_ok(type)) die("--gpu: no GPU kernel for the weight type of %s (%u)", what, type);
}

// A dense matrix of a layer (nothing for a tensor the layer kind does not have): its type, and the input length its format needs (64 values for Q8_0, F32 and BF16, a block of 256 for the others).
void check_matrix(const matrix *w, const char *what) {
    if (!w->t) return;
    check_type(w->t->type, what);
    const int need = in_format(w->t->type) == GPU_IN_Q8_K ? 256 : 64;
    if (w->n_in % need) die("--gpu: %s has %d inputs, which its weight type needs in multiples of %d", what, w->n_in, need);
}

// The CPU's part of a layer: find the routed experts of rows from crop on, pin and load them, and write their pointers,
// the member lists and the tiles for record_b. Returns the number of tiles.
int handoff(gpu *g, int il, int si, int n, int crop) { // il: the physical layer, si: its position in the schedule (the cache's visit)
    model *m = g->m;
    Acts *a = &g->a;
    const int E = m->n_expert;
    const uint32_t *ids = a->ids;
    const int R = m->n_used; // experts routed per token: the kernels of g->impl route exactly that many
    if (m->dbg_experts) {
        int *out = (int *)xmalloc((size_t)(n - crop) * (size_t)R * sizeof(int));
        for (int i = 0; i < (n - crop) * R; i++) out[i] = (int)ids[(size_t)crop * (size_t)R + (size_t)i];
        fwrite(out, sizeof(int), (size_t)(n - crop) * (size_t)R, m->dbg_experts);
        free(out);
    }
    int *count = g->sc.count, *group_of = g->sc.group_of, *uniq = g->sc.uniq, *start = g->sc.start, *fill = g->sc.fill;
    memset(count, 0, (size_t)E * sizeof(int));
    for (int i = crop * R; i < n * R; i++) {
        if (ids[i] >= (uint32_t)E) die("gpu: layer %d routed to expert %u", il, ids[i]);
        count[ids[i]]++;
    }
    int n_groups = 0, total = 0;
    for (int e = 0; e < E; e++) {
        if (!count[e]) continue;
        group_of[e] = n_groups;
        uniq[n_groups] = e;
        start[n_groups++] = total;
        total += count[e];
    }
    start[n_groups] = total;
    memcpy(fill, start, (size_t)n_groups * sizeof(int));
    for (int t = crop; t < n; t++)
        for (int s = 0; s < R; s++) {
            const int i = fill[group_of[ids[t * R + s]]]++;
            a->mem_tok[i] = (uint32_t)t;
            a->mem_row[i] = (uint32_t)(t * R + s);
        }
    for (int i = 0; i < n_groups; i++) {
        uint32_t *ht = &m->gpu->heat[(size_t)il * (size_t)E + (size_t)uniq[i]];
        *ht = (uint32_t)count[uniq[i]] > UINT32_MAX - *ht ? UINT32_MAX : *ht + (uint32_t)count[uniq[i]];
        uint32_t *ce = &m->expert_counts[(size_t)il * (size_t)E + (size_t)uniq[i]];
        if (*ce != UINT32_MAX) (*ce)++;
        m->gpu->key[(size_t)il * (size_t)E + (size_t)uniq[i]] = sk_order_key(*ce, *ht);
    }
    expert_ptrs *ptrs = (expert_ptrs *)g->sc.ptrs;
    ec_acquire(m->caches[m->visit_cache[si]], m->visit_local[si], uniq, n_groups, n - crop >= SCAN_MIN_TOKENS, ptrs);
    for (int i = 0; i < n_groups; i++) {
        a->tab_gate[i] = ptrs[i].gate;
        a->tab_up[i] = ptrs[i].up;
        a->tab_down[i] = ptrs[i].down;
    }
    // tiles of up to SK_TILE members of one expert: tiles[k] = (expert group, first member, members, 0)
    int n_tiles = 0;
    for (int i = 0; i < n_groups; i++)
        for (int m0 = start[i]; m0 < start[i + 1]; m0 += SK_TILE, n_tiles++) {
            a->tiles[4 * n_tiles] = (uint32_t)i;
            a->tiles[4 * n_tiles + 1] = (uint32_t)m0;
            a->tiles[4 * n_tiles + 2] = (uint32_t)(start[i + 1] - m0 < SK_TILE ? start[i + 1] - m0 : SK_TILE);
            a->tiles[4 * n_tiles + 3] = 0;
        }
    return n_tiles;
}

// The GPU operations of one layer kind: part A (attention or DeltaNet, post norm, routing), the CPU's handoff, the shared expert and part B (routed experts and
// the layer's output). The decode loop reaches them through this table, indexed by arch_kind, once per phase of each layer of a batch. Only part A differs
// between the kinds today; the others are the shared ones.
struct gpu_kind {
    void (*record_a)(gpu *g, int il, int slot, int n, int pos0);
    int (*handoff)(gpu *g, int il, int si, int n, int crop);
    void (*record_shared)(gpu *g, int il, int n);
    void (*record_b)(gpu *g, int il, int n, int n_tiles);
};
static_assert(ARCH_KIND_GDN == 0 && ARCH_KIND_ATTN == 1 && ARCH_KIND_COUNT == 2, "gpu_kinds is indexed by arch_kind");
const gpu_kind gpu_kinds[ARCH_KIND_COUNT] = {
    {record_a_gdn, handoff, record_shared, record_b},   // ARCH_KIND_GDN
    {record_a_attn, handoff, record_shared, record_b},  // ARCH_KIND_ATTN
};

// Batches under this many tokens do not prefetch: measured (docs/history/2026-11-gpu/results.md, Phase 10 Step 2).
#define PREFETCH_MIN_TOKENS 1024

// Upper bound of the layers read ahead of the one being handed off (measured, docs/history/2026-11-sycl/results.md 'SYCL Y5a'); SLUICE_PREFETCH_AHEAD overrides it.
#define PREFETCH_AHEAD 3

// Read-ahead policy of one cache, from its size (slots / experts per layer = how many layers' worth it holds): see cache_policy.
void gpu_prefetch_layer(model *m, int sj, int tokens);

// Queues the reads of layer j's experts and returns (the reads run while the GPU computes; the handoff of layer j waits for them): candidates
// are all of the layer's experts, highest key first (the persistent expert counts, then this session's token counts: g->key), ties by id. A cache with depth 0 uses ec_prefetch, the Y4 pattern (one layer ahead, the
// previous run's unused slots dropped), the others ec_prefetch_ahead.
void gpu_prefetch_layer(model *m, int sj, int tokens) { // sj: a position of the schedule; the keys are those of its physical layer
    const int j = m->sched[sj].physical;
    if (m->gpu->no_prefetch) return; // SLUICE_SYCL_NO_PREFETCH=1
    if (tokens < PREFETCH_MIN_TOKENS) return;
    const int E = m->n_expert;
    int *cand = m->gpu->sc.cand;
    const uint64_t *cnt = &m->gpu->key[(size_t)j * (size_t)E];
    for (int e = 0; e < E; e++) cand[e] = e;
    for (int e = 0; e < E; e++) { // insertion sort: count descending, id ascending
        const int v = cand[e];
        int k = e - 1;
        while (k >= 0) {
            const uint64_t c = cnt[cand[k]];
            if (c > cnt[v] || (c == cnt[v] && cand[k] < v)) break;
            cand[k + 1] = cand[k];
            k--;
        }
        cand[k + 1] = v;
    }
    const int ic = m->visit_cache[sj];
    if (m->gpu->cache_depth[ic] == 0) ec_prefetch(m->caches[ic], m->visit_local[sj], cand, E);
    else ec_prefetch_ahead(m->caches[ic], m->visit_local[sj], cand, E);
}

// Sets depth and quota of every cache from its size, at the start of a decode. Measured (docs/history/2026-11-sycl/results.md 'SYCL Y5a round 4'): a cache that holds
// fewer than about three layers' worth of slots thrashes when it reads more than one layer ahead and gains nothing from the quota (whose
// share per layer, (slots - 2 experts) / layers, is then under an eighth of a layer); depth d needs the pinned layer, d layers ahead and one
// acquire reserve beside it, i.e. slots >= (d + 2) layers.
void cache_policy(model *m) {
    gpu *g = m->gpu;
    const int E = m->n_expert;
    for (int ic = 0; ic < m->n_caches && ic < 8; ic++) {
        const int nl = ec_n_visits(m->caches[ic]); // visits, not layers: the cache's quota weighs a layer by its visits
        const int slots = ec_stats(m->caches[ic]).slots;
        const double layers_worth = (double)slots / (double)E;
        int d = (int)layers_worth - 2;
        if (d > g->ahead) d = g->ahead;
        if (d < 1) d = 1;
        if (layers_worth < g->classic_below || g->ahead == 0) d = 0;
        g->cache_depth[ic] = d;
        const int q = nl ? (slots - 2 * E) / nl : 0;
        int qon = q >= E / 8;
        if (g->quota_env >= 0) qon = g->quota_env;
        g->cache_quota[ic] = qon && d > 0;
    }
}

// With schedule position si being handed off, queues the reads of the visits that are within their cache's depth of it and not queued yet.
void gpu_prefetch_pump(model *m, int si, int n, int n_output) {
    gpu *g = m->gpu;
    const int NS = m->n_sched;
    for (int sj = si + 1 < 0 ? 0 : si + 1; sj < NS; sj++) {
        if (g->issued[sj]) continue;
        const int d = g->cache_depth[m->visit_cache[sj]];
        if (sj > si + (d < 1 ? 1 : d)) continue;
        g->issued[sj] = 1;
        if (sj == 0) g->pf0_seq = ++g->seq;
        gpu_prefetch_layer(m, sj, sj == NS - 1 ? n_output : n);
    }
}

} // namespace

extern "C" {

size_t gpu_import_live_bytes(void) { return sy_live_import_bytes(); }

void gpu_mem(const gpu *g, size_t *act_alloc, size_t *act_touched, size_t *heap_bytes) {
    *act_alloc = g->act_bytes;
    *act_touched = mem_touched(g->act, g->act_bytes);
    const model *m = g->m;
    const gpu_scratch_sizes &z = g->sc.sz;
    *heap_bytes = (size_t)m->n_layer * (size_t)m->n_expert * (sizeof(uint32_t) + sizeof(uint64_t)) + // heat, key
                  (z.count + z.group_of + z.uniq + z.start + z.fill + z.cand) * sizeof(int) + z.ptrs * sizeof(expert_ptrs) + (size_t)m->n_layer * 2; // handoff arrays, planar and issued flags
}

void gpu_import_counts(size_t *total, size_t *live) {
    *total = sy_total_imports();
    *live = sy_live_imports();
}

uint64_t gpu_sycl_order_key(const model *m, int il, int e, uint32_t *heat) {
    if (!m->gpu) { *heat = 0; return 0; }
    const size_t i = (size_t)il * (size_t)m->n_expert + (size_t)e;
    *heat = m->gpu->heat[i];
    return m->gpu->key[i];
}

gpu_scratch_sizes gpu_sycl_scratch_sizes(const model *m) { return gpu_scratch_lengths(m); }

gpu_scratch gpu_sycl_scratch_new(const model *m) {
    gpu_scratch s;
    s.sz = gpu_scratch_lengths(m);
    s.count = (int *)xcalloc(s.sz.count, sizeof(int));
    s.group_of = (int *)xcalloc(s.sz.group_of, sizeof(int));
    s.uniq = (int *)xcalloc(s.sz.uniq, sizeof(int));
    s.start = (int *)xcalloc(s.sz.start, sizeof(int));
    s.fill = (int *)xcalloc(s.sz.fill, sizeof(int));
    s.cand = (int *)xcalloc(s.sz.cand, sizeof(int));
    s.ptrs = xcalloc(s.sz.ptrs, sizeof(expert_ptrs));
    return s;
}

void gpu_sycl_scratch_free(gpu_scratch *s) {
    free(s->count);
    free(s->group_of);
    free(s->uniq);
    free(s->start);
    free(s->fill);
    free(s->cand);
    free(s->ptrs);
}

size_t gpu_sycl_act_bytes(const model *m, int fs) {
    size_t off[64];
    return act_layout(m, fs, off);
}

int gpu_sycl_type_ok(uint32_t weight_type) { return type_ok(weight_type); }
int gpu_sycl_input_format(uint32_t weight_type) { return in_format(weight_type); }

int gpu_sycl_dense(uint32_t type, const void *w, size_t row_bytes, int n_in, int n_out, const float *x, int n, float *y, int8_t *q_copy, float *d_copy) {
    const int fmt = in_format(type);
    int8_t *q = nullptr;
    float *d = nullptr;
    if (fmt != GPU_IN_FLOAT) {
        q = (int8_t *)sy_alloc_shared((size_t)n * (size_t)n_in);
        d = (float *)sy_alloc_shared((size_t)n * (size_t)n_in / 32 * sizeof(float));
        quant_fmt(fmt, x, n, n_in, q, d);
        sk_wait();
        if (q_copy) memcpy(q_copy, q, (size_t)n * (size_t)n_in);
        if (d_copy) memcpy(d_copy, d, (size_t)n * (size_t)n_in / (fmt == GPU_IN_Q8_0 ? 32 : 256) * sizeof(float));
    }
    mm_raw(type, w, row_bytes, in_one(fmt, x, q, d), y, n_in, n_out, n);
    sk_wait();
    if (q) sy_free(q);
    if (d) sy_free(d);
    return fmt;
}

void gpu_sycl_embed(uint32_t type, int fd, uint64_t offset, size_t row_bytes, const int *tokens, int n, int dim, float *out) {
    uint8_t *row = (uint8_t *)xaligned(row_bytes);
    for (int t = 0; t < n; t++) {
        read_full(fd, row, row_bytes, offset + (uint64_t)tokens[t] * row_bytes);
        quant_decode_row(type, row, out + (size_t)t * (size_t)dim, dim);
    }
    free(row);
}

int gpu_sycl_layer0_prefetch_first(const model *m) { return m->gpu && m->gpu->pf0_seq != 0 && m->gpu->wait0_seq != 0 && m->gpu->pf0_seq < m->gpu->wait0_seq; }

static gpu *create_impl(model *m);
extern "C" int gpu_backend_present(void) { return 1; }

gpu *gpu_create(model *m) {
    try {
        return create_impl(m);
    } catch (const sycl::exception &e) {
        sk_fail(e.what(), "");
    }
}

static gpu *create_impl(model *m) {
    sk_enter("gpu_create"); // the injection point of the creation (SLUICE_TEST_SYCL_FAIL=oor:gpu_create)
    if (!sy_available()) {
        fprintf(stderr, "note: no SYCL GPU (%s), decoding on the CPU\n", sy_error());
        return NULL;
    }
    gpu *g = (gpu *)xcalloc(1, sizeof *g);
    g->m = m;
    m->gpu_rollback = 1;
    g->heat = (uint32_t *)xcalloc((size_t)m->n_layer * (size_t)m->n_expert, sizeof(uint32_t));
    g->key = (uint64_t *)xcalloc((size_t)m->n_layer * (size_t)m->n_expert, sizeof(uint64_t));
    const int D = m->n_embd;
    int FS = 0;
    for (int il = 0; il < m->n_layer; il++) {
        const layer *l = &m->layers[il];
        check_type(l->type_gate, "expert gate");
        check_type(l->type_up, "expert up");
        check_type(l->type_down, "expert down");
        check_type(l->gate_inp.t->type, "router");
        check_type(l->gate_inp_shexp.t->type, "shared expert gate");
        check_matrix(&l->wqkv, "attn_qkv"); check_matrix(&l->wqkv_gate, "attn_gate"); check_matrix(&l->ssm_alpha, "ssm_alpha"); check_matrix(&l->ssm_beta, "ssm_beta");
        check_matrix(&l->ssm_out, "ssm_out"); check_matrix(&l->wq, "attn_q"); check_matrix(&l->wk, "attn_k"); check_matrix(&l->wv, "attn_v"); check_matrix(&l->wo, "attn_output");
        check_matrix(&l->gate_shexp, "shared expert gate projection"); check_matrix(&l->up_shexp, "shared expert up"); check_matrix(&l->down_shexp, "shared expert down");
        if (l->up_shexp.n_out > FS) FS = l->up_shexp.n_out;
        if (l->type_gate == T_Q8_0 || l->type_up == T_Q8_0 || l->type_down == T_Q8_0 || l->type_gate != l->type_up) die("--gpu: unexpected expert types in layer %d", il);
        if (l->gate_inp.t->type != T_F32 || l->gate_inp_shexp.t->type != T_F32) die("--gpu: layer %d router weights are not F32", il);
    }
    // Planar IQ3_S gate/up slots (Y5f): repacked once after each NVMe read by the cache's hook, read by the planar kernels. Not when the CPU may decode with the same slots.
    g->planar = (char *)xcalloc((size_t)m->n_layer, 1);
    {
        const char *pe = getenv("SLUICE_SYCL_PLANAR");
        int on = pe ? atoi(pe) != 0 : 1;
        if (on && !model_gpu_always(m)) {
            on = 0;
            fprintf(stderr, "note: --dump-attn decodes on the CPU: IQ3_S expert slots stay in the GGUF layout\n");
        }
        g->repack = (RepackCtx *)xcalloc((size_t)m->n_caches, sizeof *g->repack);
        std::vector<std::vector<char>> loc((size_t)m->n_caches);
        for (int il = 0; il < m->n_layer; il++) {
            const layer *l = &m->layers[il];
            std::vector<char> &v = loc[(size_t)m->layer_cache[il]];
            if ((size_t)m->layer_local[il] >= v.size()) v.resize((size_t)m->layer_local[il] + 1, 0);
            if (on && l->type_gate == T_IQ3_S && l->type_up == T_IQ3_S && D % 512 == 0) {
                g->planar[il] = 1;
                v[(size_t)m->layer_local[il]] = 1;
                g->repack[m->layer_cache[il]].n_in = (uint32_t)D;
                g->repack[m->layer_cache[il]].row_gate = l->row_gate;
                g->repack[m->layer_cache[il]].row_up = l->row_up;
            }
        }
        for (int ic = 0; ic < m->n_caches; ic++) {
            bool any = false;
            for (char c : loc[(size_t)ic]) any |= c != 0;
            if (!any) continue;
            // the flags live as long as the gpu (the hook reads them from the reader threads)
            char *copy = (char *)xmalloc(loc[(size_t)ic].size());
            memcpy(copy, loc[(size_t)ic].data(), loc[(size_t)ic].size());
            g->repack[ic].planar = copy;
            ec_set_repack(m->caches[ic], repack_hook, &g->repack[ic]);
        }
    }
    {
        char why[256];
        if (!gpu_impl_for(m, why, sizeof why)) die("the GPU backend cannot run this model: %s (use --cpu)", why);
    }
    g->sc = gpu_sycl_scratch_new(m);
    check_matrix(&m->output, "output");

    Acts o = {};
    size_t off[64];
    int k = 0;
    g->act_bytes = act_layout(m, FS, off);
    g->act = (uint8_t *)map_shared(g->act_bytes);
    k = 0;
#define P(field, T) o.field = (T *)(g->act + off[k++])
    P(cur, float); P(sa, float); P(norm, float); P(attn, float); P(post, float);
    P(big1, float); P(big2, float); P(big3, float); P(big4, float);
    P(k, float); P(v, float); P(alpha, float); P(beta, float); P(gamma, float);
    P(logits_r, float); P(ids, uint32_t); P(weights, float);
    P(gate, float); P(up, float); P(hid, float); P(down, float);
    P(sh_gate, float); P(sh_up, float); P(sh_hid, float); P(sh_down, float); P(sh_g, float);
    P(rope, float); P(hout, float); P(logits, float);
    P(qx, int8_t); P(qxd, float); P(qx0, int8_t); P(qx0d, float);
    P(qbig, int8_t); P(qbigd, float); P(qhid, int8_t); P(qhidd, float);
    P(qshid, int8_t); P(qshidd, float); P(qh, int8_t); P(qhd, float); P(qk0, int8_t); P(qk0d, float);
    P(tab_gate, const void *); P(tab_up, const void *); P(tab_down, const void *);
    P(tiles, uint32_t); P(mem_tok, uint32_t); P(mem_row, uint32_t);
#undef P
    g->a = o;
    const char *hm = getenv("SLUICE_SYCL_HANDOFF");
    g->drain = hm && !strcmp(hm, "drain");
    g->no_prefetch = getenv("SLUICE_SYCL_NO_PREFETCH") != NULL;
    g->ahead = getenv("SLUICE_PREFETCH_AHEAD") ? atoi(getenv("SLUICE_PREFETCH_AHEAD")) : PREFETCH_AHEAD;
    if (g->ahead < 0) g->ahead = 0;
    g->issued = (char *)xcalloc((size_t)m->n_sched, 1);
    g->quota_env = getenv("SLUICE_SYCL_QUOTA") ? atoi(getenv("SLUICE_SYCL_QUOTA")) : -1;
    g->classic_below = getenv("SLUICE_SYCL_CLASSIC_BELOW") ? atof(getenv("SLUICE_SYCL_CLASSIC_BELOW")) : 0;
    g->timing = getenv("SLUICE_GPU_TIMING") ? atoi(getenv("SLUICE_GPU_TIMING")) : 0;
    g->profile = getenv("SLUICE_GPU_PROFILE") && atoi(getenv("SLUICE_GPU_PROFILE"));
    fprintf(stderr, "gpu         %s (SYCL), %.2f GiB activations, handoff: %s\n", sy_device_name(), (double)g->act_bytes / (1 << 30), g->drain ? "shared expert before the wait" : "shared expert after the handoff");
    return g;
}

void gpu_destroy(gpu *g) {
    if (!g) return;
    sk_wait();
    if (g->profile) {
        double total = 0;
        for (int i = 0; i < g->np; i++) total += g->ptime[i];
        fprintf(stderr, "gpu profile (steps run one at a time, handoffs not counted), total %.3f s:\n", total);
        for (int i = 0; i < g->np; i++) fprintf(stderr, "  %-26s %9.3f s %5.1f%%  %6llu runs\n", g->pname[i], g->ptime[i], 100 * g->ptime[i] / total, (unsigned long long)g->pruns[i]);
    }
    sk_mm_reset_scratch();
    sk_attn_reset_scratch();
    unmap_shared(g->act, g->act_bytes);
    for (int ic = 0; ic < g->m->n_caches; ic++)
        if (g->repack[ic].planar) {
            ec_set_repack(g->m->caches[ic], NULL, NULL); // dies if the cache read experts: the hook is off before its context is freed
            free((void *)g->repack[ic].planar);
        }
    free(g->repack);
    free(g->planar);
    free(g->heat);
    free(g->key);
    free(g->issued);
    gpu_sycl_scratch_free(&g->sc);
    free(g);
}

const float *gpu_row_logits(const gpu *g, int row) { return g->a.logits + (size_t)row * (size_t)g->m->n_vocab; }

static void decode_rows_impl(model *m, const int *tokens, int n, int n_output);
// A sycl::exception from any submit or wait of the decode ends the run with one error naming the kernel and the memory state (sycl_guard.h).
void gpu_decode_rows(model *m, const int *tokens, int n, int n_output) {
    try {
        decode_rows_impl(m, tokens, n, n_output);
    } catch (const sycl::exception &e) {
        sk_fail(e.what(), "");
    }
}

static void decode_rows_impl(model *m, const int *tokens, int n, int n_output) {
    gpu *g = m->gpu;
    sk_layer = -1;
    // L layers (the physical arrays: caches, keys), NS visits of the schedule; the GPU runs each layer once, in order (model_gpu_fit), so they are equal.
    const int D = m->n_embd, L = m->n_layer, NS = m->n_sched, pos0 = m->n_past;
    Acts *a = &g->a;
    const double t0 = now_sec();
    m->n_kept = 0;
    m->n_h = 0;
    m->gpu_logits = 0;
    if (m->gpu_keep > 0 && n >= SK_MM_MIN_N) die("gpu: a decode with rollback points of %d tokens (batch invariance needs fewer than %d)", n, SK_MM_MIN_N);

    // The embedding rows are decoded on the CPU into the residual (shared memory): the function the CPU path uses, so the rows are the CPU's to the bit for every type
    // (Q8_0, Q5_K, BF16, F16, F32); 2,048 values a token are far less work than the read of the row, and a device decode would gain nothing.
    for (int t = 0; t < n; t++) {
        m->kv_tokens[pos0 + t] = tokens[t];
        model_rope_table(m, pos0 + t, a->rope + (size_t)t * (size_t)m->n_rot);
    }
    gpu_sycl_embed(m->embd_type, m->embd_fd, m->embd_off, m->embd_row, tokens, n, D, a->cur);
    const double t_embed = now_sec();
    m->t.embed += t_embed - t0;

    double t_enq = 0, t_wait = 0, t_cpu = 0, t_pf = 0;
    const expert_stats st0 = model_expert_stats(m);
    const double io0 = st0.io_seconds;
    double lay[128][6] = {}; // per layer, with SLUICE_GPU_TIMING=2: wait for the GPU, handoff, enqueue, prefetch call, prefetch wait inside the handoff, cycle (all s)
    double tcyc = now_sec(), pw_prev = st0.prefetch_wait_seconds;
    double tc = now_sec();
    g->plast = tc;
    gpu_kinds[m->sched[0].kind].record_a(g, m->sched[0].physical, m->sched[0].slot, n, pos0);
    t_enq += now_sec() - tc;
    tc = now_sec();
    // The per-layer quota is for batches that read ahead (prefetch on, with the governor or without: the governor's cache is as fast as a fixed one since E5.5); any other decode keeps the plain rules.
    const int reads_ahead = !g->no_prefetch && n >= PREFETCH_MIN_TOKENS;
    cache_policy(m);
    for (int ic = 0; ic < m->n_caches; ic++) ec_set_quota(m->caches[ic], reads_ahead && g->cache_quota[ic]);
    // The persistent counts may have been loaded (--expert-counts, --prompt-cache) or changed by the CPU path since the last batch: rebuild the key.
    if (reads_ahead) {
        for (size_t i = 0; i < (size_t)L * (size_t)m->n_expert; i++) g->key[i] = sk_order_key(m->expert_counts[i], g->heat[i]);
        for (int il = 0; il < L; il++) ec_set_key(m->caches[m->layer_cache[il]], m->layer_local[il], &g->key[(size_t)il * (size_t)m->n_expert]);
    }
    for (int ic = 0; ic < m->n_caches; ic++) ec_expect_next(m->caches[ic], 0); // the pass starts at local layer 0 of every cache
    memset(g->issued, 0, (size_t)NS);
    g->pf0_seq = g->wait0_seq = 0;
    gpu_prefetch_pump(m, -1, n, n_output);
    t_pf += now_sec() - tc;
    expert_cache *pinned = NULL;
    for (int si = 0; si < NS; si++) {
        const arch_step *st = &m->sched[si];
        const int il = st->physical; // = si
        const gpu_kind *ops = &gpu_kinds[st->kind];
        // Layer il - 1 (its experts and output) is finished once the routing of layer il is, in queue order.
        const double tw = now_sec();
        if (il == 0) g->wait0_seq = ++g->seq;
        sk_wait();
        const double tc2 = now_sec();
        t_wait += tc2 - tw;
        if (pinned) ec_release(pinned);
        pinned = m->caches[m->visit_cache[si]];
        if (m->dbg_layer && il > 0) {
            fwrite(a->cur, 4, (size_t)n * (size_t)D, m->dbg_layer);
        }
        if (m->tick) m->tick(m->tick_ctx);
        const int n_tiles = ops->handoff(g, il, si, n, si == NS - 1 ? n - n_output : 0);
        t_cpu += now_sec() - tc2;
        const double te = now_sec();
        if (g->timing >= 2 && il < 128) {
            const double pw = model_expert_stats(m).prefetch_wait_seconds;
            lay[il][0] = tc2 - tw;
            lay[il][1] = te - tc2;
            lay[il][4] = pw - pw_prev;
            pw_prev = pw;
        }
        g->plast = te;
        if (!g->drain) ops->record_shared(g, il, n);
        ops->record_b(g, il, n, n_tiles);
        if (si + 1 < NS) gpu_kinds[m->sched[si + 1].kind].record_a(g, m->sched[si + 1].physical, m->sched[si + 1].slot, n, pos0);
        else record_head(g, n, n_output);
        t_enq += now_sec() - te;
        // The GPU runs layer il's experts and layer il + 1's attention now; start reading that layer's misses from NVMe in this window.
        // ec_prefetch returns once the reads are started; the handoff of layer il + 1 (ec_acquire) waits for them.
        const double tp = now_sec();
        gpu_prefetch_pump(m, si, n, n_output);
        const double tq = now_sec();
        t_pf += tq - tp;
        if (g->timing >= 2 && il < 128) {
            lay[il][2] = tp - te;
            lay[il][3] = tq - tp;
            lay[il][5] = tq - tcyc;
            tcyc = tq;
        }
    }
    const double t_loop = now_sec();
    sk_wait();
    const double t_fence = now_sec();
    if (pinned) ec_release(pinned);
    if (m->dbg_layer) fwrite(a->cur + (size_t)(n - n_output) * (size_t)D, 4, (size_t)n_output * (size_t)D, m->dbg_layer);
    if (g->timing && n >= 1024)
        fprintf(stderr, "gpu timing n=%d: decode %.3f s = embed %.3f + run %.3f; CPU: enqueue %.3f s, waiting for the GPU %.3f s (%s), handoffs %.3f s, "
                "prefetch calls %.3f s, prefetch waits %.3f s (inside the handoffs), final wait %.3f s\n", n, t_fence - t0, t_embed - t0, t_fence - t_embed, t_enq, t_wait, g->drain ? "shared expert before the wait" : "shared expert after the handoff", t_cpu, t_pf,
                model_expert_stats(m).prefetch_wait_seconds - st0.prefetch_wait_seconds, t_fence - t_loop);
    if (g->timing >= 2 && n >= 1024) {
        fprintf(stderr, "gpu layers n=%d (ms): layer wait-gpu handoff(incl. prefetch wait) enqueue prefetch-call prefetch-wait cycle\n", n);
        for (int il = 0; il < L && il < 128; il++)
            fprintf(stderr, "  %2d %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f\n", il, 1e3 * lay[il][0], 1e3 * lay[il][1], 1e3 * lay[il][2], 1e3 * lay[il][3], 1e3 * lay[il][4], 1e3 * lay[il][5]);
    }

    m->h = a->hout;
    m->n_h = n_output;
    m->gpu_logits = n_output <= GPU_LOGIT_ROWS ? n_output : 0;
    m->n_past += n;
    m->n_kv_valid = m->n_past;

    const double io = model_expert_stats(m).io_seconds - io0, t_end = now_sec();
    m->t.routing += t_cpu - io;
    m->t.gpu += (t_end - t_embed) - t_cpu;
}

} // extern "C"
