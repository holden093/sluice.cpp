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

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <cerrno>
#include <string>
#include <vector>

extern "C" {
#include "lp_sparse.h"
#include "kernels_lp.h"
#include "kernels_xe2.h"
#include "kernels_steer.h"
#include "kernels_lora.h"
#include "gpu.h"
#include "lora.h"
#include "model_impl.h"
#include "quant.h"
#include "steer.h"
#include "util.h"
}
#include "sycl/gpu_sycl_test.h"
#include "sycl/kernels_moe_gen.h"
#include "sycl/kernels_nemochonk.h"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_pack.h" // Q4.10k-d hook G0
#include "sycl/sycl_guard.h"
#include "sycl/mtp_vocab.h" // Q4.9f-c-draft hook C6
#include "sycl/sycl_dev.hpp"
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
    // qwen4exp (hc > 0): the residual streams and the hyper-connection mixer's tensors
    float *res, *xn, *rows, *lo, *gate4, *mixed, *inject, *blk, *xqd, *lqd, *hc_sc;
    int8_t *xq, *lq;
    float *pemb; // qwen4exp's n-gram rows of a batch, decoded by the E-core worker: [n][ple.n_heads][ple_row] (Q4.10n)
    float *pemb2; // N1: the second buffer of the same size: the read-ahead of the next batch's rows (q4_run swaps the two when a batch takes its rows from the read-ahead)
    float *idxrope; // the rope table rows of the pooled blocks a batch makes, [block - idx_b0][n_rot] (Q4.10i); written by the host at the start of a batch, read by the pooling kernels
    // Q4.9f-c-draft hook C1 (m->mtp only): the head's input rows [n][hc][2 * D] and their quantized form, the head mixer's output row and the head's logits (apart from the trunk's, which the draft loop still reads)
    float *mtp_cat, *mtp_qd, *mtp_hout, *mtp_logits;
    int8_t *mtp_q;
    // nemochonk (m->nc.enabled): indexer and latent MoE scratch
    float *nc_ik, *nc_iq, *nc_iw, *nc_xln, *nc_lat_in, *nc_lat_out, *nc_routed;
};

}

// ec_set_repack context of one cache (Y5f): which of its cache-local layers hold planar IQ3_S gate/up rows, and their geometry.
struct RepackCtx {
    const char *planar; // [cache-local layer]
    uint32_t n_in;
    size_t row_gate, row_up;
};

#define PROF_MAX_NAMES 72 // the names of one profile table: with SLUICE_GPU_PROFILE=2 it has at most 56

struct gpu {
    model *m;
    // The handoff's scratch, sized from the model's expert count at load: per expert and per prefetch candidate
    gpu_scratch sc;
    char *planar;      // [layer]: the layer's gate/up slots are stored planar (SK_PLANAR), see ec_set_repack
    RepackCtx *repack; // [cache]
    uint8_t *act;
    size_t act_bytes;
    float *steer_dev;           // lazily allocated [n_layer][n_embd] shared buffer when steering is active
    size_t steer_dev_bytes;
    const struct steer_vec *steer_src; // tracks m->steer pointer to refresh device copy on reload
    // LP-B12 (model_gpu_sparse: on for a context past the dense reach unless SLUICE_GPU_SPARSE=0): the indexer's selection and the attention over the picked cells on the device (src/sycl/lp_sparse.cpp)
    int lp_on;
    lp_scratch *lp;
    // nemochonk token-level DSA and split-K attention scratch
    uint8_t *nc_dsa;
    size_t nc_dsa_bytes;
    float *nc_scores, *nc_attn_ws;
    int *nc_cells, *nc_cnt;
    int nc_dsa_chunk;
    FILE *lp_dump_idx, *lp_dump_scores; // SLUICE_TEST_DUMP_IDX / SLUICE_TEST_DUMP_IDX_SCORES: the device's picks and scores (the formats of the CPU's dumps)
    gpu_q4_stats q4s; // qwen4exp's forward: counters for the tests
    int q4_delay_iters; // SLUICE_TEST_Q4_DELAY_ITERS (tests only)
    int q4_batch_n;     // the tokens of the batch q4_run is running (the timing table's rule)
    // qwen4exp's expert read-ahead (Q4.10e): the threshold in tokens (SLUICE_Q4_PREFETCH_MIN, default Q4_PREFETCH_MIN_DEFAULT; qwen35moe keeps PREFETCH_MIN_TOKENS), whether the batch q4_run is running reads ahead,
    // and the batch's size and output rows, which gpu_prefetch_pump needs in q4_moe (whose own n is the layer's rows)
    int q4_pf_min, q4_pf_on, q4_pf_n, q4_pf_nout;
    int idx_b0, idx_b1; // the blocks whose rope rows a->idxrope holds in this batch (Q4.10i)
    double q4_idx0;     // m->t.idx at the start of the batch: the CPU time of model_idx_prepare in the batch is the difference (the timing line)
    Acts a;
    uint32_t *heat; // [layer * n_expert + expert]: tokens routed to the expert in the batches of this session (saturating)
    uint64_t *key;  // [layer * n_expert + expert]: THE ordering key, (m->expert_counts << 32) | heat: the persistent counts first (a loaded --expert-counts / --prompt-cache file counts, as in Y4), the session's token counts to break ties. The read-ahead candidates are ordered by it (descending, then id) and the cache's quota takes the lowest key of an over-quota layer first (ec_set_key)
    int ahead; // SLUICE_PREFETCH_AHEAD: upper bound of the layers read ahead of the layer being handed off (default PREFETCH_AHEAD)
    int cache_depth[8]; // per cache, chosen at the start of a decode from its size (cache_policy): 0 = one layer ahead with ec_prefetch (the Y4 pattern), else the depth of ec_prefetch_ahead
    int cache_quota[8]; // per cache: the per-layer quota is on
    char *issued;       // [schedule position]: the read of the visit has been queued in this decode
    int quota_env;      // SLUICE_SYCL_QUOTA: -1 rule, 0 off, 1 on (tuning)
    void *mtp_vocab;    // Q4.9f-c-draft hook C6: this model's reduced draft vocabulary (MtpVocabGpu, gpu_q4_mtp.inc), NULL until used
    void *lora;         // Runtime LoRA adapters (GpuLora), NULL unless active adapters are attached
    double classic_below; // SLUICE_SYCL_CLASSIC_BELOW (tuning): caches with fewer layers' worth of slots than this use ec_prefetch
    uint64_t seq, pf0_seq, wait0_seq; // order marks of the last decode: the queueing of layer 0's reads and the CPU's first wait for the GPU (gpu_sycl_layer0_prefetch_first)
    int no_prefetch; // SLUICE_SYCL_NO_PREFETCH=1: no prefetch at all (to time what it costs the CPU side; the handoff test, which needs the CPU to wait right after the enqueue)
    int generic_experts; // SLUICE_GENERIC_EXPERTS=1 (Q4.10k-b, default off): the format-generic routed-expert prompt kernel for Q4_K too (the low-bit types use it without this: use_generic)
    int drain;  // SLUICE_SYCL_HANDOFF=drain: the CPU waits for all enqueued work at each handoff
    int timing; // SLUICE_GPU_TIMING=1: a CPU-side time split after every batch of 1024 rows or more (qwen4exp: 256 rows or more, Q4.10e); 2: also a per-layer table
    // qwen4exp's per-layer handoff table (Q4.10e, SLUICE_GPU_TIMING, batches of Q4_TIMING_MIN rows or more): per layer the handoff time in s (the acquire's wait for reads included), the cache's misses and hits
    // and the prefetch wait inside the handoff (s), and the time of the read-ahead call after the layer's kernels were enqueued (s).
    double q4_lay[128][5];
    // Q4.10s, SLUICE_SLOW_DIAG=1: where does a qwen4exp batch's time go, host or GPU? Per layer the host time (s since the batch started) at which the layer's kernels were all enqueued, and with
    // =2 the time at which the GPU had finished them (a sk_wait after every layer: it changes the overlap, so =2 is for finding the slow layers, =1 for the host/GPU split). Off: nothing runs.
    int slow_diag;
    double diag_t0, diag_enq[128], diag_done[128], diag_enq_end;
    // SLUICE_GPU_PROFILE=1: every step waits for the GPU (sk_wait) and its wall time is added to its kind; qwen35moe prints totals at exit, qwen4exp one table per
    // profiled batch (q4_prof: SLUICE_GPU_PROFILE and n >= Q4_TIMING_MIN) and then resets the counters. The steps run one at a time, so the totals are a little above
    // the unprofiled GPU time. Handoffs are not counted.
    // SLUICE_TEST_Q4_PROF_DECODE=1 with it: the calls below Q4_TIMING_MIN tokens are profiled too, up to their output product; each call's stages are added to small_* (q4_prof_small_end) and
    // gpu_destroy prints them once. The MTP head's passes are not in them.
    int profile;
    // SLUICE_GPU_PROFILE=2 (exactly 2; qwen35moe treats it as 1): qwen4exp's marks INSIDE the stages hc_mix, deltanet, attn_qkv_idxq, moe_route, moe_experts and moe_shared too: these stages' rows
    // are replaced by one row per kind of call, stage.part (q4_prof_part, q4_prof_end), which sum to the stage. A part is a call, not a launch: a matrix product (pack, decode, product) is one.
    int prof_parts;      // SLUICE_GPU_PROFILE=2
    int prof_small;      // SLUICE_TEST_Q4_PROF_DECODE
    int q4_prof;         // this qwen4exp batch is profiled (its marks and the sparse path's stage hook are active)
    int q4_prof_batches; // tables printed so far (the batch number of the next table, over the whole process)
    const char *pname[PROF_MAX_NAMES];
    double ptime[PROF_MAX_NAMES];
    uint64_t pruns[PROF_MAX_NAMES];
    int np;
    double plast;
    double q4_prof_t0; // the start of the profiled qwen4exp batch
    const char *small_name[PROF_MAX_NAMES];
    double small_time[PROF_MAX_NAMES], small_wall;
    uint64_t small_runs[PROF_MAX_NAMES], small_calls, small_tokens;
    int small_np;
};

namespace {

struct GpuLoraPair {
    int n_in, n_out, rank;
    float scale;
    float *a, *b;
};
struct GpuLoraTarget {
    std::string name;
    std::vector<GpuLoraPair> pairs;
};
struct GpuLora {
    std::vector<GpuLoraTarget> targets;
    float *tmp = nullptr;
    size_t tmp_cap = 0;
    int *row_ids = nullptr;
    size_t row_ids_cap = 0;
};

void gpu_lora_free(gpu *g) {
    GpuLora *gl = static_cast<GpuLora *>(g->lora);
    if (!gl) return;
    sk_wait();
    for (auto &tg : gl->targets) {
        for (auto &p : tg.pairs) {
            if (p.a) sy_free(p.a);
            if (p.b) sy_free(p.b);
        }
    }
    if (gl->tmp) sy_free(gl->tmp);
    if (gl->row_ids) sy_free(gl->row_ids);
    delete gl;
    g->lora = nullptr;
}

const GpuLoraTarget *gpu_lora_find(const gpu *g, const char *name) {
    if (!g || !g->lora || !name) return nullptr;
    const GpuLora *gl = static_cast<const GpuLora *>(g->lora);
    for (const auto &tg : gl->targets) {
        if (tg.name == name) return &tg;
    }
    return nullptr;
}

void gpu_lora_apply_rows(gpu *g, const char *name, const float *x, float *y, int n_rows, int n_out_sel, const int *host_row_ids) {
    const GpuLoraTarget *tg = gpu_lora_find(g, name);
    if (!tg || n_rows <= 0 || n_out_sel <= 0) return;
    GpuLora *gl = static_cast<GpuLora *>(g->lora);
    const int *d_ids = nullptr;
    if (host_row_ids) {
        const size_t need = (size_t)n_out_sel;
        if (need > gl->row_ids_cap) {
            sk_wait();
            if (gl->row_ids) sy_free(gl->row_ids);
            gl->row_ids = static_cast<int *>(sy_alloc_shared(need * sizeof(int)));
            if (!gl->row_ids) die("gpu: LoRA row_ids allocation of %zu bytes failed", need * sizeof(int));
            gl->row_ids_cap = need;
        } else {
            sk_wait();
        }
        memcpy(gl->row_ids, host_row_ids, need * sizeof(int));
        d_ids = gl->row_ids;
    }
    for (const auto &p : tg->pairs) {
        sk_lora_apply_rows(x, y, n_rows, p.n_in, n_out_sel, p.rank, p.scale, p.a, p.b, d_ids, gl->tmp);
    }
}

void gpu_lora_apply(gpu *g, const char *name, const float *x, float *y, int n_rows) {
    const GpuLoraTarget *tg = gpu_lora_find(g, name);
    if (!tg || n_rows <= 0) return;
    GpuLora *gl = static_cast<GpuLora *>(g->lora);
    for (const auto &p : tg->pairs) {
        sk_lora_apply(x, y, n_rows, p.n_in, p.n_out, p.rank, p.scale, p.a, p.b, gl->tmp);
    }
}

void prof(gpu *g, const char *name) {
    if (!g->profile) return;
    sk_wait();
    const double t = now_sec();
    int i = 0;
    while (i < g->np && g->pname[i] != name) i++;
    if (i == g->np) { if (g->np == PROF_MAX_NAMES) die("gpu profile: too many step kinds"); g->pname[g->np++] = name; }
    g->ptime[i] += t - g->plast;
    g->pruns[i]++;
    g->plast = now_sec();
}

// qwen4exp's stage marks (q4_run): active only for a profiled batch. The sparse path reaches them through sk_lp_stage_hook.
static void q4_prof_mark(gpu *g, const char *name) {
    if (!g->q4_prof) return;
    prof(g, name);
}
// SLUICE_GPU_PROFILE=2: the end of one kind of call inside a stage ("stage.part"); nothing at level 1.
static void q4_prof_part(gpu *g, const char *part) {
    if (g->prof_parts) q4_prof_mark(g, part);
}
// The end of a stage that has parts: its own name at level 1, the name of its last part at level 2 (one wait at both levels).
static void q4_prof_end(gpu *g, const char *stage, const char *last_part) { q4_prof_mark(g, g->prof_parts ? last_part : stage); }
static void q4_stage_hook(void *ctx, const char *name) { q4_prof_mark((gpu *)ctx, name); }

// The input format of a weight type (Q4.9b): the pairing of quant_input in src/quant.c. Q8_0 and MXFP4 weights read Q8_0 input (32-value blocks), the K-quants and IQ types read Q8_K (256-value blocks),
// BF16 and F32 weights read the float input (the BF16 kernels round it as the CPU does).
int in_format(uint32_t wtype) { return wtype == T_F32 || wtype == T_BF16 ? GPU_IN_FLOAT : (wtype == T_Q8_0 || wtype == T_MXFP4 || gguf_is_xe2(wtype)) ? GPU_IN_Q8_0 : GPU_IN_Q8_K; }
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

// The Q8_K form of a float input of n_embd values a row, into qk0 / qk0d: the one site that makes it for the norm output (a_head), the post norm (a_tail's shared expert) and qwen4exp's
// block inputs (the mixed streams).
void quant_k(gpu *g, const float *x, int n) { sk_quant_q8_k(x, g->a.qk0, g->a.qk0d, n * g->m->n_embd); }

// Input quantization for a weight type: Q8_0, or Q8_K for the K and IQ types.
void quant(uint32_t wtype, const float *x, int rows, int dim, int8_t *q, float *d) { quant_fmt(in_format(wtype), x, rows, dim, q, d); }

// What one input holds: the float rows and, for each quantized format, its quantized form (null where it was not made).
struct In {
    const float *x;
    const int8_t *q8;
    const float *d8;
    const int8_t *qk;
    const float *dk;
    // Q4.10k-d hook G1 (SLUICE_PACK_ONCE=1): the float rows packed ONCE for the matrix engine (BF16 products); valid until the next block input is packed (sycl_pack.h)
    bool has_pk = false;
    sk_bfpack pk = {};
    bool has_xe2_pk = false;
    sk_xe2_pack xe2_pk = {};
};
In in_one(int fmt, const float *x, const int8_t *q, const float *d) { return {x, fmt == GPU_IN_Q8_0 ? q : nullptr, fmt == GPU_IN_Q8_0 ? d : nullptr, fmt == GPU_IN_Q8_K ? q : nullptr, fmt == GPU_IN_Q8_K ? d : nullptr}; }

// out[t][row] = weight row . input row t, the input in the weight type's format.
void mm_raw(uint32_t type, const void *w, size_t row_bytes, const In &in, float *y, int n_in, int n_rows, int n) {
    const int fmt = in_format(type);
    const float *x = fmt == GPU_IN_FLOAT ? in.x : nullptr;
    const int8_t *q = fmt == GPU_IN_Q8_0 ? in.q8 : fmt == GPU_IN_Q8_K ? in.qk : nullptr;
    const float *d = fmt == GPU_IN_Q8_0 ? in.d8 : fmt == GPU_IN_Q8_K ? in.dk : nullptr;
    if (fmt == GPU_IN_FLOAT ? x == nullptr : q == nullptr) die("gpu: a matrix of weight type %u has no input in format %d", type, fmt);
    if (type == T_BF16 && in.has_pk && in.pk.n_in == n_in && in.pk.n == n && sk_bf16_pk_ok(n_in, n_rows, n)) { // Q4.10k-d hook G1
        sk_mm_bf16_pk(&in.pk, w, row_bytes, y, n_in, n_rows, n);
        return;
    }
    sk_mm(type, w, row_bytes, x, q, d, y, n_in, n_rows, n);
}
void mm(const matrix *w, const In &in, float *y, int n) {
    if (gguf_is_xe2(w->t->type)) {
        if (in.q8 == nullptr) die("gpu: a matrix of weight type %u has no Q8_0 input", w->t->type);
        if (in.has_xe2_pk && in.xe2_pk.n_in == w->n_in && in.xe2_pk.n == n && n >= SK_MM_MIN_N && w->n_out >= 8) {
            sk_xe2_mm_pk(w->t->type, &in.xe2_pk, w->plane[0], w->plane[1], w->plane[2], y, w->n_in, w->n_out, n);
            return;
        }
        sk_xe2_mm(w->t->type, w->plane[0], w->plane[1], w->plane[2], in.q8, in.d8, y, w->n_in, w->n_out, n);
        return;
    }
    mm_raw(w->t->type, w->data, gguf_row_bytes(w->t->type, w->n_in), in, y, w->n_in, w->n_out, n);
}

// Q4.10k-d hook G1: SLUICE_PACK_ONCE=1 packs each BF16 block input once and runs the fused / batched kernels of sycl_pack.h (off by default: the laptop enables it after timing).
bool pack_once() {
    static const bool on = getenv("SLUICE_PACK_ONCE") != nullptr && strcmp(getenv("SLUICE_PACK_ONCE"), "0") != 0;
    return on;
}
bool xe2_fuse_on() {
    static const bool off = getenv("SLUICE_XE2_NO_FUSE") != nullptr && strcmp(getenv("SLUICE_XE2_NO_FUSE"), "0") != 0;
    return !off;
}
// Packs the float input of a block for the BF16 matrices among ms that the matrix engine serves (at least one, n >= SK_MM_MIN_N); the previous stage's pack ends here.
// For XE2_* matrices (on by default unless SLUICE_XE2_NO_FUSE=1), packs Q8_0 once whenever 2+ matrices in the block share the same n_in.
void pack_in(In &in, int n, std::initializer_list<const matrix *> ms) {
    if (xe2_fuse_on() && n >= SK_MM_MIN_N && in.q8 != nullptr) {
        int kx = 0, xn_in = 0;
        for (const matrix *w : ms)
            if (w->t && gguf_is_xe2(w->t->type) && w->n_out >= 8 && (kx == 0 || w->n_in == xn_in)) { xn_in = w->n_in; kx++; }
        if (kx >= 2) {
            in.xe2_pk = sk_xe2_pack_stage(in.q8, in.d8, xn_in, n);
            in.has_xe2_pk = true;
        }
    }
    if (!pack_once()) return;
    int k = 0, n_in = 0;
    for (const matrix *w : ms)
        if (w->t && w->t->type == T_BF16 && sk_bf16_pk_ok(w->n_in, w->n_out, n) && (k == 0 || w->n_in == n_in)) { n_in = w->n_in; k++; }
    if (k == 0) return;
    in.pk = sk_bf16_pack_stage(in.x, n_in, n);
    in.has_pk = true;
}
// Two matrices that read the same input, in one launch when both can use the packed input (DeltaNet's alpha and beta), else one product each.
void mm_pair(const matrix *w0, float *y0, const matrix *w1, float *y1, const In &in, int n) {
    const size_t rb = gguf_row_bytes(w0->t->type, w0->n_in);
    if (in.has_pk && w0->t->type == T_BF16 && w1->t->type == T_BF16 && w0->n_in == w1->n_in && in.pk.n_in == w0->n_in && in.pk.n == n && sk_bf16_pk_ok(w0->n_in, w0->n_out, n) &&
        sk_bf16_pk_ok(w1->n_in, w1->n_out, n) && rb == gguf_row_bytes(w1->t->type, w1->n_in)) {
        sk_mm_bf16_pk2(&in.pk, w0->data, y0, w0->n_out, w1->data, y1, w1->n_out, rb, w0->n_in, n);
        return;
    }
    mm(w0, in, y0, n);
    mm(w1, in, y1, n);
}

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
    if (mask & fmt_bit(GPU_IN_Q8_K)) quant_k(g, a->norm, n);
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
    if (shexp & fmt_bit(GPU_IN_Q8_K)) quant_k(g, a->post, n);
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
        if (g->lora) gpu_lora_apply(g, l->wq.t->name, a->norm, a->big1, n);
        mm(&l->wk, in, a->k, n);
        if (g->lora) gpu_lora_apply(g, l->wk.t->name, a->norm, a->k, n);
        mm(&l->wv, in, a->v, n);
        if (g->lora) gpu_lora_apply(g, l->wv.t->name, a->norm, a->v, n);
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
        if (fo == GPU_IN_FLOAT || (g->lora && gpu_lora_find(g, l->wo.t->name))) {
            sk_ew(0, a->big3, a->big3, a->big1, nullptr, (size_t)n * H * HD, HD); // keep gated float in a->big3 for LoRA
            if (fo != GPU_IN_FLOAT) quant_fmt(fo, a->big3, n, H * HD, a->qbig, a->qbigd);
        } else {
            sk_ew_quant(0, l->wo.t->type, a->big3, a->big1, a->qbig, a->qbigd, (size_t)n * H * HD, HD);
        }
        prof(g, "attention gate+quant");
        mm(&l->wo, in_one(fo, a->big3, a->qbig, a->qbigd), a->attn, n);
        if (g->lora) gpu_lora_apply(g, l->wo.t->name, a->big3, a->attn, n);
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

// The low-bit expert types of DASLab's GSQ-RCO files (Q4.12k-b2): their prompt kernel is the format-generic one, a decode step's small tiles take the few-member kernel.
bool lowiq_type(uint32_t t) { return t == T_IQ3_XXS || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ1_M || t == T_IQ1_S; }

// The generic kernel for an expert matrix of this type and these tiles (n_in the row length): the low-bit types when the tiles are not for the few-member kernel, Q4_K only with SLUICE_GENERIC_EXPERTS=1.
bool use_generic(const gpu *g, uint32_t type, int n_tiles, int n_in) {
    if (lowiq_type(type)) return !sk_mm_experts_few(type, g->a.tiles, n_tiles, n_in);
    return g->generic_experts && type == T_Q4_K;
}

// The routed experts' gate and up of layer il for n_tiles tiles into gate and up: the one call of record_b (qwen35moe's decode) and q4_moe (qwen4exp's layer), so that both pass the
// planar flag of a layer whose slots the cache's hook repacked (SK_PLANAR; IQ3_S layers) and no path can read repacked slots as the GGUF layout.
void experts_gate_up(gpu *g, int il, int n_tiles, const int8_t *qx, const float *qxd) {
    const model *m = g->m;
    const layer *l = &m->layers[il];
    Acts *a = &g->a;
    if (gguf_is_xe2(l->type_gate) || gguf_is_xe2(l->type_up)) {
        sk_xe2_mm_experts2(l->type_gate, l->type_up, a->tab_gate, a->tab_up, a->tiles, n_tiles, a->mem_tok, a->mem_row, qx, qxd, a->gate, a->up, m->n_embd, m->n_ff, m->n_ff);
        return;
    }
    const uint32_t pl = g->planar[il] ? SK_PLANAR : 0;
    if (!pl && l->type_gate == l->type_up && use_generic(g, l->type_gate, n_tiles, m->n_embd)) { // gate and up in one launch
        if (l->row_gate == l->row_up)
            sk_mm_experts_gen2(l->type_gate, a->tab_gate, a->tab_up, a->tiles, n_tiles, a->mem_tok, a->mem_row, l->row_gate, a->qx, a->qxd, a->gate, a->up, m->n_embd, m->n_ff, m->n_ff);
        else {
            sk_mm_experts_gen(l->type_gate, a->tab_gate, a->tiles, n_tiles, a->mem_tok, a->mem_row, l->row_gate, a->qx, a->qxd, a->gate, m->n_embd, m->n_ff, m->n_ff);
            sk_mm_experts_gen(l->type_up, a->tab_up, a->tiles, n_tiles, a->mem_tok, a->mem_row, l->row_up, a->qx, a->qxd, a->up, m->n_embd, m->n_ff, m->n_ff);
        }
        return;
    }
    sk_mm_experts2(l->type_gate | pl, l->type_up | pl, a->tab_gate, a->tab_up, a->tiles, n_tiles, a->mem_tok, a->mem_row, l->row_gate, l->row_up, nullptr, a->qx, a->qxd, a->gate, a->up, m->n_embd, m->n_ff, m->n_ff);
}

// The routed experts' down matrix: the one call of record_b and q4_moe (the generic kernel when use_generic says so, else sk_mm_experts).
void experts_down(gpu *g, const layer *l, int n_tiles) {
    const model *m = g->m;
    Acts *a = &g->a;
    if (gguf_is_xe2(l->type_down)) {
        sk_xe2_mm_experts(l->type_down, a->tab_down, a->tiles, n_tiles, a->mem_row, a->mem_row, a->qhid, a->qhidd, a->down, m->n_ff, m->n_embd, m->n_embd);
        return;
    }
    if (!(l->type_down & SK_PLANAR) && use_generic(g, l->type_down, n_tiles, m->n_ff)) {
        sk_mm_experts_gen(l->type_down, a->tab_down, a->tiles, n_tiles, a->mem_row, a->mem_row, l->row_down, a->qhid, a->qhidd, a->down, m->n_ff, m->n_embd, m->n_embd);
        return;
    }
    sk_mm_experts(l->type_down, a->tab_down, a->tiles, n_tiles, a->mem_row, a->mem_row, l->row_down, nullptr, a->qhid, a->qhidd, a->down, m->n_ff, m->n_embd, m->n_embd);
}

// Routed experts, then the layer's output into cur.
void record_b(gpu *g, int il, int n, int n_tiles) {
    sk_layer = il;
    model *m = g->m;
    const layer *l = &m->layers[il];
    Acts *a = &g->a;
    const int D = m->n_embd, F = m->n_ff;
    experts_gate_up(g, il, n_tiles, a->qx, a->qxd);
    prof(g, "experts gate+up");
    sk_ew_quant(1, l->type_down, a->gate, a->up, a->qhid, a->qhidd, (size_t)n * m->n_used * F, 1);
    prof(g, "experts silu+quant");
    experts_down(g, l, n_tiles);
    prof(g, "experts down");
    sk_combine(a->down, a->weights, a->sh_down, a->sh_g, a->sa, a->cur, n, D);
    if (!m->hc && steer_layer_active(m->steer, il, m->steer_scale)) {
        const size_t bytes = (size_t)m->n_layer * (size_t)D * sizeof(float);
        const size_t map_bytes = (bytes + 4095) & ~(size_t)4095;
        if (g->steer_src != m->steer) {
            if (!g->steer_dev) {
                g->steer_dev = static_cast<float *>(map_shared(map_bytes));
                g->steer_dev_bytes = map_bytes;
            }
            sk_wait();
            memcpy(g->steer_dev, steer_all_vecs(m->steer), bytes);
            g->steer_src = m->steer;
        }
        sk_steer_apply(g->steer_dev + (size_t)il * (size_t)D, steer_mode(m->steer), m->steer_scale, a->cur, n, D);
    }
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
        if (g->lora) gpu_lora_apply(g, m->output.t->name, a->hout, a->logits, n_output);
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

// Floats a token of each of big1 .. big4: the wider of the attention's query and gate (2 * heads * head_dim) and the DeltaNet/GDP channels.
int act_big_width(const model *m) {
    const int ch = m->nc.enabled
        ? m->ssm_groups * (m->ssm_state + m->nc.n_householder * (m->ssm_state + (m->ssm_groups ? m->ssm_inner / m->ssm_groups : 0)))
        : m->ssm_inner + 2 * m->ssm_groups * m->ssm_state;
    const int at = m->n_head * 2 * m->head_dim;
    return at > ch ? at : ch;
}

size_t act_layout(const model *m, int FS, size_t off[96]) { // Q4.9f-c-draft hook C1 + nemochonk scratch
    size_t at = 0;
    int k = 0;
    const int N = m->n_ubatch, D = m->n_embd, F = m->n_ff, E = m->n_expert, R = m->n_used, HK = m->n_head_kv, HD = m->head_dim;
    const int V = m->ssm_vheads;
    const int beta_mult = m->nc.enabled ? m->nc.n_householder : 1;
    const int big = act_big_width(m);
#define TAKE(count, size) (off[k++] = act_take(&at, (size_t)(count) * (size)))
    TAKE(N * D, 4); TAKE(N * D, 4); TAKE(N * D, 4); TAKE(N * D, 4); TAKE(N * D, 4);                           // cur sa norm attn post
    TAKE(N * big, 4); TAKE(N * big, 4); TAKE(N * big, 4); TAKE(N * big, 4);                                    // big1..4
    TAKE(N * HK * HD, 4); TAKE(N * HK * HD, 4); TAKE(N * V, 4); TAKE(N * V * beta_mult, 4); TAKE(N * V, 4);    // k v alpha beta gamma
    TAKE(N * E, 4); TAKE(N * R, 4); TAKE(N * R, 4);                                              // logits_r ids weights
    TAKE(N * R * F, 4); TAKE(N * R * F, 4); TAKE(N * R * F, 4); TAKE(N * R * D, 4); // gate up hid down
    TAKE(N * FS, 4); TAKE(N * FS, 4); TAKE(N * FS, 4); TAKE(N * D, 4); TAKE(N, 4);                             // sh_gate sh_up sh_hid sh_down sh_g
    TAKE(N * m->n_rot, 4); TAKE(N * D, 4); TAKE((size_t)GPU_LOGIT_ROWS * m->n_vocab, 4);                        // rope hout logits
    TAKE(N * D, 1); TAKE(N * D / 32, 4); TAKE(N * D, 1); TAKE(N * D / 32, 4);                                  // qx qxd qx0 qx0d
    TAKE(N * big, 1); TAKE(N * big / 32, 4); TAKE(N * R * F, 1); TAKE(N * R * F / 32, 4);       // qbig qbigd qhid qhidd
    TAKE(N * FS, 1); TAKE(N * FS / 32, 4); TAKE(GPU_LOGIT_ROWS * D, 1); TAKE(GPU_LOGIT_ROWS * D / 32, 4);      // qshid qshidd qh qhd
    TAKE(N * D, 1); TAKE(N * D / 32, 4);                                                                         // qk0 qk0d
    if (m->hc) { // qwen4exp: the residual and the hyper-connection mixer
        const int hc = m->hc, RK = m->hc_rank;
        TAKE(N * hc * D, 4); TAKE(N * hc * D, 4); TAKE(N * (RK + hc), 4); TAKE(N * RK, 4); TAKE(N * hc * D, 4);            // res xn rows lo gate4
        TAKE(N * D, 4); TAKE(N * hc, 4); TAKE(N * D, 4);                                                                   // mixed inject blk
        TAKE(N * hc * D, 1); TAKE(N * hc * D / 32, 4); TAKE(N * RK, 1); TAKE(N * RK / 32, 4);                              // xq xqd lq lqd
        TAKE(N * hc, 4);                                                                                                   // hc_sc (rms scales when xn write is skipped)
        TAKE((size_t)N * (m->ple_layer >= 0 ? (size_t)m->ple.n_heads * (size_t)m->ple_row : 1), 4);                         // pemb (the n-gram rows)
        TAKE((size_t)N * (m->ple_layer >= 0 ? (size_t)m->ple.n_heads * (size_t)m->ple_row : 1), 4);                         // pemb2 (the next batch's n-gram rows, read ahead: N1)
        TAKE((size_t)(m->idx_compress > 0 ? m->n_ctx / m->idx_compress + 2 : 1) * (size_t)m->n_rot, 4);                       // idxrope (the pooled blocks' rope rows)
        if (m->mtp) { // Q4.9f-c-draft hook C1
            TAKE((size_t)N * hc * 2 * D, 4); TAKE((size_t)N * hc * 2 * D, 1); TAKE((size_t)N * hc * 2 * D / 32, 4); TAKE(D, 4); TAKE(m->n_vocab, 4); // mtp_cat mtp_q mtp_qd mtp_hout mtp_logits
        }
    }
    if (m->nc.enabled) { // nemochonk: 3-stream residual, indexer, latent MoE, optional companion MTP
        TAKE((size_t)N * m->nc.n_stream * D, 4);                        // res
        TAKE((size_t)N * D, 4); TAKE((size_t)N * D, 4);                 // mixed blk
        TAKE((size_t)N * m->idx_dim, 4);                                // nc_ik
        TAKE((size_t)N * m->idx_heads * m->idx_dim, 4);                 // nc_iq
        TAKE((size_t)N * m->idx_heads, 4);                              // nc_iw
        TAKE((size_t)N * D, 4);                                         // nc_xln
        TAKE((size_t)N * m->nc.moe_latent, 4);                          // nc_lat_in
        TAKE((size_t)N * m->nc.moe_latent, 4);                          // nc_lat_out
        TAKE((size_t)N * D, 4);                                         // nc_routed
        if (m->mtp) {
            TAKE((size_t)N * 2 * D, 4); TAKE((size_t)N * 2 * D, 1); TAKE((size_t)N * 2 * D / 32, 4); TAKE(m->n_vocab, 4); // mtp_cat mtp_q mtp_qd mtp_logits
        }
    }
    TAKE(E, sizeof(void *)); TAKE(E, sizeof(void *)); TAKE(E, sizeof(void *));                                 // tab_gate tab_up tab_down
    TAKE(N * R + E, 16); TAKE(N * R, 4); TAKE(N * R, 4);                                   // tiles mem_tok mem_row
#undef TAKE
    return (at + 4095) & ~(size_t)4095;
}

// The weight types the SYCL matrix kernels read (all 15 supported types: F32, BF16, Q8_0, K-quants, IQ types, MXFP4).
bool type_ok(uint32_t type) {
    return type == T_F32 || type == T_Q8_0 || type == T_IQ3_S || type == T_IQ4_XS || type == T_Q6_K || type == T_Q4_K || type == T_Q5_K || type == T_BF16 ||
           type == T_IQ3_XXS || type == T_IQ2_XXS || type == T_IQ2_XS || type == T_IQ2_S || type == T_IQ1_M || type == T_IQ1_S || type == T_MXFP4 || gguf_is_xe2(type);
}
// The routed experts run on kernels whose input is Q8_K (the gate and up share one quantization, the down reads the quantized hidden): IQ3_S, IQ4_XS, Q4_K, Q5_K, Q6_K and the low-bit types (lowiq_type).
// For 2-part non-gated MoE (gate == UINT32_MAX, NemoChonk — note T_F32 is 0!), up and down may be any type supported by type_ok (including MXFP4, Q8_0, BF16, F32).
// For 3-part gated MoE (gate != UINT32_MAX, Qwen3.5/Qwen4), XE2_* experts (including mixed XE2_Q2+XE2_Q3) run on Q8_0 kernels; GGUF Q8_0, BF16, F32 and F16 experts stay refused and GGUF gate and up must be one type.
const char *expert_refusal(uint32_t gate, uint32_t up, uint32_t down) {
    if (gate == UINT32_MAX) {
        if (!type_ok(up) || !type_ok(down)) return "the GPU runs 2-part routed experts of supported SYCL types only (not F16 or IQ4_NL)";
        return nullptr;
    }
    if (gguf_is_xe2(gate) && gguf_is_xe2(up) && gguf_is_xe2(down)) return nullptr;
    auto ok = [](uint32_t t) { return t == T_IQ3_S || t == T_IQ4_XS || t == T_Q4_K || t == T_Q5_K || t == T_Q6_K || lowiq_type(t); };
    if (!ok(gate) || !ok(up) || !ok(down)) return "the GPU runs routed experts of the types IQ3_S, IQ3_XXS, IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M, IQ1_S, Q4_K, Q5_K and Q6_K only (not Q8_0, BF16, F32 or F16)";
    if (gate != up) return "the GPU needs the gate and up of a routed expert in one type";
    return nullptr;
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
    const bool resident = si < 0 && m->mtp && il == m->head; // Q4.9f-c-draft hook C3: the MTP head's experts are resident (map_shared): table entries from the resident arrays, no cache visit, no heat
    for (int i = 0; i < n_groups && !resident; i++) {
        uint32_t *ht = &m->gpu->heat[(size_t)il * (size_t)E + (size_t)uniq[i]];
        *ht = (uint32_t)count[uniq[i]] > UINT32_MAX - *ht ? UINT32_MAX : *ht + (uint32_t)count[uniq[i]];
        uint32_t *ce = &m->expert_counts[(size_t)il * (size_t)E + (size_t)uniq[i]];
        if (*ce != UINT32_MAX) (*ce)++;
        m->gpu->key[(size_t)il * (size_t)E + (size_t)uniq[i]] = sk_order_key(*ce, *ht);
    }
    expert_ptrs *ptrs = (expert_ptrs *)g->sc.ptrs;
    if (resident) {
        const layer *hl = &m->layers[il];
        for (int i = 0; i < n_groups; i++) m->head_used[uniq[i]] = 1; // the statistics' "head experts used", as the CPU head counts them
        for (int i = 0; i < n_groups; i++) {
            a->tab_gate[i] = hl->mem_gate ? hl->mem_gate + (size_t)uniq[i] * hl->expert_bytes_gate : nullptr;
            a->tab_up[i] = hl->mem_up + (size_t)uniq[i] * hl->expert_bytes_up;
            a->tab_down[i] = hl->mem_down + (size_t)uniq[i] * hl->expert_bytes_down;
        }
    } else {
        ec_acquire(m->caches[m->visit_cache[si]], m->visit_local[si], uniq, n_groups, n - crop >= SCAN_MIN_TOKENS, ptrs);
        for (int i = 0; i < n_groups; i++) {
            a->tab_gate[i] = ptrs[i].gate;
            a->tab_up[i] = ptrs[i].up;
            a->tab_down[i] = ptrs[i].down;
        }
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

// ---- qwen4exp (Q4.9c): one layer through the backend's own code ------------------------------------------------------------------------------------------------------------
// hc_mix -> DeltaNet or attention -> hc_combine -> hc_mix -> MoE -> hc_combine (model_q4_run_layer). Reached through gpu_sycl_q4_layer (a test hook) and, since Q4.9e, through q4_run, which the normal decode uses.
// The hyper-connection kernels are those of Q4.9a, the matrices go through mm with the input format of their weight type, the quantization sites are the ones qwen35moe uses (quant_k,
// quant_fmt). The stages are unfused where a tap is offered (a float tensor exists after each, so a test can look at it and give the next stage the CPU's). Without a tap on the boundary (Q4.10h-a)
// the norm of all streams is ONE launch and makes the Q8_0 / Q8_K form of its output too, and the combine of a block into the residual is fused with the norm of the next mixer (sk_hc_combine_norm);
// SLUICE_HC_UNFUSED=1 keeps the unfused chain (one norm launch a stream, a separate quantization, a separate combine).

struct Q4Run {
    gpu *g;
    int il, n;
    gpu_q4_tap_fn tap;
    void *ctx;
    const char *names; // the tap names offered (comma-separated), NULL: all
    bool fuse;         // Q4.10h-a: the fused hyper-connection kernels may run (not with SLUICE_HC_UNFUSED=1); each fusion point also needs its own taps off (q4_tapped)
};

// Offers a finished tensor to the tap (the host waits for the device only then).
bool q4_wanted(const char *names, const char *name) {
    if (!names) return true;
    const size_t len = strlen(name);
    for (const char *p = names; *p;) {
        const char *end = strchr(p, ',');
        const size_t k = end ? (size_t)(end - p) : strlen(p);
        if (k == len && !strncmp(p, name, len)) return true;
        p += k + (end ? 1 : 0);
    }
    return false;
}
// True when a tap is offered for this name: a boundary with a tap on either side runs unfused (a tap may overwrite the tensor, so the next stage must start after it).
bool q4_tapped(const Q4Run &r, const char *name) { return r.tap && q4_wanted(r.names, name); }
void q4_tap(const Q4Run &r, const char *name, float *data, int n, int width) {
    if (!r.tap || !q4_wanted(r.names, name)) return;
    sk_wait();
    r.tap(r.ctx, name, r.il, data, n, width);
}

// The forms of the block input x [n][n_embd] that the matrices read: Q8_0 into qx0, Q8_K into qk0, the float rows as they are.
In block_in(gpu *g, const float *x, int n, unsigned mask) {
    Acts *a = &g->a;
    if (mask & fmt_bit(GPU_IN_Q8_0)) sk_quant_q8_0(x, a->qx0, a->qx0d, n * g->m->n_embd);
    if (mask & fmt_bit(GPU_IN_Q8_K)) quant_k(g, x, n);
    return {x, a->qx0, a->qx0d, a->qk0, a->qk0d};
}
// For the profile: block_in (these formats) or pack_in enqueued something.
bool in_work(const In &in, unsigned mask) { return in.has_pk || (mask & (fmt_bit(GPU_IN_Q8_0) | fmt_bit(GPU_IN_Q8_K))) != 0; }

// The hyper-connection mixer: x [n][hc][D] -> mixed [n][D] and, with n_inject = hc, inject [n][hc] (model_q4_hc_mix).
// normed: the norm of x (and its quantization for the down matrix) is already in a->xn / a->xq: the fused combine and norm made it (q4_combine_norm).
void q4_hc_mix(const Q4Run &r, const float *norm_w, const matrix *down, const matrix *up, int n_inject, const float *x, float *mixed, float *inject, bool normed = false, bool xn_in_res = false) {
    gpu *g = r.g;
    const model *m = g->m;
    Acts *a = &g->a;
    const int n = r.n, hc = m->hc, D = m->n_embd, R = m->hc_rank;
    const bool parts = r.il >= 0; // the head mixer is a stage of its own (head_mix), without parts
    if (down->n_out != R + n_inject) die("gpu: the hyper-connection mixer of layer %d has %d rows, expected %d", r.il, down->n_out, R + n_inject);
    const int fd = in_format(down->t->type);
    if (normed) {
        // a->xn (or a->hc_sc when xn_in_res) and the quantized form are in place
    } else if (!r.fuse) {
        sk_hc_norm(x, a->xn, norm_w, n, hc, D, m->rms_eps);
        q4_tap(r, "hc_norm", a->xn, n, hc * D);
        if (fd != GPU_IN_FLOAT) quant_fmt(fd, a->xn, n, hc * D, a->xq, a->xqd);
    } else if (fd != GPU_IN_FLOAT && !q4_tapped(r, "hc_norm")) {
        if (!r.tap && fd == GPU_IN_Q8_0 && n >= 64) {
            sk_hc_norm_quant_sc(down->t->type, x, norm_w, n, hc, D, m->rms_eps, a->xq, a->xqd, a->hc_sc);
            xn_in_res = true;
        } else {
            sk_hc_norm_quant(down->t->type, x, a->xn, norm_w, n, hc, D, m->rms_eps, a->xq, a->xqd);
        }
    } else {
        sk_hc_norm_one(x, a->xn, norm_w, n, hc, D, m->rms_eps);
        q4_tap(r, "hc_norm", a->xn, n, hc * D);
        if (fd != GPU_IN_FLOAT) quant_fmt(fd, a->xn, n, hc * D, a->xq, a->xqd);
    }
    if (parts && !normed) q4_prof_part(g, "hc_mix.norm");
    mm(down, in_one(fd, a->xn, a->xq, a->xqd), a->rows, n);
    if (parts) q4_prof_part(g, "hc_mix.down");
    q4_tap(r, "hc_down", a->rows, n, R + n_inject);
    sk_hc_split(a->rows, a->lo, n_inject ? inject : nullptr, n, R, n_inject, hc);
    if (parts) q4_prof_part(g, "hc_mix.split");
    if (n_inject) q4_tap(r, "hc_inject", inject, n, n_inject);
    const int fu = in_format(up->t->type);
    if (fu != GPU_IN_FLOAT) {
        quant_fmt(fu, a->lo, n, R, a->lq, a->lqd);
        if (parts) q4_prof_part(g, "hc_mix.quant");
    }
    mm(up, in_one(fu, a->lo, a->lq, a->lqd), a->gate4, n);
    if (parts) q4_prof_part(g, "hc_mix.up");
    q4_tap(r, "hc_gate", a->gate4, n, hc * D);
    if (xn_in_res) sk_hc_gate_mix_res(x, norm_w, a->hc_sc, a->gate4, mixed, n, hc, D);
    else sk_hc_gate_mix(a->xn, a->gate4, mixed, n, hc, D);
    q4_tap(r, "hc_mixed", mixed, n, D);
}

// The Gated DeltaNet block (attn_linear): x [n][D] -> out [n][D].
void q4_deltanet(const Q4Run &r, const layer *l, const slot_state *st, const float *x, float *out) {
    gpu *g = r.g;
    model *m = g->m;
    Acts *a = &g->a;
    const int n = r.n, S = m->ssm_state, G = m->ssm_groups, V = m->ssm_vheads, ch = m->ssm_inner + 2 * G * S;
    if (m->ssm_kernel > 8) die("gpu: conv kernel of %d", m->ssm_kernel);
    // Q4.9f: rollback points of a verify batch (m->gpu_keep rows), the kernels of the qwen35moe layer (sk_conv_snap, sk_gdn_snap) on the same layouts: the conv state is [channels][K - 1] and the
    // DeltaNet state [heads][128][128] in both architectures (checked here, not assumed: the snapshots are sized from these dimensions)
    const int keep = m->gpu_keep;
    if (keep > 0) {
        if (m->conv_bytes != (size_t)(m->ssm_kernel - 1) * (size_t)ch * sizeof(float) || m->dn_bytes != (size_t)V * (size_t)S * (size_t)S * sizeof(float))
            die("gpu: the rollback points of the qwen4exp layer: conv state %zu and DeltaNet state %zu bytes for %d channels and %d heads of %d", m->conv_bytes, m->dn_bytes, ch, V, S);
        if (keep > n || !st->conv_snap || !st->dn_snap) die("gpu: %d rollback points of a batch of %d tokens, snapshots %s", keep, n, st->conv_snap && st->dn_snap ? "allocated" : "not allocated");
    }
    const unsigned fmts = fmt_mask({&l->wqkv, &l->wqkv_gate, &l->ssm_alpha, &l->ssm_beta});
    In in = block_in(g, x, n, fmts);
    pack_in(in, n, {&l->wqkv, &l->wqkv_gate, &l->ssm_alpha, &l->ssm_beta}); // Q4.10k-d hook G2
    if (in_work(in, fmts)) q4_prof_part(g, "deltanet.quant_in");
    mm(&l->wqkv, in, a->big1, n);
    q4_prof_part(g, "deltanet.wqkv");
    q4_tap(r, "dn_qkv", a->big1, n, ch);
    mm(&l->wqkv_gate, in, a->big2, n);
    q4_prof_part(g, "deltanet.wqkv_gate");
    mm_pair(&l->ssm_alpha, a->alpha, &l->ssm_beta, a->beta, in, n);
    q4_prof_part(g, "deltanet.alpha_beta");
    // beta = sigmoid(beta), gamma, and z gated: sigmoid for qwen4exp (m->gdn_gate_sigmoid), silu for qwen35moe
    sk_ew_ssm_gate(a->beta, a->alpha, a->gamma, l->ssm_dt, l->ssm_a, a->big2, (size_t)n * V, V, (size_t)n * m->ssm_inner, m->gdn_gate_sigmoid);
    q4_prof_part(g, "deltanet.gate");
    q4_tap(r, "dn_beta", a->beta, n, V);
    q4_tap(r, "dn_gamma", a->gamma, n, V);
    q4_tap(r, "dn_zgate", a->big2, n, m->ssm_inner);
    if (keep > 0) sk_conv_snap(a->big1, st->conv_state, st->conv_snap, n, ch, m->ssm_kernel, keep); // before sk_conv advances the state
    sk_conv(a->big1, st->conv_state, l->ssm_conv1d, a->big4, n, ch, m->ssm_kernel, 2 * G, S, m->rms_eps / (float)S, 1.0f / sqrtf((float)S));
    q4_prof_part(g, "deltanet.conv");
    q4_tap(r, "dn_conv", a->big4, n, ch);
    if (S != 128) die("gpu: DeltaNet state of %d", S);
    if (keep > 0) sk_gdn_snap(st->dn_state, a->big4, a->gamma, a->beta, a->big3, n, G, V, ch, st->dn_snap, keep);
    else sk_gdn(st->dn_state, a->big4, a->gamma, a->beta, a->big3, n, G, V, ch);
    q4_prof_part(g, "deltanet.gdn");
    q4_tap(r, "dn_out", a->big3, n, m->ssm_inner);
    sk_rms p = rms_rows(a->big3, a->big3, l->ssm_norm, S, m->rms_eps, n * V);
    p.mul = a->big2;
    sk_rmsnorm(&p);
    q4_prof_part(g, "deltanet.norm");
    q4_tap(r, "dn_normed", a->big3, n, m->ssm_inner);
    const int fo = in_format(l->ssm_out.t->type);
    if (fo != GPU_IN_FLOAT) {
        quant_fmt(fo, a->big3, n, m->ssm_inner, a->qbig, a->qbigd);
        q4_prof_part(g, "deltanet.quant_out");
    }
    mm(&l->ssm_out, in_one(fo, a->big3, a->qbig, a->qbigd), out, n);
}

int q4_over_budget(const model *m, int pos0, int n, char *why, size_t cap);

// The full-attention block (attn_full), dense (the indexer's sparse selection is a later step: batches here stay within the indexer's budget): x [n][D] -> out [n][D].
// out NULL (the MTP head's short pass, gpu_q4_mtp.inc): only the K and V cells of the rows are written, by the same kernels on the same inputs; no query products, no selection, no attention.
void q4_attention(const Q4Run &r, const layer *l, const slot_state *st, int pos0, const float *x, float *out) {
    gpu *g = r.g;
    model *m = g->m;
    Acts *a = &g->a;
    const int n = r.n, H = m->n_head, HK = m->n_head_kv, HD = m->head_dim;
    { // an internal invariant: a batch past the indexer's budget is refused before this (q4_over_budget, in gpu_sycl_q4_forward and q4_decode); a layer test calls this directly
        char why[200];
        if (l->idx_k.t && !g->lp_on && q4_over_budget(m, pos0, n, why, sizeof why)) die("gpu: %s", why);
    }
    // LP-B12/B3: with the sparse path on a batch with a token whose context holds more than idx_top_blocks blocks takes the sparse path (the selection and the list attention of lp_sparse.cpp); a batch
    // of dense tokens only keeps the dense kernel
    const bool cells_only = out == nullptr;
    const bool sparse = !cells_only && g->lp_on && l->idx_k.t && (pos0 + n) / m->idx_compress > m->idx_top_blocks;
    const unsigned fmts = cells_only ? fmt_mask({&l->wk, &l->wv}) : fmt_mask({&l->wq, &l->wk, &l->wv, sparse ? &l->idx_q : &l->wq});
    In in = block_in(g, x, n, fmts);
    if (cells_only) pack_in(in, n, {&l->wk, &l->wv});
    else pack_in(in, n, {&l->wq, &l->wk, &l->wv}); // Q4.10k-d hook G2
    if (in_work(in, fmts)) q4_prof_part(g, "attn_qkv_idxq.quant_in");
    if (!cells_only) {
        mm(&l->wq, in, a->big1, n);
        if (g->lora) gpu_lora_apply(g, l->wq.t->name, x, a->big1, n);
    }
    q4_prof_part(g, "attn_qkv_idxq.wq");
    if (sparse) {
        mm(&l->idx_q, in, a->big4, n); // the indexer's query heads [n][idx_heads][idx_dim] (big4 is free in an attention layer)
        q4_prof_part(g, "attn_qkv_idxq.idx_q");
    }
    if (!cells_only) q4_tap(r, "at_qfull", a->big1, n, H * HD * 2);
    mm(&l->wk, in, a->k, n);
    if (g->lora) gpu_lora_apply(g, l->wk.t->name, x, a->k, n);
    mm(&l->wv, in, a->v, n);
    if (g->lora) gpu_lora_apply(g, l->wv.t->name, x, a->v, n);
    q4_prof_part(g, "attn_qkv_idxq.wk_wv");
    q4_tap(r, "at_kraw", a->k, n, HK * HD);
    q4_tap(r, "at_v", a->v, n, HK * HD);
    {
        sk_rms p = {};
        p.x = a->big1; p.y = a->big2; p.w = l->q_norm; p.n = HD; p.inner = H; p.x_outer = H * 2 * HD; p.x_inner = 2 * HD;
        p.y_outer = H * HD; p.y_inner = HD; p.rows = n * H; p.eps = m->rms_eps;
        if (!cells_only) sk_rmsnorm(&p);
        sk_rms pk = rms_rows(a->k, a->k, l->k_norm, HD, m->rms_eps, n * HK);
        sk_rmsnorm(&pk);
    }
    q4_prof_part(g, "attn_qkv_idxq.norm");
    sk_rope(a->big2, a->k, a->v, a->rope, st->kv_k, st->kv_v, n, H, HK, HD, m->n_rot, m->n_ctx, pos0);
    q4_prof_end(g, "attn_qkv_idxq", "attn_qkv_idxq.rope");
    if (cells_only) return; // sk_rope also rotated the q rows of a->big2, which hold an earlier batch's values here: nothing reads them before the next pass writes them
    q4_tap(r, "at_q", a->big2, n, H * HD);
    q4_tap(r, "at_kv", nullptr, n, 0);
    if (sparse) {
        lp_args la = {};
        la.iq = a->big4; la.q_norm = l->idx_q_norm; la.rope = a->rope; la.pool = st->idx_pool; la.q = a->big2; la.out = a->big3; la.kv_k = st->kv_k; la.kv_v = st->kv_v;
        la.n = n; la.pos0 = pos0; la.layer = r.il; la.idx_heads = m->idx_heads; la.idx_dim = m->idx_dim; la.compress = m->idx_compress; la.top_blocks = m->idx_top_blocks;
        la.n_rot = m->n_rot; la.heads = H; la.kv_heads = HK; la.head_dim = HD; la.n_ctx = m->n_ctx; la.eps = m->rms_eps;
        la.dump_idx = g->lp_dump_idx; la.dump_scores = g->lp_dump_scores;
        lp_sparse_attn(g->lp, &la);
    } else {
        sk_attn_args ap = {};
        ap.q = a->big2; ap.kv_k = st->kv_k; ap.kv_v = st->kv_v; ap.out = a->big3;
        ap.n = n; ap.pos0 = pos0; ap.heads = H; ap.kv_heads = HK; ap.dim = HD; ap.n_ctx = m->n_ctx;
        sk_attn(&ap);
        q4_prof_mark(g, "attn_dense");
    }
    q4_tap(r, "at_scan", a->big3, n, H * HD);
    sk_ew(0, a->big3, a->big3, a->big1, nullptr, (size_t)n * H * HD, HD); // the gate, in place
    q4_tap(r, "at_gated", a->big3, n, H * HD);
    const int fo = in_format(l->wo.t->type);
    if (fo != GPU_IN_FLOAT) quant_fmt(fo, a->big3, n, H * HD, a->qbig, a->qbigd);
    mm(&l->wo, in_one(fo, a->big3, a->qbig, a->qbigd), out, n);
    if (g->lora) gpu_lora_apply(g, l->wo.t->name, a->big3, out, n);
    q4_prof_mark(g, "attn_out");
}

// The MoE block with its shared expert (ffn, without the qwen35moe residual term): x [n][D] -> out [n][D]. si: the schedule position of the visit.
// Batches of at least this many tokens print qwen4exp's per-layer handoff table and summary line under SLUICE_GPU_TIMING (256: the -b 512 chunks of a 1,314-token prompt are 512, 512 and 290).
#define Q4_TIMING_MIN 256

void cache_policy(model *m);
void gpu_prefetch_pump(model *m, int si, int n, int n_output);

void q4_moe(const Q4Run &r, int si, const float *x, float *out) {
    gpu *g = r.g;
    model *m = g->m;
    Acts *a = &g->a;
    const layer *l = &m->layers[r.il];
    const int n = r.n, D = m->n_embd, F = m->n_ff, E = m->n_expert, R = m->n_used;
    const unsigned fmts = fmt_mask({&l->gate_inp, &l->gate_inp_shexp, &l->gate_shexp, &l->up_shexp});
    In in = block_in(g, x, n, fmts);
    pack_in(in, n, {&l->gate_inp, &l->gate_inp_shexp, &l->gate_shexp, &l->up_shexp}); // Q4.10k-d hook G2
    if (in_work(in, fmts)) q4_prof_part(g, "moe_route.quant_in");
    mm(&l->gate_inp, in, a->logits_r, n);
    q4_prof_part(g, "moe_route.router");
    q4_tap(r, "ffn_logits", a->logits_r, n, E);
    mm(&l->gate_inp_shexp, in, a->sh_g, n);
    q4_prof_part(g, "moe_route.shared_gate");
    q4_tap(r, "ffn_shg", a->sh_g, n, 1);
    const bool reuse_q8 = xe2_fuse_on() && (fmts & fmt_bit(GPU_IN_Q8_0)) && in_format(l->type_up) == GPU_IN_Q8_0 && in.q8 != nullptr;
    if (!reuse_q8) {
        quant(l->type_up, x, n, D, a->qx, a->qxd); // the experts' input: Q8_K (or Q8_0 when not shared with block_in)
        q4_prof_part(g, "moe_route.quant_experts");
    }
    sk_route(a->logits_r, a->ids, a->weights, n, E);
    sk_wait(); // the CPU reads the routed ids
    q4_prof_end(g, "moe_route", "moe_route.route");
    q4_tap(r, "ffn_ids", reinterpret_cast<float *>(a->ids), n, R);
    q4_tap(r, "ffn_weights", a->weights, n, R);
    const bool timed = g->timing && g->q4_batch_n >= Q4_TIMING_MIN && r.il < 128 && si >= 0;
    expert_stats e0 = {};
    double th0 = 0;
    if (timed) { e0 = model_expert_stats(m); th0 = now_sec(); }
    const int n_tiles = handoff(g, r.il, si, n, 0);
    q4_prof_mark(g, "moe_handoff");
    if (timed) {
        const double th1 = now_sec();
        const expert_stats e1 = model_expert_stats(m);
        double *t = g->q4_lay[r.il];
        t[0] = th1 - th0;
        t[1] = (double)(e1.misses - e0.misses);
        t[2] = (double)(e1.hits - e0.hits);
        t[3] = e1.prefetch_wait_seconds - e0.prefetch_wait_seconds;
        t[4] = 0;
    }
    experts_gate_up(g, r.il, n_tiles, reuse_q8 ? in.q8 : a->qx, reuse_q8 ? in.d8 : a->qxd);
    q4_prof_part(g, "moe_experts.gate_up");
    if (xe2_fuse_on() && gguf_is_xe2(l->type_down) && !q4_tapped(r, "ffn_hidden")) {
        const int packed = sk_xe2_ew_quant_pack(l->type_down, a->gate, a->up, a->tiles, n_tiles, a->mem_row, a->qhid, a->qhidd, F, D, (size_t)n * R);
        q4_prof_part(g, "moe_experts.silu_quant_pack");
        if (packed) sk_xe2_mm_experts_pk(l->type_down, a->tab_down, a->tiles, n_tiles, a->mem_row, a->mem_row, a->qhid, a->qhidd, a->down, F, D, D);
        else experts_down(g, l, n_tiles);
    } else if (pack_once() && !g->generic_experts && !gguf_is_xe2(l->type_down) && !q4_tapped(r, "ffn_hidden") && in_format(l->type_down) != GPU_IN_FLOAT) { // Q4.10k-d hook G3: silu * up, its quantization and the matrix unit's packed form in one launch
        const int packed = sk_ew_quant_pack(l->type_down, a->gate, a->up, a->tiles, n_tiles, a->mem_row, a->qhid, a->qhidd, F, l->row_down, D, (size_t)n * R);
        q4_prof_part(g, "moe_experts.silu_quant_pack");
        if (packed) sk_mm_experts_pk(l->type_down, a->tab_down, a->tiles, n_tiles, a->mem_row, a->mem_row, l->row_down, a->qhid, a->qhidd, a->down, F, D, D);
        else sk_mm_experts(l->type_down, a->tab_down, a->tiles, n_tiles, a->mem_row, a->mem_row, l->row_down, nullptr, a->qhid, a->qhidd, a->down, F, D, D);
    } else {
        sk_ew(1, a->gate, a->hid, a->up, nullptr, (size_t)n * R * F, 1); // silu(gate) * up
        q4_prof_part(g, "moe_experts.silu");
        q4_tap(r, "ffn_hidden", a->hid, n, R * F);
        quant(l->type_down, a->hid, n * R, F, a->qhid, a->qhidd);
        q4_prof_part(g, "moe_experts.quant");
        experts_down(g, l, n_tiles);
    }
    q4_prof_end(g, "moe_experts", "moe_experts.down");
    q4_tap(r, "ffn_down", a->down, n, R * D);
    // the shared expert
    mm(&l->gate_shexp, in, a->sh_gate, n);
    mm(&l->up_shexp, in, a->sh_up, n);
    q4_prof_part(g, "moe_shared.gate_up");
    const int FS = l->up_shexp.n_out, fd = in_format(l->down_shexp.t->type);
    sk_ew(1, a->sh_gate, a->sh_hid, a->sh_up, nullptr, (size_t)n * FS, 1);
    q4_tap(r, "ffn_shhid", a->sh_hid, n, FS);
    if (fd != GPU_IN_FLOAT) quant_fmt(fd, a->sh_hid, n, FS, a->qshid, a->qshidd);
    q4_prof_part(g, "moe_shared.silu_quant");
    mm(&l->down_shexp, in_one(fd, a->sh_hid, a->qshid, a->qshidd), a->sh_down, n);
    q4_prof_part(g, "moe_shared.down");
    q4_tap(r, "ffn_shdown", a->sh_down, n, D);
    sk_combine(a->down, a->weights, a->sh_down, a->sh_g, nullptr, out, n, D);
    q4_prof_end(g, "moe_shared", "moe_shared.combine");
    // The GPU has this layer's experts, the shared expert and the combine now, and the layer is still pinned: queue the reads of the layers ahead (the qwen35moe loop's order). The handoff of a later layer
    // waits for them in its acquire. (Q4.10e: only batches of g->q4_pf_min tokens or more; the gpu struct carries the batch's n and output rows, since `n` here is the layer's rows.)
    if (g->q4_pf_on) {
        const double tp = now_sec();
        gpu_prefetch_pump(m, si, g->q4_pf_n, g->q4_pf_nout);
        if (timed) g->q4_lay[r.il][4] = now_sec() - tp;
    }
    sk_wait();
    q4_prof_mark(g, "layer_end");
    if (si >= 0) ec_release(m->caches[m->visit_cache[si]]); // Q4.9f-c-draft hook C3: the head's experts are resident, nothing was acquired
}

// The refusal of a batch the dense attention cannot answer: a token whose context holds more than idx_top_blocks blocks of idx_compress cells reads the indexer's selection, not all cells
// (the sparse selection past the indexer's keys: on the device by default since LP-B3, so this refusal holds only with SLUICE_GPU_SPARSE=0). 0 when the batch is within the budget, else 1 and the reason. The refusal comes
// before the key code of Q4.10i, so no batch with a sparse token reaches it.
int q4_over_budget(const model *m, int pos0, int n, char *why, size_t cap) { return model_gpu_over_budget(m, pos0, n, why, cap); }

// The indexer's keys of one attention layer for the rows x [n][n_embd] at position pos0 (Q4.10i; the CPU twin is model_idx_prepare, whose first two parts this does, bit for bit: docs/dev/sycl-misc.md).
// The GPU path is for a BF16 idx_k (both supported files) when SLUICE_IDX_CPU is not set (read at each call); any other layer runs model_idx_prepare as before, after a wait for the mixer's output
// (a sparse selection is refused before the batch: q4_over_budget). The GPU path enqueues the raw keys (F16 into idx_raw at pos0) and the pooled keys of the blocks from min(idx_pooled, pos0 / C) to
// (pos0 + n) / C, and sets idx_pooled from the positions; it does not wait. The pooled keys read the rope rows of a->idxrope (q4_idx_rope_rows). Counts idx_batches on both paths.
bool q4_idx_on_gpu(const model *m, const layer *l) {
    return l->idx_k.t && l->idx_k.t->type == T_BF16 && l->idx_k.n_in % 32 == 0 && m->idx_dim <= 256 && m->idx_dim == l->idx_k.n_out && !getenv("SLUICE_IDX_CPU");
}

// The rope table rows of the blocks b0 .. b1 - 1 (position b * C) for the pooling kernels of this batch. The host writes them with no kernel running: q4_run calls this right after its wait, and
// the single-layer hooks wait first.
void q4_idx_rope_rows(gpu *g, int b0, int b1) {
    model *m = g->m;
    const int C = m->idx_compress;
    if (b1 > m->n_ctx / C + 2 || b1 - b0 < 0) die("gpu: %d pooled blocks do not fit the rope rows", b1 - b0);
    for (int b = b0; b < b1; b++) model_rope_table(m, b * C, g->a.idxrope + (size_t)(b - b0) * (size_t)m->n_rot);
    g->idx_b0 = b0;
    g->idx_b1 = b1;
}

// The first block a batch at pos0 with n rows pools in this layer's slot, and the end of the blocks it covers.
void q4_idx_range(const model *m, const slot_state *st, int n, int pos0, int *first_new, int *nb_total) {
    const int C = m->idx_compress;
    *first_new = st->idx_pooled < pos0 / C ? st->idx_pooled : pos0 / C;
    *nb_total = (pos0 + n) / C;
}

void q4_idx_keys(gpu *g, int il, const slot_state *st_const, const float *x, int n, int pos0) {
    model *m = g->m;
    const layer *l = &m->layers[il];
    slot_state *st = const_cast<slot_state *>(st_const);
    if (q4_idx_on_gpu(m, l)) {
        const int D = m->idx_dim, C = m->idx_compress;
        int first_new, nb_total;
        q4_idx_range(m, st, n, pos0, &first_new, &nb_total);
        sk_idx_keys(x, reinterpret_cast<const uint16_t *>(l->idx_k.data), st->idx_raw + (size_t)pos0 * (size_t)D, n, l->idx_k.n_in, D);
        q4_prof_mark(g, "idx_keys");
        if (nb_total > first_new) {
            if (first_new < g->idx_b0 || nb_total > g->idx_b1) die("gpu: the rope rows of blocks %d..%d are not ready (they hold %d..%d)", first_new, nb_total, g->idx_b0, g->idx_b1);
            sk_idx_pool(st->idx_raw, st->idx_pool, l->idx_k_norm, g->a.idxrope + (size_t)(first_new - g->idx_b0) * (size_t)m->n_rot, first_new, nb_total - first_new, D, C, m->n_rot, m->rms_eps);
            q4_prof_mark(g, "idx_pool");
        }
        st->idx_pooled = nb_total;
    } else {
        // The indexer's keys on the CPU (model_idx_prepare reads the mixer's output and writes the layer's key cache). WAIT for the GPU first: the mixer's output is a device
        // result, and the CPU reads it right away. (Without the wait the CPU reads what the kernels have not written yet.)
        sk_wait();
        g->q4s.idx_waits++;
        if (g->lp_on) {
            model_idx_keys(m, l, st, x, n, pos0); // the keys only: the selection is made on the device in q4_attention
        } else {
            idx_sel sel;
            const size_t mark = m->arena_used;
            model_idx_prepare(m, l, st, x, n, pos0, &sel);
            for (int t = 0; t < n; t++) // an internal invariant: the indexer selects only past the reach, and no batch gets there (the check in q4_decode and gpu_sycl_q4_forward)
                if (sel.count[t] != -1) die("gpu: the indexer selected cells for token %d of layer %d: the sparse path of the GPU is off (SLUICE_GPU_SPARSE=0) or not taken here", pos0 + t, il);
            m->arena_used = mark;
        }
        q4_prof_mark(g, "idx_keys");
    }
    g->q4s.idx_batches++;
}

// The rope rows a batch at pos0 with n rows needs, for every indexer layer's slot: from the lowest first block any of them pools to the end.
void q4_idx_rope_prepare(gpu *g, int n, int pos0) {
    model *m = g->m;
    if (m->idx_compress <= 0) return;
    const int b1 = (pos0 + n) / m->idx_compress;
    int b0 = b1;
    for (int si = 0; si < m->n_sched; si++) {
        const layer *l = &m->layers[m->sched[si].physical];
        if (!q4_idx_on_gpu(m, l)) continue;
        int fn, nt;
        q4_idx_range(m, &m->slots[m->sched[si].slot], n, pos0, &fn, &nt);
        if (fn < b0) b0 = fn;
    }
    q4_idx_rope_rows(g, b0, b1);
}

// One layer in place on a->res [n][hc][D] (the layer's input on entry, its output on exit; rows from crop on only for the FFN block of the last layer of a forward): the layer functions
// above in the order of model_q4_run_layer. The indexer's keys are made between the attention's mixer and its kernels: by GPU kernels with no wait (Q4.10i), or on the CPU after a wait for the mixer's output with SLUICE_IDX_CPU=1 or a layer whose idx_k is not BF16 (a layer without an indexer skips that).
// normed_in: the layer's attention mixer finds its norm made (a->xn, a->xq: the previous layer's last kernel was the fused combine and norm). next: the layer that follows when nothing reads or
// changes the residual between the two (q4_run decides: not before the n-gram layer, not with --dump-layers, not before the head mixer): the layer's last combine is then fused with that
// layer's attention norm, unless a tap is offered at l_last or hc_norm. Returns true when it was (the next layer is called with normed_in).
// Returns 0 (not normed), 1 (normed in a->xn), or 2 (normed in a->res + a->hc_sc: xn write skipped).
int q4_layer_run(gpu *g, int il, int si, int n, int pos0, int crop, gpu_q4_tap_fn tap, const char *names, void *ctx, int normed_in = 0, const layer *next = nullptr) {
    sk_layer = il; // the GPU failure and guard messages name it
    model *m = g->m;
    Acts *a = &g->a;
    const layer *l = &m->layers[il];
    const slot_state *st = si >= 0 ? &m->slots[m->sched[si].slot] : &m->slots[m->head_slot]; // Q4.9f-c-draft hook C2: si < 0 is the MTP head (its own KV slot, no schedule position)
    if (si < 0 && !(m->mtp && il == m->head)) die("gpu: layer %d is not in the schedule and is not the MTP head", il);
    const int hc = m->hc, D = m->n_embd;
    const Q4Run r = {g, il, n, tap, ctx, names, !getenv("SLUICE_HC_UNFUSED")};
    if (g->q4_delay_iters > 0) { // tests only: the layer's kernels start late, so a CPU read that skipped its wait sees stale data
        sk_test_spin(reinterpret_cast<int *>(g->a.sh_g), g->q4_delay_iters); // a device-readable word of the activations
    }
    q4_hc_mix(r, l->hc_attn_norm, &l->hc_attn_down, &l->hc_attn_up, hc, a->res, a->mixed, a->inject, normed_in != 0, normed_in == 2);
    q4_prof_end(g, "hc_mix", "hc_mix.gate_mix");
    if (l->recurrent) {
        q4_deltanet(r, l, st, a->mixed, a->blk);
        q4_prof_end(g, "deltanet", "deltanet.ssm_out");
    } else {
        if (l->idx_k.t) q4_idx_keys(g, il, st, a->mixed, n, pos0); // the GPU kernels (no wait), or model_idx_prepare after a wait
        q4_attention(r, l, st, pos0, a->mixed, a->blk);
    }
    q4_tap(r, "blk_out", a->blk, n, D);
    // The FFN block on the rows that produce an output, as the CPU's last layer does (the attention above needed every row).
    float *res_f = a->res + (size_t)crop * (size_t)hc * (size_t)D;
    Q4Run rf = r;
    rf.n = n - crop;
    const int ffd = in_format(l->hc_ffn_down.t->type);
    bool ffn_normed = false, ffn_xn_res = false;
    if (r.fuse && !q4_tapped(r, "hc_combine") && !q4_tapped(r, "hc_norm")) {
        // the attention's combine and the FFN mixer's norm (and its quantization) in one kernel; the rows before the crop are combined only
        if (!r.tap && ffd == GPU_IN_Q8_0 && rf.n >= 64) {
            sk_hc_combine_norm_sc(l->hc_ffn_down.t->type, a->res, a->blk, a->inject, l->hc_ffn_norm, n, crop, hc, D, m->rms_eps, a->xq, a->xqd, a->hc_sc);
            ffn_xn_res = true;
        } else {
            sk_hc_combine_norm(ffd != GPU_IN_FLOAT ? l->hc_ffn_down.t->type : 0, a->res, a->blk, a->inject, a->xn, l->hc_ffn_norm, n, crop, hc, D, m->rms_eps, a->xq, a->xqd);
        }
        q4_prof_end(g, "hc_mix", "hc_mix.combine_norm");
        ffn_normed = true;
    } else {
        sk_hc_combine(a->res, a->blk, a->inject, n, hc, D);
        q4_prof_end(g, "hc_mix", "hc_mix.combine");
        q4_tap(r, "hc_combine", a->res, n, hc * D);
    }
    q4_hc_mix(rf, l->hc_ffn_norm, &l->hc_ffn_down, &l->hc_ffn_up, hc, res_f, a->mixed, a->inject, ffn_normed, ffn_xn_res);
    q4_prof_end(g, "hc_mix", "hc_mix.gate_mix");
    g->q4s.last_moe_rows = rf.n;
    q4_moe(rf, si, a->mixed, a->blk);
    q4_tap(rf, "blk_out", a->blk, rf.n, D);
    // tests only: the layer's LAST kernel starts late (the waits inside the layer have absorbed the spin at its start), so a CPU read of the residual that skipped its wait sees the layer's input
    if (g->q4_delay_iters > 0) sk_test_spin(reinterpret_cast<int *>(g->a.sh_g), g->q4_delay_iters);
    const bool steer_here = (si >= 0) && steer_layer_active(m->steer, il, m->steer_scale);
    if (next && !steer_here && r.fuse && !q4_tapped(r, "l_last") && !q4_tapped(r, "hc_norm")) {
        // across the layers: the combine and the next layer's attention norm (crop is 0 here: the layer is not the last)
        const int fnd = in_format(next->hc_attn_down.t->type);
        if (!r.tap && fnd == GPU_IN_Q8_0 && rf.n >= 64) {
            sk_hc_combine_norm_sc(next->hc_attn_down.t->type, res_f, a->blk, a->inject, next->hc_attn_norm, rf.n, 0, hc, D, m->rms_eps, a->xq, a->xqd, a->hc_sc);
            q4_prof_end(g, "hc_mix", "hc_mix.combine_norm");
            return 2;
        }
        sk_hc_combine_norm(fnd != GPU_IN_FLOAT ? next->hc_attn_down.t->type : 0, res_f, a->blk, a->inject, a->xn, next->hc_attn_norm, rf.n, 0, hc, D, m->rms_eps, a->xq, a->xqd);
        q4_prof_end(g, "hc_mix", "hc_mix.combine_norm");
        return 1;
    }
    sk_hc_combine(res_f, a->blk, a->inject, rf.n, hc, D);
    if (steer_here) {
        const size_t bytes = (size_t)m->n_layer * (size_t)D * sizeof(float);
        const size_t map_bytes = (bytes + 4095) & ~(size_t)4095;
        if (g->steer_src != m->steer) {
            if (!g->steer_dev) {
                g->steer_dev = static_cast<float *>(map_shared(map_bytes));
                g->steer_dev_bytes = map_bytes;
            }
            sk_wait();
            memcpy(g->steer_dev, steer_all_vecs(m->steer), bytes);
            g->steer_src = m->steer;
        }
        sk_steer_apply(g->steer_dev + (size_t)il * (size_t)D, steer_mode(m->steer), m->steer_scale, res_f, rf.n * hc, D);
    }
    q4_prof_end(g, "hc_mix", "hc_mix.combine");
    q4_tap(rf, "l_last", res_f, rf.n, hc * D);
    return 0;
}

void q4_layer(model *m, int il, const float *res_in, int n, int pos0, float *res_out, gpu_q4_tap_fn tap, void *ctx) {
    gpu *g = m->gpu;
    if (!g) die("gpu: no GPU backend for the qwen4exp layer");
    if (!m->hc) die("gpu: gpu_sycl_q4_layer is for qwen4exp");
    m->gpu_keep = 0; // the test hooks keep no rollback points (gpu_keep is the last decode's)
    if (n < 1 || n > m->n_ubatch) die("gpu: a qwen4exp layer batch of %d tokens (the ubatch is %d)", n, m->n_ubatch);
    int si = -1;
    for (int i = 0; i < m->n_sched; i++) if (m->sched[i].physical == il) si = i;
    if (si < 0) die("gpu: qwen4exp has no layer %d", il);
    Acts *a = &g->a;
    const size_t row = (size_t)m->hc * (size_t)m->n_embd;
    g->plast = now_sec();
    g->q4_pf_on = 0; // the single-layer test hook acquires one layer out of order: no read-ahead
    sk_wait();
    q4_idx_rope_prepare(g, n, pos0);
    g->q4_batch_n = n;
    memcpy(a->res, res_in, (size_t)n * row * sizeof(float));
    for (int t = 0; t < n; t++) model_rope_table(m, pos0 + t, a->rope + (size_t)t * (size_t)m->n_rot);
    q4_layer_run(g, il, si, n, pos0, 0, tap, nullptr, ctx); // no next layer: the layer's output is read back
    sk_wait();
    memcpy(res_out, a->res, (size_t)n * row * sizeof(float));
}

// The n-gram layer (Q4.10n). The rows of the batch were fetched and decoded on the E-cores (model_q4_ple_pre_batch, started when the forward began, or read ahead during the batch before: N1);
// here the CPU thread waits for them (the GPU keeps running what is enqueued; a batch whose rows came from the read-ahead has nothing to wait for here) and enqueues the layer's GPU part: the key and value products of the rows (the layer's BF16 matrices), the gate and the normalizations (sk_ple_gate), and the dilated
// convolution with its history, the silu and the addition into the residual (sk_ple_conv). Nothing waits for the device. The key lives in a->gate4 (the normalized rows replace it), the value in a->mixed
// and the gates in a->inject: the buffers of the layer's first mixer, which comes after. SLUICE_PLE_CPU=1 keeps the CPU's path (a comparison switch).
bool q4_ple_on_gpu(const model *m) { return m->ple_layer >= 0 && !getenv("SLUICE_PLE_CPU"); }

void q4_ple_gpu(gpu *g, int il, int n) {
    model *m = g->m;
    Acts *a = &g->a;
    layer *l = &m->layers[il];
    const int hc = m->hc, D = m->n_embd, ein = m->ple.n_heads * m->ple_row;
    m->t.ple += model_q4_ple_pre_wait(m); // the worker's hash and read seconds: overlapped work (the --stats "(n-gram reads)" line); the time blocked here is m->t.ple_wait ("(n-gram wait)")
    const int fk = in_format(l->ple_key.t->type), fv = in_format(l->ple_value.t->type);
    if (fk != fv) die("gpu: the n-gram key and value matrices take different input formats");
    if (l->ple_key.n_in != ein || l->ple_value.n_in != ein || l->ple_key.n_out != hc * D || l->ple_value.n_out != D) die("gpu: the n-gram matrices have shapes %dx%d and %dx%d", l->ple_key.n_out, l->ple_key.n_in, l->ple_value.n_out, l->ple_value.n_in);
    if (fk != GPU_IN_FLOAT) quant_fmt(fk, a->pemb, n, ein, a->xq, a->xqd);
    const In in = in_one(fk, a->pemb, a->xq, a->xqd);
    mm(&l->ple_key, in, a->gate4, n);
    mm(&l->ple_value, in, a->mixed, n);
    sk_ple_gate(a->gate4, a->res, a->mixed, l->ple_norm_key, l->ple_norm_query, l->ple_norm_conv, a->inject, a->gate4, n, hc, D, m->rms_eps);
    // Q4.9f: the history before the batch advances, as it was after each of the last m->gpu_keep tokens' predecessors (m->ple_snap, the CPU's layout; restored by ple_restore on a rollback)
    const int keep = m->gpu_keep;
    if (keep > n || (keep > 0 && !m->ple_snap)) die("gpu: %d rollback points of the n-gram history for a batch of %d tokens, snapshots %s", keep, n, m->ple_snap ? "allocated" : "not allocated");
    sk_ple_conv_snap(a->res, a->gate4, a->mixed, a->inject, m->ple_hist, l->ple_conv, n, hc, D, m->ple_conv_kernel, m->ple.ngram, m->ple_hist_len, m->ple_conv_type == T_BF16, m->ple_snap, keep);
}

// SLUICE_GPU_TIMING for qwen4exp (batches of Q4_TIMING_MIN tokens or more): one summary line, and with SLUICE_GPU_TIMING=2 the per-layer table of the handoffs. The handoff time includes the
// acquire's wait for queued reads; the cache's misses and hits and the prefetch wait are the deltas around the handoff of the layer's MoE block (the CPU's view: the batch is still running on the GPU).
void q4_print_timing(gpu *g, int n, int n_output) {
    const int L = g->m->n_sched < 128 ? g->m->n_sched : 128;
    double h = 0, pw = 0, pc = 0, mis = 0, hit = 0;
    for (int il = 0; il < L; il++) { h += g->q4_lay[il][0]; mis += g->q4_lay[il][1]; hit += g->q4_lay[il][2]; pw += g->q4_lay[il][3]; pc += g->q4_lay[il][4]; }
    fprintf(stderr, "gpu timing q4 n=%d outputs=%d: handoffs %.3f s (the acquire's waits for reads included), prefetch waits %.3f s (inside the handoffs), prefetch calls %.3f s, misses %.0f, hits %.0f, CPU indexer keys (model_idx_prepare, m->t.idx) %.3f s\n", n, n_output, h, pw, pc, mis, hit, g->m->t.idx - g->q4_idx0);
    if (g->timing >= 2) {
        fprintf(stderr, "gpu layers q4 n=%d (ms): layer handoff(incl. prefetch wait) prefetch-wait prefetch-call misses hits\n", n);
        for (int il = 0; il < L; il++)
            fprintf(stderr, "  %2d %8.2f %8.2f %8.2f %6.0f %6.0f\n", il, 1e3 * g->q4_lay[il][0], 1e3 * g->q4_lay[il][3], 1e3 * g->q4_lay[il][4], g->q4_lay[il][1], g->q4_lay[il][2]);
    }
    memset(g->q4_lay, 0, sizeof g->q4_lay);
}

static void q4_prof_clear(gpu *g) {
    g->np = 0;
    memset(g->ptime, 0, sizeof g->ptime);
    memset(g->pruns, 0, sizeof g->pruns);
    g->q4_prof = 0;
}

// SLUICE_GPU_PROFILE for qwen4exp (batches of Q4_TIMING_MIN tokens or more): one table after the batch, then the counters are reset. The last row is the wall time
// not in any stage (wall is from q4_run's entry to the last mark).
static void q4_prof_print(gpu *g, int pos0, int n, int n_output, double wall) {
    if (!g->q4_prof) return;
    g->q4_prof_batches++;
    double sum = 0;
    for (int i = 0; i < g->np; i++) sum += g->ptime[i];
    const double rest = wall - sum;
    fprintf(stderr, "gpu profile q4 batch %d: pos0=%d n=%d outputs=%d, wall %.3f s (steps run one at a time):\n", g->q4_prof_batches, pos0, n, n_output, wall);
    for (int i = 0; i < g->np; i++)
        fprintf(stderr, "  %-26s %9.3f s %5.1f%%  %6llu runs\n", g->pname[i], g->ptime[i], 100 * g->ptime[i] / wall, (unsigned long long)g->pruns[i]);
    fprintf(stderr, "  %-26s %9.3f s %5.1f%%  %6llu runs\n", "(not timed)", rest, 100 * rest / wall, 0ULL);
    q4_prof_clear(g);
}

// SLUICE_TEST_Q4_PROF_DECODE: the end of a call of n < Q4_TIMING_MIN tokens, after its output product and its final wait. The call's stages move from the shared counters into small_*, so a large
// batch's table and the exit printer of the shared counters never see them. A call of Q4_TIMING_MIN tokens or more has printed its table in q4_run (q4_prof is 0 here).
static void q4_prof_small_end(gpu *g, int n) {
    if (!g->q4_prof) return;
    q4_prof_mark(g, "output");
    for (int i = 0; i < g->np; i++) {
        int k = 0;
        while (k < g->small_np && g->small_name[k] != g->pname[i]) k++;
        if (k == g->small_np) { if (g->small_np == PROF_MAX_NAMES) die("gpu profile: too many step kinds"); g->small_name[g->small_np++] = g->pname[i]; }
        g->small_time[k] += g->ptime[i];
        g->small_runs[k] += g->pruns[i];
    }
    g->small_wall += g->plast - g->q4_prof_t0;
    g->small_calls++;
    g->small_tokens += (uint64_t)n;
    q4_prof_clear(g);
}

// The one table of the small calls (gpu_destroy). The wall time runs from the start of each call to its last mark.
static void q4_prof_small_print(const gpu *g) {
    if (!g->small_calls) return;
    const double wall = g->small_wall, tok = (double)g->small_tokens;
    double sum = 0;
    fprintf(stderr, "gpu profile q4 small calls (below %d tokens; the MTP head's passes are not counted; with drafting the tokens are the rows of the verify batches, rejected drafts included): %llu calls, %llu tokens, wall %.3f s, %.3f ms a token (steps run one at a time):\n", Q4_TIMING_MIN,
            (unsigned long long)g->small_calls, (unsigned long long)g->small_tokens, wall, 1e3 * wall / tok);
    for (int i = 0; i < g->small_np; i++) {
        sum += g->small_time[i];
        fprintf(stderr, "  %-26s %9.3f s %5.1f%%  %6llu runs %9.3f ms a token\n", g->small_name[i], g->small_time[i], 100 * g->small_time[i] / wall, (unsigned long long)g->small_runs[i], 1e3 * g->small_time[i] / tok);
    }
    fprintf(stderr, "  %-26s %9.3f s %5.1f%%  %6llu runs %9.3f ms a token\n", "(not timed)", wall - sum, 100 * (wall - sum) / wall, 0ULL, 1e3 * (wall - sum) / tok);
}

// The expert read-ahead of one qwen4exp batch (Q4.10e): the setup of the qwen35moe decode loop (gpu_sycl_decode, "The per-layer quota is for batches that read ahead"), copied and not shared so that the qwen35moe
// loop stays as it was. A batch reads ahead when the switch is not set (SLUICE_SYCL_NO_PREFETCH=1: nothing below runs, the path is the one before Q4.10e) and it has g->q4_pf_min tokens or more: the
// cache policy (depth, quota) of its caches is chosen, the per-layer quota is switched on for it and off for every other batch (a decode after the prompt goes back to the plain rules), the ordering key is
// rebuilt and installed, and the reads of the first layers are queued; q4_moe queues the later ones after each layer's kernels.
void q4_prefetch_setup(gpu *g, int n, int n_output) {
    model *m = g->m;
    g->q4_pf_on = 0;
    if (g->no_prefetch) return;
    const bool reads_ahead = n >= g->q4_pf_min;
    cache_policy(m);
    for (int ic = 0; ic < m->n_caches; ic++) ec_set_quota(m->caches[ic], reads_ahead && g->cache_quota[ic]);
    if (!reads_ahead) return;
    const int L = m->n_layer, NS = m->n_sched;
    for (size_t i = 0; i < (size_t)L * (size_t)m->n_expert; i++) g->key[i] = sk_order_key(m->expert_counts[i], g->heat[i]);
    for (int il = 0; il < L; il++) ec_set_key(m->caches[m->layer_cache[il]], m->layer_local[il], &g->key[(size_t)il * (size_t)m->n_expert]);
    for (int ic = 0; ic < m->n_caches; ic++) ec_expect_next(m->caches[ic], 0); // the pass starts at local layer 0 of every cache
    memset(g->issued, 0, (size_t)NS);
    g->pf0_seq = g->wait0_seq = 0;
    g->q4_pf_on = 1;
    g->q4_pf_n = n;
    g->q4_pf_nout = n_output;
    gpu_prefetch_pump(m, -1, n, n_output);
}

// The whole forward (model_q4_forward on the GPU): see gpu_sycl_test.h.
// The qwen4exp forward of a batch up to the head mixer: a->hout [n_output][D] (enqueued; the caller waits). Shared by the test hook (gpu_sycl_q4_forward) and the normal decode (q4_decode).
void q4_run(model *m, const int *tokens, int n, int n_output, int pos0, gpu_q4_tap_fn tap, const char *names, void *ctx) {
    gpu *g = m->gpu;
    Acts *a = &g->a;
    const int hc = m->hc, D = m->n_embd;
    const size_t row = (size_t)hc * (size_t)D;
    g->plast = now_sec();
    g->q4_prof = g->profile && (n >= Q4_TIMING_MIN || g->prof_small);
    const double q4_t0 = g->q4_prof_t0 = g->plast;
    g->q4s = {};
    g->q4_delay_iters = getenv("SLUICE_TEST_Q4_DELAY_ITERS") ? atoi(getenv("SLUICE_TEST_Q4_DELAY_ITERS")) : 0;
    g->q4_batch_n = n;
    sk_batch_n = n, sk_batch_keep = m->gpu_keep, sk_batch_pos = pos0;
    g->q4_idx0 = m->t.idx;
    sk_wait(); // nothing of an earlier batch is pending; the CPU writes the residual next
    if (g->slow_diag && n >= Q4_TIMING_MIN) { g->diag_t0 = now_sec(); memset(g->diag_enq, 0, sizeof g->diag_enq); memset(g->diag_done, 0, sizeof g->diag_done); g->diag_enq_end = 0; }
    q4_idx_rope_prepare(g, n, pos0); // the indexer's pooling kernels read these rope rows; no kernel runs now, so the host may write them
    for (int t = 0; t < n; t++) {
        m->kv_tokens[pos0 + t] = tokens[t];
        model_rope_table(m, pos0 + t, a->rope + (size_t)t * (size_t)m->n_rot);
    }
    q4_prefetch_setup(g, n, n_output);
    if (q4_ple_on_gpu(m)) { // the n-gram rows on the E-cores while the embedding and layer 0 run, or (N1) taken from the read-ahead that ran during the batch before
        float *rows = model_q4_ple_pre_batch(m, tokens, n, pos0, a->pemb, a->pemb2);
        if (rows == a->pemb2) std::swap(a->pemb, a->pemb2); // the kernels of q4_ple_gpu read a->pemb; the next ahead job writes a->pemb2
    }
    // the embedding rows (CPU decode, as the decode loop does), repeated on the streams
    if (gguf_is_xe2(m->embd_type))
        for (int t = 0; t < n; t++) model_read_embed_row(m, tokens[t], a->cur + (size_t)t * (size_t)D);
    else
        gpu_sycl_embed(m->embd_type, m->embd_fd, m->embd_off, m->embd_row, tokens, n, D, a->cur);
    for (int t = 0; t < n; t++)
        for (int s = 0; s < hc; s++) memcpy(a->res + (size_t)t * row + (size_t)s * (size_t)D, a->cur + (size_t)t * (size_t)D, (size_t)D * sizeof(float));
    q4_prof_mark(g, "batch_setup");
    int normed = 0; // 0 not normed, 1 normed in a->xn, 2 normed in a->res + a->hc_sc
    for (int si = 0; si < m->n_sched; si++) {
        const int il = m->sched[si].physical;
        const bool last = si == m->n_sched - 1;
        if (il == m->ple_layer) {
            if (q4_ple_on_gpu(m)) {
                q4_ple_gpu(g, il, n);
                if (tap && q4_wanted(names, "ple_out")) {
                    sk_wait();
                    tap(ctx, "ple_out", il, a->res, n, hc * D);
                }
            } else {
                // The n-gram layer on the CPU (SLUICE_PLE_CPU=1: model_q4_ple_op, its input is the residual in shared memory).
                // WAIT for the GPU: the residual the previous layer wrote must be complete before the CPU reads it, and the CPU's additions must be complete before the next kernel is enqueued
                // (they are: the CPU returns before the enqueue, host stores to the shared region are visible to a kernel enqueued afterwards).
                sk_wait();
                g->q4s.ple_waits++;
                model_q4_ple_op(m, il, a->res, n, pos0, m->gpu_keep);
                if (tap && q4_wanted(names, "ple_out")) tap(ctx, "ple_out", il, a->res, n, hc * D);
            }
            q4_prof_mark(g, "ple");
        }
        // the next layer's norm joins this layer's last combine only where nothing reads or changes the residual in between: not before the n-gram layer (it adds into the residual first), not with
        // --dump-layers (the host reads the residual), not before the head mixer (it reads the output rows only)
        const bool join = !last && m->sched[si + 1].physical != m->ple_layer && !m->dbg_layer;
        normed = q4_layer_run(g, il, si, n, pos0, last ? n - n_output : 0, tap, names, ctx, normed, join ? &m->layers[m->sched[si + 1].physical] : nullptr);
        if (m->dbg_layer) { // --dump-layers: the layer's output rows, as the CPU forward writes them (the GPU is waited for first)
            sk_wait();
            const int crop = last ? n - n_output : 0;
            fwrite(a->res + (size_t)crop * row, 4, (size_t)(n - crop) * row, m->dbg_layer);
        }
        if (g->slow_diag && n >= Q4_TIMING_MIN && si < 128) {
            g->diag_enq[si] = now_sec() - g->diag_t0;
            if (g->slow_diag >= 2) { sk_wait(); g->diag_done[si] = now_sec() - g->diag_t0; }
        }
        if (m->tick) m->tick(m->tick_ctx);
    }
    // The head mixer is the output norm, on the output rows.
    const Q4Run rh = {g, -1, n_output, tap, ctx, names, !getenv("SLUICE_HC_UNFUSED")};
    q4_hc_mix(rh, m->out_hc_norm, &m->out_hc_down, &m->out_hc_up, 0, a->res + (size_t)(n - n_output) * row, a->hout, nullptr);
    q4_prof_mark(g, "head_mix");
    const double q4_wall = g->plast - q4_t0;
    q4_tap(rh, "head_h", a->hout, n_output, D);
    if (g->slow_diag && n >= Q4_TIMING_MIN) g->diag_enq_end = now_sec() - g->diag_t0;
    if (g->timing && n >= Q4_TIMING_MIN) q4_print_timing(g, n, n_output);
    if (n >= Q4_TIMING_MIN) q4_prof_print(g, pos0, n, n_output, q4_wall); // a smaller profiled call ends in q4_prof_small_end, after its output product
}

// SLUICE_SLOW_DIAG (Q4.10s): called after the batch's final wait. One line: the host time at which everything was enqueued, the time at which the GPU was done, the host's wait for it; with =2 the
// per-layer times (ms since the batch started: enqueue end, GPU done).
void q4_diag_end(gpu *g, int n) {
    if (!g->slow_diag || n < Q4_TIMING_MIN) return;
    const double done = now_sec() - g->diag_t0;
    struct timespec wall;
    clock_gettime(CLOCK_REALTIME, &wall); // the wall clock at the end of the batch, to line the batch up with the external sampler's samples (docs/roadmap/epic-evidence/Q4/10s/sampler.py)
    fprintf(stderr, "slowdiag n=%d: all enqueued at %.1f ms, GPU done at %.1f ms (the host waited %.1f ms for the GPU after enqueueing), mode %d, end at epoch %.3f\n", n, 1e3 * g->diag_enq_end, 1e3 * done, 1e3 * (done - g->diag_enq_end), g->slow_diag, (double)wall.tv_sec + 1e-9 * (double)wall.tv_nsec);
    sk_bf16_own_scratch os;
    sk_bf16_own_scratch_info(&os);
    if (os.reserved) // KO-BF16-TUNE F1: the own BF16 kernels' blocks (reserved at creation unless SLUICE_BF16_OWN=0, KO-BF16-SWITCH W1)
        fprintf(stderr, "slowdiag own bf16 scratch: reserved %zu + %zu bytes, held %zu bytes, %ld allocations, %ld frees\n", os.pack_reserved, os.part_reserved, os.pack_held + os.part_held, os.allocs, os.frees);
    if (g->slow_diag >= 2) {
        const int L = g->m->n_sched < 128 ? g->m->n_sched : 128;
        double prev = 0;
        for (int si = 0; si < L; si++) {
            fprintf(stderr, "  slowdiag layer %2d enqueued %8.1f done %8.1f layer ms %7.1f\n", si, 1e3 * g->diag_enq[si], 1e3 * g->diag_done[si], 1e3 * (g->diag_done[si] - prev));
            prev = g->diag_done[si];
        }
    }
}

int q4_forward(model *m, const int *tokens, int n, int n_output, int pos0, float *logits, gpu_q4_tap_fn tap, const char *names, void *ctx, char *why, size_t cap) {
    gpu *g = m->gpu;
    if (!g) die("gpu: no GPU backend for the qwen4exp forward");
    if (!m->hc) die("gpu: gpu_sycl_q4_forward is for qwen4exp");
    m->gpu_keep = 0; // the test hooks keep no rollback points (gpu_keep is the last decode's)
    if (q4_over_budget(m, pos0, n, why, cap)) return -1; // before anything is touched
    if (n < 1 || n > m->n_ubatch || n_output < 1 || n_output > n || pos0 + n > m->n_ctx) die("gpu: a qwen4exp batch of %d tokens (%d outputs) at %d (ubatch %d, context %d)", n, n_output, pos0, m->n_ubatch, m->n_ctx);
    const int V = m->n_vocab, D = m->n_embd;
    Acts *a = &g->a;
    q4_run(m, tokens, n, n_output, pos0, tap, names, ctx);
    // the output matrix, 8 rows at a time (the logits buffer's size)
    if (logits) {
        const int fmt = in_format(m->output.t->type);
        for (int c0 = 0; c0 < n_output; c0 += GPU_LOGIT_ROWS) {
            const int k = std::min(GPU_LOGIT_ROWS, n_output - c0);
            if (fmt != GPU_IN_FLOAT) quant_fmt(fmt, a->hout + (size_t)c0 * (size_t)D, k, D, a->qh, a->qhd);
            mm(&m->output, in_one(fmt, a->hout + (size_t)c0 * (size_t)D, a->qh, a->qhd), a->logits, k);
            if (g->lora) gpu_lora_apply(g, m->output.t->name, a->hout + (size_t)c0 * (size_t)D, a->logits, k);
            sk_wait();
            memcpy(logits + (size_t)c0 * (size_t)V, a->logits, (size_t)k * (size_t)V * sizeof(float));
        }
    }
    sk_wait();
    q4_prof_small_end(g, n);
    q4_diag_end(g, n);
    m->n_past = pos0 + n;
    m->n_kv_valid = m->n_past;
    return 0;
}

// The normal decode of qwen4exp (gpu_decode_rows): the batch through q4_run, the output matrix on the GPU for up to GPU_LOGIT_ROWS rows (read by model_row_logits from the logits buffer), the CPU's
// output matrix on m->h for more. With SLUICE_GPU_SPARSE=0 a context beyond the dense attention's reach dies with its message: an internal invariant, because a prompt past it is refused and every turn loop
// (main.c, chat.c, bridge/engine_real.c) stops at model_context_reach, so no request gets here with such a batch.
void q4_decode(model *m, const int *tokens, int n, int n_output) {
    gpu *g = m->gpu;
    Acts *a = &g->a;
    const int D = m->n_embd, pos0 = m->n_past;
    char why[300];
    if (q4_over_budget(m, pos0, n, why, sizeof why)) die("%s", why);
    if (m->gpu_keep > 0 && n >= SK_MM_MIN_N) die("gpu: a decode with rollback points of %d tokens (batch invariance needs fewer than %d)", n, SK_MM_MIN_N);
    if (n < 1 || n > m->n_ubatch || n_output < 1 || n_output > n || pos0 + n > m->n_ctx) die("gpu: a qwen4exp batch of %d tokens (%d outputs) at %d (ubatch %d, context %d)", n, n_output, pos0, m->n_ubatch, m->n_ctx);
    const double t0 = now_sec();
    m->n_kept = 0;
    m->n_h = 0;
    m->gpu_logits = 0;
    q4_run(m, tokens, n, n_output, pos0, nullptr, nullptr, nullptr);
    if (n_output <= GPU_LOGIT_ROWS) {
        const int fmt = in_format(m->output.t->type);
        if (fmt != GPU_IN_FLOAT) quant_fmt(fmt, a->hout, n_output, D, a->qh, a->qhd);
        mm(&m->output, in_one(fmt, a->hout, a->qh, a->qhd), a->logits, n_output);
        if (g->lora) gpu_lora_apply(g, m->output.t->name, a->hout, a->logits, n_output);
        m->gpu_logits = n_output;
    }
    sk_wait();
    q4_prof_small_end(g, n);
    q4_diag_end(g, n);
    m->h = a->hout;
    m->n_h = n_output;
    // the draft head reads the streams before the head mixer (model_row_h: m->hid, h_width = hc * D wide): the residual of the output rows, which the GPU left in a->res (valid until the next decode)
    m->hid = a->res + (size_t)(n - n_output) * (size_t)m->hc * (size_t)D;
    m->n_past = pos0 + n;
    m->n_kv_valid = m->n_past;
    m->t.gpu += now_sec() - t0;
}


#include "gpu_q4_mtp.inc" // Q4.9f-c-draft hook C4: the MTP head on the GPU (q4_mtp_gpu)
#include "gpu_nemochonk.inc" // NemoChonk forward pass and companion MTP head on the GPU

// qwen35moe: batches under this many tokens do not prefetch: measured (docs/history/2026-11-gpu/results.md, Phase 10 Step 2). qwen4exp has its own threshold, g->q4_pf_min (below).
#define PREFETCH_MIN_TOKENS 1024

// qwen4exp's default threshold (Q4.10e; SLUICE_Q4_PREFETCH_MIN overrides it). Batches under it read only the experts the router picks (the acquire's misses); decode batches (one token) are always under it.
#define Q4_PREFETCH_MIN_DEFAULT PREFETCH_MIN_TOKENS

// Upper bound of the layers read ahead of the one being handed off (measured, docs/history/2026-11-sycl/results.md 'SYCL Y5a'); SLUICE_PREFETCH_AHEAD overrides it.
#define PREFETCH_AHEAD 3

// Read-ahead policy of one cache, from its size (slots / experts per layer = how many layers' worth it holds): see cache_policy.
void gpu_prefetch_layer(model *m, int sj, int tokens);

// Queues the reads of layer j's experts and returns (the reads run while the GPU computes; the handoff of layer j waits for them), for a batch of `tokens` rows of at least the path's threshold
// (PREFETCH_MIN_TOKENS, or g->q4_pf_min for qwen4exp); both paths use it (Q4.10e): candidates
// are all of the layer's experts, highest key first (the persistent expert counts, then this session's token counts: g->key), ties by id. A cache with depth 0 uses ec_prefetch, the Y4 pattern (one layer ahead, the
// previous run's unused slots dropped), the others ec_prefetch_ahead.
void gpu_prefetch_layer(model *m, int sj, int tokens) { // sj: a position of the schedule; the keys are those of its physical layer
    const int j = m->sched[sj].physical;
    if (m->gpu->no_prefetch) return; // SLUICE_SYCL_NO_PREFETCH=1
    if (tokens < (m->hc ? m->gpu->q4_pf_min : PREFETCH_MIN_TOKENS)) return; // qwen4exp: its own threshold (Q4.10e)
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
    if (ic < 0) return;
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
        const int ic = m->visit_cache[sj];
        if (ic < 0) continue;
        const int d = g->cache_depth[ic];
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
    if (g->lp) { // the sparse path's scratch is shared memory like the activations, locked when it is made
        *act_alloc += lp_scratch_bytes(g->lp);
        *act_touched += lp_scratch_bytes(g->lp);
    }
    if (g->nc_dsa) {
        *act_alloc += g->nc_dsa_bytes;
        *act_touched += mem_touched(g->nc_dsa, g->nc_dsa_bytes);
    }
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
    size_t off[96];
    return act_layout(m, fs, off);
}

void gpu_sycl_q4_idx_keys(model *m, int il, const float *x, int n, int pos0) {
    try {
        gpu *g = m->gpu;
        if (!g || !m->hc) die("gpu: gpu_sycl_q4_idx_keys is for qwen4exp");
        if (n < 1 || n > m->n_ubatch || pos0 < 0 || pos0 + n > m->n_ctx) die("gpu: a key batch of %d rows at %d (ubatch %d, context %d)", n, pos0, m->n_ubatch, m->n_ctx);
        int si = -1;
        for (int i = 0; i < m->n_sched; i++) if (m->sched[i].physical == il) si = i;
        if (si < 0 || !m->layers[il].idx_k.t) die("gpu: layer %d has no indexer", il);
        sk_wait();
        q4_idx_rope_prepare(g, n, pos0);
        memcpy(g->a.mixed, x, (size_t)n * (size_t)m->n_embd * sizeof(float));
        q4_idx_keys(g, il, &m->slots[m->sched[si].slot], g->a.mixed, n, pos0);
        sk_wait();
    } catch (const sycl::exception &e) {
        sk_fail(e.what(), "");
    }
}

const char *gpu_sycl_lp_refusal(const model *m) {
    const long need = (long)m->idx_heads * (long)m->idx_dim, have = act_big_width(m);
    if (need <= have) return NULL;
    static char why[256];
    snprintf(why, sizeof why, "the sparse path writes %ld indexer query values a token into an activation buffer of %ld (the sparse path of a context past the dense reach; SLUICE_GPU_SPARSE=0 turns it off)", need, have);
    return why;
}

void gpu_sycl_q4_ple(model *m, int il, float *res, int n, int pos0) {
    try {
        gpu *g = m->gpu;
        if (!m->hc || m->ple_layer != il) die("gpu: gpu_sycl_q4_ple is for the n-gram layer of qwen4exp");
        m->gpu_keep = 0; // the test hooks keep no rollback points (gpu_keep is the last decode's)
        if (n < 1 || n > m->n_ubatch) die("gpu: an n-gram batch of %d tokens (the ubatch is %d)", n, m->n_ubatch);
        Acts *a = &g->a;
        sk_wait();
        memcpy(a->res, res, (size_t)n * (size_t)m->hc * (size_t)m->n_embd * sizeof(float));
        model_q4_ple_pre_start(m, n, pos0, a->pemb);
        q4_ple_gpu(g, il, n);
        sk_wait();
        memcpy(res, a->res, (size_t)n * (size_t)m->hc * (size_t)m->n_embd * sizeof(float));
    } catch (const sycl::exception &e) {
        sk_fail(e.what(), "");
    }
}

void gpu_sycl_q4_layer(model *m, int il, const float *res_in, int n, int pos0, float *res_out, gpu_q4_tap_fn tap, void *ctx) {
    try {
        q4_layer(m, il, res_in, n, pos0, res_out, tap, ctx);
    } catch (const sycl::exception &e) {
        sk_fail(e.what(), "");
    }
}
int gpu_sycl_q4_forward(model *m, const int *tokens, int n, int n_output, int pos0, float *logits, gpu_q4_tap_fn tap, const char *names, void *ctx, char *why, size_t cap) {
    try {
        return q4_forward(m, tokens, n, n_output, pos0, logits, tap, names, ctx, why, cap);
    } catch (const sycl::exception &e) {
        sk_fail(e.what(), "");
    }
}
gpu_q4_stats gpu_sycl_q4_stats(const model *m) { return m->gpu ? m->gpu->q4s : gpu_q4_stats{}; }
int gpu_sycl_type_ok(uint32_t weight_type) { return type_ok(weight_type); }
const char *gpu_sycl_expert_refusal(uint32_t g, uint32_t u, uint32_t d) { return expert_refusal(g, u, d); }
int gpu_sycl_input_format(uint32_t weight_type) { return in_format(weight_type); }

int gpu_sycl_dense(uint32_t type, const void *w, size_t row_bytes, int n_in, int n_out, const float *x, int n, float *y, int8_t *q_copy, float *d_copy) {
    try {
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
    } catch (const sycl::exception &e) {
        sk_fail(e.what(), "");
    }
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

static std::atomic<int> g_gpu_live{0}; // live gpu backends sharing sk_mm / sk_attn global scratch

static gpu *create_impl(model *m);
extern "C" int gpu_backend_present(void) { return 1; }

gpu *gpu_create(model *m) {
    try {
        return create_impl(m);
    } catch (const sycl::exception &e) {
        sk_fail(e.what(), "");
    }
}

// KO-BF16-TUNE F1: with the own BF16 kernels on at creation (the default since KO-BF16-SWITCH W1; SLUICE_BF16_OWN=0 turns them off), their two device blocks (kernels_bf16.cpp) are reserved here at the largest request this backend can make, and are then
// allocated once at the first own product and never replaced (a request above dies there). The rule: every matrix the backend multiplies, at the largest n of its calls; a new matrix needs its
// line here. Every product of tokens has n <= n_ubatch and pos0 + n <= n_ctx (decode_rows, q4_forward, q4_decode, the n-gram and indexer hooks), so n <= nb; eh_proj takes hc rows a token and
// runs on the GPU only with the GPU head (q4_mtp_gpu); the output matrix (at most GPU_LOGIT_ROWS rows) and the head's mixers (one row) never reach the own path, and are counted at nb anyway
// (harmless: nothing is allocated before an own product). Both sizes grow with n, so the bound at the largest n is the largest request.
static void own_bf16_reserve(const model *m) {
    const int nb = std::min(m->n_ubatch, m->n_ctx);
    size_t pack = 0, part = 0;
    auto take = [&](const matrix &w, long long n_ll) { // what sk_mm sends to the own path: BF16, 8 rows or more, 64 inputs or more
        const int n = (int)std::min<long long>(n_ll, INT_MAX); // no product has more rows than an int (q4_mtp_gpu counts eh_proj's rows in an int)
        if (!w.t || w.t->type != T_BF16 || w.n_out < 8 || n < SK_MM_MIN_N) return;
        pack = std::max(pack, sk_bf16_own_pack_bytes(w.n_in, n));
        part = std::max(part, sk_bf16_own_part_bytes(w.n_out, w.n_in, n));
    };
    auto take_layer = [&](const layer &l, int n) { // every matrix field of layer (model_impl.h)
        for (const matrix *w : {&l.hc_attn_down, &l.hc_attn_up, &l.hc_ffn_down, &l.hc_ffn_up, &l.ple_key, &l.ple_value, &l.idx_q, &l.idx_k, &l.idx_proj, &l.wqkv, &l.wqkv_gate, &l.ssm_beta, &l.ssm_alpha,
                                &l.ssm_out, &l.wq, &l.wk, &l.wv, &l.wo, &l.ffn_up, &l.ffn_down, &l.ffn_latent_down, &l.ffn_latent_up, &l.gate_inp, &l.gate_shexp, &l.up_shexp, &l.down_shexp, &l.gate_inp_shexp})
            take(*w, n);
    };
    for (int il = 0; il < m->n_layer; il++) take_layer(m->layers[il], nb);
    take(m->output, nb);
    take(m->out_hc_down, nb);
    take(m->out_hc_up, nb);
    if (m->nc.enabled && m->mtp && nc_mtp_gpu_usable(m)) {
        take_layer(m->layers[m->head], nb);
        take(m->eh_proj, nb);
    } else if (m->hc && m->mtp && mtp_gpu_usable(m)) {
        take_layer(m->layers[m->head], nb);
        take(m->mtp_hc_down, nb);
        take(m->mtp_hc_up, nb);
        take(m->eh_proj, (long long)m->hc * nb);
    }
    sk_bf16_own_reserve(pack, part);
    fprintf(stderr, "gpu         own BF16 kernels: %zu + %zu bytes of device scratch (packed inputs + split-K partials) reserved for batches of up to %d tokens, allocated at the first own product\n", pack, part, nb);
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
        if (m->nc.enabled) {
            if (l->recurrent) {
                check_matrix(&l->wq, "attn_q"); check_matrix(&l->wk, "attn_k"); check_matrix(&l->wv, "attn_v");
                check_matrix(&l->ssm_out, "ssm_out"); check_matrix(&l->wqkv_gate, "attn_gate");
                check_matrix(&l->ssm_alpha, "ssm_alpha"); check_matrix(&l->ssm_beta, "ssm_beta");
            } else {
                check_matrix(&l->wq, "attn_q"); check_matrix(&l->wk, "attn_k"); check_matrix(&l->wv, "attn_v"); check_matrix(&l->wo, "attn_output");
                check_matrix(&l->idx_q, "indexer q"); check_matrix(&l->idx_k, "indexer k"); check_matrix(&l->idx_proj, "indexer proj");
            }
            if (l->nc_has_ffn) {
                if (l->nc_is_moe) {
                    check_matrix(&l->gate_inp, "router");
                    check_matrix(&l->ffn_latent_down, "ffn_latent_down"); check_matrix(&l->ffn_latent_up, "ffn_latent_up");
                    check_matrix(&l->up_shexp, "shared expert up"); check_matrix(&l->down_shexp, "shared expert down");
                    if (l->up_shexp.n_out > FS) FS = l->up_shexp.n_out;
                    if (const char *why = expert_refusal(UINT32_MAX, l->type_up, l->type_down))
                        die("--gpu: layer %d: %s (up %u, down %u; use --cpu)", il, why, l->type_up, l->type_down);
                } else {
                    check_matrix(&l->ffn_up, "ffn_up"); check_matrix(&l->ffn_down, "ffn_down");
                    if (l->ffn_up.n_out > FS) FS = l->ffn_up.n_out;
                }
            }
            continue;
        }
        // the low-bit expert types have no dense kernel (type_ok), only the routed ones: expert_refusal below is their gate
        if (!lowiq_type(l->type_gate)) check_type(l->type_gate, "expert gate");
        if (!lowiq_type(l->type_up)) check_type(l->type_up, "expert up");
        if (!lowiq_type(l->type_down)) check_type(l->type_down, "expert down");
        check_type(l->gate_inp.t->type, "router");
        check_type(l->gate_inp_shexp.t->type, "shared expert gate");
        check_matrix(&l->wqkv, "attn_qkv"); check_matrix(&l->wqkv_gate, "attn_gate"); check_matrix(&l->ssm_alpha, "ssm_alpha"); check_matrix(&l->ssm_beta, "ssm_beta");
        check_matrix(&l->ssm_out, "ssm_out"); check_matrix(&l->wq, "attn_q"); check_matrix(&l->wk, "attn_k"); check_matrix(&l->wv, "attn_v"); check_matrix(&l->wo, "attn_output");
        check_matrix(&l->gate_shexp, "shared expert gate projection"); check_matrix(&l->up_shexp, "shared expert up"); check_matrix(&l->down_shexp, "shared expert down");
        if (l->up_shexp.n_out > FS) FS = l->up_shexp.n_out;
        if (const char *why = expert_refusal(l->type_gate, l->type_up, l->type_down)) die("--gpu: layer %d: %s (gate %u, up %u, down %u; use --cpu)", il, why, l->type_gate, l->type_up, l->type_down);
        if (l->gate_inp.t->type != T_F32 || l->gate_inp_shexp.t->type != T_F32) die("--gpu: layer %d router weights are not F32", il);
    }
    // Planar IQ3_S gate/up slots (Y5f): repacked once after each NVMe read by the cache's hook, read by the planar kernels. Not when the CPU may decode with the same slots.
    g->planar = (char *)xcalloc((size_t)m->n_load, 1); // one entry more than the layers where there is an MTP head (its index is n_layer): the head's experts are resident, never repacked, so 0
    {
        const char *pe = getenv("SLUICE_SYCL_PLANAR");
        int on = (pe ? atoi(pe) != 0 : 1) && !m->nc.enabled;
        if (on && !model_gpu_always(m)) {
            on = 0;
            fprintf(stderr, "note: --dump-attn decodes on the CPU: IQ3_S expert slots stay in the GGUF layout\n");
        }
        g->repack = (RepackCtx *)xcalloc((size_t)m->n_caches, sizeof *g->repack);
        std::vector<std::vector<char>> loc((size_t)m->n_caches);
        for (int il = 0; il < m->n_layer; il++) {
            if (m->layer_cache[il] < 0) continue;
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
    size_t off[96];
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
    if (m->hc) {
        P(res, float); P(xn, float); P(rows, float); P(lo, float); P(gate4, float); P(mixed, float); P(inject, float); P(blk, float);
        P(xq, int8_t); P(xqd, float); P(lq, int8_t); P(lqd, float); P(hc_sc, float); P(pemb, float); P(pemb2, float); P(idxrope, float);
        if (m->mtp) { P(mtp_cat, float); P(mtp_q, int8_t); P(mtp_qd, float); P(mtp_hout, float); P(mtp_logits, float); } // Q4.9f-c-draft hook C1
    }
    if (m->nc.enabled) {
        P(res, float); P(mixed, float); P(blk, float);
        P(nc_ik, float); P(nc_iq, float); P(nc_iw, float); P(nc_xln, float); P(nc_lat_in, float); P(nc_lat_out, float); P(nc_routed, float);
        if (m->mtp) { P(mtp_cat, float); P(mtp_q, int8_t); P(mtp_qd, float); P(mtp_logits, float); }
    }
    P(tab_gate, const void *); P(tab_up, const void *); P(tab_down, const void *);
    P(tiles, uint32_t); P(mem_tok, uint32_t); P(mem_row, uint32_t);
#undef P
    g->a = o;
    const char *hm = getenv("SLUICE_SYCL_HANDOFF");
    g->drain = hm && !strcmp(hm, "drain");
    g->no_prefetch = getenv("SLUICE_SYCL_NO_PREFETCH") != NULL;
    g->generic_experts = getenv("SLUICE_GENERIC_EXPERTS") && atoi(getenv("SLUICE_GENERIC_EXPERTS")) != 0; // Q4.10k-b-draft: default off
    g->q4_pf_min = Q4_PREFETCH_MIN_DEFAULT;
    if (m->hc && !m->nc.enabled && getenv("SLUICE_Q4_PREFETCH_MIN")) {
        // refused, not clamped: a threshold under 2 would make every decode batch (one token) read ahead and switch the quota on
        const char *v = getenv("SLUICE_Q4_PREFETCH_MIN");
        char *end = NULL;
        errno = 0;
        const long x = strtol(v, &end, 10);
        if (!*v || *end || errno == ERANGE || x < 2 || x > INT_MAX) die("SLUICE_Q4_PREFETCH_MIN='%s': the smallest batch that reads experts ahead must be a whole number of tokens from 2 to %d", v, INT_MAX);
        g->q4_pf_min = (int)x;
    }
    g->ahead = getenv("SLUICE_PREFETCH_AHEAD") ? atoi(getenv("SLUICE_PREFETCH_AHEAD")) : PREFETCH_AHEAD;
    if (g->ahead < 0) g->ahead = 0;
    g->issued = (char *)xcalloc((size_t)m->n_sched, 1);
    g->quota_env = getenv("SLUICE_SYCL_QUOTA") ? atoi(getenv("SLUICE_SYCL_QUOTA")) : -1;
    g->classic_below = getenv("SLUICE_SYCL_CLASSIC_BELOW") ? atof(getenv("SLUICE_SYCL_CLASSIC_BELOW")) : 0;
    g->timing = getenv("SLUICE_GPU_TIMING") ? atoi(getenv("SLUICE_GPU_TIMING")) : 0;
    g->slow_diag = getenv("SLUICE_SLOW_DIAG") ? atoi(getenv("SLUICE_SLOW_DIAG")) : 0;
    g->profile = getenv("SLUICE_GPU_PROFILE") && atoi(getenv("SLUICE_GPU_PROFILE"));
    g->prof_parts = g->profile && strcmp(getenv("SLUICE_GPU_PROFILE"), "2") == 0;
    if (g->profile) sk_lp_stage_hook(q4_stage_hook, g);
    g->prof_small = g->profile && getenv("SLUICE_TEST_Q4_PROF_DECODE") && atoi(getenv("SLUICE_TEST_Q4_PROF_DECODE"));
    {
        g->lp_on = model_gpu_sparse(m) != 0; // LP-B3: on by default for a context past the dense reach; SLUICE_GPU_SPARSE=0 / 1 turn it off / force it on
        if (g->lp_on) {
            if (const char *why = gpu_sycl_lp_refusal(m)) die("--gpu: %s", why);
            for (int il = 0; il < m->n_layer; il++) check_matrix(&m->layers[il].idx_q, "indexer query projection");
            const char *mb = getenv("SLUICE_LP_SCORE_MB"), *ck = getenv("SLUICE_LP_CHUNK");
            const size_t budget = (size_t)(mb ? atoi(mb) : 32) << 20;
            const int cap = ck ? atoi(ck) : 1024;
            if (budget < 4096 || cap < 1) die("SLUICE_LP_SCORE_MB / SLUICE_LP_CHUNK must be positive");
            g->lp = lp_scratch_new(m->idx_top_blocks, m->idx_compress, m->n_ctx / m->idx_compress + 1, budget, cap, map_shared, unmap_shared, m->n_head_kv);
            if (getenv("SLUICE_TEST_DUMP_IDX")) g->lp_dump_idx = fopen(getenv("SLUICE_TEST_DUMP_IDX"), "wb");
            if (getenv("SLUICE_TEST_DUMP_IDX_SCORES")) g->lp_dump_scores = fopen(getenv("SLUICE_TEST_DUMP_IDX_SCORES"), "wb");
            fprintf(stderr, "gpu         sparse attention on the device (a context past %d tokens): selection and list-attention scratch %.1f MiB, %d tokens a chunk at most\n", (int)(m->idx_compress * m->idx_top_blocks + m->idx_compress - 1), (double)lp_scratch_bytes(g->lp) / (1 << 20), cap);
        }
    }
    if (m->nc.enabled) {
        const int top_k = m->nc.idx_top_k > 0 ? m->nc.idx_top_k : 2048;
        const size_t budget = (size_t)32 << 20;
        const size_t row_bytes = (size_t)m->n_ctx * sizeof(float);
        int chunk = row_bytes ? (int)(budget / row_bytes) : 1;
        if (chunk < 1) chunk = 1;
        if (chunk > m->n_ubatch) chunk = m->n_ubatch;
        g->nc_dsa_chunk = chunk;
        size_t at = 0;
        const size_t o_sc = act_take(&at, (size_t)chunk * row_bytes);
        const size_t o_cl = act_take(&at, (size_t)m->n_ubatch * (size_t)top_k * sizeof(int));
        const size_t o_cn = act_take(&at, (size_t)m->n_ubatch * sizeof(int));
        const int max_len = m->n_ctx > top_k ? m->n_ctx : top_k;
        const size_t wsb = sk_nc_attn_ws_bytes(m->n_ubatch, max_len);
        const size_t o_ws = act_take(&at, wsb);
        g->nc_dsa_bytes = (at + 4095) & ~(size_t)4095;
        g->nc_dsa = (uint8_t *)map_shared(g->nc_dsa_bytes);
        g->nc_scores = (float *)(g->nc_dsa + o_sc);
        g->nc_cells = (int *)(g->nc_dsa + o_cl);
        g->nc_cnt = (int *)(g->nc_dsa + o_cn);
        g->nc_attn_ws = wsb ? (float *)(g->nc_dsa + o_ws) : nullptr;
    }
    if (m->nc.enabled && m->mtp) fprintf(stderr, "gpu         MTP head on the %s\n", nc_mtp_gpu_usable(m) ? "GPU" : nc_mtp_gpu_on() ? "CPU (the GPU kernels do not take its weight types)" : "CPU (SLUICE_NC_MTP_GPU=0)");
    else if (m->hc && m->mtp) fprintf(stderr, "gpu         MTP head on the %s\n", mtp_gpu_usable(m) ? "GPU" : mtp_gpu_on() ? "CPU (the GPU kernels do not take its weight types)" : "CPU (SLUICE_Q4_MTP_GPU=0)");
    if (sk_bf16_own_on()) own_bf16_reserve(m); // KO-BF16-TUNE F1; on by default since KO-BF16-SWITCH W1 (off with SLUICE_BF16_OWN=0)
    fprintf(stderr, "gpu         %s (SYCL), %.2f GiB activations, handoff: %s\n", sy_device_name(), (double)g->act_bytes / (1 << 30), g->drain ? "shared expert before the wait" : "shared expert after the handoff");
    g_gpu_live.fetch_add(1, std::memory_order_relaxed);
    return g;
}

int gpu_sycl_live_count(void) { return g_gpu_live.load(std::memory_order_acquire); }

void gpu_destroy(gpu *g) {
    if (!g) return;
    sk_lp_stage_hook(nullptr, nullptr);
    sk_wait();
    model_q4_ple_pre_settle(g->m); // N1: no job of the E-core worker writes a row buffer (both are in g->act) after it is unmapped below
    if (g->profile && g->np > 0) {
        double total = 0;
        for (int i = 0; i < g->np; i++) total += g->ptime[i];
        fprintf(stderr, "gpu profile (steps run one at a time, handoffs not counted), total %.3f s:\n", total);
        for (int i = 0; i < g->np; i++) fprintf(stderr, "  %-26s %9.3f s %5.1f%%  %6llu runs\n", g->pname[i], g->ptime[i], 100 * g->ptime[i] / total, (unsigned long long)g->pruns[i]);
    }
    q4_prof_small_print(g);
    mtp_vocab_release(g); // Q4.9f-c-draft hook C6
    gpu_lora_free(g);
    if (g_gpu_live.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        sk_mm_reset_scratch();
        sk_attn_reset_scratch();
    }
    lp_scratch_free(g->lp);
    if (g->lp_dump_idx) fclose(g->lp_dump_idx);
    if (g->lp_dump_scores) fclose(g->lp_dump_scores);
    if (g->steer_dev) unmap_shared(g->steer_dev, g->steer_dev_bytes);
    unmap_shared(g->act, g->act_bytes);
    if (g->nc_dsa) unmap_shared(g->nc_dsa, g->nc_dsa_bytes);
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

void gpu_lora_attach(gpu *g, const struct lora_set *ls) {
    if (!g) return;
    gpu_lora_free(g);
    if (!ls || !lora_active(ls)) return;
    try {
        GpuLora *gl = new GpuLora();
        int max_rank = 0;
        for (int i = 0; i < ls->n_targets; i++) {
            const lora_target &src = ls->targets[i];
            GpuLoraTarget dst;
            dst.name = src.name;
            for (int j = 0; j < src.n_pairs; j++) {
                const lora_pair *p = src.pairs[j];
                if (p->scale == 0.0f) continue;
                GpuLoraPair gp = {};
                gp.n_in = p->n_in;
                gp.n_out = p->n_out;
                gp.rank = p->rank;
                gp.scale = p->scale;
                const size_t a_bytes = (size_t)p->rank * (size_t)p->n_in * sizeof(float);
                const size_t b_bytes = (size_t)p->n_out * (size_t)p->rank * sizeof(float);
                gp.a = static_cast<float *>(sy_alloc_shared(a_bytes));
                gp.b = static_cast<float *>(sy_alloc_shared(b_bytes));
                if (!gp.a || !gp.b) die("gpu: LoRA upload allocation failed for '%s'", p->name);
                memcpy(gp.a, p->a, a_bytes);
                memcpy(gp.b, p->b, b_bytes);
                if (p->rank > max_rank) max_rank = p->rank;
                dst.pairs.push_back(gp);
            }
            if (!dst.pairs.empty()) gl->targets.push_back(std::move(dst));
        }
        if (max_rank > 0) {
            gl->tmp_cap = (size_t)g->m->n_ubatch * (size_t)max_rank;
            gl->tmp = static_cast<float *>(sy_alloc_shared(gl->tmp_cap * sizeof(float)));
            if (!gl->tmp) die("gpu: LoRA scratch allocation of %zu bytes failed", gl->tmp_cap * sizeof(float));
            g->lora = gl;
        } else {
            delete gl;
        }
    } catch (const sycl::exception &e) {
        sk_fail(e.what(), "");
    }
}

static void decode_rows_impl(model *m, const int *tokens, int n, int n_output);
// Q4.9f-c-draft hook C5: the MTP head's GPU pass (gpu.h); 0 when the CPU head must run
int gpu_q4_mtp(model *m, const int *tokens, const float *h_in, int n, float *h_out, float *logits) {
    try {
        return q4_mtp_gpu(m, tokens, h_in, n, h_out, logits);
    } catch (const sycl::exception &e) {
        sk_fail(e.what(), "");
    }
    return 0;
}
void gpu_sycl_q4_mtp_tap(gpu_q4_tap_fn fn, void *ctx) { // tests only
    g_mtp_tap = fn;
    g_mtp_tap_ctx = ctx;
}
// the reduced vocabulary's token ids (ascending), up to cap of them: the count, 0 when none is in use (tests)
int gpu_sycl_q4_mtp_subset(const model *m, int *ids, int cap) {
    if (!m->gpu || !m->gpu->mtp_vocab || mtp_vocab_k(m) <= 0) return 0;
    const MtpVocab &v = mv_of(m->gpu).v;
    if (!v.built) return 0;
    const int k = (int)v.ids.size() < cap ? (int)v.ids.size() : cap;
    for (int i = 0; i < k; i++) ids[i] = v.ids[(size_t)i];
    return k;
}
int gpu_nc_mtp(model *m, const int *tokens, const float *h_in, int n, float *h_out, float *logits) {
    try {
        return nc_mtp_gpu(m, tokens, h_in, n, h_out, logits);
    } catch (const sycl::exception &e) {
        sk_fail(e.what(), "");
    }
    return 0;
}
// A sycl::exception from any submit or wait of the decode ends the run with one error naming the kernel and the memory state (sycl_guard.h).
void gpu_decode_rows(model *m, const int *tokens, int n, int n_output) {
    try {
        if (m->nc.enabled) nc_decode(m, tokens, n, n_output);
        else if (m->hc) q4_decode(m, tokens, n, n_output);
        else decode_rows_impl(m, tokens, n, n_output);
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
    if (gguf_is_xe2(m->embd_type))
        for (int t = 0; t < n; t++) model_read_embed_row(m, tokens[t], a->cur + (size_t)t * (size_t)D);
    else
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
