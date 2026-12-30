// Forward pass of Qwen3.5/3.6 MoE (GGUF arch qwen35moe). The math follows
// llama.cpp's src/models/qwen35moe.cpp and delta-net-base.cpp.
//
// Shapes: every activation matrix is [n_tokens][dim], one row per token.
#define _GNU_SOURCE
#include "model.h"
#include "quant.h"
#include "quant_xe2.h"
#include "steer.h"
#include "util.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifdef SLUICE_SYCL
#include "sycl/sycl_mem.h"
#endif
#include "model_impl.h"
#include "gpu.h"
#include "lora.h"

//
// Arena: scratch for one decode. Pages are only committed when touched.
//

static void *arena_alloc(model *m, size_t n) {
    size_t a = (m->arena_used + 63) & ~(size_t)63;
    if (a + n > m->arena_cap) die("scratch arena exhausted: reduce --ubatch");
    m->arena_used = a + n;
    return m->arena + a;
}

//
// Loading
//

static const gguf_tensor *need_tensor(const gguf *g, const char *name) {
    const gguf_tensor *t = gguf_find_tensor(g, name);
    if (!t) die("model is missing tensor %s", name);
    return t;
}

// Resident memory never moves or shrinks, so a bump allocator is enough.
void *model_res_alloc(model *m, size_t n) {
    const size_t a = (m->res_used + 255) & ~(size_t)255;
    if (a + n > m->res_cap) die("resident region exhausted");
    m->res_used = a + n;
    return m->res + a;
}

static void *load_bytes_from(model *m, const gguf_tensor *t, int fd_override) {
    void *p = model_res_alloc(m, t->size);
    read_full(fd_override >= 0 ? fd_override : m->part_fd[t->part], p, t->size, t->offset);
    m->resident += t->size;
    return p;
}

static void *load_bytes(model *m, const gguf_tensor *t) { return load_bytes_from(m, t, -1); }

static size_t resident_bound(const arch_desc *arch, const gguf *g, size_t state_bytes) {
    size_t total = state_bytes;
    for (int i = 0; i < g->n_tensors; i++) {
        const gguf_tensor *t = &g->tensors[i];
        if (arch->streamed(t->name)) continue;
        total += t->size + 256;
    }
    return total;
}

static float *load_f32_from(model *m, const gguf *g, int fd_override, const char *name) {
    const gguf_tensor *t = need_tensor(g, name);
    if (t->type == T_F32) return load_bytes_from(m, t, fd_override);
    if (t->type == T_F16 || t->type == T_BF16) {
        uint64_t n = 1;
        for (int i = 0; i < 4; i++) n *= t->ne[i] ? t->ne[i] : 1;
        uint16_t *raw = xmalloc(t->size);
        read_full(fd_override >= 0 ? fd_override : m->part_fd[t->part], raw, t->size, t->offset);
        float *p = model_res_alloc(m, (size_t)n * sizeof(float));
        quant_decode_row(t->type, raw, p, (int)n);
        free(raw);
        m->resident += (size_t)n * sizeof(float);
        return p;
    }
    die("tensor %s: expected F32, F16 or BF16, found type %u", name, t->type);
    return NULL;
}

static float *load_f32(model *m, const gguf *g, const char *name) {
    const gguf_tensor *t = need_tensor(g, name);
    if (t->type != T_F32) die("tensor %s: expected F32, found type %u", name, t->type);
    return load_bytes(m, t);
}

static void load_matrix_from(model *m, const gguf *g, int fd_override, const char *name, matrix *out) {
    const gguf_tensor *t = need_tensor(g, name);
    out->t = t;
    out->n_in = (int)t->ne[0];
    out->n_out = (int)t->ne[1];
    out->row_bytes = gguf_row_bytes(t->type, t->ne[0]);
    out->dot = quant_dot_for(t->type);
    out->dot4 = quant_dot4_for(t->type);
    out->data = load_bytes_from(m, t, fd_override);
    out->plane[0] = out->data;
    if (gguf_is_xe2(t->type)) {
        const uint64_t p1 = xe2_align_up(t->plane_bytes[0], 64);
        out->plane[1] = t->plane_bytes[1] ? out->data + p1 : NULL;
        out->plane[2] = t->plane_bytes[2] ? out->data + p1 + xe2_align_up(t->plane_bytes[1], 64) : NULL;
    } else {
        out->plane[1] = NULL;
        out->plane[2] = NULL;
    }
}

static void load_matrix(model *m, const gguf *g, const char *name, matrix *out) { load_matrix_from(m, g, -1, name, out); }

// Each layer once, in order: the only schedule the GPU runs (until the cache sees visits, E4c.7).
static int sched_is_identity(const model *m) {
    if (m->n_sched != m->n_layer) return 0;
    for (int i = 0; i < m->n_sched; i++)
        if (m->sched[i].physical != i || m->sched[i].pass != 0 || m->sched[i].slot != i) return 0; // state slot i = layer i: the layout the kernels read
    return 1;
}

// The kernel sets of the GPU backend. qwen35moe's: top-8 routing and combine (kernels_misc.cpp, 8 to 256 experts), attention with 8 query heads per KV
// head of 256 dims (kernels_attn.cpp), hidden size up to 2048 (fused rmsnorm+quant), DeltaNet state 128. A new set is a new line here and the kernels it names.
static const gpu_impl gpu_impls[] = {
    {"qwen35moe: top-8 routing, 8 query heads per KV head, head size 256", .n_used = 8, .min_experts = 8, .max_experts = 256, .group = 8, .head_dim = 256,
     .max_embd = 2048, .embd_multiple = 512, .ff_multiple = 64, .ssm_state = 128, .ssm_v_dim = 0, .min_conv = 2, .max_conv = 8, .shexp_multiple = 64},
    {"nemochonk: top-10 routing, 16 query heads per KV head, head size 256", .n_used = 10, .min_experts = 10, .max_experts = 512, .group = 16, .head_dim = 256,
     .max_embd = 3072, .embd_multiple = 256, .ff_multiple = 64, .ssm_state = 128, .ssm_v_dim = 64, .min_conv = 4, .max_conv = 4, .shexp_multiple = 64},
};

// 1 when the set takes the model; else 0 and, in why, the first thing it does not take.
static int has_gdn(const model *m) {
    for (int i = 0; i < m->n_sched; i++)
        if (m->sched[i].kind == ARCH_KIND_GDN) return 1;
    return 0;
}

static int impl_fits(const gpu_impl *g, const model *m, char *why, size_t cap) {
    const int gdn = has_gdn(m); // the DeltaNet sizes matter only to a model that has such layers
    const int group = m->n_head / m->n_head_kv;
    const int v_dim = g->ssm_v_dim ? g->ssm_v_dim : g->ssm_state;
    if (m->n_used != g->n_used) snprintf(why, cap, "it routes %d experts per token, the GPU backend is built for %d", m->n_used, g->n_used);
    else if (m->n_expert > g->max_experts) snprintf(why, cap, "it has %d experts per layer, the GPU backend handles at most %d", m->n_expert, g->max_experts);
    else if (m->n_expert < g->min_experts) snprintf(why, cap, "it has %d experts per layer, the GPU backend needs at least %d", m->n_expert, g->min_experts);
    else if (group != g->group) snprintf(why, cap, "it has %d query heads per KV head, the GPU backend is built for %d", group, g->group);
    else if (m->head_dim != g->head_dim) snprintf(why, cap, "its head size is %d, the GPU backend is built for %d", m->head_dim, g->head_dim);
    else if (m->n_embd > g->max_embd) snprintf(why, cap, "its hidden size is %d, the GPU backend handles at most %d", m->n_embd, g->max_embd);
    else if (m->n_embd % g->embd_multiple) snprintf(why, cap, "its hidden size %d is not a multiple of %d, which the GPU backend needs", m->n_embd, g->embd_multiple);
    else if (m->n_ff % g->ff_multiple) snprintf(why, cap, "its expert width %d is not a multiple of %d, which the GPU backend needs", m->n_ff, g->ff_multiple);
    else if (gdn && m->ssm_state != g->ssm_state) snprintf(why, cap, "its DeltaNet state size is %d, the GPU backend is built for %d", m->ssm_state, g->ssm_state);
    else if (gdn && m->ssm_inner != m->ssm_vheads * v_dim) snprintf(why, cap, "its DeltaNet inner size %d is not %d heads of %d", m->ssm_inner, m->ssm_vheads, v_dim);
    else if (gdn && (m->ssm_kernel < g->min_conv || m->ssm_kernel > g->max_conv)) snprintf(why, cap, "its DeltaNet conv width is %d, the GPU backend handles %d to %d", m->ssm_kernel, g->min_conv, g->max_conv);
    else return 1;
    return 0;
}

// The set that runs this model on the GPU, or NULL with, in why, the first thing the matching (or first) set does not take.
const gpu_impl *gpu_impl_for(const model *m, char *why, size_t cap) {
    int had_reason = 0;
    for (size_t i = 0; i < sizeof gpu_impls / sizeof *gpu_impls; i++) {
        char tmp[256];
        if (impl_fits(&gpu_impls[i], m, tmp, sizeof tmp)) return &gpu_impls[i];
        if (!had_reason || m->n_used == gpu_impls[i].n_used) {
            snprintf(why, cap, "%s", tmp);
            had_reason = 1;
        }
    }
    return NULL;
}

// 1 when a GPU kernel set and the layer schedule fit the model; else 0 and the reason in why.
int model_gpu_fit(const model *m, char *why, size_t cap) {
    // The embedding rows are decoded by quant_decode_row on the CPU (gpu_sycl_embed): the types of the supported files and the plain ones. (T_F32 = 0: a model struct that was never loaded, in the kernel-set tests)
    if (m->embd_type != T_Q8_0 && m->embd_type != T_F32 && m->embd_type != T_Q5_K && m->embd_type != T_BF16 && m->embd_type != T_F16 && !gguf_is_xe2(m->embd_type)) {
        snprintf(why, cap, "its token embedding has weight type %u, which the GPU backend does not decode (it takes Q8_0, Q5_K, BF16, F16, F32 and XE2_*)", m->embd_type);
        return 0;
    }
    if (!sched_is_identity(m)) {
        snprintf(why, cap, "its layer schedule is not each layer once, in order, which is all the GPU backend runs");
        return 0;
    }
    return gpu_impl_for(m, why, cap) != NULL;
}

// The dense reach of the GPU's attention: qwen4exp's dense kernel reads every cell of a context up to idx_top_blocks * idx_compress + idx_compress - 1 tokens (2,051), which is what the indexer's own
// answer is up to there. Beyond it the indexer's sparse selection and the list attention run on the device (src/sycl/lp_sparse.cpp, LP-B1 to B3). 0 for a model without an indexer.
static int gpu_formula_reach(const model *m) { return (m->idx_dim > 0 && m->idx_compress > 0) ? m->idx_compress * m->idx_top_blocks + m->idx_compress - 1 : 0; }

// 1 when the GPU runs the sparse selection and the list attention for the contexts past the dense reach. By default it does when the run's context is past the reach (n_ctx: the scratch of
// 58.1 MiB is made only then, and a run inside the reach is the dense path unchanged); SLUICE_GPU_SPARSE=1 forces it on for any context (the tests of a tiny model), SLUICE_GPU_SPARSE=0 turns it
// off: the GPU then stops at the reach and says so, as before LP-B3 (--cpu has no such limit).
int model_gpu_sparse(const model *m) {
    if (m->idx_dim <= 0 || m->idx_compress <= 0) return 0;
    const char *e = getenv("SLUICE_GPU_SPARSE");
    if (e && *e) return atoi(e) != 0;
    return m->n_ctx > gpu_formula_reach(m);
}

// The context that the GPU's attention reaches densely when its sparse path is off, else 0 (no limit of this kind): see model_gpu_sparse.
static int gpu_dense_reach(const model *m) { return model_gpu_sparse(m) ? 0 : gpu_formula_reach(m); }

// 1 and the reason when the GPU cannot answer a batch of n tokens at position pos0 (it would pass that reach); 0 when the batch is within it.
int model_gpu_over_budget(const model *m, int pos0, int n, char *why, size_t cap) {
    const int limit = gpu_dense_reach(m);
    if (!limit || pos0 + n <= limit) return 0;
    snprintf(why, cap, "a context of %d tokens is more than the %d the GPU attends densely: the sparse selection is off (SLUICE_GPU_SPARSE=0; unset it, or use --cpu)", pos0 + n, limit);
    return 1;
}

// 1 and the reason when the model runs on the GPU and a prompt of n_tokens tokens is more than the GPU answers (main checks the prompt before the prefill); 0 otherwise (also on the CPU).
int model_gpu_prompt_refusal(const model *m, int n_tokens, char *why, size_t cap) { return m->gpu && model_gpu_over_budget(m, 0, n_tokens, why, cap); }

// 1 when the model decodes on the GPU: it was asked for and there is one (without one, gpu_create says so and the run is on the CPU).
int model_on_gpu(const model *m) { return m->gpu != NULL; }

// The tokens of context that this run can hold: n_ctx, or the GPU's attention reach where the model decodes on the GPU and that is smaller. why: the reason when it is the reach (the turn loops
// stop at this number and print it), else "". Every turn loop stops before the decode that would pass it, so the GPU's own checks (gpu_sycl.cpp) are never reached from a request.
int model_context_reach(const model *m, char *why, size_t cap) {
    why[0] = 0;
    const int limit = gpu_dense_reach(m);
    if (!m->gpu || m->dump_attn || !limit || limit >= m->n_ctx) return m->n_ctx;
    snprintf(why, cap, "the GPU attends at most %d tokens of context densely because SLUICE_GPU_SPARSE=0 turned the sparse selection off (unset it, or use --cpu)", limit);
    return limit;
}

// True if no decode of this model falls back to the CPU, which reads the expert slots as the GGUF file stores them: the --dump-attn
// debug path does. (--draft-max is capped at 62, so a verify never reaches the 64 rows the GPU path leaves to the CPU.) The SYCL backend
// keeps planar IQ3_S slots only when it returns true.
int model_gpu_always(const model *m) { return !m->dump_attn; }

// Groups layers by expert size and splits the budget by each group's share of the
// model. A pool that would be too small for one whole layer gets that much anyway.
static void create_caches(model *m, const gguf *g_file, const char *path, size_t budget, const expert_layer_spec *specs) {
    m->caches = xcalloc((size_t)m->n_layer, sizeof *m->caches);
    m->layer_cache = xcalloc((size_t)m->n_layer, sizeof(int));
    m->layer_local = xcalloc((size_t)m->n_layer, sizeof(int));
    // The visits of the schedule, by cache: visit_cache[si] the cache of schedule position si, visit_local[si] its index among that cache's visits.
    m->visit_cache = xcalloc((size_t)m->n_sched, sizeof(int));
    m->visit_local = xcalloc((size_t)m->n_sched, sizeof(int));
    m->layer_visit0 = xcalloc((size_t)m->n_layer, sizeof(int));
    m->cache_share = xcalloc((size_t)m->n_layer, sizeof(double));
    m->cache_boost = xcalloc((size_t)m->n_layer, sizeof(size_t));
    m->cache_rest = xcalloc((size_t)m->n_layer, sizeof(double));
    uint64_t *group_bytes = xcalloc((size_t)m->n_layer, sizeof(uint64_t));
    uint64_t *group_key = xcalloc((size_t)m->n_layer, sizeof(uint64_t));
    uint64_t total = 0;
    int n_groups = 0;

    for (int il = 0; il < m->n_layer; il++) {
        const expert_layer_spec *s = &specs[il];
        const uint64_t key = (uint64_t)s->gate_bytes + s->up_bytes + s->down_bytes;
        if (!key) { m->layer_cache[il] = -1; m->layer_local[il] = -1; continue; }
        int g = 0;
        while (g < n_groups && group_key[g] != key) g++;
        if (g == n_groups) group_key[n_groups++] = key;
        m->layer_cache[il] = g;
        group_bytes[g] += key * (uint64_t)m->n_expert;
        total += key * (uint64_t)m->n_expert;
    }
    if (!total) {
        for (int si = 0; si < m->n_sched; si++) { m->visit_cache[si] = -1; m->visit_local[si] = -1; }
        m->n_caches = 0;
        free(group_bytes);
        free(group_key);
        return;
    }

    // A group that is only a few layers (the model's odd-sized layers: 2 of 40) and whose layers, together with those of the other such groups, fit in 1/8 of the budget gets slots for every one of
    // them, so a prompt pass does not read those layers again from the SSD while the GPU waits (docs/history/2026-11-sycl/results.md 'SYCL Y5c'); the other groups
    // split the rest by their share of the remaining bytes. Only with the SYCL backend (a CPU-only build keeps the byte share split).
    size_t inc_total = 0, boost_total = 0;
    size_t *want = xcalloc((size_t)n_groups, sizeof *want);
    int *boosted = xcalloc((size_t)n_groups, sizeof *boosted);
    uint64_t rest_bytes = 0;
#ifdef SLUICE_SYCL
    if (getenv("SLUICE_FULL_SMALL_CACHE") == NULL || atoi(getenv("SLUICE_FULL_SMALL_CACHE")) != 0) {
        for (int g = 0; g < n_groups; g++) {
            int nl = 0;
            for (int il = 0; il < m->n_layer; il++) nl += m->layer_cache[il] == g;
            const size_t one_layer = (size_t)(group_key[g] + 3 * 8192) * (size_t)m->n_expert;
            const size_t full = one_layer * (size_t)nl;
            size_t old = (size_t)((double)budget * ((double)group_bytes[g] / (double)total));
            if (old < one_layer) old = one_layer;
            if (n_groups > 1 && nl <= 2 && full > old && boost_total + full <= budget / 8) {
                boosted[g] = 1;
                want[g] = full;
                boost_total += full;
                inc_total += full - old;
            }
        }
    }
#endif
    (void)boost_total; // used by the SYCL split only
    for (int g = 0; g < n_groups; g++)
        if (!boosted[g]) rest_bytes += group_bytes[g];

    expert_layer_spec *sub = xcalloc((size_t)m->n_layer, sizeof *sub);
    for (int g = 0; g < n_groups; g++) {
        int n_sub = 0;
        for (int il = 0; il < m->n_layer; il++) {
            if (m->layer_cache[il] != g) continue;
            m->layer_local[il] = n_sub;
            sub[n_sub++] = specs[il];
        }
        size_t share;
        if (boosted[g]) {
            share = want[g];
        } else {
            share = (size_t)((double)budget * ((double)group_bytes[g] / (double)total));
            if (inc_total) share -= (size_t)((double)inc_total * ((double)group_bytes[g] / (double)rest_bytes));
        }
        if (boosted[g]) { m->cache_boost[g] = want[g]; m->boost_total += want[g]; } else m->cache_rest[g] = (double)group_bytes[g] / (double)rest_bytes;
        m->cache_share[g] = boosted[g] || inc_total ? (double)share / (double)(budget ? budget : 1) : (double)group_bytes[g] / (double)total;
        const size_t one_layer = (size_t)(group_key[g] + 3 * 8192) * (size_t)m->n_expert;
        if (share < one_layer) share = one_layer;
        // This cache's visits, in schedule order (a layer visited again appears again): requests name a visit, the layer gives the weights.
        int *vis = xmalloc((size_t)m->n_sched * sizeof(int));
        int nv = 0;
        for (int si = 0; si < m->n_sched; si++) {
            const int il = m->sched[si].physical;
            if (m->layer_cache[il] < 0) { m->visit_cache[si] = -1; m->visit_local[si] = -1; continue; }
            if (m->layer_cache[il] != g) continue;
            int first = 1;
            for (int j = 0; j < nv; j++) first &= vis[j] != m->layer_local[il];
            if (first) m->layer_visit0[il] = nv;
            m->visit_cache[si] = g;
            m->visit_local[si] = nv;
            vis[nv++] = m->layer_local[il];
        }
        m->caches[g] = ec_create_visits(m->pool, path, share, n_sub, m->n_expert, sub, nv, vis);
        for (int i = 0; i < n_sub; i++) { // experts in other files of a split model
            const uint64_t off[3] = {sub[i].gate_off, sub[i].up_off, sub[i].down_off};
            for (int j = 0; j < 3; j++)
                if (off[j] >> EC_FILE_SHIFT) ec_add_file(m->caches[g], (int)(off[j] >> EC_FILE_SHIFT), gguf_part_path(g_file, (int)(off[j] >> EC_FILE_SHIFT)));
        }
        free(vis);
    }
    m->n_caches = n_groups;
    free(sub);
    free(want);
    free(boosted);
    free(group_bytes);
    free(group_key);
}

// The slot limit of pool i for a total of `bytes` of expert cache. A pool that holds all its layers' experts (the Y5c boost, 1/8 of the budget at most) keeps that
// size while the budget is at least twice what the boosted pools take; below that they shrink with it. The other pools share the rest by their bytes.
// (Scaling every pool by its share at creation, as before, took the boost away from the odd-sized layers the moment the governor lowered the budget: E5.5.)
static int pool_slots(const model *m, int i, size_t bytes, size_t slot_bytes) {
    double b;
    if (m->cache_boost[i]) b = bytes >= 2 * m->boost_total ? (double)m->cache_boost[i] : (double)m->cache_boost[i] * (double)bytes / (2.0 * (double)m->boost_total);
    else b = (double)(bytes > m->boost_total ? bytes - m->boost_total : 0) * m->cache_rest[i];
    return (int)(b / (double)slot_bytes);
}

static void ensure_snapshots(model *m, int n_keep);
static int attn_group_padded(const model *m);
// The mixers of a hyper-connection layer: down_inject has the bottleneck rows then one inject row per stream, up maps the bottleneck back to the streams.
static void q4_check_hc(const model *m, const layer *l, int il) {
    const int hcd = m->hc * m->n_embd;
    const matrix *down[2] = {&l->hc_attn_down, &l->hc_ffn_down}, *up[2] = {&l->hc_attn_up, &l->hc_ffn_up};
    for (int i = 0; i < 2; i++)
        if (down[i]->n_in != hcd || down[i]->n_out != m->hc_rank + m->hc || up[i]->n_in != m->hc_rank || up[i]->n_out != hcd)
            die("layer %d: a hyper-connection mixer has shape %d x %d and %d x %d, expected %d x %d and %d x %d", il, down[i]->n_in, down[i]->n_out, up[i]->n_in, up[i]->n_out, hcd, m->hc_rank + m->hc, m->hc_rank, hcd);
}

int model_file_can_draft(const gguf *g) {
    char err[256];
    const arch_desc *arch = arch_from_gguf(g, err, sizeof err);
    if (!arch) return 1; // model_load says what is wrong with the file
    if (!arch->draft) return 0;
    arch_params ap = {0};
    arch->read_params(arch, g, &ap);
    return ap.n_mtp == (uint32_t)arch->draft->blocks;
}

model *model_load(const char *path, const gguf *g, const model_params *p) {
    if (p->draft_max > MODEL_MAX_DRAFT) die("draft_max %d is above the limit of %d: verify batches are at most 63 rows (the current token plus up to 62 drafts); drafting more is not supported", p->draft_max, MODEL_MAX_DRAFT);
    // The architecture first: an unknown one is refused before anything is allocated.
    char arch_err[256];
    const arch_desc *arch = p->arch_override ? p->arch_override : arch_from_gguf(g, arch_err, sizeof arch_err);
    if (!arch) die("%s", arch_err);
    arch_params ap = {0}; // every field zero for an architecture that does not set it (the qwen4exp ones in q4, gdn_gate_sigmoid)
    arch->read_params(arch, g, &ap);
    // Drafting is optional per architecture: without draft ops, or without the blocks they need, --draft-max > 0 is refused (not clamped to 0). Before the
    // thread pool, the file and any allocation.
    gguf *draft_g = NULL;
    int draft_fd = -1;
    arch_params draft_ap = {0};
    if (p->mtp) {
        if (!arch->draft) die("--draft-max needs draft operations, which architecture %s does not have (use --draft-max 0)", arch->name);
        if (ap.n_mtp == 0 && p->draft_model) {
            draft_g = gguf_open(p->draft_model);
            if (draft_g->n_parts != 1) die("--draft-model %s: split draft files are not supported", p->draft_model);
            char derr[256];
            const arch_desc *darch = arch_from_gguf(draft_g, derr, sizeof derr);
            if (!darch || strcmp(darch->name, arch->name)) die("--draft-model %s: expected architecture %s, got %s", p->draft_model, arch->name, darch ? darch->name : derr);
            arch->read_params(arch, draft_g, &draft_ap);
            if (draft_ap.n_mtp != (uint32_t)arch->draft->blocks)
                die("--draft-model %s: expected %d MTP block(s), found %u", p->draft_model, arch->draft->blocks, draft_ap.n_mtp);
            if (draft_ap.n_embd != ap.n_embd || draft_ap.n_head != ap.n_head || draft_ap.head_dim != ap.head_dim ||
                draft_ap.n_expert != ap.n_expert || draft_ap.n_expert_used != ap.n_expert_used ||
                (ap.nc.enabled && draft_ap.nc.moe_latent != ap.nc.moe_latent))
                die("--draft-model %s: dimensions do not match %s", p->draft_model, path);
            if (arch->check) {
                char cerr[512];
                if (!arch->check(arch, draft_g, &draft_ap, cerr, sizeof cerr, stderr)) die("%s: %s", p->draft_model, cerr);
            }
            const gguf_tensor *demb = gguf_find_tensor(draft_g, "token_embd.weight");
            const gguf_tensor *temb = gguf_find_tensor(g, "token_embd.weight");
            if (demb && temb && demb->ne[1] != temb->ne[1])
                die("--draft-model %s: vocabulary size %lld does not match %s (%lld)", p->draft_model, (long long)demb->ne[1], path, (long long)temb->ne[1]);
            draft_fd = open(p->draft_model, O_RDONLY);
            if (draft_fd < 0) die_errno("open %s", p->draft_model);
        } else if (ap.n_mtp != (uint32_t)arch->draft->blocks) {
            char need[32];
            if (arch->draft->blocks == 1) snprintf(need, sizeof need, "one MTP block");
            else snprintf(need, sizeof need, "%d MTP blocks", arch->draft->blocks);
            die("--draft-max needs a model with %s, found %u", need, ap.n_mtp);
        }
    }
    // An architecture whose file can be checked has it checked here, and one whose forward pass is not built yet stops after the check and the memory report (qwen4exp, Q4.2).
    if (arch->check) {
        char cerr[512];
        if (!arch->check(arch, g, &ap, cerr, sizeof cerr, stderr)) die("%s: %s", path, cerr);
    }
    if (arch->not_ready) {
        // A test switch (read once here) lets the unfinished forward run, for the layer tests; the results are not those of the model, so it says so.
        if (!arch->not_ready_switch || !getenv(arch->not_ready_switch)) die("%s: %s", path, arch->not_ready);
        fprintf(stderr, "WARNING: %s is set: running the unfinished %s forward (%s); its output is wrong\n", arch->not_ready_switch, arch->name, arch->not_ready);
    }
#ifdef SLUICE_SYCL
    // With a SYCL device, fixed regions are imported into Level Zero and the expert caches are pieces: locked
    // anonymous mappings imported once (map_shared); without one this is the plain map_locked behavior.
    if (sy_available()) {
        const char *pk = getenv("SLUICE_TEST_PIECE_KIB"); // test switch: pieces of N KiB (not 64 MiB), so that a tiny model's cache has several
        ec_use_shared_pieces(1, pk ? (size_t)strtoul(pk, NULL, 10) << 10 : 0);
    } else {
        fprintf(stderr, "note: no SYCL device (%s), using plain memory\n", sy_error());
        ec_use_shared_pieces(0, 0);
    }
#endif
    model *m = xcalloc(1, sizeof *m);
    m->arch = arch;
    m->draft_g = draft_g;
    m->draft_fd = draft_fd;
    m->n_threads = p->cpus && p->n_cpus > 0 ? p->n_cpus : p->n_threads;
    if (p->cpus && p->n_cpus > 0) m->pool = pool_create_cpus(p->cpus, p->n_cpus, !p->no_pin);
    else if (p->no_pin) m->pool = pool_create_cpus(NULL, p->n_threads, 0);
    else m->pool = pool_create(p->n_threads);
    m->n_ctx = p->n_ctx;
    m->n_ubatch = p->n_ubatch;

    m->n_embd = ap.n_embd;
    m->n_expert = ap.n_expert;
    m->n_ff = ap.n_ff;
    m->n_used = ap.n_expert_used;
    m->n_head = ap.n_head;
    m->n_head_kv = ap.n_head_kv;
    m->head_dim = ap.head_dim;
    m->ssm_state = ap.ssm_state;
    m->ssm_groups = ap.ssm_groups;
    m->ssm_vheads = ap.ssm_vheads;
    m->ssm_kernel = ap.ssm_kernel;
    m->ssm_inner = ap.ssm_inner;
    m->rms_eps = ap.rms_eps;
    m->freq_base = ap.freq_base;
    m->n_rot = ap.n_rot;
    m->hc = ap.q4.hc;
    m->h_width = ap.q4.hc > 0 ? ap.n_embd * ap.q4.hc : ap.n_embd;
    m->hc_rank = ap.q4.hc_rank;
    m->ple_layer = ap.q4.hc ? ap.q4.ple_layer : -1;
    m->gdn_gate_sigmoid = ap.gdn_gate_sigmoid;
    if (ap.nc.enabled) {
        m->nc.enabled = 1;
        m->nc.n_stream = ap.nc.n_stream;
        m->nc.n_householder = ap.nc.n_householder;
        m->nc.moe_latent = ap.nc.moe_latent;
        m->nc.exp_weights_norm = ap.nc.exp_weights_norm;
        m->nc.router_bias_on_logits = ap.nc.router_bias_on_logits;
        m->nc.idx_top_k = ap.nc.idx_top_k;
        m->nc.exp_weights_scale = ap.nc.exp_weights_scale;
        m->nc.ln_eps = ap.nc.ln_eps;
        m->nc.ssm_decay_min = ap.nc.ssm_decay_min;
        m->nc.relu_clamp = ap.nc.relu_clamp;
        m->nc.mtp_il = draft_g ? (int)(draft_ap.n_block - draft_ap.n_mtp) : (int)(ap.n_block - ap.n_mtp);
        m->idx_dim = ap.nc.idx_dim;
        m->idx_heads = ap.nc.idx_heads;
        m->idx_compress = 0;
        m->idx_top_blocks = 0;
        m->h_width = m->n_embd;
    }
    if (m->hc) {
        m->ple_conv_kernel = ap.q4.ple_conv;
        m->ple_row = ap.q4.ple_row;
        m->ple_hist_len = (ap.q4.ple_conv - 1) * ap.q4.ple_ngram;
        m->ple = (ple_hash_params){.ngram = ap.q4.ple_ngram, .heads = ap.q4.ple_heads, .n_heads = ap.q4.ple_n_heads, .eos = ap.q4.ple_eos};
        memcpy(m->ple.mult, ap.q4.ple_mult, sizeof m->ple.mult);
        memcpy(m->ple.off, ap.q4.ple_off, sizeof m->ple.off);
        memcpy(m->ple.vocab, ap.q4.ple_vocab, sizeof m->ple.vocab);
        // The indexer: every attention layer of the trunk has one with the same block size (the MTP block's is the same).
        int compress = 0;
        for (uint32_t i = 0; i < ap.n_block; i++) {
            if (ap.q4.compress[i] > 0 && compress && ap.q4.compress[i] != compress) die("the indexer block sizes of the layers differ (%d and %d): not supported", compress, ap.q4.compress[i]);
            if (ap.q4.compress[i] > 0) compress = ap.q4.compress[i];
        }
        if (compress > 0) {
            m->idx_dim = ap.q4.idx_dim;
            m->idx_heads = ap.q4.idx_heads;
            m->idx_compress = compress;
            m->idx_top_blocks = ap.q4.idx_top_k / compress;
            if (m->idx_dim < 2 || m->idx_dim > 256 || m->idx_heads < 1 || m->idx_heads > 16 || m->idx_top_blocks < 1 || m->idx_dim < m->n_rot)
                die("the indexer has %d heads of %d values and selects %d blocks: not supported", m->idx_heads, m->idx_dim, m->idx_top_blocks);
        }
    }
    const uint32_t n_mtp = ap.n_mtp;
    m->n_layer = (int)(ap.n_block - n_mtp);
    if (m->n_used < 1 || m->n_used > m->n_expert) die("%s: experts used per token is %d, the model has %d experts", path, m->n_used, m->n_expert);
    if (m->n_rot != 0 && (m->n_rot < 2 || m->n_rot % 2 != 0 || m->n_rot > m->head_dim)) die("%s: the rotary dimension count is %d, it must be even and at most the head size %d", path, m->n_rot, m->head_dim);
    if (m->n_rot == 0 && !m->nc.enabled) die("%s: the rotary dimension count is 0, which this architecture does not support", path);
    if (m->n_head < 1 || m->n_head_kv < 1 || m->n_head % m->n_head_kv != 0) die("%s: %d query heads are not a multiple of %d KV heads", path, m->n_head, m->n_head_kv);

    m->n_part_fd = g->n_parts;
    m->part_fd = xcalloc((size_t)g->n_parts, sizeof *m->part_fd);
    for (int k = 0; k < g->n_parts; k++) {
        m->part_fd[k] = open(gguf_part_path(g, k), O_RDONLY);
        if (m->part_fd[k] < 0) die_errno("open %s", gguf_part_path(g, k));
    }

    char buf[128];
    const gguf_tensor *embd = need_tensor(g, arch_tensor_name(m->arch, buf, sizeof buf, 0, ARCH_T_TOKEN_EMBD));
    if (embd->type != T_Q8_0 && embd->type != T_Q5_K && embd->type != T_BF16 && !gguf_is_xe2(embd->type)) die("%s: expected Q8_0, Q5_K, BF16 or XE2_*, found type %u", buf, embd->type);
    m->embd_type = embd->type;
    m->n_vocab = (int)embd->ne[1];
    m->embd_fd = m->part_fd[embd->part];
    m->embd_off = embd->offset;
    m->embd_row = gguf_row_bytes(embd->type, embd->ne[0]);
    if (gguf_is_xe2(embd->type)) {
        const uint64_t p1 = xe2_align_up(embd->plane_bytes[0], 64);
        m->embd_plane_off[0] = embd->offset;
        m->embd_plane_off[1] = embd->plane_bytes[1] ? embd->offset + p1 : 0;
        m->embd_plane_off[2] = embd->plane_bytes[2] ? embd->offset + p1 + xe2_align_up(embd->plane_bytes[1], 64) : 0;
        for (int p_i = 0; p_i < 3; p_i++) m->embd_plane_row[p_i] = xe2_plane_row_bytes(embd->type, p_i, embd->ne[0]);
    } else {
        m->embd_plane_off[0] = embd->offset;
        m->embd_plane_off[1] = m->embd_plane_off[2] = 0;
        m->embd_plane_row[0] = m->embd_row;
        m->embd_plane_row[1] = m->embd_plane_row[2] = 0;
    }

    // The layer schedule: which layers the forward pass visits, in which order and as what kind. A layer's kind (recurrent or full attention) is the
    // kind of its visits.
    m->sched = xcalloc(ARCH_MAX_STEPS, sizeof *m->sched);
    char sched_err[256];
    m->n_sched = arch_schedule(m->arch, &ap, m->n_layer, m->sched, sched_err, sizeof sched_err);
    if (m->n_sched < 0) die("%s: %s", path, sched_err);
#ifdef SLUICE_SYCL
    // A build with the GPU backend refuses a model it cannot run (a CPU-only build decodes every model on the CPU whatever the GPU flag says).
    if (p->gpu) {
        char why[256];
        if (!model_gpu_fit(m, why, sizeof why)) die("the GPU backend cannot run this model: %s (use --cpu)", why);
        // The shared expert width is a weight shape: read from the tensor, before any weight is loaded or imported.
        const gpu_impl *impl = gpu_impl_for(m, why, sizeof why);
        for (int il = 0; il < m->n_layer; il++) {
            if (ap.nc.enabled && !ap.nc.n_ff_exp[il]) continue;
            const gguf_tensor *t = need_tensor(g, arch_tensor_name(m->arch, buf, sizeof buf, il, ARCH_T_UP_SHEXP));
            if (t->ne[1] % (uint64_t)impl->shexp_multiple)
                die("the GPU backend cannot run this model: its shared expert width in layer %d is %d, not a multiple of %d (use --cpu)", il, (int)t->ne[1], impl->shexp_multiple);
        }
    }
#endif
    int *layer_kind = xcalloc((size_t)m->n_layer, sizeof(int));
    for (int i = 0; i < m->n_sched; i++) layer_kind[m->sched[i].physical] = m->sched[i].kind;

    m->mtp = p->mtp;
    if (m->mtp) m->draft = m->arch->draft;
    m->head = m->n_layer;
    if (m->nc.enabled) {
        const size_t v_head = (size_t)(m->ssm_inner / m->ssm_groups);
        const size_t conv_ch = (size_t)m->ssm_groups * ((size_t)m->ssm_state + (size_t)m->nc.n_householder * ((size_t)m->ssm_state + v_head));
        m->conv_bytes = (size_t)(m->ssm_kernel - 1) * conv_ch * sizeof(float);
        m->dn_bytes = (size_t)m->ssm_inner * (size_t)m->ssm_state * sizeof(float); // [h][v_head][d_state]
    } else {
        m->conv_bytes = (size_t)(m->ssm_kernel - 1) * (size_t)(m->ssm_inner + 2 * m->ssm_groups * m->ssm_state) * sizeof(float);
        m->dn_bytes = (size_t)m->ssm_vheads * (size_t)m->ssm_state * (size_t)m->ssm_state * sizeof(float);
    }
    // The state slots of the schedule (arch_step.slot), then the MTP head's own KV slot.
    for (int i = 0; i < m->n_sched; i++) if (m->sched[i].slot >= m->n_slots) m->n_slots = m->sched[i].slot + 1;
    m->head_slot = m->n_slots;
    m->slots = xcalloc((size_t)m->n_slots + 1, sizeof *m->slots);
    for (int i = 0; i < m->n_slots; i++) m->slots[i].kind = -1;
    for (int i = 0; i < m->n_sched; i++) m->slots[m->sched[i].slot].kind = m->sched[i].kind;
    m->slots[m->head_slot].kind = m->mtp ? ARCH_KIND_ATTN : -1;
    m->n_load = m->n_layer + (m->mtp ? 1 : 0);
    m->layers = xcalloc((size_t)m->n_load, sizeof *m->layers);
    {
        const int state_slots = m->n_slots + (m->mtp ? 1 : 0) > m->n_load ? m->n_slots + (m->mtp ? 1 : 0) : m->n_load; // = n_load for one slot per layer
        size_t extra_res = (size_t)state_slots * (m->conv_bytes + m->dn_bytes + 512) + (m->hc ? (size_t)m->hc * (size_t)m->n_embd * (size_t)(m->ple_hist_len + 1) * 4 + 4096 : 0);
        if (m->nc.enabled) {
            // Room for F16/BF16 -> F32 decoded small tensors (norms, biases, hc_*).
            extra_res += (size_t)m->n_load * 65536;
            if (m->draft_g) {
                for (int i = 0; i < m->draft_g->n_tensors; i++) {
                    const gguf_tensor *t = &m->draft_g->tensors[i];
                    if (m->arch->streamed(t->name) || !strcmp(t->name, "output.weight")) continue;
                    extra_res += (t->type == T_F16 || t->type == T_BF16 ? t->size * 2 : t->size) + 256;
                }
            }
        }
        m->res_cap = (resident_bound(m->arch, g, extra_res) + 4095) & ~(size_t)4095;
        m->res = map_shared(m->res_cap);
    }
    expert_layer_spec *specs = xcalloc((size_t)m->n_load, sizeof *specs);
#define F32(field, t) (arch_tensor_name(m->arch, buf, sizeof buf, il, t), l->field = load_f32(m, g, buf))
#define MAT(field, t) (arch_tensor_name(m->arch, buf, sizeof buf, il, t), load_matrix(m, g, buf, &l->field))
#define MAT_INTO(var, t) (arch_tensor_name(m->arch, buf, sizeof buf, il, t), load_matrix(m, g, buf, &(var)))

    if (m->nc.enabled) {
        model_nc_load_layers(m, g, &ap, specs);
    } else for (int il = 0; il < m->n_load; il++) {
        layer *l = &m->layers[il];
        l->recurrent = il != m->head && layer_kind[il] == ARCH_KIND_GDN;
        if (m->hc) {
            F32(hc_attn_norm, ARCH_T_HC_ATTN_NORM);
            F32(hc_ffn_norm, ARCH_T_HC_FFN_NORM);
            MAT(hc_attn_down, ARCH_T_HC_ATTN_DOWN_INJECT);
            MAT(hc_attn_up, ARCH_T_HC_ATTN_UP);
            MAT(hc_ffn_down, ARCH_T_HC_FFN_DOWN_INJECT);
            MAT(hc_ffn_up, ARCH_T_HC_FFN_UP);
            q4_check_hc(m, l, il);
            if (il == m->ple_layer) {
                F32(ple_norm_key, ARCH_T_PLE_NORM_KEY);
                F32(ple_norm_query, ARCH_T_PLE_NORM_QUERY);
                F32(ple_norm_conv, ARCH_T_PLE_NORM_CONV);
                MAT(ple_key, ARCH_T_PLE_KEY);
                MAT(ple_value, ARCH_T_PLE_VALUE);
                arch_tensor_name(m->arch, buf, sizeof buf, il, ARCH_T_PLE_CONV1D);
                const gguf_tensor *ct = need_tensor(g, buf);
                const int ch = m->hc * m->n_embd;
                if ((ct->type != T_F16 && ct->type != T_BF16) || ct->ne[0] != m->ple_conv_kernel || ct->ne[1] != ch) die("%s: expected F16 or BF16 [%d, %d]", buf, m->ple_conv_kernel, ch);
                uint16_t *half = xmalloc(ct->size);
                read_full(m->part_fd[ct->part], half, ct->size, ct->offset);
                l->ple_conv = model_res_alloc(m, (size_t)ch * (size_t)m->ple_conv_kernel * 4);
                quant_decode_row(ct->type, half, l->ple_conv, ch * m->ple_conv_kernel);
                m->ple_conv_type = ct->type;
                m->resident += (size_t)ch * (size_t)m->ple_conv_kernel * 4;
                free(half);
                if (l->ple_key.n_in != m->ple.n_heads * m->ple_row || l->ple_key.n_out != ch || l->ple_value.n_out != m->n_embd)
                    die("layer %d: the n-gram projections have shapes %d x %d and %d x %d", il, l->ple_key.n_in, l->ple_key.n_out, l->ple_value.n_in, l->ple_value.n_out);
            }
        } else {
            F32(attn_norm, ARCH_T_ATTN_NORM);
            F32(post_norm, ARCH_T_POST_NORM);
        }
        MAT(gate_inp, ARCH_T_GATE_INP);
        MAT(gate_shexp, ARCH_T_GATE_SHEXP);
        MAT(up_shexp, ARCH_T_UP_SHEXP);
        MAT(down_shexp, ARCH_T_DOWN_SHEXP);
        MAT(gate_inp_shexp, ARCH_T_GATE_INP_SHEXP);

        if (l->recurrent) {
            if (m->hc) {
                // The merged projections are views of one tensor: qkv rows then the z gate rows; beta rows then alpha rows.
                matrix both;
                MAT_INTO(both, ARCH_T_ATTN_QKV_GATE);
                const int n_qkv = m->ssm_inner + 2 * m->ssm_groups * m->ssm_state;
                if (both.n_out != n_qkv + m->ssm_inner) die("layer %d: attn_qkv_gate has %d rows, expected %d + %d", il, both.n_out, n_qkv, m->ssm_inner);
                model_q4_split_rows(&both, n_qkv, &l->wqkv, &l->wqkv_gate);
                MAT_INTO(both, ARCH_T_SSM_BETA_ALPHA);
                if (both.n_out != 2 * m->ssm_vheads) die("layer %d: ssm_beta_alpha has %d rows, expected 2 x %d", il, both.n_out, m->ssm_vheads);
                model_q4_split_rows(&both, m->ssm_vheads, &l->ssm_beta, &l->ssm_alpha);
            } else {
                MAT(wqkv, ARCH_T_SSM_QKV);
                MAT(wqkv_gate, ARCH_T_SSM_GATE);
                MAT(ssm_beta, ARCH_T_SSM_BETA);
                MAT(ssm_alpha, ARCH_T_SSM_ALPHA);
            }
            MAT(ssm_out, ARCH_T_SSM_OUT);
            F32(ssm_conv1d, ARCH_T_SSM_CONV1D);
            F32(ssm_dt, ARCH_T_SSM_DT);
            F32(ssm_a, ARCH_T_SSM_A);
            F32(ssm_norm, ARCH_T_SSM_NORM);
        } else {
            MAT(wq, ARCH_T_ATTN_Q);
            MAT(wk, ARCH_T_ATTN_K);
            MAT(wv, ARCH_T_ATTN_V);
            MAT(wo, ARCH_T_ATTN_OUT);
            F32(q_norm, ARCH_T_Q_NORM);
            F32(k_norm, ARCH_T_K_NORM);
            if (m->idx_dim > 0) {
                MAT(idx_q, ARCH_T_IDX_Q_PROJ);
                MAT(idx_k, ARCH_T_IDX_K_PROJ);
                F32(idx_q_norm, ARCH_T_IDX_Q_NORM);
                F32(idx_k_norm, ARCH_T_IDX_K_NORM);
                if (l->idx_q.n_in != m->n_embd || l->idx_q.n_out != m->idx_heads * m->idx_dim || l->idx_k.n_in != m->n_embd || l->idx_k.n_out != m->idx_dim)
                    die("layer %d: the indexer projections have shapes %d x %d and %d x %d", il, l->idx_q.n_in, l->idx_q.n_out, l->idx_k.n_in, l->idx_k.n_out);
            }
        }

        const gguf_tensor *g_e, *u_e, *d_e;
        arch_tensor_name(m->arch, buf, sizeof buf, il, ARCH_T_GATE_EXPS);
        g_e = need_tensor(g, buf);
        arch_tensor_name(m->arch, buf, sizeof buf, il, ARCH_T_UP_EXPS);
        u_e = need_tensor(g, buf);
        arch_tensor_name(m->arch, buf, sizeof buf, il, ARCH_T_DOWN_EXPS);
        d_e = need_tensor(g, buf);
        l->type_gate = g_e->type;
        l->type_up = u_e->type;
        l->type_down = d_e->type;
        l->row_gate = gguf_row_bytes(g_e->type, g_e->ne[0]);
        l->row_up = gguf_row_bytes(u_e->type, u_e->ne[0]);
        l->row_down = gguf_row_bytes(d_e->type, d_e->ne[0]);
        l->dot_gate = quant_dot_for(g_e->type);
        l->dot_up = quant_dot_for(u_e->type);
        l->dot_down = quant_dot_for(d_e->type);
        l->dot4_gate = quant_dot4_for(g_e->type);
        l->dot4_up = quant_dot4_for(u_e->type);
        l->dot4_down = quant_dot4_for(d_e->type);
        specs[il] = (expert_layer_spec){
            .gate_off = ec_file_offset(g_e->part, g_e->offset),
            .gate_bytes = g_e->expert_stride ? g_e->expert_stride : (uint32_t)(g_e->size / (uint64_t)m->n_expert),
            .up_off = ec_file_offset(u_e->part, u_e->offset),
            .up_bytes = u_e->expert_stride ? u_e->expert_stride : (uint32_t)(u_e->size / (uint64_t)m->n_expert),
            .down_off = ec_file_offset(d_e->part, d_e->offset),
            .down_bytes = d_e->expert_stride ? d_e->expert_stride : (uint32_t)(d_e->size / (uint64_t)m->n_expert),
        };
        if (il == m->head) {
            l->expert_bytes_gate = specs[il].gate_bytes;
            l->expert_bytes_up = specs[il].up_bytes;
            l->expert_bytes_down = specs[il].down_bytes;
            l->mem_gate = map_shared(g_e->size);
            l->mem_up = map_shared(u_e->size);
            l->mem_down = map_shared(d_e->size);
            l->mem_bytes[0] = g_e->size;
            l->mem_bytes[1] = u_e->size;
            l->mem_bytes[2] = d_e->size;
            read_full(m->part_fd[g_e->part], l->mem_gate, g_e->size, g_e->offset);
            read_full(m->part_fd[u_e->part], l->mem_up, u_e->size, u_e->offset);
            read_full(m->part_fd[d_e->part], l->mem_down, d_e->size, d_e->offset);
            m->resident += g_e->size + u_e->size + d_e->size;
        }
    }
#undef F32
#undef MAT
#undef MAT_INTO

    // The state of every slot, by the kind's descriptor (src/state.c).
    for (int i = 0; i <= m->n_slots; i++) {
        slot_state *st = &m->slots[i];
        if (st->kind < 0) continue;
        const state_ops *ops = state_ops_for(st->kind);
        ops->alloc(m, st);
        m->n_recurrent += ops->recurrent;
    }

    if (m->hc) {
        m->out_hc_norm = load_f32(m, g, arch_tensor_name(m->arch, buf, sizeof buf, 0, ARCH_T_OUT_HC_NORM));
        load_matrix(m, g, arch_tensor_name(m->arch, buf, sizeof buf, 0, ARCH_T_OUT_HC_DOWN), &m->out_hc_down);
        load_matrix(m, g, arch_tensor_name(m->arch, buf, sizeof buf, 0, ARCH_T_OUT_HC_UP), &m->out_hc_up);
    } else if (m->nc.enabled) {
        m->output_norm = load_f32_from(m, g, -1, arch_tensor_name(m->arch, buf, sizeof buf, 0, ARCH_T_OUTPUT_NORM));
        m->hc_head_read = load_f32_from(m, g, -1, arch_tensor_name(m->arch, buf, sizeof buf, 0, ARCH_T_HC_HEAD_READ));
    } else {
        m->output_norm = load_f32(m, g, arch_tensor_name(m->arch, buf, sizeof buf, 0, ARCH_T_OUTPUT_NORM));
    }
    load_matrix(m, g, arch_tensor_name(m->arch, buf, sizeof buf, 0, ARCH_T_OUTPUT), &m->output);
    if (m->draft) m->draft->load(m, g, p->n_ubatch);
    if (m->arch->extra) m->arch->extra->alloc(m);
    if (m->hc && m->ple_layer >= 0) { // the n-gram table: its own descriptor on part 2, O_DIRECT reads (src/model_ple.c)
        const gguf_tensor *tab = need_tensor(g, arch_tensor_name(m->arch, buf, sizeof buf, 0, ARCH_T_PLE_TABLE));
        const size_t row = gguf_row_bytes(tab->type, tab->ne[0]);
        if ((tab->type != T_IQ4_NL && tab->type != T_Q8_0 && tab->type != T_BF16) || tab->ne[0] != m->ple_row || (uint64_t)tab->ne[1] < m->ple.vocab[m->ple.n_heads - 1] + m->ple.off[m->ple.n_heads - 1])
            die("%s: the table is not rows of %d IQ4_NL, Q8_0 or BF16 values that cover the heads", buf, m->ple_row);
        m->ple_type = tab->type;
        m->ple_rd = ple_reader_open(gguf_part_path(g, tab->part), tab->offset, row, (uint64_t)tab->ne[1], p->n_threads, 16384, 1);
    }

    create_caches(m, g, path, p->expert_cache_bytes, specs);
#ifdef SLUICE_SYCL
    // Start small (E5.4): the cache is released from the start, its regrow is begun by the caller; a fixed cache then makes only the pieces of the small size now.
    if (p->start_cache_bytes && sy_available()) {
        for (int i = 0; i < m->n_caches; i++) {
            const expert_stats s = ec_stats(m->caches[i]);
            m->released |= ec_start_small(m->caches[i], pool_slots(m, i, p->start_cache_bytes, s.slot_bytes));
        }
        m->starting = m->released;
    }
    // A fixed cache (no governor) imports all its pieces now, so no import stalls the GPU during a prompt; with the governor they grow lazily.
    if (p->fixed_cache && sy_available())
        for (int i = 0; i < m->n_caches; i++) ec_preallocate(m->caches[i]);
#endif
    m->expert_counts = xcalloc((size_t)m->n_layer * (size_t)m->n_expert, sizeof(uint32_t));
    m->head_used = xcalloc((size_t)m->n_expert, 1);
    if (g->hotlist_counts && g->hotlist_layers == m->n_layer && g->hotlist_experts == m->n_expert) {
        const size_t hn = (size_t)m->n_layer * (size_t)m->n_expert;
        m->hot_counts = xmalloc(hn * sizeof *m->hot_counts);
        memcpy(m->hot_counts, g->hotlist_counts, hn * sizeof *m->hot_counts);
        m->pre_state = 1;
    }
    free(specs);
    free(layer_kind);

    m->arena_cap = (size_t)1 << 36; // virtual reservation
    m->arena = mmap(NULL, m->arena_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m->arena == MAP_FAILED) die_errno("mmap scratch arena");

    if (m->n_rot > 0) m->rope_table = xaligned((size_t)m->n_rot * sizeof(float));
    m->kv_tokens = xmalloc((size_t)p->n_ctx * sizeof(int));
    m->attn_scores = xcalloc((size_t)p->n_threads, sizeof *m->attn_scores);
    for (int i = 0; i < p->n_threads; i++) m->attn_scores[i] = xaligned((size_t)p->n_ctx * (size_t)attn_group_padded(m) * sizeof(float));
    m->draft_max = p->draft_max;
    m->dump_attn = p->dump_attn;
    if (p->gpu) m->gpu = gpu_create(m);
    // Rollback points for the verify decodes (--draft-max is at most 62), allocated (and imported into the GPU) once now, never during a GPU decode.
    if (m->gpu && m->gpu_rollback && p->mtp && p->draft_max > 0) ensure_snapshots(m, p->draft_max);
    return m;
}

static void free_snapshots(model *m);

void model_free(model *m) {
    gpu_destroy(m->gpu);
    lora_free(m->lora);
    free(m->sched);
    pool_destroy(m->pool);
    for (int i = 0; i < m->n_caches; i++) ec_destroy(m->caches[i]);
    free(m->caches);
    free(m->layer_cache);
    free(m->layer_local);
    free(m->visit_cache);
    free(m->visit_local);
    free(m->layer_visit0);
    free(m->cache_share);
    free(m->cache_boost);
    free(m->cache_rest);
    free(m->expert_counts);
    free(m->hot_counts);
    free(m->pre_ids);
    free(m->pre_n);
    free(m->pre_pos);
    for (int k = 0; k < m->n_part_fd; k++) close(m->part_fd[k]);
    free(m->part_fd);
    model_q4_ple_pre_free(m);
    ple_reader_close(m->ple_rd);
    munmap(m->arena, m->arena_cap);
    for (int i = 0; i < m->n_threads; i++) free(m->attn_scores[i]);
    free(m->attn_scores);
    free(m->head_used);
    free(m->rope_table);
    free(m->kv_tokens);
    if (m->draft) m->draft->free(m);
    free_snapshots(m);
    for (int il = 0; il < m->n_load; il++) {
        layer *l = &m->layers[il];
        if (l->mem_gate) unmap_shared(l->mem_gate, l->mem_bytes[0]);
        if (l->mem_up) unmap_shared(l->mem_up, l->mem_bytes[1]);
        if (l->mem_down) unmap_shared(l->mem_down, l->mem_bytes[2]);
    }
    if (m->draft_fd >= 0) close(m->draft_fd);
    if (m->draft_g) gguf_close(m->draft_g);
    for (int i = 0; i <= m->n_slots; i++)
        if (m->slots[i].kind >= 0) state_ops_for(m->slots[i].kind)->free(m, &m->slots[i]);
    free(m->slots);
    unmap_shared(m->res, m->res_cap);
    steer_free(m->steer);
    free(m->layers);
    free(m);
}

int model_n_vocab(const model *m) { return m->n_vocab; }
int model_n_past(const model *m) { return m->n_past; }
int model_n_threads(const model *m) { return m->n_threads; }
int model_n_ctx(const model *m) { return m->n_ctx; }
int model_n_embd(const model *m) { return m->n_embd; }
int model_h_width(const model *m) { return m->h_width; }
int model_mtp_experts_used(const model *m) {
    int used = 0;
    for (int e = 0; e < m->n_expert; e++) used += m->head_used[e];
    return used;
}
expert_stats model_expert_stats(const model *m) {
    expert_stats t = {0};
    for (int i = 0; i < m->n_caches; i++) {
        const expert_stats s = ec_stats(m->caches[i]);
        t.hits += s.hits;
        t.misses += s.misses;
        t.evictions += s.evictions;
        t.bytes_read += s.bytes_read;
        t.io_seconds += s.io_seconds;
        t.prefetched += s.prefetched;
        t.prefetch_used += s.prefetch_used;
        t.prefetch_bytes += s.prefetch_bytes;
        t.prefetch_seconds += s.prefetch_seconds;
        t.prefetch_wait_seconds += s.prefetch_wait_seconds;
        t.pool_bytes += (size_t)s.slots * s.slot_bytes;
        t.used_bytes += (size_t)s.slots_used * s.slot_bytes;
    }
    return t;
}
size_t model_resident_bytes(const model *m) { return m->resident; }

// ---- memory by kind (E5.1) -------------------------------------------------------------------------------------------------------------------

int model_mem_items(const model *m, mem_item *out) {
    int n = 0;
    const size_t state = (size_t)m->n_recurrent * (m->conv_bytes + m->dn_bytes);
    // The resident region is locked whole (res_cap, of which res_used is handed out): its weights are what is not the recurrent state in the used part, and the
    // unused tail (the bound of resident_bound over the tensors actually loaded) is locked too, so it has its own line.
    const size_t res_used_t = mem_touched(m->res, m->res_used);
    out[n++] = (mem_item){"resident weights", m->res_used - state, res_used_t > state ? res_used_t - state : 0, 1};
    out[n++] = (mem_item){"recurrent state", state, state, 1};
    out[n++] = (mem_item){"resident region, unused tail", m->res_cap - m->res_used, mem_touched((char *)m->res + m->res_used, m->res_cap - m->res_used), 1};
    if (m->draft) {
        const layer *h = &m->layers[m->head];
        uint64_t a = 0, t = 0;
        for (int i = 0; i < 3; i++) {
            const uint8_t *p = i == 0 ? h->mem_gate : i == 1 ? h->mem_up : h->mem_down;
            a += h->mem_bytes[i];
            t += mem_touched(p, h->mem_bytes[i]);
        }
        out[n++] = (mem_item){"MTP head experts", a, t, 1};
    }
    size_t kva, kvt, sna, snt;
    state_mem(m, &kva, &kvt, &sna, &snt);
    out[n++] = (mem_item){"KV cache", kva, kvt, 1};
    out[n++] = (mem_item){m->gpu_rollback ? "snapshots (drafting)" : "snapshots (drafting, heap)", sna, snt, m->gpu_rollback}; // shared (locked) only with a GPU rollback backend
    size_t eca = 0, ect = 0;
    for (int i = 0; i < m->n_caches; i++) {
        size_t a, t;
        ec_mem_usage(m->caches[i], &a, &t);
        eca += a;
        ect += t;
    }
    out[n++] = (mem_item){"expert cache", eca, ect, 1};
    size_t acta = 0, actt = 0, gheap = 0;
    if (m->gpu) gpu_mem(m->gpu, &acta, &actt, &gheap);
    out[n++] = (mem_item){"activations (GPU)", acta, actt, 1};
    out[n++] = (mem_item){"scratch arena (virtual)", m->arena_cap, mem_touched(m->arena, m->arena_cap), 0};
    const size_t E = (size_t)m->n_expert;
    size_t other = (size_t)m->n_threads * (size_t)m->n_ctx * (size_t)attn_group_padded(m) * sizeof(float) + (size_t)m->n_ctx * sizeof(int) + (size_t)m->n_rot * sizeof(float) +
                   (size_t)m->n_layer * E * sizeof(uint32_t) + E + (m->mtp_pending ? (size_t)m->h_width * sizeof(float) + (size_t)(m->n_ubatch + 1) * (size_t)m->h_width * sizeof(float) : 0) +
                   (size_t)m->n_load * sizeof(layer) + (size_t)(m->n_slots + 1) * sizeof(slot_state) + (size_t)ARCH_MAX_STEPS * sizeof(arch_step) + // the layer, slot and schedule arrays
                   (size_t)m->n_layer * (3 * sizeof(int) + sizeof(double)) + (size_t)m->n_sched * 2 * sizeof(int) + gheap;                        // the cache maps, the GPU backend's heap arrays
    out[n++] = (mem_item){"other host buffers", other, other, 0};
    return n;
}

static double gib(uint64_t b) { return (double)b / (1 << 30); }

static void proc_kb(const char *file, const char *key, double *gib_out) {
    *gib_out = -1;
    FILE *f = fopen(file, "r");
    if (!f) return;
    char line[256], fmt[64];
    unsigned long long kb;
    snprintf(fmt, sizeof fmt, "%s: %%llu kB", key);
    while (fgets(line, sizeof line, f))
        if (sscanf(line, fmt, &kb) == 1) { *gib_out = (double)kb / (1 << 20); break; }
    fclose(f);
}

void model_mem_report(const model *m, const char *extra_kind, uint64_t extra_bytes, char *buf, size_t cap) {
    mem_item it[MEM_MAX_ITEMS];
    int n = model_mem_items(m, it);
    if (extra_kind) it[n++] = (mem_item){extra_kind, extra_bytes, extra_bytes, 0};
    size_t off = 0;
#define ADD(...) do { if (off < cap) off += (size_t)snprintf(buf + off, cap - off, __VA_ARGS__); } while (0)
    ADD("memory by kind (resident now / allocated)\n");
    if (m->starting) ADD("  (the expert cache started small and is growing to its size)\n");
    else if (model_cache_given_back(m)) ADD("  (the expert cache is given back while idle: %.0f MiB; it comes back at the next input)\n", (double)m->released_bytes / (1 << 20));
    else if (m->released) ADD("  (the expert cache is being regrown after an idle release)\n");
    uint64_t locked = 0, all = 0; // locked: allocated bytes of the locked kinds (mlock counts a locked range whole, touched or not); all: resident bytes
    for (int i = 0; i < n; i++) {
        ADD("  %-30s %7.2f GiB / %7.2f GiB%s\n", it[i].kind, gib(it[i].touched), gib(it[i].alloc), it[i].locked ? "  locked" : "");
        all += it[i].touched;
        if (it[i].locked) locked += it[i].alloc;
    }
    double vmrss, vmlck;
    proc_kb("/proc/self/status", "VmRSS", &vmrss);
    proc_kb("/proc/self/status", "VmLck", &vmlck);
    ADD("  locked kinds %.2f GiB allocated, VmLck %.2f GiB, difference %+.2f GiB (mlock counts a locked range whole)\n", gib(locked), vmlck, vmlck - gib(locked));
    ADD("  all kinds    %.2f GiB resident, VmRSS %.2f GiB, difference %+.2f GiB (the difference: what is not counted above: the tokenizer tables, the profile and settings, the prompt text, the C library's heap overhead, the binary and its libraries, the GPU runtime, the page cache of file reads)\n", gib(all), vmrss, vmrss - gib(all));
    size_t total, live;
    gpu_import_counts(&total, &live);
    ADD("  GPU imports  %zu live of %zu made, %.2f GiB (views of the locked memory above, not extra)\n", live, total, gib(gpu_import_live_bytes()));
#undef ADD
}

ple_stats model_ple_stats(const model *m) { return m->ple_rd ? ple_reader_stats(m->ple_rd) : (ple_stats){0}; }

model_timers model_get_timers(const model *m) {
    model_timers t = m->t;
    t.io = model_expert_stats(m).io_seconds;
    const pool_stats ps = pool_get_stats(m->pool);
    t.pool_wake = ps.wake_seconds;
    t.pool_wait = ps.wait_seconds;
    t.pool_wall = ps.wall_seconds;
    t.pool_busy = ps.busy_seconds;
    t.pool_runs = ps.runs;
    return t;
}

void model_reset(model *m) {
    model_q4_ple_pre_settle(m); // N1: an n-gram read-ahead is dropped
    for (int i = 0; i < m->n_slots; i++)
        if (m->slots[i].kind >= 0 && state_ops_for(m->slots[i].kind)->recurrent) state_ops_for(m->slots[i].kind)->reset(m, &m->slots[i]);
    if (m->arch->extra) m->arch->extra->reset(m);
    m->n_past = 0;
    m->n_kept = 0;
    if (m->draft) m->draft->reset(m);
}

static int piece_log(void) {
    static int on = -1;
    if (on < 0) on = getenv("SLUICE_PIECE_LOG") != NULL;
    return on;
}
static long n_decodes; // model_decode_rows calls so far, for the piece log

void model_set_cache_budget(model *m, size_t bytes) {
    if (m->decoding) { // the governor's tick runs between the layers of a forward: the cache is resized at the end of the decode, not under the read-ahead
        m->deferred_budget = bytes;
        m->has_deferred = 1;
        return;
    }
    if (m->released) return; // given back while idle or being regrown (or the cache is starting small): the governor (this is its only door) changes nothing; the regrow takes its budget (regrow_cap)
    int changed = 0;
    for (int i = 0; i < m->n_caches; i++) {
        const expert_stats s = ec_stats(m->caches[i]);
        ec_set_slots(m->caches[i], pool_slots(m, i, bytes, s.slot_bytes));
        if (ec_stats(m->caches[i]).slots != s.slots) changed = 1; // the limit after the clamps of ec_set_slots
    }
    m->resizes += changed;
    if (piece_log()) {
        const expert_pieces p = model_cache_pieces(m);
        if (p.pending) fprintf(stderr, "pieces: decode %ld: shrink to %zu MiB, %d pending, %d live, none freed here\n", n_decodes, bytes >> 20, p.pending, p.live);
    }
}

static size_t cache_resident(const model *m) {
    size_t t = 0;
    for (int i = 0; i < m->n_caches; i++) {
        size_t a, r;
        ec_mem_usage(m->caches[i], &a, &r);
        t += r;
    }
    return t;
}

static int idle_log(void) {
    static int on = -1;
    if (on < 0) on = getenv("SLUICE_TEST_IDLE_LOG") != NULL;
    return on;
}
static int gov_log(void) {
    static int on = -1;
    if (on < 0) on = getenv("SLUICE_GOV_LOG") != NULL;
    return on;
}
static double regrow_t0;
static double rel_map0, rel_imp0; // the piece times at the release: a regrow reports what it made since
static unsigned long long rel_n0;

size_t model_release_cache(model *m, size_t floor_bytes) {
    const double t_rel = now_sec();
    if (m->decoding) die("model_release_cache inside a decode: the GPU is not idle");
    if (m->released) { // a regrow that was begun and not awaited (a key, a command) is completed first, then the cache is given back again
        if (!m->regrowing) return (size_t)-1;
        model_regrow_wait(m);
    }
    for (int i = 0; i < m->n_caches; i++)
        if (ec_n_pinned(m->caches[i])) return (size_t)-1;
    const size_t before = cache_resident(m);
    for (int i = 0; i < m->n_caches; i++) {
        const expert_stats s = ec_stats(m->caches[i]);
        ec_idle_release(m->caches[i], pool_slots(m, i, floor_bytes, s.slot_bytes));
    }
    m->released = 1;
    model_trim_scratch(m);
    const size_t after = cache_resident(m);
    m->released_bytes = before > after ? before - after : 0;
    if (idle_log()) ec_piece_times(&rel_map0, &rel_imp0, &rel_n0);
    if (idle_log()) fprintf(stderr, "idle: release took %.3f s\n", now_sec() - t_rel);
    return before > after ? before - after : 0;
}

void model_set_regrow_hooks(model *m, size_t (*cap)(void *ctx), void (*done)(void *ctx), void *ctx) {
    m->regrow_cap = cap;
    m->regrow_done = done;
    m->regrow_ctx = ctx;
}

void model_regrow_start_to(model *m, size_t max_bytes) {
    if (!m->released || m->regrowing) return; // already under way: the clock and the begin are not repeated
    if (!max_bytes && m->regrow_cap) max_bytes = m->regrow_cap(m->regrow_ctx); // the governor's budget, whoever starts the regrow (a key, a turn, a decode)
    regrow_t0 = now_sec();
    for (int i = 0; i < m->n_caches; i++) {
        int cap = 0;
        if (max_bytes) {
            const expert_stats s = ec_stats(m->caches[i]);
            cap = pool_slots(m, i, max_bytes, s.slot_bytes);
            if (cap < 1) cap = 1;
        }
        ec_regrow_begin(m->caches[i], cap);
        if (idle_log()) {
            const expert_stats es = ec_stats(m->caches[i]);
            const expert_pieces ep = ec_pieces(m->caches[i]);
            fprintf(stderr, "idle: cache %d regrows to %d of its %d slots (the budget's cap %d), %d pieces for that limit, %d live now\n", i, es.slots, ep.slots_per_piece ? ep.limit_pieces * ep.slots_per_piece : 0, cap, ep.limit_pieces, ep.live);
        }
    }
    m->regrowing = 1;
    if (idle_log()) {
        if (max_bytes) fprintf(stderr, "idle: regrow to at most %.0f MiB started\n", (double)max_bytes / (1 << 20));
        else fprintf(stderr, "idle: regrow to the size before the release started\n");
    }
}

void model_regrow_start(model *m) { model_regrow_start_to(m, 0); }

void model_regrow_wait(model *m) {
    if (!m->released) return;
    if (!m->regrowing) model_regrow_start(m); // released and not begun (a decode or a turn comes first): begin it now
    const double t_w = now_sec();
    for (int i = 0; i < m->n_caches; i++) ec_regrow_wait(m->caches[i]);
    if (idle_log()) fprintf(stderr, "idle: regrow ready %.3f s after it started (waited %.3f s)\n", now_sec() - (regrow_t0 > 0 ? regrow_t0 : t_w), now_sec() - t_w);
    if (idle_log()) {
        double ms, is;
        unsigned long long n;
        ec_piece_times(&ms, &is, &n);
        fprintf(stderr, "idle: this regrow made %llu pieces: %.2f s in mmap+mlock and %.2f s in the import (summed over the allocator threads)\n", n - rel_n0, ms - rel_map0, is - rel_imp0);
    }
    regrow_t0 = 0;
    m->released = 0;
    m->regrowing = 0;
    m->starting = 0;
    if (m->regrow_done) m->regrow_done(m->regrow_ctx);
}

void model_regrow_cache(model *m) {
    model_regrow_start(m);
    model_regrow_wait(m);
}

int model_cache_released(const model *m) { return m->released; }
int model_cache_starting(const model *m) { return m->starting; }
int model_cache_given_back(const model *m) { return m->released && !m->regrowing && !m->starting; }
size_t model_cache_released_bytes(const model *m) { return m->released_bytes; }

void model_cache_piece_bytes(const model *m, size_t *live_bytes, uint64_t *freed_bytes) {
    *live_bytes = 0;
    *freed_bytes = 0;
    for (int i = 0; i < m->n_caches; i++) {
        const expert_pieces p = ec_pieces(m->caches[i]);
        *live_bytes += (size_t)p.live * p.piece_bytes;
        *freed_bytes += p.freed * p.piece_bytes;
    }
}

void model_cache_outside_rss(const model *m, size_t *live_bytes, uint64_t *freed_bytes) {
    *live_bytes = 0;
    *freed_bytes = 0;
    for (int i = 0; i < m->n_caches; i++) {
        const expert_pieces p = ec_pieces(m->caches[i]);
        if (!p.outside_rss) continue;
        *live_bytes += (size_t)p.live * p.piece_bytes;
        *freed_bytes += p.freed * p.piece_bytes;
    }
}

expert_pieces model_cache_pieces(const model *m) {
    expert_pieces t = {0};
    for (int i = 0; i < m->n_caches; i++) {
        const expert_pieces p = ec_pieces(m->caches[i]);
        t.shared |= p.shared;
        t.live += p.live;
        t.pending += p.pending;
        t.allocated += p.allocated;
        t.freed += p.freed;
        t.limit_pieces += p.limit_pieces;
    }
    return t;
}

void model_cache_limits(const model *m, size_t *min_bytes, size_t *max_bytes) {
    *min_bytes = *max_bytes = 0;
    for (int i = 0; i < m->n_caches; i++) {
        const expert_stats s = ec_stats(m->caches[i]);
        *min_bytes += (size_t)m->n_expert * s.slot_bytes;
        *max_bytes += (size_t)s.max_slots * s.slot_bytes;
    }
}

int model_cache_resizes(const model *m) { return m->resizes; }
int model_n_pools(const model *m) { return m->n_caches; }
uint64_t model_pool_quota_batches(const model *m, int i) { return ec_stats(m->caches[i]).quota_batches; }
void model_pool_slots(const model *m, int i, int *slots, int *max_slots) {
    const expert_stats s = ec_stats(m->caches[i]);
    *slots = s.slots;
    *max_slots = s.max_slots;
}

size_t model_cache_resident(const model *m) {
    size_t total = 0;
    for (int i = 0; i < m->n_caches; i++) {
        const expert_stats s = ec_stats(m->caches[i]);
        const expert_pieces p = ec_pieces(m->caches[i]);
        // Shared pieces are resident whole once imported (the import zero-fills them), whatever their slots hold: the cache's part of the process is the pieces made, not the slots in
        // use (a regrow or a preallocation makes pieces ahead of use, and counting slots made the rest of the process look 13 GiB large: E5.5).
        total += p.shared ? (size_t)p.live * p.piece_bytes : (size_t)s.slots_used * s.slot_bytes;
    }
    return total;
}

void model_set_tick(model *m, void (*fn)(void *), void *ctx) {
    m->tick = fn;
    m->tick_ctx = ctx;
}

void model_trim_scratch(model *m) {
    if (madvise(m->arena, m->arena_cap, MADV_DONTNEED)) die_errno("madvise scratch");
    m->n_h = 0;
}

typedef struct {
    char magic[8];
    uint64_t identity;
    uint32_t n_layer, n_expert, crc, pad;
} counts_header;

static const char COUNTS_MAGIC[8] = "ENGEC01";

const char *model_counts_load(model *m, const char *path, uint64_t identity) {
    FILE *f = fopen(path, "rb");
    if (!f) return errno == ENOENT ? NULL : strerror(errno);
    const size_t n = (size_t)m->n_layer * (size_t)m->n_expert;
    uint32_t *counts = xmalloc(n * sizeof(uint32_t));
    counts_header h;
    const char *err = NULL;
    if (fread(&h, sizeof h, 1, f) != 1 || memcmp(h.magic, COUNTS_MAGIC, sizeof COUNTS_MAGIC)) err = "not an expert counts file";
    else if (h.identity != identity) err = "made for another model file";
    else if (h.n_layer != (uint32_t)m->n_layer || h.n_expert != (uint32_t)m->n_expert) err = "made for another layout";
    else if (fread(counts, sizeof(uint32_t), n, f) != n) err = "file is truncated";
    else if (crc32c(counts, n * sizeof(uint32_t)) != h.crc) err = "file is corrupt";
    if (!err) memcpy(m->expert_counts, counts, n * sizeof(uint32_t));
    free(counts);
    fclose(f);
    return err;
}

void model_counts_save(const model *m, const char *path, uint64_t identity) {
    const size_t n = (size_t)m->n_layer * (size_t)m->n_expert;
    counts_header h = {.identity = identity, .n_layer = (uint32_t)m->n_layer, .n_expert = (uint32_t)m->n_expert};
    memcpy(h.magic, COUNTS_MAGIC, sizeof COUNTS_MAGIC);
    h.crc = crc32c(m->expert_counts, n * sizeof(uint32_t));
    FILE *f = fopen(path, "wb");
    if (!f) die_errno("open %s", path);
    if (fwrite(&h, sizeof h, 1, f) != 1 || fwrite(m->expert_counts, sizeof(uint32_t), n, f) != n || fclose(f)) die_errno("write %s", path);
}

typedef struct {
    uint32_t count;
    int layer, expert;
} hot_expert;

static int cmp_hot(const void *pa, const void *pb) {
    const hot_expert *a = pa, *b = pb;
    if (a->count != b->count) return a->count > b->count ? -1 : 1;
    if (a->layer != b->layer) return a->layer - b->layer;
    return a->expert - b->expert;
}

size_t model_preload(model *m, size_t bytes) {
    const int E = m->n_expert;
    hot_expert *hot = xmalloc((size_t)m->n_layer * (size_t)E * sizeof *hot);
    int n_hot = 0;
    for (int il = 0; il < m->n_layer; il++)
        for (int e = 0; e < E; e++) {
            const uint32_t count = m->expert_counts[(size_t)il * (size_t)E + (size_t)e];
            if (count) hot[n_hot++] = (hot_expert){count, il, e};
        }
    qsort(hot, (size_t)n_hot, sizeof *hot, cmp_hot);

    int *free_slots = xmalloc((size_t)m->n_caches * sizeof(int));
    for (int i = 0; i < m->n_caches; i++) {
        const expert_stats s = ec_stats(m->caches[i]);
        free_slots[i] = s.slots - s.slots_used;
    }
    int *ids = xmalloc((size_t)m->n_layer * (size_t)E * sizeof(int));
    int *n_ids = xcalloc((size_t)m->n_layer, sizeof(int));
    size_t loaded = 0;
    for (int i = 0; i < n_hot; i++) {
        const int il = hot[i].layer, pc = m->layer_cache[il];
        if (pc < 0) continue;
        const size_t slot = ec_stats(m->caches[pc]).slot_bytes;
        if (free_slots[pc] == 0 || loaded + slot > bytes) continue;
        free_slots[pc]--;
        loaded += slot;
        ids[il * E + n_ids[il]++] = hot[i].expert;
    }
    expert_ptrs *ptrs = xmalloc((size_t)E * sizeof *ptrs);
    for (int il = 0; il < m->n_layer; il++) {
        if (!n_ids[il]) continue;
        expert_cache *c = m->caches[m->layer_cache[il]];
        ec_acquire(c, m->layer_visit0[il], ids + il * E, n_ids[il], 0, ptrs); // a layer's first visit
        ec_release(c);
    }
    free(ptrs);
    free(n_ids);
    free(ids);
    free(free_slots);
    free(hot);
    return loaded;
}

const char *model_arch_name(const model *m) { return m->arch->name; }

int model_has_hot_list(const model *m) { return m->hot_counts != NULL; }

int model_hot_list_load(model *m, const char *path, char *err, size_t errsz) {
    FILE *f = fopen(path, "r");
    if (!f) { snprintf(err, errsz, "cannot open %s", path); return -1; }
    const size_t n = (size_t)m->n_layer * (size_t)m->n_expert;
    uint32_t *c = xcalloc(n, sizeof *c);
    char line[256];
    int ok_dims = 1;
    size_t rows = 0;
    while (fgets(line, sizeof line, f)) {
        int nl, ne, il, e;
        unsigned long long v;
        if (line[0] == '#') {
            if (sscanf(line, "# layers %d experts %d", &nl, &ne) == 2 && (nl != m->n_layer || ne != m->n_expert)) ok_dims = 0;
            continue;
        }
        if (sscanf(line, "%d %d %llu", &il, &e, &v) != 3 || il < 0 || il >= m->n_layer || e < 0 || e >= m->n_expert) continue;
        c[(size_t)il * (size_t)m->n_expert + (size_t)e] = v > UINT32_MAX ? UINT32_MAX : (uint32_t)v;
        rows++;
    }
    fclose(f);
    if (!ok_dims || !rows) {
        free(c);
        snprintf(err, errsz, !rows ? "%s lists no experts" : "%s is for another layer or expert count", path);
        return -1;
    }
    free(m->hot_counts);
    m->hot_counts = c;
    m->pre_state = 1;
    return 0;
}

void model_preload_start(model *m) {
    if (m->pre_state == 1) m->pre_state = 2; // planned at its first step: the pools' room is known only when the cache has grown
}

size_t model_preload_loaded(const model *m) { return m->pre_loaded; }

void model_preload_cancel(model *m) {
    if (m->pre_state == 2) m->pre_state = 3;
}

int model_regrow_ready(const model *m) {
    if (!m->released) return 1;
    if (!m->regrowing) return 0;
    for (int i = 0; i < m->n_caches; i++)
        if (!ec_regrow_ready(m->caches[i])) return 0;
    return 1;
}

// The plan, as model_preload makes it: the listed experts by count (then layer, expert) while their pool has a free slot, layer by layer in rank order.
static void preload_plan(model *m) {
    const int E = m->n_expert;
    hot_expert *hot = xmalloc((size_t)m->n_layer * (size_t)E * sizeof *hot);
    int n_hot = 0;
    for (int il = 0; il < m->n_layer; il++)
        for (int e = 0; e < E; e++) {
            const uint32_t count = m->hot_counts[(size_t)il * (size_t)E + (size_t)e];
            if (count) hot[n_hot++] = (hot_expert){count, il, e};
        }
    qsort(hot, (size_t)n_hot, sizeof *hot, cmp_hot);
    int *free_slots = xmalloc((size_t)m->n_caches * sizeof(int));
    for (int i = 0; i < m->n_caches; i++) {
        const expert_stats s = ec_stats(m->caches[i]);
        free_slots[i] = s.slots - s.slots_used;
    }
    m->pre_ids = xmalloc((size_t)m->n_layer * (size_t)E * sizeof(int));
    m->pre_n = xcalloc((size_t)m->n_layer, sizeof(int));
    m->pre_pos = xcalloc((size_t)m->n_layer, sizeof(int));
    m->pre_bytes = 0;
    for (int i = 0; i < n_hot; i++) {
        const int il = hot[i].layer, pc = m->layer_cache[il];
        if (pc < 0) continue;
        if (free_slots[pc] == 0) continue;
        free_slots[pc]--;
        m->pre_bytes += ec_stats(m->caches[pc]).slot_bytes;
        m->pre_ids[il * E + m->pre_n[il]++] = hot[i].expert;
    }
    free(free_slots);
    free(hot);
    m->pre_il = 0;
    m->pre_t0 = now_sec();
}

int model_preload_step(model *m, int max_experts) {
    if (m->pre_state != 2) return 0;
    if (m->decoding) die("model_preload_step inside a decode: the GPU is not idle");
    if (m->released) { // the cache is growing at start: wait for the pieces, never make them here. A cache given back by an idle release is the user's to regrow: the preload ends
        if (!m->starting) { m->pre_state = 3; return 0; }
        if (!model_regrow_ready(m)) return 2;
        model_regrow_wait(m);
    }
    if (!m->pre_ids) preload_plan(m);
    const int E = m->n_expert;
    while (m->pre_il < m->n_layer) {
        const int il = m->pre_il;
        if (m->layer_cache[il] < 0) { m->pre_il++; continue; }
        expert_cache *c = m->caches[m->layer_cache[il]];
        const expert_stats s = ec_stats(c);
        int n = m->pre_n[il] - m->pre_pos[il];
        const int room = s.slots - s.slots_used; // only free slots: a prompt that came first keeps what it loaded
        if (n > room) n = room;
        if (n > max_experts) n = max_experts;
        if (n <= 0) { m->pre_il++; continue; }
        expert_ptrs *ptrs = xmalloc((size_t)n * sizeof *ptrs);
        ec_acquire(c, m->layer_visit0[il], m->pre_ids + (size_t)il * (size_t)E + m->pre_pos[il], n, 0, ptrs);
        ec_release(c);
        free(ptrs);
        m->pre_pos[il] += n;
        m->pre_loaded += (size_t)n * s.slot_bytes;
        if (m->pre_pos[il] >= m->pre_n[il]) m->pre_il++;
        return 1;
    }
    m->pre_state = 3;
    if (idle_log() || gov_log()) fprintf(stderr, "preload: %.2f GiB of the hot list in %.2f s\n", (double)m->pre_loaded / (1 << 30), now_sec() - m->pre_t0);
    return 0;
}

// The rollback points of the recurrent slots (the kind's snap_alloc: shared memory when the GPU backend keeps them).
static void free_snapshots(model *m) {
    for (int i = 0; i < m->n_slots; i++)
        if (m->slots[i].kind >= 0 && state_ops_for(m->slots[i].kind)->recurrent) state_ops_for(m->slots[i].kind)->snap_free(m, &m->slots[i]);
    if (m->arch->extra) m->arch->extra->snap_free(m);
}

static void ensure_snapshots(model *m, int n_keep) {
    if (n_keep <= m->snap_cap) return;
    const int old_cap = m->snap_cap;
    free_snapshots(m);
    for (int i = 0; i < m->n_slots; i++)
        if (m->slots[i].kind >= 0 && state_ops_for(m->slots[i].kind)->recurrent) state_ops_for(m->slots[i].kind)->snap_alloc(m, &m->slots[i], n_keep);
    if (m->arch->extra) m->arch->extra->snap_alloc(m, n_keep);
    m->resident += (size_t)(n_keep - old_cap) * (size_t)m->n_recurrent * (m->conv_bytes + m->dn_bytes);
    m->snap_cap = n_keep;
}

void model_rollback(model *m, int n) {
    if (n <= 0 || n > m->n_kept) die("rollback of %d tokens: %d kept", n, m->n_kept);
    model_q4_ple_pre_settle(m); // N1: an n-gram read-ahead is dropped
    for (int i = 0; i < m->n_slots; i++)
        if (m->slots[i].kind >= 0 && state_ops_for(m->slots[i].kind)->recurrent) state_ops_for(m->slots[i].kind)->restore(m, &m->slots[i], n);
    if (m->arch->extra) m->arch->extra->restore(m, n);
    m->n_past -= n;
    if (m->draft) m->draft->rollback(m);
    m->n_kv_valid = m->n_past;
    m->n_kept = 0;
    m->n_h = 0;
}

struct model_state {
    int n_past;
    int *tokens;
    char *data;      // per recurrent layer, in layer order: conv, then dn
    size_t bytes;
};

model_state *model_state_new(const model *m) {
    model_state *s = xcalloc(1, sizeof *s);
    s->tokens = xmalloc((size_t)m->n_ctx * sizeof(int));
    s->bytes = (size_t)m->n_recurrent * (m->conv_bytes + m->dn_bytes) + (m->arch->extra ? m->arch->extra->state_bytes(m) : 0) + (m->draft ? m->draft->state_bytes(m) : 0); // the sum of the recurrent kinds' fixed_bytes
    s->data = xaligned(s->bytes);
    return s;
}

void model_state_free(model_state *s) {
    free(s->tokens);
    free(s->data);
    free(s);
}

void model_state_save(const model *m, model_state *s) {
    s->n_past = m->n_past;
    memcpy(s->tokens, m->kv_tokens, (size_t)m->n_past * sizeof(int));
    char *p = s->data;
    for (int i = 0; i < m->n_slots; i++) { // the recurrent slots in slot order, each as its kind saves it
        const slot_state *st = &m->slots[i];
        if (st->kind < 0 || !state_ops_for(st->kind)->recurrent) continue;
        const state_ops *ops = state_ops_for(st->kind);
        ops->save(m, st, p);
        p += ops->fixed_bytes(m);
    }
    if (m->arch->extra) { m->arch->extra->save(m, p); p += m->arch->extra->state_bytes(m); }
    if (m->draft) m->draft->state_save(m, p);
}

void *model_state_data(const model_state *s, size_t *bytes) {
    *bytes = s->bytes;
    return s->data;
}

void model_state_set_position(const model *m, model_state *s, int pos) {
    s->n_past = pos;
    memcpy(s->tokens, m->kv_tokens, (size_t)pos * sizeof(int));
}

const int *model_history(const model *m, int *n) {
    *n = m->n_kv_valid;
    return m->kv_tokens;
}

void model_set_history(model *m, const int *tokens, int n) {
    if (n > m->n_ctx) die("history of %d tokens exceeds context %d", n, m->n_ctx);
    model_q4_ple_pre_settle(m); // N1: an n-gram read-ahead is dropped (model_reset does it too)
    model_reset(m);
    if (n) memcpy(m->kv_tokens, tokens, (size_t)n * sizeof(int));
    m->n_kv_valid = n;
    m->n_h = 0;
}

// Bytes of one prompt-cache cell: the cell state of every slot (the schedule's attention slots, then the MTP head's), in slot order.
size_t model_kv_cell_bytes(const model *m) {
    size_t bytes = 0;
    for (int i = 0; i <= m->n_slots; i++)
        if (m->slots[i].kind >= 0) bytes += state_ops_for(m->slots[i].kind)->cell_bytes ? state_ops_for(m->slots[i].kind)->cell_bytes(m) : 0;
    return bytes;
}

// The file format stays per cell: for each slot with cell state, all keys, then all values.
void model_kv_cell_read(const model *m, int cell, void *out) {
    char *p = out;
    for (int i = 0; i <= m->n_slots; i++) {
        if (m->slots[i].kind < 0) continue;
        const state_ops *ops = state_ops_for(m->slots[i].kind);
        if (!ops->cell_bytes) continue;
        ops->cell_read(m, &m->slots[i], cell, p);
        p += ops->cell_bytes(m);
    }
}

void model_kv_cell_write(model *m, int cell, const void *in) {
    const char *p = in;
    for (int i = 0; i <= m->n_slots; i++) {
        if (m->slots[i].kind < 0) continue;
        const state_ops *ops = state_ops_for(m->slots[i].kind);
        if (!ops->cell_bytes) continue;
        ops->cell_write(m, &m->slots[i], cell, p);
        p += ops->cell_bytes(m);
    }
}

int model_state_load(model *m, const model_state *s) {
    model_q4_ple_pre_settle(m); // N1: an n-gram read-ahead is dropped, whether the state loads or not
    if (s->n_past > m->n_kv_valid || memcmp(s->tokens, m->kv_tokens, (size_t)s->n_past * sizeof(int)) != 0) return 0;
    const char *p = s->data;
    for (int i = 0; i < m->n_slots; i++) {
        slot_state *st = &m->slots[i];
        if (st->kind < 0 || !state_ops_for(st->kind)->recurrent) continue;
        const state_ops *ops = state_ops_for(st->kind);
        ops->load(m, st, p);
        p += ops->fixed_bytes(m);
    }
    if (m->arch->extra) { m->arch->extra->load(m, p); p += m->arch->extra->state_bytes(m); }
    if (m->draft) m->draft->state_load(m, p, s->n_past);
    m->n_past = s->n_past;
    m->n_kept = 0;
    m->n_h = 0;
    return 1;
}

void model_bench_fill_context(model *m, int n_cells) {
    if (m->n_past == 0) die("bench context fill needs at least one decoded token");
    if (n_cells < m->n_past || n_cells > m->n_ctx) die("bench context fill to %d: position is %d, context is %d", n_cells, m->n_past, m->n_ctx);
    for (int i = 0; i <= m->n_slots; i++)
        if (m->slots[i].kind >= 0 && state_ops_for(m->slots[i].kind)->cell_fill) state_ops_for(m->slots[i].kind)->cell_fill(m, &m->slots[i], m->n_past, n_cells);
    for (int r = m->n_past; r < n_cells; r++) m->kv_tokens[r] = m->kv_tokens[r % m->n_past];
    m->n_past = n_cells;
    if (m->draft) m->draft->fill(m, n_cells);
    m->n_kv_valid = n_cells;
    m->n_kept = 0;
}
void model_set_debug(model *m, FILE *layer_out, FILE *experts_out) { m->dbg_layer = layer_out; m->dbg_experts = experts_out; }
void model_set_attn_dump(model *m, FILE *out, int from_pos) { m->dbg_attn = out; m->dbg_attn_from = from_pos; }

// Header: n_past, head_dim, n_head, n_head_kv, attention layers. Then for each layer,
// keys [kh][cell][head_dim], then values [kh][slice][cell][MIX_DIMS_PER_TASK], both F16.
void model_dump_kv(const model *m, FILE *out) {
    int n_layers = 0;
    for (int i = 0; i < m->n_slots; i++) n_layers += m->slots[i].kind == ARCH_KIND_ATTN;
    const int hdr[5] = {m->n_past, m->head_dim, m->n_head, m->n_head_kv, n_layers};
    fwrite(hdr, sizeof hdr, 1, out);
    const int slices = m->head_dim / MIX_DIMS_PER_TASK;
    for (int i = 0; i < m->n_slots; i++) {
        const slot_state *st = &m->slots[i];
        if (st->kind != ARCH_KIND_ATTN) continue;
        for (int kh = 0; kh < m->n_head_kv; kh++) {
            fwrite(kv_key(m, st, kh, 0), 2, (size_t)m->n_past * (size_t)m->head_dim, out);
        }
        for (int kh = 0; kh < m->n_head_kv; kh++)
            for (int sl = 0; sl < slices; sl++) fwrite(kv_value(m, st, kh, sl, 0), 2, (size_t)m->n_past * MIX_DIMS_PER_TASK, out);
    }
}

//
// Matrix multiply: out[t][r] = dot(row r of m, in[t])
//

typedef struct {
    const matrix *w;
    int n;
    const float *in;
    float *out;
    uint8_t *q;
    size_t qbytes;
} mm_ctx;

static void mm_quant_task(void *arg, int task, int thread) {
    (void)thread;
    mm_ctx *c = arg;
    quant_input(c->w->t->type, c->in + (size_t)task * (size_t)c->w->n_in, c->q + (size_t)task * c->qbytes, c->w->n_in);
}

static void mm_row_task(void *arg, int task, int thread) {
    (void)thread;
    mm_ctx *c = arg;
    const matrix *w = c->w;
    int r0 = task * ROWS_PER_TASK;
    int r1 = r0 + ROWS_PER_TASK < w->n_out ? r0 + ROWS_PER_TASK : w->n_out;
    if (gguf_is_xe2(w->t->type)) {
        const uint32_t wt = w->t->type;
        const size_t rp0 = xe2_plane_row_bytes(wt, 0, w->n_in);
        const size_t rp1 = xe2_plane_row_bytes(wt, 1, w->n_in);
        const size_t rp2 = xe2_plane_row_bytes(wt, 2, w->n_in);
        if (c->n >= DOT4_MIN_INPUTS) {
            for (int r = r0; r < r1; r++) {
                const uint8_t *p0 = w->plane[0] + (size_t)r * rp0;
                const uint8_t *p1 = w->plane[1] + (size_t)r * rp1;
                const uint8_t *p2 = w->plane[2] ? w->plane[2] + (size_t)r * rp2 : NULL;
                int t = 0;
                for (; t + 4 <= c->n; t += 4) {
                    const void *in[4] = {c->q + (size_t)t * c->qbytes, c->q + (size_t)(t + 1) * c->qbytes,
                                         c->q + (size_t)(t + 2) * c->qbytes, c->q + (size_t)(t + 3) * c->qbytes};
                    float res[4];
                    xe2_dot4(wt, w->n_in, p0, p1, p2, in, res);
                    for (int j = 0; j < 4; j++) c->out[(size_t)(t + j) * (size_t)w->n_out + (size_t)r] = res[j];
                }
                for (; t < c->n; t++)
                    c->out[(size_t)t * (size_t)w->n_out + (size_t)r] = xe2_dot(wt, w->n_in, p0, p1, p2, c->q + (size_t)t * c->qbytes);
            }
            return;
        }
        for (int t = 0; t < c->n; t++) {
            const uint8_t *q = c->q + (size_t)t * c->qbytes;
            float *o = c->out + (size_t)t * (size_t)w->n_out;
            for (int r = r0; r < r1; r++)
                o[r] = xe2_dot(wt, w->n_in, w->plane[0] + (size_t)r * rp0, w->plane[1] + (size_t)r * rp1,
                               w->plane[2] ? w->plane[2] + (size_t)r * rp2 : NULL, q);
        }
        return;
    }
    if (c->n >= DOT4_MIN_INPUTS && w->dot4) {
        for (int r = r0; r < r1; r++) {
            const uint8_t *row = w->data + (size_t)r * w->row_bytes;
            int t = 0;
            for (; t + 4 <= c->n; t += 4) {
                const void *in[4] = {c->q + (size_t)t * c->qbytes, c->q + (size_t)(t + 1) * c->qbytes,
                                     c->q + (size_t)(t + 2) * c->qbytes, c->q + (size_t)(t + 3) * c->qbytes};
                float res[4];
                w->dot4(w->n_in, row, in, res);
                for (int j = 0; j < 4; j++) c->out[(size_t)(t + j) * (size_t)w->n_out + (size_t)r] = res[j];
            }
            for (; t < c->n; t++)
                c->out[(size_t)t * (size_t)w->n_out + (size_t)r] = w->dot(w->n_in, row, c->q + (size_t)t * c->qbytes);
        }
        return;
    }
    for (int t = 0; t < c->n; t++) {
        const uint8_t *q = c->q + (size_t)t * c->qbytes;
        float *o = c->out + (size_t)t * (size_t)w->n_out;
        for (int r = r0; r < r1; r++) o[r] = w->dot(w->n_in, w->data + (size_t)r * w->row_bytes, q);
    }
}

static void mat_mul(model *m, const matrix *w, const float *in, int n, float *out) {
    mm_ctx c = {.w = w, .n = n, .in = in, .out = out};
    c.qbytes = quant_input_bytes(w->t->type, w->n_in);
    c.q = arena_alloc(m, c.qbytes * (size_t)n);
    pool_run(m->pool, mm_quant_task, &c, n);
    pool_run(m->pool, mm_row_task, &c, (w->n_out + ROWS_PER_TASK - 1) / ROWS_PER_TASK);
    if (__builtin_expect(m->lora_active, 0) && w->t) lora_apply(m->lora, w->t->name, in, out, n);
}

// rms_norm(x) * w, per row of dim values.
static void rms_norm_mul(int dim, float *y, const float *x, const float *w, float eps) {
    double sum = 0;
    for (int i = 0; i < dim; i++) sum += (double)(x[i] * x[i]);
    const float scale = 1.0f / sqrtf((float)(sum / dim) + eps);
    if (w) for (int i = 0; i < dim; i++) y[i] = x[i] * scale * w[i];
    else for (int i = 0; i < dim; i++) y[i] = x[i] * scale;
}

//
// Gated DeltaNet
//

typedef struct {
    model *m;
    layer *l;
    slot_state *st; // the visit's state
    int n, n_keep;
    float *qkv;    // [n][inner + 2*groups*state], after conv and silu
    float *gamma;  // [n][vheads], exp argument
    float *beta;   // [n][vheads]
    float *out;    // [n][vheads][state]
} gdn_ctx;

static void gdn_task(void *arg, int h, int thread) {
    (void)thread;
    gdn_ctx *c = arg;
    model *m = c->m;
    const int S = m->ssm_state;
    const int G = m->ssm_groups;
    const int row = m->ssm_inner + 2 * G * S;
    float *state = c->st->dn_state + (size_t)h * (size_t)S * (size_t)S;
    const float scale = 1.0f / sqrtf((float)S);
    float delta[S];
    const size_t state_bytes = (size_t)S * (size_t)S * sizeof(float);
    const size_t snap_head = (size_t)h * state_bytes;

    if (c->n_keep == c->n) memcpy((char *)c->st->dn_snap + (size_t)(c->n - 1) * m->dn_bytes + snap_head, state, state_bytes);
    for (int t = 0; t < c->n; t++) {
        const float *base = c->qkv + (size_t)t * (size_t)row;
        const float *q = base + (h % G) * S;
        const float *k = base + G * S + (h % G) * S;
        const float *v = base + 2 * G * S + h * S;
        float *o = c->out + ((size_t)t * (size_t)m->ssm_vheads + (size_t)h) * (size_t)S;

        vec_scale(S * S, state, expf(c->gamma[(size_t)t * (size_t)m->ssm_vheads + (size_t)h]));
        const float b = c->beta[(size_t)t * (size_t)m->ssm_vheads + (size_t)h];
        for (int j = 0; j < S; j++) delta[j] = (v[j] - vec_dot(S, state + j * S, k)) * b;
        for (int j = 0; j < S; j++) vec_mad(S, state + j * S, k, delta[j]);
        for (int j = 0; j < S; j++) o[j] = vec_dot(S, state + j * S, q) * scale;

        // Undoing n - 1 - t tokens lands here.
        const int undo = c->n - 1 - t;
        if (undo >= 1 && undo <= c->n_keep) memcpy((char *)c->st->dn_snap + (size_t)(undo - 1) * m->dn_bytes + snap_head, state, state_bytes);
    }
}

typedef struct {
    const layer *l;
    int n, K, channels;
    const float *in; // [channels][K - 1 + n]
    float *out;      // [n][channels]
} conv_ctx;

static void conv_task(void *arg, int task, int thread) {
    (void)thread;
    conv_ctx *c = arg;
    const int cols = c->K - 1 + c->n;
    int c0 = task * 256;
    int c1 = c0 + 256 < c->channels ? c0 + 256 : c->channels;
    for (int ch = c0; ch < c1; ch++) {
        const float *w = c->l->ssm_conv1d + (size_t)ch * (size_t)c->K;
        const float *s = c->in + (size_t)ch * (size_t)cols;
        for (int t = 0; t < c->n; t++) {
            float sum = 0;
            for (int i = 0; i < c->K; i++) sum += s[t + i] * w[i];
            c->out[(size_t)t * (size_t)c->channels + (size_t)ch] = sum;
        }
    }
}

static float softplus(float x) { return x > 20.0f ? x : logf(1.0f + expf(x)); }

// The internal taps of qwen4exp's blocks (model_q4_run_layer sets m->q4_tap; one branch otherwise).
#define Q4TAP(name, data, rows, width) do { if (m->q4_tap) m->q4_tap(m->q4_tap_ctx, name, -1, data, rows, width); } while (0)

// The Gated DeltaNet output norm: per head, rms_norm(o) * ssm_norm, times the gate of z (silu(z) in qwen35moe, sigmoid(z) in qwen4exp: arch flag gdn_gate_sigmoid).
// attn and z are [n][vheads][state]; z is overwritten by its gate.
static void gdn_gated_norm(model *m, const float *ssm_norm, float *attn, float *z, int n) {
    const int S = m->ssm_state, V = m->ssm_vheads;
    if (m->gdn_gate_sigmoid) vec_sigmoid(n * m->ssm_inner, z, z);
    else vec_silu(n * m->ssm_inner, z, z);
    Q4TAP("dn_zgate", z, n, m->ssm_inner);
    for (int t = 0; t < n; t++) {
        for (int h = 0; h < V; h++) {
            float *o = attn + ((size_t)t * (size_t)V + (size_t)h) * (size_t)S;
            const float *zh = z + ((size_t)t * (size_t)V + (size_t)h) * (size_t)S;
            rms_norm_mul(S, o, o, ssm_norm, m->rms_eps);
            for (int j = 0; j < S; j++) o[j] *= zh[j];
        }
    }
}

static void attn_linear(model *m, layer *l, slot_state *st, const float *x, int n, int n_keep, float *out) {
    const int S = m->ssm_state, G = m->ssm_groups, V = m->ssm_vheads;
    const int channels = m->ssm_inner + 2 * G * S;
    const int K = m->ssm_kernel;

    float *qkv = arena_alloc(m, (size_t)n * (size_t)channels * 4);
    mat_mul(m, &l->wqkv, x, n, qkv);
    Q4TAP("dn_qkv", qkv, n, channels);
    float *z = arena_alloc(m, (size_t)n * (size_t)m->ssm_inner * 4);
    mat_mul(m, &l->wqkv_gate, x, n, z);

    float *beta = arena_alloc(m, (size_t)n * (size_t)V * 4);
    mat_mul(m, &l->ssm_beta, x, n, beta);
    vec_sigmoid(n * V, beta, beta);
    Q4TAP("dn_beta", beta, n, V);

    float *gamma = arena_alloc(m, (size_t)n * (size_t)V * 4);
    mat_mul(m, &l->ssm_alpha, x, n, gamma);
    for (int t = 0; t < n; t++)
        for (int h = 0; h < V; h++)
            gamma[t * V + h] = softplus(gamma[t * V + h] + l->ssm_dt[h]) * l->ssm_a[h];
    Q4TAP("dn_gamma", gamma, n, V);

    // Conv over [saved state, this batch], then store the last K-1 values per channel.
    const int cols = K - 1 + n;
    float *conv_in = arena_alloc(m, (size_t)channels * (size_t)cols * 4);
    for (int ch = 0; ch < channels; ch++) {
        float *row = conv_in + (size_t)ch * (size_t)cols;
        memcpy(row, st->conv_state + (size_t)ch * (size_t)(K - 1), (size_t)(K - 1) * 4);
        for (int t = 0; t < n; t++) row[K - 1 + t] = qkv[(size_t)t * (size_t)channels + (size_t)ch];
        memcpy(st->conv_state + (size_t)ch * (size_t)(K - 1), row + n, (size_t)(K - 1) * 4);
        for (int k = 1; k <= n_keep; k++)
            memcpy((char *)st->conv_snap + (size_t)(k - 1) * m->conv_bytes + (size_t)ch * (size_t)(K - 1) * 4, row + n - k, (size_t)(K - 1) * 4);
    }
    float *conv = arena_alloc(m, (size_t)n * (size_t)channels * 4);
    conv_ctx cc = {l, n, K, channels, conv_in, conv};
    pool_run(m->pool, conv_task, &cc, (channels + 255) / 256);
    vec_silu(n * channels, conv, conv);

    // L2-normalize q and k per head: rms_norm with eps/n, then scale by 1/sqrt(n).
    const float eps_l2 = m->rms_eps / (float)S;
    const float l2_scale = 1.0f / sqrtf((float)S);
    for (int t = 0; t < n; t++) {
        float *base = conv + (size_t)t * (size_t)channels;
        for (int h = 0; h < 2 * G; h++) {
            float *hd = base + h * S;
            rms_norm_mul(S, hd, hd, NULL, eps_l2);
            vec_scale(S, hd, l2_scale);
        }
    }
    Q4TAP("dn_conv", conv, n, channels);

    float *attn = arena_alloc(m, (size_t)n * (size_t)m->ssm_inner * 4);
    gdn_ctx g = {m, l, st, n, n_keep, conv, gamma, beta, attn};
    const double t_update = now_sec();
    pool_run(m->pool, gdn_task, &g, V);
    m->t.deltanet_update += now_sec() - t_update;
    Q4TAP("dn_out", attn, n, m->ssm_inner);

    // Gated norm per head, then output projection.
    gdn_gated_norm(m, l->ssm_norm, attn, z, n);
    Q4TAP("dn_normed", attn, n, m->ssm_inner);
    mat_mul(m, &l->ssm_out, attn, n, out);
}

//
// Full attention
//

// With text positions, all IMRoPE sections share one position, so this is
// plain NEOX-style rotation of the first n_rot dimensions.
void model_rope_table(const model *m, int pos, float *out) {
    const int half = m->n_rot / 2;
    const float theta_scale = powf(m->freq_base, -2.0f / (float)m->n_rot);
    float theta = (float)pos;
    for (int i = 0; i < half; i++) {
        out[2 * i] = cosf(theta);
        out[2 * i + 1] = sinf(theta);
        theta *= theta_scale;
    }
}

static void rope_prepare(const model *m, int pos) { model_rope_table(m, pos, m->rope_table); }

static void rope_apply(const model *m, float *head) {
    const int half = m->n_rot / 2;
    for (int i = 0; i < half; i++) {
        const float c = m->rope_table[2 * i], s = m->rope_table[2 * i + 1];
        const float x0 = head[i], x1 = head[i + half];
        head[i] = x0 * c - x1 * s;
        head[i + half] = x0 * s + x1 * c;
    }
}

// One KV head's scan for one token. All query heads of a KV head run together, so
// the KV cache is read once per KV head rather than once per query head. The kernels take eight heads at a time: a group of G query heads
// is cut into slices of eight (GP = G rounded up to a multiple of 8, GS = GP / 8 slices); the slice's scores are [n_kv][8] in its own slab, and
// a group that is not a multiple of eight runs its last slice on zero-padded copies of the queries and outputs. Each head is computed on its own
// lane, so its arithmetic does not depend on G: with G = 8 (qwen35moe) there is one slice and the calls are the ones made before.
typedef struct {
    const model *m;
    const slot_state *st; // the visit's KV cells
    int kh;
    int group, gp;         // query heads per KV head, and that rounded up to a multiple of 8
    const float *q;        // [gp][head_dim]: the queries in place when group == gp, else a zero-padded copy
    float *o;              // [gp][head_dim]: the outputs in place when group == gp, else a scratch the outputs are copied from
    float *o_out;          // [group][head_dim], where the outputs go
    float *s;              // [gp / 8][n_kv][8]
    int n_kv;
    float *chunk_max;      // [n_chunks][gp]
    double *chunk_sum;     // [n_chunks][gp]
    float *isum;           // [gp]
    float *max;            // [gp]
    const int *cells;      // the cells to read (qwen4exp's sparse attention), n_kv of them; NULL: the cells 0 .. n_kv - 1
} scan_ctx;

static void scan_cells(scan_ctx *c, int task) {
    const model *m = c->m;
    const int D = m->head_dim;
    const uint16_t *K = kv_key(m, c->st, c->kh, 0);
    const float kq_scale = 1.0f / sqrtf((float)D);
    const int r0 = task * SCAN_CELLS_PER_TASK;
    const int r1 = r0 + SCAN_CELLS_PER_TASK < c->n_kv ? r0 + SCAN_CELLS_PER_TASK : c->n_kv;
    for (int sl = 0; sl < c->gp / 8; sl++) {
        float mx[8];
        for (int j = 0; j < 8; j++) mx[j] = -INFINITY;
        float *s0 = c->s + (size_t)sl * (size_t)c->n_kv * 8;
        const float *q = c->q + (size_t)sl * 8 * (size_t)D;
        for (int r = r0; r < r1; r++) {
            float *s = s0 + (size_t)r * 8;
            dot_f16_f32_x8(D, K + (size_t)(c->cells ? c->cells[r] : r) * (size_t)D, q, D, s);
            for (int j = 0; j < 8; j++) {
                s[j] *= kq_scale;
                if (s[j] > mx[j]) mx[j] = s[j];
            }
        }
        memcpy(c->chunk_max + (size_t)task * (size_t)c->gp + (size_t)sl * 8, mx, sizeof mx);
    }
}

static void scan_cells_task(void *arg, int task, int thread) {
    (void)thread;
    scan_cells(arg, task);
}

static void softmax_cells(scan_ctx *c, int task) {
    const int r0 = task * SCAN_CELLS_PER_TASK;
    const int r1 = r0 + SCAN_CELLS_PER_TASK < c->n_kv ? r0 + SCAN_CELLS_PER_TASK : c->n_kv;
    double *sum = c->chunk_sum + (size_t)task * (size_t)c->gp;
    memset(sum, 0, (size_t)c->gp * sizeof *sum);
    for (int sl = 0; sl < c->gp / 8; sl++)
        softmax_cells_x8(r1 - r0, c->s + ((size_t)sl * (size_t)c->n_kv + (size_t)r0) * 8, c->max + sl * 8, sum + sl * 8);
}

static void softmax_cells_task(void *arg, int task, int thread) {
    (void)thread;
    softmax_cells(arg, task);
}

static void mix_dims(scan_ctx *c, int task) {
    const model *m = c->m;
    const int D = m->head_dim;
    const uint16_t *V = kv_value(m, c->st, c->kh, task, 0);
    const int d0 = task * MIX_DIMS_PER_TASK;
    for (int sl = 0; sl < c->gp / 8; sl++) {
        const float *s0 = c->s + (size_t)sl * (size_t)c->n_kv * 8;
        for (int r = 0; r < c->n_kv; r++) {
            float a[8];
            for (int j = 0; j < 8; j++) a[j] = s0[(size_t)r * 8 + (size_t)j] * c->isum[sl * 8 + j];
            mad_f16_x8(MIX_DIMS_PER_TASK, c->o + (size_t)sl * 8 * (size_t)D + d0, D, V + (size_t)(c->cells ? c->cells[r] : r) * MIX_DIMS_PER_TASK, a);
        }
    }
}

static void mix_dims_task(void *arg, int task, int thread) {
    (void)thread;
    mix_dims(arg, task);
}

static void scan_reduce_max(scan_ctx *c, int n_chunks) {
    for (int j = 0; j < c->gp; j++) {
        float mx = -INFINITY;
        for (int i = 0; i < n_chunks; i++) if (c->chunk_max[(size_t)i * (size_t)c->gp + (size_t)j] > mx) mx = c->chunk_max[(size_t)i * (size_t)c->gp + (size_t)j];
        c->max[j] = mx;
    }
}

static void scan_reduce_sum(scan_ctx *c, int n_chunks) {
    for (int j = 0; j < c->gp; j++) {
        double sum = 0;
        for (int i = 0; i < n_chunks; i++) sum += c->chunk_sum[(size_t)i * (size_t)c->gp + (size_t)j];
        c->isum[j] = (float)(1.0 / sum);
    }
}

typedef struct {
    model *m;
    slot_state *st;
    int n, pos0;
    const float *q;  // [n][heads][head_dim]
    float *out;      // [n][heads][head_dim]
    const idx_sel *sel; // the indexer's selection per token, or NULL (every cell)
} attn_ctx;

// Query heads per KV head rounded up to a multiple of 8: the scores of a scan are n_ctx * this per thread.
static int attn_group_padded(const model *m) { return (m->n_head / m->n_head_kv + 7) / 8 * 8; }

// The scratch of one scan: the chunk maxima and sums, the per-head max and 1/sum, and, for a group that is not a multiple of 8, the padded queries
// and outputs. Doubles first, so every part is aligned.
static size_t scan_scratch_bytes(const model *m, int n_chunks) {
    const size_t gp = (size_t)attn_group_padded(m);
    size_t b = (size_t)n_chunks * gp * sizeof(double) + ((size_t)n_chunks + 2) * gp * sizeof(float);
    if (m->n_head / m->n_head_kv != (int)gp) b += 2 * gp * (size_t)m->head_dim * sizeof(float);
    return (b + 63) & ~(size_t)63;
}

static void attn_fill_scan(const attn_ctx *c, int t, int kh, float *s, void *scratch, int n_chunks, scan_ctx *sc) {
    const model *m = c->m;
    const int D = m->head_dim, H = m->n_head;
    const int group = H / m->n_head_kv, gp = attn_group_padded(m);
    uint8_t *w = scratch;
    double *chunk_sum = (double *)w;
    w += (size_t)n_chunks * (size_t)gp * sizeof(double);
    float *chunk_max = (float *)w;
    w += (size_t)n_chunks * (size_t)gp * sizeof(float);
    float *max = (float *)w;
    w += (size_t)gp * sizeof(float);
    float *isum = (float *)w;
    w += (size_t)gp * sizeof(float);
    const float *q = c->q + ((size_t)t * (size_t)H + (size_t)(kh * group)) * (size_t)D;
    float *o_out = c->out + ((size_t)t * (size_t)H + (size_t)(kh * group)) * (size_t)D;
    float *o = o_out;
    if (group != gp) {
        float *qpad = (float *)w;
        o = qpad + (size_t)gp * (size_t)D;
        memset(qpad, 0, (size_t)gp * (size_t)D * 4);
        memcpy(qpad, q, (size_t)group * (size_t)D * 4);
        q = qpad;
        memset(o, 0, (size_t)gp * (size_t)D * 4);
    } else {
        memset(o, 0, (size_t)group * (size_t)D * 4);
    }
    *sc = (scan_ctx){
        .m = m,
        .st = c->st,
        .kh = kh,
        .group = group,
        .gp = gp,
        .q = q,
        .o = o,
        .o_out = o_out,
        .s = s,
        .n_kv = c->sel && c->sel->count[t] >= 0 ? c->sel->count[t] : c->pos0 + t + 1,
        .cells = c->sel && c->sel->count[t] >= 0 ? c->sel->cells[t] : NULL,
        .chunk_max = chunk_max,
        .chunk_sum = chunk_sum,
        .isum = isum,
        .max = max,
    };
}

// A group that is not a multiple of 8 computed in a padded scratch: copy its real heads out.
static void scan_finish(const scan_ctx *sc) {
    if (sc->o != sc->o_out) memcpy(sc->o_out, sc->o, (size_t)sc->group * (size_t)sc->m->head_dim * 4);
}

// Enough tokens to keep every thread busy: one task per token and KV head.
static void attn_token_task(void *arg, int task, int thread) {
    attn_ctx *c = arg;
    model *m = c->m;
    const int t = task / m->n_head_kv, kh = task % m->n_head_kv;
    const int n_kv = c->sel && c->sel->count[t] >= 0 ? c->sel->count[t] : c->pos0 + t + 1;
    const int n_chunks = (n_kv + SCAN_CELLS_PER_TASK - 1) / SCAN_CELLS_PER_TASK;
    void *scratch = xmalloc(scan_scratch_bytes(m, n_chunks));
    scan_ctx sc;
    attn_fill_scan(c, t, kh, m->attn_scores[thread], scratch, n_chunks, &sc);
    for (int i = 0; i < n_chunks; i++) scan_cells(&sc, i);
    scan_reduce_max(&sc, n_chunks);
    for (int i = 0; i < n_chunks; i++) softmax_cells(&sc, i);
    scan_reduce_sum(&sc, n_chunks);
    const int n_mix = m->head_dim / MIX_DIMS_PER_TASK;
    for (int i = 0; i < n_mix; i++) mix_dims(&sc, i);
    scan_finish(&sc);
    free(scratch);
}

// Few tokens: split each scan across the threads.
static void attn_scan_parallel(attn_ctx *c, int t, int kh) {
    model *m = c->m;
    const int n_kv = c->sel && c->sel->count[t] >= 0 ? c->sel->count[t] : c->pos0 + t + 1;
    const int n_chunks = (n_kv + SCAN_CELLS_PER_TASK - 1) / SCAN_CELLS_PER_TASK;
    void *scratch = arena_alloc(m, scan_scratch_bytes(m, n_chunks));
    scan_ctx sc;
    attn_fill_scan(c, t, kh, m->attn_scores[0], scratch, n_chunks, &sc);
    pool_run(m->pool, scan_cells_task, &sc, n_chunks);
    scan_reduce_max(&sc, n_chunks);
    pool_run(m->pool, softmax_cells_task, &sc, n_chunks);
    scan_reduce_sum(&sc, n_chunks);
    pool_run(m->pool, mix_dims_task, &sc, m->head_dim / MIX_DIMS_PER_TASK);
    scan_finish(&sc);
}

static void attn_full(model *m, layer *l, slot_state *st, const float *x, int n, int pos0, float *out) {
    const int D = m->head_dim, H = m->n_head, HK = m->n_head_kv;

    float *qfull = arena_alloc(m, (size_t)n * (size_t)H * (size_t)D * 2 * 4);
    mat_mul(m, &l->wq, x, n, qfull);
    Q4TAP("at_qfull", qfull, n, H * D * 2);
    float *k = arena_alloc(m, (size_t)n * (size_t)HK * (size_t)D * 4);
    mat_mul(m, &l->wk, x, n, k);
    float *v = arena_alloc(m, (size_t)n * (size_t)HK * (size_t)D * 4);
    mat_mul(m, &l->wv, x, n, v);
    Q4TAP("at_kraw", k, n, HK * D);
    Q4TAP("at_v", v, n, HK * D);

    float *q = arena_alloc(m, (size_t)n * (size_t)H * (size_t)D * 4);
    float *gate = arena_alloc(m, (size_t)n * (size_t)H * (size_t)D * 4);
    for (int t = 0; t < n; t++) {
        const float *full = qfull + (size_t)t * (size_t)H * (size_t)D * 2;
        rope_prepare(m, pos0 + t);
        for (int h = 0; h < H; h++) {
            float *qh = q + ((size_t)t * (size_t)H + (size_t)h) * (size_t)D;
            const float *qs = full + (size_t)h * (size_t)D * 2;
            rms_norm_mul(D, qh, qs, l->q_norm, m->rms_eps);
            rope_apply(m, qh);
            memcpy(gate + ((size_t)t * (size_t)H + (size_t)h) * (size_t)D, qs + D, (size_t)D * 4);
        }
        for (int h = 0; h < HK; h++) {
            float *kh = k + ((size_t)t * (size_t)HK + (size_t)h) * (size_t)D;
            rms_norm_mul(D, kh, kh, l->k_norm, m->rms_eps);
            rope_apply(m, kh);
        }
        for (int kh = 0; kh < HK; kh++) {
            const size_t head = ((size_t)t * (size_t)HK + (size_t)kh) * (size_t)D;
            f32_to_f16(D, kv_key(m, st, kh, pos0 + t), k + head);
            for (int sl = 0; sl < D / MIX_DIMS_PER_TASK; sl++)
                f32_to_f16(MIX_DIMS_PER_TASK, kv_value(m, st, kh, sl, pos0 + t), v + head + (size_t)sl * MIX_DIMS_PER_TASK);
        }
    }

    Q4TAP("at_q", q, n, H * D);
    float *a = arena_alloc(m, (size_t)n * (size_t)H * (size_t)D * 4);
    idx_sel sel;
    if (l->idx_k.t) model_idx_prepare_q(m, l, st, x, q, n, pos0, &sel); // qwen4exp: the indexer picks the cells of the tokens whose context is longer than its budget
    attn_ctx c = {m, st, n, pos0, q, a, l->idx_k.t ? &sel : NULL};
    const double t_scan = now_sec();
    if (n * HK >= m->n_threads) {
        pool_run(m->pool, attn_token_task, &c, n * HK);
    } else {
        for (int t = 0; t < n; t++)
            for (int kh = 0; kh < HK; kh++) attn_scan_parallel(&c, t, kh);
    }
    m->t.attention_scan += now_sec() - t_scan;
    if (model_test_hooks.attended && l->idx_k.t) model_test_hooks.attended(m, l, st, n, pos0, &sel, a);
    if (m->dbg_attn && pos0 >= m->dbg_attn_from) {
        // One record: layer, n, pos0, queries [n][H][D], scan results [n][H][D].
        const int hdr[3] = {(int)(l - m->layers), n, pos0};
        fwrite(hdr, sizeof hdr, 1, m->dbg_attn);
        fwrite(q, 4, (size_t)n * (size_t)H * (size_t)D, m->dbg_attn);
        fwrite(a, 4, (size_t)n * (size_t)H * (size_t)D, m->dbg_attn);
    }

    Q4TAP("at_scan", a, n, H * D);
    vec_sigmoid(n * H * D, gate, gate);
    for (int i = 0; i < n * H * D; i++) a[i] *= gate[i];
    Q4TAP("at_gated", a, n, H * D);
    mat_mul(m, &l->wo, a, n, out);
}

//
// MoE feed-forward
//

typedef struct {
    int token, slot;
} member;

typedef struct {
    model *m;
    layer *l;
    int n_groups;
    const int *group_start;   // [n_groups + 1]
    const member *members;    // grouped by expert
    const expert_ptrs *ptrs;  // [n_groups]
    const uint8_t *xq;        // quantized input, [n][qx]
    size_t qx;
    float *up, *gate;         // [n][n_used][n_ff]
    uint8_t *hq;              // quantized hidden, [n][n_used][qh]
    size_t qh;
    float *down;              // [n][n_used][n_embd]
    int n_tasks_per_group;
    int rows;
} moe_ctx;

static inline void xe2_split_expert(uint32_t type, const uint8_t *base, int n_in, int n_rows,
                                    const uint8_t **p0, const uint8_t **p1, const uint8_t **p2,
                                    size_t *rp0, size_t *rp1, size_t *rp2) {
    *rp0 = xe2_plane_row_bytes(type, 0, n_in);
    *rp1 = xe2_plane_row_bytes(type, 1, n_in);
    *rp2 = xe2_plane_row_bytes(type, 2, n_in);
    const uint64_t o1 = xe2_align_up((uint64_t)n_rows * (*rp0), 64);
    *p0 = base;
    *p1 = *rp1 ? base + o1 : NULL;
    *p2 = *rp2 ? base + o1 + xe2_align_up((uint64_t)n_rows * (*rp1), 64) : NULL;
}

static void moe_up_gate_task(void *arg, int task, int thread) {
    (void)thread;
    moe_ctx *c = arg;
    model *m = c->m;
    const layer *l = c->l;
    const int g = task / c->n_tasks_per_group;
    const int r0 = (task % c->n_tasks_per_group) * ROWS_PER_TASK;
    const int r1 = r0 + ROWS_PER_TASK < m->n_ff ? r0 + ROWS_PER_TASK : m->n_ff;
    const expert_ptrs *e = &c->ptrs[g];
    const int i0 = c->group_start[g], i1 = c->group_start[g + 1];
    if (gguf_is_xe2(l->type_up) || gguf_is_xe2(l->type_gate)) {
        const uint8_t *up0, *up1, *up2, *gt0, *gt1, *gt2;
        size_t ur0, ur1, ur2, gr0, gr1, gr2;
        xe2_split_expert(l->type_up, e->up, m->n_embd, m->n_ff, &up0, &up1, &up2, &ur0, &ur1, &ur2);
        xe2_split_expert(l->type_gate, e->gate, m->n_embd, m->n_ff, &gt0, &gt1, &gt2, &gr0, &gr1, &gr2);
        if (i1 - i0 >= DOT4_MIN_INPUTS) {
            for (int r = r0; r < r1; r++) {
                const uint8_t *ru0 = up0 + (size_t)r * ur0, *ru1 = up1 + (size_t)r * ur1, *ru2 = up2 ? up2 + (size_t)r * ur2 : NULL;
                const uint8_t *rg0 = gt0 + (size_t)r * gr0, *rg1 = gt1 + (size_t)r * gr1, *rg2 = gt2 ? gt2 + (size_t)r * gr2 : NULL;
                int i = i0;
                for (; i + 4 <= i1; i += 4) {
                    const void *in[4];
                    for (int j = 0; j < 4; j++) in[j] = c->xq + (size_t)c->members[i + j].token * c->qx;
                    float res_up[4], res_gate[4];
                    xe2_dot4(l->type_up, m->n_embd, ru0, ru1, ru2, in, res_up);
                    xe2_dot4(l->type_gate, m->n_embd, rg0, rg1, rg2, in, res_gate);
                    for (int j = 0; j < 4; j++) {
                        const member me = c->members[i + j];
                        const size_t at = ((size_t)me.token * m->n_used + (size_t)me.slot) * (size_t)m->n_ff + (size_t)r;
                        c->up[at] = res_up[j];
                        c->gate[at] = res_gate[j];
                    }
                }
                for (; i < i1; i++) {
                    const member me = c->members[i];
                    const uint8_t *q = c->xq + (size_t)me.token * c->qx;
                    const size_t at = ((size_t)me.token * m->n_used + (size_t)me.slot) * (size_t)m->n_ff + (size_t)r;
                    c->up[at] = xe2_dot(l->type_up, m->n_embd, ru0, ru1, ru2, q);
                    c->gate[at] = xe2_dot(l->type_gate, m->n_embd, rg0, rg1, rg2, q);
                }
            }
            return;
        }
        for (int i = i0; i < i1; i++) {
            const member me = c->members[i];
            const uint8_t *q = c->xq + (size_t)me.token * c->qx;
            const size_t base = ((size_t)me.token * m->n_used + (size_t)me.slot) * (size_t)m->n_ff;
            float *up = c->up + base, *gate = c->gate + base;
            for (int r = r0; r < r1; r++) {
                up[r] = xe2_dot(l->type_up, m->n_embd, up0 + (size_t)r * ur0, up1 + (size_t)r * ur1, up2 ? up2 + (size_t)r * ur2 : NULL, q);
                gate[r] = xe2_dot(l->type_gate, m->n_embd, gt0 + (size_t)r * gr0, gt1 + (size_t)r * gr1, gt2 ? gt2 + (size_t)r * gr2 : NULL, q);
            }
        }
        return;
    }
    if (i1 - i0 >= DOT4_MIN_INPUTS && l->dot4_up && l->dot4_gate) {
        for (int r = r0; r < r1; r++) {
            const uint8_t *row_up = e->up + (size_t)r * l->row_up, *row_gate = e->gate + (size_t)r * l->row_gate;
            int i = i0;
            for (; i + 4 <= i1; i += 4) {
                const void *in[4];
                for (int j = 0; j < 4; j++) in[j] = c->xq + (size_t)c->members[i + j].token * c->qx;
                float res_up[4], res_gate[4];
                l->dot4_up(m->n_embd, row_up, in, res_up);
                l->dot4_gate(m->n_embd, row_gate, in, res_gate);
                for (int j = 0; j < 4; j++) {
                    const member me = c->members[i + j];
                    const size_t at = ((size_t)me.token * m->n_used + (size_t)me.slot) * (size_t)m->n_ff + (size_t)r;
                    c->up[at] = res_up[j];
                    c->gate[at] = res_gate[j];
                }
            }
            for (; i < i1; i++) {
                const member me = c->members[i];
                const uint8_t *q = c->xq + (size_t)me.token * c->qx;
                const size_t at = ((size_t)me.token * m->n_used + (size_t)me.slot) * (size_t)m->n_ff + (size_t)r;
                c->up[at] = l->dot_up(m->n_embd, row_up, q);
                c->gate[at] = l->dot_gate(m->n_embd, row_gate, q);
            }
        }
        return;
    }
    for (int i = i0; i < i1; i++) {
        const member me = c->members[i];
        const uint8_t *q = c->xq + (size_t)me.token * c->qx;
        const size_t base = ((size_t)me.token * m->n_used + (size_t)me.slot) * (size_t)m->n_ff;
        float *up = c->up + base, *gate = c->gate + base;
        for (int r = r0; r < r1; r++) {
            up[r] = l->dot_up(m->n_embd, e->up + (size_t)r * l->row_up, q);
            gate[r] = l->dot_gate(m->n_embd, e->gate + (size_t)r * l->row_gate, q);
        }
    }
}

// Runs over all members: activation, then quantize for the down projection.
static void moe_hidden_task(void *arg, int i, int thread) {
    (void)thread;
    moe_ctx *c = arg;
    model *m = c->m;
    const member me = c->members[i];
    const size_t idx = (size_t)me.token * m->n_used + (size_t)me.slot;
    float *gate = c->gate + idx * (size_t)m->n_ff;
    const float *up = c->up + idx * (size_t)m->n_ff;
    vec_silu(m->n_ff, gate, gate);
    for (int r = 0; r < m->n_ff; r++) gate[r] *= up[r];
    quant_input(c->l->type_down, gate, c->hq + idx * c->qh, m->n_ff);
}

static void moe_down_task(void *arg, int task, int thread) {
    (void)thread;
    moe_ctx *c = arg;
    model *m = c->m;
    const layer *l = c->l;
    const int g = task / c->n_tasks_per_group;
    const int r0 = (task % c->n_tasks_per_group) * ROWS_PER_TASK;
    const int r1 = r0 + ROWS_PER_TASK < m->n_embd ? r0 + ROWS_PER_TASK : m->n_embd;
    const expert_ptrs *e = &c->ptrs[g];
    const int i0 = c->group_start[g], i1 = c->group_start[g + 1];
    if (gguf_is_xe2(l->type_down)) {
        const uint8_t *dn0, *dn1, *dn2;
        size_t dr0, dr1, dr2;
        xe2_split_expert(l->type_down, e->down, m->n_ff, m->n_embd, &dn0, &dn1, &dn2, &dr0, &dr1, &dr2);
        if (i1 - i0 >= DOT4_MIN_INPUTS) {
            for (int r = r0; r < r1; r++) {
                const uint8_t *rd0 = dn0 + (size_t)r * dr0, *rd1 = dn1 + (size_t)r * dr1, *rd2 = dn2 ? dn2 + (size_t)r * dr2 : NULL;
                int i = i0;
                for (; i + 4 <= i1; i += 4) {
                    const void *in[4];
                    size_t idx[4];
                    for (int j = 0; j < 4; j++) {
                        idx[j] = (size_t)c->members[i + j].token * m->n_used + (size_t)c->members[i + j].slot;
                        in[j] = c->hq + idx[j] * c->qh;
                    }
                    float res[4];
                    xe2_dot4(l->type_down, m->n_ff, rd0, rd1, rd2, in, res);
                    for (int j = 0; j < 4; j++) c->down[idx[j] * (size_t)m->n_embd + (size_t)r] = res[j];
                }
                for (; i < i1; i++) {
                    const size_t idx1 = (size_t)c->members[i].token * m->n_used + (size_t)c->members[i].slot;
                    c->down[idx1 * (size_t)m->n_embd + (size_t)r] = xe2_dot(l->type_down, m->n_ff, rd0, rd1, rd2, c->hq + idx1 * c->qh);
                }
            }
            return;
        }
        for (int i = i0; i < i1; i++) {
            const member me = c->members[i];
            const size_t idx = (size_t)me.token * m->n_used + (size_t)me.slot;
            const uint8_t *q = c->hq + idx * c->qh;
            float *down = c->down + idx * (size_t)m->n_embd;
            for (int r = r0; r < r1; r++)
                down[r] = xe2_dot(l->type_down, m->n_ff, dn0 + (size_t)r * dr0, dn1 + (size_t)r * dr1, dn2 ? dn2 + (size_t)r * dr2 : NULL, q);
        }
        return;
    }
    if (i1 - i0 >= DOT4_MIN_INPUTS && l->dot4_down) {
        for (int r = r0; r < r1; r++) {
            const uint8_t *row = e->down + (size_t)r * l->row_down;
            int i = i0;
            for (; i + 4 <= i1; i += 4) {
                const void *in[4];
                size_t idx[4];
                for (int j = 0; j < 4; j++) {
                    idx[j] = (size_t)c->members[i + j].token * m->n_used + (size_t)c->members[i + j].slot;
                    in[j] = c->hq + idx[j] * c->qh;
                }
                float res[4];
                l->dot4_down(m->n_ff, row, in, res);
                for (int j = 0; j < 4; j++) c->down[idx[j] * (size_t)m->n_embd + (size_t)r] = res[j];
            }
            for (; i < i1; i++) {
                const size_t idx1 = (size_t)c->members[i].token * m->n_used + (size_t)c->members[i].slot;
                c->down[idx1 * (size_t)m->n_embd + (size_t)r] = l->dot_down(m->n_ff, row, c->hq + idx1 * c->qh);
            }
        }
        return;
    }
    for (int i = i0; i < i1; i++) {
        const member me = c->members[i];
        const size_t idx = (size_t)me.token * m->n_used + (size_t)me.slot;
        const uint8_t *q = c->hq + idx * c->qh;
        float *down = c->down + idx * (size_t)m->n_embd;
        for (int r = r0; r < r1; r++) down[r] = l->dot_down(m->n_ff, e->down + (size_t)r * l->row_down, q);
    }
}

// si: the schedule position of the visit (its cache visit index is visit_local[si]), -1 for the MTP head, which keeps its experts in memory.
static void ffn(model *m, layer *l, int il, int si, const float *x, int n, float *out) {
    const int E = m->n_expert, D = m->n_embd, F = m->n_ff;
    const double t_route = now_sec();

    float *logits = arena_alloc(m, (size_t)n * (size_t)E * 4);
    mat_mul(m, &l->gate_inp, x, n, logits);
    Q4TAP("ffn_logits", logits, n, E);

    int *ids = arena_alloc(m, (size_t)n * m->n_used * sizeof(int));
    float *weights = arena_alloc(m, (size_t)n * m->n_used * 4);
    float *probs = arena_alloc(m, (size_t)E * 4);
    for (int t = 0; t < n; t++) {
        vec_softmax(E, probs, logits + (size_t)t * (size_t)E);
        // Top n_used in descending order. Among ties the lower id ranks first.
        int *top = ids + t * m->n_used;
        int found = 0;
        for (int e = 0; e < E; e++) {
            if (found == m->n_used && !(probs[e] > probs[top[m->n_used - 1]])) continue;
            int j = found < m->n_used ? found++ : m->n_used - 1;
            for (; j > 0 && probs[e] > probs[top[j - 1]]; j--) top[j] = top[j - 1];
            top[j] = e;
        }
        float sum = 0;
        for (int i = 0; i < m->n_used; i++) sum += probs[top[i]];
        if (sum < 6.103515625e-5f) sum = 6.103515625e-5f;
        for (int i = 0; i < m->n_used; i++) weights[t * m->n_used + i] = probs[top[i]] / sum;
    }
    Q4TAP("ffn_ids", (const float *)ids, n, m->n_used); // int32 ids read through the float tap
    Q4TAP("ffn_weights", weights, n, m->n_used);
    const int is_head = il == m->head;
    if (m->dbg_experts && !is_head) fwrite(ids, sizeof(int), (size_t)n * m->n_used, m->dbg_experts);

    // Group by expert so each expert's weights are read once for all its tokens.
    int *count = arena_alloc(m, (size_t)E * sizeof(int));
    memset(count, 0, (size_t)E * sizeof(int));
    for (int i = 0; i < n * m->n_used; i++) count[ids[i]]++;
    int n_groups = 0;
    int *group_of = arena_alloc(m, (size_t)E * sizeof(int));
    int *uniq = arena_alloc(m, (size_t)E * sizeof(int));
    int *group_start = arena_alloc(m, (size_t)(E + 1) * sizeof(int));
    int total = 0;
    for (int e = 0; e < E; e++) {
        if (!count[e]) continue;
        group_of[e] = n_groups;
        uniq[n_groups] = e;
        group_start[n_groups++] = total;
        total += count[e];
    }
    group_start[n_groups] = total;
    int *fill = arena_alloc(m, (size_t)n_groups * sizeof(int));
    memcpy(fill, group_start, (size_t)n_groups * sizeof(int));
    member *members = arena_alloc(m, (size_t)total * sizeof(member));
    for (int t = 0; t < n; t++)
        for (int s = 0; s < m->n_used; s++) {
            int gi = group_of[ids[t * m->n_used + s]];
            members[fill[gi]++] = (member){t, s};
        }

    expert_ptrs *ptrs = arena_alloc(m, (size_t)n_groups * sizeof(expert_ptrs));
    expert_cache *cache = is_head ? NULL : m->caches[m->visit_cache[si]];
    for (int i = 0; i < n_groups && !is_head; i++) {
        uint32_t *count_e = &m->expert_counts[(size_t)il * (size_t)E + (size_t)uniq[i]];
        if (*count_e != UINT32_MAX) (*count_e)++;
    }
    m->t.routing += now_sec() - t_route;
    if (is_head) {
        for (int i = 0; i < n_groups; i++) {
            m->head_used[uniq[i]] = 1;
            ptrs[i].gate = l->mem_gate + (size_t)uniq[i] * l->expert_bytes_gate;
            ptrs[i].up = l->mem_up + (size_t)uniq[i] * l->expert_bytes_up;
            ptrs[i].down = l->mem_down + (size_t)uniq[i] * l->expert_bytes_down;
        }
    } else {
        // A verification batch is short and is ordinary use. Only a prompt batch is a scan.
        if (ec_repacked(cache)) die("the CPU path cannot read planar IQ3_S expert slots (SYCL backend)");
        ec_acquire(cache, m->visit_local[si], uniq, n_groups, n >= SCAN_MIN_TOKENS, ptrs);
    }
    const double t_experts = now_sec();

    // Up and gate share the Q8_K input format, so they share one quantization.
    moe_ctx c = {.m = m, .l = l, .n_groups = n_groups, .group_start = group_start, .members = members, .ptrs = ptrs};
    c.qx = quant_input_bytes(l->type_up, D);
    if (c.qx != quant_input_bytes(l->type_gate, D))
        die("layer %d: expert up (%u) and gate (%u) disagree on input quantization size", il, l->type_up, l->type_gate);
    uint8_t *xq = arena_alloc(m, (size_t)n * c.qx);
    matrix dummy = {.t = NULL, .n_in = D};
    gguf_tensor t_type = {.type = l->type_up};
    dummy.t = &t_type;
    mm_ctx qc = {.w = &dummy, .n = n, .in = x, .q = xq, .qbytes = c.qx};
    pool_run(m->pool, mm_quant_task, &qc, n);
    c.xq = xq;

    c.up = arena_alloc(m, (size_t)n * m->n_used * (size_t)F * 4);
    c.gate = arena_alloc(m, (size_t)n * m->n_used * (size_t)F * 4);
    c.qh = quant_input_bytes(l->type_down, F);
    c.hq = arena_alloc(m, (size_t)n * m->n_used * c.qh);
    c.down = arena_alloc(m, (size_t)n * m->n_used * (size_t)D * 4);

    c.n_tasks_per_group = (F + ROWS_PER_TASK - 1) / ROWS_PER_TASK;
    pool_run(m->pool, moe_up_gate_task, &c, n_groups * c.n_tasks_per_group);
    pool_run(m->pool, moe_hidden_task, &c, total);
    Q4TAP("ffn_hidden", c.gate, n, m->n_used * F);
    c.n_tasks_per_group = (D + ROWS_PER_TASK - 1) / ROWS_PER_TASK;
    pool_run(m->pool, moe_down_task, &c, n_groups * c.n_tasks_per_group);
    Q4TAP("ffn_down", c.down, n, m->n_used * D);

    if (!is_head) ec_release(cache);

    memset(out, 0, (size_t)n * (size_t)D * 4);
    for (int t = 0; t < n; t++) {
        float *o = out + (size_t)t * (size_t)D;
        for (int s = 0; s < m->n_used; s++)
            vec_mad(D, o, c.down + ((size_t)t * m->n_used + (size_t)s) * (size_t)D, weights[t * m->n_used + s]);
    }

    const double t_shared = now_sec();
    m->t.experts += t_shared - t_experts;

    // Shared expert
    float *sh_up = arena_alloc(m, (size_t)n * (size_t)l->up_shexp.n_out * 4);
    float *sh_gate = arena_alloc(m, (size_t)n * (size_t)l->gate_shexp.n_out * 4);
    float *sh_down = arena_alloc(m, (size_t)n * (size_t)D * 4);
    mat_mul(m, &l->up_shexp, x, n, sh_up);
    mat_mul(m, &l->gate_shexp, x, n, sh_gate);
    vec_silu(n * l->gate_shexp.n_out, sh_gate, sh_gate);
    for (int i = 0; i < n * l->gate_shexp.n_out; i++) sh_gate[i] *= sh_up[i];
    Q4TAP("ffn_shhid", sh_gate, n, l->gate_shexp.n_out);
    mat_mul(m, &l->down_shexp, sh_gate, n, sh_down);
    Q4TAP("ffn_shdown", sh_down, n, D);
    float *sh_g = arena_alloc(m, (size_t)n * 4);
    mat_mul(m, &l->gate_inp_shexp, x, n, sh_g);
    Q4TAP("ffn_shg", sh_g, n, 1);
    for (int t = 0; t < n; t++) {
        const float g = 1.0f / (1.0f + expf(-sh_g[t]));
        vec_mad(D, out + (size_t)t * (size_t)D, sh_down + (size_t)t * (size_t)D, g);
    }
    m->t.shared += now_sec() - t_shared;
}

//
// Decode
//

// Test hook SLUICE_TEST_ROUTE_PRED=FILE (read once, E5.9; CPU path only, one-token decodes): for every decode and every schedule position si >= 1, the 16 experts that
// the router of layer si ranks highest when it is applied to the hidden state at the ENTRY of layer si (the output of layer si - 1, before its attention or DeltaNet; the post
// norm of layer si is applied first). Records: the marker -1 at the start of a decode, then (n_sched - 1) x 16 ids, best first. tools/spec_pred.py compares them with the
// real picks (SLUICE_TEST_TRACE_EXPERTS) offline. Without the variable the cost is one branch per layer visit.
static FILE *route_pred_file(void) {
    static int init;
    static FILE *f;
    if (!init) {
        init = 1;
        const char *p = getenv("SLUICE_TEST_ROUTE_PRED");
        if (p && !(f = fopen(p, "wb"))) die_errno("open %s", p);
    }
    return f;
}

// SLUICE_TEST_ROUTE_PRED_POST=FILE (E5.9, same format): the guess for layer si + 1 made inside layer si, from the hidden state at the input of its router (the layer's attention or DeltaNet
// output plus the residual) with the post norm and router of layer si + 1: the guess is ready at the routing handoff of layer si, before its experts run.
static FILE *route_pred_post_file(void) {
    static int init;
    static FILE *f;
    if (!init) {
        init = 1;
        const char *p = getenv("SLUICE_TEST_ROUTE_PRED_POST");
        if (p && !(f = fopen(p, "wb"))) die_errno("open %s", p);
    }
    return f;
}

#define ROUTE_PRED_K 16
static void route_pred_write(model *m, const layer *l, const float *cur, FILE *f) {
    const int D = m->n_embd, E = m->n_expert;
    float *x = arena_alloc(m, (size_t)D * 4);
    float *logits = arena_alloc(m, (size_t)E * 4);
    rms_norm_mul(D, x, cur, l->post_norm, m->rms_eps);
    mat_mul(m, &l->gate_inp, x, 1, logits);
    int top[ROUTE_PRED_K];
    int found = 0;
    for (int e = 0; e < E; e++) {
        if (found == ROUTE_PRED_K && !(logits[e] > logits[top[ROUTE_PRED_K - 1]])) continue;
        int j = found < ROUTE_PRED_K ? found++ : ROUTE_PRED_K - 1;
        for (; j > 0 && logits[e] > logits[top[j - 1]]; j--) top[j] = top[j - 1];
        top[j] = e;
    }
    fwrite(top, sizeof(int), ROUTE_PRED_K, f);
}

void model_read_embed_row(const model *m, int tok, float *out) {
    if (gguf_is_xe2(m->embd_type)) {
        const size_t r0 = m->embd_plane_row[0];
        const size_t r1 = m->embd_plane_row[1];
        const size_t r2 = m->embd_plane_row[2];
        uint8_t b0[r0], b1[r1 ? r1 : 1], b2[r2 ? r2 : 1];
        read_full(m->embd_fd, b0, r0, m->embd_plane_off[0] + (uint64_t)tok * r0);
        if (r1) read_full(m->embd_fd, b1, r1, m->embd_plane_off[1] + (uint64_t)tok * r1);
        if (r2) read_full(m->embd_fd, b2, r2, m->embd_plane_off[2] + (uint64_t)tok * r2);
        xe2_decode_row(m->embd_type, b0, r1 ? b1 : NULL, r2 ? b2 : NULL, out, m->n_embd);
        return;
    }
    uint8_t row_buf[m->embd_row];
    read_full(m->embd_fd, row_buf, m->embd_row, m->embd_off + (uint64_t)tok * m->embd_row);
    quant_decode_row(m->embd_type, row_buf, out, m->n_embd);
}

static void decode_rows(model *m, const int *tokens, int n, int n_output, int n_keep);

// A visit of the schedule: one layer of one kind on one batch.
typedef struct {
    model *m;
    layer *l;
    slot_state *st;        // the visit's state slot
    int il;                // the physical layer
    int si;                // its position in the schedule
    const float *cur;      // [n][n_embd] the layer's input
    float *next;           // [n - crop][n_embd] its output
    int n, n_keep, pos0;
    int crop;              // rows the layer does not compute (the last layer of a batch computes the output rows only)
} visit;

// Everything after the mixer, shared by the kinds: residual, post norm, FFN, residual, and the layer dump.
static void layer_tail(const visit *v, const float *attn) {
    model *m = v->m;
    const layer *l = v->l;
    const int D = m->n_embd, n = v->n, crop = v->crop;
    const int nf = n - crop;
    float *sa = arena_alloc(m, (size_t)nf * (size_t)D * 4);
    float *post = arena_alloc(m, (size_t)nf * (size_t)D * 4);
    for (int t = 0; t < nf; t++) {
        const float *a = attn + (size_t)(t + crop) * (size_t)D;
        const float *c = v->cur + (size_t)(t + crop) * (size_t)D;
        float *s = sa + (size_t)t * (size_t)D;
        for (int i = 0; i < D; i++) s[i] = a[i] + c[i];
        rms_norm_mul(D, post + (size_t)t * (size_t)D, s, l->post_norm, m->rms_eps);
    }

    if (n == 1 && v->si >= 0 && v->si + 1 < m->n_sched && route_pred_post_file()) {
        FILE *rp = route_pred_post_file();
        if (v->si == 0) { const int mark = -1; fwrite(&mark, sizeof mark, 1, rp); }
        route_pred_write(m, &m->layers[m->sched[v->si + 1].physical], sa, rp);
    }
    float *ff = arena_alloc(m, (size_t)nf * (size_t)D * 4);
    ffn(m, v->l, v->il, v->si, post, nf, ff);

    for (int t = 0; t < nf; t++) {
        float *o = v->next + (size_t)t * (size_t)D;
        const float *f = ff + (size_t)t * (size_t)D;
        const float *s = sa + (size_t)t * (size_t)D;
        for (int i = 0; i < D; i++) o[i] = f[i] + s[i];
    }
    if (!(m->mtp && v->il == m->head) && steer_layer_active(m->steer, v->il, m->steer_scale))
        steer_apply_cpu(steer_layer_vec(m->steer, v->il), steer_mode(m->steer), m->steer_scale, v->next, nf, D);
    if (m->dbg_layer) fwrite(v->next, 4, (size_t)nf * (size_t)D, m->dbg_layer);
}

// The attention norm of every kind: the input rows, RMS-normalized with the layer's attn_norm.
static float *layer_attn_input(const visit *v) {
    model *m = v->m;
    const int D = m->n_embd;
    float *norm = arena_alloc(m, (size_t)v->n * (size_t)D * 4);
    for (int t = 0; t < v->n; t++)
        rms_norm_mul(D, norm + (size_t)t * (size_t)D, v->cur + (size_t)t * (size_t)D, v->l->attn_norm, m->rms_eps);
    return norm;
}

// ARCH_KIND_GDN: Gated DeltaNet mixer, then the shared tail.
static void layer_gdn(const visit *v) {
    model *m = v->m;
    float *norm = layer_attn_input(v);
    float *attn = arena_alloc(m, (size_t)v->n * (size_t)m->n_embd * 4);
    const double t_stage = now_sec();
    attn_linear(m, v->l, v->st, norm, v->n, v->n_keep, attn);
    m->t.deltanet += now_sec() - t_stage;
    layer_tail(v, attn);
}

// ARCH_KIND_ATTN: full attention mixer, then the shared tail.
static void layer_attn(const visit *v) {
    model *m = v->m;
    float *norm = layer_attn_input(v);
    float *attn = arena_alloc(m, (size_t)v->n * (size_t)m->n_embd * 4);
    const double t_stage = now_sec();
    attn_full(m, v->l, v->st, norm, v->n, v->pos0, attn);
    m->t.attention += now_sec() - t_stage;
    layer_tail(v, attn);
}

// Indexed by arch_kind.
static void (*const kind_forward[ARCH_KIND_COUNT])(const visit *) = {[ARCH_KIND_GDN] = layer_gdn, [ARCH_KIND_ATTN] = layer_attn};

static int assert_no_import(void) {
    static int on = -1;
    if (on < 0) on = getenv("SLUICE_TEST_ASSERT_NO_IMPORT") != NULL;
    return on;
}

void model_decode_rows(model *m, const int *tokens, int n, int n_output, int n_keep) {
    n_decodes++;
    static int trace_marks = -1; // test hook SLUICE_TEST_TRACE_MARKS (read once): with an expert dump, every decode starts with the marker -1, n, n_output (a session trace: tools/sim_hot.py)
    if (trace_marks < 0) trace_marks = getenv("SLUICE_TEST_TRACE_MARKS") != NULL;
    if (trace_marks && m->dbg_experts) {
        const int mark[3] = {-1, n, n_output};
        fwrite(mark, sizeof(int), 3, m->dbg_experts);
    }
    // A released cache is regrown before the forward starts (a regrow begun at the first key is awaited here): no piece is imported inside a forward.
    if (m->released) model_regrow_cache(m);
    size_t imp0 = 0, imp1 = 0, live;
    if (assert_no_import()) gpu_import_counts(&imp0, &live);
    static int release_in_decode = -1; // read once
    if (release_in_decode < 0) release_in_decode = getenv("SLUICE_TEST_RELEASE_IN_DECODE") != NULL;
    if (release_in_decode) m->decoding = 1, model_release_cache(m, 0); // test hook: a release inside a decode dies
    m->decoding = 1;
    decode_rows(m, tokens, n, n_output, n_keep);
    m->decoding = 0;
    if (m->has_deferred) { // the last budget the governor asked for during the forward
        m->has_deferred = 0;
        model_set_cache_budget(m, m->deferred_budget);
    }
    if (assert_no_import()) {
        gpu_import_counts(&imp1, &live);
        if (imp1 != imp0) die("%zu regions were imported inside a forward (the cache is regrown before the prompt)", imp1 - imp0);
    }
    // The GPU is idle here: the only place expert cache pieces emptied by a shrink are freed (sycl::free waits
    // for all GPU work in the context, so it never runs from the governor tick or inside a forward). A cache that
    // grew meanwhile took its pending pieces back instead.
    int freed = 0;
    for (int i = 0; i < m->n_caches; i++) freed += ec_flush_frees(m->caches[i]);
    if (freed && piece_log()) fprintf(stderr, "pieces: decode %ld done: flush freed %d pieces\n", n_decodes, freed);
}

static void decode_rows(model *m, const int *tokens, int n, int n_output, int n_keep) {
    if (n_output < 1 || n_output > n || n_keep < 0 || n_keep > n) die("bad decode: %d tokens, %d outputs, %d kept", n, n_output, n_keep);
    if (n <= 0 || n > m->n_ubatch) die("batch of %d tokens exceeds ubatch %d", n, m->n_ubatch);
    if (m->n_past + n > m->n_ctx) die("context full: %d + %d > %d", m->n_past, n, m->n_ctx);
    // A CPU-only build, or --cpu, has no GPU path, so drafting runs on the CPU. The SYCL path keeps rollback points for
    // batches below the 64 rows where each row equals the single-token result; --draft-max (at most 62) never asks for more, and a
    // kept batch of 64 or more rows is refused on the GPU (the CPU would read the planar expert slots). Both paths share all state
    // (snapshots included), so they can alternate.
    if (m->gpu && !m->dbg_attn && n_keep > 0 && n >= 64) die("a GPU verify decode keeps rollback points for at most 63 rows, got %d", n);
    m->hid = NULL;
    if (m->gpu && !m->dbg_attn) {
        if (n_keep > 0) ensure_snapshots(m, n_keep);
        m->gpu_keep = n_keep;
        gpu_decode_rows(m, tokens, n, n_output);
        m->n_kept = n_keep;
        return;
    }
    m->gpu_logits = 0;
    m->hid = NULL;
    const int D = m->n_embd;
    const int pos0 = m->n_past;

    ensure_snapshots(m, n_keep);
    m->n_kept = n_keep;
    m->n_h = 0;

    double t_stage = now_sec();
    m->arena_used = 0;
    float *cur = arena_alloc(m, (size_t)n * (size_t)D * 4);
    float *next = arena_alloc(m, (size_t)n * (size_t)D * 4);
    for (int t = 0; t < n; t++) {
        m->kv_tokens[pos0 + t] = tokens[t];
        model_read_embed_row(m, tokens[t], cur + (size_t)t * (size_t)D);
    }
    m->t.embed += now_sec() - t_stage;

    size_t mark_base = m->arena_used;

    if (m->arch->forward) { // the architecture's own layer loop (qwen4exp: the residual is hc streams, model_qwen4.c; it ends with the head mixer)
        m->h = m->arch->forward(m, cur, n, n_output, n_keep, pos0);
        m->n_h = n_output;
        m->n_past += n;
        m->n_kv_valid = m->n_past;
        return;
    }

    // The schedule, one visit per entry; the last visit is the one cropped to the output rows. One call per visit (one per layer and batch) runs the
    // whole layer of the entry's kind.
    for (int si = 0; si < m->n_sched; si++) {
        const arch_step *step = &m->sched[si];
        m->arena_used = mark_base;
        if (m->tick) m->tick(m->tick_ctx);
        if (n == 1 && si > 0 && route_pred_file()) {
            FILE *rp = route_pred_file();
            if (si == 1) { const int mark = -1; fwrite(&mark, sizeof mark, 1, rp); }
            route_pred_write(m, &m->layers[step->physical], cur, rp);
        }
        visit v = {.m = m, .l = &m->layers[step->physical], .st = &m->slots[step->slot], .il = step->physical, .si = si, .cur = cur, .next = next, .n = n, .n_keep = n_keep, .pos0 = pos0,
                   .crop = si == m->n_sched - 1 ? n - n_output : 0};
        kind_forward[step->kind](&v);
        float *tmp = cur; cur = next; next = tmp;
    }

    // cur holds the output rows after the cropped last layer.
    t_stage = now_sec();
    m->h = arena_alloc(m, (size_t)n_output * (size_t)D * 4);
    for (int t = 0; t < n_output; t++)
        rms_norm_mul(D, m->h + (size_t)t * (size_t)D, cur + (size_t)t * (size_t)D, m->output_norm, m->rms_eps);
    m->n_h = n_output;
    m->t.lm_head += now_sec() - t_stage;

    m->n_past += n;
    m->n_kv_valid = m->n_past;
}

// The rows of the main model's hidden state for the draft head (h_width wide). The logits read the rows of m->h, which for qwen4exp are narrower (the head mixer's output).
const float *model_row_h(const model *m, int row) {
    if (row < 0 || row >= m->n_h) die("no output row %d: %d available", row, m->n_h);
    return (m->hid ? m->hid : m->h) + (size_t)row * (size_t)m->h_width;
}

void model_row_logits(model *m, int row, float *logits) {
    if (row < 0 || row >= m->n_h) die("no output row %d: %d available", row, m->n_h);
    const float *h = m->h + (size_t)row * (size_t)m->n_embd;
    if (row < m->gpu_logits) {
        memcpy(logits, gpu_row_logits(m->gpu, row), (size_t)m->n_vocab * sizeof(float));
        return;
    }
    const double t0 = now_sec();
    const size_t mark = m->arena_used;
    mat_mul(m, &m->output, h, 1, logits);
    m->arena_used = mark;
    m->t.lm_head += now_sec() - t0;
}

// One pass of the draft head. h_out is [n][n_embd] and logits covers the last row, if given.
static void mtp_forward(model *m, const int *tokens, const float *h_in, int n, float *h_out, float *logits) {
    if (!m->mtp) die("the MTP head is not loaded");
    if (m->mtp_past + n > m->n_ctx) die("MTP context full: %d + %d > %d", m->mtp_past, n, m->n_ctx);
    const int D = m->n_embd;
    layer *l = &m->layers[m->head];
    const model_timers saved = m->t;
    const double t0 = now_sec();

    m->arena_used = 0;
    float *concat = arena_alloc(m, (size_t)n * (size_t)D * 2 * 4);
    float *embd = arena_alloc(m, (size_t)D * 4);
    for (int t = 0; t < n; t++) {
        model_read_embed_row(m, tokens[t], embd);
        float *row = concat + (size_t)t * (size_t)D * 2;
        rms_norm_mul(D, row, embd, m->enorm, m->rms_eps);
        rms_norm_mul(D, row + D, h_in + (size_t)t * (size_t)D, m->hnorm, m->rms_eps);
    }
    float *inp = arena_alloc(m, (size_t)n * (size_t)D * 4);
    mat_mul(m, &m->eh_proj, concat, n, inp);

    float *norm = arena_alloc(m, (size_t)n * (size_t)D * 4);
    for (int t = 0; t < n; t++)
        rms_norm_mul(D, norm + (size_t)t * (size_t)D, inp + (size_t)t * (size_t)D, l->attn_norm, m->rms_eps);
    float *attn = arena_alloc(m, (size_t)n * (size_t)D * 4);
    attn_full(m, l, &m->slots[m->head_slot], norm, n, m->mtp_past, attn);

    float *sa = arena_alloc(m, (size_t)n * (size_t)D * 4);
    float *post = arena_alloc(m, (size_t)n * (size_t)D * 4);
    for (int t = 0; t < n; t++) {
        const float *a = attn + (size_t)t * (size_t)D, *c = inp + (size_t)t * (size_t)D;
        float *s = sa + (size_t)t * (size_t)D;
        for (int i = 0; i < D; i++) s[i] = a[i] + c[i];
        rms_norm_mul(D, post + (size_t)t * (size_t)D, s, l->post_norm, m->rms_eps);
    }
    float *ff = arena_alloc(m, (size_t)n * (size_t)D * 4);
    ffn(m, l, m->head, -1, post, n, ff);
    float *tmp = arena_alloc(m, (size_t)D * 4);
    for (int t = 0; t < n; t++) {
        const float *f = ff + (size_t)t * (size_t)D, *s = sa + (size_t)t * (size_t)D;
        for (int i = 0; i < D; i++) tmp[i] = f[i] + s[i];
        rms_norm_mul(D, h_out + (size_t)t * (size_t)D, tmp, m->shared_head_norm, m->rms_eps);
    }
    if (logits) mat_mul(m, &m->output, h_out + (size_t)(n - 1) * (size_t)D, 1, logits);

    m->mtp_past += n;
    m->n_h = 0; // the scratch that held the main model's rows was reused
    m->t = saved;
    m->t.mtp += now_sec() - t0;
}

static void mtp_step(model *m, int tok, const float *h_in, float *logits, float *h_out) {
    float *in = xaligned((size_t)m->h_width * sizeof(float));
    memcpy(in, h_in, (size_t)m->h_width * sizeof(float));
    m->draft->forward(m, &tok, in, 1, h_out, logits);
    free(in);
}

static void mtp_rewind(model *m) { m->mtp_past = m->n_past; }

static const float *mtp_pending_h(const model *m) { return m->mtp_pending; }

static void mtp_catchup(model *m, const int *tokens, const float *h_in, int n, const float *h_next) {
    // Accepted rows only reach here, after the caller rolled back the rest.
    m->mtp_past = m->n_past - n;
    // Nobody reads the head's output for these rows. qwen4exp's head on the GPU takes h_out NULL for that and writes its cells and keys only (gpu_q4_mtp.inc); any other head, and a
    // batch the GPU does not take, runs the full pass into a scratch buffer.
    if (!(m->hc && m->gpu && gpu_q4_mtp(m, tokens, h_in, n, NULL, NULL))) {
        float *h_out = xaligned((size_t)n * (size_t)m->h_width * sizeof(float));
        m->draft->forward(m, tokens, h_in, n, h_out, NULL);
        free(h_out);
    }
    memcpy(m->mtp_pending, h_next, (size_t)m->h_width * sizeof(float));
}

// The decode that keeps the head in step: the main model's rows, then the head over the accepted tokens with the previous pending hidden state.
static void mtp_decode(model *m, const int *tokens, int n, float *logits_out) {
    const size_t D = (size_t)m->h_width;
    model_decode_rows(m, tokens, n, n, 0);
    model_row_logits(m, n - 1, logits_out);
    memcpy(m->mtp_rows, m->mtp_pending, D * sizeof(float));
    for (int t = 0; t < n; t++) memcpy(m->mtp_rows + (size_t)(t + 1) * D, model_row_h(m, t), D * sizeof(float));
    mtp_catchup(m, tokens, m->mtp_rows, n, m->mtp_rows + (size_t)n * D);
}

static void mtp_buffers(model *m, int n_ubatch) {
    m->mtp_pending = xcalloc((size_t)m->h_width, sizeof(float));
    m->mtp_rows = xaligned((size_t)(n_ubatch + 1) * (size_t)m->h_width * sizeof(float));
}
static void mtp_load(model *m, const gguf *g, int n_ubatch) {
    char buf[128];
    arch_tensor_name(m->arch, buf, sizeof buf, m->head, ARCH_T_MTP_EH_PROJ);
    load_matrix(m, g, buf, &m->eh_proj);
    arch_tensor_name(m->arch, buf, sizeof buf, m->head, ARCH_T_MTP_ENORM);
    m->enorm = load_f32(m, g, buf);
    arch_tensor_name(m->arch, buf, sizeof buf, m->head, ARCH_T_MTP_HNORM);
    m->hnorm = load_f32(m, g, buf);
    arch_tensor_name(m->arch, buf, sizeof buf, m->head, ARCH_T_MTP_SHARED_HEAD_NORM);
    m->shared_head_norm = load_f32(m, g, buf);
    mtp_buffers(m, n_ubatch);
}
// qwen4exp's head: its tensors are loaded by model_qwen4.c, the buffers are the same as the others.
static void mtp_load_hc(model *m, const gguf *g, int n_ubatch) {
    model_q4_mtp_load(m, g);
    mtp_buffers(m, n_ubatch);
}
static void mtp_free(model *m) {
    free(m->mtp_pending);
    free(m->mtp_rows);
}
static void mtp_reset(model *m) {
    m->mtp_past = 0;
    m->mtp_epoch++;
    memset(m->mtp_pending, 0, (size_t)m->h_width * sizeof(float));
}
static size_t mtp_state_bytes(const model *m) { return (size_t)m->h_width * sizeof(float); }
static void mtp_state_save(const model *m, void *dst) { memcpy(dst, m->mtp_pending, (size_t)m->h_width * sizeof(float)); }
static void mtp_state_load(model *m, const void *src, int n_past) {
    memcpy(m->mtp_pending, src, (size_t)m->h_width * sizeof(float));
    m->mtp_past = n_past;
    m->mtp_epoch++;
}
static void mtp_rollback(model *m) { m->mtp_past = m->n_past; }
static void mtp_fill(model *m, int n_cells) {
    m->mtp_past = n_cells;
    m->mtp_epoch++;
}

// qwen35moe's MTP head behind the draft operations, unchanged: one attention + MoE block that re-enters with the embedding of the next token and the main
// model's hidden state.
const draft_ops draft_mtp_ops = {
    .name = "mtp", .blocks = 1, .load = mtp_load, .forward = mtp_forward, .free = mtp_free, .reset = mtp_reset, .state_bytes = mtp_state_bytes, .state_save = mtp_state_save,
    .state_load = mtp_state_load, .rollback = mtp_rollback, .fill = mtp_fill, .step = mtp_step, .rewind = mtp_rewind, .catchup = mtp_catchup,
    .pending = mtp_pending_h, .decode = mtp_decode,
};


// qwen4exp's MTP head behind the same operations: the hidden state is the 4 streams of the residual (h_width), the head one hyper-connection block (model_qwen4.c).
const draft_ops draft_mtp_hc_ops = {
    .name = "mtp-hc", .blocks = 1, .load = mtp_load_hc, .forward = model_q4_mtp_forward, .free = mtp_free, .reset = mtp_reset, .state_bytes = mtp_state_bytes, .state_save = mtp_state_save,
    .state_load = mtp_state_load, .rollback = mtp_rollback, .fill = mtp_fill, .step = mtp_step, .rewind = mtp_rewind, .catchup = mtp_catchup,
    .pending = mtp_pending_h, .decode = mtp_decode,
};

static const draft_ops *need_draft(const model *m) {
    if (!m->draft) die("the draft head is not loaded");
    return m->draft;
}
void model_mtp_step(model *m, int tok, const float *h_in, float *logits, float *h_out) { need_draft(m)->step(m, tok, h_in, logits, h_out); }
void model_mtp_rewind(model *m) { need_draft(m)->rewind(m); }
const float *model_mtp_pending_h(const model *m) { return need_draft(m)->pending(m); }
void model_mtp_catchup(model *m, const int *tokens, const float *h_in, int n, const float *h_next) { need_draft(m)->catchup(m, tokens, h_in, n, h_next); }

// N1: the hint of the n-gram read-ahead (model.h). Only the GPU path reads the rows on the E-core worker; the CPU (--cpu, SLUICE_PLE_CPU, --dump-attn, which decodes on the CPU) reads them
// on its own thread, so the hint is ignored there.
void model_decode_hint(model *m, const int *next_tokens, int n_next) {
    if (!m->gpu || m->dbg_attn || m->ple_layer < 0 || getenv("SLUICE_PLE_CPU")) return;
    model_q4_ple_pre_hint(m, next_tokens, n_next);
}

void model_decode(model *m, const int *tokens, int n, float *logits_out) {
    if (!m->draft) {
        model_decode_rows(m, tokens, n, 1, 0);
        model_row_logits(m, 0, logits_out);
        return;
    }
    m->draft->decode(m, tokens, n, logits_out);
}

void *model_arena_alloc(model *m, size_t n) { return arena_alloc(m, n); }
float *model_load_f32(model *m, const gguf *g, const char *name) { return load_f32(m, g, name); }
void model_set_lora(model *m, struct lora_set *ls) {
    if (m->lora && m->lora != ls) lora_free(m->lora);
    m->lora = ls;
    m->lora_active = lora_active(ls);
    if (m->gpu) gpu_lora_attach(m->gpu, m->lora_active ? ls : NULL);
}

const struct lora_set *model_lora(const model *m) { return m ? m->lora : NULL; }

void model_load_matrix(model *m, const gguf *g, const char *name, matrix *out) { load_matrix(m, g, name, out); }
float *model_load_f32_from(model *m, const gguf *g, int fd_override, const char *name) { return load_f32_from(m, g, fd_override, name); }
void model_load_matrix_from(model *m, const gguf *g, int fd_override, const char *name, matrix *out) { load_matrix_from(m, g, fd_override, name, out); }
void model_mat_mul(model *m, const matrix *w, const float *in, int n, float *out) { mat_mul(m, w, in, n, out); }
void model_rms_norm_mul(int dim, float *y, const float *x, const float *w, float eps) { rms_norm_mul(dim, y, x, w, eps); }
void model_attn_linear(model *m, layer *l, slot_state *st, const float *x, int n, int n_keep, float *out) { attn_linear(m, l, st, x, n, n_keep, out); }
void model_attn_full(model *m, layer *l, slot_state *st, const float *x, int n, int pos0, float *out) { attn_full(m, l, st, x, n, pos0, out); }
void model_ffn(model *m, layer *l, int il, int si, const float *x, int n, float *out) { ffn(m, l, il, si, x, n, out); }
void model_gdn_gated_norm(model *m, const float *ssm_norm, float *attn, float *z, int n) { gdn_gated_norm(m, ssm_norm, attn, z, n); }

// One token's attention over given cells (or all cells up to pos when cells is NULL), for the unit test of the gathered scan (tests/test_q4_idx.c): q [heads][head_dim].
void model_attn_scan(model *m, slot_state *st, const float *q, int pos, const int *cells, int n_cells, float *out) {
    int count = cells ? n_cells : -1;
    int *cp = (int *)cells;
    idx_sel sel = {&count, &cp};
    attn_ctx c = {m, st, 1, pos, q, out, &sel};
    for (int kh = 0; kh < m->n_head_kv; kh++) attn_scan_parallel(&c, 0, kh);
}

int model_set_steer(model *m, const char *path, float scale, int mode, int layer_first, int layer_last, char *err, size_t errsz) {
    if (!path || !*path) {
        steer_free(m->steer);
        m->steer = NULL;
        m->steer_scale = 0.0f;
        return 0;
    }
    steer_vec *sv = steer_load(path, m->n_layer, m->n_embd, mode, layer_first, layer_last, err, errsz);
    if (!sv) return -1;
    steer_free(m->steer);
    m->steer = sv;
    m->steer_scale = scale;
    return 0;
}

void model_set_steer_scale(model *m, float scale) { m->steer_scale = scale; }
float model_steer_scale(const model *m) { return m ? m->steer_scale : 0.0f; }
int model_steer_loaded(const model *m) { return m && m->steer != NULL; }
void model_steer_fingerprint(const model *m, char out_hex[65]) {
    if (!m) { out_hex[0] = '\0'; return; }
    steer_fingerprint(m->steer, m->steer_scale, out_hex);
}
void model_steer_fingerprint_at(const model *m, float scale, char out_hex[65]) {
    if (!m) { out_hex[0] = '\0'; return; }
    steer_fingerprint(m->steer, scale, out_hex);
}
uint64_t model_steer_fingerprint_u64(const model *m) {
    return m ? steer_fingerprint_u64(m->steer, m->steer_scale) : 0;
}
