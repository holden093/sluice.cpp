// Architecture qwen4exp (Qwen4-35B-A3B): its GGUF keys and tensor names, and the check that a file holds every tensor of the model with the expected shape.
// The backbone is qwen35moe's (Gated DeltaNet and attention blocks, a routed and a shared expert); new are the hyper-connection mixers, the indexer of the
// attention blocks, the n-gram (PLE) layer and a different MTP head (docs/roadmap/epic-evidence/Q4/0/report.md). The CPU forward is src/model_qwen4.c; the GPU forward is src/sycl/gpu_sycl.cpp (q4_run, Q4.9e).
#include "arch.h"
#include "model_impl.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t kv_elem(const gguf_kv *kv, uint64_t i) {
    const uint8_t *p = kv->data;
    switch (kv->el_type) {
        case 4: case 5: { uint32_t v; memcpy(&v, p + 4 * i, 4); return v; }
        case 10: case 11: { uint64_t v; memcpy(&v, p + 8 * i, 8); return v; }
        case 7: case 0: case 1: return p[i];
    }
    return 0;
}

// An array key into out[0..max); returns the number of elements read (0 when the key is absent).
static int read_arr(const gguf *g, const arch_desc *d, const char *suffix, uint64_t *out, int max) {
    char k[96];
    const gguf_kv *kv = gguf_find_kv(g, arch_key(d, k, sizeof k, suffix));
    if (!kv) return 0;
    if (kv->type != 9) die("%s is not an array", k);
    const int n = kv->n < (uint64_t)max ? (int)kv->n : max;
    for (int i = 0; i < n; i++) out[i] = kv_elem(kv, (uint64_t)i);
    return n;
}

static void read_params(const arch_desc *d, const gguf *g, arch_params *o) {
    char k[96];
#define U32(suffix) gguf_u32(g, arch_key(d, k, sizeof k, suffix))
#define F32(suffix) gguf_f32(g, arch_key(d, k, sizeof k, suffix))
    memset(o, 0, sizeof *o);
    o->n_embd = (int)U32("embedding_length");
    o->n_expert = (int)U32("expert_count");
    o->n_ff = (int)U32("expert_feed_forward_length");
    o->n_expert_used = gguf_find_kv(g, arch_key(d, k, sizeof k, "expert_used_count")) ? (int)U32("expert_used_count") : d->default_expert_used;
    o->n_head = (int)U32("attention.head_count");
    o->n_head_kv = (int)U32("attention.head_count_kv");
    o->head_dim = (int)U32("attention.key_length");
    o->ssm_state = (int)U32("ssm.state_size");
    o->ssm_groups = (int)U32("ssm.group_count");
    o->ssm_vheads = (int)U32("ssm.time_step_rank");
    o->ssm_kernel = (int)U32("ssm.conv_kernel");
    o->ssm_inner = (int)U32("ssm.inner_size");
    o->rms_eps = F32("attention.layer_norm_rms_epsilon");
    o->freq_base = F32("rope.freq_base");
    o->n_rot = (int)U32("rope.dimension_count");
    o->n_block = U32("block_count");
    o->n_mtp = gguf_find_kv(g, arch_key(d, k, sizeof k, "nextn_predict_layers")) ? U32("nextn_predict_layers") : 0;
    o->attn_every = U32("full_attention_interval");
    o->gdn_gate_sigmoid = 1; // build_norm_gated: sigmoid(z), not silu(z)
    o->q4.hc = (int)U32("hyper_connection.count");
    o->q4.hc_rank = (int)U32("hyper_connection.low_rank");
    o->q4.idx_heads = (int)U32("attention.indexer.head_count");
    o->q4.idx_dim = (int)U32("attention.indexer.key_length");
    o->q4.idx_top_k = (int)U32("attention.indexer.top_k");
    if (o->n_block > 64) die("qwen4exp: %u blocks, at most 64 are supported", o->n_block);
    uint64_t a[64];
    int n = read_arr(g, d, "attention.compress_ratios", a, 64);
    for (int i = 0; i < n; i++) o->q4.compress[i] = (int)a[i];
    n = read_arr(g, d, "attention.recurrent_layers", a, 64);
    if (n) {
        if ((uint32_t)n != o->n_block) die("qwen4exp: attention.recurrent_layers has %d entries for %u blocks", n, o->n_block);
        for (int i = 0; i < n; i++) o->q4.is_attn[i] = !a[i];
    } else {
        for (uint32_t i = 0; i < o->n_block; i++) o->q4.is_attn[i] = (i + 1) % o->attn_every == 0;
    }
    uint64_t layers[8];
    n = read_arr(g, d, "ple.layers", layers, 8);
    if (n != 1) die("qwen4exp: ple.layers lists %d layers, exactly one is supported", n);
    o->q4.ple_layer = (int)layers[0];
    o->q4.ple_ngram = (int)U32("ple.ngram_size");
    o->q4.ple_heads = (int)U32("ple.heads_per_ngram");
    o->q4.ple_conv = (int)U32("ple.conv_kernel");
    o->q4.ple_eos = (int)U32("ple.eos_token_id");
    o->q4.ple_image = gguf_find_kv(g, arch_key(d, k, sizeof k, "ple.image_token_id")) ? (int)U32("ple.image_token_id") : o->q4.ple_eos;
    o->q4.ple_row = (int)U32("embedding_length_per_layer_input");
    // A table row is whole blocks of 32 values (IQ4_NL, 18 bytes each, Q8_0, 34 bytes each, or BF16; the type is checked at load): at most 4,096 values = 8,192 bytes. The reader itself (model_ple.c) takes rows up to 1 MiB of any type.
    if (o->q4.ple_row < 32 || o->q4.ple_row % 32 || o->q4.ple_row > 4096) die("qwen4exp: embedding_length_per_layer_input is %d, it must be a multiple of 32 between 32 and 4096", o->q4.ple_row);
    o->q4.ple_n_heads = (o->q4.ple_ngram - 1) * o->q4.ple_heads;
    if (o->q4.ple_ngram < 2 || o->q4.ple_ngram > 8 || o->q4.ple_n_heads < 1 || o->q4.ple_n_heads > 16) die("qwen4exp: n-gram size %d with %d heads is not supported", o->q4.ple_ngram, o->q4.ple_heads);
    if (read_arr(g, d, "ple.layer_multipliers", o->q4.ple_mult, 8) < o->q4.ple_ngram) die("qwen4exp: ple.layer_multipliers has fewer than %d entries", o->q4.ple_ngram);
    if (read_arr(g, d, "ple.head_offsets", o->q4.ple_off, 16) < o->q4.ple_n_heads) die("qwen4exp: ple.head_offsets has fewer than %d entries", o->q4.ple_n_heads);
    if (read_arr(g, d, "ple.head_vocab_sizes", o->q4.ple_vocab, 16) < o->q4.ple_n_heads) die("qwen4exp: ple.head_vocab_sizes has fewer than %d entries", o->q4.ple_n_heads);
#undef U32
#undef F32
}

static char *tensor_name(char *buf, size_t cap, int il, arch_tensor t) {
    static const char *const names[ARCH_T_COUNT] = {
        [ARCH_T_TOKEN_EMBD] = "token_embd.weight", [ARCH_T_OUTPUT] = "output.weight",
        [ARCH_T_GATE_INP] = "blk.%d.ffn_gate_inp.weight", [ARCH_T_GATE_SHEXP] = "blk.%d.ffn_gate_shexp.weight",
        [ARCH_T_UP_SHEXP] = "blk.%d.ffn_up_shexp.weight", [ARCH_T_DOWN_SHEXP] = "blk.%d.ffn_down_shexp.weight",
        [ARCH_T_GATE_INP_SHEXP] = "blk.%d.ffn_gate_inp_shexp.weight",
        [ARCH_T_GATE_EXPS] = "blk.%d.ffn_gate_exps.weight", [ARCH_T_UP_EXPS] = "blk.%d.ffn_up_exps.weight",
        [ARCH_T_DOWN_EXPS] = "blk.%d.ffn_down_exps.weight",
        [ARCH_T_ATTN_QKV_GATE] = "blk.%d.attn_qkv_gate.weight", [ARCH_T_SSM_BETA_ALPHA] = "blk.%d.ssm_beta_alpha.weight",
        [ARCH_T_SSM_OUT] = "blk.%d.ssm_out.weight", [ARCH_T_SSM_CONV1D] = "blk.%d.ssm_conv1d.weight",
        [ARCH_T_SSM_DT] = "blk.%d.ssm_dt.bias", [ARCH_T_SSM_A] = "blk.%d.ssm_a", [ARCH_T_SSM_NORM] = "blk.%d.ssm_norm.weight",
        [ARCH_T_ATTN_Q] = "blk.%d.attn_q.weight", [ARCH_T_ATTN_K] = "blk.%d.attn_k.weight", [ARCH_T_ATTN_V] = "blk.%d.attn_v.weight",
        [ARCH_T_ATTN_OUT] = "blk.%d.attn_output.weight", [ARCH_T_Q_NORM] = "blk.%d.attn_q_norm.weight",
        [ARCH_T_K_NORM] = "blk.%d.attn_k_norm.weight",
        [ARCH_T_MTP_EH_PROJ] = "blk.%d.nextn.eh_proj.weight", [ARCH_T_MTP_ENORM] = "blk.%d.nextn.enorm.weight",
        [ARCH_T_MTP_HNORM] = "blk.%d.nextn.hnorm.weight",
        [ARCH_T_MTP_HC_HEAD_NORM] = "blk.%d.nextn.hc_head_norm.weight", [ARCH_T_MTP_HC_HEAD_DOWN] = "blk.%d.nextn.hc_head_down.weight",
        [ARCH_T_MTP_HC_HEAD_UP] = "blk.%d.nextn.hc_head_up.weight",
        [ARCH_T_HC_ATTN_NORM] = "blk.%d.hc_attn_norm.weight", [ARCH_T_HC_ATTN_DOWN_INJECT] = "blk.%d.hc_attn_down_inject.weight",
        [ARCH_T_HC_ATTN_UP] = "blk.%d.hc_attn_up.weight", [ARCH_T_HC_FFN_NORM] = "blk.%d.hc_ffn_norm.weight",
        [ARCH_T_HC_FFN_DOWN_INJECT] = "blk.%d.hc_ffn_down_inject.weight", [ARCH_T_HC_FFN_UP] = "blk.%d.hc_ffn_up.weight",
        [ARCH_T_OUT_HC_NORM] = "output_hc_norm.weight", [ARCH_T_OUT_HC_DOWN] = "output_hc_down.weight", [ARCH_T_OUT_HC_UP] = "output_hc_up.weight",
        [ARCH_T_IDX_Q_PROJ] = "blk.%d.indexer.q_proj.weight", [ARCH_T_IDX_K_PROJ] = "blk.%d.indexer.k_proj.weight",
        [ARCH_T_IDX_Q_NORM] = "blk.%d.indexer.q_norm.weight", [ARCH_T_IDX_K_NORM] = "blk.%d.indexer.k_norm.weight",
        [ARCH_T_PLE_KEY] = "blk.%d.ple_key.weight", [ARCH_T_PLE_VALUE] = "blk.%d.ple_value.weight", [ARCH_T_PLE_CONV1D] = "blk.%d.ple_conv1d.weight",
        [ARCH_T_PLE_NORM_KEY] = "blk.%d.ple_norm_key.weight", [ARCH_T_PLE_NORM_QUERY] = "blk.%d.ple_norm_query.weight",
        [ARCH_T_PLE_NORM_CONV] = "blk.%d.ple_norm_conv.weight", [ARCH_T_PLE_TABLE] = "per_layer_token_embd.weight",
    };
    // output_norm, attn_norm, post_attention_norm, the separate qkv/gate/beta/alpha and shared_head_norm do not exist in this model: the hyper-connection mixers carry the norms.
    if (!names[t]) snprintf(buf, cap, "(qwen4exp has no tensor %d)", (int)t);
    else snprintf(buf, cap, names[t], il);
    return buf;
}

// Same rule as qwen35moe: layer il once, state slot il; the blocks that recurrent_layers marks are attention, the rest Gated DeltaNet.
static int build_schedule(const arch_desc *d, const arch_params *p, int n_layer, arch_step *out, char *err, size_t errsz) {
    (void)d;
    if (n_layer > ARCH_MAX_STEPS || n_layer > 64) {
        snprintf(err, errsz, "the model has %d layers, at most %d are supported", n_layer, ARCH_MAX_STEPS);
        return -1;
    }
    for (int il = 0; il < n_layer; il++)
        out[il] = (arch_step){.physical = il, .kind = p->q4.is_attn[il] ? ARCH_KIND_ATTN : ARCH_KIND_GDN, .slot = il, .pass = 0, .prev_bank = -1};
    return n_layer;
}

static int streamed(const char *name) { return strstr(name, "_exps.") || !strcmp(name, "token_embd.weight") || !strcmp(name, "per_layer_token_embd.weight"); }

// ---- the check ----------------------------------------------------------------------------------------------------------------------------------------------

typedef struct {
    const gguf *g;
    const arch_desc *d;
    char *err;
    size_t errsz;
    int n_seen;
    uint64_t bytes_resident, bytes_experts, bytes_embd, bytes_table, bytes_mtp;
    int in_mtp;
} ck;

// The name of a GGML type for a message; the number alone for a type this file does not name.
static const char *type_name(uint32_t t) {
    switch (t) {
        case T_F32: return "F32";
        case T_F16: return "F16";
        case T_BF16: return "BF16";
        case T_Q8_0: return "Q8_0";
        case T_Q3_K: return "Q3_K";
        case T_Q4_K: return "Q4_K";
        case T_Q5_K: return "Q5_K";
        case T_Q6_K: return "Q6_K";
        case T_IQ3_S: return "IQ3_S";
        case T_IQ4_XS: return "IQ4_XS";
        case T_IQ4_NL: return "IQ4_NL";
        case T_IQ1_M: return "IQ1_M";
        case T_IQ2_XXS: return "IQ2_XXS";
        case T_IQ2_XS: return "IQ2_XS";
        case T_IQ2_S: return "IQ2_S";
        case T_IQ3_XXS: return "IQ3_XXS";
        case T_XE2_Q8: return "XE2_Q8";
        case T_XE2_Q4: return "XE2_Q4";
        case T_XE2_Q3: return "XE2_Q3";
        case T_XE2_Q2: return "XE2_Q2";
        default: return "an unknown type";
    }
}

static int type_ok(uint32_t t, const uint32_t *allowed) {
    for (; *allowed != 0xffffffffu; allowed++)
        if (*allowed == t) return 1;
    return 0;
}

// The weight types the supported files use, by role (docs/models/supported-files.md): a type outside a role's list is refused at load.
#define PROJ (const uint32_t[]){T_Q8_0, T_Q5_K, T_Q6_K, T_BF16, T_XE2_Q8, T_XE2_Q4, 0xffffffffu}      // dense matrices: attention, DeltaNet, shared expert, hyper-connection, MTP and output mixer
// The GSQ-RCO files (Q4.12k-b1) also have Q4_K and IQ4_XS dense matrices, in these roles only: attention q, k, v and output, the DeltaNet's qkv and gate and output projection, the shared expert, the
// hyper-connections' inject and up matrices, and the MTP block's eh_proj and head mixer. The beta-alpha matrix and the output mixer keep PROJ (BF16 in every supported file).
#define PROJ_LOW (const uint32_t[]){T_Q8_0, T_Q5_K, T_Q6_K, T_BF16, T_Q4_K, T_IQ4_XS, T_XE2_Q8, T_XE2_Q4, T_XE2_Q3, T_XE2_Q2, 0xffffffffu}
#define EXPS (const uint32_t[]){T_Q4_K, T_Q5_K, T_Q6_K, T_IQ4_XS, T_Q8_0, T_IQ3_S, T_IQ3_XXS, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ1_M, T_XE2_Q8, T_XE2_Q4, T_XE2_Q3, T_XE2_Q2, 0xffffffffu}         // routed expert matrices of the trunk
#define EXPS_MTP (const uint32_t[]){T_Q4_K, T_Q5_K, T_Q6_K, T_IQ4_XS, T_Q8_0, T_BF16, T_IQ3_S, T_IQ3_XXS, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ1_M, T_XE2_Q8, T_XE2_Q4, T_XE2_Q3, T_XE2_Q2, 0xffffffffu} // and of the MTP block
#define HALF (const uint32_t[]){T_BF16, T_F16, T_Q8_0, T_XE2_Q8, 0xffffffffu}               // indexer and per-layer-embedding projections
#define EMBD (const uint32_t[]){T_Q5_K, T_Q6_K, T_Q8_0, T_BF16, T_XE2_Q8, T_XE2_Q4, 0xffffffffu}      // output
#define TOKEMBD (const uint32_t[]){T_Q5_K, T_Q6_K, T_Q8_0, T_BF16, T_XE2_Q8, T_XE2_Q4, 0xffffffffu}   // token embedding
#define F32_ONLY (const uint32_t[]){T_F32, 0xffffffffu}

// One tensor: present, in part `part` when that is not 0, with the shape ne[0..nd) (a dimension of 0 is not checked) and one of the allowed types. Returns 0 and sets err on the first problem.
static int want(ck *c, const char *name, int nd, int64_t a, int64_t b, int64_t e, const uint32_t *types, int part, int kind) {
    if (c->err[0]) return 0;
    const gguf_tensor *t = gguf_find_tensor(c->g, name);
    if (!t) { snprintf(c->err, c->errsz, "the model has no tensor %s", name); return 0; }
    // part 0 asks for nothing (ggml-org's Q8_0 spreads its tensors over parts 2 and 3); the n-gram table must be in part 2
    if (part && t->part != part) { snprintf(c->err, c->errsz, "tensor %s is in part %d of the model, expected part %d", name, t->part + 1, part + 1); return 0; }
    const int64_t ne[3] = {a, b, e};
    for (int i = 0; i < 4; i++) {
        const int64_t w = i < nd ? ne[i] : 1;
        if (w != 0 && t->ne[i] != w) {
            snprintf(c->err, c->errsz, "tensor %s has shape [%lld, %lld, %lld, %lld], expected %d dimension(s) starting [%lld, %lld, %lld]", name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
                     (long long)t->ne[3], nd, (long long)a, (long long)b, (long long)e);
            return 0;
        }
    }
    if (!type_ok(t->type, types) && types[0] != 0xffffffffu) { snprintf(c->err, c->errsz, "tensor %s has weight type %s (%u), which this model does not use there: the file is not supported (the supported files are listed in docs/models/supported-files.md)", name, type_name(t->type), t->type); return 0; }
    if (t->size == 0) { snprintf(c->err, c->errsz, "tensor %s has a type the loader cannot size (%u)", name, t->type); return 0; }
    c->n_seen++;
    if (c->in_mtp) c->bytes_mtp += t->size;
    if (kind == 1) c->bytes_experts += t->size;
    else if (kind == 2) c->bytes_embd += t->size;
    else if (kind == 3) c->bytes_table += t->size;
    else c->bytes_resident += t->size;
    return 1;
}

static int check(const arch_desc *d, const gguf *g, const arch_params *p, char *err, size_t errsz, FILE *report) {
    err[0] = 0;
    ck c = {.g = g, .d = d, .err = err, .errsz = errsz};
    char buf[160];
#define NAME(il, t) arch_tensor_name(d, buf, sizeof buf, (il), (t))
    const int E = p->n_embd, hc = p->q4.hc, hcd = hc * E, R = p->q4.hc_rank, ne = p->n_expert, ff = p->n_ff;
    const int n_layer = (int)(p->n_block - p->n_mtp);
    if (p->n_mtp > 1) { snprintf(err, errsz, "qwen4exp has one MTP block, the file has %u", p->n_mtp); return 0; }
    const gguf_tensor *emb = gguf_find_tensor(g, "token_embd.weight");
    if (!emb) { snprintf(err, errsz, "the model has no tensor token_embd.weight"); return 0; }
    const int64_t V = emb->ne[1];
    want(&c, NAME(0, ARCH_T_TOKEN_EMBD), 2, E, V, 0, TOKEMBD, 0, 2);
    want(&c, NAME(0, ARCH_T_OUTPUT), 2, E, V, 0, EMBD, 0, 0);
    want(&c, NAME(0, ARCH_T_OUT_HC_NORM), 1, hcd, 0, 0, F32_ONLY, 0, 0);
    want(&c, NAME(0, ARCH_T_OUT_HC_DOWN), 2, hcd, R, 0, PROJ, 0, 0);
    want(&c, NAME(0, ARCH_T_OUT_HC_UP), 2, R, hcd, 0, PROJ, 0, 0);
    // the n-gram table lives in the second file: rows of ple_row values, enough rows for every head's range
    uint64_t rows = 0;
    for (int h = 0; h < p->q4.ple_n_heads; h++)
        if (p->q4.ple_off[h] + p->q4.ple_vocab[h] > rows) rows = p->q4.ple_off[h] + p->q4.ple_vocab[h];
    if (g->table && !c.err[0]) { // a separate table file (--ngram-table): its own message, naming both files
        const char *name = NAME(0, ARCH_T_PLE_TABLE);
        const gguf_tensor *tb = gguf_find_tensor(g, name);
        const char *model_path = gguf_part_path(g, 0);
        const uint64_t padded = (rows + 511) / 512 * 512; // the published tables pad the rows the hash can reach to a multiple of 512
        if (!tb || strcmp(gguf_part_path(g, tb->part), g->table))
            snprintf(err, errsz, "the n-gram table %s does not match the model %s: it has no tensor %s", g->table, model_path, name);
        else if (tb->type != T_IQ4_NL && tb->type != T_BF16 && tb->type != T_Q8_0)
            snprintf(err, errsz, "the n-gram table %s does not match the model %s: its rows are type %s, not IQ4_NL, Q8_0 or BF16", g->table, model_path, type_name(tb->type));
        else if (tb->ne[0] != p->q4.ple_row)
            snprintf(err, errsz, "the n-gram table %s does not match the model %s: its rows have %lld values, the model's %d", g->table, model_path, (long long)tb->ne[0], p->q4.ple_row);
        else if ((uint64_t)tb->ne[1] < rows || (uint64_t)tb->ne[1] > padded)
            snprintf(err, errsz, "the n-gram table %s does not match the model %s: it has %lld rows, the model's hash needs %llu to %llu", g->table, model_path, (long long)tb->ne[1], (unsigned long long)rows,
                     (unsigned long long)padded);
        if (err[0]) return 0;
    }
    if (g->is_sluice && !g->table && !c.err[0] && !gguf_find_tensor(g, NAME(0, ARCH_T_PLE_TABLE))) {
        snprintf(err, errsz, ".sluice models omit the external n-gram table (%s): pass it with --ngram-table FILE", NAME(0, ARCH_T_PLE_TABLE));
        return 0;
    }
    want(&c, NAME(0, ARCH_T_PLE_TABLE), 2, p->q4.ple_row, 0, 0, (const uint32_t[]){T_IQ4_NL, T_Q8_0, T_BF16, 0xffffffffu}, g->n_parts > 1 ? 1 : 0, 3); // a one-file model has it inside
    if (!c.err[0]) {
        const gguf_tensor *tb = gguf_find_tensor(g, NAME(0, ARCH_T_PLE_TABLE));
        if ((uint64_t)tb->ne[1] < rows) snprintf(err, errsz, "the n-gram table has %lld rows, the head ranges need %llu", (long long)tb->ne[1], (unsigned long long)rows);
    }
    for (int il = 0; il < (int)p->n_block && !c.err[0]; il++) {
        c.in_mtp = il >= n_layer;
        const int attn = p->q4.is_attn[il];
        want(&c, NAME(il, ARCH_T_HC_ATTN_NORM), 1, hcd, 0, 0, F32_ONLY, 0, 0);
        want(&c, NAME(il, ARCH_T_HC_FFN_NORM), 1, hcd, 0, 0, F32_ONLY, 0, 0);
        want(&c, NAME(il, ARCH_T_HC_ATTN_DOWN_INJECT), 2, hcd, R + hc, 0, PROJ_LOW, 0, 0);
        want(&c, NAME(il, ARCH_T_HC_FFN_DOWN_INJECT), 2, hcd, R + hc, 0, PROJ_LOW, 0, 0);
        want(&c, NAME(il, ARCH_T_HC_ATTN_UP), 2, R, hcd, 0, PROJ_LOW, 0, 0);
        want(&c, NAME(il, ARCH_T_HC_FFN_UP), 2, R, hcd, 0, PROJ_LOW, 0, 0);
        want(&c, NAME(il, ARCH_T_GATE_INP), 2, E, ne, 0, F32_ONLY, 0, 0);
        want(&c, NAME(il, ARCH_T_GATE_INP_SHEXP), 1, E, 0, 0, F32_ONLY, 0, 0);
        want(&c, NAME(il, ARCH_T_GATE_EXPS), 3, E, ff, ne, c.in_mtp ? EXPS_MTP : EXPS, 0, 1);
        want(&c, NAME(il, ARCH_T_UP_EXPS), 3, E, ff, ne, c.in_mtp ? EXPS_MTP : EXPS, 0, 1);
        want(&c, NAME(il, ARCH_T_DOWN_EXPS), 3, ff, E, ne, c.in_mtp ? EXPS_MTP : EXPS, 0, 1);
        want(&c, NAME(il, ARCH_T_GATE_SHEXP), 2, E, ff, 0, PROJ_LOW, 0, 0);
        want(&c, NAME(il, ARCH_T_UP_SHEXP), 2, E, ff, 0, PROJ_LOW, 0, 0);
        want(&c, NAME(il, ARCH_T_DOWN_SHEXP), 2, ff, E, 0, PROJ_LOW, 0, 0);
        if (attn) {
            const int qd = p->head_dim * p->n_head, kd = p->head_dim * p->n_head_kv;
            want(&c, NAME(il, ARCH_T_ATTN_Q), 2, E, 2 * qd, 0, PROJ_LOW, 0, 0); // the query and its output gate, interleaved per head
            want(&c, NAME(il, ARCH_T_ATTN_K), 2, E, kd, 0, PROJ_LOW, 0, 0);
            want(&c, NAME(il, ARCH_T_ATTN_V), 2, E, kd, 0, PROJ_LOW, 0, 0);
            want(&c, NAME(il, ARCH_T_ATTN_OUT), 2, qd, E, 0, PROJ_LOW, 0, 0);
            want(&c, NAME(il, ARCH_T_Q_NORM), 1, p->head_dim, 0, 0, F32_ONLY, 0, 0);
            want(&c, NAME(il, ARCH_T_K_NORM), 1, p->head_dim, 0, 0, F32_ONLY, 0, 0);
            if (p->q4.compress[il] > 0) {
                want(&c, NAME(il, ARCH_T_IDX_Q_PROJ), 2, E, (int64_t)p->q4.idx_heads * p->q4.idx_dim, 0, HALF, 0, 0);
                want(&c, NAME(il, ARCH_T_IDX_K_PROJ), 2, E, p->q4.idx_dim, 0, HALF, 0, 0);
                want(&c, NAME(il, ARCH_T_IDX_Q_NORM), 1, p->q4.idx_dim, 0, 0, F32_ONLY, 0, 0);
                want(&c, NAME(il, ARCH_T_IDX_K_NORM), 1, p->q4.idx_dim, 0, 0, F32_ONLY, 0, 0);
            }
        } else {
            const int conv = 2 * p->ssm_groups * p->ssm_state + p->ssm_vheads * p->ssm_state;
            want(&c, NAME(il, ARCH_T_ATTN_QKV_GATE), 2, E, conv + p->ssm_inner, 0, PROJ_LOW, 0, 0);
            want(&c, NAME(il, ARCH_T_SSM_BETA_ALPHA), 2, E, 2 * p->ssm_vheads, 0, PROJ, 0, 0);
            want(&c, NAME(il, ARCH_T_SSM_CONV1D), 2, p->ssm_kernel, conv, 0, F32_ONLY, 0, 0);
            want(&c, NAME(il, ARCH_T_SSM_DT), 1, p->ssm_vheads, 0, 0, F32_ONLY, 0, 0);
            want(&c, NAME(il, ARCH_T_SSM_A), 1, p->ssm_vheads, 0, 0, F32_ONLY, 0, 0);
            want(&c, NAME(il, ARCH_T_SSM_NORM), 1, p->ssm_state, 0, 0, F32_ONLY, 0, 0);
            want(&c, NAME(il, ARCH_T_SSM_OUT), 2, p->ssm_inner, E, 0, PROJ_LOW, 0, 0);
        }
        if (il == p->q4.ple_layer) {
            want(&c, NAME(il, ARCH_T_PLE_KEY), 2, (int64_t)p->q4.ple_n_heads * p->q4.ple_row, hcd, 0, HALF, 0, 0); // the rows of all heads side by side are its input
            want(&c, NAME(il, ARCH_T_PLE_VALUE), 2, (int64_t)p->q4.ple_n_heads * p->q4.ple_row, E, 0, HALF, 0, 0);
            want(&c, NAME(il, ARCH_T_PLE_CONV1D), 2, p->q4.ple_conv, hcd, 0, HALF, 0, 0);
            want(&c, NAME(il, ARCH_T_PLE_NORM_KEY), 1, hcd, 0, 0, F32_ONLY, 0, 0);
            want(&c, NAME(il, ARCH_T_PLE_NORM_QUERY), 1, hcd, 0, 0, F32_ONLY, 0, 0);
            want(&c, NAME(il, ARCH_T_PLE_NORM_CONV), 1, hcd, 0, 0, F32_ONLY, 0, 0);
        }
        if (c.in_mtp) {
            want(&c, NAME(il, ARCH_T_MTP_EH_PROJ), 2, 2 * E, E, 0, PROJ_LOW, 0, 0);
            want(&c, NAME(il, ARCH_T_MTP_ENORM), 1, E, 0, 0, F32_ONLY, 0, 0);
            want(&c, NAME(il, ARCH_T_MTP_HNORM), 1, hcd, 0, 0, F32_ONLY, 0, 0);
            want(&c, NAME(il, ARCH_T_MTP_HC_HEAD_NORM), 1, hcd, 0, 0, F32_ONLY, 0, 0);
            want(&c, NAME(il, ARCH_T_MTP_HC_HEAD_DOWN), 2, hcd, R, 0, PROJ_LOW, 0, 0);
            want(&c, NAME(il, ARCH_T_MTP_HC_HEAD_UP), 2, R, hcd, 0, PROJ_LOW, 0, 0);
        }
    }
    if (c.err[0]) return 0;
    if (c.n_seen != g->n_tensors) {
        for (int i = 0; i < g->n_tensors; i++) {
            // the first tensor that no rule above named: find it by name against the rules is not possible here, so say the count and the first suspicious name
            if (!strncmp(g->tensors[i].name, "blk.", 4)) {
                int il = atoi(g->tensors[i].name + 4);
                if (il >= (int)p->n_block) { snprintf(err, errsz, "tensor %s belongs to block %d, the model has %u", g->tensors[i].name, il, p->n_block); return 0; }
            }
        }
        snprintf(err, errsz, "the file has %d tensors, the architecture accounts for %d: it holds tensors this loader does not know", g->n_tensors, c.n_seen);
        return 0;
    }
    if (report)
        fprintf(report, "qwen4exp: %d tensors in %d file(s); resident %.2f GiB (of which the MTP block %.2f GiB with its experts), routed experts %.2f GiB (streamed), token_embd %.2f GiB (rows read), n-gram table %.2f GiB (rows read, %s)\n",
                c.n_seen, g->n_parts, (double)c.bytes_resident / (1 << 30), (double)c.bytes_mtp / (1 << 30), (double)c.bytes_experts / (1 << 30), (double)c.bytes_embd / (1 << 30), (double)c.bytes_table / (1 << 30), g->table ? "from the separate table file" : g->n_parts > 1 ? "part 2" : "in the model file");
    return 1;
}

// Unsloth's BF16 table (DASLab's BF16 table has the same bytes after its header) and the IQ4_NL table (part 2 of Unsloth's split model), and DASLab's Q8_0 table: the values of docs/models/supported-files.md.
static const arch_table TABLES[] = {
    {.size = 40960917696ull, .head = 0x71829e5f9456e77eull, .tail = 0xe71dcf9d4d948f3cull},
    {.size = 11520258240ull, .head = 0x7e1395cda3988b7eull, .tail = 0xd9ed734fd5ef695dull},
    {.size = 21760487616ull, .head = 0x295444f6d6cb78a5ull, .tail = 0x4e3cccd921943e97ull},
};

const arch_desc arch_qwen4exp = {
    .name = "qwen4exp",
    .key_prefix = "qwen4exp",
    .default_expert_used = 8,
    .default_pretok = "qwen4",
    .read_params = read_params,
    .tensor_name = tensor_name,
    .build_schedule = build_schedule,
    .streamed = streamed,
    .check = check,
    .forward = model_q4_forward,
    .extra = &q4_extra_ops,
    .draft = &draft_mtp_hc_ops,
    .ngram_table = 1,
    .tables = TABLES,
    .n_tables = (int)(sizeof TABLES / sizeof *TABLES),
};
