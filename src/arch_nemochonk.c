// Architecture nemochonk (Mistral 5 Nano Preview): its GGUF keys, tensor names, schedule, and file validation.
// Supports trunk-only, MTP-only (companion draft model), and combined GGUF files across all GSQ-RCO quantization builds and MXFP4 MTP.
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

static int read_u32_arr_or_scalar(const gguf *g, const arch_desc *d, const char *suffix, int *out, int n_block, int req) {
    char k[96];
    const gguf_kv *kv = gguf_find_kv(g, arch_key(d, k, sizeof k, suffix));
    if (!kv) {
        if (req) die("missing key %s", k);
        return 0;
    }
    if (kv->type == 9) {
        if (kv->n < (uint64_t)n_block) die("%s has %llu entries for %d blocks", k, (unsigned long long)kv->n, n_block);
        for (int i = 0; i < n_block; i++) out[i] = (int)kv_elem(kv, (uint64_t)i);
        return n_block;
    }
    const int v = (int)gguf_u32(g, k);
    for (int i = 0; i < n_block; i++) out[i] = v;
    return n_block;
}

static int read_bool(const gguf *g, const arch_desc *d, const char *suffix) {
    char k[96];
    const gguf_kv *kv = gguf_find_kv(g, arch_key(d, k, sizeof k, suffix));
    if (!kv) die("missing key %s", k);
    if (kv->type != 7) die("%s is not a bool", k);
    return kv->data[0] != 0;
}

static void read_params(const arch_desc *d, const gguf *g, arch_params *o) {
    char k[96];
#define U32(suffix) gguf_u32(g, arch_key(d, k, sizeof k, suffix))
#define F32(suffix) gguf_f32(g, arch_key(d, k, sizeof k, suffix))
    memset(o, 0, sizeof *o);
    o->n_embd = (int)U32("embedding_length");
    o->n_block = U32("block_count");
    o->n_mtp = gguf_find_kv(g, arch_key(d, k, sizeof k, "nextn_predict_layers")) ? U32("nextn_predict_layers") : 0;
    if (o->n_block < 1 || o->n_block > 64) die("nemochonk: %u blocks, 1..64 are supported", o->n_block);
    if (o->n_mtp > 1 || o->n_mtp >= o->n_block) die("nemochonk: %u MTP blocks for %u total blocks is not supported", o->n_mtp, o->n_block);

    o->n_head = (int)U32("attention.head_count");
    o->n_head_kv = 1;
    o->head_dim = (int)U32("attention.key_length");
    if (gguf_find_kv(g, arch_key(d, k, sizeof k, "attention.value_length"))) {
        const int vdim = (int)U32("attention.value_length");
        if (vdim != o->head_dim) die("nemochonk: attention.value_length %d != attention.key_length %d", vdim, o->head_dim);
    }

    int hkv[64] = {0};
    read_u32_arr_or_scalar(g, d, "attention.head_count_kv", hkv, (int)o->n_block, 1);
    for (uint32_t i = 0; i < o->n_block; i++) {
        if (hkv[i] != 0 && hkv[i] != 1) die("nemochonk: layer %u has attention.head_count_kv=%d (expected 0 or 1)", i, hkv[i]);
        o->nc.is_attn[i] = hkv[i] == 1;
    }

    read_u32_arr_or_scalar(g, d, "feed_forward_length", o->nc.n_ff_dense, (int)o->n_block, 0);
    read_u32_arr_or_scalar(g, d, "expert_feed_forward_length", o->nc.n_ff_exp, (int)o->n_block, 1);
    o->n_ff = 0;
    for (uint32_t i = 0; i < o->n_block; i++) {
        if (o->nc.n_ff_exp[i] > 0) { o->n_ff = o->nc.n_ff_exp[i]; break; }
    }

    o->n_expert = (int)U32("expert_count");
    o->n_expert_used = gguf_find_kv(g, arch_key(d, k, sizeof k, "expert_used_count")) ? (int)U32("expert_used_count") : d->default_expert_used;
    o->nc.n_expert_shared = (int)U32("expert_shared_count");
    o->nc.exp_weights_scale = F32("expert_weights_scale");
    o->nc.exp_weights_norm = read_bool(g, d, "expert_weights_norm");
    o->nc.exp_gating = (int)U32("expert_gating_func");
    o->nc.moe_latent = (int)U32("moe_latent_size");
    o->nc.n_stream = (int)U32("hyper_connection.count");
    o->nc.n_householder = 3;
    o->nc.relu_clamp = 16.0f;

    char *bias = gguf_string(g, arch_key(d, k, sizeof k, "router_bias_space"));
    if (!bias) die("missing or non-string key %s", k);
    if (!strcmp(bias, "score")) o->nc.router_bias_on_logits = 0;
    else if (!strcmp(bias, "logit")) o->nc.router_bias_on_logits = 1;
    else { char bad[64]; snprintf(bad, sizeof bad, "%s", bias); free(bias); die("nemochonk: unsupported router_bias_space '%s'", bad); }
    free(bias);

    o->rms_eps = F32("attention.layer_norm_rms_epsilon");
    o->nc.ln_eps = F32("attention.layer_norm_epsilon");
    o->freq_base = 0.0f;
    o->n_rot = 0;

    o->nc.idx_heads = (int)U32("attention.indexer.head_count");
    o->nc.idx_dim = (int)U32("attention.indexer.key_length");
    o->nc.idx_top_k = (int)U32("attention.indexer.top_k");

    o->ssm_kernel = (int)U32("ssm.conv_kernel");
    o->ssm_inner = (int)U32("ssm.inner_size");
    o->ssm_state = (int)U32("ssm.state_size");
    o->ssm_vheads = (int)U32("ssm.time_step_rank");
    o->ssm_groups = (int)U32("ssm.group_count");
    o->nc.ssm_decay_min = gguf_find_kv(g, arch_key(d, k, sizeof k, "ssm.decay_min")) ? F32("ssm.decay_min") : 0.0f;

    if (o->ssm_state != 128 || o->ssm_vheads != o->ssm_groups || o->ssm_groups < 1 || o->ssm_groups > 256 ||
        o->ssm_inner != 64 * o->ssm_groups || o->ssm_kernel != 4 || o->nc.n_stream != 3 ||
        o->nc.exp_gating != 2 || o->nc.n_expert_shared != 1 || o->nc.idx_top_k < 1 ||
        o->nc.idx_heads < 1 || o->nc.idx_dim < 1 || o->nc.moe_latent < 1) {
        die("nemochonk: unsupported hyperparameters (ssm_state=%d, groups=%d, vheads=%d, inner=%d, kernel=%d, streams=%d, gating=%d, shared=%d, top_k=%d)",
            o->ssm_state, o->ssm_groups, o->ssm_vheads, o->ssm_inner, o->ssm_kernel, o->nc.n_stream, o->nc.exp_gating, o->nc.n_expert_shared, o->nc.idx_top_k);
    }

    const uint32_t n_layer = o->n_block - o->n_mtp;
    for (uint32_t i = n_layer; i < o->n_block; i++) {
        if (!o->nc.is_attn[i] || o->nc.n_ff_exp[i] <= 0 || o->nc.n_ff_dense[i] != 0)
            die("nemochonk: expected MTP block %u to be MQA/DSA + MoE", i);
    }
    o->nc.enabled = 1;
#undef U32
#undef F32
}

static char *tensor_name(char *buf, size_t cap, int il, arch_tensor t) {
    static const char *const names[ARCH_T_COUNT] = {
        [ARCH_T_TOKEN_EMBD] = "token_embd.weight",
        [ARCH_T_OUTPUT_NORM] = "output_norm.weight",
        [ARCH_T_OUTPUT] = "output.weight",
        [ARCH_T_HC_HEAD_READ] = "hc_head_read.weight",

        [ARCH_T_ATTN_NORM] = "blk.%d.attn_norm.weight",
        [ARCH_T_HC_ATTN_READ] = "blk.%d.hc_attn_read.weight",
        [ARCH_T_HC_ATTN_WRITE] = "blk.%d.hc_attn_write.weight",
        [ARCH_T_HC_ATTN_MIX] = "blk.%d.hc_attn_mix.weight",

        [ARCH_T_ATTN_Q] = "blk.%d.attn_q.weight",
        [ARCH_T_ATTN_K] = "blk.%d.attn_k.weight",
        [ARCH_T_ATTN_V] = "blk.%d.attn_v.weight",
        [ARCH_T_ATTN_OUT] = "blk.%d.attn_output.weight",

        [ARCH_T_SSM_GATE] = "blk.%d.attn_gate.weight",
        [ARCH_T_SSM_OUT] = "blk.%d.attn_output.weight",
        [ARCH_T_SSM_CONV1D] = "blk.%d.ssm_conv1d.weight",
        [ARCH_T_SSM_ALPHA] = "blk.%d.ssm_alpha.weight",
        [ARCH_T_SSM_BETA] = "blk.%d.ssm_beta.weight",
        [ARCH_T_SSM_A] = "blk.%d.ssm_a.weight",
        [ARCH_T_SSM_DT] = "blk.%d.ssm_dt.bias",
        [ARCH_T_SSM_NORM] = "blk.%d.ssm_norm.weight",

        [ARCH_T_IDX_Q_NORM] = "blk.%d.indexer.q_norm.weight",
        [ARCH_T_IDX_Q_NORM_B] = "blk.%d.indexer.q_norm.bias",
        [ARCH_T_IDX_K_NORM] = "blk.%d.indexer.k_norm.weight",
        [ARCH_T_IDX_K_NORM_B] = "blk.%d.indexer.k_norm.bias",
        [ARCH_T_IDX_ATTN_Q_B] = "blk.%d.indexer.attn_q_b.weight",
        [ARCH_T_IDX_ATTN_K] = "blk.%d.indexer.attn_k.weight",
        [ARCH_T_IDX_PROJ] = "blk.%d.indexer.proj.weight",

        [ARCH_T_FFN_NORM] = "blk.%d.ffn_norm.weight",
        [ARCH_T_HC_FFN_READ] = "blk.%d.hc_ffn_read.weight",
        [ARCH_T_HC_FFN_WRITE] = "blk.%d.hc_ffn_write.weight",
        [ARCH_T_HC_FFN_MIX] = "blk.%d.hc_ffn_mix.weight",
        [ARCH_T_HC_MOE_READ] = "blk.%d.hc_moe_read.weight",

        [ARCH_T_FFN_UP] = "blk.%d.ffn_up.weight",
        [ARCH_T_FFN_DOWN] = "blk.%d.ffn_down.weight",

        [ARCH_T_FFN_PRE_EXP_NORM] = "blk.%d.ffn_pre_exp_norm.weight",
        [ARCH_T_GATE_INP] = "blk.%d.ffn_gate_inp.weight",
        [ARCH_T_EXP_PROBS_B] = "blk.%d.exp_probs_b.bias",
        [ARCH_T_FFN_LATENT_DOWN] = "blk.%d.ffn_latent_down.weight",
        [ARCH_T_FFN_LATENT_UP] = "blk.%d.ffn_latent_up.weight",
        [ARCH_T_FFN_ROUTED_NORM] = "blk.%d.ffn_routed_norm.weight",
        [ARCH_T_UP_EXPS] = "blk.%d.ffn_up_exps.weight",
        [ARCH_T_DOWN_EXPS] = "blk.%d.ffn_down_exps.weight",
        [ARCH_T_UP_SHEXP] = "blk.%d.ffn_up_shexp.weight",
        [ARCH_T_DOWN_SHEXP] = "blk.%d.ffn_down_shexp.weight",

        [ARCH_T_MTP_EH_PROJ] = "blk.%d.nextn.eh_proj.weight",
        [ARCH_T_MTP_ENORM] = "blk.%d.nextn.enorm.weight",
        [ARCH_T_MTP_HNORM] = "blk.%d.nextn.hnorm.weight",
        [ARCH_T_MTP_SHARED_HEAD_NORM] = "blk.%d.nextn.shared_head_norm.weight",
    };
    if ((unsigned)t >= ARCH_T_COUNT || !names[t]) snprintf(buf, cap, "(nemochonk has no tensor %d)", (int)t);
    else snprintf(buf, cap, names[t], il);
    return buf;
}

static int build_schedule(const arch_desc *d, const arch_params *p, int n_layer, arch_step *out, char *err, size_t errsz) {
    (void)d;
    if (n_layer > ARCH_MAX_STEPS || n_layer > 64) {
        snprintf(err, errsz, "the model has %d layers, at most 64 are supported", n_layer);
        return -1;
    }
    for (int il = 0; il < n_layer; il++)
        out[il] = (arch_step){.physical = il, .kind = p->nc.is_attn[il] ? ARCH_KIND_ATTN : ARCH_KIND_GDN, .slot = il, .pass = 0, .prev_bank = -1};
    return n_layer;
}

static int streamed(const char *name) { return strstr(name, "_exps.") || !strcmp(name, "token_embd.weight"); }

// ---- file check -------------------------------------------------------------------------------------------------------------------------------------------

typedef struct {
    const gguf *g;
    char *err;
    size_t errsz;
    int n_seen, in_mtp;
    uint64_t bytes_resident, bytes_experts, bytes_embd, bytes_mtp;
} nc_ck;

static const char *nc_type_name(uint32_t t) {
    switch (t) {
        case T_F32: return "F32";
        case T_F16: return "F16";
        case T_BF16: return "BF16";
        case T_Q8_0: return "Q8_0";
        case T_Q4_K: return "Q4_K";
        case T_Q5_K: return "Q5_K";
        case T_Q6_K: return "Q6_K";
        case T_IQ1_S: return "IQ1_S";
        case T_IQ1_M: return "IQ1_M";
        case T_IQ2_XXS: return "IQ2_XXS";
        case T_IQ2_XS: return "IQ2_XS";
        case T_IQ2_S: return "IQ2_S";
        case T_IQ3_XXS: return "IQ3_XXS";
        case T_IQ3_S: return "IQ3_S";
        case T_IQ4_XS: return "IQ4_XS";
        case T_MXFP4: return "MXFP4";
        default: return "an unknown type";
    }
}

static int nc_type_ok(uint32_t t, const uint32_t *allowed) {
    for (; *allowed != 0xffffffffu; allowed++)
        if (*allowed == t) return 1;
    return 0;
}

#define NC_SMALL     (const uint32_t[]){T_F32, T_F16, T_BF16, 0xffffffffu}
#define NC_EMBD      (const uint32_t[]){T_BF16, T_Q8_0, T_Q5_K, T_Q6_K, T_Q4_K, T_IQ4_XS, T_IQ3_S, 0xffffffffu}
#define NC_QUANT_ALL (const uint32_t[]){T_F32, T_F16, T_BF16, T_Q8_0, T_Q4_K, T_Q5_K, T_Q6_K, T_IQ4_XS, T_IQ3_S, T_IQ3_XXS, T_IQ2_S, T_IQ2_XS, T_IQ2_XXS, T_IQ1_M, T_IQ1_S, 0xffffffffu}
#define NC_EXPS      (const uint32_t[]){T_F32, T_F16, T_BF16, T_Q8_0, T_Q4_K, T_Q5_K, T_Q6_K, T_IQ4_XS, T_IQ3_S, T_IQ3_XXS, T_IQ2_S, T_IQ2_XS, T_IQ2_XXS, T_IQ1_M, T_IQ1_S, T_MXFP4, 0xffffffffu}

static int nc_want(nc_ck *c, const char *name, int nd, int64_t a, int64_t b, int64_t e, const uint32_t *types, int kind, int optional) {
    if (c->err[0]) return 0;
    const gguf_tensor *t = gguf_find_tensor(c->g, name);
    if (!t) {
        if (optional) return 1;
        snprintf(c->err, c->errsz, "the model has no tensor %s", name);
        return 0;
    }
    const int64_t ne[3] = {a, b, e};
    for (int i = 0; i < 4; i++) {
        const int64_t w = i < nd ? ne[i] : 1;
        if (w != 0 && t->ne[i] != w) {
            snprintf(c->err, c->errsz, "tensor %s has shape [%lld, %lld, %lld, %lld], expected %d dimension(s) starting [%lld, %lld, %lld]",
                     name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], nd, (long long)a, (long long)b, (long long)e);
            return 0;
        }
    }
    if (!nc_type_ok(t->type, types)) {
        snprintf(c->err, c->errsz, "tensor %s has weight type %s (%u), which nemochonk does not use there", name, nc_type_name(t->type), t->type);
        return 0;
    }
    if (t->size == 0) {
        snprintf(c->err, c->errsz, "tensor %s has a type the loader cannot size (%u)", name, t->type);
        return 0;
    }
    c->n_seen++;
    if (c->in_mtp) c->bytes_mtp += t->size;
    if (kind == 1) c->bytes_experts += t->size;
    else if (kind == 2) c->bytes_embd += t->size;
    else c->bytes_resident += t->size;
    return 1;
}

static int check(const arch_desc *d, const gguf *g, const arch_params *p, char *err, size_t errsz, FILE *report) {
    err[0] = 0;
    nc_ck c = {.g = g, .err = err, .errsz = errsz};
    char buf[160];
#define NAME(il, t) arch_tensor_name(d, buf, sizeof buf, (il), (t))
    const int E = p->n_embd, S = p->nc.n_stream, ne = p->n_expert, d_lat = p->nc.moe_latent;
    const int n_layer = (int)(p->n_block - p->n_mtp);
    const int has_trunk = gguf_find_tensor(g, "blk.0.attn_norm.weight") != NULL;
    const int is_mtp_only = !has_trunk && p->n_mtp == 1;
    if (!has_trunk && !is_mtp_only) {
        snprintf(err, errsz, "the file has no blk.0.attn_norm.weight and no MTP block");
        return 0;
    }

    const gguf_tensor *emb = gguf_find_tensor(g, "token_embd.weight");
    const gguf_tensor *out_t = gguf_find_tensor(g, "output.weight");
    if (!emb && !is_mtp_only) { snprintf(err, errsz, "the model has no tensor token_embd.weight"); return 0; }
    const int64_t V = emb ? emb->ne[1] : (out_t ? out_t->ne[1] : 0);
    nc_want(&c, NAME(0, ARCH_T_TOKEN_EMBD), 2, E, V, 0, NC_EMBD, 2, is_mtp_only);
    nc_want(&c, NAME(0, ARCH_T_OUTPUT), 2, E, V, 0, NC_EMBD, 0, is_mtp_only);
    if (!is_mtp_only) {
        nc_want(&c, NAME(0, ARCH_T_OUTPUT_NORM), 1, E, 0, 0, NC_SMALL, 0, 0);
        nc_want(&c, NAME(0, ARCH_T_HC_HEAD_READ), 1, S, 0, 0, NC_SMALL, 0, 0);
    }

    for (int il = is_mtp_only ? n_layer : 0; il < (int)p->n_block && !c.err[0]; il++) {
        const int draft = il >= n_layer;
        c.in_mtp = draft;
        nc_want(&c, NAME(il, ARCH_T_ATTN_NORM), 1, E, 0, 0, NC_SMALL, 0, 0);
        if (draft) {
            nc_want(&c, NAME(il, ARCH_T_MTP_EH_PROJ), 2, 2 * E, E, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_MTP_ENORM), 1, E, 0, 0, NC_SMALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_MTP_HNORM), 1, E, 0, 0, NC_SMALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_MTP_SHARED_HEAD_NORM), 1, E, 0, 0, NC_SMALL, 0, 0);
        } else {
            nc_want(&c, NAME(il, ARCH_T_HC_ATTN_READ), 1, S, 0, 0, NC_SMALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_HC_ATTN_WRITE), 1, S, 0, 0, NC_SMALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_HC_ATTN_MIX), 2, S, S, 0, NC_SMALL, 0, 0);
        }

        if (!p->nc.is_attn[il]) {
            const int h = p->ssm_groups, d_qk = p->ssm_state * h, v = p->ssm_inner, r = p->nc.n_householder, k = p->ssm_kernel;
            nc_want(&c, NAME(il, ARCH_T_ATTN_Q), 2, E, d_qk, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_ATTN_K), 2, E, d_qk * r, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_ATTN_V), 2, E, v * r, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_SSM_OUT), 2, v, E, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_SSM_GATE), 2, E, v, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_SSM_CONV1D), 2, k, d_qk + r * (d_qk + v), 0, NC_SMALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_SSM_ALPHA), 2, E, h, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_SSM_BETA), 2, E, h * r, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_SSM_A), 1, h, 0, 0, NC_SMALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_SSM_DT), 1, h, 0, 0, NC_SMALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_SSM_NORM), 1, v, 0, 0, NC_SMALL, 0, 0);
        } else {
            const int ih = p->nc.idx_heads, id = p->nc.idx_dim;
            nc_want(&c, NAME(il, ARCH_T_ATTN_Q), 2, E, (int64_t)p->head_dim * p->n_head, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_ATTN_K), 2, E, p->head_dim, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_ATTN_V), 2, E, p->head_dim, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_ATTN_OUT), 2, (int64_t)p->head_dim * p->n_head, E, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_IDX_Q_NORM), 1, E, 0, 0, NC_SMALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_IDX_Q_NORM_B), 1, E, 0, 0, NC_SMALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_IDX_K_NORM), 1, id, 0, 0, NC_SMALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_IDX_K_NORM_B), 1, id, 0, 0, NC_SMALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_IDX_ATTN_Q_B), 2, E, (int64_t)id * ih, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_IDX_ATTN_K), 2, E, id, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_IDX_PROJ), 2, E, ih, 0, NC_QUANT_ALL, 0, 0);
        }

        if (!p->nc.n_ff_dense[il] && !p->nc.n_ff_exp[il]) continue;
        nc_want(&c, NAME(il, ARCH_T_FFN_NORM), 1, E, 0, 0, NC_SMALL, 0, 0);
        if (!draft) {
            nc_want(&c, NAME(il, ARCH_T_HC_FFN_READ), 1, S, 0, 0, NC_SMALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_HC_FFN_WRITE), 1, S, 0, 0, NC_SMALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_HC_FFN_MIX), 2, S, S, 0, NC_SMALL, 0, 0);
        }
        if (!p->nc.n_ff_exp[il]) {
            const int ff = p->nc.n_ff_dense[il];
            nc_want(&c, NAME(il, ARCH_T_FFN_UP), 2, E, ff, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_FFN_DOWN), 2, ff, E, 0, NC_QUANT_ALL, 0, 0);
        } else {
            const int f = p->nc.n_ff_exp[il];
            if (!draft) nc_want(&c, NAME(il, ARCH_T_HC_MOE_READ), 1, S, 0, 0, NC_SMALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_FFN_PRE_EXP_NORM), 1, E, 0, 0, NC_SMALL, 0, draft);
            nc_want(&c, NAME(il, ARCH_T_GATE_INP), 2, E, ne, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_EXP_PROBS_B), 1, ne, 0, 0, NC_SMALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_FFN_LATENT_DOWN), 2, E, d_lat, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_FFN_LATENT_UP), 2, d_lat, E, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_FFN_ROUTED_NORM), 1, d_lat, 0, 0, NC_SMALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_UP_EXPS), 3, d_lat, f, ne, NC_EXPS, 1, 0);
            nc_want(&c, NAME(il, ARCH_T_DOWN_EXPS), 3, f, d_lat, ne, NC_EXPS, 1, 0);
            nc_want(&c, NAME(il, ARCH_T_UP_SHEXP), 2, E, f, 0, NC_QUANT_ALL, 0, 0);
            nc_want(&c, NAME(il, ARCH_T_DOWN_SHEXP), 2, f, E, 0, NC_QUANT_ALL, 0, 0);
        }
    }
#undef NAME
    if (c.err[0]) return 0;
    if (c.n_seen != g->n_tensors) {
        snprintf(err, errsz, "the file has %d tensors, nemochonk accounts for %d: it holds tensors this loader does not know", g->n_tensors, c.n_seen);
        return 0;
    }
    if (report)
        fprintf(report, "nemochonk: %d tensors (%s); resident %.2f GiB, routed experts %.2f GiB (streamed), token_embd %.2f GiB (rows read)\n",
                c.n_seen, is_mtp_only ? "MTP draft file" : p->n_mtp ? "trunk + MTP" : "trunk",
                (double)c.bytes_resident / (1 << 30), (double)c.bytes_experts / (1 << 30), (double)c.bytes_embd / (1 << 30));
    return 1;
}

const arch_desc arch_nemochonk = {
    .name = "nemochonk",
    .key_prefix = "nemochonk",
    .default_expert_used = 10,
    .default_pretok = "tekken-num3",
    .read_params = read_params,
    .tensor_name = tensor_name,
    .build_schedule = build_schedule,
    .streamed = streamed,
    .check = check,
    .forward = model_nc_forward,
    .draft = &draft_mtp_nc_ops,
};
