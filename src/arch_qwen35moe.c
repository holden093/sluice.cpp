// Architecture qwen35moe (Qwen3.5/3.6 MoE): its GGUF keys and tensor names.
#include "arch.h"

#include <stdio.h>
#include <string.h>

static void read_params(const arch_desc *d, const gguf *g, arch_params *o) {
    char k[96];
#define U32(suffix) gguf_u32(g, arch_key(d, k, sizeof k, suffix))
#define F32(suffix) gguf_f32(g, arch_key(d, k, sizeof k, suffix))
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
#undef U32
#undef F32
}

static char *tensor_name(char *buf, size_t cap, int il, arch_tensor t) {
    static const char *const names[ARCH_T_COUNT] = {
        [ARCH_T_TOKEN_EMBD] = "token_embd.weight", [ARCH_T_OUTPUT_NORM] = "output_norm.weight", [ARCH_T_OUTPUT] = "output.weight",
        [ARCH_T_ATTN_NORM] = "blk.%d.attn_norm.weight", [ARCH_T_POST_NORM] = "blk.%d.post_attention_norm.weight",
        [ARCH_T_GATE_INP] = "blk.%d.ffn_gate_inp.weight", [ARCH_T_GATE_SHEXP] = "blk.%d.ffn_gate_shexp.weight",
        [ARCH_T_UP_SHEXP] = "blk.%d.ffn_up_shexp.weight", [ARCH_T_DOWN_SHEXP] = "blk.%d.ffn_down_shexp.weight",
        [ARCH_T_GATE_INP_SHEXP] = "blk.%d.ffn_gate_inp_shexp.weight",
        [ARCH_T_GATE_EXPS] = "blk.%d.ffn_gate_exps.weight", [ARCH_T_UP_EXPS] = "blk.%d.ffn_up_exps.weight",
        [ARCH_T_DOWN_EXPS] = "blk.%d.ffn_down_exps.weight",
        [ARCH_T_SSM_QKV] = "blk.%d.attn_qkv.weight", [ARCH_T_SSM_GATE] = "blk.%d.attn_gate.weight",
        [ARCH_T_SSM_BETA] = "blk.%d.ssm_beta.weight", [ARCH_T_SSM_ALPHA] = "blk.%d.ssm_alpha.weight",
        [ARCH_T_SSM_OUT] = "blk.%d.ssm_out.weight", [ARCH_T_SSM_CONV1D] = "blk.%d.ssm_conv1d.weight",
        [ARCH_T_SSM_DT] = "blk.%d.ssm_dt.bias", [ARCH_T_SSM_A] = "blk.%d.ssm_a", [ARCH_T_SSM_NORM] = "blk.%d.ssm_norm.weight",
        [ARCH_T_ATTN_Q] = "blk.%d.attn_q.weight", [ARCH_T_ATTN_K] = "blk.%d.attn_k.weight", [ARCH_T_ATTN_V] = "blk.%d.attn_v.weight",
        [ARCH_T_ATTN_OUT] = "blk.%d.attn_output.weight", [ARCH_T_Q_NORM] = "blk.%d.attn_q_norm.weight",
        [ARCH_T_K_NORM] = "blk.%d.attn_k_norm.weight",
        [ARCH_T_MTP_EH_PROJ] = "blk.%d.nextn.eh_proj.weight", [ARCH_T_MTP_ENORM] = "blk.%d.nextn.enorm.weight",
        [ARCH_T_MTP_HNORM] = "blk.%d.nextn.hnorm.weight", [ARCH_T_MTP_SHARED_HEAD_NORM] = "blk.%d.nextn.shared_head_norm.weight",
    };
    snprintf(buf, cap, names[t], il);
    return buf;
}

// The identity schedule: layer il once, state slot il; every attn_every-th layer is full attention, the rest Gated DeltaNet.
static int build_schedule(const arch_desc *d, const arch_params *p, int n_layer, arch_step *out, char *err, size_t errsz) {
    (void)d;
    if (p->attn_every < 1) {
        snprintf(err, errsz, "full_attention_interval is %u", p->attn_every);
        return -1;
    }
    if (n_layer > ARCH_MAX_STEPS) {
        snprintf(err, errsz, "the model has %d layers, at most %d are supported", n_layer, ARCH_MAX_STEPS);
        return -1;
    }
    for (int il = 0; il < n_layer; il++)
        out[il] = (arch_step){.physical = il, .kind = (uint32_t)(il + 1) % p->attn_every != 0 ? ARCH_KIND_GDN : ARCH_KIND_ATTN, .slot = il, .pass = 0, .prev_bank = -1};
    return n_layer;
}

static int streamed(const char *name) { return strstr(name, "_exps.") || !strcmp(name, "token_embd.weight"); }

const arch_desc arch_qwen35moe = {
    .name = "qwen35moe",
    .key_prefix = "qwen35moe",
    .default_expert_used = 8,
    .default_pretok = "qwen35",
    .read_params = read_params,
    .tensor_name = tensor_name,
    .build_schedule = build_schedule,
    .streamed = streamed,
    .draft = &draft_mtp_ops,
};
