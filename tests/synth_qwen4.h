// A writer of small synthetic qwen4exp GGUFs in two parts (Q4.2): part 1 holds every tensor but the n-gram table, part 2 holds only the table, like Unsloth's files.
// Every tensor kind of the real model is in it (hyper-connection mixers, merged projections, indexer, n-gram layer, MTP block with its own mixer) at small sizes, with the real
// types where the block size allows. Tensor bytes are a function of the tensor's name, so a test can recompute what it reads. The options break one thing on purpose.
#pragma once
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "synth_vocab.h"

#define SQ static __attribute__((unused))

// sizes: hidden 256 (K-quants need 256), 4 residual streams, mixer rank 256, 8 experts (2 used) of width 32, 4 layers + 1 MTP block, vocabulary 40
enum { Q4S_E = 256, Q4S_HC = 4, Q4S_R = 256, Q4S_NE = 8, Q4S_FF = 32, Q4S_LAYERS = 4, Q4S_BLOCKS = 5, Q4S_V = 40, Q4S_HEADS = 4, Q4S_HKV = 2, Q4S_HD = 32,
       Q4S_SSTATE = 16, Q4S_SGROUPS = 2, Q4S_SVHEADS = 4, Q4S_IDX_H = 2, Q4S_IDX_D = 16, Q4S_PLE_HEADS = 2, Q4S_PLE_ROW = 32, Q4S_PLE_ROWS = 4096 };

typedef struct { char *buf; size_t n, cap; } q4b;
static int q4_kvn __attribute__((unused)); // key/value pairs written since the last reset
SQ void q4put(q4b *b, const void *p, size_t n) {
    if (b->n + n > b->cap) { b->cap = (b->n + n) * 2; b->buf = realloc(b->buf, b->cap); assert(b->buf); }
    memcpy(b->buf + b->n, p, n);
    b->n += n;
}
SQ void q4u32(q4b *b, uint32_t v) { q4put(b, &v, 4); }
SQ void q4u64(q4b *b, uint64_t v) { q4put(b, &v, 8); }
SQ void q4str(q4b *b, const char *s) { q4u64(b, strlen(s)); q4put(b, s, strlen(s)); }
SQ void q4kv_u32(q4b *b, const char *k, uint32_t v) { q4_kvn++; q4str(b, k); q4u32(b, 4); q4u32(b, v); }
SQ void q4kv_u16(q4b *b, const char *k, uint16_t v) { q4_kvn++; q4str(b, k); q4u32(b, 2); q4put(b, &v, 2); }
SQ void q4kv_f32(q4b *b, const char *k, float v) { q4_kvn++; q4str(b, k); q4u32(b, 6); q4put(b, &v, 4); }
SQ void q4kv_str(q4b *b, const char *k, const char *v) { q4_kvn++; q4str(b, k); q4u32(b, 8); q4str(b, v); }
SQ void q4kv_arr(q4b *b, const char *k, uint32_t el, const uint64_t *v, int n) { // el: 4 (u32), 7 (bool), 10 (u64)
    q4_kvn++;
    q4str(b, k); q4u32(b, 9); q4u32(b, el); q4u64(b, (uint64_t)n);
    for (int i = 0; i < n; i++) {
        if (el == 4) q4u32(b, (uint32_t)v[i]); else if (el == 7) { uint8_t x = (uint8_t)v[i]; q4put(b, &x, 1); } else q4u64(b, v[i]);
    }
}

// bytes of a row of n values of a GGUF type (the types of this writer)
SQ size_t q4row(int type, int64_t n) {
    switch (type) {
        case 0: return (size_t)n * 4;
        case 1: return (size_t)n * 2;
        case 8: return (size_t)(n / 32) * 34;
        case 11: return (size_t)(n / 256) * 110;
        case 12: return (size_t)(n / 256) * 144;
        case 13: return (size_t)(n / 256) * 176;
        case 14: return (size_t)(n / 256) * 210;
        case 16: return (size_t)(n / 256) * 66;
        case 17: return (size_t)(n / 256) * 74;
        case 18: return (size_t)(n / 256) * 98;
        case 21: return (size_t)(n / 256) * 110;
        case 22: return (size_t)(n / 256) * 82;
        case 29: return (size_t)(n / 256) * 56;
        case 20: return (size_t)(n / 32) * 18;
        case 23: return (size_t)(n / 256) * 136;
        case 30: return (size_t)n * 2;
    }
    abort();
}

typedef struct {
    int drop_tensor;        // 1: leave out blk.2.ffn_gate_inp.weight
    int wrong_shape;        // 1: blk.1.ssm_beta_alpha.weight has one row too many
    int split_count;        // split.count written in both parts (default 2); the second file's name always says of-00002
    int split_no2;          // split.no written in part 2 (default 1)
    int table_in_part1;     // 1: the n-gram table is in part 1 (part 2 then holds nothing useful)
    int bad_type;           // 1: blk.0.hc_attn_norm.weight is Q8_0, not F32
    int extra_tensor;       // 1: part 1 has a tensor the architecture does not know
    int wrong_ple_rows;     // 1: the table has fewer rows than the head ranges need
    int no_part2;           // 1: part 2 is not written
    int split_count2;       // split.count written in part 2 only (default: the same as part 1)
    int tensors_count2;     // split.tensors.count written in part 2 only (default: the real total)
    int tensors_count_both; // split.tensors.count written in both parts (default: the real total)
    int ple_row_kv;         // when set: embedding_length_per_layer_input is written as this value instead of the row of the table
    int wrong_weight_type;  // 1: blk.1.ffn_gate_shexp.weight is F32, a type no weight matrix of the model uses
    int mixed;              // 1: a different expert type pair in every layer (so the layers' slot sizes differ) and BF16 where the loader takes it (embedding, n-gram tensors, keys, values)
    int old_types;          // a type that no supported file has in that role: 1: blk.0 gate experts Q3_K; 2: IQ4_NL; 3: blk.3.attn_q IQ2_S; 4: blk.4 (MTP) ffn_gate_shexp IQ2_S
    int daslab;             // 1 (with mixed): the types of the GSQ-RCO files (Q4.12k-b1): IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_S, IQ1_M and Q4_K experts, IQ4_XS and Q4_K dense matrices
    int spread;             // 1: three files as ggml-org's Q8_0 splits it: part 1 without tensors, the tensors (and the experts of one layer) over parts 2 and 3, the table in part 2
    int bf16;               // 1: the types of Unsloth's UD-Q8_K_XL: BF16 dense matrices (trunk and MTP), Q8_0 experts, BF16 experts in the MTP block, Q8_0 embedding and output
    int single;             // 1: one file, the n-gram table inside it (antirez's layout)
    int antirez;            // 1: antirez's types: Q4_K experts everywhere, every other matrix BF16 (embedding, output and table too)
    int nl_output;          // 1: output.weight is IQ4_NL
    int nl_embd;            // 1: token_embd.weight is IQ4_NL (Unsloth's UD-Q4_K_XL)
    int bf16_expert;        // 1: blk.1.ffn_gate_exps (a trunk layer) is BF16
    int low_dense;          // 1: blk.1.ffn_gate_shexp.weight is IQ2_S, an expert type in a dense matrix
    int wrong_role;         // 1: blk.1.ssm_beta_alpha is Q4_K; 2: blk.1.ffn_gate_shexp is IQ4_NL; 3: blk.1.hc_attn_up is BF16; 4: blk.3.attn_k is IQ4_NL; 5: blk.4 (MTP) ffn_gate_shexp is IQ4_NL
    int vocab_text; // M2p-a: a byte-level GPT-2 vocabulary of SV_VOCAB tokens (tests/synth_vocab.h) in the file, and the embedding and output tensors that long; 0 (the default): the 40 rows of Q4S_V and no vocabulary text
} q4opts;

typedef struct { char name[96]; int ne[4]; int nd; int type; uint64_t off; size_t size; int part; } q4t;
typedef struct { q4t t[256]; int n; q4b data[3]; } q4model;

// the byte j of a tensor of this name: a function of the name, the position and the part's salt
SQ uint8_t q4byte(const char *name, size_t j) {
    uint64_t h = 1469598103934665603ull;
    for (const char *p = name; *p; p++) h = (h ^ (uint8_t)*p) * 1099511628211ull;
    h ^= (uint64_t)j * 0x9e3779b97f4a7c15ull;
    h ^= h >> 29; h *= 0xbf58476d1ce4e5b9ull; h ^= h >> 32;
    // 0x20 .. 0x3b: as the bytes of a float or a half precision scale they are finite and small, as quantized values they are small, so a forward pass over the file computes numbers
    // (the draft-op test); positive only, so they mean nothing else
    return (uint8_t)(0x20 + h % 28);
}

static int q4_bf16, q4_spread, q4_single, q4_antirez; // the layout of the file being written
SQ void q4add(q4model *m, const char *name, int type, int nd, int a, int b, int c, int part) {
    if (q4_bf16 && nd == 2 && type != 0 && strstr(name, "_exps") == NULL && strcmp(name, "output.weight") && strcmp(name, "per_layer_token_embd.weight")) type = strcmp(name, "token_embd.weight") ? 30 : 8;
    if (q4_antirez && nd >= 2 && type != 0) type = strstr(name, "_down_exps") ? type : strstr(name, "_exps") ? 12 : 30; // (the synthetic down rows are shorter than a Q4_K block)
    if (q4_single) part = 0;
    if (q4_spread) part = !strcmp(name, "per_layer_token_embd.weight") ? 1 : 1 + (m->n & 1);
    q4t *t = &m->t[m->n++];
    assert(m->n <= 256);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->nd = nd; t->type = type; t->part = part;
    t->ne[0] = a; t->ne[1] = nd > 1 ? b : 1; t->ne[2] = nd > 2 ? c : 1; t->ne[3] = 1;
    t->size = q4row(type, a) * (size_t)t->ne[1] * (size_t)t->ne[2];
    q4b *d = &m->data[part];
    while (d->n % 32) { char z = 0; q4put(d, &z, 1); } // alignment 32
    t->off = d->n;
    for (size_t j = 0; j < t->size; j++) { char x = (char)q4byte(name, j); q4put(d, &x, 1); }
    // F32/F16/BF16/Q-scale bytes are random but the loader tests never decode them
}

SQ void q4layer(q4model *m, int il, const q4opts *o, int is_attn, int has_idx, int ple, int mtp) {
    char n[96];
    // gate and up experts of the mixed file: a different pair in every layer
    static const int mix_gate[Q4S_BLOCKS] = {12, 13, 14, 8, 12}, mix_up[Q4S_BLOCKS] = {23, 8, 12, 8, 12};
    static const int das_gate[Q4S_BLOCKS] = {21, 18, 16, 22, 12}; // gate and up of the experts, per layer; the last is the MTP block (the down matrices stay Q8_0: their rows are 32 values here)
#define G(plain, mixed_type) (o->mixed ? (mixed_type) : (plain))
#define NM(fmt) (snprintf(n, sizeof n, "blk.%d." fmt, il), n)
    const int hcd = Q4S_HC * Q4S_E;
    q4add(m, NM("hc_attn_norm.weight"), (il == 0 && o->bad_type) ? 8 : 0, 1, hcd, 0, 0, 0);
    q4add(m, NM("hc_ffn_norm.weight"), 0, 1, hcd, 0, 0, 0);
    q4add(m, NM("hc_attn_down_inject.weight"), 8, 2, hcd, Q4S_R + Q4S_HC, 0, 0);
    q4add(m, NM("hc_ffn_down_inject.weight"), 8, 2, hcd, Q4S_R + Q4S_HC, 0, 0);
    q4add(m, NM("hc_attn_up.weight"), (il == 1 && o->wrong_role == 3) ? 30 : 14, 2, Q4S_R, hcd, 0, 0);
    q4add(m, NM("hc_ffn_up.weight"), 14, 2, Q4S_R, hcd, 0, 0);
    if (!(il == 2 && o->drop_tensor)) q4add(m, NM("ffn_gate_inp.weight"), 0, 2, Q4S_E, Q4S_NE, 0, 0);
    q4add(m, NM("ffn_gate_inp_shexp.weight"), 0, 1, Q4S_E, 0, 0, 0);
    q4add(m, NM("ffn_gate_exps.weight"), (il == 0 && o->old_types == 1) ? 11 : (il == 0 && o->old_types == 2) ? 20 : (il == 1 && o->bf16_expert) ? 30 : o->bf16 ? (mtp ? 30 : 8) : o->daslab ? das_gate[il] : G(23, mix_gate[il]), 3, Q4S_E, Q4S_FF, Q4S_NE, 0);
    q4add(m, NM("ffn_up_exps.weight"), o->bf16 ? (mtp ? 30 : 8) : o->daslab ? das_gate[il] : G(23, mix_up[il]), 3, Q4S_E, Q4S_FF, Q4S_NE, 0);
    q4add(m, NM("ffn_down_exps.weight"), (o->bf16 && mtp) ? 30 : 8, 3, Q4S_FF, Q4S_E, Q4S_NE, 0);
    q4add(m, NM("ffn_gate_shexp.weight"), (il == 1 && o->wrong_weight_type) ? 0 : (il == 1 && o->low_dense) ? 22 : (mtp && o->old_types == 4) ? 22 : (il == 1 && o->wrong_role == 2) ? 20 : (mtp && o->wrong_role == 5) ? 20 : o->daslab ? 12 : 8, 2, Q4S_E, Q4S_FF, 0, 0);
    q4add(m, NM("ffn_up_shexp.weight"), 8, 2, Q4S_E, Q4S_FF, 0, 0);
    q4add(m, NM("ffn_down_shexp.weight"), 8, 2, Q4S_FF, Q4S_E, 0, 0);
    if (is_attn) {
        const int qd = Q4S_HD * Q4S_HEADS, kd = Q4S_HD * Q4S_HKV;
        q4add(m, NM("attn_q.weight"), (il == 3 && o->old_types == 3) ? 22 : o->daslab ? 23 : 13, 2, Q4S_E, 2 * qd, 0, 0);
        q4add(m, NM("attn_k.weight"), (il == 3 && o->wrong_role == 4) ? 20 : o->daslab ? 12 : mtp ? 8 : G(8, 30), 2, Q4S_E, kd, 0, 0);
        q4add(m, NM("attn_v.weight"), mtp ? 8 : G(8, 30), 2, Q4S_E, kd, 0, 0);
        q4add(m, NM("attn_output.weight"), 8, 2, qd, Q4S_E, 0, 0);
        q4add(m, NM("attn_q_norm.weight"), 0, 1, Q4S_HD, 0, 0, 0);
        q4add(m, NM("attn_k_norm.weight"), 0, 1, Q4S_HD, 0, 0, 0);
        if (has_idx) {
            q4add(m, NM("indexer.q_proj.weight"), 30, 2, Q4S_E, Q4S_IDX_H * Q4S_IDX_D, 0, 0);
            q4add(m, NM("indexer.k_proj.weight"), 30, 2, Q4S_E, Q4S_IDX_D, 0, 0);
            q4add(m, NM("indexer.q_norm.weight"), 0, 1, Q4S_IDX_D, 0, 0, 0);
            q4add(m, NM("indexer.k_norm.weight"), 0, 1, Q4S_IDX_D, 0, 0, 0);
        }
    } else {
        const int conv = 2 * Q4S_SGROUPS * Q4S_SSTATE + Q4S_SVHEADS * Q4S_SSTATE, inner = Q4S_SVHEADS * Q4S_SSTATE;
        q4add(m, NM("attn_qkv_gate.weight"), 13, 2, Q4S_E, conv + inner, 0, 0);
        q4add(m, NM("ssm_beta_alpha.weight"), (il == 1 && o->wrong_role == 1) ? 12 : G(8, 30), 2, Q4S_E, 2 * Q4S_SVHEADS + (il == 1 && o->wrong_shape), 0, 0);
        q4add(m, NM("ssm_conv1d.weight"), 0, 2, 4, conv, 0, 0);
        q4add(m, NM("ssm_dt.bias"), 0, 1, Q4S_SVHEADS, 0, 0, 0);
        q4add(m, NM("ssm_a"), 0, 1, Q4S_SVHEADS, 0, 0, 0);
        q4add(m, NM("ssm_norm.weight"), 0, 1, Q4S_SSTATE, 0, 0, 0);
        q4add(m, NM("ssm_out.weight"), 8, 2, inner, Q4S_E, 0, 0);
    }
    if (ple) {
        q4add(m, NM("ple_key.weight"), 30, 2, 2 * Q4S_PLE_HEADS * Q4S_PLE_ROW, hcd, 0, 0);
        q4add(m, NM("ple_value.weight"), 30, 2, 2 * Q4S_PLE_HEADS * Q4S_PLE_ROW, Q4S_E, 0, 0);
        q4add(m, NM("ple_conv1d.weight"), G(1, 30), 2, 4, hcd, 0, 0);
        q4add(m, NM("ple_norm_key.weight"), 0, 1, hcd, 0, 0, 0);
        q4add(m, NM("ple_norm_query.weight"), 0, 1, hcd, 0, 0, 0);
        q4add(m, NM("ple_norm_conv.weight"), 0, 1, hcd, 0, 0, 0);
    }
    if (mtp) {
        q4add(m, NM("nextn.eh_proj.weight"), 13, 2, 2 * Q4S_E, Q4S_E, 0, 0);
        q4add(m, NM("nextn.enorm.weight"), 0, 1, Q4S_E, 0, 0, 0);
        q4add(m, NM("nextn.hnorm.weight"), 0, 1, hcd, 0, 0, 0);
        q4add(m, NM("nextn.hc_head_norm.weight"), 0, 1, hcd, 0, 0, 0);
        q4add(m, NM("nextn.hc_head_down.weight"), 13, 2, hcd, Q4S_R, 0, 0);
        q4add(m, NM("nextn.hc_head_up.weight"), 13, 2, Q4S_R, hcd, 0, 0);
    }
#undef NM
#undef G
}

// file image of one part: header, tensor infos, data
SQ void q4file(q4b *out, const q4model *m, int part, int nparts, int split_no, int split_tensors, int with_meta, const q4opts *o) {
    q4b h = {0};
    const int nt = (int)(part == 0 ? 0 : 0);
    (void)nt;
    int n = 0;
    for (int i = 0; i < m->n; i++) n += m->t[i].part == part;
    q4b kvb = {0};
    q4b *hh = &h;
    h = kvb;
    q4_kvn = 0;
    if (with_meta) {
        q4kv_str(&h, "general.architecture", "qwen4exp");
        q4kv_u32(&h, "qwen4exp.block_count", Q4S_BLOCKS);
        q4kv_u32(&h, "qwen4exp.context_length", 4096);
        q4kv_u32(&h, "qwen4exp.embedding_length", Q4S_E);
        q4kv_u32(&h, "qwen4exp.attention.head_count", Q4S_HEADS);
        q4kv_u32(&h, "qwen4exp.attention.head_count_kv", Q4S_HKV);
        q4kv_u32(&h, "qwen4exp.attention.key_length", Q4S_HD);
        q4kv_u32(&h, "qwen4exp.attention.value_length", Q4S_HD);
        q4kv_f32(&h, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        q4kv_f32(&h, "qwen4exp.rope.freq_base", 1e7f);
        q4kv_u32(&h, "qwen4exp.rope.dimension_count", 16);
        q4kv_u32(&h, "qwen4exp.expert_count", Q4S_NE);
        q4kv_u32(&h, "qwen4exp.expert_used_count", 2);
        q4kv_u32(&h, "qwen4exp.expert_feed_forward_length", Q4S_FF);
        q4kv_u32(&h, "qwen4exp.expert_shared_feed_forward_length", Q4S_FF);
        q4kv_u32(&h, "qwen4exp.nextn_predict_layers", 1);
        q4kv_u32(&h, "qwen4exp.ssm.conv_kernel", 4);
        q4kv_u32(&h, "qwen4exp.ssm.state_size", Q4S_SSTATE);
        q4kv_u32(&h, "qwen4exp.ssm.group_count", Q4S_SGROUPS);
        q4kv_u32(&h, "qwen4exp.ssm.time_step_rank", Q4S_SVHEADS);
        q4kv_u32(&h, "qwen4exp.ssm.inner_size", Q4S_SVHEADS * Q4S_SSTATE);
        const uint64_t rec[5] = {0, 0, 0, 1, 1}; // blocks 0..2 recurrent (false), block 3 attention, the MTP block 4 attention: recurrent_layers true = recurrent
        const uint64_t isrec[5] = {1, 1, 1, 0, 0};
        (void)rec;
        q4kv_arr(&h, "qwen4exp.attention.recurrent_layers", 7, isrec, 5);
        q4kv_u32(&h, "qwen4exp.full_attention_interval", 4);
        q4kv_u32(&h, "qwen4exp.hyper_connection.count", Q4S_HC);
        q4kv_u32(&h, "qwen4exp.hyper_connection.low_rank", Q4S_R);
        q4kv_u32(&h, "qwen4exp.attention.indexer.head_count", Q4S_IDX_H);
        q4kv_u32(&h, "qwen4exp.attention.indexer.key_length", Q4S_IDX_D);
        q4kv_u32(&h, "qwen4exp.attention.indexer.top_k", 16);
        const uint64_t comp[5] = {0, 0, 0, 4, 4};
        q4kv_arr(&h, "qwen4exp.attention.compress_ratios", 4, comp, 5);
        const uint64_t pl[1] = {1};
        q4kv_arr(&h, "qwen4exp.ple.layers", 4, pl, 1);
        q4kv_u32(&h, "qwen4exp.ple.ngram_size", 3);
        q4kv_u32(&h, "qwen4exp.ple.heads_per_ngram", Q4S_PLE_HEADS);
        q4kv_u32(&h, "qwen4exp.ple.conv_kernel", 4);
        q4kv_u32(&h, "qwen4exp.ple.eos_token_id", 7);
        q4kv_u32(&h, "qwen4exp.embedding_length_per_layer_input", o->ple_row_kv ? (uint32_t)o->ple_row_kv : Q4S_PLE_ROW);
        const uint64_t mult[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
        q4kv_arr(&h, "qwen4exp.ple.layer_multipliers", 10, mult, 3);
        const uint64_t voc[4] = {1009, 1013, 1019, 1021};
        uint64_t off[4] = {0, 1009, 2022, 3041};
        q4kv_arr(&h, "qwen4exp.ple.head_offsets", 10, off, 4);
        q4kv_arr(&h, "qwen4exp.ple.head_vocab_sizes", 10, voc, 4);
        q4kv_str(&h, "tokenizer.ggml.model", "gpt2");
        if (o->vocab_text) { // the vocabulary: five more pairs, written as the other pairs are
            svb v = {0};
            synth_vocab_kvs(&v, 1);
            q4put(&h, v.p, v.n);
            free(v.p);
            q4_kvn += SV_N_KVS;
        }
    }
    // split keys: the first three written for the second part too (kv count 3)
    q4kv_u16(&h, "split.no", (uint16_t)split_no);
    q4kv_u16(&h, "split.count", (uint16_t)nparts);
    q4kv_u32(&h, "split.tensors.count", (uint32_t)split_tensors);
    (void)o;
    kvb = h;
    h = (q4b){0};
    uint32_t magic = 0x46554747u; q4put(&h, &magic, 4); q4u32(&h, 3); q4u64(&h, (uint64_t)n); q4u64(&h, (uint64_t)q4_kvn);
    q4put(&h, kvb.buf, kvb.n);
    free(kvb.buf);
    (void)hh;
    // tensor infos
    for (int i = 0; i < m->n; i++) {
        const q4t *t = &m->t[i];
        if (t->part != part) continue;
        q4str(&h, t->name); q4u32(&h, (uint32_t)t->nd);
        for (int d = 0; d < t->nd; d++) q4u64(&h, (uint64_t)t->ne[d]);
        q4u32(&h, (uint32_t)t->type); q4u64(&h, t->off);
    }
    while (h.n % 32) { char z = 0; q4put(&h, &z, 1); }
    q4put(out, h.buf, h.n);
    q4put(out, m->data[part].buf, m->data[part].n);
    free(h.buf);
}

// Writes <base>-00001-of-00002.gguf (and -00002-of-00002.gguf unless no_part2) into dir; returns the path of the first part in out_path (cap 512). Returns the model description for the test.
SQ void q4write(const char *dir, const char *base, const q4opts *o, char *out_path, q4model **model_out) {
    q4model *m = calloc(1, sizeof *m);
    assert(m);
    q4_bf16 = o->bf16;
    q4_spread = o->spread;
    q4_single = o->single;
    q4_antirez = o->antirez;
    q4add(m, "token_embd.weight", o->nl_embd ? 20 : o->mixed ? 30 : 13, 2, Q4S_E, o->vocab_text ? SV_VOCAB : Q4S_V, 0, 0);
    q4add(m, "output.weight", o->nl_output ? 20 : 14, 2, Q4S_E, o->vocab_text ? SV_VOCAB : Q4S_V, 0, 0);
    q4add(m, "output_hc_norm.weight", 0, 1, Q4S_HC * Q4S_E, 0, 0, 0);
    q4add(m, "output_hc_down.weight", o->mixed ? 30 : 8, 2, Q4S_HC * Q4S_E, Q4S_R, 0, 0);
    q4add(m, "output_hc_up.weight", o->mixed ? 30 : 8, 2, Q4S_R, Q4S_HC * Q4S_E, 0, 0);
    for (int il = 0; il < Q4S_BLOCKS; il++) q4layer(m, il, o, il == 3 || il == 4, il == 3 || il == 4, il == 1, il == 4);
    if (o->extra_tensor) q4add(m, "blk.0.mystery.weight", 0, 1, 32, 0, 0, 0);
    const int rows = o->wrong_ple_rows ? Q4S_PLE_ROWS - 1100 : Q4S_PLE_ROWS;
    q4add(m, "per_layer_token_embd.weight", o->mixed ? 30 : 20, 2, Q4S_PLE_ROW, rows, 0, o->table_in_part1 ? 0 : 1);
    int total = m->n;
    char p1[512], p2[512];
    const int count = o->split_count ? o->split_count : o->spread ? 3 : o->single ? 1 : 2;
    snprintf(p1, sizeof p1, "%s/%s-00001-of-%05d.gguf", dir, base, count);
    snprintf(p2, sizeof p2, "%s/%s-00002-of-%05d.gguf", dir, base, count);
    if (out_path) snprintf(out_path, 512, "%s", p1);
    q4b f1 = {0}, f2 = {0};
    const int tcount = o->tensors_count_both ? o->tensors_count_both : total;
    q4file(&f1, m, 0, count, 0, tcount, 1, o);
    FILE *f = fopen(p1, "wb"); assert(f); fwrite(f1.buf, 1, f1.n, f); fclose(f);
    if (!o->no_part2 && !o->single) {
        q4file(&f2, m, 1, o->split_count2 ? o->split_count2 : count, o->split_no2 ? o->split_no2 : 1, o->tensors_count2 ? o->tensors_count2 : tcount, 0, o);
        f = fopen(p2, "wb"); assert(f); fwrite(f2.buf, 1, f2.n, f); fclose(f);
    }
    if (o->spread) {
        char p3[512];
        snprintf(p3, sizeof p3, "%s/%s-00003-of-00003.gguf", dir, base);
        q4b f3 = {0};
        q4file(&f3, m, 2, count, 2, tcount, 0, o);
        f = fopen(p3, "wb"); assert(f); fwrite(f3.buf, 1, f3.n, f); fclose(f);
        free(f3.buf);
    }
    q4_bf16 = q4_spread = q4_single = q4_antirez = 0;
    free(f1.buf); free(f2.buf);
    if (model_out) *model_out = m; else { free(m->data[0].buf); free(m->data[1].buf); free(m->data[2].buf); free(m); }
}

// The values of an exact Q8_0 table (q4table.exact_q8): the scale of block b of row r is k/64 with k from 1 to 13 (exact in fp16), the quants are in -127 to 127.
SQ int q4_q8_k(int64_t r, int b) { return (int)((r * 7 + b) % 13) + 1; }
SQ int q4_q8_q(int64_t r, int b, int j) { return (int)((r * 131 + b * 17 + j * 29) % 255) - 127; }
SQ uint16_t q4_half_of_k64(int k) { // fp16 bits of k/64, k in 1..13: the float's exponent and the top 10 bits of its mantissa (exact for these values)
    const float v = (float)k / 64.0f;
    uint32_t u;
    memcpy(&u, &v, 4);
    return (uint16_t)((((u >> 23) & 255) - 127 + 15) << 10 | ((u >> 13) & 0x3ff));
}

// A stand-alone n-gram table file (as Unsloth's engram file: one tensor, split.no 0, split.count 1). Its bytes differ from the model's own table (another name seeds them).
typedef struct { int type, width, rows; const char *name, *arch; int ple_ngram; int part2_header; int exact_q8; } q4table; // exact_q8: Q8_0 rows from q4_q8_d and q4_q8_q (not random bytes), for a test of the decoding // part2_header: 1 = split.no 1 of 2 (DASLab's and Unsloth's IQ4_XS part 2), else 0 of 1 (Unsloth's engram file)
SQ void q4write_table(const char *path, q4table t) {
    q4b kv = {0}, h = {0}, data = {0}, out = {0};
    q4_kvn = 0;
    if (t.arch) q4kv_str(&kv, "general.architecture", t.arch);
    if (t.ple_ngram) q4kv_u32(&kv, "qwen4exp.ple.ngram_size", (uint32_t)t.ple_ngram);
    q4kv_u16(&kv, "split.no", t.part2_header ? 1 : 0);
    q4kv_u16(&kv, "split.count", t.part2_header ? 2 : 1);
    q4kv_u32(&kv, "split.tensors.count", t.part2_header ? 912 : 100);
    uint32_t magic = 0x46554747u;
    q4put(&h, &magic, 4); q4u32(&h, 3); q4u64(&h, 1); q4u64(&h, (uint64_t)q4_kvn);
    q4put(&h, kv.buf, kv.n);
    q4str(&h, t.name ? t.name : "per_layer_token_embd.weight");
    q4u32(&h, 2); q4u64(&h, (uint64_t)t.width); q4u64(&h, (uint64_t)t.rows); q4u32(&h, (uint32_t)t.type); q4u64(&h, 0);
    while (h.n % 32) { char z = 0; q4put(&h, &z, 1); }
    const size_t bytes = q4row(t.type, t.width) * (size_t)t.rows;
    for (size_t j = 0; j < bytes; j++) { char x = (char)q4byte("a-separate-table", j); q4put(&data, &x, 1); }
    if (t.exact_q8 && t.type == 8) { // block b of row r: the scale as fp16, then 32 quants
        data.n = 0;
        for (int64_t r = 0; r < t.rows; r++)
            for (int b = 0; b < t.width / 32; b++) {
                const uint16_t d = q4_half_of_k64(q4_q8_k(r, b));
                q4put(&data, &d, 2);
                for (int j = 0; j < 32; j++) { int8_t q = (int8_t)q4_q8_q(r, b, j); q4put(&data, &q, 1); }
            }
    }
    q4put(&out, h.buf, h.n);
    q4put(&out, data.buf, data.n);
    FILE *f = fopen(path, "wb"); assert(f); fwrite(out.buf, 1, out.n, f); fclose(f);
    free(kv.buf); free(h.buf); free(data.buf); free(out.buf);
}
