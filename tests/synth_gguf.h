// A writer of small random qwen4exp GGUFs (BF16 matrices), shared by the synthetic-model tests. Weights come from the tensor's name and the salt, so two
// models with the same salt and layer names get the same numbers.
#pragma once
#include "util.h"

#include <assert.h>
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "synth_vocab.h"

#define SYN static __attribute__((unused))

// ---- a GGUF writer -------------------------------------------------------------------------------------------------------------------------

typedef struct { char *buf; size_t n, cap; } bytes;
SYN void put(bytes *b, const void *p, size_t n) {
    if (n == 0) return;
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2;
        b->buf = realloc(b->buf, b->cap);
        assert(b->buf);
    }
    memcpy(b->buf + b->n, p, n);
    b->n += n;
}
SYN void put_u32(bytes *b, uint32_t v) { put(b, &v, 4); }
SYN void put_u64(bytes *b, uint64_t v) { put(b, &v, 8); }
SYN void put_str(bytes *b, const char *s) { put_u64(b, strlen(s)); put(b, s, strlen(s)); }
SYN void sg_kv_u32(bytes *b, uint64_t *kvn, const char *k, uint32_t v) { (*kvn)++; put_str(b, k); put_u32(b, 4); put_u32(b, v); }
SYN void sg_kv_f32(bytes *b, uint64_t *kvn, const char *k, float v) { (*kvn)++; put_str(b, k); put_u32(b, 6); put(b, &v, 4); }
SYN void sg_kv_str(bytes *b, uint64_t *kvn, const char *k, const char *v) { (*kvn)++; put_str(b, k); put_u32(b, 8); put_str(b, v); }
SYN void sg_kv_arr(bytes *b, uint64_t *kvn, const char *k, uint32_t el, const uint64_t *v, int n) {
    (*kvn)++;
    put_str(b, k); put_u32(b, 9); put_u32(b, el); put_u64(b, (uint64_t)n);
    for (int i = 0; i < n; i++) {
        if (el == 4) put_u32(b, (uint32_t)v[i]);
        else if (el == 7) { uint8_t x = (uint8_t)v[i]; put(b, &x, 1); }
        else put_u64(b, v[i]);
    }
}

SYN uint64_t rng_state;
SYN uint64_t rng(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
SYN float rnd(void) { return (float)((double)(rng() >> 11) / 9007199254740992.0 * 2.0 - 1.0); } // [-1, 1)
SYN void seed_name(const char *name, int salt) {
    uint64_t h = 1469598103934665603ull ^ (uint64_t)salt; // pinned PRNG seed (not an FNV-1a digest): keeps synthetic test weights stable
    for (; *name; name++) h = (h ^ (uint8_t)*name) * 1099511628211ull;
    rng_state = h;
}

// rows x cols floats from the tensor's name: the same name gives the same numbers, whatever the model around it
SYN float *gen(const char *name, int salt, size_t rows, size_t cols, float scale) {
    float *w = malloc(rows * cols * sizeof *w);
    assert(w);
    seed_name(name, salt);
    for (size_t i = 0; i < rows * cols; i++) w[i] = rnd() * scale;
    return w;
}

// BF16 rows of n floats (round-to-nearest-even, matching src/quant.c); deq, when not NULL, gets the values the engine will read back
SYN void quant_bf16(bytes *out, const float *w, size_t rows, size_t n, float *deq) {
    for (size_t i = 0; i < rows * n; i++) {
        uint32_t u;
        memcpy(&u, &w[i], 4);
        const uint16_t b = ((u & 0x7fffffffu) > 0x7f800000u)
            ? (uint16_t)((u >> 16) | 64u)
            : (uint16_t)((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
        if (deq) {
            const uint32_t r = (uint32_t)b << 16;
            memcpy(&deq[i], &r, 4);
        }
        put(out, &b, 2);
    }
}

typedef struct { char name[96]; int ne[3]; int nd; int type; size_t off, size; } tinfo;
typedef struct { bytes data; tinfo t[512]; int n; } tensors;

SYN void add_f32(tensors *ts, const char *name, int n, const float *v) {
    assert(ts->n < 512);
    tinfo *t = &ts->t[ts->n++];
    snprintf(t->name, sizeof t->name, "%s", name);
    t->ne[0] = n; t->nd = 1; t->type = 0;
    while (ts->data.n % 32) put(&ts->data, "", 1);
    t->off = ts->data.n;
    put(&ts->data, v, (size_t)n * 4);
    t->size = (size_t)n * 4;
}
SYN void add_f32_2d(tensors *ts, const char *name, int cols, int rows, const float *v) {
    add_f32(ts, name, cols * rows, v);
    tinfo *t = &ts->t[ts->n - 1];
    t->ne[0] = cols; t->ne[1] = rows; t->nd = 2;
}
// nd = 2: ne = [cols, rows]; nd = 3: ne = [cols, rows, planes] with the planes laid out one after the other in w
SYN void add_bf16(tensors *ts, const char *name, int cols, int rows, int planes, const float *w, float *deq) {
    assert(ts->n < 512);
    tinfo *t = &ts->t[ts->n++];
    snprintf(t->name, sizeof t->name, "%s", name);
    t->ne[0] = cols; t->ne[1] = rows; t->ne[2] = planes; t->nd = planes > 1 ? 3 : 2; t->type = 30;
    while (ts->data.n % 32) put(&ts->data, "", 1);
    t->off = ts->data.n;
    quant_bf16(&ts->data, w, (size_t)rows * (size_t)planes, (size_t)cols, deq);
    t->size = ts->data.n - t->off;
}

enum { SG_HC = 4, SG_IDX_H = 2, SG_IDX_D = 16, SG_PLE_NGRAM = 3, SG_PLE_HEADS = 2, SG_PLE_N_HEADS = 4, SG_PLE_CONV = 4, SG_PLE_ROW = 32, SG_PLE_ROWS = 4096 };

typedef struct {
    int n_layer;          // layer il is full attention when (il + 1) % interval == 0, else Gated DeltaNet
    int n_expert, n_used; // n_used < 0: the GGUF has no expert_used_count key
    int H, HK, Dh;        // query heads, KV heads, head size of the model as written
    int kv_from;          // when > 0: the K/V weights repeat those of a model with kv_from KV heads
    int zero_out;         // attention/deltanet output, shared expert, PLE value, and HC mixer projections zeroed for reference tests
    int salt;
    int vocab, D, F, Fs;  // Fs is kept for caller compatibility; qwen4exp requires shared expert width == F
    int vocab_text;       // the file carries a byte-level GPT-2 vocabulary (tests/synth_vocab.h, SV_VOCAB tokens); 0: no tokenizer keys
    int has_kinds;        // kinds[il] (arch_kind) says what layer il is; else every interval-th layer is full attention
    int kinds[16];
    int n_rot;            // rope.dimension_count (0: 16)
    int interval;         // full_attention_interval (0: 2); 1 makes every layer full attention
    int mtp;              // one more block after the layers: a qwen4exp MTP (draft) head
    int has_src;          // src[il]: the layer whose weight values layer il gets
    int src[16];
    int sstate;           // the DeltaNet state size (0: SSTATE)
    // set by write_model for the reference
    float *emb, *post_norm, *out_norm, *gate_inp, *gate_e, *up_e, *down_e, *output;
} cfg;

#define VHEADS 4
#define SSTATE 32
#define GROUPS 2
#define KCONV 4
#define INNER (VHEADS * SSTATE)
#define CHANNELS (INNER + 2 * GROUPS * SSTATE)

SYN float *ones(int n, int salt, const char *name) {
    float *v = malloc((size_t)n * 4);
    assert(v);
    seed_name(name, salt);
    // the product goes through a volatile so no compiler fuses it with the add (-ffp-contract): the file's bytes, and so its model identity, are the same whichever compiler builds the test
    for (int i = 0; i < n; i++) { volatile float t = 0.2f * rnd(); v[i] = 1.0f + t; }
    return v;
}

SYN float *repeat_streams(const float *base, int D, int hc) {
    float *v = malloc((size_t)hc * (size_t)D * 4);
    assert(v);
    for (int s = 0; s < hc; s++) memcpy(v + (size_t)s * (size_t)D, base, (size_t)D * 4);
    return v;
}

SYN void write_model(const char *path, cfg *c) {
    if (c->vocab_text) c->vocab = SV_VOCAB;
    const int D = c->D, F = c->F, E = c->n_expert, H = c->H, HK = c->HK, Dh = c->Dh;
    const int R = D, hcd = SG_HC * D;
    const int sstate = c->sstate ? c->sstate : SSTATE, inner = VHEADS * sstate, channels = inner + 2 * GROUPS * sstate;
    const int n_block = c->n_layer + c->mtp;
    tensors ts = {0};
    char nm[96], snm[96];
    float *w;
    uint64_t isrec[64] = {0}, comp[64] = {0};

    c->emb = malloc((size_t)c->vocab * (size_t)D * 4);
    w = gen("token_embd.weight", c->salt, (size_t)c->vocab, (size_t)D, 1.0f);
    add_bf16(&ts, "token_embd.weight", D, c->vocab, 1, w, c->emb);
    free(w);

    for (int il = 0; il < n_block; il++) {
        const int is_mtp = (il == c->n_layer && c->mtp);
        const int is_attn = is_mtp ? 1 : (c->has_kinds ? (c->kinds[il] != 0) : (((il + 1) % (c->interval ? c->interval : 2)) == 0));
        isrec[il] = is_attn ? 0 : 1;
        comp[il] = is_attn ? 4 : 0;

#define NAME(s) (snprintf(nm, sizeof nm, "blk.%d.%s", il, s), nm)
#define SNAME(s) (snprintf(nm, sizeof nm, "blk.%d.%s", il, s), snprintf(snm, sizeof snm, "blk.%d.%s", c->has_src ? c->src[il] : il, s), snm)
#define F32T(s, n) do { float *v_ = ones(n, c->salt, SNAME(s)); add_f32(&ts, nm, n, v_); free(v_); } while (0)
#define BF16T(s, cols, rows, scale, zero) do { w = gen(SNAME(s), c->salt, (size_t)(rows), (size_t)(cols), scale); if (zero) memset(w, 0, (size_t)(rows) * (size_t)(cols) * 4); add_bf16(&ts, nm, cols, rows, 1, w, NULL); free(w); } while (0)

        F32T("hc_attn_norm.weight", hcd);
        if (c->zero_out && c->n_layer == 1) {
            c->post_norm = ones(D, c->salt, SNAME("hc_ffn_norm.weight"));
            float *rep = repeat_streams(c->post_norm, D, SG_HC);
            add_f32(&ts, nm, hcd, rep);
            free(rep);
        } else {
            F32T("hc_ffn_norm.weight", hcd);
        }
        BF16T("hc_attn_down_inject.weight", hcd, R + SG_HC, 0.08f, c->zero_out);
        BF16T("hc_ffn_down_inject.weight", hcd, R + SG_HC, 0.08f, c->zero_out);
        BF16T("hc_attn_up.weight", R, hcd, 0.08f, c->zero_out);
        BF16T("hc_ffn_up.weight", R, hcd, 0.08f, c->zero_out);

        const int one_layer = c->n_layer == 1;
        // router: F32 [D, E], sharp enough that the top experts are well separated
        w = gen(SNAME("ffn_gate_inp.weight"), c->salt, (size_t)E, (size_t)D, 0.6f);
        if (one_layer && !is_mtp) {
            c->gate_inp = malloc((size_t)E * (size_t)D * 4);
            memcpy(c->gate_inp, w, (size_t)E * (size_t)D * 4);
        }
        add_f32_2d(&ts, nm, D, E, w);
        free(w);
        w = gen(SNAME("ffn_gate_inp_shexp.weight"), c->salt, 1, (size_t)D, 0.3f);
        add_f32(&ts, nm, D, w);
        free(w);

        BF16T("ffn_gate_shexp.weight", D, F, 0.3f, 0);
        BF16T("ffn_up_shexp.weight", D, F, 0.3f, 0);
        BF16T("ffn_down_shexp.weight", F, D, 0.3f, c->zero_out);

        if (!is_attn) {
            BF16T("attn_qkv_gate.weight", D, channels + inner, 0.3f, 0);
            BF16T("ssm_beta_alpha.weight", D, 2 * VHEADS, 0.3f, 0);
            w = gen(SNAME("ssm_conv1d.weight"), c->salt, (size_t)channels, KCONV, 0.5f);
            add_f32_2d(&ts, nm, KCONV, channels, w);
            free(w);
            w = gen(SNAME("ssm_dt.bias"), c->salt, 1, VHEADS, 0.2f);
            add_f32(&ts, nm, VHEADS, w);
            free(w);
            w = gen(SNAME("ssm_a"), c->salt, 1, VHEADS, 0.5f);
            for (int i = 0; i < VHEADS; i++) w[i] = -1.0f - fabsf(w[i]);
            add_f32(&ts, nm, VHEADS, w);
            free(w);
            F32T("ssm_norm.weight", sstate);
            BF16T("ssm_out.weight", inner, D, 0.3f, c->zero_out);
        } else {
            BF16T("attn_q.weight", D, H * Dh * 2, 0.3f, 0);
            // K and V: HK heads, or the heads of a model with kv_from heads repeated
            const int from = c->kv_from > 0 ? c->kv_from : HK;
            const char *kv_names[2] = {"attn_k.weight", "attn_v.weight"};
            for (int i = 0; i < 2; i++) {
                float *base = gen(SNAME(kv_names[i]), c->salt, (size_t)from * (size_t)Dh, (size_t)D, 0.3f);
                w = malloc((size_t)HK * (size_t)Dh * (size_t)D * 4);
                for (int h = 0; h < HK; h++)
                    memcpy(w + (size_t)h * (size_t)Dh * (size_t)D, base + (size_t)(h * from / HK) * (size_t)Dh * (size_t)D, (size_t)Dh * (size_t)D * 4);
                add_bf16(&ts, nm, D, HK * Dh, 1, w, NULL);
                free(w);
                free(base);
            }
            BF16T("attn_output.weight", H * Dh, D, 0.3f, c->zero_out);
            {
                float *v_ = ones(Dh, c->salt, SNAME("attn_q_norm.weight"));
                for (int i = 0; i < Dh; i++) v_[i] *= 400.0f;
                add_f32(&ts, nm, Dh, v_);
                free(v_);
            }
            F32T("attn_k_norm.weight", Dh);
            BF16T("indexer.q_proj.weight", D, SG_IDX_H * SG_IDX_D, 0.2f, 0);
            BF16T("indexer.k_proj.weight", D, SG_IDX_D, 0.2f, 0);
            F32T("indexer.q_norm.weight", SG_IDX_D);
            F32T("indexer.k_norm.weight", SG_IDX_D);
        }

        if (il == 0) {
            BF16T("ple_key.weight", SG_PLE_N_HEADS * SG_PLE_ROW, hcd, 0.1f, 0);
            BF16T("ple_value.weight", SG_PLE_N_HEADS * SG_PLE_ROW, D, 0.1f, c->zero_out);
            BF16T("ple_conv1d.weight", SG_PLE_CONV, hcd, 0.1f, 0);
            F32T("ple_norm_key.weight", hcd);
            F32T("ple_norm_query.weight", hcd);
            F32T("ple_norm_conv.weight", hcd);
        }

        float *ge = gen(SNAME("ffn_gate_exps.weight"), c->salt, (size_t)E * (size_t)F, (size_t)D, 0.6f);
        float *ue = gen(SNAME("ffn_up_exps.weight"), c->salt, (size_t)E * (size_t)F, (size_t)D, 0.6f);
        float *de = gen(SNAME("ffn_down_exps.weight"), c->salt, (size_t)E * (size_t)D, (size_t)F, 0.6f);
        if (one_layer && !is_mtp) {
            c->gate_e = malloc((size_t)E * (size_t)F * (size_t)D * 4);
            c->up_e = malloc((size_t)E * (size_t)F * (size_t)D * 4);
            c->down_e = malloc((size_t)E * (size_t)D * (size_t)F * 4);
        }
        add_bf16(&ts, NAME("ffn_gate_exps.weight"), D, F, E, ge, (one_layer && !is_mtp) ? c->gate_e : NULL);
        add_bf16(&ts, NAME("ffn_up_exps.weight"), D, F, E, ue, (one_layer && !is_mtp) ? c->up_e : NULL);
        add_bf16(&ts, NAME("ffn_down_exps.weight"), F, D, E, de, (one_layer && !is_mtp) ? c->down_e : NULL);
        free(ge); free(ue); free(de);

        if (is_mtp) {
            BF16T("nextn.eh_proj.weight", 2 * D, D, 0.3f, 0);
            F32T("nextn.enorm.weight", D);
            F32T("nextn.hnorm.weight", hcd);
            F32T("nextn.hc_head_norm.weight", hcd);
            BF16T("nextn.hc_head_down.weight", hcd, R, 0.08f, 0);
            BF16T("nextn.hc_head_up.weight", R, hcd, 0.08f, 0);
        }
    }
#undef NAME
#undef SNAME
#undef F32T
#undef BF16T
    {
        if (c->zero_out && c->n_layer == 1) {
            c->out_norm = ones(D, c->salt, "output_hc_norm.weight");
            float *rep = repeat_streams(c->out_norm, D, SG_HC);
            add_f32(&ts, "output_hc_norm.weight", hcd, rep);
            free(rep);
        } else {
            float *v = ones(hcd, c->salt, "output_hc_norm.weight");
            add_f32(&ts, "output_hc_norm.weight", hcd, v);
            c->out_norm = v;
        }
        w = gen("output_hc_down.weight", c->salt, (size_t)R, (size_t)hcd, 0.08f);
        if (c->zero_out) memset(w, 0, (size_t)R * (size_t)hcd * 4);
        add_bf16(&ts, "output_hc_down.weight", hcd, R, 1, w, NULL);
        free(w);
        w = gen("output_hc_up.weight", c->salt, (size_t)hcd, (size_t)R, 0.08f);
        if (c->zero_out) memset(w, 0, (size_t)hcd * (size_t)R * 4);
        add_bf16(&ts, "output_hc_up.weight", R, hcd, 1, w, NULL);
        free(w);

        w = gen("per_layer_token_embd.weight", c->salt, SG_PLE_ROWS, SG_PLE_ROW, 0.2f);
        add_bf16(&ts, "per_layer_token_embd.weight", SG_PLE_ROW, SG_PLE_ROWS, 1, w, NULL);
        free(w);

        w = gen("output.weight", c->salt, (size_t)c->vocab, (size_t)D, 0.8f);
        c->output = malloc((size_t)c->vocab * (size_t)D * 4);
        add_bf16(&ts, "output.weight", D, c->vocab, 1, w, c->output);
        free(w);
    }

    bytes kvb = {0}, h = {0};
    uint64_t kvn = 0;
    sg_kv_str(&kvb, &kvn, "general.architecture", "qwen4exp");
    sg_kv_u32(&kvb, &kvn, "qwen4exp.embedding_length", (uint32_t)D);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.expert_count", (uint32_t)E);
    if (c->n_used >= 0) sg_kv_u32(&kvb, &kvn, "qwen4exp.expert_used_count", (uint32_t)c->n_used);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.expert_feed_forward_length", (uint32_t)F);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.attention.head_count", (uint32_t)H);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.attention.head_count_kv", (uint32_t)HK);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.attention.key_length", (uint32_t)Dh);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.ssm.state_size", (uint32_t)sstate);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.ssm.group_count", GROUPS);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.ssm.time_step_rank", VHEADS);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.ssm.conv_kernel", KCONV);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.ssm.inner_size", (uint32_t)inner);
    sg_kv_f32(&kvb, &kvn, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    sg_kv_f32(&kvb, &kvn, "qwen4exp.rope.freq_base", 10000.0f);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.rope.dimension_count", (uint32_t)(c->n_rot ? c->n_rot : 16));
    sg_kv_u32(&kvb, &kvn, "qwen4exp.block_count", (uint32_t)n_block);
    if (c->mtp) sg_kv_u32(&kvb, &kvn, "qwen4exp.nextn_predict_layers", 1);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.full_attention_interval", (uint32_t)(c->interval ? c->interval : 2));
    sg_kv_u32(&kvb, &kvn, "qwen4exp.hyper_connection.count", SG_HC);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.hyper_connection.low_rank", (uint32_t)R);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.attention.indexer.head_count", SG_IDX_H);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.attention.indexer.key_length", SG_IDX_D);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.attention.indexer.top_k", 16);
    sg_kv_arr(&kvb, &kvn, "qwen4exp.attention.compress_ratios", 4, comp, n_block);
    sg_kv_arr(&kvb, &kvn, "qwen4exp.attention.recurrent_layers", 7, isrec, n_block);
    const uint64_t ple_l[1] = {0};
    sg_kv_arr(&kvb, &kvn, "qwen4exp.ple.layers", 4, ple_l, 1);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.ple.ngram_size", SG_PLE_NGRAM);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.ple.heads_per_ngram", SG_PLE_HEADS);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.ple.conv_kernel", SG_PLE_CONV);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.ple.eos_token_id", 7);
    sg_kv_u32(&kvb, &kvn, "qwen4exp.embedding_length_per_layer_input", SG_PLE_ROW);
    const uint64_t mult[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    sg_kv_arr(&kvb, &kvn, "qwen4exp.ple.layer_multipliers", 10, mult, 3);
    const uint64_t voc[4] = {1009, 1013, 1019, 1021};
    const uint64_t off[4] = {0, 1009, 2022, 3041};
    sg_kv_arr(&kvb, &kvn, "qwen4exp.ple.head_offsets", 10, off, 4);
    sg_kv_arr(&kvb, &kvn, "qwen4exp.ple.head_vocab_sizes", 10, voc, 4);
    if (c->vocab_text) {
        sg_kv_str(&kvb, &kvn, "tokenizer.ggml.model", "gpt2");
        svb v = {0};
        synth_vocab_kvs(&v, 1);
        put(&kvb, v.p, v.n);
        free(v.p);
        kvn += SV_N_KVS;
    }

    put_u32(&h, 0x46554747u);
    put_u32(&h, 3);
    put_u64(&h, (uint64_t)ts.n);
    put_u64(&h, kvn);
    put(&h, kvb.buf, kvb.n);
    free(kvb.buf);
    for (int i = 0; i < ts.n; i++) {
        const tinfo *t = &ts.t[i];
        put_str(&h, t->name);
        put_u32(&h, (uint32_t)t->nd);
        for (int d = 0; d < t->nd; d++) put_u64(&h, (uint64_t)t->ne[d]);
        put_u32(&h, (uint32_t)t->type);
        put_u64(&h, t->off);
    }
    while (h.n % 32) put(&h, "", 1);
    FILE *f = fopen(path, "wb");
    assert(f);
    fwrite(h.buf, 1, h.n, f);
    fwrite(ts.data.buf, 1, ts.data.n, f);
    static char pad[1 << 20]; // the expert cache reads in aligned blocks
    fwrite(pad, 1, sizeof pad, f);
    fclose(f);
    free(h.buf);
    free(ts.data.buf);
}

SYN void free_ref(cfg *c) {
    free(c->emb); free(c->post_norm); free(c->out_norm); free(c->gate_inp); free(c->gate_e); free(c->up_e); free(c->down_e); free(c->output);
}
