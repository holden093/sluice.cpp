// A writer of small random qwen35moe GGUFs (Q8_0 matrices), shared by the synthetic-model tests. Weights come from the tensor's name and the salt, so two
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
SYN void kv_u32(bytes *b, const char *k, uint32_t v) { put_str(b, k); put_u32(b, 4); put_u32(b, v); }
SYN void kv_f32(bytes *b, const char *k, float v) { put_str(b, k); put_u32(b, 6); put(b, &v, 4); }

SYN uint64_t rng_state;
SYN uint64_t rng(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
SYN float rnd(void) { return (float)((double)(rng() >> 11) / 9007199254740992.0 * 2.0 - 1.0); } // [-1, 1)
SYN void seed_name(const char *name, int salt) {
    uint64_t h = 1469598103934665603ull ^ (uint64_t)salt;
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

SYN uint16_t to_f16(float x) { return (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(x), 0)); }
SYN float from_f16(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }

// Q8_0 rows of n floats (n a multiple of 32); deq, when not NULL, gets the values the engine will read back
SYN void quant_q8(bytes *out, const float *w, size_t rows, size_t n, float *deq) {
    for (size_t r = 0; r < rows; r++)
        for (size_t b = 0; b < n / 32; b++) {
            const float *x = w + r * n + b * 32;
            float amax = 0;
            for (int i = 0; i < 32; i++) if (fabsf(x[i]) > amax) amax = fabsf(x[i]);
            const uint16_t d16 = to_f16(amax / 127.0f);
            const float d = from_f16(d16);
            int8_t q[32];
            for (int i = 0; i < 32; i++) {
                q[i] = d > 0 ? (int8_t)lrintf(x[i] / d) : 0;
                if (deq) deq[r * n + b * 32 + (size_t)i] = d * (float)q[i];
            }
            put(out, &d16, 2);
            put(out, q, 32);
        }
}

typedef struct { char name[96]; int ne[3]; int nd; int type; size_t off, size; } tinfo;
typedef struct { bytes data; tinfo t[128]; int n; } tensors;

SYN void add_f32(tensors *ts, const char *name, int n, const float *v) {
    tinfo *t = &ts->t[ts->n++];
    snprintf(t->name, sizeof t->name, "%s", name);
    t->ne[0] = n; t->nd = 1; t->type = 0;
    while (ts->data.n % 32) put(&ts->data, "", 1);
    t->off = ts->data.n;
    put(&ts->data, v, (size_t)n * 4);
    t->size = (size_t)n * 4;
}
// nd = 2: ne = [cols, rows]; nd = 3: ne = [cols, rows, planes] with the planes laid out one after the other in w
SYN void add_q8(tensors *ts, const char *name, int cols, int rows, int planes, const float *w, float *deq) {
    tinfo *t = &ts->t[ts->n++];
    snprintf(t->name, sizeof t->name, "%s", name);
    t->ne[0] = cols; t->ne[1] = rows; t->ne[2] = planes; t->nd = planes > 1 ? 3 : 2; t->type = 8;
    while (ts->data.n % 32) put(&ts->data, "", 1);
    t->off = ts->data.n;
    quant_q8(&ts->data, w, (size_t)rows * (size_t)planes, (size_t)cols, deq);
    t->size = ts->data.n - t->off;
}

typedef struct {
    int n_layer;          // layer il is full attention when (il + 1) % 2 == 0, else Gated DeltaNet
    int n_expert, n_used; // n_used < 0: the GGUF has no expert_used_count key
    int H, HK, Dh;        // query heads, KV heads, head size of the model as written
    int kv_from;          // when > 0: the K/V weights repeat those of a model with kv_from KV heads (H / kv_from query heads per KV head)
    int zero_out;         // attention output and shared expert zeroed
    int salt;
    int vocab, D, F, Fs;
    int vocab_text;       // M2p-a: the file carries a byte-level GPT-2 vocabulary (tests/synth_vocab.h, SV_VOCAB tokens: vocab is set to that); 0 (the default): no tokenizer keys
    int has_kinds;        // kinds[il] (arch_kind) says what layer il is; else every second layer is full attention (the qwen35moe rule with interval 2)
    int kinds[16];
    int n_rot;            // rope.dimension_count (0: 16)
    int interval;         // full_attention_interval (0: 2); 1 makes every layer full attention
    int mtp;              // one more block after the layers: an MTP (draft) head, full attention with the nextn tensors
    int has_src;          // src[il]: the layer whose weight values layer il gets (same numbers as that layer of another model with the same salt)
    int src[16];
    int sstate;           // the DeltaNet state size (0: SSTATE)
    int gpu_types;        // the weight types that the GPU backend takes: F32 routers and Q4_K routed experts (random blocks); 0: all matrices Q8_0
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

// a 2-D F32 matrix, ne = [cols, rows]
SYN void add_f32_2d(tensors *ts, const char *name, int cols, int rows, const float *v) {
    add_f32(ts, name, cols * rows, v);
    tinfo *t = &ts->t[ts->n - 1];
    t->ne[0] = cols; t->ne[1] = rows; t->nd = 2;
}
// Q4_K rows of n values (n a multiple of 256) with random codes: a block is the f16 scale and minimum, 12 bytes of sub-block scales and 128 bytes of 4-bit values. Small random weights.
SYN void add_q4k_random(tensors *ts, const char *name, int cols, int rows, int planes, int salt) {
    tinfo *t = &ts->t[ts->n++];
    snprintf(t->name, sizeof t->name, "%s", name);
    t->ne[0] = cols; t->ne[1] = rows; t->ne[2] = planes; t->nd = 3; t->type = 12;
    while (ts->data.n % 32) put(&ts->data, "", 1);
    t->off = ts->data.n;
    seed_name(name, salt);
    const uint16_t d[2] = {to_f16(0.004f), to_f16(0.004f)};
    for (size_t b = 0; b < (size_t)rows * (size_t)planes * (size_t)(cols / 256); b++) {
        uint64_t q[18];
        for (int i = 0; i < 18; i++) q[i] = rng();
        memcpy(q, d, 4);
        put(&ts->data, q, 144);
    }
    t->size = ts->data.n - t->off;
}

SYN void write_model(const char *path, cfg *c) {
    if (c->vocab_text) c->vocab = SV_VOCAB;
    const int D = c->D, F = c->F, Fs = c->Fs, E = c->n_expert, H = c->H, HK = c->HK, Dh = c->Dh;
    const int sstate = c->sstate ? c->sstate : SSTATE, inner = VHEADS * sstate, channels = inner + 2 * GROUPS * sstate;
    tensors ts = {0};
    char nm[96], snm[96];
    float *w;
    c->emb = malloc((size_t)c->vocab * (size_t)D * 4);
    w = gen("token_embd.weight", c->salt, (size_t)c->vocab, (size_t)D, 1.0f);
    add_q8(&ts, "token_embd.weight", D, c->vocab, 1, w, c->emb);
    free(w);
    for (int il = 0; il < c->n_layer + c->mtp; il++) {
#define NAME(s) (snprintf(nm, sizeof nm, "blk.%d.%s", il, s), nm)
#define SNAME(s) (snprintf(nm, sizeof nm, "blk.%d.%s", il, s), snprintf(snm, sizeof snm, "blk.%d.%s", c->has_src ? c->src[il] : il, s), snm) // also sets nm, the tensor name
#define F32T(s, n) do { float *v_ = ones(n, c->salt, SNAME(s)); add_f32(&ts, nm, n, v_); if (!strcmp(s, "post_attention_norm.weight")) c->post_norm = v_; else free(v_); } while (0)
#define Q8T(s, cols, rows, scale, zero) do { w = gen(SNAME(s), c->salt, rows, cols, scale); if (zero) memset(w, 0, (size_t)(rows) * (size_t)(cols) * 4); add_q8(&ts, nm, cols, rows, 1, w, NULL); free(w); } while (0)
        F32T("attn_norm.weight", D);
        F32T("post_attention_norm.weight", D);
        const int one_layer = c->n_layer == 1;
        // router: sharp enough that the top experts are well separated
        w = gen(SNAME("ffn_gate_inp.weight"), c->salt, (size_t)E, (size_t)D, 0.6f);
        if (one_layer) c->gate_inp = malloc((size_t)E * (size_t)D * 4);
        if (c->gpu_types) add_f32_2d(&ts, nm, D, E, w);
        else add_q8(&ts, nm, D, E, 1, w, one_layer ? c->gate_inp : NULL);
        free(w);
        Q8T("ffn_gate_shexp.weight", D, Fs, 0.3f, 0);
        Q8T("ffn_up_shexp.weight", D, Fs, 0.3f, 0);
        Q8T("ffn_down_shexp.weight", Fs, D, 0.3f, c->zero_out);
        if (c->gpu_types) { w = gen(SNAME("ffn_gate_inp_shexp.weight"), c->salt, 1, (size_t)D, 0.3f); add_f32_2d(&ts, nm, D, 1, w); free(w); }
        else Q8T("ffn_gate_inp_shexp.weight", D, 1, 0.3f, 0);
        if (il < c->n_layer && (c->has_kinds ? c->kinds[il] == 0 : (il + 1) % (c->interval ? c->interval : 2))) { // 0 = ARCH_KIND_GDN
            Q8T("attn_qkv.weight", D, channels, 0.3f, 0);
            Q8T("attn_gate.weight", D, inner, 0.3f, 0);
            Q8T("ssm_beta.weight", D, VHEADS, 0.3f, 0);
            Q8T("ssm_alpha.weight", D, VHEADS, 0.3f, 0);
            Q8T("ssm_out.weight", inner, D, 0.3f, c->zero_out);
            w = gen(SNAME("ssm_conv1d.weight"), c->salt, (size_t)channels, KCONV, 0.5f);
            add_f32(&ts, nm, channels * KCONV, w);
            free(w);
            w = gen(SNAME("ssm_dt.bias"), c->salt, 1, VHEADS, 0.2f);
            add_f32(&ts, nm, VHEADS, w);
            free(w);
            w = gen(SNAME("ssm_a"), c->salt, 1, VHEADS, 0.5f);
            for (int i = 0; i < VHEADS; i++) w[i] = -1.0f - fabsf(w[i]);
            add_f32(&ts, nm, VHEADS, w);
            free(w);
            F32T("ssm_norm.weight", sstate);
        } else {
            Q8T("attn_q.weight", D, H * Dh * 2, 0.3f, 0);
            // K and V: HK heads, or the heads of a model with kv_from heads repeated (each of its heads for H / HK... of ours)
            const int from = c->kv_from > 0 ? c->kv_from : HK;
            const char *kv_names[2] = {"attn_k.weight", "attn_v.weight"};
            for (int i = 0; i < 2; i++) {
                float *base = gen(SNAME(kv_names[i]), c->salt, (size_t)from * (size_t)Dh, (size_t)D, 0.3f);
                w = malloc((size_t)HK * (size_t)Dh * (size_t)D * 4);
                for (int h = 0; h < HK; h++)
                    memcpy(w + (size_t)h * (size_t)Dh * (size_t)D, base + (size_t)(h * from / HK) * (size_t)Dh * (size_t)D, (size_t)Dh * (size_t)D * 4);
                add_q8(&ts, nm, D, HK * Dh, 1, w, NULL);
                free(w);
                free(base);
            }
            Q8T("attn_output.weight", H * Dh, D, 0.3f, c->zero_out);
            {   // large query norm weights: scores of hundreds, so a wrong softmax shift (exp overflows to inf) cannot hide in the 8-bit rounding of the next matrix
                float *v_ = ones(Dh, c->salt, SNAME("attn_q_norm.weight"));
                for (int i = 0; i < Dh; i++) v_[i] *= 400.0f;
                add_f32(&ts, nm, Dh, v_);
                free(v_);
            }
            F32T("attn_k_norm.weight", Dh);
        }
        float *ge = gen(SNAME("ffn_gate_exps.weight"), c->salt, (size_t)E * (size_t)F, (size_t)D, 0.6f);
        float *ue = gen(SNAME("ffn_up_exps.weight"), c->salt, (size_t)E * (size_t)F, (size_t)D, 0.6f);
        float *de = gen(SNAME("ffn_down_exps.weight"), c->salt, (size_t)E * (size_t)D, (size_t)F, 0.6f);
        if (one_layer) {
            c->gate_e = malloc((size_t)E * (size_t)F * (size_t)D * 4);
            c->up_e = malloc((size_t)E * (size_t)F * (size_t)D * 4);
            c->down_e = malloc((size_t)E * (size_t)D * (size_t)F * 4);
        }
        if (c->gpu_types) {
            add_q4k_random(&ts, NAME("ffn_gate_exps.weight"), D, F, E, c->salt);
            add_q4k_random(&ts, NAME("ffn_up_exps.weight"), D, F, E, c->salt);
            add_q4k_random(&ts, NAME("ffn_down_exps.weight"), F, D, E, c->salt);
        } else {
            add_q8(&ts, NAME("ffn_gate_exps.weight"), D, F, E, ge, one_layer ? c->gate_e : NULL);
            add_q8(&ts, NAME("ffn_up_exps.weight"), D, F, E, ue, one_layer ? c->up_e : NULL);
            add_q8(&ts, NAME("ffn_down_exps.weight"), F, D, E, de, one_layer ? c->down_e : NULL);
        }
        free(ge); free(ue); free(de);
        if (il == c->n_layer && c->mtp) { // the draft head's own tensors
            w = gen(SNAME("nextn.eh_proj.weight"), c->salt, (size_t)D, (size_t)D * 2, 0.3f);
            add_q8(&ts, nm, D * 2, D, 1, w, NULL);
            free(w);
            F32T("nextn.enorm.weight", D);
            F32T("nextn.hnorm.weight", D);
            F32T("nextn.shared_head_norm.weight", D);
        }
    }
#undef NAME
#undef SNAME
#undef F32T
#undef Q8T
    {
        float *v = ones(D, c->salt, "output_norm.weight");
        add_f32(&ts, "output_norm.weight", D, v);
        c->out_norm = v;
        w = gen("output.weight", c->salt, (size_t)c->vocab, (size_t)D, 0.8f);
        c->output = malloc((size_t)c->vocab * (size_t)D * 4);
        add_q8(&ts, "output.weight", D, c->vocab, 1, w, c->output);
        free(w);
    }

    bytes h = {0};
    put_u32(&h, 0x46554747u);
    put_u32(&h, 3);
    put_u64(&h, (uint64_t)ts.n);
    put_u64(&h, (c->n_used < 0 ? 17 : 18) + (c->mtp ? 1 : 0) + (c->vocab_text ? 1 + SV_N_KVS : 0));
    put_str(&h, "general.architecture"); put_u32(&h, 8); put_str(&h, "qwen35moe");
    kv_u32(&h, "qwen35moe.embedding_length", (uint32_t)D);
    kv_u32(&h, "qwen35moe.expert_count", (uint32_t)E);
    if (c->n_used >= 0) kv_u32(&h, "qwen35moe.expert_used_count", (uint32_t)c->n_used);
    kv_u32(&h, "qwen35moe.expert_feed_forward_length", (uint32_t)F);
    kv_u32(&h, "qwen35moe.attention.head_count", (uint32_t)H);
    kv_u32(&h, "qwen35moe.attention.head_count_kv", (uint32_t)HK);
    kv_u32(&h, "qwen35moe.attention.key_length", (uint32_t)Dh);
    kv_u32(&h, "qwen35moe.ssm.state_size", (uint32_t)sstate);
    kv_u32(&h, "qwen35moe.ssm.group_count", GROUPS);
    kv_u32(&h, "qwen35moe.ssm.time_step_rank", VHEADS);
    kv_u32(&h, "qwen35moe.ssm.conv_kernel", KCONV);
    kv_u32(&h, "qwen35moe.ssm.inner_size", (uint32_t)inner);
    kv_f32(&h, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
    kv_f32(&h, "qwen35moe.rope.freq_base", 10000.0f);
    kv_u32(&h, "qwen35moe.rope.dimension_count", (uint32_t)(c->n_rot ? c->n_rot : 16));
    kv_u32(&h, "qwen35moe.block_count", (uint32_t)(c->n_layer + c->mtp));
    if (c->mtp) kv_u32(&h, "qwen35moe.nextn_predict_layers", 1);
    kv_u32(&h, "qwen35moe.full_attention_interval", (uint32_t)(c->interval ? c->interval : 2));
    if (c->vocab_text) {
        put_str(&h, "tokenizer.ggml.model"); put_u32(&h, 8); put_str(&h, "gpt2");
        svb v = {0};
        synth_vocab_kvs(&v, 0);
        put(&h, v.p, v.n);
        free(v.p);
    }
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

