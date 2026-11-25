// The CPU path runs on the model's own counts (experts used per token, experts per layer, query heads per KV head), and the GPU backend refuses a model
// outside the counts it is built for. No model file: the test writes small random qwen35moe GGUFs (Q8_0 matrices) into a work directory.
//   1. attention ratios: a model with H query heads sharing HK KV heads gives, bit for bit, the logits of the same model with H KV heads whose
//      K/V weights repeat those of the HK (ratios 12 and 10, so the last slice of eight query heads is a partial one; decodes of one token take the
//      split-scan path, longer ones the per-token path).
//   2. experts used: a one-layer model (attention output and shared expert zeroed) with n_expert experts of which 3 or 5 are used per token gives
//      the expert ids and logits of a straightforward double-precision computation (softmax, top-k, renormalized weights, SiLU experts, residual,
//      output norm), up to the noise of the 8-bit activations.
//   3. the GPU refusal: model_load with gpu = 1 dies, naming the count, for each count the GPU backend is not built for.
// Usage: test_counts WORKDIR
#define _GNU_SOURCE
#include "model.h"
#include "util.h"

#include <assert.h>
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

// ---- a GGUF writer -------------------------------------------------------------------------------------------------------------------------

typedef struct { char *buf; size_t n, cap; } bytes;
static void put(bytes *b, const void *p, size_t n) {
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2;
        b->buf = realloc(b->buf, b->cap);
        assert(b->buf);
    }
    memcpy(b->buf + b->n, p, n);
    b->n += n;
}
static void put_u32(bytes *b, uint32_t v) { put(b, &v, 4); }
static void put_u64(bytes *b, uint64_t v) { put(b, &v, 8); }
static void put_str(bytes *b, const char *s) { put_u64(b, strlen(s)); put(b, s, strlen(s)); }
static void kv_u32(bytes *b, const char *k, uint32_t v) { put_str(b, k); put_u32(b, 4); put_u32(b, v); }
static void kv_f32(bytes *b, const char *k, float v) { put_str(b, k); put_u32(b, 6); put(b, &v, 4); }

static uint64_t rng_state;
static uint64_t rng(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static float rnd(void) { return (float)((double)(rng() >> 11) / 9007199254740992.0 * 2.0 - 1.0); } // [-1, 1)
static void seed_name(const char *name, int salt) {
    uint64_t h = 1469598103934665603ull ^ (uint64_t)salt;
    for (; *name; name++) h = (h ^ (uint8_t)*name) * 1099511628211ull;
    rng_state = h;
}

// rows x cols floats from the tensor's name: the same name gives the same numbers, whatever the model around it
static float *gen(const char *name, int salt, size_t rows, size_t cols, float scale) {
    float *w = malloc(rows * cols * sizeof *w);
    assert(w);
    seed_name(name, salt);
    for (size_t i = 0; i < rows * cols; i++) w[i] = rnd() * scale;
    return w;
}

static uint16_t to_f16(float x) { return (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(x), 0)); }
static float from_f16(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }

// Q8_0 rows of n floats (n a multiple of 32); deq, when not NULL, gets the values the engine will read back
static void quant_q8(bytes *out, const float *w, size_t rows, size_t n, float *deq) {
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

static void add_f32(tensors *ts, const char *name, int n, const float *v) {
    tinfo *t = &ts->t[ts->n++];
    snprintf(t->name, sizeof t->name, "%s", name);
    t->ne[0] = n; t->nd = 1; t->type = 0;
    while (ts->data.n % 32) put(&ts->data, "", 1);
    t->off = ts->data.n;
    put(&ts->data, v, (size_t)n * 4);
    t->size = (size_t)n * 4;
}
// nd = 2: ne = [cols, rows]; nd = 3: ne = [cols, rows, planes] with the planes laid out one after the other in w
static void add_q8(tensors *ts, const char *name, int cols, int rows, int planes, const float *w, float *deq) {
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
    // set by write_model for the reference
    float *emb, *post_norm, *out_norm, *gate_inp, *gate_e, *up_e, *down_e, *output;
} cfg;

#define VHEADS 4
#define SSTATE 32
#define GROUPS 2
#define KCONV 4
#define INNER (VHEADS * SSTATE)
#define CHANNELS (INNER + 2 * GROUPS * SSTATE)

static float *ones(int n, int salt, const char *name) {
    float *v = malloc((size_t)n * 4);
    assert(v);
    seed_name(name, salt);
    for (int i = 0; i < n; i++) v[i] = 1.0f + 0.2f * rnd();
    return v;
}

static void write_model(const char *path, cfg *c) {
    const int D = c->D, F = c->F, Fs = c->Fs, E = c->n_expert, H = c->H, HK = c->HK, Dh = c->Dh;
    tensors ts = {0};
    char nm[96];
    float *w;
    c->emb = malloc((size_t)c->vocab * (size_t)D * 4);
    w = gen("token_embd.weight", c->salt, (size_t)c->vocab, (size_t)D, 1.0f);
    add_q8(&ts, "token_embd.weight", D, c->vocab, 1, w, c->emb);
    free(w);
    for (int il = 0; il < c->n_layer; il++) {
#define NAME(s) (snprintf(nm, sizeof nm, "blk.%d.%s", il, s), nm)
#define F32T(s, n) do { float *v_ = ones(n, c->salt, NAME(s)); add_f32(&ts, nm, n, v_); if (!strcmp(s, "post_attention_norm.weight")) c->post_norm = v_; else free(v_); } while (0)
#define Q8T(s, cols, rows, scale, zero) do { w = gen(NAME(s), c->salt, rows, cols, scale); if (zero) memset(w, 0, (size_t)(rows) * (size_t)(cols) * 4); add_q8(&ts, nm, cols, rows, 1, w, NULL); free(w); } while (0)
        F32T("attn_norm.weight", D);
        F32T("post_attention_norm.weight", D);
        const int one_layer = c->n_layer == 1;
        // router: sharp enough that the top experts are well separated
        w = gen(NAME("ffn_gate_inp.weight"), c->salt, (size_t)E, (size_t)D, 0.6f);
        if (one_layer) c->gate_inp = malloc((size_t)E * (size_t)D * 4);
        add_q8(&ts, nm, D, E, 1, w, one_layer ? c->gate_inp : NULL);
        free(w);
        Q8T("ffn_gate_shexp.weight", D, Fs, 0.3f, 0);
        Q8T("ffn_up_shexp.weight", D, Fs, 0.3f, 0);
        Q8T("ffn_down_shexp.weight", Fs, D, 0.3f, c->zero_out);
        Q8T("ffn_gate_inp_shexp.weight", D, 1, 0.3f, 0);
        if ((il + 1) % 2) {
            Q8T("attn_qkv.weight", D, CHANNELS, 0.3f, 0);
            Q8T("attn_gate.weight", D, INNER, 0.3f, 0);
            Q8T("ssm_beta.weight", D, VHEADS, 0.3f, 0);
            Q8T("ssm_alpha.weight", D, VHEADS, 0.3f, 0);
            Q8T("ssm_out.weight", INNER, D, 0.3f, c->zero_out);
            w = gen(NAME("ssm_conv1d.weight"), c->salt, (size_t)CHANNELS, KCONV, 0.5f);
            add_f32(&ts, nm, CHANNELS * KCONV, w);
            free(w);
            w = gen(NAME("ssm_dt.bias"), c->salt, 1, VHEADS, 0.2f);
            add_f32(&ts, nm, VHEADS, w);
            free(w);
            w = gen(NAME("ssm_a"), c->salt, 1, VHEADS, 0.5f);
            for (int i = 0; i < VHEADS; i++) w[i] = -1.0f - fabsf(w[i]);
            add_f32(&ts, nm, VHEADS, w);
            free(w);
            F32T("ssm_norm.weight", SSTATE);
        } else {
            Q8T("attn_q.weight", D, H * Dh * 2, 0.3f, 0);
            // K and V: HK heads, or the heads of a model with kv_from heads repeated (each of its heads for H / HK... of ours)
            const int from = c->kv_from > 0 ? c->kv_from : HK;
            const char *kv_names[2] = {"attn_k.weight", "attn_v.weight"};
            for (int i = 0; i < 2; i++) {
                float *base = gen(NAME(kv_names[i]), c->salt, (size_t)from * (size_t)Dh, (size_t)D, 0.3f);
                w = malloc((size_t)HK * (size_t)Dh * (size_t)D * 4);
                for (int h = 0; h < HK; h++)
                    memcpy(w + (size_t)h * (size_t)Dh * (size_t)D, base + (size_t)(h * from / HK) * (size_t)Dh * (size_t)D, (size_t)Dh * (size_t)D * 4);
                add_q8(&ts, nm, D, HK * Dh, 1, w, NULL);
                free(w);
                free(base);
            }
            Q8T("attn_output.weight", H * Dh, D, 0.3f, c->zero_out);
            {   // large query norm weights: scores of hundreds, so a wrong softmax shift (exp overflows to inf) cannot hide in the 8-bit rounding of the next matrix
                float *v_ = ones(Dh, c->salt, NAME("attn_q_norm.weight"));
                for (int i = 0; i < Dh; i++) v_[i] *= 400.0f;
                add_f32(&ts, nm, Dh, v_);
                free(v_);
            }
            F32T("attn_k_norm.weight", Dh);
        }
        float *ge = gen(NAME("ffn_gate_exps.weight"), c->salt, (size_t)E * (size_t)F, (size_t)D, 0.6f);
        float *ue = gen(NAME("ffn_up_exps.weight"), c->salt, (size_t)E * (size_t)F, (size_t)D, 0.6f);
        float *de = gen(NAME("ffn_down_exps.weight"), c->salt, (size_t)E * (size_t)D, (size_t)F, 0.6f);
        if (one_layer) {
            c->gate_e = malloc((size_t)E * (size_t)F * (size_t)D * 4);
            c->up_e = malloc((size_t)E * (size_t)F * (size_t)D * 4);
            c->down_e = malloc((size_t)E * (size_t)D * (size_t)F * 4);
        }
        add_q8(&ts, NAME("ffn_gate_exps.weight"), D, F, E, ge, one_layer ? c->gate_e : NULL);
        add_q8(&ts, NAME("ffn_up_exps.weight"), D, F, E, ue, one_layer ? c->up_e : NULL);
        add_q8(&ts, NAME("ffn_down_exps.weight"), F, D, E, de, one_layer ? c->down_e : NULL);
        free(ge); free(ue); free(de);
    }
#undef NAME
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
    put_u64(&h, c->n_used < 0 ? 17 : 18);
    put_str(&h, "general.architecture"); put_u32(&h, 8); put_str(&h, "qwen35moe");
    kv_u32(&h, "qwen35moe.embedding_length", (uint32_t)D);
    kv_u32(&h, "qwen35moe.expert_count", (uint32_t)E);
    if (c->n_used >= 0) kv_u32(&h, "qwen35moe.expert_used_count", (uint32_t)c->n_used);
    kv_u32(&h, "qwen35moe.expert_feed_forward_length", (uint32_t)F);
    kv_u32(&h, "qwen35moe.attention.head_count", (uint32_t)H);
    kv_u32(&h, "qwen35moe.attention.head_count_kv", (uint32_t)HK);
    kv_u32(&h, "qwen35moe.attention.key_length", (uint32_t)Dh);
    kv_u32(&h, "qwen35moe.ssm.state_size", SSTATE);
    kv_u32(&h, "qwen35moe.ssm.group_count", GROUPS);
    kv_u32(&h, "qwen35moe.ssm.time_step_rank", VHEADS);
    kv_u32(&h, "qwen35moe.ssm.conv_kernel", KCONV);
    kv_u32(&h, "qwen35moe.ssm.inner_size", INNER);
    kv_f32(&h, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
    kv_f32(&h, "qwen35moe.rope.freq_base", 10000.0f);
    kv_u32(&h, "qwen35moe.rope.dimension_count", 16);
    kv_u32(&h, "qwen35moe.block_count", (uint32_t)c->n_layer);
    kv_u32(&h, "qwen35moe.full_attention_interval", 2);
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

static void free_ref(cfg *c) {
    free(c->emb); free(c->post_norm); free(c->out_norm); free(c->gate_inp); free(c->gate_e); free(c->up_e); free(c->down_e); free(c->output);
}

// ---- running the engine --------------------------------------------------------------------------------------------------------------------

static model *load(const char *path, int gpu) {
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 64, .n_ubatch = 16, .expert_cache_bytes = (size_t)64 << 20, .n_threads = 2, .gpu = gpu};
    return model_load(path, g, &p);
}

// Logits after decoding the tokens in batches of the given sizes, [vocab]
static float *run_logits(model *m, const int *tok, const int *batches, int nb) {
    float *lg = xaligned((size_t)model_n_vocab(m) * 4);
    int at = 0;
    for (int i = 0; i < nb; i++) {
        model_decode(m, tok + at, batches[i], lg);
        at += batches[i];
    }
    return lg;
}

// 1. attention ratios
static void test_ratio(const char *dir, int H, int HK) {
    char pa[512], pb[512];
    snprintf(pa, sizeof pa, "%s/ratio_a.gguf", dir);
    snprintf(pb, sizeof pb, "%s/ratio_b.gguf", dir);
    cfg a = {.n_layer = 2, .n_expert = 6, .n_used = 3, .H = H, .HK = HK, .Dh = 32, .salt = 7, .vocab = 64, .D = 64, .F = 32, .Fs = 32};
    cfg b = a;
    b.HK = H;        // every query head has its own KV head
    b.kv_from = HK;  // ... whose weights are those of KV head h / (H / HK)
    write_model(pa, &a);
    write_model(pb, &b);
    int tok[51];
    for (int i = 0; i < 51; i++) tok[i] = (i * 7 + 5) % 64;
    // a prompt of 48 tokens (three batches: the per-token scan path, scans past the first half of the 64-cell context), then single tokens (the split
    // scan path in A, the per-token path in B)
    const int batches[6] = {16, 16, 16, 1, 1, 1};
    model *ma = load(pa, 0);
    model *mb = load(pb, 0);
    float *la = run_logits(ma, tok, batches, 6);
    float *lb = run_logits(mb, tok, batches, 6);
    int nan = 0;
    for (int i = 0; i < model_n_vocab(ma); i++) nan += !isfinite(la[i]);
    assert(!nan);
    if (memcmp(la, lb, (size_t)model_n_vocab(ma) * 4)) {
        double worst = 0;
        for (int i = 0; i < model_n_vocab(ma); i++) worst = fmax(worst, fabs((double)la[i] - (double)lb[i]));
        fprintf(stderr, "ratio %d/%d: logits differ from the repeated-KV model (max diff %g)\n", H, HK, worst);
        exit(1);
    }
    printf("ratio %d query heads / %d KV head(s): bit-identical to %d KV heads with repeated weights\n", H, HK, H);
    model_free(ma);
    model_free(mb);
    free(la);
    free(lb);
    free_ref(&a);
    free_ref(&b);
}

// 2. experts used
static float rms_ref(int n, const double *x, const float *w, double eps, double *y) {
    double s = 0;
    for (int i = 0; i < n; i++) s += x[i] * x[i];
    const double sc = 1.0 / sqrt(s / n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * sc * w[i];
    return 0;
}

// The reference for one token of a one-layer model: its expert ids (the engine's last layer runs the last row only, so these are the ids it dumps)
// and the logits. Dies when the engine's ids or logits differ.
// With got_ids NULL it only tells whether the router separates the token's experts well enough (returns 1), without running the engine.
static int check_token(const cfg *c, int used, int token, const int *got_ids, const float *got_logits, const char *what) {
    const int D = c->D, F = c->F, V = c->vocab, E = c->n_expert;
    double *h = malloc((size_t)D * 8), *x = malloc((size_t)D * 8), *acc = malloc((size_t)D * 8), *pr = malloc((size_t)E * 8), *raw = malloc((size_t)E * 8), *hid = malloc((size_t)F * 8);
    for (int i = 0; i < D; i++) h[i] = c->emb[(size_t)token * (size_t)D + (size_t)i];
    rms_ref(D, h, c->post_norm, 1e-6, x); // the attention output is zero, so the FFN reads the embedding
    double mx = -1e30, sum = 0;
    for (int e = 0; e < E; e++) {
        double s = 0;
        for (int i = 0; i < D; i++) s += (double)c->gate_inp[(size_t)e * (size_t)D + (size_t)i] * x[i];
        pr[e] = raw[e] = s;
        if (s > mx) mx = s;
    }
    for (int e = 0; e < E; e++) { pr[e] = exp(pr[e] - mx); sum += pr[e]; }
    for (int e = 0; e < E; e++) pr[e] /= sum;
    int top[16];
    double tw = 0;
    for (int k = 0; k < used; k++) {
        int best = -1;
        for (int e = 0; e < E; e++) {
            int taken = 0;
            for (int j = 0; j < k; j++) taken |= top[j] == e;
            if (!taken && (best < 0 || pr[e] > pr[best])) best = e;
        }
        top[k] = best;
        tw += pr[best];
    }
    // the router logits must separate the used experts from the rest by more than the noise of the 8-bit input, or the reference ids prove nothing
    for (int e = 0; e < E; e++) {
        int in = 0;
        for (int k = 0; k < used; k++) in |= top[k] == e;
        if (!in && raw[top[used - 1]] - raw[e] < 0.3) {
            if (!got_ids) {
                free(h); free(x); free(acc); free(pr); free(raw); free(hid);
                return 0;
            }
            fprintf(stderr, "%s: token %d: expert %d is too close to the used ones for the test data\n", what, token, e);
            exit(1);
        }
    }
    if (!got_ids) {
        free(h); free(x); free(acc); free(pr); free(raw); free(hid);
        return 1;
    }
    for (int k = 0; k < used; k++)
        if (got_ids[k] != top[k]) {
            fprintf(stderr, "%s: token %d slot %d: engine routed to %d, reference %d\n", what, token, k, got_ids[k], top[k]);
            exit(1);
        }
    if (tw < 6.103515625e-5) tw = 6.103515625e-5;
    for (int i = 0; i < D; i++) acc[i] = h[i];
    for (int k = 0; k < used; k++) {
        const int e = top[k];
        for (int r = 0; r < F; r++) {
            double g = 0, u = 0;
            for (int i = 0; i < D; i++) {
                g += (double)c->gate_e[((size_t)e * (size_t)F + (size_t)r) * (size_t)D + (size_t)i] * x[i];
                u += (double)c->up_e[((size_t)e * (size_t)F + (size_t)r) * (size_t)D + (size_t)i] * x[i];
            }
            hid[r] = g / (1.0 + exp(-g)) * u;
        }
        for (int r = 0; r < D; r++) {
            double d = 0;
            for (int i = 0; i < F; i++) d += (double)c->down_e[((size_t)e * (size_t)D + (size_t)r) * (size_t)F + (size_t)i] * hid[i];
            acc[r] += pr[e] / tw * d;
        }
    }
    double *y = malloc((size_t)D * 8), worst = 0, peak = 0;
    rms_ref(D, acc, c->out_norm, 1e-6, y);
    for (int v = 0; v < V; v++) {
        double s = 0;
        for (int i = 0; i < D; i++) s += (double)c->output[(size_t)v * (size_t)D + (size_t)i] * y[i];
        worst = fmax(worst, fabs(s - (double)got_logits[v]));
        peak = fmax(peak, fabs(s));
    }
    if (getenv("COUNTS_VERBOSE")) fprintf(stderr, "%s token %d: max diff %g of peak %g\n", what, token, worst, peak);
    if (!(worst < 0.03 * peak)) {
        fprintf(stderr, "%s: token %d: logits differ from the reference (max diff %g of peak %g)\n", what, token, worst, peak);
        exit(1);
    }
    free(h); free(x); free(acc); free(pr); free(raw); free(hid); free(y);
    return 1;
}

// Decodes tokens with the expert dump on and returns the ids of the row the last layer computed (used of them) in got
static void decode_ids(model *m, const char *idsf, const int *tok, int n, int used, int *got, float *lg) {
    FILE *ids = fopen(idsf, "wb");
    assert(ids);
    model_set_debug(m, NULL, ids);
    model_decode(m, tok, n, lg);
    model_set_debug(m, NULL, NULL);
    fclose(ids);
    ids = fopen(idsf, "rb");
    assert(ids && fread(got, sizeof(int), (size_t)used, ids) == (size_t)used);
    char extra;
    assert(fread(&extra, 1, 1, ids) == 0); // one layer, one row
    fclose(ids);
}

static void test_experts(const char *dir, int E, int used, int with_key, int salt) {
    char path[512], idsf[512], what[96];
    snprintf(path, sizeof path, "%s/experts.gguf", dir);
    snprintf(idsf, sizeof idsf, "%s/ids.bin", dir);
    snprintf(what, sizeof what, "experts %d of %d%s", used, E, with_key ? "" : " (default count, no key)");
    cfg c = {.n_layer = 1, .n_expert = E, .n_used = with_key ? used : -1, .H = 12, .HK = 1, .Dh = 32, .zero_out = 1, .salt = salt, .vocab = 64, .D = 64, .F = 32, .Fs = 32};
    write_model(path, &c);
    enum { N = 5 };
    int tok[N];
    for (int t = 0, n = 0; n < N; t++) { // the first tokens whose experts the router separates from the others
        assert(t < c.vocab);
        if (check_token(&c, used, t, NULL, NULL, what)) tok[n++] = t;
    }
    int got[16];
    float *lg = xaligned((size_t)c.vocab * 4);
    model *m = load(path, 0);
    for (int t = 0; t < N; t++) { // one token at a time
        decode_ids(m, idsf, tok + t, 1, used, got, lg);
        check_token(&c, used, tok[t], got, lg, what);
    }
    model_reset(m);
    decode_ids(m, idsf, tok, N, used, got, lg); // the same tokens as one batch: the last row is the one the last layer computes
    check_token(&c, used, tok[N - 1], got, lg, what);
    printf("%s: expert ids and logits equal the double-precision reference (%d single decodes and one batch of %d)\n", what, N, N);
    model_free(m);
    free(lg);
    free_ref(&c);
}

// 3. the GPU refusal, in a child (model_load dies)
static void check_gpu_refusal(const char *dir, const char *name, cfg c, const char *want) {
    char path[512];
    snprintf(path, sizeof path, "%s/fit.gguf", dir);
    write_model(path, &c);
    int fds[2];
    assert(pipe(fds) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        // a fresh process: a fork of one that has initialized the GPU runtime is not safe to exit
        close(fds[0]);
        dup2(fds[1], 2);
        execl("/proc/self/exe", "test_counts", "--gpu-child", path, (char *)NULL);
        _exit(127);
    }
    close(fds[1]);
    char out[1024];
    size_t n = 0;
    ssize_t r;
    while ((r = read(fds[0], out + n, sizeof out - 1 - n)) > 0) n += (size_t)r;
    out[n] = 0;
    close(fds[0]);
    int st;
    assert(waitpid(pid, &st, 0) == pid);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 1 || !strstr(out, "the GPU backend cannot run this model") || !strstr(out, want) || !strstr(out, "use --cpu")) {
        fprintf(stderr, "GPU refusal '%s': wanted exit 1 and a message with '%s', got status %d: %s\n", name, want, st, out);
        exit(1);
    }
    printf("GPU refusal '%s': %s", name, strstr(out, "the GPU"));
    free_ref(&c);
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--gpu-child")) {
        load(argv[2], 1);
        return 0;
    }
    if (argc != 2) die("usage: test_counts WORKDIR");
    mkdir(argv[1], 0777);
    test_ratio(argv[1], 12, 1);
    test_ratio(argv[1], 20, 2);
    test_experts(argv[1], 6, 3, 1, 11);
    test_experts(argv[1], 10, 5, 1, 21);
    test_experts(argv[1], 12, 8, 0, 31); // no expert_used_count key: the architecture's default of 8
    cfg base = {.n_layer = 1, .n_expert = 8, .n_used = 8, .H = 8, .HK = 1, .Dh = 256, .salt = 3, .vocab = 64, .D = 64, .F = 32, .Fs = 32};
    cfg c = base;
    c.n_expert = 6; c.n_used = 3; c.Dh = 32;
    check_gpu_refusal(argv[1], "3 experts used", c, "routes 3 experts per token");
    c = base; c.n_expert = 300; c.Dh = 32;
    check_gpu_refusal(argv[1], "300 experts", c, "300 experts per layer");
    c = base; c.H = 12; c.Dh = 32;
    check_gpu_refusal(argv[1], "12 query heads per KV head", c, "12 query heads per KV head");
    c = base; c.Dh = 32;
    check_gpu_refusal(argv[1], "head size 32", c, "head size is 32");
    puts("counts: PASS");
    return 0;
}
