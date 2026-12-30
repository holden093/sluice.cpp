// Y4: the SYCL GPU forward pass (src/sycl/gpu_sycl.cpp) on the real model, against the CPU path and through its handoff.
// Usage: test_sycl_gpu model.gguf   (exit 77: no SYCL GPU)
//  T1 batch and single-token decodes on the GPU model equal the CPU model's logits (cosine, top token), so every layer's KV, state,
//     routing, experts, combine and output rows are right: a mistake in any of them drops the cosine far below the CPU-vs-GPU noise.
//  T2 rollback: a decode with n_keep > 0 runs on the GPU (Y5e; it fell back to the CPU before) and model_rollback then restores it.
//  T3 deferral: a tick that shrinks the cache inside a GPU decode frees no piece before the decode returns, and frees them all then.
//  T4 (Y4 round 2) invariance: for a batch of n < 64 tokens the output row of every token is bit-identical whether the tokens are decoded
//     as one batch, as n - 1 then 1, or as n single tokens, at a short context and at one past the attention split threshold.
//  T5 handoff: a multi-layer decode (a batch of 1,100 tokens and single tokens) with the default handoff (the CPU waits for part A up to the
//     routing, the shared expert is enqueued after the handoff) gives bit-identical rows to the same decode with SLUICE_SYCL_HANDOFF=drain (the
//     shared expert enqueued before the wait). A wait that does not cover the routing kernel makes the CPU read stale ids, deterministically.
//  T7 (Y4 round 3) fixed cache: a model loaded with fixed_cache has every piece of its slot limit live when model_load returns and allocates none during a
//     1,100-token prompt; a model with a governor tick (not fixed) has none before its first decode.
//  T8 (Y5a) non-blocking prefetch: the rows of a 1,100-token decode (twice, the second one warm) are bit-identical with SLUICE_PREFETCH_BLOCKING=1 (every
//     prefetch waits for its reads), with the reads one layer ahead and with several layers ahead; and in the warm decode the decoding thread waits
//     for less time than the reads took (they ran during GPU work).
//  T9 (Y5b) ordering key helper: sk_order_key ranks the persistent count first and breaks ties by the session heat (a heat-only or counts-only
//     helper fails). It does not show that sluice uses it; T10 does.
//  T10 (Y5b round 2, third group round 3) the keys sluice holds: with nonzero persistent expert counts preloaded, after a 1,100-token pass of
//     random tokens and a second 1,024-token pass over few distinct tokens, every key of every (layer, expert) equals sk_order_key(counts, heat),
//     in three groups: (1) experts routed in the last pass (written by the per-layer handoff); (2) experts with heat from the first pass and not
//     routed in the last (written by the rebuild at the start of the pass); (3) experts never routed this session, heat 0 (the rebuild is the
//     only writer: key = counts << 32, nonzero). A call site that builds a heat-only or counts-only key, or a missing rebuild, fails on its group.
//  T14 (Y5e) MTP verify and rollback on the GPU: (a) greedy generation of 64 tokens with drafts of depth 1, 2 and 3 equals the no-draft output token for token,
//     on a code and a prose prompt; (b) drafts replaced by wrong tokens (every round rejected) still give the no-draft output; (c) the verify decodes ran on the
//     GPU (their logits came from it: gpu_logits == rows), not on the CPU; (d) after a kept batch of 2..4 tokens and a rollback of 1..3 of them, the recurrent
//     state, the KV cells and the position equal those of the same tokens decoded one at a time, in every bit.
//  T15 (Y5e round 2) no import during generation: a model loaded for drafting (draft_max 3, fixed cache) holds its rollback snapshots from load (snap_cap 3), and
//     neither the number of live imported regions nor the cumulative number of imports (a free and re-import) changes while generating 48 tokens at depth 1, 2 and 3 (round 1 imported 60 regions on the first verify).
//  T6 prefetch: a decode of 1,100 tokens prefetches with no tick installed and with one (the governor on: since E5.5 it no longer turns the read-ahead off); the rows are the same.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

extern "C" {
#include "gguf.h"
#include "model_impl.h"
#include "tokenizer.h"
#include "util.h"
}
#include "sycl/gpu_sycl_test.h"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"

static int failures;
#define EXPECT(cond, ...) do { if (!(cond)) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); failures++; } } while (0)

static double cosine(const float *a, const float *b, int n) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; i++) { dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i]; }
    return dot / std::sqrt(na * nb);
}

static int top(const float *a, int n, float *gap) {
    int t = 0;
    for (int i = 1; i < n; i++) if (a[i] > a[t]) t = i;
    float second = -1e30f;
    for (int i = 0; i < n; i++) if (i != t && a[i] > second) second = a[i];
    *gap = a[t] - second;
    return t;
}

// The decodes of T1, in order; each pushes the logits of its last token (and of two more rows for the batch).
static std::vector<std::vector<float>> run_sequence(model *m, int nv) {
    std::vector<std::vector<float>> out;
    auto push = [&](const float *l) { out.emplace_back(l, l + nv); };
    std::vector<float> l(nv);
    int toks[48];
    for (int i = 0; i < 48; i++) toks[i] = 1000 + 211 * i;
    // a batch of 40 with three output rows: the GPU computes their logits
    model_decode_rows(m, toks, 40, 3, 0);
    for (int r = 0; r < 3; r++) { model_row_logits(m, r, l.data()); push(l.data()); }
    // a batch of 8 with ten... only 8: all rows through the GPU's logits
    model_decode_rows(m, toks + 40, 8, 8, 0);
    for (int r : {0, 7}) { model_row_logits(m, r, l.data()); push(l.data()); }
    // single tokens, after the batch: KV and recurrent state written by the batch are read at position 48
    for (int i = 0; i < 3; i++) {
        const int t = 5000 + 17 * i;
        model_decode(m, &t, 1, l.data());
        push(l.data());
    }
    return out;
}

// ---- T4 ----
// Output rows (the hidden state after the output norm) of tokens decoded as one batch, n - 1 then 1, and n singles, from the same state.
static std::vector<std::vector<float>> rows_of(model *m, const int *toks, int n, int mode) {
    const int D = m->n_embd;
    std::vector<std::vector<float>> out;
    auto take = [&](int rows) { for (int r = 0; r < rows; r++) { const float *h = model_row_h(m, r); out.emplace_back(h, h + D); } };
    if (mode == 0) { model_decode_rows(m, toks, n, n, 0); take(n); }
    else if (mode == 1) { model_decode_rows(m, toks, n - 1, n - 1, 0); take(n - 1); model_decode_rows(m, toks + n - 1, 1, 1, 0); take(1); }
    else for (int t = 0; t < n; t++) { model_decode_rows(m, toks + t, 1, 1, 0); take(1); }
    return out;
}

static void t4_invariance(model *m, const char *ctx_name, int prefix) {
    model_reset(m);
    const int nv = model_n_vocab(m);
    std::vector<int> pre(prefix);
    unsigned seed = 12345;
    for (int i = 0; i < prefix; i++) pre[i] = (int)(rand_r(&seed) % (unsigned)(nv - 1000)) + 500;
    for (int done = 0; done < prefix;) {
        const int c = std::min(prefix - done, 1000);
        model_decode_rows(m, pre.data() + done, c, 1, 0);
        done += c;
    }
    model_state *st = model_state_new(m);
    model_state_save(m, st);
    for (int n : {2, 3, 8, 32, 63}) {
        int toks[64];
        for (int i = 0; i < n; i++) toks[i] = (int)(rand_r(&seed) % (unsigned)(nv - 1000)) + 500;
        std::vector<std::vector<float>> r[3];
        for (int mode = 0; mode < 3; mode++) {
            EXPECT(model_state_load(m, st), "T4: state load at %s", ctx_name);
            r[mode] = rows_of(m, toks, n, mode);
        }
        long bad01 = 0, bad02 = 0;
        for (int i = 0; i < n; i++) {
            bad01 += memcmp(r[0][i].data(), r[1][i].data(), r[0][i].size() * 4) != 0;
            bad02 += memcmp(r[0][i].data(), r[2][i].data(), r[0][i].size() * 4) != 0;
        }
        printf("T4 %s n=%d: rows differing in any bit: batch vs (n-1)+1 %ld, batch vs singles %ld (of %d)\n", ctx_name, n, bad01, bad02, n);
        EXPECT(bad01 == 0 && bad02 == 0, "T4 %s n=%d: batch, (n-1)+1 and singles differ", ctx_name, n);
    }
    model_state_free(st);
}

// ---- T13 (Y5d) few-member expert kernel ----
// Logits of 32 single-token decodes and four 3-token batches (the shapes of the decode and of a 3-row verify), after a 40-token prompt, with the
// few-member expert kernel and with the joint_matrix kernels: every logit equal in every bit, and the first run's last expert call was the
// few-member kernel (a dispatch back to the old path fails here).
static std::vector<float> y5d_logits(model *m, int nv, int *last_kernel) {
    std::vector<float> all, l(nv);
    model_reset(m);
    int toks[40];
    for (int i = 0; i < 40; i++) toks[i] = 1500 + 97 * i;
    model_decode_rows(m, toks, 40, 1, 0);
    for (int i = 0; i < 32; i++) {
        const int t = 7000 + 131 * i;
        model_decode(m, &t, 1, l.data());
        all.insert(all.end(), l.begin(), l.end());
    }
    *last_kernel = sk_experts_last();
    for (int b = 0; b < 4; b++) {
        int t3[3] = {9000 + 17 * b, 9100 + 29 * b, 9200 + 31 * b};
        model_decode_rows(m, t3, 3, 3, 0);
        for (int r = 0; r < 3; r++) { model_row_logits(m, r, l.data()); all.insert(all.end(), l.begin(), l.end()); }
    }
    return all;
}

static void t13_few_member_experts(model *m, int nv) {
    int k_on = 0, k_off = 0;
    sk_experts_allow_mv(1);
    const std::vector<float> on = y5d_logits(m, nv, &k_on);
    sk_experts_allow_mv(0);
    const std::vector<float> off = y5d_logits(m, nv, &k_off);
    sk_experts_allow_mv(1);
    long bad = 0;
    for (size_t i = 0; i < on.size(); i++) bad += memcmp(&on[i], &off[i], 4) != 0;
    printf("T13 few-member experts: logits differing in any bit %ld of %zu; last expert kernel with it on %s, off %s\n", bad, on.size(), k_on == SK_EXP_MV ? "few-member" : "joint_matrix",
           k_off == SK_EXP_MV ? "few-member" : "joint_matrix");
    EXPECT(k_on == SK_EXP_MV, "T13: a single-token decode did not run the few-member expert kernel");
    EXPECT(k_off == SK_EXP_MM, "T13: with the kernel switched off the joint_matrix kernels did not run (the comparison would be vacuous)");
    EXPECT(bad == 0, "T13: the few-member expert kernel changed %ld logits", bad);
}


// ---- T14 (Y5e) ----
static int argmax_of(const float *l, int n) {
    int t = 0;
    for (int i = 1; i < n; i++) if (l[i] > l[t]) t = i;
    return t;
}

struct DraftStats { long rounds = 0, drafted = 0, accepted = 0, gpu_verifies = 0, verifies = 0; };

// Greedy generation of n_gen tokens after the prompt. depth 0: one token at a time. depth > 0: the draft loop of src/main.c (draft from the head, verify as one batch
// with n_keep = n_draft, accept while the sampled row equals the draft, roll back the rest, catch the head up). wrong: every draft token is replaced by a token the
// model will not produce (a forced rejection of every draft).
static std::vector<int> t14_generate(model *m, const std::vector<int> &prompt, int n_gen, int depth, bool wrong, DraftStats *st) {
    const int nv = model_n_vocab(m), D = model_n_embd(m);
    std::vector<float> logits(nv), dlogits(nv), dh(D), rows((size_t)(depth + 2) * D);
    std::vector<int> out, batch(depth + 1);
    model_reset(m);
    model_decode(m, prompt.data(), (int)prompt.size(), logits.data());
    int tok = argmax_of(logits.data(), nv);
    if (depth == 0) {
        for (;;) {
            out.push_back(tok);
            if ((int)out.size() >= n_gen) break;
            model_decode(m, &tok, 1, logits.data());
            tok = argmax_of(logits.data(), nv);
        }
        return out;
    }
    for (;;) {
        out.push_back(tok);
        if ((int)out.size() >= n_gen) break;
        const int want = n_gen - (int)out.size() - 1;
        const int limit = depth < want ? depth : (want < 0 ? 0 : want);
        int n_draft = 0;
        batch[0] = tok;
        memcpy(dh.data(), model_mtp_pending_h(m), (size_t)D * 4);
        while (n_draft < limit) {
            model_mtp_step(m, batch[n_draft], dh.data(), dlogits.data(), dh.data());
            batch[++n_draft] = wrong ? 3 + 5 * n_draft : argmax_of(dlogits.data(), nv);
        }
        model_mtp_rewind(m);
        st->rounds++;
        st->drafted += n_draft;
        model_decode_rows(m, batch.data(), n_draft + 1, n_draft + 1, n_draft);
        st->verifies++;
        st->gpu_verifies += m->gpu_logits == n_draft + 1;
        memcpy(rows.data(), model_mtp_pending_h(m), (size_t)D * 4);
        int r = 0, next = 0;
        for (;; r++) {
            model_row_logits(m, r, logits.data());
            memcpy(rows.data() + (size_t)(r + 1) * D, model_row_h(m, r), (size_t)D * 4);
            next = argmax_of(logits.data(), nv);
            if (r == n_draft || next != batch[r + 1]) break;
            st->accepted++;
            out.push_back(next);
        }
        if (r < n_draft) model_rollback(m, n_draft - r);
        model_mtp_catchup(m, batch.data(), rows.data(), r + 1, rows.data() + (size_t)(r + 1) * D);
        tok = next;
    }
    return out;
}

// (d): the position, recurrent state and KV cells after a kept batch of n tokens and a rollback of `back`, against the first n - back tokens decoded one by one.
static void t14_state_after_rollback(model *m, int nv, int n, int back) {
    const int toks[4] = {4100, 23, 9087, 15001};
    int pre[12];
    for (int i = 0; i < 12; i++) pre[i] = 800 + 131 * i;
    std::vector<float> l(nv);
    const size_t cb = model_kv_cell_bytes(m);
    std::vector<char> ka, kb;
    model_state *sa = model_state_new(m), *sb = model_state_new(m);
    model_reset(m);
    model_decode_rows(m, pre, 12, 1, 0);
    model_decode_rows(m, toks, n, n, n - 1);
    EXPECT(m->gpu_logits == n, "T14 (d): the kept batch of %d did not run on the GPU (gpu_logits %d)", n, m->gpu_logits);
    model_rollback(m, back);
    const int pa = model_n_past(m);
    model_state_save(m, sa);
    for (int c = 0; c < pa; c++) { ka.resize((size_t)(c + 1) * cb); model_kv_cell_read(m, c, ka.data() + (size_t)c * cb); }
    model_reset(m);
    model_decode_rows(m, pre, 12, 1, 0);
    for (int i = 0; i < n - back; i++) model_decode_rows(m, toks + i, 1, 1, 0);
    const int pb = model_n_past(m);
    model_state_save(m, sb);
    for (int c = 0; c < pb; c++) { kb.resize((size_t)(c + 1) * cb); model_kv_cell_read(m, c, kb.data() + (size_t)c * cb); }
    size_t na, nb;
    const void *da = model_state_data(sa, &na), *db = model_state_data(sb, &nb);
    const bool st_ok = pa == pb && na == nb && !memcmp(da, db, na);
    const bool kv_ok = ka.size() == kb.size() && !memcmp(ka.data(), kb.data(), ka.size());
    printf("T14 (d) batch %d, rollback %d: n_past %d / %d, recurrent state equal %d, %d KV cells equal %d\n", n, back, pa, pb, (int)st_ok, pa, (int)kv_ok);
    EXPECT(pa == pb, "T14 (d) batch %d rollback %d: n_past %d against %d", n, back, pa, pb);
    EXPECT(st_ok, "T14 (d) batch %d rollback %d: recurrent state differs from the one-by-one decode", n, back);
    EXPECT(kv_ok, "T14 (d) batch %d rollback %d: KV cells differ from the one-by-one decode", n, back);
    model_state_free(sa);
    model_state_free(sb);
}

static void t14_mtp_verify(const char *path) {
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 1024, .n_ubatch = 128, .expert_cache_bytes = (size_t)6144 << 20, .n_threads = 8, .mtp = 1, .draft_max = 0, .draft_model = nullptr, .gpu = 1, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
    model *m = model_load(path, g, &p);
    if (!m->gpu) { EXPECT(0, "T14: no GPU backend"); return; }
    tokenizer *tk = tokenizer_create(g);
    const int nv = model_n_vocab(m);
    const char *texts[2] = {
        "```python\ndef fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n\n\ndef factorial(n):\n    if n < 2:\n        return 1\n    return n * factorial(n - 1)\n\n\ndef gcd(a, b):\n",
        "The history of the lighthouse is a long one. For centuries, sailors relied on fires built on headlands to find their way home through storms, and slowly the keepers of those fires became"};
    const char *names[2] = {"code", "prose"};
    const int N = 64;
    for (int pi = 0; pi < 2; pi++) {
        int n_ids;
        int *ids = tokenizer_encode(tk, texts[pi], strlen(texts[pi]), &n_ids);
        std::vector<int> prompt(ids, ids + n_ids);
        free(ids);
        DraftStats s0;
        const std::vector<int> ref = t14_generate(m, prompt, N, 0, false, &s0);
        for (int depth = 1; depth <= 3; depth++) {
            DraftStats st;
            const std::vector<int> got = t14_generate(m, prompt, N, depth, false, &st);
            printf("T14 (a) %s, depth %d: output equal %d, %ld rounds, %ld/%ld drafts accepted, %ld of %ld verify decodes on the GPU\n", names[pi], depth, (int)(got == ref), st.rounds,
                   st.accepted, st.drafted, st.gpu_verifies, st.verifies);
            EXPECT(got == ref, "T14 (a) %s depth %d: the draft output differs from the no-draft output", names[pi], depth);
            EXPECT(st.verifies > 0 && st.gpu_verifies == st.verifies, "T14 (c) %s depth %d: %ld of %ld verify decodes ran on the GPU", names[pi], depth, st.gpu_verifies, st.verifies);
            EXPECT(st.accepted > 0 || pi == 1, "T14 (a) %s depth %d: no draft was accepted (the check would not exercise the accept path)", names[pi], depth);
            DraftStats sw;
            const std::vector<int> gotw = t14_generate(m, prompt, N, depth, true, &sw);
            printf("T14 (b) %s, depth %d, every draft wrong: output equal %d, %ld rounds, %ld accepted, %ld of %ld verify decodes on the GPU\n", names[pi], depth, (int)(gotw == ref), sw.rounds,
                   sw.accepted, sw.gpu_verifies, sw.verifies);
            EXPECT(gotw == ref, "T14 (b) %s depth %d: forced rejections changed the output", names[pi], depth);
            EXPECT(sw.accepted == 0 && sw.rounds > 0, "T14 (b) %s depth %d: %ld wrong drafts were accepted", names[pi], depth, sw.accepted);
            EXPECT(sw.gpu_verifies == sw.verifies, "T14 (c) forced %s depth %d: %ld of %ld verify decodes on the GPU", names[pi], depth, sw.gpu_verifies, sw.verifies);
        }
    }
    for (int n = 2; n <= 4; n++)
        for (int back = 1; back < n; back++) t14_state_after_rollback(m, nv, n, back);
    tokenizer_free(tk);
    model_free(m);
}


// ---- T15 (Y5e round 2) ----
static void t15_no_import_during_generation(const char *path) {
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 1024, .n_ubatch = 128, .expert_cache_bytes = (size_t)6144 << 20, .n_threads = 8, .mtp = 1, .draft_max = 3, .draft_model = nullptr, .gpu = 1, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 1, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
    model *m = model_load(path, g, &p);
    if (!m->gpu) { EXPECT(0, "T15: no GPU backend"); return; }
    EXPECT(m->snap_cap == 3, "T15: snapshots hold %d slots after load, expected 3", m->snap_cap);
    const size_t before = sy_live_imports(), total_before = sy_total_imports();
    std::vector<int> prompt(40);
    unsigned seed = 99;
    for (int i = 0; i < 40; i++) prompt[i] = (int)(rand_r(&seed) % (unsigned)(model_n_vocab(m) - 1000)) + 500;
    long verifies = 0;
    for (int depth : {1, 2, 3}) {
        DraftStats st;
        t14_generate(m, prompt, 48, depth, false, &st);
        verifies += st.verifies;
    }
    const size_t after = sy_live_imports(), total_after = sy_total_imports();
    printf("T15 snapshot slots %d from load; live imported regions before generation %zu, after %zu; imports made so far %zu, after %zu (%ld verify decodes)\n", m->snap_cap, before, after, total_before, total_after, verifies);
    EXPECT(verifies > 0, "T15: no verify decode ran");
    EXPECT(after == before, "T15: %zu regions were imported during generation", after - before);
    EXPECT(total_after == total_before, "T15: %zu regions were imported during generation (a free and re-import counts)", total_after - total_before);
    model_free(m);
}

// ---- T16 (Y5f) planar IQ3_S expert slots ----
struct PlanarRun {
    std::vector<float> rows;
    uint64_t repacks = 0, reads = 0; // hook calls, and experts read (misses + prefetched) over the caches that have the hook (those with IQ3_S gate/up layers)
    int hooked = 0;                  // caches with the hook
    std::vector<uint64_t> cache_repacks, cache_reads;
    int slot_bad = 0, slot_checked = 0;
};

// A 1,100-token pass twice (the second warm: prefetch and read-ahead), single-token decodes, and a 3-row verify-sized batch; then the gate and up slots of experts
// of layers 0 and 34 (IQ3_S) are compared with sk_iq3s_repack of the bytes in the file: a slot repacked twice or not at all differs.
static PlanarRun t16_run(const char *path, const char *planar) {
    setenv("SLUICE_SYCL_PLANAR", planar, 1);
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 1536, .n_ubatch = 1100, .expert_cache_bytes = (size_t)8192 << 20, .n_threads = 8, .mtp = 0, .draft_max = 0, .draft_model = nullptr, .gpu = 1, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
    model *m = model_load(path, g, &p);
    unsetenv("SLUICE_SYCL_PLANAR");
    const int D = m->n_embd, nv = model_n_vocab(m);
    std::vector<int> toks(1100);
    unsigned seed = 4242;
    for (int i = 0; i < 1100; i++) toks[i] = (int)(rand_r(&seed) % (unsigned)(nv - 1000)) + 500;
    PlanarRun out;
    auto take = [&](int rows) { for (int r = 0; r < rows; r++) { const float *h = model_row_h(m, r); out.rows.insert(out.rows.end(), h, h + D); } };
    model_decode_rows(m, toks.data(), 1100, 4, 0);
    take(4);
    model_reset(m);
    model_decode_rows(m, toks.data(), 1100, 4, 0);
    take(4);
    for (int i = 0; i < 6; i++) {
        model_decode_rows(m, toks.data() + 1000 + i, 1, 1, 0);
        take(1);
    }
    model_decode_rows(m, toks.data() + 1010, 3, 3, 0);
    take(3);
    for (int ic = 0; ic < m->n_caches; ic++) {
        const expert_stats s = ec_stats(m->caches[ic]);
        out.cache_repacks.push_back(s.repacks);
        out.cache_reads.push_back(ec_repacked(m->caches[ic]) ? s.misses + s.prefetched : 0);
        out.hooked += ec_repacked(m->caches[ic]);
        out.repacks += s.repacks;
        out.reads += ec_repacked(m->caches[ic]) ? s.misses + s.prefetched : 0;
    }
    const int fd = open(path, O_RDONLY);
    for (int il : {0, 34}) {
        const layer *l = &m->layers[il];
        char name[96];
        expert_cache *cache = m->caches[m->layer_cache[il]];
        const int ids[4] = {3, 9, 40, 77};
        expert_ptrs ptr[4];
        ec_acquire(cache, m->layer_local[il], ids, 4, 0, ptr);
        for (int w = 0; w < 2; w++) {
            snprintf(name, sizeof name, "blk.%d.ffn_%s_exps.weight", il, w ? "up" : "gate");
            const gguf_tensor *t = gguf_find_tensor(g, name);
            const size_t eb = (size_t)(t->size / (uint64_t)m->n_expert), rb = w ? l->row_up : l->row_gate;
            std::vector<uint8_t> want(eb);
            for (int k = 0; k < 4; k++) {
                read_full(fd, want.data(), eb, t->offset + (uint64_t)ids[k] * eb);
                if (strcmp(planar, "0") != 0) sk_iq3s_repack(want.data(), eb / rb, (uint32_t)D);
                const uint8_t *slot = w ? ptr[k].up : ptr[k].gate;
                out.slot_checked++;
                out.slot_bad += memcmp(slot, want.data(), eb) != 0;
            }
        }
        ec_release(cache);
    }
    close(fd);
    model_free(m);
    return out;
}

static void t16_planar_slots(const char *path) {
    const PlanarRun on = t16_run(path, "1"), off = t16_run(path, "0");
    const bool same = on.rows.size() == off.rows.size() && !memcmp(on.rows.data(), off.rows.data(), on.rows.size() * 4);
    printf("T16 planar slots: rows bit-identical to the GGUF layout %d (%zu floats); hook calls %llu for %llu experts read (3 parts each); GGUF-layout run: %llu hook calls; slots matching the file's %s bytes: %d of %d (off run: %d of %d)\n",
           (int)same, on.rows.size(), (unsigned long long)on.repacks, (unsigned long long)on.reads, (unsigned long long)off.repacks, "repacked", on.slot_checked - on.slot_bad, on.slot_checked,
           off.slot_checked - off.slot_bad, off.slot_checked);
    EXPECT(on.rows.size() > 0 && same, "T16: planar slots changed the rows");
    EXPECT(on.reads > 0 && on.hooked == 2 && off.hooked == 0, "T16: %d caches hooked with the hook on (2 expected: the IQ3_S/IQ4_XS and IQ3_S/Q6_K groups), %d with it off", on.hooked, off.hooked);
    EXPECT(on.repacks == 3 * on.reads, "T16: %llu hook calls for %llu experts read (one a part read expected)", (unsigned long long)on.repacks, (unsigned long long)on.reads);
    for (size_t ic = 0; ic < on.cache_reads.size(); ic++)
        EXPECT(on.cache_repacks[ic] == 3 * on.cache_reads[ic], "T16: cache %zu: %llu hook calls for %llu experts read", ic, (unsigned long long)on.cache_repacks[ic], (unsigned long long)on.cache_reads[ic]);
    EXPECT(off.repacks == 0, "T16: with SLUICE_SYCL_PLANAR=0 the hook ran %llu times", (unsigned long long)off.repacks);
    EXPECT(on.slot_bad == 0, "T16: %d of %d slots are not the planar form of the file's bytes (a slot repacked twice, or not at all)", on.slot_bad, on.slot_checked);
    EXPECT(off.slot_bad == 0, "T16: %d of %d slots differ from the file with the hook off", off.slot_bad, off.slot_checked);
}

// ---- T5 / T6 ----
struct BigRun { std::vector<float> rows; uint64_t prefetched; double pf_seconds, pf_wait; };
static BigRun big_run(const char *path, const char *handoff, int with_tick, int second_pass = 0) {
    if (handoff) setenv("SLUICE_SYCL_HANDOFF", handoff, 1); else unsetenv("SLUICE_SYCL_HANDOFF");
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 1536, .n_ubatch = 1100, .expert_cache_bytes = (size_t)6144 << 20, .n_threads = 8, .mtp = 0, .draft_max = 0, .draft_model = nullptr, .gpu = 1, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
    model *m = model_load(path, g, &p);
    if (with_tick) model_set_tick(m, [](void *) {}, nullptr);
    const int nv = model_n_vocab(m), D = m->n_embd;
    std::vector<int> toks(1100);
    unsigned seed = 777;
    for (int i = 0; i < 1100; i++) toks[i] = (int)(rand_r(&seed) % (unsigned)(nv - 1000)) + 500;
    BigRun out;
    auto take = [&](int rows) { for (int r = 0; r < rows; r++) { const float *h = model_row_h(m, r); out.rows.insert(out.rows.end(), h, h + D); } };
    model_decode_rows(m, toks.data(), 1100, 4, 0);
    take(4);
    expert_stats s0 = model_expert_stats(m);
    if (second_pass) { // a warm pass over the same prompt: the cache holds what fits, the rest is read ahead
        model_reset(m);
        model_decode_rows(m, toks.data(), 1100, 4, 0);
        take(4);
    }
    for (int i = 0; i < 6; i++) {
        model_decode_rows(m, toks.data() + 1000 + i, 1, 1, 0);
        take(1);
    }
    expert_stats s1 = model_expert_stats(m);
    out.prefetched = s1.prefetched;
    out.pf_seconds = s1.prefetch_seconds - (second_pass ? s0.prefetch_seconds : 0);
    out.pf_wait = s1.prefetch_wait_seconds - (second_pass ? s0.prefetch_wait_seconds : 0);
    model_free(m);
    return out;
}

// ---- T10: the keys sluice built ----
static void t10_keys(const char *path) {
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 1536, .n_ubatch = 1100, .expert_cache_bytes = (size_t)6144 << 20, .n_threads = 8, .mtp = 0, .draft_max = 0, .draft_model = nullptr, .gpu = 1, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
    model *m = model_load(path, g, &p);
    const size_t NE = (size_t)m->n_layer * (size_t)m->n_expert;
    for (size_t i = 0; i < NE; i++) m->expert_counts[i] = 1 + (uint32_t)((i * 2654435761u) % 1000);
    std::vector<int> toks(1100);
    unsigned seed = 4242;
    const int nv = model_n_vocab(m);
    for (int i = 0; i < 1100; i++) toks[i] = (int)(rand_r(&seed) % (unsigned)(nv - 1000)) + 500;
    model_decode_rows(m, toks.data(), 1100, 1, 0);
    std::vector<uint32_t> heat1(NE);
    for (size_t i = 0; i < NE; i++) gpu_sycl_order_key(m, (int)(i / (size_t)m->n_expert), (int)(i % (size_t)m->n_expert), &heat1[i]);
    model_reset(m);
    for (int i = 0; i < 1024; i++) toks[i] = 1000 + 37 * (i % 4);
    model_decode_rows(m, toks.data(), 1024, 1, 0);
    size_t routed2 = 0, idle2 = 0, never2 = 0, bad_routed = 0, bad_idle = 0, bad_never = 0;
    for (size_t i = 0; i < NE; i++) {
        uint32_t heat;
        const int il = (int)(i / (size_t)m->n_expert), e = (int)(i % (size_t)m->n_expert);
        const uint64_t key = gpu_sycl_order_key(m, il, e, &heat);
        const bool routed = heat != heat1[i]; // routed in the last pass
        const bool ok = key == sk_order_key(m->expert_counts[i], heat);
        if (routed) { routed2++; bad_routed += !ok; }
        else if (heat1[i] > 0) { idle2++; bad_idle += !ok; }
        else if (heat == 0) { never2++; bad_never += !ok; }
    }
    printf("T10 keys: %zu experts routed in the last pass (%zu keys wrong), %zu with heat from the first pass and not routed in the last (%zu keys wrong), %zu never routed (heat 0; %zu keys wrong), of %zu\n", routed2, bad_routed, idle2, bad_idle, never2, bad_never, NE);
    EXPECT(routed2 > 0 && idle2 > 0, "T10: the check needs experts routed in the last pass and experts with earlier heat that were not (%zu, %zu)", routed2, idle2);
    EXPECT(never2 > 0, "T10: no expert was never routed (the rebuild-only group is empty)");
    EXPECT(bad_never == 0, "T10: %zu keys of experts never routed this session are not sk_order_key(expert_counts, 0) (the rebuild is their only writer)", bad_never);
    EXPECT(bad_routed == 0, "T10: %zu keys of experts routed in the last pass are not sk_order_key(expert_counts, heat) (the handoff site)", bad_routed);
    EXPECT(bad_idle == 0, "T10: %zu keys of experts not routed in the last pass are not sk_order_key(expert_counts, heat) (the rebuild site)", bad_idle);
    model_free(m);
}

// ---- T7 ----
static void t7_fixed_cache(const char *path) {
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 1536, .n_ubatch = 1100, .expert_cache_bytes = (size_t)6144 << 20, .n_threads = 8, .mtp = 0, .draft_max = 0, .draft_model = nullptr, .gpu = 1, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 1, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
    model *m = model_load(path, g, &p);
    expert_pieces a = model_cache_pieces(m);
    printf("T7 fixed cache after load: %d live of %d (limit), %llu allocated, %d pending\n", a.live, a.limit_pieces, (unsigned long long)a.allocated, a.pending);
    EXPECT(a.limit_pieces > 50, "T7: the slot limit needs %d pieces", a.limit_pieces);
    EXPECT(a.live == a.limit_pieces && a.allocated == (uint64_t)a.limit_pieces, "T7: a fixed-cache model has %d of %d pieces live after load", a.live, a.limit_pieces);
    std::vector<int> toks(1100);
    unsigned seed = 99;
    const int nv = model_n_vocab(m);
    for (int i = 0; i < 1100; i++) toks[i] = (int)(rand_r(&seed) % (unsigned)(nv - 1000)) + 500;
    model_decode_rows(m, toks.data(), 1100, 1, 0);
    const expert_pieces b = model_cache_pieces(m);
    printf("T7 after a 1,100-token prompt: %d live, %llu allocated\n", b.live, (unsigned long long)b.allocated);
    EXPECT(b.allocated == a.allocated && b.live == a.live, "T7: pieces were imported during the prompt (%llu allocated after, %llu before)", (unsigned long long)b.allocated, (unsigned long long)a.allocated);
    model_free(m);
    gguf *g2 = gguf_open(path);
    model_params p2 = {.n_ctx = 1536, .n_ubatch = 1100, .expert_cache_bytes = (size_t)6144 << 20, .n_threads = 8, .mtp = 0, .draft_max = 0, .draft_model = nullptr, .gpu = 1, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
    model *m2 = model_load(path, g2, &p2);
    model_set_tick(m2, [](void *) {}, nullptr);
    const expert_pieces c = model_cache_pieces(m2);
    printf("T7 with a governor tick after load: %d live, %llu allocated\n", c.live, (unsigned long long)c.allocated);
    EXPECT(c.live == 0 && c.allocated == 0, "T7: a model with a governor tick has %d pieces live before its first decode", c.live);
    model_free(m2);
}

// ---- T11 (Y5c) the exact slot counts per cache at each creation budget; T12 layer 0's reads are queued before the first wait ----
// Slots of the three caches (37 layers; layers 34 + 38; one layer) of create_caches for the creation budget in MiB (main.c passes --cache-mib, or
// --mem-target-gib x 1024 with the governor). With SLUICE_FULL_SMALL_CACHE=0 (= HEAD's split) and on the round-1 base the counts are:
//   600: 388/257/256   2048: 1325/257/256   4096: 2650/257/256   8192: 5301/286/256   10240: 6626/358/256   16384: 9472/512/256
// The boost (the 2-layer group gets all of its layers' slots when that fits in 1/8 of the budget and grows it) changes only 8192 and 10240:
//   8192: 5035/512/256   10240: 6444/512/256   (16384: HEAD already holds 512 for the 2-layer group, no boost). Any other budget that changes is a failure (mutation MD: budget / 8 -> budget / 2).
struct splitcase { size_t mib; int slots[3]; };
static const splitcase split_cases[] = {
    {600, {388, 257, 256}}, {2048, {1325, 257, 256}}, {4096, {2650, 257, 256}}, {8192, {5035, 512, 256}}, {10240, {6444, 512, 256}}, {16384, {9472, 512, 256}},
};
static void t11_t12_second_cache(const char *path) {
    for (const splitcase &sc : split_cases) {
        gguf *g = gguf_open(path);
        model_params p = {.n_ctx = 1536, .n_ubatch = 1100, .expert_cache_bytes = sc.mib << 20, .n_threads = 8, .mtp = 0, .draft_max = 0, .draft_model = nullptr, .gpu = 1, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
        model *m = model_load(path, g, &p);
        const int E = m->n_expert;
        EXPECT(m->n_caches == 3, "T11: expected three caches (%d)", m->n_caches);
        std::vector<int> nl(m->n_caches, 0), slots(m->n_caches, 0);
        for (int ic = 0; ic < m->n_caches && ic < 3; ic++) {
            for (int il = 0; il < m->n_layer; il++) nl[ic] += m->layer_cache[il] == ic;
            slots[ic] = ec_stats(m->caches[ic]).slots;
            printf("T11 %zu MiB: cache %d has %d layers, %d slots (expected %d; %d experts a layer)\n", sc.mib, ic, nl[ic], slots[ic], sc.slots[ic], E);
            EXPECT(slots[ic] == sc.slots[ic], "T11: at %zu MiB cache %d has %d slots, expected %d", sc.mib, ic, slots[ic], sc.slots[ic]);
        }
        if (sc.mib == 8192) {
            std::vector<int> toks(1100);
            unsigned seed = 5;
            const int nv = model_n_vocab(m);
            for (int i = 0; i < 1100; i++) toks[i] = (int)(rand_r(&seed) % (unsigned)(nv - 1000)) + 500;
            model_decode_rows(m, toks.data(), 1100, 1, 0);
            EXPECT(gpu_sycl_layer0_prefetch_first(m), "T12: layer 0's reads were not queued before the CPU's first wait for the GPU");
            std::vector<uint64_t> miss0(m->n_caches);
            for (int ic = 0; ic < m->n_caches; ic++) miss0[ic] = ec_stats(m->caches[ic]).misses;
            model_reset(m);
            model_decode_rows(m, toks.data(), 1100, 1, 0);
            for (int ic = 0; ic < m->n_caches; ic++) {
                const uint64_t d = ec_stats(m->caches[ic]).misses - miss0[ic];
                printf("T11 second pass: cache %d (%d layers) %llu misses\n", ic, nl[ic], (unsigned long long)d);
                if (nl[ic] <= 2) EXPECT(d == 0, "T11: the second pass of a 1,100-token prompt read %llu experts into cache %d again", (unsigned long long)d, ic);
            }
        }
        model_free(m);
    }
}

int main(int argc, char **argv) {
    if (argc != 2) die("usage: test_sycl_gpu model.gguf");
    if (!sy_available()) { printf("no Level Zero GPU (%s): skipped (ctest gpu_present fails on a machine that should have the GPU)\n", sy_error()); return 77; }
    if (getenv("SYCL_GPU_ONLY_T16")) { // Y5f mutations: only the planar slots
        t16_planar_slots(argv[1]);
        printf(failures ? "test_sycl_gpu (T16 only): %d FAILED\n" : "test_sycl_gpu (T16 only): PASS\n", failures);
        return failures ? 1 : 0;
    }
    if (getenv("SYCL_GPU_ONLY_T14")) { // tuning: only T14
        t14_mtp_verify(argv[1]);
        t15_no_import_during_generation(argv[1]);
        printf(failures ? "test_sycl_gpu (T14 only): %d FAILED\n" : "test_sycl_gpu (T14 only): PASS\n", failures);
        return failures ? 1 : 0;
    }
    // T9: the ordering key
    EXPECT(sk_order_key(5, 1) > sk_order_key(4, 1000000), "T9: a larger persistent count must outrank any session heat");
    EXPECT(sk_order_key(3, 10) > sk_order_key(3, 2), "T9: equal counts: the larger session heat must rank first");
    EXPECT(sk_order_key(0, 7) > sk_order_key(0, 6) && sk_order_key(1, 0) > sk_order_key(0, UINT32_MAX), "T9: heat orders experts without counts; one count outranks the largest heat");
    EXPECT(sk_order_key(2, 9) == sk_order_key(2, 9) && sk_order_key(2, 9) != sk_order_key(2, 8) && sk_order_key(2, 9) != sk_order_key(3, 9), "T9: the key must differ with either part");
    std::vector<std::vector<float>> cpu, gpu;
    int nv;
    {
        gguf *g = gguf_open(argv[1]);
        model_params p = {.n_ctx = 256, .n_ubatch = 64, .expert_cache_bytes = (size_t)1536 << 20, .n_threads = 8, .mtp = 0, .draft_max = 0, .draft_model = nullptr, .gpu = 0, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
        model *m = model_load(argv[1], g, &p);
        nv = model_n_vocab(m);
        cpu = run_sequence(m, nv);
        model_free(m);
    }
    {
        gguf *g = gguf_open(argv[1]);
        model_params p = {.n_ctx = 4096, .n_ubatch = 1024, .expert_cache_bytes = (size_t)6144 << 20, .n_threads = 8, .mtp = 0, .draft_max = 0, .draft_model = nullptr, .gpu = 1, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
        model *m = model_load(argv[1], g, &p);
        EXPECT(m->gpu != NULL, "the model has no GPU backend (the SYCL forward pass is not active)");
        if (!m->gpu) return 1;
        gpu = run_sequence(m, nv);
        // T1: logits against the CPU's
        for (size_t i = 0; i < cpu.size(); i++) {
            float gap_c, gap_g;
            const double c = cosine(cpu[i].data(), gpu[i].data(), nv);
            const int tc = top(cpu[i].data(), nv, &gap_c), tg = top(gpu[i].data(), nv, &gap_g);
            printf("T1 output %zu: cosine %.6f, top token %d (CPU) %d (GPU), CPU top-2 gap %.3f\n", i, c, tc, tg, (double)gap_c);
            EXPECT(c > 0.99, "output %zu: cosine %.6f against the CPU", i, c);
            EXPECT(tc == tg || gap_c < 1.0f, "output %zu: top token %d against the CPU's %d (gap %.3f)", i, tg, tc, (double)gap_c);
        }
        // T2: rollback on a GPU model
        {
            model_reset(m);
            const int t[5] = {1000, 2000, 3000, 4000, 5000};
            std::vector<float> direct(nv), got(nv);
            model_decode(m, t, 4, direct.data());
            model_reset(m);
            model_decode(m, t, 1, got.data());
            model_decode_rows(m, t + 1, 3, 3, 2); // n_keep > 0: runs on the GPU (Y5e)
            EXPECT(model_n_past(m) == 4, "n_past after the kept decode is %d", model_n_past(m));
            EXPECT(m->gpu_logits == 3, "a decode with n_keep > 0 did not run on the GPU (gpu_logits %d)", m->gpu_logits);
            model_rollback(m, 2);
            EXPECT(model_n_past(m) == 2, "n_past after the rollback is %d", model_n_past(m));
            model_decode(m, t + 2, 2, got.data());
            float gap;
            const double c = cosine(direct.data(), got.data(), nv);
            const int td = top(direct.data(), nv, &gap), tg = top(got.data(), nv, &gap);
            printf("T2 rollback 2 of 3, decode again: cosine %.6f, top %d / %d\n", c, td, tg);
            EXPECT(c > 0.99 && td == tg, "rolled-back decode differs from the direct one (cosine %.6f)", c);
            model_reset(m);
        }
        // T13 (Y5d): the few-member expert kernel against the joint_matrix kernels (before T3, whose tick context is a dead stack frame afterwards)
        t13_few_member_experts(m, nv);
        // T3: a shrink asked for inside a GPU decode (the governor's tick) is applied, and its pieces freed, when the decode returns (E5.5)
        {
            struct Tick { model *m; size_t budget; int shrunk, ticks_after, bad_ticks, pending_at_shrink; uint64_t freed_at_shrink; } tc = {};
            tc.m = m;
            size_t lo, hi;
            model_cache_limits(m, &lo, &hi);
            tc.budget = lo;
            int toks[32];
            for (int i = 0; i < 32; i++) toks[i] = 2000 + 37 * i;
            model_decode_rows(m, toks, 32, 1, 0);
            const expert_pieces p0 = model_cache_pieces(m);
            EXPECT(p0.shared && p0.live > 10 && p0.pending == 0, "the first decode filled the cache with pieces (%d live, %d pending)", p0.live, p0.pending);
            auto tick = [](void *ctx) {
                Tick *t = (Tick *)ctx;
                if (!t->shrunk) {
                    model_set_cache_budget(t->m, t->budget);
                    t->shrunk = 1;
                    const expert_pieces q = model_cache_pieces(t->m);
                    t->pending_at_shrink = q.pending;
                    t->freed_at_shrink = q.freed;
                    return;
                }
                const expert_pieces q = model_cache_pieces(t->m);
                t->ticks_after++;
                if (q.pending != 0 || q.freed != t->freed_at_shrink) t->bad_ticks++; // E5.5: nothing is emptied or freed inside the forward
            };
            model_set_tick(m, tick, &tc);
            model_decode_rows(m, toks, 32, 1, 0);
            const expert_pieces p1 = model_cache_pieces(m);
            printf("T3 shrink inside the GPU decode: %d pending at the shrink, %d later ticks (%d with a free or nothing pending); after: %d live, %d pending, freed %llu -> %llu\n",
                   tc.pending_at_shrink, tc.ticks_after, tc.bad_ticks, p1.live, p1.pending, (unsigned long long)tc.freed_at_shrink, (unsigned long long)p1.freed);
            EXPECT(tc.shrunk && tc.pending_at_shrink == 0, "the shrink asked for inside the decode emptied a piece (it must wait for the end of the decode)");
            EXPECT(tc.ticks_after > 10 && tc.bad_ticks == 0, "a piece was emptied or freed during the GPU decode");
            EXPECT(p1.pending == 0 && p1.freed > tc.freed_at_shrink, "the decode did not apply the deferred shrink and free the emptied pieces when it returned");
        }
        // T4: invariance below 64 rows
        t4_invariance(m, "short context", 5);
        t4_invariance(m, "context 3000", 3000);
        model_free(m);
    }
    t16_planar_slots(argv[1]);
    t14_mtp_verify(argv[1]);
    t15_no_import_during_generation(argv[1]);
    t7_fixed_cache(argv[1]);
    t10_keys(argv[1]);
    t11_t12_second_cache(argv[1]);
    // T5 / T6
    {
        const BigRun a = big_run(argv[1], nullptr, 0), d = big_run(argv[1], "drain", 0), t = big_run(argv[1], nullptr, 1);
        const bool eq_ad = a.rows.size() == d.rows.size() && !memcmp(a.rows.data(), d.rows.data(), a.rows.size() * 4);
        const bool eq_at = a.rows.size() == t.rows.size() && !memcmp(a.rows.data(), t.rows.data(), a.rows.size() * 4);
        printf("T5 routing-only wait against drain: rows bit-identical %d (%zu floats)\n", (int)eq_ad, a.rows.size());
        EXPECT(eq_ad, "T5: the routing-only wait and the full drain give different rows");
        printf("T6 prefetched experts: no tick %llu, with a tick %llu; rows with the tick equal %d\n", (unsigned long long)a.prefetched, (unsigned long long)t.prefetched, (int)eq_at);
        EXPECT(a.prefetched > 0, "T6: a 1,100-token GPU decode without a tick prefetched nothing (the check would be vacuous)");
        EXPECT(t.prefetched > 0, "T6: a GPU decode with a tick installed prefetched %llu experts (the governor must not turn the read-ahead off)", (unsigned long long)t.prefetched);
        EXPECT(eq_at, "T6: prefetch changed the rows");
    }
    // T8: non-blocking prefetch against the old blocking behaviour
    {
        setenv("SLUICE_PREFETCH_BLOCKING", "1", 1);
        const BigRun blk = big_run(argv[1], nullptr, 0, 1);
        unsetenv("SLUICE_PREFETCH_BLOCKING");
        setenv("SLUICE_PREFETCH_AHEAD", "1", 1);
        const BigRun a1 = big_run(argv[1], nullptr, 0, 1);
        setenv("SLUICE_PREFETCH_AHEAD", "4", 1);
        const BigRun a4 = big_run(argv[1], nullptr, 0, 1);
        unsetenv("SLUICE_PREFETCH_AHEAD");
        const BigRun def = big_run(argv[1], nullptr, 0, 1);
        const bool e1 = blk.rows.size() == a1.rows.size() && !memcmp(blk.rows.data(), a1.rows.data(), blk.rows.size() * 4);
        const bool e4 = blk.rows.size() == a4.rows.size() && !memcmp(blk.rows.data(), a4.rows.data(), blk.rows.size() * 4);
        const bool ed = blk.rows.size() == def.rows.size() && !memcmp(blk.rows.data(), def.rows.data(), blk.rows.size() * 4);
        printf("T8 rows bit-identical to the blocking prefetch: one ahead %d, four ahead %d, default %d (%zu floats)\n", (int)e1, (int)e4, (int)ed, blk.rows.size());
        printf("T8 warm 1,100-token pass, reads / decoding thread waited: blocking %.3f / %.3f s, one ahead %.3f / %.3f s, four ahead %.3f / %.3f s, default %.3f / %.3f s\n",
               blk.pf_seconds, blk.pf_wait, a1.pf_seconds, a1.pf_wait, a4.pf_seconds, a4.pf_wait, def.pf_seconds, def.pf_wait);
        EXPECT(e1 && e4 && ed, "T8: non-blocking prefetch changed the rows");
        EXPECT(blk.pf_seconds > 0.05, "T8: the warm pass read nothing ahead (the check would be vacuous)");
        EXPECT(blk.pf_wait >= 0.9 * blk.pf_seconds, "T8: the blocking switch did not block (waited %.3f of %.3f s)", blk.pf_wait, blk.pf_seconds);
        EXPECT(def.pf_wait < 0.9 * def.pf_seconds, "T8: the decoding thread waited %.3f s of %.3f s of reads: no overlap with the GPU", def.pf_wait, def.pf_seconds);
    }
    printf(failures ? "test_sycl_gpu: %d FAILED\n" : "test_sycl_gpu: PASS\n", failures);
    return failures ? 1 : 0;
}
