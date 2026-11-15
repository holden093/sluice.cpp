// Y4: the SYCL GPU forward pass (src/sycl/gpu_sycl.cpp) on the real model, against the CPU path and through its handoff.
// Usage: test_sycl_gpu model.gguf   (exit 77: no SYCL GPU)
//  T1 batch and single-token decodes on the GPU model equal the CPU model's logits (cosine, top token), so every layer's KV, state,
//     routing, experts, combine and output rows are right: a mistake in any of them drops the cosine far below the CPU-vs-GPU noise.
//  T2 rollback: a decode with n_keep > 0 falls back to the CPU on a GPU model, and model_rollback then restores it.
//  T3 deferral: a tick that shrinks the cache inside a GPU decode frees no piece before the decode returns, and frees them all then.
//  T4 (Y4 round 2) invariance: for a batch of n < 64 tokens the output row of every token is bit-identical whether the tokens are decoded
//     as one batch, as n - 1 then 1, or as n single tokens, at a short context and at one past the attention split threshold.
//  T5 handoff: a multi-layer decode (a batch of 1,100 tokens and single tokens) with the default handoff (the CPU waits for part A up to the
//     routing, the shared expert is enqueued after the handoff) gives bit-identical rows to the same decode with ENGINE_SYCL_HANDOFF=drain (the
//     shared expert enqueued before the wait). A wait that does not cover the routing kernel makes the CPU read stale ids, deterministically.
//  T7 (Y4 round 3) fixed cache: a model loaded with fixed_cache has every piece of its slot limit live when model_load returns and allocates none during a
//     1,100-token prompt; a model with a governor tick (not fixed) has none before its first decode.
//  T8 (Y5a) non-blocking prefetch: the rows of a 1,100-token decode (twice, the second one warm) are bit-identical with ENGINE_PREFETCH_BLOCKING=1 (every
//     prefetch waits for its reads), with the reads one layer ahead and with several layers ahead; and in the warm decode the decoding thread waits
//     for less time than the reads took (they ran during GPU work).
//  T9 (Y5b) ordering key helper: sk_order_key ranks the persistent count first and breaks ties by the session heat (a heat-only or counts-only
//     helper fails). It does not show that the engine uses it; T10 does.
//  T10 (Y5b round 2, third group round 3) the keys the engine holds: with nonzero persistent expert counts preloaded, after a 1,100-token pass of
//     random tokens and a second 1,024-token pass over few distinct tokens, every key of every (layer, expert) equals sk_order_key(counts, heat),
//     in three groups: (1) experts routed in the last pass (written by the per-layer handoff); (2) experts with heat from the first pass and not
//     routed in the last (written by the rebuild at the start of the pass); (3) experts never routed this session, heat 0 (the rebuild is the
//     only writer: key = counts << 32, nonzero). A call site that builds a heat-only or counts-only key, or a missing rebuild, fails on its group.
//  T6 prefetch: a decode of 1,100 tokens prefetches with no tick installed and not at all with a tick (the governor on).
#define _GNU_SOURCE
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <vector>

extern "C" {
#include "gguf.h"
#include "model_impl.h"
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

// ---- T5 / T6 ----
struct BigRun { std::vector<float> rows; uint64_t prefetched; double pf_seconds, pf_wait; };
static BigRun big_run(const char *path, const char *handoff, int with_tick, int second_pass = 0) {
    if (handoff) setenv("ENGINE_SYCL_HANDOFF", handoff, 1); else unsetenv("ENGINE_SYCL_HANDOFF");
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 1536, .n_ubatch = 1100, .expert_cache_bytes = (size_t)6144 << 20, .n_threads = 8, .mtp = 0, .gpu = 1};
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

// ---- T10: the keys the engine built ----
static void t10_keys(const char *path) {
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 1536, .n_ubatch = 1100, .expert_cache_bytes = (size_t)6144 << 20, .n_threads = 8, .mtp = 0, .gpu = 1};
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
    model_params p = {.n_ctx = 1536, .n_ubatch = 1100, .expert_cache_bytes = (size_t)6144 << 20, .n_threads = 8, .mtp = 0, .gpu = 1, .fixed_cache = 1};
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
    model_params p2 = {.n_ctx = 1536, .n_ubatch = 1100, .expert_cache_bytes = (size_t)6144 << 20, .n_threads = 8, .mtp = 0, .gpu = 1, .fixed_cache = 0};
    model *m2 = model_load(path, g2, &p2);
    model_set_tick(m2, [](void *) {}, nullptr);
    const expert_pieces c = model_cache_pieces(m2);
    printf("T7 with a governor tick after load: %d live, %llu allocated\n", c.live, (unsigned long long)c.allocated);
    EXPECT(c.live == 0 && c.allocated == 0, "T7: a model with a governor tick has %d pieces live before its first decode", c.live);
    model_free(m2);
}

int main(int argc, char **argv) {
    if (argc != 2) die("usage: test_sycl_gpu model.gguf");
    if (!sy_available()) { printf("no SYCL GPU: %s\n", sy_error()); return 77; }
    // T9: the ordering key
    EXPECT(sk_order_key(5, 1) > sk_order_key(4, 1000000), "T9: a larger persistent count must outrank any session heat");
    EXPECT(sk_order_key(3, 10) > sk_order_key(3, 2), "T9: equal counts: the larger session heat must rank first");
    EXPECT(sk_order_key(0, 7) > sk_order_key(0, 6) && sk_order_key(1, 0) > sk_order_key(0, UINT32_MAX), "T9: heat orders experts without counts; one count outranks the largest heat");
    EXPECT(sk_order_key(2, 9) == sk_order_key(2, 9) && sk_order_key(2, 9) != sk_order_key(2, 8) && sk_order_key(2, 9) != sk_order_key(3, 9), "T9: the key must differ with either part");
    std::vector<std::vector<float>> cpu, gpu;
    int nv;
    {
        gguf *g = gguf_open(argv[1]);
        model_params p = {.n_ctx = 256, .n_ubatch = 64, .expert_cache_bytes = (size_t)1536 << 20, .n_threads = 8, .mtp = 0, .gpu = 0};
        model *m = model_load(argv[1], g, &p);
        nv = model_n_vocab(m);
        cpu = run_sequence(m, nv);
        model_free(m);
    }
    {
        gguf *g = gguf_open(argv[1]);
        model_params p = {.n_ctx = 4096, .n_ubatch = 1024, .expert_cache_bytes = (size_t)6144 << 20, .n_threads = 8, .mtp = 0, .gpu = 1};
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
            model_decode_rows(m, t + 1, 3, 3, 2); // n_keep > 0: must run on the CPU
            EXPECT(model_n_past(m) == 4, "n_past after the kept decode is %d", model_n_past(m));
            EXPECT(m->gpu_logits == 0, "a decode with n_keep > 0 ran on the GPU (gpu_logits %d)", m->gpu_logits);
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
        // T3: a shrink inside a GPU decode frees nothing until the decode returns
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
                if (q.pending == 0 || q.freed != t->freed_at_shrink) t->bad_ticks++;
            };
            model_set_tick(m, tick, &tc);
            model_decode_rows(m, toks, 32, 1, 0);
            const expert_pieces p1 = model_cache_pieces(m);
            printf("T3 shrink inside the GPU decode: %d pending at the shrink, %d later ticks (%d with a free or nothing pending); after: %d live, %d pending, freed %llu -> %llu\n",
                   tc.pending_at_shrink, tc.ticks_after, tc.bad_ticks, p1.live, p1.pending, (unsigned long long)tc.freed_at_shrink, (unsigned long long)p1.freed);
            EXPECT(tc.shrunk && tc.pending_at_shrink > 0, "the shrink inside the decode emptied no piece");
            EXPECT(tc.ticks_after > 10 && tc.bad_ticks == 0, "a piece was freed (or none pending) during the GPU decode");
            EXPECT(p1.pending == 0 && p1.freed == tc.freed_at_shrink + (uint64_t)tc.pending_at_shrink, "the decode did not free the pending pieces when it returned");
        }
        // T4: invariance below 64 rows
        t4_invariance(m, "short context", 5);
        t4_invariance(m, "context 3000", 3000);
        model_free(m);
    }
    t7_fixed_cache(argv[1]);
    t10_keys(argv[1]);
    // T5 / T6
    {
        const BigRun a = big_run(argv[1], nullptr, 0), d = big_run(argv[1], "drain", 0), t = big_run(argv[1], nullptr, 1);
        const bool eq_ad = a.rows.size() == d.rows.size() && !memcmp(a.rows.data(), d.rows.data(), a.rows.size() * 4);
        const bool eq_at = a.rows.size() == t.rows.size() && !memcmp(a.rows.data(), t.rows.data(), a.rows.size() * 4);
        printf("T5 routing-only wait against drain: rows bit-identical %d (%zu floats)\n", (int)eq_ad, a.rows.size());
        EXPECT(eq_ad, "T5: the routing-only wait and the full drain give different rows");
        printf("T6 prefetched experts: no tick %llu, with a tick %llu; rows with the tick equal %d\n", (unsigned long long)a.prefetched, (unsigned long long)t.prefetched, (int)eq_at);
        EXPECT(a.prefetched > 0, "T6: a 1,100-token GPU decode without a tick prefetched nothing (the check would be vacuous)");
        EXPECT(t.prefetched == 0, "T6: a GPU decode with a tick installed prefetched %llu experts", (unsigned long long)t.prefetched);
        EXPECT(eq_at, "T6: prefetch changed the rows");
    }
    // T8: non-blocking prefetch against the old blocking behaviour
    {
        setenv("ENGINE_PREFETCH_BLOCKING", "1", 1);
        const BigRun blk = big_run(argv[1], nullptr, 0, 1);
        unsetenv("ENGINE_PREFETCH_BLOCKING");
        setenv("ENGINE_PREFETCH_AHEAD", "1", 1);
        const BigRun a1 = big_run(argv[1], nullptr, 0, 1);
        setenv("ENGINE_PREFETCH_AHEAD", "4", 1);
        const BigRun a4 = big_run(argv[1], nullptr, 0, 1);
        unsetenv("ENGINE_PREFETCH_AHEAD");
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
