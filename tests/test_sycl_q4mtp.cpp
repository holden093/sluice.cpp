// Q4.9f-c-draft: qwen4exp's MTP head on the GPU backend (src/sycl/gpu_q4_mtp.inc), functionally, on the OpenCL CPU device (tests/sycl_cpu_dev_gpu.cpp stands in for src/sycl/sycl_mem.cpp: sy_available() is
// 1, so sluice's own GPU backend is created and runs its kernels on that device), against the CPU head (model_q4_mtp_forward) on the tiny Qwen4 (Q4T). One process holds two models of the same file: A on the CPU,
// B on the GPU backend; the CPU side needs AVX-VNNI-INT8 (carl runs the whole process under Intel SDE: sde64 -lnl -- test_sycl_q4mtp ...).
//   test_sycl_q4mtp MODEL.gguf IDS_FILE [ROUNDS [SEED]]
// The trunk of A decodes the prompt and continues greedily for 60 tokens; its hidden rows (the four residual streams before the head mixer) are the head's inputs, the same for both heads. Each round resets both
// heads and runs a contiguous stretch of those (token, h) pairs through both heads in batches of 1 to 3 tokens (the few-member expert kernel; a batch with more members of an expert takes the joint_matrix kernel) (a pass with the logits on its last row when the batch is the stretch's end or at random). Checks:
//   stage rule (identical inputs, max difference / max value <= 1e-5), the GPU head's taps against the CPU's operators on the same inputs: eh_proj (mtp_eh), the head mixer (mtp_head_h), output.weight (mtp_logits,
//     the whole vocabulary or the rows of the reduced one);
//   the head layer (mtp_layer) and the head's h_out and logits end to end: deviations reported (the layer is a chain of quantized stages; the greedy rule below is what drafting needs);
//   greedy: the GPU head's argmax equals the CPU head's argmax over the same tokens (the reduced vocabulary: over its subset), except where the CPU's top-2 gap is under 1e-3 of the largest logit (counted and listed).
// With SLUICE_Q4_MTP_VOCAB set it also checks the reduced vocabulary's state: nothing of an earlier round after a draft reset, two GPU backends independent, and nothing of another conversation after a checkpoint load
// or a cache fill.
// What it cannot see: the matrix-engine kernels (batches of 64 or more members: the head takes at most 3 tokens here), the GPU's own memory (imports), and contexts beyond the tiny model's 35 dense cells
// (every round starts at position 0). Exit 0 when every check passes; 77 when no OpenCL CPU device is usable.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "gguf.h"
#include "gpu.h"
#include "model.h"
#include "model_impl.h"
#include "util.h"
}
#include "sycl/gpu_sycl_test.h"

static unsigned long long rng_state = 88172645463325252ull;
static uint32_t rnd() { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return (uint32_t)(rng_state >> 16); }
static int rnd_in(int lo, int hi) { return lo + (int)(rnd() % (uint32_t)(hi - lo + 1)); }

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static double rel_diff(const float *a, const float *b, size_t n) {
    double mx = 0, d = 0;
    for (size_t i = 0; i < n; i++) {
        mx = std::max(mx, (double)fabsf(a[i]));
        d = std::max(d, (double)fabsf(a[i] - b[i]));
    }
    return mx > 0 ? d / mx : d;
}

struct Taps {
    std::vector<float> eh, layer, head_h, logits;
    int n_eh = 0, calls = 0;
};
static void tap_fn(void *ctx, const char *name, int, float *data, int n, int width) {
    Taps *t = (Taps *)ctx;
    const std::vector<float> v(data, data + (size_t)n * (size_t)width);
    if (!strcmp(name, "mtp_eh")) { t->eh = v; t->calls++; }
    else if (!strcmp(name, "mtp_layer")) t->layer = v;
    else if (!strcmp(name, "mtp_head_h")) t->head_h = v;
    else if (!strcmp(name, "mtp_logits")) t->logits = v;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: test_sycl_q4mtp MODEL IDS_FILE [ROUNDS [SEED]]\n"); return 2; }
    const int rounds = argc > 3 ? atoi(argv[3]) : 12;
    if (argc > 4) rng_state ^= (unsigned long long)atoll(argv[4]) * 0x9e3779b97f4a7c15ull;
    setenv("SLUICE_Q4_MTP_GPU", "1", 1);
    const int maxn = getenv("SLUICE_TEST_Q4MTP_MAXN") ? std::max(1, std::min(16, atoi(getenv("SLUICE_TEST_Q4MTP_MAXN")))) : 3; // 3: the few-member expert kernel of the OpenCL CPU device; the GPU takes more
    int ids[512], n_ids = 0;
    FILE *f = fopen(argv[2], "r");
    if (!f) die("open %s", argv[2]);
    while (n_ids < 512 && fscanf(f, "%d", &ids[n_ids]) == 1) n_ids++;
    fclose(f);

    gguf *ga = gguf_open(argv[1]), *gb = gguf_open(argv[1]);
    model_params pa = {.n_ctx = 256, .n_ubatch = 16, .expert_cache_bytes = (size_t)256 << 20, .n_threads = 4, .mtp = 1, .draft_max = 0, .draft_model = nullptr, .gpu = 0, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
    model *A = model_load(argv[1], ga, &pa);
    model_params pb = pa;
    pb.gpu = 1;
    model *B = model_load(argv[1], gb, &pb);
    if (!B->gpu) { printf("no Level Zero GPU (the GPU backend was not created): skipped\n"); return 77; }
    const int V = model_n_vocab(A), D = A->n_embd, hc = A->hc;
    const size_t row = (size_t)hc * (size_t)D;
    printf("test_sycl_q4mtp: %d rounds, vocabulary %d, hc %d, D %d, MTP layer %d, resident experts %.1f MiB\n", rounds, V, hc, D, A->head,
           (double)(A->layers[A->head].mem_bytes[0] + A->layers[A->head].mem_bytes[1] + A->layers[A->head].mem_bytes[2]) / 1048576.0);

    // the trunk's tokens and hidden rows (A on the CPU): the prompt, then 60 greedy tokens
    std::vector<int> toks(ids, ids + std::min(n_ids, 44));
    std::vector<float> H; // [pos][hc * D]
    std::vector<float> lg((size_t)V);
    {
        int pos = 0;
        while (pos < (int)toks.size()) {
            const int n = std::min(8, (int)toks.size() - pos);
            model_decode_rows(A, toks.data() + pos, n, n, 0);
            for (int r = 0; r < n; r++) H.insert(H.end(), model_row_h(A, r), model_row_h(A, r) + row);
            model_row_logits(A, n - 1, lg.data());
            pos += n;
        }
        for (int i = 0; i < 60; i++) {
            const int next = (int)(std::max_element(lg.begin(), lg.end()) - lg.begin());
            toks.push_back(next);
            model_decode_rows(A, &toks.back(), 1, 1, 0);
            H.insert(H.end(), model_row_h(A, 0), model_row_h(A, 0) + row);
            model_row_logits(A, 0, lg.data());
        }
    }
    const int T = (int)toks.size();
    printf("trunk: %d positions\n", T);

    // The reduced vocabulary's state is per model and per sequence (src/sycl/mtp_vocab.h): a second GPU backend (C) of the same file must not touch B's, and a draft reset between two rounds must leave nothing of the
    // previous round in the subset. Checked below when SLUICE_Q4_MTP_VOCAB is set.
    model *C = nullptr;
    gguf *gc = nullptr;
    if (getenv("SLUICE_Q4_MTP_VOCAB")) {
        gc = gguf_open(argv[1]);
        C = model_load(argv[1], gc, &pb);
    }
    std::vector<int> round_tokens; // the tokens the head of B has embedded in this round (the session)
    Taps taps;
    gpu_sycl_q4_mtp_tap(tap_fn, &taps);
    double worst_eh = 0, worst_head = 0, worst_logits = 0, worst_layer = 0, worst_h = 0, worst_lg = 0;
    long passes = 0, tokens_run = 0, logit_passes = 0, argmax_equal = 0, argmax_near_tie = 0, argmax_bad = 0, subset_checked = 0, rebuilds = 0;
    std::vector<int> last_subset;
    std::vector<float> concat, ehc, cpu_h, gpu_h, cpu_lg((size_t)V), gpu_lg((size_t)V), mixed((size_t)D), out_cpu((size_t)V), emb;
    for (int round = 0; round < rounds; round++) {
        A->draft->reset(A);
        B->draft->reset(B);
        round_tokens.clear();
        const int len = rnd_in(8, 34), t0 = rnd_in(0, T - 1 - len - 1);
        int done = 0;
        while (done < len) {
            const int n = std::min(rnd_in(1, maxn), len - done);
            const bool want = done + n == len || (rnd() % 3 == 0);
            const int *tk = toks.data() + t0 + done + 1; // the token that follows position t0 + done + i
            const float *hin = H.data() + (size_t)(t0 + done) * row;
            cpu_h.assign((size_t)n * row, 0);
            gpu_h.assign((size_t)n * row, 0);
            taps.calls = 0;
            taps.eh.clear(); taps.layer.clear(); taps.head_h.clear(); taps.logits.clear();
            round_tokens.insert(round_tokens.end(), tk, tk + n);
            model_q4_mtp_forward(A, tk, hin, n, cpu_h.data(), want ? cpu_lg.data() : nullptr);
            model_q4_mtp_forward(B, tk, hin, n, gpu_h.data(), want ? gpu_lg.data() : nullptr);
            CHECK(taps.calls == 1, "round %d pass at %d: the head did not run on the GPU backend (%d taps)", round, done, taps.calls);
            if (taps.calls != 1) return 1;
            CHECK(A->mtp_past == B->mtp_past, "positions %d and %d", A->mtp_past, B->mtp_past);
            passes++;
            tokens_run += n;
            // stage 1, eh_proj on identical inputs
            emb.assign((size_t)n * row, 0);
            model_q4_embed_rows(A, tk, n, emb.data());
            concat.assign((size_t)n * row * 2, 0);
            std::vector<float> en((size_t)D);
            for (int t = 0; t < n; t++) {
                model_rms_norm_mul(D, en.data(), emb.data() + (size_t)t * row, A->enorm, A->rms_eps);
                for (int s = 0; s < hc; s++) {
                    float *r = concat.data() + ((size_t)t * (size_t)hc + (size_t)s) * (size_t)D * 2;
                    memcpy(r, en.data(), (size_t)D * 4);
                    model_rms_norm_mul(D, r + D, hin + ((size_t)t * (size_t)hc + (size_t)s) * (size_t)D, A->hnorm + (size_t)s * (size_t)D, A->rms_eps);
                }
            }
            ehc.assign((size_t)n * row, 0);
            A->arena_used = 0;
            model_mat_mul(A, &A->eh_proj, concat.data(), n * hc, ehc.data());
            CHECK(taps.eh.size() == ehc.size(), "mtp_eh has %zu values, expected %zu", taps.eh.size(), ehc.size());
            const double d_eh = rel_diff(ehc.data(), taps.eh.data(), ehc.size());
            worst_eh = std::max(worst_eh, d_eh);
            CHECK(d_eh <= 1e-5, "round %d pass at %d (n %d): eh_proj %.3e > 1e-5", round, done, n, d_eh);
            worst_layer = std::max(worst_layer, rel_diff(cpu_h.data(), taps.layer.data(), cpu_h.size())); // reported: the GPU layer's output against the CPU head's, end to end
            const double d_h = rel_diff(cpu_h.data(), gpu_h.data(), cpu_h.size());
            worst_h = std::max(worst_h, d_h);
            if (want) {
                logit_passes++;
                // stage 2, the head mixer and output.weight on the GPU's own inputs
                A->arena_used = 0;
                model_q4_hc_mix(A, -1, taps.layer.data() + (size_t)(n - 1) * row, 1, A->mtp_hc_norm, &A->mtp_hc_down, &A->mtp_hc_up, 0, mixed.data(), nullptr, nullptr, nullptr);
                const double d_hh = rel_diff(mixed.data(), taps.head_h.data(), (size_t)D);
                worst_head = std::max(worst_head, d_hh);
                CHECK(d_hh <= 1e-5, "round %d pass at %d: head mixer %.3e > 1e-5", round, done, d_hh);
                A->arena_used = 0;
                model_mat_mul(A, &A->output, taps.head_h.data(), 1, out_cpu.data());
                std::vector<int> sub((size_t)V);
                const int K = gpu_sycl_q4_mtp_subset(B, sub.data(), V);
                sub.resize((size_t)K);
                if (K > 0) {
                    if (sub != last_subset) { rebuilds++; last_subset = sub; }
                    // the session boundary: with K = 256 of 1,024 the zero-count tokens fill the subset from id 0 up (the ids below 300 here); a token above that is in it only through a count, and the counts of
                    // this round hold this round's tokens only
                    for (int id : sub)
                        if (id >= 300) CHECK(std::find(round_tokens.begin(), round_tokens.end(), id) != round_tokens.end(), "round %d pass at %d: token %d of the subset was not seen in this round (a count of an earlier session?)", round, done, id);
                    CHECK((int)taps.logits.size() == K, "mtp_logits has %zu values for a subset of %d", taps.logits.size(), K);
                    double mx = 0, d = 0;
                    for (int i = 0; i < K; i++) mx = std::max(mx, (double)fabsf(out_cpu[(size_t)sub[(size_t)i]]));
                    for (int i = 0; i < K; i++) d = std::max(d, (double)fabsf(out_cpu[(size_t)sub[(size_t)i]] - taps.logits[(size_t)i]));
                    const double d_l = mx > 0 ? d / mx : d;
                    worst_logits = std::max(worst_logits, d_l);
                    CHECK(d_l <= 1e-5, "round %d pass at %d: output rows of the subset %.3e > 1e-5", round, done, d_l);
                    // the drafted token: the argmax over the subset of the CPU head's logits
                    int best = sub[0], bgpu = -1;
                    float vb = -INFINITY, v2 = -INFINITY;
                    for (int id : sub) {
                        const float v = cpu_lg[(size_t)id];
                        if (v > vb) { v2 = vb; vb = v; best = id; } else if (v > v2) v2 = v;
                    }
                    float vg = -INFINITY;
                    for (int i = 0; i < V; i++) if (gpu_lg[(size_t)i] > vg) { vg = gpu_lg[(size_t)i]; bgpu = i; }
                    for (int i = 0; i < V; i++)
                        if (!std::binary_search(sub.begin(), sub.end(), i)) CHECK(gpu_lg[(size_t)i] == -INFINITY, "token %d outside the subset has logit %g", i, gpu_lg[(size_t)i]);
                    subset_checked++;
                    const double gap = (vb - v2) / std::max(1e-30f, std::max(fabsf(vb), fabsf(v2)));
                    if (best == bgpu) argmax_equal++;
                    else if (gap <= 1e-3) { argmax_near_tie++; printf("  near tie (subset): round %d pass %d: CPU %d GPU %d gap %.2e\n", round, done, best, bgpu, gap); }
                    else { argmax_bad++; CHECK(false, "round %d pass at %d: the drafted token %d, the CPU head's argmax over the subset is %d (gap %.2e)", round, done, bgpu, best, gap); }
                } else {
                    CHECK((int)taps.logits.size() == V, "mtp_logits has %zu values", taps.logits.size());
                    const double d_l = rel_diff(out_cpu.data(), taps.logits.data(), (size_t)V);
                    worst_logits = std::max(worst_logits, d_l);
                    CHECK(d_l <= 1e-5, "round %d pass at %d: output.weight %.3e > 1e-5", round, done, d_l);
                    const int a = (int)(std::max_element(cpu_lg.begin(), cpu_lg.end()) - cpu_lg.begin()), b = (int)(std::max_element(gpu_lg.begin(), gpu_lg.end()) - gpu_lg.begin());
                    float v1 = -INFINITY, v2 = -INFINITY;
                    for (float v : cpu_lg) { if (v > v1) { v2 = v1; v1 = v; } else if (v > v2) v2 = v; }
                    const double gap = (v1 - v2) / std::max(1e-30f, std::max(fabsf(v1), fabsf(v2)));
                    if (a == b) argmax_equal++;
                    else if (gap <= 1e-3) { argmax_near_tie++; printf("  near tie: round %d pass %d: CPU %d GPU %d gap %.2e\n", round, done, a, b, gap); }
                    else { argmax_bad++; CHECK(false, "round %d pass at %d: the drafted token %d, the CPU head's is %d (gap %.2e)", round, done, b, a, gap); }
                }
                worst_lg = std::max(worst_lg, rel_diff(cpu_lg.data(), gpu_lg.data(), (size_t)V) * (K > 0 ? 0.0 : 1.0));
            }
            done += n;
        }
    }
    if (C) {
        // independence: C (another GPU backend, same file) has built nothing; B's subset is untouched by a pass on C with other tokens; C's own subset holds C's tokens
        std::vector<int> sb((size_t)V), sc((size_t)V);
        const int kb0 = gpu_sycl_q4_mtp_subset(B, sb.data(), V);
        CHECK(gpu_sycl_q4_mtp_subset(C, sc.data(), V) == 0, "a model that has not drafted has a subset");
        std::vector<int> ctok(24);
        std::vector<float> hc_rows(row * 24, 0.0f);
        for (int i = 0; i < 24; i++) ctok[(size_t)i] = 700 + (i % 5) * 3;
        std::vector<float> ch(row * 24), cl((size_t)V);
        C->draft->reset(C);
        const float *h0 = H.data();
        for (int i = 0; i < 24; i++) memcpy(hc_rows.data() + (size_t)i * row, h0 + (size_t)i * row, row * 4);
        for (int i = 0; i < 24; i += 3) model_q4_mtp_forward(C, ctok.data() + i, hc_rows.data() + (size_t)i * row, 3, ch.data(), cl.data());
        std::vector<int> sb2((size_t)V), sc2((size_t)V);
        const int kb1 = gpu_sycl_q4_mtp_subset(B, sb2.data(), V), kc = gpu_sycl_q4_mtp_subset(C, sc2.data(), V);
        sb.resize((size_t)kb0); sb2.resize((size_t)kb1); sc2.resize((size_t)kc);
        CHECK(kb0 > 0 && sb == sb2, "B's subset changed by a pass on another model (%d -> %d tokens)", kb0, kb1);
        bool has = kc > 0;
        for (int i = 0; i < 3; i++) has = has && std::binary_search(sc2.begin(), sc2.end(), 700 + i * 3); // the subset is rebuilt every 32 head tokens: it holds the first pass's tokens (700, 703, 706), the later ones wait for the next rebuild
        CHECK(has, "C's subset does not hold C's tokens (%d tokens)", kc);
        printf("two GPU backends of one file: B's subset (%d tokens) untouched by C's passes; C's subset (%d tokens) holds C's own tokens\n", kb1, kc);
        model_free(C);
    }
    if (getenv("SLUICE_Q4_MTP_VOCAB")) {
        // The restore paths at a head position above 0 (the pos0 == 0 rule does not fire): a checkpoint load (model_state_load -> the draft's state_load) and a cache fill (draft->fill). Passes over another
        // conversation's tokens (ids from 700) build the counts; after the restore the next pass (ids 900..902) must start a new count: nothing of the other conversation in the subset. Without the epoch bump
        // of that path the counts, and the old subset, would stay (the rows are rebuilt only every 32 head tokens).
        B->draft->reset(B);
        for (int i = 0; i < 6; i++) model_decode_rows(B, toks.data() + i, 1, 1, 0); // the trunk, on the GPU backend: the checkpoint is at position 6
        CHECK(model_n_past(B) == 6, "the trunk is at %d, expected 6", model_n_past(B));
        model_state *st = model_state_new(B);
        model_state_save(B, st);
        std::vector<float> rh(row * 8, 0.0f), rl((size_t)V);
        std::vector<int> sub((size_t)V);
        auto pass = [&](const int *tk, int n) { model_q4_mtp_forward(B, tk, H.data(), n, rh.data(), rl.data()); };
        auto foreign = [&]() { // the other conversation: 4 passes of 3 tokens from position 0
            B->draft->reset(B);
            for (int i = 0; i < 4; i++) {
                const int tk[3] = {700 + 3 * i, 701 + 3 * i, 702 + 3 * i};
                pass(tk, 3);
            }
            const int k = gpu_sycl_q4_mtp_subset(B, sub.data(), V);
            CHECK(k > 0 && std::binary_search(sub.begin(), sub.begin() + k, 700), "the other conversation's tokens are not in its subset (%d tokens)", k);
        };
        auto check_clean = [&](const char *what) {
            const int tk[3] = {900, 901, 902};
            CHECK(B->mtp_past == 6, "%s: the head is at %d, expected 6", what, B->mtp_past);
            pass(tk, 3);
            const int k = gpu_sycl_q4_mtp_subset(B, sub.data(), V);
            CHECK(k > 0, "%s: no subset", what);
            for (int i = 0; i < 3; i++) CHECK(std::binary_search(sub.begin(), sub.begin() + k, 900 + i), "%s: token %d of the new pass is not in the subset", what, 900 + i);
            int old = 0;
            for (int i = 0; i < k; i++) old += sub[(size_t)i] >= 700 && sub[(size_t)i] < 712;
            CHECK(old == 0, "%s: %d tokens of the other conversation are still in the subset", what, old);
        };
        foreign();
        CHECK(model_state_load(B, st) == 1, "the checkpoint does not load");
        check_clean("checkpoint load");
        foreign();
        B->draft->fill(B, 6);
        check_clean("cache fill");
        model_state_free(st);
        printf("restore paths: after a checkpoint load and after a cache fill at head position 6 the subset holds no token of the other conversation\n");
    }
    printf("passes %ld (%ld tokens), with logits %ld; per-stage deviation on identical inputs (limit 1e-5): eh_proj %.2e, head mixer %.2e, output matrix %.2e\n", passes, tokens_run, logit_passes, worst_eh, worst_head,
           worst_logits);
    printf("end to end (reported): head layer output %.2e, h_out %.2e, full logits %.2e\n", worst_layer, worst_h, worst_lg);
    printf("greedy: argmax equal %ld, near ties %ld (gap <= 1e-3), different %ld%s\n", argmax_equal, argmax_near_tie, argmax_bad, subset_checked ? " (reduced vocabulary: over its subset)" : "");
    if (subset_checked) printf("reduced vocabulary: %ld checked passes, %ld distinct subsets seen\n", subset_checked, rebuilds);
    // a bound for gross errors only (a wrong stream norm, KV slot or expert table), not a limit: the chain of quantized stages deviates by 1e-3 or less on the tiny model. SLUICE_TEST_Q4MTP_E2E sets it for
    // a real file: 5e-2, the absolute ceiling of the free runs of the layer rule (docs/dev/sycl-kernels.md), under the same precondition (every stage on identical inputs within 1e-5, above). Measured on
    // antirez's head (Q4.9f): up to 3.9e-2, and the CPU head alone moves 4.0e-2 when its input rows move by 1e-6 (quantization rounding and routing near ties)
    const double e2e = getenv("SLUICE_TEST_Q4MTP_E2E") ? atof(getenv("SLUICE_TEST_Q4MTP_E2E")) : 1e-2;
    CHECK(worst_layer <= e2e && worst_h <= e2e, "the head layer deviates by %.2e (h_out %.2e) from the CPU head (bound %.0e)", worst_layer, worst_h, e2e);
    CHECK(worst_lg <= 5e-2, "the head's logits deviate by %.2e from the CPU head's", worst_lg);
    printf(fails ? "q4mtp: FAIL (%d)\n" : "q4mtp: PASS\n", fails);
    return fails ? 1 : 0;
}
