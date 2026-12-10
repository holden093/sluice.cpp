// Q4.10b-a: where does the time of a Qwen4 decode on the GPU go? A test-only harness (no engine change) that drives the test hook gpu_sycl_q4_forward (the same code as the normal decode, q4_run).
// The existing switches (SLUICE_GPU_PROFILE, SLUICE_GPU_TIMING) are those of qwen35moe's decode and print nothing for qwen4exp (docs/roadmap/epic-evidence/Q4/10b-a/numbers.md).
//
//  Three passes over the same prompt and tokens, one after the other (the expert cache keeps its experts between them):
//  A untapped-cold: the 1,314-token prompt in batches of 512, then 64 greedy tokens one at a time; the wall time of the prompt and of every token, and the expert cache's I/O time (the first pass
//     fills the cache, so its misses are the engine's cold start).
//  C untapped-warm: the same again: the cache holds every expert of the 64 tokens (no misses), so the token time has no expert I/O in it.
//  B tapped (run between A and C): the same, with a few taps offered (the host waits for the GPU at each tap, so the stage before it is complete): the time between two taps is charged to the stage that ends
//  at the tap. The taps are the price: every tap is a wait for the GPU (the sum of the stages is the tapped token time, compared with pass C's, the untapped warm one, in the report). The categories:
//  The stages follow the engine's own calls (src/sycl/gpu_sycl.cpp; the line numbers are those of the Q4.10b-a tree):
//     hc mixer (q4_hc_mix, 554-566): sk_hc_norm, the down matvec (260 rows), sk_hc_split, the up matvec (8192 rows), sk_hc_gate_mix; the tap hc_mixed ends it. The head's mixer (256 rows) counts with
//        the attention-side mixer: 81 mixers a token.
//     DeltaNet (q4_deltanet, 579-600): wqkv (8192 rows) -> dn_qkv; wqkv_gate (4096 rows), ssm_alpha and ssm_beta (32 rows each) and sk_ew_ssm_gate -> dn_zgate; sk_conv -> dn_conv; sk_gdn (the
//        state update) -> dn_out; the ssm_norm rmsnorm -> dn_normed; the ssm_out matvec (2048 rows) -> blk_out.
//     attention (q4_attention, 616-642): the indexer's keys on the CPU and block_in and wq (8192 rows) -> at_qfull; wk and wv (512 rows each) -> at_v; the q/k rmsnorms and rope -> at_q; the attention
//        kernel -> at_scan; the gate -> at_gated; the wo matvec (2048 rows) -> blk_out.
//     FFN (q4_moe, 653-677): gate_inp and gate_inp_shexp matvecs, the quantization and the route kernel and its wait -> ffn_ids; the experts' hand-off (I/O waits), gate/up kernels and silu ->
//        ffn_hidden; the experts' down -> ffn_down; the shared expert's gate, up and down matvecs and silu -> ffn_shdown; sk_combine -> blk_out; the hc combine -> l_last.
//     the CPU n-gram layer (l_last of layer 0 to ple_out: the GPU is idle), and after the last layer: the head mixer (head_h) and the output matrix (the gap after the last tap).
// Q4.10p: the same passes profile the PROMPT too. The tapped pass prints PPROF lines for the 1,314-token prompt (stage times summed over its batches, calls, share; the stage that ends at a tap is
//  charged as above), and every pass prints the prompt's expert-cache counters (hits, misses, bytes read, reads and merged reads, I/O seconds, prefetch wait seconds) and the engine's counters of
//  GPU waits (before the n-gram layer and before the indexer; of the LAST batch only: the engine resets them for each batch). A larger prompt batch is the 5th argument; 0 generated tokens skips the decode part (the PROF decode lines then print nothing).
// Usage: q4_profile MODEL ORACLE_DIR [cache MiB (12288)] [generated tokens (64)] [prompt batch (512)]. Prints PROF and PPROF lines. Needs a Level Zero GPU.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" {
#include "gguf.h"
#include "model_impl.h"
#include "util.h"
}
#include "sycl/gpu_sycl_test.h"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::vector<int> read_ids(const std::string &path) {
    FILE *f = fopen(path.c_str(), "r");
    if (!f) die_errno("open %s", path.c_str());
    std::vector<int> v;
    int x;
    while (fscanf(f, "%d", &x) == 1) v.push_back(x);
    fclose(f);
    return v;
}

struct Prof {
    model *m = nullptr;
    double last = 0;
    int hc_mixed_in_layer = 0, blk_out_in_layer = 0, cur_layer = -1;
    std::map<std::string, double> sum;
    std::map<std::string, long> cnt;
    void add(const std::string &cat, double dt) {
        sum[cat] += dt;
        cnt[cat]++;
    }
};
Prof *g_prof;

void tap(void *, const char *name, int il, float *, int, int) {
    Prof &p = *g_prof;
    const double t = now_s();
    const double dt = t - p.last;
    p.last = t;
    if (il != p.cur_layer) {
        p.cur_layer = il;
        p.hc_mixed_in_layer = 0;
        p.blk_out_in_layer = 0;
    }
    const bool rec = il >= 0 && il < p.m->n_layer ? p.m->layers[il].recurrent : false;
    const char *kind = rec ? "deltanet" : "attention";
    std::string cat;
    if (!strcmp(name, "ple_out")) cat = "n-gram layer (CPU, GPU idle)";
    else if (!strcmp(name, "hc_mixed")) cat = ++p.hc_mixed_in_layer == 1 ? "hc mixer, attention side (norm, 2 matvecs, split, gate-mix)" : "hc mixer, FFN side (norm, 2 matvecs, split, gate-mix)";
    else if (!strcmp(name, "dn_qkv")) cat = "deltanet: wqkv matvec (8192 rows)";
    else if (!strcmp(name, "dn_zgate")) cat = "deltanet: wqkv_gate (4096 rows), alpha and beta (32 rows) matvecs, gate kernel";
    else if (!strcmp(name, "dn_conv")) cat = "deltanet: sk_conv kernel";
    else if (!strcmp(name, "dn_out")) cat = "deltanet: sk_gdn state update";
    else if (!strcmp(name, "dn_normed")) cat = "deltanet: ssm_norm rmsnorm kernel";
    else if (!strcmp(name, "at_qfull")) cat = "attention: indexer keys on the CPU + wq matvec (8192 rows)";
    else if (!strcmp(name, "at_v")) cat = "attention: wk and wv matvecs (512 rows each)";
    else if (!strcmp(name, "at_q")) cat = "attention: q/k rmsnorms and rope";
    else if (!strcmp(name, "at_scan")) cat = "attention: attention kernel";
    else if (!strcmp(name, "at_gated")) cat = "attention: gate kernel";
    else if (!strcmp(name, "blk_out")) {
        if (++p.blk_out_in_layer == 1) cat = rec ? "deltanet: ssm_out matvec (2048 rows)" : "attention: wo matvec (2048 rows)";
        else cat = "FFN: combine of routed and shared experts";
    } else if (!strcmp(name, "hc_combine")) cat = "hc combine after the attention block";
    else if (!strcmp(name, "ffn_ids")) cat = "FFN: router (gate_inp and gate_inp_shexp matvecs, route kernel, wait)";
    else if (!strcmp(name, "ffn_hidden")) cat = "FFN: experts hand-off (I/O waits) + gate/up kernels";
    else if (!strcmp(name, "ffn_down")) cat = "FFN: experts down kernel";
    else if (!strcmp(name, "ffn_shdown")) cat = "FFN: shared expert (gate, up, down matvecs)";
    else if (!strcmp(name, "l_last")) cat = "hc combine after the FFN block";
    else if (!strcmp(name, "head_h")) cat = "head mixer";
    else cat = std::string("other tap ") + name;
    (void)kind;
    p.add(cat, dt);
}

int argmax(const float *x, int n) { return (int)(std::max_element(x, x + n) - x); }

double med(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 3 || access(argv[1], R_OK)) {
        fprintf(stderr, "usage: q4_profile MODEL ORACLE_DIR [cache MiB] [tokens]\n");
        return 77;
    }
    if (!sy_available()) {
        fprintf(stderr, "skip: no Level Zero GPU: %s\n", sy_error());
        return 77;
    }
    const size_t cache_mib = argc > 3 ? (size_t)atoll(argv[3]) : 12288;
    const int ngen = argc > 4 ? atoi(argv[4]) : 64;
    const int ub = argc > 5 ? atoi(argv[5]) : 512;
    std::vector<int> ids = read_ids(std::string(argv[2]) + "/p1314.ids");
    const int n_prompt = (int)ids.size();
    gguf *g = gguf_open(argv[1]);
    model_params mp = {.n_ctx = 1500, .n_ubatch = ub, .expert_cache_bytes = cache_mib << 20, .n_threads = 4, .gpu = 1};
    model *m = model_load(argv[1], g, &mp);
    if (!m->gpu) die("no GPU backend");
    const int V = m->n_vocab;
    std::vector<float> logits((size_t)V);
    Prof prof;
    prof.m = m;
    g_prof = &prof;
    const char *names = "hc_mixed,dn_qkv,dn_zgate,dn_conv,dn_out,dn_normed,at_qfull,at_v,at_q,at_scan,at_gated,blk_out,hc_combine,ffn_ids,ffn_hidden,ffn_down,ffn_shdown,l_last,ple_out,head_h";
    printf("PROF model=%s cache_MiB=%zu prompt=%d gen=%d prompt_batch=%d\n", argv[1], cache_mib, n_prompt, ngen, ub);
    const char *pass_name[3] = {"untapped-cold", "tapped-warm", "untapped-warm"};
    for (int pass = 0; pass < 3; pass++) { // 0: untapped (cold cache), 1: tapped, 2: untapped (warm)
        char why[300];
        model_reset(m);
        for (int i = 0; i < m->n_slots; i++) m->slots[i].idx_pooled = 0;
        const expert_stats e0 = model_expert_stats(m);
        // the prompt in batches of 512 (the engine's default), one output row for the last batch
        const double tp0 = now_s();
        int pos = 0, next = 0;
        for (int i = 0; i < n_prompt; i += ub) {
            const int n = std::min(ub, n_prompt - i);
            prof.last = now_s();
            prof.cur_layer = -1;
            if (gpu_sycl_q4_forward(m, ids.data() + i, n, 1, pos, logits.data(), pass == 1 ? tap : nullptr, pass == 1 ? names : nullptr, nullptr, why, sizeof why)) die("refused: %s", why);
            pos += n;
        }
        next = argmax(logits.data(), V);
        const double tp1 = now_s();
        const expert_stats e1 = model_expert_stats(m);
        printf("PROF pass=%s prompt_s=%.3f prompt_tok_s=%.1f io_s=%.3f hits=%llu misses=%llu\n", pass_name[pass], tp1 - tp0, n_prompt / (tp1 - tp0), e1.io_seconds - e0.io_seconds,
               (unsigned long long)(e1.hits - e0.hits), (unsigned long long)(e1.misses - e0.misses));
        {
            const gpu_q4_stats qs = gpu_sycl_q4_stats(m);
            printf("PPROF pass=%s prompt_cache bytes_read=%llu reads=%llu merged_reads=%llu io_s=%.3f prefetch_s=%.3f prefetch_wait_s=%.3f prefetched=%llu prefetch_used=%llu evictions=%llu idx_waits=%d ple_waits=%d idx_batches=%d\n",
                   pass_name[pass], (unsigned long long)(e1.bytes_read - e0.bytes_read), (unsigned long long)(e1.reads - e0.reads), (unsigned long long)(e1.merged_reads - e0.merged_reads), e1.io_seconds - e0.io_seconds,
                   e1.prefetch_seconds - e0.prefetch_seconds, e1.prefetch_wait_seconds - e0.prefetch_wait_seconds, (unsigned long long)(e1.prefetched - e0.prefetched), (unsigned long long)(e1.prefetch_used - e0.prefetch_used),
                   (unsigned long long)(e1.evictions - e0.evictions), qs.idx_waits, qs.ple_waits, qs.idx_batches);
        }
        if (pass == 1) {
            double sum = 0;
            std::vector<std::pair<double, std::string>> rows;
            for (auto &kv : prof.sum) { sum += kv.second; rows.push_back({kv.second, kv.first}); }
            std::sort(rows.rbegin(), rows.rend());
            for (auto &r : rows) printf("PPROF stage ms=%.2f share=%.1f%% calls=%ld  %s\n", 1e3 * r.first, 100 * r.first / sum, prof.cnt[r.second], r.second.c_str());
            printf("PPROF stages_total_ms=%.2f prompt_wall_ms=%.2f\n", 1e3 * sum, 1e3 * (tp1 - tp0));
        }
        prof.sum.clear();
        prof.cnt.clear();
        std::vector<double> tok_ms;
        std::vector<double> io_ms;
        std::vector<int> out;
        for (int s = 0; s < ngen; s++) {
            const expert_stats a = model_expert_stats(m);
            const double t0 = now_s();
            prof.last = t0;
            prof.cur_layer = -1;
            if (gpu_sycl_q4_forward(m, &next, 1, 1, pos, logits.data(), pass == 1 ? tap : nullptr, pass == 1 ? names : nullptr, nullptr, why, sizeof why)) die("refused: %s", why);
            const double t1 = now_s();
            if (pass == 1) prof.add("after the last tap: output matrix (logits) and return", t1 - prof.last);
            const expert_stats b = model_expert_stats(m);
            tok_ms.push_back((t1 - t0) * 1e3);
            io_ms.push_back((b.io_seconds - a.io_seconds) * 1e3);
            pos++;
            next = argmax(logits.data(), V);
            out.push_back(next);
        }
        const expert_stats e2 = model_expert_stats(m);
        double total = 0;
        for (double v : tok_ms) total += v;
        if (ngen > 0) printf("PROF pass=%s gen_tokens=%d token_ms_mean=%.2f token_ms_median=%.2f token_ms_min=%.2f token_ms_max=%.2f tok_s=%.2f io_ms_per_token_mean=%.2f hits=%llu misses=%llu first_tokens=", pass_name[pass],
               ngen, total / ngen, med(tok_ms), *std::min_element(tok_ms.begin(), tok_ms.end()), *std::max_element(tok_ms.begin(), tok_ms.end()), 1e3 * ngen / total, [&] { double s = 0; for (double v : io_ms) s += v; return s / ngen; }(),
               (unsigned long long)(e2.hits - e1.hits), (unsigned long long)(e2.misses - e1.misses));
        for (int i = 0; i < 6 && i < (int)out.size(); i++) printf("%d ", out[(size_t)i]);
        printf("\n");
        if (ngen > 0) printf("PROF pass=%s per_token_ms:", pass_name[pass]);
        for (double v : tok_ms) printf(" %.1f", v);
        printf("\n");
        if (pass == 1 && ngen > 0) {
            double sum = 0;
            for (auto &kv : prof.sum) sum += kv.second;
            std::vector<std::pair<double, std::string>> rows;
            for (auto &kv : prof.sum) rows.push_back({kv.second, kv.first});
            std::sort(rows.rbegin(), rows.rend());
            for (auto &r : rows) printf("PROF stage ms_per_token=%.2f share=%.1f%% calls_per_token=%.1f  %s\n", 1e3 * r.first / ngen, 100 * r.first / sum, (double)prof.cnt[r.second] / ngen, r.second.c_str());
            printf("PROF stages_total_ms_per_token=%.2f\n", 1e3 * sum / ngen);
        }
        fflush(stdout);
    }
    return 0;
}
