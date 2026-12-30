// Q4.9d: the whole qwen4exp forward on the GPU (gpu_sycl_q4_forward: the embedding, the n-gram layer, the indexer's keys (GPU kernels since Q4.10i: R9, R6b), 40 layers through the layer code of Q4.9c, the last
// layer's MoE on the output rows, the head mixer, the output head) against the CPU's forward on a real file. The rules, written before any run (their evidence: docs/dev/testing.md, Q4.9d):
//
//  R1 per stage (Q4.9c, tests/test_sycl_q4layer.cpp): every stage of every layer with the CPU's own input is within the kernel rule. Not repeated here.
//  (Rules R2, R5 and R6 were corrected after the first run, with evidence from Q4.9c: the noise was injected on each layer's OUTPUT, so the first layer's noise was the injection alone
//   (7.6e-13) while Q4.9c had measured a routing flip at layer 0, and the indexer's keys were judged on the chained residual, which has already moved by 1.4e-4 in 1 - cosine at layer 0.
//   R3, the output rules, passed in every case before and after.)
//  R2 per layer, chained (the GPU's free run, each layer fed the GPU's own residual), layers 0 to 15 (the cut of the Qwen4 reference rules): d = 1 - cosine of the per-token cosine of the layer
//     output (the 4 streams, 8,192 values a token) at the median and at the maximum over the tokens must be at most 2 x the noise's + 1e-6 (the factor and the floor of the reference rules).
//     The noise is the CPU's own chain with a relative noise of NOISE_REL on every element of every layer's INPUT residual (a deterministic generator, NOISE_SEEDS seeds, the worst of them),
//     so each layer reacts to it as it does to kernel noise (its router's near ties flip). NOISE_REL = 2e-6 is the size of the router scores' deviation in the per-stage runs of Q4.9c
//     (ffn_logits: at most 2.3e-6 of the largest score), which is what the routing depends on; the residual deviations there were 7e-8. Layers 16 to 39 have no per-layer limit (the noise itself erodes there); they are printed.
//  R3 output, per position of the prompt batch: the share of positions whose top token equals the CPU's is at least the noise's minus 0.05 (a count, not a per-position check); the median and the maximum over
//     the positions of KL(softmax(CPU) || softmax(GPU)) and of 1 - logit cosine are at most 2 x the noise's + 1e-6; for R3 the noise is the worst of NOISE_SEEDS_R3 = 10 seeds (3 until Q4.10n: the max over the positions is a heavy-tailed
//     statistic, see docs/dev/testing.md, "Q4.10n: R3 over 10 noise seeds"; R2 and the rest keep 3). Each differing top token is listed with the CPU's top-2 gap; the position of the KL max is printed with its top-2 gap (EVIDENCE lines).
//  R4 greedy steps: INFORMATION only, not pass/fail. The GPU feeds its own argmax for 16 steps after the 37-token prompt; the test prints each step (the two tokens, the CPU's top-2 gap, the GPU's
//     change of that gap, KL) up to the first step whose token is not the CPU's, and that step with the CPU's gap. (History: the first rule accepted a difference at a CPU top-2 gap within 2 x
//     the noise's largest logit change, 10.7 logits: vacuous. The second compared the first difference with that of 3, then 11, noisy CPU chains; the evidence showed that the GPU is not an
//     exchangeable sample with them: its chained drift is larger than random noise's of the same per-layer size, see docs/dev/testing.md. The binding judgement of the chained GPU output is
//     Q4.9e's: the reference tests against the llama.cpp oracle under the Qwen4 rules, with llama.cpp's own noise set.)
//  R5 the n-gram layer's output ("ple_out"): in the FORCED pass (below) the input is the CPU's (layer 0's output is the CPU's). Side A is the GPU forward's n-gram layer, side B the CPU forward's model_q4_ple_op. With
//     SLUICE_PLE_CPU=1 side A is that same CPU code, so the values must be equal bit for bit; on the default path (Q4.10n: E-core rows + GPU kernels, floats summed in another order, the XMX
//     BF16 key and value products) they differ in the last bits and the rule is max difference / max value at most 2 x the value recorded for the file and size + 1e-6 (tests/q4_fwd_r5_floors.txt; a missing, duplicate or zero entry fails; no tap data fails),
//     the bit count being printed. In the free pass it is judged as the layers 0 to 15 are.
//  R6 the indexer's keys, in the FORCED pass (each layer's output replaced by the CPU's after it, so every layer's input is the CPU's): the raw and pooled keys of every attention layer within
//     2e-3 of the largest key (F16 rounding) of the CPU's; the indexer selects every cell (the dense case) in both. In the free passes the keys follow the chained residual and are printed.
//  Passes: FREE with taps (R2 R3 R5 R7), FORCED (taps on l_last and ple_out only: R5 R6, and the BIAS table), FREE without taps and with the delay kernel (R3 R4 R7).
//     The delay kernel (SLUICE_TEST_Q4_DELAY_ITERS, tests only) is enqueued TWICE in each layer: at the start of the layer, and before its last kernel (the final hc_combine, or its fusion with the next layer's norm since Q4.10h-a). A CPU read of a
//     device result that skipped its wait reads stale data; the spin at the start of the layer is absorbed by the waits inside it (the router's, the MoE's), so by the end of layer 0 the data
//     were complete and a missing wait before the n-gram layer was not seen (the first no-wait-before-ple mutant survived); the spin before the last kernel keeps the residual unfinished when the
//     layer returns. Since Q4.10n the n-gram layer waits for nothing on the device (its rows come from the E-core worker: the sync mutant is in tests/test_sycl_ple.cpp); with SLUICE_PLE_CPU=1 its wait is seen through the outputs. The forced pass sees the indexer's, whose result the dense attention does not use.
//  R7 work: the last layer's MoE ran on n_output rows; the GPU waited before no indexer layer (Q4.10i: their keys are GPU kernels; once for each with SLUICE_IDX_CPU=1) and not before the n-gram layer (once with
//     SLUICE_PLE_CPU=1); idx_batches is the number of indexer layers on both paths.
//  R6b (Q4.10i) the no-tap forward of the 120-token case with the GPU key path and with SLUICE_IDX_CPU=1: the keys of every indexer layer and the logits bit-equal, and the counters show two different paths.
//  R9 (Q4.10i, run first, on a model of its own with a 1,314-row batch) the GPU's key code (gpu_sycl_q4_idx_keys) against model_idx_prepare: every raw and pooled key bit-equal, in chained batches of odd sizes,
//     one batch of 1,314, a rollback case, on rows of unit scale, of wide exponent range and a real mixer output, for the first and the last indexer layer. SLUICE_Q4F_R9_ONLY=1 stops after R9.
//  R8 with the sparse selection off (SLUICE_GPU_SPARSE=0; on by default for a context past the reach since LP-B3), a context of 2,051 tokens is accepted and one of 2,052 (and 2,060) is refused
//     (the reason names SLUICE_GPU_SPARSE=0) before anything is touched (the position and the token ids of the cells).
//  Q4.10h-a: which hyper-connection kernels each pass runs depends on its taps (docs/dev/gpu-backend.md): the free pass with taps offers every name and runs the unfused chain, the forced pass (l_last and ple_out)
//     fuses the combine of the attention block with the FFN mixer's norm, the delay pass (no taps) the whole fused chain. SLUICE_HC_UNFUSED=1 runs all three unfused (the comparison of the step's A/B). A pass whose
//     taps did not all arrive, or arrived with the wrong size, FAILS and ends there (a missing l_last used to exit 139).
// A limit is never changed to make a run pass (rule 5 of the reference rules: the first failing layer is compared by stage first).
// Usage: test_sycl_q4fwd MODEL ORACLE_DIR (only the prompt ids are read from it). Needs a Level Zero GPU and the files (skips with 77 without).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <map>
#include <set>
#include <vector>

extern "C" {
#include "gguf.h"
#include "model_impl.h"
#include "quant.h"
#include "util.h"
}
#include "sycl/gpu_sycl_test.h"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"

static const double NOISE_REL = 2e-6;
static const int NOISE_SEEDS = 3;     // the seeds of the per-layer limits (R2, R5, the one-layer evidence)
static const int NOISE_SEEDS_R3 = 10; // the seeds of the output limits (R3): seeds 1 to 3 are the same chains as above; Q4.10n, rule 5: the KL max of a free run is a heavy-tailed statistic of one position
static const int CUT = 15;
static const int N_STEPS = 16;
static const double FACTOR = 2.0, FLOOR = 1e-6;

static int failures;
static void report(const std::string &what, const std::string &sub, double value, double limit, long bad = 0) {
    const bool ok = value <= limit && bad == 0;
    if (!ok) failures++;
    fprintf(stderr, "%-30s %-76s value %.3e  limit %.3e  other faults %ld  %s\n", what.c_str(), sub.c_str(), value, limit, bad, ok ? "ok" : "FAIL");
}
static void info(const std::string &what, const std::string &sub, double value) { fprintf(stderr, "%-30s %-76s value %.3e\n", what.c_str(), sub.c_str(), value); }

// ---- measures --------------------------------------------------------------------------------------------------------------------------------------------------------
static double one_minus_cos(const float *a, const float *b, size_t n) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < n; i++) { ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; }
    return aa > 0 && bb > 0 ? 1.0 - ab / std::sqrt(aa * bb) : 1.0;
}
struct Stat { double median = 0, max = 0; };
static Stat stat_of(std::vector<double> v) {
    Stat s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.median = v[v.size() / 2];
    s.max = v.back();
    return s;
}
// |got - want| / |want| over a whole array
static double rel_norm(const float *want, const float *got, size_t n) {
    double d = 0, w = 0;
    for (size_t i = 0; i < n; i++) { d += ((double)got[i] - want[i]) * ((double)got[i] - want[i]); w += (double)want[i] * want[i]; }
    return w > 0 ? std::sqrt(d / w) : std::sqrt(d);
}
// per-token 1 - cos of two [n][width] arrays
static Stat layer_stat(const float *want, const float *got, int n, size_t width) {
    std::vector<double> d((size_t)n);
    for (int t = 0; t < n; t++) d[(size_t)t] = std::max(0.0, one_minus_cos(want + (size_t)t * width, got + (size_t)t * width, width));
    return stat_of(d);
}
static void softmax(const float *x, int n, std::vector<double> &p) {
    double mx = x[0];
    for (int i = 1; i < n; i++) mx = std::max(mx, (double)x[i]);
    double sum = 0;
    p.resize((size_t)n);
    for (int i = 0; i < n; i++) sum += (p[(size_t)i] = std::exp((double)x[i] - mx));
    for (double &v : p) v /= sum;
}
static double kl(const float *ref, const float *test, int n) {
    std::vector<double> p, q;
    softmax(ref, n, p);
    softmax(test, n, q);
    double d = 0;
    for (int i = 0; i < n; i++)
        if (p[(size_t)i] > 0) d += p[(size_t)i] * (std::log(p[(size_t)i]) - std::log(std::max(q[(size_t)i], 1e-300)));
    return std::max(d, 0.0);
}
static int argmax(const float *x, int n) { return (int)(std::max_element(x, x + n) - x); }
static double gap12(const float *x, int n) {
    int a = argmax(x, n);
    float second = -INFINITY;
    for (int i = 0; i < n; i++) if (i != a) second = std::max(second, x[i]);
    return (double)x[a] - (double)second;
}

// ---- the CPU's forward ------------------------------------------------------------------------------------------------------------------------------------------------
struct Chain {
    int n = 0, n_output = 0;
    std::vector<std::vector<float>> layers; // [layer] the output rows [crop..n) of the layer, [rows][hc * D]
    std::vector<float> ple_out;             // [n][hc * D]
    std::vector<std::vector<float>> inputs; // [layer] the residual the layer's blocks start from (after the n-gram layer), all n rows (kept for the clean chain only)
    std::vector<float> logits;              // [n_output][V]
    std::vector<float> idx_raw[64], idx_pool[64]; // per layer: the indexer's keys after the batch
};

static void noise_inject(float *x, size_t count, int seed, int layer) {
    uint64_t s = 0x9E3779B97F4A7C15ull ^ ((uint64_t)seed * 0xD1B54A32D192ED03ull) ^ ((uint64_t)(layer + 1) * 0x8CB92BA72F3D8DD7ull);
    for (size_t i = 0; i < count; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        const double u = (double)(s >> 11) / 9007199254740992.0 * 2.0 - 1.0;
        x[i] = (float)(x[i] * (1.0 + NOISE_REL * u));
    }
}

static void reset_state(model *m) {
    model_reset(m);
    for (int i = 0; i < m->n_slots; i++) m->slots[i].idx_pooled = 0;
}

static void snapshot_idx(model *m, Chain &c, int n) {
    const int D = m->idx_dim, C = m->idx_compress;
    for (int si = 0; si < m->n_sched; si++) {
        const layer *l = &m->layers[m->sched[si].physical];
        if (!l->idx_k.t) continue;
        const slot_state *st = &m->slots[m->sched[si].slot];
        const int il = m->sched[si].physical;
        c.idx_raw[il].assign(st->idx_raw, st->idx_raw + (size_t)n * (size_t)D);
        std::vector<uint16_t> pool(st->idx_pool, st->idx_pool + (size_t)(n / C) * (size_t)D);
        c.idx_pool[il].assign(pool.size(), 0.0f);
        for (size_t i = 0; i < pool.size(); i++) c.idx_pool[il][i] = (float)__builtin_bit_cast(_Float16, pool[i]);
        for (size_t i = 0; i < c.idx_raw[il].size(); i++) c.idx_raw[il][i] = (float)__builtin_bit_cast(_Float16, (uint16_t)c.idx_raw[il][i]);
    }
}

// The CPU's chain of a batch of n tokens at pos0 (model_q4_forward's composition: the layers, the head mixer, the output matrix), with a relative noise on every layer's output when
// seed > 0; `keep_layers` stores each layer's output rows.
static void cpu_chain(model *m, const int *tokens, int n, int n_output, int pos0, int seed, Chain &c, bool keep_layers) {
    const int hc = m->hc, D = m->n_embd, V = m->n_vocab;
    const size_t row = (size_t)hc * (size_t)D;
    c.n = n;
    c.n_output = n_output;
    std::vector<float> res(row * (size_t)n);
    memcpy(m->kv_tokens + pos0, tokens, (size_t)n * sizeof(int));
    m->arena_used = 0;
    model_q4_embed_rows(m, tokens, n, res.data());
    const int ple = m->ple_layer;
    c.layers.clear();
    for (int si = 0; si < m->n_sched; si++) {
        const int il = m->sched[si].physical;
        const int crop = si == m->n_sched - 1 ? n - n_output : 0;
        m->arena_used = 0;
        if (seed) noise_inject(res.data(), (size_t)n * row, seed, il); // the layer's input residual
        if (il == ple) {
            model_q4_ple_op(m, il, res.data(), n, pos0, 0);
            if (keep_layers) c.ple_out.assign(res.begin(), res.end());
            m->ple_layer = -1; // the n-gram layer has run
        }
        if (keep_layers && !seed) c.inputs.emplace_back(res.begin(), res.end());
        model_q4_run_layer(m, il, res.data(), n, pos0, crop, 0, nullptr, nullptr);
        m->ple_layer = ple;
        float *out = res.data() + (size_t)crop * row;
        if (keep_layers) c.layers.emplace_back(out, out + (size_t)(n - crop) * row);
    }
    m->arena_used = 0;
    std::vector<float> h((size_t)n_output * (size_t)D);
    model_q4_hc_mix(m, -1, res.data() + (size_t)(n - n_output) * row, n_output, m->out_hc_norm, &m->out_hc_down, &m->out_hc_up, 0, h.data(), nullptr, nullptr, nullptr);
    c.logits.assign((size_t)n_output * (size_t)V, 0.0f);
    m->arena_used = 0;
    model_mat_mul(m, &m->output, h.data(), n_output, c.logits.data());
    m->arena_used = 0;
    m->n_past = pos0 + n;
}

// ---- the GPU's tap ------------------------------------------------------------------------------------------------------------------------------------------------------
struct GpuRun {
    const Chain *ref = nullptr;
    bool forced = false;     // the tap replaces l_last with the CPU's
    long ple_bits = 0;       // forced: the values of ple_out that differ from the CPU's in bits
    double ple_rel = 0;      // forced: max difference / max value of ple_out against the CPU's
    std::vector<Stat> layer; // per layer
    std::vector<char> layer_seen; // per layer: the tap delivered l_last (no data must not pass a limit)
    bool ple_seen = false;        // the tap delivered ple_out
    int size_bad = 0;             // taps offered with another size than the CPU's tensor (a tap of n - 1 rows): judged as a FAIL, never as a subset
    std::vector<std::vector<float>> diff; // per layer: got - want (the GPU's output minus the CPU's), all rows
    Stat ple;
    int n = 0, n_output = 0;
};
static GpuRun *g_gpu;
static void gpu_tap(void *, const char *name, int il, float *data, int n, int width) {
    GpuRun &r = *g_gpu;
    if (!r.ref) return;
    const size_t w = (size_t)width;
    if (!r.forced && getenv("SLUICE_Q4F_TRACE") && !strcmp(name, "ffn_logits")) { // evidence (Q4.10n): the GPU's router scores of the traced token, best first, with the gaps near the 8th place
        const int tp = atoi(getenv("SLUICE_Q4F_TRACE"));
        if (tp < n && il >= 0 && il < 8) {
            std::vector<std::pair<float, int>> sc;
            for (int e = 0; e < width; e++) sc.push_back({data[(size_t)tp * w + (size_t)e], e});
            std::sort(sc.begin(), sc.end(), [](const std::pair<float, int> &x, const std::pair<float, int> &y) { return x.first > y.first; });
            fprintf(stderr, "TRACE n=%d layer %2d router of token %d (the GPU's scores; experts of ranks 6 to 11, score / gap to the next):", n, il, tp);
            for (int k = 5; k < 11; k++) fprintf(stderr, " #%d e%d %.4f / %.2e;", k + 1, sc[(size_t)k].second, sc[(size_t)k].first, sc[(size_t)k].first - sc[(size_t)k + 1].first);
            fprintf(stderr, " largest %.4f\n", sc[0].first);
        }
    }
    if (!strcmp(name, "ple_out")) {
        if ((size_t)n * w != r.ref->ple_out.size()) { r.size_bad++; return; } // the size check l_last has (Q4.10h-a: ple_out compared over the tap's own n x width was a silent subset)
        r.ple_seen = true;
        r.ple = layer_stat(r.ref->ple_out.data(), data, n, w);
        for (size_t i = 0; i < (size_t)n * w; i++) r.ple_bits += memcmp(&data[i], &r.ref->ple_out[i], 4) != 0;
        {
            double d = 0, mx = 0;
            for (size_t i = 0; i < (size_t)n * w; i++) { d = std::max(d, (double)std::fabs(data[i] - r.ref->ple_out[i])); mx = std::max(mx, (double)std::fabs(r.ref->ple_out[i])); }
            r.ple_rel = mx > 0 ? d / mx : d;
        }
    } else if (!strcmp(name, "l_last") && il >= 0) {
        const std::vector<float> &want = r.ref->layers[(size_t)il];
        if ((size_t)n * w != want.size()) { r.size_bad++; return; }
        r.layer[(size_t)il] = layer_stat(want.data(), data, n, w);
        r.layer_seen[(size_t)il] = 1;
        if (!r.forced && getenv("SLUICE_Q4F_TRACE")) { // evidence (Q4.10n): the token with the largest 1 - cos at this layer, and the token given in SLUICE_Q4F_TRACE
            const int tp = atoi(getenv("SLUICE_Q4F_TRACE"));
            int qmax = 0;
            double vmax = -1, vt = -1;
            for (int t = 0; t < n; t++) {
                const double d = std::max(0.0, one_minus_cos(want.data() + (size_t)t * w, data + (size_t)t * w, w));
                if (d > vmax) { vmax = d; qmax = t; }
                if (t == tp) vt = d;
            }
            fprintf(stderr, "TRACE n=%d layer %2d: token %d 1-cos %.3e; the largest over the tokens %.3e at token %d\n", n, il, tp, vt, vmax, qmax);
        }
        if ((size_t)il >= r.diff.size()) r.diff.resize((size_t)il + 1);
        r.diff[(size_t)il].resize(want.size());
        for (size_t i = 0; i < want.size(); i++) r.diff[(size_t)il][i] = data[i] - want[i];
        if (r.forced) memcpy(data, want.data(), want.size() * 4); // the next layer starts from the CPU's own residual
    }
}

// The recorded R5 values (Q4.10n): file|nTOKENS|max difference / max value of the n-gram layer's output from the CPU's input (SLUICE_Q4F_RECORD=path appends them). The limit on the default path is
// 2 x the recorded value + 1e-6; a missing, duplicate, zero or unreadable entry FAILS (the rules of tests/hc_floors.txt).
#ifndef Q4F_R5_FLOORS
#define Q4F_R5_FLOORS "tests/q4_fwd_r5_floors.txt"
#endif
static std::map<std::string, double> g_r5;
static std::set<std::string> g_r5_dup;
static bool g_r5_readable;
static std::string g_file;
static void load_r5_floors() {
    const char *path = getenv("SLUICE_Q4F_R5_FLOORS") ? getenv("SLUICE_Q4F_R5_FLOORS") : Q4F_R5_FLOORS;
    FILE *f = fopen(path, "r");
    if (!f) return;
    g_r5_readable = true;
    char line[512];
    while (fgets(line, sizeof line, f)) {
        if (*line == '#') continue;
        line[strcspn(line, "\n")] = 0;
        char *last = strrchr(line, '|');
        if (!last) continue;
        *last = 0;
        const std::string key = line;
        if (g_r5.count(key)) g_r5_dup.insert(key);
        g_r5[key] = atof(last + 1);
    }
    fclose(f);
}

static std::vector<int> read_ids(const std::string &path) {
    FILE *f = fopen(path.c_str(), "r");
    if (!f) die_errno("open %s", path.c_str());
    std::vector<int> v;
    int x;
    while (fscanf(f, "%d", &x) == 1) v.push_back(x);
    fclose(f);
    return v;
}

struct Output {
    Stat kl, cos;
    int top_equal = 0, positions = 0;
    double max_logit_change = 0;
};
static Output output_stat(const float *ref, const float *test, int rows, int V, bool list, const std::string &what) {
    Output o;
    std::vector<double> kls, coss;
    o.positions = rows;
    for (int p = 0; p < rows; p++) {
        const float *a = ref + (size_t)p * V, *b = test + (size_t)p * V;
        kls.push_back(kl(a, b, V));
        coss.push_back(std::max(0.0, one_minus_cos(a, b, (size_t)V)));
        const bool eq = argmax(a, V) == argmax(b, V);
        o.top_equal += eq;
        if (!eq && list) fprintf(stderr, "  %s position %d: top token %d (CPU) against %d; the CPU's top-2 logit gap %.3e\n", what.c_str(), p, argmax(a, V), argmax(b, V), gap12(a, V));
        for (int i = 0; i < V; i++) o.max_logit_change = std::max(o.max_logit_change, (double)std::fabs(a[i] - b[i]));
    }
    if (list && rows > 1) { // evidence for the R3 KL max (Q4.10n): where it is, whether the CPU's top two logits are a near tie there, and the other positions
        std::vector<int> idx((size_t)rows);
        for (int p = 0; p < rows; p++) idx[(size_t)p] = p;
        std::sort(idx.begin(), idx.end(), [&](int x, int y) { return kls[(size_t)x] > kls[(size_t)y]; });
        std::vector<double> sorted = kls;
        std::sort(sorted.begin(), sorted.end());
        const int p0 = idx[0], p1 = idx[1];
        const float *a0 = ref + (size_t)p0 * V, *b0 = test + (size_t)p0 * V;
        fprintf(stderr, "  EVIDENCE %s KL by position: max %.3e at position %d (CPU top token %d, GPU top token %d, the CPU's top-2 logit gap %.3e, the GPU's %.3e), second largest %.3e at position %d (CPU top-2 gap %.3e), median %.3e, 90th percentile %.3e\n",
                what.c_str(), kls[(size_t)p0], p0, argmax(a0, V), argmax(b0, V), gap12(a0, V), gap12(b0, V), kls[(size_t)p1], p1, gap12(ref + (size_t)p1 * V, V), sorted[(size_t)rows / 2], sorted[(size_t)rows * 9 / 10]);
    }
    o.kl = stat_of(kls);
    o.cos = stat_of(coss);
    return o;
}

// One scenario: n tokens of the prompt batch (and greedy steps when steps > 0).
static int n_output_of(int n) { return n; } // the scenarios output every row
static void scenario(model *m, const std::string &label, const std::vector<int> &ids, int n, int steps) {
    const int V = m->n_vocab, NL = m->n_layer;
    const int *tok = ids.data();
    // ---- the CPU, clean, with the per-layer outputs; then its greedy steps
    Chain clean;
    reset_state(m);
    cpu_chain(m, tok, n, n, 0, 0, clean, true);
    snapshot_idx(m, clean, n);
    std::vector<int> cpu_tokens;
    std::vector<double> cpu_gaps;
    std::vector<std::vector<float>> cpu_step_logits; // [step] the logits that chose the token of the step (step 0: the prompt's last row)
    if (steps) {
        std::vector<int> seq(tok, tok + n);
        Chain step;
        int next = argmax(&clean.logits[(size_t)(n - 1) * V], V);
        cpu_gaps.push_back(gap12(&clean.logits[(size_t)(n - 1) * V], V));
        cpu_step_logits.emplace_back(&clean.logits[(size_t)(n - 1) * V], &clean.logits[(size_t)n * V]);
        for (int s = 0; s < steps; s++) {
            cpu_tokens.push_back(next);
            cpu_chain(m, &next, 1, 1, n + s, 0, step, false);
            next = argmax(step.logits.data(), V);
            cpu_gaps.push_back(gap12(step.logits.data(), V));
            cpu_step_logits.push_back(step.logits);
        }
    }
    // ---- the noise: the CPU's chain with a relative noise on every layer's input, the worst of the seeds
    std::vector<Stat> noise_layer((size_t)NL);
    std::vector<Stat> noise_seed_layer[NOISE_SEEDS + 1]; // [seed][layer]
    std::vector<double> noise_rel[NOISE_SEEDS + 1];      // [seed][layer] |noisy - clean| / |clean| of the layer's output
    Stat noise_ple;
    Output noise_out;
    noise_out.top_equal = n;
    noise_out.positions = n;
    for (int seed = 1; seed <= NOISE_SEEDS_R3; seed++) {
        Chain noisy;
        reset_state(m);
        cpu_chain(m, tok, n, n, 0, seed, noisy, true);
        if (seed <= NOISE_SEEDS) for (int il = 0; il < NL; il++) {
            const Stat s = layer_stat(clean.layers[(size_t)il].data(), noisy.layers[(size_t)il].data(), n, (size_t)m->hc * (size_t)m->n_embd);
            noise_seed_layer[seed].push_back(s);
            noise_rel[seed].push_back(rel_norm(clean.layers[(size_t)il].data(), noisy.layers[(size_t)il].data(), clean.layers[(size_t)il].size()));
            noise_layer[(size_t)il].median = std::max(noise_layer[(size_t)il].median, s.median);
            noise_layer[(size_t)il].max = std::max(noise_layer[(size_t)il].max, s.max);
        }
        if (seed <= NOISE_SEEDS) {
            const Stat ps = layer_stat(clean.ple_out.data(), noisy.ple_out.data(), n, (size_t)m->hc * (size_t)m->n_embd);
            noise_ple.median = std::max(noise_ple.median, ps.median);
            noise_ple.max = std::max(noise_ple.max, ps.max);
        }
        const Output o = output_stat(clean.logits.data(), noisy.logits.data(), n, V, false, label);
        noise_out.kl.median = std::max(noise_out.kl.median, o.kl.median);
        noise_out.kl.max = std::max(noise_out.kl.max, o.kl.max);
        noise_out.cos.median = std::max(noise_out.cos.median, o.cos.median);
        noise_out.cos.max = std::max(noise_out.cos.max, o.cos.max);
        noise_out.top_equal = std::min(noise_out.top_equal, o.top_equal);
        noise_out.max_logit_change = std::max(noise_out.max_logit_change, o.max_logit_change);
    }
    // The CPU's one-layer response to the injected noise: each layer run alone on its clean input with the noise on that input (state fresh), against its clean output: what the GPU's own
    // one-layer deviation (the forced pass) is compared with, to show the noise does not undercut it.
    std::vector<Stat> noise_one[NOISE_SEEDS + 1];
    {
        const size_t row = (size_t)m->hc * (size_t)m->n_embd;
        std::vector<float> buf(row * (size_t)n);
        const int ple = m->ple_layer;
        for (int seed = 1; seed <= NOISE_SEEDS; seed++)
            for (int si = 0; si < m->n_sched; si++) {
                const int il = m->sched[si].physical;
                const int crop = si == m->n_sched - 1 ? n - n_output_of(n) : 0;
                const slot_state *st = &m->slots[m->sched[si].slot];
                if (st->conv_state) memset(st->conv_state, 0, m->conv_bytes);
                if (st->dn_state) memset(st->dn_state, 0, m->dn_bytes);
                memcpy(buf.data(), clean.inputs[(size_t)il].data(), row * (size_t)n * 4);
                noise_inject(buf.data(), row * (size_t)n, seed, il);
                m->arena_used = 0;
                m->ple_layer = -1;
                memcpy(m->kv_tokens, tok, (size_t)n * sizeof(int));
                model_q4_run_layer(m, il, buf.data(), n, 0, crop, 0, nullptr, nullptr);
                m->ple_layer = ple;
                noise_one[seed].push_back(layer_stat(clean.layers[(size_t)il].data(), buf.data() + (size_t)crop * row, n - crop, row));
            }
        m->arena_used = 0;
    }
    fprintf(stderr, "%s: the noise (relative %.0e on every layer input, %d seeds, worst): top token equal at %d of %d positions, KL median %.2e max %.2e, 1 - logit cosine median %.2e max %.2e, largest logit change %.3e\n",
            label.c_str(), NOISE_REL, NOISE_SEEDS_R3, noise_out.top_equal, n, noise_out.kl.median, noise_out.kl.max, noise_out.cos.median, noise_out.cos.max, noise_out.max_logit_change);

    // ---- the GPU: three passes (see the header)
    enum { FREE_TAPS, FORCED, FREE_DELAY };
    const char *pass_name[3] = {"gpu free (taps)", "gpu forced", "gpu free (delay, no taps)"};
    int n_idx_layers = 0;
    for (int il = 0; il < NL; il++) n_idx_layers += m->layers[il].idx_k.t != nullptr;
    std::vector<std::vector<float>> free_diff; // the free pass's per-layer GPU - CPU
    for (int pass = FREE_TAPS; pass <= FREE_DELAY; pass++) {
        const std::string what = label + " " + pass_name[pass];
        GpuRun run;
        run.ref = &clean;
        run.forced = pass == FORCED;
        run.layer.assign((size_t)NL, Stat());
        run.layer_seen.assign((size_t)NL, 0);
        run.ple_seen = false;
        g_gpu = &run;
        reset_state(m);
        if (pass == FREE_TAPS) unsetenv("SLUICE_TEST_Q4_DELAY_ITERS");
        else setenv("SLUICE_TEST_Q4_DELAY_ITERS", "300000", 1);
        std::vector<float> logits((size_t)n * (size_t)V);
        char why[256];
        const int rc = gpu_sycl_q4_forward(m, tok, n, n, 0, logits.data(), pass == FREE_DELAY ? nullptr : gpu_tap, pass == FORCED ? "l_last,ple_out" : nullptr, nullptr, why, sizeof why);
        report(what, "the batch is accepted", rc != 0 ? 1 : 0, 0);
        if (rc) continue;
        const gpu_q4_stats st = gpu_sycl_q4_stats(m);
        report(what, "R7 the last layer's MoE rows: output rows only (n_output)", std::fabs((double)st.last_moe_rows - n), 0);
        report(what, "R7 waits before the n-gram layer (none since Q4.10n: it runs on the GPU; 1 with SLUICE_PLE_CPU)", std::fabs((double)st.ple_waits - (getenv("SLUICE_PLE_CPU") ? 1 : 0)), 0);
        report(what, "R7 waits before the indexer: none on the GPU path, one for each indexer layer with SLUICE_IDX_CPU=1", std::fabs((double)st.idx_waits - (getenv("SLUICE_IDX_CPU") ? n_idx_layers : 0)), 0);
        report(what, "R7 key batches: one for each indexer layer, on both paths", std::fabs((double)st.idx_batches - n_idx_layers), 0);
        if (pass != FREE_DELAY) { // taps were given: every tensor judged below must have been delivered (no data must not pass)
            report(what, "R5 the GPU offered ple_out", run.ple_seen ? 0 : 1, 0);
            long missing = 0;
            for (int il = 0; il < NL; il++) missing += !run.layer_seen[(size_t)il];
            report(what, "R2 the GPU offered l_last of every layer (layers missing)", (double)missing, 0);
            report(what, "R2 R5 the taps have the CPU's tensor sizes (taps of another size)", (double)run.size_bad, 0);
            if (!run.ple_seen || missing || run.size_bad) continue; // nothing below can judge a tensor that never arrived whole (it would index what is not there)
        }
        if (pass == FREE_TAPS) {
            for (int il = 0; il < NL; il++) {
                char sub[112];
                const Stat g = run.layer[(size_t)il], z = noise_layer[(size_t)il];
                if (il <= CUT) {
                    snprintf(sub, sizeof sub, "R2 layer %2d median 1-cos (noise %.2e)", il, z.median);
                    report(what, sub, g.median, FACTOR * z.median + FLOOR);
                    snprintf(sub, sizeof sub, "R2 layer %2d max 1-cos (noise %.2e)", il, z.max);
                    report(what, sub, g.max, FACTOR * z.max + FLOOR);
                } else {
                    snprintf(sub, sizeof sub, "layer %2d max 1-cos (noise median %.2e, max %.2e)", il, z.median, z.max);
                    info(what, sub, g.max);
                }
            }
            fprintf(stderr, "EVIDENCE %s: per layer, the GPU's free chain against the clean CPU chain (median / max over the tokens of 1 - cos) beside each noisy chain's (seeds 1 to %d)\n", label.c_str(), NOISE_SEEDS);
            for (int il = 0; il < NL; il++) {
                fprintf(stderr, "EVIDENCE %s layer %2d gpu %.2e / %.2e |", label.c_str(), il, run.layer[(size_t)il].median, run.layer[(size_t)il].max);
                for (int seed = 1; seed <= NOISE_SEEDS; seed++) fprintf(stderr, " noise%d %.2e / %.2e", seed, noise_seed_layer[seed][(size_t)il].median, noise_seed_layer[seed][(size_t)il].max);
                fprintf(stderr, "\n");
            }
            report(what, "R5 the n-gram layer's output, median 1-cos", run.ple.median, FACTOR * noise_ple.median + FLOOR);
            report(what, "R5 the n-gram layer's output, max 1-cos", run.ple.max, FACTOR * noise_ple.max + FLOOR);
        }
        if (pass == FREE_TAPS) free_diff = run.diff;
        if (pass == FORCED) {
            // BIAS (information; Q4.9d round 2): is the GPU's one-layer error a random one or a systematic one? Per layer, from the CPU's input: the mean of the signed difference over the
            // values' scale (z = the mean against what an unbiased error of the same spread would give: mean / (sigma / sqrt(N))), the share of positive differences, the cosine with the previous
            // layer's difference; then the running sum of the differences against the quadrature sum (1 for uncorrelated differences, larger when they add up), beside the free chain's own
            // drift and the noisy chains' (|difference| / |CPU's output|).
            std::vector<double> csum;
            std::vector<float> sum;
            double quad = 0;
            fprintf(stderr, "BIAS %s: per layer, GPU - CPU from the CPU's input (the forced pass)\n", label.c_str());
            const bool bias_ok = free_diff.size() == (size_t)NL; // the free pass's differences (a pass that failed to deliver its taps leaves none)
            if (!bias_ok) report(what, "BIAS the free pass's differences exist", 1, 0);
            for (int il = 0; il < NL && bias_ok; il++) {
                const std::vector<float> &d = run.diff[(size_t)il], &w = clean.layers[(size_t)il];
                const size_t N = d.size();
                if (sum.empty()) sum.assign(N, 0.f);
                double mean = 0, sc = 0, pos = 0, nn = 0, dn = 0, cw = 0, pn = 0, dp = 0;
                for (size_t i = 0; i < N; i++) { mean += d[i]; sc += std::fabs(w[i]); pos += d[i] > 0; nn += d[i] != 0; }
                mean /= (double)N; sc /= (double)N;
                double var = 0;
                for (size_t i = 0; i < N; i++) var += ((double)d[i] - mean) * ((double)d[i] - mean);
                const double sigma = std::sqrt(var / (double)N), z = sigma > 0 ? mean / (sigma / std::sqrt((double)N)) : 0;
                double cosprev = 0;
                if (il > 0) {
                    const std::vector<float> &q = run.diff[(size_t)il - 1];
                    for (size_t i = 0; i < N; i++) { dp += (double)d[i] * q[i]; dn += (double)d[i] * d[i]; pn += (double)q[i] * q[i]; }
                    cosprev = dn > 0 && pn > 0 ? dp / std::sqrt(dn * pn) : 0;
                }
                double sn = 0, d2 = 0, w2 = 0;
                for (size_t i = 0; i < N; i++) { sum[i] += d[i]; sn += (double)sum[i] * sum[i]; d2 += (double)d[i] * d[i]; w2 += (double)w[i] * w[i]; }
                quad += d2;
                double fn = 0, dot = 0;
                const std::vector<float> &fd = free_diff[(size_t)il];
                for (size_t i = 0; i < N; i++) { fn += (double)fd[i] * fd[i]; dot += (double)fd[i] * sum[i]; }
                (void)cw;
                fprintf(stderr, "BIAS %s layer %2d mean/scale %+.2e z %+6.1f positive %.3f cos(prev layer) %+.3f | one-layer rel %.2e | sum of differences rel %.2e (x%.2f of quadrature) free chain rel %.2e cos(free, sum) %+.2f noisy rel %.2e %.2e %.2e\n",
                        label.c_str(), il, sc > 0 ? mean / sc : 0.0, z, nn > 0 ? pos / nn : 0.0, cosprev, std::sqrt(d2 / w2), std::sqrt(sn / w2), std::sqrt(sn) / std::sqrt(quad), std::sqrt(fn / w2),
                        fn > 0 && sn > 0 ? dot / std::sqrt(fn * sn) : 0.0, noise_rel[1][(size_t)il], noise_rel[2][(size_t)il], noise_rel[3][(size_t)il]);
            }
            if (getenv("SLUICE_PLE_CPU")) // the old path runs the CPU's own n-gram code on the CPU's input: bit for bit
                report(what, "R5 the n-gram layer's output (SLUICE_PLE_CPU=1): values differing from the CPU's in bits", (double)run.ple_bits, 0);
            else { // the GPU kernels sum in another order: a limit tied to the recorded value of the real code (2 x it + 1e-6), as Q4.9a's floors
                const std::string key = g_file + "|n" + std::to_string(n);
                if (const char *rec = getenv("SLUICE_Q4F_RECORD")) {
                    FILE *f = fopen(rec, "a");
                    if (!f) die_errno("open %s", rec);
                    fprintf(f, "%s|%.3e\n", key.c_str(), std::max(run.ple_rel, 1e-9));
                    fclose(f);
                }
                const std::string sub = "R5 the n-gram layer's output on the CPU's input: max difference / max value (limit 2 x the recorded + 1e-6)";
                if (!g_r5_readable) report(what, "R5 cap: cannot read the table of recorded values", 1, 0);
                else if (g_r5_dup.count(key)) report(what, "R5 cap: duplicate entry \"" + key + "\"", 1, 0);
                else if (!g_r5.count(key)) report(what, "R5 cap: no entry \"" + key + "\"", 1, 0);
                else if (!(g_r5[key] > 0)) report(what, "R5 cap: the entry \"" + key + "\" is not positive", 1, 0);
                else report(what, sub, run.ple_rel, 2 * g_r5[key] + 1e-6);
                info(what, "R5 values differing from the CPU's in bits (information on this path)", (double)run.ple_bits);
            }
            double worst = 0;
            for (int il = 0; il < NL; il++) worst = std::max(worst, run.layer[(size_t)il].max);
            info(what, "one layer from the CPU's input: largest per-token 1-cos over the 40 layers", worst);
            fprintf(stderr, "EVIDENCE %s: per layer, ONE layer from the CPU's input: the GPU's deviation (median / max over the tokens of 1 - cos) beside the CPU's response to the injected noise, each seed\n", label.c_str());
            int above = 0;
            for (int il = 0; il < NL; il++) {
                double nzm = 0, nzx = 0;
                for (int seed = 1; seed <= NOISE_SEEDS; seed++) { nzm = std::max(nzm, noise_one[seed][(size_t)il].median); nzx = std::max(nzx, noise_one[seed][(size_t)il].max); }
                const bool over = run.layer[(size_t)il].max > nzx && run.layer[(size_t)il].max > 1e-6;
                above += over;
                fprintf(stderr, "EVIDENCE %s layer %2d one-layer gpu %.2e / %.2e | noise worst %.2e / %.2e%s\n", label.c_str(), il, run.layer[(size_t)il].median, run.layer[(size_t)il].max, nzm, nzx, over ? "   <- GPU above the noise" : "");
            }
            fprintf(stderr, "EVIDENCE %s: layers where the GPU's one-layer max deviation is above the worst noise seed's: %d of %d\n", label.c_str(), above, NL);
        }
        if (pass != FREE_TAPS) { // R3 for the delayed pass; the forced pass's logits follow the CPU's residual and are only reported
            const Output o = output_stat(clean.logits.data(), logits.data(), n, V, pass == FREE_DELAY, what);
            if (pass == FREE_DELAY) {
                report(what, "R3 top tokens: share equal, at least the noise's minus 0.05 (as a deficit)", std::max(0.0, ((double)noise_out.top_equal - o.top_equal) / n - 0.05), 0.0);
                report(what, "R3 KL median", o.kl.median, FACTOR * noise_out.kl.median + FLOOR);
                report(what, "R3 KL max", o.kl.max, FACTOR * noise_out.kl.max + FLOOR);
                report(what, "R3 1 - logit cosine median", o.cos.median, FACTOR * noise_out.cos.median + FLOOR);
                report(what, "R3 1 - logit cosine max", o.cos.max, FACTOR * noise_out.cos.max + FLOOR);
            } else {
                info(what, "the forced pass's output: KL max", o.kl.max);
            }
        } else {
            const Output o = output_stat(clean.logits.data(), logits.data(), n, V, true, what);
            report(what, "R3 top tokens: share equal, at least the noise's minus 0.05 (as a deficit)", std::max(0.0, ((double)noise_out.top_equal - o.top_equal) / n - 0.05), 0.0);
            report(what, "R3 KL median", o.kl.median, FACTOR * noise_out.kl.median + FLOOR);
            report(what, "R3 KL max", o.kl.max, FACTOR * noise_out.kl.max + FLOOR);
            report(what, "R3 1 - logit cosine median", o.cos.median, FACTOR * noise_out.cos.median + FLOOR);
            report(what, "R3 1 - logit cosine max", o.cos.max, FACTOR * noise_out.cos.max + FLOOR);
        }
        // R6 the indexer's keys
        {
            Chain gpu_idx;
            snapshot_idx(m, gpu_idx, n);
            double worst_free = 0;
            for (int il = 0; il < NL; il++) {
                if (clean.idx_raw[il].empty()) continue;
                for (int what_i = 0; what_i < 2; what_i++) {
                    const std::vector<float> &a = what_i ? clean.idx_pool[il] : clean.idx_raw[il], &b = what_i ? gpu_idx.idx_pool[il] : gpu_idx.idx_raw[il];
                    if (a.size() != b.size()) { report(what, "R6 the indexer keys of layer " + std::to_string(il) + " have the CPU's size", 1, 0); continue; }
                    double d = 0, mx = 0;
                    for (size_t i = 0; i < a.size(); i++) { d = std::max(d, (double)std::fabs(a[i] - b[i])); mx = std::max(mx, (double)std::fabs(a[i])); }
                    const double rel = mx > 0 ? d / mx : d;
                    if (pass == FORCED) {
                        char sub[112];
                        snprintf(sub, sizeof sub, "R6 layer %d indexer %s keys, max difference / largest key", il, what_i ? "pooled" : "raw");
                        report(what, sub, rel, 2e-3);
                    } else {
                        worst_free = std::max(worst_free, rel);
                    }
                }
            }
            if (pass != FORCED) info(what, "indexer keys, largest difference over the layers (they follow the chained residual)", worst_free);
        }
        // R4 greedy steps: INFORMATION only (the binding judgement of the chained output is Q4.9e's reference tests against the llama.cpp oracle). The GPU feeds its own argmax;
        // the table is printed up to the first step whose token is not the CPU's, with the CPU's top-2 gap there.
        if (steps && pass == FREE_DELAY) {
            int next = argmax(&logits[(size_t)(n - 1) * V], V);
            int equal = 0, first_diff = -1;
            std::vector<float> one((size_t)V);
            std::vector<float> last_row(&logits[(size_t)(n - 1) * V], &logits[(size_t)n * V]);
            const std::vector<float> *gpu_now = &last_row;
            for (int s = 0; s < steps; s++) {
                const std::vector<float> &c = cpu_step_logits[(size_t)s], &g = *gpu_now;
                const int t1 = argmax(c.data(), V);
                int t2 = t1 == 0 ? 1 : 0;
                for (int i = 0; i < V; i++) if (i != t1 && c[(size_t)i] > c[(size_t)t2]) t2 = i;
                const double gap = (double)(c[(size_t)t1] - c[(size_t)t2]);
                const double gd = std::fabs((double)(g[(size_t)t1] - g[(size_t)t2]) - gap);
                fprintf(stderr, "  %s R4 info step %d: CPU token %d, GPU token %d, the CPU's top-2 gap %.3e, the GPU's change of that gap %.3e, KL(CPU||GPU) %.3e\n", what.c_str(), s, cpu_tokens[(size_t)s], next, gap, gd, kl(c.data(), g.data(), V));
                if (next != cpu_tokens[(size_t)s]) { first_diff = s; break; }
                equal++;
                if (s + 1 < steps) {
                    char w2[256];
                    if (gpu_sycl_q4_forward(m, &next, 1, 1, n + s, one.data(), nullptr, nullptr, nullptr, w2, sizeof w2)) { report(what, "greedy step refused", 1, 0); break; }
                    const gpu_q4_stats s2 = gpu_sycl_q4_stats(m);
                    if (s2.last_moe_rows != 1) report(what, "R7 a one-token step's MoE rows", std::fabs((double)s2.last_moe_rows - 1), 0);
                    next = argmax(one.data(), V);
                    gpu_now = &one;
                }
            }
            char sub[200];
            if (first_diff < 0) snprintf(sub, sizeof sub, "R4 info: all %d greedy tokens equal the CPU's", steps);
            else snprintf(sub, sizeof sub, "R4 info: %d of %d tokens equal; the first difference is step %d, where the CPU's top-2 gap is %.3e", equal, steps, first_diff, cpu_gaps[(size_t)first_diff]);
            info(what, sub, equal);
        }
    }
    // the last layer's MoE on the output rows only: a batch with one output row (what a prompt's last row needs) must run the MoE on that one row, and give the CPU's last row
    if (n == 37) {
        const std::string what = label + " gpu one output row";
        unsetenv("SLUICE_TEST_Q4_DELAY_ITERS");
        reset_state(m);
        std::vector<float> one((size_t)V);
        char why[256];
        const int rc = gpu_sycl_q4_forward(m, tok, n, 1, 0, one.data(), nullptr, nullptr, nullptr, why, sizeof why);
        report(what, "the batch is accepted", rc != 0 ? 1 : 0, 0);
        if (!rc) {
            report(what, "R7 the last layer's MoE rows: 1 (the output row)", std::fabs((double)gpu_sycl_q4_stats(m).last_moe_rows - 1), 0);
            const float *ref = &clean.logits[(size_t)(n - 1) * V];
            report(what, "R3 the last row's top token is the CPU's", argmax(ref, V) == argmax(one.data(), V) ? 0 : 1, 0);
            report(what, "R3 the last row's KL", kl(ref, one.data(), V), FACTOR * noise_out.kl.max + FLOOR);
        }
    }
    // R6b (Q4.10i): the forward's own keys. The no-tap forward, twice on the same input: with the GPU key path (the default) and with SLUICE_IDX_CPU=1 (set before the call and read at each call: the
    // switch is not cached at load). Both runs have the same GPU mixer output, so the raw and pooled keys of every indexer layer must be bit-equal, and so must the logits. The check fails when the
    // counters show that the two runs took the same path (the GPU path has no waits before the indexer; the CPU path has one for each indexer layer).
    if (n == 120) {
        const std::string what = label + " gpu keys: GPU path against SLUICE_IDX_CPU=1";
        std::vector<float> lg[2];
        std::vector<uint16_t> keys[2];
        gpu_q4_stats stt[2] = {};
        bool ran[2] = {false, false};
        setenv("SLUICE_TEST_Q4_DELAY_ITERS", "300000", 1);
        for (int path = 0; path < 2; path++) {
            if (path) setenv("SLUICE_IDX_CPU", "1", 1);
            else unsetenv("SLUICE_IDX_CPU");
            reset_state(m);
            lg[path].resize((size_t)n * (size_t)V);
            char why[256];
            const int rc = gpu_sycl_q4_forward(m, tok, n, n, 0, lg[path].data(), nullptr, nullptr, nullptr, why, sizeof why);
            report(what, std::string("the batch is accepted (path ") + (path ? "SLUICE_IDX_CPU=1" : "default") + ")", rc != 0 ? 1 : 0, 0);
            if (rc) continue;
            ran[path] = true;
            stt[path] = gpu_sycl_q4_stats(m);
            for (int si = 0; si < m->n_sched; si++) {
                if (!m->layers[m->sched[si].physical].idx_k.t) continue;
                const slot_state *sl = &m->slots[m->sched[si].slot];
                keys[path].insert(keys[path].end(), sl->idx_raw, sl->idx_raw + (size_t)n * (size_t)m->idx_dim);
                keys[path].insert(keys[path].end(), sl->idx_pool, sl->idx_pool + (size_t)(n / m->idx_compress) * (size_t)m->idx_dim);
            }
        }
        unsetenv("SLUICE_IDX_CPU");
        if (ran[0] && ran[1]) {
            report(what, "R6b the two runs took different paths (waits before the indexer: GPU path 0, CPU path one for each indexer layer)",
                   (stt[0].idx_waits == 0 && stt[1].idx_waits == n_idx_layers) ? 0 : 1, 0);
            long diff = keys[0].size() != keys[1].size();
            for (size_t i = 0; i < keys[0].size() && i < keys[1].size(); i++) diff += keys[0][i] != keys[1][i];
            report(what, "R6b raw and pooled keys of every indexer layer: differing elements", (double)diff, 0);
            report(what, "R6b logits: bytes differing", (double)(memcmp(lg[0].data(), lg[1].data(), lg[0].size() * sizeof(float)) != 0), 0);
        }
    }
    unsetenv("SLUICE_TEST_Q4_DELAY_ITERS");
}


// ---- R9 (Q4.10i): the indexer's keys on the GPU against model_idx_prepare, bit for bit -----------------------------------------------------------------------------------------------------
// The hook gpu_sycl_q4_idx_keys(m, il, x, n, pos0) runs the forward's own key code for layer il on the rows x (copied into the mixer's buffer), then waits; model_idx_prepare is the CPU's. Both sides start
// from the same state of the slot (every key cell poisoned, nothing pooled) and see the same rows; the uint16 bytes of every raw key written and of every pooled key of blocks < idx_pooled must be equal
// (the limit is 0 differing elements), and so must idx_pooled. A case is a list of steps: a batch of n rows at the next position, or a rollback (idx_pooled lowered as state.c does, the pooled keys from
// there on poisoned, as stale ones are).
struct R9Step { int n; int rollback_to; }; // n > 0: a batch; n == 0: lower idx_pooled to rollback_to blocks and poison the pooled keys from there on
static void r9_poison(model *m, slot_state *st, int cells) {
    const int D = m->idx_dim, C = m->idx_compress;
    memset(st->idx_raw, 0xA5, (size_t)cells * (size_t)D * 2);
    memset(st->idx_pool, 0xA5, (size_t)(cells / C + 1) * (size_t)D * 2);
    st->idx_pooled = 0;
}
static void r9_rows(std::vector<float> &x, int rows, int dim, int kind, unsigned seed) {
    x.resize((size_t)rows * (size_t)dim);
    uint64_t s = 0x9E3779B97F4A7C15ull ^ ((uint64_t)seed * 0xD1B54A32D192ED03ull);
    for (size_t i = 0; i < x.size(); i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        const double u = (double)(s >> 11) / 9007199254740992.0 * 2.0 - 1.0; // [-1, 1)
        if (kind == 0) x[i] = (float)u;
        else { // a wide exponent range, 2^-10 to 2^3 (as check_bf16_shapes): a wrong order of the sums shows
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            const int e = (int)((s >> 33) % 14) - 10;
            x[i] = (float)std::ldexp(u, e);
        }
    }
}
// Runs one case on layer il with the rows x (as many as the steps use); returns the number of differing elements (raw + pooled + idx_pooled).
static long r9_case(model *m, int il, const std::vector<R9Step> &steps, const std::vector<float> &x, const std::string &label, double *gpu_ms_last) {
    const int D = m->idx_dim, C = m->idx_compress, E = m->n_embd;
    int si = -1;
    for (int i = 0; i < m->n_sched; i++) if (m->sched[i].physical == il) si = i;
    slot_state *st = &m->slots[m->sched[si].slot];
    const layer *l = &m->layers[il];
    int total = 0;
    for (const R9Step &s : steps) total += s.n;
    std::vector<uint16_t> raw[2], pool[2];
    int pooled[2] = {0, 0};
    for (int side = 0; side < 2; side++) { // 0: the GPU's key code, 1: model_idx_prepare
        r9_poison(m, st, total + C);
        int pos0 = 0, off = 0;
        for (const R9Step &s : steps) {
            if (s.n == 0) {
                st->idx_pooled = s.rollback_to;
                memset(st->idx_pool + (size_t)s.rollback_to * (size_t)D, 0xBE, (size_t)(total / C + 1 - s.rollback_to) * (size_t)D * 2);
                continue;
            }
            if (side == 0) {
                const double t0 = now_sec();
                gpu_sycl_q4_idx_keys(m, il, x.data() + (size_t)off * (size_t)E, s.n, pos0);
                if (gpu_ms_last) *gpu_ms_last = (now_sec() - t0) * 1e3;
            } else {
                idx_sel sel;
                const size_t mark = m->arena_used;
                model_idx_prepare(m, l, st, x.data() + (size_t)off * (size_t)E, s.n, pos0, &sel);
                m->arena_used = mark;
            }
            pos0 += s.n;
            off += s.n;
        }
        raw[side].assign(st->idx_raw, st->idx_raw + (size_t)total * (size_t)D);
        pooled[side] = st->idx_pooled;
        pool[side].assign(st->idx_pool, st->idx_pool + (size_t)pooled[side] * (size_t)D);
    }
    long bad = pooled[0] != pooled[1];
    long raw_bad = 0, pool_bad = 0;
    if (raw[0].size() == raw[1].size()) for (size_t i = 0; i < raw[0].size(); i++) raw_bad += raw[0][i] != raw[1][i];
    if (pool[0].size() == pool[1].size()) for (size_t i = 0; i < pool[0].size(); i++) pool_bad += pool[0][i] != pool[1][i];
    else bad++;
    char sub[200];
    snprintf(sub, sizeof sub, "R9 layer %d %s: %d rows, %d blocks: raw keys differing %ld, pooled keys differing %ld, idx_pooled %d against %d", il, label.c_str(), total, pooled[1], raw_bad, pool_bad, pooled[0], pooled[1]);
    report("indexer keys", sub, (double)(raw_bad + pool_bad + bad), 0);
    return raw_bad + pool_bad + bad;
}
struct R9Tap { std::map<int, std::vector<float>> mixed; std::map<int, int> seen; };
static R9Tap *g_r9tap;
static void r9_tap(void *, const char *name, int il, float *data, int n, int width) {
    if (strcmp(name, "hc_mixed") || g_r9tap->seen[il]++) return; // the first hc_mixed of a layer is the attention block's
    g_r9tap->mixed[il].assign(data, data + (size_t)n * (size_t)width);
}
static void run_r9(const char *path, const std::vector<int> &ids) {
    gguf *g = gguf_open_with(path, getenv("SLUICE_TEST_NGRAM_TABLE"));
    model_params mp = {.n_ctx = 2100, .n_ubatch = 1314, .expert_cache_bytes = (size_t)6 << 30, .n_threads = 8, .mtp = 0, .draft_max = 0, .draft_model = nullptr, .gpu = 1, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
    model *m = model_load(path, g, &mp);
    if (!m->gpu) die("the GPU backend was not created for this model");
    std::vector<int> il_idx;
    for (int si = 0; si < m->n_sched; si++) if (m->layers[m->sched[si].physical].idx_k.t) il_idx.push_back(m->sched[si].physical);
    if (il_idx.empty()) die("no indexer layer");
    const int E = m->n_embd;
    const std::vector<int> layers = {il_idx.front(), il_idx.back()};
    const std::vector<R9Step> chain = {{37, 0}, {1, 0}, {2, 0}, {3, 0}, {64, 0}, {300, 0}, {512, 0}, {1, 0}, {63, 0}};
    const std::vector<R9Step> rollback = {{300, 0}, {0, 20}, {40, 0}, {0, 3}, {1, 0}, {2, 0}};
    long total_bad = 0;
    std::vector<float> x;
    for (int il : layers)
        for (int kind = 0; kind < 2; kind++) {
            const char *kn = kind ? "wide exponents" : "unit scale";
            r9_rows(x, 1400, E, kind, 7 + (unsigned)il);
            total_bad += r9_case(m, il, chain, x, std::string("chained batches, ") + kn, nullptr);
            total_bad += r9_case(m, il, {{1314, 0}}, x, std::string("one batch of 1,314, ") + kn, nullptr);
            total_bad += r9_case(m, il, rollback, x, std::string("rollback, ") + kn, nullptr);
        }
    // one real input: the attention mixer's output of every indexer layer, tapped in a GPU forward of 120 tokens
    {
        R9Tap tap;
        g_r9tap = &tap;
        std::vector<float> logits((size_t)m->n_vocab * 120);
        char why[256];
        reset_state(m);
        if (gpu_sycl_q4_forward(m, ids.data(), 120, 120, 0, logits.data(), r9_tap, "hc_mixed", nullptr, why, sizeof why)) die("R9: the forward was refused: %s", why);
        for (int il : layers) {
            if (tap.mixed[il].size() != (size_t)120 * (size_t)E) { report("indexer keys", "R9 the tap delivered the real input of layer " + std::to_string(il), 1, 0); continue; }
            total_bad += r9_case(m, il, {{37, 0}, {83, 0}}, tap.mixed[il], "real input (hc_mixed of a forward)", nullptr);
        }
    }
    // the kernel's time (information): the hook at n = 1, 512 and 1,314 rows, the key code only (it includes the copy of the rows and the wait)
    for (int n : {1, 512, 1314}) {
        double ms = 0;
        r9_rows(x, 1400, E, 0, 3);
        const int il = layers.back();
        for (int rep = 0; rep < 3; rep++) { r9_case(m, il, {{n, 0}}, x, "timing", &ms); }
        char sub[96];
        snprintf(sub, sizeof sub, "R9 the key code of layer %d at n = %d, last run, ms (hook: copy, kernels, wait)", il, n);
        info("indexer keys", sub, ms);
    }
    fprintf(stderr, "indexer keys: R9 differing elements in all cases: %ld\n", total_bad);
    model_free(m);
    gguf_close(g);
}

int main(int argc, char **argv) {
    if (argc != 3 || access(argv[1], R_OK)) {
        fprintf(stderr, "skip: no Qwen4 model\n");
        return 77;
    }
    if (!sy_available()) {
        fprintf(stderr, "no Level Zero GPU (%s): skipped\n", sy_error());
        return 77;
    }
    const std::string oracle = argv[2];
    std::vector<int> ids = read_ids(oracle + "/p37.ids");
    if (ids.size() != 37) die("p37.ids has %zu ids", ids.size());
    const std::vector<int> more = read_ids(oracle + "/p1314.ids");
    const int N = 120;
    for (int i = 0; (int)ids.size() < N; i++) ids.push_back(more[(size_t)i]);

    g_file = argv[1];
    g_file = g_file.substr(g_file.find_last_of('/') + 1);
    load_r5_floors();
    run_r9(argv[1], ids);
    if (getenv("SLUICE_Q4F_R9_ONLY")) { // the mutant runs of R9 (docs/roadmap/epic-evidence/Q4/10i/mutants.sh): the key checks alone
        fprintf(stderr, failures ? "sycl_q4fwd (R9 only): %d FAILED\n" : "sycl_q4fwd (R9 only): PASS\n", failures);
        return failures ? 1 : 0;
    }
    setenv("SLUICE_GPU_SPARSE", "0", 1); // R8 is the refusal of the off setting: with n_ctx 2100 the default would make the sparse path
    gguf *g = gguf_open_with(argv[1], getenv("SLUICE_TEST_NGRAM_TABLE"));
    model_params mp = {.n_ctx = 2100, .n_ubatch = 128, .expert_cache_bytes = (size_t)6 << 30, .n_threads = 8, .mtp = 0, .draft_max = 0, .draft_model = nullptr, .gpu = 1, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
    model *m = model_load(argv[1], g, &mp);
    if (!m->gpu) die("the GPU backend was not created for this model");

    // R8: a context of 2,051 tokens is accepted, one of 2,052 is refused (and 2,060), and a refusal touches nothing (position, the token ids of the cells)
    {
        char why[256] = "";
        std::vector<float> lg((size_t)m->n_vocab);
        const int rc_ok = gpu_sycl_q4_forward(m, ids.data(), 1, 1, 2050, lg.data(), nullptr, nullptr, nullptr, why, sizeof why);
        report("refusal", "R8 a context of 2,051 tokens is accepted", rc_ok != 0 ? 1 : 0, 0);
        report("refusal", "R8 the accepted batch is counted (n_past = 2,051)", m->n_past == 2051 ? 0 : 1, 0);
        for (int k = 0; k < 2; k++) {
            const int n_try = k ? 20 : 2, pos0 = k ? 2040 : 2050;
            reset_state(m);
            for (int i = 0; i < 24; i++) m->kv_tokens[2040 + i] = -7;
            const int before = m->n_past;
            why[0] = 0;
            const int rc = gpu_sycl_q4_forward(m, ids.data(), n_try, 1, pos0, nullptr, nullptr, nullptr, nullptr, why, sizeof why);
            char lab[96];
            snprintf(lab, sizeof lab, "R8 a context of %d tokens is refused", pos0 + n_try);
            report("refusal", lab, rc == -1 ? 0 : 1, 0);
            report("refusal", "R8 the reason names SLUICE_GPU_SPARSE=0", strstr(why, "SLUICE_GPU_SPARSE=0") ? 0 : 1, 0);
            int touched = 0;
            for (int i = 0; i < 24; i++) touched += m->kv_tokens[2040 + i] != -7;
            report("refusal", "R8 nothing was touched (position, token ids)", (m->n_past == before ? 0 : 1) + touched, 0);
            fprintf(stderr, "refusal message: %s\n", why);
        }
        reset_state(m);
    }
    scenario(m, "37 tokens + 16 steps", ids, 37, N_STEPS);
    scenario(m, "120 tokens", ids, N, 0);
    fprintf(stderr, failures ? "sycl_q4fwd: %d FAILED\n" : "sycl_q4fwd: PASS\n", failures);
    return failures ? 1 : 0;
}
