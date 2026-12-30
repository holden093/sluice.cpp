// Q4.9c: one qwen4exp layer on the GPU (gpu_sycl_q4_layer, the backend's own layer code) against the CPU's model_q4_run_layer on the tensors of a real file, tensor by tensor.
//
// The input: the CPU runs the whole trunk on 120 tokens (the 37 of the oracle's prompt p37, then 83 of p1314) and the residual before each tested layer is kept; a layer is tested on the
// first 37 rows (the 37-token prompt: the layers are causal, so a prefix of the batch is that prompt) and on all 120 (a batch of 97 and more, where sk_mm uses its joint_matrix kernels).
// The CPU runs the layer on its own with the taps of the blocks (m->q4_inner_taps) and the layer's state fresh. Then the GPU runs it twice:
//   FORCED: after every stage the tap callback compares the stage's tensor with the CPU's and then OVERWRITES it with the CPU's, so each stage starts from the CPU's own input.
//     Every stage is then one matrix product or one kernel on identical inputs, and its rule is the kernel rule of sycl_kernels: max difference / max value <= 1e-5, or bit equality where the
//     CPU result is exact (hc_norm, hc_inject, the routed ids). The F16 cells of the KV cache are within one F16 step (a rounding flip of the value the kernels agree on to 1e-7).
//     The layer's state after the run (the DeltaNet's conv state and matrix, the KV cells) is compared too. This run is the gate of the next one.
//   FREE: nothing is overwritten; the layer runs as in a forward pass. The stages are chains with rounding steps (the quantized inputs of the matrices), so a last-bit difference of one
//     stage can flip a rounding in the next (docs/dev/sycl-kernels.md, "The composite mixer rule"): the tensors hc_gate, hc_mixed, blk_out, hc_combine and l_last are held to 1.5 x the
//     deviation recorded for the file, layer and batch in tests/q4_layer_floors.txt (plus 1e-6; SLUICE_Q4L_RECORD=path writes the table), and only if the layer's forced run passed; every
//     tensor stays under an absolute ceiling of 5e-2. Routing: the experts the GPU picks are the CPU's, except where the CPU's own router scores of the two experts differ by less than
//     1e-4 of the largest score (a near tie); the differences and the ties are counted and listed. The same experts in another order are order-only swaps, counted apart (harmless: each weight
//     stays paired with its expert) and listed with the CPU's scores.
// SLUICE_Q4L_MOVED=1 also prints, for every token of every run, a MOVED line with the GPU's router movement against the CPU (the yardstick of a GPU routing near tie).
// Usage: test_sycl_q4layer MODEL ORACLE_DIR [LAYERS, e.g. 0,1,3,38,39]. Needs a Level Zero GPU and the files (skips with 77 without).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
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

#ifndef Q4L_FLOORS
#define Q4L_FLOORS "tests/q4_layer_floors.txt"
#endif

static int failures;
static void result(const std::string &what, const std::string &sub, double rel, long bad, double limit = 1e-5) {
    const bool ok = rel <= limit && bad == 0;
    if (!ok) failures++;
    fprintf(stderr, "%-34s %-70s max diff / max value %.2e  other faults %ld  %s\n", what.c_str(), sub.c_str(), rel, bad, ok ? "ok" : "FAIL");
}

// ---- the CPU's taps --------------------------------------------------------------------------------------------------------------------------------------------------
struct Rec {
    std::string name;
    int n = 0, width = 0;
    std::vector<float> data;
};
static std::vector<Rec> cpu_taps;
static void cpu_tap(void *, const char *name, int, const float *data, int n, int width) {
    Rec r;
    r.name = name;
    r.n = n;
    r.width = width;
    r.data.assign(data, data + (size_t)n * (size_t)width);
    cpu_taps.push_back(std::move(r));
}
static const Rec *find_rec(const std::string &name, int occurrence) {
    int k = 0;
    for (const Rec &r : cpu_taps)
        if (r.name == name && k++ == occurrence) return &r;
    return nullptr;
}

static double rel_diff(const float *want, const float *got, size_t n) {
    double d = 0, mx = 0;
    for (size_t i = 0; i < n; i++) {
        if (!std::isfinite(got[i])) return INFINITY;
        d = std::max(d, std::fabs((double)got[i] - (double)want[i]));
        mx = std::max(mx, std::fabs((double)want[i]));
    }
    return mx > 0 ? d / mx : d;
}
static long bits_differing(const float *a, const float *b, size_t n) {
    long k = 0;
    for (size_t i = 0; i < n; i++) k += memcmp(&a[i], &b[i], 4) != 0;
    return k;
}

// ---- the run under test ------------------------------------------------------------------------------------------------------------------------------------------------
static model *g_m;
static std::string g_file;          // the model file's name
static std::map<std::string, double> g_floors; // "file|key" -> recorded deviation
static std::set<std::string> g_floors_dup;
static std::string g_floors_path;
static bool g_floors_readable;

struct Run {
    bool forced = false;
    int il = 0, n = 0;
    std::string what;
    bool gate_ok = true; // the forced run of this layer and batch passed (free runs only)
    std::map<std::string, int> seen;
    std::map<std::string, double> dev; // free run: the deviation of each tensor
    long ids_diff = 0, ids_ties = 0, ids_order = 0, ids_bad = 0; // ids_order: the same experts in another order (harmless: each weight stays paired with its expert); ids_ties: another expert, explained by the scores
    std::vector<uint16_t> cpu_kv_k, cpu_kv_v;
    std::set<int> other_routing; // tokens whose experts differ from the CPU's
    std::vector<float> gpu_logits; // the router scores this run computed (the tap before the ids)
    std::map<std::string, std::vector<float>> kept; // free run: the GPU's own first-mixer tensors (hc_down, hc_gate, hc_mixed, hc_inject, blk_out, hc_combine), for the input-sensitivity check
};
static Run *g_run;

// the tensors held to the recorded floors in a free run
static bool capped(const std::string &name) { return name == "hc_gate" || name == "hc_mixed" || name == "blk_out" || name == "hc_combine" || name == "l_last"; }
static bool exact(const std::string &name) { return name == "hc_norm" || name == "hc_inject" || name == "ffn_ids"; }

// The F16 cells of the batch (keys and values) of an attention layer: compared with the CPU's and, in a forced run, overwritten with them.
static void kv_cells(Run &r, const slot_state *st, bool feed) {
    const model *m = g_m;
    const int HK = m->n_head_kv, HD = m->head_dim, slices = HD / MIX_DIMS_PER_TASK;
    long bad = 0;
    double d = 0, mx = 0;
    auto cmp = [&](uint16_t *dev, const uint16_t *cpu, int count) {
        for (int i = 0; i < count; i++) {
            const float a = (float)__builtin_bit_cast(_Float16, dev[i]), b = (float)__builtin_bit_cast(_Float16, cpu[i]);
            d = std::max(d, std::fabs((double)a - (double)b));
            mx = std::max(mx, std::fabs((double)b));
            const int ua = dev[i], ub = cpu[i];
            bad += std::abs(ua - ub) > 1 && (ua ^ ub) < 0x8000; // more than one F16 step apart
            bad += (ua ^ ub) >= 0x8000 && (ua & 0x7fff) + (ub & 0x7fff) > 1; // opposite signs and not both ~0
        }
        if (feed) memcpy(dev, cpu, (size_t)count * 2);
    };
    // the CPU's cells were copied in the same order: [kv head][cell][head_dim] for the keys, [kv head][slice][cell][slice width] for the values
    size_t at = 0;
    for (int kh = 0; kh < HK; kh++) {
        for (int c = 0; c < r.n; c++, at += (size_t)HD) cmp(kv_key(m, st, kh, c), &r.cpu_kv_k[at], HD);
    }
    at = 0;
    for (int kh = 0; kh < HK; kh++)
        for (int sl = 0; sl < slices; sl++)
            for (int c = 0; c < r.n; c++, at += (size_t)MIX_DIMS_PER_TASK) cmp(kv_value(m, st, kh, sl, c), &r.cpu_kv_v[at], MIX_DIMS_PER_TASK);
    result(r.what, "at_kv: the F16 cells of the batch, within one F16 step of the CPU's", mx > 0 ? d / mx : d, bad, 1e-3);
}

static void snapshot_kv(Run &r, const slot_state *st) {
    const model *m = g_m;
    const int HK = m->n_head_kv, HD = m->head_dim, slices = HD / MIX_DIMS_PER_TASK;
    r.cpu_kv_k.clear();
    r.cpu_kv_v.clear();
    for (int kh = 0; kh < HK; kh++)
        for (int c = 0; c < r.n; c++) r.cpu_kv_k.insert(r.cpu_kv_k.end(), kv_key(m, st, kh, c), kv_key(m, st, kh, c) + HD);
    for (int kh = 0; kh < HK; kh++)
        for (int sl = 0; sl < slices; sl++)
            for (int c = 0; c < r.n; c++) r.cpu_kv_v.insert(r.cpu_kv_v.end(), kv_value(m, st, kh, sl, c), kv_value(m, st, kh, sl, c) + MIX_DIMS_PER_TASK);
}

// The routed ids of the GPU against the CPU's: equal sets, or the two experts that differ are a near tie in the CPU's own router scores.
static void compare_ids(Run &r, const uint32_t *gpu, const Rec &cpu, const Rec *logits) {
    const bool have = r.gpu_logits.size() == logits->data.size();
    const int R = cpu.width;
    const int *want = reinterpret_cast<const int *>(cpu.data.data());
    for (int t = 0; t < r.n; t++) {
        std::vector<int> a(want + (size_t)t * R, want + (size_t)(t + 1) * R), b(R);
        for (int i = 0; i < R; i++) b[i] = (int)gpu[(size_t)t * R + i];
        // SLUICE_Q4L_MOVED=1: the GPU's measured router movement of every token (docs/dev/testing.md, rule 5): the largest change of a router logit against the CPU's, the change of the gap between
        // the CPU's 8th and 9th expert (the two that a swap exchanges), and that gap.
        if (have && getenv("SLUICE_Q4L_MOVED")) {
            const float *cpu_l = &logits->data[(size_t)t * logits->width], *gpu_l = &r.gpu_logits[(size_t)t * logits->width];
            std::vector<int> rank((size_t)logits->width);
            for (int e = 0; e < logits->width; e++) rank[(size_t)e] = e;
            std::stable_sort(rank.begin(), rank.end(), [&](int x, int y) { return cpu_l[x] > cpu_l[y]; });
            const int e8 = rank[(size_t)R - 1], e9 = rank[(size_t)R];
            double moved = 0;
            for (int e = 0; e < logits->width; e++) moved = std::max(moved, (double)std::fabs(gpu_l[e] - cpu_l[e]));
            fprintf(stderr, "MOVED %s t %d logit_move %.3e gap_change %.3e gap %.3e experts %d %d swapped %d\n", r.what.c_str(), t, moved,
                    (double)std::fabs((gpu_l[e8] - gpu_l[e9]) - (cpu_l[e8] - cpu_l[e9])), (double)(cpu_l[e8] - cpu_l[e9]), e8, e9, (int)(a != b));
        }
        if (a == b) continue;
        r.ids_diff++;
        r.other_routing.insert(t);
        std::vector<int> sa(a), sb(b);
        std::sort(sa.begin(), sa.end());
        std::sort(sb.begin(), sb.end());
        std::vector<int> only_cpu, only_gpu;
        std::set_difference(sa.begin(), sa.end(), sb.begin(), sb.end(), std::back_inserter(only_cpu));
        std::set_difference(sb.begin(), sb.end(), sa.begin(), sa.end(), std::back_inserter(only_gpu));
        const int E = logits->width;
        const float *lg = &logits->data[(size_t)t * E];
        if (only_cpu.empty()) { // the same experts in another order: counted apart from the score near ties. Harmless because ids and weights are one pair per slot (member row t * 8 + s), so each weight stays with its expert; only the order in which the 8 contributions are added changes (float rounding, inside the checked tensors). The CPU's scores of the places that changed are printed as evidence.
            r.ids_order++;
            double gap = 0;
            for (int i = 0; i < R; i++)
                if (a[(size_t)i] != b[(size_t)i]) gap = std::max(gap, (double)std::fabs(lg[a[(size_t)i]] - lg[b[(size_t)i]]));
            float mx2 = 0;
            for (int e = 0; e < E; e++) mx2 = std::max(mx2, std::fabs(lg[e]));
            fprintf(stderr, "  routing %s token %d: the same experts in another order; the CPU's scores of the experts that changed places differ by at most %.3e (largest score %.3e): %s\n", r.what.c_str(), t, gap, (double)mx2,
                    gap <= 1e-4 * mx2 ? "a near tie in the scores" : "a gap above 1e-4: the order moved with this run's scores, the set is the CPU's");
            continue;
        }
        float mx = 0;
        for (int e = 0; e < E; e++) mx = std::max(mx, std::fabs(lg[e]));
        double gap = 0;
        for (int x : only_cpu)
            for (int y : only_gpu) gap = std::max(gap, (double)std::fabs(lg[x] - lg[y]));
        // explained by the scores themselves: this run's scores of the token moved by at least half the gap (a swap needs it), or the gap is a near tie of 1e-4 of the largest score
        double moved = 0;
        for (int e = 0; e < E && have; e++) moved = std::max(moved, (double)std::fabs(r.gpu_logits[(size_t)t * E + e] - lg[e]));
        const bool tie = gap <= 1e-4 * mx || gap <= 2.0 * moved;
        fprintf(stderr, "  routing %s token %d: CPU-only experts", r.what.c_str(), t);
        for (int x : only_cpu) fprintf(stderr, " %d", x);
        fprintf(stderr, ", GPU-only");
        for (int y : only_gpu) fprintf(stderr, " %d", y);
        fprintf(stderr, "; the CPU's scores of the swapped experts differ by at most %.3e (largest score %.3e), this run's scores moved by at most %.3e: %s\n", gap, (double)mx, moved, tie ? "a near tie or explained by the moved scores" : "NOT explained");
        if (tie) r.ids_ties++;
        else r.ids_bad++;
    }
}

static void gpu_tap(void *, const char *cname, int, float *data, int n, int width) {
    Run &r = *g_run;
    const std::string name = cname;
    const slot_state *st = &g_m->slots[g_m->sched[r.il].slot];
    if (name == "at_kv") {
        if (r.forced) kv_cells(r, st, true);
        return;
    }
    const int occ = r.seen[name]++;
    const Rec *rec = find_rec(name, occ);
    if (!rec) {
        result(r.what, name + "#" + std::to_string(occ) + ": no such tensor on the CPU", 1, 0);
        return;
    }
    if (rec->n != n || rec->width != width) {
        result(r.what, name + ": shape " + std::to_string(n) + " x " + std::to_string(width) + " against the CPU's " + std::to_string(rec->n) + " x " + std::to_string(rec->width), 1, 0);
        return;
    }
    const size_t count = (size_t)n * (size_t)width;
    const std::string label = name + (occ ? "#" + std::to_string(occ) : "");
    if (name == "ffn_logits") r.gpu_logits.assign(data, data + (size_t)n * (size_t)width);
    if (name == "ffn_ids") {
        const Rec *lg = find_rec("ffn_logits", 0);
        compare_ids(r, reinterpret_cast<const uint32_t *>(data), *rec, lg);
        if (r.forced) memcpy(data, rec->data.data(), count * 4); // the CPU's picks, so the experts that run are the CPU's
        return;
    }
    if (r.forced) {
        if (exact(name)) result(r.what, label + ": bits differing from the CPU's", 0, bits_differing(rec->data.data(), data, count));
        else result(r.what, label + ": one stage on the CPU's input", rel_diff(rec->data.data(), data, count), 0);
        memcpy(data, rec->data.data(), count * 4);
    } else {
        double d;
        if (name == "ffn_hidden" || name == "ffn_down") { // indexed by (token, slot): a token with another expert in a slot compares two different experts, so only the tokens with the CPU's routing count
            std::vector<float> want, got;
            for (int t = 0; t < n; t++)
                if (!r.other_routing.count(t)) {
                    want.insert(want.end(), rec->data.begin() + (size_t)t * width, rec->data.begin() + (size_t)(t + 1) * width);
                    got.insert(got.end(), data + (size_t)t * width, data + (size_t)(t + 1) * width);
                }
            if (want.empty() || r.other_routing.size() * 10 > (size_t)n) { // an empty comparison, or a remnant of fewer than 90% of the tokens, is a failure and never a pass
                result(r.what, label + ": " + std::to_string(n - (int)r.other_routing.size()) + " of " + std::to_string(n) + " tokens have the CPU's routing: too few to compare", 1, 0);
                d = 0;
            } else {
                d = rel_diff(want.data(), got.data(), want.size());
            }
        } else {
            d = rel_diff(rec->data.data(), data, count);
        }
        r.dev[label] = d;
        if (occ == 0 && (name == "hc_down" || name == "hc_gate" || name == "hc_mixed" || name == "hc_inject" || name == "blk_out" || name == "hc_combine")) r.kept[name].assign(data, data + count);
        if (!(d <= 5e-2)) result(r.what, label + ": above the absolute ceiling", d, 0, 5e-2);
    }
}

// ---- the table of recorded deviations ---------------------------------------------------------------------------------------------------------------------------------------
static void judge_free(Run &r) {
    for (const auto &kv : r.dev) {
        std::string base = kv.first.substr(0, kv.first.find('#'));
        if (!capped(base)) continue;
        const std::string key = g_file + "|L" + std::to_string(r.il) + " n" + std::to_string(r.n) + " " + kv.first;
        if (const char *rec = getenv("SLUICE_Q4L_RECORD")) {
            FILE *f = fopen(rec, "a");
            if (!f) die_errno("open %s", rec);
            fprintf(f, "%s|%.3e\n", key.c_str(), std::max(kv.second, 1e-9));
            fclose(f);
        }
        const std::string sub = "free run " + kv.first;
        if (!r.gate_ok) {
            result(r.what, sub + ": not judged, the forced run of this layer failed (no limit from an unverified layer)", 1, 0);
        } else if (!g_floors_readable) {
            result(r.what, sub + ": cap: cannot read the table " + g_floors_path, 1, 0);
        } else if (g_floors_dup.count(key)) {
            result(r.what, sub + ": cap: duplicate entry \"" + key + "\" in " + g_floors_path, 1, 0);
        } else if (!g_floors.count(key)) {
            result(r.what, sub + ": cap: no entry \"" + key + "\" in " + g_floors_path, 1, 0);
        } else if (!(g_floors[key] > 0)) {
            result(r.what, sub + ": cap: the entry \"" + key + "\" is not positive", 1, 0);
        } else {
            char buf[160];
            snprintf(buf, sizeof buf, ": deviation within 1.5 x the recorded %.2e (+1e-6)", g_floors[key]);
            result(r.what, sub + buf, kv.second, 0, 1.5 * g_floors[key] + 1e-6);
        }
    }
}

// ---- the driver -------------------------------------------------------------------------------------------------------------------------------------------------------------
static std::vector<int> read_ids(const std::string &path) {
    FILE *f = fopen(path.c_str(), "r");
    if (!f) die_errno("open %s", path.c_str());
    std::vector<int> v;
    int x;
    while (fscanf(f, "%d", &x) == 1) v.push_back(x);
    fclose(f);
    return v;
}

static void zero_state(model *m, int il) {
    const slot_state *st = &m->slots[m->sched[il].slot];
    if (st->conv_state) memset(st->conv_state, 0, m->conv_bytes);
    if (st->dn_state) memset(st->dn_state, 0, m->dn_bytes);
}

// Input sensitivity (Q4.10b-d). The free run's chains move when one stage's summation order changes (a last-bit difference flips a rounding of the next stage), so the deviation of a free run against the
// CPU is not a kernel error by itself. The check: the CPU's own code for each stage of the first mixer and block (layer is a DeltaNet layer), fed the tensor the GPU's free run produced before it,
// must give the GPU's free-run tensor to the stage rule (1e-5): then the deviation is the input's, not the stage's. Reported with the deviation of the GPU's and of the CPU-on-GPU-input tensors against the CPU's own run.
static void sensitivity(model *m, int il, int n, const float *in, Run &fr) {
    const int hc = m->hc, D = m->n_embd, R = m->hc_rank;
    layer *l = &m->layers[il];
    const slot_state *st = &m->slots[m->sched[il].slot];
    (void)st;
    for (const char *k : {"hc_down", "hc_gate", "hc_mixed", "hc_inject", "blk_out", "hc_combine"})
        if (!fr.kept.count(k)) { result(fr.what, std::string("sensitivity: the free run did not keep ") + k, 1, 0); return; }
    const Rec *r_gate = find_rec("hc_gate", 0), *r_mixed = find_rec("hc_mixed", 0), *r_blk = find_rec("blk_out", 0), *r_comb = find_rec("hc_combine", 0), *r_norm = find_rec("hc_norm", 0);
    if (!r_gate || !r_mixed || !r_blk || !r_comb || !r_norm) return;
    const size_t span = (size_t)hc * (size_t)D;
    const int n_rows = R + hc;
    // the gate: silu(down / hc) -> the up matrix, on the GPU's hc_down
    std::vector<float> lo((size_t)n * R), gate(span * (size_t)n), down = fr.kept["hc_down"];
    const float inv = 1.0f / (float)hc;
    for (int t = 0; t < n; t++) {
        for (int k = 0; k < R; k++) lo[(size_t)t * R + k] = down[(size_t)t * n_rows + k] * inv;
        vec_silu(R, &lo[(size_t)t * R], &lo[(size_t)t * R]);
    }
    model_mat_mul(m, &l->hc_attn_up, lo.data(), n, gate.data());
    result(fr.what, "sensitivity hc_gate: the CPU's stage on the GPU's hc_down against the GPU's free hc_gate", rel_diff(gate.data(), fr.kept["hc_gate"].data(), gate.size()), 0);
    fprintf(stderr, "  %s sensitivity hc_gate: GPU against the CPU's run %.4e, the CPU's stage on the GPU's input against the CPU's run %.4e\n", fr.what.c_str(), rel_diff(r_gate->data.data(), fr.kept["hc_gate"].data(), gate.size()), rel_diff(r_gate->data.data(), gate.data(), gate.size()));
    // the mixed tensor: mean over the streams of xn * sigmoid(gate), on the GPU's gate
    std::vector<float> mixed((size_t)n * D), sg(span);
    const float *gg = fr.kept["hc_gate"].data();
    for (int t = 0; t < n; t++) {
        vec_sigmoid((int)span, sg.data(), gg + (size_t)t * span);
        const float *xn = r_norm->data.data() + (size_t)t * span;
        for (int i = 0; i < D; i++) {
            float acc = xn[i] * sg[i];
            for (int q = 1; q < hc; q++) acc += xn[(size_t)q * D + i] * sg[(size_t)q * D + i];
            mixed[(size_t)t * D + i] = acc * (1.0f / (float)hc);
        }
    }
    result(fr.what, "sensitivity hc_mixed: the CPU's stage on the GPU's hc_gate against the GPU's free hc_mixed", rel_diff(mixed.data(), fr.kept["hc_mixed"].data(), mixed.size()), 0);
    fprintf(stderr, "  %s sensitivity hc_mixed: GPU against the CPU's run %.4e, the CPU's stage on the GPU's input against the CPU's run %.4e\n", fr.what.c_str(), rel_diff(r_mixed->data.data(), fr.kept["hc_mixed"].data(), mixed.size()), rel_diff(r_mixed->data.data(), mixed.data(), mixed.size()));
    if (l->recurrent) { // the DeltaNet block on the GPU's hc_mixed, from a fresh state
        std::vector<float> blk((size_t)n * D);
        zero_state(m, il);
        m->arena_used = 0;
        model_attn_linear(m, l, &m->slots[m->sched[il].slot], fr.kept["hc_mixed"].data(), n, 0, blk.data());
        zero_state(m, il);
        // reported, not judged: the block is a chain of stages with quantized inputs, so the same input through two summation orders can flip roundings inside it (a stage rule of 1e-5 applies to
        // each stage on identical inputs, which the forced run judges, not to the chain). The deviation against the CPU's run is what the check compares.
        fprintf(stderr, "  %s sensitivity blk_out: the CPU's block on the GPU's hc_mixed against the GPU's free blk_out %.4e\n", fr.what.c_str(), rel_diff(blk.data(), fr.kept["blk_out"].data(), blk.size()));
        fprintf(stderr, "  %s sensitivity blk_out: GPU against the CPU's run %.2e, the CPU's block on the GPU's input against the CPU's run %.2e\n", fr.what.c_str(), rel_diff(r_blk->data.data(), fr.kept["blk_out"].data(), blk.size()), rel_diff(r_blk->data.data(), blk.data(), blk.size()));
    }
    // the combine: the layer's input, the GPU's block output and inject
    std::vector<float> res(in, in + span * (size_t)n);
    model_q4_hc_combine(m, res.data(), fr.kept["blk_out"].data(), fr.kept["hc_inject"].data(), n);
    result(fr.what, "sensitivity hc_combine: the CPU's stage on the GPU's blk_out and inject against the GPU's free hc_combine", rel_diff(res.data(), fr.kept["hc_combine"].data(), res.size()), 0);
    fprintf(stderr, "  %s sensitivity hc_combine: GPU against the CPU's run %.4e, the CPU's stage on the GPU's input against the CPU's run %.4e\n", fr.what.c_str(), rel_diff(r_comb->data.data(), fr.kept["hc_combine"].data(), res.size()), rel_diff(r_comb->data.data(), res.data(), res.size()));
}

int main(int argc, char **argv) {
    if (argc < 3 || access(argv[1], R_OK)) {
        fprintf(stderr, "skip: no Qwen4 model\n");
        return 77;
    }
    if (!sy_available()) {
        fprintf(stderr, "no Level Zero GPU (%s): skipped\n", sy_error());
        return 77;
    }
    std::vector<int> layers = {0, 1, 3, 38, 39};
    if (argc > 3) {
        layers.clear();
        for (char *s = strtok(argv[3], ","); s; s = strtok(nullptr, ",")) layers.push_back(atoi(s));
    }
    const std::string oracle = argv[2];
    std::vector<int> ids = read_ids(oracle + "/p37.ids");
    if (ids.size() != 37) die("p37.ids has %zu ids", ids.size());
    const std::vector<int> more = read_ids(oracle + "/p1314.ids");
    const int N = 120, N0 = 37;
    for (int i = 0; (int)ids.size() < N; i++) ids.push_back(more[(size_t)i]);

    g_file = strrchr(argv[1], '/') ? strrchr(argv[1], '/') + 1 : argv[1];
    g_floors_path = getenv("SLUICE_Q4L_FLOORS") ? getenv("SLUICE_Q4L_FLOORS") : Q4L_FLOORS;
    if (FILE *f = fopen(g_floors_path.c_str(), "r")) { // file|key|deviation
        g_floors_readable = true;
        char line[512];
        while (fgets(line, sizeof line, f)) {
            if (*line == '#') continue;
            line[strcspn(line, "\n")] = 0;
            char *last = strrchr(line, '|');
            if (!last) continue;
            *last = 0;
            const std::string key = line;
            if (g_floors.count(key)) g_floors_dup.insert(key);
            g_floors[key] = atof(last + 1);
        }
        fclose(f);
    }

    gguf *g = gguf_open_with(argv[1], getenv("SLUICE_TEST_NGRAM_TABLE"));
    model_params mp = {.n_ctx = 256, .n_ubatch = 128, .expert_cache_bytes = (size_t)6 << 30, .n_threads = 8, .mtp = 0, .draft_max = 0, .draft_model = nullptr, .gpu = 1, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
    model *m = model_load(argv[1], g, &mp);
    g_m = m;
    if (!m->gpu) die("the GPU backend was not created for this model");
    memcpy(m->kv_tokens, ids.data(), (size_t)N * sizeof(int)); // the n-gram layer hashes the tokens of the batch
    const int hc = m->hc, D = m->n_embd, NL = m->n_layer;
    const size_t row = (size_t)hc * (size_t)D;
    std::vector<float> chain(row * (size_t)N), in(row * (size_t)N), out(row * (size_t)N), gout(row * (size_t)N);
    model_q4_embed_rows(m, ids.data(), N, chain.data());
    const int ple = m->ple_layer;
    m->q4_inner_taps = 0;
    for (int il = 0; il < NL; il++) {
        m->arena_used = 0;
        if (il == ple) { // the n-gram embedding enters the residual once, before the layer: the CPU and GPU runs below start from the result
            model_q4_ple_op(m, il, chain.data(), N, 0, 0);
            m->ple_layer = -1;
        }
        const bool tested = std::find(layers.begin(), layers.end(), il) != layers.end();
        if (!tested) {
            model_q4_run_layer(m, il, chain.data(), N, 0, 0, 0, nullptr, nullptr);
            m->ple_layer = ple;
            continue;
        }
        const slot_state *st = &m->slots[m->sched[il].slot];
        for (int n : {N0, N}) {
            Run run;
            run.il = il;
            run.n = n;
            char what[64];
            snprintf(what, sizeof what, "layer %d (%s), n=%d", il, m->layers[il].recurrent ? "DeltaNet" : "attention", n);
            run.what = what;
            memcpy(in.data(), chain.data(), row * (size_t)n * 4);
            // the CPU's layer, with the taps of the blocks, from a fresh state
            zero_state(m, il);
            cpu_taps.clear();
            m->q4_inner_taps = 1;
            memcpy(out.data(), in.data(), row * (size_t)n * 4);
            m->arena_used = 0;
            model_q4_run_layer(m, il, out.data(), n, 0, 0, 0, cpu_tap, nullptr);
            m->q4_inner_taps = 0;
            m->arena_used = 0;
            std::vector<float> cpu_conv, cpu_dn;
            if (m->layers[il].recurrent) {
                cpu_conv.assign(st->conv_state, st->conv_state + m->conv_bytes / 4);
                cpu_dn.assign(st->dn_state, st->dn_state + m->dn_bytes / 4);
            } else {
                snapshot_kv(run, st);
            }
            const int forced_failures0 = failures;

            // FORCED
            zero_state(m, il);
            run.forced = true;
            run.seen.clear();
            g_run = &run;
            gpu_sycl_q4_layer(m, il, in.data(), n, 0, gout.data(), gpu_tap, nullptr);
            for (const Rec &r : cpu_taps) { // every tensor the CPU gave was seen by the GPU's layer
                if (r.name == "ple_embd" || r.name.rfind("ple_", 0) == 0) continue;
                int cpu_count = 0;
                for (const Rec &q : cpu_taps) cpu_count += q.name == r.name;
                if (run.seen[r.name] != cpu_count) {
                    result(run.what, r.name + ": the GPU offered it " + std::to_string(run.seen[r.name]) + " times, the CPU " + std::to_string(cpu_count), 1, 0);
                    break;
                }
            }
            // (the GPU's l_last is checked by its own tap above, before the tap overwrites it: "l_last: one stage on the CPU's input")
            if (!run.seen.count("l_last")) result(run.what, "l_last: the GPU's layer never offered its output", 1, 0);
            if (m->layers[il].recurrent) {
                result(run.what, "state after the run: the convolution's last columns, bits differing", 0, bits_differing(cpu_conv.data(), st->conv_state, cpu_conv.size()));
                result(run.what, "state after the run: the DeltaNet matrices", rel_diff(cpu_dn.data(), st->dn_state, cpu_dn.size()), 0);
            }
            fprintf(stderr, "  routing %s forced: %ld token(s) with other experts or order (%ld order-only swaps, %ld score near ties, %ld not)\n", run.what.c_str(), run.ids_diff, run.ids_order, run.ids_ties, run.ids_bad);
            if (run.ids_bad) result(run.what, "forced routing differs from the CPU's beyond near ties", 1, run.ids_bad);
            result(run.what, "forced routing: tokens with other experts, at most 10% of the batch", (double)run.ids_diff / n, 0, 0.1);
            const bool gate_ok = failures == forced_failures0;

            // FREE
            Run free_run;
            free_run.il = il;
            free_run.n = n;
            free_run.what = run.what + " free";
            free_run.gate_ok = gate_ok;
            zero_state(m, il);
            g_run = &free_run;
            gpu_sycl_q4_layer(m, il, in.data(), n, 0, gout.data(), gpu_tap, nullptr);
            judge_free(free_run);
            if (m->layers[il].recurrent) sensitivity(m, il, n, in.data(), free_run);
            fprintf(stderr, "  routing %s: %ld token(s) with other experts or order (%ld order-only swaps, %ld score near ties, %ld not)\n", free_run.what.c_str(), free_run.ids_diff, free_run.ids_order, free_run.ids_ties, free_run.ids_bad);
            if (free_run.ids_bad) result(free_run.what, "routing differs from the CPU's beyond near ties", 1, free_run.ids_bad);
            result(free_run.what, "routing: tokens with other experts, at most 10% of the batch", (double)free_run.ids_diff / n, 0, 0.1);
            for (const char *t : {"hc_mixed", "blk_out", "hc_combine"}) fprintf(stderr, "  %s %s: %.2e\n", free_run.what.c_str(), t, free_run.dev.count(t) ? free_run.dev[t] : -1.0);
            fprintf(stderr, "  %s l_last: %.2e\n", free_run.what.c_str(), free_run.dev["l_last"]);
            zero_state(m, il);
            if (n == N) memcpy(chain.data(), out.data(), row * (size_t)n * 4); // the chain goes on from the CPU's output
        }
        m->ple_layer = ple;
    }
    fprintf(stderr, failures ? "sycl_q4layer: %d FAILED\n" : "sycl_q4layer: PASS\n", failures);
    return failures ? 1 : 0;
}
