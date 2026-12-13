// LP-B0: host references of the GPU top-k candidates for the indexer's block selection (B1), run against libstdc++'s std::partial_sort (the reference's order; sluice's CPU had the same order until LP-B1-tie and now takes `byid`).
//   bisection  (ArcAngel, MIT, src/qwen4.cpp:4237-4311): the threshold is found by bisection over the bits of the float scores (monotone key), the picks are every score above it
//              and then the scores equal to it, in the order that the work-items reach them. On the GPU that order is the atomic order; here it is modelled as ascending block id
//              ("bisect_id"), descending ("bisect_rev") and a seeded shuffle ("bisect_rnd"), the three being possible runs of the same kernel.
//   radix      (basalt, MIT, (c) 2026 Jesus Gulfo; qsa_topk_part.cu, partitioned radix top-k adapted from NInfer, Apache-2.0: attribution): an MSD radix select over the same key,
//              4 passes of 8 bits (a histogram, the digit where the running count reaches k); the ties are taken by block id.
//   byid       the total order (score descending, block id ascending), by sorting: what a deterministic tie rule means.
// All of them pick the same SET whenever the k-th and (k+1)-th largest scores differ; they differ from partial_sort only through the ties at the boundary.
// usage:  topk_candidates selftest
//         topk_candidates scores K FILE...        FILE: SLUICE_TEST_DUMP_IDX_SCORES records (int32 layer, position, number of blocks, float32 scores)
//         topk_candidates refdump PREFIX K BLOCK   the score arrays of a llama.cpp reference dump (PREFIX.tensors and .tensors.idx, records indexer_score-L [n_pool, tokens]): the real
//                                                  model at 8K or 20K tokens; the rows are used as they are (already padded and masked), only the sparse positions
//         topk_candidates random N K LEVELS TRIALS SEED   random scores of N blocks (LEVELS 0: continuous; else that many distinct values: a tie-heavy case)
// Scores are padded with -inf to a multiple of 64 and at least 64 (the CPU's n_pool); a -inf pick is dropped, as model_idx.c does.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// ---- the candidates ------------------------------------------------------------------------------------------------------------------------------

// order-preserving map float -> uint32 (NaN not expected; -0 == +0 mapped alike would be wrong, so +0 and -0 get their natural keys: scores here are sums of relu, never -0)
static uint32_t key_of(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// the picks of the bisection: every key above the threshold, then the keys equal to it in `tie_order` (indices of the entries equal to the threshold, in the order they arrive)
static std::vector<int> pick_bisect(const std::vector<float> &s, int k, int order /*0 id, 1 reverse, 2 shuffled*/, uint32_t seed) {
    const int n = (int)s.size();
    std::vector<uint32_t> key(n);
    for (int i = 0; i < n; i++) key[i] = key_of(s[i]);
    // the largest T with count(key >= T) >= k, by bisection on the 32 bits of the key
    uint32_t lo = 0, hi = 0xffffffffu;  // invariant: count(key >= lo) >= k; the answer is in [lo, hi]
    while (lo < hi) {
        const uint32_t mid = (uint32_t)((uint64_t)lo + ((uint64_t)hi - lo + 1) / 2);  // 64-bit: hi - lo + 1 is 2^32 on the first step
        int c = 0;
        for (int i = 0; i < n; i++) c += key[i] >= mid;
        if (c >= k) lo = mid; else hi = mid - 1;
    }
    const uint32_t T = lo;
    std::vector<int> above, ties;
    for (int i = 0; i < n; i++) {
        if (key[i] > T) above.push_back(i);
        else if (key[i] == T) ties.push_back(i);
    }
    if (order == 1) std::reverse(ties.begin(), ties.end());
    if (order == 2) std::shuffle(ties.begin(), ties.end(), std::mt19937(seed));
    std::vector<int> out = above;
    for (size_t j = 0; j < ties.size() && (int)out.size() < k; j++) out.push_back(ties[j]);
    return out;
}

static std::vector<int> pick_radix(const std::vector<float> &s, int k) {
    const int n = (int)s.size();
    std::vector<uint32_t> key(n);
    for (int i = 0; i < n; i++) key[i] = key_of(s[i]);
    uint32_t prefix = 0, mask = 0;
    int need = k;  // entries still to find among those whose key matches the prefix
    for (int pass = 0; pass < 4; pass++) {
        const int shift = 24 - 8 * pass;
        int hist[256] = {0};
        for (int i = 0; i < n; i++)
            if ((key[i] & mask) == prefix) hist[(key[i] >> shift) & 255]++;
        int d = 255, above = 0;
        for (; d > 0 && above + hist[d] < need; d--) above += hist[d];  // the digit at which the running count from the top reaches `need`
        need -= above;
        prefix |= (uint32_t)d << shift;
        mask |= 255u << shift;
    }
    // prefix is the full key of the k-th score; `need` of the entries equal to it are taken, by block id
    std::vector<int> out;
    for (int i = 0; i < n; i++) if (key[i] > prefix) out.push_back(i);
    for (int i = 0; i < n && need > 0; i++) if (key[i] == prefix) { out.push_back(i); need--; }
    return out;
}

static std::vector<int> pick_byid(const std::vector<float> &s, int k) {
    std::vector<int> idx(s.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return s[a] > s[b]; });  // stable: equal scores keep ascending id
    idx.resize(k);
    return idx;
}

// the reference's order (llama.cpp ggml top_k): what libstdc++'s partial_sort keeps at equal scores
static std::vector<int> pick_ref(const std::vector<float> &s, int k) {
    std::vector<int> idx(s.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return s[a] > s[b]; });
    idx.resize(k);
    return idx;
}

static std::vector<int> drop_inf(std::vector<int> v, const std::vector<float> &s) {
    std::vector<int> out;
    for (int i : v) if (s[i] > -INFINITY) out.push_back(i);
    std::sort(out.begin(), out.end());
    return out;
}

// ---- the comparison ----------------------------------------------------------------------------------------------------------------------------

struct Stats {
    long pairs = 0, boundary_ties = 0;
    long differ_ref[5] = {0};         // set differs from partial_sort: bisect_id, bisect_rev, bisect_rnd, radix, byid
    long differ_ref_no_tie[5] = {0};  // ... with no tie at the boundary: must be 0
    long differ_byid[4] = {0};        // set differs from byid: bisect_id, bisect_rev, bisect_rnd, radix
    long nondeterministic = 0;        // bisect_rev or bisect_rnd differ from bisect_id
};
static const char *NAMES[5] = {"bisect_id", "bisect_rev", "bisect_rnd", "radix", "byid"};

static void one(const std::vector<float> &visible, int k, uint32_t seed, Stats &st, bool pad = true) {
    std::vector<float> s = visible;
    const int n_pool = pad ? std::max(64, (int)((visible.size() + 1 + 63) / 64 * 64)) : (int)visible.size();
    s.resize(n_pool, -INFINITY);
    const int kk = std::min(k, n_pool);
    // the k-th and (k+1)-th largest, to see a tie at the boundary
    std::vector<float> sorted = s;
    std::sort(sorted.begin(), sorted.end(), std::greater<float>());
    const bool tie = kk < (int)sorted.size() && sorted[kk - 1] == sorted[kk];
    st.pairs++;
    st.boundary_ties += tie;
    const std::vector<int> ref = drop_inf(pick_ref(s, kk), s);
    const std::vector<int> c[5] = {drop_inf(pick_bisect(s, kk, 0, seed), s), drop_inf(pick_bisect(s, kk, 1, seed), s), drop_inf(pick_bisect(s, kk, 2, seed), s),
                                   drop_inf(pick_radix(s, kk), s), drop_inf(pick_byid(s, kk), s)};
    for (int i = 0; i < 5; i++) {
        if (c[i] != ref) { st.differ_ref[i]++; if (!tie) st.differ_ref_no_tie[i]++; }
        if (i < 4 && c[i] != c[4]) st.differ_byid[i]++;
    }
    if (c[1] != c[0] || c[2] != c[0]) st.nondeterministic++;
}

static void report(const char *what, const Stats &st) {
    printf("%s: pairs %ld  exact ties at the boundary %ld (%.4g%%)\n", what, st.pairs, st.boundary_ties, 100.0 * (double)st.boundary_ties / (double)std::max(st.pairs, 1L));
    for (int i = 0; i < 5; i++)
        printf("  %-10s set differs from partial_sort (libstdc++): %ld  (of which with no tie at the boundary: %ld)%s\n", NAMES[i], st.differ_ref[i], st.differ_ref_no_tie[i],
               i < 4 ? "" : "   <- the by-id rule against the reference");
    for (int i = 0; i < 4; i++) printf("  %-10s set differs from the by-id rule: %ld\n", NAMES[i], st.differ_byid[i]);
    printf("  pairs where the tie order of the bisection changes the set: %ld\n", st.nondeterministic);
}

static int run_selftest() {
    int fails = 0;
    auto check = [&](bool ok, const char *what) { if (!ok) { printf("FAIL: %s\n", what); fails++; } };
    // no ties: every candidate and partial_sort agree
    std::vector<float> a = {5, 1, 9, 3, 7, 2, 8, 0.5f, 4, 6};
    check(drop_inf(pick_bisect(a, 4, 0, 1), a) == drop_inf(pick_byid(a, 4), a), "bisect without ties");
    check(drop_inf(pick_radix(a, 4), a) == (std::vector<int>{2, 4, 6, 9}), "radix without ties picks the 4 largest {2,4,6,9}");
    check(drop_inf(pick_ref(a, 4), a) == (std::vector<int>{2, 4, 6, 9}), "partial_sort without ties");
    // a tie at the boundary: 7 at ids 1 and 3 and 5, k = 3 with 9 and 8 above: one of the three 7s
    std::vector<float> t = {1, 7, 2, 7, 9, 7, 8, 0};
    check(drop_inf(pick_byid(t, 3), t) == (std::vector<int>{1, 4, 6}), "by-id takes the lowest id among the ties");
    check(drop_inf(pick_radix(t, 3), t) == (std::vector<int>{1, 4, 6}), "radix takes the lowest id among the ties");
    check(drop_inf(pick_bisect(t, 3, 0, 1), t) == (std::vector<int>{1, 4, 6}), "bisect in id order");
    check(drop_inf(pick_bisect(t, 3, 1, 1), t) == (std::vector<int>{4, 5, 6}), "bisect in reverse arrival order takes the last tie");
    // the running count reaches k exactly at a digit boundary of the radix; and k equal to the number of entries
    std::vector<float> pw = {1, 2, 4, 8, 16, 32, 64, 128};
    check(drop_inf(pick_radix(pw, 3), pw) == (std::vector<int>{5, 6, 7}), "radix when the count reaches k exactly at a digit");
    check(drop_inf(pick_radix(pw, 4), pw) == (std::vector<int>{4, 5, 6, 7}), "radix, 4 of the powers of two");
    check(drop_inf(pick_bisect(pw, 8, 0, 1), pw) == (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7}), "bisect when k is the number of entries");
    check(drop_inf(pick_bisect(pw, 3, 0, 1), pw) == (std::vector<int>{5, 6, 7}), "bisect, 3 of the powers of two");
    // zero scores: all ties at 0 (relu), more than k of them
    std::vector<float> z(100, 0.0f);
    z[10] = 3.0f;
    check(drop_inf(pick_radix(z, 8), z) == (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 10}), "radix over zeros: the 7 lowest ids and the one positive");
    check(drop_inf(pick_byid(z, 8), z) == drop_inf(pick_radix(z, 8), z), "by-id equals radix over zeros");
    // negative scores and -inf padding
    std::vector<float> m = {-2, -1, -3, -INFINITY, -0.5f, -INFINITY};
    check(drop_inf(pick_radix(m, 3), m) == (std::vector<int>{0, 1, 4}), "radix over negatives");
    check(drop_inf(pick_bisect(m, 3, 0, 1), m) == (std::vector<int>{0, 1, 4}), "bisect over negatives");
    // random agreement of the by-id rule, the radix and the bisection in id order on 2000 arrays with many ties
    std::mt19937 g(5);
    int bad = 0;
    for (int trial = 0; trial < 2000; trial++) {
        const int n = 20 + (int)(g() % 200), k = 1 + (int)(g() % 16), levels = 2 + (int)(g() % 40);
        std::vector<float> v(n);
        for (auto &x : v) x = (float)(g() % levels) * 0.25f - 1.0f;
        if (drop_inf(pick_radix(v, k), v) != drop_inf(pick_byid(v, k), v) || drop_inf(pick_bisect(v, k, 0, 1), v) != drop_inf(pick_byid(v, k), v)) bad++;
    }
    check(bad == 0, "radix and bisect(id) equal the by-id rule on random tie-heavy arrays");
    printf("%d failures\n", fails);
    return fails ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && !strcmp(argv[1], "selftest")) return run_selftest();
    if (argc >= 4 && !strcmp(argv[1], "scores")) {
        const int k = atoi(argv[2]);
        Stats all;
        for (int f = 3; f < argc; f++) {
            FILE *fp = fopen(argv[f], "rb");
            if (!fp) { perror(argv[f]); return 2; }
            Stats st;
            int head[3];
            uint32_t seed = 1;
            while (fread(head, sizeof(int), 3, fp) == 3) {
                std::vector<float> v((size_t)head[2]);
                if (fread(v.data(), sizeof(float), v.size(), fp) != v.size()) break;
                one(v, k, seed++, st);
            }
            fclose(fp);
            report(argv[f], st);
            all.pairs += st.pairs; all.boundary_ties += st.boundary_ties; all.nondeterministic += st.nondeterministic;
            for (int i = 0; i < 5; i++) { all.differ_ref[i] += st.differ_ref[i]; all.differ_ref_no_tie[i] += st.differ_ref_no_tie[i]; }
            for (int i = 0; i < 4; i++) all.differ_byid[i] += st.differ_byid[i];
        }
        report("ALL", all);
        return 0;
    }
    if (argc >= 5 && !strcmp(argv[1], "refdump")) {
        const std::string prefix = argv[2];
        const int k = atoi(argv[3]), block = atoi(argv[4]);
        FILE *idx = fopen((prefix + ".tensors.idx").c_str(), "r"), *dat = fopen((prefix + ".tensors").c_str(), "rb");
        if (!idx || !dat) { perror("open"); return 2; }
        char name[128];
        long long n0, n1, n2, n3, bytes, off;
        std::vector<int> next_pos(64, 0);
        Stats st;
        uint32_t seed = 1;
        while (fscanf(idx, "%127s %lld %lld %lld %lld %lld %lld", name, &n0, &n1, &n2, &n3, &bytes, &off) == 7) {
            if (strncmp(name, "indexer_score-", 14)) continue;
            const int layer = atoi(name + 14), n_pool = (int)n0, n_tok = (int)n1;
            std::vector<float> all((size_t)n_pool * (size_t)n_tok);
            fseek(dat, (long)off, SEEK_SET);
            if (fread(all.data(), sizeof(float), all.size(), dat) != all.size()) { fprintf(stderr, "short read\n"); return 2; }
            for (int t = 0; t < n_tok; t++) {
                const int pos = next_pos[layer] + t;
                if ((pos + 1) / block <= k) continue;  // dense
                std::vector<float> row(all.begin() + (size_t)t * (size_t)n_pool, all.begin() + (size_t)(t + 1) * (size_t)n_pool);
                one(row, k, seed++, st, false);
            }
            next_pos[layer] += n_tok;
        }
        report(argv[2], st);
        return 0;
    }
    if (argc >= 7 && !strcmp(argv[1], "random")) {
        const int n = atoi(argv[2]), k = atoi(argv[3]), levels = atoi(argv[4]), trials = atoi(argv[5]);
        std::mt19937 g((uint32_t)atoi(argv[6]));
        Stats st;
        std::uniform_real_distribution<float> u(0.0f, 10.0f);
        for (int t = 0; t < trials; t++) {
            std::vector<float> v((size_t)n);
            for (auto &x : v) x = levels ? (float)(g() % (unsigned)levels) * (10.0f / (float)levels) : u(g);
            one(v, k, (uint32_t)t + 1, st);
        }
        char what[96];
        snprintf(what, sizeof what, "random n=%d k=%d levels=%d", n, k, levels);
        report(what, st);
        return 0;
    }
    fprintf(stderr, "usage: topk_candidates selftest | scores K FILE... | refdump PREFIX K BLOCK | random N K LEVELS TRIALS SEED\n");
    return 2;
}
