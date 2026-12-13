// Q4.6, LP-B1-tie: model_topk (src/model_topk.c) takes the k first entries of the total order (score descending, block id ascending), the GPU selection's rule:
// crafted exact ties at the boundary, then random arrays with many equal scores (and -inf entries, as the padded score arrays have) against std::stable_sort.
#include "../src/model_topk.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static unsigned long long rng = 88172645463325252ull;
static unsigned rnd() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (unsigned)(rng >> 16); }

static int cases = 0, bad = 0;

static std::vector<int> picks(const std::vector<float> &score, int k) {
    std::vector<int> t(score.size());
    model_topk(score.data(), (int)score.size(), k, t.data());
    t.resize((size_t)std::min(k, (int)score.size()));
    std::sort(t.begin(), t.end());
    return t;
}

static void expect(const std::vector<float> &score, int k, const std::vector<int> &want, const char *what) {
    cases++;
    if (picks(score, k) != want) { if (bad++ < 8) printf("FAIL: %s\n", what); }
}

static void by_id(const std::vector<float> &score, int k, const char *what) {
    std::vector<int> ref(score.size());
    for (size_t i = 0; i < ref.size(); i++) ref[i] = (int)i;
    std::stable_sort(ref.begin(), ref.end(), [&](int a, int b) { return score[(size_t)a] > score[(size_t)b]; });
    ref.resize((size_t)std::min(k, (int)ref.size()));
    std::sort(ref.begin(), ref.end());
    expect(score, k, ref, what);
}

static std::vector<int> range(int n) {
    std::vector<int> v((size_t)n);
    for (int i = 0; i < n; i++) v[(size_t)i] = i;
    return v;
}

int main() {
    expect({1, 7, 2, 7, 9, 7, 8, 0}, 3, {1, 4, 6}, "three equal scores for one place: the lowest id");
    expect({1, 7, 2, 7, 9, 7, 8, 0}, 4, {1, 3, 4, 6}, "three equal scores for two places: the two lowest ids");
    expect({5, 5, 5, 5, 5, 5, 5, 5, 5, 5}, 4, range(4), "all equal: ids 0 to 3");
    expect(std::vector<float>(576, 0.0f), 512, range(512), "576 zeros, k 512: ids 0 to 511");
    {
        std::vector<float> z(100, 0.0f);
        z[10] = 3.0f;
        z[99] = 3.0f;
        expect(z, 8, {0, 1, 2, 3, 4, 5, 10, 99}, "zeros and two positives, k 8");
    }
    expect({2, -INFINITY, 2, -INFINITY}, 3, {0, 1, 2}, "-inf entries: the lowest id");
    expect({3, 1, 2}, 0, {}, "k 0");
    expect({3, 1, 2}, 9, {0, 1, 2}, "k over n");
    for (int trial = 0; trial < 4000; trial++) {
        const int n = 1 + (int)(rnd() % 700);
        const int k = 1 + (int)(rnd() % (unsigned)n);
        const int levels = 1 + (int)(rnd() % 40); // few distinct values: many ties
        std::vector<float> score((size_t)n);
        for (int i = 0; i < n; i++) {
            const unsigned r = rnd() % 100;
            score[(size_t)i] = r < 12 ? -INFINITY : (float)(rnd() % (unsigned)levels) * 0.25f - (trial % 3 ? 0.0f : 3.0f);
        }
        by_id(score, k, "random tie-heavy array");
    }
    for (int n : {576, 640, 4160, 8256}) {
        std::vector<float> score((size_t)n, -INFINITY);
        for (int i = 0; i < n - 70; i++) score[(size_t)i] = (float)(rnd() % 90) * 0.5f;
        by_id(score, 512, "padded array, 512 picked");
    }
    printf(bad ? "q4_topk: %d of %d cases FAILED\n" : "q4_topk: %d cases, PASS\n", bad ? bad : cases, cases);
    return bad != 0;
}
