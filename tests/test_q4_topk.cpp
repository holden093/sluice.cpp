// Q4.6: model_topk (src/model_topk.c) against std::partial_sort itself, on arrays with many equal scores (and -inf entries, as the reference's padded score arrays have):
// the k picked entries must be the same SET as the standard library's, so that a tie at the boundary of the selection keeps the entries the reference keeps.
#include "../src/model_topk.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static unsigned long long rng = 88172645463325252ull;
static unsigned rnd() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (unsigned)(rng >> 16); }

int main() {
    int cases = 0, bad = 0;
    for (int trial = 0; trial < 4000; trial++) {
        const int n = 1 + (int)(rnd() % 700);
        const int k = 1 + (int)(rnd() % (unsigned)n);
        const int levels = 1 + (int)(rnd() % 40); // few distinct values: many ties
        std::vector<float> score(n);
        for (int i = 0; i < n; i++) {
            const unsigned r = rnd() % 100;
            score[i] = r < 12 ? -INFINITY : (float)(rnd() % (unsigned)levels) * 0.25f;
        }
        std::vector<int> ref(n), mine(n);
        for (int i = 0; i < n; i++) ref[i] = i;
        std::partial_sort(ref.begin(), ref.begin() + k, ref.end(), [&](int a, int b) { return score[a] > score[b]; });
        model_topk(score.data(), n, k, mine.data());
        std::vector<int> a(ref.begin(), ref.begin() + k), b(mine.begin(), mine.begin() + k);
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        cases++;
        if (a != b) { if (bad < 5) printf("FAIL: n %d k %d levels %d: the sets differ\n", n, k, levels); bad++; }
    }
    // the shape of the reference's arrays: padded to a multiple of 64 with -inf, 512 picked
    for (int n : {576, 640, 4160, 8256}) {
        std::vector<float> score(n, -INFINITY);
        for (int i = 0; i < n - 70; i++) score[i] = (float)(rnd() % 90) * 0.5f;
        const int k = std::min(n, 512);
        std::vector<int> ref(n), mine(n);
        for (int i = 0; i < n; i++) ref[i] = i;
        std::partial_sort(ref.begin(), ref.begin() + k, ref.end(), [&](int x, int y) { return score[x] > score[y]; });
        model_topk(score.data(), n, k, mine.data());
        std::vector<int> a(ref.begin(), ref.begin() + k), b(mine.begin(), mine.begin() + k);
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        cases++;
        if (a != b) { printf("FAIL: padded array of %d entries: the sets differ\n", n); bad++; }
    }
    printf(bad ? "q4_topk: %d of %d cases FAILED\n" : "q4_topk: %d cases, PASS\n", bad ? bad : cases, cases);
    return bad != 0;
}
