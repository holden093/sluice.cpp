// LP-B0: checks the draft kernels of src/sycl/kernels_lp.hpp on a SYCL device (carl: the OpenCL CPU device) against host references.
//   lp_kernels_test [SCORES_FILE]    SCORES_FILE: SLUICE_TEST_DUMP_IDX_SCORES records of the tiny model (layer 3 is used) for the top-k on real scores
// Exit 0 when every check passes. Build: source /opt/intel/oneapi/setvars.sh; icpx -fsycl -O2 -std=c++17 -Isrc/sycl tools/lp_kernels_test.cpp -o lp_kernels_test
//   run: ONEAPI_DEVICE_SELECTOR=opencl:cpu ./lp_kernels_test scores
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <vector>

#include "kernels_lp.hpp"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

static sycl::queue Q{sycl::default_selector_v, sycl::property::queue::in_order{}};
template <class T> static T *dev(size_t n) { T *p = sycl::malloc_shared<T>(n ? n : 1, Q); if (!p) { puts("alloc"); exit(2); } return p; }

static uint16_t to_h(float f) { return sycl::bit_cast<uint16_t>(sycl::half(f)); }
static float from_h(uint16_t h) { return static_cast<float>(sycl::bit_cast<sycl::half>(h)); }

// host: by-id top-k of the visible scores, ascending
static std::vector<int> host_topk(const float *row, int nv, int K) {
    std::vector<int> idx(nv);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return row[a] > row[b]; });
    idx.resize(std::min(K, nv));
    std::sort(idx.begin(), idx.end());
    return idx;
}

static void test_topk(const std::vector<std::vector<float>> &rows /*visible scores of token t*/, int pos0, int C, int K, const char *what) {
    const int n = (int)rows.size();
    int nb = 0;
    for (auto &r : rows) nb = std::max(nb, (int)r.size());
    const int ld = nb + 3;
    float *sc = dev<float>((size_t)n * ld);
    int *blocks = dev<int>((size_t)n * K), *count = dev<int>(n);
    for (int t = 0; t < n; t++) {
        for (int b = 0; b < ld; b++) sc[(size_t)t * ld + b] = b < (int)rows[t].size() ? rows[t][b] : -INFINITY;
    }
    lp::idx_topk(Q, sc, blocks, count, n, pos0, C, ld, K);
    Q.wait();
    int bad = 0, asc = 0;
    for (int t = 0; t < n; t++) {
        const int nv = (pos0 + t + 1) / C;
        const std::vector<int> want = host_topk(sc + (size_t)t * ld, nv, K);
        const bool same = count[t] == (int)want.size() && std::equal(want.begin(), want.end(), blocks + (size_t)t * K);
        bad += !same;
    }
    CHECK(bad == 0, "%s: %d of %d tokens differ from the by-id host top-k (ascending ids, lower id wins a tie)", what, bad, n);
    (void)asc;
    printf("topk %-34s tokens %d  K %d  differ %d\n", what, n, K, bad);
    sycl::free(sc, Q); sycl::free(blocks, Q); sycl::free(count, Q);
}

int main(int argc, char **argv) {
    printf("device: %s\n", Q.get_device().get_info<sycl::info::device::name>().c_str());
    std::mt19937 g(7);
    // ---- rope
    {
        const int n = 5, H = 4, D = 128, n_rot = 64;
        float *x = dev<float>((size_t)n * H * D), *rope = dev<float>((size_t)n * (n_rot / 2) * 2);
        std::vector<float> x0((size_t)n * H * D);
        for (auto &v : x0) v = (float)((int)(g() % 2001) - 1000) / 500.0f;
        memcpy(x, x0.data(), x0.size() * 4);
        for (int t = 0; t < n; t++) for (int i = 0; i < n_rot / 2; i++) { const float a = 0.01f * (t + 1) * (i + 1); rope[((size_t)t * (n_rot / 2) + i) * 2] = std::cos(a); rope[((size_t)t * (n_rot / 2) + i) * 2 + 1] = std::sin(a); }
        lp::idx_rope(Q, x, rope, n, H, D, n_rot);
        Q.wait();
        double worst = 0;
        for (int t = 0; t < n; t++) for (int h = 0; h < H; h++) for (int i = 0; i < D; i++) {
            const float *in = &x0[((size_t)t * H + h) * D];
            double want = in[i];
            if (i < n_rot / 2) want = (double)in[i] * rope[((size_t)t * (n_rot / 2) + i) * 2] - (double)in[i + n_rot / 2] * rope[((size_t)t * (n_rot / 2) + i) * 2 + 1];
            else if (i < n_rot) { const int j = i - n_rot / 2; want = (double)in[j] * rope[((size_t)t * (n_rot / 2) + j) * 2 + 1] + (double)in[i] * rope[((size_t)t * (n_rot / 2) + j) * 2]; }
            worst = std::max(worst, std::fabs(x[((size_t)t * H + h) * D + i] - want));
        }
        CHECK(worst < 1e-6, "rope: largest deviation %.3g", worst);
        printf("rope  worst abs deviation %.3g\n", worst);
    }
    // ---- score
    {
        const int n = 6, H = 4, D = 128, C = 4, nb = 90, ld = 96, pos0 = 300;
        float *q = dev<float>((size_t)n * H * D), *sc = dev<float>((size_t)n * ld);
        uint16_t *pool = dev<uint16_t>((size_t)nb * D);
        for (size_t i = 0; i < (size_t)n * H * D; i++) q[i] = (float)((int)(g() % 2001) - 1000) / 700.0f;
        for (size_t i = 0; i < (size_t)nb * D; i++) pool[i] = to_h((float)((int)(g() % 2001) - 1000) / 700.0f);
        lp::idx_score(Q, q, pool, sc, n, pos0, C, nb, ld, H, D);
        Q.wait();
        double worst = 0;
        int inf_bad = 0;
        for (int t = 0; t < n; t++) {
            const int nv = (pos0 + t + 1) / C;
            for (int b = 0; b < ld; b++) {
                const float got = sc[(size_t)t * ld + b];
                if (b >= nv || b >= nb) { inf_bad += !(got == -INFINITY); continue; }
                double want = 0, mag = 0;  // mag: the sum of the absolute products, the scale of float32 rounding of the sums
                for (int h = 0; h < H; h++) {
                    double d = 0;
                    for (int i = 0; i < D; i++) { const double pr = (double)q[((size_t)t * H + h) * D + i] * from_h(pool[(size_t)b * D + i]); d += pr; mag += std::fabs(pr); }
                    want += (d > 0 ? d : 0) / std::sqrt((double)D);
                }
                worst = std::max(worst, std::fabs(got - want) / (mag / std::sqrt((double)D)));
            }
        }
        CHECK(inf_bad == 0, "score: %d invisible entries are not -inf", inf_bad);
        CHECK(worst < 2e-6, "score: worst deviation relative to the sum of the absolute products %.3g", worst);
        printf("score worst deviation / sum|products| %.3g  invisible not -inf: %d\n", worst, inf_bad);
    }
    // ---- top-k: random, tie-heavy, dense, and the tiny model's real scores
    {
        std::uniform_real_distribution<float> u(0.0f, 10.0f);
        std::vector<std::vector<float>> rows;
        for (int t = 0; t < 40; t++) { rows.emplace_back(); for (int b = 0; b < 700; b++) rows.back().push_back(u(g)); }
        test_topk(rows, 4 * 700 - 1 - 39 + 0, 4, 512, "random 700 blocks K 512");
        rows.clear();
        for (int t = 0; t < 40; t++) { rows.emplace_back(); for (int b = 0; b < 700; b++) rows.back().push_back((float)(g() % 16) * 0.5f); }
        test_topk(rows, 4 * 700 - 1 - 39, 4, 512, "16 levels (ties) K 512");
        rows.clear();
        for (int t = 0; t < 40; t++) { rows.emplace_back(); for (int b = 0; b < 300; b++) rows.back().push_back((float)(g() % 3)); }
        test_topk(rows, 4 * 300 - 1 - 39, 4, 8, "3 levels (zeros and ties) K 8");
        rows.clear();
        for (int t = 0; t < 30; t++) { rows.emplace_back(); for (int b = 0; b < 12; b++) rows.back().push_back(u(g)); }
        test_topk(rows, 4 * 3 - 1, 4, 8, "dense: fewer blocks than K");
        if (argc > 1) {
            FILE *f = fopen(argv[1], "rb");
            std::map<int, std::vector<float>> by_pos;
            int head[3];
            while (f && fread(head, 4, 3, f) == 3) {
                std::vector<float> v((size_t)head[2]);
                if (fread(v.data(), 4, v.size(), f) != v.size()) break;
                if (head[0] == 3) by_pos[head[1]] = v;
            }
            if (f) fclose(f);
            std::vector<std::vector<float>> real;
            const int pos0 = by_pos.begin()->first;
            int expect = pos0;
            for (auto &kv : by_pos) { if (kv.first != expect) break; real.push_back(kv.second); expect++; }
            CHECK(real.size() > 100, "no real scores");
            test_topk(real, pos0, 4, 8, "tiny model layer 3 (real scores)");
        }
    }
    // ---- cells
    {
        const int n = 12, C = 4, K = 8, pos0 = 36;
        const int max_cells = K * C + C - 1;
        int *blocks = dev<int>((size_t)n * K), *count = dev<int>(n), *cells = dev<int>((size_t)n * max_cells), *cnt = dev<int>(n);
        for (int t = 0; t < n; t++) { count[t] = K; for (int j = 0; j < K; j++) blocks[(size_t)t * K + j] = j * 1 + t % 3; }
        lp::idx_cells(Q, blocks, count, cells, cnt, n, pos0, C, K);
        Q.wait();
        int bad = 0;
        for (int t = 0; t < n; t++) {
            std::vector<int> want;
            const int pos = pos0 + t, nv = (pos + 1) / C;
            for (int j = 0; j < K; j++) for (int i = 0; i < C; i++) want.push_back(blocks[(size_t)t * K + j] * C + i);
            for (int c = nv * C; c <= pos; c++) want.push_back(c);
            bad += cnt[t] != (int)want.size() || !std::equal(want.begin(), want.end(), cells + (size_t)t * max_cells);
        }
        CHECK(bad == 0, "cells: %d tokens differ", bad);
        printf("cells tokens %d differ %d\n", n, bad);
    }
    // ---- attention over a list
    {
        const int n = 3, kvh = 2, heads = 8 * kvh, D = 256, n_ctx = 300, max_cells = 80;
        float *q = dev<float>((size_t)n * heads * D), *out = dev<float>((size_t)n * heads * D);
        uint16_t *kk = dev<uint16_t>((size_t)kvh * n_ctx * D), *vv = dev<uint16_t>((size_t)kvh * (D / 32) * n_ctx * 32);
        int *cells = dev<int>((size_t)n * max_cells), *cnt = dev<int>(n);
        for (size_t i = 0; i < (size_t)n * heads * D; i++) q[i] = (float)((int)(g() % 2001) - 1000) / 400.0f;
        for (size_t i = 0; i < (size_t)kvh * n_ctx * D; i++) kk[i] = to_h((float)((int)(g() % 2001) - 1000) / 600.0f);
        for (size_t i = 0; i < (size_t)kvh * (D / 32) * n_ctx * 32; i++) vv[i] = to_h((float)((int)(g() % 2001) - 1000) / 500.0f);
        for (int t = 0; t < n; t++) {
            std::vector<int> all(n_ctx);
            std::iota(all.begin(), all.end(), 0);
            std::shuffle(all.begin(), all.end(), g);
            cnt[t] = t == 0 ? 1 : t == 1 ? 37 : max_cells;  // one cell, a few, many
            std::sort(all.begin(), all.begin() + cnt[t]);
            std::copy(all.begin(), all.begin() + cnt[t], cells + (size_t)t * max_cells);
        }
        lp::attn_list(Q, q, kk, vv, cells, cnt, out, n, kvh, n_ctx, max_cells);
        Q.wait();
        double worst = 0;
        for (int t = 0; t < n; t++) for (int head = 0; head < heads; head++) {
            const int kh = head / 8;
            std::vector<double> s(cnt[t]);
            double m = -1e300;
            for (int j = 0; j < cnt[t]; j++) {
                const int c = cells[(size_t)t * max_cells + j];
                double d = 0;
                for (int i = 0; i < D; i++) d += (double)q[((size_t)t * heads + head) * D + i] * from_h(kk[((size_t)kh * n_ctx + c) * D + i]);
                s[j] = d / 16.0;
                m = std::max(m, s[j]);
            }
            double l = 0;
            for (int j = 0; j < cnt[t]; j++) { s[j] = std::exp(s[j] - m); l += s[j]; }
            for (int i = 0; i < D; i++) {
                double o = 0, mag = 0;
                for (int j = 0; j < cnt[t]; j++) {
                    const int c = cells[(size_t)t * max_cells + j];
                    const double pr = s[j] * from_h(vv[(((size_t)kh * (D / 32) + i / 32) * n_ctx + c) * 32 + i % 32]);
                    o += pr;
                    mag += std::fabs(pr);
                }
                worst = std::max(worst, std::fabs(out[((size_t)t * heads + head) * D + i] - o / l) / (mag / l));
            }
        }
        CHECK(worst < 1e-5, "attn_list: worst deviation relative to sum|p v| %.3g", worst);
        printf("attn_list worst deviation / sum|p v| %.3g\n", worst);
    }
    printf("%d failures\n", fails);
    return fails ? 1 : 0;
}
