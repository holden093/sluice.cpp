// KO-BF16: every configuration of sluice's own BF16 GEMM (src/sycl/kernels_bf16.hpp) against a reference computed on the host, the addition order between configurations, batch invariance,
// the rule that picks a configuration and the switch in sk_mm. In a JIT build on a machine without a matrix engine the file kernels_bf16.cpp is built with the plain-loop matrix operations
// (SK_BF16_EMULATE, cmake/ko_bf16.cmake): that checks the addressing, the block and tile indexing, the tails, the local-memory staging and the split-K, not the matrix instructions, their
// operand layout in hardware, registers or speed. Skips (77) without a usable device (tests/sycl_cpu_dev.cpp).
#include "sycl/sycl_dev.hpp"
#include "sycl/sycl_kernels.h"
extern "C" {
#include "gguf.h"
#include "sycl/sycl_mem.h"
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int failed;

static uint16_t bf_bits(float x) { // round to nearest even, ggml's NaN rule (as the kernels' rounding)
    uint32_t u;
    memcpy(&u, &x, 4);
    return (uint16_t)((u & 0x7fffffffu) > 0x7f800000u ? (u >> 16) | 64u : (u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}
static float bf_val(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

struct Problem {
    int n_rows, n_in, n;
    uint16_t *w;          // shared, [n_rows][n_in]
    float *x, *y;         // shared, [n][n_in], [n][n_rows] and a guard row
    std::vector<double> ref; // [n][n_rows]
};

static const int GUARD = 64;

static Problem make(int n_rows, int n_in, int n, unsigned seed) {
    Problem p = {n_rows, n_in, n, nullptr, nullptr, nullptr, {}};
    p.w = (uint16_t *)sy_alloc_shared((size_t)n_rows * n_in * 2);
    p.x = (float *)sy_alloc_shared((size_t)n * n_in * 4);
    p.y = (float *)sy_alloc_shared(((size_t)n * n_rows + GUARD) * 4);
    srand(seed);
    for (size_t i = 0; i < (size_t)n_rows * n_in; i++) p.w[i] = bf_bits(((float)rand() / (float)RAND_MAX - 0.5f) * 0.25f);
    for (size_t i = 0; i < (size_t)n * n_in; i++) p.x[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 3.4641f;
    // the reference over at most 24 members and 96 rows chosen from both ends and the tile edges (the whole product would dominate the test's time)
    p.ref.assign((size_t)n * n_rows, NAN);
    std::vector<int> ms, rs;
    for (int m = 0; m < n; m++)
        if (m < 3 || m >= n - 3 || (m % 64) >= 62 || (m % 64) < 2 || m % 17 == 5) ms.push_back(m);
    for (int r = 0; r < n_rows; r++)
        if (r < 10 || r >= n_rows - 10 || (r % 32) == 31 || r % 29 == 3) rs.push_back(r);
    std::vector<float> xr(n_in);
    for (int m : ms) {
        for (int k = 0; k < n_in; k++) xr[k] = bf_val(bf_bits(p.x[(size_t)m * n_in + k]));
        for (int r : rs) {
            double s = 0;
            for (int k = 0; k < n_in; k++) s += (double)xr[k] * (double)bf_val(p.w[(size_t)r * n_in + k]);
            p.ref[(size_t)m * n_rows + r] = s;
        }
    }
    return p;
}

static void drop(Problem &p) { sy_free(p.w); sy_free(p.x); sy_free(p.y); }

// max |y - ref| / max |ref| over the sampled outputs; also every output must have been written (NaN otherwise) and the guard untouched
static double run_check(Problem &p, int v, std::vector<float> *out) {
    for (size_t i = 0; i < (size_t)p.n * p.n_rows + GUARD; i++) p.y[i] = NAN;
    sk_bf16_own_variant(v, p.w, (size_t)p.n_in * 2, p.x, p.y, p.n_in, p.n_rows, p.n);
    sk_wait();
    double dmax = 0, rmax = 0;
    size_t unwritten = 0, over = 0;
    for (size_t i = 0; i < (size_t)p.n * p.n_rows; i++) {
        if (std::isnan(p.y[i])) unwritten++;
        if (std::isnan(p.ref[i])) continue;
        rmax = std::max(rmax, fabs(p.ref[i]));
        dmax = std::max(dmax, fabs((double)p.y[i] - p.ref[i]));
    }
    for (int i = 0; i < GUARD; i++) over += !std::isnan(p.y[(size_t)p.n * p.n_rows + i]);
    if (out) out->assign(p.y, p.y + (size_t)p.n * p.n_rows);
    if (unwritten || over || std::isnan(dmax)) return INFINITY;
    return dmax / rmax;
}

int main() {
    fprintf(stderr, "sycl_bf16: matrix operations: %s\n",
#ifdef SK_BF16_EMULATE
            "plain loops (no matrix engine under test)"
#else
            "joint_matrix"
#endif
    );
#ifndef SK_BF16_EMULATE
    // the library's own queue needs the GPU: ask before anything is allocated on it
    if (!sy_available()) { fprintf(stderr, "no Level Zero GPU (%s): skipped\n", sy_error()); return 77; }
#endif
    const int nv = sk_bf16_own_variants();
    // rows x n_in x n: the engine's classes scaled down (32 x 2048; 260 x 8192; 512 x 2048; 8192 x 256; 2048 x 512), one real size, and tails (rows not a multiple of 8, a K block tail,
    // members not a multiple of 16 or 64)
    const int shapes[][3] = {{32, 2048, 200}, {260, 8192, 70}, {512, 2048, 64}, {8192, 256, 72}, {2048, 512, 65}, {100, 192, 130}, {41, 320, 129}, {8, 64, 64}, {8192, 2048, 64}};
    for (const auto &s : shapes) {
        Problem p = make(s[0], s[1], s[2], 100u + (unsigned)s[0]);
        std::vector<float> first;
        for (int v = 0; v < nv; v++) {
            std::vector<float> y;
            const double rel = run_check(p, v, &y);
            const bool split = strncmp(sk_bf16_own_variant_name(v), "splitk", 6) == 0;
            const char *why = "";
            bool ok = rel <= 1e-5;
            // the direct and the local-memory kernels add in the same order: bit for bit the same
            if (!split) {
                if (first.empty()) first = y;
                else if (memcmp(first.data(), y.data(), y.size() * 4) != 0) { ok = false; why = " (bits differ from the first configuration)"; }
            }
            // batch invariance: a member's row of the whole batch is its row in a batch of 64 or in the shorter batch
            if (ok && p.n > 64) {
                const int n0 = 64;
                const int full = p.n;
                p.n = n0;
                for (size_t i = 0; i < (size_t)n0 * p.n_rows; i++) p.y[i] = NAN;
                sk_bf16_own_variant(v, p.w, (size_t)p.n_in * 2, p.x, p.y, p.n_in, p.n_rows, n0);
                sk_wait();
                p.n = full;
                if (memcmp(p.y, y.data(), (size_t)n0 * p.n_rows * 4) != 0) { ok = false; why = " (the first 64 members differ between a batch of 64 and the whole batch)"; }
            }
            if (!ok) { printf("FAIL %d x %d, %d inputs, '%s': max diff / max %g%s\n", s[0], s[1], s[2], sk_bf16_own_variant_name(v), rel, why); failed++; }
        }
        printf("shape %d x %d, %d inputs: checked %d configurations; picked '%s'\n", s[0], s[1], s[2], nv, sk_bf16_own_variant_name(sk_bf16_own_pick(s[0], s[1])));
        drop(p);
    }
    // the picking rule on the engine's shapes
    const struct { int rows, n_in; const char *want; } picks[] = {{32, 2048, "splitk8 4x4 grf256"}, {260, 8192, "splitk4 4x4 grf256"}, {8192, 256, "direct 4x4 grf256"}, {2048, 512, "direct 4x4 grf256"},
                                                                  {8192, 2048, "direct 4x4 grf256"}, {2048, 4096, "direct 4x4 grf256"}, {512, 2048, "direct 4x4 grf256"}};
    for (const auto &c : picks)
        if (strcmp(sk_bf16_own_variant_name(sk_bf16_own_pick(c.rows, c.n_in)), c.want)) { printf("FAIL pick %d x %d: '%s', want '%s'\n", c.rows, c.n_in, sk_bf16_own_variant_name(sk_bf16_own_pick(c.rows, c.n_in)), c.want); failed++; }
    // the switch: off by default; on, sk_mm sends a large BF16 product to these kernels
    unsetenv("SLUICE_BF16_OWN");
    if (sk_bf16_own_on()) { printf("FAIL: the switch is on without SLUICE_BF16_OWN\n"); failed++; }
    setenv("SLUICE_BF16_OWN", "0", 1);
    if (sk_bf16_own_on()) { printf("FAIL: SLUICE_BF16_OWN=0 turns the switch on\n"); failed++; }
    setenv("SLUICE_BF16_OWN", "10", 1);
    if (sk_bf16_own_on()) { printf("FAIL: SLUICE_BF16_OWN=10 turns the switch on\n"); failed++; }
    setenv("SLUICE_BF16_OWN", "2", 1);
    if (sk_bf16_own_on()) { printf("FAIL: SLUICE_BF16_OWN=2 turns the switch on\n"); failed++; }
    setenv("SLUICE_BF16_OWN", "1", 1);
    {
        Problem p = make(512, 2048, 64, 7);
        for (size_t i = 0; i < (size_t)p.n * p.n_rows; i++) p.y[i] = NAN;
        sk_mm(T_BF16, p.w, (size_t)p.n_in * 2, p.x, nullptr, nullptr, p.y, p.n_in, p.n_rows, p.n);
        sk_wait();
        double dmax = 0, rmax = 0;
        for (size_t i = 0; i < (size_t)p.n * p.n_rows; i++)
            if (!std::isnan(p.ref[i])) { rmax = std::max(rmax, fabs(p.ref[i])); dmax = std::max(dmax, fabs((double)p.y[i] - p.ref[i])); }
        if (sk_mm_bf16_last() != SK_MMPATH_OWN || !(dmax / rmax <= 1e-5)) { printf("FAIL switch: sk_mm took path %d, max diff / max %g\n", sk_mm_bf16_last(), dmax / rmax); failed++; }
        drop(p);
    }
    sk_bf16_own_reset();
    printf(failed ? "FAILED\n" : "ok\n");
    return failed ? 1 : 0;
}
