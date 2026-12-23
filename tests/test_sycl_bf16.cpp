// KO-BF16: every configuration of sluice's own BF16 GEMM (src/sycl/kernels_bf16.hpp) against a reference computed on the host, the addition order between configurations, batch invariance,
// the rule that picks a configuration, the scratch reservation of the engine (KO-BF16-TUNE F1; K0: with blocks that exist before the reserve) and the switch in sk_mm. In a JIT build on a machine without a matrix engine the file kernels_bf16.cpp is built with the plain-loop matrix operations
// (SK_BF16_EMULATE, cmake/ko_bf16.cmake): that checks the addressing, the block and tile indexing, the tails, the local-memory staging and the split-K, not the matrix instructions, their
// operand layout in hardware, registers or speed. Skips (77) without a usable device (tests/sycl_cpu_dev.cpp).
// "test_sycl_bf16 over" and "over_part" (ctests sycl_bf16_over, sycl_bf16_over_part): a request above the reservation must die with the message that names both sizes.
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
#include <string>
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

// KO-BF16-TUNE K0: sk_bf16_own_last() must name the configuration that the last product ran (want), or -1 after a reset (want -1)
static void check_last(const char *where, int n_rows, int n_in, int n, int want) {
    const int got = sk_bf16_own_last();
    if (got != want) { printf("FAIL last: %s, %d x %d, %d inputs: sk_bf16_own_last() = %d, want %d\n", where, n_rows, n_in, n, got, want); failed++; }
}

// KO-BF16-TUNE K2: E5 (configurations 9 and 10) needs 16 rows or more and 8 inputs or more; below, a direct call runs E3 (configuration 8) and sk_bf16_own_last() names 8
static int ran(int v, int n_rows, int n) { return (v == 9 || v == 10) && (n_rows < 16 || n < 8) ? 8 : v; }

// max |y - ref| / max |ref| over the sampled outputs; also every output must have been written (NaN otherwise) and the guard untouched
static double run_check(Problem &p, int v, std::vector<float> *out) {
    for (size_t i = 0; i < (size_t)p.n * p.n_rows + GUARD; i++) p.y[i] = NAN;
    sk_bf16_own_variant(v, p.w, (size_t)p.n_in * 2, p.x, p.y, p.n_in, p.n_rows, p.n);
    sk_wait();
    check_last("after sk_bf16_own_variant", p.n_rows, p.n_in, p.n, ran(v, p.n_rows, p.n));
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

static void info(sk_bf16_own_scratch &s) { sk_bf16_own_scratch_info(&s); }

// over / over_part: one product above the reservation; the process must die in sk_bf16_own_variant (the ctest matches the message). Returning is the failure.
static int over(bool part) {
    sk_bf16_own_reset();
    if (!part) {
        sk_bf16_own_reserve(sk_bf16_own_pack_bytes(512, 64), 0);
        Problem p = make(2048, 512, 65, 3);
        sk_bf16_own_variant(sk_bf16_own_pick(2048, 512), p.w, (size_t)p.n_in * 2, p.x, p.y, p.n_in, p.n_rows, p.n);
    } else {
        sk_bf16_own_reserve(sk_bf16_own_pack_bytes(8192, 70), sk_bf16_own_part_bytes(260, 8192, 64));
        Problem p = make(260, 8192, 70, 3);
        sk_bf16_own_variant(sk_bf16_own_pick(260, 8192), p.w, (size_t)p.n_in * 2, p.x, p.y, p.n_in, p.n_rows, p.n);
    }
    sk_wait();
    printf("FAIL: a request above the reservation of the %s did not stop the process\n", part ? "split-K partials" : "packed inputs");
    return 1;
}

int main(int argc, char **argv) {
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
    if (argc > 1) {
        if (!strcmp(argv[1], "over")) return over(false);
        if (!strcmp(argv[1], "over_part")) return over(true);
        fprintf(stderr, "usage: test_sycl_bf16 [over|over_part]\n");
        return 2;
    }
    const int nv = sk_bf16_own_variants();
    check_last("at the start, before any product", 0, 0, 0, -1); // the first read of the process
    // rows x n_in x n: the engine's classes scaled down (32 x 2048; 260 x 8192; 512 x 2048; 8192 x 256; 2048 x 512), one real size, and tails (rows not a multiple of 8, a K block tail,
    // members not a multiple of 16 or 64)
    const int shapes[][3] = {{32, 2048, 200}, {260, 8192, 70}, {512, 2048, 64}, {8192, 256, 72}, {2048, 512, 65}, {100, 192, 130}, {41, 320, 129}, {8, 64, 64}, {8192, 2048, 64}};
    std::vector<Problem> kept;               // every shape's problem and the output of its picked configuration, for the reservation check below
    std::vector<std::vector<float>> picked;
    for (const auto &s : shapes) {
        Problem p = make(s[0], s[1], s[2], 100u + (unsigned)s[0]);
        std::vector<float> first;
        for (int v = 0; v < nv; v++) {
            std::vector<float> y;
            const double rel = run_check(p, v, &y);
            if (v == sk_bf16_own_pick(s[0], s[1])) picked.push_back(y);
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
                check_last("after the batch-invariance call", p.n_rows, p.n_in, n0, ran(v, p.n_rows, n0));
                p.n = full;
                if (memcmp(p.y, y.data(), (size_t)n0 * p.n_rows * 4) != 0) { ok = false; why = " (the first 64 members differ between a batch of 64 and the whole batch)"; }
            }
            if (!ok) { printf("FAIL %d x %d, %d inputs, '%s': max diff / max %g%s\n", s[0], s[1], s[2], sk_bf16_own_variant_name(v), rel, why); failed++; }
        }
        printf("shape %d x %d, %d inputs: checked %d configurations; picked '%s'\n", s[0], s[1], s[2], nv, sk_bf16_own_variant_name(sk_bf16_own_pick(s[0], s[1])));
        kept.push_back(p);
    }
    // F1: the reservation (sk_bf16_own_reserve, what gpu_create makes with the own kernels on, the default since KO-BF16-SWITCH W1). The size formulas; nothing is allocated at the reserve; both blocks are allocated once, at the
    // reserved sizes, at the first product and never again (a request exactly at the reservation passes); every shape's picked output is the one of the loop above, bit for bit; the reset frees both.
    {
        sk_bf16_own_reset();
        sk_bf16_own_scratch s0, s1, s2, s3;
        info(s0);
        if (s0.reserved || s0.pack_held || s0.part_held) { printf("FAIL reserve: after a reset reserved %d, held %zu + %zu\n", s0.reserved, s0.pack_held, s0.part_held); failed++; }
        const struct { int n_in, n; size_t want; } packs[] = {{8192, 200, 4194304}, {4096, 5256, 43515904}, {64, 64, 8192}};
        for (const auto &c : packs)
            if (sk_bf16_own_pack_bytes(c.n_in, c.n) != c.want) { printf("FAIL pack bytes %d values x %d: %zu, want %zu\n", c.n_in, c.n, sk_bf16_own_pack_bytes(c.n_in, c.n), c.want); failed++; }
        const struct { int rows, n_in, n; size_t want; } parts[] = {{260, 8192, 70, 291200}, {32, 2048, 200, 204800}, {8192, 2048, 64, 0}, {260, 8192, 1314, 5466240}};
        for (const auto &c : parts)
            if (sk_bf16_own_part_bytes(c.rows, c.n_in, c.n) != c.want) { printf("FAIL part bytes %d x %d at %d: %zu, want %zu\n", c.rows, c.n_in, c.n, sk_bf16_own_part_bytes(c.rows, c.n_in, c.n), c.want); failed++; }
        size_t P = 0, Q = 0;
        for (const auto &s : shapes) {
            P = std::max(P, sk_bf16_own_pack_bytes(s[1], s[2]));
            Q = std::max(Q, sk_bf16_own_part_bytes(s[0], s[1], s[2]));
        }
        if (P != 2097152 || Q != 291200) { printf("FAIL reserve: the largest requests of the shapes are %zu + %zu, want 2097152 + 291200\n", P, Q); failed++; }
        sk_bf16_own_reserve(P, Q);
        info(s1);
        if (!s1.reserved || s1.pack_reserved != P || s1.part_reserved != Q || s1.pack_held || s1.part_held || s1.allocs != s0.allocs || s1.frees != s0.frees) {
            printf("FAIL reserve: after the reserve reserved %d (%zu + %zu), held %zu + %zu, %ld allocations and %ld frees more (want 0 and 0)\n", s1.reserved, s1.pack_reserved, s1.part_reserved,
                   s1.pack_held, s1.part_held, s1.allocs - s0.allocs, s1.frees - s0.frees);
            failed++;
        }
        for (size_t i = 0; i < kept.size(); i++) {
            Problem &p = kept[i];
            std::vector<float> y;
            run_check(p, sk_bf16_own_pick(p.n_rows, p.n_in), &y);
            if (y.size() != picked[i].size() || memcmp(y.data(), picked[i].data(), y.size() * 4) != 0) { printf("FAIL reserve: %d x %d, %d inputs: the output differs from the one without a reservation\n", p.n_rows, p.n_in, p.n); failed++; }
            if (p.n_rows == 260 && p.n_in == 8192 && sk_bf16_own_pack_bytes(p.n_in, p.n) == P && sk_bf16_own_part_bytes(p.n_rows, p.n_in, p.n) == Q)
                printf("reserve: 260 x 8192, 70 inputs: a request of exactly the reservation (%zu + %zu bytes) passed\n", P, Q);
        }
        info(s2);
        if (s2.allocs != s0.allocs + 2 || s2.frees != s0.frees || s2.pack_held != P || s2.part_held != Q) {
            printf("FAIL reserve: after the %zu shapes %ld allocations and %ld frees more (want 2 and 0), held %zu + %zu (want %zu + %zu)\n", kept.size(), s2.allocs - s0.allocs, s2.frees - s0.frees, s2.pack_held, s2.part_held, P, Q);
            failed++;
        }
        sk_bf16_own_reset();
        // the last product before this reset ran the pick of the last kept shape (8192 x 2048, 'e3 4x4 grf256', not -1): the reset sets -1
        check_last("after the reset that follows the reservation case", 0, 0, 0, -1);
        info(s3);
        if (s3.reserved || s3.pack_held || s3.part_held || s3.frees != s0.frees + 2 || s3.allocs != s2.allocs) {
            printf("FAIL reserve: after the reset reserved %d, held %zu + %zu, %ld frees more (want 2)\n", s3.reserved, s3.pack_held, s3.part_held, s3.frees - s0.frees);
            failed++;
        }
        printf("reserve: %zu + %zu bytes reserved for the %zu shapes, %ld allocations, %ld frees from the reserve to the reset\n", P, Q, kept.size(), s3.allocs - s0.allocs, s3.frees - s0.frees);
    }
    // KO-BF16-TUNE K0 (d): a block that exists BEFORE the reserve (sk_bf16_own_reserve's two branches). Counts only through sk_bf16_own_scratch_info. A split-K shape, so that both blocks exist.
    // Smaller than the reservation: the reserve frees it (no allocation there) and the next product allocates it once at the reserved size. Larger: the reserve keeps it (no free, no allocation)
    // and raises the reservation to the held size, so that a request at the held size passes. The outputs are bit for bit those without a reservation.
    {
        Problem p = make(260, 8192, 70, 11);
        const int v = sk_bf16_own_pick(p.n_rows, p.n_in);
        sk_bf16_own_scratch a0, a1, a2, a3, b1, b2, b3;
        std::vector<float> y1, y3, yb1, yb3;
        // 1. no reservation: grow-on-demand allocates both blocks
        sk_bf16_own_reset();
        info(a0);
        const double r1 = run_check(p, v, &y1);
        info(a1);
        const size_t p0 = a1.pack_held, q0 = a1.part_held;
        if (!(r1 <= 1e-5) || a1.reserved || !p0 || !q0 || a1.allocs != a0.allocs + 2 || a1.frees != a0.frees) {
            printf("FAIL reserve-after: the product without a reservation: max diff / max %g, reserved %d, held %zu + %zu, %ld allocations and %ld frees more (want 2 and 0)\n", r1, a1.reserved, p0, q0,
                   a1.allocs - a0.allocs, a1.frees - a0.frees);
            failed++;
        }
        // 2. a reservation above both held blocks: both freed at the reserve, nothing allocated there
        const size_t P2 = 2 * p0, Q2 = 2 * q0;
        sk_bf16_own_reserve(P2, Q2);
        info(a2);
        if (!a2.reserved || a2.pack_reserved != P2 || a2.part_reserved != Q2 || a2.pack_held || a2.part_held || a2.allocs != a1.allocs || a2.frees != a1.frees + 2) {
            printf("FAIL reserve-after: a reserve of %zu + %zu above the held %zu + %zu: reserved %d (%zu + %zu), held %zu + %zu, %ld allocations and %ld frees more (want 0 and 2, held 0 + 0)\n", P2, Q2, p0,
                   q0, a2.reserved, a2.pack_reserved, a2.part_reserved, a2.pack_held, a2.part_held, a2.allocs - a1.allocs, a2.frees - a1.frees);
            failed++;
        }
        // 3. the next product allocates each block once, at the reserved size; the output is the one of step 1
        run_check(p, v, &y3);
        info(a3);
        if (a3.allocs != a2.allocs + 2 || a3.frees != a2.frees || a3.pack_held != P2 || a3.part_held != Q2) {
            printf("FAIL reserve-after: the product after the reserve: %ld allocations and %ld frees more (want 2 and 0), held %zu + %zu (want %zu + %zu)\n", a3.allocs - a2.allocs, a3.frees - a2.frees,
                   a3.pack_held, a3.part_held, P2, Q2);
            failed++;
        }
        if (y3.size() != y1.size() || memcmp(y3.data(), y1.data(), y1.size() * 4) != 0) { printf("FAIL reserve-after: the output after the reserve differs from the one without it\n"); failed++; }
        // 4. a reservation below both held blocks: kept (no free, no allocation), the reservation raised to the held sizes; a request at the held size then passes
        sk_bf16_own_reset();
        run_check(p, v, &yb1);
        info(b1);
        sk_bf16_own_reserve(b1.pack_held / 2, b1.part_held / 2);
        info(b2);
        if (!b2.reserved || b2.pack_reserved != b1.pack_held || b2.part_reserved != b1.part_held || b2.pack_held != b1.pack_held || b2.part_held != b1.part_held || b2.allocs != b1.allocs ||
            b2.frees != b1.frees) {
            printf("FAIL reserve-after: a reserve of %zu + %zu below the held %zu + %zu: reserved %d (%zu + %zu, want the held sizes), held %zu + %zu, %ld allocations and %ld frees more (want 0 and 0)\n",
                   b1.pack_held / 2, b1.part_held / 2, b1.pack_held, b1.part_held, b2.reserved, b2.pack_reserved, b2.part_reserved, b2.pack_held, b2.part_held, b2.allocs - b1.allocs, b2.frees - b1.frees);
            failed++;
        }
        run_check(p, v, &yb3); // dies here if the reservation was not raised (the request is at the held size)
        info(b3);
        if (b3.allocs != b2.allocs || b3.frees != b2.frees) { printf("FAIL reserve-after: the product after the lower reserve: %ld allocations and %ld frees more (want 0 and 0)\n", b3.allocs - b2.allocs, b3.frees - b2.frees); failed++; }
        if (yb1.size() != y1.size() || memcmp(yb1.data(), y1.data(), y1.size() * 4) != 0 || yb3.size() != y1.size() || memcmp(yb3.data(), y1.data(), y1.size() * 4) != 0) { printf("FAIL reserve-after: the output with the kept blocks differs from the one without a reservation\n"); failed++; }
        printf("reserve-after: held %zu + %zu, then a reserve of %zu + %zu (freed, %ld allocations at the next product) and of %zu + %zu (kept, reserved %zu + %zu)\n", p0, q0, P2, Q2, a3.allocs - a2.allocs,
               b1.pack_held / 2, b1.part_held / 2, b2.pack_reserved, b2.part_reserved);
        // 5. as the cases below expect; the last product ran v (the pick of 260 x 8192, 'splitk4', not -1), so the reset must give -1
        sk_bf16_own_reset();
        check_last("after the reset that ends the reserve-after case", 0, 0, 0, -1);
        drop(p);
    }
    // KO-BF16-TUNE K0: the reservation never shrinks. With no block allocated, a second, smaller reserve leaves both reservations as they were, allocates nothing and frees nothing.
    {
        sk_bf16_own_reset();
        const size_t P = sk_bf16_own_pack_bytes(8192, 70), Q = sk_bf16_own_part_bytes(260, 8192, 70);
        sk_bf16_own_scratch r0, r1, r2;
        info(r0);
        sk_bf16_own_reserve(P, Q);
        info(r1);
        sk_bf16_own_reserve(P / 2, Q / 2);
        info(r2);
        if (r1.pack_reserved != P || r1.part_reserved != Q || r2.pack_reserved != P || r2.part_reserved != Q || r2.pack_held || r2.part_held || r2.allocs != r0.allocs || r2.frees != r0.frees) {
            printf("FAIL reserve twice: %zu + %zu, then %zu + %zu: reserved %zu + %zu (want %zu + %zu), held %zu + %zu, %ld allocations and %ld frees more (want 0 and 0)\n", P, Q, P / 2, Q / 2, r2.pack_reserved,
                   r2.part_reserved, P, Q, r2.pack_held, r2.part_held, r2.allocs - r0.allocs, r2.frees - r0.frees);
            failed++;
        }
        printf("reserve twice: %zu + %zu then %zu + %zu: reserved %zu + %zu\n", P, Q, P / 2, Q / 2, r2.pack_reserved, r2.part_reserved);
        sk_bf16_own_reset();
    }
    for (Problem &p : kept) drop(p);
    // the picking rule on the engine's shapes
    // (KO-BF16-TUNE K1: the direct shapes take E3, configuration 8; the split-K picks are unchanged. K2: after the split-K branches, 256 values a row or fewer take E5, configuration 9:
    // 8192 x 256 (hc_up); the boundaries of the rows (64 rows or fewer take the first split-K branch, so E5 never sees fewer than 65) and of n_in (256 against 320))
    const char *const E5 = "e5 swapped 4x4 grf256", *const E3 = "e3 4x4 grf256", *const SK8 = "splitk8 4x4 grf256";
    const struct { int rows, n_in; const char *want; } picks[] = {{32, 2048, SK8}, {260, 8192, "splitk4 4x4 grf256"}, {8192, 256, E5}, {2048, 512, E3}, {8192, 2048, E3}, {2048, 4096, E3},
                                                                  {512, 2048, E3}, {100, 192, E5}, {8, 64, SK8}, {64, 256, SK8}, {65, 256, E5}, {2048, 256, E5}, {2048, 320, E3}};
    for (const auto &c : picks)
        if (strcmp(sk_bf16_own_variant_name(sk_bf16_own_pick(c.rows, c.n_in)), c.want)) { printf("FAIL pick %d x %d: '%s', want '%s'\n", c.rows, c.n_in, sk_bf16_own_variant_name(sk_bf16_own_pick(c.rows, c.n_in)), c.want); failed++; }
    // KO-BF16-TUNE K1: E3 (configuration 8) writes y two rows a lane, as one float2 only where that address is 8-byte aligned, so its store depends on where y lies. For 16, 20 and 24 rows (fewer
    // than E3's 32-row tile: the shifted-back tiles), 64 values and 70 inputs (a tail of 6 past the last block of 16), y placed 0 to 15 floats past a 64-byte boundary: configuration 8's output
    // is bit for bit configuration 1's at the same y and within 1e-5 of the host reference, every output is written, and the 16 floats before y and the GUARD floats after it stay untouched.
    if (nv <= 8) { printf("FAIL y offsets: configuration 8 does not exist (%d configurations)\n", nv); failed++; }
    else {
        const int y_rows[] = {16, 20, 24};
        for (int rows : y_rows) {
            Problem p = make(rows, 64, 70, 500u + (unsigned)rows);
            const size_t total = (size_t)p.n * rows, cap = 16 + 16 + total + GUARD + 16;
            float *buf = (float *)sy_alloc_shared(cap * 4);
            float *base = (float *)(((uintptr_t)buf + 63) & ~(uintptr_t)63) + 16; // a 64-byte boundary with 16 floats before it inside buf
            int bad = 0;
            for (int off = 0; off < 16; off++) {
                float *y = base + off;
                std::vector<float> got[2];
                const int vs[2] = {1, 8};
                for (int t = 0; t < 2; t++) {
                    for (size_t i = 0; i < cap; i++) buf[i] = NAN;
                    sk_bf16_own_variant(vs[t], p.w, (size_t)p.n_in * 2, p.x, y, p.n_in, rows, p.n);
                    sk_wait();
                    check_last("after a y-offset product", rows, p.n_in, p.n, vs[t]);
                    size_t unwritten = 0, touched = 0;
                    double dmax = 0, rmax = 0;
                    for (size_t i = 0; i < total; i++) {
                        if (std::isnan(y[i])) unwritten++;
                        if (std::isnan(p.ref[i])) continue;
                        rmax = std::max(rmax, fabs(p.ref[i]));
                        dmax = std::max(dmax, fabs((double)y[i] - p.ref[i]));
                    }
                    for (float *q = buf; q < y; q++) touched += !std::isnan(*q);
                    for (int i = 0; i < GUARD; i++) touched += !std::isnan(y[total + i]);
                    got[t].assign(y, y + total);
                    if (unwritten || touched || !(dmax / rmax <= 1e-5)) {
                        printf("FAIL y offsets: %d x 64, %d inputs, configuration %d, y %d floats past a 64-byte boundary: %zu outputs unwritten, %zu floats written outside y, max diff / max %g\n", rows, p.n,
                               vs[t], off, unwritten, touched, dmax / rmax);
                        failed++;
                        bad++;
                    }
                }
                if (memcmp(got[0].data(), got[1].data(), total * 4) != 0) {
                    printf("FAIL y offsets: %d x 64, %d inputs, y %d floats past a 64-byte boundary: configuration 8's bits differ from configuration 1's\n", rows, p.n, off);
                    failed++;
                    bad++;
                }
            }
            printf("y offsets: %d x 64, %d inputs, y 0 to 15 floats past a 64-byte boundary: configurations 1 and 8 checked, %d failures\n", rows, p.n, bad);
            sy_free(buf);
            drop(p);
        }
    }
    // KO-BF16-TUNE K2 (c): E5's store. Configuration 9 writes y with the matrix unit's row-major block store only where the host rule (sk_bf16_own_e5_block) says the device's store is right
    // for that stride and every tile base (the probe matrix of KO-BF16-TUNE T2: a wrong block store silently drops the last columns of each row), else per lane; configuration 10 always per
    // lane. For each row count, 64 values and 70 inputs (a tail and a shifted-back input tile), y placed 0 to 15 floats past a 64-byte boundary: configurations 9 and 10 bit for bit configuration
    // 1's at the same y, every output of every row written, the 16 floats before y and the GUARD floats after it untouched; and sk_bf16_own_e5_block(rows, y) as the table says.
    // The expected values are data, written from the T2 table and its gcd rule, not computed by the function under test: bit `off` of block[] = 1 when the block store is taken at y `off`
    // floats past a 64-byte boundary (16 rows: only at 0; 20: never; 24: at 0 and 8; 32, 260 and 8192: always).
    {
        const struct { int rows; unsigned block; } cells[] = {{16, 0x0001u}, {20, 0x0000u}, {24, 0x0101u}, {32, 0xffffu}, {260, 0xffffu}, {8192, 0xffffu}};
        float *al = (float *)sy_alloc_shared(256);
        float *a64 = (float *)(((uintptr_t)al + 63) & ~(uintptr_t)63);
        const struct { int rows, want; } named[] = {{8192, 1}, {520, 0}, {17, 0}}; // y 64-byte aligned: 8192 is verified; 520 is not in the table; 17 is in it with no correct offset
        for (const auto &c : named)
            if (sk_bf16_own_e5_block(c.rows, a64) != c.want) { printf("FAIL e5 store rule: %d rows, y 64-byte aligned: sk_bf16_own_e5_block = %d, want %d\n", c.rows, sk_bf16_own_e5_block(c.rows, a64), c.want); failed++; }
        sy_free(al);
        for (const auto &c : cells) {
            const int rows = c.rows;
            Problem p = make(rows, 64, 70, 700u + (unsigned)rows);
            const size_t total = (size_t)p.n * rows, cap = 16 + 16 + total + GUARD + 16;
            float *buf = (float *)sy_alloc_shared(cap * 4);
            float *base = (float *)(((uintptr_t)buf + 63) & ~(uintptr_t)63) + 16; // a 64-byte boundary with 16 floats before it inside buf
            int bad = 0, blocks = 0;
            for (int off = 0; off < 16; off++) {
                float *y = base + off;
                const int want_block = (int)((c.block >> off) & 1u);
                const int got_block = sk_bf16_own_e5_block(rows, y);
                blocks += got_block;
                if (got_block != want_block) {
                    printf("FAIL e5 store rule: %d rows, y %d floats past a 64-byte boundary: sk_bf16_own_e5_block = %d, want %d\n", rows, off, got_block, want_block);
                    failed++;
                    bad++;
                }
                std::vector<float> got[3];
                const int vs[3] = {1, 9, 10};
                for (int t = 0; t < 3; t++) {
                    for (size_t i = 0; i < cap; i++) buf[i] = NAN;
                    sk_bf16_own_variant(vs[t], p.w, (size_t)p.n_in * 2, p.x, y, p.n_in, rows, p.n);
                    sk_wait();
                    check_last("after an E5 store-rule product", rows, p.n_in, p.n, vs[t]);
                    size_t unwritten = 0, touched = 0;
                    double dmax = 0, rmax = 0;
                    for (size_t i = 0; i < total; i++) {
                        if (std::isnan(y[i])) unwritten++;
                        if (std::isnan(p.ref[i])) continue;
                        rmax = std::max(rmax, fabs(p.ref[i]));
                        dmax = std::max(dmax, fabs((double)y[i] - p.ref[i]));
                    }
                    for (float *q = buf; q < y; q++) touched += !std::isnan(*q);
                    for (int i = 0; i < GUARD; i++) touched += !std::isnan(y[total + i]);
                    got[t].assign(y, y + total);
                    if (unwritten || touched || !(dmax / rmax <= 1e-5)) {
                        printf("FAIL e5 store: %d x 64, %d inputs, configuration %d, y %d floats past a 64-byte boundary: %zu outputs unwritten, %zu floats written outside y, max diff / max %g\n", rows,
                               p.n, vs[t], off, unwritten, touched, dmax / rmax);
                        failed++;
                        bad++;
                    }
                }
                for (int t = 1; t < 3; t++)
                    if (memcmp(got[0].data(), got[t].data(), total * 4) != 0) {
                        printf("FAIL e5 store: %d x 64, %d inputs, y %d floats past a 64-byte boundary: configuration %d's bits differ from configuration 1's\n", rows, p.n, off, vs[t]);
                        failed++;
                        bad++;
                    }
            }
            printf("e5 store: %d x 64, %d inputs, y 0 to 15 floats past a 64-byte boundary: configurations 1, 9 and 10 checked, block store at %d of 16 offsets, %d failures\n", rows, p.n, blocks, bad);
            sy_free(buf);
            drop(p);
        }
    }
    // KO-BF16-TUNE K2 (d): E5 with few inputs. A 32 x 64 weight at n = 1, 7, 8 and 9: configurations 9 and 10 within 1e-5, bit for bit configuration 1, and below 8 inputs they run E3 (sk_bf16_own_last
    // names 8, run_check checks it).
    for (int n : {1, 7, 8, 9}) {
        Problem p = make(32, 64, n, 900u + (unsigned)n);
        std::vector<float> y1, y9, y10;
        const double r1 = run_check(p, 1, &y1), r9 = run_check(p, 9, &y9), r10 = run_check(p, 10, &y10);
        const bool same = memcmp(y1.data(), y9.data(), y1.size() * 4) == 0 && memcmp(y1.data(), y10.data(), y1.size() * 4) == 0;
        if (!(r1 <= 1e-5) || !(r9 <= 1e-5) || !(r10 <= 1e-5) || !same) {
            printf("FAIL e5 small n: 32 x 64, %d inputs: max diff / max %g (1), %g (9), %g (10), bits of 9 and 10 equal to 1's: %s\n", n, r1, r9, r10, same ? "yes" : "no");
            failed++;
        }
        printf("e5 small n: 32 x 64, %d inputs: configurations 9 and 10 ran %d and %d\n", n, ran(9, 32, n), ran(10, 32, n));
        drop(p);
    }
    // the switch (KO-BF16-SWITCH W1): on by default; only SLUICE_BF16_OWN set to exactly "0" turns it off. On, sk_mm sends a large BF16 product to these kernels.
    const char *user_own = getenv("SLUICE_BF16_OWN"); // the caller's value, restored below (the parse cases overwrite it)
    const std::string user_own_val = user_own ? user_own : "";
    unsetenv("SLUICE_BF16_OWN");
    if (!sk_bf16_own_on()) { printf("FAIL: the switch is off without SLUICE_BF16_OWN (the default is on)\n"); failed++; }
    setenv("SLUICE_BF16_OWN", "0", 1);
    if (sk_bf16_own_on()) { printf("FAIL: SLUICE_BF16_OWN=0 leaves the switch on\n"); failed++; }
    for (const char *val : {"1", "2", "10", "00", "000", "", "+0", "-0", "0x", "off", "0 ", " 0", " 0 ", "0\n", "0\t", "0\r\n"}) { // W1 rounds 2 to 4: named values that are not exactly 0
        setenv("SLUICE_BF16_OWN", val, 1);
        const char *got = getenv("SLUICE_BF16_OWN"); // W1 round 4: read back, so a value the environment did not take fails instead of being judged
        if (!got || strcmp(got, val) != 0) { printf("FAIL: SLUICE_BF16_OWN='%s' was not taken by setenv\n", val); failed++; continue; }
        if (!sk_bf16_own_on()) { printf("FAIL: SLUICE_BF16_OWN='%s' turns the switch off (only exactly 0 does)\n", val); failed++; }
    }
    // W1 round 3: the rule closed for two bytes. For every byte c from 1 to 255 (setenv cannot carry a NUL, so 0 is not a value), "0" + c and c + "0" are on; c = '0' gives "00" twice.
    // Each value is read back through getenv before it is judged, so a value the environment did not take fails instead of being skipped.
    {
        int two = 0;
        for (int c = 1; c <= 255; c++) {
            for (int before = 0; before < 2; before++) {
                char v[3] = {before ? (char)c : '0', before ? '0' : (char)c, 0};
                setenv("SLUICE_BF16_OWN", v, 1);
                const char *got = getenv("SLUICE_BF16_OWN");
                if (!got || strcmp(got, v) != 0) { printf("FAIL: SLUICE_BF16_OWN with byte 0x%02x %s '0' was not taken by setenv\n", c, before ? "before" : "after"); failed++; continue; }
                two++;
                if (!sk_bf16_own_on()) { printf("FAIL: SLUICE_BF16_OWN='0' with byte 0x%02x %s it turns the switch off (only exactly 0 does)\n", c, before ? "before" : "after"); failed++; }
            }
        }
        printf("switch: %d two-byte values (0 with each byte 1 to 255 after it and before it) checked on\n", two);
    }
    setenv("SLUICE_BF16_OWN", "0", 1);
    if (sk_bf16_own_on()) { printf("FAIL: SLUICE_BF16_OWN=0 after the other values leaves the switch on (read per call)\n"); failed++; }
    // sk_mm with the switch unset (the default) and with SLUICE_BF16_OWN=0 (the path of before: oneMKL where it is built and SLUICE_NO_ONEMKL is not 1, else the in-house kernel)
    for (int off = 0; off < 2; off++) {
        if (off) setenv("SLUICE_BF16_OWN", "0", 1);
        else unsetenv("SLUICE_BF16_OWN");
        const char *nm = getenv("SLUICE_NO_ONEMKL");
        const int want = !off ? SK_MMPATH_OWN : sk_have_onemkl() && !(nm && !strcmp(nm, "1")) ? SK_MMPATH_ONEMKL : SK_MMPATH_XMX;
#ifdef SK_BF16_EMULATE
        if (off) { // the in-house kernel's joint_matrix code is not built for the CPU device (cmake/ko_bf16.cmake), and oneMKL is not run there
            printf("switch: sk_mm with SLUICE_BF16_OWN=0 not run in the emulate build (want path %d)\n", want);
            continue;
        }
#endif
        Problem p = make(512, 2048, 64, 7);
        for (size_t i = 0; i < (size_t)p.n * p.n_rows; i++) p.y[i] = NAN;
        sk_mm(T_BF16, p.w, (size_t)p.n_in * 2, p.x, nullptr, nullptr, p.y, p.n_in, p.n_rows, p.n);
        sk_wait();
        double dmax = 0, rmax = 0;
        for (size_t i = 0; i < (size_t)p.n * p.n_rows; i++)
            if (!std::isnan(p.ref[i])) { rmax = std::max(rmax, fabs(p.ref[i])); dmax = std::max(dmax, fabs((double)p.y[i] - p.ref[i])); }
        if (sk_mm_bf16_last() != want || !(dmax / rmax <= 1e-5)) {
            printf("FAIL switch %s: sk_mm took path %d (want %d), max diff / max %g\n", off ? "SLUICE_BF16_OWN=0" : "unset", sk_mm_bf16_last(), want, dmax / rmax);
            failed++;
        }
        printf("switch %s: sk_mm took path %d (want %d)\n", off ? "SLUICE_BF16_OWN=0" : "unset", sk_mm_bf16_last(), want);
        if (!off) check_last("after sk_mm with the switch unset (want the pick)", p.n_rows, p.n_in, p.n, sk_bf16_own_pick(p.n_rows, p.n_in));
        drop(p);
    }
    if (user_own) setenv("SLUICE_BF16_OWN", user_own_val.c_str(), 1);
    else unsetenv("SLUICE_BF16_OWN");
    sk_bf16_own_reset();
    printf(failed ? "FAILED\n" : "ok\n");
    return failed ? 1 : 0;
}
