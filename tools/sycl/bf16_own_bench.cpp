// KO-BF16: the tuning bench of sluice's own BF16 kernels, for the laptop's GPU. For each dense BF16 shape of antirez's Qwen4 file and each n: every configuration of the own kernels
// (sk_bf16_own_variant), the in-house kernel (sk_mm_variant, the default) and sk_mm's large-product path with the own switch off (oneMKL in a build that has it; sk_mm_bf16_last says which).
// Back-to-back time per call (16 calls, one wait, median of 7), TFLOPS from it. It measures only; correctness is tests/test_sycl_bf16.cpp's. Needs a Level Zero GPU.
// Usage: bf16_own_bench [--shape NAME] [--n N] [--list]
#include "sycl/sycl_dev.hpp"
#include "sycl/sycl_kernels.h"
extern "C" {
#include "gguf.h"
#include "sycl/sycl_mem.h"
}

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct Shape { const char *name; int n_rows, n_in, calls; };
// calls: how many times one prompt chunk runs the shape (as tools/sycl/onemkl_bf16_bench.cpp)
static const Shape SHAPES[] = {
    {"dn_wqkv", 8192, 2048, 30},   {"dn_wqkv_gate", 4096, 2048, 30}, {"ssm_out", 2048, 4096, 30}, {"dn_alpha", 32, 2048, 30},   {"dn_beta", 32, 2048, 30},
    {"attn_q", 8192, 2048, 10},    {"attn_k", 512, 2048, 10},        {"attn_v", 512, 2048, 10},    {"attn_o", 2048, 4096, 10},
    {"hc_down", 260, 8192, 80},    {"hc_up", 8192, 256, 80},
    {"shexp_gate", 512, 2048, 40}, {"shexp_up", 512, 2048, 40},      {"shexp_down", 2048, 512, 40},
};

static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <class F> static double b2b_us(F call) {
    call();
    sk_wait();
    std::vector<double> t;
    for (int r = 0; r < 7; r++) {
        const double s = now_us();
        for (int i = 0; i < 16; i++) call();
        sk_wait();
        t.push_back((now_us() - s) / 16);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int main(int argc, char **argv) {
    const char *only = nullptr;
    int only_n = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--shape") && i + 1 < argc) only = argv[++i];
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) only_n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--list")) { for (const Shape &s : SHAPES) printf("%s %d x %d x%d\n", s.name, s.n_rows, s.n_in, s.calls); return 0; }
        else { fprintf(stderr, "usage: bf16_own_bench [--shape NAME] [--n N] [--list]\n"); return 2; }
    }
    if (!sy_available()) { fprintf(stderr, "no Level Zero GPU (%s): skipped\n", sy_error()); return 77; }
    unsetenv("SLUICE_BF16_OWN"); // sk_mm below is the path that the engine takes without the switch
    for (const Shape &s : SHAPES) {
        if (only && strcmp(only, s.name)) continue;
        uint16_t *w = (uint16_t *)sy_alloc_shared((size_t)s.n_rows * s.n_in * 2);
        float *x = (float *)sy_alloc_shared((size_t)s.n_in * 2048 * 4), *y = (float *)sy_alloc_shared((size_t)s.n_rows * 2048 * 4);
        unsigned seed = 777;
        for (size_t i = 0; i < (size_t)s.n_rows * s.n_in; i++) w[i] = (uint16_t)(((rand_r(&seed) & 1) << 15) | ((117 + rand_r(&seed) % 14) << 7) | (rand_r(&seed) & 0x7f));
        for (size_t i = 0; i < (size_t)s.n_in * 2048; i++) x[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * 3.4641f;
        for (int n : {512, 1314, 2048}) {
            if (only_n && n != only_n) continue;
            const double flop = 2.0 * s.n_rows * (double)n * s.n_in;
            auto line = [&](const char *what, double us) { printf("RES shape=%s rows=%d n_in=%d n=%d calls=%d kernel=\"%s\" us=%.1f tflops=%.2f\n", s.name, s.n_rows, s.n_in, n, s.calls, what, us, flop / us * 1e-6); fflush(stdout); };
            const size_t rb = (size_t)s.n_in * 2;
            line("in-house", b2b_us([&] { sk_mm_variant(T_BF16, sk_mm_default(T_BF16), w, rb, x, nullptr, nullptr, y, s.n_in, s.n_rows, n); }));
            const double mk = b2b_us([&] { sk_mm(T_BF16, w, rb, x, nullptr, nullptr, y, s.n_in, s.n_rows, n); });
            line(sk_mm_bf16_last() == SK_MMPATH_ONEMKL ? "onemkl" : "sk_mm (no oneMKL)", mk);
            for (int v = 0; v < sk_bf16_own_variants(); v++) {
                char name[96];
                snprintf(name, sizeof name, "own %d %s%s", v, sk_bf16_own_variant_name(v), v == sk_bf16_own_pick(s.n_rows, s.n_in) ? " (picked)" : "");
                line(name, b2b_us([&] { sk_bf16_own_variant(v, w, rb, x, y, s.n_in, s.n_rows, n); }));
            }
        }
        sy_free(w);
        sy_free(x);
        sy_free(y);
    }
    return 0;
}
