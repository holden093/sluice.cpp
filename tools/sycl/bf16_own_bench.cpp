// KO-BF16: the tuning bench of sluice's own BF16 kernels, for the laptop's GPU. For each dense BF16 shape of antirez's Qwen4 file and each n: every configuration of the own kernels
// (sk_bf16_own_variant), the in-house kernel (sk_mm_variant with sk_mm_default, the batch kernel's default configuration) and sk_mm's large-product path with the own kernels off (SLUICE_BF16_OWN=0: oneMKL in a build that has it; sk_mm_bf16_last says which).
// Back-to-back time per call (16 calls, one wait, median of 7), TFLOPS from it, and the deviations of each kernel: against a sampled double reference, against the oneMKL result and against the
// in-house one (bit equality), with the count of non-finite outputs. One COND line first (device, oneMKL, AOT target, SLUICE_NO_ONEMKL, the reference sample), then one RES line a kernel. The
// deviations are computed in a separate pass after the timed loops of a case (one call each), so they do not change the times. It reports only and enforces no tolerance. Needs a Level Zero GPU.
// KO-BF16-TUNE K0: --rot N starts each case's timed kernel list at position N mod K (K = 2 + the own configurations) and wraps; --reverse runs the shapes in reverse order. y has a guard zone
// of GUARD_FLOATS floats after the largest output, filled with a NaN pattern before each kernel's timed calls and before its deviation call; guard_hit= on its RES line counts the zone floats
// that no longer hold the pattern (the larger count of the two). Neither flag changes the deviation pass, which runs in one fixed order.
// Usage: bf16_own_bench [--shape NAME] [--n N] [--rot N] [--reverse] [--list]
#include "sycl/sycl_dev.hpp"
#include "sycl/sycl_kernels.h"
extern "C" {
#include "gguf.h"
#include "sycl/sycl_mem.h"
}

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef BF16_BENCH_SYCL_TARGET
#define BF16_BENCH_SYCL_TARGET ""
#endif

struct Shape { const char *name; int n_rows, n_in, calls; };
// calls: how many times one prompt chunk runs the shape (as tools/sycl/onemkl_bf16_bench.cpp)
static const Shape SHAPES[] = {
    {"dn_wqkv", 8192, 2048, 30},   {"dn_wqkv_gate", 4096, 2048, 30}, {"ssm_out", 2048, 4096, 30}, {"dn_alpha", 32, 2048, 30},   {"dn_beta", 32, 2048, 30},
    {"attn_q", 8192, 2048, 10},    {"attn_k", 512, 2048, 10},        {"attn_v", 512, 2048, 10},    {"attn_o", 2048, 4096, 10},
    {"hc_down", 260, 8192, 80},    {"hc_up", 8192, 256, 80},
    {"shexp_gate", 512, 2048, 40}, {"shexp_up", 512, 2048, 40},      {"shexp_down", 2048, 512, 40},
};

static const size_t GUARD_FLOATS = 4096;      // 16,384 bytes of host-shared memory after each y (bench only)
static const uint32_t GUARD_BITS = 0x7fe5a5a5u; // a quiet NaN that no kernel writes

static void guard_fill(float *zone) {
    for (size_t i = 0; i < GUARD_FLOATS; i++) memcpy(zone + i, &GUARD_BITS, 4);
}
static size_t guard_count(const float *zone) {
    size_t hit = 0;
    for (size_t i = 0; i < GUARD_FLOATS; i++) {
        uint32_t u;
        memcpy(&u, zone + i, 4);
        hit += u != GUARD_BITS;
    }
    return hit;
}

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

// as tests/test_sycl_bf16.cpp: round to nearest even, ggml's NaN rule (as the kernels' rounding)
static uint16_t bf_bits(float x) {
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

static const char *path_name(int p) {
    switch (p) {
    case SK_MMPATH_ONEMKL: return "onemkl";
    case SK_MMPATH_XMX: return "xmx";
    case SK_MMPATH_SIMT: return "simt";
    case SK_MMPATH_MV: return "mv";
    case SK_MMPATH_OWN: return "own";
    default: return "none";
    }
}

static std::string fmt_dev(double d) {
    if (!std::isfinite(d)) return "inf";
    char b[32];
    snprintf(b, sizeof b, "%.3e", d);
    return b;
}

int main(int argc, char **argv) {
    const char *only = nullptr;
    int only_n = 0, rot = 0;
    bool reverse = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--shape") && i + 1 < argc) only = argv[++i];
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) only_n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--rot") && i + 1 < argc && atoi(argv[i + 1]) >= 0) rot = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reverse")) reverse = true;
        else if (!strcmp(argv[i], "--list")) { for (const Shape &s : SHAPES) printf("%s %d x %d x%d\n", s.name, s.n_rows, s.n_in, s.calls); return 0; }
        else { fprintf(stderr, "usage: bf16_own_bench [--shape NAME] [--n N] [--rot N] [--reverse] [--list]\n"); return 2; }
    }
    if (!sy_available()) { fprintf(stderr, "no Level Zero GPU (%s): skipped\n", sy_error()); return 77; }
    // KO-BF16-SWITCH W1: the own kernels are sk_mm's default, so the sk_mm calls below run with SLUICE_BF16_OWN=0 (the path of before: oneMKL in a build that has it, else the in-house kernel),
    // and the caller's value is put back after each of them
    const char *user_own = getenv("SLUICE_BF16_OWN");
    const std::string user_own_val = user_own ? user_own : "";
    auto own_off = [&](auto call) {
        setenv("SLUICE_BF16_OWN", "0", 1);
        call();
        if (user_own) setenv("SLUICE_BF16_OWN", user_own_val.c_str(), 1);
        else unsetenv("SLUICE_BF16_OWN");
    };
    const char *no_mk_env = getenv("SLUICE_NO_ONEMKL");
    printf("COND device=\"%s\" onemkl_built=%d aot=%s no_onemkl_env=%s ref_sample=\"members m<4, m>=n-4, m%%64==63; rows r<32, r>=rows-32, r%%32==31\" rot=%d reverse=%d\n", sy_device_name(),
           sk_have_onemkl() ? 1 : 0, BF16_BENCH_SYCL_TARGET[0] ? BF16_BENCH_SYCL_TARGET : "jit", no_mk_env ? no_mk_env : "unset", rot, reverse ? 1 : 0);
    fflush(stdout);
    const int n_own = sk_bf16_own_variants(), n_kern = 2 + n_own; // the timed list: in-house, sk_mm, own 0 .. n_own-1
    const int n_shapes = (int)(sizeof SHAPES / sizeof SHAPES[0]);
    for (int si = 0; si < n_shapes; si++) {
        const Shape &s = SHAPES[reverse ? n_shapes - 1 - si : si];
        if (only && strcmp(only, s.name)) continue;
        uint16_t *w = (uint16_t *)sy_alloc_shared((size_t)s.n_rows * s.n_in * 2);
        float *x = (float *)sy_alloc_shared((size_t)s.n_in * 2048 * 4), *y = (float *)sy_alloc_shared(((size_t)s.n_rows * 2048 + GUARD_FLOATS) * 4);
        unsigned seed = 777;
        for (size_t i = 0; i < (size_t)s.n_rows * s.n_in; i++) w[i] = (uint16_t)(((rand_r(&seed) & 1) << 15) | ((117 + rand_r(&seed) % 14) << 7) | (rand_r(&seed) & 0x7f));
        for (size_t i = 0; i < (size_t)s.n_in * 2048; i++) x[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * 3.4641f;
        std::vector<float> y_mk, y_ih; // the oneMKL and the in-house result of the case (host copies, freed with the shape)
        for (int n : {512, 1314, 2048}) {
            if (only_n && n != only_n) continue;
            const double flop = 2.0 * s.n_rows * (double)n * s.n_in;
            const size_t rb = (size_t)s.n_in * 2;
            const int pick = sk_bf16_own_pick(s.n_rows, s.n_in);
            float *const zone = y + (size_t)n * s.n_rows; // the guard zone right after this case's output
            // the timed calls: in-house (0), sk_mm (1), own 0 .. n_own-1 (2 ..), starting at position rot mod n_kern and wrapping
            std::vector<double> us(n_kern);
            std::vector<size_t> hit(n_kern);
            std::vector<int> order(n_kern);
            int path = SK_MMPATH_NONE;
            for (int j = 0; j < n_kern; j++) {
                const int k = order[j] = (rot + j) % n_kern;
                guard_fill(zone);
                if (k == 0) us[k] = b2b_us([&] { sk_mm_variant(T_BF16, sk_mm_default(T_BF16), w, rb, x, nullptr, nullptr, y, s.n_in, s.n_rows, n); });
                else if (k == 1) {
                    own_off([&] { us[k] = b2b_us([&] { sk_mm(T_BF16, w, rb, x, nullptr, nullptr, y, s.n_in, s.n_rows, n); }); });
                    path = sk_mm_bf16_last();
                } else us[k] = b2b_us([&] { sk_bf16_own_variant(k - 2, w, rb, x, y, s.n_in, s.n_rows, n); });
                hit[k] = guard_count(zone);
            }

            // the deviation pass: the sampled double reference on BF16-rounded inputs (as tests/test_sycl_bf16.cpp)
            const size_t out_n = (size_t)n * s.n_rows;
            std::vector<int> ms, rs;
            for (int m = 0; m < n; m++)
                if (m < 4 || m >= n - 4 || m % 64 == 63) ms.push_back(m);
            for (int r = 0; r < s.n_rows; r++)
                if (r < 32 || r >= s.n_rows - 32 || r % 32 == 31) rs.push_back(r);
            std::vector<double> ref(ms.size() * rs.size());
            std::vector<double> xr(s.n_in);
            double ref_max = 0;
            for (size_t mi = 0; mi < ms.size(); mi++) {
                for (int k = 0; k < s.n_in; k++) xr[k] = (double)bf_val(bf_bits(x[(size_t)ms[mi] * s.n_in + k]));
                for (size_t ri = 0; ri < rs.size(); ri++) {
                    double acc = 0;
                    const uint16_t *wr = w + (size_t)rs[ri] * s.n_in;
                    for (int k = 0; k < s.n_in; k++) acc += xr[k] * (double)bf_val(wr[k]);
                    ref[mi * rs.size() + ri] = acc;
                    ref_max = std::max(ref_max, fabs(acc));
                }
            }
            struct Dev { double ref, mk; int same_mk, same_ih; size_t nonfinite; };
            // one call of a kernel on a NaN-filled output, then its deviation from the reference and the count of non-finite outputs
            auto measure = [&](auto call, Dev &d, int k) {
                for (size_t i = 0; i < out_n; i++) y[i] = NAN;
                guard_fill(zone);
                call();
                sk_wait();
                hit[k] = std::max(hit[k], guard_count(zone));
                d.nonfinite = 0;
                for (size_t i = 0; i < out_n; i++) d.nonfinite += !std::isfinite(y[i]);
                double dm = 0;
                for (size_t mi = 0; mi < ms.size() && std::isfinite(dm); mi++)
                    for (size_t ri = 0; ri < rs.size(); ri++) {
                        const float v = y[(size_t)ms[mi] * s.n_rows + rs[ri]];
                        if (!std::isfinite(v)) { dm = INFINITY; break; }
                        dm = std::max(dm, fabs((double)v - ref[mi * rs.size() + ri]));
                    }
                d.ref = std::isfinite(dm) ? dm / ref_max : INFINITY;
                d.mk = NAN;
                d.same_mk = d.same_ih = -1;
            };
            bool have_mk = false;
            auto against_mk = [&](Dev &d) {
                if (!have_mk) return;
                double dm = 0, mmax = 0;
                for (size_t i = 0; i < out_n; i++) {
                    if (!std::isfinite(y[i]) || !std::isfinite(y_mk[i])) { dm = INFINITY; break; }
                    dm = std::max(dm, fabs((double)y[i] - (double)y_mk[i]));
                    mmax = std::max(mmax, fabs((double)y_mk[i]));
                }
                d.mk = std::isfinite(dm) ? dm / mmax : INFINITY;
                d.same_mk = memcmp(y, y_mk.data(), out_n * 4) == 0;
            };
            Dev d_mk, d_ih;
            std::vector<Dev> d_own(n_own);
            // sk_mm first, so that the oneMKL result exists for every comparison after it
            own_off([&] { measure([&] { sk_mm(T_BF16, w, rb, x, nullptr, nullptr, y, s.n_in, s.n_rows, n); }, d_mk, 1); });
            if (sk_mm_bf16_last() == SK_MMPATH_ONEMKL) {
                y_mk.assign(y, y + out_n);
                have_mk = true;
            }
            measure([&] { sk_mm_variant(T_BF16, sk_mm_default(T_BF16), w, rb, x, nullptr, nullptr, y, s.n_in, s.n_rows, n); }, d_ih, 0);
            against_mk(d_ih);
            y_ih.assign(y, y + out_n);
            for (int v = 0; v < n_own; v++) {
                measure([&] { sk_bf16_own_variant(v, w, rb, x, y, s.n_in, s.n_rows, n); }, d_own[v], 2 + v);
                against_mk(d_own[v]);
                d_own[v].same_ih = memcmp(y, y_ih.data(), out_n * 4) == 0;
            }

            // the lines, in the order of the timed calls
            auto line = [&](const char *what, double us, const Dev &d, bool is_mk, size_t guard_hit) {
                const std::string dmk = is_mk ? "-" : !have_mk ? "na" : fmt_dev(d.mk);
                const char *smk = is_mk ? "-" : !have_mk ? "na" : d.same_mk ? "1" : "0";
                const char *sih = d.same_ih < 0 ? "-" : d.same_ih ? "1" : "0";
                printf("RES shape=%s rows=%d n_in=%d n=%d calls=%d kernel=\"%s\" us=%.1f tflops=%.2f pick=%d path=%s ref_n=%zux%zu dev_ref=%s dev_mk=%s same_mk=%s same_ih=%s nonfinite=%zu guard_hit=%zu\n",
                       s.name, s.n_rows, s.n_in, n, s.calls, what, us, flop / us * 1e-6, pick, path_name(path), ms.size(), rs.size(), fmt_dev(d.ref).c_str(), dmk.c_str(), smk, sih, d.nonfinite, guard_hit);
                fflush(stdout);
            };
            for (int k : order) {
                if (k == 0) line("in-house", us[k], d_ih, false, hit[k]);
                else if (k == 1) line(path == SK_MMPATH_ONEMKL ? "onemkl" : "sk_mm (no oneMKL)", us[k], d_mk, true, hit[k]);
                else {
                    const int v = k - 2;
                    char name[96];
                    snprintf(name, sizeof name, "own %d %s%s", v, sk_bf16_own_variant_name(v), v == pick ? " (picked)" : "");
                    line(name, us[k], d_own[v], false, hit[k]);
                }
            }
        }
        sy_free(w);
        sy_free(x);
        sy_free(y);
    }
    return 0;
}
