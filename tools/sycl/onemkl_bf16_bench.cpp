// Q4.10k-a part 1: oneMKL's BF16 GEMM against the in-house XMX kernel (sk_mm, mm_bf16_xmx<2>), on the dense BF16 shapes of antirez's Qwen4 file. A test-only harness: no engine change, and
// nothing is linked into sluice. oneMKL is a black box here: it is timed with wall clock and nothing else.
//
// For each shape and n in {512, 1314, 2048}, on the same data:
//   inhouse: sk_mm_variant(T_BF16, sk_mm_default(T_BF16), ...), that is pack_bf16 plus mm_bf16_xmx<2> (what sk_mm ran from n = 64 before Q4.10k-a; since KO-BF16-SWITCH W1 only with SLUICE_BF16_OWN=0, in a build without oneMKL or with SLUICE_NO_ONEMKL=1).
//   onemkl:  a rounding kernel (bf_round, the same bits as pack_bf16 and the CPU's f32_to_bf16) writing the activations as BF16, then
//            oneapi::mkl::blas::row_major::gemm(nontrans, trans, m = n, n = n_rows, k = n_in, lda = n_in, ldb = row stride, ldc = n_rows, alpha 1, beta 0) with BF16 A and B, float C and
//            compute_mode::standard. The rounding pass is inside oneMKL's time, as pack_bf16 is inside the in-house time.
// Data: random BF16 weights with exponents 2^-10 .. 2^3 (as check_bf16_shapes), unit-scale activations, the weights rotated through at least 512 MiB of copies.
// Timing: back-to-back (64 calls, one wait, median of 5) and latency (call plus wait, median of 200); TFLOPS from the back-to-back time; the GPU's actual clock (the act_freq sampler of
// peak_bench.cpp) over the back-to-back runs; the first oneMKL call of each case (the very first call of the process may build or select kernels).
// Accuracy (information): max |y - reference| and that over max |reference| against a double-precision reference on 8 tokens x 64 rows sampled; max |inhouse - onemkl| over the whole output; whether two
// identical oneMKL calls give the same bits.
// One RES line per case. Usage: onemkl_bf16_bench [--reps N] [--shape NAME] [--n N: one of 64 128 192 256 384 512 1314 2048] [--list]. Needs a Level Zero GPU and oneMKL.
//
// Build (by hand, from the build directory of an SYCL build that holds libsluicecore.a; the MKL libraries are linked by full path so that no unversioned symlink is needed; MKL=/opt/intel/oneapi/mkl/2026.2):
//   icpx -O3 -DNDEBUG -fsycl -fsycl-targets=intel_gpu_lnl_m -no-intel-lib=libimf -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wl,--disable-new-dtags -I$MKL/include -I<src> \
//     <src>/tools/sycl/onemkl_bf16_bench.cpp -o onemkl_bf16_bench -Wl,-rpath,/opt/intel/oneapi/compiler/2026.2/lib:/opt/intel/oneapi/umf/latest/lib:/opt/intel/oneapi/tcm/latest/lib:$MKL/lib \
//     libsluicecore.a $MKL/lib/libmkl_sycl_blas.so.6 $MKL/lib/libmkl_intel_ilp64.so.3 $MKL/lib/libmkl_sequential.so.3 $MKL/lib/libmkl_core.so.3 -lm -lpthread /usr/lib/x86_64-linux-gnu/libze_loader.so -Wl,--push-state,--no-as-needed \
//     /opt/intel/oneapi/tcm/latest/lib/libhwloc.so.15 /opt/intel/oneapi/umf/latest/lib/libumf.so -Wl,--pop-state
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <oneapi/mkl/blas.hpp>
#include <sycl/sycl.hpp>

extern "C" {
#include "gguf.h"
#include "util.h"
}
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"

sycl::queue &sy_queue(); // sycl_mem.cpp (not in the header)

namespace {

using sycl::ext::oneapi::bfloat16;

struct Shape { const char *name; int n_rows, n_in, calls; };

// calls: how many times a prompt batch runs the shape (30 DeltaNet layers, 10 attention layers, 80 hyper-connection mixers, 40 shared-expert layers); rows x n_in as in the brief
const Shape SHAPES[] = {
    {"dn_wqkv", 8192, 2048, 30},   {"dn_wqkv_gate", 4096, 2048, 30}, {"ssm_out", 2048, 4096, 30}, {"dn_alpha", 32, 2048, 30},   {"dn_beta", 32, 2048, 30},
    {"attn_q", 8192, 2048, 10},    {"attn_k", 512, 2048, 10},        {"attn_v", 512, 2048, 10},    {"attn_o", 2048, 4096, 10},
    {"hc_down", 260, 8192, 80},    {"hc_up", 8192, 256, 80},
    {"shexp_gate", 512, 2048, 40}, {"shexp_up", 512, 2048, 40},      {"shexp_down", 2048, 512, 40},
};

double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Clock {
    std::atomic<bool> run{false};
    std::vector<int> act;
    std::thread th;
    void start() {
        act.clear();
        run = true;
        th = std::thread([this] {
            const int fd = open("/sys/class/drm/card1/device/tile0/gt0/freq0/act_freq", O_RDONLY);
            while (run.load()) {
                char b[32];
                const ssize_t n = fd >= 0 ? pread(fd, b, sizeof b - 1, 0) : -1;
                if (n > 0) { b[n] = 0; act.push_back(atoi(b)); }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            if (fd >= 0) close(fd);
        });
    }
    double stop() {
        run = false;
        th.join();
        double s = 0;
        int k = 0;
        for (int v : act) if (v > 0) { s += v; k++; }
        return k ? s / k : 0;
    }
};

// the same function as kernels.cpp's bf_round (copied: it is in that file's anonymous namespace)
inline float bf_round(float x) {
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
    const uint32_t h = (u & 0x7fffffffu) > 0x7f800000u ? (u >> 16) | 64u : (u + (0x7fffu + ((u >> 16) & 1u))) >> 16;
    return sycl::bit_cast<float>(h << 16);
}
inline uint16_t bf_bits(float x) {
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
    return (uint16_t)((u & 0x7fffffffu) > 0x7f800000u ? (u >> 16) | 64u : (u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}
float bf_f32(uint16_t h) { const uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

sycl::queue *g_q;

sycl::event round_x(const float *x, uint16_t *xb, size_t count) {
    return g_q->parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) { xb[i] = bf_bits(x[i]); });
}

sycl::event gemm(const uint16_t *xb, const uint16_t *w, float *y, int n, int n_rows, int n_in, std::vector<sycl::event> deps) {
    return oneapi::mkl::blas::row_major::gemm(*g_q, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans, n, n_rows, n_in, 1.0f, reinterpret_cast<const bfloat16 *>(xb), n_in,
                                              reinterpret_cast<const bfloat16 *>(w), n_in, 0.0f, y, n_rows, oneapi::mkl::blas::compute_mode::standard, deps);
}

struct Weights {
    int n_in = 0, n_rows = 0, copies = 1;
    size_t bytes = 0;
    uint8_t *base = nullptr;
    const uint16_t *copy(int i) const { return reinterpret_cast<const uint16_t *>(base + (size_t)(i % copies) * bytes); }
};

void make_weights(Weights &w, int n_in, int n_rows) {
    w.n_in = n_in;
    w.n_rows = n_rows;
    w.bytes = ((size_t)n_in * 2 * (size_t)n_rows + 255) & ~(size_t)255;
    w.copies = (int)std::min<size_t>(1024, std::max<size_t>(1, ((size_t)512 << 20) / w.bytes));
    w.base = (uint8_t *)sy_alloc_shared(w.bytes * (size_t)w.copies);
    if (!w.base) die("onemkl_bf16_bench: cannot allocate %zu bytes", w.bytes * (size_t)w.copies);
    std::vector<uint16_t> tile((size_t)2 << 20); // 4 MiB of wide-exponent values: sign, exponent 2^-10 .. 2^3, random mantissa
    unsigned seed = 4242;
    for (auto &v : tile) {
        const unsigned r = (unsigned)rand_r(&seed);
        v = (uint16_t)(((r & 1u) << 15) | ((unsigned)(127 - 10 + (int)((r >> 1) % 14)) << 7) | ((r >> 8) & 0x7fu));
    }
    const size_t total = w.bytes * (size_t)w.copies, tb = tile.size() * 2;
    for (size_t o = 0; o < total; o += tb) memcpy(w.base + o, tile.data(), std::min(tb, total - o));
}

struct Timing { double lat = 0, b2b = 0, mhz = 0; };

template <class F> Timing measure(F call, int reps, bool two_queues, double *first_us) {
    const double t0 = now_us();
    call(0);
    g_q->wait();
    sk_wait();
    if (first_us) *first_us = now_us() - t0;
    for (int i = 1; i < 8; i++) call(i);
    g_q->wait();
    sk_wait();
    std::vector<double> lat;
    for (int i = 0; i < reps; i++) {
        const double s = now_us();
        call(i);
        g_q->wait();
        sk_wait();
        lat.push_back(now_us() - s);
    }
    std::sort(lat.begin(), lat.end());
    Timing t;
    t.lat = lat[lat.size() / 2];
    Clock clk;
    clk.start();
    std::vector<double> b2b;
    for (int r = 0; r < 5; r++) {
        const double s = now_us();
        for (int i = 0; i < 64; i++) call(i);
        g_q->wait();
        sk_wait();
        b2b.push_back((now_us() - s) / 64);
    }
    t.mhz = clk.stop();
    std::sort(b2b.begin(), b2b.end());
    t.b2b = b2b[b2b.size() / 2];
    (void)two_queues;
    return t;
}

} // namespace

int main(int argc, char **argv) {
    int reps = 200, only_n = 0;
    const char *only = nullptr;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--shape") && i + 1 < argc) only = argv[++i];
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) only_n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--list")) { for (const Shape &s : SHAPES) printf("%s %d x %d x%d\n", s.name, s.n_rows, s.n_in, s.calls); return 0; }
        else die("usage: onemkl_bf16_bench [--reps N] [--shape NAME] [--n N] [--list]");
    }
    sycl::queue &base = sy_queue();
    g_q = new sycl::queue(base.get_context(), base.get_device(), sycl::property_list{sycl::property::queue::in_order()});
    for (const Shape &s : SHAPES) {
        if (only && strcmp(only, s.name)) continue;
        Weights w;
        make_weights(w, s.n_in, s.n_rows);
        const int nmax = 2048;
        float *x = (float *)sy_alloc_shared((size_t)s.n_in * nmax * 4);
        uint16_t *xb = sycl::malloc_device<uint16_t>((size_t)s.n_in * nmax, *g_q);
        float *y_ih = (float *)sy_alloc_shared((size_t)s.n_rows * nmax * 4);
        float *y_mk = sycl::malloc_shared<float>((size_t)s.n_rows * nmax, *g_q);
        float *y_mk2 = sycl::malloc_shared<float>((size_t)s.n_rows * nmax, *g_q);
        // the pointer kinds, once per shape
        static bool printed = false;
        if (!printed) {
            auto pk = [](const void *p) { const auto t = sycl::get_pointer_type(p, g_q->get_context()); return t == sycl::usm::alloc::host ? "host" : t == sycl::usm::alloc::device ? "device" : t == sycl::usm::alloc::shared ? "shared" : "unknown"; };
            printf("PTR weights(sy_alloc_shared)=%s x(sy_alloc_shared)=%s xbf16(malloc_device)=%s y(malloc_shared)=%s\n", pk(w.base), pk(x), pk(xb), pk(y_mk));
            printed = true;
        }
        unsigned seed = 777;
        for (size_t i = 0; i < (size_t)s.n_in * nmax; i++) x[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * 3.4641f; // unit variance
        for (int n : {512, 1314, 2048, 64, 128, 192, 256, 384}) {
            if (only_n ? n != only_n : n < 512) continue; // by default the three batch sizes of the prompt; --n N selects any of the others (the threshold sweep)
            const double flop = 2.0 * s.n_rows * (double)n * s.n_in;
            double first_ih = 0, first_mk = 0;
            // in-house
            const Timing ti = measure([&](int i) { sk_mm_variant(T_BF16, sk_mm_default(T_BF16), w.copy(i), (size_t)s.n_in * 2, x, nullptr, nullptr, y_ih, s.n_in, s.n_rows, n); }, reps, false, &first_ih);
            // oneMKL: the rounding pass and the GEMM, counted together
            const Timing tm = measure([&](int i) { sycl::event e = round_x(x, xb, (size_t)n * s.n_in); gemm(xb, w.copy(i), y_mk, n, s.n_rows, s.n_in, {e}); }, reps, true, &first_mk);
            // accuracy and determinism: weights copy 0
            for (size_t i = 0; i < (size_t)n * s.n_rows; i++) y_ih[i] = y_mk[i] = y_mk2[i] = NAN;
            sk_mm_variant(T_BF16, sk_mm_default(T_BF16), w.copy(0), (size_t)s.n_in * 2, x, nullptr, nullptr, y_ih, s.n_in, s.n_rows, n);
            sk_wait();
            round_x(x, xb, (size_t)n * s.n_in);
            gemm(xb, w.copy(0), y_mk, n, s.n_rows, s.n_in, {});
            gemm(xb, w.copy(0), y_mk2, n, s.n_rows, s.n_in, {});
            g_q->wait();
            const bool same = memcmp(y_mk, y_mk2, (size_t)n * s.n_rows * 4) == 0;
            double d_pair = 0, ref_max = 0, e_ih = 0, e_mk = 0;
            for (size_t i = 0; i < (size_t)n * s.n_rows; i++) d_pair = std::max(d_pair, !std::isfinite((double)y_mk[i]) || !std::isfinite((double)y_ih[i]) ? INFINITY : (double)fabs((double)y_ih[i] - (double)y_mk[i]));
            const uint16_t *wp = w.copy(0);
            for (int ti2 = 0; ti2 < 8; ti2++) {
                const int t = ti2 < 4 ? ti2 : n - 1 - (ti2 - 4);
                for (int rr = 0; rr < 64; rr++) {
                    const int r = rr < 32 ? rr : s.n_rows - 1 - (rr - 32);
                    if (r < 0 || r >= s.n_rows) continue;
                    double acc = 0;
                    for (int k = 0; k < s.n_in; k++) acc += (double)bf_f32(bf_bits(x[(size_t)t * s.n_in + k])) * (double)bf_f32(wp[(size_t)r * s.n_in + k]);
                    ref_max = std::max(ref_max, fabs(acc));
                    e_ih = std::max(e_ih, (double)fabs((double)y_ih[(size_t)t * s.n_rows + r] - acc));
                    e_mk = std::max(e_mk, (double)fabs((double)y_mk[(size_t)t * s.n_rows + r] - acc));
                }
            }
            printf("RES shape=%s rows=%d n_in=%d n=%d calls=%d ih_b2b_us=%.1f ih_lat_us=%.1f ih_tflops=%.2f ih_mhz=%.0f ih_first_us=%.0f mk_b2b_us=%.1f mk_lat_us=%.1f mk_tflops=%.2f mk_mhz=%.0f mk_first_us=%.0f "
                   "ratio_mk_over_ih=%.3f err_ih=%.3e err_mk=%.3e ref_max=%.3e diff_pair=%.3e mk_repeat_same=%d\n",
                   s.name, s.n_rows, s.n_in, n, s.calls, ti.b2b, ti.lat, flop / ti.b2b * 1e-6, ti.mhz, first_ih, tm.b2b, tm.lat, flop / tm.b2b * 1e-6, tm.mhz, first_mk, tm.b2b / ti.b2b, e_ih, e_mk, ref_max,
                   d_pair, same ? 1 : 0);
            fflush(stdout);
        }
        sy_free(w.base);
        sy_free(x);
        sycl::free(xb, *g_q);
        sy_free(y_ih);
        sycl::free(y_mk, *g_q);
        sycl::free(y_mk2, *g_q);
    }
    return 0;
}
