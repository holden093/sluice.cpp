// E5.9 round 2: micro-benchmarks for the cost of a speculative expert guess. Not part of the build and not a feature.
//
//   icpx -fsycl -O3 -march=native -ffast-math tools/sycl/spec_bench.cpp -o build/spec_bench
//   python3 -I tools/router_dump.py MODEL.gguf build/spec/router.bin
//
//   spec_bench router build/spec/router.bin [tokens]   the guess on a CPU core (run it under `taskset -c 4-7` for an E-core): for each of the 40 layers, from a hidden state that a GPU kernel
//                                                      has just written into USM host memory: rms norm (2048) + the router of the layer (F32 2048 x 256, the real size and type) + top-8.
//                                                      Reports the time per layer (median, p99) and per token, back to back and paced (a layer every 0.9 ms, as in a generated token).
//   spec_bench flag [rounds] [mode: 10 x load (0 volatile, 1 atomic fetch_or, 2 compare_exchange) + store (0 plain, 1 atomic release store, 2 plain + fence)]                         the latency of a flag in USM host memory between the GPU and a CPU thread (run it under `taskset -c 4-7` too): a persistent
//                                                      GPU kernel and the CPU pass a counter back and forth (the CPU writes n, the kernel sees it and writes n to another word, the CPU
//                                                      sees it). The round trip is two writes seen; one way is taken as half of it (median, p99, max).
//   spec_bench flag1 [stores] [spin] [store mode]      one direction (GPU -> CPU) without a shared clock: the delay of each store in excess of the fastest one, and bursts.
//   spec_bench flagk [kernels] [spin]                  the same with one short kernel per store, submitted ahead (a flag at the end of a layer).
//   spec_bench poll SECONDS                            a thread that polls one word of memory for SECONDS (the load of a waiting E-core, for the power check of tools/thread_probe.py).
#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using clk = std::chrono::steady_clock;
static double us_since(clk::time_point t0) { return std::chrono::duration<double, std::micro>(clk::now() - t0).count(); }

static void stats(const char *what, std::vector<double> &v, const char *unit) {
    std::sort(v.begin(), v.end());
    auto q = [&](double p) { return v[std::min(v.size() - 1, (size_t)(p * v.size()))]; };
    printf("%-34s n=%zu median %.2f %s, p90 %.2f, p99 %.2f, max %.2f\n", what, v.size(), q(0.5), unit, q(0.9), q(0.99), v.back());
}

constexpr int D = 2048, E = 256, NL = 40, K = 8;

static void guess(const float *w, const float *h, float *x, float *logits, int *top) {
    float ss = 0;
    for (int i = 0; i < D; i++) ss += h[i] * h[i];
    const float s = 1.0f / std::sqrt(ss / D + 1e-6f);
    for (int i = 0; i < D; i++) x[i] = h[i] * s;  // the norm weight is one here: the same work
    for (int e = 0; e < E; e++) {
        const float *r = w + (size_t)e * D;
        float a = 0;
        for (int i = 0; i < D; i++) a += r[i] * x[i];
        logits[e] = a;
    }
    int found = 0;
    for (int e = 0; e < E; e++) {
        if (found == K && !(logits[e] > logits[top[K - 1]])) continue;
        int j = found < K ? found++ : K - 1;
        for (; j > 0 && logits[e] > logits[top[j - 1]]; j--) top[j] = top[j - 1];
        top[j] = e;
    }
}

static int bench_router(const char *path, int tokens) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return 1; }
    std::vector<float> w((size_t)NL * E * D);
    if (fread(w.data(), sizeof(float), w.size(), f) != w.size()) { fprintf(stderr, "short read\n"); return 1; }
    fclose(f);
    sycl::queue q{sycl::gpu_selector_v};
    float *h = sycl::malloc_host<float>(D, q);
    std::vector<float> x(D), logits(E);
    int top[K];
    std::vector<double> per_b2b, per_paced, tok_b2b, tok_paced, hid;
    volatile int sink = 0;
    for (int mode = 0; mode < 2; mode++) {  // 0: back to back, 1: a layer every 0.9 ms
        for (int t = 0; t < tokens + 3; t++) {
            double total = 0;
            for (int l = 0; l < NL; l++) {
                const auto tp = clk::now();
                q.parallel_for(sycl::range<1>(D), [=](sycl::id<1> i) { h[i] = sycl::sin((float)(i[0] + l)) * 0.5f; }).wait();  // the GPU writes the hidden state
                const auto t0 = clk::now();
                guess(w.data() + (size_t)l * E * D, h, x.data(), logits.data(), top);
                const double us = us_since(t0);
                sink += top[0];
                if (t >= 3) {
                    (mode ? per_paced : per_b2b).push_back(us);
                    total += us;
                }
                if (mode) while (us_since(tp) < 900.0) {}
            }
            if (t >= 3) (mode ? tok_paced : tok_b2b).push_back(total / 1000.0);
        }
    }
    printf("router: F32 %d x %d per layer, %d layers, %.0f MiB\n", D, E, NL, (double)w.size() * 4 / 1048576);
    stats("per layer, back to back", per_b2b, "us");
    stats("per layer, paced 0.9 ms", per_paced, "us");
    stats("per token (40 layers), back to back", tok_b2b, "ms");
    stats("per token (40 layers), paced", tok_paced, "ms");
    printf("(sink %d)\n", (int)sink);
    return 0;
}

static int bench_flag(int rounds, int mode) {
    const int store_mode = mode % 10, load_mode = mode / 10;  // load mode 0: volatile load, 1: system-scope atomic fetch_or(0), 2: system-scope compare_exchange
    sycl::queue q{sycl::gpu_selector_v};
    // fl[0]: written by the CPU, seen by the kernel; fl[32]: written by the kernel, seen by the CPU (another cache line)
    int *fl = sycl::malloc_host<int>(64, q);
    memset(fl, 0, 64 * sizeof(int));
    const long cap = 20000000000L;  // a bounded wait: a lost partner ends the kernel (about 20 minutes)
    auto ev = q.single_task([=]() {
        // The loads are plain volatile loads: a system-scope atomic_ref load of host memory did not see the writes of the CPU (measured: never, in 3e9 spins).
        volatile int *a = &fl[0];
        volatile int *b = &fl[32];
        sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::system, sycl::access::address_space::global_space> bs(fl[32]);
        for (int n = 1; n <= rounds + 100; n++) {
            long c = 0;
            if (load_mode == 0) { while (*a != n && ++c < cap) {} }
            else {
                sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::system, sycl::access::address_space::global_space> ar(fl[0]);
                if (load_mode == 1) { while (ar.fetch_or(0) != n && ++c < cap) {} }
                else { while (true) { int e = n; if (ar.compare_exchange_strong(e, n) || ++c >= cap) break; } }
            }
            if (store_mode == 0) *b = n;                                                       // a plain store
            else if (store_mode == 1) bs.store(n);                                             // a system-scope release store
            else { *b = n; sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system); }  // a store and a fence
        }
    });
    std::vector<double> rtt;
    const auto ts = clk::now();
    while (us_since(ts) < 200000.0) {}  // the kernel must be running before the first write
    for (int n = 1; n <= rounds + 100; n++) {
        const auto t0 = clk::now();
        __atomic_store_n(&fl[0], n, __ATOMIC_RELEASE);
        long c = 0;
        while (__atomic_load_n(&fl[32], __ATOMIC_ACQUIRE) != n && ++c < 3000000000L) {}
        if (c >= 3000000000L) { fprintf(stderr, "no answer in round %d (mode %d)\n", n, mode); fl[0] = 1 << 30; break; }
        if (n > 100) rtt.push_back(us_since(t0));
        const auto t1 = clk::now();
        while (us_since(t1) < 50.0) {}  // idle between rounds: the next one starts from a quiet line, like a layer end
    }
    if (rtt.empty()) return 1;
    ev.wait();
    char what[80];
    snprintf(what, sizeof what, "round trip, store mode %d, load mode %d", store_mode, load_mode);
    stats(what, rtt, "us");
    for (auto &v : rtt) v /= 2;
    stats("one way (half of the round trip)", rtt, "us");
    return 0;
}

// One direction only: a kernel that stores an increasing counter every D microseconds (a counted spin, calibrated by an unobserved run of the same kernel) and a CPU thread that
// polls the word and notes when each value is first seen. There is no clock shared by the GPU and the CPU, so the absolute delay of a store is not measurable here: the result is the
// delay of each value in excess of the fastest one (T(n) - n x D, minus its minimum over the run), and the burst size (values that appear together in one poll).
static int bench_flag_one_way(int n_writes, int spin, int store_mode) {
    sycl::queue q{sycl::gpu_selector_v};
    int *fl = sycl::malloc_host<int>(64, q);
    auto run = [&](bool observe, std::vector<double> *t_seen, std::vector<int> *vals) -> double {
        memset(fl, 0, 64 * sizeof(int));
        const auto t0 = clk::now();
        auto ev = q.single_task([=]() {
            volatile int *p = &fl[0];
            sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::system, sycl::access::address_space::global_space> ps(fl[0]);
            volatile int sink = 0;
            for (int n = 1; n <= n_writes; n++) {
                for (int k = 0; k < spin; k++) sink = sink + k;
                if (store_mode == 0) *p = n;
                else if (store_mode == 1) ps.store(n);
                else { *p = n; sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system); }
            }
        });
        if (observe) {
            int last = 0;
            while (last < n_writes) {
                const int v = __atomic_load_n(&fl[0], __ATOMIC_ACQUIRE);
                if (v != last) { t_seen->push_back(us_since(t0)); vals->push_back(v); last = v; }
            }
        }
        ev.wait();
        return us_since(t0);
    };
    run(false, nullptr, nullptr);  // warm-up (JIT, first launch)
    const double total = run(false, nullptr, nullptr);
    std::vector<double> ts;
    std::vector<int> vs;
    ts.reserve(n_writes + 8);
    vs.reserve(n_writes + 8);
    run(true, &ts, &vs);
    // the kernel's launch time is not known: take it as the time of the first value minus one interval
    const double D = total / n_writes;  // includes the launch and the end of the kernel: an upper bound of the interval
    std::vector<double> lag;
    int prev = 0, burst_max = 0, bursts = 0;
    for (size_t i = 0; i < ts.size(); i++) {
        const int jump = vs[i] - prev;
        prev = vs[i];
        burst_max = std::max(burst_max, jump);
        if (jump > 1) bursts++;
        lag.push_back(ts[i] - (double)vs[i] * D);
    }
    const double base = *std::min_element(lag.begin(), lag.end());
    for (auto &v : lag) v -= base;
    printf("kernel: %d stores, spin %d, store mode %d, an unobserved run takes %.1f ms: %.1f us per store\n", n_writes, spin, store_mode, total / 1000.0, D);
    printf("values seen: %zu of %d; polls that saw more than one new value: %d, the most at once: %d\n", ts.size(), n_writes, bursts, burst_max);
    stats("excess delay over the fastest value", lag, "us");
    return 0;
}

// The same, with one short kernel per store (what a flag at the end of a layer is: a tiny kernel at the end of the layer's work, enqueued ahead like every other kernel of the token).
// The kernels are submitted one after the other without waiting; the CPU polls the word. If the store of each kernel is seen when that kernel ends, the values are seen one by one.
static int bench_flag_kernels(int n_writes, int spin) {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    int *fl = sycl::malloc_host<int>(64, q);
    auto run = [&](bool observe, std::vector<double> *t_seen, std::vector<int> *vals) -> double {
        memset(fl, 0, 64 * sizeof(int));
        const auto t0 = clk::now();
        for (int n = 1; n <= n_writes; n++)
            q.single_task([=]() {
                volatile int sink = 0;
                for (int k = 0; k < spin; k++) sink = sink + k;
                *(volatile int *)&fl[0] = n;
            });
        if (observe) {
            int last = 0;
            while (last < n_writes) {
                const int v = __atomic_load_n(&fl[0], __ATOMIC_ACQUIRE);
                if (v != last) { t_seen->push_back(us_since(t0)); vals->push_back(v); last = v; }
            }
        }
        q.wait();
        return us_since(t0);
    };
    run(false, nullptr, nullptr);
    const double total = run(false, nullptr, nullptr);
    std::vector<double> ts;
    std::vector<int> vs;
    ts.reserve(n_writes + 8);
    vs.reserve(n_writes + 8);
    run(true, &ts, &vs);
    const double D = total / n_writes;
    std::vector<double> gap;
    int prev = 0, burst_max = 0, multi = 0;
    for (size_t i = 0; i < ts.size(); i++) {
        const int jump = vs[i] - prev;
        prev = vs[i];
        burst_max = std::max(burst_max, jump);
        if (jump > 1) multi++;
        if (i) gap.push_back(ts[i] - ts[i - 1]);
    }
    printf("%d kernels of one store (spin %d), submitted back to back: an unobserved run takes %.1f ms: %.1f us per kernel\n", n_writes, spin, total / 1000.0, D);
    printf("values seen: %zu of %d; polls that saw more than one new value: %d, the most at once: %d\n", ts.size(), n_writes, multi, burst_max);
    if (!gap.empty()) stats("time between two seen values", gap, "us");
    return 0;
}

static int bench_poll(double seconds) {
    static std::atomic<int> word{0};
    const auto t0 = clk::now();
    long n = 0;
    while (us_since(t0) < seconds * 1e6) { if (word.load(std::memory_order_acquire) != 0) break; n++; }
    printf("polled %ld times in %.1f s\n", n, seconds);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 3 && !strcmp(argv[1], "router")) return bench_router(argv[2], argc > 3 ? atoi(argv[3]) : 30);
    if (argc >= 2 && !strcmp(argv[1], "flag")) return bench_flag(argc > 2 ? atoi(argv[2]) : 5000, argc > 3 ? atoi(argv[3]) : 0);
    if (argc >= 2 && !strcmp(argv[1], "flag1")) return bench_flag_one_way(argc > 2 ? atoi(argv[2]) : 2000, argc > 3 ? atoi(argv[3]) : 20000, argc > 4 ? atoi(argv[4]) : 0);
    if (argc >= 2 && !strcmp(argv[1], "flagk")) return bench_flag_kernels(argc > 2 ? atoi(argv[2]) : 2000, argc > 3 ? atoi(argv[3]) : 3000);
    if (argc >= 3 && !strcmp(argv[1], "poll")) return bench_poll(atof(argv[2]));
    fprintf(stderr, "usage: spec_bench router ROUTER.bin [tokens] | flag [rounds] | poll SECONDS\n");
    return 2;
}
