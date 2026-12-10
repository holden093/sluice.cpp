// Q4.10q: the practical peaks of the Xe2 iGPU on this laptop, with micro-kernels (a test-only tool, no engine change):
//   1. XMX BF16 throughput: joint_matrix 8x16x16 (bf16 x bf16 -> float), operands loaded once, 8 independent accumulators per sub-group, mad in a long loop (registers only, no memory traffic): the matrix
//      engines' own rate. Result in TFLOPS (2 * 8 * 16 * 16 flops a mad).
//   2. XMX INT8 throughput: joint_matrix 8x16x32 (int8 x int8 -> int32), the same way. Result in TOPS (2 * 8 * 16 * 32 ops a mad).
//   3. Streaming read bandwidth: a work-group-strided read of a 1 GiB device buffer with 16-byte loads (the sum is written so that the read stays). Result in GB/s (1e9 bytes).
//  Each case runs REPS times after a warm-up; the GPU's actual clock (act_freq of sysfs, sampled every 5 ms while the kernel runs) is printed per case, since the achievable rate scales with it.
// Build: icpx -fsycl -fsycl-targets=intel_gpu_lnl_m -O3 tools/sycl/peak_bench.cpp -o build/peak_bench. Run: build/peak_bench [reps].
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <sycl/sycl.hpp>
#include <thread>
#include <unistd.h>
#include <vector>

namespace mxe = sycl::ext::oneapi::experimental::matrix;
using sycl::ext::oneapi::bfloat16;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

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
    // mean of the non-zero samples, and how many samples there were
    double stop(int *n) {
        run = false;
        th.join();
        double s = 0;
        int k = 0;
        for (int v : act) if (v > 0) { s += v; k++; }
        *n = (int)act.size();
        return k ? s / k : 0;
    }
};

constexpr int ITERS = 4096, NACC = 8;

template <class TA, class TC, int M, int K, bool BF> static double mad_kernel(sycl::queue &q, TA *a, TA *b, TC *out, int groups) {
    const double t0 = now_s();
    q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<1>((size_t)groups * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            mxe::joint_matrix<sycl::sub_group, TA, mxe::use::a, M, K, mxe::layout::row_major> am;
            mxe::joint_matrix<sycl::sub_group, TA, mxe::use::b, K, 16, mxe::layout::ext_intel_packed> bm;
            mxe::joint_matrix<sycl::sub_group, TC, mxe::use::accumulator, M, 16> acc[NACC];
            auto gp = [](TA *p) { return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p); };
            mxe::joint_matrix_load(sg, am, gp(a), K);
            mxe::joint_matrix_load(sg, bm, gp(b), 32);
            for (int i = 0; i < NACC; i++) mxe::joint_matrix_fill(sg, acc[i], TC(0));
            for (int it2 = 0; it2 < ITERS; it2++)
                for (int i = 0; i < NACC; i++) mxe::joint_matrix_mad(sg, acc[i], am, bm, acc[i]);
            for (int i = 0; i < NACC; i++)
                mxe::joint_matrix_store(sg, acc[i], sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(out + (size_t)it.get_group(0) * NACC * M * 16 + (size_t)i * M * 16), 16, mxe::layout::row_major);
        });
    }).wait();
    return now_s() - t0;
}

int main(int argc, char **argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 5;
    sycl::queue q{sycl::gpu_selector_v};
    printf("DEVICE %s, max compute units %u, max clock %u MHz\n", q.get_device().get_info<sycl::info::device::name>().c_str(), q.get_device().get_info<sycl::info::device::max_compute_units>(),
           q.get_device().get_info<sycl::info::device::max_clock_frequency>());
    const int groups = 8192;
    Clock clk;
    // BF16
    {
        bfloat16 *a = sycl::malloc_device<bfloat16>(8 * 16, q), *b = sycl::malloc_device<bfloat16>(16 * 16, q);
        float *out = sycl::malloc_device<float>((size_t)groups * NACC * 8 * 16, q);
        std::vector<bfloat16> ha(8 * 16, bfloat16(0.01f)), hb(16 * 16, bfloat16(0.01f));
        q.memcpy(a, ha.data(), ha.size() * 2).wait();
        q.memcpy(b, hb.data(), hb.size() * 2).wait();
        mad_kernel<bfloat16, float, 8, 16, true>(q, a, b, out, groups);
        for (int r = 0; r < reps; r++) {
            clk.start();
            const double t = mad_kernel<bfloat16, float, 8, 16, true>(q, a, b, out, groups);
            int ns;
            const double mhz = clk.stop(&ns);
            const double flops = 2.0 * 8 * 16 * 16 * (double)NACC * ITERS * groups;
            printf("RES bf16_xmx_8x16x16 rep=%d time_ms=%.2f TFLOPS=%.2f act_MHz=%.0f samples=%d\n", r, t * 1e3, flops / t / 1e12, mhz, ns);
        }
        sycl::free(a, q); sycl::free(b, q); sycl::free(out, q);
    }
    // INT8
    {
        int8_t *a = sycl::malloc_device<int8_t>(8 * 32, q), *b = sycl::malloc_device<int8_t>(32 * 16, q);
        int32_t *out = sycl::malloc_device<int32_t>((size_t)groups * NACC * 8 * 16, q);
        std::vector<int8_t> ha(8 * 32, 1), hb(32 * 16, 1);
        q.memcpy(a, ha.data(), ha.size()).wait();
        q.memcpy(b, hb.data(), hb.size()).wait();
        mad_kernel<int8_t, int32_t, 8, 32, false>(q, a, b, out, groups);
        for (int r = 0; r < reps; r++) {
            clk.start();
            const double t = mad_kernel<int8_t, int32_t, 8, 32, false>(q, a, b, out, groups);
            int ns;
            const double mhz = clk.stop(&ns);
            const double ops = 2.0 * 8 * 16 * 32 * (double)NACC * ITERS * groups;
            printf("RES int8_xmx_8x16x32 rep=%d time_ms=%.2f TOPS=%.2f act_MHz=%.0f samples=%d\n", r, t * 1e3, ops / t / 1e12, mhz, ns);
        }
        sycl::free(a, q); sycl::free(b, q); sycl::free(out, q);
    }
    // streaming read
    {
        const size_t bytes = (size_t)1 << 30, n4 = bytes / 16;
        sycl::uint4 *buf = sycl::malloc_device<sycl::uint4>(n4, q);
        uint32_t *sink = sycl::malloc_device<uint32_t>(1 << 16, q);
        q.memset(buf, 1, bytes).wait();
        auto run = [&] {
            const double t0 = now_s();
            q.submit([&](sycl::handler &h) {
                h.parallel_for(sycl::nd_range<1>((size_t)1 << 17, 256), [=](sycl::nd_item<1> it) {
                    const size_t gid = it.get_global_id(0), stride = it.get_global_range(0);
                    uint32_t s = 0;
                    for (size_t i = gid; i < n4; i += stride) { sycl::uint4 v = buf[i]; s += v.x() ^ v.y() ^ v.z() ^ v.w(); }
                    sink[gid & 0xffff] = s;
                });
            }).wait();
            return now_s() - t0;
        };
        run();
        for (int r = 0; r < reps; r++) {
            clk.start();
            const double t = run();
            int ns;
            const double mhz = clk.stop(&ns);
            printf("RES read_1GiB rep=%d time_ms=%.2f GBs=%.1f act_MHz=%.0f samples=%d\n", r, t * 1e3, bytes / t / 1e9, mhz, ns);
        }
        sycl::free(buf, q); sycl::free(sink, q);
    }
    return 0;
}
