// SY1 raw numbers in SYCL: memory bandwidth (read-sum, copy) and an int8 x int8 -> int32 GEMM with
// joint_matrix. Every timing is the median of 5 runs after 3 warm-ups, from SYCL event profiling.
// Results are checked: the sum and the copy against the host, the GEMM against a host GEMM on a small
// problem (for every tile configuration) and against a host checksum of C on the timed size.
#include "common.hpp"
#include <cstdint>
#include <cstring>
#include <random>

namespace mx = sycl::ext::oneapi::experimental::matrix;
using namespace sycl;

static const char *mtype(mx::matrix_type t) {
    switch (t) {
    case mx::matrix_type::bf16: return "bf16";
    case mx::matrix_type::fp16: return "fp16";
    case mx::matrix_type::tf32: return "tf32";
    case mx::matrix_type::fp32: return "fp32";
    case mx::matrix_type::fp64: return "fp64";
    case mx::matrix_type::sint8: return "s8";
    case mx::matrix_type::sint16: return "s16";
    case mx::matrix_type::sint32: return "s32";
    case mx::matrix_type::sint64: return "s64";
    case mx::matrix_type::uint8: return "u8";
    case mx::matrix_type::uint16: return "u16";
    case mx::matrix_type::uint32: return "u32";
    case mx::matrix_type::uint64: return "u64";
    }
    return "?";
}

static uint32_t hash32(uint64_t i) {
    uint64_t x = i * 0x9E3779B97F4A7C15ull;
    x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 32;
    return uint32_t(x);
}

// ---- bandwidth ----------------------------------------------------------------------------------
static void bandwidth(queue &q) {
    const size_t bytes = size_t(1) << 30, nw = bytes / 4, nv = bytes / 16;
    uint32_t *src = malloc_device<uint32_t>(nw, q), *dst = malloc_device<uint32_t>(nw, q);
    std::vector<uint32_t> h(nw);
    uint32_t want = 0;
    for (size_t i = 0; i < nw; i++) { h[i] = hash32(i); want += h[i]; }
    q.memcpy(src, h.data(), bytes).wait();
    const size_t items = size_t(1) << 22; // each reads 16 uint4 = 256 bytes, grid-stride
    uint32_t *part = malloc_device<uint32_t>(items, q);
    auto rd = [&] {
        return q.submit([&](handler &cgh) {
            const uint4 *s = reinterpret_cast<const uint4 *>(src);
            cgh.parallel_for(nd_range<1>(items, 256), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                uint32_t acc = 0;
                for (size_t i = it.get_global_id(0); i < nv; i += items) {
                    uint4 v = s[i];
                    acc += v.x() + v.y() + v.z() + v.w();
                }
                part[it.get_global_id(0)] = acc;
            });
        });
    };
    const double ms_r = time_median("read-sum 1 GiB", rd);
    std::vector<uint32_t> hp(items);
    q.memcpy(hp.data(), part, items * 4).wait();
    uint32_t got = 0;
    for (uint32_t x : hp) got += x;
    printf("  read-sum check: device %u host %u %s\n", got, want, got == want ? "OK" : "MISMATCH");
    printf("RESULT read_GBps %.2f\n", double(bytes) / (ms_r * 1e-3) / 1e9);

    auto cp = [&] {
        return q.submit([&](handler &cgh) {
            const uint4 *s = reinterpret_cast<const uint4 *>(src);
            uint4 *d = reinterpret_cast<uint4 *>(dst);
            cgh.parallel_for(nd_range<1>(items, 256), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                for (size_t i = it.get_global_id(0); i < nv; i += items) d[i] = s[i];
            });
        });
    };
    const double ms_c = time_median("copy 1 GiB", cp);
    std::vector<uint32_t> hd(nw);
    q.memcpy(hd.data(), dst, bytes).wait();
    printf("  copy check: %s\n", memcmp(hd.data(), h.data(), bytes) == 0 ? "OK" : "MISMATCH");
    printf("RESULT copy_GBps_read_plus_write %.2f copy_GBps_bytes_copied %.2f\n",
           2.0 * bytes / (ms_c * 1e-3) / 1e9, double(bytes) / (ms_c * 1e-3) / 1e9);
    auto mc = [&] { return q.memcpy(dst, src, bytes); };
    const double ms_m = time_median("q.memcpy 1 GiB device to device", mc);
    printf("RESULT memcpy_GBps_read_plus_write %.2f\n", 2.0 * bytes / (ms_m * 1e-3) / 1e9);
    free(src, q); free(dst, q); free(part, q);
}

// ---- int8 GEMM ----------------------------------------------------------------------------------
// A is M x K row-major s8. B (K x N) is stored packed for the matrix unit: element (k, n) at
// ((k / 4) * N + n) * 4 + k % 4. C is M x N row-major s32.
template <int TMT, int TNT, int WGM, int WGN>
event gemm(queue &q, const int8_t *A, const int8_t *Bp, int32_t *C, int M, int N, int K) {
    const int gm = M / (8 * TMT * WGM), gn = N / (16 * TNT * WGN);
    return q.submit([&](handler &cgh) {
        cgh.parallel_for(nd_range<2>({size_t(gm) * WGM, size_t(gn) * WGN * 16}, {size_t(WGM), size_t(WGN) * 16}),
                         [=](nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int sm = int(it.get_group(0)) * WGM + int(it.get_local_id(0));
            const int sn = int(it.get_group(1)) * WGN + int(it.get_local_id(1)) / 16;
            const int row0 = sm * 8 * TMT, col0 = sn * 16 * TNT;
            mx::joint_matrix<sub_group, int32_t, mx::use::accumulator, 8, 16> c[TMT][TNT];
            for (int i = 0; i < TMT; i++)
                for (int j = 0; j < TNT; j++) mx::joint_matrix_fill(sg, c[i][j], 0);
            for (int k = 0; k < K; k += 32) {
                mx::joint_matrix<sub_group, int8_t, mx::use::a, 8, 32, mx::layout::row_major> a[TMT];
                mx::joint_matrix<sub_group, int8_t, mx::use::b, 32, 16, mx::layout::ext_intel_packed> b[TNT];
                for (int i = 0; i < TMT; i++)
                    mx::joint_matrix_load(sg, a[i], address_space_cast<access::address_space::global_space, access::decorated::no>(A + size_t(row0 + 8 * i) * K + k), K);
                for (int j = 0; j < TNT; j++)
                    mx::joint_matrix_load(sg, b[j], address_space_cast<access::address_space::global_space, access::decorated::no>(Bp + (size_t(k / 4) * N + col0 + 16 * j) * 4), N * 4);
                for (int i = 0; i < TMT; i++)
                    for (int j = 0; j < TNT; j++) mx::joint_matrix_mad(sg, c[i][j], a[i], b[j], c[i][j]);
            }
            for (int i = 0; i < TMT; i++)
                for (int j = 0; j < TNT; j++)
                    mx::joint_matrix_store(sg, c[i][j], address_space_cast<access::address_space::global_space, access::decorated::no>(C + size_t(row0 + 8 * i) * N + col0 + 16 * j), N, mx::layout::row_major);
        });
    });
}

static void host_pack(const std::vector<int8_t> &B, std::vector<int8_t> &Bp, int N, int K) {
    for (int k = 0; k < K; k++)
        for (int n = 0; n < N; n++) Bp[(size_t(k / 4) * N + n) * 4 + k % 4] = B[size_t(k) * N + n];
}

struct cfg { int tm, tn, wm, wn; event (*fn)(queue &, const int8_t *, const int8_t *, int32_t *, int, int, int); };
#define CFG(a, b, c, d) {a, b, c, d, gemm<a, b, c, d>}

static void check_small(queue &q, const cfg &c) {
    const int M = 256, N = 256, K = 256;
    std::mt19937 rng(7);
    std::vector<int8_t> A(M * K), B(K * N), Bp(K * N);
    for (auto &x : A) x = int8_t(int(rng() % 255) - 127);
    for (auto &x : B) x = int8_t(int(rng() % 255) - 127);
    host_pack(B, Bp, N, K);
    int8_t *dA = malloc_device<int8_t>(M * K, q), *dB = malloc_device<int8_t>(K * N, q);
    int32_t *dC = malloc_device<int32_t>(M * N, q);
    q.memcpy(dA, A.data(), A.size()).wait();
    q.memcpy(dB, Bp.data(), Bp.size()).wait();
    c.fn(q, dA, dB, dC, M, N, K).wait();
    std::vector<int32_t> C(M * N);
    q.memcpy(C.data(), dC, C.size() * 4).wait();
    long bad = 0;
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            int32_t s = 0;
            for (int k = 0; k < K; k++) s += int32_t(A[m * K + k]) * int32_t(B[k * N + n]);
            if (s != C[m * N + n]) bad++;
        }
    printf("  config tile %dx%d wg %dx%d correctness (256^3 vs host): %s (%ld wrong)\n", c.tm, c.tn, c.wm, c.wn, bad ? "FAIL" : "OK", bad);
    free(dA, q); free(dB, q); free(dC, q);
    if (bad) exit(1);
}

static void int8_gemm(queue &q, int S, const std::vector<std::string> &only = {}) {
    const int M = S, N = S, K = S;
    std::mt19937 rng(11);
    std::vector<int8_t> A(size_t(M) * K), B(size_t(K) * N), Bp(size_t(K) * N);
    for (auto &x : A) x = int8_t(int(rng() % 255) - 127);
    for (auto &x : B) x = int8_t(int(rng() % 255) - 127);
    host_pack(B, Bp, N, K);
    int8_t *dA = malloc_device<int8_t>(A.size(), q), *dB = malloc_device<int8_t>(B.size(), q);
    int32_t *dC = malloc_device<int32_t>(size_t(M) * N, q);
    q.memcpy(dA, A.data(), A.size()).wait();
    q.memcpy(dB, Bp.data(), Bp.size()).wait();
    // host reference for 64 sampled rows (full K, all columns)
    const cfg cfgs[] = {CFG(2, 2, 2, 2), CFG(2, 2, 4, 4), CFG(4, 2, 2, 4), CFG(2, 4, 4, 2), CFG(4, 4, 2, 2),
                        CFG(4, 4, 4, 2), CFG(4, 4, 2, 4), CFG(4, 4, 4, 4), CFG(1, 4, 8, 2), CFG(2, 1, 4, 8)};
    double best = 1e30; int bi = -1;
    for (int ci = 0; ci < int(sizeof cfgs / sizeof cfgs[0]); ci++) {
        const cfg &c = cfgs[ci];
        if (!only.empty()) {
            char nm[32];
            snprintf(nm, sizeof nm, "%dx%d_%dx%d", c.tm, c.tn, c.wm, c.wn);
            if (std::find(only.begin(), only.end(), nm) == only.end()) continue;
        }
        if (M % (8 * c.tm * c.wm) || N % (16 * c.tn * c.wn)) continue;
        char what[96];
        snprintf(what, sizeof what, "int8 gemm %d^3 tile %dx%d wg %dx%d", S, c.tm, c.tn, c.wm, c.wn);
        double ms;
        try {
            ms = time_median(what, [&] { return c.fn(q, dA, dB, dC, M, N, K); });
        } catch (std::exception &e) { printf("  %s failed: %s\n", what, e.what()); continue; }
        printf("  %s: %.2f TOPS\n", what, 2.0 * M * N * K / (ms * 1e-3) / 1e12);
        if (ms < best) { best = ms; bi = ci; }
    }
    // result check of the best configuration on the timed size
    cfgs[bi].fn(q, dA, dB, dC, M, N, K).wait();
    std::vector<int32_t> C(size_t(M) * N);
    q.memcpy(C.data(), dC, C.size() * 4).wait();
    long bad = 0;
    for (int m = 0; m < M; m += M / 64)
        for (int n = 0; n < N; n++) {
            int32_t s = 0;
            for (int k = 0; k < K; k++) s += int32_t(A[size_t(m) * K + k]) * int32_t(B[size_t(k) * N + n]);
            if (s != C[size_t(m) * N + n]) bad++;
        }
    printf("  size %d best config tile %dx%d wg %dx%d, sampled-row check (64 rows x all columns): %s (%ld wrong)\n", S,
           cfgs[bi].tm, cfgs[bi].tn, cfgs[bi].wm, cfgs[bi].wn, bad ? "FAIL" : "OK", bad);
    printf("RESULT int8_gemm_%d_TOPS %.2f tile %dx%d wg %dx%d (best of the selected configurations)\n", S, 2.0 * M * N * K / (best * 1e-3) / 1e12,
           cfgs[bi].tm, cfgs[bi].tn, cfgs[bi].wm, cfgs[bi].wn);
    free(dA, q); free(dB, q); free(dC, q);
}

int main(int argc, char **argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    queue q(gpu_selector_v, property::queue::enable_profiling{});
    device d = q.get_device();
    printf("device: %s  driver %s  max_mem_alloc %zu  global_mem %zu\n", d.get_info<info::device::name>().c_str(),
           d.get_info<info::device::driver_version>().c_str(), size_t(d.get_info<info::device::max_mem_alloc_size>()),
           size_t(d.get_info<info::device::global_mem_size>()));
    printf("sub_group_sizes:");
    for (auto s : d.get_info<info::device::sub_group_sizes>()) printf(" %zu", size_t(s));
    printf("\njoint_matrix combinations (max_m max_n max_k | m n k | A B C D):\n");
    for (auto &c : d.get_info<ext::oneapi::experimental::info::device::matrix_combinations>())
        printf("  %zu %zu %zu | %zu %zu %zu | %s %s %s %s\n", c.max_msize, c.max_nsize, c.max_ksize, c.msize, c.nsize, c.ksize,
               mtype(c.atype), mtype(c.btype), mtype(c.ctype), mtype(c.dtype));
    printf("start: %s\n", conditions().c_str());
    if (mode == "all" || mode == "bw") bandwidth(q);
    if (mode == "sel") { // bench sel <size> <TMxTN_WMxWN>...: only these tile configurations (round 2)
        std::vector<std::string> only(argv + 3, argv + argc);
        int8_gemm(q, atoi(argv[2]), only);
    }
    if (mode == "all" || mode == "gemm") {
        const cfg first[] = {CFG(2, 2, 2, 2), CFG(2, 2, 4, 4), CFG(4, 2, 2, 4), CFG(2, 4, 4, 2), CFG(4, 4, 2, 2),
                             CFG(4, 4, 4, 2), CFG(4, 4, 2, 4), CFG(4, 4, 4, 4), CFG(1, 4, 8, 2), CFG(2, 1, 4, 8)};
        for (auto &c : first) check_small(q, c);
        int8_gemm(q, 4096);
        int8_gemm(q, 2048);
    }
    printf("end: %s\n", conditions().c_str());
    return 0;
}
