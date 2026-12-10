// Q4.10b-d step 1: which joint_matrix combinations does the Xe2 target accept for BF16, and does a tiny kernel compute them right? A test-only probe (no engine change).
//   1. the device's matrix_combinations query (the static-query source of truth for the runtime), printed for every entry with a bf16 operand;
//   2. one kernel per candidate shape (M x N x K with A bf16 row_major M x K, B bf16 packed K x N, C float): the tile product of random BF16 data against a double-precision reference;
//      the products of two BF16 values are exact in FP32, so the result differs from a float sum only by the order of the additions.
// Build: icpx -fsycl -fsycl-targets=intel_gpu_lnl_m tools/sycl/jm_probe.cpp -o build/jm_probe; run: build/jm_probe.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sycl/sycl.hpp>
#include <vector>

namespace mxe = sycl::ext::oneapi::experimental::matrix;
using sycl::ext::oneapi::bfloat16;

static const char *tn(mxe::matrix_type t) {
    switch (t) {
        case mxe::matrix_type::bf16: return "bf16";
        case mxe::matrix_type::fp16: return "fp16";
        case mxe::matrix_type::tf32: return "tf32";
        case mxe::matrix_type::fp32: return "fp32";
        case mxe::matrix_type::sint8: return "sint8";
        case mxe::matrix_type::uint8: return "uint8";
        case mxe::matrix_type::sint32: return "sint32";
        default: return "other";
    }
}

// One work-group of one sub-group (16 lanes) computes C[M][N] = A[M][K] * B[K][N] for K a multiple of KS (the instruction's K), accumulating over K in steps of KS.
template <int M, int N, int KS> static double probe(sycl::queue &q, int K) {
    std::vector<uint16_t> A((size_t)M * K), B((size_t)K * N);
    unsigned seed = 4242;
    auto rnd = [&] { return ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * 4.0f; };
    auto bf = [](float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); };
    auto fb = [](uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; };
    for (auto &x : A) x = bf(rnd());
    for (auto &x : B) x = bf(rnd());
    // B in the packed (VNNI) layout of the instruction: pairs of K rows interleaved: Bp[(k/2)][n][k%2]
    std::vector<uint16_t> Bp((size_t)K * N);
    for (int k = 0; k < K; k++)
        for (int n = 0; n < N; n++) Bp[((size_t)(k / 2) * N + n) * 2 + (k % 2)] = B[(size_t)k * N + n];
    uint16_t *dA = sycl::malloc_shared<uint16_t>(A.size(), q), *dB = sycl::malloc_shared<uint16_t>(Bp.size(), q);
    float *dC = sycl::malloc_shared<float>((size_t)M * N, q);
    memcpy(dA, A.data(), A.size() * 2);
    memcpy(dB, Bp.data(), Bp.size() * 2);
    for (int i = 0; i < M * N; i++) dC[i] = NAN;
    q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            mxe::joint_matrix<sycl::sub_group, bfloat16, mxe::use::a, M, KS, mxe::layout::row_major> a;
            mxe::joint_matrix<sycl::sub_group, bfloat16, mxe::use::b, KS, N, mxe::layout::ext_intel_packed> b;
            mxe::joint_matrix<sycl::sub_group, float, mxe::use::accumulator, M, N> c;
            mxe::joint_matrix_fill(sg, c, 0.0f);
            for (int k = 0; k < K; k += KS) {
                mxe::joint_matrix_load(sg, a, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(reinterpret_cast<const bfloat16 *>(dA) + k), K);
                mxe::joint_matrix_load(sg, b, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(reinterpret_cast<const bfloat16 *>(dB) + (size_t)(k / 2) * N * 2), N * 2);
                mxe::joint_matrix_mad(sg, c, a, b, c);
            }
            mxe::joint_matrix_store(sg, c, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(dC), N, mxe::layout::row_major);
        });
    }).wait();
    double worst = 0, big = 0;
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double ref = 0;
            for (int k = 0; k < K; k++) ref += (double)fb(A[(size_t)m * K + k]) * (double)fb(B[(size_t)k * N + n]);
            worst = std::max(worst, std::fabs(ref - dC[m * N + n]));
            big = std::max(big, std::fabs(ref));
        }
    sycl::free(dA, q);
    sycl::free(dB, q);
    sycl::free(dC, q);
    return worst / big;
}

int main() {
    sycl::queue q{sycl::gpu_selector_v};
    printf("DEVICE %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    auto combos = q.get_device().get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>();
    printf("COMBOS %zu entries\n", combos.size());
    for (const auto &c : combos)
        printf("COMBO A=%s B=%s C=%s D=%s  M=%zu N=%zu K=%zu (max %zu %zu %zu)\n", tn(c.atype), tn(c.btype), tn(c.ctype), tn(c.dtype), c.msize, c.nsize, c.ksize, c.max_msize, c.max_nsize, c.max_ksize);
    // candidate tiles: the instruction's K is 16 for bf16 on Xe2 (dpas, 8 rows)
    printf("PROBE 8x16x16 K=64  max relative error %.3e\n", probe<8, 16, 16>(q, 64));
    printf("PROBE 8x16x16 K=2048 max relative error %.3e\n", probe<8, 16, 16>(q, 2048));
    // the first version also probed 16 and 32 rows: the compiler rejects them for intel_gpu_lnl_m ("unsupported number of rows: 32, supported values: lower or equal 8", probe-build-32rows-rejected.log)
    printf("PROBE 4x16x16 K=64  max relative error %.3e\n", probe<4, 16, 16>(q, 64));
    return 0;
}
