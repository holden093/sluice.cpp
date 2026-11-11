// SY1 reference upper bound: int8 x int8 -> int32 matmul through oneDNN on the GPU (SYCL engine).
// Median of 5 runs after 3 warm-ups, from the SYCL event the primitive returns. The result is checked
// against a host GEMM on sampled rows. Usage: dnnl_int8 <size>   (M = N = K)
#include "common.hpp"
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <chrono>
#include <random>

using namespace sycl;

int main(int argc, char **argv) {
    const int S = argc > 1 ? atoi(argv[1]) : 4096, M = S, N = S, K = S;
    queue q(gpu_selector_v, {property::queue::in_order{}, property::queue::enable_profiling{}});
    printf("device %s\n", q.get_device().get_info<info::device::name>().c_str());
    dnnl::engine eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
    dnnl::stream strm = dnnl::sycl_interop::make_stream(eng, q);
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    dnnl::memory::desc ad({M, K}, dt::s8, tag::ab), bd({K, N}, dt::s8, tag::any), cd({M, N}, dt::s32, tag::ab);
    dnnl::matmul::primitive_desc pd(eng, ad, bd, cd);
    printf("impl: %s\n", pd.impl_info_str());
    std::mt19937 rng(11);
    std::vector<int8_t> A(size_t(M) * K), B(size_t(K) * N);
    for (auto &x : A) x = int8_t(int(rng() % 255) - 127);
    for (auto &x : B) x = int8_t(int(rng() % 255) - 127);
    // B in the layout the primitive wants: reorder from plain ab
    dnnl::memory::desc bplain({K, N}, dt::s8, tag::ab);
    int8_t *dA = malloc_device<int8_t>(A.size(), q), *dBp = malloc_device<int8_t>(B.size(), q);
    int8_t *dBw = malloc_device<int8_t>(pd.weights_desc().get_size(), q);
    int32_t *dC = malloc_device<int32_t>(size_t(M) * N, q);
    q.memcpy(dA, A.data(), A.size());
    q.memcpy(dBp, B.data(), B.size()).wait();
    dnnl::memory ma(ad, eng, dA), mbp(bplain, eng, dBp), mb(pd.weights_desc(), eng, dBw), mc(cd, eng, dC);
    dnnl::reorder(mbp, mb).execute(strm, mbp, mb);
    strm.wait();
    dnnl::matmul prim(pd);
    std::unordered_map<int, dnnl::memory> args = {{DNNL_ARG_SRC, ma}, {DNNL_ARG_WEIGHTS, mb}, {DNNL_ARG_DST, mc}};
    const double ms = time_median("oneDNN int8 matmul", [&] { return dnnl::sycl_interop::execute(prim, strm, args); });
    // Back to back: 20 executes on the same in-order stream, one wait, wall clock per call; 3 repeats.
    // A single call waited for leaves the GPU idle between calls, so at small sizes its event time is
    // higher than the throughput the primitive reaches when calls follow each other.
    std::vector<double> b2b;
    for (int rep = 0; rep < 3; rep++) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; i++) dnnl::sycl_interop::execute(prim, strm, args);
        strm.wait();
        const double ms_call = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20;
        b2b.push_back(ms_call);
        printf("  oneDNN int8 matmul wall per call, 20 back-to-back: %.4f ms (%.2f TOPS)  [%s]\n", ms_call,
               2.0 * M * N * K / (ms_call * 1e-3) / 1e12, conditions().c_str());
    }
    printf("RESULT onednn_int8_%d_b2b_TOPS %.2f\n", S, 2.0 * M * N * K / (median(b2b) * 1e-3) / 1e12);
    std::vector<int32_t> C(size_t(M) * N);
    q.memcpy(C.data(), dC, C.size() * 4).wait();
    long bad = 0;
    for (int m = 0; m < M; m += M / 64)
        for (int n = 0; n < N; n++) {
            int32_t s = 0;
            for (int k = 0; k < K; k++) s += int32_t(A[size_t(m) * K + k]) * int32_t(B[size_t(k) * N + n]);
            if (s != C[size_t(m) * N + n]) bad++;
        }
    printf("check (64 rows x all columns): %s (%ld wrong)\n", bad ? "FAIL" : "OK", bad);
    printf("RESULT onednn_int8_%d_event_TOPS %.2f\n", S, 2.0 * M * N * K / (ms * 1e-3) / 1e12);
    printf("end: %s\n", conditions().c_str());
    return bad != 0;
}
