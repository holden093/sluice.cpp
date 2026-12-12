// Q4.10k-a: the large BF16 batch products through oneMKL's BF16 GEMM (optional; compiled only when CMake found oneMKL, SLUICE_HAVE_ONEMKL).
//
// What sk_mm does for a BF16 weight with n >= SK_ONEMKL_MIN_N inputs (kernels.cpp hooks in before sk_mm_variant): the float inputs are rounded to BF16 by the rounding kernel below, which
// is kernels.cpp's bf_round (copied: that one is in an anonymous namespace) and so the CPU's f32_to_bf16 bit for bit; then
//   Y[n][n_rows] = Xbf16[n][n_in] . W[n_rows][n_in]^T          (oneapi::mkl::blas::row_major::gemm, BF16 A and B, float C, alpha 1, beta 0)
// with the weights as they lie in the file (the row stride is row_bytes / 2 elements) and Y with stride n_rows. The products of two BF16 values are exact in float, so oneMKL differs from the
// CPU only by the order of the additions (sk_mm's in-house kernel differs the same way). compute_mode::standard is passed explicitly, so that no environment variable of oneMKL can switch
// on a reduced-precision mode. oneMKL is a black box here: nothing in this file looks inside it.
// The call pattern follows ArcAngel's mm_lib_bf16 (MIT, src/qwen4.cpp of the local ArcAngel checkout), which rounds the activations to BF16 and calls this gemm with float accumulation.
#include <oneapi/mkl/blas.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstdlib>

extern "C" {
#include "util.h"
}
#include "sycl_kernels.h"

namespace {

using sycl::ext::oneapi::bfloat16;

// The same function as kernels.cpp's bf_round (round to nearest even; ggml's NaN rule: (u >> 16) | 64).
inline uint16_t bf_bits(float x) {
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
    return (uint16_t)((u & 0x7fffffffu) > 0x7f800000u ? (u >> 16) | 64u : (u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

// The rounded inputs, a device scratch grown when a call needs more (exact size, like kernels.cpp's scratch: no slack). A wait precedes the free, so no kernel still reads it.
uint16_t *g_xb = nullptr;
size_t g_xb_count = 0;

uint16_t *xb_scratch(sycl::queue &q, size_t count) {
    if (count > g_xb_count) {
        q.wait();
        if (g_xb) sycl::free(g_xb, q);
        g_xb_count = count;
        g_xb = sycl::malloc_device<uint16_t>(count, q);
        if (!g_xb) die("sycl onemkl: scratch of %zu bytes failed", count * 2);
    }
    return g_xb;
}

} // namespace

// kernels.cpp's hook (declared there): Y = round(X) . W^T for a BF16 W of n_rows rows of n_in values, row_bytes apart; X is n x n_in floats, Y n x n_rows floats.
extern "C" void onemkl_gemm_bf16(sycl::queue &q, const void *w, size_t row_bytes, const float *x, float *y, int n_in, int n_rows, int n) {
    const size_t count = (size_t)n * (size_t)n_in;
    uint16_t *xb = xb_scratch(q, count);
    sycl::event e = q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) { xb[i] = bf_bits(x[i]); });
    oneapi::mkl::blas::row_major::gemm(q, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans, n, n_rows, n_in, 1.0f, reinterpret_cast<const bfloat16 *>(xb), n_in,
                                       reinterpret_cast<const bfloat16 *>(w), (std::int64_t)(row_bytes / 2), 0.0f, y, n_rows, oneapi::mkl::blas::compute_mode::standard,
                                       std::vector<sycl::event>{e});
}

// Frees the scratch (sk_mm_reset_scratch).
extern "C" void onemkl_reset_scratch(sycl::queue &q) {
    q.wait();
    if (g_xb) sycl::free(g_xb, q);
    g_xb = nullptr;
    g_xb_count = 0;
}

// Test only (T3): the rounding kernel on its own, out[i] = the BF16 bits of x[i].
extern "C" void onemkl_round_bf16(sycl::queue &q, const float *x, uint16_t *out, size_t count) {
    q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) { out[i] = bf_bits(x[i]); });
}
