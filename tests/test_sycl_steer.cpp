// SYCL steering kernel parity test: compares sk_steer_add and sk_steer_project
// against steer_apply_cpu (src/steer.c) for single-token, batched, and Qwen4 4-stream shapes.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include <sycl/sycl.hpp>

#include "sycl/kernels_steer.h"
#include "sycl/sycl_dev.hpp"
#include "sycl/sycl_kernels.h"
extern "C" {
#include "steer.h"
}

static int g_fail = 0;

static void check_case(const char *name, int mode, float scale, int n_rows, int n_embd) {
    sycl::queue &q = sk_queue();
    float *vec = sycl::malloc_shared<float>(static_cast<size_t>(n_embd), q);
    float *h_gpu = sycl::malloc_shared<float>(static_cast<size_t>(n_rows) * static_cast<size_t>(n_embd), q);
    std::vector<float> h_cpu(static_cast<size_t>(n_rows) * static_cast<size_t>(n_embd));

    // Deterministic pseudo-random inputs, vec unit-normalized for PROJECT.
    uint32_t st = 0x12345678u ^ static_cast<uint32_t>(n_rows * 17 + n_embd * 31 + mode * 13);
    auto next_f = [&]() -> float {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        return (static_cast<float>(st & 0xffffu) / 32768.0f) - 1.0f;
    };
    double ss = 0.0;
    for (int j = 0; j < n_embd; j++) {
        vec[j] = next_f();
        ss += static_cast<double>(vec[j]) * static_cast<double>(vec[j]);
    }
    if (mode == STEER_PROJECT) {
        const double inv = 1.0 / std::sqrt(ss);
        for (int j = 0; j < n_embd; j++) vec[j] = static_cast<float>(static_cast<double>(vec[j]) * inv);
    }
    for (size_t i = 0; i < h_cpu.size(); i++) {
        h_cpu[i] = next_f() * 4.0f;
        h_gpu[i] = h_cpu[i];
    }

    steer_apply_cpu(vec, mode, scale, h_cpu.data(), n_rows, n_embd);
    sk_steer_apply(vec, mode, scale, h_gpu, n_rows, n_embd);
    sk_wait();

    float max_diff = 0.0f;
    int bit_diff = 0;
    for (size_t i = 0; i < h_cpu.size(); i++) {
        uint32_t a, b;
        std::memcpy(&a, &h_cpu[i], 4);
        std::memcpy(&b, &h_gpu[i], 4);
        if (a != b) bit_diff++;
        const float d = std::fabs(h_cpu[i] - h_gpu[i]);
        if (d > max_diff) max_diff = d;
    }
    if (max_diff > 1e-6f) {
        std::fprintf(stderr, "FAIL %s: max_diff=%g bit_diff=%d\n", name, max_diff, bit_diff);
        g_fail++;
    } else {
        std::printf("ok   %s: max_diff=%g bit_diff=%d\n", name, max_diff, bit_diff);
    }
    sycl::free(vec, q);
    sycl::free(h_gpu, q);
}

int main() {
    check_case("add_single_2048", STEER_ADD, 0.75f, 1, 2048);
    check_case("add_batch_q4_4stream", STEER_ADD, -1.25f, 8 * 4, 2048);
    check_case("add_scale_zero", STEER_ADD, 0.0f, 4, 128);
    check_case("project_single_2048", STEER_PROJECT, 1.0f, 1, 2048);
    check_case("project_batch_q4_4stream", STEER_PROJECT, 0.6f, 8 * 4, 2048);
    check_case("project_odd_dim", STEER_PROJECT, 1.0f, 5, 197);
    check_case("project_scale_zero", STEER_PROJECT, 0.0f, 4, 128);
    if (g_fail) {
        std::fprintf(stderr, "test_sycl_steer: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_sycl_steer: PASS\n");
    return 0;
}
