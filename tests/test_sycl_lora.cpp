#include "sycl/kernels_lora.h"
#include "sycl/sycl_dev.hpp"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"

extern "C" {
#include "lora.h"
}

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static void fill_vals(float *p, size_t n, float seed) {
    for (size_t i = 0; i < n; i++) p[i] = std::sin(seed + (float)i * 0.29f) * 0.4f;
}

static void check_close(const float *got, const float *want, size_t n, const char *label) {
    float max_err = 0.0f;
    for (size_t i = 0; i < n; i++) {
        const float diff = std::fabs(got[i] - want[i]);
        const float scale = std::fmax(1.0f, std::fmax(std::fabs(got[i]), std::fabs(want[i])));
        if (diff > max_err) max_err = diff;
        if (diff > 1e-4f * scale) {
            std::fprintf(stderr, "FAIL %s at [%zu]: got=%g want=%g diff=%g\n", label, i, got[i], want[i], diff);
            std::exit(1);
        }
    }
    std::printf("  ok %-34s max_err=%.3e\n", label, max_err);
}

static void run_case(const char *label, int n_rows, int n_in, int n_out, const std::vector<int> &ranks, const std::vector<float> &scales) {
    const size_t x_n = (size_t)n_rows * (size_t)n_in;
    const size_t y_n = (size_t)n_rows * (size_t)n_out;
    int max_r = 0;
    for (int r : ranks) if (r > max_r) max_r = r;

    float *x = static_cast<float *>(sy_alloc_shared(x_n * sizeof(float)));
    float *y_gpu = static_cast<float *>(sy_alloc_shared(y_n * sizeof(float)));
    float *tmp = static_cast<float *>(sy_alloc_shared((size_t)n_rows * (size_t)max_r * sizeof(float)));
    assert(x && y_gpu && tmp);

    std::vector<float> y_cpu(y_n);
    fill_vals(x, x_n, 1.5f);
    fill_vals(y_cpu.data(), y_n, 2.5f);
    std::memcpy(y_gpu, y_cpu.data(), y_n * sizeof(float));

    // Build lora_set for CPU reference and shared buffers for GPU kernel.
    const int np = (int)ranks.size();
    std::vector<lora_pair> pairs(np);
    std::vector<const lora_pair *> pptrs(np);
    std::vector<float *> gpu_a(np), gpu_b(np);
    for (int i = 0; i < np; i++) {
        const int r = ranks[i];
        const size_t an = (size_t)r * (size_t)n_in;
        const size_t bn = (size_t)n_out * (size_t)r;
        gpu_a[i] = static_cast<float *>(sy_alloc_shared(an * sizeof(float)));
        gpu_b[i] = static_cast<float *>(sy_alloc_shared(bn * sizeof(float)));
        assert(gpu_a[i] && gpu_b[i]);
        fill_vals(gpu_a[i], an, 3.0f + (float)i * 7.0f);
        fill_vals(gpu_b[i], bn, 4.0f + (float)i * 11.0f);
        pairs[i] = {(char *)"output.weight", n_in, n_out, r, scales[i], gpu_a[i], gpu_b[i]};
        pptrs[i] = &pairs[i];
    }
    lora_target tg = {"output.weight", n_in, n_out, pptrs.data(), np};
    lora_set ls = {nullptr, 0, &tg, 1, 1, ""};

    lora_apply(&ls, "output.weight", x, y_cpu.data(), n_rows);
    for (int i = 0; i < np; i++) {
        sk_lora_apply(x, y_gpu, n_rows, n_in, n_out, ranks[i], scales[i], gpu_a[i], gpu_b[i], tmp);
    }
    sk_wait();
    check_close(y_gpu, y_cpu.data(), y_n, label);

    for (int i = 0; i < np; i++) { sy_free(gpu_a[i]); sy_free(gpu_b[i]); }
    sy_free(x);
    sy_free(y_gpu);
    sy_free(tmp);
}

static void run_subset_case() {
    const int n_rows = 2, n_in = 129, n_out = 64, n_sel = 13, rank = 37;
    const float scale = 0.75f;
    float *x = static_cast<float *>(sy_alloc_shared((size_t)n_rows * n_in * sizeof(float)));
    float *a = static_cast<float *>(sy_alloc_shared((size_t)rank * n_in * sizeof(float)));
    float *b = static_cast<float *>(sy_alloc_shared((size_t)n_out * rank * sizeof(float)));
    float *y_gpu = static_cast<float *>(sy_alloc_shared((size_t)n_rows * n_sel * sizeof(float)));
    float *tmp = static_cast<float *>(sy_alloc_shared((size_t)n_rows * rank * sizeof(float)));
    int *row_ids = static_cast<int *>(sy_alloc_shared((size_t)n_sel * sizeof(int)));
    assert(x && a && b && y_gpu && tmp && row_ids);

    fill_vals(x, (size_t)n_rows * n_in, 9.1f);
    fill_vals(a, (size_t)rank * n_in, 10.2f);
    fill_vals(b, (size_t)n_out * rank, 11.3f);
    std::vector<float> y_full((size_t)n_rows * n_out);
    std::vector<float> y_sel_init((size_t)n_rows * n_sel);
    fill_vals(y_full.data(), y_full.size(), 12.4f);
    for (int o = 0; o < n_sel; o++) row_ids[o] = (o * 5 + 3) % n_out;
    for (int t = 0; t < n_rows; t++)
        for (int o = 0; o < n_sel; o++)
            y_sel_init[(size_t)t * n_sel + o] = y_full[(size_t)t * n_out + row_ids[o]];
    std::memcpy(y_gpu, y_sel_init.data(), y_sel_init.size() * sizeof(float));

    lora_pair p = {(char *)"output.weight", n_in, n_out, rank, scale, a, b};
    const lora_pair *pp = &p;
    lora_target tg = {"output.weight", n_in, n_out, &pp, 1};
    lora_set ls = {nullptr, 0, &tg, 1, 1, ""};
    lora_apply(&ls, "output.weight", x, y_full.data(), n_rows);

    std::vector<float> y_want((size_t)n_rows * n_sel);
    for (int t = 0; t < n_rows; t++)
        for (int o = 0; o < n_sel; o++)
            y_want[(size_t)t * n_sel + o] = y_full[(size_t)t * n_out + row_ids[o]];

    sk_lora_apply_rows(x, y_gpu, n_rows, n_in, n_sel, rank, scale, a, b, row_ids, tmp);
    sk_wait();
    check_close(y_gpu, y_want.data(), y_want.size(), "subset row_ids rank=37");

    sy_free(x); sy_free(a); sy_free(b); sy_free(y_gpu); sy_free(tmp); sy_free(row_ids);
}

int main() {
    (void)sy_queue(); // selects Level Zero GPU, or OpenCL CPU in JIT builds, else exits 77
    std::printf("test_sycl_lora on %s\n", sy_device_name());
    run_case("single tok rank=8", 1, 256, 128, {8}, {2.0f});
    run_case("single tok rank=37", 1, 257, 300, {37}, {1.0f});
    run_case("batch=5 rank=32", 5, 512, 256, {32}, {0.5f});
    run_case("batch=4 multi rank=8+32+37", 4, 300, 193, {8, 32, 37}, {1.25f, -0.5f, 0.3f});
    run_subset_case();
    std::printf("test_sycl_lora: ok\n");
    return 0;
}
