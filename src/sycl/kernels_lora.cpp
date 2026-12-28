#include "kernels_lora.h"
#include "sycl_dev.hpp"
#include "sycl_guard.h"

#include <sycl/sycl.hpp>

void sk_lora_apply_rows(const float *x, float *y, int n_rows, int n_in, int n_out_sel, int rank, float scale,
                        const float *a, const float *b, const int *row_ids, float *tmp) {
    if (n_rows <= 0 || n_in <= 0 || n_out_sel <= 0 || rank <= 0 || scale == 0.0f) return;
    sk_enter("sk_lora_apply");
    sk_guard("x", x, (size_t)n_rows * (size_t)n_in * sizeof(float));
    sk_guard("y", y, (size_t)n_rows * (size_t)n_out_sel * sizeof(float));
    sk_guard("a", a, (size_t)rank * (size_t)n_in * sizeof(float));
    if (!row_ids) sk_guard("b", b, (size_t)n_out_sel * (size_t)rank * sizeof(float));
    else sk_guard("row_ids", row_ids, (size_t)n_out_sel * sizeof(int));
    sk_guard("tmp", tmp, (size_t)n_rows * (size_t)rank * sizeof(float));

    sycl::queue &q = sk_queue();
    const size_t nr = (size_t)n_rows;
    const size_t ni = (size_t)n_in;
    const size_t no = (size_t)n_out_sel;
    const size_t rk = (size_t)rank;

    // Step 1: tmp[row][r] = sum_{i=0}^{n_in-1} A[r][i] * x[row][i]
    // One work-group per (row, r) pair with deterministic reduction over n_in.
    constexpr size_t WG_A = 64;
    const size_t groups_a = nr * rk;
    q.parallel_for(sycl::nd_range<1>(groups_a * WG_A, WG_A), [=](sycl::nd_item<1> it) {
        const size_t gidx = it.get_group(0);
        const size_t row = gidx / rk;
        const size_t r = gidx % rk;
        const size_t lid = it.get_local_id(0);
        const float *xr = x + row * ni;
        const float *ar = a + r * ni;
        float acc = 0.0f;
        for (size_t i = lid; i < ni; i += WG_A) acc += ar[i] * xr[i];
        const float sum = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
        if (lid == 0) tmp[row * rk + r] = sum;
    });

    // Step 2: y[row][o] += scale * sum_{r=0}^{rank-1} B[row_ids?row_ids[o]:o][r] * tmp[row][r]
    constexpr size_t WG_B = 128;
    const size_t total_b = nr * no;
    const size_t global_b = ((total_b + WG_B - 1) / WG_B) * WG_B;
    q.parallel_for(sycl::nd_range<1>(global_b, WG_B), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_linear_id();
        if (idx >= total_b) return;
        const size_t row = idx / no;
        const size_t o = idx % no;
        const size_t b_row = row_ids ? (size_t)row_ids[o] : o;
        const float *br = b + b_row * rk;
        const float *tr = tmp + row * rk;
        float acc = 0.0f;
        for (size_t r = 0; r < rk; r++) acc += br[r] * tr[r];
        y[idx] += scale * acc;
    });
}
