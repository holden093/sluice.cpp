// SYCL activation steering kernels (src/sycl/kernels_steer.h).
// Matches steer_apply_cpu (src/steer.c) bit-for-bit:
//   - sk_steer_add:     h[r, j] += scale * vec[j]
//   - sk_steer_project: fixed 32-lane strided dot-product sum matching STEER_DOT_LANES order,
//                       then h[r, j] -= (scale * dot) * vec[j].
// Compiled with -fp-model=precise -foffload-fp32-prec-div -foffload-fp32-prec-sqrt.
#include "kernels_steer.h"
#include "sycl_dev.hpp"

extern "C" {
#include "steer.h"
}

namespace {

inline sycl::queue &Q() { return sk_queue(); }

} // namespace

void sk_steer_add(const float *vec, float scale, float *h, int n_rows, int n_embd) {
    if (!vec || scale == 0.0f || !h || n_rows <= 0 || n_embd <= 0) return;
    const size_t total = static_cast<size_t>(n_rows) * static_cast<size_t>(n_embd);
    const size_t wg = 128;
    const size_t n_global = ((total + wg - 1) / wg) * wg;
    Q().parallel_for(sycl::nd_range<1>(sycl::range<1>(n_global), sycl::range<1>(wg)), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const int j = static_cast<int>(idx % static_cast<size_t>(n_embd));
        const float p = scale * vec[j];
        h[idx] += p;
    });
}

void sk_steer_project(const float *vec, float scale, float *h, int n_rows, int n_embd) {
    if (!vec || scale == 0.0f || !h || n_rows <= 0 || n_embd <= 0) return;
    constexpr int LANES = STEER_DOT_LANES;
    const size_t n_global = static_cast<size_t>(n_rows) * static_cast<size_t>(LANES);
    Q().submit([&](sycl::handler &cgh) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(LANES), cgh);
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_global), sycl::range<1>(LANES)), [=](sycl::nd_item<1> it) {
            const int r = static_cast<int>(it.get_group(0));
            const int l = static_cast<int>(it.get_local_id(0));
            float *row = h + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
            float acc = 0.0f;
            for (int j = l; j < n_embd; j += LANES) {
                const float p = vec[j] * row[j];
                acc += p;
            }
            part[l] = acc;
            sycl::group_barrier(it.get_group());
            float dot = 0.0f;
            for (int k = 0; k < LANES; k++) dot += part[k];
            const float coef = scale * dot;
            for (int j = l; j < n_embd; j += LANES) {
                const float p = coef * vec[j];
                row[j] -= p;
            }
        });
    });
}

void sk_steer_apply(const float *vec, int mode, float scale, float *h, int n_rows, int n_embd) {
    if (!vec || scale == 0.0f || !h || n_rows <= 0 || n_embd <= 0) return;
    if (mode == STEER_PROJECT) {
        sk_steer_project(vec, scale, h, n_rows, n_embd);
    } else {
        sk_steer_add(vec, scale, h, n_rows, n_embd);
    }
}
