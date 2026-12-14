// Q4.9f-c-draft: a host emulation of sk_attn (src/sycl/kernels_attn.cpp) for the functional check of the MTP head on the OpenCL CPU device, which has no matrix engine: the real kernel is joint_matrix half 16x16x16.
// It replaces kernels_attn.cpp in the link of test_sycl_q4mtp (every symbol of that file's C API is defined here, so the archive's kernels_attn.o is never pulled). The scan is the CPU's: token t at position pos0 + t
// attends cells 0 .. pos0 + t, scores q . K / sqrt(dim) in double, softmax, weights . V in double; q and the output are in the device-visible shared memory, the queue is drained first and the result is in place before
// the next kernel is enqueued. The wiring around the attention is what the test checks; the real kernel has its own tests (sycl_kernels, sycl_q4layer) on the GPU.
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_dev.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

static float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31u, m = h & 1023u;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else { // subnormal
            int sh = 0;
            uint32_t mm = m;
            while (!(mm & 1024u)) { mm <<= 1; sh++; }
            f = s | ((uint32_t)(127 - 15 - sh + 1) << 23) | ((mm & 1023u) << 13);
        }
    } else if (e == 31) f = s | 0x7f800000u | (m << 13);
    else f = s | ((e + 112u) << 23) | (m << 13);
    float r;
    memcpy(&r, &f, 4);
    return r;
}

extern "C" {
int sk_attn_variants(void) { return 1; }
const char *sk_attn_variant_name(int) { return "host emulation"; }
int sk_attn_default(int) { return 0; }
void sk_attn_reset_scratch(void) {}
void sk_attn_exp(const float *x, float *y, size_t n) { for (size_t i = 0; i < n; i++) y[i] = expf(x[i]); }
void sk_attn(const sk_attn_args *p) {
    sk_wait();
    const int D = p->dim, G = p->heads / p->kv_heads, slices = D / 32;
    const double scale = 1.0 / sqrt((double)D);
    for (int t = 0; t < p->n; t++) {
        const int cells = p->pos0 + t + 1;
        for (int h = 0; h < p->heads; h++) {
            const int kh = h / G;
            const float *q = p->q + ((size_t)t * (size_t)p->heads + (size_t)h) * (size_t)D;
            std::vector<double> s((size_t)cells);
            double mx = -INFINITY;
            for (int c = 0; c < cells; c++) {
                const uint16_t *K = p->kv_k + ((size_t)kh * (size_t)p->n_ctx + (size_t)c) * (size_t)D;
                double d = 0;
                for (int i = 0; i < D; i++) d += (double)half_to_float(K[i]) * (double)q[i];
                s[(size_t)c] = d * scale;
                if (s[(size_t)c] > mx) mx = s[(size_t)c];
            }
            double sum = 0;
            for (int c = 0; c < cells; c++) { s[(size_t)c] = exp(s[(size_t)c] - mx); sum += s[(size_t)c]; }
            float *o = p->out + ((size_t)t * (size_t)p->heads + (size_t)h) * (size_t)D;
            for (int sl = 0; sl < slices; sl++)
                for (int j = 0; j < 32; j++) {
                    double a = 0;
                    for (int c = 0; c < cells; c++)
                        a += s[(size_t)c] * (double)half_to_float(p->kv_v[(((size_t)kh * (size_t)slices + (size_t)sl) * (size_t)p->n_ctx + (size_t)c) * 32 + (size_t)j]);
                    o[sl * 32 + j] = (float)(a / sum);
                }
        }
    }
}
void sk_attn_variant(int, const sk_attn_args *p, int) { sk_attn(p); }
}
