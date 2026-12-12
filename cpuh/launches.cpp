// Q4.10k-d-draft: counts the kernel launches of the stages the packed inputs change, by running them with SK_MM_NOKERNEL=1 (the pack and decode passes only; the product kernels need the matrix
// engine) under SYCL_UR_TRACE=2 and counting urEnqueueKernelLaunch; cpuh/launches.sh does the counting. usage: launches MODE   (bf16_old K | bf16_new K | fused_old TYPE E | fused_new TYPE E)
#include "sycl/sycl_dev.hpp"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_pack.h"
extern "C" {
#include "gguf.h"
}
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

static sycl::queue *q;
template <class T> static T *shared(size_t n) { T *p = sycl::malloc_shared<T>(n, *q); memset(p, 0, n * sizeof(T)); return p; }

int main(int argc, char **argv) {
    setenv("SK_MM_NOKERNEL", "1", 1);
    q = &sy_queue();
    const char *mode = argc > 1 ? argv[1] : "";
    const int n = 512;
    if (!strncmp(mode, "bf16", 4)) {
        const int k = atoi(argv[2]), n_in = 2048, rows = 32;
        float *x = shared<float>(static_cast<size_t>(n) * n_in);
        for (size_t i = 0; i < static_cast<size_t>(n) * n_in; i++) x[i] = static_cast<float>(i % 7) - 3.0f;
        uint16_t *w = shared<uint16_t>(static_cast<size_t>(rows) * n_in);
        float *y = shared<float>(static_cast<size_t>(n) * rows);
        sk_wait();
        fprintf(stderr, "BEGIN\n");
        if (!strcmp(mode, "bf16_old")) for (int i = 0; i < k; i++) sk_mm_variant(T_BF16, 2, w, static_cast<size_t>(n_in) * 2, x, nullptr, nullptr, y, n_in, rows, n);
        else sk_bf16_pack_stage(x, n_in, n);
        sk_wait();
        fprintf(stderr, "END\n");
    } else {
        const uint32_t type = static_cast<uint32_t>(atoi(argv[2]));
        const int E = atoi(argv[3]), R = 8, F = 512, D = 64;
        const int rows = n * R;
        // the layout of test_sycl_pack.cpp: expert e takes the rows s*E + e % ... (deterministic, every expert the same share)
        std::vector<uint32_t> tl, mem;
        std::vector<std::vector<uint32_t>> by(E);
        for (int r = 0; r < rows; r++) by[(r * 7 + r / R) % E].push_back(static_cast<uint32_t>(r));
        int g = 0;
        for (int e = 0; e < E; e++) {
            if (by[e].empty()) continue;
            for (size_t i = 0; i < by[e].size(); i += SK_TILE) {
                const uint32_t c = static_cast<uint32_t>(std::min<size_t>(SK_TILE, by[e].size() - i)), m0 = static_cast<uint32_t>(mem.size());
                for (uint32_t j = 0; j < c; j++) mem.push_back(by[e][i + j]);
                tl.insert(tl.end(), {static_cast<uint32_t>(g), m0, c, 0u});
            }
            g++;
        }
        const int n_tiles = static_cast<int>(tl.size() / 4);
        uint32_t *tiles = shared<uint32_t>(tl.size()), *in_idx = shared<uint32_t>(mem.size());
        memcpy(tiles, tl.data(), tl.size() * 4);
        memcpy(in_idx, mem.data(), mem.size() * 4);
        const size_t N = static_cast<size_t>(rows) * F, rb = type == T_Q8_0 ? F / 32 * 34 : F / 256 * 144;
        float *gate = shared<float>(N), *up = shared<float>(N), *hid = shared<float>(N), *dd = shared<float>(N / 8), *dn = shared<float>(N / 8), *y = shared<float>(static_cast<size_t>(rows) * D);
        for (size_t i = 0; i < N; i++) { gate[i] = static_cast<float>(i % 11) - 5.0f; up[i] = 1.0f + static_cast<float>(i % 3); }
        int8_t *qo = shared<int8_t>(N), *qn = shared<int8_t>(N);
        std::vector<const void *> table(g);
        for (int i = 0; i < g; i++) table[i] = shared<uint8_t>(rb * D);
        sk_wait();
        fprintf(stderr, "BEGIN\n");
        if (!strcmp(mode, "fused_old")) {
            sk_ew(1, gate, hid, up, nullptr, N, 1);
            if (type == T_Q8_0) sk_quant_q8_0(hid, qo, dd, static_cast<int>(N)); else sk_quant_q8_k(hid, qo, dd, static_cast<int>(N));
            sk_mm_experts(type, table.data(), tiles, n_tiles, in_idx, in_idx, rb, nullptr, qo, dd, y, F, D, D);
        } else {
            if (sk_ew_quant_pack(type, gate, up, tiles, n_tiles, in_idx, qn, dn, F, rb, D, rows)) sk_mm_experts_pk(type, table.data(), tiles, n_tiles, in_idx, in_idx, rb, qn, dn, y, F, D, D);
            else sk_mm_experts(type, table.data(), tiles, n_tiles, in_idx, in_idx, rb, nullptr, qn, dn, y, F, D, D);
        }
        sk_wait();
        fprintf(stderr, "END\n");
    }
    return 0;
}
