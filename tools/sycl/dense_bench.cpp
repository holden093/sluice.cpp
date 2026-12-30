// Q4.12k-b2-b: the dense prompt products timed on real matrices of a GGUF. A test-only tool (no engine change).
// For each role (a tensor name part) and each weight type that role has in the file: the first such tensor; N tokens of random activations in {512, 1314}. Cases:
//   cur:  sk_mm, what the engine runs (the input quantized beforehand, as the engine's is);
//   bf16: a BF16 matrix of the same shape (random values: the time does not depend on them) through sk_mm (the own BF16 kernels by default since KO-BF16-SWITCH W1; with SLUICE_BF16_OWN=0 the XMX BF16 kernel);
//   v<i>: with --variants, every batch configuration of the type (sk_mm_variant), one line each.
// Time per case: REPS back-to-back launches, one wait, the time per launch; the median of 5 such batches, in microseconds. The diagnostics SK_MM_NOKERNEL=1 (only the pack and decode passes)
// and SK_MM_NOPACK=1 of kernels.cpp apply to the quantized cases. One RES line a case. Usage: dense_bench model.gguf [--variants] [--reps N] [--role NAME]. Needs a Level Zero GPU.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" {
#include "gguf.h"
#include "util.h"
}
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"

namespace {

double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

const char *type_name(uint32_t t) {
    switch (t) {
        case T_Q8_0: return "Q8_0";
        case T_Q4_K: return "Q4_K";
        case T_Q5_K: return "Q5_K";
        case T_Q6_K: return "Q6_K";
        case T_IQ4_XS: return "IQ4_XS";
        case T_BF16: return "BF16";
        default: return "?";
    }
}

template <class F> double time_us(F call, int reps) {
    call();
    sk_wait();
    std::vector<double> v;
    for (int r = 0; r < 5; r++) {
        const double t0 = now_us();
        for (int i = 0; i < reps; i++) call();
        sk_wait();
        v.push_back((now_us() - t0) / reps);
    }
    std::sort(v.begin(), v.end());
    return v[2];
}

} // namespace

int main(int argc, char **argv) {
    const char *only = nullptr;
    int reps = 8;
    bool variants = false;
    std::vector<int> sizes = {512, 1314};
    if (argc < 2) die("usage: dense_bench model.gguf [--variants] [--reps N] [--role NAME]");
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--variants")) variants = true;
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--role") && i + 1 < argc) only = argv[++i];
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) {
            sizes.clear();
            for (char *tok = strtok(argv[++i], ","); tok; tok = strtok(nullptr, ",")) sizes.push_back(atoi(tok));
        } else die("usage: dense_bench model.gguf [--variants] [--reps N] [--role NAME] [--n A,B,...]");
    }
    if (!sy_available()) die("no Level Zero GPU: %s", sy_error());
    gguf *g = gguf_open_first(argv[1]);
    const char *roles[] = {"attn_qkv_gate.weight", "ssm_out.weight", "attn_output.weight", "attn_q.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight", "ffn_up_shexp.weight",
                           "ffn_down_shexp.weight"};
    for (const char *role : roles) {
        if (only && !strstr(role, only)) continue;
        std::vector<uint32_t> done;
        for (int i = 0; i < g->n_tensors; i++) {
            const gguf_tensor *t = &g->tensors[i];
            if (!strstr(t->name, role) || !strncmp(t->name, "mtp", 3) || strstr(t->name, "nextn") || !strcmp(type_name(t->type), "?")) continue;
            if (std::find(done.begin(), done.end(), t->type) != done.end()) continue;
            done.push_back(t->type);
            const int n_in = (int)t->ne[0], n_rows = (int)t->ne[1];
            const size_t row_bytes = gguf_row_bytes(t->type, n_in), mat = row_bytes * (size_t)n_rows;
            uint8_t *w = (uint8_t *)sy_alloc_shared(mat);
            const int fd = open(gguf_part_path(g, t->part), O_RDONLY);
            if (fd < 0 || pread(fd, w, mat, (off_t)t->offset) != (ssize_t)mat) die("dense bench: read %s", t->name);
            close(fd);
            // the BF16 copy
            uint16_t *wb = (uint16_t *)sy_alloc_shared((size_t)n_in * (size_t)n_rows * 2);
            {
                // the BF16 product's time does not depend on the values: random BF16 weights of the same shape (quant_decode_row has no decoder for every type)
                unsigned seed = 9;
                for (size_t k = 0; k < (size_t)n_in * (size_t)n_rows; k++) {
                    const float f = (float)rand_r(&seed) / (float)RAND_MAX - 0.5f;
                    uint32_t u;
                    memcpy(&u, &f, 4);
                    wb[k] = (uint16_t)(u >> 16);
                }
            }
            for (int n : sizes) {
                float *x = (float *)sy_alloc_shared((size_t)n * n_in * 4), *y = (float *)sy_alloc_shared((size_t)n * n_rows * 4);
                int8_t *q = (int8_t *)sy_alloc_shared((size_t)n * n_in + 64);
                float *d = (float *)sy_alloc_shared((size_t)n * (n_in / 32) * 4 + 64);
                unsigned seed = 5;
                for (size_t k = 0; k < (size_t)n * n_in; k++) x[k] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * 3.0f;
                if (gguf_is_xe2(t->type)) sk_quant_q8_0(x, q, d, n * n_in);
                else if (t->type != T_BF16 && t->type != T_F32) continue;
                sk_wait();
                const auto res = [&](const char *path, double us) {
                    printf("RES role=%s type=%s shape=%dx%d n=%d path=%s us=%.1f\n", role, type_name(t->type), n_rows, n_in, n, path, us);
                    fflush(stdout);
                };
                res("cur", time_us([&] { sk_mm(t->type, w, row_bytes, x, q, d, y, n_in, n_rows, n); }, reps));
                if (t->type != T_BF16) res("bf16", time_us([&] { sk_mm(T_BF16, wb, (size_t)n_in * 2, x, nullptr, nullptr, y, n_in, n_rows, n); }, reps));
                if (variants && t->type != T_BF16 && !gguf_is_xe2(t->type))
                    for (int v = 0; v < sk_mm_variants(t->type); v++) {
                        if (strstr(sk_mm_variant_name(t->type, v), "expert")) continue; // the routed-expert layouts
                        char name[96];
                        snprintf(name, sizeof name, "v%d:%s", v, sk_mm_variant_name(t->type, v));
                        for (char *c = name; *c; c++)
                            if (*c == ' ') *c = '_';
                        res(name, time_us([&] { sk_mm_variant(t->type, v, w, row_bytes, x, q, d, y, n_in, n_rows, n); }, reps));
                    }
                sy_free(x);
                sy_free(y);
                sy_free(q);
                sy_free(d);
            }
            sy_free(w);
            sy_free(wb);
        }
    }
    gguf_close(g);
    return 0;
}
