// Q4.10b-a: how fast are the BF16 GPU matrix kernels? A test-only harness (no engine change): it times the kernels of src/sycl/ through their public entry points (sycl_kernels.h) on the
// matrix shapes of antirez's Qwen4 file, BF16 next to F32 at the SAME BYTE COUNT (half the rows) and Q8_0 for the same shape.
//
//  Data: random values of the right types (BF16 from random floats, F32 random, Q8_0 from sk_quant_q8_0 of random floats); timing does not depend on the values. No model file is read.
//  Weights are rotated through enough copies (at least 512 MiB in all, one copy when a matrix is larger) so that no call finds its weights in the GPU's caches: the figure is the bus's.
//  Per case (a kernel and a number of inputs n): LATENCY = the call plus sk_wait, 200 times (median, min, max, in microseconds); BACK-TO-BACK = 64 calls enqueued, one wait, the time per call
//  (5 batches, median): the launch overhead is overlapped there. GB/s = the weight bytes of the matrix over the time (one read of the weights per call, whatever n is).
//  Quantization of the inputs is outside the timing (Q8_0 weights read pre-quantized input; in the engine the input is quantized once for several products).
//  Paths: n = 1 sk_mv_variant (every layout of the type); n = 2 and 4 sk_mm (the multi-input kernel under SK_MM_MIN_N); n = 64 and 512 sk_mm (the batch path: for BF16 the own kernels by default since KO-BF16-SWITCH W1, the in-house kernel with SLUICE_BF16_OWN=0; 512 skipped for matrices whose
//  output would be large). The label of an sk_mm line names what ran (KO-BF16-SWITCH W2): for BF16 the path of the last call (sk_mm_bf16_last) with the own configuration (sk_bf16_own_last) or the
//  batch configuration it took, for the other types the batch configuration that sk_mm picks (sk_mm_pick_dense).
// Usage: bf16_bench [--reps N] [--shape NAME] [--list]. Prints one line starting with RES per case. Needs a Level Zero GPU.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "gguf.h"
#include "util.h"
}
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"

namespace {

struct Shape { const char *name; int n_in, n_rows; const char *note; };

// [n_in][n_rows] of the tensors of antirez's file (tools: docs/roadmap/epic-evidence/Q4/10b-a/antirez_tensors.txt); "x30" and so on is how many layers have the matrix.
const Shape SHAPES[] = {
    {"attn_qkv_gate", 2048, 12288, "the merged tensor of the file (the engine splits it: dn_wqkv and dn_wqkv_gate), x30"},
    {"dn_wqkv", 2048, 8192, "DeltaNet l->wqkv, x30 (q4_deltanet, gpu_sycl.cpp:579)"},
    {"dn_wqkv_gate", 2048, 4096, "DeltaNet l->wqkv_gate, x30 (gpu_sycl.cpp:581)"},
    {"dn_alpha_beta", 2048, 32, "DeltaNet l->ssm_alpha and l->ssm_beta, 32 rows each, x30 each (gpu_sycl.cpp:582-583)"},
    {"ssm_out", 4096, 2048, "DeltaNet, x30"},
    {"attn_q", 2048, 8192, "attention, x10"},
    {"attn_out", 4096, 2048, "attention, x10"},
    {"attn_k", 2048, 512, "attention, x10 (attn_v the same)"},
    {"indexer_q", 2048, 512, "attention, x10"},
    {"indexer_k", 2048, 128, "attention, x10"},
    {"ssm_beta_alpha", 2048, 64, "the merged tensor of the file (the engine splits it: dn_alpha_beta), x30"},
    {"hc_down", 8192, 260, "hyper-connection mixer with its 4 inject rows, x80 (two a layer)"},
    {"hc_up", 256, 8192, "hyper-connection mixer, x81 (the head's too)"},
    {"hc_down_head", 8192, 256, "the head mixer's down matvec (output_hc_down has 256 rows, no inject rows), x1"},
    {"f32_router", 2048, 512, "the router gate_inp is F32 with 256 rows: use the F32 line (rows 256), x40"},
    {"f32_shexp_gate_inp", 2048, 2, "gate_inp_shexp is F32 with 1 row: use the F32 line (rows 1), x40"},
    {"shexp_gate_up", 2048, 512, "shared expert, x40 (two a layer)"},
    {"shexp_down", 512, 2048, "shared expert, x40"},
    {"output_head", 2048, 248320, "output matrix, x1"},
    {"tiny", 256, 64, "launch floor: 32 KiB of weights"},
};

double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

uint16_t bf16_of(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

struct Weights {
    uint32_t type = 0;
    int n_in = 0, n_rows = 0, copies = 1;
    size_t row_bytes = 0, bytes = 0; // one copy
    uint8_t *base = nullptr;
    const void *copy(int i) const { return base + (size_t)(i % copies) * bytes; }
};

void make_weights(Weights &w, uint32_t type, int n_in, int n_rows) {
    w.type = type;
    w.n_in = n_in;
    w.n_rows = n_rows;
    w.row_bytes = type == T_BF16 ? (size_t)n_in * 2 : type == T_F32 ? (size_t)n_in * 4 : (size_t)n_in / 32 * 34;
    w.bytes = w.row_bytes * (size_t)n_rows;
    w.bytes = (w.bytes + 255) & ~(size_t)255;
    const size_t target = (size_t)512 << 20;
    w.copies = (int)std::min<size_t>(64, std::max<size_t>(1, target / w.bytes));
    w.base = (uint8_t *)sy_alloc_shared(w.bytes * (size_t)w.copies);
    if (!w.base) die("bf16_bench: cannot allocate %zu bytes of shared memory", w.bytes * (size_t)w.copies);
    // a 1 MiB tile of plausible values, repeated: the timing does not depend on the data
    std::vector<uint8_t> tile((size_t)1 << 20);
    unsigned seed = 12345;
    if (type == T_BF16) {
        uint16_t *p = (uint16_t *)tile.data();
        for (size_t i = 0; i < tile.size() / 2; i++) p[i] = bf16_of(((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * 0.1f);
    } else if (type == T_F32) {
        float *p = (float *)tile.data();
        for (size_t i = 0; i < tile.size() / 4; i++) p[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * 0.1f;
    } else { // Q8_0 blocks: a half-float scale of 0.001 and 32 random int8
        for (size_t b = 0; b + 34 <= tile.size(); b += 34) {
            tile[b] = 0x62;
            tile[b + 1] = 0x14; // f16 0x1462 ~ 0.0014
            for (int k = 0; k < 32; k++) tile[b + 2 + (size_t)k] = (uint8_t)(rand_r(&seed) & 0xff);
        }
    }
    const size_t total = w.bytes * (size_t)w.copies;
    for (size_t o = 0; o < total; o += tile.size()) memcpy(w.base + o, tile.data(), std::min(tile.size(), total - o));
}

struct Timing { double lat_med = 0, lat_min = 0, lat_max = 0, b2b = 0; };

template <class F> Timing measure(F call, int reps) {
    for (int i = 0; i < 8; i++) call(i);
    sk_wait();
    std::vector<double> lat;
    lat.reserve((size_t)reps);
    for (int i = 0; i < reps; i++) {
        const double t0 = now_us();
        call(i);
        sk_wait();
        lat.push_back(now_us() - t0);
    }
    std::sort(lat.begin(), lat.end());
    Timing t;
    t.lat_med = lat[lat.size() / 2];
    t.lat_min = lat.front();
    t.lat_max = lat.back();
    const int B = 64;
    std::vector<double> b2b;
    for (int r = 0; r < 5; r++) {
        const double t0 = now_us();
        for (int i = 0; i < B; i++) call(i);
        sk_wait();
        b2b.push_back((now_us() - t0) / B);
    }
    std::sort(b2b.begin(), b2b.end());
    t.b2b = b2b[b2b.size() / 2];
    return t;
}

const char *type_name(uint32_t t) { return t == T_BF16 ? "BF16" : t == T_F32 ? "F32" : "Q8_0"; }

void print(const Shape &s, const Weights &w, const char *path, int n, const Timing &t) {
    const double mib = (double)(w.row_bytes * (size_t)w.n_rows) / (1 << 20);
    const double bytes = (double)(w.row_bytes * (size_t)w.n_rows);
    printf("RES shape=%s type=%s rows=%d n_in=%d weight_MiB=%.3f path=\"%s\" n=%d lat_med_us=%.1f lat_min_us=%.1f lat_max_us=%.1f b2b_us=%.1f GBs_lat=%.1f GBs_b2b=%.1f\n", s.name, type_name(w.type), w.n_rows, w.n_in, mib, path, n,
           t.lat_med, t.lat_min, t.lat_max, t.b2b, bytes / (t.lat_med * 1e3), bytes / (t.b2b * 1e3));
    fflush(stdout);
}

struct Inputs {
    float *x = nullptr;
    int8_t *q = nullptr;
    float *d = nullptr;
    float *y = nullptr;
};

Inputs make_inputs(int n_in, int n_rows, int nmax) {
    Inputs in;
    in.x = (float *)sy_alloc_shared((size_t)n_in * (size_t)nmax * 4);
    in.q = (int8_t *)sy_alloc_shared((size_t)n_in * (size_t)nmax);
    in.d = (float *)sy_alloc_shared((size_t)n_in / 32 * (size_t)nmax * 4 + 64);
    in.y = (float *)sy_alloc_shared((size_t)n_rows * (size_t)nmax * 4);
    unsigned seed = 777;
    for (size_t i = 0; i < (size_t)n_in * (size_t)nmax; i++) in.x[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f);
    sk_quant_q8_0(in.x, in.q, in.d, n_in * nmax);
    sk_wait();
    return in;
}

void free_inputs(Inputs &in) {
    sy_free(in.x);
    sy_free(in.q);
    sy_free(in.d);
    sy_free(in.y);
}

void run_type(const Shape &s, uint32_t type, int n_rows, int reps) {
    Weights w;
    make_weights(w, type, s.n_in, n_rows);
    // the largest batch: n = 512 unless the output would pass 64 MiB
    const int nmax = (size_t)n_rows * 512 * 4 > ((size_t)64 << 20) ? 64 : 512;
    Inputs in = make_inputs(s.n_in, n_rows, nmax);
    for (int v = 0; v < sk_mv_variants(type); v++) {
        char nm[96];
        snprintf(nm, sizeof nm, "sk_mv [%s]%s", sk_mv_variant_name(type, v), v == sk_mv_default(type) ? "*" : "");
        const Timing t = measure([&](int i) { sk_mv_variant(type, v, w.copy(i), w.row_bytes, in.x, in.q, in.d, in.y, s.n_in, n_rows); }, reps);
        print(s, w, nm, 1, t);
    }
    for (int n : {2, 4, 64, 512}) {
        if (n > nmax) continue;
        const Timing t = measure([&](int i) { sk_mm(type, w.copy(i), w.row_bytes, in.x, in.q, in.d, in.y, s.n_in, n_rows, n); }, n >= 64 ? std::max(20, reps / 5) : reps);
        // the label names what the calls above ran (read after them)
        char nm[96];
        if (n < SK_MM_MIN_N) snprintf(nm, sizeof nm, "sk_mm n<%d (multi-input kernel)", SK_MM_MIN_N);
        else if (type == T_BF16 && sk_mm_bf16_last() == SK_MMPATH_OWN) snprintf(nm, sizeof nm, "sk_mm [own %s]", sk_bf16_own_variant_name(sk_bf16_own_last()));
        else if (type == T_BF16 && (sk_mm_bf16_last() == SK_MMPATH_XMX || sk_mm_bf16_last() == SK_MMPATH_SIMT))
            snprintf(nm, sizeof nm, "sk_mm [%s]", sk_mm_variant_name(type, sk_mm_pick_dense(type, n, s.n_in, n_rows)));
        else if (type == T_BF16) snprintf(nm, sizeof nm, "sk_mm [path %d]", sk_mm_bf16_last());
        else snprintf(nm, sizeof nm, "sk_mm [%s]", sk_mm_variant_name(type, sk_mm_pick_dense(type, n, s.n_in, n_rows)));
        print(s, w, nm, n, t);
    }
    // Q4.10b-d: every batch configuration of the type (BF16: the SIMT kernel is variant 0, the matrix-engine kernels follow), for the per-shape before / after
    if (type == T_BF16)
        for (int v = 0; v < sk_mm_variants(type); v++)
            for (int n : {64, 512}) {
                if (n > nmax) continue;
                char nm[96];
                snprintf(nm, sizeof nm, "sk_mm_variant [%s]%s", sk_mm_variant_name(type, v), v == sk_mm_default(type) ? "*" : "");
                const Timing t = measure([&](int i) { sk_mm_variant(type, v, w.copy(i), w.row_bytes, in.x, in.q, in.d, in.y, s.n_in, n_rows, n); }, std::max(20, reps / 5));
                print(s, w, nm, n, t);
            }
    free_inputs(in);
    sy_free(w.base);
}

} // namespace

int main(int argc, char **argv) {
    int reps = 200;
    const char *only = nullptr;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--shape") && i + 1 < argc) only = argv[++i];
        else if (!strcmp(argv[i], "--list")) {
            for (const Shape &s : SHAPES) printf("%s %d x %d  %s\n", s.name, s.n_rows, s.n_in, s.note);
            return 0;
        } else {
            fprintf(stderr, "usage: bf16_bench [--reps N] [--shape NAME] [--list]\n");
            return 2;
        }
    }
    if (!sy_available()) {
        fprintf(stderr, "no Level Zero GPU (%s): skipped\n", sy_error());
        return 77;
    }
    printf("DEVICE %s\n", sy_device_name());
    for (const Shape &s : SHAPES) {
        if (only && strcmp(only, s.name)) continue;
        run_type(s, T_BF16, s.n_rows, reps);
        run_type(s, T_F32, std::max(1, s.n_rows / 2), reps); // the same bytes as the BF16 matrix
        run_type(s, T_Q8_0, s.n_rows, reps);
    }
    return 0;
}
