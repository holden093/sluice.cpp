// Q4.10k-d-draft: the packed inputs of sycl_pack.h against the unfused chain they replace, bit for bit. Runs on any SYCL device (the Level Zero GPU in the sluice build, the OpenCL CPU device in
// cpuh/build.sh): it needs no matrix engine, because it reads the pack passes' output buffers (SK_MM_NOKERNEL=1: sk_mm and sk_mm_experts stop after the pack and decode passes) and never
// runs a product kernel. No model, no arguments. Exit 0 = every comparison equal.
#include "sycl/sycl_dev.hpp"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_pack.h"

extern "C" {
#include "gguf.h"
}

#include <algorithm>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

static sycl::queue *q;
// sy_available (src/sycl/sycl_mem.cpp) is not linked into the cpuh/ harness (cpuh/shim.cpp: sy_queue() on the OpenCL CPU device): a weak reference tells the two builds apart.
extern "C" int sy_available(void) __attribute__((weak));
extern "C" const char *sy_error(void) __attribute__((weak));
// SYCL_PACK_REAL=prefix: real BF16 rows (prefix.a.f32 and prefix.b.f32, float32 files made by tools/gguf_rows.py from the BF16 tensors of a GGUF, read by offset: antirez's file gives 512 rows x 2048
// floats, the tiny model's BF16 file 64 rows x 512; docs/dev/testing.md) stand in for the random inputs of the cases that follow, wrapped when a case needs more values; g_real_scale 1.1 makes them
// need rounding (BF16 values are exact already).
static std::vector<float> g_real_a, g_real_b;
static float g_real_scale = 1.0f;
static std::vector<float> load_f32(const std::string &path) {
    std::vector<float> v;
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
    float buf[4096];
    size_t k;
    while ((k = fread(buf, 4, 4096, f)) > 0) v.insert(v.end(), buf, buf + k);
    fclose(f);
    return v;
}
static int fails = 0, checks = 0;

static uint32_t rng_state = 12345;
static uint32_t rnd() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state >> 8;
}
static float frnd() { return (static_cast<float>(rnd() & 0xffff) / 32768.0f) - 1.0f; }

template <class T> static T *shared(size_t n) {
    T *p = sycl::malloc_shared<T>(n ? n : 1, *q);
    if (!p) { fprintf(stderr, "alloc failed\n"); exit(1); }
    return p;
}

// The kernels read the expert table on the device: a table in host memory works on the OpenCL CPU device (system USM) and faults on the Level Zero GPU, which loses the device. Refuse it before a launch.
static void need_usm(const void *p, const char *what) {
    if (sycl::get_pointer_type(p, q->get_context()) != sycl::usm::alloc::unknown) return;
    fprintf(stderr, "%s is not a USM allocation: a kernel cannot read it\n", what);
    exit(1);
}

// The pack scratch buffers are device allocations: the host reads them through a copy (the OpenCL CPU device would also let it read them directly; the GPU does not).
static bool device_equal(const void *a, const void *b, size_t bytes) {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    q->memcpy(ha.data(), a, bytes).wait();
    q->memcpy(hb.data(), b, bytes).wait();
    return ha == hb;
}

static void expect(bool ok, const char *what, const char *detail = "") {
    checks++;
    if (!ok) { fails++; printf("FAIL %s %s\n", what, detail); }
}

static size_t row_bytes_of(uint32_t type, int n_in) {
    switch (type) {
        case T_Q8_0: return static_cast<size_t>(n_in) / 32 * 34;
        case T_Q4_K: return static_cast<size_t>(n_in) / 256 * 144;
        case T_Q5_K: return static_cast<size_t>(n_in) / 256 * 176;
        case T_Q6_K: return static_cast<size_t>(n_in) / 256 * 210;
        case T_IQ3_S: return static_cast<size_t>(n_in) / 256 * 110;
        case T_IQ4_XS: return static_cast<size_t>(n_in) / 256 * 136;
    }
    return 0;
}
static const char *name_of(uint32_t t) {
    switch (t) { case T_Q8_0: return "Q8_0"; case T_Q4_K: return "Q4_K"; case T_Q5_K: return "Q5_K"; case T_Q6_K: return "Q6_K"; case T_IQ3_S: return "IQ3_S"; case T_IQ4_XS: return "IQ4_XS"; }
    return "?";
}

// ---- 1. the BF16 pack: new (coalesced, stage buffer) against pack_bf16 inside sk_mm_variant -------------------------------------------------------------------------------------------
static void check_bf16(int n, int n_in) {
    float *x = shared<float>(static_cast<size_t>(n) * n_in);
    for (size_t i = 0; i < static_cast<size_t>(n) * n_in; i++) {
        const uint32_t k = rnd() % 64;
        if (!g_real_a.empty()) { x[i] = g_real_a[i % g_real_a.size()] * g_real_scale; continue; }
        x[i] = k == 0 ? 0.0f : k == 1 ? -0.0f : k == 2 ? 1e-40f : k == 3 ? 3.4e38f : k == 4 ? __builtin_nanf("") : frnd() * (k < 32 ? 1.0f : 1000.0f);
    }
    const int rows = 16;
    uint16_t *w = shared<uint16_t>(static_cast<size_t>(rows) * n_in);
    memset(w, 0, static_cast<size_t>(rows) * n_in * 2);
    float *y = shared<float>(static_cast<size_t>(n) * rows);
    sk_mm_variant(T_BF16, 2, w, static_cast<size_t>(n_in) * 2, x, nullptr, nullptr, y, n_in, rows, n); // SK_MM_NOKERNEL: pack_bf16 only
    sk_wait();
    size_t old_bytes = 0;
    const uint8_t *old = static_cast<const uint8_t *>(sk_test_pack_scratch(0, &old_bytes));
    const sk_bfpack pk = sk_bf16_pack_stage(x, n_in, n);
    sk_wait();
    const size_t bytes = static_cast<size_t>((n + SK_TILE - 1) / SK_TILE) * 4 * n_in * 32;
    std::vector<uint8_t> a(bytes), b(bytes);
    q->memcpy(a.data(), old, bytes).wait();
    q->memcpy(b.data(), pk.bp, bytes).wait();
    char d[96];
    snprintf(d, sizeof d, "bf16 pack n=%d n_in=%d", n, n_in);
    expect(old_bytes >= bytes && a == b, "bf16 pack bytes equal", d);
    sycl::free(x, *q); sycl::free(w, *q); sycl::free(y, *q);
}

// ---- 2. the fused silu + quant + pack against sk_ew(1) + quant + pack_inputs -----------------------------------------------------------------------------------------------------------
struct Layout {
    int n_tiles = 0, rows = 0;
    uint32_t *tiles = nullptr, *in_idx = nullptr;
    int groups = 0;
};
// as the handoff: the members sorted by expert, each expert's members in tiles of at most SK_TILE
static Layout make_layout(int n, int R, int E) {
    Layout L;
    L.rows = n * R;
    std::vector<std::vector<uint32_t>> by(E);
    for (int t = 0; t < n; t++) {
        std::vector<int> ids(E);
        for (int e = 0; e < E; e++) ids[e] = e;
        for (int s = 0; s < R; s++) {
            const int k = s + static_cast<int>(rnd() % (E - s));
            std::swap(ids[s], ids[k]);
            by[ids[s]].push_back(static_cast<uint32_t>(t * R + s));
        }
    }
    std::vector<uint32_t> tl, mem;
    int g = 0;
    for (int e = 0; e < E; e++) {
        if (by[e].empty()) continue;
        for (size_t i = 0; i < by[e].size(); i += SK_TILE) {
            const uint32_t c = static_cast<uint32_t>(std::min<size_t>(SK_TILE, by[e].size() - i));
            const uint32_t m0 = static_cast<uint32_t>(mem.size());
            for (uint32_t k = 0; k < c; k++) mem.push_back(by[e][i + k]);
            tl.insert(tl.end(), {static_cast<uint32_t>(g), m0, c, 0u});
        }
        g++;
    }
    L.groups = g;
    L.n_tiles = static_cast<int>(tl.size() / 4);
    L.tiles = shared<uint32_t>(tl.size());
    memcpy(L.tiles, tl.data(), tl.size() * 4);
    L.in_idx = shared<uint32_t>(mem.size());
    memcpy(L.in_idx, mem.data(), mem.size() * 4);
    return L;
}

static void check_fused(uint32_t type, int n, int R, int E, int F) {
    char d[128];
    snprintf(d, sizeof d, "fused %s n=%d R=%d E=%d F=%d", name_of(type), n, R, E, F);
    Layout L = make_layout(n, R, E);
    const size_t N = static_cast<size_t>(L.rows) * F;
    float *gate = shared<float>(N), *up = shared<float>(N);
    for (size_t i = 0; i < N; i++) {
        gate[i] = g_real_a.empty() ? frnd() * 6.0f : g_real_a[i % g_real_a.size()] * g_real_scale;
        up[i] = g_real_b.empty() ? frnd() * 4.0f : g_real_b[i % g_real_b.size()] * g_real_scale;
    }
    // some rows all zero (the quantizer's amax == 0 branch) and some with one huge value
    for (int r = 0; r < L.rows; r += 37) for (int i = 0; i < F; i++) { gate[static_cast<size_t>(r) * F + i] = 0.0f; }
    for (int r = 5; r < L.rows; r += 41) gate[static_cast<size_t>(r) * F + 7] = 90.0f;
    const bool q80 = type == T_Q8_0;
    const int qk = q80 ? 32 : 256;
    int8_t *q_ref = shared<int8_t>(N), *q_new = shared<int8_t>(N);
    float *d_ref = shared<float>(N / qk), *d_new = shared<float>(N / qk), *hid = shared<float>(N);
    sk_ew(1, gate, hid, up, nullptr, N, 1);
    if (q80) sk_quant_q8_0(hid, q_ref, d_ref, static_cast<int>(N)); else sk_quant_q8_k(hid, q_ref, d_ref, static_cast<int>(N));
    // the packed form of the unfused chain: sk_mm_experts stops after pack_inputs and decode (SK_MM_NOKERNEL)
    const int D = 64;
    const size_t rb = row_bytes_of(type, F);
    const void **table = shared<const void *>(L.groups);
    for (int g = 0; g < L.groups; g++) { void *w = shared<uint8_t>(rb * D); memset(w, 0, rb * D); table[g] = w; }
    need_usm(table, "the expert table");
    float *y = shared<float>(static_cast<size_t>(L.rows) * D);
    sk_mm_experts(type, table, L.tiles, L.n_tiles, L.in_idx, L.in_idx, rb, nullptr, q_ref, d_ref, y, F, D, D);
    sk_wait();
    const int used = sk_experts_last();
    size_t nb_bp = 0, nb_dp = 0, nb_xs = 0;
    const uint8_t *o_bp = static_cast<const uint8_t *>(sk_test_pack_scratch(0, &nb_bp));
    const uint8_t *o_dp = static_cast<const uint8_t *>(sk_test_pack_scratch(1, &nb_dp));
    const uint8_t *o_xs = static_cast<const uint8_t *>(sk_test_pack_scratch(2, &nb_xs));
    const int ret = sk_ew_quant_pack(type, gate, up, L.tiles, L.n_tiles, L.in_idx, q_new, d_new, F, rb, D, static_cast<size_t>(L.rows));
    sk_wait();
    expect(!memcmp(q_ref, q_new, N) , "fused q equal", d);
    expect(!memcmp(d_ref, d_new, N / qk * 4), "fused d equal", d);
    const bool has_min = type == T_Q4_K || type == T_Q5_K;
    if (ret) {
        const size_t subs = F / 32;
        // only the blocks with members are written by either side (the kernels never read the others)
        bool bp_eq = true, dp_eq = true, xs_eq = true;
        for (int g = 0; g < L.n_tiles; g++) {
            for (int cb = 0; cb < 4; cb++) {
                if (cb * 16 >= static_cast<int>(L.tiles[4 * g + 2])) continue;
                const size_t blk = static_cast<size_t>(g) * 4 + cb;
                const size_t bp_off = blk * subs * 512, dp_off = blk * subs * 64;
                bp_eq &= device_equal(o_bp + bp_off, reinterpret_cast<const uint8_t *>(g_pkstage.bp) + bp_off, subs * 512);
                dp_eq &= device_equal(o_dp + dp_off, reinterpret_cast<const uint8_t *>(g_pkstage.dp) + dp_off, subs * 64);
                if (has_min) xs_eq &= device_equal(o_xs + dp_off, reinterpret_cast<const uint8_t *>(g_pkstage.xs) + dp_off, subs * 64);
            }
        }
        expect(bp_eq, "fused bp equal", d);
        expect(dp_eq, "fused dp equal", d);
        expect(xs_eq, "fused xs equal", d);
        // the consumer: sk_mm_experts_pk takes the packed form without packing q again (and must not die)
        sk_mm_experts_pk(type, table, L.tiles, L.n_tiles, L.in_idx, L.in_idx, rb, q_new, d_new, y, F, D, D);
        sk_wait();
        expect(!g_pkstage.valid, "the packed form is consumed", d);
    }
    printf("  %-6s n=%-4d E=%-3d tiles=%-3d config %d: %s\n", name_of(type), n, E, L.n_tiles, used, ret ? "packed" : "unfused chain (q and d only)");
    (void)nb_bp; (void)nb_dp; (void)nb_xs;
    sycl::free(gate, *q); sycl::free(up, *q); sycl::free(q_ref, *q); sycl::free(q_new, *q); sycl::free(d_ref, *q); sycl::free(d_new, *q); sycl::free(hid, *q); sycl::free(y, *q);
    sycl::free(L.tiles, *q); sycl::free(L.in_idx, *q);
    for (int g = 0; g < L.groups; g++) sycl::free(const_cast<void *>(table[g]), *q);
    sycl::free(table, *q);
}

// ---- 3. the products (needs the matrix engine: SYCL_PACK_PRODUCTS=1 on the GPU; not run on carl, whose OpenCL CPU device has none) -------------------------------------------------------------
// The kernels are the ones the unfused path runs, on the same bytes, so every output must equal bit for bit.
static void check_bf16_products(int n, int n_in) {
    char d[96];
    snprintf(d, sizeof d, "bf16 products n=%d n_in=%d", n, n_in);
    float *x = shared<float>(static_cast<size_t>(n) * n_in);
    for (size_t i = 0; i < static_cast<size_t>(n) * n_in; i++) x[i] = frnd() * 3.0f;
    const int rows[3] = {32, 32, 256};
    uint16_t *w[3];
    float *yo[3], *yn[3];
    for (int k = 0; k < 3; k++) {
        w[k] = shared<uint16_t>(static_cast<size_t>(rows[k]) * n_in);
        for (size_t i = 0; i < static_cast<size_t>(rows[k]) * n_in; i++) w[k][i] = static_cast<uint16_t>(sycl::bit_cast<uint32_t>(frnd()) >> 16);
        yo[k] = shared<float>(static_cast<size_t>(n) * rows[k]);
        yn[k] = shared<float>(static_cast<size_t>(n) * rows[k]);
        sk_mm_variant(T_BF16, 2, w[k], static_cast<size_t>(n_in) * 2, x, nullptr, nullptr, yo[k], n_in, rows[k], n);
    }
    const sk_bfpack pk = sk_bf16_pack_stage(x, n_in, n);
    sk_mm_bf16_pk(&pk, w[2], static_cast<size_t>(n_in) * 2, yn[2], n_in, rows[2], n);
    sk_mm_bf16_pk2(&pk, w[0], yn[0], rows[0], w[1], yn[1], rows[1], static_cast<size_t>(n_in) * 2, n_in, n);
    sk_wait();
    for (int k = 0; k < 3; k++) expect(!memcmp(yo[k], yn[k], static_cast<size_t>(n) * rows[k] * 4), "bf16 product equal", d);
}

static void check_expert_products(uint32_t type, int n, int R, int E, int F) {
    char d[128];
    snprintf(d, sizeof d, "expert products %s n=%d E=%d F=%d", name_of(type), n, E, F);
    Layout L = make_layout(n, R, E);
    const size_t N = static_cast<size_t>(L.rows) * F;
    float *gate = shared<float>(N), *up = shared<float>(N), *hid = shared<float>(N);
    for (size_t i = 0; i < N; i++) { gate[i] = frnd() * 6.0f; up[i] = frnd() * 4.0f; }
    const int qk = type == T_Q8_0 ? 32 : 256, D = 64;
    int8_t *q_ref = shared<int8_t>(N), *q_new = shared<int8_t>(N);
    float *d_ref = shared<float>(N / qk), *d_new = shared<float>(N / qk);
    sk_ew(1, gate, hid, up, nullptr, N, 1);
    if (type == T_Q8_0) sk_quant_q8_0(hid, q_ref, d_ref, static_cast<int>(N)); else sk_quant_q8_k(hid, q_ref, d_ref, static_cast<int>(N));
    const size_t rb = row_bytes_of(type, F);
    const void **table = shared<const void *>(L.groups);
    for (int g = 0; g < L.groups; g++) {
        uint8_t *w = shared<uint8_t>(rb * D);
        for (size_t i = 0; i < rb * D; i++) w[i] = static_cast<uint8_t>(rnd());
        // keep the half-precision scales finite: a block's scale sits in its first bytes (Q8_0, IQ3_S, Q6_K: first 2 or last 2; the K types: first 4): a random half is finite 97% of the time and equal either way
        table[g] = w;
    }
    need_usm(table, "the expert table");
    float *yo = shared<float>(static_cast<size_t>(L.rows) * D), *yn = shared<float>(static_cast<size_t>(L.rows) * D);
    sk_mm_experts(type, table, L.tiles, L.n_tiles, L.in_idx, L.in_idx, rb, nullptr, q_ref, d_ref, yo, F, D, D);
    const int ret = sk_ew_quant_pack(type, gate, up, L.tiles, L.n_tiles, L.in_idx, q_new, d_new, F, rb, D, static_cast<size_t>(L.rows));
    if (ret) sk_mm_experts_pk(type, table, L.tiles, L.n_tiles, L.in_idx, L.in_idx, rb, q_new, d_new, yn, F, D, D);
    else sk_mm_experts(type, table, L.tiles, L.n_tiles, L.in_idx, L.in_idx, rb, nullptr, q_new, d_new, yn, F, D, D);
    sk_wait();
    expect(!memcmp(yo, yn, static_cast<size_t>(L.rows) * D * 4), "expert product equal", d);
}

int main(int argc, char **argv) {
    if (sy_available && !sy_available()) { // the sluice build without a Level Zero GPU: skip with the reason (ctest SKIP_RETURN_CODE 77), never an abort or a silent pass
        printf("no Level Zero GPU (%s): skipped (ctest gpu_present fails on a machine that should have the GPU; SLUICE_TEST_ALLOW_NO_GPU=1 accepts none)\n", sy_error ? sy_error() : "?");
        return 77;
    }
    q = &sy_queue();
    printf("device: %s\n", q->get_device().get_info<sycl::info::device::name>().c_str());
    if (argc > 1 && !strcmp(argv[1], "stale")) { // ctest sycl_pack_stale: a handle used after the next sk_bf16_pack_stage must end the run with the lifetime message (PASS_REGULAR_EXPRESSION)
        setenv("SK_MM_NOKERNEL", "1", 1);
        float *x = shared<float>(64 * 256);
        for (int i = 0; i < 64 * 256; i++) x[i] = frnd();
        uint16_t *w = shared<uint16_t>(16 * 256);
        memset(w, 0, 16 * 256 * 2);
        float *y = shared<float>(64 * 16);
        const sk_bfpack a = sk_bf16_pack_stage(x, 256, 64);
        const sk_bfpack b = sk_bf16_pack_stage(x, 256, 64);
        (void)b;
        sk_mm_bf16_pk(&a, w, 256 * 2, y, 256, 16, 64); // a's stage is over: this must die
        sk_wait();
        printf("the stale packed input was NOT caught\n");
        return 1;
    }
    if (getenv("SYCL_PACK_PRODUCTS")) { // the products need the matrix engine (the GPU): the same kernels on the same bytes, so equal bits
        for (int n : {64, 130, 512}) check_bf16_products(n, 2048);
        for (uint32_t type : {static_cast<uint32_t>(T_Q8_0), static_cast<uint32_t>(T_Q4_K), static_cast<uint32_t>(T_Q5_K), static_cast<uint32_t>(T_IQ3_S), static_cast<uint32_t>(T_IQ4_XS), static_cast<uint32_t>(T_Q6_K)}) {
            check_expert_products(type, 600, 8, 16, 512);
            check_expert_products(type, 70, 8, 64, 512);
        }
        printf("%d product checks, %d failed\n", checks, fails);
        return fails ? 1 : 0;
    }
    setenv("SK_MM_NOKERNEL", "1", 1); // read at the first mm_run: only the pack and decode passes run
    for (int n : {1, 17, 64, 65, 130, 512})
        for (int n_in : {64, 256, 2048}) check_bf16(n, n_in);
    // E = 4: members per expert large ("pre" configurations); E = 64: small ("fused" configurations)
    for (uint32_t type : {static_cast<uint32_t>(T_Q8_0), static_cast<uint32_t>(T_Q4_K), static_cast<uint32_t>(T_Q5_K), static_cast<uint32_t>(T_IQ3_S), static_cast<uint32_t>(T_IQ4_XS), static_cast<uint32_t>(T_Q6_K)}) {
        check_fused(type, 600, 8, 16, 512);
        check_fused(type, 70, 8, 64, 512);
        check_fused(type, 33, 4, 8, 768);
        check_fused(type, 2, 4, 64, 512); // few members a tile: the few-member kernels read q and d, no packed form
    }
    if (const char *real = getenv("SYCL_PACK_REAL")) {
        g_real_a = load_f32(std::string(real) + ".a.f32");
        g_real_b = load_f32(std::string(real) + ".b.f32");
        for (float scale : {1.0f, 1.1f}) {
            g_real_scale = scale;
            printf("real BF16 rows (%s.{a,b}.f32), scale %g\n", real, scale);
            for (int n : {64, 130, 512}) { check_bf16(n, 2048); check_bf16(n, 512); }
            for (uint32_t type : {static_cast<uint32_t>(T_Q8_0), static_cast<uint32_t>(T_Q4_K), static_cast<uint32_t>(T_IQ3_S), static_cast<uint32_t>(T_Q6_K)}) {
                check_fused(type, 512, 8, 16, 512);
                check_fused(type, 130, 8, 64, 512);
            }
        }
    }
    printf("%d checks, %d failed\n", checks, fails);
    return fails ? 1 : 0;
}
