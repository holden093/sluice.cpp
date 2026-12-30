// Packed BF16 input stage tests (sycl_pack.h): verifies sk_bf16_pack_stage matches sk_mm_variant(T_BF16, 2)
// outputs for the SLUICE_BF16_OWN=0 fallback, and checks the stage generation lifetime guard (`stale` mode).
#include "sycl/sycl_dev.hpp"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_pack.h"

extern "C" {
#include "gguf.h"
}

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static sycl::queue *q;
extern "C" int sy_available(void) __attribute__((weak));
extern "C" const char *sy_error(void) __attribute__((weak));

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

static void expect(bool ok, const char *what, const char *detail = "") {
    checks++;
    if (!ok) { fails++; printf("FAIL %s %s\n", what, detail); }
}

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
    for (int k = 0; k < 3; k++) {
        expect(!memcmp(yo[k], yn[k], static_cast<size_t>(n) * rows[k] * 4), "bf16 product equal", d);
        sycl::free(w[k], *q); sycl::free(yo[k], *q); sycl::free(yn[k], *q);
    }
    sycl::free(x, *q);
}

static void check_bf16_stage_only(int n, int n_in) {
    char d[96];
    snprintf(d, sizeof d, "bf16 stage n=%d n_in=%d", n, n_in);
    float *x = shared<float>(static_cast<size_t>(n) * n_in);
    for (size_t i = 0; i < static_cast<size_t>(n) * n_in; i++) {
        const uint32_t k = rnd() % 64;
        x[i] = k == 0 ? 0.0f : k == 1 ? -0.0f : k == 2 ? 1e-40f : k == 3 ? 3.4e38f : k == 4 ? __builtin_nanf("") : frnd() * (k < 32 ? 1.0f : 1000.0f);
    }
    const sk_bfpack pk = sk_bf16_pack_stage(x, n_in, n);
    sk_wait();
    size_t sb = 0;
    const void *sp = sk_pack_stage_peek(&sb);
    const size_t want = static_cast<size_t>((n + SK_TILE - 1) / SK_TILE) * 4 * n_in * 32;
    expect(pk.bp == sp && sb >= want && pk.gen == sk_pack_stage_gen(), "bf16 stage handle valid", d);
    sycl::free(x, *q);
}

int main(int argc, char **argv) {
    if (sy_available && !sy_available()) {
        printf("no Level Zero GPU (%s): skipped (ctest gpu_present fails on a machine that should have the GPU; SLUICE_TEST_ALLOW_NO_GPU=1 accepts none)\n", sy_error ? sy_error() : "?");
        return 77;
    }
    q = &sy_queue();
    printf("device: %s\n", q->get_device().get_info<sycl::info::device::name>().c_str());
    if (argc > 1 && !strcmp(argv[1], "stale")) {
        setenv("SK_MM_NOKERNEL", "1", 1);
        float *x = shared<float>(64 * 256);
        for (int i = 0; i < 64 * 256; i++) x[i] = frnd();
        uint16_t *w = shared<uint16_t>(16 * 256);
        memset(w, 0, 16 * 256 * 2);
        float *y = shared<float>(64 * 16);
        const sk_bfpack a = sk_bf16_pack_stage(x, 256, 64);
        const sk_bfpack b = sk_bf16_pack_stage(x, 256, 64);
        (void)b;
        sk_mm_bf16_pk(&a, w, 256 * 2, y, 256, 16, 64);
        sk_wait();
        printf("the stale packed input was NOT caught\n");
        return 1;
    }
    if (getenv("SYCL_PACK_PRODUCTS")) {
        for (int n : {64, 130, 512}) check_bf16_products(n, 2048);
        printf("%d product checks, %d failed\n", checks, fails);
        return fails ? 1 : 0;
    }
    for (int n : {1, 17, 64, 65, 130, 512})
        for (int n_in : {64, 256, 2048}) check_bf16_stage_only(n, n_in);
    printf("%d checks, %d failed\n", checks, fails);
    return fails ? 1 : 0;
}
