// Q4.2: the F16 and BF16 float types against llama.cpp-qwen4's own functions (ggml, linked from reference/llama.cpp-qwen4/build).
// Usage: test_q4_types
#include "../src/gguf.h"
#include "../src/quant.h"
#include "../src/util.h"

#include "ggml-cpu.h"
#include "ggml.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures, checks;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); failures++; } } while (0)

static uint64_t st = 88172645463325252ull;
static float rnd(void) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return (float)((double)(st >> 11) / 9007199254740992.0 * 2.0 - 1.0); }

static void decode_against(enum ggml_type gt, uint32_t type, const void *row, int n, const char *what) {
    const struct ggml_type_traits *tr = ggml_get_type_traits(gt);
    float *ref = malloc((size_t)n * 4), *mine = malloc((size_t)n * 4);
    tr->to_float(row, ref, n);
    quant_decode_row(type, row, mine, n);
    CHECK(!memcmp(ref, mine, (size_t)n * 4), "%s: quant_decode_row differs from ggml to_float", what);
    free(ref);
    free(mine);
}

static void random_rows(void) {
    enum { N = 1024, ROWS = 48 };
    float *src = malloc((size_t)N * 4);
    const struct { enum ggml_type g; uint32_t t; const char *name; } ty[] = {
        {GGML_TYPE_F16, T_F16, "F16"}, {GGML_TYPE_BF16, T_BF16, "BF16"}};
    for (int k = 0; k < 2; k++) {
        const struct ggml_type_traits *tr = ggml_get_type_traits(ty[k].g);
        const size_t rb = gguf_row_bytes(ty[k].t, N);
        CHECK(rb == ggml_row_size(ty[k].g, N), "%s: gguf_row_bytes %zu, ggml %zu", ty[k].name, rb, ggml_row_size(ty[k].g, N));
        void *row = malloc(rb);
        for (int r = 0; r < ROWS; r++) {
            const float scale = r % 3 == 0 ? 0.02f : r % 3 == 1 ? 1.0f : 40.0f;
            for (int i = 0; i < N; i++) src[i] = rnd() * scale * (i % 61 == 0 ? 6.0f : 1.0f);
            tr->from_float_ref(src, row, N);
            decode_against(ty[k].g, ty[k].t, row, N, ty[k].name);
        }
        free(row);
    }
    free(src);
}

int main(void) {
    ggml_cpu_init();
    random_rows();
    printf("q4_types: %d checks, %s\n", checks, failures ? "FAILED" : "PASS");
    return failures != 0;
}
