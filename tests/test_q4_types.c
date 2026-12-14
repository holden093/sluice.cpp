// Q4.2: the weight types of Qwen4 (F16, BF16, Q5_K, IQ4_NL, Q8_0 rows; the Q5_K dot) against llama.cpp-qwen4's own functions (ggml, linked from reference/llama.cpp-qwen4/build).
// Random rows quantized by ggml, and with a model path (the Qwen4 GGUF, both parts) real rows of token_embd (Q5_K), a Q5_K weight and the n-gram table (IQ4_NL, part 2).
// What must be equal bit for bit: quant_decode_row against ggml's to_float, quant_input(Q5_K) against ggml's quantize_row_q8_K, quant_dot_for(Q5_K) against ggml_vec_dot_q5_K_q8_K.
// Usage: test_q4_types [model part 1 .gguf]
//        test_q4_types --embd <gguf with an IQ4_NL token_embd>: every row of it, read at the offset of the token's row, against ggml's dequantize_row_iq4_nl (the tiny Qwen4's nl file);
//        exit 77 when the file is not there.
#include "../src/gguf.h"
#include "../src/quant.h"
#include "../src/util.h"

#include "ggml-cpu.h"
#include "ggml.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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

static void dot_against(const void *row, int n, const float *x, const char *what) {
    const struct ggml_type_traits_cpu *tc = ggml_get_type_traits_cpu(GGML_TYPE_Q5_K);
    const struct ggml_type_traits_cpu *t8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    const size_t qb = quant_input_bytes(T_Q5_K, n);
    void *qa = malloc(qb), *qr = malloc(qb);
    quant_input(T_Q5_K, x, qa, n);
    t8->from_float(x, qr, n);
    CHECK(!memcmp(qa, qr, qb), "%s: the Q8_K input differs from ggml's", what);
    float a, b;
    tc->vec_dot(n, &b, 0, row, 0, qr, 0, 1);
    a = quant_dot_for(T_Q5_K)(n, row, qa);
    CHECK(!memcmp(&a, &b, 4), "%s: the Q5_K dot is %.9g, ggml gives %.9g", what, (double)a, (double)b);
    free(qa);
    free(qr);
}

static void random_rows(void) {
    enum { N = 1024, ROWS = 48 };
    float *src = malloc((size_t)N * 4);
    float x[N];
    const struct { enum ggml_type g; uint32_t t; const char *name; } ty[] = {
        {GGML_TYPE_F16, T_F16, "F16"}, {GGML_TYPE_BF16, T_BF16, "BF16"}, {GGML_TYPE_Q8_0, T_Q8_0, "Q8_0"}, {GGML_TYPE_Q5_K, T_Q5_K, "Q5_K"}, {GGML_TYPE_IQ4_NL, T_IQ4_NL, "IQ4_NL"}};
    for (int k = 0; k < 5; k++) {
        const struct ggml_type_traits *tr = ggml_get_type_traits(ty[k].g);
        const size_t rb = gguf_row_bytes(ty[k].t, N);
        CHECK(rb == ggml_row_size(ty[k].g, N), "%s: gguf_row_bytes %zu, ggml %zu", ty[k].name, rb, ggml_row_size(ty[k].g, N));
        void *row = malloc(rb);
        for (int r = 0; r < ROWS; r++) {
            const float scale = r % 3 == 0 ? 0.02f : r % 3 == 1 ? 1.0f : 40.0f; // small, unit and large magnitudes
            for (int i = 0; i < N; i++) src[i] = rnd() * scale * (i % 61 == 0 ? 6.0f : 1.0f);
            tr->from_float_ref(src, row, N);
            decode_against(ty[k].g, ty[k].t, row, N, ty[k].name);
            if (ty[k].t == T_Q5_K) {
                for (int i = 0; i < N; i++) x[i] = rnd() * (r % 2 ? 3.0f : 0.1f);
                dot_against(row, N, x, "random Q5_K row");
            }
        }
        free(row);
    }
    free(src);
}

// A short or failed read would hand the decoder stale bytes: it fails the run.
static void read_at(int fd, void *buf, size_t n, off_t off) {
    const ssize_t r = pread(fd, buf, n, off);
    CHECK(r == (ssize_t)n, "read %zu bytes at %lld: got %zd", n, (long long)off, r);
}

static void real_rows(const char *path) {
    gguf *g = gguf_open(path);
    int fd[2] = {open(gguf_part_path(g, 0), O_RDONLY), g->n_parts > 1 ? open(gguf_part_path(g, 1), O_RDONLY) : -1};
    const gguf_tensor *te = gguf_find_tensor(g, "token_embd.weight");
    CHECK(te && te->type == T_Q5_K, "token_embd is Q5_K");
    const gguf_tensor *tab = gguf_find_tensor(g, "per_layer_token_embd.weight");
    CHECK(tab && tab->part == 1 && tab->type == T_IQ4_NL, "the n-gram table is IQ4_NL in part 2");
    const gguf_tensor *w = NULL;
    for (int i = 0; i < g->n_tensors && !w; i++)
        if (g->tensors[i].type == T_Q5_K && g->tensors[i].ne[0] == 2048 && g->tensors[i].ne[2] == 1 && g->tensors[i].part == 0 && strstr(g->tensors[i].name, "attn_q")) w = &g->tensors[i];
    CHECK(w != NULL, "a Q5_K attention weight exists");
    if (!te || !tab || !w) return;
    static const long tok[] = {0, 1, 2, 198, 9419, 12515, 248044, 248045, 248046, 248319};
    const size_t rb = gguf_row_bytes(T_Q5_K, te->ne[0]);
    uint8_t *row = malloc(rb);
    float x[2048];
    for (size_t k = 0; k < sizeof tok / sizeof *tok; k++) {
        read_at(fd[0], row, rb, (off_t)(te->offset + (uint64_t)tok[k] * rb));
        decode_against(GGML_TYPE_Q5_K, T_Q5_K, row, (int)te->ne[0], "token_embd row");
    }
    const size_t wb = gguf_row_bytes(T_Q5_K, w->ne[0]);
    for (int r = 0; r < 24; r++) {
        read_at(fd[0], row, wb, (off_t)(w->offset + (uint64_t)r * wb));
        decode_against(GGML_TYPE_Q5_K, T_Q5_K, row, (int)w->ne[0], "Q5_K weight row");
        for (int i = 0; i < 2048; i++) x[i] = rnd() * (r % 2 ? 2.0f : 0.3f);
        dot_against(row, (int)w->ne[0], x, w->name);
    }
    const size_t tb = gguf_row_bytes(T_IQ4_NL, tab->ne[0]);
    uint8_t trow[128];
    static const long rows[] = {0, 1, 10000018, 10000019, 20000098, 77777777, 150002747, 160003085};
    for (size_t k = 0; k < sizeof rows / sizeof *rows; k++) {
        read_at(fd[1], trow, tb, (off_t)(tab->offset + (uint64_t)rows[k] * tb));
        decode_against(GGML_TYPE_IQ4_NL, T_IQ4_NL, trow, (int)tab->ne[0], "n-gram table row");
    }
    free(row);
    gguf_close(g);
}

static void embd_rows(const char *path) {
    gguf *g = gguf_open(path);
    const gguf_tensor *te = gguf_find_tensor(g, "token_embd.weight");
    CHECK(te && te->type == T_IQ4_NL, "token_embd is IQ4_NL");
    if (!te || te->type != T_IQ4_NL) return;
    const int fd = open(gguf_part_path(g, te->part), O_RDONLY);
    const int n = (int)te->ne[0];
    const size_t rb = gguf_row_bytes(T_IQ4_NL, te->ne[0]);
    CHECK(rb == ggml_row_size(GGML_TYPE_IQ4_NL, n), "gguf_row_bytes %zu, ggml %zu", rb, ggml_row_size(GGML_TYPE_IQ4_NL, n));
    uint8_t *row = malloc(rb);
    float *ref = malloc((size_t)n * 4), *mine = malloc((size_t)n * 4);
    for (int64_t tok = 0; tok < te->ne[1]; tok++) {
        read_at(fd, row, rb, (off_t)(te->offset + (uint64_t)tok * rb));
        ggml_get_type_traits(GGML_TYPE_IQ4_NL)->to_float(row, ref, n); // dequantize_row_iq4_nl
        quant_decode_row(T_IQ4_NL, row, mine, n);
        CHECK(!memcmp(ref, mine, (size_t)n * 4), "token %lld: the embedding row differs from ggml's dequantize_row_iq4_nl", (long long)tok);
    }
    printf("q4_types: %lld embedding rows of %d values\n", (long long)te->ne[1], n);
    free(ref);
    free(mine);
    free(row);
    close(fd);
    gguf_close(g);
}

int main(int argc, char **argv) {
    ggml_cpu_init();
    if (argc > 2 && !strcmp(argv[1], "--embd")) {
        if (access(argv[2], R_OK)) {
            printf("no %s: skipped\n", argv[2]);
            return 77;
        }
        embd_rows(argv[2]);
        printf("q4_types: %d checks, %s\n", checks, failures ? "FAILED" : "PASS");
        return failures != 0;
    }
    random_rows();
    if (argc > 1) real_rows(argv[1]);
    printf("q4_types: %d checks, %s\n", checks, failures ? "FAILED" : "PASS");
    return failures != 0;
}
