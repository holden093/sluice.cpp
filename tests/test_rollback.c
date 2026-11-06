// Rollback, per-row output and state save/load on the real model.
// Usage: test_rollback model.gguf
#define _GNU_SOURCE
#include "gguf.h"
#include "model.h"
#include "util.h"

#include <assert.h>
#include <math.h>

static model *m;
static int nv;

// Results should match within float rounding. Quantization can flip one rounding
// step when a row's inputs differ in the last bit, so allow a small relative error.
static void expect_close(const char *what, const float *a, const float *b) {
    float worst = 0, peak = 0;
    int top_a = 0, top_b = 0;
    for (int i = 0; i < nv; i++) {
        const float d = fabsf(a[i] - b[i]);
        if (d > worst) worst = d;
        if (fabsf(b[i]) > peak) peak = fabsf(b[i]);
        if (a[i] > a[top_a]) top_a = i;
        if (b[i] > b[top_b]) top_b = i;
    }
    printf("%-34s max diff %.3g of peak %.3g, top %d/%d\n", what, (double)worst, (double)peak, top_a, top_b);
    if (top_a != top_b || worst > 1e-3f * peak) die("%s: results differ", what);
}

int main(int argc, char **argv) {
    if (argc != 2) die("usage: test_rollback model.gguf");
    gguf *g = gguf_open(argv[1]);
    model_params p = {.n_ctx = 64, .n_ubatch = 16, .expert_cache_bytes = (size_t)4096 << 20, .n_threads = 8};
    m = model_load(argv[1], g, &p);
    nv = model_n_vocab(m);
    float *direct = xaligned((size_t)nv * 4), *got = xaligned((size_t)nv * 4), *mid = xaligned((size_t)nv * 4);

    const int t[5] = {1000, 2000, 3000, 4000, 5000};

    // Direct decode of [p, a, b, c]. The prefix makes the state nonzero before the batch.
    model_decode(m, t, 4, direct);
    assert(model_n_past(m) == 4);
    model_reset(m);
    assert(model_n_past(m) == 0);

    // Decode [p], then [a, b, c], roll back 2, decode [b, c].
    model_decode(m, t, 1, got);
    model_decode_rows(m, t + 1, 3, 3, 2);
    assert(model_n_past(m) == 4);
    model_rollback(m, 2);
    assert(model_n_past(m) == 2);
    model_decode(m, t + 2, 2, got);
    expect_close("roll back 2 of 3, decode again", got, direct);
    model_reset(m);

    // Roll back the whole batch.
    model_decode(m, t, 1, got);
    model_decode_rows(m, t + 1, 3, 1, 3);
    model_rollback(m, 3);
    assert(model_n_past(m) == 1);
    model_decode(m, t + 1, 3, got);
    expect_close("roll back a whole batch", got, direct);
    model_reset(m);

    // Keeping more than one point allows a shorter rollback too.
    model_decode(m, t, 1, got);
    model_decode_rows(m, t + 1, 3, 1, 3);
    model_rollback(m, 1);
    assert(model_n_past(m) == 3);
    model_decode(m, t + 3, 1, got);
    expect_close("roll back 1 of 3 kept", got, direct);
    model_reset(m);

    // Row logits: the last row is the direct result, and a middle row is the
    // result of stopping there.
    model_decode(m, t, 3, mid);
    model_reset(m);
    model_decode_rows(m, t, 4, 2, 0);
    model_row_logits(m, 1, got);
    expect_close("last row logits", got, direct);
    model_row_logits(m, 0, got);
    expect_close("middle row logits", got, mid);
    assert(model_row_h(m, 0) != NULL && model_row_h(m, 1) != NULL);
    model_reset(m);

    // Saved state: decode 2, save, decode past it, load, decode the same tokens again.
    model_state *st = model_state_new(m);
    model_decode(m, t, 2, got);
    model_state_save(m, st);
    model_decode(m, t + 2, 2, got);
    assert(model_state_load(m, st) == 1);
    assert(model_n_past(m) == 2);
    model_decode(m, t + 2, 2, got);
    expect_close("state load, then decode", got, direct);

    // A state whose KV cells were overwritten must be refused.
    model_reset(m);
    model_decode(m, t + 1, 2, got);
    assert(model_state_load(m, st) == 0);
    assert(model_n_past(m) == 2);
    model_state_free(st);

    free(direct);
    free(got);
    free(mid);
    model_free(m);
    gguf_close(g);
    puts("PASS");
    return 0;
}
