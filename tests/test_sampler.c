// Top-k selection against a full sort, on random and tied scores. No model needed.
#define _GNU_SOURCE
#include "sampler.h"
#include "util.h"

#include <assert.h>
#include <stdint.h>

enum { N_VOCAB = 248320 };

static uint64_t state = 88172645463325252ull;
static uint32_t next_u32(void) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return (uint32_t)(state >> 32);
}

// Stable when compared with the id, like the sampler's own order.
static int cmp_desc(const void *pa, const void *pb) {
    const sampler_scored a = *(const sampler_scored *)pa, b = *(const sampler_scored *)pb;
    if (a.v != b.v) return a.v > b.v ? -1 : 1;
    return (a.id > b.id) - (a.id < b.id);
}

static void check_case(const float *logits, int n, int top_k, float temp, sampler_scored *buf, sampler_scored *sorted) {
    for (int i = 0; i < n; i++) sorted[i] = (sampler_scored){logits[i] / temp, i};
    qsort(sorted, (size_t)n, sizeof *sorted, cmp_desc);

    sampler s;
    // top_p of 0 keeps only the best token, so the result is the sorted first entry.
    sampler_init(&s, temp, top_k, 0.0f, 7);
    const int tok = sampler_sample(&s, logits, n, buf);
    assert(tok == sorted[0].id);

    const int k = top_k > 0 && top_k < n ? top_k : n;
    for (int i = 0; i < k; i++) assert(buf[i].id == sorted[i].id);
}

int main(void) {
    float *logits = xmalloc(N_VOCAB * sizeof(float));
    sampler_scored *buf = xmalloc(N_VOCAB * sizeof *buf);
    sampler_scored *sorted = xmalloc(N_VOCAB * sizeof *sorted);

    for (int round = 0; round < 3; round++) {
        for (int i = 0; i < N_VOCAB; i++) logits[i] = (float)next_u32() / 1e8f - 20.0f;
        check_case(logits, N_VOCAB, 20, 0.6f, buf, sorted);
        check_case(logits, N_VOCAB, 1, 1.0f, buf, sorted);
    }

    // Many ties: only 16 distinct values.
    for (int i = 0; i < 1000; i++) logits[i] = (float)(next_u32() % 16);
    check_case(logits, 1000, 20, 0.7f, buf, sorted);
    // k at and beyond n, and a very small vocabulary.
    check_case(logits, 1000, 1000, 1.0f, buf, sorted);
    check_case(logits, 1000, 0, 1.0f, buf, sorted);
    check_case(logits, 3, 20, 1.0f, buf, sorted);
    check_case(logits, 1, 1, 1.0f, buf, sorted);

    // Greedy ignores the buffer and picks the first maximum.
    float small[4] = {1, 5, 5, 2};
    sampler g;
    sampler_init(&g, 0, 20, 0.95f, 1);
    assert(sampler_sample(&g, small, 4, buf) == 1);

    // Sampling stays inside top_k and the same seed repeats.
    for (int i = 0; i < N_VOCAB; i++) logits[i] = (float)next_u32() / 1e8f;
    for (int i = 0; i < N_VOCAB; i++) sorted[i] = (sampler_scored){logits[i], i};
    qsort(sorted, N_VOCAB, sizeof *sorted, cmp_desc);
    sampler a, b;
    sampler_init(&a, 0.6f, 20, 0.95f, 3);
    sampler_init(&b, 0.6f, 20, 0.95f, 3);
    for (int i = 0; i < 20; i++) {
        const int ta = sampler_sample(&a, logits, N_VOCAB, buf);
        assert(ta == sampler_sample(&b, logits, N_VOCAB, buf));
        int inside = 0;
        for (int j = 0; j < 20; j++) inside |= sorted[j].id == ta;
        assert(inside);
    }

    // Cost on a full vocabulary, against the full sort it replaced.
    sampler t;
    sampler_init(&t, 0.6f, 20, 0.95f, 3);
    double t0 = now_sec();
    for (int i = 0; i < 20; i++) sampler_sample(&t, logits, N_VOCAB, buf);
    double t1 = now_sec();
    for (int i = 0; i < 20; i++) {
        for (int j = 0; j < N_VOCAB; j++) sorted[j] = (sampler_scored){logits[j] / 0.6f, j};
        qsort(sorted, N_VOCAB, sizeof *sorted, cmp_desc);
    }
    double t2 = now_sec();
    printf("top-k %.2f ms, full sort %.2f ms per token\n", (t1 - t0) * 50, (t2 - t1) * 50);

    free(logits);
    free(buf);
    free(sorted);
    puts("PASS");
    return 0;
}
