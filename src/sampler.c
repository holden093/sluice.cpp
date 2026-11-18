#include "sampler.h"

#include "util.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void sampler_init(sampler *s, float temp, int top_k, float top_p, uint64_t seed) {
    *s = (sampler){0};
    s->temp = temp;
    s->top_k = top_k;
    s->top_p = top_p;
    s->rng = seed * 0x9E3779B97F4A7C15ull + 1;
}

static double rng_uniform(sampler *s) {
    uint64_t x = s->rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s->rng = x;
    return (double)(x >> 11) * (1.0 / 9007199254740992.0);
}

// Higher value first. Equal values rank by id, so the order is fully determined.
static inline int ranks_before(sampler_scored a, sampler_scored b) {
    return a.v > b.v || (a.v == b.v && a.id < b.id);
}

static int cmp_scored(const void *pa, const void *pb) {
    const sampler_scored a = *(const sampler_scored *)pa, b = *(const sampler_scored *)pb;
    return ranks_before(a, b) ? -1 : ranks_before(b, a);
}

// heap[0] is the worst of the kept entries.
static void sift_down(sampler_scored *heap, int k, int i) {
    const sampler_scored x = heap[i];
    for (;;) {
        int c = 2 * i + 1;
        if (c >= k) break;
        if (c + 1 < k && ranks_before(heap[c], heap[c + 1])) c++;
        if (!ranks_before(x, heap[c])) break;
        heap[i] = heap[c];
        i = c;
    }
    heap[i] = x;
}

// Moves the best k tokens to the front of buf, in descending order.
static void select_top_k(const float *logits, int n, float temp, int k, sampler_scored *buf) {
    for (int i = 0; i < k; i++) buf[i] = (sampler_scored){logits[i] / temp, i};
    for (int i = k / 2 - 1; i >= 0; i--) sift_down(buf, k, i);
    for (int i = k; i < n; i++) {
        const sampler_scored x = {logits[i] / temp, i};
        if (ranks_before(x, buf[0])) {
            buf[0] = x;
            sift_down(buf, k, 0);
        }
    }
    qsort(buf, (size_t)k, sizeof *buf, cmp_scored);
}

void sampler_set_min_p(sampler *s, float min_p) { s->min_p = min_p; }
void sampler_set_presence(sampler *s, float presence) { s->presence = presence; }

void sampler_accept(sampler *s, int token) {
    s->hist[s->hist_pos] = token;
    s->hist_pos = (s->hist_pos + 1) % SAMPLER_HISTORY;
    if (s->n_hist < SAMPLER_HISTORY) s->n_hist++;
}

// llama.cpp's presence penalty (penalty_repeat 1, penalty_freq 0): logit -= penalty for each token that occurs in the window.
void sampler_penalized(const sampler *s, const float *logits, int n, float *out) {
    memcpy(out, logits, (size_t)n * sizeof *out);
    if (s->presence == 0) return;
    for (int i = 0; i < s->n_hist; i++) {
        const int t = s->hist[i];
        int first = 1;
        for (int j = 0; j < i; j++) if (s->hist[j] == t) { first = 0; break; }
        if (first && t >= 0 && t < n) out[t] -= s->presence;
    }
}

void sampler_free(sampler *s) {
    free(s->pen);
    s->pen = NULL;
}

int sampler_sample(sampler *s, const float *logits, int n, sampler_scored *buf) {
    if (s->presence != 0 && s->n_hist > 0) {
        if (!s->pen) s->pen = xmalloc((size_t)n * sizeof *s->pen);
        sampler_penalized(s, logits, n, s->pen);
        logits = s->pen;
    }
    if (s->temp <= 0) {
        int best = 0;
        for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
    const int k = s->top_k > 0 && s->top_k < n ? s->top_k : n;
    select_top_k(logits, n, s->temp, k, buf);

    // llama.cpp's min-p: keep the tokens with logit >= max logit + ln(min_p), in raw logits (here v = logit / temp). Counted before
    // the values become weights; it cuts the set top-p kept.
    int n_min = k;
    if (s->min_p > 0) {
        const float min_v = buf[0].v + logf(s->min_p) / s->temp;
        n_min = 1;
        while (n_min < k && buf[n_min].v >= min_v) n_min++;
    }
    double sum = 0;
    const float m = buf[0].v;
    for (int i = 0; i < k; i++) { buf[i].v = expf(buf[i].v - m); sum += buf[i].v; }
    double cum = 0;
    int keep = k;
    for (int i = 0; i < k; i++) {
        cum += buf[i].v / sum;
        if (cum >= s->top_p) { keep = i + 1; break; }
    }
    if (n_min < keep) keep = n_min;
    sum = 0;
    for (int i = 0; i < keep; i++) sum += buf[i].v;
    double r = rng_uniform(s) * sum;
    for (int i = 0; i < keep; i++) {
        r -= buf[i].v;
        if (r <= 0) return buf[i].id;
    }
    return buf[keep - 1].id;
}

int sampler_draft(const float *logits, int n, float *top_p) {
    enum { K = 10 };
    sampler_scored heap[K];
    const int k = n < K ? n : K;
    float mx = -INFINITY;
    int best = 0;
    for (int i = 0; i < k; i++) heap[i] = (sampler_scored){logits[i], i};
    for (int i = k / 2 - 1; i >= 0; i--) sift_down(heap, k, i);
    for (int i = 0; i < n; i++) {
        if (logits[i] > mx) { mx = logits[i]; best = i; }
        if (i >= k) {
            const sampler_scored x = {logits[i], i};
            if (ranks_before(x, heap[0])) {
                heap[0] = x;
                sift_down(heap, k, 0);
            }
        }
    }
    double sum = 0;
    for (int i = 0; i < k; i++) sum += exp((double)(heap[i].v - mx));
    *top_p = (float)(1.0 / sum);
    return best;
}
