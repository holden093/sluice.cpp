#pragma once
#include <stdint.h>

// llama.cpp's default penalty_last_n: the window of accepted tokens the presence penalty looks at.
#define SAMPLER_HISTORY 64

typedef struct {
    float temp, top_p; // temp <= 0 is greedy
    int top_k;         // <= 0 keeps every token
    uint64_t rng;      // must start nonzero
    float min_p;       // 0 = off
    float presence;    // 0 = off
    int hist[SAMPLER_HISTORY]; // the last SAMPLER_HISTORY accepted tokens, as a ring
    int n_hist, hist_pos;
    float *pen;        // scratch copy of the logits for the penalty, allocated on first use
} sampler;

typedef struct { float v; int id; } sampler_scored;

void sampler_init(sampler *s, float temp, int top_k, float top_p, uint64_t seed);

void sampler_set_min_p(sampler *s, float min_p);
void sampler_set_presence(sampler *s, float presence);
// Adds one generated token (an emitted token or an accepted draft; never a rejected draft) to the history.
void sampler_accept(sampler *s, int token);
// out[0..n) = logits with the presence penalty applied: every token that occurs in the history loses s->presence once.
void sampler_penalized(const sampler *s, const float *logits, int n, float *out);
void sampler_free(sampler *s);

// buf must hold n entries. On return for non-greedy sampling, the first
// min(top_k, n) entries are the best tokens in descending order.
int sampler_sample(sampler *s, const float *logits, int n, sampler_scored *buf);

// The most likely token, and its share of the top 10, as llama.cpp's draft sampler sees it.
int sampler_draft(const float *logits, int n, float *top_p);
