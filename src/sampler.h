#pragma once
#include <stdint.h>

typedef struct {
    float temp, top_p; // temp <= 0 is greedy
    int top_k;         // <= 0 keeps every token
    uint64_t rng;      // must start nonzero
} sampler;

typedef struct { float v; int id; } sampler_scored;

void sampler_init(sampler *s, float temp, int top_k, float top_p, uint64_t seed);

// buf must hold n entries. On return for non-greedy sampling, the first
// min(top_k, n) entries are the best tokens in descending order.
int sampler_sample(sampler *s, const float *logits, int n, sampler_scored *buf);

// The most likely token, and its share of the top 10, as llama.cpp's draft sampler sees it.
int sampler_draft(const float *logits, int n, float *top_p);
