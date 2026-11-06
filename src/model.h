#pragma once
#include "expert_cache.h"
#include "gguf.h"
#include "pool.h"
#include <stdio.h>

typedef struct model model;

typedef struct {
    int n_ctx;
    int n_ubatch;
    size_t expert_cache_bytes;
    int n_threads;
} model_params;

model *model_load(const char *path, const gguf *g, const model_params *p);
void model_free(model *m);

int model_n_vocab(const model *m);
int model_n_past(const model *m);

// Decodes tokens at the current position and writes the last token's logits.
// n must not exceed n_ubatch, and the context must have room.
void model_decode(model *m, const int *tokens, int n, float *logits);

// Totals over the expert pools.
expert_stats model_expert_stats(const model *m);
size_t model_resident_bytes(const model *m);

// Debug dumps of each layer's output and routed experts, in the reference tool's format.
void model_set_debug(model *m, FILE *layer_out, FILE *experts_out);
