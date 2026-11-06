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

// Cumulative seconds on the main thread, except the pool's busy total, which
// sums all threads. io and the pool fields overlap the stages they run inside.
typedef struct {
    double embed, routing, experts, shared, deltanet, attention, attention_scan, lm_head;
    double io;
    double pool_wake, pool_wait, pool_wall, pool_busy;
    uint64_t pool_runs;
} model_timers;

model *model_load(const char *path, const gguf *g, const model_params *p);
void model_free(model *m);

int model_n_vocab(const model *m);
int model_n_past(const model *m);
int model_n_threads(const model *m);

// Decodes tokens at the current position and writes the last token's logits.
// n must not exceed n_ubatch, and the context must have room.
void model_decode(model *m, const int *tokens, int n, float *logits);

// Clears KV position, recurrent state and conv state. The expert cache stays warm.
void model_reset(model *m);

// Timing only: fills the KV cache to n_cells by repeating the cells decoded so far
// and moves the position there. Logits after this call are meaningless.
void model_bench_fill_context(model *m, int n_cells);

model_timers model_get_timers(const model *m);

// Totals over the expert pools.
expert_stats model_expert_stats(const model *m);
size_t model_resident_bytes(const model *m);

// Debug dumps of each layer's output and routed experts, in the reference tool's format.
void model_set_debug(model *m, FILE *layer_out, FILE *experts_out);
