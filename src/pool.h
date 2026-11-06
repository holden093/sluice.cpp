#pragma once
#include <stdint.h>

// Fixed thread pool with dynamic task claiming, so the P-cores and E-cores
// balance by themselves. Calling thread acts as worker 0.
typedef void (*pool_fn)(void *ctx, int task, int thread);

typedef struct pool pool;

pool *pool_create(int n_threads);
void pool_destroy(pool *p);
int pool_threads(const pool *p);

// Runs fn(ctx, i, thread) for i in 0..n_tasks-1 and returns after all finish.
void pool_run(pool *p, pool_fn fn, void *ctx, int n_tasks);

// Cumulative timing of pool_run. busy_seconds sums every thread's time in tasks.
typedef struct {
    uint64_t runs;
    double wake_seconds, wait_seconds, wall_seconds, busy_seconds;
} pool_stats;
pool_stats pool_get_stats(const pool *p);
