#pragma once

// Fixed thread pool with dynamic task claiming, so the P-cores and E-cores
// balance by themselves. Calling thread acts as worker 0.
typedef void (*pool_fn)(void *ctx, int task, int thread);

typedef struct pool pool;

pool *pool_create(int n_threads);
void pool_destroy(pool *p);
int pool_threads(const pool *p);

// Runs fn(ctx, i, thread) for i in 0..n_tasks-1 and returns after all finish.
void pool_run(pool *p, pool_fn fn, void *ctx, int n_tasks);
