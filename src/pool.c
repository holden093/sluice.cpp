#define _GNU_SOURCE
#include "pool.h"
#include "util.h"

#include <immintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <sys/syscall.h>
#include <unistd.h>

// Spins bridge the gap between ops in one decode. After this, workers sleep,
// so a blocked or idle sluice leaves the cores cool for the desktop.
#define SPIN_LIMIT 20000

typedef struct {
    pool *p;
    int index;
    pthread_t thread;
    _Alignas(64) double busy;
} worker;

struct pool {
    int first_cpu; // the CPU of worker 0 (pool_create_on)
    int n_threads;
    worker *workers;
    pool_fn fn;
    void *ctx;
    int n_tasks;
    pool_stats stats;
    _Alignas(64) atomic_int next;
    _Alignas(64) atomic_uint generation;
    _Alignas(64) atomic_int active;
    _Alignas(64) atomic_int stop;
};

static void futex_wait(atomic_uint *addr, unsigned expected) {
    syscall(SYS_futex, addr, FUTEX_WAIT_PRIVATE, expected, NULL, NULL, 0);
}

static void futex_wake_all(atomic_uint *addr) {
    syscall(SYS_futex, addr, FUTEX_WAKE_PRIVATE, 0x7fffffff, NULL, NULL, 0);
}

static void drain(pool *p, int thread) {
    const double t0 = now_sec();
    for (;;) {
        int i = atomic_fetch_add_explicit(&p->next, 1, memory_order_relaxed);
        if (i >= p->n_tasks) break;
        p->fn(p->ctx, i, thread);
    }
    p->workers[thread].busy += now_sec() - t0;
}

static void pin_cpu(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
}

static void *worker_main(void *arg) {
    worker *w = arg;
    pool *p = w->p;
    pin_cpu(p->first_cpu + w->index);

    unsigned seen = 0;
    for (;;) {
        int spins = 0;
        unsigned g;
        while ((g = atomic_load_explicit(&p->generation, memory_order_acquire)) == seen) {
            if (++spins < SPIN_LIMIT) _mm_pause();
            else futex_wait(&p->generation, seen);
        }
        seen = g;
        if (atomic_load(&p->stop)) return NULL;
        drain(p, w->index);
        atomic_fetch_sub_explicit(&p->active, 1, memory_order_release);
    }
}

pool *pool_create(int n_threads) { return pool_create_on(n_threads, 0); }

// Worker i runs on CPU first_cpu + i; the calling thread (worker 0) is pinned to first_cpu.
pool *pool_create_on(int n_threads, int first_cpu) {
    pool *p = xcalloc(1, sizeof *p);
    p->n_threads = n_threads;
    p->first_cpu = first_cpu;
    p->workers = xcalloc((size_t)n_threads, sizeof *p->workers);
    pin_cpu(first_cpu);
    for (int i = 1; i < n_threads; i++) {
        p->workers[i].p = p;
        p->workers[i].index = i;
        if (pthread_create(&p->workers[i].thread, NULL, worker_main, &p->workers[i])) die_errno("pthread_create");
    }
    return p;
}

void pool_destroy(pool *p) {
    atomic_store(&p->stop, 1);
    atomic_fetch_add(&p->generation, 1);
    futex_wake_all(&p->generation);
    for (int i = 1; i < p->n_threads; i++) pthread_join(p->workers[i].thread, NULL);
    free(p->workers);
    free(p);
}

int pool_threads(const pool *p) { return p->n_threads; }

void pool_run(pool *p, pool_fn fn, void *ctx, int n_tasks) {
    if (n_tasks <= 0) return;
    if (n_tasks == 1 || p->n_threads == 1) {
        for (int i = 0; i < n_tasks; i++) fn(ctx, i, 0);
        return;
    }
    const double t0 = now_sec();
    p->fn = fn;
    p->ctx = ctx;
    p->n_tasks = n_tasks;
    atomic_store_explicit(&p->next, 0, memory_order_relaxed);
    atomic_store_explicit(&p->active, p->n_threads - 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->generation, 1, memory_order_release);
    futex_wake_all(&p->generation);
    const double t1 = now_sec();

    drain(p, 0);
    const double t2 = now_sec();
    while (atomic_load_explicit(&p->active, memory_order_acquire) != 0) _mm_pause();
    const double t3 = now_sec();
    p->stats.runs++;
    p->stats.wake_seconds += t1 - t0;
    p->stats.wait_seconds += t3 - t2;
    p->stats.wall_seconds += t3 - t0;
}

pool_stats pool_get_stats(const pool *p) {
    pool_stats s = p->stats;
    for (int i = 0; i < p->n_threads; i++) s.busy_seconds += p->workers[i].busy;
    return s;
}
