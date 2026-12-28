#pragma once
#include <stddef.h>
#include <stdint.h>

#define POOL_MAX_CPUS 256

// Fixed thread pool with dynamic task claiming, so the P-cores and E-cores
// balance by themselves. Calling thread acts as worker 0.
typedef void (*pool_fn)(void *ctx, int task, int thread);

typedef struct pool pool;

typedef struct {
    int p_cpus[POOL_MAX_CPUS];
    int n_p;
    int e_cpus[POOL_MAX_CPUS];
    int n_e;
    int all_cpus[POOL_MAX_CPUS];
    int n_all;
    int is_hybrid; // 1 when cpu_core/cpus existed or cpuinfo_max_freq distinguished tiers
} pool_topo;

// Parses a Linux CPU list such as "0-3,6,8-9" into unique CPU ids in out[0..max_out-1].
// Returns the count (> 0), or -1 with an explanation in err.
int pool_parse_cpulist(const char *spec, int *out, int max_out, char *err, size_t errsz);

// Parses either "all" (all physical cores from topo->all_cpus) or a Linux CPU list.
// Returns the count (> 0), or -1 with an explanation in err.
int pool_parse_cpulist_or_all(const char *spec, const pool_topo *topo, int *out, int max_out, char *err, size_t errsz);

// Formats cpus[0..n-1] as a comma-separated list (for example "0,1,2,3"). Returns bytes written.
int pool_format_cpulist(const int *cpus, int n, char *out, size_t outsz);

// Discovers physical CPUs (lowest online sibling per core) under sysfs_root (NULL means "/sys").
// Tries Intel hybrid cpu_core/cpus (+ cpu_atom/cpus), then cpufreq/cpuinfo_max_freq, then all online CPUs.
// Returns 0 on success, or -1 if sysfs yielded no CPUs (out still holds a fallback CPU 0).
int pool_discover_cpus(const char *sysfs_root, pool_topo *out);

// Chooses up to default_cap CPUs (or req_threads if > 0) from topo: P-cores first, then E-cores.
// Returns the selected count and writes the CPU ids into out[0..count-1].
int pool_default_cpus(const pool_topo *topo, int is_gpu, int req_threads, int default_cap, int *out, int max_out);

pool *pool_create(int n_threads);
// The same with the threads on the CPUs first_cpu .. first_cpu + n_threads - 1 (the calling thread is pinned to the first). pool_create(n) is pool_create_on(n, 0).
pool *pool_create_on(int n_threads, int first_cpu);
// Creates a pool with n_threads workers. When pin != 0, worker i is pinned to cpus[i] (or i if cpus == NULL).
// When pin == 0, no affinity is set. Copies cpus internally.
pool *pool_create_cpus(const int *cpus, int n_threads, int pin);
void pool_destroy(pool *p);
int pool_threads(const pool *p);
// Returns the copied CPU list (length *n_out if non-NULL), or NULL if unpinned without an explicit list.
const int *pool_cpus(const pool *p, int *n_out);
int pool_is_pinned(const pool *p);

// Runs fn(ctx, i, thread) for i in 0..n_tasks-1 and returns after all finish.
void pool_run(pool *p, pool_fn fn, void *ctx, int n_tasks);

// Cumulative timing of pool_run. busy_seconds sums every thread's time in tasks.
typedef struct {
    uint64_t runs;
    double wake_seconds, wait_seconds, wall_seconds, busy_seconds;
} pool_stats;
pool_stats pool_get_stats(const pool *p);
