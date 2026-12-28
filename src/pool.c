#define _GNU_SOURCE
#include "pool.h"
#include "util.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <immintrin.h>
#include <limits.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
    int *cpus; // owned copy of length n_threads, or NULL if unpinned without a list
    int pin;   // 1: pin worker i to cpus[i]; 0: do not change thread affinity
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

static int int_cmp(const void *a, const void *b) {
    const int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

static int contains_cpu(const int *arr, int n, int cpu) {
    for (int i = 0; i < n; i++)
        if (arr[i] == cpu) return 1;
    return 0;
}

static int parse_cpu_num(const char **sp, int *out) {
    const char *s = *sp;
    if (!isdigit((unsigned char)*s)) return -1;
    long v = 0;
    while (isdigit((unsigned char)*s)) {
        v = v * 10 + (*s - '0');
        if (v >= CPU_SETSIZE || v >= INT_MAX) return -1;
        s++;
    }
    *out = (int)v;
    *sp = s;
    return 0;
}

int pool_parse_cpulist(const char *spec, int *out, int max_out, char *err, size_t errsz) {
    if (err && errsz) err[0] = 0;
    if (!spec || max_out <= 0) {
        if (err && errsz) snprintf(err, errsz, "empty CPU list");
        return -1;
    }
    const char *s = spec;
    while (*s && isspace((unsigned char)*s)) s++;
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) len--;
    if (len == 0) {
        if (err && errsz) snprintf(err, errsz, "empty CPU list");
        return -1;
    }
    const char *end = s + len;
    int n = 0;
    for (;;) {
        int lo = 0, hi = 0;
        if (parse_cpu_num(&s, &lo) != 0) {
            if (err && errsz) snprintf(err, errsz, "invalid CPU list '%s'", spec);
            return -1;
        }
        hi = lo;
        if (s < end && *s == '-') {
            s++;
            if (parse_cpu_num(&s, &hi) != 0 || hi < lo) {
                if (err && errsz) snprintf(err, errsz, "invalid CPU range in '%s'", spec);
                return -1;
            }
        }
        for (int c = lo; c <= hi; c++) {
            if (contains_cpu(out, n, c)) continue;
            if (n >= max_out) {
                if (err && errsz) snprintf(err, errsz, "too many CPUs in '%s' (max %d)", spec, max_out);
                return -1;
            }
            out[n++] = c;
        }
        if (s == end) break;
        if (*s != ',') {
            if (err && errsz) snprintf(err, errsz, "invalid CPU list '%s'", spec);
            return -1;
        }
        s++;
        if (s == end) {
            if (err && errsz) snprintf(err, errsz, "trailing comma in CPU list '%s'", spec);
            return -1;
        }
    }
    if (n == 0) {
        if (err && errsz) snprintf(err, errsz, "empty CPU list");
        return -1;
    }
    return n;
}

int pool_parse_cpulist_or_all(const char *spec, const pool_topo *topo, int *out, int max_out, char *err, size_t errsz) {
    if (err && errsz) err[0] = 0;
    if (!spec) {
        if (err && errsz) snprintf(err, errsz, "empty CPU list");
        return -1;
    }
    const char *s = spec;
    while (*s && isspace((unsigned char)*s)) s++;
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) len--;
    if (len == 3 && !strncmp(s, "all", 3)) {
        if (!topo || topo->n_all <= 0) {
            if (err && errsz) snprintf(err, errsz, "no CPUs discovered");
            return -1;
        }
        if (topo->n_all > max_out) {
            if (err && errsz) snprintf(err, errsz, "too many CPUs (%d > max %d)", topo->n_all, max_out);
            return -1;
        }
        memcpy(out, topo->all_cpus, (size_t)topo->n_all * sizeof *out);
        return topo->n_all;
    }
    return pool_parse_cpulist(spec, out, max_out, err, errsz);
}

int pool_format_cpulist(const int *cpus, int n, char *out, size_t outsz) {
    if (!out || outsz == 0) return 0;
    out[0] = 0;
    if (!cpus || n <= 0) return 0;
    size_t pos = 0;
    for (int i = 0; i < n; i++) {
        int w = snprintf(out + pos, outsz - pos, "%s%d", i ? "," : "", cpus[i]);
        if (w < 0) break;
        if ((size_t)w >= outsz - pos) {
            pos = outsz - 1;
            break;
        }
        pos += (size_t)w;
    }
    return (int)pos;
}

static int read_sysfs_text(const char *path, char *buf, size_t bufsz) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    size_t n = fread(buf, 1, bufsz - 1, f);
    const int bad = ferror(f);
    fclose(f);
    if (bad) return -1;
    buf[n] = 0;
    return 0;
}

static int read_sysfs_cpulist(const char *path, int *out, int max_out) {
    char buf[4096];
    if (read_sysfs_text(path, buf, sizeof buf) != 0) return -1;
    return pool_parse_cpulist(buf, out, max_out, NULL, 0);
}

static int read_sysfs_ll(const char *path, long long *out) {
    char buf[128];
    if (read_sysfs_text(path, buf, sizeof buf) != 0) return -1;
    char *end = NULL;
    errno = 0;
    long long v = strtoll(buf, &end, 10);
    if (errno || end == buf) return -1;
    *out = v;
    return 0;
}

static int scan_cpu_dirs(const char *root, int *out, int max_out) {
    char path[4096];
    snprintf(path, sizeof path, "%s/devices/system/cpu", root);
    DIR *d = opendir(path);
    if (!d) return 0;
    int n = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strncmp(de->d_name, "cpu", 3) != 0 || !isdigit((unsigned char)de->d_name[3])) continue;
        const char *p = de->d_name + 3;
        int cpu = 0;
        if (parse_cpu_num(&p, &cpu) != 0 || *p != 0) continue;
        if (!contains_cpu(out, n, cpu) && n < max_out) out[n++] = cpu;
    }
    closedir(d);
    if (n > 1) qsort(out, (size_t)n, sizeof *out, int_cmp);
    return n;
}

static int is_lowest_online_sibling(const char *root, int cpu, const int *online, int n_online) {
    char path[4096];
    snprintf(path, sizeof path, "%s/devices/system/cpu/cpu%d/topology/thread_siblings_list", root, cpu);
    int sibs[POOL_MAX_CPUS];
    int n_sibs = read_sysfs_cpulist(path, sibs, POOL_MAX_CPUS);
    if (n_sibs <= 0) return 1;
    int lowest = INT_MAX;
    for (int i = 0; i < n_sibs; i++) {
        if (n_online > 0 && !contains_cpu(online, n_online, sibs[i])) continue;
        if (sibs[i] < lowest) lowest = sibs[i];
    }
    if (lowest == INT_MAX) return 1;
    return cpu == lowest;
}

static int filter_physical(const char *root, const int *in, int n_in, const int *online, int n_online, int *out, int max_out) {
    int n = 0;
    for (int i = 0; i < n_in; i++) {
        const int c = in[i];
        if (n_online > 0 && !contains_cpu(online, n_online, c)) continue;
        if (contains_cpu(out, n, c)) continue;
        if (!is_lowest_online_sibling(root, c, online, n_online)) continue;
        if (n < max_out) out[n++] = c;
    }
    if (n > 1) qsort(out, (size_t)n, sizeof *out, int_cmp);
    return n;
}

static void add_unique_sorted(int *dst, int *n_dst, int max_dst, const int *src, int n_src) {
    for (int i = 0; i < n_src; i++) {
        if (!contains_cpu(dst, *n_dst, src[i]) && *n_dst < max_dst) dst[(*n_dst)++] = src[i];
    }
    if (*n_dst > 1) qsort(dst, (size_t)*n_dst, sizeof *dst, int_cmp);
}

int pool_discover_cpus(const char *sysfs_root, pool_topo *out) {
    memset(out, 0, sizeof *out);
    const char *root = sysfs_root ? sysfs_root : "/sys";

    char path[4096];
    int online[POOL_MAX_CPUS];
    snprintf(path, sizeof path, "%s/devices/system/cpu/online", root);
    int n_online = read_sysfs_cpulist(path, online, POOL_MAX_CPUS);
    if (n_online <= 0) {
        n_online = scan_cpu_dirs(root, online, POOL_MAX_CPUS);
    }
    if (n_online <= 0 && !sysfs_root) {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu < 1) ncpu = 1;
        if (ncpu > POOL_MAX_CPUS) ncpu = POOL_MAX_CPUS;
        for (int i = 0; i < (int)ncpu; i++) online[i] = i;
        n_online = (int)ncpu;
    }
    if (n_online <= 0) {
        out->p_cpus[0] = 0;
        out->n_p = 1;
        out->all_cpus[0] = 0;
        out->n_all = 1;
        return -1;
    }
    qsort(online, (size_t)n_online, sizeof *online, int_cmp);

    int phys_online[POOL_MAX_CPUS];
    int n_phys = filter_physical(root, online, n_online, online, n_online, phys_online, POOL_MAX_CPUS);
    if (n_phys <= 0) {
        out->p_cpus[0] = 0;
        out->n_p = 1;
        out->all_cpus[0] = 0;
        out->n_all = 1;
        return -1;
    }

    // 1. Intel hybrid PMU cpulist: cpu_core/cpus (P-cores) and cpu_atom/cpus (E-cores).
    int raw_p[POOL_MAX_CPUS], raw_e[POOL_MAX_CPUS];
    snprintf(path, sizeof path, "%s/devices/cpu_core/cpus", root);
    int n_raw_p = read_sysfs_cpulist(path, raw_p, POOL_MAX_CPUS);
    if (n_raw_p > 0) {
        out->n_p = filter_physical(root, raw_p, n_raw_p, online, n_online, out->p_cpus, POOL_MAX_CPUS);
        snprintf(path, sizeof path, "%s/devices/cpu_atom/cpus", root);
        int n_raw_e = read_sysfs_cpulist(path, raw_e, POOL_MAX_CPUS);
        if (n_raw_e > 0) {
            int tmp_e[POOL_MAX_CPUS];
            int n_tmp_e = filter_physical(root, raw_e, n_raw_e, online, n_online, tmp_e, POOL_MAX_CPUS);
            for (int i = 0; i < n_tmp_e; i++) {
                if (!contains_cpu(out->p_cpus, out->n_p, tmp_e[i]) && out->n_e < POOL_MAX_CPUS)
                    out->e_cpus[out->n_e++] = tmp_e[i];
            }
        }
        if (out->n_p > 0) {
            out->is_hybrid = 1;
            add_unique_sorted(out->all_cpus, &out->n_all, POOL_MAX_CPUS, out->p_cpus, out->n_p);
            add_unique_sorted(out->all_cpus, &out->n_all, POOL_MAX_CPUS, out->e_cpus, out->n_e);
            add_unique_sorted(out->all_cpus, &out->n_all, POOL_MAX_CPUS, phys_online, n_phys);
            return 0;
        }
    }

    // 2. Fallback: cpufreq cpuinfo_max_freq across physical online CPUs.
    long long freqs[POOL_MAX_CPUS];
    int all_have_freq = 1;
    long long max_f = 0, min_f = LLONG_MAX;
    for (int i = 0; i < n_phys; i++) {
        snprintf(path, sizeof path, "%s/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", root, phys_online[i]);
        long long f = 0;
        if (read_sysfs_ll(path, &f) != 0 || f <= 0) {
            all_have_freq = 0;
            break;
        }
        freqs[i] = f;
        if (f > max_f) max_f = f;
        if (f < min_f) min_f = f;
    }

    if (all_have_freq && max_f > min_f) {
        out->is_hybrid = 1;
        for (int i = 0; i < n_phys; i++) {
            if (freqs[i] == max_f) out->p_cpus[out->n_p++] = phys_online[i];
            else out->e_cpus[out->n_e++] = phys_online[i];
        }
    } else {
        out->is_hybrid = 0;
        memcpy(out->p_cpus, phys_online, (size_t)n_phys * sizeof *phys_online);
        out->n_p = n_phys;
    }
    memcpy(out->all_cpus, phys_online, (size_t)n_phys * sizeof *phys_online);
    out->n_all = n_phys;
    return 0;
}

int pool_default_cpus(const pool_topo *topo, int is_gpu, int req_threads, int default_cap, int *out, int max_out) {
    if (max_out <= 0) return 0;
    int cand[POOL_MAX_CPUS];
    int n_cand = 0;
    if (topo) {
        for (int i = 0; i < topo->n_p && n_cand < POOL_MAX_CPUS; i++)
            if (!contains_cpu(cand, n_cand, topo->p_cpus[i])) cand[n_cand++] = topo->p_cpus[i];
        for (int i = 0; i < topo->n_e && n_cand < POOL_MAX_CPUS; i++)
            if (!contains_cpu(cand, n_cand, topo->e_cpus[i])) cand[n_cand++] = topo->e_cpus[i];
        for (int i = 0; i < topo->n_all && n_cand < POOL_MAX_CPUS; i++)
            if (!contains_cpu(cand, n_cand, topo->all_cpus[i])) cand[n_cand++] = topo->all_cpus[i];
    }
    if (n_cand == 0) {
        cand[0] = 0;
        n_cand = 1;
    }
    int n;
    if (req_threads > 0) n = req_threads;
    else if (is_gpu) n = topo && topo->n_p > 0 ? (topo->n_p < default_cap ? topo->n_p : default_cap) : 1;
    else n = n_cand < default_cap ? n_cand : default_cap;
    if (n < 1) n = 1;
    if (n > max_out) n = max_out;
    for (int i = 0; i < n; i++) out[i] = cand[i % n_cand];
    return n;
}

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
    if (cpu < 0 || cpu >= CPU_SETSIZE) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
}

static void *worker_main(void *arg) {
    worker *w = arg;
    pool *p = w->p;
    if (p->pin && p->cpus) pin_cpu(p->cpus[w->index]);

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
    if (n_threads < 1) n_threads = 1;
    int *list = xmalloc((size_t)n_threads * sizeof *list);
    for (int i = 0; i < n_threads; i++) list[i] = first_cpu + i;
    pool *p = pool_create_cpus(list, n_threads, 1);
    free(list);
    return p;
}

pool *pool_create_cpus(const int *cpus, int n_threads, int pin) {
    if (n_threads < 1) n_threads = 1;
    pool *p = xcalloc(1, sizeof *p);
    p->n_threads = n_threads;
    p->pin = pin != 0;
    if (cpus) {
        p->cpus = xmalloc((size_t)n_threads * sizeof *p->cpus);
        memcpy(p->cpus, cpus, (size_t)n_threads * sizeof *p->cpus);
    } else if (p->pin) {
        p->cpus = xmalloc((size_t)n_threads * sizeof *p->cpus);
        for (int i = 0; i < n_threads; i++) p->cpus[i] = i;
    }
    p->workers = xcalloc((size_t)n_threads, sizeof *p->workers);
    if (p->pin && p->cpus) pin_cpu(p->cpus[0]);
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
    free(p->cpus);
    free(p);
}

int pool_threads(const pool *p) { return p->n_threads; }

const int *pool_cpus(const pool *p, int *n_out) {
    if (n_out) *n_out = p->cpus ? p->n_threads : 0;
    return p->cpus;
}

int pool_is_pinned(const pool *p) { return p->pin; }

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
