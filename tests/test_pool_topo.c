// Synthetic sysfs topology discovery, --cpus list parsing, pinning, and byte-identical pool execution.
#define _GNU_SOURCE
#include "pool.h"
#include "util.h"

#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void mkdirs(const char *path) {
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = 0;
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) die_errno("mkdir %s", tmp);
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) die_errno("mkdir %s", tmp);
}

static void write_file(const char *dir, const char *rel, const char *text) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", dir, rel);
    char parent[4096];
    snprintf(parent, sizeof parent, "%s", path);
    char *slash = strrchr(parent, '/');
    if (slash) { *slash = 0; mkdirs(parent); }
    FILE *f = fopen(path, "w");
    if (!f) die_errno("open %s", path);
    fputs(text, f);
    fclose(f);
}

static void assert_list(const char *name, const int *got, int n_got, const int *want, int n_want) {
    if (n_got != n_want) die("%s: got %d CPUs, want %d", name, n_got, n_want);
    for (int i = 0; i < n_got; i++) {
        if (got[i] != want[i]) die("%s[%d]: got CPU %d, want %d", name, i, got[i], want[i]);
    }
}

static void test_lunar_lake(const char *work) {
    char root[4096];
    snprintf(root, sizeof root, "%s/lnl", work);
    write_file(root, "devices/system/cpu/online", "0-7\n");
    write_file(root, "devices/cpu_core/cpus", "0-3\n");
    write_file(root, "devices/cpu_atom/cpus", "4-7\n");
    for (int i = 0; i < 8; i++) {
        char rel[256], txt[32];
        snprintf(rel, sizeof rel, "devices/system/cpu/cpu%d/topology/thread_siblings_list", i);
        snprintf(txt, sizeof txt, "%d\n", i);
        write_file(root, rel, txt);
    }
    pool_topo t;
    assert(pool_discover_cpus(root, &t) == 0);
    assert(t.is_hybrid == 1);
    const int wp[] = {0, 1, 2, 3}, we[] = {4, 5, 6, 7}, wa[] = {0, 1, 2, 3, 4, 5, 6, 7};
    assert_list("lnl p", t.p_cpus, t.n_p, wp, 4);
    assert_list("lnl e", t.e_cpus, t.n_e, we, 4);
    assert_list("lnl all", t.all_cpus, t.n_all, wa, 8);

    int sel[POOL_MAX_CPUS];
    int n_gpu = pool_default_cpus(&t, 1, -1, 4, sel, POOL_MAX_CPUS);
    assert_list("lnl gpu default", sel, n_gpu, wp, 4);
    int n_cpu = pool_default_cpus(&t, 0, -1, 8, sel, POOL_MAX_CPUS);
    assert_list("lnl cpu default", sel, n_cpu, wa, 8);

    char err[256];
    int n_all = pool_parse_cpulist_or_all("all", &t, sel, POOL_MAX_CPUS, err, sizeof err);
    assert_list("lnl --cpus all", sel, n_all, wa, 8);
    puts("lunar_lake: ok");
}

static void test_raptor_lake(const char *work) {
    char root[4096];
    snprintf(root, sizeof root, "%s/rpl", work);
    write_file(root, "devices/system/cpu/online", "0-27\n");
    write_file(root, "devices/cpu_core/cpus", "0-15\n");
    write_file(root, "devices/cpu_atom/cpus", "16-27\n");
    for (int i = 0; i < 16; i += 2) {
        char rel[256], txt[32];
        snprintf(txt, sizeof txt, "%d,%d\n", i, i + 1);
        snprintf(rel, sizeof rel, "devices/system/cpu/cpu%d/topology/thread_siblings_list", i);
        write_file(root, rel, txt);
        snprintf(rel, sizeof rel, "devices/system/cpu/cpu%d/topology/thread_siblings_list", i + 1);
        write_file(root, rel, txt);
    }
    for (int i = 16; i < 28; i++) {
        char rel[256], txt[32];
        snprintf(rel, sizeof rel, "devices/system/cpu/cpu%d/topology/thread_siblings_list", i);
        snprintf(txt, sizeof txt, "%d\n", i);
        write_file(root, rel, txt);
    }
    pool_topo t;
    assert(pool_discover_cpus(root, &t) == 0);
    assert(t.is_hybrid == 1);
    const int wp[] = {0, 2, 4, 6, 8, 10, 12, 14};
    const int we[] = {16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27};
    assert_list("rpl p", t.p_cpus, t.n_p, wp, 8);
    assert_list("rpl e", t.e_cpus, t.n_e, we, 12);
    assert(t.n_all == 20);

    int sel[POOL_MAX_CPUS];
    const int wgpu[] = {0, 2, 4, 6};
    assert_list("rpl gpu default", sel, pool_default_cpus(&t, 1, -1, 4, sel, POOL_MAX_CPUS), wgpu, 4);
    assert_list("rpl cpu default", sel, pool_default_cpus(&t, 0, -1, 8, sel, POOL_MAX_CPUS), wp, 8);
    puts("raptor_lake: ok");
}

static void test_offline_sibling(const char *work) {
    char root[4096];
    snprintf(root, sizeof root, "%s/off", work);
    write_file(root, "devices/system/cpu/online", "1-3\n");
    write_file(root, "devices/cpu_core/cpus", "0-3\n");
    write_file(root, "devices/system/cpu/cpu0/topology/thread_siblings_list", "0,1\n");
    write_file(root, "devices/system/cpu/cpu1/topology/thread_siblings_list", "0,1\n");
    write_file(root, "devices/system/cpu/cpu2/topology/thread_siblings_list", "2,3\n");
    write_file(root, "devices/system/cpu/cpu3/topology/thread_siblings_list", "2,3\n");
    pool_topo t;
    assert(pool_discover_cpus(root, &t) == 0);
    const int wp[] = {1, 2};
    assert_list("offline sibling", t.p_cpus, t.n_p, wp, 2);
    puts("offline_sibling: ok");
}

static void test_cpufreq_fallbacks(const char *work) {
    // Heterogeneous frequencies (no cpu_core/cpus)
    char root[4096];
    snprintf(root, sizeof root, "%s/freq_het", work);
    write_file(root, "devices/system/cpu/online", "0-5\n");
    const char *fhet[] = {"3000000\n", "4500000\n", "4500000\n", "3000000\n", "4500000\n", "3000000\n"};
    for (int i = 0; i < 6; i++) {
        char rel[256];
        snprintf(rel, sizeof rel, "devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        write_file(root, rel, fhet[i]);
    }
    pool_topo t;
    assert(pool_discover_cpus(root, &t) == 0);
    assert(t.is_hybrid == 1);
    const int wp[] = {1, 2, 4}, we[] = {0, 3, 5};
    assert_list("freq_het p", t.p_cpus, t.n_p, wp, 3);
    assert_list("freq_het e", t.e_cpus, t.n_e, we, 3);

    // Equal frequencies
    snprintf(root, sizeof root, "%s/freq_eq", work);
    write_file(root, "devices/system/cpu/online", "0-3\n");
    for (int i = 0; i < 4; i++) {
        char rel[256];
        snprintf(rel, sizeof rel, "devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        write_file(root, rel, "3800000\n");
    }
    assert(pool_discover_cpus(root, &t) == 0);
    assert(t.is_hybrid == 0);
    const int wall[] = {0, 1, 2, 3};
    assert_list("freq_eq p", t.p_cpus, t.n_p, wall, 4);
    assert(t.n_e == 0);

    // Missing frequencies
    snprintf(root, sizeof root, "%s/freq_none", work);
    write_file(root, "devices/system/cpu/online", "0-3\n");
    assert(pool_discover_cpus(root, &t) == 0);
    assert(t.is_hybrid == 0);
    assert_list("freq_none p", t.p_cpus, t.n_p, wall, 4);
    assert(t.n_e == 0);

    // Empty sysfs
    snprintf(root, sizeof root, "%s/empty", work);
    mkdirs(root);
    assert(pool_discover_cpus(root, &t) == -1);
    const int w0[] = {0};
    assert_list("empty fallback", t.p_cpus, t.n_p, w0, 1);
    assert_list("empty all", t.all_cpus, t.n_all, w0, 1);
    puts("cpufreq_fallbacks: ok");
}

static void test_parser(void) {
    int out[64];
    char err[256];
    const int w1[] = {0, 1, 2, 3, 6, 8, 9};
    assert_list("parse list", out, pool_parse_cpulist("0-3,6,8-9", out, 64, err, sizeof err), w1, 7);
    const int w2[] = {0, 1, 2};
    assert_list("parse dedup", out, pool_parse_cpulist(" 0-2,1 \n", out, 64, err, sizeof err), w2, 3);
    const int w3[] = {5};
    assert_list("parse single", out, pool_parse_cpulist("5", out, 64, err, sizeof err), w3, 1);

    char fmt[64];
    pool_format_cpulist(w1, 7, fmt, sizeof fmt);
    assert(strcmp(fmt, "0,1,2,3,6,8,9") == 0);

    // Overflow
    assert(pool_parse_cpulist("0-5", out, 4, err, sizeof err) == -1 && err[0]);

    const char *bad[] = {"", "   ", "-1", "1-", "0-1-2", "3-1", "0,,1", ",0", "0,", "abc", "0,foo", "99999", "0-2000"};
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
        err[0] = 0;
        if (pool_parse_cpulist(bad[i], out, 64, err, sizeof err) != -1 || !err[0])
            die("expected invalid CPU list '%s' to fail with message", bad[i]);
    }
    puts("parser: ok");
}

typedef struct {
    uint32_t out[256];
    int seen_cpu[8];
    atomic_int seen_mask;
} work_ctx;

static void work_fn(void *arg, int task, int thread) {
    work_ctx *c = arg;
    uint32_t x = (uint32_t)task * 2654435761u + 17u;
    for (int i = 0; i < 100; i++) x = x * 1664525u + 1013904223u;
    c->out[task] = x;
    if (thread < 8) {
        c->seen_cpu[thread] = sched_getcpu();
        atomic_fetch_or(&c->seen_mask, 1 << thread);
    }
}

static void test_pool_exec_and_pin(void) {
    cpu_set_t orig;
    CPU_ZERO(&orig);
    assert(pthread_getaffinity_np(pthread_self(), sizeof orig, &orig) == 0);
    int online[64], n_online = 0;
    for (int c = 0; c < CPU_SETSIZE && n_online < 4; c++) {
        if (CPU_ISSET(c, &orig)) online[n_online++] = c;
    }
    assert(n_online >= 1);

    work_ctx ref;
    memset(&ref, 0, sizeof ref);
    pool *p1 = pool_create_cpus(online, 1, 0);
    assert(pool_is_pinned(p1) == 0);
    pool_run(p1, work_fn, &ref, 256);
    pool_destroy(p1);

    int counts[] = {1, 2, 4};
    for (int ci = 0; ci < 3; ci++) {
        int nt = counts[ci];
        if (nt > n_online) continue;
        for (int pin = 0; pin <= 1; pin++) {
            assert(pthread_setaffinity_np(pthread_self(), sizeof orig, &orig) == 0);
            work_ctx got;
            memset(&got, 0, sizeof got);
            pool *p = pool_create_cpus(online, nt, pin);
            assert(pool_threads(p) == nt);
            assert(pool_is_pinned(p) == pin);
            int nc = 0;
            const int *pc = pool_cpus(p, &nc);
            assert_list("pool_cpus", pc, nc, online, nt);
            pool_run(p, work_fn, &got, 256);
            if (memcmp(ref.out, got.out, sizeof ref.out) != 0)
                die("pool output mismatch for nt=%d pin=%d", nt, pin);
            if (pin) {
                cpu_set_t cur;
                CPU_ZERO(&cur);
                assert(pthread_getaffinity_np(pthread_self(), sizeof cur, &cur) == 0);
                assert(CPU_ISSET(online[0], &cur));
                assert(CPU_COUNT(&cur) == 1);
            } else {
                cpu_set_t cur;
                CPU_ZERO(&cur);
                assert(pthread_getaffinity_np(pthread_self(), sizeof cur, &cur) == 0);
                assert(CPU_EQUAL(&cur, &orig));
            }
            pool_destroy(p);
        }
    }
    assert(pthread_setaffinity_np(pthread_self(), sizeof orig, &orig) == 0);
    puts("pool_exec_and_pin: ok");
}

int main(int argc, char **argv) {
    const char *work = argc > 1 ? argv[1] : "pool_topo_work";
    mkdirs(work);
    test_lunar_lake(work);
    test_raptor_lake(work);
    test_offline_sibling(work);
    test_cpufreq_fallbacks(work);
    test_parser();
    test_pool_exec_and_pin();
    puts("PASS");
    return 0;
}
