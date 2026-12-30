// The memory governor in a running program: see mem_gov.h.
#define _GNU_SOURCE
#include "mem_gov.h"
#include "profile.h"
#include "util.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int mem_gov_log(void) {
    static int on = -1;
    if (on < 0) on = getenv("SLUICE_GOV_LOG") != NULL;
    return on;
}

int mem_gov_idle_log(void) {
    static int on = -1;
    if (on < 0) on = getenv("SLUICE_TEST_IDLE_LOG") != NULL;
    return on;
}

static size_t process_rss(void) {
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) die_errno("open /proc/self/statm");
    unsigned long long total, resident;
    if (fscanf(f, "%llu %llu", &total, &resident) != 2) die("cannot parse /proc/self/statm");
    fclose(f);
    return (size_t)resident * 4096;
}

// test hook SLUICE_TEST_GOV_OUTSIDE_FILE=FILE: the process memory outside the cache and outside what the caller holds is the number of bytes in FILE (read at every reading), in
// place of the process's RSS. A test then sets the room for the cache exactly.
static int outside_scripted(size_t *out) {
    static const char *path = NULL;
    static int set = -1;
    if (set < 0) { path = getenv("SLUICE_TEST_GOV_OUTSIDE_FILE"); set = path && *path; }
    if (!set) return 0;
    FILE *f = fopen(path, "r");
    unsigned long long v = 0;
    const int ok = f && fscanf(f, "%llu", &v) == 1;
    if (f) fclose(f);
    if (ok) *out = (size_t)v;
    return ok;
}

// What the governor would allow the cache now (it reads the process and the system and updates its state; it sets nothing). rss_p and live_p: the reading.
static size_t budget_now(mem_gov *t, double now, size_t extra_non_cache, size_t *rss_p, size_t *live_p) {
    gov_reading r = {.now = now};
    const size_t rss = process_rss(), cache = model_cache_resident(t->m);
    // Cache pieces outside RSS (the round-7 malloc_shared pieces; none now: locked anonymous pieces are in RSS, like the
    // host build's) are added to it, and their frees count as returning.
    size_t live_bytes;
    uint64_t freed_bytes;
    model_cache_outside_rss(t->m, &live_bytes, &freed_bytes);
    static int jitter_mib = -1; // test hook SLUICE_TEST_GOV_JITTER_MIB=N (read once): the process memory moves by up to N MiB from reading to reading, as it does with the KV and the activations
    if (jitter_mib < 0) jitter_mib = getenv("SLUICE_TEST_GOV_JITTER_MIB") ? atoi(getenv("SLUICE_TEST_GOV_JITTER_MIB")) : 0;
    static unsigned n_read;
    // the process memory outside the cache, with what the caller holds (the server's restore points) counted at its own bytes
    const size_t held = t->held_bytes ? t->held_bytes(t->ctx) : 0;
    size_t outside = gov_non_cache(rss, live_bytes, cache);
    outside = outside > held ? outside - held : 0;
    outside_scripted(&outside);
    r.non_cache = outside + held + extra_non_cache + (jitter_mib ? (size_t)((n_read++ * 37u) % (unsigned)jitter_mib) << 20 : 0);
    r.returning = gov_returning(&t->ret, now, freed_bytes);
    r.cache = cache;
    gov_read_system(&r);
    const size_t budget = gov_update(&t->g, &r);
    t->reading = r;
    *rss_p = rss;
    *live_p = live_bytes;
    return budget;
}

static void tick(mem_gov *t, double now) {
    t->last = now;
    t->ticks++;
    size_t rss, live_bytes;
    const size_t before_budget = t->g.budget, before_applied = t->applied;
    const int before_shrinks = t->g.shrinks;
    const size_t budget = budget_now(t, now, 0, &rss, &live_bytes);
    t->applied = gov_filter(t->applied, budget, t->min_cache, t->max_cache);
    model_set_cache_budget(t->m, t->applied);
    if (t->free_held) { // the cache cannot give what is needed: what the caller holds goes, before the cache would go below its minimum
        const size_t need = gov_held_to_free(&t->reading, t->g.target, t->min_cache, budget, before_budget, t->g.shrinks > before_shrinks);
        if (need) t->free_held(t->ctx, need);
    }
    if (mem_gov_log()) { // one line per tick (at most every 0.25 s), wall-clock stamped, for pressure runs
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        fprintf(stderr, "gov t=%ld.%03ld process_mib=%zu budget_mib=%zu shrinks=%d returning_mib=%zu avail_mib=%zu psi=%.2f\n", (long)ts.tv_sec,
                ts.tv_nsec / 1000000, (rss + live_bytes) >> 20, budget >> 20, t->g.shrinks, t->reading.returning >> 20,
                t->reading.mem_available == SIZE_MAX ? (size_t)0 : t->reading.mem_available >> 20, t->reading.psi_full_avg10);
    }
    if (budget < t->min_budget) t->min_budget = budget;
    if (rss + live_bytes > t->max_rss) t->max_rss = rss + live_bytes;
    t->tick_s += now_sec() - now;
    if (t->after_tick) t->after_tick(t->ctx, before_applied);
}

void mem_gov_tick(void *arg) {
    mem_gov *t = arg;
    if (model_cache_released(t->m)) return; // idle release: the governor does not grow (or shrink) a cache that is given back
    const double now = now_sec();
    t->calls++;
    if (now - t->last < 0.25) {
        t->call_s += now_sec() - now;
        return;
    }
    tick(t, now);
}

void mem_gov_tick_now(mem_gov *t) {
    if (model_cache_released(t->m)) return;
    t->calls++;
    tick(t, now_sec());
}

double mem_gov_auto_target(int gpu, int cache_given) {
#ifdef SLUICE_SYCL
    if (!gpu || cache_given) return 0;
    FILE *f = fopen("/proc/meminfo", "r");
    unsigned long long kb = 0;
    char line[256];
    while (f && fgets(line, sizeof line, f))
        if (sscanf(line, "MemTotal: %llu", &kb) == 1) break;
    if (f) fclose(f);
    double total = (double)kb / (1 << 20);
    const size_t cg = gov_cgroup_limit(); // a memory.max of the process's cgroup (a systemd scope) is the memory it has
    if (cg != SIZE_MAX && (double)cg / (1 << 30) < total) total = (double)cg / (1 << 30);
    const double gib = total * 0.75;
    return kb ? (gib < 24 ? gib : 24) : 0;
#else
    (void)gpu; (void)cache_given;
    return 0;
#endif
}

double mem_gov_cap_target(double gib) {
    const size_t cap = gov_cgroup_target_cap();
    if (cap != SIZE_MAX && gib * (double)(1 << 30) > (double)cap) {
        fprintf(stderr, "warning: --mem-target-gib %g is above 75%% of this cgroup's memory limit (%.1f GiB of %.1f GiB): using %.1f GiB\n", gib, (double)cap / (1 << 30),
                (double)gov_cgroup_limit() / (1 << 30), (double)cap / (1 << 30));
        gib = (double)cap / (1 << 30);
    }
    return gib;
}

void mem_gov_start(mem_gov *t, model *m, double target_gib, size_t idle_floor, size_t start_bytes) {
    t->m = m;
    size_t min_cache, max_cache;
    model_cache_limits(m, &min_cache, &max_cache);
    // never below the idle release's floor (--idle-floor-mib): the cache the user asked to keep is not shrunk by the governor either
    gov_init(&t->g, (size_t)(target_gib * (double)(1 << 30)), gov_min_cache(min_cache, idle_floor, max_cache), max_cache);
    if (mem_gov_log()) fprintf(stderr, "gov target_mib=%zu min_mib=%zu max_mib=%zu\n", (size_t)(target_gib * 1024), t->g.min_cache >> 20, max_cache >> 20);
    if (start_bytes) gov_set_start(&t->g, start_bytes, now_sec());
    t->min_budget = max_cache;
    t->min_cache = gov_min_cache(min_cache, idle_floor, max_cache);
    t->max_cache = max_cache;
    mem_gov_tick(t);
    model_set_tick(m, mem_gov_tick, t);
}

size_t mem_gov_regrow_cap(mem_gov *t) {
    size_t rss, live;
    // test only: another process took this much while the session was idle (the governor's reading of the process memory grows by it, so its own room rule
    // gives the budget)
    static int extra_mib = -2; // read once
    if (extra_mib == -2) extra_mib = getenv("SLUICE_TEST_GOV_EXTRA_MIB") ? atoi(getenv("SLUICE_TEST_GOV_EXTRA_MIB")) : 0;
    return budget_now(t, now_sec(), (size_t)extra_mib << 20, &rss, &live);
}

void mem_gov_regrow_done(mem_gov *t) {
    const double now = now_sec();
    gov_restart_wait(&t->g, now);
    if (now < t->g.load_grace_until) { // snapshot the post-regrow stall counter so a decaying avg10 tail from load does not shrink the first request after the grace window
        gov_reading r = {.now = now};
        gov_read_system(&r);
        if (r.psi_full_total) {
            t->g.stall_at_change = r.psi_full_total;
            t->g.stall_since = now;
        }
    }
    if (mem_gov_idle_log()) fprintf(stderr, "idle: the governor's no-pressure wait restarted (last pressure %.0f s ago)\n", now - t->g.last_pressure);
}

int mem_preload_start(model *m, int gpu, int preload_hot) {
#ifndef SLUICE_SYCL
    (void)m; (void)gpu; (void)preload_hot; // the GPU build's cache pieces are resident at once; a host cache would read the list at start for nothing
    return 0;
#else
    if (!gpu || preload_hot == 0) return 0;
    char path[4096], err[256], name[128];
    const char *test = getenv("SLUICE_TEST_HOTLIST");
    if (test && *test) snprintf(path, sizeof path, "%s", test);
    else if (model_has_hot_list(m)) {
        model_preload_start(m);
        if (getenv("SLUICE_TEST_PRELOAD_SYNC")) {
            model_regrow_cache(m);
            while (model_preload_step(m, 24)) {}
            return 0;
        }
        return 1;
    } else {
        snprintf(name, sizeof name, "%s.hotlist", model_arch_name(m));
        if (profile_find_file(name, path, sizeof path)) {
            if (preload_hot == 1) fprintf(stderr, "warning: --preload-hot: no hot list %s next to the profiles\n", name);
            return 0;
        }
    }
    if (model_hot_list_load(m, path, err, sizeof err)) {
        fprintf(stderr, "warning: hot list ignored: %s\n", err);
        return 0;
    }
    model_preload_start(m);
    if (getenv("SLUICE_TEST_PRELOAD_SYNC")) {
        model_regrow_cache(m); // the cache at its size first (the start small's growth), then the whole list
        while (model_preload_step(m, 24)) {}
        return 0;
    }
    return 1;
#endif
}
