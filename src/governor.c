#include "governor.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define PSI_HIGH 5.0                       // percent of time all tasks stalled on memory
#define AVAILABLE_LOW ((size_t)1536 << 20) // leave the desktop this much
#define SHRINK_INTERVAL 2.0                // seconds between pressure steps
#define RECOVER_AFTER 30.0                 // seconds without pressure before growing
#define GROW_INTERVAL 5.0
#define SHRINK_FACTOR 0.8
#define GROW_FACTOR 1.05
#define RETURN_WINDOW 15.0                 // seconds freed memory is assumed to be returning

void gov_init(governor *g, size_t target, size_t min_cache, size_t max_cache) {
    memset(g, 0, sizeof *g);
    g->target = target;
    g->min_cache = min_cache;
    g->max_cache = max_cache;
    g->pressure_limit = max_cache;
    g->budget = max_cache;
    g->last_pressure = -1e30;
    g->last_change = -1e30;
}

size_t gov_non_cache(size_t rss, size_t piece_bytes, size_t cache) {
    const size_t process = rss + piece_bytes;
    return process > cache ? process - cache : 0;
}

size_t gov_returning(gov_return *w, double now, uint64_t freed_total) {
    if (!w->started) {
        w->started = 1;
        w->seen = freed_total;
        return 0;
    }
    if (freed_total > w->seen) {
        w->bytes += (size_t)(freed_total - w->seen);
        w->since = now;
        w->seen = freed_total;
    }
    if (w->bytes && now - w->since >= RETURN_WINDOW) w->bytes = 0;
    return w->bytes;
}

size_t gov_update(governor *g, const gov_reading *r) {
    // While freed memory is on its way back after a pressure step, MemAvailable undercounts and PSI reflects the old
    // state: inside that episode (RETURN_WINDOW since the last pressure) only the available-plus-returning test applies.
    // Outside an episode returning is ignored, so frees from the target path cannot hide pressure from outside (the
    // round-7 memhog run: they delayed the first step by 10-18 s). Returning bytes never count as process memory.
    const int episode = r->returning > 0 && r->now - g->last_pressure < RETURN_WINDOW;
    const int pressure = episode ? r->mem_available + r->returning < AVAILABLE_LOW
                                 : r->psi_full_avg10 >= PSI_HIGH || r->mem_available < AVAILABLE_LOW;
    if (pressure) {
        if (r->now - g->last_change >= SHRINK_INTERVAL) {
            // Step down from what is really in use, so an already-low limit keeps falling.
            const size_t from = g->budget < g->pressure_limit ? g->budget : g->pressure_limit;
            g->pressure_limit = (size_t)((double)from * SHRINK_FACTOR);
            g->last_change = r->now;
            g->shrinks++;
        }
        g->last_pressure = r->now;
    } else if (g->pressure_limit < g->max_cache && r->now - g->last_pressure >= RECOVER_AFTER && r->now - g->last_change >= GROW_INTERVAL) {
        const double grown = (double)g->pressure_limit * GROW_FACTOR;
        g->pressure_limit = grown > (double)g->max_cache ? g->max_cache : (size_t)grown;
        g->last_change = r->now;
        g->grows++;
    }
    if (g->pressure_limit < g->min_cache) g->pressure_limit = g->min_cache;

    const size_t room = g->target > r->non_cache ? g->target - r->non_cache : 0;
    size_t budget = room < g->pressure_limit ? room : g->pressure_limit;
    if (budget < g->min_cache) budget = g->min_cache;
    if (budget > g->max_cache) budget = g->max_cache;
    g->budget = budget;
    return budget;
}

void gov_read_system(gov_reading *r) {
    r->psi_full_avg10 = 0;
    r->mem_available = SIZE_MAX;
    FILE *f = fopen("/proc/pressure/memory", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof line, f)) {
            double v;
            if (sscanf(line, "full avg10=%lf", &v) == 1) r->psi_full_avg10 = v;
        }
        fclose(f);
    }
    f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof line, f)) {
            unsigned long long kb;
            if (sscanf(line, "MemAvailable: %llu", &kb) == 1) { r->mem_available = (size_t)kb << 10; break; }
        }
        fclose(f);
    }
}
