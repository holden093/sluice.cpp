#pragma once
#include <stddef.h>
#include <stdint.h>

// Decides the expert cache budget from the memory target and system pressure.
// Pure logic: the caller supplies the readings, so tests can drive it.
//
// Everything else in the process has priority, so as KV grows the cache gives way.
// Under system pressure the cache shrinks quickly, and recovers slowly once it ends.

typedef struct {
    double now;            // seconds
    size_t non_cache;      // process memory outside the cache
    size_t mem_available;  // MemAvailable
    double psi_full_avg10; // /proc/pressure/memory, percent
    size_t returning;      // bytes freed recently but not yet back in MemAvailable (see gov_returning)
} gov_reading;

typedef struct {
    size_t target, min_cache, max_cache;
    size_t pressure_limit, budget;
    double last_pressure, last_change;
    int shrinks, grows;
} governor;

// Process memory outside the cache: RSS plus memory the process holds outside RSS, minus the cache. The host build
// has none, and neither has the SYCL build since round 8 (its cache pieces are locked anonymous memory, counted in
// RSS, so piece_bytes is 0); round 7's malloc_shared pieces were GEM mappings that RSS does not show.
size_t gov_non_cache(size_t rss, size_t piece_bytes, size_t cache);

// Memory the process freed that the system returns only later (round 7's malloc_shared pieces: about 11 s after
// sycl::free on the host, cause unestablished; locked pieces are unmapped and return at once, so this stays 0). Tracks the cumulative freed bytes; what was freed counts as returning for RETURN_WINDOW
// seconds after the last free. The first call only records the total, so earlier frees do not count.
typedef struct { uint64_t seen; size_t bytes; double since; int started; } gov_return;
size_t gov_returning(gov_return *w, double now, uint64_t freed_total);

void gov_init(governor *g, size_t target, size_t min_cache, size_t max_cache);

// Returns the cache budget to apply now, always between min_cache and max_cache.
size_t gov_update(governor *g, const gov_reading *r);

// Reads /proc for the system parts of a reading. Missing files read as no pressure.
void gov_read_system(gov_reading *r);
