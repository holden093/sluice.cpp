#pragma once
#include <stddef.h>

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
} gov_reading;

typedef struct {
    size_t target, min_cache, max_cache;
    size_t pressure_limit, budget;
    double last_pressure, last_change;
    int shrinks, grows;
} governor;

void gov_init(governor *g, size_t target, size_t min_cache, size_t max_cache);

// Returns the cache budget to apply now, always between min_cache and max_cache.
size_t gov_update(governor *g, const gov_reading *r);

// Reads /proc for the system parts of a reading. Missing files read as no pressure.
void gov_read_system(gov_reading *r);
