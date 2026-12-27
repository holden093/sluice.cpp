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
    uint64_t psi_full_total; // its stall counter in microseconds since boot (0: not known, e.g. a scripted reading)
    size_t returning;      // bytes freed recently but not yet back in MemAvailable (see gov_returning)
    size_t cache;          // the expert cache's size now (with cg_limited: the room below counts it)
    int cg_limited;        // the process's cgroup has a limit (gov_apply_cgroup set it)
    size_t cg_room;        // with cg_limited: memory.max / memory.high minus memory.current, the smallest over the cgroup chain
} gov_reading;

typedef struct {
    size_t target, min_cache, max_cache;
    size_t pressure_limit, budget;
    double last_pressure, last_change;
    uint64_t stall_at_change; // the PSI stall counter at the last step, growth, or load-grace reading (0: not known)
    double stall_since;       // time of stall_at_change
    double load_grace_until;  // until this time after gov_set_start, PSI stalls alone do not shrink (low MemAvailable still does)
    double last_tick;      // the previous gov_update (0: none yet)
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

// The smallest cache the governor may shrink to: the model's minimum (one layer's experts per cache, what ec_set_slots allows) or the idle release floor
// (--idle-floor-mib), whichever is larger, never above max_cache.
size_t gov_min_cache(size_t model_min, size_t idle_floor, size_t max_cache);

// Starts the governor at `start` (between min_cache and max_cache) instead of at max_cache: it grows from there by its slow steps (GROW_FACTOR every GROW_INTERVAL, after
// RECOVER_AFTER without pressure) while the system is calm, and ignores PSI stalls alone during a short load grace window (low MemAvailable still shrinks at once).
// Used by the default governor of --tui and sluice-server (E5.5), so load-time allocation and stalls do not shrink the cache from its starting budget.
void gov_set_start(governor *g, size_t start, double now); // the wait before the first growth counts from `now`

// Hysteresis for the cache the governor applies (E5.5): the budget jitters by tens of MiB from tick to tick (process memory moves), and every change of the slot limit
// empties pieces and interrupts the read-ahead. Returns the budget to apply: `applied` (what is in force, 0: none yet) unless the budget is at least GOV_APPLY_STEP away
// from it or is one of the two limits (min_cache, max_cache).
#define GOV_APPLY_STEP ((size_t)128 << 20)
size_t gov_filter(size_t applied, size_t budget, size_t min_cache, size_t max_cache);

// Restarts the no-pressure wait (RECOVER_AFTER) before the next growth; shrinking on pressure is not delayed: after an idle release's regrow, and by gov_update itself after a gap between ticks.
void gov_restart_wait(governor *g, double now);

// What the caller holds outside the cache (the server's restore points) is to give back now, in bytes: what the target lacks for the smallest cache, and, under pressure with the cache
// already at its smallest before this shrink step, at least 1 (the caller frees whole things). 0: nothing. The cache is never taken below min_cache.
size_t gov_held_to_free(const gov_reading *r, size_t target, size_t min_cache, size_t budget, size_t budget_before, int shrank);
// Returns the cache budget to apply now, always between min_cache and max_cache.
size_t gov_update(governor *g, const gov_reading *r);

// Reads /proc for the system parts of a reading. Missing files read as no pressure.
// Test hook: SLUICE_TEST_GOV_SCRIPT=FILE (read once, at the first call; no effect when unset) replaces MemAvailable and PSI with scripted values: one line
// "SECONDS MEM_AVAILABLE_MIB PSI_PERCENT" per change, SECONDS since the first call; the last line not after the call's time applies, before the first line /proc is read.
void gov_read_system(gov_reading *r);

// The process's cgroup (v2) limits (E5.5 round 2): the memory the process may still take is the smallest of memory.max - memory.current and memory.high - memory.current over its own
// cgroup and every ancestor (\"max\" or a missing file: no limit). gov_cgroup_room returns it, SIZE_MAX when nothing limits the process; gov_cgroup_limit returns the smallest memory.max or memory.high
// of the chain (SIZE_MAX: none), what the default target is capped by. gov_read_system takes the smaller of this and MemAvailable. The files are read at every call (a few small reads).
// Test hook: SLUICE_TEST_CGROUP_ROOT=DIR and SLUICE_TEST_CGROUP_REL=/a/b (read once) look in DIR/a/b, DIR/a and DIR instead of /sys/fs/cgroup and /proc/self/cgroup.
size_t gov_cgroup_room(void);
int gov_cgroup_hidden(void); // 1 when the process's cgroup path leaves the cgroup namespace (its first component is "..") and the host's tree was not found: the own cgroup's limits are not used, one warning was printed; 0 when the limits are read (host, or the host tree found)
size_t gov_cgroup_limit(void);
// The most an explicit target may be: 75% of gov_cgroup_limit() (the rule of the default target; the 25% is for what the target does not count: the KV cache and activations
// that are not yet touched when the process is read, the GPU runtime's own memory, kernel memory), SIZE_MAX when no cgroup limit applies.
size_t gov_cgroup_target_cap(void);
void gov_apply_cgroup(gov_reading *r); // mem_available = the smaller of it and gov_cgroup_room() (gov_read_system calls it after the /proc readings, not on scripted ones)
