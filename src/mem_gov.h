#pragma once
#include "governor.h"
#include "model.h"

#include <stddef.h>

// The memory governor in a running program: the readings, the tick between the layers of a forward, the regrow cap after an idle release, the default target and the hot-list
// preload's setup. The command line (main.c) and the server's engine (bridge/engine_real.c) run these very functions; the decisions are governor.c's (docs/dev/model.md).
// Everything here touches the model: call it on the thread that decodes.

typedef struct mem_gov {
    governor g;
    model *m;
    double last;
    size_t applied, min_cache, max_cache; // the budget in force (gov_filter), and the limits
    size_t min_budget, max_rss; // max_rss: peak process memory, RSS plus cache pieces
    gov_return ret;
    unsigned long calls, ticks; // calls of mem_gov_tick, and the ones that read the system (at most every 0.25 s)
    double tick_s;              // time spent in those
    double call_s;              // time spent in the calls that returned at once (not 0.25 s since the last reading)
    gov_reading reading;        // the last one
    // What the caller holds outside the cache that the governor may take back (the server's restore points). All NULL for the command line.
    size_t (*held_bytes)(void *ctx);                    // the bytes held now
    void (*free_held)(void *ctx, size_t need);          // give back at least `need` bytes, as far as there is anything to give
    void (*after_tick)(void *ctx, size_t before);       // after a tick that read the system: `before` is the applied budget before it (the server publishes its status)
    void *ctx;
} mem_gov;

int mem_gov_log(void); // SLUICE_GOV_LOG
int mem_gov_idle_log(void); // SLUICE_TEST_IDLE_LOG
// The default target in GiB of a session that waits for its input (--tui, -i, the server): min(24 GiB, 75 % of RAM or of the cgroup's limit), in the SYCL build on the GPU when no
// cache size was chosen; else 0 (no governor).
double mem_gov_auto_target(int gpu, int cache_given);
// An explicit target stays inside the cgroup it runs in: 75 % of its limit, with one warning line.
double mem_gov_cap_target(double gib);
// Starts the governor on a loaded model: the limits, the start size (0: the most), the first tick, and the tick between layers. idle_floor in bytes. The hooks above are set before.
void mem_gov_start(mem_gov *t, model *m, double target_gib, size_t idle_floor, size_t start_bytes);
void mem_gov_tick(void *t);   // model_set_tick's: at most one reading every 0.25 s; nothing while the cache is released
void mem_gov_tick_now(mem_gov *t); // the same without the wait (the server: at the start and the end of a turn)
// What the governor would allow the cache at a regrow (it reads and updates its state; it sets nothing), and what to tell it when the regrow is complete.
size_t mem_gov_regrow_cap(mem_gov *t);
void mem_gov_regrow_done(mem_gov *t);
// The hot-list preload (E5.6): loads profiles/<arch>.hotlist and arms it. 1: model_preload_step is to be called while the program waits for input; 0: nothing to do.
int mem_preload_start(model *m, int gpu, int preload_hot);
