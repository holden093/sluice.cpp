// Transparent local sluice-server auto-start and clean teardown for sluice-agent.
#ifndef SLUICE_AGENT_AUTOSTART_H
#define SLUICE_AGENT_AUTOSTART_H

#include <signal.h>
#include <stddef.h>
#include <sys/types.h>

#include "endpoint.h"

// Engine and config.json flags that sluice-agent forwards to an auto-started sluice-server.
// Server listen flags (--host, --port, --unix, --api-key-file, --allow-open-bind, --queue)
// are intentionally excluded.
typedef struct {
    const char *config_path;
    int no_config;
    const char *model;
    int model_explicit;
    const char *ctx_size;
    const char *batch_size;
    const char *threads;
    const char *cpus;
    int no_pin;
    int cpu;
    int gpu;
    const char *cache_mib;
    const char *draft_max;
    const char *draft_model;
    const char *ngram_table;
    const char *preset;
    const char *default_preset;  // forwarded as -P when spawning if `preset` is NULL; does not bypass Case 2 reuse
    const char *temp;
    const char *top_p;
    const char *top_k;
    const char *min_p;
    const char *presence_penalty;
    const char *think;
    const char *effort;
    const char **lora;
    size_t n_lora;
    const char *steer;
    const char *steer_scale;
    const char *steer_mode;
    const char *steer_layers;
    const char *mem_target_gib;
    const char *idle_release;
    const char *idle_floor_mib;
    const char *grow_background;
    const char *preload_hot;
    const char *restore_points_mib;
} agent_engine_flags;

typedef struct {
    int active;        // 1 iff this process spawned the server and owns stopping it
    pid_t pid;
    pid_t pgid;
    char sock_path[108];
    char log_path[512];
    endpoint ep;
} agent_server;

// Returns 1 if any config/model/engine override flag is set in `f`.
int agent_engine_flags_any(const agent_engine_flags *f);

// Frees dynamic storage owned by `f` (e.g. repeatable --lora array).
void agent_engine_flags_free(agent_engine_flags *f);

// Resolves `as->ep` to either:
//   1. Explicit `url` (never spawns or stops).
//   2. Running default `$XDG_RUNTIME_DIR/sluice/server.sock` when no engine flags are set
//      and GET /health returns HTTP 200 (never stops on exit).
//   3. A newly spawned private `sluice-server --unix <session-sock>` with forwarded engine flags.
// Returns 0 on success, -1 on error (`err` populated), or -2 if cancelled during startup.
int agent_server_ensure(agent_server *as, const char *url, const agent_engine_flags *flags,
                        const volatile sig_atomic_t *interrupted, char *err, size_t errn);

// Stops an auto-started server (SIGTERM to process group, wait 3s, SIGKILL fallback) and removes
// its session socket and log file. Idempotent and safe to call on every exit path.
void agent_server_stop(agent_server *as);

// Async-signal-safe teardown hook for term_set_fatal_hook(): sends SIGTERM to the auto-started
// server process group and unlinks its private session socket.
void agent_server_fatal_kill(void);

#endif
