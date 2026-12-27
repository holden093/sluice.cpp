#pragma once
// Opens a model for serving with the same layers as the command line (docs/dev/model.md, "The engine entry"): the config file, the n-gram table, the model's profile and a
// preset, then the flags; the tokenizer with the profile's render and stop tokens; the model. main.c and the engine adapter (bridge/engine_real.c) share these functions, so the
// two cannot resolve a setting differently.
#include "gguf.h"
#include "lora.h"
#include "model.h"
#include "pool.h"
#include "profile.h"
#include "tokenizer.h"

#define GPU_DEFAULT_THREADS 4 // E5.10: when the GPU backend decodes the pool is cpu0-3, the 4 P-cores (E5.8: as fast as 8 threads, the E-cores stay free); the pool pins worker i to cpu i
#define CPU_DEFAULT_THREADS 8 // --cpu: all 8 cores (4 P + 4 E)
#define IDLE_RELEASE_DEFAULT_S 300 // seconds without input (the server: without a request) before the expert cache is given back; the first turn after is cold: the regrow, then SSD reads
#define RESTORE_POINTS_MIB_DEFAULT 512 // the bytes budget of the restore points of a serving engine (docs/runbook/memory.md, "Restore points")

// The machine keys of the config file that a flag can also give: -c, -b, -t, --cpu/--gpu, --ngram-table. mgiven has the CK_ bit of every one that a flag gave (those win).
typedef struct {
    int n_ctx, n_ubatch, n_threads, gpu;
    const char *ngram_table;
    uint64_t mgiven;
    int restore_points_mib; // the bytes budget of the engine's restore points (config key restore_points_mib, default RESTORE_POINTS_MIB_DEFAULT); only the serving engine uses it
    const char *cpus;       // --cpus or config key `cpus` (NULL: discovered defaults)
    const char *draft_model;
} engine_machine;
void engine_apply_machine_keys(engine_machine *m, const cfgvals *cv);

// Resolves the CPU list and thread count from cpus_spec (--cpus / config `cpus`), is_gpu, and req_threads (-t / config `threads`, <= 0 for default).
// Returns 0 on success, or -1 with an error message in err.
int engine_resolve_cpus(const char *cpus_spec, int is_gpu, int req_threads, int *out_cpus, int max_out, int *out_n_threads, char *err, size_t errsz);

// The model's GGUF with its n-gram table: `first` (gguf_open_first of `path`) says which model this is; it is closed here. *ngram_table is the table file of a flag or of the config
// (NULL for none); table_given is nonzero when a FLAG gave it (a model without an n-gram table is then an error, else the line is ignored with a note and *ngram_table is cleared).
// Prints "sluice: n-gram table FILE" and the warning for a table that is not a supported one. Dies on a file that cannot be opened (as the command line does).
gguf *engine_open_gguf(gguf *first, const char *path, const char **ngram_table, int table_given);

// The tokenizer of g with the control tokens that the profile wants shown (render_tokens) and its stop tokens.
tokenizer *engine_tokenizer_new(const gguf *g, const settings *st);

typedef struct {
    const char *model;        // the model file; NULL: the config file's `model`
    const char *config_path;  // NULL: the default config file (docs/runbook/settings.md)
    int no_config;            // the tests: the user's config never reaches them
    const char *ngram_table;  // --ngram-table
    const char *const *lora_args; // repeatable --lora PATH[:SCALE] (CLI overrides config key `lora`)
    int n_lora_args;
    const char *draft_model;  // --draft-model
    const char *preset;       // -P
    unsigned given;           // bits of PK_TEMP .. PK_THINK: the flags given, with their values in flag[]
    double flag[PK_N_NUM];
    int n_ctx, n_ubatch, n_threads; // 0: the command line's defaults (32768, 2048, CPU_DEFAULT_THREADS or GPU_DEFAULT_THREADS)
    const char *cpus;               // --cpus LIST|all
    int no_pin;                     // --no-pin
    int gpu;                  // decode on the GPU where the build has one (the command line's default); 0 is --cpu
    int device_from_config;   // no --cpu/--gpu was given: the config key `device` decides, else the GPU (gpu is then ignored)
    int restore_points_mib;   // the budget of the restore points in MiB; 0: not given (the config key restore_points_mib, else RESTORE_POINTS_MIB_DEFAULT); -1: given as 0 (no points)
    // The memory governor, idle release, start small and preload of a serving engine, the flags and config keys of the same names as the command line's. gov_given has the CK_ bit of
    // every one that a flag gave; the others come from the config file, else the default.
    unsigned gov_given;
    double mem_target_gib; // --mem-target-gib: 0 off
    double idle_release;   // --idle-release seconds: 0 never
    int idle_floor_mib, grow_bg, preload_hot;
    int interactive;       // a program that waits for requests (the server): the governor's default target applies, and the idle release, start small and preload
    // Activation steering (src/steer.h): steer_given holds STEER_GIVEN_* bits for flags that override config keys.
    unsigned steer_given;
    const char *steer_path, *steer_mode, *steer_layers;
    float steer_scale;
} engine_open_opts;

typedef struct {
    gguf *g;
    settings st;
    tokenizer *tk;
    model *m;
    profile *cfg_file;
    cfgvals cv;
    char *model_copy;
    int n_ctx, n_ubatch, n_threads, gpu, draft_max;
    int cpu_list[POOL_MAX_CPUS];
    int n_cpus;
    int no_pin;
    int restore_points_mib;   // as resolved: the flag, else the config key, else the default; 0 means no restore points
    // Without the memory governor the expert cache and the restore points share the configured cache size: the cache is loaded with cache_mib - restore_points_mib. With it the cache's
    // most is the target and the governor counts the points in the process memory.
    size_t cache_request_bytes;      // what the model was asked for: the configured size minus restore_points_mib (0 when that is not positive)
    size_t cache_bytes;              // what the pools hold: at least one layer's experts each, so it can be above the request
    size_t restore_points_bytes;     // the budget of the points: restore_points_mib, or what cache_bytes leaves of the configured size when that is less
    const char *preset;       // the preset in force, or NULL
    // as resolved (all 0 for a program that is not interactive, except an explicit target): the governor's target in GiB (0: the cache is fixed), where its budget starts (0: the most),
    // the idle release's seconds (0: never) and floor, and the preload's setting (-1: on when the model has a hot list)
    double mem_target_gib, idle_release;
    size_t gov_start_bytes, idle_floor_bytes;
    int preload_hot;
    float steer_scale; // resolved default steering scale (0.0f when off)
} engine_open_result;

// 0, or -1 with the reason in err (a config or profile error, an unknown preset, a draft limit). A file that cannot be read is fatal, as on the command line.
int engine_open(const engine_open_opts *o, engine_open_result *r, char *err, size_t errsz);
void engine_open_close(engine_open_result *r);
