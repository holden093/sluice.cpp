#pragma once
// Opens a model for serving with the same layers as the command line (docs/dev/model.md, "The engine entry"): config.json (server defaults, model settings, presets),
// the n-gram table, the model's profile and a preset, then the flags; the tokenizer with the profile's render and stop tokens; the model.
// main.c and the engine adapter (bridge/engine_real.c) share these functions, so the two cannot resolve a setting differently.
#include "catalog.h"
#include "gguf.h"
#include "lora.h"
#include "mmproj.h"
#include "model.h"
#include "pool.h"
#include "profile.h"
#include "tokenizer.h"

#define GPU_DEFAULT_THREADS 4 // E5.10: when the GPU backend decodes the pool is cpu0-3, the 4 P-cores (E5.8: as fast as 8 threads, the E-cores stay free); the pool pins worker i to cpu i
#define CPU_DEFAULT_THREADS 8 // --cpu: all 8 cores (4 P + 4 E)
#define IDLE_RELEASE_DEFAULT_S 300 // seconds without input (the server: without a request) before the expert cache is given back; the first turn after is cold: the regrow, then SSD reads
#define RESTORE_POINTS_MIB_DEFAULT 512 // the bytes budget of the restore points of a serving engine (docs/runbook/memory.md, "Restore points")

// The machine keys of the legacy INI config file that a flag can also give: -c, -b, -t, --cpu/--gpu, --ngram-table. mgiven has the CK_ bit of every one that a flag gave (those win).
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
    const char *model;        // model file path or catalog name; NULL: config.json's default_model
    const char *config_path;  // NULL: default config.json lookup (dl_config_resolve_path)
    int no_config;            // tests: skip loading config.json
    const char *ngram_table;  // --ngram-table
    const char *mmproj_path;  // --mmproj
    const char *vision_device; // --vision-device (auto|npu|cpu)
    const char *vision_cache_dir; // --vision-cache-dir
    const char *const *lora_args; // repeatable --lora PATH[:SCALE] (CLI overrides config.json settings.lora)
    int n_lora_args;
    const char *draft_model;  // --draft-model
    const char *preset;       // -P / --preset
    unsigned given;           // bits of PK_TEMP .. PK_THINK: the flags given, with their values in flag[]
    double flag[PK_N_NUM];
    const char *effort;       // --effort LEVEL
    int effort_given;
    int n_ctx, n_ubatch, n_threads; // 0: defaults (32768, 2048, CPU_DEFAULT_THREADS or GPU_DEFAULT_THREADS)
    const char *cpus;               // --cpus LIST|all
    int no_pin;                     // --no-pin
    int no_pin_given;               // --no-pin was explicitly passed on CLI
    int gpu;                  // decode on the GPU where the build has one (default); 0 is --cpu
    int device_from_config;   // no --cpu/--gpu was given: config.json decides, else GPU
    int restore_points_mib;   // budget in MiB; 0: not given (config.json, else RESTORE_POINTS_MIB_DEFAULT); -1: given as 0 (no points)
    // The memory governor, idle release, start small and preload of a serving engine. gov_given has the CK_ bit of every one that a flag gave.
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
    mmproj *mmproj;
    dl_catalog cat;
    int has_cat;
    const dl_entry *cat_entry; // points into cat.items (NULL if no catalog entry matched)
    char *model_copy;
    char *table_copy;
    char *mmproj_copy;
    int n_ctx, n_ubatch, n_threads, gpu, draft_max;
    int cpu_list[POOL_MAX_CPUS];
    int n_cpus;
    int no_pin;
    int restore_points_mib;   // as resolved: the flag, else config.json, else the default; 0 means no restore points
    size_t cache_request_bytes;
    size_t cache_bytes;
    size_t restore_points_bytes;
    const char *preset;       // the preset in force, or NULL
    double mem_target_gib, idle_release;
    size_t gov_start_bytes, idle_floor_bytes;
    int preload_hot;
    float steer_scale; // resolved default steering scale (0.0f when off)
} engine_open_result;

// Resolves settings for model G with precedence:
//   1. neutral defaults + profiles/<arch>.profile + GGUF sampling + per-model .profile
//   2. config.json models.<name>.settings (if entry != NULL)
//   3. selected preset (preset_name, else entry->settings.preset): profile [preset] if present, overlaid by config.json models.<name>.presets.<name>
//   4. explicit CLI flags (o->given/flag, o->effort)
// Returns 0 on success (writes resolved preset name or NULL to *out_preset), or -1 with reason in err.
int engine_resolve_settings(const gguf *g, const dl_entry *entry, const engine_open_opts *o, const char *preset_name,
                            settings *out, const char **out_preset, char *err, size_t errsz);

// Returns a malloc'd array of distinct preset names from the last resolved architecture profile and the matched config.json entry (if any).
// Returns 0 on success, -1 on error. Caller frees each string and the array.
int engine_collect_preset_names(const engine_open_result *r, char ***out_names, int *out_count);

// 0, or -1 with the reason in err (a config or profile error, an unknown preset, a draft limit). A file that cannot be read is fatal, as on the command line.
int engine_open(const engine_open_opts *o, engine_open_result *r, char *err, size_t errsz);
void engine_open_close(engine_open_result *r);
