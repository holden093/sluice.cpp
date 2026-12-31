// Unified config.json parser, model catalog, and path safety checks for sluice.
#ifndef SLUICE_DOWNLOAD_CATALOG_H
#define SLUICE_DOWNLOAD_CATALOG_H

#include <stddef.h>
#include <stdint.h>

#define DL_MAX_PARTS 8

typedef struct {
    int     ctx_size;           int has_ctx_size;
    int     batch_size;         int has_batch_size;
    int     threads;            int has_threads;
    char   *cpus;               int has_cpus;
    int     no_pin;             int has_no_pin;
    char   *device;             int has_device;
    int     cache_mib;          int has_cache_mib;
    int     draft_max;          int has_draft_max;
    char   *draft_model;        int has_draft_model;
    double  draft_cost;         int has_draft_cost;
    int     restore_points_mib; int has_restore_points_mib;
    double  mem_target_gib;     int has_mem_target_gib;
    double  idle_release;       int has_idle_release;
    int     idle_floor_mib;     int has_idle_floor_mib;
    int     grow_background;    int has_grow_background;
    int     preload_hot;        int has_preload_hot;
    int     think;              int has_think;
    char   *effort;             int has_effort;
    double  temp;               int has_temp;
    double  top_p;              int has_top_p;
    int     top_k;              int has_top_k;
    double  min_p;              int has_min_p;
    double  presence_penalty;   int has_presence_penalty;
    char   *ngram_table;        int has_ngram_table;
    char   *mmproj;             int has_mmproj;
    char   *vision_device;      int has_vision_device;
    char   *vision_cache_dir;   int has_vision_cache_dir;
    char  **lora;               size_t nlora; int has_lora;
    char   *steer;              int has_steer;
    double  steer_scale;        int has_steer_scale;
    char   *steer_mode;         int has_steer_mode;
    char   *steer_layers;       int has_steer_layers;
    char   *preset;             int has_preset;
} dl_settings;

typedef struct {
    char       *name;
    dl_settings settings;
} dl_preset;

typedef struct {
    int     unix_enabled;       int has_unix;
    char   *unix_path;          // non-NULL if JSON "unix" was a string socket path
    char   *host;               int has_host;
    int     port;               int has_port;
    double  idle_release;       int has_idle_release;
    int     idle_floor_mib;     int has_idle_floor_mib;
    int     grow_background;    int has_grow_background;
    int     preload_hot;        int has_preload_hot;
    int     queue;              int has_queue;
    double  mem_target_gib;     int has_mem_target_gib;
    int     restore_points_mib; int has_restore_points_mib;
    char   *device;             int has_device;
    int     threads;            int has_threads;
    char   *cpus;               int has_cpus;
    int     no_pin;             int has_no_pin;
    size_t  max_prompt_bytes;   int has_max_prompt_bytes;
    int     max_prompt_tokens;  int has_max_prompt_tokens;
    int     web;                int has_web;
} dl_server_cfg;

typedef struct {
    char       *name;
    char       *model;
    char       *filename;
    char       *path;        // optional local file path (may start with ~/ )
    char       *url;         // optional direct download URL (http://, https://, file:///)
    char       *repo;
    char       *revision;
    char       *remote_path;
    uint64_t    size;
    int         has_size;
    char        sha256[65];
    int         has_sha256;
    char       *profile;
    char       *runs_on;
    char       *kind;        // "model", "table", "mmproj", or "part"
    char       *table;       // optional paired n-gram table entry name
    char       *mmproj;      // optional paired vision projector (mmproj) entry name
    char       *parts[DL_MAX_PARTS];
    size_t      nparts;
    char       *license;
    char       *notes;
    dl_settings settings;
    dl_preset  *presets;
    size_t      npresets;
} dl_entry;

typedef struct {
    int           version;
    char         *default_model;
    char         *models_dir;
    dl_server_cfg server;
    dl_entry     *items;
    size_t        count;
    size_t        cap;
} dl_catalog;

void dl_catalog_free(dl_catalog *cat);

// Parses a config.json file into `cat`. Returns 0 on success, -1 on error (writes message to `err`).
int dl_catalog_load(const char *path, dl_catalog *cat, char *err, size_t err_size);

// Finds an entry by exact name, or NULL if absent.
const dl_entry *dl_catalog_find(const dl_catalog *cat, const char *name);

// Finds an entry whose resolved path matches `path` (direct or via realpath), or NULL if absent.
const dl_entry *dl_catalog_find_by_path(const dl_catalog *cat, const char *path);

// Finds a named preset on an entry, or NULL if absent.
const dl_preset *dl_preset_find(const dl_entry *e, const char *name);

// Expands a leading "~" or "~/" using $HOME. Returns 0 on success, -1 on error/truncation.
int dl_expand_tilde(const char *in, char *out, size_t out_size);

// Resolves the local filesystem path for an entry into `out`.
// Uses entry->path (tilde-expanded) when set; otherwise <base>/<model>/<filename> where <base> is
// override_dir (if non-empty), else cat->models_dir (if non-empty), else "models".
// Returns 0 on success, -1 on invalid segments or truncation.
int dl_resolve_entry_path(const dl_catalog *cat, const dl_entry *e, const char *override_dir,
                          char *out, size_t out_size);

// Resolves the config.json path into `out`.
// Order: explicit_path > $SLUICE_CONFIG_FILE (either sets *is_explicit = 1 and returns -1 if unreadable)
// > $XDG_CONFIG_HOME/sluice/config.json (else $HOME/.config/sluice/config.json)
// > <exe_dir>/../share/sluice/config.json
// > SLUICE_CATALOG_SRC_DIR/config.json (if compiled in)
// > catalog/config.json (only when SLUICE_CATALOG_SRC_DIR is compiled in).
// Returns 0 on success, -1 on error or when no readable config.json is found.
int dl_config_resolve_path(const char *explicit_path, char *out, size_t out_size,
                           int *is_explicit, char *err, size_t err_size);

// Convenience wrapper calling dl_config_resolve_path(NULL, ...).
int dl_config_default_path(char *out, size_t out_size);

// Compatibility alias for callers not yet migrated to dl_config_default_path.
int dl_catalog_default_path(char *out, size_t out_size);

// Validates a single path segment (no empty, '.', '..', '/', '\', control chars, or leading '-').
int dl_valid_segment(const char *s);

// Validates a relative slash-separated remote path (no empty segments, '.', '..', '\', control chars).
int dl_valid_relpath(const char *s);

#endif
