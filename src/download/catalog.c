// Unified config.json parser, model catalog, and path safety checks for sluice.
#define _POSIX_C_SOURCE 200809L

#include "catalog.h"
#include "sha256.h"
#include "yyjson.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Schema key tables (used for strict unknown-key rejection and docs checks).
#define CJSON_ROOT_KEYS(X) \
    X("version") \
    X("default_model") \
    X("models_dir") \
    X("server") \
    X("families") \
    X("models")

#define CJSON_FAMILY_KEYS(X) \
    X("profile") \
    X("runs_on") \
    X("table") \
    X("mmproj") \
    X("license") \
    X("notes") \
    X("settings") \
    X("presets") \
    X("files")

#define CJSON_SERVER_KEYS(X) \
    X("unix") \
    X("host") \
    X("port") \
    X("idle_release") \
    X("idle_floor_mib") \
    X("grow_background") \
    X("preload_hot") \
    X("queue") \
    X("mem_target_gib") \
    X("restore_points_mib") \
    X("device") \
    X("threads") \
    X("cpus") \
    X("no_pin") \
    X("max_prompt_bytes") \
    X("max_prompt_tokens") \
    X("web")

#define CJSON_ENTRY_KEYS(X) \
    X("model") \
    X("filename") \
    X("path") \
    X("url") \
    X("repo") \
    X("revision") \
    X("remote_path") \
    X("size") \
    X("sha256") \
    X("profile") \
    X("runs_on") \
    X("kind") \
    X("table") \
    X("mmproj") \
    X("parts") \
    X("license") \
    X("notes") \
    X("settings") \
    X("presets")

#define CJSON_SETTINGS_KEYS(X) \
    X("ctx_size") \
    X("batch_size") \
    X("threads") \
    X("cpus") \
    X("no_pin") \
    X("device") \
    X("cache_mib") \
    X("draft_max") \
    X("draft_model") \
    X("draft_cost") \
    X("restore_points_mib") \
    X("mem_target_gib") \
    X("idle_release") \
    X("idle_floor_mib") \
    X("grow_background") \
    X("preload_hot") \
    X("think") \
    X("effort") \
    X("temp") \
    X("top_p") \
    X("top_k") \
    X("min_p") \
    X("presence_penalty") \
    X("ngram_table") \
    X("mmproj") \
    X("vision_device") \
    X("vision_cache_dir") \
    X("lora") \
    X("steer") \
    X("steer_scale") \
    X("steer_mode") \
    X("steer_layers") \
    X("preset")

#define AS_ELEM(s) s,
static const char *const k_root_keys[]     = { CJSON_ROOT_KEYS(AS_ELEM) };
static const char *const k_server_keys[]   = { CJSON_SERVER_KEYS(AS_ELEM) };
static const char *const k_family_keys[]   = { CJSON_FAMILY_KEYS(AS_ELEM) };
static const char *const k_entry_keys[]    = { CJSON_ENTRY_KEYS(AS_ELEM) };
static const char *const k_settings_keys[] = { CJSON_SETTINGS_KEYS(AS_ELEM) };
#undef AS_ELEM

static int key_in_table(const char *key, const char *const *table, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (strcmp(key, table[i]) == 0) {
            return 1;
        }
    }
    return 0;
}

static void set_errf(char *err, size_t err_size, const char *fmt, ...) {
    if (!err || err_size == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_size, fmt, ap);
    va_end(ap);
}

static char *xstrdup(const char *s) {
    if (!s) {
        return NULL;
    }
    size_t n = strlen(s);
    char *copy = (char *)malloc(n + 1u);
    if (!copy) {
        return NULL;
    }
    memcpy(copy, s, n + 1u);
    return copy;
}

static int replace_str(char **slot, const char *val) {
    char *dup = xstrdup(val);
    if (!dup) {
        return -1;
    }
    free(*slot);
    *slot = dup;
    return 0;
}

static int has_bad_char(const char *s) {
    for (size_t i = 0; s[i] != '\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20u || c == 0x7fu || c == '\\') {
            return 1;
        }
    }
    return 0;
}

static int has_ctrl_char(const char *s) {
    for (size_t i = 0; s[i] != '\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20u || c == 0x7fu) {
            return 1;
        }
    }
    return 0;
}

int dl_valid_segment(const char *s) {
    if (!s || s[0] == '\0' || s[0] == '-') {
        return 0;
    }
    if (strcmp(s, ".") == 0 || strcmp(s, "..") == 0) {
        return 0;
    }
    if (has_bad_char(s)) {
        return 0;
    }
    if (strchr(s, '/') != NULL) {
        return 0;
    }
    return 1;
}

int dl_valid_relpath(const char *s) {
    if (!s || s[0] == '\0' || s[0] == '/') {
        return 0;
    }
    if (has_bad_char(s)) {
        return 0;
    }
    const char *p = s;
    for (;;) {
        const char *slash = strchr(p, '/');
        size_t len = slash ? (size_t)(slash - p) : strlen(p);
        if (len == 0) {
            return 0;
        }
        if ((len == 1 && p[0] == '.') || (len == 2 && p[0] == '.' && p[1] == '.')) {
            return 0;
        }
        if (!slash) {
            break;
        }
        p = slash + 1;
    }
    return 1;
}

static int valid_repo(const char *s) {
    if (!dl_valid_relpath(s)) {
        return 0;
    }
    const char *slash = strchr(s, '/');
    if (!slash) {
        return 0;
    }
    if (strchr(slash + 1, '/') != NULL) {
        return 0;
    }
    return 1;
}

static int valid_url(const char *s) {
    if (!s || s[0] == '\0' || has_ctrl_char(s)) {
        return 0;
    }
    if (strncmp(s, "http://", 7) == 0 && s[7] != '\0') {
        return 1;
    }
    if (strncmp(s, "https://", 8) == 0 && s[8] != '\0') {
        return 1;
    }
    if (strncmp(s, "file:///", 8) == 0 && s[8] != '\0') {
        return 1;
    }
    return 0;
}

int dl_expand_tilde(const char *in, char *out, size_t out_size) {
    if (!in || !out || out_size == 0) {
        return -1;
    }
    if (in[0] == '~' && (in[1] == '/' || in[1] == '\0')) {
        const char *home = getenv("HOME");
        if (!home || home[0] == '\0') {
            return -1;
        }
        int w = snprintf(out, out_size, "%s%s", home, in + 1);
        return (w >= 0 && (size_t)w < out_size) ? 0 : -1;
    }
    int w = snprintf(out, out_size, "%s", in);
    return (w >= 0 && (size_t)w < out_size) ? 0 : -1;
}

int dl_resolve_entry_path(const dl_catalog *cat, const dl_entry *e, const char *override_dir,
                          char *out, size_t out_size) {
    if (!e || !out || out_size == 0) {
        return -1;
    }
    if (e->path && e->path[0] != '\0') {
        return dl_expand_tilde(e->path, out, out_size);
    }
    if (!dl_valid_segment(e->model) || !dl_valid_segment(e->filename)) {
        return -1;
    }
    const char *raw_base = (override_dir && override_dir[0] != '\0') ? override_dir
                         : (cat && cat->models_dir && cat->models_dir[0] != '\0') ? cat->models_dir
                         : "models";
    char base[PATH_MAX];
    if (dl_expand_tilde(raw_base, base, sizeof(base)) != 0) {
        return -1;
    }
    size_t blen = strlen(base);
    while (blen > 1u && base[blen - 1u] == '/') {
        blen--;
    }
    int w;
    if (blen == 1u && base[0] == '/') {
        w = snprintf(out, out_size, "/%s/%s", e->model, e->filename);
    } else {
        w = snprintf(out, out_size, "%.*s/%s/%s", (int)blen, base, e->model, e->filename);
    }
    return (w >= 0 && (size_t)w < out_size) ? 0 : -1;
}

static void settings_free(dl_settings *st) {
    free(st->cpus);
    free(st->device);
    free(st->draft_model);
    free(st->effort);
    free(st->ngram_table);
    free(st->mmproj);
    free(st->vision_device);
    free(st->vision_cache_dir);
    for (size_t i = 0; i < st->nlora; i++) {
        free(st->lora[i]);
    }
    free(st->lora);
    free(st->steer);
    free(st->steer_mode);
    free(st->steer_layers);
    free(st->preset);
    memset(st, 0, sizeof(*st));
}

static void server_cfg_free(dl_server_cfg *srv) {
    free(srv->unix_path);
    free(srv->host);
    free(srv->device);
    free(srv->cpus);
    memset(srv, 0, sizeof(*srv));
}

static void entry_free(dl_entry *e) {
    free(e->name);
    free(e->model);
    free(e->filename);
    free(e->path);
    free(e->url);
    free(e->repo);
    free(e->revision);
    free(e->remote_path);
    free(e->profile);
    free(e->runs_on);
    free(e->kind);
    free(e->table);
    free(e->mmproj);
    for (size_t i = 0; i < e->nparts; i++) {
        free(e->parts[i]);
    }
    free(e->license);
    free(e->notes);
    settings_free(&e->settings);
    for (size_t i = 0; i < e->npresets; i++) {
        free(e->presets[i].name);
        settings_free(&e->presets[i].settings);
    }
    free(e->presets);
    memset(e, 0, sizeof(*e));
}

void dl_catalog_free(dl_catalog *cat) {
    if (!cat) {
        return;
    }
    free(cat->default_model);
    free(cat->models_dir);
    server_cfg_free(&cat->server);
    for (size_t i = 0; i < cat->count; i++) {
        entry_free(&cat->items[i]);
    }
    free(cat->items);
    memset(cat, 0, sizeof(*cat));
}

const dl_entry *dl_catalog_find(const dl_catalog *cat, const char *name) {
    if (!cat || !name) {
        return NULL;
    }
    for (size_t i = 0; i < cat->count; i++) {
        if (strcmp(cat->items[i].name, name) == 0) {
            return &cat->items[i];
        }
    }
    return NULL;
}

const dl_entry *dl_catalog_find_by_path(const dl_catalog *cat, const char *path) {
    if (!cat || !path || path[0] == '\0') {
        return NULL;
    }
    char expanded_query[PATH_MAX];
    const char *q = path;
    if (dl_expand_tilde(path, expanded_query, sizeof(expanded_query)) == 0) {
        q = expanded_query;
    }
    char real_query[PATH_MAX];
    const char *rq = realpath(q, real_query);

    for (size_t i = 0; i < cat->count; i++) {
        const dl_entry *e = &cat->items[i];
        char resolved[PATH_MAX];
        if (dl_resolve_entry_path(cat, e, NULL, resolved, sizeof(resolved)) != 0) {
            continue;
        }
        if (strcmp(resolved, q) == 0) {
            return e;
        }
        if (rq) {
            char real_entry[PATH_MAX];
            if (realpath(resolved, real_entry) && strcmp(real_entry, rq) == 0) {
                return e;
            }
        }
    }
    return NULL;
}

const dl_preset *dl_preset_find(const dl_entry *e, const char *name) {
    if (!e || !name) {
        return NULL;
    }
    for (size_t i = 0; i < e->npresets; i++) {
        if (strcmp(e->presets[i].name, name) == 0) {
            return &e->presets[i];
        }
    }
    return NULL;
}

static int get_str_req(yyjson_val *val, const char *path, const char *ctx, const char *key,
                       char **dst, char *err, size_t err_size) {
    if (!yyjson_is_str(val)) {
        set_errf(err, err_size, "%s: %s.%s must be a string", path, ctx, key);
        return -1;
    }
    const char *s = yyjson_get_str(val);
    if (!s || s[0] == '\0') {
        set_errf(err, err_size, "%s: %s.%s must not be empty", path, ctx, key);
        return -1;
    }
    if (replace_str(dst, s) != 0) {
        set_errf(err, err_size, "out of memory");
        return -1;
    }
    return 0;
}

static int get_bool_req(yyjson_val *val, const char *path, const char *ctx, const char *key,
                        int *dst, char *err, size_t err_size) {
    if (!yyjson_is_bool(val)) {
        set_errf(err, err_size, "%s: %s.%s must be a boolean", path, ctx, key);
        return -1;
    }
    *dst = yyjson_get_bool(val) ? 1 : 0;
    return 0;
}

static int get_int_range(yyjson_val *val, const char *path, const char *ctx, const char *key,
                         int min_v, int max_v, int *dst, char *err, size_t err_size) {
    if (!yyjson_is_int(val)) {
        set_errf(err, err_size, "%s: %s.%s must be an integer", path, ctx, key);
        return -1;
    }
    if (yyjson_is_uint(val)) {
        uint64_t u = yyjson_get_uint(val);
        if (max_v < 0 || u > (uint64_t)max_v) {
            set_errf(err, err_size, "%s: %s.%s value %" PRIu64 " out of range [%d, %d]",
                     path, ctx, key, u, min_v, max_v);
            return -1;
        }
        if ((int)u < min_v) {
            set_errf(err, err_size, "%s: %s.%s value %" PRIu64 " out of range [%d, %d]",
                     path, ctx, key, u, min_v, max_v);
            return -1;
        }
        *dst = (int)u;
        return 0;
    }
    int64_t v = yyjson_get_sint(val);
    if (v < (int64_t)min_v || v > (int64_t)max_v) {
        set_errf(err, err_size, "%s: %s.%s value %" PRId64 " out of range [%d, %d]",
                 path, ctx, key, v, min_v, max_v);
        return -1;
    }
    *dst = (int)v;
    return 0;
}

static int get_size_req(yyjson_val *val, const char *path, const char *ctx, const char *key,
                        size_t *dst, char *err, size_t err_size) {
    if (!yyjson_is_uint(val)) {
        set_errf(err, err_size, "%s: %s.%s must be a non-negative integer", path, ctx, key);
        return -1;
    }
    uint64_t v = yyjson_get_uint(val);
    if (v > (uint64_t)SIZE_MAX) {
        set_errf(err, err_size, "%s: %s.%s value out of range", path, ctx, key);
        return -1;
    }
    *dst = (size_t)v;
    return 0;
}

static int get_num_range(yyjson_val *val, const char *path, const char *ctx, const char *key,
                         int has_min, double min_v, int has_max, double max_v,
                         double *dst, char *err, size_t err_size) {
    if (!yyjson_is_num(val)) {
        set_errf(err, err_size, "%s: %s.%s must be a number", path, ctx, key);
        return -1;
    }
    double v = yyjson_get_num(val);
    if (!isfinite(v)) {
        set_errf(err, err_size, "%s: %s.%s must be finite", path, ctx, key);
        return -1;
    }
    if ((has_min && v < min_v) || (has_max && v > max_v)) {
        set_errf(err, err_size, "%s: %s.%s value %g out of range", path, ctx, key, v);
        return -1;
    }
    *dst = v;
    return 0;
}

static int has_dup_key(yyjson_val *obj) {
    size_t idx1, max1, idx2, max2;
    yyjson_val *k1, *v1, *k2, *v2;
    yyjson_obj_foreach(obj, idx1, max1, k1, v1) {
        (void)v1;
        const char *s1 = yyjson_get_str(k1);
        yyjson_obj_foreach(obj, idx2, max2, k2, v2) {
            (void)v2;
            if (idx2 <= idx1) {
                continue;
            }
            if (strcmp(s1, yyjson_get_str(k2)) == 0) {
                return 1;
            }
        }
    }
    return 0;
}

static int parse_settings_obj(yyjson_val *obj, const char *path, const char *ctx,
                              dl_settings *st, char *err, size_t err_size) {
    if (!yyjson_is_obj(obj)) {
        set_errf(err, err_size, "%s: %s must be an object", path, ctx);
        return -1;
    }
    if (has_dup_key(obj)) {
        set_errf(err, err_size, "%s: %s contains duplicate key", path, ctx);
        return -1;
    }
    size_t idx, max;
    yyjson_val *kval, *val;
    yyjson_obj_foreach(obj, idx, max, kval, val) {
        const char *key = yyjson_get_str(kval);
        if (!key_in_table(key, k_settings_keys, sizeof(k_settings_keys) / sizeof(k_settings_keys[0]))) {
            set_errf(err, err_size, "%s: unknown key '%s' in %s", path, key, ctx);
            return -1;
        }
        if (strcmp(key, "ctx_size") == 0) {
            if (get_int_range(val, path, ctx, key, 0, INT_MAX, &st->ctx_size, err, err_size) != 0) return -1;
            st->has_ctx_size = 1;
        } else if (strcmp(key, "batch_size") == 0) {
            if (get_int_range(val, path, ctx, key, 0, INT_MAX, &st->batch_size, err, err_size) != 0) return -1;
            st->has_batch_size = 1;
        } else if (strcmp(key, "threads") == 0) {
            if (get_int_range(val, path, ctx, key, 0, INT_MAX, &st->threads, err, err_size) != 0) return -1;
            st->has_threads = 1;
        } else if (strcmp(key, "cpus") == 0) {
            if (get_str_req(val, path, ctx, key, &st->cpus, err, err_size) != 0) return -1;
            st->has_cpus = 1;
        } else if (strcmp(key, "no_pin") == 0) {
            if (get_bool_req(val, path, ctx, key, &st->no_pin, err, err_size) != 0) return -1;
            st->has_no_pin = 1;
        } else if (strcmp(key, "device") == 0) {
            if (get_str_req(val, path, ctx, key, &st->device, err, err_size) != 0) return -1;
            st->has_device = 1;
        } else if (strcmp(key, "cache_mib") == 0) {
            if (get_int_range(val, path, ctx, key, 0, INT_MAX, &st->cache_mib, err, err_size) != 0) return -1;
            st->has_cache_mib = 1;
        } else if (strcmp(key, "draft_max") == 0) {
            if (get_int_range(val, path, ctx, key, 0, INT_MAX, &st->draft_max, err, err_size) != 0) return -1;
            st->has_draft_max = 1;
        } else if (strcmp(key, "draft_model") == 0) {
            if (get_str_req(val, path, ctx, key, &st->draft_model, err, err_size) != 0) return -1;
            st->has_draft_model = 1;
        } else if (strcmp(key, "draft_cost") == 0) {
            if (get_num_range(val, path, ctx, key, 1, 0.0, 0, 0.0, &st->draft_cost, err, err_size) != 0) return -1;
            st->has_draft_cost = 1;
        } else if (strcmp(key, "restore_points_mib") == 0) {
            if (get_int_range(val, path, ctx, key, 0, INT_MAX, &st->restore_points_mib, err, err_size) != 0) return -1;
            st->has_restore_points_mib = 1;
        } else if (strcmp(key, "mem_target_gib") == 0) {
            if (get_num_range(val, path, ctx, key, 1, 0.0, 0, 0.0, &st->mem_target_gib, err, err_size) != 0) return -1;
            st->has_mem_target_gib = 1;
        } else if (strcmp(key, "idle_release") == 0) {
            if (get_num_range(val, path, ctx, key, 1, 0.0, 0, 0.0, &st->idle_release, err, err_size) != 0) return -1;
            st->has_idle_release = 1;
        } else if (strcmp(key, "idle_floor_mib") == 0) {
            if (get_int_range(val, path, ctx, key, 0, INT_MAX, &st->idle_floor_mib, err, err_size) != 0) return -1;
            st->has_idle_floor_mib = 1;
        } else if (strcmp(key, "grow_background") == 0) {
            if (get_bool_req(val, path, ctx, key, &st->grow_background, err, err_size) != 0) return -1;
            st->has_grow_background = 1;
        } else if (strcmp(key, "preload_hot") == 0) {
            if (get_bool_req(val, path, ctx, key, &st->preload_hot, err, err_size) != 0) return -1;
            st->has_preload_hot = 1;
        } else if (strcmp(key, "think") == 0) {
            if (get_bool_req(val, path, ctx, key, &st->think, err, err_size) != 0) return -1;
            st->has_think = 1;
        } else if (strcmp(key, "effort") == 0) {
            if (get_str_req(val, path, ctx, key, &st->effort, err, err_size) != 0) return -1;
            st->has_effort = 1;
        } else if (strcmp(key, "temp") == 0) {
            if (get_num_range(val, path, ctx, key, 1, 0.0, 0, 0.0, &st->temp, err, err_size) != 0) return -1;
            st->has_temp = 1;
        } else if (strcmp(key, "top_p") == 0) {
            if (get_num_range(val, path, ctx, key, 1, 0.0, 1, 1.0, &st->top_p, err, err_size) != 0) return -1;
            st->has_top_p = 1;
        } else if (strcmp(key, "top_k") == 0) {
            if (get_int_range(val, path, ctx, key, 0, INT_MAX, &st->top_k, err, err_size) != 0) return -1;
            st->has_top_k = 1;
        } else if (strcmp(key, "min_p") == 0) {
            if (get_num_range(val, path, ctx, key, 1, 0.0, 1, 1.0, &st->min_p, err, err_size) != 0) return -1;
            st->has_min_p = 1;
        } else if (strcmp(key, "presence_penalty") == 0) {
            if (get_num_range(val, path, ctx, key, 0, 0.0, 0, 0.0, &st->presence_penalty, err, err_size) != 0) return -1;
            st->has_presence_penalty = 1;
        } else if (strcmp(key, "ngram_table") == 0) {
            if (get_str_req(val, path, ctx, key, &st->ngram_table, err, err_size) != 0) return -1;
            st->has_ngram_table = 1;
        } else if (strcmp(key, "mmproj") == 0) {
            if (get_str_req(val, path, ctx, key, &st->mmproj, err, err_size) != 0) return -1;
            st->has_mmproj = 1;
        } else if (strcmp(key, "vision_device") == 0) {
            if (get_str_req(val, path, ctx, key, &st->vision_device, err, err_size) != 0) return -1;
            if (strcmp(st->vision_device, "auto") != 0 && strcmp(st->vision_device, "npu") != 0 &&
                strcmp(st->vision_device, "cpu") != 0) {
                set_errf(err, err_size, "%s: %s.vision_device must be \"auto\", \"npu\", or \"cpu\"", path, ctx);
                return -1;
            }
            st->has_vision_device = 1;
        } else if (strcmp(key, "vision_cache_dir") == 0) {
            if (get_str_req(val, path, ctx, key, &st->vision_cache_dir, err, err_size) != 0) return -1;
            st->has_vision_cache_dir = 1;
        } else if (strcmp(key, "lora") == 0) {
            if (yyjson_is_str(val)) {
                const char *s = yyjson_get_str(val);
                if (!s || s[0] == '\0') {
                    set_errf(err, err_size, "%s: %s.lora must not be empty", path, ctx);
                    return -1;
                }
                char **arr = (char **)calloc(1u, sizeof(*arr));
                if (!arr || !(arr[0] = xstrdup(s))) {
                    free(arr);
                    set_errf(err, err_size, "out of memory");
                    return -1;
                }
                st->lora = arr;
                st->nlora = 1u;
                st->has_lora = 1;
            } else if (yyjson_is_arr(val)) {
                size_t n = yyjson_arr_size(val);
                char **arr = n ? (char **)calloc(n, sizeof(*arr)) : NULL;
                if (n && !arr) {
                    set_errf(err, err_size, "out of memory");
                    return -1;
                }
                size_t aidx, amax;
                yyjson_val *item;
                yyjson_arr_foreach(val, aidx, amax, item) {
                    if (!yyjson_is_str(item) || yyjson_get_str(item)[0] == '\0') {
                        for (size_t j = 0; j < aidx; j++) free(arr[j]);
                        free(arr);
                        set_errf(err, err_size, "%s: %s.lora entries must be non-empty strings", path, ctx);
                        return -1;
                    }
                    arr[aidx] = xstrdup(yyjson_get_str(item));
                    if (!arr[aidx]) {
                        for (size_t j = 0; j < aidx; j++) free(arr[j]);
                        free(arr);
                        set_errf(err, err_size, "out of memory");
                        return -1;
                    }
                }
                st->lora = arr;
                st->nlora = n;
                st->has_lora = 1;
            } else {
                set_errf(err, err_size, "%s: %s.lora must be a string or array of strings", path, ctx);
                return -1;
            }
        } else if (strcmp(key, "steer") == 0) {
            if (get_str_req(val, path, ctx, key, &st->steer, err, err_size) != 0) return -1;
            st->has_steer = 1;
        } else if (strcmp(key, "steer_scale") == 0) {
            if (get_num_range(val, path, ctx, key, 0, 0.0, 0, 0.0, &st->steer_scale, err, err_size) != 0) return -1;
            st->has_steer_scale = 1;
        } else if (strcmp(key, "steer_mode") == 0) {
            if (get_str_req(val, path, ctx, key, &st->steer_mode, err, err_size) != 0) return -1;
            st->has_steer_mode = 1;
        } else if (strcmp(key, "steer_layers") == 0) {
            if (get_str_req(val, path, ctx, key, &st->steer_layers, err, err_size) != 0) return -1;
            st->has_steer_layers = 1;
        } else if (strcmp(key, "preset") == 0) {
            if (get_str_req(val, path, ctx, key, &st->preset, err, err_size) != 0) return -1;
            st->has_preset = 1;
        }
    }
    return 0;
}

static int parse_server_obj(yyjson_val *obj, const char *path, dl_server_cfg *srv,
                            char *err, size_t err_size) {
    const char *ctx = "server";
    if (!yyjson_is_obj(obj)) {
        set_errf(err, err_size, "%s: server must be an object", path);
        return -1;
    }
    if (has_dup_key(obj)) {
        set_errf(err, err_size, "%s: server contains duplicate key", path);
        return -1;
    }
    size_t idx, max;
    yyjson_val *kval, *val;
    yyjson_obj_foreach(obj, idx, max, kval, val) {
        const char *key = yyjson_get_str(kval);
        if (!key_in_table(key, k_server_keys, sizeof(k_server_keys) / sizeof(k_server_keys[0]))) {
            set_errf(err, err_size, "%s: unknown key '%s' in server", path, key);
            return -1;
        }
        if (strcmp(key, "unix") == 0) {
            if (yyjson_is_bool(val)) {
                srv->unix_enabled = yyjson_get_bool(val) ? 1 : 0;
                free(srv->unix_path);
                srv->unix_path = NULL;
                srv->has_unix = 1;
            } else if (yyjson_is_str(val)) {
                const char *s = yyjson_get_str(val);
                if (!s || s[0] == '\0' || has_ctrl_char(s)) {
                    set_errf(err, err_size, "%s: server.unix string must be a non-empty path", path);
                    return -1;
                }
                if (replace_str(&srv->unix_path, s) != 0) {
                    set_errf(err, err_size, "out of memory");
                    return -1;
                }
                srv->unix_enabled = 1;
                srv->has_unix = 1;
            } else {
                set_errf(err, err_size, "%s: server.unix must be a boolean or socket path string", path);
                return -1;
            }
        } else if (strcmp(key, "host") == 0) {
            if (get_str_req(val, path, ctx, key, &srv->host, err, err_size) != 0) return -1;
            srv->has_host = 1;
        } else if (strcmp(key, "port") == 0) {
            if (get_int_range(val, path, ctx, key, 1, 65535, &srv->port, err, err_size) != 0) return -1;
            srv->has_port = 1;
        } else if (strcmp(key, "idle_release") == 0) {
            if (get_num_range(val, path, ctx, key, 1, 0.0, 0, 0.0, &srv->idle_release, err, err_size) != 0) return -1;
            srv->has_idle_release = 1;
        } else if (strcmp(key, "idle_floor_mib") == 0) {
            if (get_int_range(val, path, ctx, key, 0, INT_MAX, &srv->idle_floor_mib, err, err_size) != 0) return -1;
            srv->has_idle_floor_mib = 1;
        } else if (strcmp(key, "grow_background") == 0) {
            if (get_bool_req(val, path, ctx, key, &srv->grow_background, err, err_size) != 0) return -1;
            srv->has_grow_background = 1;
        } else if (strcmp(key, "preload_hot") == 0) {
            if (get_bool_req(val, path, ctx, key, &srv->preload_hot, err, err_size) != 0) return -1;
            srv->has_preload_hot = 1;
        } else if (strcmp(key, "queue") == 0) {
            if (get_int_range(val, path, ctx, key, 0, INT_MAX, &srv->queue, err, err_size) != 0) return -1;
            srv->has_queue = 1;
        } else if (strcmp(key, "mem_target_gib") == 0) {
            if (get_num_range(val, path, ctx, key, 1, 0.0, 0, 0.0, &srv->mem_target_gib, err, err_size) != 0) return -1;
            srv->has_mem_target_gib = 1;
        } else if (strcmp(key, "restore_points_mib") == 0) {
            if (get_int_range(val, path, ctx, key, 0, INT_MAX, &srv->restore_points_mib, err, err_size) != 0) return -1;
            srv->has_restore_points_mib = 1;
        } else if (strcmp(key, "device") == 0) {
            if (get_str_req(val, path, ctx, key, &srv->device, err, err_size) != 0) return -1;
            srv->has_device = 1;
        } else if (strcmp(key, "threads") == 0) {
            if (get_int_range(val, path, ctx, key, 0, INT_MAX, &srv->threads, err, err_size) != 0) return -1;
            srv->has_threads = 1;
        } else if (strcmp(key, "cpus") == 0) {
            if (get_str_req(val, path, ctx, key, &srv->cpus, err, err_size) != 0) return -1;
            srv->has_cpus = 1;
        } else if (strcmp(key, "no_pin") == 0) {
            if (get_bool_req(val, path, ctx, key, &srv->no_pin, err, err_size) != 0) return -1;
            srv->has_no_pin = 1;
        } else if (strcmp(key, "max_prompt_bytes") == 0) {
            if (get_size_req(val, path, ctx, key, &srv->max_prompt_bytes, err, err_size) != 0) return -1;
            srv->has_max_prompt_bytes = 1;
        } else if (strcmp(key, "max_prompt_tokens") == 0) {
            if (get_int_range(val, path, ctx, key, 0, INT_MAX, &srv->max_prompt_tokens, err, err_size) != 0) return -1;
            srv->has_max_prompt_tokens = 1;
        } else if (strcmp(key, "web") == 0) {
            if (get_bool_req(val, path, ctx, key, &srv->web, err, err_size) != 0) return -1;
            srv->has_web = 1;
        }
    }
    return 0;
}

static int settings_overlay(dl_settings *dst, const dl_settings *src) {
    if (src->has_ctx_size) { dst->ctx_size = src->ctx_size; dst->has_ctx_size = 1; }
    if (src->has_batch_size) { dst->batch_size = src->batch_size; dst->has_batch_size = 1; }
    if (src->has_threads) { dst->threads = src->threads; dst->has_threads = 1; }
    if (src->has_cpus) { if (replace_str(&dst->cpus, src->cpus) != 0) return -1; dst->has_cpus = 1; }
    if (src->has_no_pin) { dst->no_pin = src->no_pin; dst->has_no_pin = 1; }
    if (src->has_device) { if (replace_str(&dst->device, src->device) != 0) return -1; dst->has_device = 1; }
    if (src->has_cache_mib) { dst->cache_mib = src->cache_mib; dst->has_cache_mib = 1; }
    if (src->has_draft_max) { dst->draft_max = src->draft_max; dst->has_draft_max = 1; }
    if (src->has_draft_model) { if (replace_str(&dst->draft_model, src->draft_model) != 0) return -1; dst->has_draft_model = 1; }
    if (src->has_draft_cost) { dst->draft_cost = src->draft_cost; dst->has_draft_cost = 1; }
    if (src->has_restore_points_mib) { dst->restore_points_mib = src->restore_points_mib; dst->has_restore_points_mib = 1; }
    if (src->has_mem_target_gib) { dst->mem_target_gib = src->mem_target_gib; dst->has_mem_target_gib = 1; }
    if (src->has_idle_release) { dst->idle_release = src->idle_release; dst->has_idle_release = 1; }
    if (src->has_idle_floor_mib) { dst->idle_floor_mib = src->idle_floor_mib; dst->has_idle_floor_mib = 1; }
    if (src->has_grow_background) { dst->grow_background = src->grow_background; dst->has_grow_background = 1; }
    if (src->has_preload_hot) { dst->preload_hot = src->preload_hot; dst->has_preload_hot = 1; }
    if (src->has_think) { dst->think = src->think; dst->has_think = 1; }
    if (src->has_effort) { if (replace_str(&dst->effort, src->effort) != 0) return -1; dst->has_effort = 1; }
    if (src->has_temp) { dst->temp = src->temp; dst->has_temp = 1; }
    if (src->has_top_p) { dst->top_p = src->top_p; dst->has_top_p = 1; }
    if (src->has_top_k) { dst->top_k = src->top_k; dst->has_top_k = 1; }
    if (src->has_min_p) { dst->min_p = src->min_p; dst->has_min_p = 1; }
    if (src->has_presence_penalty) { dst->presence_penalty = src->presence_penalty; dst->has_presence_penalty = 1; }
    if (src->has_ngram_table) { if (replace_str(&dst->ngram_table, src->ngram_table) != 0) return -1; dst->has_ngram_table = 1; }
    if (src->has_mmproj) { if (replace_str(&dst->mmproj, src->mmproj) != 0) return -1; dst->has_mmproj = 1; }
    if (src->has_vision_device) { if (replace_str(&dst->vision_device, src->vision_device) != 0) return -1; dst->has_vision_device = 1; }
    if (src->has_vision_cache_dir) { if (replace_str(&dst->vision_cache_dir, src->vision_cache_dir) != 0) return -1; dst->has_vision_cache_dir = 1; }
    if (src->has_lora) {
        for (size_t i = 0; i < dst->nlora; i++) free(dst->lora[i]);
        free(dst->lora);
        dst->lora = NULL;
        dst->nlora = 0;
        if (src->nlora > 0) {
            dst->lora = (char **)calloc(src->nlora, sizeof(*dst->lora));
            if (!dst->lora) return -1;
            for (size_t i = 0; i < src->nlora; i++) {
                dst->lora[i] = xstrdup(src->lora[i]);
                if (!dst->lora[i]) return -1;
                dst->nlora++;
            }
        }
        dst->has_lora = 1;
    }
    if (src->has_steer) { if (replace_str(&dst->steer, src->steer) != 0) return -1; dst->has_steer = 1; }
    if (src->has_steer_scale) { dst->steer_scale = src->steer_scale; dst->has_steer_scale = 1; }
    if (src->has_steer_mode) { if (replace_str(&dst->steer_mode, src->steer_mode) != 0) return -1; dst->has_steer_mode = 1; }
    if (src->has_steer_layers) { if (replace_str(&dst->steer_layers, src->steer_layers) != 0) return -1; dst->has_steer_layers = 1; }
    if (src->has_preset) { if (replace_str(&dst->preset, src->preset) != 0) return -1; dst->has_preset = 1; }
    return 0;
}

typedef struct {
    char       *profile;
    char       *runs_on;
    char       *table;
    char       *mmproj;
    char       *license;
    char       *notes;
    dl_settings settings;
    dl_preset  *presets;
    size_t      npresets;
} dl_family_defaults;

static void family_defaults_free(dl_family_defaults *fd) {
    free(fd->profile);
    free(fd->runs_on);
    free(fd->table);
    free(fd->mmproj);
    free(fd->license);
    free(fd->notes);
    settings_free(&fd->settings);
    for (size_t i = 0; i < fd->npresets; i++) {
        free(fd->presets[i].name);
        settings_free(&fd->presets[i].settings);
    }
    free(fd->presets);
    memset(fd, 0, sizeof(*fd));
}

static int parse_presets_obj(yyjson_val *val, const char *path, const char *ctx,
                             dl_preset **out_presets, size_t *out_count, char *err, size_t err_size) {
    if (!yyjson_is_obj(val)) {
        set_errf(err, err_size, "%s: %s.presets must be an object", path, ctx);
        return -1;
    }
    if (has_dup_key(val)) {
        set_errf(err, err_size, "%s: %s.presets contains duplicate key", path, ctx);
        return -1;
    }
    size_t np = yyjson_obj_size(val);
    if (np == 0) {
        return 0;
    }
    dl_preset *arr = (dl_preset *)calloc(np, sizeof(*arr));
    if (!arr) {
        set_errf(err, err_size, "out of memory");
        return -1;
    }
    size_t count = 0;
    size_t pidx, pmax;
    yyjson_val *pk, *pv;
    yyjson_obj_foreach(val, pidx, pmax, pk, pv) {
        const char *pname = yyjson_get_str(pk);
        if (!dl_valid_segment(pname)) {
            set_errf(err, err_size, "%s: %s.presets has invalid preset name '%s'", path, ctx, pname);
            goto pfail;
        }
        dl_preset *pr = &arr[count++];
        pr->name = xstrdup(pname);
        if (!pr->name) {
            set_errf(err, err_size, "out of memory");
            goto pfail;
        }
        char pctx[480];
        snprintf(pctx, sizeof(pctx), "%s.presets.%s", ctx, pname);
        if (parse_settings_obj(pv, path, pctx, &pr->settings, err, err_size) != 0) {
            goto pfail;
        }
    }
    *out_presets = arr;
    *out_count = count;
    return 0;
pfail:
    for (size_t i = 0; i < count; i++) {
        free(arr[i].name);
        settings_free(&arr[i].settings);
    }
    free(arr);
    return -1;
}

static int validate_entry(const dl_entry *e, const char *path, char *err, size_t err_size) {
    if (!dl_valid_segment(e->name)) {
        set_errf(err, err_size, "%s: invalid entry name '%s'", path, e->name ? e->name : "");
        return -1;
    }
    if (e->path && has_ctrl_char(e->path)) {
        set_errf(err, err_size, "%s: entry '%s' has unsafe path field", path, e->name);
        return -1;
    }
    if (!e->path) {
        if (!dl_valid_segment(e->model)) {
            set_errf(err, err_size, "%s: entry '%s' has missing or unsafe model field", path, e->name);
            return -1;
        }
        if (!dl_valid_segment(e->filename)) {
            set_errf(err, err_size, "%s: entry '%s' has missing or unsafe filename field", path, e->name);
            return -1;
        }
    } else {
        if (e->model && !dl_valid_segment(e->model)) {
            set_errf(err, err_size, "%s: entry '%s' has unsafe model field", path, e->name);
            return -1;
        }
        if (e->filename && !dl_valid_segment(e->filename)) {
            set_errf(err, err_size, "%s: entry '%s' has unsafe filename field", path, e->name);
            return -1;
        }
    }

    const int has_url  = (e->url != NULL);
    const int has_repo = (e->repo != NULL || e->revision != NULL || e->remote_path != NULL);
    if (has_url && has_repo) {
        set_errf(err, err_size, "%s: entry '%s' cannot set both url and repo/revision/remote_path", path, e->name);
        return -1;
    }
    if (has_url) {
        if (!valid_url(e->url)) {
            set_errf(err, err_size, "%s: entry '%s' has invalid url '%s' (expected http://, https://, or file:///)",
                     path, e->name, e->url);
            return -1;
        }
    } else if (has_repo) {
        if (!valid_repo(e->repo)) {
            set_errf(err, err_size, "%s: entry '%s' has missing or invalid repo field", path, e->name);
            return -1;
        }
        if (!dl_valid_segment(e->revision)) {
            set_errf(err, err_size, "%s: entry '%s' has missing or invalid revision field", path, e->name);
            return -1;
        }
        if (!dl_valid_relpath(e->remote_path)) {
            set_errf(err, err_size, "%s: entry '%s' has missing or unsafe remote_path field", path, e->name);
            return -1;
        }
    }

    const int downloadable = (has_url || has_repo || !e->path);
    if (downloadable) {
        if (!has_url && !has_repo) {
            set_errf(err, err_size, "%s: entry '%s' must specify url, repo/revision/remote_path, or local path",
                     path, e->name);
            return -1;
        }
        if (!e->has_size) {
            set_errf(err, err_size, "%s: entry '%s' is missing size field", path, e->name);
            return -1;
        }
        if (!e->has_sha256 || !dl_sha256_is_valid_hex(e->sha256)) {
            set_errf(err, err_size, "%s: entry '%s' has missing or invalid sha256 field", path, e->name);
            return -1;
        }
    } else if (e->has_sha256 && !dl_sha256_is_valid_hex(e->sha256)) {
        set_errf(err, err_size, "%s: entry '%s' has invalid sha256 field", path, e->name);
        return -1;
    }

    if (e->table && !dl_valid_segment(e->table)) {
        set_errf(err, err_size, "%s: entry '%s' has invalid table reference", path, e->name);
        return -1;
    }
    if (e->mmproj && !dl_valid_segment(e->mmproj)) {
        set_errf(err, err_size, "%s: entry '%s' has invalid mmproj reference", path, e->name);
        return -1;
    }
    for (size_t i = 0; i < e->nparts; i++) {
        if (!dl_valid_segment(e->parts[i])) {
            set_errf(err, err_size, "%s: entry '%s' has invalid part reference", path, e->name);
            return -1;
        }
    }
    return 0;
}

static int merge_family_defaults(dl_entry *e, const char *fam_name, const dl_family_defaults *fd) {
    if (!e->path && !e->model) {
        e->model = xstrdup(fam_name);
        if (!e->model) return -1;
    }
    if (!e->profile && fd->profile) {
        e->profile = xstrdup(fd->profile);
        if (!e->profile) return -1;
    }
    if (!e->runs_on && fd->runs_on) {
        e->runs_on = xstrdup(fd->runs_on);
        if (!e->runs_on) return -1;
    }
    if (!e->license && fd->license) {
        e->license = xstrdup(fd->license);
        if (!e->license) return -1;
    }
    if (!e->notes && fd->notes) {
        e->notes = xstrdup(fd->notes);
        if (!e->notes) return -1;
    }
    if (strcmp(e->kind, "model") != 0) {
        return 0;
    }
    if (!e->table && fd->table) {
        e->table = xstrdup(fd->table);
        if (!e->table) return -1;
    }
    if (!e->mmproj && fd->mmproj) {
        e->mmproj = xstrdup(fd->mmproj);
        if (!e->mmproj) return -1;
    }
    dl_settings merged_st;
    memset(&merged_st, 0, sizeof(merged_st));
    if (settings_overlay(&merged_st, &fd->settings) != 0 ||
        settings_overlay(&merged_st, &e->settings) != 0) {
        settings_free(&merged_st);
        return -1;
    }
    settings_free(&e->settings);
    e->settings = merged_st;

    if (fd->npresets > 0) {
        size_t max_p = fd->npresets + e->npresets;
        dl_preset *merged_p = (dl_preset *)calloc(max_p, sizeof(*merged_p));
        if (!merged_p) return -1;
        size_t mp = 0;
        for (size_t i = 0; i < fd->npresets; i++) {
            merged_p[mp].name = xstrdup(fd->presets[i].name);
            if (!merged_p[mp].name || settings_overlay(&merged_p[mp].settings, &fd->presets[i].settings) != 0) {
                for (size_t k = 0; k <= mp; k++) { free(merged_p[k].name); settings_free(&merged_p[k].settings); }
                free(merged_p);
                return -1;
            }
            mp++;
        }
        for (size_t i = 0; i < e->npresets; i++) {
            size_t found = mp;
            for (size_t j = 0; j < mp; j++) {
                if (strcmp(merged_p[j].name, e->presets[i].name) == 0) {
                    found = j;
                    break;
                }
            }
            if (found == mp) {
                merged_p[mp].name = xstrdup(e->presets[i].name);
                if (!merged_p[mp].name) {
                    for (size_t k = 0; k <= mp; k++) { free(merged_p[k].name); settings_free(&merged_p[k].settings); }
                    free(merged_p);
                    return -1;
                }
                mp++;
            }
            if (settings_overlay(&merged_p[found].settings, &e->presets[i].settings) != 0) {
                for (size_t k = 0; k < mp; k++) { free(merged_p[k].name); settings_free(&merged_p[k].settings); }
                free(merged_p);
                return -1;
            }
        }
        for (size_t i = 0; i < e->npresets; i++) {
            free(e->presets[i].name);
            settings_free(&e->presets[i].settings);
        }
        free(e->presets);
        e->presets = merged_p;
        e->npresets = mp;
    }
    return 0;
}

static int parse_entry_obj(const char *name, yyjson_val *obj, const char *path,
                           const char *ctx_prefix, const char *fam_name,
                           const dl_family_defaults *fd, dl_entry *e,
                           char *err, size_t err_size) {
    char ctx[384];
    snprintf(ctx, sizeof(ctx), "%s.%s", ctx_prefix, name);
    if (!dl_valid_segment(name)) {
        set_errf(err, err_size, "%s: invalid entry name '%s'", path, name);
        return -1;
    }
    if (!yyjson_is_obj(obj)) {
        set_errf(err, err_size, "%s: %s must be an object", path, ctx);
        return -1;
    }
    if (has_dup_key(obj)) {
        set_errf(err, err_size, "%s: %s contains duplicate key", path, ctx);
        return -1;
    }
    e->name = xstrdup(name);
    if (!e->name) {
        set_errf(err, err_size, "out of memory");
        return -1;
    }

    size_t idx, max;
    yyjson_val *kval, *val;
    yyjson_obj_foreach(obj, idx, max, kval, val) {
        const char *key = yyjson_get_str(kval);
        if (!key_in_table(key, k_entry_keys, sizeof(k_entry_keys) / sizeof(k_entry_keys[0]))) {
            set_errf(err, err_size, "%s: unknown key '%s' in %s", path, key, ctx);
            return -1;
        }
        if (strcmp(key, "model") == 0) {
            if (get_str_req(val, path, ctx, key, &e->model, err, err_size) != 0) return -1;
        } else if (strcmp(key, "filename") == 0) {
            if (get_str_req(val, path, ctx, key, &e->filename, err, err_size) != 0) return -1;
        } else if (strcmp(key, "path") == 0) {
            if (get_str_req(val, path, ctx, key, &e->path, err, err_size) != 0) return -1;
        } else if (strcmp(key, "url") == 0) {
            if (get_str_req(val, path, ctx, key, &e->url, err, err_size) != 0) return -1;
        } else if (strcmp(key, "repo") == 0) {
            if (get_str_req(val, path, ctx, key, &e->repo, err, err_size) != 0) return -1;
        } else if (strcmp(key, "revision") == 0) {
            if (get_str_req(val, path, ctx, key, &e->revision, err, err_size) != 0) return -1;
        } else if (strcmp(key, "remote_path") == 0) {
            if (get_str_req(val, path, ctx, key, &e->remote_path, err, err_size) != 0) return -1;
        } else if (strcmp(key, "size") == 0) {
            if (!yyjson_is_uint(val)) {
                set_errf(err, err_size, "%s: %s.size must be a non-negative integer", path, ctx);
                return -1;
            }
            e->size = yyjson_get_uint(val);
            e->has_size = 1;
        } else if (strcmp(key, "sha256") == 0) {
            if (!yyjson_is_str(val)) {
                set_errf(err, err_size, "%s: %s.sha256 must be a string", path, ctx);
                return -1;
            }
            const char *s = yyjson_get_str(val);
            if (!dl_sha256_is_valid_hex(s)) {
                set_errf(err, err_size, "%s: %s.sha256 invalid '%s'", path, ctx, s ? s : "");
                return -1;
            }
            for (size_t i = 0; i < 64u; i++) {
                e->sha256[i] = (char)tolower((unsigned char)s[i]);
            }
            e->sha256[64] = '\0';
            e->has_sha256 = 1;
        } else if (strcmp(key, "profile") == 0) {
            if (get_str_req(val, path, ctx, key, &e->profile, err, err_size) != 0) return -1;
        } else if (strcmp(key, "runs_on") == 0) {
            if (get_str_req(val, path, ctx, key, &e->runs_on, err, err_size) != 0) return -1;
        } else if (strcmp(key, "kind") == 0) {
            if (!yyjson_is_str(val)) {
                set_errf(err, err_size, "%s: %s.kind must be a string", path, ctx);
                return -1;
            }
            const char *kv = yyjson_get_str(val);
            if (strcmp(kv, "model") != 0 && strcmp(kv, "table") != 0 &&
                strcmp(kv, "mmproj") != 0 && strcmp(kv, "part") != 0) {
                set_errf(err, err_size, "%s: %s.kind invalid '%s'", path, ctx, kv);
                return -1;
            }
            if (replace_str(&e->kind, kv) != 0) {
                set_errf(err, err_size, "out of memory");
                return -1;
            }
        } else if (strcmp(key, "table") == 0) {
            if (get_str_req(val, path, ctx, key, &e->table, err, err_size) != 0) return -1;
        } else if (strcmp(key, "mmproj") == 0) {
            if (get_str_req(val, path, ctx, key, &e->mmproj, err, err_size) != 0) return -1;
        } else if (strcmp(key, "parts") == 0) {
            if (!yyjson_is_arr(val)) {
                set_errf(err, err_size, "%s: %s.parts must be an array of strings", path, ctx);
                return -1;
            }
            size_t n = yyjson_arr_size(val);
            if (n > DL_MAX_PARTS) {
                set_errf(err, err_size, "%s: %s.parts exceeds maximum (%d)", path, ctx, DL_MAX_PARTS);
                return -1;
            }
            size_t aidx, amax;
            yyjson_val *item;
            yyjson_arr_foreach(val, aidx, amax, item) {
                if (!yyjson_is_str(item)) {
                    set_errf(err, err_size, "%s: %s.parts entries must be strings", path, ctx);
                    return -1;
                }
                const char *ps = yyjson_get_str(item);
                if (!dl_valid_segment(ps)) {
                    set_errf(err, err_size, "%s: %s.parts has invalid reference '%s'", path, ctx, ps ? ps : "");
                    return -1;
                }
                e->parts[e->nparts++] = xstrdup(ps);
                if (!e->parts[e->nparts - 1u]) {
                    set_errf(err, err_size, "out of memory");
                    return -1;
                }
            }
        } else if (strcmp(key, "license") == 0) {
            if (get_str_req(val, path, ctx, key, &e->license, err, err_size) != 0) return -1;
        } else if (strcmp(key, "notes") == 0) {
            if (get_str_req(val, path, ctx, key, &e->notes, err, err_size) != 0) return -1;
        } else if (strcmp(key, "settings") == 0) {
            char sctx[400];
            snprintf(sctx, sizeof(sctx), "%s.settings", ctx);
            if (parse_settings_obj(val, path, sctx, &e->settings, err, err_size) != 0) return -1;
        } else if (strcmp(key, "presets") == 0) {
            if (parse_presets_obj(val, path, ctx, &e->presets, &e->npresets, err, err_size) != 0) return -1;
        }
    }

    if (!e->kind) {
        e->kind = xstrdup("model");
        if (!e->kind) {
            set_errf(err, err_size, "out of memory");
            return -1;
        }
    }
    if (fam_name && fd) {
        if (merge_family_defaults(e, fam_name, fd) != 0) {
            set_errf(err, err_size, "out of memory");
            return -1;
        }
    }
    return validate_entry(e, path, err, err_size);
}

static int catalog_push(dl_catalog *cat, const dl_entry *src) {
    if (cat->count == cat->cap) {
        size_t next_cap = cat->cap ? cat->cap * 2u : 16u;
        dl_entry *grown = (dl_entry *)realloc(cat->items, next_cap * sizeof(*grown));
        if (!grown) {
            return -1;
        }
        cat->items = grown;
        cat->cap = next_cap;
    }
    cat->items[cat->count++] = *src;
    return 0;
}

static int parse_family_obj(const char *fam_name, yyjson_val *obj, const char *path,
                            dl_catalog *cat, char *err, size_t err_size) {
    char ctx[256];
    snprintf(ctx, sizeof(ctx), "families.%s", fam_name);
    if (!dl_valid_segment(fam_name)) {
        set_errf(err, err_size, "%s: invalid family name '%s'", path, fam_name);
        return -1;
    }
    if (!yyjson_is_obj(obj)) {
        set_errf(err, err_size, "%s: %s must be an object", path, ctx);
        return -1;
    }
    if (has_dup_key(obj)) {
        set_errf(err, err_size, "%s: %s contains duplicate key", path, ctx);
        return -1;
    }

    dl_family_defaults fd;
    memset(&fd, 0, sizeof(fd));
    yyjson_val *files_val = NULL;

    size_t idx, max;
    yyjson_val *kval, *val;
    yyjson_obj_foreach(obj, idx, max, kval, val) {
        const char *key = yyjson_get_str(kval);
        if (!key_in_table(key, k_family_keys, sizeof(k_family_keys) / sizeof(k_family_keys[0]))) {
            set_errf(err, err_size, "%s: unknown key '%s' in %s", path, key, ctx);
            family_defaults_free(&fd);
            return -1;
        }
        if (strcmp(key, "profile") == 0) {
            if (get_str_req(val, path, ctx, key, &fd.profile, err, err_size) != 0) { family_defaults_free(&fd); return -1; }
        } else if (strcmp(key, "runs_on") == 0) {
            if (get_str_req(val, path, ctx, key, &fd.runs_on, err, err_size) != 0) { family_defaults_free(&fd); return -1; }
        } else if (strcmp(key, "table") == 0) {
            if (get_str_req(val, path, ctx, key, &fd.table, err, err_size) != 0) { family_defaults_free(&fd); return -1; }
            if (!dl_valid_segment(fd.table)) {
                set_errf(err, err_size, "%s: %s.table has invalid reference '%s'", path, ctx, fd.table);
                family_defaults_free(&fd);
                return -1;
            }
        } else if (strcmp(key, "mmproj") == 0) {
            if (get_str_req(val, path, ctx, key, &fd.mmproj, err, err_size) != 0) { family_defaults_free(&fd); return -1; }
            if (!dl_valid_segment(fd.mmproj)) {
                set_errf(err, err_size, "%s: %s.mmproj has invalid reference '%s'", path, ctx, fd.mmproj);
                family_defaults_free(&fd);
                return -1;
            }
        } else if (strcmp(key, "license") == 0) {
            if (get_str_req(val, path, ctx, key, &fd.license, err, err_size) != 0) { family_defaults_free(&fd); return -1; }
        } else if (strcmp(key, "notes") == 0) {
            if (get_str_req(val, path, ctx, key, &fd.notes, err, err_size) != 0) { family_defaults_free(&fd); return -1; }
        } else if (strcmp(key, "settings") == 0) {
            char sctx[300];
            snprintf(sctx, sizeof(sctx), "%s.settings", ctx);
            if (parse_settings_obj(val, path, sctx, &fd.settings, err, err_size) != 0) { family_defaults_free(&fd); return -1; }
        } else if (strcmp(key, "presets") == 0) {
            if (parse_presets_obj(val, path, ctx, &fd.presets, &fd.npresets, err, err_size) != 0) { family_defaults_free(&fd); return -1; }
        } else if (strcmp(key, "files") == 0) {
            files_val = val;
        }
    }

    if (!files_val || !yyjson_is_obj(files_val)) {
        set_errf(err, err_size, "%s: %s.files must be an object", path, ctx);
        family_defaults_free(&fd);
        return -1;
    }
    if (has_dup_key(files_val)) {
        set_errf(err, err_size, "%s: %s.files contains duplicate key", path, ctx);
        family_defaults_free(&fd);
        return -1;
    }

    char fctx[300];
    snprintf(fctx, sizeof(fctx), "%s.files", ctx);
    size_t fidx, fmax;
    yyjson_val *fk, *fv;
    yyjson_obj_foreach(files_val, fidx, fmax, fk, fv) {
        const char *name = yyjson_get_str(fk);
        if (dl_catalog_find(cat, name) != NULL) {
            set_errf(err, err_size, "%s: duplicate entry '%s'", path, name);
            family_defaults_free(&fd);
            return -1;
        }
        dl_entry cur;
        memset(&cur, 0, sizeof(cur));
        if (parse_entry_obj(name, fv, path, fctx, fam_name, &fd, &cur, err, err_size) != 0) {
            entry_free(&cur);
            family_defaults_free(&fd);
            return -1;
        }
        if (catalog_push(cat, &cur) != 0) {
            entry_free(&cur);
            family_defaults_free(&fd);
            set_errf(err, err_size, "out of memory");
            return -1;
        }
    }

    family_defaults_free(&fd);
    return 0;
}

int dl_catalog_load(const char *path, dl_catalog *cat, char *err, size_t err_size) {
    memset(cat, 0, sizeof(*cat));
    if (!path || path[0] == '\0') {
        set_errf(err, err_size, "empty config path");
        return -1;
    }

    FILE *fp = fopen(path, "rb");
    if (!fp) {
        set_errf(err, err_size, "cannot open config '%s': %s", path, strerror(errno));
        return -1;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        set_errf(err, err_size, "cannot seek config '%s'", path);
        return -1;
    }
    long fsz = ftell(fp);
    if (fsz < 0 || fsz > 16 * 1024 * 1024L) {
        fclose(fp);
        set_errf(err, err_size, "invalid config file size for '%s'", path);
        return -1;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        set_errf(err, err_size, "cannot rewind config '%s'", path);
        return -1;
    }
    size_t len = (size_t)fsz;
    char *buf = (char *)malloc(len + 1u);
    if (!buf) {
        fclose(fp);
        set_errf(err, err_size, "out of memory");
        return -1;
    }
    if (len > 0 && fread(buf, 1, len, fp) != len) {
        free(buf);
        fclose(fp);
        set_errf(err, err_size, "read error in '%s'", path);
        return -1;
    }
    fclose(fp);
    buf[len] = '\0';

    yyjson_read_err jerr;
    yyjson_doc *doc = yyjson_read_opts(buf, len, YYJSON_READ_NOFLAG, NULL, &jerr);
    free(buf);
    if (!doc) {
        set_errf(err, err_size, "%s: JSON parse error at byte %zu: %s",
                 path, jerr.pos, jerr.msg ? jerr.msg : "invalid JSON");
        return -1;
    }

    yyjson_val *root = yyjson_doc_get_root(doc);
    if (!yyjson_is_obj(root)) {
        set_errf(err, err_size, "%s: root must be a JSON object", path);
        yyjson_doc_free(doc);
        return -1;
    }
    if (has_dup_key(root)) {
        set_errf(err, err_size, "%s: root contains duplicate key", path);
        yyjson_doc_free(doc);
        return -1;
    }

    int has_version = 0;
    size_t idx, max;
    yyjson_val *kval, *val;
    yyjson_obj_foreach(root, idx, max, kval, val) {
        const char *key = yyjson_get_str(kval);
        if (!key_in_table(key, k_root_keys, sizeof(k_root_keys) / sizeof(k_root_keys[0]))) {
            set_errf(err, err_size, "%s: unknown root key '%s'", path, key);
            goto fail;
        }
        if (strcmp(key, "version") == 0) {
            if (!yyjson_is_uint(val) || yyjson_get_uint(val) != 1u) {
                set_errf(err, err_size, "%s: version must be integer 1", path);
                goto fail;
            }
            cat->version = 1;
            has_version = 1;
        } else if (strcmp(key, "default_model") == 0) {
            if (get_str_req(val, path, "root", key, &cat->default_model, err, err_size) != 0) goto fail;
        } else if (strcmp(key, "models_dir") == 0) {
            if (get_str_req(val, path, "root", key, &cat->models_dir, err, err_size) != 0) goto fail;
            if (has_bad_char(cat->models_dir)) {
                set_errf(err, err_size, "%s: root.models_dir contains unsafe characters", path);
                goto fail;
            }
        } else if (strcmp(key, "server") == 0) {
            if (parse_server_obj(val, path, &cat->server, err, err_size) != 0) goto fail;
        } else if (strcmp(key, "families") == 0) {
            if (!yyjson_is_obj(val)) {
                set_errf(err, err_size, "%s: families must be an object", path);
                goto fail;
            }
            if (has_dup_key(val)) {
                set_errf(err, err_size, "%s: families contains duplicate key", path);
                goto fail;
            }
            size_t faidx, famax;
            yyjson_val *fak, *fav;
            yyjson_obj_foreach(val, faidx, famax, fak, fav) {
                const char *fam_name = yyjson_get_str(fak);
                if (parse_family_obj(fam_name, fav, path, cat, err, err_size) != 0) {
                    goto fail;
                }
            }
        } else if (strcmp(key, "models") == 0) {
            if (!yyjson_is_obj(val)) {
                set_errf(err, err_size, "%s: models must be an object", path);
                goto fail;
            }
            if (has_dup_key(val)) {
                set_errf(err, err_size, "%s: models contains duplicate key", path);
                goto fail;
            }
            size_t midx, mmax;
            yyjson_val *mk, *mv;
            yyjson_obj_foreach(val, midx, mmax, mk, mv) {
                const char *name = yyjson_get_str(mk);
                if (dl_catalog_find(cat, name) != NULL) {
                    set_errf(err, err_size, "%s: duplicate entry '%s'", path, name);
                    goto fail;
                }
                dl_entry cur;
                memset(&cur, 0, sizeof(cur));
                if (parse_entry_obj(name, mv, path, "models", NULL, NULL, &cur, err, err_size) != 0) {
                    entry_free(&cur);
                    goto fail;
                }
                if (catalog_push(cat, &cur) != 0) {
                    entry_free(&cur);
                    set_errf(err, err_size, "out of memory");
                    goto fail;
                }
            }
        }
    }

    yyjson_doc_free(doc);

    if (!has_version) {
        set_errf(err, err_size, "%s: missing required root key 'version'", path);
        dl_catalog_free(cat);
        return -1;
    }

    // Verify cross-references (table, mmproj, parts, and default_model).
    for (size_t i = 0; i < cat->count; i++) {
        const dl_entry *e = &cat->items[i];
        if (e->table) {
            if (strcmp(e->table, e->name) == 0 || !dl_catalog_find(cat, e->table)) {
                set_errf(err, err_size, "%s: entry '%s' references unknown table '%s'", path, e->name, e->table);
                dl_catalog_free(cat);
                return -1;
            }
        }
        if (e->mmproj) {
            if (strcmp(e->mmproj, e->name) == 0 || !dl_catalog_find(cat, e->mmproj)) {
                set_errf(err, err_size, "%s: entry '%s' references unknown mmproj '%s'", path, e->name, e->mmproj);
                dl_catalog_free(cat);
                return -1;
            }
        }
        for (size_t j = 0; j < e->nparts; j++) {
            if (strcmp(e->parts[j], e->name) == 0 || !dl_catalog_find(cat, e->parts[j])) {
                set_errf(err, err_size, "%s: entry '%s' references unknown part '%s'", path, e->name, e->parts[j]);
                dl_catalog_free(cat);
                return -1;
            }
        }
    }
    if (cat->default_model && cat->count > 0 &&
        strchr(cat->default_model, '/') == NULL &&
        dl_valid_segment(cat->default_model) &&
        !dl_catalog_find(cat, cat->default_model)) {
        set_errf(err, err_size, "%s: default_model '%s' is not defined in families or models", path, cat->default_model);
        dl_catalog_free(cat);
        return -1;
    }
    return 0;

fail:
    yyjson_doc_free(doc);
    dl_catalog_free(cat);
    return -1;
}

static int try_readable_path(const char *cand, char *out, size_t out_size) {
    if (!cand || cand[0] == '\0') {
        return 0;
    }
    if (strlen(cand) >= out_size) {
        return 0;
    }
    if (access(cand, R_OK) == 0) {
        snprintf(out, out_size, "%s", cand);
        return 1;
    }
    return 0;
}

int dl_config_resolve_path(const char *explicit_path, char *out, size_t out_size,
                           int *is_explicit, char *err, size_t err_size) {
    if (is_explicit) {
        *is_explicit = 0;
    }
    if (!out || out_size == 0) {
        set_errf(err, err_size, "invalid output buffer");
        return -1;
    }
    out[0] = '\0';

    if (explicit_path && explicit_path[0] != '\0') {
        if (is_explicit) *is_explicit = 1;
        if (try_readable_path(explicit_path, out, out_size)) {
            return 0;
        }
        set_errf(err, err_size, "cannot read config file '%s'", explicit_path);
        return -1;
    }

    const char *env = getenv("SLUICE_CONFIG_FILE");
    if (env && env[0] != '\0') {
        if (is_explicit) *is_explicit = 1;
        if (try_readable_path(env, out, out_size)) {
            return 0;
        }
        set_errf(err, err_size, "cannot read SLUICE_CONFIG_FILE '%s'", env);
        return -1;
    }

    char cand[PATH_MAX];
    const char *xdg = getenv("XDG_CONFIG_HOME");
    if (xdg && xdg[0] != '\0') {
        int w = snprintf(cand, sizeof(cand), "%s/sluice/config.json", xdg);
        if (w > 0 && (size_t)w < sizeof(cand) && try_readable_path(cand, out, out_size)) {
            return 0;
        }
    } else {
        const char *home = getenv("HOME");
        if (home && home[0] != '\0') {
            int w = snprintf(cand, sizeof(cand), "%s/.config/sluice/config.json", home);
            if (w > 0 && (size_t)w < sizeof(cand) && try_readable_path(cand, out, out_size)) {
                return 0;
            }
        }
    }

    char exe[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1u);
    if (n > 0) {
        exe[n] = '\0';
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = '\0';
            int w = snprintf(cand, sizeof(cand), "%s/../share/sluice/config.json", exe);
            if (w > 0 && (size_t)w < sizeof(cand) && try_readable_path(cand, out, out_size)) {
                return 0;
            }
        }
    }

#ifdef SLUICE_CATALOG_SRC_DIR
    {
        int w = snprintf(cand, sizeof(cand), "%s/config.json", SLUICE_CATALOG_SRC_DIR);
        if (w > 0 && (size_t)w < sizeof(cand) && try_readable_path(cand, out, out_size)) {
            return 0;
        }
    }
    if (try_readable_path("catalog/config.json", out, out_size)) {
        return 0;
    }
#endif

    set_errf(err, err_size, "cannot find config.json");
    return -1;
}

int dl_config_default_path(char *out, size_t out_size) {
    int is_explicit = 0;
    return dl_config_resolve_path(NULL, out, out_size, &is_explicit, NULL, 0);
}

int dl_catalog_default_path(char *out, size_t out_size) {
    return dl_config_default_path(out, out_size);
}
