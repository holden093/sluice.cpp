// Pinned model catalog parser and path safety checks for sluice-download.
#define _POSIX_C_SOURCE 200809L

#include "catalog.h"
#include "sha256.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void set_err(char *err, size_t err_size, const char *msg) {
    if (err && err_size > 0) {
        snprintf(err, err_size, "%s", msg);
    }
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

static char *trim_inplace(char *s) {
    while (*s != '\0' && isspace((unsigned char)*s)) {
        s++;
    }
    size_t n = strlen(s);
    while (n > 0 && isspace((unsigned char)s[n - 1u])) {
        s[--n] = '\0';
    }
    return s;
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

static int parse_u64_strict(const char *s, uint64_t *out) {
    if (!s || s[0] == '\0') {
        return -1;
    }
    uint64_t val = 0;
    for (size_t i = 0; s[i] != '\0'; i++) {
        if (s[i] < '0' || s[i] > '9') {
            return -1;
        }
        uint64_t d = (uint64_t)(s[i] - '0');
        if (val > (UINT64_MAX - d) / 10u) {
            return -1;
        }
        val = val * 10u + d;
    }
    *out = val;
    return 0;
}

static void entry_free(dl_entry *e) {
    free(e->name);
    free(e->model);
    free(e->filename);
    free(e->repo);
    free(e->revision);
    free(e->remote_path);
    free(e->profile);
    free(e->runs_on);
    free(e->kind);
    free(e->table);
    for (size_t i = 0; i < e->nparts; i++) {
        free(e->parts[i]);
    }
    free(e->license);
    free(e->notes);
    memset(e, 0, sizeof(*e));
}

void dl_catalog_free(dl_catalog *cat) {
    if (!cat) {
        return;
    }
    for (size_t i = 0; i < cat->count; i++) {
        entry_free(&cat->items[i]);
    }
    free(cat->items);
    cat->items = NULL;
    cat->count = 0;
    cat->cap = 0;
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

static int validate_entry(const dl_entry *e, const char *path, size_t line_no, char *err, size_t err_size) {
    char msg[512];
    if (!dl_valid_segment(e->name)) {
        snprintf(msg, sizeof(msg), "%s: invalid entry name near line %zu", path, line_no);
        set_err(err, err_size, msg);
        return -1;
    }
    if (!dl_valid_segment(e->model)) {
        snprintf(msg, sizeof(msg), "%s: entry '%s' has missing or unsafe model field", path, e->name);
        set_err(err, err_size, msg);
        return -1;
    }
    if (!dl_valid_segment(e->filename)) {
        snprintf(msg, sizeof(msg), "%s: entry '%s' has missing or unsafe filename field", path, e->name);
        set_err(err, err_size, msg);
        return -1;
    }
    if (!valid_repo(e->repo)) {
        snprintf(msg, sizeof(msg), "%s: entry '%s' has missing or invalid repo field", path, e->name);
        set_err(err, err_size, msg);
        return -1;
    }
    if (!dl_valid_segment(e->revision)) {
        snprintf(msg, sizeof(msg), "%s: entry '%s' has missing or invalid revision field", path, e->name);
        set_err(err, err_size, msg);
        return -1;
    }
    if (!dl_valid_relpath(e->remote_path)) {
        snprintf(msg, sizeof(msg), "%s: entry '%s' has missing or unsafe remote_path field", path, e->name);
        set_err(err, err_size, msg);
        return -1;
    }
    if (!dl_sha256_is_valid_hex(e->sha256)) {
        snprintf(msg, sizeof(msg), "%s: entry '%s' has missing or invalid sha256 field", path, e->name);
        set_err(err, err_size, msg);
        return -1;
    }
    if (e->table && !dl_valid_segment(e->table)) {
        snprintf(msg, sizeof(msg), "%s: entry '%s' has invalid table reference", path, e->name);
        set_err(err, err_size, msg);
        return -1;
    }
    for (size_t i = 0; i < e->nparts; i++) {
        if (!dl_valid_segment(e->parts[i])) {
            snprintf(msg, sizeof(msg), "%s: entry '%s' has invalid part reference", path, e->name);
            set_err(err, err_size, msg);
            return -1;
        }
    }
    return 0;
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

static int replace_str(char **slot, const char *val) {
    char *dup = xstrdup(val);
    if (!dup) {
        return -1;
    }
    free(*slot);
    *slot = dup;
    return 0;
}

int dl_catalog_load(const char *path, dl_catalog *cat, char *err, size_t err_size) {
    memset(cat, 0, sizeof(*cat));
    FILE *fp = fopen(path, "r");
    if (!fp) {
        char msg[512];
        snprintf(msg, sizeof(msg), "cannot open catalog '%s': %s", path, strerror(errno));
        set_err(err, err_size, msg);
        return -1;
    }

    char line[4096];
    size_t line_no = 0;
    int in_entry = 0;
    dl_entry cur;
    memset(&cur, 0, sizeof(cur));
    int has_size = 0;

    while (fgets(line, (int)sizeof(line), fp)) {
        line_no++;
        size_t len = strlen(line);
        if (len == sizeof(line) - 1u && line[len - 1u] != '\n' && !feof(fp)) {
            char msg[512];
            snprintf(msg, sizeof(msg), "%s:%zu: line too long", path, line_no);
            set_err(err, err_size, msg);
            goto fail;
        }
        char *s = trim_inplace(line);
        if (s[0] == '\0' || s[0] == '#') {
            continue;
        }
        if (s[0] == '[') {
            if (in_entry) {
                if (!has_size) {
                    char msg[512];
                    snprintf(msg, sizeof(msg), "%s: entry '%s' is missing size field", path, cur.name);
                    set_err(err, err_size, msg);
                    goto fail;
                }
                if (validate_entry(&cur, path, line_no, err, err_size) != 0) {
                    goto fail;
                }
                if (!cur.kind) {
                    cur.kind = xstrdup("model");
                }
                if (catalog_push(cat, &cur) != 0) {
                    set_err(err, err_size, "out of memory");
                    goto fail;
                }
                memset(&cur, 0, sizeof(cur));
                has_size = 0;
            }
            size_t slen = strlen(s);
            if (slen < 9u || s[slen - 1u] != ']' || strncmp(s, "[entry ", 7) != 0) {
                char msg[512];
                snprintf(msg, sizeof(msg), "%s:%zu: invalid section header", path, line_no);
                set_err(err, err_size, msg);
                goto fail;
            }
            s[slen - 1u] = '\0';
            char *name = trim_inplace(s + 7);
            if (!dl_valid_segment(name)) {
                char msg[512];
                snprintf(msg, sizeof(msg), "%s:%zu: invalid entry name '%s'", path, line_no, name);
                set_err(err, err_size, msg);
                goto fail;
            }
            if (dl_catalog_find(cat, name) != NULL) {
                char msg[512];
                snprintf(msg, sizeof(msg), "%s:%zu: duplicate entry '%s'", path, line_no, name);
                set_err(err, err_size, msg);
                goto fail;
            }
            cur.name = xstrdup(name);
            if (!cur.name) {
                set_err(err, err_size, "out of memory");
                goto fail;
            }
            in_entry = 1;
            continue;
        }

        if (!in_entry) {
            char msg[512];
            snprintf(msg, sizeof(msg), "%s:%zu: key-value pair outside [entry NAME]", path, line_no);
            set_err(err, err_size, msg);
            goto fail;
        }

        char *eq = strchr(s, '=');
        if (!eq) {
            char msg[512];
            snprintf(msg, sizeof(msg), "%s:%zu: expected 'key = value'", path, line_no);
            set_err(err, err_size, msg);
            goto fail;
        }
        *eq = '\0';
        char *key = trim_inplace(s);
        char *val = trim_inplace(eq + 1);

        if (strcmp(key, "model") == 0) {
            if (replace_str(&cur.model, val) != 0) { set_err(err, err_size, "out of memory"); goto fail; }
        } else if (strcmp(key, "filename") == 0) {
            if (replace_str(&cur.filename, val) != 0) { set_err(err, err_size, "out of memory"); goto fail; }
        } else if (strcmp(key, "repo") == 0) {
            if (replace_str(&cur.repo, val) != 0) { set_err(err, err_size, "out of memory"); goto fail; }
        } else if (strcmp(key, "revision") == 0) {
            if (replace_str(&cur.revision, val) != 0) { set_err(err, err_size, "out of memory"); goto fail; }
        } else if (strcmp(key, "remote_path") == 0) {
            if (replace_str(&cur.remote_path, val) != 0) { set_err(err, err_size, "out of memory"); goto fail; }
        } else if (strcmp(key, "size") == 0) {
            if (parse_u64_strict(val, &cur.size) != 0) {
                char msg[512];
                snprintf(msg, sizeof(msg), "%s:%zu: invalid size '%s'", path, line_no, val);
                set_err(err, err_size, msg);
                goto fail;
            }
            has_size = 1;
        } else if (strcmp(key, "sha256") == 0) {
            if (!dl_sha256_is_valid_hex(val)) {
                char msg[512];
                snprintf(msg, sizeof(msg), "%s:%zu: invalid sha256 '%s'", path, line_no, val);
                set_err(err, err_size, msg);
                goto fail;
            }
            for (size_t i = 0; i < 64u; i++) {
                cur.sha256[i] = (char)tolower((unsigned char)val[i]);
            }
            cur.sha256[64] = '\0';
        } else if (strcmp(key, "profile") == 0) {
            if (replace_str(&cur.profile, val) != 0) { set_err(err, err_size, "out of memory"); goto fail; }
        } else if (strcmp(key, "runs_on") == 0) {
            if (replace_str(&cur.runs_on, val) != 0) { set_err(err, err_size, "out of memory"); goto fail; }
        } else if (strcmp(key, "kind") == 0) {
            if (strcmp(val, "model") != 0 && strcmp(val, "table") != 0 && strcmp(val, "part") != 0) {
                char msg[512];
                snprintf(msg, sizeof(msg), "%s:%zu: invalid kind '%s'", path, line_no, val);
                set_err(err, err_size, msg);
                goto fail;
            }
            if (replace_str(&cur.kind, val) != 0) { set_err(err, err_size, "out of memory"); goto fail; }
        } else if (strcmp(key, "table") == 0) {
            if (replace_str(&cur.table, val) != 0) { set_err(err, err_size, "out of memory"); goto fail; }
        } else if (strcmp(key, "part") == 0) {
            if (cur.nparts >= DL_MAX_PARTS) {
                char msg[512];
                snprintf(msg, sizeof(msg), "%s:%zu: too many parts for '%s'", path, line_no, cur.name);
                set_err(err, err_size, msg);
                goto fail;
            }
            char *pdup = xstrdup(val);
            if (!pdup) { set_err(err, err_size, "out of memory"); goto fail; }
            cur.parts[cur.nparts++] = pdup;
        } else if (strcmp(key, "license") == 0) {
            if (replace_str(&cur.license, val) != 0) { set_err(err, err_size, "out of memory"); goto fail; }
        } else if (strcmp(key, "notes") == 0) {
            if (replace_str(&cur.notes, val) != 0) { set_err(err, err_size, "out of memory"); goto fail; }
        } else {
            char msg[512];
            snprintf(msg, sizeof(msg), "%s:%zu: unknown key '%s'", path, line_no, key);
            set_err(err, err_size, msg);
            goto fail;
        }
    }

    if (ferror(fp)) {
        char msg[512];
        snprintf(msg, sizeof(msg), "read error in '%s'", path);
        set_err(err, err_size, msg);
        goto fail;
    }

    if (in_entry) {
        if (!has_size) {
            char msg[512];
            snprintf(msg, sizeof(msg), "%s: entry '%s' is missing size field", path, cur.name);
            set_err(err, err_size, msg);
            goto fail;
        }
        if (validate_entry(&cur, path, line_no, err, err_size) != 0) {
            goto fail;
        }
        if (!cur.kind) {
            cur.kind = xstrdup("model");
        }
        if (catalog_push(cat, &cur) != 0) {
            set_err(err, err_size, "out of memory");
            goto fail;
        }
        memset(&cur, 0, sizeof(cur));
    }

    fclose(fp);

    // Verify cross-references (table and part entries exist and are not self-references).
    for (size_t i = 0; i < cat->count; i++) {
        const dl_entry *e = &cat->items[i];
        if (e->table) {
            if (strcmp(e->table, e->name) == 0 || !dl_catalog_find(cat, e->table)) {
                char msg[512];
                snprintf(msg, sizeof(msg), "%s: entry '%s' references unknown table '%s'", path, e->name, e->table);
                set_err(err, err_size, msg);
                dl_catalog_free(cat);
                return -1;
            }
        }
        for (size_t j = 0; j < e->nparts; j++) {
            if (strcmp(e->parts[j], e->name) == 0 || !dl_catalog_find(cat, e->parts[j])) {
                char msg[512];
                snprintf(msg, sizeof(msg), "%s: entry '%s' references unknown part '%s'", path, e->name, e->parts[j]);
                set_err(err, err_size, msg);
                dl_catalog_free(cat);
                return -1;
            }
        }
    }
    return 0;

fail:
    entry_free(&cur);
    fclose(fp);
    dl_catalog_free(cat);
    return -1;
}

int dl_catalog_default_path(char *out, size_t out_size) {
    const char *env = getenv("SLUICE_CATALOG_FILE");
    if (env && env[0] != '\0') {
        if (access(env, R_OK) == 0 && snprintf(out, out_size, "%s", env) < (int)out_size) {
            return 0;
        }
        return -1;
    }

    char exe[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1u);
    if (n > 0) {
        exe[n] = '\0';
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = '\0';
            int w = snprintf(out, out_size, "%s/../share/sluice/catalog/models.catalog", exe);
            if (w > 0 && (size_t)w < out_size && access(out, R_OK) == 0) {
                return 0;
            }
        }
    }

#ifdef SLUICE_CATALOG_SRC_DIR
    {
        int w = snprintf(out, out_size, "%s/models.catalog", SLUICE_CATALOG_SRC_DIR);
        if (w > 0 && (size_t)w < out_size && access(out, R_OK) == 0) {
            return 0;
        }
    }
#endif

    if (access("catalog/models.catalog", R_OK) == 0 &&
        snprintf(out, out_size, "%s", "catalog/models.catalog") < (int)out_size) {
        return 0;
    }
    return -1;
}
