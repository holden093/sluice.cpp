#include "profile.h"

#include "util.h"

#include <ctype.h>
#include <stdarg.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef enum { K_NUM, K_WHOLE, K_BOOL, K_STR } key_kind;

static const struct {
    const char *name;
    key_kind kind;
} keys[PK_N] = {
    [PK_TEMP] = {"temp", K_NUM},
    [PK_TOP_K] = {"top_k", K_WHOLE},
    [PK_TOP_P] = {"top_p", K_NUM},
    [PK_MIN_P] = {"min_p", K_NUM},
    [PK_PRESENCE] = {"presence_penalty", K_NUM},
    [PK_DRAFT_MAX] = {"draft_max", K_WHOLE},
    [PK_CACHE_MIB] = {"cache_mib", K_WHOLE},
    [PK_THINK] = {"think", K_BOOL},
    [PK_USER_PREFIX] = {"chat.user_prefix", K_STR},
    [PK_USER_SUFFIX] = {"chat.user_suffix", K_STR},
    [PK_ASSISTANT_PREFIX] = {"chat.assistant_prefix", K_STR},
    [PK_THINK_ON] = {"chat.think_on", K_STR},
    [PK_THINK_OFF] = {"chat.think_off", K_STR},
    [PK_STOP_TOKENS] = {"stop_tokens", K_STR},
    [PK_SYSTEM_PREFIX] = {"chat.system_prefix", K_STR},
    [PK_SYSTEM_SUFFIX] = {"chat.system_suffix", K_STR},
    [PK_ASSISTANT_SUFFIX] = {"chat.assistant_suffix", K_STR},
    [PK_THINK_CLOSE] = {"chat.think_close", K_STR},
    [PK_TOOL_SUPPORTED] = {"tool.supported", K_STR},
    [PK_TOOL_SYSTEM_HEAD] = {"tool.system_head", K_STR},
    [PK_TOOL_ITEM_PREFIX] = {"tool.item_prefix", K_STR},
    [PK_TOOL_SYSTEM_TAIL] = {"tool.system_tail", K_STR},
    [PK_TOOL_SYSTEM_JOIN] = {"tool.system_join", K_STR},
    [PK_TOOL_CALL_OPEN] = {"tool.call_open", K_STR},
    [PK_TOOL_CALL_CLOSE] = {"tool.call_close", K_STR},
    [PK_TOOL_FUNCTION_OPEN] = {"tool.function_open", K_STR},
    [PK_TOOL_FUNCTION_CLOSE] = {"tool.function_close", K_STR},
    [PK_TOOL_PARAM_OPEN] = {"tool.param_open", K_STR},
    [PK_TOOL_PARAM_CLOSE] = {"tool.param_close", K_STR},
    [PK_TOOL_NAME_END] = {"tool.name_end", K_STR},
    [PK_TOOL_RESPONSE_TURN] = {"tool.response_turn", K_STR},
    [PK_TOOL_RESPONSE_OPEN] = {"tool.response_open", K_STR},
    [PK_TOOL_RESPONSE_CLOSE] = {"tool.response_close", K_STR},
};

const char *profile_key_name(int key) { return keys[key].name; }

typedef struct {
    int preset; // -1 for the top level
    int key;
    double num;
    char *str;
} pentry;

struct profile {
    char **presets;
    int n_presets;
    pentry *e;
    int n_e;
};

static void fail(char *err, size_t errsz, const char *name, int line, const char *fmt, ...) __attribute__((format(printf, 5, 6)));
static void fail(char *err, size_t errsz, const char *name, int line, const char *fmt, ...) {
    int n = snprintf(err, errsz, "%s:%d: ", name, line);
    va_list ap;
    va_start(ap, fmt);
    if (n > 0 && (size_t)n < errsz) vsnprintf(err + n, errsz - (size_t)n, fmt, ap);
    va_end(ap);
}

static char *trim(char *s) {
    while (isspace((unsigned char)*s)) s++;
    char *e = s + strlen(s);
    while (e > s && isspace((unsigned char)e[-1])) *--e = 0;
    return s;
}

// Backslash escapes in string values: \n, \t and \\. Returns NULL (and the offending character in *bad) on any other.
static char *unescape(const char *s, char *bad) {
    char *out = xmalloc(strlen(s) + 1), *w = out;
    for (; *s; s++) {
        if (*s != '\\') { *w++ = *s; continue; }
        s++;
        if (*s == 'n') *w++ = '\n';
        else if (*s == 't') *w++ = '\t';
        else if (*s == '\\') *w++ = '\\';
        else { *bad = *s; free(out); return NULL; }
    }
    *w = 0;
    return out;
}

static int find_key(const char *name) {
    for (int i = 0; i < PK_N; i++) if (!strcmp(keys[i].name, name)) return i;
    return -1;
}

void profile_free(profile *p) {
    if (!p) return;
    for (int i = 0; i < p->n_presets; i++) free(p->presets[i]);
    for (int i = 0; i < p->n_e; i++) free(p->e[i].str);
    free(p->presets);
    free(p->e);
    free(p);
}

int profile_n_presets(const profile *p) { return p->n_presets; }
const char *profile_preset_name(const profile *p, int i) { return p->presets[i]; }

int profile_find_preset(const profile *p, const char *name) {
    for (int i = 0; i < p->n_presets; i++) if (!strcmp(p->presets[i], name)) return i;
    return -1;
}

profile *profile_parse(const char *text, const char *name, char *err, size_t errsz) {
    profile *p = xcalloc(1, sizeof *p);
    int cap_e = 0, section = -1, line_no = 0;
    const char *cur = text;
    while (*cur) {
        const char *nl = strchr(cur, '\n');
        size_t len = nl ? (size_t)(nl - cur) : strlen(cur);
        char *line = xmalloc(len + 1);
        memcpy(line, cur, len);
        line[len] = 0;
        cur += len + (nl ? 1 : 0);
        line_no++;

        char *s = trim(line);
        if (!*s || *s == '#') { free(line); continue; }

        if (*s == '[') {
            char *close = strchr(s, ']');
            if (!close || close[1]) { fail(err, errsz, name, line_no, "section header without ']'"); goto bad; }
            *close = 0;
            char *head = trim(s + 1);
            if (strncmp(head, "preset", 6) || (head[6] && !isspace((unsigned char)head[6]))) {
                fail(err, errsz, name, line_no, "unknown section '[%s]'", head);
                goto bad;
            }
            char *pname = trim(head + 6);
            if (!*pname) { fail(err, errsz, name, line_no, "preset name missing"); goto bad; }
            if (profile_find_preset(p, pname) >= 0) { fail(err, errsz, name, line_no, "duplicate preset '%s'", pname); goto bad; }
            p->presets = realloc(p->presets, (size_t)(p->n_presets + 1) * sizeof *p->presets);
            if (!p->presets) die("out of memory");
            p->presets[p->n_presets] = xstrdup(pname);
            section = p->n_presets++;
            free(line);
            continue;
        }

        char *eq = strchr(s, '=');
        if (!eq) { fail(err, errsz, name, line_no, "expected 'key = value'"); goto bad; }
        *eq = 0;
        char *key = trim(s), *val = trim(eq + 1);
        if (!*key) { fail(err, errsz, name, line_no, "empty key"); goto bad; }
        const int k = find_key(key);
        if (k < 0) { fail(err, errsz, name, line_no, "unknown key '%s'", key); goto bad; }
        if (section >= 0 && keys[k].kind == K_STR) { fail(err, errsz, name, line_no, "%s is not allowed in a preset", key); goto bad; }
        for (int i = 0; i < p->n_e; i++)
            if (p->e[i].preset == section && p->e[i].key == k) { fail(err, errsz, name, line_no, "duplicate key '%s'", key); goto bad; }
        if (!*val) { fail(err, errsz, name, line_no, "%s: empty value", key); goto bad; }

        pentry ent = {.preset = section, .key = k};
        if (keys[k].kind == K_STR) {
            char bad_ch = 0;
            ent.str = unescape(val, &bad_ch);
            if (!ent.str) { fail(err, errsz, name, line_no, "%s: unknown escape '\\%c'", key, bad_ch); goto bad; }
        } else if (keys[k].kind == K_BOOL) {
            if (!strcmp(val, "on")) ent.num = 1;
            else if (!strcmp(val, "off")) ent.num = 0;
            else { fail(err, errsz, name, line_no, "%s: '%s' must be on or off", key, val); goto bad; }
        } else {
            char *end;
            ent.num = strtod(val, &end);
            if (*end || !isfinite(ent.num)) { fail(err, errsz, name, line_no, "%s: '%s' is not a number", key, val); goto bad; }
            if (keys[k].kind == K_WHOLE && (ent.num != floor(ent.num) || ent.num < 0)) {
                fail(err, errsz, name, line_no, "%s: '%s' must be a whole number", key, val);
                goto bad;
            }
        }
        if (p->n_e == cap_e) {
            cap_e = cap_e ? 2 * cap_e : 32;
            p->e = realloc(p->e, (size_t)cap_e * sizeof *p->e);
            if (!p->e) die("out of memory");
        }
        p->e[p->n_e++] = ent;
        free(line);
        continue;
    bad:
        free(line);
        profile_free(p);
        return NULL;
    }
    return p;
}

void settings_set_num(settings *st, int key, double v, const char *src) {
    setting *s = &st->v[key];
    s->set = 1;
    s->num = v;
    snprintf(s->src, sizeof s->src, "%s", src);
}

static void set_str(settings *st, int key, const char *v, const char *src) {
    setting *s = &st->v[key];
    free(s->str);
    s->str = xstrdup(v);
    s->set = 1;
    snprintf(s->src, sizeof s->src, "%s", src);
}

void settings_init(settings *st) {
    memset(st, 0, sizeof *st);
    settings_set_num(st, PK_TEMP, 1, "built-in fallback");
    settings_set_num(st, PK_TOP_K, 0, "built-in fallback");
    settings_set_num(st, PK_TOP_P, 1, "built-in fallback");
    settings_set_num(st, PK_MIN_P, 0, "built-in fallback");
    settings_set_num(st, PK_PRESENCE, 0, "built-in fallback");
    settings_set_num(st, PK_DRAFT_MAX, 0, "built-in fallback");
    settings_set_num(st, PK_CACHE_MIB, 6144, "built-in fallback");
    settings_set_num(st, PK_THINK, 1, "built-in fallback");
}

void settings_free(settings *st) {
    for (int i = 0; i < PK_N; i++) free(st->v[i].str);
    memset(st, 0, sizeof *st);
}

void settings_apply(settings *st, const profile *p, int preset, const char *file) {
    char src[sizeof st->v[0].src];
    if (preset < 0) snprintf(src, sizeof src, "%s [default]", file);
    else snprintf(src, sizeof src, "%s [preset %s]", file, p->presets[preset]);
    for (int i = 0; i < p->n_e; i++) {
        const pentry *e = &p->e[i];
        if (e->preset != preset) continue;
        if (keys[e->key].kind == K_STR) set_str(st, e->key, e->str, src);
        else settings_set_num(st, e->key, e->num, src);
    }
}

void settings_apply_gguf(settings *st, const gguf *g) {
    static const struct {
        const char *key;
        int setting;
        int whole;
    } map[] = {{"general.sampling.temp", PK_TEMP, 0}, {"general.sampling.top_k", PK_TOP_K, 1},
               {"general.sampling.top_p", PK_TOP_P, 0}, {"general.sampling.min_p", PK_MIN_P, 0}};
    for (size_t i = 0; i < sizeof map / sizeof *map; i++) {
        const gguf_kv *kv = gguf_find_kv(g, map[i].key);
        if (!kv) continue;
        double v;
        if (kv->type == 6) { float f; memcpy(&f, kv->data, 4); v = f; }
        else if (kv->type == 4) { uint32_t u; memcpy(&u, kv->data, 4); v = u; }
        else if (kv->type == 5) { int32_t u; memcpy(&u, kv->data, 4); v = u; }
        else { fprintf(stderr, "warning: ignoring GGUF key %s: unexpected value type %u\n", map[i].key, kv->type); continue; }
        char src[200];
        snprintf(src, sizeof src, "gguf %s", map[i].key);
        settings_set_num(st, map[i].setting, v, src);
    }
}

static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = xmalloc((size_t)n + 1);
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) die_errno("read %s", path);
    fclose(f);
    buf[n] = 0;
    return buf;
}

static int safe_name(const char *s) { return *s && *s != '.' && !strchr(s, '/'); }

static void list_presets(const profile *p, char *out, size_t cap) {
    out[0] = 0;
    for (int i = 0; i < p->n_presets; i++) {
        size_t n = strlen(out);
        snprintf(out + n, cap - n, "%s%s", i ? ", " : "", p->presets[i]);
    }
    if (!p->n_presets) snprintf(out, cap, "none");
}

// The presets of the architecture profile that profile_resolve parsed last (what -P and /preset accept), kept for the preset picker of the full-screen interface.
static char **resolved_presets;
static int n_resolved_presets;
static void record_presets(const profile *p) {
    for (int i = 0; i < n_resolved_presets; i++) free(resolved_presets[i]);
    free(resolved_presets);
    n_resolved_presets = p->n_presets;
    resolved_presets = n_resolved_presets ? xmalloc((size_t)n_resolved_presets * sizeof *resolved_presets) : NULL;
    for (int i = 0; i < n_resolved_presets; i++) resolved_presets[i] = xstrdup(p->presets[i]);
}
int profile_resolved_n_presets(void) { return n_resolved_presets; }
const char *profile_resolved_preset_name(int i) { return i >= 0 && i < n_resolved_presets ? resolved_presets[i] : NULL; }

int profile_resolve(const gguf *g, const char *const *dirs, int n_dirs, const char *preset, settings *st, char *err, size_t errsz) {
    settings_init(st);
    char *arch = gguf_string(g, "general.architecture");
    char *basename = gguf_string(g, "general.basename"), *size_label = gguf_string(g, "general.size_label"), *finetune = gguf_string(g, "general.finetune");
    profile *arch_p = NULL, *model_p = NULL;
    char *text = NULL, *model_dir = NULL, model_label[2048], arch_label[1100], path[4200], arch_path[4200], model_path[4200];
    int rc = -1;

    if (!arch || !safe_name(arch)) {
        snprintf(err, errsz, "the GGUF has no usable general.architecture, so no profile can be chosen");
        goto done;
    }
    snprintf(arch_label, sizeof arch_label, "%s.profile", arch);
    for (int i = 0; i < n_dirs && !text; i++) {
        snprintf(path, sizeof path, "%s/%s", dirs[i], arch_label);
        text = read_file(path);
        if (text) model_dir = xstrdup(dirs[i]);
    }
    if (!text) {
        size_t n = (size_t)snprintf(err, errsz, "no profile for architecture '%s' (looked for %s in:", arch, arch_label);
        for (int i = 0; i < n_dirs && n < errsz; i++) n += (size_t)snprintf(err + n, errsz - n, " %s", dirs[i]);
        if (!n_dirs && n < errsz) n += (size_t)snprintf(err + n, errsz - n, " no directory");
        if (n < errsz) snprintf(err + n, errsz - n, "); a model of this architecture needs a profile, see docs/runbook.md section 12");
        goto done;
    }
    snprintf(path, sizeof path, "%s/%s", model_dir, arch_label);
    snprintf(arch_path, sizeof arch_path, "%s", path);
    arch_p = profile_parse(text, path, err, errsz);
    if (!arch_p) goto done;
    record_presets(arch_p);
    free(text);
    text = NULL;

    // The per-model profile: the first of basename-finetune, basename, size_label that exists.
    char cand[3][512];
    int n_cand = 0;
    if (basename && finetune) snprintf(cand[n_cand++], sizeof cand[0], "%s-%s", basename, finetune);
    if (basename) snprintf(cand[n_cand++], sizeof cand[0], "%s", basename);
    if (size_label) snprintf(cand[n_cand++], sizeof cand[0], "%s", size_label);
    for (int i = 0; i < n_cand && !text; i++) {
        if (!safe_name(cand[i])) continue;
        snprintf(model_label, sizeof model_label, "%s/%s.profile", arch, cand[i]);
        snprintf(path, sizeof path, "%s/%s", model_dir, model_label);
        text = read_file(path);
    }
    if (text) {
        snprintf(model_path, sizeof model_path, "%s", path);
        model_p = profile_parse(text, path, err, errsz);
        if (!model_p) goto done;
        for (int i = 0; i < model_p->n_presets; i++)
            if (profile_find_preset(arch_p, model_p->presets[i]) < 0) {
                snprintf(err, errsz, "%s: preset '%s' is not defined in %s/%s", path, model_p->presets[i], model_dir, arch_label);
                goto done;
            }
    }

    int pi = -1;
    if (preset) {
        pi = profile_find_preset(arch_p, preset);
        if (pi < 0) {
            char avail[1024];
            list_presets(arch_p, avail, sizeof avail);
            snprintf(err, errsz, "unknown preset '%s' for architecture '%s'; available: %s", preset, arch, avail);
            goto done;
        }
    }

    settings_apply(st, arch_p, -1, arch_path);
    settings_apply_gguf(st, g);
    if (model_p) settings_apply(st, model_p, -1, model_path);
    if (pi >= 0) {
        settings_apply(st, arch_p, pi, arch_path);
        if (model_p) {
            const int mi = profile_find_preset(model_p, preset);
            if (mi >= 0) settings_apply(st, model_p, mi, model_path);
        }
    }
    rc = 0;
done:
    if (rc) settings_free(st);
    free(arch);
    free(basename);
    free(size_label);
    free(finetune);
    free(text);
    free(model_dir);
    profile_free(arch_p);
    profile_free(model_p);
    return rc;
}

int profile_resolve_default(const gguf *g, const char *preset, settings *st, char *err, size_t errsz) {
    const char *env = getenv("SLUICE_PROFILE_DIR");
    if (env && *env) return profile_resolve(g, &env, 1, preset, st, err, errsz);
    // The installed layout is <prefix>/bin/sluice and <prefix>/share/sluice/profiles; a build-tree binary has no such sibling directory.
    char installed[4096];
    const char *dirs[2];
    int n = 0;
    char exe[4000];
    const ssize_t len = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (len > 0) {
        exe[len] = 0;
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = 0; // <prefix>/bin
            slash = strrchr(exe, '/');
            if (slash) {
                *slash = 0; // <prefix>
                snprintf(installed, sizeof installed, "%s/share/sluice/profiles", exe);
                if (access(installed, R_OK) == 0) dirs[n++] = installed;
            }
        }
    }
    dirs[n++] = SLUICE_PROFILE_SRC_DIR;
    return profile_resolve(g, dirs, n, preset, st, err, errsz);
}

void settings_print(const settings *st, FILE *f) {
    for (int i = 0; i < PK_N_NUM; i++) {
        const setting *s = &st->v[i];
        if (keys[i].kind == K_BOOL) fprintf(f, "  %-17s %-8s <- %s\n", keys[i].name, s->num != 0 ? "on" : "off", s->src);
        else fprintf(f, "  %-17s %-8.6g <- %s\n", keys[i].name, s->num, s->src);
    }
}
