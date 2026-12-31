#include "profile.h"

#include "model.h"
#include "util.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef enum { K_NUM, K_WHOLE, K_BOOL, K_STR, K_NONNEG } key_kind;

// One key of a file format: profiles and the config file are parsed by the same loop with their own tables (docs/dev/profiles.md).
typedef struct {
    const char *name;
    key_kind kind;
    int top_only;       // not allowed inside a section
    int min1;           // K_WHOLE: at least 1
    const char *choices; // K_STR: the allowed values, '|' separated (NULL: any text)
    double max;         // numbers: the largest value allowed (0: no limit)
} key_def;

static const key_def keys[PK_N] = {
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
    [PK_RENDER_TOKENS] = {"render_tokens", K_STR},
    [PK_EFFORT_LINE] = {"chat.effort_line", K_STR},
    [PK_EFFORTS] = {"chat.efforts", K_STR},
    [PK_EFFORT_OFF] = {"chat.effort_off", K_STR},
    [PK_EFFORT] = {"effort", K_STR},
    [PK_SYSTEM_SEPARATE] = {"chat.system_separate", K_STR, 0, 0, "on|off"},
    [PK_TOOL_RESPONSE_SEPARATE] = {"tool.response_separate", K_STR, 0, 0, "on|off"},
    [PK_BOS] = {"chat.bos", K_STR},
    [PK_SYSTEM_FIRST] = {"chat.system_first", K_STR, 0, 0, "on|off"},
    [PK_TOOL_FORMAT] = {"tool.format", K_STR, 0, 0, "xml|json"},
    [PK_TOOL_ARGS_OPEN] = {"tool.args_open", K_STR},
    [PK_TOOL_ITEM_SEP] = {"tool.item_sep", K_STR},
    [PK_TOOL_RESPONSE_SUFFIX] = {"tool.response_suffix", K_STR, 0, 0, "on|off"},
    [PK_VISION_START] = {"chat.vision_start", K_STR},
    [PK_VISION_END] = {"chat.vision_end", K_STR},
    [PK_IMAGE_PAD] = {"chat.image_pad", K_STR},
};

const char *profile_key_name(int key) { return keys[key].name; }

typedef struct {
    int preset; // the section: -1 for the top level
    int key;
    int line;
    double num;
    char *str;
} pentry;

struct profile {
    char *name; // what the text was called, "NAME:LINE" in errors and sources
    char **presets; // the sections: presets in a profile, model names in a config file
    int n_presets;
    pentry *e;
    int n_e;
};

typedef struct { const char *name, *why; } refused_key;

// The two formats: `key = value` lines and `#` comment lines are the same; the key table and the one kind of section differ.
typedef struct {
    const key_def *keys;
    int n_keys;
    const char *section;      // the word in "[WORD NAME]"
    const char *section_noun; // for "KEY is not allowed in a NOUN"
    int str_top_only;         // string keys only at the top level
    const refused_key *refused; // keys that are known but not allowed here, with the reason; terminated by a NULL name
} grammar;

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

// Backslash escapes in string values: \n, \t, \s (space) and \\. Returns NULL (and the offending character in *bad) on any other.
static char *unescape(const char *s, char *bad) {
    char *out = xmalloc(strlen(s) + 1), *w = out;
    for (; *s; s++) {
        if (*s != '\\') { *w++ = *s; continue; }
        s++;
        if (*s == 'n') *w++ = '\n';
        else if (*s == 't') *w++ = '\t';
        else if (*s == 's') *w++ = ' ';
        else if (*s == '\\') *w++ = '\\';
        else { *bad = *s; free(out); return NULL; }
    }
    *w = 0;
    return out;
}

static int find_key(const grammar *gr, const char *name) {
    for (int i = 0; i < gr->n_keys; i++) if (!strcmp(gr->keys[i].name, name)) return i;
    return -1;
}

void profile_free(profile *p) {
    if (!p) return;
    free(p->name);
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

static profile *parse_text(const grammar *gr, const char *text, const char *name, char *err, size_t errsz) {
    profile *p = xcalloc(1, sizeof *p);
    p->name = xstrdup(name);
    const size_t slen = strlen(gr->section);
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
            if (strncmp(head, gr->section, slen) || (head[slen] && !isspace((unsigned char)head[slen]))) {
                fail(err, errsz, name, line_no, "unknown section '[%s]'", head);
                goto bad;
            }
            char *pname = trim(head + slen);
            if (!*pname) { fail(err, errsz, name, line_no, "%s name missing", gr->section); goto bad; }
            if (profile_find_preset(p, pname) >= 0) { fail(err, errsz, name, line_no, "duplicate %s '%s'", gr->section, pname); goto bad; }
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
        const int k = find_key(gr, key);
        if (k < 0) {
            for (int i = 0; gr->refused && gr->refused[i].name; i++)
                if (!strcmp(gr->refused[i].name, key)) { fail(err, errsz, name, line_no, "'%s' is a %s", key, gr->refused[i].why); goto bad; }
            fail(err, errsz, name, line_no, "unknown key '%s'", key);
            goto bad;
        }
        const key_def *kd = &gr->keys[k];
        if (section >= 0 && ((gr->str_top_only && kd->kind == K_STR) || kd->top_only)) { fail(err, errsz, name, line_no, "%s is not allowed in a %s", key, gr->section_noun); goto bad; }
        for (int i = 0; i < p->n_e; i++)
            if (p->e[i].preset == section && p->e[i].key == k) { fail(err, errsz, name, line_no, "duplicate key '%s'", key); goto bad; }
        if (!*val) { fail(err, errsz, name, line_no, "%s: empty value", key); goto bad; }

        pentry ent = {.preset = section, .key = k, .line = line_no};
        if (kd->kind == K_STR && kd->choices) {
            const size_t vl = strlen(val);
            int ok = 0;
            for (const char *c = kd->choices; *c && !ok;) {
                const char *bar = strchr(c, '|');
                const size_t cl = bar ? (size_t)(bar - c) : strlen(c);
                if (cl == vl && !strncmp(c, val, cl)) ok = 1;
                c += cl + (bar ? 1 : 0);
            }
            if (!ok) { fail(err, errsz, name, line_no, "%s: '%s' must be one of %s", key, val, kd->choices); goto bad; }
            ent.str = xstrdup(val);
        } else if (kd->kind == K_STR) {
            char bad_ch = 0;
            ent.str = unescape(val, &bad_ch);
            if (!ent.str) { fail(err, errsz, name, line_no, "%s: unknown escape '\\%c'", key, bad_ch); goto bad; }
        } else if (kd->kind == K_BOOL) {
            if (!strcmp(val, "on")) ent.num = 1;
            else if (!strcmp(val, "off")) ent.num = 0;
            else { fail(err, errsz, name, line_no, "%s: '%s' must be on or off", key, val); goto bad; }
        } else {
            char *end;
            ent.num = strtod(val, &end);
            if (*end || !isfinite(ent.num)) { fail(err, errsz, name, line_no, "%s: '%s' is not a number", key, val); goto bad; }
            if (kd->kind == K_WHOLE && (ent.num != floor(ent.num) || ent.num < 0)) {
                fail(err, errsz, name, line_no, "%s: '%s' must be a whole number", key, val);
                goto bad;
            }
            if (kd->kind == K_WHOLE && kd->min1 && ent.num < 1) { fail(err, errsz, name, line_no, "%s: '%s' must be at least 1", key, val); goto bad; }
            if (kd->kind == K_NONNEG && ent.num < 0) { fail(err, errsz, name, line_no, "%s: '%s' must not be negative", key, val); goto bad; }
            if (kd->max > 0 && ent.num > kd->max) { fail(err, errsz, name, line_no, "%s: '%s' must be at most %.0f", key, val, kd->max); goto bad; }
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

static const grammar profile_grammar = {keys, PK_N, "preset", "preset", 1, NULL};

profile *profile_parse(const char *text, const char *name, char *err, size_t errsz) { return parse_text(&profile_grammar, text, name, err, errsz); }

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

void settings_set_str(settings *st, int key, const char *v, const char *src) { set_str(st, key, v, src); }

int settings_effort_valid(const settings *st, const char *name) {
    const char *list = st->v[PK_EFFORTS].str;
    if (!list || !name || !*name) return 0;
    const size_t nl = strlen(name);
    for (const char *c = list; *c;) {
        while (*c == ' ' || *c == ',') c++;
        const char *e = c;
        while (*e && *e != ',') e++;
        const char *t = e;
        while (t > c && t[-1] == ' ') t--;
        if ((size_t)(t - c) == nl && !strncmp(c, name, nl)) return 1;
        c = e;
    }
    return 0;
}

const char *settings_effort(const settings *st) {
    if (!st->v[PK_EFFORT_LINE].str) return NULL;
    if (st->v[PK_THINK].num == 0 && st->v[PK_EFFORT_OFF].str) return st->v[PK_EFFORT_OFF].str;
    return st->v[PK_EFFORT].str;
}

// A profile with chat.effort_line must name its levels: chat.efforts lists them, `effort` is one of them (the level used while thinking is on),
// and chat.effort_off, when set, is another (the level that means no thinking). Without chat.effort_line these keys are not used and may be absent.
static int check_effort(const settings *st, char *err, size_t errsz) {
    if (!st->v[PK_EFFORT_LINE].str) return 0;
    const setting *l = &st->v[PK_EFFORT_LINE], *ls = &st->v[PK_EFFORTS], *off = &st->v[PK_EFFORT_OFF], *e = &st->v[PK_EFFORT];
    if (!strstr(l->str, "{effort}")) { snprintf(err, errsz, "chat.effort_line (%s) must contain {effort}", l->src); return -1; }
    if (!ls->str || !e->str) { snprintf(err, errsz, "chat.effort_line is set (%s): chat.efforts and effort must be set too", l->src); return -1; }
    if (off->str) {
        if (!settings_effort_valid(st, off->str)) { snprintf(err, errsz, "chat.effort_off '%s' (%s) is not one of chat.efforts (%s)", off->str, off->src, ls->str); return -1; }
        if (!strcmp(e->str, off->str)) { snprintf(err, errsz, "effort '%s' (%s) is the level that means no thinking: leave it out and set think = off", e->str, e->src); return -1; }
    }
    if (!settings_effort_valid(st, e->str)) { snprintf(err, errsz, "effort '%s' (%s) is not one of chat.efforts (%s)", e->str, e->src, ls->str); return -1; }
    return 0;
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

// ---- the config file (docs/runbook/settings.md): the profile syntax with its own keys and [model NAME] sections

// Limits: the whole-number keys fit an int (the values are converted without overflow), cache_mib and mem_target_gib are far above any memory, draft_max is the model's limit.
#define CKEY(id, nm, ...) [id] = {nm, __VA_ARGS__}
#define CK_GIB_MAX (1 << 20)
#define CK_MIB_MAX (1 << 30)
static const key_def config_keys[CK_N] = {
    CKEY(CK_TEMP, "temp", K_NUM), CKEY(CK_TOP_K, "top_k", K_WHOLE, 0, 0, NULL, INT_MAX), CKEY(CK_TOP_P, "top_p", K_NUM), CKEY(CK_MIN_P, "min_p", K_NUM),
    CKEY(CK_PRESENCE, "presence_penalty", K_NUM), CKEY(CK_DRAFT_MAX, "draft_max", K_WHOLE, 0, 0, NULL, MODEL_MAX_DRAFT), CKEY(CK_CACHE_MIB, "cache_mib", K_WHOLE, 0, 0, NULL, CK_MIB_MAX),
    CKEY(CK_THINK, "think", K_BOOL),
    CKEY(CK_MODEL, "model", K_STR, 1), CKEY(CK_PRESET, "preset", K_STR), CKEY(CK_CTX, "ctx", K_WHOLE, 0, 1, NULL, INT_MAX), CKEY(CK_BATCH, "batch", K_WHOLE, 0, 1, NULL, INT_MAX),
    CKEY(CK_THREADS, "threads", K_WHOLE, 0, 1, NULL, INT_MAX), CKEY(CK_DEVICE, "device", K_STR, 0, 0, "gpu|cpu"), CKEY(CK_MEM_TARGET_GIB, "mem_target_gib", K_NONNEG, 0, 0, NULL, CK_GIB_MAX),
    CKEY(CK_TOOLS, "tools", K_STR, 0, 0, "off|ask|auto"), CKEY(CK_TOOLS_I, "tools_i", K_STR, 0, 0, "off|ask|auto"), CKEY(CK_TOOLS_MAX_CALLS, "tools_max_calls", K_WHOLE, 0, 1, NULL, INT_MAX),
    CKEY(CK_TUI_MOUSE, "tui_mouse", K_BOOL), CKEY(CK_STATUS, "status", K_BOOL), CKEY(CK_IDLE_RELEASE, "idle_release", K_NONNEG, 0, 0, NULL, CK_GIB_MAX),
    CKEY(CK_IDLE_FLOOR_MIB, "idle_floor_mib", K_WHOLE, 0, 0, NULL, CK_MIB_MAX),
    CKEY(CK_GROW_BACKGROUND, "grow_background", K_BOOL),
    CKEY(CK_PRELOAD_HOT, "preload_hot", K_BOOL),
    CKEY(CK_NGRAM_TABLE, "ngram_table", K_STR),
    CKEY(CK_DRAFT_MODEL, "draft_model", K_STR),
    CKEY(CK_RESTORE_POINTS_MIB, "restore_points_mib", K_WHOLE, 0, 0, NULL, CK_MIB_MAX),
    CKEY(CK_DRAFT_COST, "draft_cost", K_BOOL),
    CKEY(CK_CPUS, "cpus", K_STR),
    CKEY(CK_STEER, "steer", K_STR, 1),
    CKEY(CK_STEER_SCALE, "steer_scale", K_NUM),
    CKEY(CK_STEER_MODE, "steer_mode", K_STR, 0, 0, "add|project"),
    CKEY(CK_STEER_LAYERS, "steer_layers", K_STR),
    CKEY(CK_LORA, "lora", K_STR),
};
#undef CKEY

#define PER_RUN "per-run option; give it on the command line"
#define BENCH "test or benchmark switch; give it on the command line"
static const refused_key config_refused[] = {
    {"p", PER_RUN}, {"f", PER_RUN}, {"n", PER_RUN}, {"prompt", PER_RUN}, {"tokens", PER_RUN}, {"chat", PER_RUN}, {"seed", PER_RUN}, {"system", PER_RUN},
    {"dump_tokens", PER_RUN}, {"dump_logits", PER_RUN}, {"dump_layers", PER_RUN}, {"dump_experts", PER_RUN}, {"dump_attn", PER_RUN}, {"dump_attn_from", PER_RUN},
    {"dump_kv", PER_RUN}, {"dump_mtp", PER_RUN}, {"prompt_cache", PER_RUN}, {"expert_counts", PER_RUN}, {"preload_mib", PER_RUN}, {"stats", PER_RUN}, {"warm_tokens", PER_RUN},
    {"bench_fill_context", BENCH}, {"ignore_eos", BENCH},
    {"tools_root", "per-run option (it widens what the model may read); give it on the command line"},
    {NULL, NULL},
};
static const grammar config_grammar = {config_keys, CK_N, "model", "[model] section", 0, config_refused};

profile *config_parse(const char *text, const char *name, char *err, size_t errsz) { return parse_text(&config_grammar, text, name, err, errsz); }

static void cfg_set(cfgvals *out, const profile *c, const pentry *e) {
    setting *s = &out->v[e->key];
    free(s->str);
    s->str = e->str ? xstrdup(e->str) : NULL;
    s->num = e->num;
    s->set = 1;
    snprintf(s->src, sizeof s->src, "config %s:%d", c->name, e->line);
}

void config_effective(const profile *c, const char (*names)[512], int n_names, cfgvals *out) {
    memset(out, 0, sizeof *out);
    for (int i = 0; i < c->n_e; i++)
        if (c->e[i].preset < 0) cfg_set(out, c, &c->e[i]);
    // the least specific name first, so the most specific section (basename-finetune) has the last word, as with the per-model profile files
    for (int ni = n_names - 1; ni >= 0; ni--) {
        const int sec = profile_find_preset(c, names[ni]);
        if (sec < 0) continue;
        for (int i = 0; i < c->n_e; i++)
            if (c->e[i].preset == sec) cfg_set(out, c, &c->e[i]);
    }
    setting *m = &out->v[CK_MODEL];
    const char *home = getenv("HOME");
    if (m->str && m->str[0] == '~' && (m->str[1] == '/' || !m->str[1]) && home && *home) {
        char *full = xmalloc(strlen(home) + strlen(m->str));
        sprintf(full, "%s%s", home, m->str + 1);
        free(m->str);
        m->str = full;
    }
}

void cfgvals_free(cfgvals *cv) {
    for (int i = 0; i < CK_N; i++) free(cv->v[i].str);
    memset(cv, 0, sizeof *cv);
}

void settings_apply_cfg(settings *st, const cfgvals *cfg) {
    for (int i = 0; i < PK_N_NUM; i++)
        if (cfg->v[i].set) settings_set_num(st, i, cfg->v[i].num, cfg->v[i].src);
}

int config_load(const char *path, char *used, size_t usedsz, profile **out, char *err, size_t errsz) {
    *out = NULL;
    used[0] = 0;
    const int explicit = path != NULL;
    char dflt[4096];
    if (!explicit) {
        const char *xdg = getenv("XDG_CONFIG_HOME"), *home = getenv("HOME");
        if (xdg && *xdg) snprintf(dflt, sizeof dflt, "%s/sluice/config", xdg);
        else if (home && *home) snprintf(dflt, sizeof dflt, "%s/.config/sluice/config", home);
        else return 1;
        path = dflt;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        if (!explicit && errno == ENOENT) return 1;
        snprintf(err, errsz, "cannot read config file %s: %s", path, strerror(errno));
        return -1;
    }
    char *text = NULL;
    size_t n = 0, cap = 0;
    for (;;) {
        if (n + 4096 + 1 > cap) { cap = cap ? 2 * cap : 8192; text = realloc(text, cap); if (!text) die("out of memory"); }
        const size_t got = fread(text + n, 1, 4096, f);
        n += got;
        if (got < 4096) break;
    }
    const int bad = ferror(f);
    fclose(f);
    if (bad) { free(text); snprintf(err, errsz, "cannot read config file %s", path); return -1; }
    text[n] = 0;
    snprintf(used, usedsz, "%s", path);
    *out = config_parse(text, path, err, errsz);
    free(text);
    return *out ? 0 : -1;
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

// A preset: the architecture profile's section, then the per-model profile's section of the same name.
static void apply_preset(settings *st, const profile *arch_p, const profile *model_p, const char *name, const char *arch_path, const char *model_path) {
    settings_apply(st, arch_p, profile_find_preset(arch_p, name), arch_path);
    if (model_p) {
        const int mi = profile_find_preset(model_p, name);
        if (mi >= 0) settings_apply(st, model_p, mi, model_path);
    }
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

int profile_model_names(const gguf *g, char names[3][512]) {
    char *basename = gguf_string(g, "general.basename"), *size_label = gguf_string(g, "general.size_label"), *finetune = gguf_string(g, "general.finetune");
    int n = 0;
    if (basename && finetune) snprintf(names[n++], 512, "%s-%s", basename, finetune);
    if (basename) snprintf(names[n++], 512, "%s", basename);
    if (size_label) snprintf(names[n++], 512, "%s", size_label);
    free(basename);
    free(size_label);
    free(finetune);
    return n;
}

int profile_resolve(const gguf *g, const char *const *dirs, int n_dirs, const char *preset, const cfgvals *cfg, settings *st, char *err, size_t errsz) {
    settings_init(st);
    char *arch = gguf_string(g, "general.architecture");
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
        if (n < errsz) snprintf(err + n, errsz - n, "); a model of this architecture needs a profile, see docs/runbook/settings.md");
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
    const int n_cand = profile_model_names(g, cand);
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

    // The preset the config file names is a default: it sits below what the config itself says. A preset chosen with -P or /preset sits above the config.
    const char *cfg_preset = cfg && cfg->v[CK_PRESET].set ? cfg->v[CK_PRESET].str : NULL;
    if (cfg_preset && profile_find_preset(arch_p, cfg_preset) < 0) {
        char avail[1024];
        list_presets(arch_p, avail, sizeof avail);
        snprintf(err, errsz, "%s: unknown preset '%s' for architecture '%s'; available: %s", cfg->v[CK_PRESET].src, cfg_preset, arch, avail);
        goto done;
    }
    settings_apply(st, arch_p, -1, arch_path);
    settings_apply_gguf(st, g);
    if (model_p) settings_apply(st, model_p, -1, model_path);
    if (cfg_preset) apply_preset(st, arch_p, model_p, cfg_preset, arch_path, model_path);
    if (cfg) settings_apply_cfg(st, cfg); // the user's config file: above every plain value and the preset it names, below a chosen preset and the flags
    if (pi >= 0) apply_preset(st, arch_p, model_p, preset, arch_path, model_path);
    if (check_effort(st, err, errsz)) goto done;
    rc = 0;
done:
    if (rc) settings_free(st);
    free(arch);
    free(text);
    free(model_dir);
    profile_free(arch_p);
    profile_free(model_p);
    return rc;
}

int profile_resolve_default(const gguf *g, const char *preset, const cfgvals *cfg, settings *st, char *err, size_t errsz) {
    const char *env = getenv("SLUICE_PROFILE_DIR");
    if (env && *env) return profile_resolve(g, &env, 1, preset, cfg, st, err, errsz);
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
#ifdef SLUICE_PROFILE_SRC_DIR // not in a build for the package (-DSLUICE_PACKAGE=ON)
    dirs[n++] = SLUICE_PROFILE_SRC_DIR;
#endif
    return profile_resolve(g, dirs, n, preset, cfg, st, err, errsz);
}

int profile_find_file(const char *name, char *path, size_t pathsz) {
    const char *env = getenv("SLUICE_PROFILE_DIR");
    if (env && *env) {
        snprintf(path, pathsz, "%s/%s", env, name);
        return access(path, R_OK) == 0 ? 0 : -1;
    }
    snprintf(path, pathsz, "%s", name); // what the caller can name when there is no folder to look in
    char exe[4000];
    const ssize_t len = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (len > 0) {
        exe[len] = 0;
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = 0;
            slash = strrchr(exe, '/');
            if (slash) {
                *slash = 0;
                snprintf(path, pathsz, "%s/share/sluice/profiles/%s", exe, name);
                if (access(path, R_OK) == 0) return 0;
            }
        }
    }
#ifdef SLUICE_PROFILE_SRC_DIR
    snprintf(path, pathsz, "%s/%s", SLUICE_PROFILE_SRC_DIR, name);
    if (access(path, R_OK) == 0) return 0;
#endif
    return -1;
}

void settings_print(const settings *st, FILE *f) {
    for (int i = 0; i < PK_N_NUM; i++) {
        const setting *s = &st->v[i];
        if (keys[i].kind == K_BOOL) fprintf(f, "  %-17s %-8s <- %s\n", keys[i].name, s->num != 0 ? "on" : "off", s->src);
        else fprintf(f, "  %-17s %-8.6g <- %s\n", keys[i].name, s->num, s->src);
    }
    if (st->v[PK_EFFORT_LINE].str) fprintf(f, "  %-17s %-8s <- %s\n", "effort", settings_effort(st), st->v[st->v[PK_THINK].num == 0 ? PK_EFFORT_OFF : PK_EFFORT].src);
}

void settings_apply_flags(settings *st, unsigned given, const double *values) {
    static const struct { int key; const char *flag; } flags[] = {{PK_TEMP, "--temp"}, {PK_TOP_K, "--top-k"}, {PK_TOP_P, "--top-p"}, {PK_MIN_P, "--min-p"},
        {PK_PRESENCE, "--presence-penalty"}, {PK_DRAFT_MAX, "--draft-max"}, {PK_CACHE_MIB, "--cache-mib"}, {PK_THINK, "--think"}};
    for (size_t i = 0; i < sizeof flags / sizeof *flags; i++) {
        char src[64];
        snprintf(src, sizeof src, "flag %s", flags[i].flag);
        if (given & (1u << flags[i].key)) settings_set_num(st, flags[i].key, values[flags[i].key], src);
    }
}
