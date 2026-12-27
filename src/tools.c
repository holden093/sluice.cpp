#define _GNU_SOURCE
// Tool calling: the streaming parser of the model's calls, the tool list in the profile's format, and the four read-only tools with their scope rules.
// Format (docs/dev/tools-calling.md): everything about the call syntax comes from the profile (tool.* keys); the tool list is JSON in the OpenAI function shape.
#include "tools.h"

#include "util.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <fnmatch.h>
#include <limits.h>
#include <regex.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// ---- results and limits (one place)
#define MAX_RESULT_BYTES 32768   // a result is cut here, with a note
#define MAX_RESULT_LINES 400
#define DEFAULT_READ_LINES 200
#define MAX_LINE_BYTES 400       // a longer line is cut
#define MAX_LIST_ENTRIES 300
#define MAX_FIND_RESULTS 200
#define MAX_SEARCH_MATCHES 100
#define MAX_WALK_ENTRIES 20000   // files and directories looked at by find_files and search
#define MAX_WALK_DEPTH 12
#define MAX_SEARCH_FILE_BYTES (2u << 20)
#define MAX_READ_SCAN_BYTES (8u << 20) // read_file stops scanning a file here
#define DEFAULT_MAX_CALLS 8

typedef struct { char *p; size_t n, cap; } sb;
static void sb_add(sb *b, const char *d, size_t n) {
    if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2; b->p = realloc(b->p, b->cap); if (!b->p) die("out of memory"); }
    memcpy(b->p + b->n, d, n);
    b->n += n;
    b->p[b->n] = 0;
}
static void sb_str(sb *b, const char *s) { sb_add(b, s, strlen(s)); }
static void sb_f(sb *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void sb_f(sb *b, const char *fmt, ...) {
    char t[1024];
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(t, sizeof t, fmt, ap);
    va_end(ap);
    if (n > 0) sb_add(b, t, (size_t)n < sizeof t ? (size_t)n : sizeof t - 1);
}
static char *sb_take(sb *b) { if (!b->p) sb_add(b, "", 0); return b->p; }

// ---- configuration

static tools_mode g_mode = TOOLS_AUTO;
static char *g_root; // resolved
static int g_max_calls = DEFAULT_MAX_CALLS;

void tools_configure(tools_mode mode, const char *root, int max_calls) {
    g_mode = mode;
    g_max_calls = max_calls < 1 ? DEFAULT_MAX_CALLS : max_calls;
    free(g_root);
    g_root = NULL;
    char *r = realpath(root && *root ? root : ".", NULL);
    g_root = r ? r : xstrdup("");
    size_t n = strlen(g_root);
    while (n > 1 && g_root[n - 1] == '/') g_root[--n] = 0;
}
tools_mode tools_get_mode(void) { return g_mode; }
const char *tools_root(void) {
    if (!g_root) tools_configure(g_mode, NULL, g_max_calls);
    return g_root;
}
int tools_max_calls(void) { return g_max_calls; }

static int tool_is_json(const settings *st) {
    return st->v[PK_TOOL_FORMAT].str && !strcmp(st->v[PK_TOOL_FORMAT].str, "json");
}

static const int tool_keys[] = {PK_TOOL_SYSTEM_HEAD, PK_TOOL_ITEM_PREFIX, PK_TOOL_SYSTEM_TAIL, PK_TOOL_CALL_OPEN, PK_TOOL_CALL_CLOSE, PK_TOOL_FUNCTION_OPEN, PK_TOOL_FUNCTION_CLOSE,
                                PK_TOOL_PARAM_OPEN, PK_TOOL_PARAM_CLOSE, PK_TOOL_NAME_END, PK_TOOL_RESPONSE_TURN, PK_TOOL_RESPONSE_OPEN, PK_TOOL_RESPONSE_CLOSE};

static int profile_has_tools(const settings *st) {
    if (!st->v[PK_TOOL_SUPPORTED].str || strcmp(st->v[PK_TOOL_SUPPORTED].str, "on") != 0) return 0;
    if (tool_is_json(st)) {
        static const int req_nonnull[] = {PK_TOOL_SYSTEM_HEAD, PK_TOOL_SYSTEM_TAIL};
        static const int req_nonempty[] = {PK_TOOL_CALL_OPEN, PK_TOOL_ARGS_OPEN, PK_TOOL_RESPONSE_OPEN, PK_TOOL_RESPONSE_CLOSE};
        for (size_t i = 0; i < sizeof req_nonnull / sizeof *req_nonnull; i++)
            if (!st->v[req_nonnull[i]].str) return 0;
        for (size_t i = 0; i < sizeof req_nonempty / sizeof *req_nonempty; i++)
            if (!st->v[req_nonempty[i]].str || !*st->v[req_nonempty[i]].str) return 0;
        return 1;
    }
    for (size_t i = 0; i < sizeof tool_keys / sizeof *tool_keys; i++) {
        const char *s = st->v[tool_keys[i]].str;
        if (!s) return 0;
        if (i >= 3 && !*s) return 0; // the tags cannot be empty (head, item prefix and tail may be)
    }
    return 1;
}
int tools_active(const settings *st) { return g_mode != TOOLS_OFF && profile_has_tools(st); }

// ---- the tools (definitions)

typedef struct { const char *name, *desc; int required; } tparam;
static const struct {
    const char *name, *desc;
    tparam p[3];
    int np;
} defs[] = {
    {"list_dir", "List the files and directories in a directory of the project (names only, directories end in /).", {{"path", "Directory, relative to the project root. Default: the root.", 0}}, 1},
    {"read_file", "Read a text file of the project, with line numbers. Long files are read in parts with start_line and max_lines.",
     {{"path", "File, relative to the project root.", 1}, {"start_line", "First line to read, 1-based. Default 1.", 0}, {"max_lines", "How many lines to read. Default 200, at most 400.", 0}}, 3},
    {"find_files", "Find files of the project whose path matches a glob pattern such as *.c or src/*.h.", {{"pattern", "Glob pattern, matched against the path relative to the root and against the file name.", 1}}, 1},
    {"search", "Search the text of the project's files for a string or a regular expression; returns path:line: text.",
     {{"text", "The text or the extended regular expression to look for.", 1}, {"path", "File or directory to search, relative to the project root. Default: the root.", 0}}, 2},
};
#define N_DEFS ((int)(sizeof defs / sizeof *defs))

static void json_str(sb *b, const char *s) {
    sb_str(b, "\"");
    for (; *s; s++) {
        const unsigned char c = (unsigned char)*s;
        if (c == '"') sb_str(b, "\\\"");
        else if (c == '\\') sb_str(b, "\\\\");
        else if (c == '\n') sb_str(b, "\\n");
        else if (c < 0x20) sb_f(b, "\\u%04x", c);
        else sb_add(b, s, 1);
    }
    sb_str(b, "\"");
}

static char *tool_json(int i) {
    sb b = {0};
    sb_str(&b, "{\"type\": \"function\", \"function\": {\"name\": ");
    json_str(&b, defs[i].name);
    sb_str(&b, ", \"description\": ");
    json_str(&b, defs[i].desc);
    sb_str(&b, ", \"parameters\": {\"type\": \"object\", \"properties\": {");
    for (int k = 0; k < defs[i].np; k++) {
        if (k) sb_str(&b, ", ");
        json_str(&b, defs[i].p[k].name);
        sb_str(&b, ": {\"type\": \"string\", \"description\": ");
        json_str(&b, defs[i].p[k].desc);
        sb_str(&b, "}");
    }
    sb_str(&b, "}, \"required\": [");
    int first = 1;
    for (int k = 0; k < defs[i].np; k++) {
        if (!defs[i].p[k].required) continue;
        if (!first) sb_str(&b, ", ");
        first = 0;
        json_str(&b, defs[i].p[k].name);
    }
    sb_str(&b, "]}}}");
    return sb_take(&b);
}

char *tools_system_block(const settings *st) {
    if (!tools_active(st)) return NULL;
    sb b = {0};
    sb_str(&b, st->v[PK_TOOL_SYSTEM_HEAD].str);
    for (int i = 0; i < N_DEFS; i++) {
        if (i > 0 && st->v[PK_TOOL_ITEM_SEP].str) sb_str(&b, st->v[PK_TOOL_ITEM_SEP].str);
        if (st->v[PK_TOOL_ITEM_PREFIX].str) sb_str(&b, st->v[PK_TOOL_ITEM_PREFIX].str);
        char *j = tool_json(i);
        sb_str(&b, j);
        free(j);
    }
    sb_str(&b, st->v[PK_TOOL_SYSTEM_TAIL].str);
    return sb_take(&b);
}

// All the results in one turn (Qwen3.6: a user turn with a <tool_response> block each), or with tool.response_separate = on one turn for each result (Qwen4: the
// `tool` role): then every result but the last is followed by the turn end (chat.user_suffix, unless tool.response_suffix = off) and the next result opens a turn of its own; the caller adds the last one.
char *tools_response_turn(const settings *st, char *const *results, int n) {
    sb b = {0};
    const int separate = st->v[PK_TOOL_RESPONSE_SEPARATE].str && !strcmp(st->v[PK_TOOL_RESPONSE_SEPARATE].str, "on");
    const int add_suf = !(st->v[PK_TOOL_RESPONSE_SUFFIX].str && !strcmp(st->v[PK_TOOL_RESPONSE_SUFFIX].str, "off"));
    const char *turn = st->v[PK_TOOL_RESPONSE_TURN].str ? st->v[PK_TOOL_RESPONSE_TURN].str : "";
    if (!separate) sb_str(&b, turn);
    for (int i = 0; i < n; i++) {
        if (separate) {
            if (i && add_suf && st->v[PK_USER_SUFFIX].str) sb_str(&b, st->v[PK_USER_SUFFIX].str);
            sb_str(&b, turn);
        }
        sb_str(&b, st->v[PK_TOOL_RESPONSE_OPEN].str);
        sb_str(&b, results[i]);
        sb_str(&b, st->v[PK_TOOL_RESPONSE_CLOSE].str);
    }
    return sb_take(&b);
}

// ---- calls

const char *tool_arg(const tool_call *c, const char *name) {
    for (int i = 0; i < c->n; i++) if (!strcmp(c->k[i], name)) return c->v[i];
    return NULL;
}
void tool_call_free(tool_call *c) {
    free(c->name);
    for (int i = 0; i < c->n; i++) { free(c->k[i]); free(c->v[i]); }
    free(c->error);
    free(c->raw);
    memset(c, 0, sizeof *c);
}

// ---- the parser

struct tool_parser {
    int json;
    char *open, *close, *fopen, *fclose, *popen, *pclose, *name_end, *args_open;
    char *buf;
    size_t n, cap, sf; // the text so far; where the search for the next call goes on
    int in_open;       // a call opened at open_at and is waiting for its close
    size_t open_at;
    tool_call *calls;
    int ncalls, ccalls;
};

tool_parser *tool_parser_new(const settings *st) {
    if (!profile_has_tools(st)) return NULL;
    tool_parser *p = xcalloc(1, sizeof *p);
    p->json = tool_is_json(st);
    p->open = xstrdup(st->v[PK_TOOL_CALL_OPEN].str);
    if (p->json) {
        p->args_open = xstrdup(st->v[PK_TOOL_ARGS_OPEN].str);
    } else {
        p->close = xstrdup(st->v[PK_TOOL_CALL_CLOSE].str);
        p->fopen = xstrdup(st->v[PK_TOOL_FUNCTION_OPEN].str);
        p->fclose = xstrdup(st->v[PK_TOOL_FUNCTION_CLOSE].str);
        p->popen = xstrdup(st->v[PK_TOOL_PARAM_OPEN].str);
        p->pclose = xstrdup(st->v[PK_TOOL_PARAM_CLOSE].str);
        p->name_end = xstrdup(st->v[PK_TOOL_NAME_END].str);
    }
    return p;
}

void tool_parser_reset(tool_parser *p) {
    for (int i = 0; i < p->ncalls; i++) tool_call_free(&p->calls[i]);
    p->ncalls = 0;
    p->n = p->sf = p->open_at = 0;
    p->in_open = 0;
    if (p->buf) p->buf[0] = 0;
}

void tool_parser_free(tool_parser *p) {
    if (!p) return;
    tool_parser_reset(p);
    free(p->calls);
    free(p->buf);
    free(p->open); free(p->close); free(p->fopen); free(p->fclose); free(p->popen); free(p->pclose); free(p->name_end); free(p->args_open);
    free(p);
}

int tool_parser_count(const tool_parser *p) { return p->ncalls; }
const tool_call *tool_parser_call(const tool_parser *p, int i) { return &p->calls[i]; }

static tool_call *add_call(tool_parser *p) {
    if (p->ncalls == p->ccalls) { p->ccalls = p->ccalls ? p->ccalls * 2 : 4; p->calls = realloc(p->calls, (size_t)p->ccalls * sizeof *p->calls); if (!p->calls) die("out of memory"); }
    tool_call *c = &p->calls[p->ncalls++];
    memset(c, 0, sizeof *c);
    return c;
}

static char *dup_n(const char *s, size_t n) { char *r = xmalloc(n + 1); memcpy(r, s, n); r[n] = 0; return r; }

static char *trimmed(const char *s, size_t n) {
    while (n && (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r')) { s++; n--; }
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\n' || s[n - 1] == '\r')) n--;
    return dup_n(s, n);
}

static void fail_call(tool_call *c, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void fail_call(tool_call *c, const char *fmt, ...) {
    char t[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(t, sizeof t, fmt, ap);
    va_end(ap);
    c->error = xstrdup(t);
}

// Parses the text between the call tags into c; a failure sets c->error.
static void parse_block(const tool_parser *p, const char *blk, size_t bn, tool_call *c) {
    char *b = dup_n(blk, bn);
    const char *f = strstr(b, p->fopen);
    if (!f) { fail_call(c, "the call has no %s", p->fopen); free(b); return; }
    const char *ns = f + strlen(p->fopen);
    const char *ne = strstr(ns, p->name_end);
    if (!ne) { fail_call(c, "the function name is not closed with %s", p->name_end); free(b); return; }
    char *name = trimmed(ns, (size_t)(ne - ns));
    int ok = *name != 0;
    for (const char *q = name; *q && ok; q++) ok = (*q >= 'a' && *q <= 'z') || (*q >= 'A' && *q <= 'Z') || (*q >= '0' && *q <= '9') || *q == '_' || *q == '-' || *q == '.';
    if (!ok) { fail_call(c, "bad function name '%.60s'", name); free(name); free(b); return; }
    c->name = name;
    const char *rest = ne + strlen(p->name_end);
    const char *fc = strstr(rest, p->fclose);
    if (!fc) { fail_call(c, "the call lacks %s", p->fclose); free(b); return; }
    const char *cur = rest;
    for (;;) {
        const char *po = memmem(cur, (size_t)(fc - cur), p->popen, strlen(p->popen));
        if (!po) break;
        const char *an = po + strlen(p->popen);
        const char *ae = memmem(an, (size_t)(fc - an), p->name_end, strlen(p->name_end));
        if (!ae) { fail_call(c, "a parameter name is not closed with %s", p->name_end); break; }
        char *aname = trimmed(an, (size_t)(ae - an));
        const char *vs = ae + strlen(p->name_end);
        const char *pc = strstr(vs, p->pclose);
        if (!pc || pc > fc) { fail_call(c, "parameter '%.60s' lacks %s", aname, p->pclose); free(aname); break; }
        size_t vn = (size_t)(pc - vs);
        if (vn && *vs == '\n') { vs++; vn--; }
        if (vn && vs[vn - 1] == '\n') vn--;
        if (c->n == TOOL_MAX_ARGS) { fail_call(c, "more than %d parameters", TOOL_MAX_ARGS); free(aname); break; }
        c->k[c->n] = aname;
        c->v[c->n] = dup_n(vs, vn);
        c->n++;
        cur = pc + strlen(p->pclose);
    }
    free(b);
}

// 1 when position idx of the text is inside an open ``` fence (a line that starts with ``` toggles it).
static int in_fence(const char *t, size_t idx) {
    int open = 0;
    for (size_t i = 0; i + 3 <= idx; i++)
        if (t[i] == '`' && t[i + 1] == '`' && t[i + 2] == '`' && (i == 0 || t[i - 1] == '\n')) { open = !open; i += 2; }
    return open;
}

static int is_func_name_ok(const char *name) {
    int ok = *name != 0;
    for (const char *q = name; *q && ok; q++)
        ok = (*q >= 'a' && *q <= 'z') || (*q >= 'A' && *q <= 'Z') || (*q >= '0' && *q <= '9') || *q == '_' || *q == '-' || *q == '.';
    return ok;
}

static int jws(char ch) { return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n'; }

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int parse_hex4(const char *s, size_t rem, uint32_t *out) {
    if (rem < 4) return -1;
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        const int h = hex_val(s[i]);
        if (h < 0) return -1;
        v = (v << 4) | (uint32_t)h;
    }
    *out = v;
    return 0;
}

static void sb_utf8(sb *b, uint32_t cp) {
    char tmp[4];
    if (cp < 0x80) { tmp[0] = (char)cp; sb_add(b, tmp, 1); }
    else if (cp < 0x800) { tmp[0] = (char)(0xC0 | (cp >> 6)); tmp[1] = (char)(0x80 | (cp & 0x3F)); sb_add(b, tmp, 2); }
    else if (cp < 0x10000) { tmp[0] = (char)(0xE0 | (cp >> 12)); tmp[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); tmp[2] = (char)(0x80 | (cp & 0x3F)); sb_add(b, tmp, 3); }
    else { tmp[0] = (char)(0xF0 | (cp >> 18)); tmp[1] = (char)(0x80 | ((cp >> 12) & 0x3F)); tmp[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); tmp[3] = (char)(0x80 | (cp & 0x3F)); sb_add(b, tmp, 4); }
}

// Parse a JSON string starting at s[*pos] == '"'. Returns malloc'd UTF-8 string or NULL on error.
static char *parse_jstr(const char *s, size_t n, size_t *pos) {
    if (*pos >= n || s[*pos] != '"') return NULL;
    size_t i = *pos + 1;
    sb b = {0};
    while (i < n) {
        const unsigned char ch = (unsigned char)s[i++];
        if (ch == '"') { *pos = i; return sb_take(&b); }
        if (ch < 0x20) { free(b.p); return NULL; }
        if (ch != '\\') { sb_add(&b, (const char *)&ch, 1); continue; }
        if (i >= n) { free(b.p); return NULL; }
        const char e = s[i++];
        if (e == '"' || e == '\\' || e == '/') sb_add(&b, &e, 1);
        else if (e == 'b') sb_add(&b, "\b", 1);
        else if (e == 'f') sb_add(&b, "\f", 1);
        else if (e == 'n') sb_add(&b, "\n", 1);
        else if (e == 'r') sb_add(&b, "\r", 1);
        else if (e == 't') sb_add(&b, "\t", 1);
        else if (e == 'u') {
            uint32_t cp = 0;
            if (parse_hex4(s + i, n - i, &cp)) { free(b.p); return NULL; }
            i += 4;
            if (cp >= 0xD800 && cp <= 0xDBFF) {
                uint32_t lo = 0;
                if (n - i < 6 || s[i] != '\\' || s[i + 1] != 'u' || parse_hex4(s + i + 2, n - i - 2, &lo) || lo < 0xDC00 || lo > 0xDFFF) { free(b.p); return NULL; }
                i += 6;
                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
            } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                free(b.p);
                return NULL;
            }
            sb_utf8(&b, cp);
        } else { free(b.p); return NULL; }
    }
    free(b.p);
    return NULL;
}

// Parse a non-string JSON value (number, bool, null, nested object/array) as a trimmed raw slice.
static char *parse_jraw(const char *s, size_t n, size_t *pos) {
    const size_t start = *pos;
    if (start >= n) return NULL;
    if (s[start] == '{' || s[start] == '[') {
        int depth = 0, in_str = 0, esc = 0;
        size_t i = start;
        while (i < n) {
            const char ch = s[i++];
            if (in_str) {
                if (esc) esc = 0;
                else if (ch == '\\') esc = 1;
                else if (ch == '"') in_str = 0;
            } else {
                if (ch == '"') in_str = 1;
                else if (ch == '{' || ch == '[') depth++;
                else if (ch == '}' || ch == ']') {
                    depth--;
                    if (depth == 0) { *pos = i; return trimmed(s + start, i - start); }
                }
            }
        }
        return NULL;
    }
    size_t i = start;
    while (i < n && !jws(s[i]) && s[i] != ',' && s[i] != '}') i++;
    if (i == start) return NULL;
    const size_t len = i - start;
    if (!strncmp(s + start, "true", len) && len == 4) { *pos = i; return dup_n(s + start, len); }
    if (!strncmp(s + start, "false", len) && len == 5) { *pos = i; return dup_n(s + start, len); }
    if (!strncmp(s + start, "null", len) && len == 4) { *pos = i; return dup_n(s + start, len); }
    // Strict JSON number validation: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
    size_t j = start;
    if (j < i && s[j] == '-') j++;
    if (j >= i) return NULL;
    if (s[j] == '0') j++;
    else if (s[j] >= '1' && s[j] <= '9') { while (j < i && s[j] >= '0' && s[j] <= '9') j++; }
    else return NULL;
    if (j < i && s[j] == '.') {
        j++;
        if (j >= i || s[j] < '0' || s[j] > '9') return NULL;
        while (j < i && s[j] >= '0' && s[j] <= '9') j++;
    }
    if (j < i && (s[j] == 'e' || s[j] == 'E')) {
        j++;
        if (j < i && (s[j] == '+' || s[j] == '-')) j++;
        if (j >= i || s[j] < '0' || s[j] > '9') return NULL;
        while (j < i && s[j] >= '0' && s[j] <= '9') j++;
    }
    if (j != i) return NULL;
    *pos = i;
    return dup_n(s + start, len);
}

static void parse_json_call(const char *name_raw, size_t name_len, const char *obj, size_t obj_len, tool_call *c) {
    char *name = trimmed(name_raw, name_len);
    if (!is_func_name_ok(name)) { fail_call(c, "bad function name '%.60s'", name); free(name); return; }
    c->name = name;
    size_t i = 0;
    while (i < obj_len && jws(obj[i])) i++;
    if (i >= obj_len || obj[i] != '{') { fail_call(c, "tool arguments must be a JSON object"); return; }
    i++;
    while (i < obj_len && jws(obj[i])) i++;
    if (i < obj_len && obj[i] == '}') {
        i++;
        while (i < obj_len && jws(obj[i])) i++;
        if (i != obj_len) fail_call(c, "trailing data after JSON arguments");
        return;
    }
    for (;;) {
        while (i < obj_len && jws(obj[i])) i++;
        char *key = parse_jstr(obj, obj_len, &i);
        if (!key) { fail_call(c, "invalid JSON argument key"); return; }
        while (i < obj_len && jws(obj[i])) i++;
        if (i >= obj_len || obj[i] != ':') { free(key); fail_call(c, "expected ':' after JSON argument key"); return; }
        i++;
        while (i < obj_len && jws(obj[i])) i++;
        char *val = (i < obj_len && obj[i] == '"') ? parse_jstr(obj, obj_len, &i) : parse_jraw(obj, obj_len, &i);
        if (!val) { free(key); fail_call(c, "invalid JSON argument value"); return; }
        if (c->n == TOOL_MAX_ARGS) { free(key); free(val); fail_call(c, "more than %d parameters", TOOL_MAX_ARGS); return; }
        c->k[c->n] = key;
        c->v[c->n] = val;
        c->n++;
        while (i < obj_len && jws(obj[i])) i++;
        if (i < obj_len && obj[i] == ',') { i++; continue; }
        if (i < obj_len && obj[i] == '}') {
            i++;
            while (i < obj_len && jws(obj[i])) i++;
            if (i != obj_len) fail_call(c, "trailing data after JSON arguments");
            return;
        }
        fail_call(c, "expected ',' or '}' in JSON arguments");
        return;
    }
}

static void scan_json(tool_parser *p) {
    const size_t ol = strlen(p->open), al = strlen(p->args_open);
    for (;;) {
        if (!p->in_open) {
            const char *hit = p->sf < p->n ? memmem(p->buf + p->sf, p->n - p->sf, p->open, ol) : NULL;
            if (!hit) { p->sf = p->n >= ol ? p->n - (ol - 1) : 0; if (p->sf < p->open_at) p->sf = p->open_at; return; }
            const size_t at = (size_t)(hit - p->buf);
            if (in_fence(p->buf, at)) { p->sf = at + ol; continue; }
            p->in_open = 1;
            p->open_at = at;
            p->sf = at + ol;
        }
        const size_t name_start = p->open_at + ol;
        const char *ah = memmem(p->buf + name_start, p->n - name_start, p->args_open, al);
        const char *nh = memmem(p->buf + name_start, p->n - name_start, p->open, ol);
        if (!ah || (nh && nh < ah)) {
            if (nh) {
                const size_t next_open = (size_t)(nh - p->buf);
                tool_call *c = add_call(p);
                c->raw = dup_n(p->buf + p->open_at, next_open - p->open_at);
                c->start = p->open_at;
                c->end = next_open;
                fail_call(c, "the call has no %s", p->args_open);
                p->in_open = 0;
                p->sf = next_open;
                p->open_at = next_open;
                continue;
            }
            return;
        }
        const size_t args_pos = (size_t)(ah - p->buf);
        size_t obj_start = args_pos + al;
        while (obj_start < p->n && jws(p->buf[obj_start])) obj_start++;
        if (obj_start >= p->n) return;
        if (p->buf[obj_start] != '{') {
            const char *nh2 = memmem(p->buf + obj_start, p->n - obj_start, p->open, ol);
            if (nh2) {
                const size_t next_open = (size_t)(nh2 - p->buf);
                tool_call *c = add_call(p);
                c->raw = dup_n(p->buf + p->open_at, next_open - p->open_at);
                c->start = p->open_at;
                c->end = next_open;
                fail_call(c, "tool arguments must be a JSON object");
                p->in_open = 0;
                p->sf = next_open;
                p->open_at = next_open;
                continue;
            }
            return;
        }
        int depth = 0, in_str = 0, esc = 0;
        size_t i = obj_start, close_idx = 0;
        int found = 0;
        while (i < p->n) {
            const char ch = p->buf[i];
            if (in_str) {
                if (esc) esc = 0;
                else if (ch == '\\') esc = 1;
                else if (ch == '"') in_str = 0;
            } else {
                if (ch == '"') in_str = 1;
                else if (ch == '{') depth++;
                else if (ch == '}') {
                    depth--;
                    if (depth == 0) { close_idx = i; found = 1; break; }
                }
            }
            i++;
        }
        if (!found) return;
        tool_call *c = add_call(p);
        c->raw = dup_n(p->buf + p->open_at, close_idx + 1 - p->open_at);
        c->start = p->open_at;
        c->end = close_idx + 1;
        parse_json_call(p->buf + name_start, args_pos - name_start, p->buf + obj_start, close_idx + 1 - obj_start, c);
        p->in_open = 0;
        p->sf = close_idx + 1;
        p->open_at = p->sf;
    }
}

static void scan(tool_parser *p) {
    if (p->json) { scan_json(p); return; }
    const size_t ol = strlen(p->open), cl = strlen(p->close);
    for (;;) {
        if (!p->in_open) {
            const char *hit = p->sf < p->n ? memmem(p->buf + p->sf, p->n - p->sf, p->open, ol) : NULL;
            if (!hit) { p->sf = p->n >= ol ? p->n - (ol - 1) : 0; if (p->sf < p->open_at) p->sf = p->open_at; return; } // a partial tag at the end waits for its rest
            const size_t at = (size_t)(hit - p->buf);
            if (in_fence(p->buf, at)) { p->sf = at + ol; continue; } // a call in a code block is text
            p->in_open = 1;
            p->open_at = at;
            p->sf = at + ol;
        }
        const char *hit = p->sf < p->n ? memmem(p->buf + p->sf, p->n - p->sf, p->close, cl) : NULL;
        if (!hit) { p->sf = p->n >= cl ? (p->n - (cl - 1) > p->open_at + ol ? p->n - (cl - 1) : p->open_at + ol) : p->open_at + ol; return; }
        const size_t end = (size_t)(hit - p->buf);
        tool_call *c = add_call(p);
        c->raw = dup_n(p->buf + p->open_at, end + cl - p->open_at);
        c->start = p->open_at;
        c->end = end + cl;
        parse_block(p, p->buf + p->open_at + ol, end - p->open_at - ol, c);
        p->in_open = 0;
        p->sf = end + cl;
        p->open_at = p->sf;
    }
}

void tool_parser_feed(tool_parser *p, const char *text, size_t n) {
    if (p->n + n + 1 > p->cap) { p->cap = (p->n + n + 1) * 2; p->buf = realloc(p->buf, p->cap); if (!p->buf) die("out of memory"); }
    memcpy(p->buf + p->n, text, n);
    p->n += n;
    p->buf[p->n] = 0;
    scan(p);
}

size_t tool_parser_safe(const tool_parser *p) {
    if (p->in_open) return p->open_at;
    size_t k = strlen(p->open) - 1;
    if (k > p->n) k = p->n;
    while (k && memcmp(p->buf + p->n - k, p->open, k)) k--;
    return p->n - k;
}

void tool_parser_finish(tool_parser *p) {
    if (!p->in_open) return;
    tool_call *c = add_call(p);
    c->raw = dup_n(p->buf + p->open_at, p->n - p->open_at);
    c->start = p->open_at;
    c->end = p->n;
    if (p->json) fail_call(c, "the reply ended inside a tool call");
    else fail_call(c, "the reply ended inside a tool call (no %s)", p->close);
    p->in_open = 0;
}

// ---- scope: the root, hidden and secret files
//
// Every decision is made on the path relative to the root, never on a file name alone: a path is hidden when any part of it starts with '.', secret when any part matches the
// secret lists or when it is .git/config. A call needs the user's approval for the hidden and secret parts of its OWN target (the path argument); that approval opens that target
// only. Everything a listing or a walk meets below the target is judged again by its full path: dot-named entries are never listed or searched, and secret paths only when the
// target itself was approved as secret. The "ask" mode adds a question to every call and never lowers any of this.

// Names that are asked about even inside the root (shell-style patterns on a path component, upper and lower case alike). One list.
static const char *const secret_names[] = {".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", "id_*", ".netrc", "_netrc", ".npmrc", ".pypirc",
                                           "*.p12", "*.pfx", "*.kdbx", "*.keystore", "*.jks", "credentials", "credentials.json", "secrets.*", ".htpasswd", ".git-credentials", ".envrc",
                                           // what was typed at a shell, a prompt or a pager is as secret as a key
                                           ".bash_history", ".zsh_history", "fish_history", ".python_history", ".lesshst", ".mysql_history", ".psql_history"};
static const char *const secret_dirs[] = {".ssh", ".gnupg", ".aws", ".kube", ".docker"};

// Directories that find_files and search do not walk into (build output and dependencies are noise and can be huge); list_dir and read_file still open them when asked.
static const char *const skip_dirs[] = {"build", "build-*", "node_modules", "__pycache__", "target", "dist", "venv"};
static int skip_dir_name(const char *name) {
    for (size_t i = 0; i < sizeof skip_dirs / sizeof *skip_dirs; i++) if (!fnmatch(skip_dirs[i], name, 0)) return 1;
    return 0;
}

static int is_secret_rel(const char *rel) { // rel: a path relative to the root, no leading slash
    if (!strcasecmp(rel, ".git/config") || strcasestr(rel, "/.git/config")) return 1;
    char *c = xstrdup(rel);
    int hit = 0;
    for (char *save, *part = strtok_r(c, "/", &save); part && !hit; part = strtok_r(NULL, "/", &save)) {
        for (size_t i = 0; i < sizeof secret_names / sizeof *secret_names && !hit; i++) hit = fnmatch(secret_names[i], part, FNM_CASEFOLD) == 0;
        for (size_t i = 0; i < sizeof secret_dirs / sizeof *secret_dirs && !hit; i++) hit = !strcasecmp(secret_dirs[i], part);
    }
    free(c);
    return hit;
}
static int is_hidden_rel(const char *rel) { // any part starts with '.'
    for (const char *p = rel; *p;) {
        if (*p == '.' && p[1] != '/' && p[1] != 0) return 1;
        const char *s = strchr(p, '/');
        if (!s) break;
        p = s + 1;
    }
    return 0;
}
// What approval a path needs: TA_HIDDEN, TA_SECRET (a secret path is always hidden or named like a secret: approving it as secret is the one approval it needs).
static int need_of_rel(const char *rel) { return (is_hidden_rel(rel) ? TA_HIDDEN : 0) | (is_secret_rel(rel) ? TA_SECRET : 0); }

typedef tools_rpath rpath;

static int under(const char *path, const char *root) { // path is the root or inside it (a sibling that starts with the root's name is not)
    const size_t rl = strlen(root);
    if (strncmp(path, root, rl)) return 0;
    return path[rl] == 0 || path[rl] == '/' || rl == 1;
}

// The lexical form of cand (no symlinks looked at): "." parts and repeated slashes removed, ".." resolved. Returns 0 when it goes above the filesystem root.
static int lexical(const char *cand, char *out, size_t n) {
    char *c = xstrdup(cand);
    char *parts[512];
    int np = 0;
    for (char *save, *part = strtok_r(c, "/", &save); part; part = strtok_r(NULL, "/", &save)) {
        if (!strcmp(part, ".")) continue;
        if (!strcmp(part, "..")) { if (!np) { free(c); return 0; } np--; continue; }
        if (np == 512) { free(c); return 0; }
        parts[np++] = part;
    }
    size_t o = 0;
    out[0] = 0;
    for (int i = 0; i < np; i++) o += (size_t)snprintf(out + o, o < n ? n - o : 0, "/%s", parts[i]);
    if (!np) snprintf(out, n, "/");
    free(c);
    return 1;
}

// 0: resolved inside the root; -1: no such file (err says why); -2: outside the root. A path that is outside gets the same answer whether it exists or not: it is judged lexically
// first (the path as written, joined to the root) and then, when it does not exist, by its nearest existing ancestor.
static int resolve(const char *arg, rpath *r, char *err, size_t en) {
    const char *root = tools_root();
    if (!*root) { snprintf(err, en, "the tools root cannot be resolved"); return -1; }
    char cand[PATH_MAX * 2], lex[PATH_MAX * 2];
    if (!arg || !*arg) arg = ".";
    if (arg[0] == '/') snprintf(cand, sizeof cand, "%s", arg);
    else snprintf(cand, sizeof cand, "%s/%s", root, arg);
    if (!lexical(cand, lex, sizeof lex) || !under(lex, root)) { snprintf(err, en, "%s is outside the tools root", arg); return -2; }
    char *rp = realpath(cand, NULL);
    if (!rp) {
        const int e = errno;
        char anc[PATH_MAX * 2];
        snprintf(anc, sizeof anc, "%s", lex);
        for (;;) { // the nearest ancestor that exists
            char *slash = strrchr(anc, '/');
            if (!slash || slash == anc) { anc[1] = 0; break; }
            *slash = 0;
            char *dp = realpath(anc, NULL);
            if (dp) { const int in = under(dp, root); free(dp); if (!in) { snprintf(err, en, "%s is outside the tools root", arg); return -2; } break; }
        }
        snprintf(err, en, "%s: %s", arg, strerror(e));
        return -1;
    }
    if (!under(rp, root)) { free(rp); snprintf(err, en, "%s is outside the tools root", arg); return -2; }
    const size_t rl = strlen(root);
    r->abs = rp;
    r->rel = rp + rl + (rp[rl] == '/' ? 1 : 0);
    if (rl == 1) r->rel = rp + 1;
    r->need = need_of_rel(r->rel);
    return 0;
}

// ---- opening: every file and directory is opened from a descriptor of the root, one component at a time with O_NOFOLLOW, from the resolved relative path. A component that
// became a symlink between the check and the open makes the open fail (ELOOP); nothing is followed, so nothing can lead out of the root or into a secret by a swap.

static int open_beneath(const char *rel, int flags) {
    const char *root = tools_root();
    int dfd = open(root, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) return -1;
    char *c = xstrdup(rel);
    char *save = NULL;
    char *part = strtok_r(c, "/", &save);
    int fd = -1;
    if (!part) { // the root itself
        fd = dfd;
        dfd = -1;
    }
    while (part) {
        char *next = strtok_r(NULL, "/", &save);
        if (!strcmp(part, "..") || !strcmp(part, ".")) { close(dfd); free(c); errno = EINVAL; return -1; }
        const int f = next ? O_RDONLY | O_DIRECTORY : flags;
        fd = openat(dfd, part, f | O_NOFOLLOW | O_CLOEXEC);
        close(dfd);
        dfd = fd;
        if (fd < 0) break;
        part = next;
    }
    free(c);
    return fd;
}

static void test_pause(void) { // SLUICE_TEST_TOOLS_PAUSE_US=N (test only): wait between the check of a path and its opening, so a test can swap a symlink in
    const char *e = getenv("SLUICE_TEST_TOOLS_PAUSE_US");
    if (e) usleep((useconds_t)atoi(e));
}

// The path argument of a call (NULL when the tool has none).
static const char *path_arg(const tool_call *c) {
    if (!c->name) return NULL;
    if (!strcmp(c->name, "list_dir") || !strcmp(c->name, "read_file") || !strcmp(c->name, "search")) return tool_arg(c, "path");
    return NULL;
}

static int known_tool(const char *name) { for (int i = 0; i < N_DEFS; i++) if (!strcmp(defs[i].name, name)) return 1; return 0; }

tool_verdict tools_check(const tool_call *c, char *why, size_t wn, char *cls, size_t cn, int *need) {
    if (why && wn) why[0] = 0;
    if (cls && cn) cls[0] = 0;
    if (need) *need = 0;
    if (!c->name || c->error || !known_tool(c->name)) return TV_ALLOW; // nothing to run: the result is an error text
    const char *pa = path_arg(c);
    int nd = 0;
    if (pa || !strcmp(c->name, "list_dir") || !strcmp(c->name, "search")) {
        rpath r = {0};
        char err[256];
        const int rc = resolve(pa, &r, err, sizeof err);
        if (rc == -2) { snprintf(why, wn, "%s", err); return TV_REFUSE; }
        if (rc == 0) { nd = r.need; free(r.abs); }
    }
    if (nd) {
        const char *kind = (nd & TA_SECRET) ? "secret" : "hidden";
        if (need) *need = nd;
        snprintf(why, wn, "%s file or directory '%.100s'", kind, pa ? pa : ".");
        snprintf(cls, cn, "%s:%s", c->name, kind);
        return TV_ASK;
    }
    if (g_mode == TOOLS_ASK) {
        snprintf(why, wn, "every tool call asks (--tools ask)");
        snprintf(cls, cn, "%s:any", c->name);
        return TV_ASK; // need stays 0: a yes here opens nothing that the auto mode keeps closed
    }
    return TV_ALLOW;
}

void tools_describe(const tool_call *c, char *out, size_t n) {
    size_t o = (size_t)snprintf(out, n, "%s", c->name ? c->name : "(malformed call)");
    for (int i = 0; i < c->n && o + 1 < n; i++) {
        char v[80];
        snprintf(v, sizeof v, "%s", c->v[i]);
        for (char *q = v; *q; q++) if (*q == '\n' || *q == '\r' || *q == '\t') *q = ' ';
        o += (size_t)snprintf(out + o, n - o, " %s=%s", c->k[i], v);
    }
}

// ---- running

static int valid_utf8(const unsigned char *s, size_t n) {
    for (size_t i = 0; i < n;) {
        const unsigned char c = s[i];
        size_t l = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (!l || c == 0xc0 || c == 0xc1 || c > 0xf4) return 0;
        if (i + l > n) return l > 1 && n - i < l; // a character cut at the end of the window is not an error
        for (size_t k = 1; k < l; k++) if ((s[i + k] & 0xc0) != 0x80) return 0;
        i += l;
    }
    return 1;
}

// Binary: a NUL byte or invalid UTF-8 in the first 8 KiB.
static int looks_binary(FILE *f) {
    unsigned char b[8192];
    const size_t n = fread(b, 1, sizeof b, f);
    rewind(f);
    if (memchr(b, 0, n)) return 1;
    return !valid_utf8(b, n);
}

// One line, bounded: at most cap-1 bytes are kept (*cut set when the line was longer); the rest of the line is read and dropped without being stored. Returns the bytes
// consumed from the file (0 at the end), the text without its newline in buf.
static size_t read_line_bounded(FILE *f, char *buf, size_t cap, int *cut, size_t *len_out) {
    size_t used = 0, kept = 0;
    int c;
    *cut = 0;
    while ((c = fgetc(f)) != EOF) {
        used++;
        if (c == '\n') break;
        if (kept + 1 < cap) buf[kept++] = (char)c;
        else *cut = 1;
        if (used > MAX_READ_SCAN_BYTES) break; // a line without end: the caller sees how much was consumed
    }
    buf[kept] = 0;
    *len_out = kept;
    return used;
}

static void clean_name(sb *o, const char *s) { // a name that is not UTF-8 is shown with ? for the bad bytes
    const size_t n = strlen(s);
    for (size_t i = 0; i < n;) {
        const unsigned char c = (unsigned char)s[i];
        size_t l = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        int ok = l && i + l <= n && (c >= 0x20) && c != 0x7f;
        for (size_t k = 1; ok && k < l; k++) ok = (s[i + k] & 0xc0) == 0x80;
        if (ok) { sb_add(o, s + i, l); i += l; }
        else { sb_str(o, "?"); i++; }
    }
}

static void note_cut(sb *o, const char *what) { sb_f(o, "\n[cut: %s]", what); }

static char *err_result(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static char *err_result(const char *fmt, ...) {
    char t[600], r[700];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(t, sizeof t, fmt, ap);
    va_end(ap);
    snprintf(r, sizeof r, "error: %s", t);
    return xstrdup(r);
}

static int cmp_names(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

// The sorted names in the directory behind dfd (which is closed).
static char **read_dir_fd(int dfd, int *n) {
    DIR *d = fdopendir(dfd);
    *n = 0;
    if (!d) { close(dfd); return NULL; }
    char **v = NULL;
    int c = 0, cnt = 0;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        if (cnt == c) { c = c ? c * 2 : 64; v = realloc(v, (size_t)c * sizeof *v); if (!v) die("out of memory"); }
        v[cnt++] = xstrdup(e->d_name);
    }
    closedir(d);
    if (cnt) qsort(v, (size_t)cnt, sizeof *v, cmp_names);
    *n = cnt;
    return v;
}

static int join_rel(char *out, size_t n, const char *dir, const char *name) { return snprintf(out, n, "%s%s%s", dir, *dir ? "/" : "", name); }

// What of a path found below the target may be shown: a dot-named entry never, a secret path only when the target itself was approved as secret.
static int entry_shown(const char *name, const char *rel, int allow) {
    if (name[0] == '.') return 0;
    if (is_secret_rel(rel) && !(allow & TA_SECRET)) return 0;
    return 1;
}

static char *do_list_dir(const tool_call *c, int allow) {
    rpath r = {0};
    char err[300];
    const int rc = resolve(tool_arg(c, "path"), &r, err, sizeof err);
    if (rc) return err_result("%s", err);
    if (r.need & ~allow) { free(r.abs); return err_result("the path needs the user's approval and did not get it"); }
    test_pause();
    const int fd = open_beneath(r.rel, O_RDONLY | O_DIRECTORY);
    if (fd < 0) { char *e = errno == ENOTDIR ? err_result("not a directory: %s", tool_arg(c, "path") ? tool_arg(c, "path") : ".") : err_result("cannot open the directory: %s", strerror(errno)); free(r.abs); return e; }
    const int dfd = dup(fd);
    int n = 0;
    char **v = read_dir_fd(fd, &n);
    sb o = {0};
    int shown = 0, hidden = 0;
    for (int i = 0; i < n; i++) {
        char rel[PATH_MAX * 2];
        join_rel(rel, sizeof rel, r.rel, v[i]);
        if (!entry_shown(v[i], rel, allow)) { hidden++; free(v[i]); continue; }
        if (shown >= MAX_LIST_ENTRIES) { free(v[i]); continue; }
        struct stat st;
        const int isdir = !fstatat(dfd, v[i], &st, AT_SYMLINK_NOFOLLOW) && S_ISDIR(st.st_mode);
        clean_name(&o, v[i]);
        sb_str(&o, isdir ? "/\n" : "\n");
        shown++;
        free(v[i]);
    }
    free(v);
    close(dfd);
    if (n - hidden > shown) sb_f(&o, "[cut: %d more entries]\n", n - hidden - shown);
    if (hidden) sb_f(&o, "[%d hidden or secret entries not listed]\n", hidden);
    if (!shown && !hidden) sb_str(&o, "(empty directory)\n");
    free(r.abs);
    return sb_take(&o);
}

static char *do_read_file(const tool_call *c, int allow, int *cut) {
    rpath r = {0};
    char err[300];
    const char *pa = tool_arg(c, "path");
    if (!pa || !*pa) return err_result("read_file needs a path");
    const int rc = resolve(pa, &r, err, sizeof err);
    if (rc) return err_result("%s", err);
    if (r.need & ~allow) { free(r.abs); return err_result("the path needs the user's approval and did not get it (it changed after the check, or the call was not approved)"); }
    long start = 1, maxl = DEFAULT_READ_LINES;
    const char *a = tool_arg(c, "start_line"), *b = tool_arg(c, "max_lines");
    if (a && *a) { char *e; start = strtol(a, &e, 10); if (*e || start < 1) { free(r.abs); return err_result("start_line must be a number of 1 or more"); } }
    if (b && *b) { char *e; maxl = strtol(b, &e, 10); if (*e || maxl < 1) { free(r.abs); return err_result("max_lines must be a number of 1 or more"); } }
    if (maxl > MAX_RESULT_LINES) maxl = MAX_RESULT_LINES;
    test_pause();
    const int fd = open_beneath(r.rel, O_RDONLY | O_NONBLOCK); // a FIFO or device does not block the open; fstat below refuses it
    free(r.abs);
    if (fd < 0) return err_result("cannot read %s: %s", pa, errno == ELOOP || errno == ENOTDIR ? "the path changed while it was being opened" : strerror(errno));
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode)) { close(fd); return err_result("not a regular file: %s", pa); }
    FILE *f = fdopen(fd, "rb");
    if (!f) { close(fd); return err_result("cannot read %s: %s", pa, strerror(errno)); }
    if (looks_binary(f)) { fclose(f); return err_result("%s is a binary file (a NUL byte or invalid UTF-8); not shown", pa); }
    sb o = {0};
    char line[MAX_LINE_BYTES + 1];
    size_t scanned = 0, len;
    long ln = 0, given = 0;
    int more = 0, stopped = 0, lcut;
    for (;;) {
        const size_t used = read_line_bounded(f, line, sizeof line, &lcut, &len);
        if (!used) break;
        scanned += used;
        ln++;
        if (scanned > MAX_READ_SCAN_BYTES) { stopped = 1; if (ln >= start) lcut = 1; }
        if (ln < start) { if (stopped) break; continue; }
        if (given >= maxl || o.n >= MAX_RESULT_BYTES) { more = 1; break; }
        while (len && line[len - 1] == '\r') line[--len] = 0;
        sb_f(&o, "%ld: ", ln);
        size_t l = len;
        if (lcut) { // do not leave half a character: drop a trailing incomplete sequence
            size_t k = l;
            while (k && l - k < 3 && ((unsigned char)line[k - 1] & 0xc0) == 0x80) k--;
            if (k) {
                const unsigned char lead = (unsigned char)line[k - 1];
                const size_t need = lead >= 0xf0 ? 4 : lead >= 0xe0 ? 3 : lead >= 0xc0 ? 2 : 1;
                if (need > 1 && l - (k - 1) < need) l = k - 1;
            }
        }
        sb_add(&o, line, l);
        if (lcut) { sb_str(&o, " [line cut]"); *cut = 1; }
        sb_str(&o, "\n");
        given++;
        if (stopped) break;
    }
    fclose(f);
    if (!given && !stopped) sb_f(&o, "(no lines from line %ld: the file has %ld)\n", start, ln);
    if (more) { char t[96]; snprintf(t, sizeof t, "the file goes on after line %ld; ask again with start_line=%ld", ln - 1, ln); note_cut(&o, t); *cut = 1; }
    if (stopped) { note_cut(&o, "stopped scanning at 8 MiB"); *cut = 1; }
    return sb_take(&o);
}

// ---- walking (find_files, search): breadth first (the files of a directory before its subdirectories, so the shallow files of a big project are found before the walk limit
// is reached); every directory and file is opened by open_beneath from its relative path; symlinks are never followed or listed.

typedef struct { int visited, stop; } walk_t;
typedef void (*visit_fn)(const char *rel, void *ctx, walk_t *w);
typedef struct { char *rel; int depth; } wdir;

static void walk(const char *start_rel, int allow, visit_fn fn, void *ctx, walk_t *w) {
    wdir *q = xmalloc(sizeof *q);
    size_t qn = 1, qc = 1;
    q[0] = (wdir){xstrdup(start_rel), 0};
    for (size_t qi = 0; qi < qn; qi++) {
        wdir d = q[qi];
        int n = 0;
        char **v = NULL;
        int dfd = -1;
        if (!w->stop && d.depth <= MAX_WALK_DEPTH) {
            const int fd = open_beneath(d.rel, O_RDONLY | O_DIRECTORY);
            if (fd >= 0) { dfd = dup(fd); v = read_dir_fd(fd, &n); }
        }
        for (int i = 0; i < n; i++) {
            char *name = v[i];
            char fr[PATH_MAX * 2];
            join_rel(fr, sizeof fr, d.rel, name);
            struct stat st;
            if (!w->stop && entry_shown(name, fr, allow) && !fstatat(dfd, name, &st, AT_SYMLINK_NOFOLLOW)) {
                if (++w->visited > MAX_WALK_ENTRIES) w->stop = 1;
                else if (S_ISDIR(st.st_mode)) {
                    if (!skip_dir_name(name)) {
                        if (qn == qc) { qc *= 2; q = realloc(q, qc * sizeof *q); if (!q) die("out of memory"); }
                        q[qn++] = (wdir){xstrdup(fr), d.depth + 1};
                    }
                } else if (S_ISREG(st.st_mode)) fn(fr, ctx, w);
            }
            free(name);
        }
        free(v);
        if (dfd >= 0) close(dfd);
        free(d.rel);
    }
    free(q);
}

typedef struct { sb o; const char *pat; int matches, listed; } find_ctx;
static void find_visit(const char *rel, void *vctx, walk_t *w) {
    find_ctx *c = vctx;
    const char *base = strrchr(rel, '/');
    base = base ? base + 1 : rel;
    if (fnmatch(c->pat, rel, 0) && fnmatch(c->pat, base, 0)) return;
    c->matches++;
    if (c->listed < MAX_FIND_RESULTS) { clean_name(&c->o, rel); sb_str(&c->o, "\n"); c->listed++; }
    else if (c->matches > MAX_FIND_RESULTS * 5) w->stop = 1;
}

static char *do_find_files(const tool_call *c, int *cut) {
    const char *pat = tool_arg(c, "pattern");
    if (!pat || !*pat) return err_result("find_files needs a pattern");
    find_ctx fc = {.pat = pat};
    walk_t w = {0};
    walk("", 0, find_visit, &fc, &w);
    if (!fc.matches) sb_str(&fc.o, "(no file matches)\n");
    if (fc.matches > fc.listed) { char t[96]; snprintf(t, sizeof t, "%d%s matches, %d shown", fc.matches, w.stop ? "+" : "", fc.listed); note_cut(&fc.o, t); *cut = 1; }
    else if (w.stop) { note_cut(&fc.o, "the walk stopped after 20,000 entries"); *cut = 1; }
    return sb_take(&fc.o);
}

typedef struct { sb o; regex_t re; int use_re; const char *text; int matches, files; } search_ctx;

static void search_file(const char *rel, void *vctx, walk_t *w) {
    search_ctx *c = vctx;
    const int fd = open_beneath(rel, O_RDONLY | O_NONBLOCK);
    if (fd < 0) return;
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size > (off_t)MAX_SEARCH_FILE_BYTES) { close(fd); return; }
    FILE *f = fdopen(fd, "rb");
    if (!f) { close(fd); return; }
    if (looks_binary(f)) { fclose(f); return; }
    c->files++;
    char line[4097];
    size_t len;
    long ln = 0;
    int lcut;
    while (read_line_bounded(f, line, sizeof line, &lcut, &len) && !w->stop) {
        ln++;
        while (len && line[len - 1] == '\r') line[--len] = 0;
        const int hit = c->use_re ? regexec(&c->re, line, 0, NULL, 0) == 0 : strstr(line, c->text) != NULL;
        if (!hit) continue;
        if (++c->matches > MAX_SEARCH_MATCHES) { w->stop = 1; break; }
        clean_name(&c->o, rel);
        sb_f(&c->o, ":%ld: ", ln);
        if (len > 200) { size_t l = 200; while (l && ((unsigned char)line[l] & 0xc0) == 0x80) l--; sb_add(&c->o, line, l); sb_str(&c->o, " [line cut]"); }
        else clean_name(&c->o, line);
        sb_str(&c->o, "\n");
    }
    fclose(f);
}

static char *do_search(const tool_call *c, int allow, int *cut) {
    const char *text = tool_arg(c, "text");
    if (!text || !*text) return err_result("search needs a text");
    rpath r = {0};
    char err[300];
    if (resolve(tool_arg(c, "path"), &r, err, sizeof err)) return err_result("%s", err);
    if (r.need & ~allow) { free(r.abs); return err_result("the path needs the user's approval and did not get it"); }
    search_ctx sc = {.text = text};
    sc.use_re = regcomp(&sc.re, text, REG_EXTENDED | REG_NOSUB) == 0; // not a valid expression: the text is looked for as it is
    walk_t w = {0};
    test_pause();
    const int fd = open_beneath(r.rel, O_RDONLY | O_NONBLOCK);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { if (fd >= 0) close(fd); free(r.abs); if (sc.use_re) regfree(&sc.re); return err_result("cannot read %s", tool_arg(c, "path") ? tool_arg(c, "path") : "."); }
    close(fd);
    if (S_ISDIR(st.st_mode)) walk(r.rel, allow, search_file, &sc, &w);
    else if (S_ISREG(st.st_mode)) search_file(r.rel, &sc, &w);
    free(r.abs);
    if (sc.use_re) regfree(&sc.re);
    if (!sc.matches) sb_f(&sc.o, "(no match in %d files)\n", sc.files);
    if (sc.matches > MAX_SEARCH_MATCHES) { note_cut(&sc.o, "more than 100 matches; narrow the search"); *cut = 1; }
    else if (w.stop) { note_cut(&sc.o, "the walk stopped after 20,000 entries"); *cut = 1; }
    return sb_take(&sc.o);
}

char *tools_execute(const tool_call *c, int allow, int *cut) {
    int dummy;
    if (!cut) cut = &dummy;
    *cut = 0;
    if (c->error || !c->name) return err_result("malformed tool call: %s. Call a tool exactly in the format of the instructions.", c->error ? c->error : "no function name");
    char *res;
    if (!strcmp(c->name, "list_dir")) res = do_list_dir(c, allow);
    else if (!strcmp(c->name, "read_file")) res = do_read_file(c, allow, cut);
    else if (!strcmp(c->name, "find_files")) res = do_find_files(c, cut);
    else if (!strcmp(c->name, "search")) res = do_search(c, allow, cut);
    else return err_result("unknown tool '%.60s'. The tools are list_dir, read_file, find_files and search", c->name);
    if (strlen(res) > MAX_RESULT_BYTES) { // a last bound for every tool
        size_t l = MAX_RESULT_BYTES;
        while (l && ((unsigned char)res[l] & 0xc0) == 0x80) l--;
        res[l] = 0;
        char *r2 = xmalloc(l + 64);
        snprintf(r2, l + 64, "%s\n[cut: result limit 32 KiB]", res);
        free(res);
        res = r2;
        *cut = 1;
    }
    return res;
}

// ---- the path rules and the tool list as public functions (tools.h), for sluice-agent
int tools_resolve(const char *arg, tools_rpath *r, char *err, size_t en) { return resolve(arg, r, err, en); }
int tools_need_of_rel(const char *rel) { return need_of_rel(rel); }
int tools_lexical(const char *cand, char *out, size_t n) { return lexical(cand, out, n); }
int tools_under(const char *path, const char *root) { return under(path, root); }
int tools_open_beneath(const char *rel, int flags) { return open_beneath(rel, flags); }
char *tools_json(const char *name) {
    for (int i = 0; i < N_DEFS; i++)
        if (!strcmp(defs[i].name, name)) return tool_json(i);
    return NULL;
}
