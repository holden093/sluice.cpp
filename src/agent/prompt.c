// The system prompt (docs/dev/agent.md, "The system prompt"): the file of a model, the lookup, and the copy that is built in.
#include "prompt.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAX_PROMPT_BYTES 16384
#define MAX_FILE_BYTES 65536

// default.prompt as the build read it (cmake/agent.cmake)
extern const unsigned char agent_default_prompt_file[];
extern const unsigned long agent_default_prompt_size;

// The length of the UTF-8 character at s (n bytes left) and its code point, or 0 for bytes that are not well-formed UTF-8.
static int utf8_char(const unsigned char *s, size_t n, unsigned *cp) {
    if (s[0] < 0x80) return *cp = s[0], 1;
    int len = s[0] >= 0xf0 ? 4 : s[0] >= 0xe0 ? 3 : s[0] >= 0xc2 ? 2 : 0;
    if (!len || s[0] > 0xf4 || (size_t)len > n) return 0;
    unsigned c = s[0] & (0xff >> (len + 1));
    for (int i = 1; i < len; i++) {
        if ((s[i] & 0xc0) != 0x80) return 0;
        c = c << 6 | (s[i] & 0x3f);
    }
    if ((len == 3 && c < 0x800) || (len == 4 && c < 0x10000) || c > 0x10ffff || (c >= 0xd800 && c <= 0xdfff)) return 0;
    return *cp = c, len;
}

// characters that a model's instructions must not hide: controls, and the ones that are not seen or that turn the text around
static int is_hidden_character(unsigned c) {
    return (c < 0x20 && c != '\n' && c != '\t') || (c >= 0x7f && c <= 0x9f) || c == 0xad || (c >= 0x200b && c <= 0x200f) ||
           (c >= 0x2028 && c <= 0x202e) || (c >= 0x2060 && c <= 0x206f) || c == 0xfeff || (c >= 0xe0000 && c <= 0xe007f);
}

static int blank(const char *s, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (s[i] != ' ' && s[i] != '\t') return 0;
    return 1;
}

static int bad(char *err, size_t errn, const char *name, int line, const char *why, const char *arg) {
    if (line)
        snprintf(err, errn, "%.300s: line %d: %s%s", name, line, why, arg);
    else
        snprintf(err, errn, "%.300s: %s%s", name, why, arg);
    return -1;
}

int agent_prompt_parse_all(const char *text, size_t n, const char *name, char **system, char **persona, char **compact, char *err, size_t errn) {
    static const char *const names[3] = {"system", "persona", "compact"};
    char *body[3] = {malloc(n + 2), malloc(n + 2), malloc(n + 2)};
    size_t used[3] = {0, 0, 0};
    int seen[3] = {0, 0, 0}, cur = -1, line_no = 0, rc = -1;
    if (!body[0] || !body[1] || !body[2]) {
        bad(err, errn, name, 0, "memory is short", "");
        goto done;
    }
    for (size_t at = 0; at < n;) {
        const char *line = text + at;
        const char *nl = memchr(line, '\n', n - at);
        const size_t len = nl ? (size_t)(nl - line) : n - at;
        at += len + (nl != NULL);
        line_no++;
        for (size_t i = 0; i < len;) {
            unsigned cp = 0;
            const int w = utf8_char((const unsigned char *)line + i, len - i, &cp);
            if (!w) {
                bad(err, errn, name, line_no, "it is not valid UTF-8", "");
                goto done;
            }
            if (is_hidden_character(cp)) {
                bad(err, errn, name, line_no, "it has a control character, or one that is not shown", "");
                goto done;
            }
            i += (size_t)w;
        }
        size_t end = len;
        while (end && (line[end - 1] == ' ' || line[end - 1] == '\t')) end--;
        if (end >= 2 && line[0] == '[' && line[end - 1] == ']') {  // a section
            char section[64], what[120];
            snprintf(section, sizeof section, "%.*s", (int)(end - 2 > 40 ? 40 : end - 2), line + 1);
            int k = 0;
            while (k < 3 && strcmp(section, names[k])) k++;
            if (k == 3) {
                snprintf(what, sizeof what, "[%.40s]; only [system], [persona] and [compact] are known", section);
                bad(err, errn, name, line_no, "unknown section ", what);
                goto done;
            }
            if (seen[k]) {
                snprintf(what, sizeof what, "a second [%s] section", names[k]);
                bad(err, errn, name, line_no, what, "");
                goto done;
            }
            seen[k] = 1;
            cur = k;
            continue;
        }
        if (cur >= 0) {
            memcpy(body[cur] + used[cur], line, len);
            used[cur] += len;
            body[cur][used[cur]++] = '\n';
        } else if (!blank(line, len) && line[0] != '#') {
            bad(err, errn, name, line_no, "text before the first section (only blank lines and # comments may come first)", "");
            goto done;
        }
    }
    if (!seen[0] && !seen[1] && !seen[2]) {
        bad(err, errn, name, 0, "it has no [system] section (and no other section)", "");
        goto done;
    }
    size_t start[3] = {0, 0, 0};
    for (int k = 0; k < 3; k++) {
        if (!seen[k]) continue;
        // without the blank lines around it
        while (start[k] < used[k]) {
            const char *line_end = memchr(body[k] + start[k], '\n', used[k] - start[k]);
            if (!line_end || !blank(body[k] + start[k], (size_t)(line_end - body[k]) - start[k])) break;
            start[k] = (size_t)(line_end - body[k]) + 1;
        }
        while (used[k] > start[k] && (body[k][used[k] - 1] == '\n' || body[k][used[k] - 1] == ' ' || body[k][used[k] - 1] == '\t')) used[k]--;
        char what[100];
        if (used[k] == start[k]) {
            snprintf(what, sizeof what, "the [%s] section is empty", names[k]);
            bad(err, errn, name, 0, what, "");
            goto done;
        }
        if (used[k] - start[k] > MAX_PROMPT_BYTES) {
            snprintf(what, sizeof what, "the [%s] section is longer than 16384 bytes", names[k]);
            bad(err, errn, name, 0, what, "");
            goto done;
        }
        memmove(body[k], body[k] + start[k], used[k] - start[k]);
        body[k][used[k] - start[k]] = 0;
    }
    char **to[3] = {system, persona, compact};
    for (int k = 0; k < 3; k++) {
        *to[k] = seen[k] ? body[k] : NULL;
        if (seen[k]) body[k] = NULL;
    }
    rc = 0;
done:
    free(body[0]);
    free(body[1]);
    free(body[2]);
    return rc;
}

int agent_prompt_parse_sections(const char *text, size_t n, const char *name, char **system, char **compact, char *err, size_t errn) {
    char *persona = NULL;
    const int rc = agent_prompt_parse_all(text, n, name, system, &persona, compact, err, errn);
    free(persona);
    return rc;
}

int agent_prompt_parse(const char *text, size_t n, const char *name, char **out, char *err, size_t errn) {
    char *compact = NULL;
    const int rc = agent_prompt_parse_sections(text, n, name, out, &compact, err, errn);
    free(compact);
    if (!rc && !*out) return bad(err, errn, name, 0, "it has no [system] section", "");
    return rc;
}

static char *builtin_system, *builtin_persona_text, *builtin_compact_text;
static int builtin_done;

static void builtin_parse(void) {
    char err[300];
    if (builtin_done) return;
    builtin_done = 1;
    if (agent_prompt_parse_all((const char *)agent_default_prompt_file, agent_default_prompt_size, "default.prompt", &builtin_system,
                               &builtin_persona_text, &builtin_compact_text, err, sizeof err) ||
        !builtin_system)
        builtin_system = builtin_persona_text = builtin_compact_text = NULL;
}

const char *agent_prompt_builtin(void) {
    builtin_parse();
    return builtin_system ? builtin_system : "";
}

const char *agent_prompt_builtin_compact(void) {
    builtin_parse();
    return builtin_compact_text ? builtin_compact_text : "";
}

const char *agent_prompt_builtin_persona(void) {
    builtin_parse();
    return builtin_persona_text ? builtin_persona_text : "";
}

static char *persona_current;  // the [persona] section of the file the prompt came from, or NULL

const char *agent_prompt_persona(void) { return persona_current ? persona_current : agent_prompt_builtin_persona(); }

char *agent_prompt_with_persona(const char *system, int persona) {
    const char *manner = persona ? agent_prompt_persona() : "";
    const size_t n = strlen(system) + (*manner ? 2 + strlen(manner) : 0);
    char *out = malloc(n + 1);
    if (out) snprintf(out, n + 1, "%s%s%s", system, *manner ? "\n\n" : "", manner);
    return out;
}

static char *compact_current;  // the [compact] section of the file the prompt came from, or NULL

const char *agent_prompt_compact(void) { return compact_current ? compact_current : agent_prompt_builtin_compact(); }

// ---- the lookup

// The file at path: 1 and the prompt in *out; 0 if there is no such file (nor folder); -1 with err.
static int read_one(const char *path, char **out, char **persona, char **compact, char *err, size_t errn) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        if (errno == ENOENT || errno == ENOTDIR) return 0;
        return snprintf(err, errn, "cannot read the prompt file %.300s: %s", path, strerror(errno)), -1;
    }
    char *text = malloc(MAX_FILE_BYTES + 1);
    const size_t n = text ? fread(text, 1, MAX_FILE_BYTES + 1, f) : 0;
    const int failed = !text || ferror(f);
    const int reason = errno;
    fclose(f);
    int rc = -1;
    if (failed)
        snprintf(err, errn, "cannot read the prompt file %.300s: %s", path, text ? strerror(reason) : "memory is short");
    else if (n > MAX_FILE_BYTES)
        snprintf(err, errn, "%.300s: the file is longer than %d bytes", path, MAX_FILE_BYTES);
    else
        rc = agent_prompt_parse_all(text, n, path, out, persona, compact, err, errn) ? -1 : 1;
    if (rc == 1 && !*out && !(*out = strdup(agent_prompt_builtin()))) {
        snprintf(err, errn, "memory is short");
        rc = -1;
    }  // only a persona or an instruction: the shipped safety rules
    free(text);
    return rc;
}

// where the files are looked for, in this order; the number of folders
static size_t folders(char dirs[4][4096]) {
    size_t n = 0;
    const char *only = getenv("SLUICE_AGENT_PROMPT_DIR");
    if (only && *only) return snprintf(dirs[0], 4096, "%s", only), 1;
    const char *xdg = getenv("XDG_CONFIG_HOME"), *home = getenv("HOME");
    if (xdg && *xdg == '/')
        snprintf(dirs[n++], 4096, "%s/sluice/agent", xdg);
    else if (home && *home == '/')
        snprintf(dirs[n++], 4096, "%s/.config/sluice/agent", home);
    char exe[4000];
    const ssize_t len = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (len > 0) {  // <prefix>/bin/sluice-agent and <prefix>/share/sluice/agent
        exe[len] = 0;
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = 0;
            slash = strrchr(exe, '/');
            if (slash) {
                *slash = 0;
                snprintf(dirs[n], 4096, "%s/share/sluice/agent", exe);
                if (!access(dirs[n], R_OK)) n++;
            }
        }
    }
#ifdef SLUICE_AGENT_MODELS_DIR  // not in a build for the package (-DSLUICE_PACKAGE=ON)
    snprintf(dirs[n++], 4096, "%s", SLUICE_AGENT_MODELS_DIR);
#endif
    return n;
}

static int model_file_name(const char *model) {
    const size_t n = strlen(model);
    if (!n || n > 200 || model[0] == '.') return 0;
    for (size_t i = 0; i < n; i++)
        if (!isalnum((unsigned char)model[i]) && !strchr("._+-", model[i])) return 0;
    return 1;
}

static char source[4400] = "built-in";

const char *agent_prompt_source(void) { return source; }

int agent_prompt_load(const char *model, const char *file, char **out, char *note, size_t notn, char *err, size_t errn) {
    if (notn) *note = 0;
    *out = NULL;
    if (file) {
        char *compact = NULL, *persona = NULL;
        const int rc = read_one(file, out, &persona, &compact, err, errn);
        if (rc == 1) {
            snprintf(source, sizeof source, "%s", file);
            free(compact_current);
            compact_current = compact;
            free(persona_current);
            persona_current = persona;
        }
        if (rc == 0) snprintf(err, errn, "cannot read the prompt file %.300s: %s", file, strerror(ENOENT));
        return rc == 1 ? 0 : -1;
    }
    char dirs[4][4096];
    const size_t n = folders(dirs);
    for (int pass = model_file_name(model) ? 0 : 1; pass < 2; pass++)
        for (size_t i = 0; i < n; i++) {
            char path[4400];
            snprintf(path, sizeof path, "%.4000s/%.220s.prompt", dirs[i], pass ? "default" : model);
            char *compact = NULL, *persona = NULL;
            const int rc = read_one(path, out, &persona, &compact, err, errn);
            if (rc == 1) {
                snprintf(source, sizeof source, "%s", path);
                free(compact_current);
                compact_current = compact;
                free(persona_current);
                persona_current = persona;
            }
            if (rc) return rc == 1 ? 0 : -1;
        }
    free(compact_current);
    compact_current = NULL;  // the built-in text has its own
    free(persona_current);
    persona_current = NULL;
    *out = strdup(agent_prompt_builtin());
    if (!*out) return snprintf(err, errn, "memory is short"), -1;
    if (notn) snprintf(note, notn, "no prompt file for %.100s: using the built-in default prompt", *model ? model : "this model");
    return 0;
}


