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

int agent_prompt_parse(const char *text, size_t n, const char *name, char **out, char *err, size_t errn) {
    char *body = malloc(n + 2);
    if (!body) return bad(err, errn, name, 0, "memory is short", "");
    size_t used = 0;
    int in_system = 0, seen = 0, line_no = 0;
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
                free(body);
                return bad(err, errn, name, line_no, "it is not valid UTF-8", "");
            }
            if (is_hidden_character(cp)) {
                free(body);
                return bad(err, errn, name, line_no, "it has a control character, or one that is not shown", "");
            }
            i += (size_t)w;
        }
        size_t end = len;
        while (end && (line[end - 1] == ' ' || line[end - 1] == '\t')) end--;
        if (end >= 2 && line[0] == '[' && line[end - 1] == ']') {  // a section
            char section[64];
            snprintf(section, sizeof section, "%.*s", (int)(end - 2 > 40 ? 40 : end - 2), line + 1);
            if (strcmp(section, "system")) {
                char what[100];
                snprintf(what, sizeof what, "[%.40s]; only [system] is known", section);
                free(body);
                return bad(err, errn, name, line_no, "unknown section ", what);
            }
            if (seen) {
                free(body);
                return bad(err, errn, name, line_no, "a second [system] section", "");
            }
            seen = in_system = 1;
            continue;
        }
        if (in_system) {
            memcpy(body + used, line, len);
            used += len;
            body[used++] = '\n';
        } else if (!blank(line, len) && line[0] != '#') {
            free(body);
            return bad(err, errn, name, line_no, "text before the [system] section (only blank lines and # comments may come first)", "");
        }
    }
    if (!seen) {
        free(body);
        return bad(err, errn, name, 0, "it has no [system] section", "");
    }
    // without the blank lines around it
    size_t start = 0;
    while (start < used) {
        const char *nl = memchr(body + start, '\n', used - start);
        if (!nl || !blank(body + start, (size_t)(nl - body) - start)) break;
        start = (size_t)(nl - body) + 1;
    }
    while (used > start && (body[used - 1] == '\n' || body[used - 1] == ' ' || body[used - 1] == '\t')) used--;
    if (used == start) {
        free(body);
        return bad(err, errn, name, 0, "the [system] section is empty", "");
    }
    if (used - start > MAX_PROMPT_BYTES) {
        free(body);
        return bad(err, errn, name, 0, "the prompt is longer than 16384 bytes", "");
    }
    memmove(body, body + start, used - start);
    body[used - start] = 0;
    *out = body;
    return 0;
}

const char *agent_prompt_builtin(void) {
    static char *text;
    char err[300];
    if (!text && agent_prompt_parse((const char *)agent_default_prompt_file, agent_default_prompt_size, "default.prompt", &text, err, sizeof err))
        text = NULL;
    return text ? text : "";
}

// ---- the lookup

// The file at path: 1 and the prompt in *out; 0 if there is no such file (nor folder); -1 with err.
static int read_one(const char *path, char **out, char *err, size_t errn) {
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
        rc = agent_prompt_parse(text, n, path, out, err, errn) ? -1 : 1;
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
    snprintf(dirs[n++], 4096, "%s", SLUICE_AGENT_MODELS_DIR);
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
        const int rc = read_one(file, out, err, errn);
        if (rc == 1) snprintf(source, sizeof source, "%s", file);
        if (rc == 0) snprintf(err, errn, "cannot read the prompt file %.300s: %s", file, strerror(ENOENT));
        return rc == 1 ? 0 : -1;
    }
    char dirs[4][4096];
    const size_t n = folders(dirs);
    for (int pass = model_file_name(model) ? 0 : 1; pass < 2; pass++)
        for (size_t i = 0; i < n; i++) {
            char path[4400];
            snprintf(path, sizeof path, "%.4000s/%.220s.prompt", dirs[i], pass ? "default" : model);
            const int rc = read_one(path, out, err, errn);
            if (rc == 1) snprintf(source, sizeof source, "%s", path);
            if (rc) return rc == 1 ? 0 : -1;
        }
    *out = strdup(agent_prompt_builtin());
    if (!*out) return snprintf(err, errn, "memory is short"), -1;
    if (notn) snprintf(note, notn, "no prompt file for %.100s: using the built-in default prompt", *model ? model : "this model");
    return 0;
}
