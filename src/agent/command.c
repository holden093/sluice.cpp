#include "command.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "paths.h"

#define MAX_NESTING 4          // of commands inside the arguments of wrappers
#define MAX_RULES_BYTES (1 << 20)

// ---- words

typedef enum { T_WORD, T_SEPARATOR, T_REDIRECT, T_HERESTRING } token_kind;

typedef struct {
    token_kind kind;
    char *text;  // T_WORD: without its quoting
} token;

typedef struct {
    token *t;
    size_t n, cap;
    char *word;
    size_t len, wcap;
    int in_word, failed;
    int shell;       // a shell would do more than split these words
    int tilde;       // a word begins with ~
    int unfinished;  // a quote or a backslash with nothing after it
} scan;

static void add_char(scan *s, char c) {
    if (s->len + 2 > s->wcap) {
        size_t cap = s->wcap ? 2 * s->wcap : 64;
        char *w = realloc(s->word, cap);
        if (!w) {
            s->failed = 1;
            return;
        }
        s->word = w;
        s->wcap = cap;
    }
    s->word[s->len++] = c;
    s->in_word = 1;
}

static void add_token(scan *s, token_kind kind, const char *text, size_t len) {
    if (s->n == s->cap) {
        size_t cap = s->cap ? 2 * s->cap : 16;
        token *t = realloc(s->t, cap * sizeof *t);
        if (!t) {
            s->failed = 1;
            return;
        }
        s->t = t;
        s->cap = cap;
    }
    char *copy = kind == T_WORD ? strndup(text ? text : "", len) : NULL;
    if (kind == T_WORD && !copy) {
        s->failed = 1;
        return;
    }
    s->t[s->n++] = (token){kind, copy};
}

static void end_word(scan *s) {
    if (s->in_word) add_token(s, T_WORD, s->word, s->len);
    s->len = 0;
    s->in_word = 0;
}

static void separate(scan *s, token_kind kind) {
    end_word(s);
    add_token(s, kind, NULL, 0);
    s->shell = 1;
}

static int digit_of(char c, int base) {
    const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : 99;
    return d < base ? d : -1;
}

// The inside of $'...', where backslashes spell characters. p: after the opening quote. Returns the closing quote, or NULL.
static const char *ansi_quoted(scan *s, const char *p) {
    for (; *p && *p != '\''; p++) {
        if (*p != '\\' || !p[1]) {
            add_char(s, *p);
            continue;
        }
        const char c = *++p;
        int base = 0, most = 0;
        if (c == 'x') base = 16, most = 2;
        if (c == 'u') base = 16, most = 4;
        if (c == 'U') base = 16, most = 8;
        if (c >= '0' && c <= '7') base = 8, most = 3, p--;
        if (base) {
            unsigned long v = 0;
            int n = 0;
            while (n < most && p[1] && digit_of(p[1], base) >= 0) v = v * (unsigned)base + (unsigned)digit_of(*++p, base), n++;
            if (n && v && v < 0x80) add_char(s, (char)v);
            else add_char(s, '?');  // no command is spelt with other characters
        } else {
            const char *named = strchr("abefnrtvE", c);
            add_char(s, named ? "\a\b\033\f\n\r\t\v\033"[named - "abefnrtvE"] : c);
        }
    }
    return *p ? p : NULL;
}

// The words of a line by the quoting rules of the shell, with the places where a shell would split it into several commands.
static void scan_line(scan *s, const char *p) {
    int dq = 0;                   // inside "..."
    int substitutions = 0, ticks = 0;  // $( ) and ` ` opened inside "...", whose content is read as commands
    for (; *p; p++) {
        char c = *p;
        if (dq) {
            if (c == '"') {
                dq = 0;
            } else if (c == '\\' && p[1] == '\n') {
                p++;  // the line goes on
            } else if (c == '\\' && p[1] && strchr("$`\"\\", p[1])) {
                add_char(s, *++p);
            } else if (c == '$' && p[1] == '(') {
                separate(s, T_SEPARATOR);
                p++;
                substitutions++;
                dq = 0;
            } else if (c == '`') {
                separate(s, T_SEPARATOR);
                ticks = 1;
                dq = 0;
            } else {
                if (c == '$') s->shell = 1;
                add_char(s, c);
            }
            continue;
        }
        if (c == ' ' || c == '\t') {
            end_word(s);
        } else if (c == '\'') {
            const char *end = strchr(p + 1, '\'');
            if (!end) {
                s->unfinished = 1;
                break;
            }
            s->in_word = 1;
            while (++p < end) add_char(s, *p);
        } else if (c == '"') {
            dq = 1;
            s->in_word = 1;
        } else if (c == '\\') {
            if (!p[1]) {
                s->unfinished = 1;
            } else if (*++p == '\n') {
                s->shell = 1;
            } else {
                add_char(s, *p);
            }
        } else if (c == '$' && p[1] == '(') {
            separate(s, T_SEPARATOR);
            p++;
        } else if (c == '$' && p[1] == '\'') {
            s->shell = 1;
            s->in_word = 1;
            p = ansi_quoted(s, p + 2);
            if (!p) {
                s->unfinished = 1;
                break;
            }
        } else if (c == '$' && p[1] == '"') {
            s->shell = 1;  // a translated string: otherwise as "..."
        } else if (c == '`') {
            separate(s, T_SEPARATOR);
            if (ticks) ticks = 0, dq = 1, s->in_word = 1;
        } else if (c == ')' && substitutions) {
            separate(s, T_SEPARATOR);
            substitutions--;
            dq = 1;
            s->in_word = 1;
        } else if (strchr("\n;|&()", c)) {
            separate(s, T_SEPARATOR);
        } else if (c == '<' || c == '>') {
            if (s->in_word && (!s->word || strspn(s->word, "0123456789") >= s->len)) s->len = 0, s->in_word = 0;  // 2>; a word that was only "" has no text yet (F1-b)
            if (c == '<' && p[1] == '<' && p[2] == '<') {
                separate(s, T_HERESTRING);
                p += 2;
                continue;
            }
            separate(s, T_REDIRECT);
            while (p[1] == '<' || p[1] == '>' || p[1] == '&') p++;
        } else if (c == '#' && !s->in_word) {
            s->shell = 1;
            while (p[1] && p[1] != '\n') p++;
        } else {
            if (strchr("$*?[{}", c)) s->shell = 1;
            if (c == '~') {
                if (!s->in_word)
                    s->tilde = 1;
                else if (s->len && (s->word[s->len - 1] == '=' || s->word[s->len - 1] == ':'))
                    s->shell = 1;
            }
            add_char(s, c);
        }
    }
    if (dq) s->unfinished = 1;
    end_word(s);
}

static void scan_free(scan *s) {
    for (size_t i = 0; i < s->n; i++) free(s->t[i].text);
    free(s->t);
    free(s->word);
}

// ---- commands that ask for other rights

static const char *base_name(const char *w) {
    const char *slash = strrchr(w, '/');
    return slash ? slash + 1 : w;
}

static int one_of(const char *w, const char *const *list) {
    for (; *list; list++)
        if (!strcmp(w, *list)) return 1;
    return 0;
}

// Programs that are refused whatever their words: they give other rights, or start things outside the sandbox
// (systemd-run), or make namespaces in which one is "root" (unshare).
static const char *const elevating[] = {"sudo", "sudoedit", "doas", "pkexec", "su", "run0", "nsenter", "systemd-run",
                                        "unshare", NULL};
// programs and words of the shell that run what follows them
static const char *const wrappers[] = {"env",    "nice",    "timeout", "nohup",   "xargs", "setsid", "stdbuf",  "ionice",
                                       "chrt",   "time",    "watch",   "flock",   "strace", "ltrace", "exec",   "command",
                                       "eval",   "busybox", "toybox",  "sh",    "bash",   "dash",    "zsh",
                                       "ksh",    "fish",    "parallel", "ssh",  "script", NULL};
static const char *const keywords[] = {"if", "then", "else", "elif", "do", "while", "until", "!", "{", NULL};

static int is_assignment(const char *w) {
    size_t n = strspn(w, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_0123456789");
    return n && w[n] == '=' && !(w[0] >= '0' && w[0] <= '9');
}

static int elevated(const char *line, int depth);

// the place of the command among the words of one command
static size_t command_word(char *const *w, size_t n) {
    size_t i = 0;
    while (i < n && (is_assignment(w[i]) || one_of(w[i], keywords))) i++;
    return i;
}

// a word of a wrapper that may hold a command line of its own
static int holds_elevated(const char *a, int depth) {
    return depth < MAX_NESTING && elevated(a, depth + 1);
}

// machinectl is refused unless it only looks: any other verb can open a shell, start or change a machine
static int by_its_words(char *const *w, size_t n) {
    static const char *const looks[] = {"list",           "status",     "show", "list-images", "image-status",
                                        "show-image",     "list-transfers", NULL};
    if (strcmp(base_name(w[0]), "machinectl")) return 0;
    for (size_t i = 1; i < n; i++)
        if (w[i][0] != '-') return !one_of(w[i], looks);  // the verb; a value of an option counts as one, to be safe
    return 0;
}

// the words of one command
static int segment_elevated(char *const *w, size_t n, int depth) {
    const size_t i = command_word(w, n);
    if (i == n) return 0;
    const char *name = base_name(w[i]);
    if (one_of(name, elevating) || by_its_words(w + i, n - i)) return 1;
    size_t from = i + 1;
    if (!strcmp(name, "find")) {
        while (from < n && strncmp(w[from], "-exec", 5) && strncmp(w[from], "-ok", 3)) from++;
    } else if (!one_of(name, wrappers)) {
        return 0;
    }
    // Options of wrappers take values in too many ways to follow: any later word counts, and a word that holds a command
    // line of its own (sh -c, env -S, ssh, script --command=) is read in turn, also behind "=" or a short option.
    for (size_t k = from; k < n; k++) {
        const char *a = w[k], *eq = strchr(a, '=');
        if (one_of(base_name(a), elevating) || by_its_words(w + k, n - k)) return 1;
        if (strpbrk(a, " \t\n;|&$`(") && holds_elevated(a, depth)) return 1;
        if (eq && holds_elevated(eq + 1, depth)) return 1;
        if (a[0] == '-' && a[1] != '-')
            for (size_t at = 2; at <= 5 && at < strlen(a); at++)
                if (strchr(a + at, ' ') ? holds_elevated(a + at, depth) : at == 2 && one_of(a + at, elevating)) return 1;
    }
    return 0;
}

static int elevated(const char *line, int depth) {
    scan s = {0};
    scan_line(&s, line);
    // the words of the command at hand, and the strings given to its input with <<<
    char **w = malloc((s.n + 1) * sizeof *w), **given = malloc((s.n + 1) * sizeof *given);
    int found = !w || !given || s.failed;  // when in doubt, not run
    size_t n = 0, n_given = 0;
    token_kind skip = T_WORD;
    for (size_t i = 0; !found && i <= s.n; i++) {
        if (i == s.n || s.t[i].kind == T_SEPARATOR) {
            found = segment_elevated(w, n, depth);
            const size_t c = command_word(w, n);
            if (c < n && one_of(base_name(w[c]), wrappers))  // a shell or the like reads them as commands
                for (size_t k = 0; !found && k < n_given; k++) found = holds_elevated(given[k], depth);
            n = n_given = 0;
            skip = T_WORD;
        } else if (s.t[i].kind != T_WORD) {
            skip = s.t[i].kind;
        } else if (skip == T_HERESTRING) {
            given[n_given++] = s.t[i].text;
            skip = T_WORD;
        } else if (skip == T_REDIRECT) {
            skip = T_WORD;  // the file of a redirection
        } else {
            w[n++] = s.t[i].text;
        }
    }
    free(w);
    free(given);
    scan_free(&s);
    return found;
}

// ---- the allowlist

enum { MARK_USER_BUS = 1, MARK_SYSTEM_BUS = 2 };

typedef struct {
    char **w;
    size_t n;
    int marks;  // MARK_*
} pattern;

struct allowlist {
    pattern *p;
    size_t n;
    char *ignored;
    size_t ignored_len;
};

void allowlist_free(allowlist *a) {
    if (!a) return;
    for (size_t i = 0; i < a->n; i++) {
        for (size_t k = 0; k < a->p[i].n; k++) free(a->p[i].w[k]);
        free(a->p[i].w);
    }
    free(a->p);
    free(a->ignored);
    free(a);
}

size_t allowlist_size(const allowlist *a) { return a->n; }

const char *allowlist_ignored(const allowlist *a) { return a->ignored ? a->ignored : ""; }

static int ignore(allowlist *a, const char *item, size_t len) {
    char *grown = realloc(a->ignored, a->ignored_len + len + 2);
    if (!grown) return -1;
    a->ignored = grown;
    memcpy(grown + a->ignored_len, item, len);
    a->ignored_len += len;
    grown[a->ignored_len++] = '\n';
    grown[a->ignored_len] = 0;
    return 0;
}

// one item: words of plain quoting; a word "*" stands for any one word
static int add_pattern(allowlist *a, const char *item, size_t len, int marks) {
    char *line = strndup(item, len), *probe = line ? strdup(line) : NULL;
    if (!probe) {
        free(line);
        return -1;
    }
    for (char *p = probe; (p = strchr(p, '*')); p++)
        if ((p == probe || p[-1] == ' ') && (!p[1] || p[1] == ' ')) *p = 'x';  // so that it is not read as shell syntax
    scan check = {0}, s = {0};
    scan_line(&check, probe);
    scan_line(&s, line);
    int good = !check.shell && !check.unfinished && !check.tilde && s.n && s.t[0].kind == T_WORD && strcmp(s.t[0].text, "*") &&
               !is_assignment(s.t[0].text) && !elevated(probe, 0);
    int rc = check.failed || s.failed ? -1 : 0;
    if (!rc && good) {
        pattern *grown = realloc(a->p, (a->n + 1) * sizeof *grown);
        char **w = grown ? malloc(s.n * sizeof *w) : NULL;
        if (grown) a->p = grown;
        if (w) {
            for (size_t i = 0; i < s.n; i++) w[i] = s.t[i].text, s.t[i].text = NULL;
            a->p[a->n++] = (pattern){w, s.n, marks};
        } else {
            rc = -1;
        }
    } else if (!rc) {
        rc = ignore(a, item, len);
    }
    scan_free(&check);
    scan_free(&s);
    free(line);
    free(probe);
    return rc;
}

// the marks that follow a pattern's closing backquote
static int marks_of(const char *p, const char *end) {
    int marks = 0;
    for (;;) {
        while (p < end && (*p == ' ' || *p == '\t')) p++;
        if (end - p >= 10 && !memcmp(p, "[user-bus]", 10))
            marks |= MARK_USER_BUS, p += 10;
        else if (end - p >= 12 && !memcmp(p, "[system-bus]", 12))
            marks |= MARK_SYSTEM_BUS, p += 12;
        else
            return marks;
    }
}

allowlist *allowlist_parse(const char *text) {
    allowlist *a = calloc(1, sizeof *a);
    int inside = 0, fenced = 0;
    for (const char *p = text; a && *p;) {
        const char *end = strchr(p, '\n');
        size_t len = end ? (size_t)(end - p) : strlen(p);
        const char *l = p;
        p += len + (end != NULL);
        while (len && (l[len - 1] == ' ' || l[len - 1] == '\r' || l[len - 1] == '\t')) len--;
        size_t indent = 0;
        while (indent < len && (l[indent] == ' ' || l[indent] == '\t')) indent++;
        if (len - indent >= 3 && !memcmp(l + indent, "```", 3)) {
            fenced = !fenced;
        } else if (fenced) {
            continue;
        } else if (!indent && ((len >= 2 && !memcmp(l, "# ", 2)) || (len >= 3 && !memcmp(l, "## ", 3)))) {
            inside = len == 22 && !memcmp(l, "## Read-Only Allowlist", 22);
        } else if (inside && len - indent > 3 && strchr("-*+", l[indent]) && l[indent + 1] == ' ' && l[indent + 2] == '`') {
            const char *start = l + indent + 3, *close = memchr(start, '`', (size_t)(l + len - start));
            if (close && close > start && add_pattern(a, start, (size_t)(close - start), marks_of(close + 1, l + len))) {
                allowlist_free(a);
                a = NULL;
            }
        }
    }
    return a;
}

allowlist *allowlist_load(char *err, size_t errn) {
    char path[4200];
    snprintf(path, sizeof path, "%s/AGENTS.md", agent_project());
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0 && errno == ENOENT) {
        allowlist *none = allowlist_parse("");
        if (!none) snprintf(err, errn, "out of memory");
        return none;
    }
    struct stat st;
    const char *why = fd < 0 || fstat(fd, &st) ? strerror(errno)
                      : !S_ISREG(st.st_mode)   ? "it is not a file"
                      : st.st_size > MAX_RULES_BYTES ? "it is too large"
                                                     : NULL;
    char *text = why ? NULL : calloc(1, (size_t)st.st_size + 1);
    if (text && read(fd, text, (size_t)st.st_size) != st.st_size) why = "it cannot be read";
    if (fd >= 0) close(fd);
    allowlist *a = text && !why ? allowlist_parse(text) : NULL;
    free(text);
    if (!a) snprintf(err, errn, "AGENTS.md: %s", why ? why : "out of memory");
    return a;
}

// -1: no pattern matches; else the marks of all that do
static int matches(const allowlist *a, const scan *s) {
    int found = -1;
    for (size_t i = 0; a && i < a->n; i++) {
        const pattern *p = &a->p[i];
        if (p->n != s->n) continue;
        size_t k = 0;
        while (k < p->n && (!strcmp(p->w[k], "*") || !strcmp(p->w[k], s->t[k].text))) k++;
        if (k == p->n) found = (found < 0 ? 0 : found) | p->marks;
    }
    return found;
}

// ---- classification

// what a word names as a file, in the places where programs take one: the word, after "=", after a short option, from "/"
static path_read judge(const char *w) {
    path_read worst = *w == '-' ? PATH_FINE : agent_read_check(w);
    const char *parts[3] = {strchr(w, '='), *w == '-' && w[1] && w[1] != '-' && w[2] ? w + 1 : NULL,
                            *w == '-' ? strchr(w, '/') : NULL};
    for (int i = 0; i < 3; i++) {
        if (!parts[i]) continue;
        const char *value = i == 2 ? parts[i] : parts[i] + 1;
        path_read r = *value ? agent_read_check(value) : PATH_FINE;
        if (r > worst) worst = r;
    }
    return worst;
}

void command_free(command *c) {
    for (int i = 0; c->argv && i < c->argc; i++) free(c->argv[i]);
    free(c->argv);
    free(c->line);
    memset(c, 0, sizeof *c);
}

static void decide(command *c, const allowlist *allow, scan *s) {
    c->cls = CMD_ASK;
    if (elevated(c->line, 0)) {
        c->cls = CMD_ELEVATED;
        snprintf(c->why, sizeof c->why,
                 "This command asks for other rights (sudo, su and the like) or would run something outside the sandbox. "
                 "sluice-agent never runs such a command: if you want it, run it yourself in your own terminal.");
        return;
    }
    const char *shell = s->unfinished                    ? "a quote or backslash is not finished"
                        : s->shell                       ? "it uses shell syntax"
                        : !s->n                          ? "it is empty"
                        : is_assignment(s->t[0].text)    ? "it sets a variable for the command"
                                                         : NULL;
    if (shell) {
        snprintf(c->why, sizeof c->why, "Not on the allowlist as it stands: %s.", shell);
        return;
    }
    const int listed = matches(allow, s);
    if (listed < 0) {
        snprintf(c->why, sizeof c->why, "It is not on the allowlist.");
        return;
    }
    path_read worst = PATH_FINE;
    const char *which = "";
    for (size_t i = 1; i < s->n; i++) {
        path_read r = judge(s->t[i].text);
        if (r > worst) worst = r, which = s->t[i].text;
    }
    if (worst == PATH_SECRET) {
        c->cls = CMD_SECRET;
        snprintf(c->why, sizeof c->why, "It names a secret file (%.200s), which is never read.", which);
    } else if (worst == PATH_OUTSIDE) {
        snprintf(c->why, sizeof c->why, "It names a file outside the project (%.200s).", which);
    } else if (worst == PATH_HIDDEN) {
        snprintf(c->why, sizeof c->why, "It names a hidden file (%.200s).", which);
    } else if (s->tilde) {
        snprintf(c->why, sizeof c->why, "It needs a shell for ~.");
    } else {
        c->cls = CMD_ALLOWED;
        c->user_bus = (listed & MARK_USER_BUS) != 0;
        c->system_bus = (listed & MARK_SYSTEM_BUS) != 0;
    }
}

int command_classify(const char *line, const allowlist *allow, command *c) {
    memset(c, 0, sizeof *c);
    c->line = strdup(line);
    scan s = {0};
    scan_line(&s, line);
    int rc = c->line && !s.failed ? 0 : -1;
    if (!rc) decide(c, allow, &s);
    if (!rc && c->cls == CMD_ALLOWED) {
        c->argv = calloc(s.n + 1, sizeof *c->argv);
        if (c->argv) {
            for (size_t i = 0; i < s.n; i++) c->argv[i] = s.t[i].text, s.t[i].text = NULL;
            c->argc = (int)s.n;
        } else {
            rc = -1;
        }
    }
    scan_free(&s);
    if (rc) command_free(c);
    return rc;
}
