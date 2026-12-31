// Slash command registry, autocomplete (@file and /command), fenced code extraction, and OSC 52 clipboard encoding.
#define _GNU_SOURCE
#include "complete.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../tools.h"
#include "paths.h"

#define AC_MAX_WALK 2000
#define AC_MAX_DEPTH 6

static const slash_cmd k_cmds[] = {
    {"/help", "/help", "list commands and keybindings"},
    {"/copy", "/copy [N|code]", "copy reply, entry N, or code block"},
    {"/image", "/image PATH", "attach an image to the next message"},
    {"/undo", "/undo", "revert the last file change"},
    {"/changes", "/changes", "list changed files and commands"},
    {"/sessions", "/sessions", "list saved sessions for this project"},
    {"/output", "/output", "view output of the last command"},
    {"/compact", "/compact", "summarize older turns to free context"},
    {"/theme", "/theme dark|light|auto", "switch color theme"},
    {"/quit", "/quit", "exit sluice-agent"},
};

static const slash_cmd k_chat_cmds[] = {
    {"/help", "/help", "list commands and keybindings"},
    {"/copy", "/copy [N|code]", "copy reply, entry N, or code block"},
    {"/image", "/image PATH", "attach an image to the next message"},
    {"/sessions", "/sessions", "list saved conversations"},
    {"/compact", "/compact", "summarize older turns to free context"},
    {"/theme", "/theme dark|light|auto", "switch color theme"},
    {"/quit", "/quit", "exit sluice-cli"},
};

const slash_cmd *agent_slash_cmds_mode(size_t *n, int chat_mode) {
    if (chat_mode) {
        if (n) *n = sizeof k_chat_cmds / sizeof *k_chat_cmds;
        return k_chat_cmds;
    }
    if (n) *n = sizeof k_cmds / sizeof *k_cmds;
    return k_cmds;
}

const slash_cmd *agent_slash_cmds(size_t *n) {
    return agent_slash_cmds_mode(n, 0);
}

char *agent_help_text_mode(int chat_mode) {
    const size_t cap = 2048;
    char *buf = malloc(cap);
    if (!buf) return NULL;
    size_t nc = 0;
    const slash_cmd *cmds = agent_slash_cmds_mode(&nc, chat_mode);
    size_t at = 0;
#define PUT(...) at += at < cap ? (size_t)snprintf(buf + at, cap - at, __VA_ARGS__) : 0
    PUT("Commands\n");
    for (size_t i = 0; i < nc; i++)
        PUT("  %-24s %s\n", cmds[i].usage, cmds[i].desc);
    PUT("\nKeys\n");
    PUT("  Enter                    %s\n", chat_mode ? "send message" : "send message (or toggle tool card when empty)");
    PUT("  Alt+Enter / Ctrl+J       insert newline\n");
    PUT("  Tab / Shift+Tab          %s\n", chat_mode ? "complete /command" : "complete /command or @file path");
    PUT("  Up / Down                history (when empty), lines, or popup selection\n");
    PUT("  Ctrl+A / Ctrl+E          start / end of line\n");
    PUT("  Ctrl/Alt+Left, Alt+B     previous word\n");
    PUT("  Ctrl/Alt+Right, Alt+F    next word\n");
    PUT("  Ctrl+W / Alt+Backspace   delete previous word\n");
    PUT("  Alt+D                    delete next word\n");
    PUT("  Ctrl+U / Ctrl+Y          kill to start / yank from kill ring\n");
    PUT("  Ctrl+Z / Ctrl+_          undo edit in input box\n");
    PUT("  Ctrl+R                   search input history\n");
    PUT("  Ctrl+T / Alt+t / Esc t   %s\n", chat_mode ? "toggle thinking" : "toggle thinking and tool cards");
    PUT("  Ctrl+K                   toggle status drawer\n");
    if (!chat_mode)
        PUT("  Ctrl+O / Ctrl+G          command output / session changes viewer\n");
    PUT("  PgUp / PgDn              scroll conversation\n");
    PUT("  Ctrl+C                   %s\n", chat_mode ? "stop reply, clear box, or exit when empty" : "stop reply (or clear box when idle)");
    PUT("  Ctrl+D                   quit (when empty and idle), else delete char\n");
    PUT("\nMouse wheel scrolls output, click folds cards, drag copies to clipboard (Shift+drag for native selection; --no-mouse disables, --mouse forces on).\n");
#undef PUT
    return buf;
}

char *agent_help_text(void) {
    return agent_help_text_mode(0);
}

static int ci_starts_with(const char *s, const char *prefix) {
    while (*prefix) {
        if (!*s || tolower((unsigned char)*s) != tolower((unsigned char)*prefix)) return 0;
        s++;
        prefix++;
    }
    return 1;
}

static const char *ci_strstr(const char *hay, const char *needle) {
    if (!*needle) return hay;
    const size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++)
        if (!strncasecmp(p, needle, nlen)) return p;
    return NULL;
}

static int query_has_dotdot(const char *q) {
    for (const char *p = q; p && *p;) {
        const size_t seg = strcspn(p, "/");
        if (seg == 2 && p[0] == '.' && p[1] == '.') return 1;
        p += seg + (p[seg] == '/');
    }
    return 0;
}

static int query_safe(const char *q) {
    if (!q) return 0;
    if (q[0] == '/' || q[0] == '~') return 0;
    if (query_has_dotdot(q)) return 0;
    for (const unsigned char *p = (const unsigned char *)q; *p; p++)
        if (*p < 0x20 || *p == 0x7f) return 0;
    return 1;
}

static int query_wants_hidden(const char *q) {
    for (const char *p = q; p && *p;) {
        if (p[0] == '.' && p[1] != '.' && p[1] != '/') return 1;
        const char *slash = strchr(p, '/');
        p = slash ? slash + 1 : NULL;
    }
    return 0;
}

typedef struct {
    char rel[AC_MAX_LABEL];
    int is_dir;
    int score; // lower is better
} file_cand;

typedef struct {
    const char *root;
    size_t root_len;
    const char *query;
    int show_hidden;
    size_t visited;
    file_cand cands[AC_MAX_ITEMS * 2];
    size_t n;
} file_walk;

static int cmp_cand(const void *a, const void *b) {
    const file_cand *x = a, *y = b;
    if (x->score != y->score) return x->score - y->score;
    const size_t lx = strlen(x->rel), ly = strlen(y->rel);
    if (lx != ly) return lx < ly ? -1 : 1;
    return strcasecmp(x->rel, y->rel);
}

static int match_score(const char *rel, const char *base, const char *q) {
    if (!*q) return 2;
    if (ci_starts_with(rel, q)) return 0;
    if (ci_starts_with(base, q)) return 1;
    if (ci_strstr(rel, q)) return 2;
    return -1;
}

static void walk_dir(file_walk *w, const char *abs_dir, const char *rel_dir, int depth) {
    if (depth > AC_MAX_DEPTH || w->visited >= AC_MAX_WALK) return;
    DIR *d = opendir(abs_dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d)) && w->visited < AC_MAX_WALK) {
        const char *name = e->d_name;
        if (!strcmp(name, ".") || !strcmp(name, "..")) continue;
        // Always hide .git regardless of query.
        if (!strcasecmp(name, ".git")) continue;
        // Skip hidden files/dirs unless query explicitly mentions a dot-segment.
        if (name[0] == '.' && !w->show_hidden) continue;

        char rel[PATH_MAX], full[PATH_MAX];
        if (snprintf(rel, sizeof rel, "%s%s%s", rel_dir, *rel_dir ? "/" : "", name) >= (int)sizeof rel) continue;
        if (snprintf(full, sizeof full, "%s/%s", abs_dir, name) >= (int)sizeof full) continue;
        w->visited++;

        // Always exclude .git subpaths and secret files/dirs by the project's rules.
        if (agent_in_git(rel) || agent_secret_name(rel)) continue;

        struct stat st;
        if (lstat(full, &st)) continue;
        const int is_link = S_ISLNK(st.st_mode);
        int is_dir = S_ISDIR(st.st_mode);
        if (is_link) {
            char real[PATH_MAX];
            if (!realpath(full, real)) continue;
            if (!tools_under(real, w->root)) continue; // never follow symlink outside root
            const char *trel = strlen(real) > w->root_len ? real + w->root_len + (w->root_len > 1) : "";
            if (*trel && (agent_in_git(trel) || agent_secret_name(trel))) continue;
            if (stat(real, &st)) continue;
            is_dir = S_ISDIR(st.st_mode);
        }

        const int score = match_score(rel, name, w->query);
        if (score >= 0 && strlen(rel) + (size_t)is_dir + 1 < AC_MAX_LABEL && w->n < sizeof w->cands / sizeof *w->cands) {
            file_cand *c = &w->cands[w->n++];
            snprintf(c->rel, sizeof c->rel, "%s%s", rel, is_dir ? "/" : "");
            c->is_dir = is_dir;
            c->score = score;
        }
        if (is_dir && !is_link) {
            walk_dir(w, full, rel, depth + 1);
        }
    }
    closedir(d);
}

static void add_item(ac_list *out, const char *label, const char *value, const char *desc, int is_dir) {
    if (out->n >= AC_MAX_ITEMS) return;
    ac_entry *e = &out->items[out->n++];
    snprintf(e->label, sizeof e->label, "%s", label);
    snprintf(e->value, sizeof e->value, "%s", value);
    snprintf(e->desc, sizeof e->desc, "%s", desc ? desc : "");
    e->is_dir = is_dir;
}

static void complete_slash(ac_list *out, const char *input, size_t len, size_t cursor, int chat_mode) {
    // Only single-line command prefix starting at index 0.
    if (!len || input[0] != '/' || memchr(input, '\n', cursor)) return;
    const size_t sp = (size_t)(memchr(input, ' ', cursor) ? (const char *)memchr(input, ' ', cursor) - input : (ptrdiff_t)cursor);
    if (sp < cursor) {
        // Argument completion for /theme and /copy.
        const size_t astart = sp + strspn(input + sp, " ");
        if (astart > cursor) return;
        const size_t alen = cursor - astart;
        char arg[64];
        if (alen >= sizeof arg) return;
        memcpy(arg, input + astart, alen);
        arg[alen] = 0;
        if (sp == 6 && !strncmp(input, "/theme", 6)) {
            static const struct { const char *name, *desc; } opts[] = {
                {"dark", "Slate & Sage dark theme"},
                {"light", "Warm Paper light theme"},
                {"auto", "follow terminal background"},
            };
            out->kind = AC_SLASH_ARG;
            out->start = astart;
            out->end = cursor;
            for (size_t i = 0; i < sizeof opts / sizeof *opts; i++)
                if (ci_starts_with(opts[i].name, arg))
                    add_item(out, opts[i].name, opts[i].name, opts[i].desc, 0);
        } else if (sp == 5 && !strncmp(input, "/copy", 5)) {
            out->kind = AC_SLASH_ARG;
            out->start = astart;
            out->end = cursor;
            if (ci_starts_with("code", arg))
                add_item(out, "code", "code", "last fenced code block", 0);
        }
        if (!out->n) out->kind = AC_NONE;
        return;
    }

    char prefix[64];
    if (cursor >= sizeof prefix) return;
    memcpy(prefix, input, cursor);
    prefix[cursor] = 0;
    out->kind = AC_SLASH;
    out->start = 0;
    out->end = cursor;
    size_t nc = 0;
    const slash_cmd *cmds = agent_slash_cmds_mode(&nc, chat_mode);
    for (size_t i = 0; i < nc; i++) {
        if (ci_starts_with(cmds[i].name, prefix))
            add_item(out, cmds[i].name, cmds[i].name, cmds[i].desc, 0);
    }
    if (!out->n) out->kind = AC_NONE;
}

static void complete_file(ac_list *out, const char *input, size_t cursor, const char *root) {
    if (!root || !*root) return;
    // Scan backward from cursor to find '@' preceded by start-of-input or whitespace.
    size_t i = cursor;
    while (i > 0) {
        const unsigned char ch = (unsigned char)input[i - 1];
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') break;
        i--;
    }
    if (i >= cursor || input[i] != '@') return;
    const size_t qlen = cursor - (i + 1);
    char query[AC_MAX_LABEL];
    if (qlen >= sizeof query) return;
    memcpy(query, input + i + 1, qlen);
    query[qlen] = 0;
    if (!query_safe(query)) return;

    char real_root[PATH_MAX];
    if (!realpath(root, real_root)) return;

    // Ensure project rules are checked against real_root (in unit tests where tools_root may differ).
    file_walk w = {
        .root = real_root,
        .root_len = strlen(real_root),
        .query = query,
        .show_hidden = query_wants_hidden(query),
    };
    walk_dir(&w, real_root, "", 0);
    if (!w.n) return;
    qsort(w.cands, w.n, sizeof *w.cands, cmp_cand);

    out->kind = AC_FILE;
    out->start = i;
    out->end = cursor;
    for (size_t k = 0; k < w.n && out->n < AC_MAX_ITEMS; k++) {
        char val[AC_MAX_LABEL];
        if (snprintf(val, sizeof val, "@%s", w.cands[k].rel) >= (int)sizeof val) continue;
        add_item(out, w.cands[k].rel, val, w.cands[k].is_dir ? "dir" : "file", w.cands[k].is_dir);
    }
    if (!out->n) out->kind = AC_NONE;
}

void ac_compute_mode(ac_list *out, const char *input, size_t len, size_t cursor, const char *root, int chat_mode) {
    memset(out, 0, sizeof *out);
    if (!input || cursor > len) return;
    if (len && input[0] == '/') {
        complete_slash(out, input, len, cursor, chat_mode);
        if (out->kind != AC_NONE) return;
    }
    if (!chat_mode) complete_file(out, input, cursor, root);
}

void ac_compute(ac_list *out, const char *input, size_t len, size_t cursor, const char *root) {
    ac_compute_mode(out, input, len, cursor, root, 0);
}

static int is_fence(const char *line, size_t len) {
    size_t i = 0;
    while (i < len && i < 3 && line[i] == ' ') i++;
    return len - i >= 3 && line[i] == '`' && line[i + 1] == '`' && line[i + 2] == '`';
}

int extract_last_code_block(const char *text, size_t len, const char **out_start, size_t *out_len) {
    if (!text || !len || !out_start || !out_len) return 0;
    int in_block = 0;
    size_t cur_start = 0;
    size_t closed_start = 0, closed_len = 0;
    int has_closed = 0;
    size_t open_start = 0, open_len = 0;
    int has_open = 0;

    size_t pos = 0;
    while (pos < len) {
        const char *nl = memchr(text + pos, '\n', len - pos);
        const size_t lend = nl ? (size_t)(nl - text) : len;
        size_t llen = lend - pos;
        if (llen && text[pos + llen - 1] == '\r') llen--;
        const size_t next = nl ? lend + 1 : len;

        if (is_fence(text + pos, llen)) {
            if (!in_block) {
                in_block = 1;
                cur_start = next;
                has_open = 0;
            } else {
                size_t blen = pos - cur_start;
                if (blen && text[cur_start + blen - 1] == '\n') blen--;
                if (blen && text[cur_start + blen - 1] == '\r') blen--;
                if (blen) {
                    closed_start = cur_start;
                    closed_len = blen;
                    has_closed = 1;
                }
                in_block = 0;
            }
        }
        pos = next;
    }
    if (in_block && cur_start < len) {
        size_t blen = len - cur_start;
        if (blen && text[cur_start + blen - 1] == '\n') blen--;
        if (blen && text[cur_start + blen - 1] == '\r') blen--;
        if (blen) {
            open_start = cur_start;
            open_len = blen;
            has_open = 1;
        }
    }
    if (has_closed) {
        *out_start = text + closed_start;
        *out_len = closed_len;
        return 1;
    }
    if (has_open) {
        *out_start = text + open_start;
        *out_len = open_len;
        return 1;
    }
    return 0;
}

int osc52_encode(const char *data, size_t len, char **out, size_t *out_len) {
    static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (!data || !len) return -1;
    if (len > OSC52_MAX_BYTES) return -2;
    const size_t enc_len = ((len + 2) / 3) * 4;
    const size_t head_len = 7; // "\x1b]52;c;"
    const size_t total = head_len + enc_len + 1;
    char *buf = malloc(total + 1);
    if (!buf) return -3;
    memcpy(buf, "\x1b]52;c;", head_len);
    size_t j = head_len;
    for (size_t i = 0; i < len; i += 3) {
        const unsigned int a = (unsigned char)data[i];
        const unsigned int b = i + 1 < len ? (unsigned char)data[i + 1] : 0;
        const unsigned int c = i + 2 < len ? (unsigned char)data[i + 2] : 0;
        const unsigned int v = (a << 16) | (b << 8) | c;
        buf[j++] = b64[(v >> 18) & 0x3f];
        buf[j++] = b64[(v >> 12) & 0x3f];
        buf[j++] = i + 1 < len ? b64[(v >> 6) & 0x3f] : '=';
        buf[j++] = i + 2 < len ? b64[v & 0x3f] : '=';
    }
    buf[j++] = '\x07';
    buf[j] = 0;
    *out = buf;
    if (out_len) *out_len = j;
    return 0;
}

static int is_exec_file(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0 && !S_ISDIR(st.st_mode) && access(path, X_OK) == 0;
}

static int find_in_path(const char *name, char *out, size_t out_n) {
    const char *path = getenv("PATH");
    if (!path || !*path || !name || !*name || !out || !out_n) return -1;
    const char *p = path;
    for (;;) {
        const char *colon = strchr(p, ':');
        const size_t dlen = colon ? (size_t)(colon - p) : strlen(p);
        char cand[PATH_MAX];
        if (dlen < sizeof cand) {
            int n;
            if (dlen == 0) {
                n = snprintf(cand, sizeof cand, "./%s", name);
            } else if (p[dlen - 1] == '/') {
                n = snprintf(cand, sizeof cand, "%.*s%s", (int)dlen, p, name);
            } else {
                n = snprintf(cand, sizeof cand, "%.*s/%s", (int)dlen, p, name);
            }
            if (n > 0 && (size_t)n < sizeof cand && is_exec_file(cand)) {
                if ((size_t)n >= out_n) return -1;
                memcpy(out, cand, (size_t)n + 1);
                return 0;
            }
        }
        if (!colon) break;
        p = colon + 1;
    }
    return -1;
}

int agent_clipboard_copy(const char *data, size_t len, char *via, size_t via_n) {
    if (via && via_n) via[0] = 0;
    if (!data || !len) return -1;

    const char *skip = getenv("SLUICE_AGENT_NO_SYS_CLIPBOARD");
    if (skip && !strcmp(skip, "1")) return -1;

    char prog[PATH_MAX] = "";
    char arg1[64] = "";
    char arg2[32] = "";
    char arg3[32] = "";
    char *argv[5] = {NULL, NULL, NULL, NULL, NULL};
    const char *label = NULL;

    const char *wd = getenv("WAYLAND_DISPLAY");
    const char *disp = getenv("DISPLAY");
    if (wd && *wd) {
        if (find_in_path("wl-copy", prog, sizeof prog) == 0) {
            argv[0] = prog;
            label = "wl-copy";
        } else if (is_exec_file("/usr/bin/distrobox-host-exec") && is_exec_file("/run/host/usr/bin/wl-copy")) {
            snprintf(prog, sizeof prog, "/usr/bin/distrobox-host-exec");
            snprintf(arg1, sizeof arg1, "/usr/bin/wl-copy");
            argv[0] = prog;
            argv[1] = arg1;
            label = "host wl-copy";
        }
    } else if (disp && *disp) {
        if (find_in_path("xclip", prog, sizeof prog) == 0) {
            snprintf(arg1, sizeof arg1, "-selection");
            snprintf(arg2, sizeof arg2, "clipboard");
            argv[0] = prog;
            argv[1] = arg1;
            argv[2] = arg2;
            label = "xclip";
        } else if (find_in_path("xsel", prog, sizeof prog) == 0) {
            snprintf(arg1, sizeof arg1, "--clipboard");
            snprintf(arg2, sizeof arg2, "--input");
            argv[0] = prog;
            argv[1] = arg1;
            argv[2] = arg2;
            label = "xsel";
        } else if (is_exec_file("/usr/bin/distrobox-host-exec") && is_exec_file("/run/host/usr/bin/xclip")) {
            snprintf(prog, sizeof prog, "/usr/bin/distrobox-host-exec");
            snprintf(arg1, sizeof arg1, "/usr/bin/xclip");
            snprintf(arg2, sizeof arg2, "-selection");
            snprintf(arg3, sizeof arg3, "clipboard");
            argv[0] = prog;
            argv[1] = arg1;
            argv[2] = arg2;
            argv[3] = arg3;
            label = "host xclip";
        } else if (is_exec_file("/usr/bin/distrobox-host-exec") && is_exec_file("/run/host/usr/bin/xsel")) {
            snprintf(prog, sizeof prog, "/usr/bin/distrobox-host-exec");
            snprintf(arg1, sizeof arg1, "/usr/bin/xsel");
            snprintf(arg2, sizeof arg2, "--clipboard");
            snprintf(arg3, sizeof arg3, "--input");
            argv[0] = prog;
            argv[1] = arg1;
            argv[2] = arg2;
            argv[3] = arg3;
            label = "host xsel";
        }
    }
    if (!label) return -1;

    int sv[2] = {-1, -1};
    int sfd[2] = {-1, -1};
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) != 0) return -1;
    if (pipe2(sfd, O_CLOEXEC) != 0) {
        close(sv[0]);
        close(sv[1]);
        return -1;
    }

    const pid_t c1 = fork();
    if (c1 < 0) {
        close(sv[0]);
        close(sv[1]);
        close(sfd[0]);
        close(sfd[1]);
        return -1;
    }
    if (c1 == 0) {
        const pid_t c2 = fork();
        if (c2 < 0) {
            const unsigned char eb = (unsigned char)(errno ? errno : 1);
            const ssize_t wr = write(sfd[1], &eb, 1);
            (void)wr;
            _exit(127);
        }
        if (c2 == 0) {
            close(sv[1]);
            close(sfd[0]);
            (void)setsid();
            if (dup2(sv[0], STDIN_FILENO) < 0) {
                const unsigned char eb = (unsigned char)(errno ? errno : 1);
                const ssize_t wr = write(sfd[1], &eb, 1);
                (void)wr;
                _exit(127);
            }
            if (sv[0] == STDIN_FILENO)
                (void)fcntl(STDIN_FILENO, F_SETFD, 0);
            else
                close(sv[0]);
            const int dn = open("/dev/null", O_WRONLY | O_CLOEXEC);
            if (dn >= 0) {
                (void)dup2(dn, STDOUT_FILENO);
                (void)dup2(dn, STDERR_FILENO);
                if (dn == STDOUT_FILENO || dn == STDERR_FILENO)
                    (void)fcntl(dn, F_SETFD, 0);
                else
                    close(dn);
            }
            execv(prog, argv);
            const unsigned char eb = (unsigned char)(errno ? errno : 1);
            const ssize_t wr = write(sfd[1], &eb, 1);
            (void)wr;
            _exit(127);
        }
        close(sv[0]);
        close(sv[1]);
        close(sfd[0]);
        close(sfd[1]);
        _exit(0);
    }

    close(sv[0]);
    close(sfd[1]);

    int wstatus = 0;
    while (waitpid(c1, &wstatus, 0) < 0 && errno == EINTR) {}

    unsigned char eb = 0;
    ssize_t sr;
    do {
        sr = read(sfd[0], &eb, 1);
    } while (sr < 0 && errno == EINTR);
    close(sfd[0]);

    if (sr != 0 || !WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0) {
        close(sv[1]);
        return -1;
    }

    const int fl = fcntl(sv[1], F_GETFL, 0);
    if (fl < 0 || fcntl(sv[1], F_SETFL, fl | O_NONBLOCK) < 0) {
        close(sv[1]);
        return -1;
    }

    size_t off = 0;
    int stalls = 0;
    while (off < len) {
        struct pollfd pfd = {.fd = sv[1], .events = POLLOUT};
        const int pr = poll(&pfd, 1, 250);
        if (pr < 0) {
            if (errno == EINTR) continue;
            close(sv[1]);
            return -1;
        }
        if (pr == 0) {
            if (++stalls >= 4) {
                close(sv[1]);
                return -1;
            }
            continue;
        }
        if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) && !(pfd.revents & POLLOUT)) {
            close(sv[1]);
            return -1;
        }
        const ssize_t wn = send(sv[1], data + off, len - off, MSG_NOSIGNAL);
        if (wn > 0) {
            off += (size_t)wn;
            stalls = 0;
        } else if (wn < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
            continue;
        } else {
            close(sv[1]);
            return -1;
        }
    }

    close(sv[1]);
    if (via && via_n) snprintf(via, via_n, "%s", label);
    return 0;
}
