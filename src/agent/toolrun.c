#include "toolrun.h"

#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "paths.h"
#include "run.h"
#include "term.h"
#include "tools.h"
#include "yyjson.h"

#define MAX_OUTPUT (256u << 10)  // of a child; the read tools cut at 32 KiB themselves

static const char declared_only[] =
    "{\"type\":\"function\",\"function\":{\"name\":\"view_image\",\"description\":\"Inspect image files visually (JPEG, PNG, WebP, "
    "GIF, BMP, TIFF detected by magic bytes) or list image files in a directory. Pass path (a file or directory) or paths "
    "(up to 4 image files per call; path may be omitted or used as base directory).\","
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Path to an image file "
    "or directory (or base directory when paths is supplied).\"},\"paths\":{\"type\":\"array\",\"items\":{\"type\":\"string\"},"
    "\"maxItems\":4,\"description\":\"Up to 4 image file paths to view in one call.\"},\"reason\":{\"type\":\"string\","
    "\"description\":\"The reason, in plain English, for the user.\"}}}}},"
    "{\"type\":\"function\",\"function\":{\"name\":\"edit_file\",\"description\":\"Replace a text that occurs exactly once "
    "in a file of the project, or create a new file with old_string empty. The user sees the change and must approve it.\","
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"old_string\":{\"type\":\"string\"},"
    "\"new_string\":{\"type\":\"string\"},\"why\":{\"type\":\"string\",\"description\":\"The reason for the change, in plain "
    "English, for the user.\"}},\"required\":[\"path\",\"old_string\",\"new_string\"]}}},"
    "{\"type\":\"function\",\"function\":{\"name\":\"run_command\",\"description\":\"Run a command in the project folder, in a "
    "sandbox: only the project is writable. Give command (a command line) or argv (its words). Commands outside the user's "
    "list need the user's approval; sudo and the like are never run.\",\"parameters\":{\"type\":\"object\",\"properties\":"
    "{\"command\":{\"type\":\"string\"},\"argv\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}},\"why\":{\"type\":"
    "\"string\",\"description\":\"The reason, in plain English, for the user.\"},\"user_bus\":{\"type\":\"boolean\","
    "\"description\":\"The command must talk to the user's services (systemctl --user, the session bus). The user is asked "
    "separately.\"},\"system_bus\":{\"type\":\"boolean\",\"description\":\"The command must talk to the system bus "
    "(system services). The user is asked separately.\"}}}}}";

char *agent_tools_json(void) {
    char *read_file = agent_read_tool_json("read_file"), *search = agent_read_tool_json("search"), *out = NULL;
    if (read_file && search) {
        const size_t n = strlen(read_file) + strlen(search) + sizeof declared_only + 8;
        if ((out = malloc(n))) snprintf(out, n, "[%s,%s,%s]", read_file, search, declared_only);
    }
    free(read_file);
    free(search);
    return out;
}

// A copy that is valid UTF-8: other bytes and zero bytes become U+FFFD.
static char *as_text(const char *s, size_t n) {
    char *out = malloc(3 * n + 1), *w = out;
    if (!out) return NULL;
    for (size_t i = 0; i < n;) {
        const unsigned char c = (unsigned char)s[i];
        size_t len = c >= 0xf0 && c <= 0xf4 ? 4 : c >= 0xe0 && c <= 0xef ? 3 : c >= 0xc2 && c <= 0xdf ? 2 : c && c < 0x80 ? 1 : 0;
        if (len > n - i) len = 0;
        for (size_t k = 1; k < len; k++)
            if (((unsigned char)s[i + k] & 0xc0) != 0x80) len = 0;
        if (len > 2) {  // too long a form, a surrogate, or beyond the last character
            const unsigned char d = (unsigned char)s[i + 1];
            if ((c == 0xe0 && d < 0xa0) || (c == 0xed && d > 0x9f) || (c == 0xf0 && d < 0x90) || (c == 0xf4 && d > 0x8f)) len = 0;
        }
        if (len) {
            memcpy(w, s + i, len);
            w += len;
            i += len;
        } else {
            memcpy(w, "\xef\xbf\xbd", 3);
            w += 3;
            i++;
        }
    }
    *w = 0;
    return out;
}

static void fail(tool_outcome *out, const char *why) {
    const size_t n = strlen(why) + 8;
    char *line = malloc(n);
    if (line) snprintf(line, n, "error: %s", why);
    free(out->result);
    out->result = line ? as_text(line, strlen(line)) : NULL;
    free(line);
    snprintf(out->note, sizeof out->note, "%s", why);
    out->failed = 1;
}

// The arguments as the read tools take them. NULL, or why they cannot be used. The strings are the caller's to free.
static const char *to_call(const char *name, const char *arguments, tool_call *c) {
    memset(c, 0, sizeof *c);
    c->name = strdup(name);
    if (!c->name) return "memory is short";
    if (!*arguments) return NULL;
    yyjson_doc *d = yyjson_read(arguments, strlen(arguments), 0);
    yyjson_val *root = yyjson_doc_get_root(d), *key, *val;
    const char *why = !d ? "the arguments are not valid JSON" : !yyjson_is_obj(root) ? "the arguments are not a JSON object" : NULL;
    yyjson_obj_iter it = yyjson_obj_iter_with(root);
    while (!why && (key = yyjson_obj_iter_next(&it))) {
        val = yyjson_obj_iter_get_val(key);
        char number[32];
        const char *text = number;
        if (yyjson_is_str(val)) {
            text = yyjson_get_str(val);
            if (strlen(text) != yyjson_get_len(val)) text = NULL;  // a zero byte would cut a path short
        } else if (yyjson_is_int(val)) {
            snprintf(number, sizeof number, "%lld", (long long)yyjson_get_sint(val));
        } else if (!yyjson_is_null(val)) {
            text = NULL;
        } else {
            continue;
        }
        if (!text)
            why = "every argument must be a text or a number, without zero bytes";
        else if (c->n == TOOL_MAX_ARGS)
            why = "too many arguments";
        else if (!(c->k[c->n] = strdup(yyjson_get_str(key))) || !(c->v[c->n] = strdup(text)))
            why = "memory is short";
        if (!why) c->n++;
    }
    yyjson_doc_free(d);
    return why;
}

static void call_free(tool_call *c) {
    for (int i = 0; i < TOOL_MAX_ARGS; i++) free(c->k[i]), free(c->v[i]);
    free(c->name);
}

static void title_of(const tool_call *c, char *out, size_t n) {
    const char *path = tool_arg(c, "path"), *text = tool_arg(c, "text"), *typed = tool_arg(c, "command");
    if (!strcmp(c->name, "read_file"))
        snprintf(out, n, "Read%s%.250s", path ? " " : "", path ? path : "");
    else if (!strcmp(c->name, "search"))
        snprintf(out, n, "Search \"%.150s\"%s%.80s", text ? text : "", path ? " in " : "", path ? path : "");
    else if (!strcmp(c->name, "view_image"))
        snprintf(out, n, "View image%s%.240s", path ? " " : "", path ? path : "");
    else if (!strcmp(c->name, "edit_file"))
        snprintf(out, n, "Edit%s%.250s", path ? " " : "", path ? path : "");
    else
        snprintf(out, n, "%.60s%s%.200s", c->name, path || typed ? " " : "", path ? path : typed ? typed : "");
}

static void begin(tool_outcome *out) {
    memset(out, 0, sizeof *out);
    out->ms = -1;
}

void tool_skip(const char *name, const char *arguments, const char *why, tool_outcome *out) {
    begin(out);
    tool_call c;
    to_call(name, arguments, &c);
    if (c.name) title_of(&c, out->title, sizeof out->title);
    call_free(&c);
    fail(out, why);
}

static long long now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

// tools_execute in a child process, so that it can be ended. The result (malloc'd), or NULL with *why.
static char *in_child(const tool_call *c, int allow, const tool_env *env, const char **why) {
    int fd[2];
    if (pipe(fd)) {
        *why = "cannot start the tool";
        return NULL;
    }
    const pid_t pid = fork();
    if (pid == 0) {
        // the terminal's way back belongs to the parent: a signal here just ends the child
        static const int signals[] = {SIGINT, SIGTERM, SIGHUP, SIGQUIT, SIGPIPE, SIGSEGV, SIGBUS, SIGABRT, SIGFPE, SIGILL};
        for (size_t i = 0; i < sizeof signals / sizeof *signals; i++) signal(signals[i], SIG_DFL);
        close(fd[0]);
        char *result = tools_execute(c, allow, NULL);  // only what the user has said yes to is open
        for (size_t at = 0, n = strlen(result); at < n;) {
            const ssize_t w = write(fd[1], result + at, n - at);
            if (w < 0 && errno != EINTR) _exit(1);
            if (w > 0) at += (size_t)w;
        }
        _exit(0);
    }
    close(fd[1]);
    char *out = pid > 0 ? malloc(MAX_OUTPUT + 1) : NULL;
    size_t len = 0;
    const long long end = now_ms() + TOOL_SECONDS * 1000;
    *why = out ? NULL : "cannot start the tool";
    while (!*why) {
        if (env->stop(env->user))
            *why = "cancelled by the user";
        else if (now_ms() > end)
            *why = "the tool took too long and was ended";
        else {
            struct pollfd p = {.fd = fd[0], .events = POLLIN};
            if (poll(&p, 1, 50) <= 0) continue;
            const ssize_t got = read(fd[0], out + len, MAX_OUTPUT - len);
            if (got > 0)
                len += (size_t)got;
            else if (!got)
                break;
            else if (errno != EINTR)
                *why = "the tool's result cannot be read";
        }
    }
    close(fd[0]);
    if (pid > 0) {
        if (*why) kill(pid, SIGKILL);
        int status = 0;
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        if (!*why && (!WIFEXITED(status) || WEXITSTATUS(status))) *why = "the tool stopped unexpectedly";
    }
    if (*why) {
        free(out);
        return NULL;
    }
    out[len] = 0;
    return out;
}

// what the card says about a result that worked
static void describe(const tool_call *c, const char *result, tool_outcome *out) {
    if (!strcmp(c->name, "read_file")) {
        for (const char *p = result; p && *p; p = strchr(p, '\n') ? strchr(p, '\n') + 1 : NULL) {
            char *end;
            const long n = strtol(p, &end, 10);
            if (end == p || *end != ':' || n < 1) continue;
            if (!out->first) out->first = n;
            out->last = n;
        }
        if (!out->first) snprintf(out->note, sizeof out->note, "no lines");
        return;
    }
    long matches = 0;
    int more = 0;
    for (const char *p = result; p && *p; p = strchr(p, '\n') ? strchr(p, '\n') + 1 : NULL) {
        if (!strncmp(p, "[cut: ", 6))
            more = 1;
        else if (*p != '\n' && strncmp(p, "(no match", 9))
            matches++;
    }
    snprintf(out->note, sizeof out->note, "%ld%s match%s", matches, more ? "+" : "", matches == 1 && !more ? "" : "es");
}

void tool_outcome_free(tool_outcome *out) {
    free(out->result);
    free(out->details);
    free(out->command);
    for (size_t i = 0; i < out->n_images; i++) chat_image_free(&out->images[i]);
    free(out->images);
    out->result = out->details = out->command = NULL;
    out->images = NULL;
    out->n_images = 0;
}

// the user's no: the model gets the reason, the card shows it
static void rejected(tool_outcome *out, const char *what, const char *reason) {
    char why[900];
    snprintf(why, sizeof why, "the user rejected %s%s%s", what, *reason ? ". The user says: " : "", reason);
    fail(out, why);
    snprintf(out->note, sizeof out->note, "%s", reason);
}

static void run_edit(const tool_call *c, const tool_env *env, tool_outcome *out) {
    const char *path = tool_arg(c, "path"), *old_string = tool_arg(c, "old_string"), *new_string = tool_arg(c, "new_string");
    const char *why = tool_arg(c, "why");
    char err[700];
    edit_proposal p;
    if (!path || !old_string || !new_string) {
        fail(out, "edit_file needs path, old_string and new_string");
        return;
    }
    if (!env->edits) {
        fail(out, "files cannot be changed in this run");
        return;
    }
    if (edit_propose(env->edits, path, old_string, new_string, &p, err, sizeof err)) {
        fail(out, err);
        return;
    }
    const tool_question q = {.kind = QUESTION_EDIT, .path = p.path, .why = why ? why : "", .diff = p.diff, .folder = "",
                             .creates = p.creates, .hidden = p.hidden, .added = p.added, .removed = p.removed};
    char reason[500] = "";
    const tool_answer a = env->ask(env->user, &q, reason, sizeof reason);
    if (a == ANSWER_NO) {
        rejected(out, "the change; nothing was written", reason);
        snprintf(out->title, sizeof out->title, "Rejected %.250s", p.path);
    } else if (a == ANSWER_CANCELLED) {
        fail(out, "cancelled by the user; nothing was written");
    } else if (edit_apply(env->edits, &p, 1, err, sizeof err)) {
        fail(out, err);
    } else {
        const size_t n = strlen(p.path) + strlen(err) + 80;
        if ((out->result = malloc(n)))
            snprintf(out->result, n, "Wrote %s (+%zu -%zu lines).%s%s", p.path, p.added, p.removed, *err ? " " : "", err);
        snprintf(out->title, sizeof out->title, "Wrote %.250s", p.path);
        snprintf(out->note, sizeof out->note, "%s", err);  // a warning
        out->wrote = 1;
        out->added = p.added;
        out->removed = p.removed;
        out->details = strdup(p.diff);
    }
    edit_proposal_free(&p);
}

// where a path of the model leads, relative to the project; 0, or -1 if it leads nowhere inside it
static int resolved(const char *path, char *rel, size_t n) {
    char full[2 * PATH_MAX];
    snprintf(full, sizeof full, "%s%s%s", *path == '/' ? "" : agent_project(), *path == '/' ? "" : "/", path);
    char *real = realpath(full, NULL);
    const size_t root = strlen(agent_project());
    const int ok = real && !strncmp(real, agent_project(), root) && real[root] == '/' &&
                   snprintf(rel, n, "%s", real + root + 1) < (int)n;
    free(real);
    return ok ? 0 : -1;
}

static int granted(const tool_grants *g, const char *rel) {
    for (size_t i = 0; i < g->n; i++) {
        const char *gf = g->g[i].folder;
        const size_t n = strlen(gf);
        if (n == 1 && gf[0] == '/' && rel[0] == '/') return 1;
        if (!strncmp(rel, gf, n) && (!rel[n] || rel[n] == '/')) return 1;
    }
    return 0;
}

// the hidden folder of a target: itself if it is one, else the one it is in; "" if that folder is not hidden
static void hidden_folder(const char *rel, char *out, size_t n) {
    char full[2 * PATH_MAX];
    struct stat st;
    snprintf(full, sizeof full, "%s/%s", agent_project(), rel);
    snprintf(out, n, "%s", rel);
    if (stat(full, &st) || !S_ISDIR(st.st_mode)) {
        char *slash = strrchr(out, '/');
        *(slash ? slash : out) = 0;
    }
    if (*out != '.' && !strstr(out, "/.")) *out = 0;
}

// the path as asked, and where it leads if that is somewhere else
static void shown_target(const char *path, char *out, size_t n) {
    snprintf(out, n, "%s", path);
    char full[2 * PATH_MAX];
    snprintf(full, sizeof full, "%s%s%s", *path == '/' ? "" : agent_project(), *path == '/' ? "" : "/", path);
    char *real = realpath(full, NULL);
    const size_t root = strlen(agent_project());
    if (real && !strncmp(real, agent_project(), root) && real[root] == '/') {
        const char *rel = real + root + 1, *asked = !strncmp(path, "./", 2) ? path + 2 : path;
        if (strcmp(rel, asked) && strcmp(full, real)) snprintf(out, n, "%s, which leads to %s", path, rel);
    }
    free(real);
}

static void run_read(const tool_call *c, const tool_env *env, tool_outcome *out) {
    char why[600], cls[64], reason[500] = "";
    int need = 0, allow = 0;
    const tool_verdict v = tools_check(c, why, sizeof why, cls, sizeof cls, &need);
    if (v == TV_REFUSE) {
        fail(out, why);
        return;
    }
    if (v == TV_ASK) {
        if (need != TA_HIDDEN) {  // a secret: there is no yes for it
            const size_t n = strlen(why);
            snprintf(why + n, sizeof why - n, ": secret files are never read");
            fail(out, why);
            return;
        }
        const char *path = tool_arg(c, "path");
        char target[2 * PATH_MAX + 32], rel[PATH_MAX], folder[PATH_MAX] = "";
        if (resolved(path ? path : ".", rel, sizeof rel)) {
            fail(out, "no such file in the project");
            return;
        }
        if (agent_in_git(rel)) {
            fail(out, "files under .git are never read");
            return;
        }
        if (!granted(env->grants, rel)) {
            if (env->grants->n < MAX_GRANTS) hidden_folder(rel, folder, sizeof folder);
            shown_target(path ? path : ".", target, sizeof target);
            const tool_question q = {.kind = QUESTION_READ, .path = target, .why = "", .diff = "", .folder = folder,
                                     .hidden = 1};
            const tool_answer a = env->ask(env->user, &q, reason, sizeof reason);
            if (a == ANSWER_NO) {
                rejected(out, "reading this hidden file; it was not read", reason);
                return;
            }
            if (a == ANSWER_CANCELLED) {
                fail(out, "cancelled by the user");
                return;
            }
            if (a == ANSWER_FOLDER && *folder && (env->grants->g[env->grants->n].folder = strdup(folder)))
                env->grants->g[env->grants->n++].when = time(NULL);
        }
        allow = TA_HIDDEN;
    }
    const long long start = now_ms();
    const char *stopped = NULL;
    char *result = in_child(c, allow, env, &stopped);
    if (!result) {
        fail(out, stopped);
    } else if (!strncmp(result, "error: ", 7)) {
        if (!strcmp(c->name, "read_file") && strstr(result, "is a binary file")) {
            const char *rp = tool_arg(c, "path");
            if (rp) {
                char full[2 * PATH_MAX];
                snprintf(full, sizeof full, "%s%s%s", *rp == '/' ? "" : agent_project(), *rp == '/' ? "" : "/", rp);
                char *real = realpath(full, NULL);
                if (real && !agent_in_git(real) && agent_read_check(real) != PATH_SECRET) {
                    const char *mime = agent_sniff_image_file(real);
                    if (mime) {
                        char hint[900];
                        snprintf(hint, sizeof hint, "%s (detected %s image; use view_image to inspect it visually)", result + 7, mime);
                        fail(out, hint);
                        free(real);
                        free(result);
                        return;
                    }
                }
                free(real);
            }
        }
        fail(out, result + 7);
    } else {
        out->ms = (long)(now_ms() - start);
        out->result = as_text(result, strlen(result));
        describe(c, result, out);
    }
    free(result);
}

// ---- commands

// every character can be seen as what it is: no controls but line ends and tabs, no marks that reorder or hide
static int can_be_shown(const char *line) {
    char *clean = term_clean(line, strlen(line), 1, 0);
    int ok = clean && !strcmp(clean, line);
    free(clean);
    for (const unsigned char *p = (const unsigned char *)line; ok && *p; p++) {
        if (p[0] == 0xc2 && p[1] == 0xad) ok = 0;                                   // soft hyphen
        if (p[0] == 0xe2 && p[1] == 0x80 && p[2] >= 0x8b && p[2] <= 0x8d) ok = 0;   // zero width space, joiners
        if (p[0] == 0xe2 && p[1] == 0x81 && p[2] >= 0xa0 && p[2] <= 0xa4) ok = 0;   // word joiner, invisible operators
        if (p[0] == 0xef && p[1] == 0xbb && p[2] == 0xbf) ok = 0;                   // zero width no-break space
        if (p[0] == 0xf3 && p[1] == 0xa0) ok = 0;                                   // tag characters
    }
    return ok;
}

// The words of argv as one line that reads back as the same words.
static char *quoted(yyjson_val *argv) {
    size_t size = 1, i, max;
    yyjson_val *w;
    yyjson_arr_foreach(argv, i, max, w) {
        if (!yyjson_is_str(w) || strlen(yyjson_get_str(w)) != yyjson_get_len(w)) return NULL;
        size += 4 * yyjson_get_len(w) + 3;
    }
    char *out = malloc(size), *p = out;
    if (!out) return NULL;
    yyjson_arr_foreach(argv, i, max, w) {
        const char *s = yyjson_get_str(w);
        const int plain = *s && strspn(s, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./:@%+,=-") == strlen(s) &&
                          (i || !strchr(s, '='));
        if (i) *p++ = ' ';
        if (plain) {
            p = stpcpy(p, s);
            continue;
        }
        *p++ = '\'';
        for (; *s; s++) {
            if (*s == '\'')
                p = stpcpy(p, "'\\''");
            else
                *p++ = *s;
        }
        *p++ = '\'';
    }
    *p = 0;
    return out;
}

// Which buses the words of a line speak of: a program that talks to them, and --user, --session or --system in the same
// command of the line. A look at words only; what gets at a bus some other way fails in the sandbox.
static void services_named(const char *line, int *user, int *system_bus) {
    static const struct {
        const char *name;
        int user_by_default;
    } programs[] = {{"systemctl", 0}, {"busctl", 0},    {"loginctl", 0},    {"hostnamectl", 0}, {"timedatectl", 0},
                    {"localectl", 0}, {"gdbus", 0},     {"dbus-send", 1},   {"nmcli", 0},       {"notify-send", 1}};
    static const char breaks[] = " \t<>`$\"'={}", ends[] = ";|&()\n";
    for (const char *p = line; *p;) {
        const size_t part = strcspn(p, ends);
        int found = -1, said_user = 0, said_system = 0;
        for (const char *w = p; w < p + part;) {
            w += strspn(w, breaks);
            size_t n = strcspn(w, breaks);
            if (w + n > p + part) n = w < p + part ? (size_t)(p + part - w) : 0;
            if (!n) break;
            const char *name = w;
            for (const char *q = w; q < w + n; q++)
                if (*q == '/') name = q + 1;
            const size_t len = (size_t)(w + n - name);
            for (size_t i = 0; i < sizeof programs / sizeof *programs; i++)
                if (strlen(programs[i].name) == len && !strncmp(name, programs[i].name, len)) found = (int)i;
            said_user |= (n == 6 && !strncmp(w, "--user", 6)) || (n == 9 && !strncmp(w, "--session", 9));
            said_system |= n == 8 && !strncmp(w, "--system", 8);
            w += n;
        }
        if (found >= 0) {
            const int to_user = said_user || (!said_system && programs[found].user_by_default);
            *user |= to_user;
            *system_bus |= said_system || !to_user;
        }
        p += part + (p[part] != 0);
    }
}

typedef struct {
    const tool_env *env;
    char *p;
    size_t n, cap;
} gathered;

static void gather(void *user, const char *data, size_t len) {
    gathered *g = user;
    if (g->n + len + 1 > g->cap) {
        const size_t cap = 2 * (g->n + len) + 1024;
        char *p = realloc(g->p, cap);
        if (!p) return;
        g->p = p;
        g->cap = cap;
    }
    memcpy(g->p + g->n, data, len);
    g->n += len;
    g->p[g->n] = 0;
}

static int gather_stop(void *user) {
    const gathered *g = user;
    return g->env->stop(g->env->user);
}

static void execute(const command *cmd, int user_bus, int system_bus, const tool_env *env, tool_outcome *out) {
    gathered g = {.env = env};
    run_options opt = {.approved = cmd->cls == CMD_ASK || user_bus || system_bus, .grant_user_bus = user_bus,
                       .grant_system_bus = system_bus, .timeout_s = env->command_seconds,
                       .output = gather, .stop = gather_stop, .user = &g};
    run_result res;
    char err[600];
    env->running(env->user, cmd->line);
    const long long start = now_ms();
    if (command_run(cmd, &opt, &res, err, sizeof err)) {
        fail(out, err);
    } else {
        out->ran = 1;
        out->ms = (long)(now_ms() - start);
        out->exit_code = res.exit_code;
        out->signal = res.signal;
        out->timed_out = res.timed_out;
        out->cancelled = res.cancelled;
        out->granted_user_bus = res.granted_user_bus;
        out->granted_system_bus = res.granted_system_bus;
        out->bytes = res.bytes;
        out->failed = res.exit_code != 0;
        out->details = as_text(g.p ? g.p : "", g.n);
        char head[160];
        if (res.cancelled)
            snprintf(head, sizeof head, "error: cancelled by the user; the command was killed");
        else if (res.timed_out)
            snprintf(head, sizeof head, "error: the command was ended after %d s, its time limit", env->command_seconds);
        else if (res.signal && res.exit_code < 0)
            snprintf(head, sizeof head, "ended by signal %d", res.signal);
        else
            snprintf(head, sizeof head, "exit code %d", res.exit_code);
        const size_t size = strlen(head) + (out->details ? strlen(out->details) : 0) + 2;
        if ((out->result = malloc(size))) snprintf(out->result, size, "%s\n%s", head, out->details ? out->details : "");
    }
    free(g.p);
}

static void run_command_call(const char *arguments, const tool_env *env, tool_outcome *out) {
    snprintf(out->title, sizeof out->title, "run_command");
    yyjson_doc *d = yyjson_read(arguments, strlen(arguments), 0);
    yyjson_val *root = yyjson_doc_get_root(d);
    yyjson_val *line = yyjson_obj_get(root, "command"), *argv = yyjson_obj_get(root, "argv");
    yyjson_val *why = yyjson_obj_get(root, "why");
    int want_user = yyjson_get_bool(yyjson_obj_get(root, "user_bus")),
        want_system = yyjson_get_bool(yyjson_obj_get(root, "system_bus"));
    char *text = NULL;
    const char *bad = NULL;
    if (*arguments && !yyjson_is_obj(root))
        bad = "the arguments are not a JSON object";
    else if (line && argv)
        bad = "run_command takes a command or argv, not both";
    else if (yyjson_is_str(line) && strlen(yyjson_get_str(line)) == yyjson_get_len(line) && *yyjson_get_str(line))
        text = strdup(yyjson_get_str(line));
    else if (yyjson_is_arr(argv) && yyjson_arr_size(argv))
        text = quoted(argv);
    if (!bad && !text) bad = "run_command needs a command (text) or argv (a list of words), without zero bytes";
    if (yyjson_is_str(why)) snprintf(out->why, sizeof out->why, "%s", yyjson_get_str(why));
    yyjson_doc_free(d);
    command cmd = {0};
    if (!bad && strlen(text) > COMMAND_MAX) bad = "the command is too long to be shown for approval; it was not run";
    if (!bad && !can_be_shown(text)) bad = "the command holds characters that cannot be shown as they are; it was not run";
    if (!bad && command_classify(text, env->allow, &cmd)) bad = "memory is short";
    if (bad) {
        fail(out, bad);
        free(text);
        return;
    }
    out->command = text;
    snprintf(out->title, sizeof out->title, "Ran %.250s", text);
    if (cmd.cls == CMD_ELEVATED || cmd.cls == CMD_SECRET) {
        out->elevated = cmd.cls == CMD_ELEVATED;
        char said[600];
        snprintf(said, sizeof said, "not run: %s", cmd.why);
        fail(out, said);
        snprintf(out->title, sizeof out->title, "Not run: %.250s", text);
        command_free(&cmd);
        return;
    }
    // what the words speak of, and what the model asks for; a marked pattern has its own channel already
    services_named(text, &want_user, &want_system);
    if (cmd.cls == CMD_ALLOWED && cmd.user_bus) want_user = 0;
    if (cmd.cls == CMD_ALLOWED && cmd.system_bus) want_system = 0;
    tool_question q = {.path = agent_project(), .why = out->why, .diff = text, .folder = ""};
    char reason[500] = "";
    tool_answer a = ANSWER_YES;
    int give_user = 0, give_system = 0;
    if (cmd.cls == CMD_ASK) {
        q.kind = QUESTION_COMMAND;
        a = env->ask(env->user, &q, reason, sizeof reason);
        out->approved = a == ANSWER_YES;
    }
    if (a == ANSWER_YES && (want_user || want_system)) {  // a step of its own: the yes above does not give it
        q.kind = QUESTION_SYSTEM;
        q.user_bus = want_user;
        q.system_bus = want_system;
        a = env->ask(env->user, &q, reason, sizeof reason);
        if (a == ANSWER_YES) give_user = want_user, give_system = want_system;  // exactly what was named
        if (a == ANSWER_WITHOUT) a = ANSWER_YES;
    }
    if (a == ANSWER_YES) {
        execute(&cmd, give_user, give_system, env, out);
    } else {
        snprintf(out->title, sizeof out->title, "Not run: %.250s", text);
        if (a == ANSWER_NO)
            rejected(out, "the command; it was not run", reason);
        else
            fail(out, "cancelled by the user; the command was not run");
    }
    command_free(&cmd);
}

// ---- view_image

#define VIEW_IMAGE_MAX_PATHS 4
#define VIEW_IMAGE_MAX_LIST 200

typedef struct {
    char *name;
    const char *mime;
    long long size;
} img_entry;

static int cmp_img_entry(const void *a, const void *b) {
    const img_entry *x = a, *y = b;
    return strcmp(x->name, y->name);
}

static int expand_user_path(const char *raw, const char *base, char *out, size_t n, char *err, size_t errn) {
    if (!raw || !*raw) {
        snprintf(err, errn, "image path is empty");
        return -1;
    }
    for (const unsigned char *p = (const unsigned char *)raw; *p; p++) {
        if (*p < 0x20 || *p == 0x7f) {
            snprintf(err, errn, "image path holds a control character");
            return -1;
        }
    }
    int len;
    if (raw[0] == '~' && (raw[1] == '/' || !raw[1])) {
        const char *home = getenv("HOME");
        if (!home || !*home) {
            snprintf(err, errn, "cannot expand '~': HOME is not set");
            return -1;
        }
        len = snprintf(out, n, "%s%s", home, raw + 1);
    } else if (raw[0] == '/') {
        len = snprintf(out, n, "%s", raw);
    } else {
        const char *root = (base && *base) ? base : agent_project();
        len = snprintf(out, n, "%s/%s", root, raw);
    }
    if (len < 0 || (size_t)len >= n) {
        snprintf(err, errn, "image path is too long");
        return -1;
    }
    return 0;
}

static int resolve_image_path(const char *raw, const char *base, char *out_real, size_t n, char *err, size_t errn) {
    char cand[2 * PATH_MAX];
    if (expand_user_path(raw, base, cand, sizeof cand, err, errn)) return -1;
    char *real = realpath(cand, NULL);
    if (!real) {
        snprintf(err, errn, "%.300s: %s", raw, strerror(errno));
        return -1;
    }
    const int len = snprintf(out_real, n, "%s", real);
    free(real);
    if (len < 0 || (size_t)len >= n) {
        snprintf(err, errn, "resolved image path is too long");
        return -1;
    }
    return 0;
}

static void parent_dir_of(const char *abs_path, char *out, size_t n) {
    const char *slash = strrchr(abs_path, '/');
    if (!slash) {
        snprintf(out, n, "/");
    } else if (slash == abs_path) {
        snprintf(out, n, "/");
    } else {
        const size_t len = (size_t)(slash - abs_path);
        snprintf(out, n, "%.*s", len < n - 1 ? (int)len : (int)(n - 1), abs_path);
    }
}

static int check_image_access(const char *real_path, int is_dir, const tool_env *env, tool_outcome *out) {
    if (agent_in_git(real_path)) {
        fail(out, "files under .git are never read");
        return -1;
    }
    const path_read pr = agent_read_check(real_path);
    if (pr == PATH_SECRET) {
        char msg[PATH_MAX + 64];
        snprintf(msg, sizeof msg, "%.300s: secret files are never read", real_path);
        fail(out, msg);
        return -1;
    }
    if (pr == PATH_FINE) return 0;

    char grant_key[PATH_MAX], folder[PATH_MAX] = "", reason[500] = "";
    const char *shown = real_path;
    int is_hidden = 0;
    if (pr == PATH_HIDDEN) {
        is_hidden = 1;
        const char *root = agent_project();
        const size_t rlen = strlen(root);
        const char *rel = real_path[rlen] ? real_path + rlen + (rlen > 1) : "";
        snprintf(grant_key, sizeof grant_key, "%s", rel);
        shown = grant_key;
        if (env->grants && env->grants->n < MAX_GRANTS) hidden_folder(rel, folder, sizeof folder);
    } else {
        snprintf(grant_key, sizeof grant_key, "%s", real_path);
        if (env->grants && env->grants->n < MAX_GRANTS) {
            if (is_dir)
                snprintf(folder, sizeof folder, "%s", real_path);
            else
                parent_dir_of(real_path, folder, sizeof folder);
        }
    }
    if (env->grants && granted(env->grants, grant_key)) return 0;
    if (!env->ask) {
        fail(out, is_hidden ? "reading this hidden path requires user approval"
                            : "reading this path outside the project requires user approval");
        return -1;
    }
    const tool_question q = {.kind = QUESTION_READ, .path = shown, .why = out->why, .diff = "", .folder = folder,
                             .hidden = is_hidden};
    const tool_answer a = env->ask(env->user, &q, reason, sizeof reason);
    if (a == ANSWER_NO) {
        rejected(out, is_hidden ? "reading this hidden path; it was not read" : "reading this path outside the project; it was not read",
                 reason);
        return -1;
    }
    if (a == ANSWER_CANCELLED) {
        fail(out, "cancelled by the user");
        return -1;
    }
    if (a == ANSWER_FOLDER && env->grants && env->grants->n < MAX_GRANTS && *folder) {
        char *dup = strdup(folder);
        if (dup) {
            env->grants->g[env->grants->n].folder = dup;
            env->grants->g[env->grants->n++].when = time(NULL);
        }
    }
    return 0;
}

static void list_images_dir(const char *dir_path, tool_outcome *out, long long start) {
    DIR *dp = opendir(dir_path);
    if (!dp) {
        char msg[PATH_MAX + 128];
        snprintf(msg, sizeof msg, "%.300s: %s", dir_path, strerror(errno));
        fail(out, msg);
        return;
    }
    img_entry *list = NULL;
    size_t n_list = 0, cap_list = 0;
    size_t n_checked = 0, n_secrets = 0;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        if (!strcasecmp(de->d_name, ".git") || agent_secret_name(de->d_name)) {
            if (!agent_in_git(de->d_name)) n_secrets++;
            continue;
        }
        char full[2 * PATH_MAX];
        if (snprintf(full, sizeof full, "%s/%s", dir_path, de->d_name) >= (int)sizeof full) continue;
        char *real = realpath(full, NULL);
        if (!real) continue;
        if (agent_in_git(real) || agent_read_check(real) == PATH_SECRET) {
            if (!agent_in_git(real)) n_secrets++;
            free(real);
            continue;
        }
        struct stat st;
        if (stat(real, &st) != 0 || !S_ISREG(st.st_mode)) {
            free(real);
            continue;
        }
        n_checked++;
        const char *mime = agent_sniff_image_file(real);
        free(real);
        if (!mime) continue;
        if (n_list == cap_list) {
            const size_t ncap = cap_list ? cap_list * 2 : 32;
            img_entry *grown = realloc(list, ncap * sizeof *grown);
            if (!grown) break;
            list = grown;
            cap_list = ncap;
        }
        char *name_copy = strdup(de->d_name);
        if (!name_copy) break;
        list[n_list++] = (img_entry){.name = name_copy, .mime = mime, .size = (long long)st.st_size};
    }
    closedir(dp);
    if (n_list > 1) qsort(list, n_list, sizeof *list, cmp_img_entry);

    char *buf = NULL;
    size_t len = 0, cap = 0;
    const size_t shown = n_list < VIEW_IMAGE_MAX_LIST ? n_list : VIEW_IMAGE_MAX_LIST;
    cap = 512 + strlen(dir_path) + shown * 192;
    buf = malloc(cap);
    if (!buf) {
        for (size_t i = 0; i < n_list; i++) free(list[i].name);
        free(list);
        fail(out, "memory is short");
        return;
    }
    char sec_note[64] = "";
    if (n_secrets > 0) snprintf(sec_note, sizeof sec_note, ", %zu secret file%s skipped", n_secrets, n_secrets == 1 ? "" : "s");
    if (n_list == 0) {
        len = (size_t)snprintf(buf, cap, "No image files found in %s (%zu regular file%s checked%s).", dir_path, n_checked,
                               n_checked == 1 ? "" : "s", sec_note);
    } else {
        len = (size_t)snprintf(buf, cap, "Images in %s (%zu found%s):\n", dir_path, n_list, sec_note);
        for (size_t i = 0; i < shown && len + 128 < cap; i++) {
            const int need = snprintf(buf + len, cap - len, "- %s (%s, %lld bytes)\n", list[i].name, list[i].mime, list[i].size);
            if (need > 0 && len + (size_t)need < cap) {
                len += (size_t)need;
            } else {
                const size_t ncap = cap * 2 + strlen(list[i].name) + 128;
                char *grown = realloc(buf, ncap);
                if (!grown) break;
                buf = grown;
                cap = ncap;
                const int retry = snprintf(buf + len, cap - len, "- %s (%s, %lld bytes)\n", list[i].name, list[i].mime, list[i].size);
                if (retry > 0 && len + (size_t)retry < cap) len += (size_t)retry;
            }
        }
        if (n_list > shown) {
            const int more = snprintf(buf + len, cap - len, "... and %zu more\n", n_list - shown);
            if (more > 0 && len + (size_t)more < cap) len += (size_t)more;
        }
        const int tail = snprintf(buf + len, cap - len, "Use view_image with path or paths (up to %d per call) to inspect images.",
                                  VIEW_IMAGE_MAX_PATHS);
        if (tail > 0 && len + (size_t)tail < cap) len += (size_t)tail;
    }
    for (size_t i = 0; i < n_list; i++) free(list[i].name);
    free(list);
    out->result = as_text(buf, len);
    free(buf);
    out->ms = (long)(now_ms() - start);
    snprintf(out->note, sizeof out->note, "%zu image%s", n_list, n_list == 1 ? "" : "s");
}

static void run_view_image_call(const char *arguments, const tool_env *env, tool_outcome *out) {
    snprintf(out->title, sizeof out->title, "View image");
    yyjson_doc *d = yyjson_read(arguments, strlen(arguments), 0);
    yyjson_val *root = yyjson_doc_get_root(d);
    const char *bad = NULL;
    const char *path_arg = NULL;
    const char *paths_arg[VIEW_IMAGE_MAX_PATHS] = {0};
    size_t n_paths = 0;

    if (!d || !yyjson_is_obj(root)) {
        bad = "the arguments are not a JSON object";
    } else {
        yyjson_val *pv = yyjson_obj_get(root, "path");
        yyjson_val *psv = yyjson_obj_get(root, "paths");
        yyjson_val *rv = yyjson_obj_get(root, "reason");
        if (rv && yyjson_is_str(rv) && strlen(yyjson_get_str(rv)) == yyjson_get_len(rv))
            snprintf(out->why, sizeof out->why, "%s", yyjson_get_str(rv));
        if (pv && !yyjson_is_null(pv)) {
            if (!yyjson_is_str(pv) || strlen(yyjson_get_str(pv)) != yyjson_get_len(pv))
                bad = "path must be a string without zero bytes";
            else
                path_arg = yyjson_get_str(pv);
        }
        if (!bad && psv && !yyjson_is_null(psv)) {
            if (!yyjson_is_arr(psv)) {
                bad = "paths must be an array of strings";
            } else {
                const size_t sz = yyjson_arr_size(psv);
                if (sz == 0)
                    bad = "paths must contain at least 1 image path";
                else if (sz > VIEW_IMAGE_MAX_PATHS)
                    bad = "view_image accepts at most 4 image paths per call";
                else {
                    size_t idx, max;
                    yyjson_val *it;
                    yyjson_arr_foreach(psv, idx, max, it) {
                        if (!yyjson_is_str(it) || strlen(yyjson_get_str(it)) != yyjson_get_len(it) || !*yyjson_get_str(it)) {
                            bad = "every entry in paths must be a non-empty string without zero bytes";
                            break;
                        }
                        paths_arg[n_paths++] = yyjson_get_str(it);
                    }
                }
            }
        }
        if (!bad && !path_arg && !n_paths)
            bad = "view_image needs path (an image file or directory) or paths (1 to 4 image files)";
    }
    if (bad) {
        yyjson_doc_free(d);
        fail(out, bad);
        return;
    }

    const long long start = now_ms();
    char err[PATH_MAX + 256];
    if (!n_paths) {
        snprintf(out->title, sizeof out->title, "View image %.240s", path_arg);
        char real[PATH_MAX];
        if (resolve_image_path(path_arg, NULL, real, sizeof real, err, sizeof err)) {
            yyjson_doc_free(d);
            fail(out, err);
            return;
        }
        struct stat st;
        if (stat(real, &st) != 0) {
            snprintf(err, sizeof err, "%.300s: %s", path_arg, strerror(errno));
            yyjson_doc_free(d);
            fail(out, err);
            return;
        }
        const int is_dir = S_ISDIR(st.st_mode);
        if (!is_dir && !S_ISREG(st.st_mode)) {
            snprintf(err, sizeof err, "%.300s is not a regular file or directory", path_arg);
            yyjson_doc_free(d);
            fail(out, err);
            return;
        }
        if (check_image_access(real, is_dir, env, out)) {
            yyjson_doc_free(d);
            return;
        }
        if (is_dir) {
            yyjson_doc_free(d);
            list_images_dir(real, out, start);
            return;
        }
        chat_image *imgs = calloc(1, sizeof *imgs);
        if (!imgs) {
            yyjson_doc_free(d);
            fail(out, "memory is short");
            return;
        }
        if (agent_image_load_file(real, &imgs[0], err, sizeof err) != 0) {
            free(imgs);
            yyjson_doc_free(d);
            fail(out, err);
            return;
        }
        const char *mime = agent_sniff_image_file(real);
        char msg[PATH_MAX + 192];
        snprintf(msg, sizeof msg, "Loaded 1 image:\n- %s (%s, %lld bytes)", path_arg, mime ? mime : "image", (long long)st.st_size);
        yyjson_doc_free(d);
        out->images = imgs;
        out->n_images = 1;
        out->result = as_text(msg, strlen(msg));
        out->ms = (long)(now_ms() - start);
        snprintf(out->note, sizeof out->note, "1 image");
        return;
    }

    if (n_paths == 1)
        snprintf(out->title, sizeof out->title, "View image %.240s", paths_arg[0]);
    else
        snprintf(out->title, sizeof out->title, "View %zu images", n_paths);

    char base_real[PATH_MAX] = "";
    if (path_arg && *path_arg) {
        if (resolve_image_path(path_arg, NULL, base_real, sizeof base_real, err, sizeof err)) {
            yyjson_doc_free(d);
            fail(out, err);
            return;
        }
    }

    char reals[VIEW_IMAGE_MAX_PATHS][PATH_MAX];
    long long sizes[VIEW_IMAGE_MAX_PATHS] = {0};
    for (size_t i = 0; i < n_paths; i++) {
        if (resolve_image_path(paths_arg[i], *base_real ? base_real : NULL, reals[i], sizeof reals[i], err, sizeof err)) {
            yyjson_doc_free(d);
            fail(out, err);
            return;
        }
        struct stat st;
        if (stat(reals[i], &st) != 0) {
            snprintf(err, sizeof err, "%.300s: %s", paths_arg[i], strerror(errno));
            yyjson_doc_free(d);
            fail(out, err);
            return;
        }
        if (S_ISDIR(st.st_mode)) {
            snprintf(err, sizeof err, "%.300s is a directory; pass a single directory in path to list its images", paths_arg[i]);
            yyjson_doc_free(d);
            fail(out, err);
            return;
        }
        if (!S_ISREG(st.st_mode)) {
            snprintf(err, sizeof err, "%.300s is not a regular file", paths_arg[i]);
            yyjson_doc_free(d);
            fail(out, err);
            return;
        }
        if (check_image_access(reals[i], 0, env, out)) {
            yyjson_doc_free(d);
            return;
        }
        sizes[i] = (long long)st.st_size;
    }

    chat_image *imgs = calloc(n_paths, sizeof *imgs);
    if (!imgs) {
        yyjson_doc_free(d);
        fail(out, "memory is short");
        return;
    }
    size_t cap = 256 + n_paths * (PATH_MAX + 96);
    char *msg = malloc(cap);
    if (!msg) {
        free(imgs);
        yyjson_doc_free(d);
        fail(out, "memory is short");
        return;
    }
    size_t len = (size_t)snprintf(msg, cap, "Loaded %zu image%s:", n_paths, n_paths == 1 ? "" : "s");
    for (size_t i = 0; i < n_paths; i++) {
        if (agent_image_load_file(reals[i], &imgs[i], err, sizeof err) != 0) {
            for (size_t j = 0; j < i; j++) chat_image_free(&imgs[j]);
            free(imgs);
            free(msg);
            yyjson_doc_free(d);
            fail(out, err);
            return;
        }
        const char *mime = agent_sniff_image_file(reals[i]);
        const int add = snprintf(msg + len, cap - len, "\n- %s (%s, %lld bytes)", paths_arg[i], mime ? mime : "image", sizes[i]);
        if (add > 0 && len + (size_t)add < cap) len += (size_t)add;
    }
    yyjson_doc_free(d);
    out->images = imgs;
    out->n_images = n_paths;
    out->result = as_text(msg, len);
    free(msg);
    out->ms = (long)(now_ms() - start);
    snprintf(out->note, sizeof out->note, "%zu image%s", n_paths, n_paths == 1 ? "" : "s");
}

void tool_run(const char *name, const char *arguments, const tool_env *env, tool_outcome *out) {
    begin(out);
    if (!strcmp(name, "run_command")) {
        run_command_call(arguments, env, out);
        return;
    }
    if (!strcmp(name, "view_image")) {
        run_view_image_call(arguments, env, out);
        return;
    }
    tool_call c;
    const char *bad = to_call(name, arguments, &c);
    if (c.name) title_of(&c, out->title, sizeof out->title);
    char why[300];
    if (strcmp(name, "read_file") && strcmp(name, "search") && strcmp(name, "edit_file")) {
        snprintf(why, sizeof why, "unknown tool '%.60s'. The tools are read_file, search, view_image, edit_file and run_command", name);
        fail(out, why);
    } else if (bad) {
        fail(out, bad);
    } else if (!strcmp(name, "edit_file")) {
        run_edit(&c, env, out);
    } else {
        run_read(&c, env, out);
    }
    call_free(&c);
}
