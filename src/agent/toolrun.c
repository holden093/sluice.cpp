#include "toolrun.h"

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
#include "tools.h"
#include "yyjson.h"

#define MAX_OUTPUT (256u << 10)  // of a child; the read tools cut at 32 KiB themselves

static const char declared_only[] =
    "{\"type\":\"function\",\"function\":{\"name\":\"edit_file\",\"description\":\"Replace a text that occurs exactly once "
    "in a file of the project, or create a new file with old_string empty. The user sees the change and must approve it.\","
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"old_string\":{\"type\":\"string\"},"
    "\"new_string\":{\"type\":\"string\"},\"why\":{\"type\":\"string\",\"description\":\"The reason for the change, in plain "
    "English, for the user.\"}},\"required\":[\"path\",\"old_string\",\"new_string\"]}}},"
    "{\"type\":\"function\",\"function\":{\"name\":\"run_command\",\"description\":\"Run a command in the project folder.\","
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}}}";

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
    const char *path = tool_arg(c, "path"), *text = tool_arg(c, "text"), *command = tool_arg(c, "command");
    if (!strcmp(c->name, "read_file"))
        snprintf(out, n, "Read%s%.250s", path ? " " : "", path ? path : "");
    else if (!strcmp(c->name, "search"))
        snprintf(out, n, "Search \"%.150s\"%s%.80s", text ? text : "", path ? " in " : "", path ? path : "");
    else if (!strcmp(c->name, "edit_file"))
        snprintf(out, n, "Edit%s%.250s", path ? " " : "", path ? path : "");
    else
        snprintf(out, n, "%.60s%s%.200s", c->name, path || command ? " " : "", path ? path : command ? command : "");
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
    out->result = out->details = NULL;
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
        const size_t n = strlen(g->g[i].folder);
        if (!strncmp(rel, g->g[i].folder, n) && (!rel[n] || rel[n] == '/')) return 1;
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
        fail(out, result + 7);
    } else {
        out->ms = (long)(now_ms() - start);
        out->result = as_text(result, strlen(result));
        describe(c, result, out);
    }
    free(result);
}

void tool_run(const char *name, const char *arguments, const tool_env *env, tool_outcome *out) {
    begin(out);
    tool_call c;
    const char *bad = to_call(name, arguments, &c);
    if (c.name) title_of(&c, out->title, sizeof out->title);
    char why[300];
    if (!strcmp(name, "run_command")) {
        fail(out, "run_command is not available yet in this version of sluice-agent; nothing was done");
    } else if (strcmp(name, "read_file") && strcmp(name, "search") && strcmp(name, "edit_file")) {
        snprintf(why, sizeof why, "unknown tool '%.60s'. The tools are read_file, search, edit_file and run_command", name);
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
