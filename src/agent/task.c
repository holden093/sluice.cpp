// Task mode (task.h): the tool loop without a terminal, the approval policy and the run record.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "client.h"
#include "paths.h"
#include "task.h"
#include "term.h"
#include "toolrun.h"
#include "yyjson.h"

#define MAX_CALLS 64
#define MAX_ARGUMENT_BYTES (1 << 20)
#define RESULT_SHOWN 600  // bytes of a result in the transcript

static volatile sig_atomic_t interrupted;
static void on_signal(int sig) {
    (void)sig;
    interrupted = 1;
}

static long long now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

// ---- the two checks

static int inside(const char *path, const char *dir) {
    const size_t n = strlen(dir);
    return !strncmp(path, dir, n) && (!path[n] || path[n] == '/' || !strcmp(dir, "/"));
}

// The path as written, made absolute and with "." and ".." taken out, without looking at any link. 0, or -1 if it does not fit.
static int lexical_abs(const char *path, char *out, size_t n) {
    char whole[2 * PATH_MAX];
    if (path[0] == '/') {
        snprintf(whole, sizeof whole, "%s", path);
    } else {
        char cwd[PATH_MAX];
        if (!getcwd(cwd, sizeof cwd)) return -1;
        snprintf(whole, sizeof whole, "%s/%s", cwd, path);
    }
    size_t len = 0;
    out[0] = 0;
    for (char *save = NULL, *part = strtok_r(whole, "/", &save); part; part = strtok_r(NULL, "/", &save)) {
        if (!strcmp(part, ".") || !*part) continue;
        if (!strcmp(part, "..")) {
            while (len && out[len - 1] != '/') len--;
            if (len) len--;
            out[len] = 0;
            continue;
        }
        const size_t k = strlen(part);
        if (len + k + 2 > n) return -1;
        out[len++] = '/';
        memcpy(out + len, part, k);
        len += k;
        out[len] = 0;
    }
    if (!len) snprintf(out, n, "/");
    return 0;
}

int task_record_path_check(const char *record, const char *project, char *why, size_t n) {
    if (!record || !*record) return snprintf(why, n, "--record needs a file name"), -1;
    {
        char lex[2 * PATH_MAX], *proj_real = realpath(project, NULL);
        const int in = lexical_abs(record, lex, sizeof lex) || !proj_real || inside(lex, proj_real);
        free(proj_real);
        if (in) return snprintf(why, n, "the record %.300s is, as written, inside the project (or its place cannot be told): a link in the project could lead it out, and a command could then change what is behind the link", record), -1;
    }
    char dir[PATH_MAX], *slash;
    snprintf(dir, sizeof dir, "%s", record);
    slash = strrchr(dir, '/');
    const char *base = slash ? slash + 1 : record;
    if (slash == dir) dir[1] = 0;
    else if (slash) *slash = 0;
    else snprintf(dir, sizeof dir, ".");
    if (!*base || !strcmp(base, ".") || !strcmp(base, "..")) return snprintf(why, n, "%.300s is not a file name", record), -1;
    char *real = realpath(dir, NULL), *proj = realpath(project, NULL);
    if (!real || !proj) {
        snprintf(why, n, "the folder of the record, %.300s, cannot be used (it must exist)", dir);
        free(real);
        free(proj);
        return -1;
    }
    char full[2 * PATH_MAX];
    snprintf(full, sizeof full, "%s%s%s", real, strcmp(real, "/") ? "/" : "", base);
    int bad = 0;
    if (inside(full, proj) || inside(proj, full)) {
        snprintf(why, n, "the record %.300s would be inside the project: a command or the model could then change it", record);
        bad = 1;
    } else {
        struct stat st;
        if (!lstat(full, &st) && !S_ISREG(st.st_mode)) {
            snprintf(why, n, "%.300s exists and is not a regular file (a link, say)", record);
            bad = 1;
        }
    }
    free(real);
    free(proj);
    return bad ? -1 : 0;
}

int task_runner_copy_check(const char *project, char *why, size_t n) {
    char *proj = realpath(project, NULL);
    if (!proj) return snprintf(why, n, "the project folder cannot be resolved"), -1;
    int bad = 0;
    char path[PATH_MAX + 32];
    struct stat st;
    snprintf(path, sizeof path, "%s/.sluice-task-copy", proj);
    if (!strcmp(proj, "/")) {
        snprintf(why, n, "the project is the root folder: this is not a task's own copy");
        bad = 1;
    } else if (lstat(path, &st) || !S_ISREG(st.st_mode) || st.st_uid != geteuid() || st.st_size > 4096) {
        snprintf(why, n, "the unattended approval needs a task's own copy of a project: %.200s is missing, is a link, or is not yours", path);
        bad = 1;
    } else {
        char text[4200] = "", want[PATH_MAX + 64];
        FILE *f = fopen(path, "r");
        size_t got = f ? fread(text, 1, sizeof text - 1, f) : 0;
        if (f) fclose(f);
        text[got] = 0;
        snprintf(want, sizeof want, "sluice-task-copy 1\n%s\n", proj);
        if (strcmp(text, want)) {
            snprintf(why, n, "the unattended approval needs a task's own copy of a project: the marker does not name this folder (%.200s)", proj);
            bad = 1;
        }
    }
    if (!bad) {
        snprintf(path, sizeof path, "%s/.git", proj);
        if (!lstat(path, &st)) {
            snprintf(why, n, "the unattended approval needs a task's own copy of a project: this one has a .git, so it is a real project");
            bad = 1;
        }
    }
    const char *home = getenv("HOME");
    char *hr = !bad && home && *home ? realpath(home, NULL) : NULL;
    if (hr && inside(hr, proj)) {
        snprintf(why, n, "the unattended approval needs a task's own copy of a project: this folder holds your home folder");
        bad = 1;
    }
    free(hr);
    free(proj);
    return bad ? -1 : 0;
}

// ---- the record

typedef struct {
    int round;
    char *name, *command, *title;
    int ran, approved, exit_code;
    const char *status;
    long ms;
} rcall;

typedef struct {
    int round;
    char finish[24];
    long long prompt, completion, cached;
    long ms;
} rreq;

typedef struct {
    const task_config *c;
    long long start;
    rreq *req;
    size_t n_req;
    rcall *calls;
    size_t n_calls;
    char *reply;
    int ended, rounds;
    const char *reason;  // of the end
    int unattended;
    task_policy policy;
    int out_failed;
    int dirfd;            // the record's folder, opened when the run starts: a later change of a link cannot move the record
    char base[256];       // the record's file name
    int record_failed;
    int time_up;
    long long deadline;
    tool_grants grants;
} state;

static const char *policy_name(task_policy p) { return p == TASK_ALL ? "all" : p == TASK_EDITS ? "edits" : "never"; }

static yyjson_mut_val *clean(yyjson_mut_doc *d, const char *s) {
    char *safe = term_clean(s ? s : "", s ? strlen(s) : 0, 1, 0);
    yyjson_mut_val *v = yyjson_mut_strcpy(d, safe ? safe : "");
    free(safe);
    return v;
}

// The whole record, written again after every request and every call: a copy beside it, then a rename. 0, or -1.
static int write_record(const state *s) {
    if (!s->c->record_path) return 0;
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    yyjson_mut_val *root = yyjson_mut_obj(d);
    yyjson_mut_doc_set_root(d, root);
    yyjson_mut_obj_add_int(d, root, "version", 1);
    yyjson_mut_obj_add_val(d, root, "policy", yyjson_mut_str(d, policy_name(s->policy)));
    yyjson_mut_obj_add_bool(d, root, "unattended", s->unattended);
    yyjson_mut_obj_add_val(d, root, "model", clean(d, s->c->model));
    yyjson_mut_val *reqs = yyjson_mut_arr(d);
    for (size_t i = 0; i < s->n_req; i++) {
        const rreq *r = &s->req[i];
        yyjson_mut_val *o = yyjson_mut_obj(d);
        yyjson_mut_obj_add_int(d, o, "round", r->round);
        yyjson_mut_obj_add_val(d, o, "finish", clean(d, r->finish));
        yyjson_mut_obj_add_val(d, o, "prompt_tokens", r->prompt < 0 ? yyjson_mut_null(d) : yyjson_mut_sint(d, r->prompt));
        yyjson_mut_obj_add_val(d, o, "completion_tokens", r->completion < 0 ? yyjson_mut_null(d) : yyjson_mut_sint(d, r->completion));
        yyjson_mut_obj_add_val(d, o, "cached_tokens", r->cached < 0 ? yyjson_mut_null(d) : yyjson_mut_sint(d, r->cached));
        yyjson_mut_obj_add_int(d, o, "ms", r->ms);
        yyjson_mut_arr_add_val(reqs, o);
    }
    yyjson_mut_obj_add_val(d, root, "requests", reqs);
    yyjson_mut_val *calls = yyjson_mut_arr(d);
    for (size_t i = 0; i < s->n_calls; i++) {
        const rcall *c = &s->calls[i];
        yyjson_mut_val *o = yyjson_mut_obj(d);
        yyjson_mut_obj_add_int(d, o, "round", c->round);
        yyjson_mut_obj_add_val(d, o, "name", clean(d, c->name));
        yyjson_mut_obj_add_val(d, o, "command", clean(d, c->command));
        yyjson_mut_obj_add_bool(d, o, "ran", c->ran);
        yyjson_mut_obj_add_str(d, o, "status", c->status);
        yyjson_mut_obj_add_bool(d, o, "approved", c->approved);
        yyjson_mut_obj_add_int(d, o, "exit_code", c->exit_code);
        yyjson_mut_obj_add_int(d, o, "ms", c->ms);
        yyjson_mut_obj_add_val(d, o, "title", clean(d, c->title));
        yyjson_mut_arr_add_val(calls, o);
    }
    yyjson_mut_obj_add_val(d, root, "calls", calls);
    yyjson_mut_obj_add_val(d, root, "reply", clean(d, s->reply));
    if (s->ended) {
        yyjson_mut_val *e = yyjson_mut_obj(d);
        yyjson_mut_obj_add_str(d, e, "reason", s->reason);
        yyjson_mut_obj_add_int(d, e, "rounds", s->rounds);
        yyjson_mut_obj_add_int(d, e, "wall_ms", now_ms() - s->start);
        yyjson_mut_obj_add_val(d, root, "end", e);
    } else {
        yyjson_mut_obj_add_null(d, root, "end");
    }
    size_t len = 0;
    char *text = yyjson_mut_write(d, YYJSON_WRITE_PRETTY, &len);
    yyjson_mut_doc_free(d);
    if (!text) return -1;
    char tmp[300];
    snprintf(tmp, sizeof tmp, "%s.tmp", s->base);
    unlinkat(s->dirfd, tmp, 0);
    int rc = -1;
    const int fd = openat(s->dirfd, tmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd >= 0) {
        size_t done = 0;
        while (done < len) {
            const ssize_t w = write(fd, text + done, len - done);
            if (w <= 0) break;
            done += (size_t)w;
        }
        rc = done == len && !fsync(fd) ? 0 : -1;
        close(fd);
        if (rc == 0 && renameat(s->dirfd, tmp, s->dirfd, s->base)) rc = -1;
        if (rc) unlinkat(s->dirfd, tmp, 0);
    }
    free(text);
    return rc;
}

// ---- the transcript

static void put(state *s, const char *text, size_t n) {
    if (s->out_failed || !n) return;
    if (fwrite(text, 1, n, stdout) != n || fflush(stdout)) s->out_failed = 1;
}

static void put_clean(state *s, const char *text, size_t n, int multiline) {
    char *safe = term_clean(text, n, multiline, 0);
    if (safe) put(s, safe, strlen(safe));
    free(safe);
}

static void put_line(state *s, const char *text) {
    put(s, text, strlen(text));
    put(s, "\n", 1);
}

// ---- what the reply holds

typedef struct {
    char *name, *arguments, *id;
    size_t len;
} acall;

typedef struct {
    state *s;
    char *content, *reasoning;
    size_t content_len, reasoning_len;
    acall calls[MAX_CALLS];
    const char *over;
} reply;

static void append(char **p, size_t *n, const char *text, size_t len) {
    char *grown = realloc(*p, *n + len + 1);
    if (!grown) return;
    *p = grown;
    memcpy(grown + *n, text, len);
    *n += len;
    grown[*n] = 0;
}

static void on_reasoning(void *user, const char *text, size_t len) {
    reply *r = user;
    append(&r->reasoning, &r->reasoning_len, text, len);
}

static void on_content(void *user, const char *text, size_t len) {
    reply *r = user;
    append(&r->content, &r->content_len, text, len);
}

static void on_tool_call(void *user, int index, const char *id, const char *name, const char *arguments) {
    reply *r = user;
    if (r->over) return;
    if (index < 0 || index >= MAX_CALLS) {
        r->over = "the reply has more than 64 tool calls (or a call without a usable number)";
        return;
    }
    acall *c = &r->calls[index];
    if (name && !c->name && !(c->name = strdup(name))) r->over = "out of memory for a tool call";
    if (id && *id && !c->id) c->id = strdup(id);
    const size_t n = strlen(arguments);
    if (!n) return;
    if (n > MAX_ARGUMENT_BYTES - c->len) {
        r->over = "a tool call's arguments are longer than 1 MiB";
        return;
    }
    char *grown = realloc(c->arguments, c->len + n + 1);
    if (!grown) {
        r->over = "out of memory for a tool call's arguments";
        return;
    }
    c->arguments = grown;
    memcpy(c->arguments + c->len, arguments, n + 1);
    c->len += n;
}

static int task_stop(void *user) {
    state *s = user;
    if (s->deadline && now_ms() >= s->deadline) s->time_up = 1;
    return interrupted || s->time_up || s->out_failed;
}

static int reply_stop(void *user) { return task_stop(((reply *)user)->s); }

// ---- the policy

static tool_answer task_ask(void *user, const tool_question *q, char *reason, size_t n) {
    const state *s = user;
    int yes = 0;
    const char *what = "this";
    switch (q->kind) {
        case QUESTION_EDIT:
            yes = s->policy >= TASK_EDITS && !q->hidden;
            what = q->hidden ? "an edit of a hidden file (never approved without a person)" : "an edit";
            break;
        case QUESTION_COMMAND:
            yes = s->policy >= TASK_ALL;
            what = "a command outside the allowlist";
            break;
        case QUESTION_READ:
            what = q->hidden ? "reading a hidden folder (never approved without a person)"
                             : "reading a path outside the project (never approved without a person)";
            break;
        case QUESTION_SYSTEM:
            what = "access to the user's or the system's services (never approved without a person)";
            break;
    }
    if (!yes) snprintf(reason, n, "this is an unattended task run (approval: %s) and it does not approve %s", policy_name(s->policy), what);
    return yes ? ANSWER_YES : ANSWER_NO;
}

static void task_running(void *user, const char *line) {
    (void)user, (void)line;
}

// ---- the loop

static void free_reply(reply *r) {
    free(r->content);
    free(r->reasoning);
    for (int i = 0; i < MAX_CALLS; i++) {
        free(r->calls[i].name);
        free(r->calls[i].arguments);
        free(r->calls[i].id);
    }
}

static void message_free(chat_message *m) {
    free(m->content);
    free(m->reasoning);
    free(m->tool_call_id);
    for (size_t i = 0; i < m->n_images; i++) chat_image_free(&m->images[i]);
    free(m->images);
    for (size_t i = 0; i < m->n_calls; i++) {
        free(m->calls[i].id);
        free(m->calls[i].name);
        free(m->calls[i].arguments);
    }
    free(m->calls);
}

static int add_call(state *s, const rcall *c) {
    rcall *grown = realloc(s->calls, (s->n_calls + 1) * sizeof *grown);
    if (!grown) return -1;
    s->calls = grown;
    s->calls[s->n_calls++] = *c;
    return 0;
}

static int add_request(state *s, const rreq *r) {
    rreq *grown = realloc(s->req, (s->n_req + 1) * sizeof *grown);
    if (!grown) return -1;
    s->req = grown;
    s->req[s->n_req++] = *r;
    return 0;
}

static void finish(state *s, const char *reason) {
    s->ended = 1;
    s->reason = reason;
    if (write_record(s)) {
        s->record_failed = 1;
        fprintf(stderr, "sluice-agent: the run record could not be written to %s\n", s->c->record_path);
    }
}

static void complain(const char *message) {
    char *safe = term_clean(message, strlen(message), 0, 0);
    fprintf(stderr, "sluice-agent: %s\n", safe ? safe : "");
    free(safe);
}

// One call: run, refuse or skip it; keep the result as a message and the call in the record. 0, or -1 without memory.
static int one_call(state *s, const acall *a, int round, const char *id, const char *refuse, tool_env *env, chat_message **talk, size_t *n_talk,
                    size_t *cap_talk) {
    tool_outcome o;
    const char *name = a->name && *a->name ? a->name : "unnamed";
    const char *arguments = a->arguments ? a->arguments : "";
    if (refuse)
        tool_skip(name, arguments, refuse, &o);
    else
        tool_run(name, arguments, env, &o);
    rcall rc = {.round = round, .name = strdup(name), .command = strdup(o.command ? o.command : ""), .title = strdup(o.title), .ms = o.ms, .exit_code = -1};
    const int is_command = !strcmp(name, "run_command");
    rc.ran = is_command ? o.ran : !strcmp(name, "edit_file") ? o.wrote : !o.failed;
    rc.approved = is_command ? o.approved : !strcmp(name, "edit_file") ? o.wrote : 0;
    if (is_command && o.ran) rc.exit_code = o.exit_code;
    rc.status = o.elevated ? "shown" : rc.ran ? "ran" : refuse ? "skipped" : o.result && strstr(o.result, "the user rejected") ? "refused" : "failed";
    char shown[40];
    snprintf(shown, sizeof shown, "[%s", rc.status);
    put(s, shown, strlen(shown));
    put(s, "] ", 2);
    put_clean(s, o.result ? o.result : "", o.result ? strlen(o.result) < RESULT_SHOWN ? strlen(o.result) : RESULT_SHOWN : 0, 1);
    put(s, "\n", 1);
    if (!rc.name || !rc.command || !rc.title || add_call(s, &rc)) {
        tool_outcome_free(&o);
        return -1;
    }
    if (*n_talk == *cap_talk) {
        chat_message *grown = realloc(*talk, (*cap_talk * 2 + 8) * sizeof **talk);
        if (!grown) {
            tool_outcome_free(&o);
            return -1;
        }
        *talk = grown;
        *cap_talk = *cap_talk * 2 + 8;
    }
    chat_message *m = &(*talk)[(*n_talk)++];
    *m = (chat_message){.role = "tool", .content = strdup(o.result ? o.result : "error: no result"), .tool_call_id = strdup(id)};
    if (o.n_images && o.images) {
        m->images = o.images;
        m->n_images = o.n_images;
        o.images = NULL;
        o.n_images = 0;
    }
    tool_outcome_free(&o);
    write_record(s);
    return m->content && m->tool_call_id ? 0 : -1;
}

int task_run(const task_config *c) {
    state s = {.c = c, .start = now_ms(), .policy = c->policy, .unattended = c->policy != TASK_NEVER, .reply = strdup("")};
    if (c->time_limit_s > 0) s.deadline = s.start + (long long)c->time_limit_s * 1000;
    struct sigaction sa = {.sa_handler = on_signal};
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    s.dirfd = -1;
    if (c->record_path) {  // the folder once, here; the name is the last part of the path
        char dir[PATH_MAX], *slash;
        snprintf(dir, sizeof dir, "%s", c->record_path);
        slash = strrchr(dir, '/');
        const char *base = slash ? slash + 1 : c->record_path;
        if (slash == dir) dir[1] = 0;
        else if (slash) *slash = 0;
        else snprintf(dir, sizeof dir, ".");
        char *real = realpath(dir, NULL);
        s.dirfd = real ? open(real, O_RDONLY | O_DIRECTORY | O_CLOEXEC) : -1;
        free(real);
        if (s.dirfd < 0 || strlen(base) >= sizeof s.base - 8) {
            fprintf(stderr, "sluice-agent: the folder of the record cannot be opened: %s\n", c->record_path);
            return 2;
        }
        snprintf(s.base, sizeof s.base, "%s", base);
    }
    char line[400];
    snprintf(line, sizeof line, "sluice-agent: task mode, approval: %s", policy_name(c->policy));
    put_line(&s, line);
    fprintf(stderr, "%s\n", line);
    if (s.unattended) {
        snprintf(line, sizeof line, "UNATTENDED: %s are approved without a person (evaluation runner, this task's own copy only)",
                 c->policy == TASK_ALL ? "edits and commands outside the allowlist" : "edits");
        put_line(&s, line);
        fprintf(stderr, "sluice-agent: %s\n", line);
    }
    put_line(&s, "== task ==");
    put_clean(&s, c->task, strlen(c->task), 1);
    put_line(&s, "\n== run ==");

    char err[700] = "";
    edit_session *edits = edit_session_open(agent_project(), err, sizeof err);
    if (!edits) fprintf(stderr, "sluice-agent: files cannot be changed in this run: %s\n", err);
    char *tools = agent_tools_json();
    chat_message *talk = calloc(8, sizeof *talk);
    size_t n_talk = 0, cap_talk = 8;
    int exit_code = 1;
    const char *reason = "error";
    if (!tools || !talk) {
        complain("memory is short");
        goto done;
    }
    talk[n_talk++] = (chat_message){.role = "user", .content = strdup(c->task)};
    write_record(&s);
    for (int round = 0;; round++) {
        char *body = agent_chat_json(c->st, c->model, c->system, talk, n_talk, tools, c->max_tokens);
        if (!body) {
            complain("the task or the model name is not valid UTF-8, or memory is short");
            break;
        }
        reply r = {.s = &s};
        const agent_handlers h = {.user = &r, .reasoning = on_reasoning, .content = on_content, .tool_call = on_tool_call, .stop = reply_stop};
        agent_result res;
        const long long t0 = now_ms();
        agent_chat(c->ep, c->api_key, body, strlen(body), c->timeout_s, &h, &res);
        free(body);
        s.rounds = round + 1;
        rreq rq = {.round = round + 1, .prompt = res.prompt_tokens, .completion = res.completion_tokens, .cached = res.cached_tokens, .ms = (long)(now_ms() - t0)};
        snprintf(rq.finish, sizeof rq.finish, "%s", res.status == AG_OK ? res.finish : "");
        add_request(&s, &rq);
        free(s.reply);
        s.reply = strdup(r.content ? r.content : "");
        if (r.content) {
            put_clean(&s, r.content, r.content_len, 1);
            put(&s, "\n", 1);
        }
        if (res.status != AG_OK || r.over) {
            if (res.status == AG_CANCELLED && s.time_up) {
                reason = "time limit";
                exit_code = TASK_EXIT_TIME;
            } else if (res.status == AG_CANCELLED) {
                reason = "cancel";
                exit_code = 130;
                complain("cancelled");
            } else {
                complain(r.over ? r.over : res.error);
                exit_code = r.over || res.status == AG_SERVER ? 1 : 3;
            }
            free_reply(&r);
            break;
        }
        int asks = 0;
        for (int i = 0; i < MAX_CALLS; i++) asks |= r.calls[i].name || r.calls[i].arguments || r.calls[i].id;
        if (asks && (!strcmp(res.finish, "tool_calls") || !strcmp(res.finish, "stop"))) {
            const int last = round >= c->tool_rounds;
            // the reply with its calls is part of the conversation
            int n = 0;
            for (int i = 0; i < MAX_CALLS; i++) n += r.calls[i].name || r.calls[i].arguments || r.calls[i].id;
            chat_call *calls = calloc((size_t)n, sizeof *calls);
            if (n_talk == cap_talk) {
                chat_message *grown = realloc(talk, (cap_talk * 2 + 8) * sizeof *talk);
                if (grown) talk = grown, cap_talk = cap_talk * 2 + 8;
            }
            if (!calls || n_talk == cap_talk) {
                free(calls);
                complain("memory is short");
                free_reply(&r);
                break;
            }
            talk[n_talk++] = (chat_message){.role = "assistant", .content = strdup(r.content ? r.content : ""), .reasoning = r.reasoning ? strdup(r.reasoning) : NULL,
                                            .calls = calls, .n_calls = (size_t)n};
            for (int i = 0, k = 0; i < MAX_CALLS; i++) {
                if (!r.calls[i].name && !r.calls[i].arguments && !r.calls[i].id) continue;
                char id[48];
                snprintf(id, sizeof id, "call_%d_%d", round, i);
                calls[k].id = strdup(r.calls[i].id ? r.calls[i].id : id);
                calls[k].name = strdup(r.calls[i].name && *r.calls[i].name ? r.calls[i].name : "unnamed");
                calls[k].arguments = strdup(r.calls[i].arguments ? r.calls[i].arguments : "");
                k++;
            }
            tool_env env = {.stop = task_stop, .ask = task_ask, .edits = edits, .grants = &s.grants, .allow = c->allow, .command_seconds = c->command_seconds,
                            .running = task_running, .user = &s};
            char limit[200] = "";
            if (last) snprintf(limit, sizeof limit, "not run: the limit of %d tool rounds is reached", c->tool_rounds);
            int broke = 0;
            for (int k = 0; k < n && !broke; k++) {
                const chat_call *call = &calls[k];
                snprintf(line, sizeof line, "[tool call: %.60s]", call->name);
                put_clean(&s, line, strlen(line), 0);
                put(&s, " ", 1);
                put_clean(&s, call->arguments, strlen(call->arguments) < 300 ? strlen(call->arguments) : 300, 0);
                put(&s, "\n", 1);
                const acall as = {.name = call->name, .arguments = call->arguments};
                if (task_stop(&s)) {
                    broke = 1;
                    break;
                }
                if (one_call(&s, &as, round + 1, call->id, *limit ? limit : NULL, &env, &talk, &n_talk, &cap_talk)) {
                    complain("memory is short");
                    broke = 2;
                }
            }
            free_reply(&r);
            if (broke == 2) break;
            if (task_stop(&s)) {
                if (s.time_up) reason = "time limit", exit_code = TASK_EXIT_TIME;
                else reason = "cancel", exit_code = 130, complain("cancelled");
                break;
            }
            if (last) {
                reason = "round limit";
                exit_code = TASK_EXIT_ROUNDS;
                complain("stopped at the limit of tool rounds");
                break;
            }
            continue;
        }
        if (!strcmp(res.finish, "length") || !strcmp(res.finish, "cancelled")) {
            complain(*res.finish == 'l' ? "the reply was cut at the token limit" : "the server cancelled the reply");
            reason = "cut";
            exit_code = 4;
        } else {
            reason = "stop";
            exit_code = 0;
        }
        free_reply(&r);
        break;
    }
done:
    if (s.out_failed) exit_code = 1, reason = "error";
    snprintf(line, sizeof line, "== end: %s ==", reason);
    put_line(&s, line);
    finish(&s, reason);
    if (s.record_failed && !exit_code) exit_code = 1;  // a run whose record is not where it was asked is not a good run
    if (s.dirfd >= 0) close(s.dirfd);
    for (size_t i = 0; i < n_talk; i++) message_free(&talk[i]);
    free(talk);
    free(tools);
    if (edits) edit_session_close(edits);
    for (size_t i = 0; i < s.n_calls; i++) {
        free(s.calls[i].name);
        free(s.calls[i].command);
        free(s.calls[i].title);
    }
    free(s.calls);
    free(s.req);
    free(s.reply);
    for (size_t i = 0; i < s.grants.n; i++) free(s.grants.g[i].folder);
    return exit_code;
}
