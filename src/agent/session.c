// Sessions: one file of JSON lines for each conversation (docs/dev/agent.md, "Sessions and input history").
#include "session.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAX_FILE_BYTES (64u << 20)  // of a session that is read
#define MAX_LISTED 100              // sessions of a project that /sessions shows
#define MAX_EXAMINED 400            // files looked at to find them
#define FIRST_CUT 70                // bytes of the first prompt in the list

struct session {
    int fd;
    int failed;
    char id[SESSION_ID_MAX];
};

static int fail(char *err, size_t errn, const char *what, const char *why) {
    snprintf(err, errn, "%.300s: %s", what, why);
    return -1;
}

int agent_state_dir(char *out, size_t n, char *err, size_t errn) {
    const char *xdg = getenv("XDG_STATE_HOME"), *home = getenv("HOME");
    int len;
    if (xdg && *xdg == '/')
        len = snprintf(out, n, "%s/sluice/agent", xdg);
    else if (home && *home == '/')
        len = snprintf(out, n, "%s/.local/state/sluice/agent", home);
    else
        return snprintf(err, errn, "no place for the state folder: set XDG_STATE_HOME or HOME"), -1;
    if (len < 0 || (size_t)len >= n) return snprintf(err, errn, "the state folder's name is too long"), -1;
    return 0;
}

// the real path of the part of path that exists, with the rest added as it is
static int resolve_loose(const char *path, char *out, size_t n) {
    char copy[PATH_MAX], tail[PATH_MAX] = "";
    if (snprintf(copy, sizeof copy, "%s", path) >= (int)sizeof copy) return -1;
    for (;;) {
        char *real = realpath(copy, NULL);
        if (real) {
            const int len = snprintf(out, n, "%s%s", real, tail);
            free(real);
            return len < 0 || (size_t)len >= n ? -1 : 0;
        }
        char *slash = strrchr(copy, '/');
        if (errno != ENOENT || !slash || slash == copy) return -1;
        char moved[PATH_MAX];
        if (snprintf(moved, sizeof moved, "%s%s", slash, tail) >= (int)sizeof moved) return -1;
        memcpy(tail, moved, strlen(moved) + 1);
        *slash = 0;
    }
}

// "a" is "b" or lies inside it
static int within(const char *a, const char *b) {
    const size_t n = strlen(b);
    return !strncmp(a, b, n) && (!a[n] || a[n] == '/' || !strcmp(b, "/"));
}

// A folder of ours, 0700, made with the folders above it that are missing. Not inside the project, and no link.
static int private_dir(const char *path, char *err, size_t errn) {
    char part[PATH_MAX];
    snprintf(part, sizeof part, "%s", path);
    for (char *p = part + 1; (p = strchr(p, '/')); *p++ = '/') {
        *p = 0;
        if (mkdir(part, 0700) && errno != EEXIST) return fail(err, errn, part, strerror(errno));
    }
    if (mkdir(part, 0700) && errno != EEXIST) return fail(err, errn, part, strerror(errno));
    struct stat st;
    if (lstat(part, &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid())
        return fail(err, errn, part, "it is not a folder of yours");
    if ((st.st_mode & 0777) != 0700 && chmod(part, 0700)) return fail(err, errn, part, strerror(errno));
    return 0;
}

int agent_state_subdir(const char *name, const char *project, char *out, size_t n, char *err, size_t errn) {
    char base[PATH_MAX], where[PATH_MAX], real[PATH_MAX], proj[PATH_MAX];
    if (agent_state_dir(base, sizeof base, err, errn)) return -1;
    if (snprintf(where, sizeof where, "%s/%s", base, name) >= (int)sizeof where) return snprintf(err, errn, "the state folder's name is too long"), -1;
    // the project's own folder is no place for what the user approved to be read
    if (resolve_loose(where, real, sizeof real) || !realpath(project, proj))
        return fail(err, errn, where, "cannot find where it is");
    if (within(real, proj)) return fail(err, errn, where, "the state folder is inside the project, where the model could read it");
    if (within(proj, real)) return fail(err, errn, where, "the project is inside the state folder");
    if (private_dir(base, err, errn) || private_dir(where, err, errn)) return -1;
    if (snprintf(out, n, "%s", where) >= (int)n) return snprintf(err, errn, "the state folder's name is too long"), -1;
    return 0;
}

static int id_ok(const char *id) {
    const size_t n = strlen(id);
    if (!n || n >= SESSION_ID_MAX || id[0] == '.') return 0;
    for (size_t i = 0; i < n; i++)
        if (!isalnum((unsigned char)id[i]) && !strchr("._-", id[i])) return 0;
    return 1;
}

static char *read_all(int fd, size_t *len) {
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || (unsigned long long)st.st_size > MAX_FILE_BYTES) return NULL;
    char *text = malloc((size_t)st.st_size + 1);
    size_t got = 0;
    while (text && got < (size_t)st.st_size) {
        const ssize_t k = read(fd, text + got, (size_t)st.st_size - got);
        if (k <= 0) break;
        got += (size_t)k;
    }
    if (!text) return NULL;
    text[got] = 0;
    *len = got;
    return text;
}

// The text of a session's file (malloc'd), checked to be of this project. NULL with err.
static char *load(const char *id, const char *project, size_t *len, char *err, size_t errn) {
    char dir[PATH_MAX], path[PATH_MAX + 80];
    if (!id_ok(id)) return snprintf(err, errn, "no session named %.80s", id), NULL;
    if (agent_state_dir(dir, sizeof dir, err, errn)) return NULL;
    snprintf(path, sizeof path, "%s/sessions/%s.jsonl", dir, id);
    const int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return snprintf(err, errn, "no session named %.80s (%s)", id, strerror(errno)), NULL;
    char *text = read_all(fd, len);
    close(fd);
    if (!text) return snprintf(err, errn, "cannot read the session %.80s", id), NULL;
    // its first line says whose it is
    const char *nl = memchr(text, '\n', *len);
    yyjson_doc *d = yyjson_read(text, nl ? (size_t)(nl - text) : *len, 0);
    const char *owner = yyjson_get_str(yyjson_obj_get(yyjson_doc_get_root(d), "project"));
    const int mine = owner && !strcmp(owner, project);
    yyjson_doc_free(d);
    if (!mine) {
        snprintf(err, errn, "the session %.80s belongs to another project", id);
        free(text);
        return NULL;
    }
    return text;
}

session *session_new(const char *project, const char *model, const char *prompt, char *err, size_t errn) {
    char dir[PATH_MAX];
    if (agent_state_subdir("sessions", project, dir, sizeof dir, err, errn)) return NULL;
    session *s = calloc(1, sizeof *s);
    if (!s) return snprintf(err, errn, "memory is short"), NULL;
    const time_t now = time(NULL);
    struct tm tm;
    char stamp[24] = "00000000-000000";
    if (localtime_r(&now, &tm)) strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", &tm);
    s->fd = -1;
    for (unsigned attempt = 0; attempt < 8 && s->fd < 0; attempt++) {
        char path[PATH_MAX + 80];
        snprintf(s->id, sizeof s->id, "%s-%04x", stamp, (unsigned)(getpid() + attempt * 977) & 0xffff);
        snprintf(path, sizeof path, "%s/%s.jsonl", dir, s->id);
        s->fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_APPEND | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (s->fd < 0 && errno != EEXIST) {
            fail(err, errn, path, strerror(errno));
            free(s);
            return NULL;
        }
    }
    if (s->fd < 0) {
        free(s);
        return snprintf(err, errn, "cannot make a name for the session"), NULL;
    }
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    yyjson_mut_val *o = d ? yyjson_mut_obj(d) : NULL;
    char *line = NULL;
    if (o) {
        yyjson_mut_doc_set_root(d, o);
        yyjson_mut_obj_add_str(d, o, "t", "start");
        yyjson_mut_obj_add_int(d, o, "v", 1);
        yyjson_mut_obj_add_sint(d, o, "time", (long long)now);
        yyjson_mut_obj_add_str(d, o, "project", project);
        yyjson_mut_obj_add_str(d, o, "model", model ? model : "");
        yyjson_mut_obj_add_str(d, o, "prompt", prompt ? prompt : "");
        line = yyjson_mut_write(d, 0, NULL);
    }
    yyjson_mut_doc_free(d);
    if (!line || session_log(s, line)) {
        snprintf(err, errn, "cannot write the first line of the session");
        free(line);
        close(s->fd);
        free(s);
        return NULL;
    }
    free(line);
    return s;
}

session *session_reopen(const char *id, const char *project, char *err, size_t errn) {
    size_t len;
    char *text = load(id, project, &len, err, errn);
    if (!text) return NULL;
    const int ends_cleanly = !len || text[len - 1] == '\n';
    free(text);
    char dir[PATH_MAX], path[PATH_MAX + 80];
    if (agent_state_subdir("sessions", project, dir, sizeof dir, err, errn)) return NULL;
    snprintf(path, sizeof path, "%s/%s.jsonl", dir, id);
    session *s = calloc(1, sizeof *s);
    if (!s) return snprintf(err, errn, "memory is short"), NULL;
    snprintf(s->id, sizeof s->id, "%s", id);
    s->fd = open(path, O_WRONLY | O_APPEND | O_CLOEXEC | O_NOFOLLOW);
    if (s->fd < 0) {
        fail(err, errn, path, strerror(errno));
        free(s);
        return NULL;
    }
    if (fchmod(s->fd, 0600) || (!ends_cleanly && write(s->fd, "\n", 1) != 1)) {  // a cut line is not to be glued to the next
        fail(err, errn, path, strerror(errno));
        close(s->fd);
        free(s);
        return NULL;
    }
    return s;
}

int session_log(session *s, const char *json) {
    if (!s || s->failed) return -1;
    const size_t n = strlen(json);
    char *line = malloc(n + 1);
    if (!line) return -1;
    memcpy(line, json, n);
    line[n] = '\n';
    const ssize_t k = write(s->fd, line, n + 1);  // one call: a crash leaves whole lines and at most a cut last one
    free(line);
    if (k != (ssize_t)(n + 1)) {
        s->failed = 1;
        return -1;
    }
    return 0;
}

int session_log_message(session *s, const chat_message *m) {
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    if (!d) return -1;
    yyjson_mut_val *o = yyjson_mut_obj(d);
    yyjson_mut_doc_set_root(d, o);
    yyjson_mut_obj_add_str(d, o, "t", "msg");
    yyjson_mut_obj_add_str(d, o, "role", m->role);
    yyjson_mut_obj_add_str(d, o, "content", m->content ? m->content : "");
    if (m->n_images && m->images) {
        yyjson_mut_val *imgs = yyjson_mut_obj_add_arr(d, o, "images");
        for (size_t k = 0; k < m->n_images; k++)
            yyjson_mut_arr_add_str(d, imgs, m->images[k].label ? m->images[k].label : "image");
    }
    if (m->reasoning) yyjson_mut_obj_add_str(d, o, "reasoning", m->reasoning);
    if (m->tool_call_id) yyjson_mut_obj_add_str(d, o, "tool_call_id", m->tool_call_id);
    if (m->n_calls) {
        yyjson_mut_val *calls = yyjson_mut_obj_add_arr(d, o, "tool_calls");
        for (size_t i = 0; i < m->n_calls; i++) {
            yyjson_mut_val *c = yyjson_mut_arr_add_obj(d, calls);
            yyjson_mut_obj_add_str(d, c, "id", m->calls[i].id);
            yyjson_mut_obj_add_str(d, c, "name", m->calls[i].name);
            yyjson_mut_obj_add_str(d, c, "arguments", m->calls[i].arguments);
        }
    }
    char *line = yyjson_mut_write(d, 0, NULL);  // fails on text that is not UTF-8
    yyjson_mut_doc_free(d);
    if (!line) return -1;
    const int rc = session_log(s, line);
    free(line);
    return rc;
}

const char *session_id(const session *s) { return s->id; }

void session_close(session *s) {
    if (!s) return;
    if (s->fd >= 0) close(s->fd);
    free(s);
}

static int skipped_lines;

int session_replay_skipped(void) { return skipped_lines; }

int session_replay(const char *id, const char *project, void (*fn)(void *, yyjson_val *), void *user, char *err, size_t errn) {
    size_t len;
    char *text = load(id, project, &len, err, errn);
    if (!text) return -1;
    int count = 0;
    skipped_lines = 0;
    for (size_t at = 0; at < len;) {
        const char *nl = memchr(text + at, '\n', len - at);
        const size_t n = nl ? (size_t)(nl - (text + at)) : len - at;
        yyjson_doc *d = n ? yyjson_read(text + at, n, 0) : NULL;
        yyjson_val *root = yyjson_doc_get_root(d);
        if (yyjson_is_obj(root) && yyjson_get_str(yyjson_obj_get(root, "t"))) {
            fn(user, root);
            count++;
        } else if (n) {
            skipped_lines++;  // no event: a crash can cut the last line
        }
        yyjson_doc_free(d);
        at += n + 1;
    }
    free(text);
    return count;
}

// ---- the list

static int newest_first(const void *a, const void *b) { return strcmp(*(char *const *)b, *(char *const *)a); }

static int oldest_first(const void *a, const void *b) { return strcmp(((const session_info *)a)->id, ((const session_info *)b)->id); }

// the first line of a prompt, cut
static char *cut_line(const char *text) {
    size_t n = strcspn(text, "\n"), cut = n > FIRST_CUT;
    if (n > FIRST_CUT) {
        n = FIRST_CUT;
        while (n && ((unsigned char)text[n] & 0xc0) == 0x80) n--;
    }
    char *out = malloc(n + 4);
    if (out) snprintf(out, n + 4, "%.*s%s", (int)n, text, cut ? "..." : "");
    return out;
}

int session_list(const char *project, session_info **out, size_t *n) {
    *out = NULL;
    *n = 0;
    char base[PATH_MAX], dir[PATH_MAX + 16], err[200];
    if (agent_state_dir(base, sizeof base, err, sizeof err)) return -1;
    snprintf(dir, sizeof dir, "%s/sessions", base);
    DIR *d = opendir(dir);
    if (!d) return errno == ENOENT ? 0 : -1;
    char **names = NULL;
    size_t count = 0;
    struct dirent *e;
    while ((e = readdir(d))) {
        const size_t k = strlen(e->d_name);
        if (k < 7 || strcmp(e->d_name + k - 6, ".jsonl") || k - 6 >= SESSION_ID_MAX) continue;
        char **grown = realloc(names, (count + 1) * sizeof *names);
        if (!grown) break;
        names = grown;
        if ((names[count] = strndup(e->d_name, k - 6))) count++;
    }
    closedir(d);
    if (count) qsort(names, count, sizeof *names, newest_first);
    session_info *v = NULL;
    size_t have = 0;
    for (size_t i = 0; i < count && i < MAX_EXAMINED && have < MAX_LISTED; i++) {
        size_t len;
        char *text = id_ok(names[i]) ? load(names[i], project, &len, err, sizeof err) : NULL;
        if (!text) continue;
        session_info info = {.when = 0, .turns = 0};
        snprintf(info.id, sizeof info.id, "%s", names[i]);
        for (size_t at = 0; at < len;) {
            const char *nl = memchr(text + at, '\n', len - at);
            const size_t m = nl ? (size_t)(nl - (text + at)) : len - at;
            yyjson_doc *doc = m ? yyjson_read(text + at, m, 0) : NULL;
            yyjson_val *root = yyjson_doc_get_root(doc);
            const char *t = yyjson_get_str(yyjson_obj_get(root, "t"));
            if (t && !strcmp(t, "start")) {
                info.when = (time_t)yyjson_get_sint(yyjson_obj_get(root, "time"));
                const char *model = yyjson_get_str(yyjson_obj_get(root, "model"));
                snprintf(info.model, sizeof info.model, "%s", model ? model : "");
            } else if (t && !strcmp(t, "msg") && yyjson_equals_str(yyjson_obj_get(root, "role"), "user")) {
                const char *content = yyjson_get_str(yyjson_obj_get(root, "content"));
                if (content && strncmp(content, "[sluice-agent]", 14)) {  // the notes of the program are not prompts
                    if (!info.turns++) info.first = cut_line(content);
                }
            }
            yyjson_doc_free(doc);
            at += m + 1;
        }
        free(text);
        session_info *grown = realloc(v, (have + 1) * sizeof *v);
        if (!grown) {
            free(info.first);
            break;
        }
        v = grown;
        v[have++] = info;
    }
    for (size_t i = 0; i < count; i++) free(names[i]);
    free(names);
    if (have) qsort(v, have, sizeof *v, oldest_first);
    *out = v;
    *n = have;
    return 0;
}

void session_list_free(session_info *v, size_t n) {
    for (size_t i = 0; i < n; i++) free(v[i].first);
    free(v);
}

int session_latest(const char *project, char *id, size_t n, char *err, size_t errn) {
    session_info *v;
    size_t count;
    if (session_list(project, &v, &count)) return snprintf(err, errn, "cannot read the folder of the sessions"), -1;
    if (!count) {
        session_list_free(v, count);
        return snprintf(err, errn, "no session of this project to resume"), -1;
    }
    snprintf(id, n, "%s", v[count - 1].id);
    session_list_free(v, count);
    return 0;
}
