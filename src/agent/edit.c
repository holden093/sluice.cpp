#define _GNU_SOURCE
#include "edit.h"

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "diff.h"
#include "paths.h"
#include "yyjson.h"

typedef struct {
    edit_change pub;
    char *path;
    unsigned number;  // of its snapshots
} record;

struct edit_session {
    char state[PATH_MAX];  // .../sluice-agent
    char dir[PATH_MAX];    // of this session, "" before the first write
    int dirfd;
    record *list;
    size_t n;
    unsigned next;
};

static int fail(char *err, size_t errn, const char *what, const char *why) {
    snprintf(err, errn, "%.300s: %s", what, why);
    return -1;
}

// ---- reading

// Strict UTF-8 without 0 bytes. A file or a string that passes can only be matched at character boundaries.
static int is_text(const char *s, size_t n) {
    const unsigned char *p = (const unsigned char *)s;
    for (size_t i = 0; i < n;) {
        unsigned char c = p[i];
        if (c && c < 0x80) {
            i++;
            continue;
        }
        size_t len = c >= 0xc2 && c <= 0xdf ? 2 : (c & 0xf0) == 0xe0 ? 3 : c >= 0xf0 && c <= 0xf4 ? 4 : 0;
        if (!len || len > n - i) return 0;
        for (size_t k = 1; k < len; k++)
            if ((p[i + k] & 0xc0) != 0x80) return 0;
        if ((c == 0xe0 && p[i + 1] < 0xa0) || (c == 0xed && p[i + 1] > 0x9f) || (c == 0xf0 && p[i + 1] < 0x90) ||
            (c == 0xf4 && p[i + 1] > 0x8f))
            return 0;
        i += len;
    }
    return 1;
}

// A regular file of at most EDIT_MAX_BYTES, with a 0 byte after it. NULL with the reason in *why.
static char *read_at(int dirfd, const char *name, size_t *len, struct stat *st, const char **why) {
    int fd = openat(dirfd, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0 || fstat(fd, st)) {
        *why = strerror(errno);
        if (fd >= 0) close(fd);
        return NULL;
    }
    *why = !S_ISREG(st->st_mode) ? "it is not a file" : st->st_size > EDIT_MAX_BYTES ? "it is too large to edit" : NULL;
    char *buf = *why ? NULL : malloc(EDIT_MAX_BYTES + 2);
    size_t n = 0;
    while (buf && n <= EDIT_MAX_BYTES) {
        ssize_t got = read(fd, buf + n, EDIT_MAX_BYTES + 1 - n);
        if (got < 0 && errno == EINTR) continue;
        if (got < 0) {
            *why = strerror(errno);
            free(buf);
            buf = NULL;
        }
        if (got <= 0) break;
        n += (size_t)got;
    }
    close(fd);
    if (buf && n > EDIT_MAX_BYTES) {
        *why = "it is too large to edit";
        free(buf);
        return NULL;
    }
    if (!buf) {
        if (!*why) *why = "out of memory";
        return NULL;
    }
    buf[n] = 0;
    *len = n;
    char *small = realloc(buf, n + 1);
    return small ? small : buf;
}

// ---- writing

static int write_all(int fd, const char *p, size_t n) {
    while (n) {
        ssize_t k = write(fd, p, n);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return -1;
        p += k;
        n -= (size_t)k;
    }
    return 0;
}

// Puts data in the place of name: a new file in the same directory, written and flushed, then renamed over it, then the
// directory is flushed. was: the file as it was just read (its mode and group are kept), or NULL for a new file, which must
// not exist. 0; 1 if it is done but the directory could not be flushed; -1 with the reason, and nothing changed.
static int replace(int dirfd, const char *name, const char *data, size_t len, const struct stat *was, const char **why) {
    static unsigned counter;
    char tmp[64];
    snprintf(tmp, sizeof tmp, ".sluice-agent-%ld-%u.tmp", (long)getpid(), counter++);
    int fd = openat(dirfd, tmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, was ? 0600 : 0666);
    if (fd < 0) {
        *why = strerror(errno);
        return -1;
    }
    int bad = write_all(fd, data, len);
    struct stat now;
    if (!bad && was) bad = fstat(fd, &now) || (now.st_gid != was->st_gid && fchown(fd, (uid_t)-1, was->st_gid)) ||
                           fchmod(fd, was->st_mode & 07777);
    if (!bad) bad = fsync(fd);
    if (bad) *why = strerror(errno);
    if (close(fd) && !bad) bad = 1, *why = strerror(errno);
    // as late as possible: has someone else written in the meantime?
    if (!bad && was &&
        (fstatat(dirfd, name, &now, AT_SYMLINK_NOFOLLOW) || now.st_ino != was->st_ino || now.st_size != was->st_size ||
         now.st_mtim.tv_sec != was->st_mtim.tv_sec || now.st_mtim.tv_nsec != was->st_mtim.tv_nsec))
        bad = 1, *why = "it has changed while it was being written";
    if (!bad && renameat2(dirfd, tmp, dirfd, name, was ? 0 : RENAME_NOREPLACE)) bad = 1, *why = strerror(errno);
    if (bad) {
        unlinkat(dirfd, tmp, 0);
        return -1;
    }
    return fsync(dirfd) ? 1 : 0;
}

// ---- the session's directory

static int make_dirs(const char *path) {
    char p[PATH_MAX];
    snprintf(p, sizeof p, "%s", path);
    for (char *s = p + 1; *s; s++)
        if (*s == '/') {
            *s = 0;
            if (mkdir(p, 0700) && errno != EEXIST) return -1;
            *s = '/';
        }
    return mkdir(p, 0700) && errno != EEXIST ? -1 : 0;
}

static int session_dir(edit_session *s, char *err, size_t errn) {
    if (s->dirfd >= 0) return 0;
    struct stat st;
    int base = -1;
    if (!make_dirs(s->state)) base = open(s->state, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (base < 0 || fstat(base, &st) || st.st_uid != geteuid() || fchmod(base, 0700)) {
        if (base >= 0) close(base);
        return fail(err, errn, s->state, "cannot use it as sluice-agent's state directory (it must be a directory of yours)");
    }
    char name[64] = "";
    for (unsigned i = 0; s->dirfd < 0 && i < 1000; i++) {
        snprintf(name, sizeof name, "%lld-%ld-%u", (long long)time(NULL), (long)getpid(), i);
        if (!mkdirat(base, name, 0700))
            s->dirfd = openat(base, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        else if (errno != EEXIST)
            break;
    }
    close(base);
    if (s->dirfd < 0 || snprintf(s->dir, sizeof s->dir, "%s/%s", s->state, name) >= (int)sizeof s->dir)
        return fail(err, errn, s->state, "cannot make the directory of this session");
    return 0;
}

static void snapshot_name(char *out, size_t n, unsigned number, const char *kind) { snprintf(out, n, "%06u.%s", number, kind); }

static int snapshot(edit_session *s, unsigned number, const char *kind, const char *data, size_t len) {
    char name[32];
    snapshot_name(name, sizeof name, number, kind);
    int fd = openat(s->dirfd, name, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    int bad = write_all(fd, data, len) || fsync(fd);
    return close(fd) || bad ? -1 : 0;
}

static void drop_snapshots(edit_session *s, unsigned number) {
    char name[32];
    snapshot_name(name, sizeof name, number, "before");
    unlinkat(s->dirfd, name, 0);  // a new file has none
    snapshot_name(name, sizeof name, number, "after");
    unlinkat(s->dirfd, name, 0);
}

static int open_log(edit_session *s) {
    return openat(s->dirfd, "changes.jsonl", O_WRONLY | O_APPEND | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
}

// one line of the change log
static int log_change(int fd, const char *action, const char *path, size_t added, size_t removed, unsigned number) {
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    if (!d) return -1;
    yyjson_mut_val *o = yyjson_mut_obj(d);
    yyjson_mut_doc_set_root(d, o);
    yyjson_mut_obj_add_sint(d, o, "time", (long long)time(NULL));
    yyjson_mut_obj_add_str(d, o, "action", action);
    yyjson_mut_obj_add_str(d, o, "path", path);
    yyjson_mut_obj_add_uint(d, o, "added", added);
    yyjson_mut_obj_add_uint(d, o, "removed", removed);
    yyjson_mut_obj_add_uint(d, o, "number", number);
    size_t len;
    char *line = yyjson_mut_write(d, YYJSON_WRITE_ALLOW_INVALID_UNICODE, &len);  // a file name need not be UTF-8
    yyjson_mut_doc_free(d);
    int bad = !line || write_all(fd, line, len) || write_all(fd, "\n", 1) || fsync(fd);
    free(line);
    return bad ? -1 : 0;
}

// ---- the session

edit_session *edit_session_open(const char *project, char *err, size_t errn) {
    if (agent_project_set(project, err, errn)) return NULL;
    edit_session *s = calloc(1, sizeof *s);
    if (!s) {
        snprintf(err, errn, "out of memory");
        return NULL;
    }
    s->dirfd = -1;
    const char *xdg = getenv("XDG_STATE_HOME"), *home = getenv("HOME");
    int n = -1;
    if (xdg && xdg[0] == '/')
        n = snprintf(s->state, sizeof s->state, "%s/sluice-agent", xdg);
    else if (home && home[0] == '/')
        n = snprintf(s->state, sizeof s->state, "%s/.local/state/sluice-agent", home);
    if (n < 0 || n >= (int)sizeof s->state - 80) {
        snprintf(err, errn, "no place for sluice-agent's snapshots: set XDG_STATE_HOME or HOME");
        free(s);
        return NULL;
    }
    return s;
}

void edit_session_close(edit_session *s) {
    if (!s) return;
    for (size_t i = 0; i < s->n; i++) free(s->list[i].path);
    free(s->list);
    if (s->dirfd >= 0) close(s->dirfd);
    free(s);
}

const char *edit_session_dir(const edit_session *s) { return s->dir; }

size_t edit_n_changes(const edit_session *s) { return s->n; }

const edit_change *edit_change_at(const edit_session *s, size_t i) { return i < s->n ? &s->list[i].pub : NULL; }

// the path rules, and the snapshots are not the model's to change
static int open_target(const edit_session *s, const char *path, agent_path *at, char *err, size_t errn) {
    if (agent_path_open(path, at, err, errn)) return -1;
    char *state = realpath(s->state, NULL), full[2 * PATH_MAX];
    snprintf(full, sizeof full, "%s/%s", agent_project(), at->rel);
    size_t n = state ? strlen(state) : 0;
    int own = state && !strncmp(full, state, n) && (!full[n] || full[n] == '/');
    free(state);
    if (!own) return 0;
    close(at->dirfd);
    return fail(err, errn, path, "it is one of sluice-agent's own files and is never written");
}

// ---- propose

// 1 if the file has lines and all end in CR LF
static int is_crlf(const char *s, size_t n) {
    int any = 0;
    for (size_t i = 0; i < n; i++) {
        if (s[i] != '\n') continue;
        if (!i || s[i - 1] != '\r') return 0;
        any = 1;
    }
    return any;
}

// a copy with CR before every LF that has none; as is without crlf
static char *endings(const char *s, int crlf) {
    char *out = malloc(2 * strlen(s) + 1), *w = out;
    for (const char *p = s; out && *p; p++) {
        if (crlf && *p == '\n' && (p == s || p[-1] != '\r')) *w++ = '\r';
        *w++ = *p;
    }
    if (out) *w = 0;
    return out;
}

// the new content: exactly one place of old is replaced
static int one_replacement(const char *path, const char *old_text, const char *new_text, edit_proposal *p, char *err,
                           size_t errn) {
    const int crlf = is_crlf(p->before, p->before_len);
    char *old = endings(old_text, crlf), *new = endings(new_text, crlf);
    int rc = -1;
    if (!old || !new) {
        fail(err, errn, path, "out of memory");
    } else if (!*old) {
        fail(err, errn, path, "the old text is empty, and the file exists");
    } else if (!strcmp(old, new)) {
        fail(err, errn, path, "the old and the new text are the same: nothing to change");
    } else {
        const size_t old_len = strlen(old), new_len = strlen(new);
        const char *found = NULL, *end = p->before + p->before_len;
        size_t matches = 0;
        for (const char *at = p->before; (at = memmem(at, (size_t)(end - at), old, old_len)); at++) {
            if (!matches++) found = at;
        }
        if (matches != 1) {
            snprintf(err, errn, "%.300s: %zu matches of the old text; it must occur exactly once%s", path, matches,
                     matches ? " (give more of the surrounding lines)" : "");
        } else if (p->before_len - old_len + new_len > EDIT_MAX_BYTES) {
            fail(err, errn, path, "the result would be too large");
        } else {
            const size_t head = (size_t)(found - p->before), tail = p->before_len - head - old_len;
            p->after_len = head + new_len + tail;
            p->after = malloc(p->after_len + 1);
            if (p->after) {
                memcpy(p->after, p->before, head);
                memcpy(p->after + head, new, new_len);
                memcpy(p->after + head + new_len, found + old_len, tail);
                p->after[p->after_len] = 0;
                rc = 0;
            } else {
                fail(err, errn, path, "out of memory");
            }
        }
    }
    free(old);
    free(new);
    return rc;
}

static int fill(const char *path, const agent_path *at, const char *old_text, const char *new_text, edit_proposal *p,
                char *err, size_t errn) {
    if (!at->exists) {
        if (*old_text) return fail(err, errn, path, "the file does not exist (to create it, the old text must be empty)");
        if (strlen(new_text) > EDIT_MAX_BYTES) return fail(err, errn, path, "the file would be too large");
        p->creates = 1;
        p->before = strdup("");
        p->after = strdup(new_text);
        p->after_len = strlen(new_text);
        return p->before && p->after ? 0 : fail(err, errn, path, "out of memory");
    }
    struct stat st;
    const char *why;
    p->before = read_at(at->dirfd, at->name, &p->before_len, &st, &why);
    if (!p->before) return fail(err, errn, path, why);
    if (!is_text(p->before, p->before_len)) return fail(err, errn, path, "it is a binary file, or not UTF-8");
    if (st.st_uid != geteuid()) return fail(err, errn, path, "it belongs to another user");
    if (!(st.st_mode & S_IWUSR)) return fail(err, errn, path, "it has no write permission");
    p->mtime = st.st_mtim;
    return one_replacement(path, old_text, new_text, p, err, errn);
}

int edit_propose(edit_session *s, const char *path, const char *old_text, const char *new_text, edit_proposal *p,
                 char *err, size_t errn) {
    memset(p, 0, sizeof *p);
    if (!is_text(old_text, strlen(old_text)) || !is_text(new_text, strlen(new_text)))
        return fail(err, errn, path, "the old or the new text is not valid UTF-8");
    agent_path at;
    if (open_target(s, path, &at, err, errn)) return -1;
    int rc = fill(path, &at, old_text, new_text, p, err, errn);
    if (!rc) {
        p->hidden = at.hidden;
        p->path = strdup(at.rel);
        p->diff = diff_unified(at.rel, p->before, p->before_len, p->after, p->after_len, p->creates, &p->added, &p->removed);
        if (!p->path || !p->diff) rc = fail(err, errn, path, "out of memory");
    }
    close(at.dirfd);
    if (rc) edit_proposal_free(p);
    return rc;
}

void edit_proposal_free(edit_proposal *p) {
    free(p->path);
    free(p->diff);
    free(p->before);
    free(p->after);
    memset(p, 0, sizeof *p);
}

// ---- apply

// the file must still be what the proposal was made from; st gets it
static int unchanged(const edit_proposal *p, const agent_path *at, struct stat *st) {
    if (p->creates) return !at->exists;
    if (!at->exists) return 0;
    size_t len;
    const char *why;
    char *now = read_at(at->dirfd, at->name, &len, st, &why);
    int ok = now && len == p->before_len && st->st_mtim.tv_sec == p->mtime.tv_sec &&
             st->st_mtim.tv_nsec == p->mtime.tv_nsec && !memcmp(now, p->before, len);
    free(now);
    return ok;
}

static int write_proposal(edit_session *s, const edit_proposal *p, const agent_path *at, char *err, size_t errn) {
    struct stat st;
    if (strcmp(at->rel, p->path) || !unchanged(p, at, &st))
        return fail(err, errn, p->path, "it has changed since it was read: read it again");
    record *grown = realloc(s->list, (s->n + 1) * sizeof *grown);
    if (!grown) return fail(err, errn, p->path, "out of memory");
    s->list = grown;
    record *r = &grown[s->n];
    memset(r, 0, sizeof *r);
    r->path = strdup(p->path);
    if (!r->path) return fail(err, errn, p->path, "out of memory");

    // the snapshot first: no write without a way back
    r->number = ++s->next;
    int log = -1;
    const char *why = NULL;
    int rc = session_dir(s, err, errn);
    if (!rc && ((!p->creates && snapshot(s, r->number, "before", p->before, p->before_len)) ||
                snapshot(s, r->number, "after", p->after, p->after_len) || (log = open_log(s)) < 0))
        rc = fail(err, errn, p->path, "cannot keep a snapshot, so nothing is written");
    if (!rc) {
        rc = replace(at->dirfd, at->name, p->after, p->after_len, p->creates ? NULL : &st, &why);
        if (rc < 0) fail(err, errn, p->path, why);
    }
    if (rc < 0) {
        if (s->dirfd >= 0) drop_snapshots(s, r->number);
        free(r->path);
    } else {
        r->pub = (edit_change){.path = r->path, .action = p->creates ? "create" : "edit", .added = p->added,
                               .removed = p->removed, .when = time(NULL)};
        s->n++;
        if (log_change(log, r->pub.action, r->path, p->added, p->removed, r->number))
            fail(err, errn, p->path, "written, but the change log could not be written");
        else if (rc)
            fail(err, errn, p->path, "written, but the directory could not be flushed to disk");
        rc = 0;
    }
    if (log >= 0) close(log);
    return rc;
}

int edit_apply(edit_session *s, const edit_proposal *p, int allow_hidden, char *err, size_t errn) {
    if (errn) *err = 0;
    if (p->hidden && !allow_hidden) return fail(err, errn, p->path, "it is a hidden file: writing it needs a yes");
    agent_path at;
    if (open_target(s, p->path, &at, err, errn)) return -1;
    int rc = write_proposal(s, p, &at, err, errn);
    close(at.dirfd);
    return rc;
}

// ---- undo

static char *read_snapshot(edit_session *s, unsigned number, const char *kind, size_t *len) {
    char name[32];
    struct stat st;
    const char *why;
    snapshot_name(name, sizeof name, number, kind);
    return read_at(s->dirfd, name, len, &st, &why);
}

// 0, or 1 if done with a doubt about the disk, or -1
static int take_back(edit_session *s, const record *r, const agent_path *at, char *err, size_t errn) {
    static const char changed[] = "it has changed since sluice-agent wrote it, so it is left as it is";
    if (strcmp(at->rel, r->path) || !at->exists) return fail(err, errn, r->path, changed);
    struct stat st;
    const char *why;
    size_t now_len, after_len, before_len;
    char *now = read_at(at->dirfd, at->name, &now_len, &st, &why);
    char *after = read_snapshot(s, r->number, "after", &after_len);
    int rc;
    if (!after) {
        rc = fail(err, errn, r->path, "the snapshot cannot be read");
    } else if (!now || now_len != after_len || memcmp(now, after, now_len)) {
        rc = fail(err, errn, r->path, changed);
    } else if (!strcmp(r->pub.action, "create")) {
        rc = unlinkat(at->dirfd, at->name, 0) ? fail(err, errn, r->path, strerror(errno)) : fsync(at->dirfd) ? 1 : 0;
    } else {
        char *before = read_snapshot(s, r->number, "before", &before_len);
        if (!before)
            rc = fail(err, errn, r->path, "the snapshot cannot be read");
        else if ((rc = replace(at->dirfd, at->name, before, before_len, &st, &why)) < 0)
            fail(err, errn, r->path, why);
        free(before);
    }
    free(now);
    free(after);
    return rc;
}

int edit_undo(edit_session *s, char *path, size_t pathn, char *err, size_t errn) {
    if (errn) *err = 0;
    if (pathn) *path = 0;
    size_t i = s->n;
    while (i && s->list[i - 1].pub.undone) i--;
    if (!i) {
        snprintf(err, errn, "nothing to undo in this session");
        return -1;
    }
    record *r = &s->list[i - 1];
    snprintf(path, pathn, "%s", r->path);
    agent_path at;
    if (open_target(s, r->path, &at, err, errn)) return -1;
    int rc = take_back(s, r, &at, err, errn);
    close(at.dirfd);
    if (rc < 0) return -1;
    r->pub.undone = 1;
    int log = open_log(s);
    if (log < 0 || log_change(log, "undo", r->path, r->pub.removed, r->pub.added, r->number))
        fail(err, errn, r->path, "undone, but the change log could not be written");
    else if (rc)
        fail(err, errn, r->path, "undone, but the directory could not be flushed to disk");
    if (log >= 0) close(log);
    return 0;
}
