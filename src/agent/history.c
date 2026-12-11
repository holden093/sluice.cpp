// The input history of a project (docs/dev/agent.md, "Sessions and input history"): one JSON string for each line of a file.
#include "history.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "session.h"
#include "yyjson.h"

#define MAX_FILE_BYTES (4u << 20)

static unsigned long long fnv1a(const char *s) {
    unsigned long long h = 14695981039346656037ull;
    for (; *s; s++) h = (h ^ (unsigned char)*s) * 1099511628211ull;
    return h;
}

static void drop(input_history *h, size_t at) {
    free(h->v[at]);
    memmove(h->v + at, h->v + at + 1, (h->n - at - 1) * sizeof *h->v);
    h->n--;
}

static int append_entry(input_history *h, const char *text) {
    char **v = realloc(h->v, (h->n + 1) * sizeof *v);
    if (!v) return -1;
    h->v = v;
    if (!(v[h->n] = strdup(text))) return -1;
    h->n++;
    return 0;
}

void history_open(input_history *h, const char *project) {
    memset(h, 0, sizeof *h);
    snprintf(h->project, sizeof h->project, "%s", project);
    char base[PATH_MAX], err[200];
    if (agent_state_dir(base, sizeof base, err, sizeof err)) return;
    if (snprintf(h->path, sizeof h->path, "%s/history/%016llx.jsonl", base, fnv1a(project)) >= (int)sizeof h->path) {
        *h->path = 0;
        return;
    }
    const int fd = open(h->path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || (unsigned long long)st.st_size > MAX_FILE_BYTES) {
        if (fd >= 0) close(fd);
        return;
    }
    char *text = malloc((size_t)st.st_size + 1);
    size_t got = 0;
    while (text && got < (size_t)st.st_size) {
        const ssize_t k = read(fd, text + got, (size_t)st.st_size - got);
        if (k <= 0) break;
        got += (size_t)k;
    }
    close(fd);
    for (size_t at = 0; text && at < got;) {
        const char *nl = memchr(text + at, '\n', got - at);
        const size_t n = nl ? (size_t)(nl - (text + at)) : got - at;
        yyjson_doc *d = n ? yyjson_read(text + at, n, 0) : NULL;
        const char *line = yyjson_get_str(yyjson_doc_get_root(d));  // NULL for anything that is no string
        if (line && *line && strlen(line) == yyjson_get_len(yyjson_doc_get_root(d))) {
            for (size_t i = 0; i < h->n; i++)
                if (!strcmp(h->v[i], line)) {
                    drop(h, i);
                    break;
                }
            if (!append_entry(h, line) && h->n > HISTORY_MAX) drop(h, 0);
        }
        yyjson_doc_free(d);
        at += n + 1;
    }
    free(text);
}

static char *line_of(const char *text) {
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    if (!d) return NULL;
    yyjson_mut_doc_set_root(d, yyjson_mut_str(d, text));
    char *json = yyjson_mut_write(d, 0, NULL);
    yyjson_mut_doc_free(d);
    char *out = json ? realloc(json, strlen(json) + 2) : NULL;  // with its line end: one write for the whole line
    if (out) strcat(out, "\n");
    else free(json);
    return out;
}

// the whole file again, by a temporary file that replaces it
static int rewrite(const input_history *h) {
    char tmp[sizeof h->path + 24];
    snprintf(tmp, sizeof tmp, "%s.%d.tmp", h->path, (int)getpid());
    const int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    int bad = 0;
    for (size_t i = 0; i < h->n && !bad; i++) {
        if (strlen(h->v[i]) > HISTORY_ENTRY_MAX) continue;
        char *line = line_of(h->v[i]);
        const size_t n = line ? strlen(line) : 0;
        bad = !line || write(fd, line, n) != (ssize_t)n;
        free(line);
    }
    bad |= close(fd) != 0;
    if (bad || rename(tmp, h->path)) {
        unlink(tmp);
        return -1;
    }
    return 0;
}

static int add_text(input_history *h, const char *text) {
    if (!text || strspn(text, " \t\r\n") == strlen(text)) return 0;
    int moved = 0;  // the file is written again whole, not added to
    for (size_t i = 0; i < h->n; i++)
        if (!strcmp(h->v[i], text)) {
            drop(h, i);
            moved = 1;
            break;
        }
    if (append_entry(h, text)) return -1;
    if (h->n > HISTORY_MAX) {
        drop(h, 0);
        moved = 1;
    }
    if (!*h->path) return -1;
    if (strlen(text) > HISTORY_ENTRY_MAX && !moved) return 0;  // walked in this session, not kept
    char dir[PATH_MAX], err[300];
    if (agent_state_subdir("history", h->project, dir, sizeof dir, err, sizeof err)) return -1;
    const int fd = moved ? -1 : open(h->path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd >= 0) {
        char *line = line_of(text);
        const size_t n = line ? strlen(line) : 0;
        const int bad = !line || fchmod(fd, 0600) || write(fd, line, n) != (ssize_t)n;
        free(line);
        close(fd);
        return bad ? -1 : 0;
    }
    return rewrite(h);
}

// text may be an entry of the list itself (an input that is sent again): drop() frees the old entry before the new one is stored, so the
// work is done on a copy (F1-b)
int history_add(input_history *h, const char *text) {
    char *own = text ? strdup(text) : NULL;
    if (text && !own) return -1;
    const int rc = add_text(h, own);
    free(own);
    return rc;
}

void history_free(input_history *h) {
    for (size_t i = 0; i < h->n; i++) free(h->v[i]);
    free(h->v);
    memset(h, 0, sizeof *h);
}
