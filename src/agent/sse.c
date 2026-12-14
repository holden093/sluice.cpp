#include "sse.h"

#include <stdlib.h>
#include <string.h>

void sse_init(sse *s) { *s = (sse){0}; }

void sse_free(sse *s) {
    free(s->line.p);
    free(s->data.p);
    *s = (sse){0};
}

// appends n bytes and keeps a 0 byte after them
static int add(sse_buf *b, const char *p, size_t n) {
    if (n > SSE_MAX_BYTES - b->len) return -1;
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 512;
        while (cap < b->len + n + 1) cap *= 2;
        char *q = realloc(b->p, cap);
        if (!q) return -1;
        b->p = q;
        b->cap = cap;
    }
    memcpy(b->p + b->len, p, n);
    b->len += n;
    b->p[b->len] = 0;
    return 0;
}

// one whole line, without its end
static int line(sse *s, sse_event_fn fn, void *user) {
    const char *l = s->line.len ? s->line.p : "";
    if (!s->line.len) {  // blank: no byte at all (a line of one zero byte is not blank; F1-b)
        int rc = s->has_data ? fn(user, s->name, s->data.len ? s->data.p : "", s->data.len) : 0;
        s->has_data = 0;
        s->data.len = 0;
        s->name[0] = 0;
        return rc;
    }
    const char *colon = strchr(l, ':');
    size_t n = colon ? (size_t)(colon - l) : strlen(l);
    const char *value = colon ? colon + 1 : "";
    if (*value == ' ') value++;
    if (n == 4 && !memcmp(l, "data", 4)) {
        if (s->has_data && add(&s->data, "\n", 1)) return -1;
        s->has_data = 1;
        return add(&s->data, value, strlen(value));
    }
    if (n == 5 && !memcmp(l, "event", 5)) {
        size_t len = strlen(value);
        if (len >= sizeof s->name) len = sizeof s->name - 1;
        memcpy(s->name, value, len);
        s->name[len] = 0;
    }
    return 0;  // a comment (n == 0) or a field that is not used
}

int sse_feed(sse *s, const char *p, size_t n, sse_event_fn fn, void *user) {
    size_t at = 0;
    while (at < n) {
        if (s->after_cr) {  // the LF of a CR LF, which may arrive in the next piece
            s->after_cr = 0;
            if (p[at] == '\n') {
                at++;
                continue;
            }
        }
        size_t end = at;
        while (end < n && p[end] != '\n' && p[end] != '\r') end++;
        if (end > at && add(&s->line, p + at, end - at)) return -1;
        if (end == n) break;  // the rest of the line is still to come
        s->after_cr = p[end] == '\r';
        int rc = line(s, fn, user);
        s->line.len = 0;
        if (s->line.p) s->line.p[0] = 0;
        if (rc) return rc;
        at = end + 1;
    }
    return 0;
}
