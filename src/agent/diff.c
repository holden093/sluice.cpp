#include "diff.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CONTEXT 3
#define MAX_TABLE (4u << 20)  // cells of the common-lines table; a larger change is shown as all removed, then all added

typedef struct {
    const char *p;
    size_t n;  // with its newline, if it has one
} line;

typedef struct {
    char *p;
    size_t n, cap;
    int failed;
} out;

static void add(out *o, const char *p, size_t n) {
    if (o->failed) return;
    if (o->n + n + 1 > o->cap) {
        size_t cap = (o->n + n + 1) * 2;
        char *q = realloc(o->p, cap);
        if (!q) {
            o->failed = 1;
            return;
        }
        o->p = q;
        o->cap = cap;
    }
    memcpy(o->p + o->n, p, n);
    o->n += n;
    o->p[o->n] = 0;
}

static void put_line(out *o, char mark, line l) {
    add(o, &mark, 1);
    add(o, l.p, l.n);
    if (l.p[l.n - 1] != '\n') add(o, "\n\\ No newline at end of file\n", 29);
}

static line *split(const char *p, size_t n, size_t *count) {
    size_t lines = 0;
    for (size_t i = 0; i < n; i++) lines += p[i] == '\n' || i + 1 == n;
    line *l = malloc((lines ? lines : 1) * sizeof *l);
    size_t at = 0, k = 0;
    for (size_t i = 0; l && i < n; i++)
        if (p[i] == '\n' || i + 1 == n) {
            l[k++] = (line){p + at, i + 1 - at};
            at = i + 1;
        }
    *count = lines;
    return l;
}

static int same(line a, line b) { return a.n == b.n && !memcmp(a.p, b.p, a.n); }

// the changed middle: lines that both sides keep stay as context
static void middle(out *o, const line *a, size_t n, const line *b, size_t m, size_t *added, size_t *removed) {
    uint32_t *t = n && m && n + 1 <= MAX_TABLE / (m + 1) ? calloc((n + 1) * (m + 1), sizeof *t) : NULL;
#define T(i, j) t[(i) * (m + 1) + (j)]
    if (t)
        for (size_t i = n; i-- > 0;)
            for (size_t j = m; j-- > 0;)
                T(i, j) = same(a[i], b[j]) ? T(i + 1, j + 1) + 1 : T(i + 1, j) >= T(i, j + 1) ? T(i + 1, j) : T(i, j + 1);
    size_t i = 0, j = 0;
    while (i < n || j < m) {
        if (t && i < n && j < m && same(a[i], b[j])) {
            put_line(o, ' ', a[i]);
            i++, j++;
        } else if (i < n && (!t || j == m || T(i + 1, j) >= T(i, j + 1))) {
            put_line(o, '-', a[i++]);
            (*removed)++;
        } else {
            put_line(o, '+', b[j++]);
            (*added)++;
        }
    }
#undef T
    free(t);
}

char *diff_unified(const char *path, const char *before, size_t before_len, const char *after, size_t after_len, int creates,
                   size_t *added, size_t *removed) {
    *added = *removed = 0;
    size_t n, m;
    line *a = split(before, before_len, &n), *b = split(after, after_len, &m);
    out o = {0};
    if (a && b) {
        size_t head = 0, tail = 0;
        while (head < n && head < m && same(a[head], b[head])) head++;
        while (tail < n - head && tail < m - head && same(a[n - 1 - tail], b[m - 1 - tail])) tail++;
        const size_t from = head > CONTEXT ? head - CONTEXT : 0, more = tail > CONTEXT ? CONTEXT : tail;
        const size_t old_count = n - tail + more - from, new_count = m - tail + more - from;
        add(&o, creates ? "--- /dev/null" : "--- a/", creates ? 13 : 6);
        if (!creates) add(&o, path, strlen(path));
        add(&o, "\n+++ b/", 7);
        add(&o, path, strlen(path));
        char head_line[128];
        // an empty side is named by the line before it
        int len = snprintf(head_line, sizeof head_line, "\n@@ -%zu,%zu +%zu,%zu @@\n", old_count ? from + 1 : from, old_count,
                           new_count ? from + 1 : from, new_count);
        add(&o, head_line, (size_t)len);
        for (size_t i = from; i < head; i++) put_line(&o, ' ', a[i]);
        middle(&o, a + head, n - head - tail, b + head, m - head - tail, added, removed);
        for (size_t i = n - tail; i < n - tail + more; i++) put_line(&o, ' ', a[i]);
    }
    free(a);
    free(b);
    if (o.failed) {
        free(o.p);
        return NULL;
    }
    return o.p;
}
