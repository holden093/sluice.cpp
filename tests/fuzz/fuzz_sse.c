// Fuzzes the reassembly of an event stream (src/agent/sse.c): the stream comes in pieces of any size, and the events must not
// depend on where the pieces end.
//
// Input: one byte N, then N bytes that are the sizes of the pieces (each less one, used in turn, over and over; N = 0: pieces of one
// byte), then the stream. Checks:
//   1. the events of the stream cut as the input says are the events of the stream in one piece (exactly: name, data, order);
//   2. they are the events that a reference reader gets by reading the whole text at once. The reference is written from the rules
//      in sse.h (lines end with LF, CR LF or CR; the "data" lines of an event are joined with a line feed; a blank line ends the event;
//      the "event" field names it, cut at 63 bytes; comments and other fields are skipped; what is left without its blank line is no
//      event). sse.c reads the text of a line as a C string, so the reference does the same: field and value end at the first zero byte
//      of the line; but a line is blank only if it has no byte at all.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sse.h"
#include "support.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

typedef struct {
    char *p;
    size_t n, cap;
} log_t;

static void put(log_t *l, const void *s, size_t n) {
    if (l->n + n + 1 > l->cap) {
        l->cap = 2 * (l->n + n) + 64;
        l->p = realloc(l->p, l->cap);
        if (!l->p) abort();
    }
    if (n) memcpy(l->p + l->n, s, n);
    l->n += n;
}

static void put_event(log_t *l, const char *name, const char *d, size_t n) {
    put(l, "E", 1);
    put(l, name, strlen(name) + 1);
    put(l, d, n);
    put(l, "\0", 1);
}

static int on_event(void *user, const char *event, const char *d, size_t len) {
    if (strlen(event) > 63) fz_fail("an event name is longer than 63 bytes");
    if (d[len] != 0) fz_fail("the data of an event is not followed by a zero byte");
    put_event(user, event, d, len);
    return 0;
}

static void feed(log_t *l, const uint8_t *s, size_t n, const uint8_t *gaps, size_t ngap) {
    sse st;
    sse_init(&st);
    int rc = 0;
    if (!ngap) {
        rc = sse_feed(&st, (const char *)s, n, on_event, l);
    } else {
        size_t at = 0, i = 0;
        while (at < n && !rc) {
            const size_t k = (size_t)gaps[i++ % ngap] + 1, m = n - at < k ? n - at : k;
            rc = sse_feed(&st, (const char *)s + at, m, on_event, l);
            at += m;
        }
    }
    if (rc) fz_fail("sse_feed refused a small stream");
    sse_free(&st);
}

// the reference
static void reference(log_t *l, const uint8_t *s, size_t n) {
    char name[64] = "";
    log_t dat = {0};
    int has = 0;
    size_t at = 0;
    while (at < n) {
        size_t end = at;
        while (end < n && s[end] != '\n' && s[end] != '\r') end++;
        if (end == n) break;  // an unfinished line is nothing
        const char *line = (const char *)s + at;
        const size_t len = end - at;
        const size_t next = end + 1 + (s[end] == '\r' && end + 1 < n && s[end + 1] == '\n');
        if (!len) {
            if (has) put_event(l, name, dat.p ? dat.p : "", dat.n), has = 0;
            dat.n = 0;
            name[0] = 0;
        } else {
            const size_t cl = strnlen(line, len);  // the line as a C string
            const char *colon = memchr(line, ':', cl);
            const size_t f = colon ? (size_t)(colon - line) : cl;
            const char *v = colon ? colon + 1 : line + cl;
            size_t vl = (size_t)(line + cl - v);
            if (vl && *v == ' ') v++, vl--;
            if (f == 4 && !memcmp(line, "data", 4)) {
                if (has) put(&dat, "\n", 1);
                put(&dat, v, vl);
                has = 1;
            } else if (f == 5 && !memcmp(line, "event", 5)) {
                if (vl > 63) vl = 63;
                memcpy(name, v, vl);
                name[vl] = 0;
            }
        }
        at = next;
    }
    free(dat.p);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    fz_input();
    static int armed;
    if (!armed++) {
        fz_expect("events-seen", 3561);
        fz_expect("cuts-chosen", 2697);
        fz_expect("reference-compared", 5000);
        fz_expect("event-with-name", 251);
        fz_expect("multi-line-event", 467);
    }
    if (!size) return 0;
    size_t ngap = data[0];
    if (ngap > size - 1) ngap = size - 1;
    const uint8_t *gaps = data + 1, *stream = data + 1 + ngap;
    const size_t n = size - 1 - ngap;
    if (ngap) fz_reach("cuts-chosen");
    uint8_t *exact = (uint8_t *)fz_exact(stream, n);
    log_t whole = {0}, cut = {0};
    feed(&whole, exact, n, NULL, 0);
    feed(&cut, exact, n, gaps, ngap);
    if (whole.n != cut.n || (whole.n && memcmp(whole.p, cut.p, whole.n))) fz_fail("the events depend on where the pieces end");
    if (whole.n) fz_reach("events-seen");
    if (whole.n && memchr(whole.p, '\n', whole.n)) fz_reach("multi-line-event");
    log_t ref = {0};
    reference(&ref, exact, n);
    if (ref.n != whole.n || (ref.n && memcmp(ref.p, whole.p, ref.n))) fz_fail("the events are not those of the reference reader");
    fz_reach("reference-compared");
    if (ref.n > 2 && ref.p[1] != 0) fz_reach("event-with-name");
    free(ref.p);
    free(whole.p);
    free(cut.p);
    free(exact);
    return 0;
}
