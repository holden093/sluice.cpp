// A Server-Sent Events reader that takes the stream in pieces of any size. Lines end with LF, CR LF or CR; "data" lines of
// one event are joined with a newline; a blank line ends the event; comments and unknown fields are skipped. What is left
// without its blank line when the stream ends is not an event.
#ifndef SLUICE_AGENT_SSE_H
#define SLUICE_AGENT_SSE_H

#include <stddef.h>

#define SSE_MAX_BYTES (8 * 1024 * 1024)  // of one line, and of the data of one event

typedef struct {
    char *p;
    size_t len, cap;
} sse_buf;

typedef struct {
    sse_buf line, data;
    char name[64];  // the "event" field, "" if none
    int has_data, after_cr;
} sse;

// event: "" or the name; data: len bytes followed by a 0 byte. A nonzero result stops the reading.
typedef int (*sse_event_fn)(void *user, const char *event, const char *data, size_t len);

void sse_init(sse *s);
// 0, the callback's nonzero result, or -1 if a line or an event is too large or memory is short.
int sse_feed(sse *s, const char *p, size_t n, sse_event_fn fn, void *user);
void sse_free(sse *s);

#endif
