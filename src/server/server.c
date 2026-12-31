// One thread, one poll() loop. A connection is in one of these states:
//   READING   parsing a request (or idle between two)
//   WAITING   the handler has the request and has not finished its answer (deferred, or a stream)
//   FLUSHING  the answer is complete and being sent
//   LINGER    sent and half-closed; input is thrown away until the client closes, so that closing does not reset the
//             connection and lose the answer
//   DEAD      to be freed by the sweep, the only place that frees a connection
#define _GNU_SOURCE
#include "server.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "json.h"
#include "llhttp.h"

#define MAX_HEADERS 64
#define IN_CAP 16384
#define EXTRA_REJECTS 8     // connections over the limit that are being told so
#define LINGER_MS 1000
#define ACCEPT_PAUSE_MS 100  // after accept() failed for lack of descriptors or memory

enum state { READING, WAITING, FLUSHING, LINGER, DEAD };

typedef struct {
    char *p;
    size_t len, cap;
} buf;

struct srv_conn {
    srv *s;
    int fd;
    enum state state;
    int rejected;      // over the connection limit: only gets the 429
    int tcp;           // arrived over TCP: the Host header is checked
    int rd_eof;        // the client will send nothing more
    int close_after;   // no further request on this connection
    int streaming, chunked, head, http11;

    llhttp_t parser;
    char in[IN_CAP];   // received, not yet parsed
    size_t in_off, in_len;
    int started, headers_done, complete, url_done;
    char request_id[32];
    size_t header_bytes, body_wire_bytes;
    int fail_status;   // why the request was refused by us
    const char *fail_type, *fail_message, *fail_hint;
    buf text;          // method, target, header names and values, each 0-terminated
    buf body;
    size_t method_at, target_at;
    size_t name_at[MAX_HEADERS], value_at[MAX_HEADERS];
    size_t n_headers;

    buf out;
    size_t out_off;

    long long since;       // entry into the current state, or the first byte of the request
    long long progress;    // the last byte sent, or the moment output became pending
    long long last_event;  // the last stream output

    void (*close_cb)(void *);
    void *close_user;
};

struct srv {
    srv_config cfg;
    int tcp_fd, unix_fd, lock_fd, port;
    char unix_path[sizeof(((struct sockaddr_un *)0)->sun_path)];
    dev_t unix_dev;
    ino_t unix_ino;
    srv_conn **conns;
    int n_slots;
    struct pollfd *fds;
    srv_conn **fd_conn;
    long long accept_paused_until;
    int watch_fd;
    unsigned long long requests;
    int open_bind;  // TCP is not on loopback
};

static long long now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

static int buf_add(buf *b, const void *p, size_t n) {
    if (n > SIZE_MAX / 4 - b->len) return -1;
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        while (cap < b->len + n + 1) cap *= 2;
        char *q = realloc(b->p, cap);
        if (!q) return -1;
        b->p = q;
        b->cap = cap;
    }
    if (n) memcpy(b->p + b->len, p, n);
    b->len += n;
    b->p[b->len] = 0;
    return 0;
}

static int buf_str(buf *b, const char *s) { return buf_add(b, s, strlen(s)); }

// ---- output

static size_t unsent(const srv_conn *c) { return c->out.len - c->out_off; }

static void flush(srv_conn *c) {
    while (c->state != DEAD && unsent(c)) {
        ssize_t n = send(c->fd, c->out.p + c->out_off, unsent(c), MSG_NOSIGNAL);
        if (n > 0) {
            c->out_off += (size_t)n;
            c->progress = now_ms();
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            return;
        } else {
            c->state = DEAD;
        }
    }
    c->out.len = c->out_off = 0;
}

// Makes room: drops what has been sent. Fails (and ends the connection) if the unsent bytes would pass the limit.
static int out_reserve(srv_conn *c, size_t n) {
    if (c->out_off) {
        memmove(c->out.p, c->out.p + c->out_off, unsent(c));
        c->out.len -= c->out_off;
        c->out_off = 0;
    }
    if (n > c->s->cfg.max_output_bytes || c->out.len > c->s->cfg.max_output_bytes - n) {
        c->state = DEAD;
        return -1;
    }
    if (!c->out.len) c->progress = now_ms();
    return 0;
}

static int out_add(srv_conn *c, const void *p, size_t n) {
    if (buf_add(&c->out, p, n) != 0) {
        c->state = DEAD;
        return -1;
    }
    return 0;
}

// llhttp's names; 529 is Anthropic's "overloaded", which llhttp does not know
static const char *reason(int status) {
    return status == 529 ? "Overloaded" : llhttp_status_name((llhttp_status_t)status);
}

const char *srv_request_id(const srv_conn *c) { return c->request_id; }

static const char *header(const srv_conn *c, const char *name, int *count);

int srv_is_anthropic(const srv_conn *c) {
    if (!c->url_done) return 0;
    const char *t = c->text.p + c->target_at;
    if (!strncmp(t, "/v1/messages", 12) && (!t[12] || t[12] == '/' || t[12] == '?')) return 1;
    return c->headers_done && !strncmp(t, "/v1/models", 10) && (!t[10] || t[10] == '?') &&
           header(c, "anthropic-version", NULL);
}

static void new_request_id(srv_conn *c) {
    snprintf(c->request_id, sizeof c->request_id, "req_%llx%08llx", (unsigned long long)time(NULL), ++c->s->requests);
}

// "request-id: ...\r\n" for Anthropic's API, else nothing
static const char *id_header(const srv_conn *c, char *out, size_t n) {
    out[0] = 0;
    if (srv_is_anthropic(c)) snprintf(out, n, "request-id: %s\r\n", c->request_id);
    return out;
}

static void report(const srv_conn *c, int status) {
    if (c->s->cfg.observe)
        c->s->cfg.observe(c->s->cfg.user, c->headers_done ? c->text.p + c->target_at : "", status);
}

static void answer_done(srv_conn *c) {
    c->close_cb = NULL;
    c->streaming = 0;
    c->state = FLUSHING;
    c->since = now_ms();
    flush(c);
}

int srv_respond(srv_conn *c, int status, const char *content_type, const char *extra_headers, const void *body, size_t len) {
    if (c->state == DEAD || c->state == LINGER || c->state == FLUSHING || c->streaming) return -1;
    char head[256], id[56];
    int n = snprintf(head, sizeof head, "HTTP/1.1 %d %s\r\nContent-Length: %zu\r\n%s%s", status, reason(status), len,
                     c->close_after ? "Connection: close\r\n" : (c->http11 ? "" : "Connection: keep-alive\r\n"),
                     id_header(c, id, sizeof id));
    size_t extra = extra_headers ? strlen(extra_headers) : 0;
    size_t type = content_type ? strlen(content_type) + 16 : 0;
    // the limit bounds what piles up; one answer of any size may be queued on an empty buffer
    if (unsent(c) && out_reserve(c, (size_t)n + extra + type + len + 2) != 0) return -1;
    if (!unsent(c)) c->out.len = c->out_off = 0, c->progress = now_ms();
    if (out_add(c, head, (size_t)n) != 0) return -1;
    if (content_type && (out_add(c, "Content-Type: ", 14) || out_add(c, content_type, type - 16) || out_add(c, "\r\n", 2)))
        return -1;
    if (out_add(c, extra_headers, extra) || out_add(c, "\r\n", 2)) return -1;
    if (!c->head && out_add(c, body, len)) return -1;
    report(c, status);
    answer_done(c);
    return 0;
}

int srv_sse_start(srv_conn *c) {
    if ((c->state != WAITING && c->state != READING) || c->streaming) return -1;
    c->chunked = c->http11;
    if (!c->chunked) c->close_after = 1;
    char head[256], id[56];
    int n = snprintf(head, sizeof head,
                     "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n%s%s%s\r\n",
                     c->chunked ? "Transfer-Encoding: chunked\r\n" : "", c->close_after ? "Connection: close\r\n" : "",
                     id_header(c, id, sizeof id));
    if (out_reserve(c, (size_t)n) || out_add(c, head, (size_t)n)) return -1;
    c->state = WAITING;
    c->streaming = 1;
    c->last_event = now_ms();
    report(c, 200);
    flush(c);
    return c->state == DEAD ? -1 : 0;
}

static int stream_write(srv_conn *c, const char *p, size_t n) {
    char size[24];
    int s = c->chunked ? snprintf(size, sizeof size, "%zx\r\n", n) : 0;
    c->last_event = now_ms();
    if (c->head) return 0;  // nothing is sent, but the keep-alive clock still moves
    if (out_reserve(c, (size_t)s + n + 2) || out_add(c, size, (size_t)s) || out_add(c, p, n) ||
        (c->chunked && out_add(c, "\r\n", 2)))
        return -1;
    flush(c);
    return c->state == DEAD ? -1 : 0;
}

int srv_sse_send(srv_conn *c, const char *event, const char *data) {
    if (c->state != WAITING || !c->streaming) return -1;
    buf e = {0};
    int bad = 0;
    if (event) bad |= buf_str(&e, "event: ") | buf_str(&e, event) | buf_str(&e, "\n");
    // CR, LF and CRLF all end a line for an SSE reader, so each starts a new data line
    for (const char *p = data;;) {
        size_t n = strcspn(p, "\r\n");
        bad |= buf_str(&e, "data: ") | buf_add(&e, p, n) | buf_str(&e, "\n");
        p += n;
        if (!*p) break;
        p += (p[0] == '\r' && p[1] == '\n') ? 2 : 1;
    }
    bad |= buf_str(&e, "\n");
    int rc = -1;
    if (bad)
        c->state = DEAD;
    else
        rc = stream_write(c, e.p, e.len);
    free(e.p);
    return rc;
}

int srv_sse_end(srv_conn *c) {
    if (c->state != WAITING || !c->streaming) return -1;
    if (c->chunked && !c->head && (out_reserve(c, 5) || out_add(c, "0\r\n\r\n", 5))) return -1;
    answer_done(c);
    return 0;
}

void srv_on_close(srv_conn *c, void (*cb)(void *), void *user) {
    c->close_cb = cb;
    c->close_user = user;
}

// ---- parsing

static void refuse(srv_conn *c, int status, const char *type, const char *message, const char *hint) {
    c->close_after = 1;
    c->head = 0;
    srv_respond_error(c, status, type, message, hint);
}

static int fail(srv_conn *c, int status, const char *type, const char *message, const char *hint) {
    c->fail_status = status;
    c->fail_type = type;
    c->fail_message = message;
    c->fail_hint = hint;
    return -1;
}

static int fail_memory(srv_conn *c) {
    return fail(c, 500, "server_error", "The server is out of memory.", "Try again later.");
}

static int fail_header_size(srv_conn *c) {
    return fail(c, 431, "too_large", "The request line and headers are larger than the limit.", "Send fewer or shorter headers.");
}

static int fail_body_size(srv_conn *c) {
    return fail(c, 413, "too_large", "The request body is larger than the limit.", "Send a shorter request.");
}

static int add_text(llhttp_t *p, const char *at, size_t n) {
    srv_conn *c = p->data;
    if (c->headers_done) return 0;  // trailers are not kept
    return buf_add(&c->text, at, n) ? fail_memory(c) : 0;
}

static int end_text(llhttp_t *p) {
    srv_conn *c = p->data;
    if (c->headers_done) return 0;
    return buf_add(&c->text, "", 1) ? fail_memory(c) : 0;
}

static int on_message_begin(llhttp_t *p) {
    srv_conn *c = p->data;
    c->text.len = c->body.len = 0;
    c->n_headers = 0;
    c->name_at[0] = 0;  // 0 is the method's place, so it means "not yet set" for a header name
    c->header_bytes = 1;  // the byte that began the message
    c->body_wire_bytes = 0;
    c->headers_done = c->complete = c->url_done = 0;
    c->method_at = c->target_at = 0;
    new_request_id(c);
    return 0;
}

static int on_method_complete(llhttp_t *p) {
    srv_conn *c = p->data;
    if (end_text(p)) return -1;
    c->target_at = c->text.len;
    return 0;
}

static int on_url_complete(llhttp_t *p) {
    if (end_text(p)) return -1;
    ((srv_conn *)p->data)->url_done = 1;
    return 0;
}

static int on_header_field(llhttp_t *p, const char *at, size_t n) {
    srv_conn *c = p->data;
    if (c->headers_done) return 0;
    if (c->n_headers == MAX_HEADERS) return fail_header_size(c);
    if (!c->name_at[c->n_headers]) c->name_at[c->n_headers] = c->text.len;
    return add_text(p, at, n);
}

static int on_header_field_complete(llhttp_t *p) {
    srv_conn *c = p->data;
    if (end_text(p)) return -1;
    if (!c->headers_done) c->value_at[c->n_headers] = c->text.len;
    return 0;
}

static int on_header_value_complete(llhttp_t *p) {
    srv_conn *c = p->data;
    if (end_text(p)) return -1;
    if (!c->headers_done) {
        c->n_headers++;
        if (c->n_headers < MAX_HEADERS) c->name_at[c->n_headers] = 0;
    }
    return 0;
}

static const char *header(const srv_conn *c, const char *name, int *count) {
    const char *found = NULL;
    int n = 0;
    for (size_t i = 0; i < c->n_headers; i++)
        if (!strcasecmp(c->text.p + c->name_at[i], name)) found = c->text.p + c->value_at[i], n++;
    if (count) *count = n;
    return found;
}

static int is_word(const char *value, const char *word) {
    size_t n = strlen(word);
    return !strncasecmp(value, word, n) && value[n + strspn(value + n, " \t")] == 0;
}

// the local names and the caller's allowed_hosts
static int name_listed(const srv *s, const char *value, size_t name) {
    static const char *const local[] = {"localhost", "127.0.0.1", "[::1]", NULL};
    const char *const *lists[] = {local, s->cfg.allowed_hosts};
    for (int i = 0; i < 2; i++)
        for (const char *const *h = lists[i]; h && *h; h++)
            if (strlen(*h) == name && !strncasecmp(value, *h, name)) return 1;
    return 0;
}

// A web page can make its own name resolve to 127.0.0.1 (DNS rebinding), but the browser then still sends that name.
// value is "name" or "name:port"; a port, when given, must be the listening one.
static int host_allowed(const srv *s, const char *value) {
    size_t len = strlen(value);
    while (len && (value[len - 1] == ' ' || value[len - 1] == '\t')) len--;
    const char *end = memchr(value, value[0] == '[' ? ']' : ':', len);
    size_t name = !end ? len : (size_t)(end - value) + (value[0] == '[');
    if (name < len) {
        char port[16];
        size_t n = (size_t)snprintf(port, sizeof port, ":%d", s->port);
        if (len - name != n || memcmp(value + name, port, n)) return 0;
    }
    return name_listed(s, value, name);
}

// A browser names the page that makes a request: "http://name" or "http://name:port", any port.
static int origin_allowed(const srv *s, const char *value) {
    if (strncasecmp(value, "http://", 7)) return 0;
    value += 7;
    size_t len = strlen(value);
    while (len && (value[len - 1] == ' ' || value[len - 1] == '\t')) len--;
    const char *end = memchr(value, value[0] == '[' ? ']' : ':', len);
    size_t name = !end ? len : (size_t)(end - value) + (value[0] == '[');
    if (name < len) {
        size_t digits = len - name - 1;
        if (value[name] != ':' || !digits || digits > 5 || strspn(value + name + 1, "0123456789") < digits ||
            strtol(value + name + 1, NULL, 10) > 65535)
            return 0;
    }
    return name_listed(s, value, name);
}

// The time taken depends on the length that was sent, not on how much of the key was right.
static int same_key(const char *key, const char *given, size_t n) {
    size_t len = strlen(key);
    unsigned diff = n != len;
    for (size_t i = 0; i < n; i++) diff |= (unsigned char)(given[i] ^ key[i % len]);
    return !diff;
}

// "Authorization: Bearer KEY" or "x-api-key: KEY"; one of them being right is enough
static int key_sent(const srv_conn *c) {
    int n, ok = 0;
    const char *v = header(c, "x-api-key", &n);
    if (n == 1) {
        size_t len = strlen(v);
        while (len && (v[len - 1] == ' ' || v[len - 1] == '\t')) len--;
        ok = same_key(c->s->cfg.api_key, v, len);
    }
    v = header(c, "Authorization", &n);
    if (n == 1 && !strncasecmp(v, "Bearer ", 7)) {
        v += 7 + strspn(v + 7, " ");
        size_t len = strlen(v);
        while (len && (v[len - 1] == ' ' || v[len - 1] == '\t')) len--;
        ok |= same_key(c->s->cfg.api_key, v, len);
    }
    return ok;
}

// GET and HEAD /health need no key, so that a start-up probe works without one.
// When web_enabled is set, GET and HEAD / and safe /web/* paths load the console shell without a key.
static int open_to_all(const srv *s, const llhttp_t *p, const char *target) {
    if (p->method != HTTP_GET && p->method != HTTP_HEAD) return 0;
    size_t n = strcspn(target, "?");
    if (n == 7 && !strncmp(target, "/health", 7)) return 1;
    if (!s->cfg.web_enabled) return 0;
    if (n == 1 && target[0] == '/') return 1;
    if (n > 5 && !strncmp(target, "/web/", 5)) {
        if (strstr(target, "..")) return 0;
        if (memchr(target, '\\', n) || memchr(target, '%', n)) return 0;
        return 1;
    }
    return 0;
}

static int on_headers_complete(llhttp_t *p) {
    srv_conn *c = p->data;
    c->headers_done = 1;
    c->http11 = p->http_major == 1 && p->http_minor == 1;
    c->head = p->method == HTTP_HEAD;
    if (p->http_major != 1 || p->http_minor > 1)
        return fail(c, 400, "invalid_request", "This HTTP version is not supported.", "Use HTTP/1.1.");
    if (p->method == HTTP_CONNECT)
        return fail(c, 400, "invalid_request", "CONNECT is not supported.", "This server is not a proxy.");
    // The absolute form ("GET http://name/path") carries a second host name; only proxies are sent it.
    const char *target = c->text.p + c->target_at;
    if (target[0] != '/' && !(p->method == HTTP_OPTIONS && !strcmp(target, "*")))
        return fail(c, 400, "invalid_request", "The request target must be a path.", "This server is not a proxy.");
    int n;
    const char *host = header(c, "Host", &n);
    if (n > 1 || (c->http11 && n == 0))
        return fail(c, 400, "invalid_request", "The request needs exactly one Host header.", "Send one Host header.");
    if (c->tcp && (!host || !host_allowed(c->s, host)))
        return fail(c, 421, "invalid_request", "This server does not answer for the name in the Host header.",
                    "Use localhost, 127.0.0.1 or [::1], or add the name to the server's allowed_hosts setting.");
    const char *origin = header(c, "Origin", &n);
    if (c->tcp && origin && (n > 1 || !origin_allowed(c->s, origin)))
        return fail(c, 403, "invalid_request", "This server does not take requests from that web page.",
                    "Use a page on localhost, or add its name to the server's allowed_hosts setting.");
    if (c->tcp && c->s->cfg.api_key && !open_to_all(c->s, p, target) && !key_sent(c))
        return fail(c, 401, "authentication", "The API key is missing or wrong.",
                    "Send the key as Authorization: Bearer KEY or as x-api-key: KEY.");
    const char *te = header(c, "Transfer-Encoding", &n);
    if (te && (n > 1 || !c->http11 || !is_word(te, "chunked")))
        return fail(c, 400, "invalid_request", "This Transfer-Encoding is not supported.", "Send chunked or Content-Length.");
    if ((p->flags & F_CONTENT_LENGTH) && p->content_length > c->s->cfg.max_body_bytes) return fail_body_size(c);
    p->upgrade = 0;  // an offer to change protocols is ignored, as RFC 9110 allows
    const char *expect = header(c, "Expect", NULL);
    if (expect && c->http11 && is_word(expect, "100-continue") && (te || p->content_length > 0)) {
        static const char go_on[] = "HTTP/1.1 100 Continue\r\n\r\n";
        if (out_reserve(c, sizeof go_on - 1) || out_add(c, go_on, sizeof go_on - 1)) return fail_memory(c);
        flush(c);
    }
    return 0;
}

static int on_body(llhttp_t *p, const char *at, size_t n) {
    srv_conn *c = p->data;
    if (n > c->s->cfg.max_body_bytes - c->body.len) return fail_body_size(c);
    return buf_add(&c->body, at, n) ? fail_memory(c) : 0;
}

static int on_message_complete(llhttp_t *p) {
    srv_conn *c = p->data;
    c->complete = 1;
    return HPE_PAUSED;  // the next request waits until this one is answered
}

static const llhttp_settings_t settings = {
    .on_message_begin = on_message_begin,
    .on_method = add_text,
    .on_method_complete = on_method_complete,
    .on_url = add_text,
    .on_url_complete = on_url_complete,
    .on_header_field = on_header_field,
    .on_header_field_complete = on_header_field_complete,
    .on_header_value = add_text,
    .on_header_value_complete = on_header_value_complete,
    .on_headers_complete = on_headers_complete,
    .on_body = on_body,
    .on_message_complete = on_message_complete,
};

static void next_request(srv_conn *c) {
    llhttp_reset(&c->parser);
    c->started = c->headers_done = c->complete = c->url_done = 0;
    c->head = c->http11 = 0;
    c->state = READING;
    c->since = now_ms();
    // a large body's memory is not kept for an idle connection
    if (c->body.cap > 65536) {
        free(c->body.p);
        c->body = (buf){0};
    }
}

static void dispatch(srv_conn *c) {
    c->close_after = !llhttp_should_keep_alive(&c->parser);
    if (buf_add(&c->body, "", 0)) {
        c->state = DEAD;
        return;
    }
    srv_header h[MAX_HEADERS];
    for (size_t i = 0; i < c->n_headers; i++)
        h[i] = (srv_header){c->text.p + c->name_at[i], c->text.p + c->value_at[i]};
    srv_request r = {
        .method = c->text.p + c->method_at,
        .target = c->text.p + c->target_at,
        .headers = h,
        .n_headers = c->n_headers,
        .body = c->body.p,
        .body_len = c->body.len,
    };
    c->state = WAITING;
    c->since = now_ms();
    c->s->cfg.handler(c, &r, c->s->cfg.user);
}

// Parses what has been received, up to the end of one request.
static void parse(srv_conn *c) {
    while (c->state == READING && c->in_off < c->in_len) {
        // Headers go in one byte at a time, so that their limit counts every byte received, padding included.
        size_t n = c->headers_done ? c->in_len - c->in_off : 1;
        const char *at = c->in + c->in_off;
        if (!c->started && *at != '\r' && *at != '\n') {
            c->started = 1;
            c->since = now_ms();
        }
        int in_headers = !c->headers_done;
        llhttp_errno_t e = llhttp_execute(&c->parser, at, n);
        int whole = e == HPE_PAUSED && c->complete;
        if (e != HPE_OK && !whole) {
            if (!c->fail_status) fail(c, 400, "invalid_request", "The request is not valid HTTP.", "Check the client.");
        } else {
            if (whole) n = (size_t)(llhttp_get_error_pos(&c->parser) - at);
            c->in_off += n;
            if (in_headers) {
                if (c->started && c->header_bytes++ > c->s->cfg.max_header_bytes) fail_header_size(c);
            } else {
                // chunk framing, extensions and trailers are bounded too, in proportion to the body they carry
                c->body_wire_bytes += n;
                if (c->body_wire_bytes > c->body.len &&
                    c->body_wire_bytes - c->body.len > c->s->cfg.max_header_bytes + 8 * c->body.len)
                    fail_body_size(c);
            }
        }
        if (c->fail_status)
            refuse(c, c->fail_status, c->fail_type, c->fail_message, c->fail_hint);
        else if (whole)
            dispatch(c);
    }
}

// ---- connections

static void receive(srv_conn *c) {
    if (c->in_off) {
        memmove(c->in, c->in + c->in_off, c->in_len - c->in_off);
        c->in_len -= c->in_off;
        c->in_off = 0;
    }
    if (c->in_len == IN_CAP) return;
    ssize_t n = recv(c->fd, c->in + c->in_len, IN_CAP - c->in_len, 0);
    if (n > 0) {
        if (c->state != LINGER) c->in_len += (size_t)n;
    } else if (n == 0) {
        c->rd_eof = 1;
    } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
        c->state = DEAD;
    }
}

// Everything that can be done without waiting.
static void advance(srv_conn *c) {
    for (;;) {
        flush(c);
        if (c->state == FLUSHING && !unsent(c)) {
            if (!c->close_after) {
                next_request(c);
            } else {
                shutdown(c->fd, SHUT_WR);
                c->state = c->rd_eof ? DEAD : LINGER;
                c->in_off = c->in_len = 0;
                c->since = now_ms();
            }
            continue;
        }
        if (c->state == READING && !unsent(c)) {
            if (c->in_off < c->in_len) {
                parse(c);
                continue;
            }
            if (c->rd_eof) c->state = DEAD;
        }
        if (c->state == LINGER && c->rd_eof) c->state = DEAD;
        return;
    }
}

static void conn_free(srv_conn *c) {
    if (c->close_cb) {
        void (*cb)(void *) = c->close_cb;
        c->close_cb = NULL;
        cb(c->close_user);
    }
    close(c->fd);
    free(c->text.p);
    free(c->body.p);
    free(c->out.p);
    free(c);
}

static void accept_one(srv *s, int listen_fd) {
    int fd = accept4(listen_fd, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
    if (fd < 0) {
        if (errno == EMFILE || errno == ENFILE || errno == ENOBUFS || errno == ENOMEM)
            s->accept_paused_until = now_ms() + ACCEPT_PAUSE_MS;
        return;
    }
    if (listen_fd == s->tcp_fd) {
        int one = 1;  // streamed events are small and should leave at once
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    }
    int used = 0, free_slot = -1;
    for (int i = 0; i < s->n_slots; i++) {
        if (!s->conns[i])
            free_slot = i;
        else if (!s->conns[i]->rejected)
            used++;
    }
    srv_conn *c = free_slot >= 0 ? calloc(1, sizeof *c) : NULL;
    if (!c) {
        close(fd);
        return;
    }
    c->s = s;
    c->fd = fd;
    c->tcp = listen_fd == s->tcp_fd;
    c->state = READING;
    c->since = c->progress = now_ms();
    llhttp_init(&c->parser, HTTP_REQUEST, &settings);
    new_request_id(c);
    c->parser.data = c;
    s->conns[free_slot] = c;
    if (used >= s->cfg.max_connections) {
        c->rejected = 1;
        c->http11 = 1;
        refuse(c, 429, "busy", "The server has too many connections.", "Close idle connections or try again later.");
        advance(c);
    }
}

// The next moment at which time alone changes this connection; LLONG_MAX for never.
static long long deadline(const srv_conn *c) {
    const srv_config *cfg = &c->s->cfg;
    long long d = LLONG_MAX;
    if (unsent(c)) d = c->progress + cfg->write_timeout_ms;
    long long t = LLONG_MAX;
    if (c->state == READING && !unsent(c)) t = c->since + (c->started ? cfg->request_timeout_ms : cfg->idle_timeout_ms);
    if (c->state == LINGER) t = c->since + LINGER_MS;
    if (c->state == WAITING && c->streaming && !unsent(c)) t = c->last_event + cfg->sse_keepalive_ms;
    return t < d ? t : d;
}

static void expire(srv_conn *c, long long now) {
    if (c->state == DEAD || now < deadline(c)) return;
    if (unsent(c)) {
        c->state = DEAD;
    } else if (c->state == READING && c->started) {
        c->http11 = 1;
        refuse(c, 408, "invalid_request", "The request took too long to arrive.", "Send the whole request at once.");
        advance(c);
    } else if (c->state == WAITING) {
        stream_write(c, ": keep-alive\n\n", 14);
    } else {
        c->state = DEAD;
    }
}

static void sweep(srv *s) {
    for (int i = 0; i < s->n_slots; i++)
        if (s->conns[i] && s->conns[i]->state == DEAD) {
            conn_free(s->conns[i]);
            s->conns[i] = NULL;
        }
}

int srv_poll(srv *s, int max_wait_ms) {
    // answers given since the last round may have freed a connection for its next request
    for (int i = 0; i < s->n_slots; i++)
        if (s->conns[i]) advance(s->conns[i]);
    sweep(s);

    long long now = now_ms(), wake = LLONG_MAX;
    nfds_t n = 0;
    int listeners[2] = {s->tcp_fd, s->unix_fd};
    if (now >= s->accept_paused_until) {
        for (int i = 0; i < 2; i++)
            if (listeners[i] >= 0) s->fd_conn[n] = NULL, s->fds[n++] = (struct pollfd){.fd = listeners[i], .events = POLLIN};
    } else {
        wake = s->accept_paused_until;
    }
    if (s->watch_fd >= 0) s->fd_conn[n] = NULL, s->fds[n++] = (struct pollfd){.fd = s->watch_fd, .events = POLLIN};
    for (int i = 0; i < s->n_slots; i++) {
        srv_conn *c = s->conns[i];
        if (!c) continue;
        short ev = 0;
        if (!c->rd_eof && (c->state == LINGER || c->in_len - c->in_off < IN_CAP)) ev |= POLLIN;
        if (unsent(c)) ev |= POLLOUT;
        // while the handler works, the client closing means: cancel
        if (c->state == WAITING) ev |= POLLRDHUP;
        s->fd_conn[n] = c;
        s->fds[n++] = (struct pollfd){.fd = c->fd, .events = ev};
        long long d = deadline(c);
        if (d < wake) wake = d;
    }

    int wait = max_wait_ms;
    if (wake != LLONG_MAX) {
        long long left = wake > now ? wake - now : 0;
        if (left > INT_MAX) left = INT_MAX;
        if (wait < 0 || left < wait) wait = (int)left;
    }
    if (poll(s->fds, n, wait) < 0) return errno == EINTR ? 0 : -1;

    for (nfds_t i = 0; i < n; i++) {
        short got = s->fds[i].revents;
        if (!got) continue;
        srv_conn *c = s->fd_conn[i];
        if (!c) {
            if (s->fds[i].fd != s->watch_fd) accept_one(s, s->fds[i].fd);
            continue;
        }
        if (got & (POLLERR | POLLNVAL)) c->state = DEAD;
        if (c->state == WAITING && (got & (POLLHUP | POLLRDHUP))) c->state = DEAD;
        if (c->state != DEAD && (got & (POLLIN | POLLHUP)) && !c->rd_eof) receive(c);
        if (c->state != DEAD) advance(c);
    }
    now = now_ms();
    for (int i = 0; i < s->n_slots; i++)
        if (s->conns[i]) expire(s->conns[i], now);
    sweep(s);
    return 0;
}

// ---- listeners

void srv_config_defaults(srv_config *cfg) {
    *cfg = (srv_config){
        .host = "127.0.0.1",
        .port = 8080,
        .max_header_bytes = 16 * 1024,
        .max_body_bytes = 32 * 1024 * 1024,
        .max_output_bytes = 4 * 1024 * 1024,
        .max_connections = 32,
        .idle_timeout_ms = 60000,
        .request_timeout_ms = 30000,
        .write_timeout_ms = 30000,
        .sse_keepalive_ms = 10000,
        .web_enabled = 1,
    };
}

int srv_default_unix_path(char *out, size_t n) {
    const char *dir = getenv("XDG_RUNTIME_DIR");
    if (!dir || dir[0] != '/') return -1;
    int len = snprintf(out, n, "%s/sluice/server.sock", dir);
    return len < 0 || (size_t)len >= n ? -1 : 0;
}

__attribute__((format(printf, 3, 4))) static int say(char *err, size_t n, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, n, fmt, ap);
    va_end(ap);
    return -1;
}

static int is_loopback(const struct sockaddr *a) {
    if (a->sa_family == AF_INET) return ntohl(((const struct sockaddr_in *)(const void *)a)->sin_addr.s_addr) >> 24 == 127;
    const struct in6_addr *six = &((const struct sockaddr_in6 *)(const void *)a)->sin6_addr;
    return IN6_IS_ADDR_LOOPBACK(six) || (IN6_IS_ADDR_V4MAPPED(six) && six->s6_addr[12] == 127);
}

static int listen_tcp(srv *s, char *err, size_t errn) {
    const char *host = s->cfg.host;
    char port[16];
    snprintf(port, sizeof port, "%d", s->cfg.port);
    struct addrinfo hints = {.ai_flags = AI_NUMERICHOST | AI_NUMERICSERV | AI_PASSIVE, .ai_socktype = SOCK_STREAM}, *ai;
    if (s->cfg.port < 0 || s->cfg.port > 65535) return say(err, errn, "port %d is not between 0 and 65535", s->cfg.port);
    int e = getaddrinfo(host, port, &hints, &ai);
    if (e) return say(err, errn, "'%s' is not a numeric IP address: %s", host, gai_strerror(e));
    s->open_bind = !is_loopback(ai->ai_addr);
    if (s->open_bind && !s->cfg.api_key && !s->cfg.allow_open_bind) {
        freeaddrinfo(ai);
        return say(err, errn,
                   "refusing to listen on %s without an API key: other machines on the network could use the server. Set an "
                   "API key, or set allow_open_bind to start without one",
                   host);
    }
    int fd = socket(ai->ai_family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0), one = 1;
    struct sockaddr_storage got;
    socklen_t got_len = sizeof got;
    if (fd < 0 || setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one) || bind(fd, ai->ai_addr, ai->ai_addrlen) ||
        listen(fd, 64) || getsockname(fd, (struct sockaddr *)&got, &got_len)) {
        say(err, errn, "cannot listen on %s port %d: %s", host, s->cfg.port,
            errno == EADDRINUSE ? "the address is in use (another server?)" : strerror(errno));
        if (fd >= 0) close(fd);
        freeaddrinfo(ai);
        return -1;
    }
    freeaddrinfo(ai);
    s->port = ntohs(got.ss_family == AF_INET6 ? ((struct sockaddr_in6 *)&got)->sin6_port
                                              : ((struct sockaddr_in *)&got)->sin_port);
    s->tcp_fd = fd;
    return 0;
}

// The socket's directory is private to the user, a lock file beside the socket says that a server of ours is running,
// and only a socket of ours that nobody answers is removed.
static int listen_unix(srv *s, char *err, size_t errn) {
    const char *path = s->cfg.unix_path;
    struct sockaddr_un a = {.sun_family = AF_UNIX};
    if (!*path || strlen(path) >= sizeof a.sun_path)
        return say(err, errn, "the socket path '%s' is empty or too long (at most %zu bytes)", path, sizeof a.sun_path - 1);
    strcpy(a.sun_path, path);

    char dir[sizeof a.sun_path], lock[sizeof a.sun_path + 8];
    strcpy(dir, path);
    char *slash = strrchr(dir, '/');
    if (!slash)
        strcpy(dir, ".");
    else if (slash == dir)
        dir[1] = 0;
    else
        *slash = 0;
    struct stat st;
    if (mkdir(dir, 0700) == 0) {
        if (chmod(dir, 0700)) return say(err, errn, "cannot set the mode of %s: %s", dir, strerror(errno));
    } else if (errno != EEXIST) {
        return say(err, errn, "cannot create the directory %s: %s", dir, strerror(errno));
    }
    if (lstat(dir, &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 077))
        return say(err, errn, "%s must be a directory of yours with mode 0700", dir);

    snprintf(lock, sizeof lock, "%s.lock", path);
    s->lock_fd = open(lock, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (s->lock_fd < 0) return say(err, errn, "cannot open the lock file %s: %s", lock, strerror(errno));
    if (flock(s->lock_fd, LOCK_EX | LOCK_NB))
        return say(err, errn, "a server is already running on %s (%s is locked)", path, lock);

    if (lstat(path, &st) == 0) {
        if (!S_ISSOCK(st.st_mode)) return say(err, errn, "%s exists and is not a socket; remove it or choose another path", path);
        if (st.st_uid != geteuid()) return say(err, errn, "%s belongs to another user", path);
        int probe = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (probe < 0) return say(err, errn, "cannot create a socket: %s", strerror(errno));
        int answered = connect(probe, (struct sockaddr *)&a, sizeof a) == 0;
        int why = errno;
        close(probe);
        if (answered || why != ECONNREFUSED) return say(err, errn, "another program is already listening on %s", path);
        if (unlink(path)) return say(err, errn, "cannot remove the stale socket %s: %s", path, strerror(errno));
    } else if (errno != ENOENT) {
        return say(err, errn, "cannot look at %s: %s", path, strerror(errno));
    }

    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return say(err, errn, "cannot create a socket: %s", strerror(errno));
    if (bind(fd, (struct sockaddr *)&a, sizeof a)) {
        say(err, errn, "cannot create the socket %s: %s", path, strerror(errno));
        close(fd);
        return -1;
    }
    // before listen(): nobody can connect while the mode is still the umask's (the directory is private anyway)
    if (chmod(path, 0600) || listen(fd, 64) || lstat(path, &st)) {
        say(err, errn, "cannot listen on %s: %s", path, strerror(errno));
        close(fd);
        unlink(path);
        return -1;
    }
    strcpy(s->unix_path, path);
    s->unix_dev = st.st_dev;
    s->unix_ino = st.st_ino;
    s->unix_fd = fd;
    return 0;
}

srv *srv_create(const srv_config *cfg, char *err, size_t errn) {
    if (!cfg->handler || (!cfg->host && !cfg->unix_path) || cfg->max_connections < 1 || cfg->max_connections > 4096 ||
        cfg->idle_timeout_ms < 1 || cfg->request_timeout_ms < 1 || cfg->write_timeout_ms < 1 || cfg->sse_keepalive_ms < 1) {
        say(err, errn, "the server configuration is incomplete: a handler, a listener, limits and timeouts are needed");
        return NULL;
    }
    if (cfg->api_key && !*cfg->api_key) {
        say(err, errn, "the api_key is empty: give a key, or none at all");
        return NULL;
    }
    srv *s = calloc(1, sizeof *s);
    if (!s) {
        say(err, errn, "out of memory");
        return NULL;
    }
    s->cfg = *cfg;
    s->tcp_fd = s->unix_fd = s->lock_fd = s->watch_fd = -1;
    s->n_slots = cfg->max_connections + EXTRA_REJECTS;
    s->conns = calloc((size_t)s->n_slots, sizeof *s->conns);
    s->fds = calloc((size_t)s->n_slots + 3, sizeof *s->fds);
    s->fd_conn = calloc((size_t)s->n_slots + 3, sizeof *s->fd_conn);
    if (!s->conns || !s->fds || !s->fd_conn) {
        say(err, errn, "out of memory");
    } else if ((!cfg->host || listen_tcp(s, err, errn) == 0) && (!cfg->unix_path || listen_unix(s, err, errn) == 0)) {
        if (s->open_bind)
            fprintf(cfg->log ? cfg->log : stderr,
                    "warning: listening on %s port %d: other machines on the network can reach this server, and the "
                    "traffic is not encrypted. %s\n",
                    cfg->host, s->port,
                    cfg->api_key ? "They need the API key." : "Anyone who reaches it can use it. Set an API key.");
        return s;
    }
    srv_destroy(s);
    return NULL;
}

void srv_destroy(srv *s) {
    if (!s) return;
    for (int i = 0; s->conns && i < s->n_slots; i++)
        if (s->conns[i]) conn_free(s->conns[i]);
    if (s->tcp_fd >= 0) close(s->tcp_fd);
    if (s->unix_fd >= 0) {
        struct stat st;
        if (lstat(s->unix_path, &st) == 0 && st.st_dev == s->unix_dev && st.st_ino == s->unix_ino) unlink(s->unix_path);
        close(s->unix_fd);
    }
    // the lock file stays: removing it would let two servers lock two different files
    if (s->lock_fd >= 0) close(s->lock_fd);
    free(s->conns);
    free(s->fds);
    free(s->fd_conn);
    free(s);
}

int srv_tcp_port(const srv *s) { return s->port; }

int srv_is_tcp(const srv_conn *c) { return c->tcp; }

void srv_watch(srv *s, int fd) { s->watch_fd = fd; }
