#define _GNU_SOURCE
// The server's status, asked for without waiting (docs/dev/agent.md, "The status"): one request at a time over a socket that
// never blocks, moved on a little at each turn of the screen's loop. HTTP/1.0 is asked for, so that the answer is not chunked and
// ends where the connection does. What a server says is untrusted: numbers are taken when they are whole or real and not
// negative, texts are cut and have their control characters replaced.
#include "status.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "yyjson.h"

#define MAX_ANSWER 65536

enum { S_IDLE, S_CONNECTING, S_SENDING, S_READING };

struct status_poll {
    endpoint ep;
    char api_key[520];
    int state, fd, want_now;
    long long started, last_started;  // last_started: negative before the first request
    char request[1200];
    size_t req_len, sent;
    char *buf;
    size_t len, cap;
    status_data d;
};

static void absent(status_data *d) {
    memset(d, 0, sizeof *d);
    d->speed_live = d->speed_last = d->speed_prompt = d->hit_rate = -1;
    d->ctx_used = d->ctx_limit = d->cache_size = d->cache_target = d->mem_available = d->mem_limit = d->gpu_clock = d->queue_waiting = -1;
    d->draft_max = d->drafted = d->accepted = -1;
    d->gpu_throttled = -1;
}

static void text_of(yyjson_val *v, char *out, size_t n) {
    const char *s = yyjson_get_str(v);
    size_t i = 0;
    for (; s && s[i] && i + 1 < n; i++) out[i] = (unsigned char)s[i] < 0x20 || s[i] == 0x7f ? '?' : s[i];
    out[i] = 0;
}

static double real_of(yyjson_val *v) { return yyjson_is_num(v) && yyjson_get_num(v) >= 0 && yyjson_get_num(v) < 1e15 ? yyjson_get_num(v) : -1; }

static long long count_of(yyjson_val *v) {
    if (!yyjson_is_uint(v)) return -1;  // a whole number that is not negative
    const unsigned long long x = yyjson_get_uint(v);
    return x < 1000000000000000ull ? (long long)x : -1;
}

int status_parse(const char *json, size_t len, status_data *out) {
    absent(out);
    yyjson_doc *doc = yyjson_read(json, len, 0);
    yyjson_val *root = yyjson_doc_get_root(doc);
    // an object with some of the parts of a status; any other answer (nothing, {}, a page) is not one
    static const char *const parts[] = {"api_version", "state", "model", "context", "speed", "expert_cache", "memory", "gpu", "thinking", "drafting", "queue"};
    int known = 0;
    for (size_t i = 0; yyjson_is_obj(root) && i < sizeof parts / sizeof *parts; i++) known |= yyjson_obj_get(root, parts[i]) != NULL;
    if (!known) {
        yyjson_doc_free(doc);
        return 0;
    }
    text_of(yyjson_obj_get(root, "state"), out->state, sizeof out->state);
    yyjson_val *o = yyjson_obj_get(root, "model");
    text_of(yyjson_obj_get(o, "file"), out->model_file, sizeof out->model_file);
    text_of(yyjson_obj_get(o, "quantization"), out->quantization, sizeof out->quantization);
    o = yyjson_obj_get(root, "context");
    out->ctx_used = count_of(yyjson_obj_get(o, "used"));
    out->ctx_limit = count_of(yyjson_obj_get(o, "limit"));
    o = yyjson_obj_get(root, "speed");
    out->speed_live = real_of(yyjson_obj_get(o, "generation_live"));
    out->speed_last = real_of(yyjson_obj_get(o, "generation_last"));
    out->speed_prompt = real_of(yyjson_obj_get(o, "prompt_last"));
    o = yyjson_obj_get(root, "expert_cache");
    out->cache_size = count_of(yyjson_obj_get(o, "size_bytes"));
    out->cache_target = count_of(yyjson_obj_get(o, "target_bytes"));
    out->hit_rate = real_of(yyjson_obj_get(o, "hit_rate"));
    if (out->hit_rate > 100) out->hit_rate = -1;
    text_of(yyjson_obj_get(o, "phase"), out->cache_phase, sizeof out->cache_phase);
    o = yyjson_obj_get(root, "memory");
    out->mem_available = count_of(yyjson_obj_get(o, "available_bytes"));
    out->mem_limit = count_of(yyjson_obj_get(o, "cgroup_limit_bytes"));
    o = yyjson_obj_get(root, "gpu");
    out->gpu_clock = count_of(yyjson_obj_get(o, "clock_mhz"));
    if (yyjson_is_bool(yyjson_obj_get(o, "throttled"))) out->gpu_throttled = yyjson_get_bool(yyjson_obj_get(o, "throttled"));
    text_of(yyjson_obj_get(o, "throttle_reasons"), out->throttle_reasons, sizeof out->throttle_reasons);
    text_of(yyjson_obj_get(yyjson_obj_get(root, "thinking"), "default"), out->thinking_default, sizeof out->thinking_default);
    o = yyjson_obj_get(root, "drafting");
    out->draft_max = count_of(yyjson_obj_get(o, "max"));
    out->drafted = count_of(yyjson_obj_get(o, "drafted"));
    out->accepted = count_of(yyjson_obj_get(o, "accepted"));
    out->queue_waiting = count_of(yyjson_obj_get(yyjson_obj_get(root, "queue"), "waiting"));
    out->extension = 1;
    yyjson_doc_free(doc);
    return 1;
}

status_poll *status_poll_new(const endpoint *ep, const char *api_key) {
    status_poll *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->ep = *ep;
    if (api_key) snprintf(p->api_key, sizeof p->api_key, "%s", api_key);
    p->fd = -1;
    p->last_started = -1;
    absent(&p->d);
    return p;
}

static void close_request(status_poll *p) {
    if (p->fd >= 0) close(p->fd);
    p->fd = -1;
    p->state = S_IDLE;
    free(p->buf);
    p->buf = NULL;
    p->len = p->cap = 0;
}

void status_poll_free(status_poll *p) {
    if (!p) return;
    close_request(p);
    free(p);
}

void status_poll_now(status_poll *p) {
    if (p) p->want_now = 1;
}

int status_poll_busy(const status_poll *p) { return p && p->state != S_IDLE; }

const status_data *status_poll_data(const status_poll *p) { return &p->d; }

// the request did not give a status: it is said once, and the values are gone (a number of before is no longer true)
static int fail(status_poll *p) {
    close_request(p);
    const int changed = !p->d.unavailable || p->d.extension;
    const unsigned long serial = p->d.serial;
    absent(&p->d);
    p->d.unavailable = 1;
    p->d.serial = serial;
    return changed;
}

// what the answer was, when it is all there
static int finish(status_poll *p) {
    int code = 0;
    const char *body = NULL;
    if (p->buf && p->len > 12 && !strncmp(p->buf, "HTTP/1.", 7)) {
        code = atoi(p->buf + 9);
        const char *end = memmem(p->buf, p->len, "\r\n\r\n", 4);
        if (end) body = end + 4;
    }
    status_data nd;
    absent(&nd);
    int ok = 0, plain = 0;  // plain: a server that has no status; not an error
    if (code == 404) {
        plain = 1;
    } else if (code == 200 && body) {
        ok = status_parse(body, p->len - (size_t)(body - p->buf), &nd);
        plain = !ok;  // an answer that is no status object (and valid JSON or not, there is nothing to show)
    }
    if (!ok && !plain) return fail(p);
    close_request(p);
    nd.unavailable = 0;
    nd.answered = 1;
    nd.serial = p->d.serial;
    if (!memcmp(&nd, &p->d, sizeof nd)) return 0;
    nd.serial = p->d.serial + 1;
    p->d = nd;
    return 1;
}

static int advance(status_poll *p) {
    for (;;) {
        if (p->state == S_CONNECTING) {
            struct pollfd pf = {.fd = p->fd, .events = POLLOUT};
            if (poll(&pf, 1, 0) <= 0) return 0;
            int err = 0;
            socklen_t n = sizeof err;
            if (getsockopt(p->fd, SOL_SOCKET, SO_ERROR, &err, &n) || err) return fail(p);
            p->state = S_SENDING;
        } else if (p->state == S_SENDING) {
            const ssize_t k = send(p->fd, p->request + p->sent, p->req_len - p->sent, MSG_NOSIGNAL);
            if (k < 0) return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR ? 0 : fail(p);
            p->sent += (size_t)k;
            if (p->sent == p->req_len) p->state = S_READING;
        } else if (p->state == S_READING) {
            char chunk[4096];
            const ssize_t k = recv(p->fd, chunk, sizeof chunk, 0);
            if (k < 0) return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR ? 0 : fail(p);
            if (k == 0) return finish(p);  // the answer ends where the connection does
            if (p->len + (size_t)k > MAX_ANSWER) return fail(p);
            if (p->len + (size_t)k + 1 > p->cap) {
                const size_t cap = 2 * (p->len + (size_t)k) + 512;
                char *grown = realloc(p->buf, cap);
                if (!grown) return fail(p);
                p->buf = grown;
                p->cap = cap;
            }
            memcpy(p->buf + p->len, chunk, (size_t)k);
            p->len += (size_t)k;
            p->buf[p->len] = 0;
        } else {
            return 0;
        }
    }
}

static int begin(status_poll *p, long long now) {
    const endpoint *ep = &p->ep;
    char host[300];
    if (ep->is_unix)
        snprintf(host, sizeof host, "localhost");
    else
        snprintf(host, sizeof host, "%.250s:%d", ep->host, ep->port);
    p->req_len = (size_t)snprintf(p->request, sizeof p->request,
                                  "GET /v1/sluice/status HTTP/1.0\r\nHost: %s\r\nAccept: application/json\r\nConnection: close\r\n%s%s%s\r\n", host,
                                  !ep->is_unix && *p->api_key ? "Authorization: Bearer " : "", !ep->is_unix && *p->api_key ? p->api_key : "",
                                  !ep->is_unix && *p->api_key ? "\r\n" : "");
    if (p->req_len >= sizeof p->request) return fail(p);
    p->sent = 0;
    p->started = p->last_started = now;
    struct sockaddr_un un;
    const struct sockaddr *to;
    socklen_t to_len;
    int family;
    if (ep->is_unix) {
        memset(&un, 0, sizeof un);
        un.sun_family = AF_UNIX;
        snprintf(un.sun_path, sizeof un.sun_path, "%s", ep->path);
        to = (const struct sockaddr *)&un;
        to_len = sizeof un;
        family = AF_UNIX;
    } else {
        if (ep->n_addr < 1) return fail(p);
        to = (const struct sockaddr *)&ep->addr[0];
        to_len = ep->addr_len[0];
        family = ep->addr[0].ss_family;
    }
    p->fd = socket(family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (p->fd < 0) return fail(p);
    if (!connect(p->fd, to, to_len))
        p->state = S_SENDING;
    else if (errno == EINPROGRESS)
        p->state = S_CONNECTING;
    else
        return fail(p);
    return 0;
}

int status_poll_step(status_poll *p, long long now, int gap_ms) {
    int changed = 0;
    if (p->state != S_IDLE) {
        if (now - p->started > STATUS_TIMEOUT_MS)
            changed |= fail(p);
        else
            changed |= advance(p);
    }
    if (p->state == S_IDLE) {
        const int spaced = p->last_started < 0 || now - p->last_started >= STATUS_MIN_GAP_MS;
        const int due = p->last_started < 0 || now - p->last_started >= gap_ms || p->want_now;
        if (spaced && due) {
            p->want_now = 0;
            changed |= begin(p, now);
            if (p->state != S_IDLE) changed |= advance(p);
        }
    }
    return changed;
}
