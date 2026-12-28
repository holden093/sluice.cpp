#define _GNU_SOURCE
#include "client.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "llhttp.h"
#include "sse.h"
#include "yyjson.h"

#define MAX_ERROR_BODY 65536
#define MAX_PAGE_BODY (1 << 20)
#define CONNECT_S 10

typedef struct {
    const agent_handlers *h;
    agent_result *res;
    llhttp_t http;
    sse events;
    char field[32], value[96];
    size_t field_len, value_len;
    int in_value;
    int is_stream;
    char retry_after[16];
    char *body;  // of an error answer
    size_t body_len;
    int ended;   // nothing more to read
    int page;    // a plain answer: the body is kept, whatever the status
    long long req_start_ms, first_tok_ms;
} reply;

static long long now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

static void failed(agent_result *res, agent_status status, const char *what) {
    res->status = status;
    snprintf(res->error, sizeof res->error, "%s", what);
}

// ---- the reply

// The server's own words, its hint, what the user of this program can do, and the status.
static void server_error(reply *r, yyjson_val *error, int status) {
    const char *message = yyjson_get_str(yyjson_obj_get(error, "message"));
    const char *hint = yyjson_get_str(yyjson_obj_get(error, "hint"));
    if (!message) message = yyjson_get_str(error);
    const char *advice = status == 401   ? " This server needs an API key: give its file with --api-key-file."
                         : status == 403 ? " The server refused this client."
                         : status == 404 && !message ? " Is the URL that of an OpenAI-style server?"
                                                     : "";
    char where[48] = "", wait[48] = "";
    if (status != 200) snprintf(where, sizeof where, " (HTTP %d)", status);
    if (*r->retry_after) snprintf(wait, sizeof wait, " Try again in %s s.", r->retry_after);
    const char *type = yyjson_get_str(yyjson_obj_get(error, "type"));
    r->res->context_full = type && !strcmp(type, "context_full");
    r->res->status = AG_SERVER;
    snprintf(r->res->error, sizeof r->res->error, "%.350s%s%.200s%s%s%s", message ? message : "The server reported an error.",
             hint ? " " : "", hint ? hint : "", advice, wait, where);
    r->ended = 1;
}

static void tool_calls(reply *r, yyjson_val *calls) {
    size_t i, max;
    yyjson_val *call;
    yyjson_arr_foreach(calls, i, max, call) {
        yyjson_val *index = yyjson_obj_get(call, "index"), *fn = yyjson_obj_get(call, "function");
        const char *args = yyjson_get_str(yyjson_obj_get(fn, "arguments"));
        if (r->h->tool_call)
            r->h->tool_call(r->h->user, yyjson_is_int(index) ? yyjson_get_int(index) : (int)i,
                            yyjson_get_str(yyjson_obj_get(call, "id")), yyjson_get_str(yyjson_obj_get(fn, "name")),
                            args ? args : "");
    }
}

static int on_event(void *user, const char *event, const char *data, size_t len) {
    (void)event;
    reply *r = user;
    if (!strcmp(data, "[DONE]")) {
        r->ended = 1;
        return 1;
    }
    yyjson_doc *d = yyjson_read(data, len, 0);
    yyjson_val *root = yyjson_doc_get_root(d);
    if (!yyjson_is_obj(root)) {
        yyjson_doc_free(d);
        failed(r->res, AG_CONNECTION, "The server sent a piece of the reply that this program cannot read.");
        r->ended = 1;
        return 1;
    }
    yyjson_val *error = yyjson_obj_get(root, "error");
    if (error && !yyjson_is_null(error)) {
        server_error(r, error, 200);
        yyjson_doc_free(d);
        return 1;
    }
    yyjson_val *usage = yyjson_obj_get(root, "usage");
    if (yyjson_is_obj(usage)) {
        r->res->prompt_tokens = yyjson_get_sint(yyjson_obj_get(usage, "prompt_tokens"));
        r->res->completion_tokens = yyjson_get_sint(yyjson_obj_get(usage, "completion_tokens"));
        yyjson_val *cached = yyjson_obj_get(yyjson_obj_get(usage, "prompt_tokens_details"), "cached_tokens");
        if (yyjson_is_int(cached)) r->res->cached_tokens = yyjson_get_sint(cached);
    }
    yyjson_val *timings = yyjson_obj_get(root, "timings");
    if (yyjson_is_obj(timings)) {
        yyjson_val *pps = yyjson_obj_get(timings, "prompt_per_second");
        if (yyjson_is_num(pps) && yyjson_get_num(pps) >= 0 && yyjson_get_num(pps) < 1e15)
            r->res->speed_prompt = yyjson_get_num(pps);
        yyjson_val *gps = yyjson_obj_get(timings, "predicted_per_second");
        if (yyjson_is_num(gps) && yyjson_get_num(gps) >= 0 && yyjson_get_num(gps) < 1e15)
            r->res->speed_gen = yyjson_get_num(gps);
        if (r->res->cached_tokens < 0) {
            yyjson_val *cn = yyjson_obj_get(timings, "cache_n");
            if (yyjson_is_int(cn) && yyjson_get_sint(cn) >= 0) r->res->cached_tokens = yyjson_get_sint(cn);
        }
    }
    yyjson_val *choice = yyjson_arr_get(yyjson_obj_get(root, "choices"), 0);
    yyjson_val *delta = yyjson_obj_get(choice, "delta");
    yyjson_val *think = yyjson_obj_get(delta, "reasoning_content");
    if (!yyjson_is_str(think)) think = yyjson_obj_get(delta, "reasoning");  // other servers
    if (yyjson_get_len(think) && yyjson_is_str(think)) {
        if (!r->first_tok_ms) r->first_tok_ms = now_ms();
        if (r->h->reasoning) r->h->reasoning(r->h->user, yyjson_get_str(think), yyjson_get_len(think));
    }
    yyjson_val *content = yyjson_obj_get(delta, "content");
    if (yyjson_is_str(content) && yyjson_get_len(content)) {
        if (!r->first_tok_ms) r->first_tok_ms = now_ms();
        if (r->h->content) r->h->content(r->h->user, yyjson_get_str(content), yyjson_get_len(content));
    }
    yyjson_val *tcs = yyjson_obj_get(delta, "tool_calls");
    if (yyjson_is_arr(tcs) && yyjson_arr_size(tcs) && !r->first_tok_ms) r->first_tok_ms = now_ms();
    tool_calls(r, tcs);
    const char *finish = yyjson_get_str(yyjson_obj_get(choice, "finish_reason"));
    if (finish) snprintf(r->res->finish, sizeof r->res->finish, "%s", finish);
    const char *detail = yyjson_get_str(yyjson_obj_get(choice, "sluice_finish_detail"));
    if (detail) snprintf(r->res->detail, sizeof r->res->detail, "%s", detail);
    yyjson_doc_free(d);
    return 0;
}

// ---- HTTP, read by llhttp

static void header_done(reply *r) {
    r->field[r->field_len] = 0;
    r->value[r->value_len] = 0;
    if (!strcasecmp(r->field, "Content-Type")) r->is_stream = !strncasecmp(r->value, "text/event-stream", 17);
    if (!strcasecmp(r->field, "Retry-After") && r->value_len < sizeof r->retry_after &&
        strspn(r->value, "0123456789") == r->value_len)
        memcpy(r->retry_after, r->value, r->value_len + 1);
    r->field_len = r->value_len = 0;
    r->in_value = 0;
}

// a piece of a header name or value; what does not fit is dropped
static void keep(char *to, size_t cap, size_t *len, const char *at, size_t n) {
    if (n > cap - 1 - *len) n = cap - 1 - *len;
    memcpy(to + *len, at, n);
    *len += n;
}

static int on_field(llhttp_t *p, const char *at, size_t n) {
    reply *r = p->data;
    if (r->in_value) header_done(r);
    keep(r->field, sizeof r->field, &r->field_len, at, n);
    return 0;
}

static int on_value(llhttp_t *p, const char *at, size_t n) {
    reply *r = p->data;
    r->in_value = 1;
    keep(r->value, sizeof r->value, &r->value_len, at, n);
    return 0;
}

static int on_headers(llhttp_t *p) {
    reply *r = p->data;
    if (r->in_value) header_done(r);
    r->res->http_status = p->status_code;
    return 0;
}

static int on_body(llhttp_t *p, const char *at, size_t n) {
    reply *r = p->data;
    if (r->ended) return 0;
    if (!r->page && r->res->http_status == 200 && r->is_stream) {
        if (sse_feed(&r->events, at, n, on_event, r) == -1) {
            failed(r->res, AG_CONNECTION, "The server sent a piece of the reply that is too large.");
            r->ended = 1;
        }
        return 0;
    }
    const size_t most = r->page ? MAX_PAGE_BODY : MAX_ERROR_BODY;
    if (n > most - r->body_len) n = most - r->body_len;
    char *grown = n ? realloc(r->body, r->body_len + n) : NULL;
    if (grown) {
        r->body = grown;
        memcpy(r->body + r->body_len, at, n);
        r->body_len += n;
    }
    return 0;
}

static int on_complete(llhttp_t *p) {
    reply *r = p->data;
    if (p->status_code >= 200) r->ended = 1;
    return 0;
}

// what the reply amounts to, once nothing more is read
static void conclude(reply *r) {
    agent_result *res = r->res;
    if (*res->error) return;
    if (!res->http_status) {
        failed(res, AG_CONNECTION, "The server closed the connection without an answer.");
    } else if (res->http_status != 200) {
        yyjson_doc *d = r->body_len ? yyjson_read(r->body, r->body_len, 0) : NULL;
        server_error(r, yyjson_obj_get(yyjson_doc_get_root(d), "error"), res->http_status);
        yyjson_doc_free(d);
    } else if (!r->is_stream) {
        failed(res, AG_CONNECTION, "The server answered without a stream. Is the URL that of an OpenAI-style chat API?");
    } else if (!*res->finish) {
        failed(res, AG_CONNECTION, "The reply ended before it was complete: the connection or the server stopped.");
    } else {
        res->status = AG_OK;
    }
}

// ---- the connection

// 1: ready for events; 0: the caller wants to stop; -1: nothing for timeout_ms, or poll failed
static int wait_for(const agent_handlers *h, int fd, short events, long long timeout_ms) {
    long long end = now_ms() + timeout_ms;
    for (;;) {
        if (h->stop && h->stop(h->user)) return 0;
        long long left = end - now_ms();
        if (left <= 0) {
            errno = ETIMEDOUT;
            return -1;
        }
        struct pollfd p = {.fd = fd, .events = events};
        int n = poll(&p, 1, left < 100 ? (int)left : 100);
        if (n > 0) return 1;
        if (n < 0 && errno != EINTR) return -1;
    }
}

// a connected, non-blocking socket; -1 with errno; -2 if stopped
static int dial(const struct sockaddr *a, socklen_t len, int family, const agent_handlers *h, int timeout_s) {
    int fd = socket(family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    if (!connect(fd, a, len)) return fd;
    int saved = errno;
    if (saved == EINPROGRESS) {
        int rc = wait_for(h, fd, POLLOUT, 1000LL * (timeout_s < CONNECT_S ? timeout_s : CONNECT_S));
        if (!rc) {
            close(fd);
            return -2;
        }
        socklen_t n = sizeof saved;
        if (rc < 0)
            saved = errno;
        else if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &saved, &n))
            saved = errno;
        if (rc > 0 && !saved) return fd;
    }
    close(fd);
    errno = saved;
    return -1;
}

static int open_connection(const endpoint *ep, const agent_handlers *h, int timeout_s) {
    if (ep->is_unix) {
        struct sockaddr_un a = {.sun_family = AF_UNIX};
        memcpy(a.sun_path, ep->path, strlen(ep->path));
        return dial((struct sockaddr *)&a, sizeof a, AF_UNIX, h, timeout_s);
    }
    int fd = -1;
    for (int i = 0; i < ep->n_addr && fd == -1; i++)
        fd = dial((const struct sockaddr *)&ep->addr[i], ep->addr_len[i], ep->addr[i].ss_family, h, timeout_s);
    return fd;
}

// 1 sent, 0 stopped. A server that stops reading may already have answered, so a failure to send is left to the reading.
static int send_all(const agent_handlers *h, int fd, const char *p, size_t n, int timeout_s) {
    while (n) {
        ssize_t k = send(fd, p, n, MSG_NOSIGNAL);
        if (k > 0) {
            p += k;
            n -= (size_t)k;
        } else if (k < 0 && (errno == EAGAIN || errno == EINTR)) {
            int rc = wait_for(h, fd, POLLOUT, 1000LL * timeout_s);
            if (rc <= 0) return rc != 0;
        } else {
            break;
        }
    }
    return 1;
}

static void receive(reply *r, int fd, int timeout_s) {
    char buf[8192];
    while (!r->ended) {
        int rc = wait_for(r->h, fd, POLLIN, 1000LL * timeout_s);
        if (!rc) {
            r->res->status = AG_CANCELLED;
            return;
        }
        if (rc < 0) {
            r->res->status = AG_CONNECTION;
            snprintf(r->res->error, sizeof r->res->error,
                     "The server sent nothing for %d second(s): giving up (--timeout changes this).", timeout_s);
            return;
        }
        ssize_t n = recv(fd, buf, sizeof buf, 0);
        if (n < 0 && (errno == EAGAIN || errno == EINTR)) continue;
        if (n <= 0) {
            if (!n) llhttp_finish(&r->http);  // an answer that ends with the connection
            break;
        }
        llhttp_errno_t e = llhttp_execute(&r->http, buf, (size_t)n);
        if (e != HPE_OK && !r->ended) {
            failed(r->res, AG_CONNECTION, "The server's answer is not an HTTP answer that this program can read.");
            return;
        }
    }
    if (r->page) return;
    // a handler may have stopped it between two pieces of one read
    if (!r->ended && r->h->stop && r->h->stop(r->h->user))
        r->res->status = AG_CANCELLED;
    else
        conclude(r);
}

// the Host and Authorization lines of a request; 0, or -1 if the key is too long
static int who(const endpoint *ep, const char *api_key, char host[300], char auth[600]) {
    snprintf(host, 300, "localhost");
    *auth = 0;
    if (ep->is_unix) return 0;
    const char *open = strchr(ep->host, ':') ? "[" : "", *shut = *open ? "]" : "";
    snprintf(host, 300, "%s%s%s:%d", open, ep->host, shut, ep->port);
    return api_key && snprintf(auth, 600, "Authorization: Bearer %s\r\n", api_key) >= 600 ? -1 : 0;
}

static void reader(reply *r, llhttp_settings_t *cb) {
    llhttp_settings_init(cb);
    cb->on_header_field = on_field;
    cb->on_header_value = on_value;
    cb->on_headers_complete = on_headers;
    cb->on_body = on_body;
    cb->on_message_complete = on_complete;
    llhttp_init(&r->http, HTTP_RESPONSE, cb);
    r->http.data = r;
}

int agent_get(const endpoint *ep, const char *api_key, const char *path, int timeout_s, char **body, size_t *len, char *why,
              size_t n) {
    *body = NULL;
    *len = 0;
    char host[300], auth[600], head[1400];
    if (who(ep, api_key, host, auth)) {
        snprintf(why, n, "The API key is too long.");
        return -1;
    }
    const agent_handlers h = {0};
    int head_len = snprintf(head, sizeof head, "GET %.200s HTTP/1.1\r\nHost: %s\r\n%sConnection: close\r\n\r\n", path, host, auth);
    int fd = open_connection(ep, &h, timeout_s);
    if (fd < 0) {
        snprintf(why, n, "Cannot connect to %s: %s. Is sluice-server running there?", ep->is_unix ? ep->path : host,
                 strerror(errno));
        return -1;
    }
    agent_result res = {0};
    reply r = {.h = &h, .res = &res, .page = 1};
    sse_init(&r.events);
    llhttp_settings_t cb;
    reader(&r, &cb);
    if (send_all(&h, fd, head, (size_t)head_len, timeout_s)) receive(&r, fd, timeout_s);
    close(fd);
    sse_free(&r.events);
    if (!res.http_status || !r.ended) {
        snprintf(why, n, "The server at %s did not answer.", ep->is_unix ? ep->path : host);
        free(r.body);
        return -1;
    }
    *body = r.body;
    *len = r.body_len;
    return res.http_status;
}

void agent_chat(const endpoint *ep, const char *api_key, const char *body, size_t len, int timeout_s,
                const agent_handlers *h, agent_result *res) {
    memset(res, 0, sizeof *res);
    res->prompt_tokens = res->completion_tokens = res->cached_tokens = -1;
    res->speed_prompt = res->speed_gen = -1;
    res->status = AG_CONNECTION;

    char host[300], auth[600], head[1200];
    if (who(ep, api_key, host, auth)) {
        failed(res, AG_CONNECTION, "The API key is too long.");
        return;
    }
    int head_len = snprintf(head, sizeof head,
                            "POST /v1/chat/completions HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\n"
                            "Accept: text/event-stream\r\nContent-Length: %zu\r\n%sConnection: close\r\n\r\n",
                            host, len, auth);

    int fd = open_connection(ep, h, timeout_s);
    if (fd == -2) {
        res->status = AG_CANCELLED;
        return;
    }
    if (fd < 0) {
        snprintf(res->error, sizeof res->error, "Cannot connect to %s: %s. Is sluice-server running there?",
                 ep->is_unix ? ep->path : host, strerror(errno));
        return;
    }
    if (!send_all(h, fd, head, (size_t)head_len, timeout_s) || !send_all(h, fd, body, len, timeout_s)) {
        res->status = AG_CANCELLED;
        close(fd);
        return;
    }

    reply r = {.h = h, .res = res, .req_start_ms = now_ms()};
    sse_init(&r.events);
    llhttp_settings_t cb;
    reader(&r, &cb);
    receive(&r, fd, timeout_s);
    if (res->status == AG_OK) {
        const long long end_ms = now_ms();
        if (res->speed_gen < 0 && res->completion_tokens >= 2 && r.first_tok_ms > 0 && end_ms > r.first_tok_ms)
            res->speed_gen = (double)res->completion_tokens * 1000.0 / (double)(end_ms - r.first_tok_ms);
        if (res->speed_prompt < 0 && res->prompt_tokens > 0 && r.first_tok_ms > r.req_start_ms) {
            const long long uncached = (res->cached_tokens > 0 && res->cached_tokens < res->prompt_tokens)
                                           ? (res->prompt_tokens - res->cached_tokens)
                                           : res->prompt_tokens;
            if (uncached >= 16)
                res->speed_prompt = (double)uncached * 1000.0 / (double)(r.first_tok_ms - r.req_start_ms);
        }
    }
    close(fd);
    sse_free(&r.events);
    free(r.body);
}
