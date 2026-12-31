// Fuzzes the whole HTTP path without sockets: the real srv_poll loop (server.c, compiled into this file), api.c on top of it
// and a deterministic engine. poll, accept4, recv and send are replaced at link time (-Wl,--wrap).
//
// Input: one byte of options (below), then bytes for the first connection. The byte 0xFF followed by a control byte ends a
// read: control bits 0-1 choose the connection, bits 2-4 the action (0 more bytes, 1 end of sending, 2 reset, 3 stop or
// resume reading answers, 4 a long time passes, 5 the engine produces one event), bit 7 a new connection uses the Unix
// socket. Each read is given to the server by itself.
#include "../../../src/server/server.c"

#include <stdint.h>

#include "api.h"
#include "engine.h"

enum { OPT_KEY = 1, OPT_HOSTS = 2, OPT_SMALL = 4, OPT_ERROR = 8, OPT_LOADING = 16, OPT_NO_QUEUE = 32, OPT_LATE = 64 };

#define PEERS 3
#define FIRST_FD 1000000  // above any descriptor limit: close() and shutdown() on these only fail

typedef struct {
    int fd;  // 0: not connected
    const uint8_t *data;
    size_t len;
    int eof, reset, blocked;
} peer;

static peer peers[PEERS];
static int next_fd, accepting;

// ---- the engine: reasoning, content, a tool call in two parts, done; one event each time it is given budget

struct engine {
    int options, active, cancel, step, budget, prompted;
    const engine_request *counted[API_MAX_COUNTS];
    uint64_t count_id[API_MAX_COUNTS];
    int counts;
    // the tokenizations that wait for their events, oldest first: the server asks for one when it accepts a request, so several are
    // in flight (the queue, and the clients that left); API_MAX_QUEUE + 1 + API_MAX_ORPHANS is its bound
    const engine_request *tokenized[API_MAX_QUEUE + 1 + API_MAX_ORPHANS];
    uint64_t tokenize_id[API_MAX_QUEUE + 1 + API_MAX_ORPHANS];
    int tokenizing;
};

static struct engine fake;

int engine_start(engine *e, const engine_request *r) {
    if (e->active) abort();  // the server must wait for the last event
    if (!r->tokens || !r->n_tokens || r->keep >= r->n_tokens) abort();  // a turn has its tokens, and one is processed
    // read everything the request points at
    size_t n = 0;
    for (size_t i = 0; i < r->n_messages; i++) {
        n += strlen(r->messages[i].role) + (r->messages[i].content ? strlen(r->messages[i].content) : 0);
        for (size_t k = 0; k < r->messages[i].n_tool_calls; k++) n += strlen(r->messages[i].tool_calls[k].arguments);
    }
    for (size_t i = 0; i < r->n_stop; i++) n += strlen(r->stop[i]);
    if (r->tools_json) n += strlen(r->tools_json);
    if (r->tool_name) n += strlen(r->tool_name);
    if (!n && r->n_messages > 1000000) return -1;
    e->active = 1;
    e->cancel = e->step = e->prompted = 0;
    return 0;
}

void engine_cancel(engine *e) { e->cancel = e->active; }

engine_trim engine_trim_kind(const engine *e) {
    (void)e;
    return ENG_TRIM_ANY;
}

int engine_tokenize(engine *e, const engine_request *r, uint64_t id) {
    if (e->tokenizing == API_MAX_QUEUE + 1 + API_MAX_ORPHANS) abort();  // the server bounds them
    if (e->options & OPT_NO_QUEUE && r->n_messages > 2) return -1;
    e->tokenized[e->tokenizing] = r;
    e->tokenize_id[e->tokenizing++] = id;
    return 0;
}

// the request is read now, so that one freed too early is seen
static void tokens_event(engine *e, engine_event *ev) {
    static const engine_token tokens[3] = {1, 2, 3};
    const engine_request *r = e->tokenized[0];
    size_t n = r->n_messages;
    for (size_t i = 0; i < r->n_messages; i++) n += r->messages[i].content ? strlen(r->messages[i].content) : 0;
    (void)n;
    *ev = (engine_event){.type = ENG_TOKENS, .text = "", .count_id = e->tokenize_id[0], .tokens = tokens, .n_tokens = 3,
                         .state_key = "fuzz"};
    if ((e->options & OPT_ERROR) && (e->options & OPT_LATE) && (e->options & OPT_LOADING)) {
        ev->n_tokens = -1;
        ev->tokens = NULL;
        ev->error_status = 500;
        ev->error_type = "server_error";
        ev->error_message = "failed";
        ev->error_hint = "none";
    }
    e->tokenizing--;
    memmove(e->tokenized, e->tokenized + 1, (size_t)e->tokenizing * sizeof *e->tokenized);
    memmove(e->tokenize_id, e->tokenize_id + 1, (size_t)e->tokenizing * sizeof *e->tokenize_id);
}

int engine_count(engine *e, const engine_request *r, uint64_t id) {
    if (e->counts == API_MAX_COUNTS) abort();  // the server bounds them
    if (e->options & OPT_NO_QUEUE && r->n_messages > 2) return -1;
    e->counted[e->counts] = r;
    e->count_id[e->counts++] = id;
    return 0;
}

// the request is read now, so that one freed too early is seen
static void count_event(engine *e, engine_event *ev) {
    const engine_request *r = e->counted[0];
    size_t n = r->n_messages;
    for (size_t i = 0; i < r->n_messages; i++) n += r->messages[i].content ? strlen(r->messages[i].content) : 0;
    if (r->tools_json) n += strlen(r->tools_json);
    if (r->prefill) n += strlen(r->prefill);
    *ev = (engine_event){.type = ENG_COUNT, .text = "", .count_id = e->count_id[0],
                         .prompt_tokens = (e->options & OPT_ERROR) ? -1 : (int64_t)n};
    e->counts--;
    memmove(e->counted, e->counted + 1, (size_t)e->counts * sizeof *e->counted);
    memmove(e->count_id, e->count_id + 1, (size_t)e->counts * sizeof *e->count_id);
}

int engine_next(engine *e, engine_event *ev) {
    if (e->tokenizing && e->budget > 0) {
        e->budget--;
        tokens_event(e, ev);
        return 1;
    }
    if (e->counts && e->budget > 0) {
        e->budget--;
        count_event(e, ev);
        return 1;
    }
    if (!e->active || (!e->cancel && e->budget <= 0)) return 0;
    if (!e->prompted && !e->cancel) {
        e->prompted = 1;
        *ev = (engine_event){.type = ENG_PROMPT, .text = "", .prompt_tokens = 7, .cached_tokens = 3};
        return 1;
    }
    e->budget--;
    *ev = (engine_event){.type = ENG_DONE, .text = "", .prompt_tokens = 7, .completion_tokens = e->step, .cached_tokens = 3,
                         .n_slot_tokens = -1};
    int step = e->step++;
    if (e->cancel) {
        ev->finish = ENG_FINISH_CANCELLED;
    } else if ((e->options & OPT_ERROR) && step == ((e->options & OPT_LATE) ? 2 : 0)) {
        ev->type = ENG_ERROR;
        ev->error_status = 500;
        ev->error_type = "server_error";
        ev->error_message = "failed";
        ev->error_hint = "none";
    } else if (step == 0) {
        ev->type = ENG_REASONING;
        ev->text = "think \"\n\r\n ";
    } else if (step == 1) {
        ev->type = ENG_CONTENT;
        ev->text = "answer\ndata: [DONE]\n\n\xc3\xa9";
    } else if (step < 4) {
        ev->type = ENG_TOOL_CALL;
        ev->text = "{}";
        if (step == 2) ev->tool_id = "call_1", ev->tool_name = "f";
    } else {
        ev->finish = ENG_FINISH_TOOL_CALLS;
    }
    if (ev->type == ENG_DONE || ev->type == ENG_ERROR) e->active = 0;
    return 1;
}

int engine_fd(const engine *e) { (void)e; return -1; }

void engine_get_status(engine *e, engine_status *s) {
    static const char *const levels[] = {"high", "off"};
    static const engine_cache_event events[] = {{1, "grow", 2}};
    *s = (engine_status){.state = (e->options & OPT_LOADING) ? ENG_LOADING : ENG_READY, .model_file = "m.gguf",
                         .context_used = e->step, .context_limit = 100, .generation_live = -1,
                         .cache_hits = -1, .cache_misses = -1, .cache_bytes_read = -1,
                         .cache_events = events,
                         .n_cache_events = 1, .gpu_throttled = -1, .thinking_levels = levels, .n_thinking_levels = 2};
}

static int fake_exp_telem;

void engine_set_experts_telemetry(engine *e, int on) {
    (void)e;
    fake_exp_telem = on ? 1 : 0;
}

int engine_get_experts(engine *e, engine_experts *out, int reset) {
    (void)reset;
    if (!e || !out || (e->options & OPT_LOADING)) return -1;
    static const uint8_t tier[8] = {0, 1, 2, 3, 0, 1, 0, 1};
    static const uint32_t routed[8] = {3, 1, 0, 2, 0, 0, 1, 0};
    static const uint32_t misses[8] = {0, 1, 0, 0, 0, 0, 0, 0};
    *out = (engine_experts){
        .n_layers = 2,
        .n_experts = 4,
        .slots_used = 4,
        .slots_total = 6,
        .tier = tier,
        .routed = routed,
        .misses = misses,
    };
    return 0;
}

const char *const *engine_presets(const engine *e) {
    (void)e;
    static const char *const presets[] = {"coder", "planner", NULL};
    return presets;
}

void engine_destroy(engine *e) { (void)e; }

// ---- the sockets

static peer *peer_of(int fd) {
    for (int i = 0; i < PEERS; i++)
        if (peers[i].fd == fd) return &peers[i];
    return NULL;
}

int __wrap_poll(struct pollfd *fds, nfds_t n, int timeout);
int __wrap_accept4(int fd, struct sockaddr *a, socklen_t *len, int flags);
ssize_t __wrap_recv(int fd, void *buf, size_t n, int flags);
ssize_t __wrap_send(int fd, const void *buf, size_t n, int flags);

int __wrap_poll(struct pollfd *fds, nfds_t n, int timeout) {
    (void)timeout;
    int ready = 0;
    for (nfds_t i = 0; i < n; i++) {
        peer *p = peer_of(fds[i].fd);
        short got = 0;
        if (fds[i].fd == accepting) got = POLLIN;
        if (p) {
            if (p->reset) got = POLLERR;
            if (p->len || p->eof) got |= fds[i].events & POLLIN;
            if (p->eof) got |= fds[i].events & POLLRDHUP;
            if (!p->blocked) got |= fds[i].events & POLLOUT;
        }
        fds[i].revents = got;
        ready += got != 0;
    }
    return ready;
}

int __wrap_accept4(int fd, struct sockaddr *a, socklen_t *len, int flags) {
    (void)a, (void)len, (void)flags;
    if (fd != accepting) {
        errno = EAGAIN;
        return -1;
    }
    accepting = -1;
    return next_fd;
}

ssize_t __wrap_recv(int fd, void *buf, size_t n, int flags) {
    (void)flags;
    peer *p = peer_of(fd);
    if (!p || (!p->len && !p->eof)) {
        errno = p ? EAGAIN : ECONNRESET;
        return -1;
    }
    if (n > p->len) n = p->len;
    if (n) memcpy(buf, p->data, n);
    p->data += n;
    p->len -= n;
    return (ssize_t)n;
}

ssize_t __wrap_send(int fd, const void *buf, size_t n, int flags) {
    (void)flags;
    peer *p = peer_of(fd);
    if (!p || p->blocked) {
        errno = p ? EAGAIN : EPIPE;
        return -1;
    }
    static uint8_t sink[4096];
    const uint8_t *b = buf;
    for (size_t at = 0; at < n; at += sizeof sink) memcpy(sink, b + at, n - at < sizeof sink ? n - at : sizeof sink);
    return (ssize_t)n;
}

// ---- one input

static srv_conn *conn_of(srv *s, int fd) {
    for (int i = 0; i < s->n_slots; i++)
        if (s->conns[i] && s->conns[i]->fd == fd) return s->conns[i];
    return NULL;
}

static void turn(srv *s, api *a) {
    if (srv_poll(s, 0)) abort();
    api_pump(a);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!size) return 0;
    int options = data[0];
    memset(peers, 0, sizeof peers);
    next_fd = FIRST_FD;
    accepting = -1;
    fake = (struct engine){.options = options};
    api *a = api_create(&fake, (options & OPT_NO_QUEUE) ? 0 : 1);
    if (!a) abort();
    static FILE *nowhere;  // the log of ignored fields is exercised, not shown
    if (!nowhere) nowhere = fopen("/dev/null", "w");
    api_set_log(a, nowhere);

    static const char *const hosts[] = {"box.lan", "[fd00::2]", NULL};
    srv sv = {.tcp_fd = 100, .unix_fd = 101, .lock_fd = -1, .watch_fd = -1, .port = 8080};
    srv_config_defaults(&sv.cfg);
    sv.cfg.handler = api_handle;
    sv.cfg.observe = api_observe;
    sv.cfg.user = a;
    sv.cfg.max_connections = 2;
    if (options & OPT_KEY) sv.cfg.api_key = "sk-1";
    if (options & OPT_HOSTS) sv.cfg.allowed_hosts = hosts;
    if (options & OPT_SMALL) sv.cfg.max_header_bytes = 200, sv.cfg.max_body_bytes = 300, sv.cfg.max_output_bytes = 600;
    srv_conn *conns[2 + EXTRA_REJECTS] = {0}, *fd_conn[2 + EXTRA_REJECTS + 3];
    struct pollfd fds[2 + EXTRA_REJECTS + 3];
    sv.n_slots = 2 + EXTRA_REJECTS;
    sv.conns = conns;
    sv.fd_conn = fd_conn;
    sv.fds = fds;

    size_t at = 1;
    int which = 0, action = 0, unix_socket = 0;
    for (int reads = 0; reads < 64; reads++) {
        size_t end = at;
        while (end < size && data[end] != 0xFF) end++;

        peer *p = &peers[which];
        if (action == 0) {
            if (!p->fd || !conn_of(&sv, p->fd)) {  // a new connection
                *p = (peer){.fd = ++next_fd};
                accepting = unix_socket ? sv.unix_fd : sv.tcp_fd;
                turn(&sv, a);
                accepting = -1;
            }
            p->data = data + at;
            p->len = end - at;
            for (int i = 0; i < 64 && p->len && conn_of(&sv, p->fd); i++) turn(&sv, a);
        } else if (action == 1) {
            p->eof = 1;
        } else if (action == 2) {
            p->reset = 1;
        } else if (action == 3) {
            p->blocked = !p->blocked;
        } else if (action == 4) {
            srv_conn *c = p->fd ? conn_of(&sv, p->fd) : NULL;
            if (c) c->since -= 10000000, c->progress -= 10000000, c->last_event -= 10000000;
        } else {
            fake.budget = 1;
        }
        turn(&sv, a);
        turn(&sv, a);
        fake.budget = 0;

        if (end + 1 >= size) break;
        which = (data[end + 1] & 3) % PEERS;
        action = (data[end + 1] >> 2 & 7) % 6;
        unix_socket = data[end + 1] >> 7;
        at = end + 2;
    }

    // the engine finishes what it has, then every client leaves
    fake.budget = 1000;
    for (int i = 0; i < 8; i++) turn(&sv, a);
    for (int i = 0; i < PEERS; i++) peers[i].reset = peers[i].fd != 0, peers[i].len = 0;
    for (int i = 0; i < 4; i++) turn(&sv, a);
    for (int i = 0; i < sv.n_slots; i++)
        if (sv.conns[i]) conn_free(sv.conns[i]);
    api_destroy(a);
    return 0;
}
