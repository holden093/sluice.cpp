// One running request (the slot) and a first-in, first-out queue behind it. Invariant: with a free slot, the queue is
// empty. A job whose client leaves is removed from the queue, or cancelled if it runs; a running job keeps the slot until
// the engine's last event for it.
#include "api.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

#include "json.h"
#include "messages.h"
#include "prefix.h"
#include "request.h"
#include "web_assets.h"
#include "yyjson.h"

#define EVENT_MS 250  // between two status events of one subscriber
#define EXPERT_EVENT_MS 250      // between two expert map SSE events (<= 4 Hz)
#define EXPERT_IDLE_OFF_MS 10000 // turn expert telemetry off after 10 s idle
#define MAX_PUMP 64   // engine events passed on before the sockets are looked at again
#define MAX_NOTED 64  // different values of one kind that are logged
#define NOTED_BYTES 64

typedef struct {
    char value[MAX_NOTED][NOTED_BYTES];
    int n;  // MAX_NOTED + 1 once the end of logging has been said
} noted;

typedef struct {
    char *p;
    size_t len, cap;
} text;

typedef struct {
    char *id, *name;
    text arguments;
} call;

typedef struct job {
    api *a;
    srv_conn *conn;  // NULL once the client is gone
    chat_request *req;
    char id[32], model[96];
    long long created;
    int streaming;  // the stream has begun
    text content, reasoning;  // the whole answer, without a stream
    call *calls;
    int n_calls;
    msg_answer msg;  // the answer of a Messages API request
    // prefix reuse: a job has two steps, the tokenization (ENG_TOKENS) and then the turn. The tokenization starts when the job is
    // accepted and runs beside the running turn, so that a big request does not hold the slot while it is tokenized; the next turn
    // is the first job of the queue whose tokens are there.
    uint64_t tok_id;       // the tokenization that it waits for
    int tok;               // 0 none yet, 1 asked and not answered, 2 the tokens are here
    engine_token *tokens;  // the prompt as the engine tokenized it
    size_t n_tokens;
    char *key;             // its state key
    struct job *next;
} job;

// a count_tokens request that the engine has not answered yet
typedef struct pending_count {
    srv_conn *conn;  // NULL once the client is gone
    chat_request *req;
    uint64_t id;
    struct pending_count *next;
} pending_count;

typedef struct sub {
    api *a;
    srv_conn *conn;  // NULL: to be removed
    char *last;      // the status sent last
    long long sent_at;
    struct sub *next;
} sub;

// the endpoints, in the order of the routes; "other" is every other target
static const char *const endpoints[] = {"/v1/chat/completions", "/health",                  "/v1/models",
                                        "/v1/sluice/status",    "/v1/sluice/events",        "/metrics",
                                        "/v1/messages",         "/v1/messages/count_tokens", "/v1/sluice/experts",
                                        "/v1/sluice/experts/stream", "other"};
#define N_ENDPOINTS 11
// the statuses that the server sends; 0 is any other
static const int codes[] = {200, 400, 401, 403, 404, 405, 408, 413, 415, 421, 429, 431, 500, 503, 529, 0};
#define N_CODES 16

static int endpoint_of(const char *target);

struct api {
    engine *e;
    int max_queue, n_queue;
    job *running, *head, *tail;
    job *orphans;     // jobs whose client left while the engine still tokenizes them: the request stays valid until the event
    int n_tokenizing; // jobs with tok == 1 in the queue, and the orphans: the tokenizations in flight
    sub *subs;
    int n_subs;
    sub *expert_subs;
    int n_expert_subs;
    long long next_expert_check;
    int experts_telem_on;
    long long experts_last_seen;
    long long expert_idle_ms;
    char *last_experts_json;
    long long last_experts_at;
    pending_count *counts;
    int n_counts;
    long long next_check;
    unsigned long long count;
    long long started;  // seconds since 1970: "created" of the model entries
    FILE *log;
    noted ignored, versions, dropped, fallbacks;
    unsigned long long requests[N_ENDPOINTS][N_CODES];
    unsigned long long generated_tokens, prompt_tokens, cached_tokens;
    int peak_queue_length;
    int64_t peak_context_used;
    int64_t peak_cache_size_bytes;
    long long max_prompt_bytes, max_prompt_tokens;
    int web_enabled;
    prefix_slot slot;  // what the engine reported at the end of the last turn, and the request that made it
};

static int is_finite_nonneg(double v) {
    return v == v && v >= 0.0 && v <= 1e300;
}

static int64_t effective_context_used(const api *a, const engine_status *st) {
    return (!a->running && a->slot.valid) ? (int64_t)a->slot.n : st->context_used;
}

static void update_peaks(api *a, const engine_status *st) {
    if (a->n_queue > a->peak_queue_length) a->peak_queue_length = a->n_queue;
    int64_t ctx_used = effective_context_used(a, st);
    if (ctx_used >= 0 && ctx_used > a->peak_context_used) a->peak_context_used = ctx_used;
    if (st->cache_size_bytes >= 0 && st->cache_size_bytes > a->peak_cache_size_bytes)
        a->peak_cache_size_bytes = st->cache_size_bytes;
}

static long long now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

static int text_add(text *t, const char *s) {
    size_t n = strlen(s);
    if (t->len + n + 1 > t->cap) {
        size_t cap = t->cap ? t->cap : 256;
        while (cap < t->len + n + 1) cap *= 2;
        char *p = realloc(t->p, cap);
        if (!p) return -1;
        t->p = p;
        t->cap = cap;
    }
    memcpy(t->p + t->len, s, n + 1);
    t->len += n;
    return 0;
}

static void job_free(job *j) {
    if (!j) return;
    for (int i = 0; i < j->n_calls; i++) {
        free(j->calls[i].id);
        free(j->calls[i].name);
        free(j->calls[i].arguments.p);
    }
    free(j->calls);
    free(j->content.p);
    free(j->reasoning.p);
    free(j->tokens);
    free(j->key);
    msg_free(&j->msg);
    chat_request_free(j->req);
    free(j);
}

// ---- JSON of answers

// writes and frees the document; NULL if it cannot (no memory, text that is not UTF-8)
static char *write_doc(yyjson_mut_doc *d) {
    char *out = d ? yyjson_mut_write(d, 0, NULL) : NULL;
    yyjson_mut_doc_free(d);
    return out;
}

static yyjson_mut_doc *new_doc(yyjson_mut_val **root) {
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    *root = d ? yyjson_mut_obj(d) : NULL;
    if (d) yyjson_mut_doc_set_root(d, *root);
    return d;
}

static void add_text(yyjson_mut_doc *d, yyjson_mut_val *o, const char *key, const char *s) {
    if (s) yyjson_mut_obj_add_str(d, o, key, s);
}

static void add_count(yyjson_mut_doc *d, yyjson_mut_val *o, const char *key, int64_t v) {
    if (v >= 0) yyjson_mut_obj_add_sint(d, o, key, v);
}

static void add_real(yyjson_mut_doc *d, yyjson_mut_val *o, const char *key, double v) {
    if (v >= 0) yyjson_mut_obj_add_real(d, o, key, v);
}

static const char *finish_name(engine_finish f) {
    return f == ENG_FINISH_TOOL_CALLS ? "tool_calls"
           : f == ENG_FINISH_LENGTH   ? "length"
           : f == ENG_FINISH_CANCELLED ? "cancelled"
                                          : "stop";
}

static void add_usage(yyjson_mut_doc *d, yyjson_mut_val *root, const engine_event *ev) {
    yyjson_mut_val *u = yyjson_mut_obj_add_obj(d, root, "usage");
    yyjson_mut_obj_add_sint(d, u, "prompt_tokens", ev->prompt_tokens);
    yyjson_mut_obj_add_sint(d, u, "completion_tokens", ev->completion_tokens);
    yyjson_mut_obj_add_sint(d, u, "total_tokens", ev->prompt_tokens + ev->completion_tokens);
    yyjson_mut_val *details = yyjson_mut_obj_add_obj(d, u, "prompt_tokens_details");
    yyjson_mut_obj_add_sint(d, details, "cached_tokens", ev->cached_tokens);
}

static yyjson_mut_doc *envelope(const job *j, const char *object, yyjson_mut_val **root) {
    yyjson_mut_doc *d = new_doc(root);
    if (!d) return NULL;
    yyjson_mut_obj_add_str(d, *root, "id", j->id);
    yyjson_mut_obj_add_str(d, *root, "object", object);
    yyjson_mut_obj_add_sint(d, *root, "created", j->created);
    yyjson_mut_obj_add_str(d, *root, "model", j->model);
    return d;
}

// a chunk with one choice; *delta is to be filled
static yyjson_mut_doc *chunk(const job *j, yyjson_mut_val **delta, const char *finish) {
    yyjson_mut_val *root;
    yyjson_mut_doc *d = envelope(j, "chat.completion.chunk", &root);
    if (!d) return NULL;
    yyjson_mut_val *choice = yyjson_mut_arr_add_obj(d, yyjson_mut_obj_add_arr(d, root, "choices"));
    yyjson_mut_obj_add_int(d, choice, "index", 0);
    *delta = yyjson_mut_obj_add_obj(d, choice, "delta");
    if (finish)
        yyjson_mut_obj_add_str(d, choice, "finish_reason", finish);
    else
        yyjson_mut_obj_add_null(d, choice, "finish_reason");
    if (j->req->include_usage) yyjson_mut_obj_add_null(d, root, "usage");  // as OpenAI: the usage comes in a chunk of its own
    return d;
}

// Sends one data line and frees the document. A client that cannot take it is cancelled.
static void emit(job *j, yyjson_mut_doc *d) {
    char *s = write_doc(d);
    if (j->conn && (!s || srv_sse_send(j->conn, NULL, s))) engine_cancel(j->a->e);
    free(s);
}

static void begin_stream(job *j) {
    if (j->streaming) return;
    j->streaming = 1;
    if (srv_sse_start(j->conn)) {
        engine_cancel(j->a->e);
        return;
    }
    if (j->req->anthropic) {
        if (msg_start(&j->msg, j->conn)) engine_cancel(j->a->e);
        return;
    }
    yyjson_mut_val *delta;
    yyjson_mut_doc *d = chunk(j, &delta, NULL);
    if (d) {
        yyjson_mut_obj_add_str(d, delta, "role", "assistant");
        yyjson_mut_obj_add_str(d, delta, "content", "");
    }
    emit(j, d);
}

// A part of the answer, for a client that is still there.
static void add_piece(job *j, const engine_event *ev) {
    if (j->req->anthropic) {
        // thinking that was not asked for only starts the stream
        if (j->req->stream) begin_stream(j);
        if ((ev->type != ENG_REASONING || j->req->show_thinking) && msg_piece(&j->msg, j->conn, ev)) engine_cancel(j->a->e);
        return;
    }
    int bad = 0;
    call *c = NULL;
    if (ev->type == ENG_TOOL_CALL) {
        if (ev->tool_index == j->n_calls && ev->tool_id && ev->tool_name) {
            call *grown = realloc(j->calls, (size_t)(j->n_calls + 1) * sizeof *grown);
            if (grown) {
                j->calls = grown;
                grown[j->n_calls] = (call){.id = strdup(ev->tool_id), .name = strdup(ev->tool_name)};
                j->n_calls++;
            }
        }
        if (ev->tool_index < 0 || ev->tool_index >= j->n_calls) return;  // an engine error: a part of a call never begun
        c = &j->calls[ev->tool_index];
        bad = !c->id || !c->name;
    }
    if (!j->req->stream) {
        text *t = c ? &c->arguments : ev->type == ENG_REASONING ? &j->reasoning : &j->content;
        if (bad || text_add(t, ev->text)) engine_cancel(j->a->e);  // the answer would have a hole
        return;
    }
    begin_stream(j);
    yyjson_mut_val *delta;
    yyjson_mut_doc *d = chunk(j, &delta, NULL);
    if (!d) {
        engine_cancel(j->a->e);
        return;
    }
    if (c) {
        yyjson_mut_val *t = yyjson_mut_arr_add_obj(d, yyjson_mut_obj_add_arr(d, delta, "tool_calls"));
        yyjson_mut_obj_add_int(d, t, "index", ev->tool_index);
        if (ev->tool_id) {
            yyjson_mut_obj_add_str(d, t, "id", ev->tool_id);
            yyjson_mut_obj_add_str(d, t, "type", "function");
        }
        yyjson_mut_val *f = yyjson_mut_obj_add_obj(d, t, "function");
        add_text(d, f, "name", ev->tool_name);
        yyjson_mut_obj_add_str(d, f, "arguments", ev->text);
    } else if (ev->type == ENG_REASONING) {
        yyjson_mut_obj_add_str(d, delta, "reasoning_content", ev->text);
        yyjson_mut_obj_add_str(d, delta, "reasoning", ev->text);
    } else {
        yyjson_mut_obj_add_str(d, delta, "content", ev->text);
    }
    emit(j, d);
}

static void respond_json(srv_conn *c, char *s) {
    if (s)
        srv_respond(c, 200, "application/json", NULL, s, strlen(s));
    else
        srv_respond_error(c, 500, "server_error", "The server could not write its answer.", "See the server's log.");
    free(s);
}

static void finish_stream(job *j, const engine_event *ev) {
    begin_stream(j);
    yyjson_mut_val *delta, *root;
    yyjson_mut_doc *end = chunk(j, &delta, finish_name(ev->finish));
    if (end && ev->finish_detail) // beside finish_reason
        yyjson_mut_obj_add_str(end, yyjson_mut_arr_get_first(yyjson_mut_obj_get(yyjson_mut_doc_get_root(end), "choices")), "sluice_finish_detail", ev->finish_detail);
    emit(j, end);
    if (j->req->include_usage) {
        yyjson_mut_doc *d = envelope(j, "chat.completion.chunk", &root);
        if (d) {
            yyjson_mut_obj_add_arr(d, root, "choices");
            add_usage(d, root, ev);
        }
        emit(j, d);
    }
    srv_sse_send(j->conn, NULL, "[DONE]");  // a failure means the client is gone, and its close callback follows
    srv_sse_end(j->conn);
}

static void finish_body(job *j, const engine_event *ev) {
    yyjson_mut_val *root;
    yyjson_mut_doc *d = envelope(j, "chat.completion", &root);
    if (d) {
        yyjson_mut_val *choice = yyjson_mut_arr_add_obj(d, yyjson_mut_obj_add_arr(d, root, "choices"));
        yyjson_mut_obj_add_int(d, choice, "index", 0);
        yyjson_mut_val *m = yyjson_mut_obj_add_obj(d, choice, "message");
        yyjson_mut_obj_add_str(d, m, "role", "assistant");
        if (j->content.len || !j->n_calls)
            yyjson_mut_obj_add_str(d, m, "content", j->content.len ? j->content.p : "");
        else
            yyjson_mut_obj_add_null(d, m, "content");
        if (j->reasoning.len) {
            yyjson_mut_obj_add_str(d, m, "reasoning_content", j->reasoning.p);
            yyjson_mut_obj_add_str(d, m, "reasoning", j->reasoning.p);
        }
        if (j->n_calls) {
            yyjson_mut_val *list = yyjson_mut_obj_add_arr(d, m, "tool_calls");
            for (int i = 0; i < j->n_calls; i++) {
                yyjson_mut_val *t = yyjson_mut_arr_add_obj(d, list);
                add_text(d, t, "id", j->calls[i].id);
                yyjson_mut_obj_add_str(d, t, "type", "function");
                yyjson_mut_val *f = yyjson_mut_obj_add_obj(d, t, "function");
                add_text(d, f, "name", j->calls[i].name);
                yyjson_mut_obj_add_str(d, f, "arguments", j->calls[i].arguments.len ? j->calls[i].arguments.p : "");
            }
        }
        yyjson_mut_obj_add_str(d, choice, "finish_reason", finish_name(ev->finish));
        add_text(d, choice, "sluice_finish_detail", ev->finish_detail);
        add_usage(d, root, ev);
    }
    respond_json(j->conn, write_doc(d));
}

static void finish_error(job *j, const engine_event *ev) {
    const char *type = ev->error_type ? ev->error_type : "server_error";
    const char *message = ev->error_message ? ev->error_message : "The server failed.";
    if (j->streaming && j->req->anthropic) {
        msg_fail_stream(j->conn, ev->error_status ? ev->error_status : 500, message);
        return;
    }
    if (!j->streaming) {
        srv_respond_error(j->conn, ev->error_status ? ev->error_status : 500, type, message, ev->error_hint);
        return;
    }
    size_t len;
    char *s = srv_error_json(type, message, ev->error_hint, &len);
    if (s) srv_sse_send(j->conn, NULL, s);
    free(s);
    srv_sse_end(j->conn);
}

// ---- the slot and the queue

// takes j (after prev) out of the queue
static void unlink_job(api *a, job *prev, job *j) {
    if (prev)
        prev->next = j->next;
    else
        a->head = j->next;
    if (a->tail == j) a->tail = prev;
    j->next = NULL;
    a->n_queue--;
}

static void job_closed(void *user) {
    job *j = user;
    api *a = j->a;
    j->conn = NULL;
    if (a->running == j) {
        engine_cancel(a->e);
        return;
    }
    job *prev = NULL;
    for (job *q = a->head; q; prev = q, q = q->next)
        if (q == j) {
            unlink_job(a, prev, j);
            if (j->tok == 1) {  // the engine still tokenizes it: the request must stay valid until the event
                j->next = a->orphans;
                a->orphans = j;
            } else {
                job_free(j);
            }
            return;
        }
}

static void start_next(api *a);

static void end_job(api *a, job *j) {
    a->running = NULL;
    job_free(j);
    engine_status st;
    engine_get_status(a->e, &st);
    update_peaks(a, &st);
    start_next(a);
}

// what reuse looks at in the job's request, besides the tokens
static prefix_query query_of(const job *j) {
    const engine_request *r = &j->req->engine;
    return (prefix_query){.key = j->key, .adapters = r->adapters, .enable_thinking = r->enable_thinking,
                          .effort = r->reasoning_effort, .tokens = j->tokens, .n = j->n_tokens};
}

// The caps on the tokens of a prompt (docs/dev/server-api.md, "Limits of a prompt"): the configured one (413), else the context limit
// of the engine (400, context_full). 0 if n fits; else the status, with the error in type, message and hint.
static int token_cap(api *a, int64_t n, const char **type, char *message, size_t message_n, const char **hint) {
    if (a->max_prompt_tokens > 0 && n > a->max_prompt_tokens) {
        *type = "too_large";
        snprintf(message, message_n, "The prompt has %lld tokens; the limit is %lld.", (long long)n, a->max_prompt_tokens);
        *hint = "Shorten the conversation.";
        return 413;
    }
    engine_status st;
    engine_get_status(a->e, &st);
    if (a->max_prompt_tokens <= 0 && st.context_limit > 0 && n > st.context_limit) {
        *type = "context_full";
        if (st.context_configured > st.context_limit) // only the GPU makes the limit smaller than the context that was asked for
            snprintf(message, message_n, "The conversation is longer than the model can read: the GPU attends at most %lld tokens (the context is %lld); this request has %lld tokens.",
                     (long long)st.context_limit, (long long)st.context_configured, (long long)n);
        else
            snprintf(message, message_n, "The conversation is longer than the model can read: it holds at most %lld tokens; this request has %lld tokens.", (long long)st.context_limit,
                     (long long)n);
        *hint = "Start a new conversation or shorten the history.";
        return 400;
    }
    return 0;
}

// The engine took the job's tokens and nothing is running: choose how much of the slot to keep, and start the turn. 0 if the
// engine took the turn; else the job has been answered and freed.
static int launch(api *a, job *j) {
    prefix_query q = query_of(j);
    prefix_plan plan = prefix_decide(&a->slot, &q, engine_trim_kind(a->e));
    engine_request *r = &j->req->engine;
    r->tokens = j->tokens;
    r->n_tokens = j->n_tokens;
    r->resume = plan.mode;
    r->keep = plan.keep;
    a->running = j;
    if (engine_start(a->e, r)) {
        a->running = NULL;
        srv_respond_error(j->conn, 500, "server_error", "The engine did not take the request.", "See the server's log.");
        srv_on_close(j->conn, NULL, NULL);
        job_free(j);
        return -1;
    }
    return 0;
}

// The next turn is the first job of the queue whose tokens are here: a big request that is still tokenized does not hold up the
// ones behind it.
static void start_next(api *a) {
    while (!a->running) {
        job *prev = NULL, *j = a->head;
        while (j && j->tok != 2) prev = j, j = j->next;
        if (!j) return;
        unlink_job(a, prev, j);
        launch(a, j);
    }
}

// An ENG_TOKENS: it is the answer for a job of the queue (its tokens are kept until its turn), or for an orphan.
static void tokens_ready(api *a, const engine_event *ev) {
    for (job **p = &a->orphans; *p; p = &(*p)->next)
        if ((*p)->tok_id == ev->count_id) {
            job *o = *p;
            *p = o->next;
            a->n_tokenizing--;
            job_free(o);
            return;
        }
    job *prev = NULL, *j = a->head;
    while (j && !(j->tok == 1 && j->tok_id == ev->count_id)) prev = j, j = j->next;
    if (!j) return;
    a->n_tokenizing--;
    const char *type = NULL, *hint = NULL;
    char message[256];
    int status = 0;
    if (ev->n_tokens >= 0) status = token_cap(a, ev->n_tokens, &type, message, sizeof message, &hint);
    if (ev->n_tokens < 0 || status) {
        unlink_job(a, prev, j);
        if (status)
            srv_respond_error(j->conn, status, type, message, hint);
        else
            finish_error(j, ev);
        srv_on_close(j->conn, NULL, NULL);
        job_free(j);
        return;
    }
    j->tokens = ev->n_tokens ? malloc((size_t)ev->n_tokens * sizeof *j->tokens) : NULL;
    j->key = strdup(ev->state_key ? ev->state_key : "");
    if (!j->tokens || !j->key) {
        unlink_job(a, prev, j);
        srv_respond_error(j->conn, 500, "server_error", "The server is out of memory.", "Try again later.");
        srv_on_close(j->conn, NULL, NULL);
        job_free(j);
        return;
    }
    memcpy(j->tokens, ev->tokens, (size_t)ev->n_tokens * sizeof *j->tokens);
    j->n_tokens = (size_t)ev->n_tokens;
    j->tok = 2;
    start_next(a);
}

// "application/json", alone or with a charset
static int is_json_type(const char *v) {
    if (strncasecmp(v, "application/json", 16)) return 0;
    v += 16;
    v += strspn(v, " \t");
    if (!*v) return 1;
    if (*v != ';') return 0;
    v += 1 + strspn(v + 1, " \t");
    if (strncasecmp(v, "charset=", 8)) return 0;
    v += 8;
    v += strcspn(v, "; ,\t");
    return !v[strspn(v, " \t")];
}

// A web page can send a text or form POST to another origin without asking. For application/json the browser first asks
// (a CORS preflight), and this server never allows it.
static int json_declared(const srv_request *r) {
    int n = 0, ok = 0;
    for (size_t i = 0; i < r->n_headers; i++)
        if (!strcasecmp(r->headers[i].name, "Content-Type")) n++, ok = is_json_type(r->headers[i].value);
    return n == 1 && ok;
}

// Writes one line for each different value that clients send. The values come from a client: only printable ASCII is
// written, cut short, and their number is bounded. line is a format of the value and the endpoint where it was seen
// first (two %s), end one of the limit (%d).
static void note(api *a, noted *seen, const char *value, const char *line, const char *path, const char *end) {
    if (!a->log || seen->n > MAX_NOTED) return;
    char clean[NOTED_BYTES];
    size_t n = 0;
    for (const unsigned char *s = (const unsigned char *)value; *s && n < sizeof clean - 1; s++)
        clean[n++] = *s >= 0x20 && *s < 0x7f ? (char)*s : '?';
    clean[n] = 0;
    for (int k = 0; k < seen->n && k < MAX_NOTED; k++)
        if (!strcmp(seen->value[k], clean)) return;
    if (seen->n < MAX_NOTED) {
        memcpy(seen->value[seen->n], clean, n + 1);
        fprintf(a->log, line, clean, path);
    } else {
        fprintf(a->log, end, MAX_NOTED);
    }
    seen->n++;
    fflush(a->log);
}

static const char *header_of(const srv_request *r, const char *name) {
    for (size_t i = 0; i < r->n_headers; i++)
        if (!strcasecmp(r->headers[i].name, name)) return r->headers[i].value;
    return NULL;
}

// what a request with a body must pass before it is read
static int admit(api *a, srv_conn *c, const srv_request *r) {
    if (srv_is_tcp(c) && !json_declared(r)) {
        srv_respond_error(c, 415, "invalid_request", "The request body must be declared as JSON.",
                          "Send the header Content-Type: application/json.");
        return -1;
    }
    engine_status st;
    engine_get_status(a->e, &st);
    if (st.state == ENG_STARTING || st.state == ENG_LOADING) {
        srv_respond_error(c, 503, "loading", "The model is not loaded yet.", "Wait and try again.");
        return -1;
    }
    return 0;
}

// A body of /v1/messages or /v1/messages/count_tokens; NULL if it has been refused. What was ignored or left out is logged.
static chat_request *read_messages(api *a, srv_conn *c, const srv_request *r, int counting) {
    char err[256];
    chat_request *req =
        messages_request_parse(r->body, r->body_len, engine_presets(a->e), counting, err, sizeof err);
    if (!req) {
        srv_respond_error(c, 400, "invalid_request", err, NULL);
        return NULL;
    }
    const char *path = counting ? "/v1/messages/count_tokens" : "/v1/messages";
    for (size_t i = 0; i < req->n_ignored; i++)
        note(a, &a->ignored, req->ignored[i], "ignored request field \"%s\" on %s (logged once)\n", path,
             "ignored request fields: %d names logged, no further names are logged\n");
    for (size_t i = 0; i < req->n_dropped; i++)
        note(a, &a->dropped, req->dropped[i], "dropped a tool of type \"%s\" on %s (logged once)\n", path,
             "dropped tools: %d types logged, no further types are logged\n");
    if (req->fallback)
        note(a, &a->fallbacks, req->fallback,
             "tool_choice \"%s\" needs a dropped tool on %s: auto is used (logged once)\n", path,
             "tool_choice fallbacks: %d values logged, no further values are logged\n");
    const char *version = header_of(r, "anthropic-version");
    if (version)
        note(a, &a->versions, version, "anthropic-version \"%s\" seen on %s (logged once)\n", path,
             "anthropic-version: %d values logged, no further values are logged\n");
    return req;
}

static int check_bytes(api *a, srv_conn *c, const engine_request *r);

static void count_closed(void *user) {
    ((pending_count *)user)->conn = NULL;  // freed when the engine answers
}

// Counting takes no slot and no place in the queue: it generates nothing, and the engine does it on its own side
// (engine_count, engine.h).
static void count_tokens(api *a, srv_conn *c, const srv_request *r) {
    if (admit(a, c, r)) return;
    chat_request *req = read_messages(a, c, r, 1);
    if (!req) return;
    if (check_bytes(a, c, &req->engine)) {
        chat_request_free(req);
        return;
    }
    if (a->n_counts >= API_MAX_COUNTS) {
        chat_request_free(req);
        srv_respond_error(c, 429, "busy", "Too many requests wait to be counted.", "Try again after a moment.");
        return;
    }
    pending_count *k = calloc(1, sizeof *k);
    if (k) {
        k->conn = c;
        k->req = req;
        k->id = ++a->count;
    }
    if (!k || engine_count(a->e, &req->engine, k->id)) {
        free(k);
        chat_request_free(req);
        srv_respond_error(c, 500, "server_error", "The tokens could not be counted.", "See the server's log.");
        return;
    }
    k->next = a->counts;
    a->counts = k;
    a->n_counts++;
    srv_on_close(c, count_closed, k);
}

static void counted(api *a, const engine_event *ev) {
    for (pending_count **p = &a->counts; *p; p = &(*p)->next) {
        pending_count *k = *p;
        if (k->id != ev->count_id) continue;
        *p = k->next;
        a->n_counts--;
        if (k->conn) {
            const char *type = NULL, *hint = NULL;
            char message[256];
            int status = ev->prompt_tokens < 0 ? 0 : token_cap(a, ev->prompt_tokens, &type, message, sizeof message, &hint);
            if (status) {
                srv_respond_error(k->conn, status, type, message, hint);
            } else if (ev->prompt_tokens < 0) {
                srv_respond_error(k->conn, 500, "server_error", "The tokens could not be counted.", "See the server's log.");
            } else {
                char body[64];
                int len = snprintf(body, sizeof body, "{\"input_tokens\":%lld}", (long long)ev->prompt_tokens);
                srv_respond(k->conn, 200, "application/json", NULL, body, (size_t)len);
            }
            srv_on_close(k->conn, NULL, NULL);  // as in api_pump: it must not find the freed record
        }
        chat_request_free(k->req);
        free(k);
        return;
    }
}

// The bytes of text of a prompt: what the engine would tokenize (messages, thinking, tool calls and results, the tools, the prefill).
static size_t prompt_bytes(const engine_request *r) {
    size_t n = 0;
#define ADD(s) n += (s) ? strlen(s) : 0
    for (size_t i = 0; i < r->n_messages; i++) {
        const engine_message *m = &r->messages[i];
        ADD(m->content);
        ADD(m->reasoning);
        for (size_t k = 0; k < m->n_tool_calls; k++) {
            ADD(m->tool_calls[k].name);
            ADD(m->tool_calls[k].arguments);
        }
    }
    ADD(r->tools_json);
    ADD(r->prefill);
#undef ADD
    return n;
}

// 0, or -1 if the prompt is over the byte cap and the request has been answered (413), before anything is tokenized
static int check_bytes(api *a, srv_conn *c, const engine_request *r) {
    size_t n = prompt_bytes(r);
    if (n <= (size_t)a->max_prompt_bytes) return 0;
    char message[256];
    snprintf(message, sizeof message, "The prompt is %zu bytes; the limit is %lld bytes.", n, a->max_prompt_bytes);
    srv_respond_error(c, 413, "too_large", message, "Shorten the conversation.");
    return -1;
}

// POST /v1/chat/completions and POST /v1/messages: the same slot, queue and engine
static void chat(api *a, srv_conn *c, const srv_request *r) {
    if (admit(a, c, r)) return;
    chat_request *req;
    if (srv_is_anthropic(c)) {
        req = read_messages(a, c, r, 0);
    } else {
        char err[256];
        req = chat_request_parse(r->body, r->body_len, engine_presets(a->e), err, sizeof err);
        if (!req) srv_respond_error(c, 400, "invalid_request", err, "Correct the request.");
    }
    if (!req) return;
    if (check_bytes(a, c, &req->engine)) {
        chat_request_free(req);
        return;
    }
    // the running turn and the waiting requests (also those that are still tokenized) fill the queue; the tokenizations of clients
    // that left are bounded too: the engine's memory for them is the bound of docs/dev/server-api.md
    if (a->n_queue + (a->running ? 1 : 0) > a->max_queue || a->n_tokenizing >= a->max_queue + 1 + API_MAX_ORPHANS) {
        chat_request_free(req);
        srv_respond_error(c, 429, "busy", "The server is busy and its queue is full.", "Try again after a moment.");
        return;
    }
    job *j = calloc(1, sizeof *j);
    if (!j) {
        chat_request_free(req);
        srv_respond_error(c, 500, "server_error", "The server is out of memory.", "Try again later.");
        return;
    }
    j->a = a;
    j->conn = c;
    j->req = req;
    j->created = (long long)time(NULL);
    snprintf(j->id, sizeof j->id, "chatcmpl-%llu", ++a->count);
    j->msg.stream = req->stream;
    j->msg.model = req->model;
    snprintf(j->msg.id, sizeof j->msg.id, "msg_%llx%08llx", (unsigned long long)a->started, a->count);
    snprintf(j->model, sizeof j->model, "sluice%s%.80s", req->engine.preset ? ":" : "",
             req->engine.preset ? req->engine.preset : "");
    // every request is tokenized at once, beside the running turn; its turn starts when the slot is free and its tokens are here
    j->tok_id = ++a->count;
    if (engine_tokenize(a->e, &req->engine, j->tok_id)) {
        srv_respond_error(c, 500, "server_error", "The engine did not take the request.", "See the server's log.");
        job_free(j);
        return;
    }
    j->tok = 1;
    a->n_tokenizing++;
    if (a->tail)
        a->tail->next = j;
    else
        a->head = j;
    a->tail = j;
    a->n_queue++;
    if (a->n_queue > a->peak_queue_length) a->peak_queue_length = a->n_queue;
    srv_on_close(c, job_closed, j);
}

// ---- status and models

static const char *state_name(const api *a, engine_state s) {
    if (s == ENG_STARTING) return "starting";
    if (s == ENG_LOADING) return "loading";
    if (a->running || a->n_queue) return "busy";
    return s == ENG_CACHE_RELEASED ? "cache_released" : "ready";
}

static char *status_json(api *a) {
    engine_status s;
    engine_get_status(a->e, &s);
    update_peaks(a, &s);
    s.context_used = effective_context_used(a, &s);  // the tokens that the engine's state holds when idle
    yyjson_mut_val *root, *o;
    yyjson_mut_doc *d = new_doc(&root);
    if (!d) return NULL;
    yyjson_mut_obj_add_int(d, root, "api_version", 1);
    yyjson_mut_obj_add_str(d, root, "state", state_name(a, s.state));

    o = yyjson_mut_obj_add_obj(d, root, "model");
    add_text(d, o, "file", s.model_file);
    add_text(d, o, "quantization", s.quantization);
    o = yyjson_mut_obj_add_obj(d, root, "context");
    add_count(d, o, "used", s.context_used);
    add_count(d, o, "limit", s.context_limit);
    if (s.context_configured > 0) add_count(d, o, "configured", s.context_configured);
    o = yyjson_mut_obj_add_obj(d, root, "speed");
    add_real(d, o, "generation_live", s.generation_live);
    add_real(d, o, "generation_last", s.generation_last);
    add_real(d, o, "prompt_last", s.prompt_last);

    o = yyjson_mut_obj_add_obj(d, root, "expert_cache");
    add_count(d, o, "size_bytes", s.cache_size_bytes);
    add_count(d, o, "target_bytes", s.cache_target_bytes);
    add_real(d, o, "hit_rate", s.cache_hit_rate);
    add_text(d, o, "phase", s.cache_phase);
    if (s.n_cache_events) {
        yyjson_mut_val *list = yyjson_mut_obj_add_arr(d, o, "events");
        for (size_t i = 0; i < s.n_cache_events; i++) {
            yyjson_mut_val *ev = yyjson_mut_arr_add_obj(d, list);
            yyjson_mut_obj_add_sint(d, ev, "time", s.cache_events[i].time);
            add_text(d, ev, "kind", s.cache_events[i].kind);
            yyjson_mut_obj_add_sint(d, ev, "size_bytes", s.cache_events[i].size_bytes);
        }
    }
    o = yyjson_mut_obj_add_obj(d, root, "restore_points");
    add_count(d, o, "count", s.restore_points);
    add_count(d, o, "bytes", s.restore_points_bytes);
    add_count(d, o, "budget_bytes", s.restore_points_budget_bytes);
    add_count(d, o, "point_bytes", s.restore_point_bytes);
    if (s.governor_target_bytes >= 0) { // only when a governor runs
        o = yyjson_mut_obj_add_obj(d, root, "governor");
        add_count(d, o, "target_bytes", s.governor_target_bytes);
        add_count(d, o, "min_cache_bytes", s.governor_min_bytes);
        add_count(d, o, "shrinks", s.governor_shrinks);
        add_count(d, o, "grows", s.governor_grows);
        add_count(d, o, "restore_points_dropped", s.restore_points_dropped);
    }
    o = yyjson_mut_obj_add_obj(d, root, "memory");
    add_count(d, o, "available_bytes", s.memory_available_bytes);
    add_count(d, o, "cgroup_limit_bytes", s.memory_cgroup_limit_bytes);
    o = yyjson_mut_obj_add_obj(d, root, "gpu");
    add_count(d, o, "clock_mhz", s.gpu_clock_mhz);
    if (s.gpu_throttled >= 0) yyjson_mut_obj_add_bool(d, o, "throttled", s.gpu_throttled != 0);
    add_text(d, o, "throttle_reasons", s.gpu_throttle_reasons);
    if (s.n_thinking_levels) {
        o = yyjson_mut_obj_add_obj(d, root, "thinking");
        add_text(d, o, "default", s.thinking_default);
        yyjson_mut_val *list = yyjson_mut_obj_add_arr(d, o, "levels");
        for (size_t i = 0; i < s.n_thinking_levels; i++) yyjson_mut_arr_add_str(d, list, s.thinking_levels[i]);
    }
    if (s.draft_max > 0) {
        o = yyjson_mut_obj_add_obj(d, root, "drafting");
        yyjson_mut_obj_add_sint(d, o, "max", s.draft_max);
        add_count(d, o, "drafted", s.drafted);
        add_count(d, o, "accepted", s.accepted);
    }
    o = yyjson_mut_obj_add_obj(d, root, "queue");
    yyjson_mut_obj_add_int(d, o, "waiting", a->n_queue);

    // a part without any value is left out
    static const char *const parts[] = {"model", "context", "speed", "expert_cache", "memory", "gpu"};
    for (size_t i = 0; i < sizeof parts / sizeof *parts; i++)
        if (!yyjson_mut_obj_size(yyjson_mut_obj_get(root, parts[i]))) yyjson_mut_obj_remove_key(root, parts[i]);
    return write_doc(d);
}

static char *models_json(api *a) {
    engine_status s;
    engine_get_status(a->e, &s);
    yyjson_mut_val *root;
    yyjson_mut_doc *d = new_doc(&root);
    if (!d) return NULL;
    yyjson_mut_obj_add_str(d, root, "object", "list");
    yyjson_mut_val *list = yyjson_mut_obj_add_arr(d, root, "data");
    const char *const *presets = engine_presets(a->e);
    for (int i = -1; i < 0 || (presets && presets[i]); i++) {
        yyjson_mut_val *m = yyjson_mut_arr_add_obj(d, list);
        char id[96];
        snprintf(id, sizeof id, "sluice%s%.80s", i < 0 ? "" : ":", i < 0 ? "" : presets[i]);
        yyjson_mut_obj_add_strcpy(d, m, "id", id);
        yyjson_mut_obj_add_str(d, m, "object", "model");
        yyjson_mut_obj_add_sint(d, m, "created", a->started);
        yyjson_mut_obj_add_str(d, m, "owned_by", "sluice");
        if (i < 0) {
            yyjson_mut_val *meta = yyjson_mut_obj_add_obj(d, m, "meta");
            add_text(d, meta, "file", s.model_file);
            add_text(d, meta, "quantization", s.quantization);
            if (s.sha256)
                yyjson_mut_obj_add_str(d, meta, "sha256", s.sha256);
            else
                yyjson_mut_obj_add_null(d, meta, "sha256");
            add_count(d, meta, "n_ctx", s.context_limit);
        }
    }
    return write_doc(d);
}

static char *anthropic_models_json(api *a) {
    engine_status s;
    engine_get_status(a->e, &s);
    yyjson_mut_val *root;
    yyjson_mut_doc *d = new_doc(&root);
    if (!d) return NULL;
    char created[32] = "1970-01-01T00:00:00Z";
    time_t when = (time_t)a->started;
    struct tm tm;
    if (gmtime_r(&when, &tm)) strftime(created, sizeof created, "%Y-%m-%dT%H:%M:%SZ", &tm);
    yyjson_mut_val *list = yyjson_mut_obj_add_arr(d, root, "data");
    const char *const *presets = engine_presets(a->e);
    char id[96], name[200], last[96] = "sluice";
    for (int i = -1; i < 0 || (presets && presets[i]); i++) {
        snprintf(id, sizeof id, "sluice%s%.80s", i < 0 ? "" : ":", i < 0 ? "" : presets[i]);
        if (i < 0)
            snprintf(name, sizeof name, "sluice%s%.150s", s.model_file ? ": " : "", s.model_file ? s.model_file : "");
        else
            snprintf(name, sizeof name, "sluice, preset %.80s", presets[i]);
        yyjson_mut_val *m = yyjson_mut_arr_add_obj(d, list);
        yyjson_mut_obj_add_str(d, m, "type", "model");
        yyjson_mut_obj_add_strcpy(d, m, "id", id);
        yyjson_mut_obj_add_strcpy(d, m, "display_name", name);
        yyjson_mut_obj_add_strcpy(d, m, "created_at", created);
        add_count(d, m, "max_input_tokens", s.context_limit);
        memcpy(last, id, sizeof last);
    }
    // one page holds them all: limit, before_id and after_id are not used
    yyjson_mut_obj_add_str(d, root, "first_id", "sluice");
    yyjson_mut_obj_add_strcpy(d, root, "last_id", last);
    yyjson_mut_obj_add_bool(d, root, "has_more", 0);
    return write_doc(d);
}

static void health(api *a, srv_conn *c) {
    engine_status s;
    engine_get_status(a->e, &s);
    if (s.state == ENG_STARTING || s.state == ENG_LOADING) {
        srv_respond_error(c, 503, "loading", "The model is not loaded yet.", "Wait and try again.");
        return;
    }
    const char *body = a->running || a->n_queue ? "{\"status\":\"ok\",\"state\":\"busy\"}" : "{\"status\":\"ok\",\"state\":\"ready\"}";
    srv_respond(c, 200, "application/json", NULL, body, strlen(body));
}

// ---- the status stream

static void sub_closed(void *user) {
    ((sub *)user)->conn = NULL;  // removed by api_pump
}

static void sub_send(sub *s, const char *status, long long now) {
    char *copy = strdup(status);
    if (!copy) return;
    free(s->last);
    s->last = copy;
    s->sent_at = now;
    srv_sse_send(s->conn, NULL, status);  // a failure ends in sub_closed
}

static void sweep_sub_list(sub **head, int *count) {
    for (sub **p = head; *p;) {
        sub *s = *p;
        if (s->conn) {
            p = &s->next;
            continue;
        }
        *p = s->next;
        free(s->last);
        free(s);
        (*count)--;
    }
}

static void sweep_subs(api *a) {
    sweep_sub_list(&a->subs, &a->n_subs);
}

static void experts_touch(api *a, long long now) {
    if (!a->experts_telem_on) {
        engine_set_experts_telemetry(a->e, 1);
        a->experts_telem_on = 1;
    }
    a->experts_last_seen = now;
}

static void experts_maybe_idle_off(api *a, long long now) {
    if (!a->n_expert_subs && a->experts_telem_on && now - a->experts_last_seen >= a->expert_idle_ms) {
        engine_set_experts_telemetry(a->e, 0);
        a->experts_telem_on = 0;
        free(a->last_experts_json);
        a->last_experts_json = NULL;
    }
}

static int text_append_bytes(text *t, const char *s, size_t n) {
    if (t->len + n + 1 > t->cap) {
        size_t cap = t->cap ? t->cap : 256;
        while (cap < t->len + n + 1) cap *= 2;
        char *p = realloc(t->p, cap);
        if (!p) return -1;
        t->p = p;
        t->cap = cap;
    }
    memcpy(t->p + t->len, s, n);
    t->len += n;
    t->p[t->len] = '\0';
    return 0;
}

static int append_u32_array(text *t, const uint32_t *arr, size_t n, unsigned long long *sum) {
    if (text_append_bytes(t, "[", 1)) return -1;
    char buf[32];
    for (size_t i = 0; i < n; i++) {
        uint32_t v = arr ? arr[i] : 0;
        *sum += (unsigned long long)v;
        int len = snprintf(buf, sizeof buf, i ? ",%u" : "%u", v);
        if (len < 0 || text_append_bytes(t, buf, (size_t)len)) return -1;
    }
    return text_append_bytes(t, "]", 1);
}

static char *build_experts_json(api *a) {
    engine_experts ex;
    if (engine_get_experts(a->e, &ex, 1) < 0 || ex.n_layers <= 0 || ex.n_experts <= 0 || !ex.tier ||
        (size_t)ex.n_layers > SIZE_MAX / (size_t)ex.n_experts) {
        return strdup("{\"api_version\":1,\"available\":false,\"n_layers\":0,\"n_experts\":0}");
    }
    const size_t total = (size_t)ex.n_layers * (size_t)ex.n_experts;
    char *tier = malloc(total + 1);
    if (!tier) return NULL;
    size_t counts[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < total; i++) {
        uint8_t tv = ex.tier[i] <= 3 ? ex.tier[i] : 1;
        tier[i] = (char)('0' + tv);
        counts[tv]++;
    }
    tier[total] = '\0';

    text routed_txt = {0}, misses_txt = {0};
    unsigned long long routed_total = 0, misses_total = 0;
    int bad = append_u32_array(&routed_txt, ex.routed, total, &routed_total);
    bad |= append_u32_array(&misses_txt, ex.misses, total, &misses_total);

    text out = {0};
    if (!bad) {
        char head[512];
        int hlen = snprintf(head, sizeof head,
                            "{\"api_version\":1,\"available\":true,\"n_layers\":%d,\"n_experts\":%d,"
                            "\"slots_used\":%d,\"slots_total\":%d,"
                            "\"ram_experts\":%zu,\"nvme_experts\":%zu,\"prefetched_experts\":%zu,\"pinned_experts\":%zu,"
                            "\"routed_total\":%llu,\"misses_total\":%llu,\"tier\":\"",
                            ex.n_layers, ex.n_experts, ex.slots_used, ex.slots_total,
                            counts[0], counts[1], counts[2], counts[3], routed_total, misses_total);
        bad |= hlen < 0 || text_append_bytes(&out, head, (size_t)hlen);
        bad |= text_append_bytes(&out, tier, total);
        bad |= text_append_bytes(&out, "\",\"routed\":", 11);
        bad |= text_append_bytes(&out, routed_txt.p, routed_txt.len);
        bad |= text_append_bytes(&out, ",\"misses\":", 10);
        bad |= text_append_bytes(&out, misses_txt.p, misses_txt.len);
        bad |= text_append_bytes(&out, "}", 1);
    }
    free(tier);
    free(routed_txt.p);
    free(misses_txt.p);
    if (bad) {
        free(out.p);
        return NULL;
    }
    return out.p;
}

static void experts_get(api *a, srv_conn *c) {
    long long now = now_ms();
    experts_touch(a, now);
    if (a->n_expert_subs > 0 && a->last_experts_json && now - a->last_experts_at < EXPERT_EVENT_MS) {
        srv_respond(c, 200, "application/json", NULL, a->last_experts_json, strlen(a->last_experts_json));
        return;
    }
    char *json = build_experts_json(a);
    if (!json) {
        srv_respond_error(c, 500, "server_error", "The server is out of memory.", "Try again later.");
        return;
    }
    free(a->last_experts_json);
    a->last_experts_json = json;
    a->last_experts_at = now;
    srv_respond(c, 200, "application/json", NULL, json, strlen(json));
}

static void subscribe_experts(api *a, srv_conn *c) {
    sweep_sub_list(&a->expert_subs, &a->n_expert_subs);
    if (a->n_expert_subs >= API_MAX_SUBSCRIBERS) {
        srv_respond_error(c, 429, "busy", "The server has too many expert streams.",
                          "Close one, or poll /v1/sluice/experts.");
        return;
    }
    long long now = now_ms();
    experts_touch(a, now);
    char *json = NULL;
    if (a->last_experts_json && now - a->last_experts_at < EXPERT_EVENT_MS) {
        json = a->last_experts_json;
    } else {
        json = build_experts_json(a);
        if (!json) {
            srv_respond_error(c, 500, "server_error", "The server is out of memory.", "Try again later.");
            return;
        }
        free(a->last_experts_json);
        a->last_experts_json = json;
        a->last_experts_at = now;
    }
    sub *s = calloc(1, sizeof *s);
    if (!s) {
        srv_respond_error(c, 500, "server_error", "The server is out of memory.", "Try again later.");
        return;
    }
    s->a = a;
    s->conn = c;
    srv_on_close(c, sub_closed, s);
    s->next = a->expert_subs;
    a->expert_subs = s;
    a->n_expert_subs++;
    if (a->n_expert_subs == 1 || a->next_expert_check < now) a->next_expert_check = now + EXPERT_EVENT_MS;
    if (!srv_sse_start(c)) {
        s->sent_at = now;
        srv_sse_send(c, NULL, json);
    }
}

static void publish_experts(api *a) {
    sweep_sub_list(&a->expert_subs, &a->n_expert_subs);
    long long now = now_ms();
    if (!a->n_expert_subs) {
        experts_maybe_idle_off(a, now);
        return;
    }
    a->experts_last_seen = now;
    if (now < a->next_expert_check) return;
    char *json = build_experts_json(a);
    if (json) {
        free(a->last_experts_json);
        a->last_experts_json = json;
        a->last_experts_at = now;
        for (sub *s = a->expert_subs; s; s = s->next) {
            if (now - s->sent_at >= EXPERT_EVENT_MS) {
                s->sent_at = now;
                srv_sse_send(s->conn, NULL, json);
            }
        }
    }
    a->next_expert_check = now + EXPERT_EVENT_MS;
}

static void subscribe(api *a, srv_conn *c) {
    sweep_subs(a);
    if (a->n_subs >= API_MAX_SUBSCRIBERS) {
        srv_respond_error(c, 429, "busy", "The server has too many status streams.", "Close one, or poll /v1/sluice/status.");
        return;
    }
    sub *s = calloc(1, sizeof *s);
    char *status = s ? status_json(a) : NULL;
    if (!status) {
        free(s);
        srv_respond_error(c, 500, "server_error", "The server is out of memory.", "Try again later.");
        return;
    }
    s->a = a;
    s->conn = c;
    srv_on_close(c, sub_closed, s);
    s->next = a->subs;
    a->subs = s;
    a->n_subs++;
    if (!srv_sse_start(c)) sub_send(s, status, now_ms());
    free(status);
}

static void publish(api *a) {
    sweep_subs(a);
    if (!a->subs) return;
    long long now = now_ms();
    if (now < a->next_check) return;
    char *status = status_json(a);
    long long next = now + EVENT_MS;
    for (sub *s = a->subs; status && s; s = s->next) {
        if (!strcmp(status, s->last ? s->last : "")) continue;
        if (now - s->sent_at >= EVENT_MS)
            sub_send(s, status, now);
        else if (s->sent_at + EVENT_MS < next)
            next = s->sent_at + EVENT_MS;  // a change is waiting for its turn
    }
    a->next_check = next;
    free(status);
}

// ---- metrics (the Prometheus text format)

__attribute__((format(printf, 2, 3))) static int line(text *t, const char *fmt, ...) {
    char s[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(s, sizeof s, fmt, ap);
    va_end(ap);
    return text_add(t, s);
}

static int family(text *t, const char *name, const char *type, const char *help) {
    return line(t, "# HELP %s %s\n# TYPE %s %s\n", name, help, name, type);
}

static void metrics(api *a, srv_conn *c) {
    engine_status st;
    engine_get_status(a->e, &st);
    update_peaks(a, &st);
    int events = 0, expert_events = 0;
    for (const sub *s = a->subs; s; s = s->next) events += s->conn != NULL;
    for (const sub *s = a->expert_subs; s; s = s->next) expert_events += s->conn != NULL;
    text t = {0};
    int bad = family(&t, "sluice_requests_total", "counter", "Requests answered, by endpoint and HTTP status.");
    for (int e = 0; e < N_ENDPOINTS; e++)
        for (int i = 0; i < N_CODES; i++) {
            char code[16] = "other";
            if (codes[i]) snprintf(code, sizeof code, "%d", codes[i]);
            if (a->requests[e][i])
                bad |= line(&t, "sluice_requests_total{endpoint=\"%s\",code=\"%s\"} %llu\n", endpoints[e], code,
                            a->requests[e][i]);
        }
    bad |= family(&t, "sluice_queue_length", "gauge", "Requests waiting behind the running one.");
    bad |= line(&t, "sluice_queue_length %d\n", a->n_queue);
    bad |= family(&t, "sluice_active_streams", "gauge", "Open event streams: chat answers, status streams, and expert map streams.");
    bad |= line(&t, "sluice_active_streams{kind=\"chat\"} %d\n", a->running && a->running->conn && a->running->streaming);
    bad |= line(&t, "sluice_active_streams{kind=\"events\"} %d\n", events);
    bad |= line(&t, "sluice_active_streams{kind=\"experts\"} %d\n", expert_events);
    const struct {
        const char *name, *help;
        unsigned long long value;
    } tokens[] = {
        {"sluice_generated_tokens_total", "Tokens generated, counted when a request ends.", a->generated_tokens},
        {"sluice_prompt_tokens_total", "Prompt tokens, counted when a request ends.", a->prompt_tokens},
        {"sluice_cached_tokens_total", "Prompt tokens that were reused.", a->cached_tokens},
    };
    for (int i = 0; i < 3; i++)
        bad |= family(&t, tokens[i].name, "counter", tokens[i].help) | line(&t, "%s %llu\n", tokens[i].name, tokens[i].value);
    bad |= family(&t, "sluice_engine_state", "gauge", "1 for the state of the server, 0 for the others.");
    static const char *const states[] = {"starting", "loading", "ready", "busy", "cache_released"};
    for (int i = 0; i < 5; i++)
        bad |= line(&t, "sluice_engine_state{state=\"%s\"} %d\n", states[i], !strcmp(states[i], state_name(a, st.state)));
    const int64_t ctx_used = effective_context_used(a, &st);
    const double decode_tps = st.generation_live >= 0 ? st.generation_live : st.generation_last;
    if (st.cache_size_bytes >= 0)
        bad |= family(&t, "sluice_expert_cache_size_bytes", "gauge", "Current resident size of the expert cache, in bytes.") |
               line(&t, "sluice_expert_cache_size_bytes %lld\n", (long long)st.cache_size_bytes);
    if (st.cache_target_bytes >= 0)
        bad |= family(&t, "sluice_expert_cache_target_bytes", "gauge", "Target size of the expert cache, in bytes.") |
               line(&t, "sluice_expert_cache_target_bytes %lld\n", (long long)st.cache_target_bytes);
    if (is_finite_nonneg(st.cache_hit_rate))
        bad |= family(&t, "sluice_expert_cache_hit_rate", "gauge", "Expert cache hit ratio from 0 to 1.") |
               line(&t, "sluice_expert_cache_hit_rate %.6f\n", st.cache_hit_rate / 100.0);
    if (st.cache_hits >= 0)
        bad |= family(&t, "sluice_expert_cache_hits_total", "counter", "Cumulative expert cache hits.") |
               line(&t, "sluice_expert_cache_hits_total %lld\n", (long long)st.cache_hits);
    if (st.cache_misses >= 0)
        bad |= family(&t, "sluice_expert_cache_misses_total", "counter", "Cumulative expert cache misses.") |
               line(&t, "sluice_expert_cache_misses_total %lld\n", (long long)st.cache_misses);
    if (st.cache_bytes_read >= 0)
        bad |= family(&t, "sluice_expert_cache_nvme_read_bytes_total", "counter", "Cumulative bytes read from NVMe into the expert cache (including prefetch).") |
               line(&t, "sluice_expert_cache_nvme_read_bytes_total %lld\n", (long long)st.cache_bytes_read);
    if (is_finite_nonneg(decode_tps))
        bad |= family(&t, "sluice_decode_tokens_per_second", "gauge", "Live or last decode throughput, in tokens per second.") |
               line(&t, "sluice_decode_tokens_per_second %.2f\n", decode_tps);
    if (is_finite_nonneg(st.prompt_last))
        bad |= family(&t, "sluice_prompt_tokens_per_second", "gauge", "Last prompt processing throughput, in tokens per second.") |
               line(&t, "sluice_prompt_tokens_per_second %.2f\n", st.prompt_last);
    if (st.draft_max > 0 && st.drafted >= 0)
        bad |= family(&t, "sluice_draft_offered_total", "counter", "Cumulative draft tokens offered.") |
               line(&t, "sluice_draft_offered_total %lld\n", (long long)st.drafted);
    if (st.draft_max > 0 && st.accepted >= 0)
        bad |= family(&t, "sluice_draft_accepted_total", "counter", "Cumulative draft tokens accepted.") |
               line(&t, "sluice_draft_accepted_total %lld\n", (long long)st.accepted);
    if (ctx_used >= 0)
        bad |= family(&t, "sluice_context_used_tokens", "gauge", "Tokens currently held in the conversation slot.") |
               line(&t, "sluice_context_used_tokens %lld\n", (long long)ctx_used);
    if (st.context_limit >= 0)
        bad |= family(&t, "sluice_context_limit_tokens", "gauge", "Usable context limit, in tokens.") |
               line(&t, "sluice_context_limit_tokens %lld\n", (long long)st.context_limit);
    if (st.memory_available_bytes >= 0)
        bad |= family(&t, "sluice_memory_available_bytes", "gauge", "System memory available (MemAvailable), in bytes.") |
               line(&t, "sluice_memory_available_bytes %lld\n", (long long)st.memory_available_bytes);
    if (st.governor_shrinks >= 0)
        bad |= family(&t, "sluice_governor_shrinks_total", "counter", "Cumulative memory governor shrink steps.") |
               line(&t, "sluice_governor_shrinks_total %lld\n", (long long)st.governor_shrinks);
    if (st.governor_grows >= 0)
        bad |= family(&t, "sluice_governor_grows_total", "counter", "Cumulative memory governor grow steps.") |
               line(&t, "sluice_governor_grows_total %lld\n", (long long)st.governor_grows);
    if (st.gpu_clock_mhz >= 0)
        bad |= family(&t, "sluice_gpu_clock_mhz", "gauge", "Integrated GPU clock frequency, in MHz.") |
               line(&t, "sluice_gpu_clock_mhz %lld\n", (long long)st.gpu_clock_mhz);
    if (st.gpu_throttled >= 0)
        bad |= family(&t, "sluice_gpu_throttled", "gauge", "1 if the GPU is currently throttled, 0 otherwise.") |
               line(&t, "sluice_gpu_throttled %d\n", st.gpu_throttled != 0 ? 1 : 0);
    bad |= family(&t, "sluice_queue_length_peak", "gauge", "Highest observed queue length since server start.") |
           line(&t, "sluice_queue_length_peak %d\n", a->peak_queue_length);
    if (a->peak_context_used >= 0)
        bad |= family(&t, "sluice_context_used_tokens_peak", "gauge", "Highest observed conversation slot usage, in tokens, since server start.") |
               line(&t, "sluice_context_used_tokens_peak %lld\n", (long long)a->peak_context_used);
    if (a->peak_cache_size_bytes >= 0)
        bad |= family(&t, "sluice_expert_cache_size_bytes_peak", "gauge", "Highest observed resident expert cache size, in bytes, since server start.") |
               line(&t, "sluice_expert_cache_size_bytes_peak %lld\n", (long long)a->peak_cache_size_bytes);
    if (bad)
        srv_respond_error(c, 500, "server_error", "The server is out of memory.", "Try again later.");
    else
        srv_respond(c, 200, "text/plain; version=0.0.4; charset=utf-8", NULL, t.p, t.len);
    free(t.p);
}

// ---- routing and the loop

static const char web_headers[] =
    "Content-Security-Policy: default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:\r\n"
    "X-Content-Type-Options: nosniff\r\n"
    "Cache-Control: no-cache\r\n";

static int try_serve_web(const api *a, srv_conn *c, const srv_request *r) {
    size_t n = strcspn(r->target, "?");
    int is_root = (n == 1 && r->target[0] == '/');
    int is_web = (n >= 5 && !strncmp(r->target, "/web/", 5));
    if (!is_root && !is_web) return 0;
    if (!a->web_enabled || n >= 128 || strstr(r->target, "..") || memchr(r->target, '\\', n) || memchr(r->target, '%', n)) {
        srv_respond_error(c, 404, "not_found", "No such endpoint.", "See docs/dev/server-api.md for the endpoints.");
        return 1;
    }
    char path[128];
    memcpy(path, r->target, n);
    path[n] = '\0';
    const web_asset *wa = web_asset_find(path);
    if (!wa) {
        srv_respond_error(c, 404, "not_found", "No such endpoint.", "See docs/dev/server-api.md for the endpoints.");
        return 1;
    }
    if (strcmp(r->method, "GET") && strcmp(r->method, "HEAD")) {
        srv_respond_error_with(c, 405, "method_not_allowed", "This endpoint does not take this HTTP method.",
                               "Use the method in the Allow header.", "Allow: GET, HEAD\r\n");
        return 1;
    }
    srv_respond(c, 200, wa->content_type, web_headers, wa->data, wa->len);
    return 1;
}

void api_handle(srv_conn *c, const srv_request *r, void *user) {
    api *a = user;
    if (try_serve_web(a, c, r)) return;
    static const char *const allow_of[] = {"POST",      "GET, HEAD", "GET, HEAD", "GET, HEAD", "GET",
                                           "GET, HEAD", "POST",      "POST",      "GET, HEAD", "GET"};
    int route = endpoint_of(r->target);
    if (route == N_ENDPOINTS - 1) route = -1;
    if (route < 0) {
        srv_respond_error(c, 404, "not_found", "No such endpoint.", "See docs/dev/server-api.md for the endpoints.");
        return;
    }
    int ok = route == 0 || route == 6 || route == 7 ? !strcmp(r->method, "POST")
             : !strcmp(r->method, "GET") || (route != 4 && route != 9 && !strcmp(r->method, "HEAD"));
    if (!ok) {
        char allow[32];
        snprintf(allow, sizeof allow, "Allow: %s\r\n", allow_of[route]);
        srv_respond_error_with(c, 405, "method_not_allowed", "This endpoint does not take this HTTP method.",
                               "Use the method in the Allow header.", allow);
        return;
    }
    switch (route) {
    case 0: chat(a, c, r); break;
    case 1: health(a, c); break;
    case 2: respond_json(c, srv_is_anthropic(c) ? anthropic_models_json(a) : models_json(a)); break;
    case 3: respond_json(c, status_json(a)); break;
    case 4: subscribe(a, c); break;
    case 5: metrics(a, c); break;
    case 6: chat(a, c, r); break;
    case 7: count_tokens(a, c, r); break;
    case 8: experts_get(a, c); break;
    case 9: subscribe_experts(a, c); break;
    default: break;
    }
}

static int endpoint_of(const char *target) {
    size_t n = strcspn(target, "?");
    for (int i = 0; i < N_ENDPOINTS - 1; i++)
        if (strlen(endpoints[i]) == n && !strncmp(endpoints[i], target, n)) return i;
    return N_ENDPOINTS - 1;
}

void api_observe(void *user, const char *target, int status) {
    api *a = user;
    int code = 0;
    while (code < N_CODES - 1 && codes[code] != status) code++;
    a->requests[endpoint_of(target)][code]++;
}

void api_pump(api *a) {
    engine_event ev;
    for (int i = 0; i < MAX_PUMP && engine_next(a->e, &ev); i++) {
        if (ev.type == ENG_COUNT) {
            counted(a, &ev);
            continue;
        }
        if (ev.type == ENG_TOKENS) {
            tokens_ready(a, &ev);
            continue;
        }
        job *j = a->running;
        if (!j) continue;
        if (ev.type == ENG_PROMPT) {
            j->msg.prompt_tokens = ev.prompt_tokens;
            j->msg.cached_tokens = ev.cached_tokens;
            continue;
        }
        if (ev.type != ENG_DONE && ev.type != ENG_ERROR) {
            if (j->conn) add_piece(j, &ev);
            continue;
        }
        if (ev.type == ENG_DONE) {
            a->generated_tokens += (unsigned long long)ev.completion_tokens;
            a->prompt_tokens += (unsigned long long)ev.prompt_tokens;
            a->cached_tokens += (unsigned long long)ev.cached_tokens;
        }
        if (j->conn) {
            if (ev.type == ENG_ERROR)
                finish_error(j, &ev);
            else if (j->req->anthropic) {
                if (j->req->stream) begin_stream(j);
                msg_done(&j->msg, j->conn, &ev);  // a failure means the client is gone
            } else if (j->req->stream)
                finish_stream(j, &ev);
            else
                finish_body(j, &ev);
            // a failed answer leaves the callback set; it must not find the freed job
            srv_on_close(j->conn, NULL, NULL);
        }
        // the record becomes what the engine reports: also after a cancel or an error, so that it is always the engine's state
        prefix_query q = query_of(j);
        if (ev.type == ENG_ERROR)
            prefix_record_error(&a->slot, &q, ev.n_slot_tokens, ev.slot_tokens, ev.points, ev.n_points);
        else
            prefix_record(&a->slot, &q, ev.n_slot_tokens, ev.slot_tokens, ev.points, ev.n_points);
        end_job(a, j);
    }
    publish(a);
    publish_experts(a);
}

int api_wait_ms(const api *a) {
    long long now = now_ms();
    long long wait = -1;
    if (a->subs) {
        long long left = a->next_check - now;
        left = left < 1 ? 1 : left > EVENT_MS ? EVENT_MS : left;
        if (wait < 0 || left < wait) wait = left;
    }
    if (a->n_expert_subs) {
        long long left = a->next_expert_check - now;
        left = left < 1 ? 1 : left > EXPERT_EVENT_MS ? EXPERT_EVENT_MS : left;
        if (wait < 0 || left < wait) wait = left;
    } else if (a->experts_telem_on) {
        long long left = (a->experts_last_seen + a->expert_idle_ms) - now;
        left = left < 1 ? 1 : left > 60000 ? 60000 : left;
        if (wait < 0 || left < wait) wait = left;
    }
    return wait < 0 ? -1 : (int)wait;
}

api *api_create(engine *e, int queue) {
    if (queue < 0 || queue > API_MAX_QUEUE) return NULL;
    api *a = calloc(1, sizeof *a);
    if (!a) return NULL;
    a->e = e;
    a->max_queue = queue;
    a->max_prompt_bytes = API_DEFAULT_PROMPT_BYTES;
    a->expert_idle_ms = EXPERT_IDLE_OFF_MS;
    a->web_enabled = 1;
    a->peak_queue_length = 0;
    a->peak_context_used = -1;
    a->peak_cache_size_bytes = -1;
    a->started = (long long)time(NULL);
    a->log = stderr;
    return a;
}

void api_set_log(api *a, FILE *log) { a->log = log; }

void api_set_limits(api *a, long long max_prompt_bytes, long long max_prompt_tokens) {
    a->max_prompt_bytes = max_prompt_bytes > 0 ? max_prompt_bytes : API_DEFAULT_PROMPT_BYTES;
    a->max_prompt_tokens = max_prompt_tokens > 0 ? max_prompt_tokens : 0;
}

void api_set_expert_idle_ms(api *a, long long ms) {
    a->expert_idle_ms = ms > 0 ? ms : EXPERT_IDLE_OFF_MS;
}

void api_set_web(api *a, int enabled) {
    a->web_enabled = enabled ? 1 : 0;
}

void api_destroy(api *a) {
    if (!a) return;
    prefix_clear(&a->slot);
    job_free(a->running);
    while (a->orphans) {
        job *next = a->orphans->next;
        job_free(a->orphans);
        a->orphans = next;
    }
    while (a->head) {
        job *next = a->head->next;
        job_free(a->head);
        a->head = next;
    }
    while (a->counts) {
        pending_count *next = a->counts->next;
        chat_request_free(a->counts->req);
        free(a->counts);
        a->counts = next;
    }
    while (a->subs) {
        sub *next = a->subs->next;
        free(a->subs->last);
        free(a->subs);
        a->subs = next;
    }
    while (a->expert_subs) {
        sub *next = a->expert_subs->next;
        free(a->expert_subs->last);
        free(a->expert_subs);
        a->expert_subs = next;
    }
    free(a->last_experts_json);
    free(a);
}
