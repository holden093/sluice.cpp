// The stand-in engine (engine_stub.h): a worker thread writes the canned events of one turn into a list; an eventfd is
// readable while the list is not empty. It also keeps a slot of tokens (and restore points) as a real engine would, so that
// the server's prefix reuse can be tested against it (engine.h, "Prefix reuse").
#include "engine_stub.h"

#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <time.h>
#include <unistd.h>

#include "yyjson.h"

#define BATCH 16  // tokens of the prompt that one step processes
#define STUB_EXP_LAYERS 40
#define STUB_EXP_PER_LAYER 256
#define STUB_EXP_TOTAL (STUB_EXP_LAYERS * STUB_EXP_PER_LAYER)
#define STUB_EXP_SLOTS_TOTAL 5301
#define STUB_EXP_SLOTS_USED 5120

// The stand-in's tokens: a byte is its own token (0..255), and these are markers.
enum {
    T_BOS = 256,
    T_THINK_ON,
    T_TOOLS,
    T_ROLE_SYSTEM,
    T_ROLE_USER,
    T_ROLE_ASSISTANT,
    T_ROLE_TOOL,
    T_END,
    T_THINK_OPEN,
    T_THINK_CLOSE,
    T_CALL_OPEN,
    T_ARGS,
    T_CALL_CLOSE,
    T_ERROR_RESULT,
    T_RENDER_DIFF,
    T_EFFORT,
};

typedef struct {
    engine_token *p;
    size_t n, cap;
} tvec;

static void tv_add(tvec *v, engine_token t) {
    if (v->n == v->cap) {
        v->cap = v->cap ? v->cap * 2 : 64;
        v->p = realloc(v->p, v->cap * sizeof *v->p);
        if (!v->p) abort();  // a test engine
    }
    v->p[v->n++] = t;
}

static void tv_str(tvec *v, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) tv_add(v, (unsigned char)s[i]);
}

typedef struct count {
    struct count *next;
    const engine_request *r;
    uint64_t id;
    int tokens;  // an ENG_TOKENS is wanted, not an ENG_COUNT
} count;

#define STUB_TOKENIZERS 4  // a pool: the tokenizations run beside each other and beside a turn (engine.h)

typedef struct node {
    struct node *next;
    engine_event ev;
    engine_token *tok;  // copies for the event: tokens, or the slot
    size_t *pts;
    char *key;
    char text[];
} node;

struct engine {
    engine_stub_options opt;
    engine_trim trim;
    int max_points;
    pthread_t worker, counter, tokenizer[STUB_TOKENIZERS];
    count *counts, *last_count;  // waiting for the counter thread
    count *toks, *last_tok;      // waiting for the tokenizer threads: neither a turn nor a count nor a slow tokenization holds up another tokenization
    int end_waiting;             // a turn's last event has not been taken
    pthread_mutex_t lock;
    pthread_cond_t wake;
    int fd;
    node *head, *tail, *given;
    const engine_request *turn;  // for the worker, until it takes it
    int active;                  // from engine_start until the last event is queued
    int cancel, quit;
    long long ready_at;
    long long context_used;
    long long processed;  // tokens of prompts that were processed (engine_stub_processed)
    int64_t cache_hits, cache_misses, cache_bytes_read;
    int exp_telem_on;
    uint32_t exp_tick;
    uint8_t exp_tier[STUB_EXP_TOTAL];
    uint32_t exp_routed[STUB_EXP_TOTAL];
    uint32_t exp_misses[STUB_EXP_TOTAL];
    uint8_t exp_tier_out[STUB_EXP_TOTAL];
    uint32_t exp_routed_out[STUB_EXP_TOTAL];
    uint32_t exp_misses_out[STUB_EXP_TOTAL];
    // of the worker, for the turn in progress
    int64_t completion, prompt, cached;
    const char *matched;  // the stop string that ended the reply
    int64_t room;         // completion tokens that max_tokens and the context allow
    char tag[101];   // the start of the last user message, for the log
    char tool[2][128];  // the names in the tool-call events
    // the slot: only the worker touches it
    tvec slot;
    int slot_unknown;
    char slot_key[256];   // the state key of the turn that made the slot: a resume under another key starts over
    char key_extra[128];  // under lock: engine_stub_set_key_extra changes it
    size_t points[64];
    size_t n_points;
    int in_think, open_call;  // the generated answer so far
};

static const char *const presets[] = {"planner", "coder", NULL};
static const char *const levels[] = {"xhigh", "high", "low", "off"};
static const engine_cache_event cache_events[] = {{1796515100, "grow", 8589934592LL}};

static long long now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

// Waits up to ms, or until the turn is cancelled or the engine ends. 1 if it must stop.
static int stopped(engine *e, int ms) {
    long long end = now_ms() + ms;
    struct timespec t = {.tv_sec = (time_t)(end / 1000), .tv_nsec = (long)(end % 1000) * 1000000};
    pthread_mutex_lock(&e->lock);
    while (!e->cancel && !e->quit && now_ms() < end) pthread_cond_timedwait(&e->wake, &e->lock, &t);
    int s = e->cancel || e->quit;
    pthread_mutex_unlock(&e->lock);
    return s;
}

static void free_node(node *x) {
    if (!x) return;
    free(x->tok);
    free(x->pts);
    free(x->key);
    free(x);
}

// Queues a copy of ev; n bytes of text; tok/ntok, pts/npts and key are copied too (or NULL). A failed allocation ends the
// process: this is a test engine.
static void push_full(engine *e, engine_event ev, const char *text, size_t n, const engine_token *tok, size_t ntok,
                      const size_t *pts, size_t npts, const char *key) {
    node *x = calloc(1, sizeof *x + n + 1);
    if (!x) abort();
    memcpy(x->text, text, n);
    ev.text = x->text;
    if (tok && ntok) {
        x->tok = malloc(ntok * sizeof *tok);
        if (!x->tok) abort();
        memcpy(x->tok, tok, ntok * sizeof *tok);
    }
    if (pts && npts) {
        x->pts = malloc(npts * sizeof *pts);
        if (!x->pts) abort();
        memcpy(x->pts, pts, npts * sizeof *pts);
    }
    if (key) {
        x->key = strdup(key);
        if (!x->key) abort();
    }
    if (ev.type == ENG_TOKENS) {
        ev.tokens = x->tok;
        ev.state_key = x->key;
    } else if (ev.type == ENG_DONE || ev.type == ENG_ERROR) {
        ev.slot_tokens = x->tok;
        ev.points = x->pts;
        ev.n_points = npts;
    }
    x->ev = ev;
    pthread_mutex_lock(&e->lock);
    if (e->tail)
        e->tail->next = x;
    else
        e->head = x;
    e->tail = x;
    if (ev.type == ENG_DONE || ev.type == ENG_ERROR) {
        e->active = 0;
        e->end_waiting = 1;
        if (e->opt.log) {
            if (e->cancel)
                fprintf(e->opt.log, "cancel %s after %lld\n", e->tag, (long long)e->completion);
            else
                fprintf(e->opt.log, "end %s\n", e->tag);
        }
    }
    uint64_t one = 1;
    if (write(e->fd, &one, sizeof one) != sizeof one) abort();
    pthread_mutex_unlock(&e->lock);
}

// every last event of a turn carries the slot that the engine holds afterwards
static void push(engine *e, engine_event ev, const char *text, size_t n) {
    if (ev.type == ENG_DONE || ev.type == ENG_ERROR) {
        ev.n_slot_tokens = e->slot_unknown ? -1 : (int64_t)e->slot.n;
        push_full(e, ev, text, n, e->slot_unknown ? NULL : e->slot.p, e->slot_unknown ? 0 : e->slot.n,
                  e->slot_unknown ? NULL : e->points, e->slot_unknown ? 0 : e->n_points, NULL);
    } else {
        push_full(e, ev, text, n, NULL, 0, NULL, 0, NULL);
    }
}

// the generated text, as the tokens that a next request renders it into (render below): thinking, content, calls, the end
static void gen_text(engine *e, const char *text, size_t n) {
    tv_str(&e->slot, text, n);
}

static void gen_close(engine *e) {
    if (e->open_call >= 0) tv_add(&e->slot, T_CALL_CLOSE);
    e->open_call = -1;
    if (e->in_think) tv_add(&e->slot, T_THINK_CLOSE);
    e->in_think = 0;
}

static void piece(engine *e, engine_event_type type, const char *text, size_t n) {
    e->completion++;
    pthread_mutex_lock(&e->lock);
    e->context_used++;
    e->cache_hits += 9;
    e->cache_misses += 1;
    e->cache_bytes_read += 4096;
    pthread_mutex_unlock(&e->lock);
    if (type == ENG_REASONING) {
        if (!e->in_think) tv_add(&e->slot, T_THINK_OPEN);
        e->in_think = 1;
    } else {
        gen_close(e);
    }
    gen_text(e, text, n);
    push(e, (engine_event){.type = type}, text, n);
}

// a piece of a tool call; the first of a call has its id and name
static void call_piece(engine *e, int index, const char *id, const char *name, const char *text, size_t n) {
    e->completion++;
    if (e->open_call != index || id) {
        if (e->in_think) tv_add(&e->slot, T_THINK_CLOSE);
        e->in_think = 0;
        if (e->open_call >= 0) tv_add(&e->slot, T_CALL_CLOSE);
        tv_add(&e->slot, T_CALL_OPEN);
        if (name) gen_text(e, name, strlen(name));
        tv_add(&e->slot, T_ARGS);
        e->open_call = index;
    }
    gen_text(e, text, n);
    push(e, (engine_event){.type = ENG_TOOL_CALL, .tool_index = index, .tool_id = id, .tool_name = name}, text, n);
}

static void done(engine *e, const engine_request *r, engine_finish finish) {
    (void)r;
    if (finish == ENG_FINISH_STOP || finish == ENG_FINISH_TOOL_CALLS) {  // the answer is whole: it ends as a template ends it
        gen_close(e);
        tv_add(&e->slot, T_END);
    }
    push(e, (engine_event){.type = ENG_DONE, .finish = finish, .prompt_tokens = e->prompt,
                           .completion_tokens = e->completion, .stop_sequence = e->matched, .cached_tokens = e->cached}, "", 0);
}

static void error(engine *e, int status, const char *type, const char *message, const char *hint) {
    push(e, (engine_event){.type = ENG_ERROR, .error_status = status, .error_type = type, .error_message = message,
                           .error_hint = hint}, "", 0);
}

static const char *last_user(const engine_request *r) {
    for (size_t i = r->n_messages; i-- > 0;)
        if (!strcmp(r->messages[i].role, "user") && r->messages[i].content) return r->messages[i].content;
    return "";
}

// Content word by word, with max_tokens and stop applied. Returns 0 if the reply goes on, 1 if it has been ended.
static int say(engine *e, const engine_request *r, const char *text) {
    while (*text) {
        if (stopped(e, 0)) {
            done(e, r, ENG_FINISH_CANCELLED);
            return 1;
        }
        if (e->completion >= e->room) {
            done(e, r, ENG_FINISH_LENGTH);
            return 1;
        }
        size_t n = strcspn(text, " ");
        n += text[n] == ' ';
        const char *cut = NULL;
        for (size_t i = 0; i < r->n_stop; i++) {
            const char *at = strstr(text, r->stop[i]);
            if (at && at < text + n && (!cut || at < cut)) cut = at, e->matched = r->stop[i];
        }
        if (cut) {
            if (cut > text) piece(e, ENG_CONTENT, text, (size_t)(cut - text));
            done(e, r, ENG_FINISH_STOP);
            return 1;
        }
        piece(e, ENG_CONTENT, text, n);
        text += n;
    }
    return 0;
}

// the request as the engine received it, for the tests
static char *describe(const engine_request *r) {
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    yyjson_mut_val *o = yyjson_mut_obj(d);
    yyjson_mut_doc_set_root(d, o);
    yyjson_mut_obj_add_uint(d, o, "messages", r->n_messages);
    if (r->preset) yyjson_mut_obj_add_str(d, o, "preset", r->preset);
    if (r->reasoning_effort) yyjson_mut_obj_add_str(d, o, "reasoning_effort", r->reasoning_effort);
    yyjson_mut_obj_add_int(d, o, "enable_thinking", r->enable_thinking);
    if (r->set & ENG_SET_TEMPERATURE) yyjson_mut_obj_add_real(d, o, "temperature", r->temperature);
    if (r->set & ENG_SET_TOP_P) yyjson_mut_obj_add_real(d, o, "top_p", r->top_p);
    if (r->set & ENG_SET_TOP_K) yyjson_mut_obj_add_sint(d, o, "top_k", r->top_k);
    if (r->set & ENG_SET_MIN_P) yyjson_mut_obj_add_real(d, o, "min_p", r->min_p);
    if (r->set & ENG_SET_PRESENCE_PENALTY) yyjson_mut_obj_add_real(d, o, "presence_penalty", r->presence_penalty);
    if (r->set & ENG_SET_STEER_SCALE) yyjson_mut_obj_add_real(d, o, "steer_scale", r->steer_scale);
    if (r->set & ENG_SET_SEED) yyjson_mut_obj_add_sint(d, o, "seed", r->seed);
    if (r->prefill) yyjson_mut_obj_add_str(d, o, "prefill", r->prefill);
    if (r->one_tool_call) yyjson_mut_obj_add_bool(d, o, "one_tool_call", 1);
    size_t total_images = 0;
    for (size_t i = 0; i < r->n_messages; i++) total_images += r->messages[i].n_images;
    if (total_images) yyjson_mut_obj_add_uint(d, o, "n_images", total_images);
    yyjson_mut_obj_add_sint(d, o, "max_tokens", r->max_tokens);
    yyjson_mut_val *stop = yyjson_mut_obj_add_arr(d, o, "stop");
    for (size_t i = 0; i < r->n_stop; i++) yyjson_mut_arr_add_str(d, stop, r->stop[i]);
    yyjson_doc *tools = r->tools_json ? yyjson_read(r->tools_json, strlen(r->tools_json), 0) : NULL;
    if (tools) yyjson_mut_obj_add_val(d, o, "tools", yyjson_val_mut_copy(d, yyjson_doc_get_root(tools)));
    char *out = yyjson_mut_write(d, 0, NULL);
    yyjson_doc_free(tools);
    yyjson_mut_doc_free(d);
    return out;
}

// n calls (1 or 2) of the first tools, or one of the named function; each in two parts
static void tool_reply(engine *e, const engine_request *r, int n) {
    static const char *const ids[] = {"call_1", "call_2"};
    static const char *const fallback[] = {"read_file", "list_dir"};
    static const char *const parts[2][2] = {{"{\"path\": ", "\"src/main.c\"}"}, {"{\"path\": ", "\"docs\"}"}};
    yyjson_doc *tools = r->tools_json ? yyjson_read(r->tools_json, strlen(r->tools_json), 0) : NULL;
    for (int k = 0; k < n; k++) {
        const char *name = yyjson_get_str(yyjson_obj_get(
            yyjson_obj_get(yyjson_arr_get(yyjson_doc_get_root(tools), (size_t)k), "function"), "name"));
        if (r->tool_name) name = r->tool_name;
        snprintf(e->tool[k], sizeof e->tool[k], "%s", name ? name : fallback[k]);
    }
    yyjson_doc_free(tools);
    for (int k = 0; k < n; k++)
        for (int i = 0; i < 2; i++)
            call_piece(e, k, i ? NULL : ids[k], i ? NULL : e->tool[k], parts[k][i], strlen(parts[k][i]));
    done(e, r, ENG_FINISH_TOOL_CALLS);
}

// the results at the end of the history, read back
static void result_reply(engine *e, const engine_request *r) {
    size_t first = r->n_messages;
    while (first && !strcmp(r->messages[first - 1].role, "tool")) first--;
    if (say(e, r, "The tool said: ")) return;
    for (size_t i = first; i < r->n_messages; i++)
        if ((i > first && say(e, r, " | ")) || say(e, r, r->messages[i].content)) return;
    done(e, r, ENG_FINISH_STOP);
}

// Whether the stand-in thinks: unless the request turns it off (enable_thinking 0 or reasoning_effort "off"); not given means on.
static int thinking_on(const engine_request *r) {
    return r->enable_thinking != 0 && !(r->reasoning_effort && !strcmp(r->reasoning_effort, "off"));
}

// no thinking when it is turned off
static void reasoning(engine *e, const engine_request *r) {
    if (!thinking_on(r)) return;
    piece(e, ENG_REASONING, "The user wants ", 15);
    piece(e, ENG_REASONING, "an answer.", 10);
}

static void reply(engine *e, const engine_request *r) {
    const char *msg = last_user(r), *w;
    int forced = r->tool_choice == ENG_TOOL_REQUIRED || r->tool_choice == ENG_TOOL_NAMED;
    int say_first = strstr(msg, "stub:say_tool") != NULL;
    int calls = r->tool_choice == ENG_TOOL_NONE ? 0 : strstr(msg, "stub:two_tools") ? 2 : strstr(msg, "stub:tool") || say_first ? 1 : 0;
    if (forced && !calls) calls = 1;
    if (r->tool_choice == ENG_TOOL_NAMED || (r->one_tool_call && calls > 1)) calls = 1;
    if (!forced && !strcmp(r->messages[r->n_messages - 1].role, "tool")) {
        result_reply(e, r);
    } else if (strstr(msg, "stub:error")) {
        error(e, 500, "server_error", "The stand-in engine failed as asked.", "Remove stub:error from the message.");
    } else if (strstr(msg, "stub:context_full")) {
        error(e, 400, "context_full", "The conversation is longer than the model can read.",
              "Start a new conversation or shorten the history.");
    } else if (strstr(msg, "stub:late_error")) {
        piece(e, ENG_CONTENT, "partial ", 8);
        error(e, 500, "server_error", "The stand-in engine failed as asked.", "Remove stub:late_error from the message.");
    } else if (strstr(msg, "stub:bad_tool")) {
        call_piece(e, 0, "call_1", "list_dir", "{oops", 5);
        done(e, r, ENG_FINISH_TOOL_CALLS);
    } else if (r->prefill && !strstr(msg, "stub:")) {
        if (!say(e, r, "and so on.")) done(e, r, ENG_FINISH_STOP);
    } else if (calls) {
        if (strstr(msg, "stub:reasoning")) reasoning(e, r);
        if (say_first && say(e, r, "Let me look.")) return;
        tool_reply(e, r, calls);
    } else if (strstr(msg, "stub:reasoning")) {
        reasoning(e, r);
        if (!say(e, r, "Here is the answer.")) done(e, r, ENG_FINISH_STOP);
    } else if ((w = strstr(msg, "stub:slow="))) {
        int n = 0, ms = 0;
        if (sscanf(w + 10, "%d,%d", &n, &ms) != 2 || n < 0 || ms < 0) n = ms = 0;
        for (int i = 0; i < n; i++) {
            if (stopped(e, ms)) {
                done(e, r, ENG_FINISH_CANCELLED);
                return;
            }
            char text[24];
            snprintf(text, sizeof text, "t%d ", i);
            if (say(e, r, text)) return;
        }
        done(e, r, ENG_FINISH_STOP);
    } else if (strstr(msg, "stub:forever")) {
        while (!stopped(e, 20))
            if (say(e, r, "more ")) return;
        done(e, r, ENG_FINISH_CANCELLED);
    } else if (strstr(msg, "stub:request")) {
        char *d = describe(r);
        if (d) piece(e, ENG_CONTENT, d, strlen(d));
        free(d);
        done(e, r, ENG_FINISH_STOP);
    } else {
        if (!say(e, r, "You said: ") && !say(e, r, msg)) done(e, r, ENG_FINISH_STOP);
    }
}

// ---------------------------------------------------------------------------------------------- the stand-in's tokenization
// The request as tokens: [BOS] [THINK_ON if thinking is on] [TOOLS and the tools' JSON], then each message (a role marker, its
// body, END), then the generation prompt: the role marker of the answer and the prefill. A body is one token per byte; an
// assistant message is its thinking (THINK_OPEN .. THINK_CLOSE), its content and its calls (CALL_OPEN name ARGS arguments
// CALL_CLOSE); a failed tool result starts with ERROR_RESULT. So a request that appends messages has the earlier prompt as a
// prefix, and the answer that the stand-in generated (generate above) renders back into the same tokens it fed into the slot.
// `stub:render_differs` in an assistant message's content: that message renders without its thinking and with RENDER_DIFF
// before its end, as a template that drops earlier thinking would.
static int thinking_on(const engine_request *r);

static void render(const engine_request *r, tvec *v) {
    tv_add(v, T_BOS);
    if (thinking_on(r)) {  // the effective setting: the default is thinking; a reasoning effort is part of it
        tv_add(v, T_THINK_ON);
        if (r->reasoning_effort) {
            tv_add(v, T_EFFORT);
            tv_str(v, r->reasoning_effort, strlen(r->reasoning_effort));
        }
    }
    if (r->tools_json) {
        tv_add(v, T_TOOLS);
        tv_str(v, r->tools_json, strlen(r->tools_json));
    }
    for (size_t i = 0; i < r->n_messages; i++) {
        const engine_message *m = &r->messages[i];
        int is_assistant = !strcmp(m->role, "assistant");
        int differs = is_assistant && m->content && strstr(m->content, "stub:render_differs");
        tv_add(v, !strcmp(m->role, "system") ? T_ROLE_SYSTEM : is_assistant ? T_ROLE_ASSISTANT : !strcmp(m->role, "tool") ? T_ROLE_TOOL : T_ROLE_USER);
        if (m->is_error) tv_add(v, T_ERROR_RESULT);
        if (m->reasoning && *m->reasoning && !differs) {
            tv_add(v, T_THINK_OPEN);
            tv_str(v, m->reasoning, strlen(m->reasoning));
            tv_add(v, T_THINK_CLOSE);
        }
        if (m->content) tv_str(v, m->content, strlen(m->content));
        for (size_t k = 0; k < m->n_images; k++) {
            tv_str(v, "<img:", 5);
            tv_str(v, m->images[k].sha256_hex, strlen(m->images[k].sha256_hex));
            tv_str(v, ">", 1);
        }
        for (size_t k = 0; k < m->n_tool_calls; k++) {
            tv_add(v, T_CALL_OPEN);
            tv_str(v, m->tool_calls[k].name, strlen(m->tool_calls[k].name));
            tv_add(v, T_ARGS);
            tv_str(v, m->tool_calls[k].arguments, strlen(m->tool_calls[k].arguments));
            tv_add(v, T_CALL_CLOSE);
        }
        if (differs) tv_add(v, T_RENDER_DIFF);
        tv_add(v, T_END);
    }
    tv_add(v, T_ROLE_ASSISTANT);
    if (r->prefill) tv_str(v, r->prefill, strlen(r->prefill));
}

// what changes the state besides the tokens: the stand-in's own identity, the adapter set and its options
static void state_key(engine *e, const engine_request *r, char *key, size_t n) {
    char extra[sizeof e->key_extra];
    pthread_mutex_lock(&e->lock);
    snprintf(extra, sizeof extra, "%s", e->key_extra);
    pthread_mutex_unlock(&e->lock);
    if (e->opt.key_file) {  // the file wins: what a reloaded model, profile or template would be
        FILE *f = fopen(e->opt.key_file, "r");
        char line[sizeof extra] = "";
        if (f) {
            if (fgets(line, sizeof line, f)) {
                line[strcspn(line, "\r\n")] = 0;
                snprintf(extra, sizeof extra, "%s", line);
            }
            fclose(f);
        }
    }
    char steer_part[48] = "";
    if (r->set & ENG_SET_STEER_SCALE) {
        double sc = r->steer_scale == 0.0 ? 0.0 : r->steer_scale;
        if (sc != 0.0) snprintf(steer_part, sizeof steer_part, ";steer_scale=%.6g", sc);
    }
    snprintf(key, n, "stub;adapters=%s%s%s%s", r->adapters ? r->adapters : "", *extra ? ";" : "", extra, steer_part);
}

// counts (one thread, in the order they were asked for) and tokenizations (a pool of STUB_TOKENIZERS threads: a slow one does not hold up another)
static void *queue_work(engine *e, int tokens) {
    count **q = tokens ? &e->toks : &e->counts;
    pthread_mutex_lock(&e->lock);
    for (;;) {
        while (!*q && !e->quit) pthread_cond_wait(&e->wake, &e->lock);
        if (e->quit) break;
        count *c = *q;
        *q = c->next;
        pthread_mutex_unlock(&e->lock);

        const char *msg = last_user(c->r), *w = tokens ? strstr(msg, "stub:slow_tokenize=") : strstr(msg, "stub:slow_count=");
        // a line when the work begins: a test sees whether a request that the server should have refused reached the tokenizer
        if (e->opt.log) fprintf(e->opt.log, "%s %.100s\n", tokens ? "tokenize" : "count", msg);
        long long end = now_ms() + (w ? atoi(w + (tokens ? 19 : 16)) : 0);
        struct timespec t = {.tv_sec = (time_t)(end / 1000), .tv_nsec = (long)(end % 1000) * 1000000};
        pthread_mutex_lock(&e->lock);
        while (!e->quit && now_ms() < end) pthread_cond_timedwait(&e->wake, &e->lock, &t);
        int quit = e->quit;
        pthread_mutex_unlock(&e->lock);
        if (!quit) {
            int fail = strstr(msg, "stub:fail_count") != NULL;
            tvec v = {0};
            if (!fail) render(c->r, &v);
            if (c->tokens) {
                char key[256];
                state_key(e, c->r, key, sizeof key);
                engine_event ev = {.type = ENG_TOKENS, .count_id = c->id, .n_tokens = fail ? -1 : (int64_t)v.n,
                                   .prompt_tokens = fail ? -1 : (int64_t)v.n};
                if (fail) {
                    ev.error_status = 500;
                    ev.error_type = "server_error";
                    ev.error_message = "The stand-in engine could not tokenize the request as asked.";
                    ev.error_hint = "Remove stub:fail_count from the message.";
                }
                push_full(e, ev, "", 0, v.p, v.n, NULL, 0, key);
            } else {
                push(e, (engine_event){.type = ENG_COUNT, .count_id = c->id, .prompt_tokens = fail ? -1 : (int64_t)v.n}, "", 0);
            }
            free(v.p);
        }
        free(c);
        pthread_mutex_lock(&e->lock);
    }
    pthread_mutex_unlock(&e->lock);
    return NULL;
}

static void *count_work(void *arg) { return queue_work(arg, 0); }

static void *tokenize_work(void *arg) { return queue_work(arg, 1); }

// ---------------------------------------------------------------------------------------------- the slot
static int prefix_matches(const engine *e, const engine_token *tok, size_t keep) {
    return keep <= e->slot.n && (keep == 0 || !memcmp(e->slot.p, tok, keep * sizeof *tok));
}

static const char *mode_name(engine_resume m) {
    return m == ENG_RESUME_EXTEND ? "extend" : m == ENG_RESUME_TRUNCATE ? "truncate" : m == ENG_RESUME_RESTORE ? "restore" : "fresh";
}

// What the engine really keeps for this request: the requested keep, or 0 (start over) with one log line. Does not touch the slot.
static size_t resolve(engine *e, const engine_request *r, const char *msg) {
    if (!r->tokens) return 0;
    const char *why = NULL;
    size_t keep = r->keep;
    char key[256];
    state_key(e, r, key, sizeof key);
    if (r->resume != ENG_RESUME_FRESH && strcmp(key, e->slot_key)) {  // never reuse state across keys
        if (e->opt.log)
            fprintf(e->opt.log, "fallback %s keep %zu: the state key differs from the slot's; starting over\n", mode_name(r->resume), keep);
        return 0;
    }
    switch (r->resume) {
    case ENG_RESUME_FRESH:
        return 0;
    case ENG_RESUME_EXTEND:
        if (e->slot_unknown || keep != e->slot.n || !prefix_matches(e, r->tokens, keep)) why = "the tokens do not extend the slot";
        break;
    case ENG_RESUME_TRUNCATE:
        if (e->trim != ENG_TRIM_ANY) why = "the engine cannot cut its state back to any length";
        else if (e->slot_unknown || keep >= e->slot.n || !prefix_matches(e, r->tokens, keep)) why = "the tokens do not match the slot up to keep";
        break;
    case ENG_RESUME_RESTORE: {
        int has = 0;
        for (size_t i = 0; i < e->n_points; i++) has |= e->points[i] == keep;
        if (e->trim != ENG_TRIM_POINTS) why = "the engine has no restore points";
        else if (strstr(msg, "stub:forget_point") || e->slot_unknown || !has) why = "the point is gone";
        else if (!prefix_matches(e, r->tokens, keep)) why = "the tokens do not match the slot up to the point";
        break;
    }
    }
    if (why) {
        if (e->opt.log) fprintf(e->opt.log, "fallback %s keep %zu: %s; starting over\n", mode_name(r->resume), keep, why);
        return 0;
    }
    return keep;
}

// the points of a prompt: the start of each message (a role marker) and of the answer, those reached by the processing
static void add_points(engine *e, const engine_token *tok, size_t n, size_t keep, size_t reached) {
    if (e->trim != ENG_TRIM_POINTS) return;
    for (size_t p = keep; p <= reached && p < n; p++) {
        if (tok[p] != T_ROLE_SYSTEM && tok[p] != T_ROLE_USER && tok[p] != T_ROLE_ASSISTANT && tok[p] != T_ROLE_TOOL) continue;
        size_t i = 0;
        while (i < e->n_points && e->points[i] < p) i++;
        if (i < e->n_points && e->points[i] == p) continue;
        if (e->n_points == 64) abort();
        memmove(e->points + i + 1, e->points + i, (e->n_points - i) * sizeof *e->points);
        e->points[i] = p;
        e->n_points++;
        while ((int)e->n_points > e->max_points) {  // the oldest goes
            memmove(e->points, e->points + 1, (e->n_points - 1) * sizeof *e->points);
            e->n_points--;
        }
    }
}

// Processes tok[keep..n) in batches. 0 when done, 1 cancelled, 2 failed (stub:fail_prompt). The slot holds what was processed.
static int process_prompt(engine *e, const engine_token *tok, size_t n, size_t keep, const char *msg) {
    const char *w = strstr(msg, "stub:slow_prompt=");
    int ms = w ? atoi(w + 17) : 0;
    int fail = strstr(msg, "stub:fail_prompt") != NULL;
    size_t pos = keep;
    add_points(e, tok, n, keep, keep);
    while (pos < n) {
        if (stopped(e, 0) || (ms > 0 && stopped(e, ms))) return 1;
        size_t q = pos + BATCH < n ? pos + BATCH : n;
        for (size_t i = pos; i < q; i++) tv_add(&e->slot, tok[i]);
        pthread_mutex_lock(&e->lock);
        e->processed += (long long)(q - pos);
        e->cache_hits += 19;
        e->cache_misses += 1;
        e->cache_bytes_read += 4096;
        pthread_mutex_unlock(&e->lock);
        add_points(e, tok, n, pos, q);
        pos = q;
        if (fail) return 2;
    }
    return 0;
}

static void *work(void *arg) {
    engine *e = arg;
    pthread_mutex_lock(&e->lock);
    for (;;) {
        while (!e->turn && !e->quit) pthread_cond_wait(&e->wake, &e->lock);
        if (e->quit) break;
        const engine_request *r = e->turn;
        e->turn = NULL;
        pthread_mutex_unlock(&e->lock);

        const char *msg = last_user(r);
        const engine_token *tok = r->tokens;
        size_t n = r->n_tokens;
        size_t keep = resolve(e, r, msg);
        e->prompt = (int64_t)n;
        e->completion = 0;
        e->matched = NULL;
        e->in_think = 0;
        e->open_call = -1;
        e->cached = (int64_t)keep;  // what the engine really keeps
        snprintf(e->tag, sizeof e->tag, "%s", msg);
        if (e->opt.log) fprintf(e->opt.log, "start %s\n", e->tag);
        pthread_mutex_lock(&e->lock);
        e->context_used = e->prompt;
        pthread_mutex_unlock(&e->lock);
        push(e, (engine_event){.type = ENG_PROMPT, .prompt_tokens = e->prompt, .cached_tokens = e->cached}, "", 0);
        int64_t context = e->opt.context ? e->opt.context : 32768;
        e->room = context - e->prompt;
        if (r->max_tokens && r->max_tokens < e->room) e->room = r->max_tokens;
        if (e->room <= 0) {  // the state is not touched
            error(e, 400, "context_full", "The conversation is longer than the model can read.",
                  "Start a new conversation or shorten the history.");
        } else {
            // the state the turn starts from
            if (r->resume == ENG_RESUME_FRESH || keep == 0) {
                e->slot.n = 0;
                e->n_points = 0;
            } else {
                e->slot.n = keep;
                while (e->n_points && e->points[e->n_points - 1] > keep) e->n_points--;
            }
            state_key(e, r, e->slot_key, sizeof e->slot_key);  // the slot is made under this request's key
            e->slot_unknown = strstr(msg, "stub:lose_state") != NULL;  // the report of this turn, and the next turn starts over
            int rc = process_prompt(e, tok, n, keep, msg);
            if (rc == 1)
                done(e, r, ENG_FINISH_CANCELLED);
            else if (rc == 2)
                error(e, 500, "server_error", "The stand-in engine failed as asked.", "Remove stub:fail_prompt from the message.");
            else
                reply(e, r);  // r is not used after the turn's last event, which lets the server free it
        }
        pthread_mutex_lock(&e->lock);
    }
    pthread_mutex_unlock(&e->lock);
    return NULL;
}

engine *engine_stub_create(const engine_stub_options *opt) {
    engine *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->opt = *opt;
    e->trim = !opt->trim || !strcmp(opt->trim, "any") ? ENG_TRIM_ANY : !strcmp(opt->trim, "none") ? ENG_TRIM_NONE : ENG_TRIM_POINTS;
    e->max_points = opt->max_points > 0 && opt->max_points < 64 ? opt->max_points : 8;
    if (opt->key_extra) snprintf(e->key_extra, sizeof e->key_extra, "%s", opt->key_extra);
    e->ready_at = now_ms() + opt->load_ms;
    for (int l = 0; l < STUB_EXP_LAYERS; l++) {
        for (int x = 0; x < STUB_EXP_PER_LAYER; x++) {
            uint32_t h = ((uint32_t)l * 2654435761u ^ (uint32_t)x * 2246822519u) % 100u;
            size_t idx = (size_t)l * STUB_EXP_PER_LAYER + (size_t)x;
            e->exp_tier[idx] = h < 50u ? 0 : (h < 52u ? 2 : 1);
        }
    }
    pthread_condattr_t attr;
    pthread_condattr_init(&attr);
    pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
    pthread_mutex_init(&e->lock, NULL);
    pthread_cond_init(&e->wake, &attr);
    pthread_condattr_destroy(&attr);
    e->fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (e->fd < 0 || pthread_create(&e->worker, NULL, work, e)) {
        if (e->fd >= 0) close(e->fd);
        free(e);
        return NULL;
    }
    if (pthread_create(&e->counter, NULL, count_work, e)) abort();  // a test engine
    for (int i = 0; i < STUB_TOKENIZERS; i++)
        if (pthread_create(&e->tokenizer[i], NULL, tokenize_work, e)) abort();
    return e;
}

int engine_start(engine *e, const engine_request *r) {
    if (strstr(last_user(r), "stub:refuse_start")) return -1;
    // the resume fields: a turn has its tokens, at least one is processed, and FRESH keeps nothing
    if (!r->tokens || !r->n_tokens || r->keep >= r->n_tokens || (r->resume == ENG_RESUME_FRESH && r->keep)) return -1;
    pthread_mutex_lock(&e->lock);
    // the last turn's end must have been taken; counts may still wait
    int busy = e->active || e->end_waiting;
    if (!busy) {
        e->turn = r;
        e->active = 1;
        e->cancel = 0;
        pthread_cond_broadcast(&e->wake);
    }
    pthread_mutex_unlock(&e->lock);
    return busy ? -1 : 0;
}

static int ask(engine *e, const engine_request *r, uint64_t id, int tokens) {
    count *c = calloc(1, sizeof *c);
    if (!c) return -1;
    c->r = r;
    c->id = id;
    c->tokens = tokens;
    pthread_mutex_lock(&e->lock);
    count **head = tokens ? &e->toks : &e->counts, **last = tokens ? &e->last_tok : &e->last_count;
    if (*head)
        (*last)->next = c;
    else
        *head = c;
    *last = c;
    pthread_cond_broadcast(&e->wake);
    pthread_mutex_unlock(&e->lock);
    return 0;
}

int engine_count(engine *e, const engine_request *r, uint64_t id) { return ask(e, r, id, 0); }

int engine_tokenize(engine *e, const engine_request *r, uint64_t id) { return ask(e, r, id, 1); }

engine_trim engine_trim_kind(const engine *e) { return e->trim; }

void engine_stub_set_key_extra(engine *e, const char *extra) {
    pthread_mutex_lock(&e->lock);
    snprintf(e->key_extra, sizeof e->key_extra, "%s", extra ? extra : "");
    pthread_mutex_unlock(&e->lock);
}

int64_t engine_stub_processed(engine *e) {
    pthread_mutex_lock(&e->lock);
    long long n = e->processed;
    pthread_mutex_unlock(&e->lock);
    return n;
}

void engine_cancel(engine *e) {
    pthread_mutex_lock(&e->lock);
    if (e->active) e->cancel = 1;
    pthread_cond_broadcast(&e->wake);
    pthread_mutex_unlock(&e->lock);
}

int engine_fd(const engine *e) { return e->fd; }

int engine_next(engine *e, engine_event *ev) {
    free_node(e->given);
    e->given = NULL;
    pthread_mutex_lock(&e->lock);
    node *x = e->head;
    if (x) {
        e->head = x->next;
        if (!e->head) e->tail = NULL;
    }
    if (!e->head) {
        uint64_t n;
        if (read(e->fd, &n, sizeof n) < 0 && errno != EAGAIN) abort();
    }
    pthread_mutex_unlock(&e->lock);
    if (!x) return 0;
    if (x->ev.type == ENG_DONE || x->ev.type == ENG_ERROR) {
        pthread_mutex_lock(&e->lock);
        e->end_waiting = 0;
        pthread_mutex_unlock(&e->lock);
    }
    e->given = x;
    *ev = x->ev;
    return 1;
}

void engine_get_status(engine *e, engine_status *s) {
    int loading = now_ms() < e->ready_at;
    pthread_mutex_lock(&e->lock);
    long long used = e->context_used;
    int active = e->active;
    int64_t cache_hits = e->cache_hits;
    int64_t cache_misses = e->cache_misses;
    int64_t cache_bytes_read = e->cache_bytes_read;
    pthread_mutex_unlock(&e->lock);
    double hit_rate = (cache_hits + cache_misses > 0) ? 100.0 * (double)cache_hits / (double)(cache_hits + cache_misses) : 95.2;
    *s = (engine_status){
        .state = loading ? ENG_LOADING : ENG_READY,
        .model_file = "stand-in-model.sluice",
        .quantization = "XE2_Q4",
        .context_used = used,
        .context_limit = e->opt.context ? e->opt.context : 32768,
        .context_configured = e->opt.context ? e->opt.context : 32768,
        .generation_live = active ? 11.4 : -1,
        .generation_last = 10.9,
        .prompt_last = 35.1,
        .restore_points = -1, .restore_points_bytes = -1, .restore_points_budget_bytes = -1, .restore_point_bytes = -1,
        .governor_target_bytes = -1, .governor_min_bytes = -1, .governor_shrinks = -1, .governor_grows = -1, .restore_points_dropped = -1,
        .cache_size_bytes = 8589934592LL,
        .cache_target_bytes = 8589934592LL,
        .cache_hit_rate = hit_rate,
        .cache_hits = cache_hits,
        .cache_misses = cache_misses,
        .cache_bytes_read = cache_bytes_read,
        .cache_phase = "steady",
        .cache_events = cache_events,
        .n_cache_events = 1,
        .memory_available_bytes = 7516192768LL,
        .memory_cgroup_limit_bytes = -1,
        .gpu_clock_mhz = 1850,
        .gpu_throttled = 0,
        .gpu_throttle_reasons = "none",
        .thinking_default = "high",
        .thinking_levels = levels,
        .n_thinking_levels = 4,
        .draft_max = 0,
    };
}

void engine_set_experts_telemetry(engine *e, int on) {
    if (!e) return;
    pthread_mutex_lock(&e->lock);
    int next = on ? 1 : 0;
    if (next && !e->exp_telem_on) {
        memset(e->exp_routed, 0, sizeof e->exp_routed);
        memset(e->exp_misses, 0, sizeof e->exp_misses);
    }
    e->exp_telem_on = next;
    pthread_mutex_unlock(&e->lock);
}

int engine_get_experts(engine *e, engine_experts *out, int reset) {
    if (!e || !out) return -1;
    if (now_ms() < e->ready_at) return -1;
    pthread_mutex_lock(&e->lock);
    if (e->exp_telem_on) {
        uint32_t tick = ++e->exp_tick;
        int hits_per_layer = e->active ? 8 : 2;
        for (int l = 0; l < STUB_EXP_LAYERS; l++) {
            for (int k = 0; k < hits_per_layer; k++) {
                uint32_t h = (tick * 2654435761u + (uint32_t)l * 2246822519u + (uint32_t)k * 3266489917u) >> 16;
                uint32_t idx_in_layer = (h % 100u < 60u) ? (h % 24u) : (h % STUB_EXP_PER_LAYER);
                size_t idx = (size_t)l * STUB_EXP_PER_LAYER + idx_in_layer;
                e->exp_routed[idx] += 1;
                if (e->exp_tier[idx] == 1) e->exp_misses[idx] += 1;
            }
        }
    }
    memcpy(e->exp_tier_out, e->exp_tier, sizeof e->exp_tier);
    memcpy(e->exp_routed_out, e->exp_routed, sizeof e->exp_routed);
    memcpy(e->exp_misses_out, e->exp_misses, sizeof e->exp_misses);
    if (reset) {
        memset(e->exp_routed, 0, sizeof e->exp_routed);
        memset(e->exp_misses, 0, sizeof e->exp_misses);
    }
    pthread_mutex_unlock(&e->lock);
    *out = (engine_experts){
        .n_layers = STUB_EXP_LAYERS,
        .n_experts = STUB_EXP_PER_LAYER,
        .slots_used = STUB_EXP_SLOTS_USED,
        .slots_total = STUB_EXP_SLOTS_TOTAL,
        .tier = e->exp_tier_out,
        .routed = e->exp_routed_out,
        .misses = e->exp_misses_out,
    };
    return 0;
}

const char *const *engine_presets(const engine *e) {
    (void)e;
    return presets;
}

void engine_destroy(engine *e) {
    pthread_mutex_lock(&e->lock);
    e->quit = 1;
    pthread_cond_broadcast(&e->wake);
    pthread_mutex_unlock(&e->lock);
    pthread_join(e->worker, NULL);
    pthread_join(e->counter, NULL);
    for (int i = 0; i < STUB_TOKENIZERS; i++) pthread_join(e->tokenizer[i], NULL);
    while (e->toks) {
        count *next = e->toks->next;
        free(e->toks);
        e->toks = next;
    }
    while (e->counts) {
        count *next = e->counts->next;
        free(e->counts);
        e->counts = next;
    }
    while (e->head) {
        node *next = e->head->next;
        free_node(e->head);
        e->head = next;
    }
    free_node(e->given);
    free(e->slot.p);
    close(e->fd);
    pthread_cond_destroy(&e->wake);
    pthread_mutex_destroy(&e->lock);
    free(e);
}
