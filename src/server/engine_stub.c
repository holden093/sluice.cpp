// The stand-in engine (engine_stub.h): a worker thread writes the canned events of one turn into a list; an eventfd is
// readable while the list is not empty.
#include "engine_stub.h"

#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <time.h>
#include <unistd.h>

#include "yyjson.h"

typedef struct count {
    struct count *next;
    const engine_request *r;
    uint64_t id;
} count;

typedef struct node {
    struct node *next;
    engine_event ev;
    char text[];
} node;

struct engine {
    engine_stub_options opt;
    pthread_t worker, counter;
    count *counts, *last_count;  // waiting for the counter thread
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
    // of the worker, for the turn in progress
    int64_t completion, prompt;
    const char *matched;  // the stop string that ended the reply
    int64_t room;         // completion tokens that max_tokens and the context allow
    char tag[101];   // the start of the last user message, for the log
    char tool[2][128];  // the names in the tool-call events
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

// Queues a copy of ev; n bytes of text. A failed allocation ends the process: this is a test engine.
static void push(engine *e, engine_event ev, const char *text, size_t n) {
    node *x = calloc(1, sizeof *x + n + 1);
    if (!x) abort();
    memcpy(x->text, text, n);
    ev.text = x->text;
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

static void piece(engine *e, engine_event_type type, const char *text, size_t n) {
    e->completion++;
    pthread_mutex_lock(&e->lock);
    e->context_used++;
    pthread_mutex_unlock(&e->lock);
    push(e, (engine_event){.type = type}, text, n);
}

static void done(engine *e, const engine_request *r, engine_finish finish) {
    push(e, (engine_event){.type = ENG_DONE, .finish = finish, .prompt_tokens = e->prompt,
                           .completion_tokens = e->completion, .stop_sequence = e->matched,
                           .cached_tokens = r->n_messages > 1 ? e->prompt / 2 : 0}, "", 0);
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
    if (r->set & ENG_SET_SEED) yyjson_mut_obj_add_sint(d, o, "seed", r->seed);
    if (r->prefill) yyjson_mut_obj_add_str(d, o, "prefill", r->prefill);
    if (r->one_tool_call) yyjson_mut_obj_add_bool(d, o, "one_tool_call", 1);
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
        for (int i = 0; i < 2; i++) {
            e->completion++;
            push(e, (engine_event){.type = ENG_TOOL_CALL, .tool_index = k, .tool_id = i ? NULL : ids[k],
                                   .tool_name = i ? NULL : e->tool[k]},
                 parts[k][i], strlen(parts[k][i]));
        }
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

// no thinking when it is turned off
static void reasoning(engine *e, const engine_request *r) {
    if (!r->enable_thinking || (r->reasoning_effort && !strcmp(r->reasoning_effort, "off"))) return;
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
        e->completion++;
        push(e, (engine_event){.type = ENG_TOOL_CALL, .tool_id = "call_1", .tool_name = "list_dir"}, "{oops", 5);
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

// the stand-in's token count: made up, but the same for the same request
static int64_t prompt_size(const engine_request *r) {
    size_t bytes = 0;
    for (size_t i = 0; i < r->n_messages; i++) {
        const engine_message *m = &r->messages[i];
        bytes += (m->content ? strlen(m->content) : 0) + (m->reasoning ? strlen(m->reasoning) : 0);
        for (size_t k = 0; k < m->n_tool_calls; k++) bytes += strlen(m->tool_calls[k].arguments);
    }
    size_t extra = (r->tools_json ? strlen(r->tools_json) / 4 : 0) + (r->prefill ? strlen(r->prefill) / 4 : 0);
    return (int64_t)(bytes / 4 + 4 * r->n_messages + extra + (r->enable_thinking == 1 ? 3 : 0));
}

// counts in the order they were asked for, on a thread of its own
static void *count_work(void *arg) {
    engine *e = arg;
    pthread_mutex_lock(&e->lock);
    for (;;) {
        while (!e->counts && !e->quit) pthread_cond_wait(&e->wake, &e->lock);
        if (e->quit) break;
        count *c = e->counts;
        e->counts = c->next;
        pthread_mutex_unlock(&e->lock);

        const char *msg = last_user(c->r), *w = strstr(msg, "stub:slow_count=");
        long long end = now_ms() + (w ? atoi(w + 16) : 0);
        struct timespec t = {.tv_sec = (time_t)(end / 1000), .tv_nsec = (long)(end % 1000) * 1000000};
        pthread_mutex_lock(&e->lock);
        while (!e->quit && now_ms() < end) pthread_cond_timedwait(&e->wake, &e->lock, &t);
        int quit = e->quit;
        pthread_mutex_unlock(&e->lock);
        if (!quit)
            push(e, (engine_event){.type = ENG_COUNT, .count_id = c->id,
                                   .prompt_tokens = strstr(msg, "stub:fail_count") ? -1 : prompt_size(c->r)}, "", 0);
        free(c);
        pthread_mutex_lock(&e->lock);
    }
    pthread_mutex_unlock(&e->lock);
    return NULL;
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

        e->prompt = prompt_size(r);
        e->completion = 0;
        e->matched = NULL;
        snprintf(e->tag, sizeof e->tag, "%s", last_user(r));
        if (e->opt.log) fprintf(e->opt.log, "start %s\n", e->tag);
        pthread_mutex_lock(&e->lock);
        e->context_used = e->prompt;
        pthread_mutex_unlock(&e->lock);
        push(e, (engine_event){.type = ENG_PROMPT, .prompt_tokens = e->prompt,
                               .cached_tokens = r->n_messages > 1 ? e->prompt / 2 : 0}, "", 0);
        int64_t context = e->opt.context ? e->opt.context : 32768;
        e->room = context - e->prompt;
        if (r->max_tokens && r->max_tokens < e->room) e->room = r->max_tokens;
        if (e->room <= 0)
            error(e, 400, "context_full", "The conversation is longer than the model can read.",
                  "Start a new conversation or shorten the history.");
        else
            reply(e, r);  // r is not used after the turn's last event, which lets the server free it
        pthread_mutex_lock(&e->lock);
    }
    pthread_mutex_unlock(&e->lock);
    return NULL;
}

engine *engine_stub_create(const engine_stub_options *opt) {
    engine *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->opt = *opt;
    e->ready_at = now_ms() + opt->load_ms;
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
    return e;
}

int engine_start(engine *e, const engine_request *r) {
    if (strstr(last_user(r), "stub:refuse_start")) return -1;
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

int engine_count(engine *e, const engine_request *r, uint64_t id) {
    count *c = calloc(1, sizeof *c);
    if (!c) return -1;
    c->r = r;
    c->id = id;
    pthread_mutex_lock(&e->lock);
    if (e->counts)
        e->last_count->next = c;
    else
        e->counts = c;
    e->last_count = c;
    pthread_cond_broadcast(&e->wake);
    pthread_mutex_unlock(&e->lock);
    return 0;
}

void engine_cancel(engine *e) {
    pthread_mutex_lock(&e->lock);
    if (e->active) e->cancel = 1;
    pthread_cond_broadcast(&e->wake);
    pthread_mutex_unlock(&e->lock);
}

int engine_fd(const engine *e) { return e->fd; }

int engine_next(engine *e, engine_event *ev) {
    free(e->given);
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
    pthread_mutex_unlock(&e->lock);
    *s = (engine_status){
        .state = loading ? ENG_LOADING : ENG_READY,
        .model_file = "stand-in-model.gguf",
        .quantization = "IQ4_XS",
        .context_used = used,
        .context_limit = e->opt.context ? e->opt.context : 32768,
        .generation_live = active ? 11.4 : -1,
        .generation_last = 10.9,
        .prompt_last = 35.1,
        .cache_size_bytes = 8589934592LL,
        .cache_target_bytes = 8589934592LL,
        .cache_hit_rate = 95.2,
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
    while (e->counts) {
        count *next = e->counts->next;
        free(e->counts);
        e->counts = next;
    }
    while (e->head) {
        node *next = e->head->next;
        free(e->head);
        e->head = next;
    }
    free(e->given);
    close(e->fd);
    pthread_cond_destroy(&e->wake);
    pthread_mutex_destroy(&e->lock);
    free(e);
}
