// The prefix-reuse rules of engine.h, on the stand-in engine, with no HTTP: tokenizing and the state key, the capability, the four
// resume modes and their fallbacks, the slot report (also after a cancel and an error), the points, the re-rendering rules.
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "engine_stub.h"

#define CHECK(x) \
    do { \
        if (!(x)) { \
            printf("FAIL line %d: %s\n", __LINE__, #x); \
            return 1; \
        } \
    } while (0)
static int failed;

#define RUN(f) \
    do { \
        if (f()) { \
            printf("in %s\n", #f); \
            failed++; \
        } \
    } while (0)

static void *garbage[16384];
static int n_garbage;

static void *keep_(void *p) {
    if (!p || n_garbage >= 16384) abort();
    garbage[n_garbage++] = p;
    return p;
}

static void next(engine *e, engine_event *ev) {
    while (!engine_next(e, ev)) {
        struct pollfd p = {.fd = engine_fd(e), .events = POLLIN};
        if (poll(&p, 1, 5000) != 1) {
            printf("FAIL: no event\n");
            exit(1);
        }
    }
}

typedef struct {
    engine_token *p;
    int64_t n;
} toks;

typedef struct {
    int ok;  // an ENG_TOKENS with n_tokens >= 0
    toks t;
    char key[256];
    int64_t n_event;
    int error_status;
    const char *error_type;
} tokres;

typedef struct {
    char id[32], name[64], args[256];
} call;

typedef struct {
    int start_rc;
    int64_t prompt_prompt, cached_prompt, prompt_done, cached_done;
    engine_event_type last;
    engine_finish finish;
    toks slot;
    int64_t n_slot;
    size_t points[64];
    size_t n_points;
    char reasoning[512], content[512];
    call calls[4];
    int n_calls;
    engine_tool_call tc[4];
} turnres;

static toks copy_toks(const engine_token *p, int64_t n) {
    toks t = {NULL, n};
    if (n > 0) {
        t.p = keep_(malloc((size_t)n * sizeof *p));
        memcpy(t.p, p, (size_t)n * sizeof *p);
    }
    return t;
}

static int tokenize(engine *e, const engine_request *r, uint64_t id, tokres *out) {
    memset(out, 0, sizeof *out);
    if (engine_tokenize(e, r, id)) return -1;
    engine_event ev;
    do next(e, &ev);
    while (ev.type != ENG_TOKENS || ev.count_id != id);
    out->n_event = ev.n_tokens;
    out->ok = ev.n_tokens >= 0;
    out->error_status = ev.error_status;
    out->error_type = ev.error_type;
    if (ev.state_key) snprintf(out->key, sizeof out->key, "%s", ev.state_key);
    out->t = copy_toks(ev.tokens, ev.n_tokens);
    return 0;
}

static int64_t count_of(engine *e, const engine_request *r, uint64_t id) {
    if (engine_count(e, r, id)) return -2;
    engine_event ev;
    do next(e, &ev);
    while (ev.type != ENG_COUNT || ev.count_id != id);
    return ev.prompt_tokens;
}

// One turn to its last event. cancel_ms > 0: cancels that long after ENG_PROMPT.
static void run_turn(engine *e, const engine_request *r, turnres *o, int cancel_ms) {
    memset(o, 0, sizeof *o);
    o->n_slot = -2;
    o->start_rc = engine_start(e, r);
    if (o->start_rc) return;
    engine_event ev;
    int cancelled = 0;
    for (;;) {
        next(e, &ev);
        if (ev.type == ENG_PROMPT) {
            o->prompt_prompt = ev.prompt_tokens;
            o->cached_prompt = ev.cached_tokens;
            if (cancel_ms > 0 && !cancelled) {
                usleep((useconds_t)cancel_ms * 1000);
                engine_cancel(e);
                cancelled = 1;
            }
        } else if (ev.type == ENG_REASONING) {
            strncat(o->reasoning, ev.text, sizeof o->reasoning - strlen(o->reasoning) - 1);
        } else if (ev.type == ENG_CONTENT) {
            strncat(o->content, ev.text, sizeof o->content - strlen(o->content) - 1);
        } else if (ev.type == ENG_TOOL_CALL) {
            if (ev.tool_id && o->n_calls < 4) {
                call *c = &o->calls[o->n_calls++];
                snprintf(c->id, sizeof c->id, "%s", ev.tool_id);
                snprintf(c->name, sizeof c->name, "%s", ev.tool_name);
            }
            strncat(o->calls[o->n_calls - 1].args, ev.text, sizeof o->calls[0].args - strlen(o->calls[o->n_calls - 1].args) - 1);
        } else if (ev.type == ENG_DONE || ev.type == ENG_ERROR) {
            o->last = ev.type;
            o->finish = ev.finish;
            o->prompt_done = ev.prompt_tokens;
            o->cached_done = ev.cached_tokens;
            o->n_slot = ev.n_slot_tokens;
            o->slot = copy_toks(ev.slot_tokens, ev.n_slot_tokens);
            o->n_points = ev.n_points < 64 ? ev.n_points : 64;
            if (ev.n_points) memcpy(o->points, ev.points, o->n_points * sizeof *o->points);
            return;
        }
    }
}

// the assistant message that a client sends back for an answer
static engine_message answer_of(turnres *t) {
    for (int i = 0; i < t->n_calls; i++)
        t->tc[i] = (engine_tool_call){.id = t->calls[i].id, .name = t->calls[i].name, .arguments = t->calls[i].args};
    return (engine_message){.role = "assistant", .content = t->content[0] ? t->content : NULL,
                            .reasoning = t->reasoning[0] ? t->reasoning : NULL, .tool_calls = t->n_calls ? t->tc : NULL,
                            .n_tool_calls = (size_t)t->n_calls};
}

static engine_request rq(const engine_message *m, size_t n) {
    engine_request r = {0};
    r.messages = m;
    r.n_messages = n;
    r.enable_thinking = -1;
    return r;
}

static engine_message user(const char *text) { return (engine_message){.role = "user", .content = text}; }

static int64_t lcp(const engine_token *a, int64_t na, const engine_token *b, int64_t nb) {
    int64_t i = 0;
    while (i < na && i < nb && a[i] == b[i]) i++;
    return i;
}

// a request, with the tokens of its tokenization and a resume mode
static engine_request resumed(engine_request r, const tokres *t, engine_resume mode, size_t keep) {
    r.tokens = t->t.p;
    r.n_tokens = (size_t)t->t.n;
    r.resume = mode;
    r.keep = keep;
    return r;
}

static engine *make(const char *trim, int max_points, int context) {
    engine_stub_options o = {.trim = trim, .max_points = max_points, .context = context};
    return engine_stub_create(&o);
}

// The start of each message of a request, and of the answer, as the tokenizer positions them: the first token after the messages
// before it, which is where the generation prompt of the first i messages has its role token.
static int starts_of(engine *e, const engine_message *m, size_t n, size_t *out, uint64_t id0) {
    for (size_t i = 0; i <= n; i++) {
        engine_request r = rq(m, i);
        tokres t;
        if (tokenize(e, &r, id0 + i, &t) || !t.ok) return -1;
        out[i] = (size_t)t.t.n - 1;
    }
    return 0;
}

static int points_are(const turnres *t, const size_t *want, size_t n) {
    if (t->n_points != n) return 0;
    for (size_t i = 0; i < n; i++)
        if (t->points[i] != want[i]) return 0;
    return 1;
}

static int ascending_within(const turnres *t) {
    for (size_t i = 0; i < t->n_points; i++)
        if ((i && t->points[i] <= t->points[i - 1]) || (int64_t)t->points[i] > t->n_slot) return 0;
    return 1;
}

// ------------------------------------------------------------------------------------------------ tokens and the key

static int test_tokenize_and_count(void) {
    engine *e = make(NULL, 0, 0);
    CHECK(e);
    engine_message forever = user("stub:forever"), hi = user("hi there");
    engine_request turn = rq(&forever, 1), quick = rq(&hi, 1);
    // answered while a turn runs
    CHECK(!engine_start(e, &turn));
    tokres t;
    CHECK(!tokenize(e, &quick, 11, &t) && t.ok && t.t.n > 0 && t.n_event == t.t.n);
    CHECK(count_of(e, &quick, 12) == t.t.n);
    engine_cancel(e);
    engine_event ev;
    do next(e, &ev);
    while (ev.type != ENG_DONE);
    // count == tokenize for every kind of request
    engine_message sys = {.role = "system", .content = "be brief"}, usr = user("what is 2+2?");
    engine_message two[] = {sys, usr};
    engine_request kinds[4];
    kinds[0] = rq(two, 2);
    kinds[1] = rq(two, 2);
    kinds[1].tools_json = "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{}}}]";
    kinds[2] = rq(two, 2);
    kinds[2].prefill = "Sure,";
    kinds[3] = rq(two, 2);
    kinds[3].enable_thinking = 1;
    engine_request off = rq(two, 2), low = rq(two, 2), effort_off = rq(two, 2);
    off.enable_thinking = 0;
    low.reasoning_effort = "low";
    effort_off.reasoning_effort = "off";
    for (int i = 0; i < 4; i++) {
        CHECK(!tokenize(e, &kinds[i], 20 + (uint64_t)i, &t) && t.ok);
        CHECK(count_of(e, &kinds[i], 30 + (uint64_t)i) == t.t.n);
    }
    // tools and prefill and thinking change the tokens
    tokres base, tools, pre, think;
    CHECK(!tokenize(e, &kinds[0], 40, &base) && !tokenize(e, &kinds[1], 41, &tools) && !tokenize(e, &kinds[2], 42, &pre) &&
          !tokenize(e, &kinds[3], 43, &think));
    CHECK(tools.t.n > base.t.n && pre.t.n > base.t.n);
    // (c) the thinking setting changes the tokens, the one that the stand-in really uses: the default is thinking, so "on" is
    // the default; "off" and reasoning_effort "off" are the same and differ; another effort differs
    tokres tr_off, tr_low, tr_eoff;
    CHECK(!tokenize(e, &off, 44, &tr_off) && !tokenize(e, &low, 45, &tr_low) && !tokenize(e, &effort_off, 46, &tr_eoff));
    CHECK(think.t.n == base.t.n && lcp(base.t.p, base.t.n, think.t.p, think.t.n) == base.t.n);
    CHECK(tr_off.t.n < base.t.n && lcp(base.t.p, base.t.n, tr_off.t.p, tr_off.t.n) == 1);
    CHECK(tr_eoff.t.n == tr_off.t.n && lcp(tr_off.t.p, tr_off.t.n, tr_eoff.t.p, tr_eoff.t.n) == tr_off.t.n);
    CHECK(tr_low.t.n > base.t.n && lcp(base.t.p, base.t.n, tr_low.t.p, tr_low.t.n) < base.t.n);
    // a failure: no tokens, an error, and the count fails too
    engine_message bad = user("stub:fail_count");
    engine_request failing = rq(&bad, 1);
    CHECK(!tokenize(e, &failing, 50, &t) && !t.ok && t.n_event == -1 && t.error_status == 500 && t.error_type);
    CHECK(count_of(e, &failing, 51) == -1);
    engine_destroy(e);
    return 0;
}

static int test_state_key(void) {
    engine *e = make(NULL, 0, 0);
    CHECK(e);
    engine_message m = user("hello");
    engine_request r = rq(&m, 1), a = r, b = r, c = r, t1 = r, t2 = r, empty = r;
    a.adapters = "alpha";
    b.adapters = "beta";
    empty.adapters = "";
    t1.set = ENG_SET_TEMPERATURE;
    t1.temperature = 0.1;
    t2.set = ENG_SET_TEMPERATURE | ENG_SET_TOP_P | ENG_SET_SEED;
    t2.temperature = 1.5;
    t2.top_p = 0.5;
    t2.seed = 7;
    tokres plain, ka, kb, kc, ke, kt1, kt2;
    CHECK(!tokenize(e, &r, 1, &plain) && !tokenize(e, &a, 2, &ka) && !tokenize(e, &b, 3, &kb) && !tokenize(e, &c, 4, &kc) &&
          !tokenize(e, &empty, 5, &ke) && !tokenize(e, &t1, 6, &kt1) && !tokenize(e, &t2, 7, &kt2));
    CHECK(!strcmp(plain.key, "stub;adapters="));
    // different adapters: different keys
    CHECK(strcmp(ka.key, plain.key) && strcmp(kb.key, plain.key) && strcmp(ka.key, kb.key));
    CHECK(strstr(ka.key, "alpha") && strstr(kb.key, "beta"));
    // none and "" are the same; the sampling settings are never in the key
    CHECK(!strcmp(ke.key, plain.key) && !strcmp(kc.key, plain.key));
    CHECK(!strcmp(kt1.key, plain.key) && !strcmp(kt2.key, plain.key));
    // the tokens themselves are the same for all of them (an adapter is not a token)
    CHECK(lcp(plain.t.p, plain.t.n, ka.t.p, ka.t.n) == plain.t.n && plain.t.n == ka.t.n);
    engine_destroy(e);
    engine_stub_options o = {.key_extra = "kv=q8"};
    e = engine_stub_create(&o);
    CHECK(e && !tokenize(e, &r, 8, &kc) && strstr(kc.key, "kv=q8") && strcmp(kc.key, plain.key));
    engine_destroy(e);
    return 0;
}

static int test_render_rules(void) {
    engine *e = make(NULL, 0, 0);
    CHECK(e);
    // (a) and (b): a request that appends messages has the earlier prompt as a prefix, and the slot after the earlier turn is
    // a prefix of it, for every kind of answer
    static const char *const asks[] = {"hello", "stub:reasoning hello", "stub:tool hello", "stub:two_tools hello", "stub:say_tool x"};
    for (size_t k = 0; k < sizeof asks / sizeof *asks; k++) {
        engine_message first = user(asks[k]);
        engine_request r1 = rq(&first, 1);
        r1.tools_json = "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\"}},{\"type\":\"function\",\"function\":{\"name\":\"list_dir\"}}]";
        r1.enable_thinking = k == 1 ? 1 : -1;
        tokres t1, t2;
        CHECK(!tokenize(e, &r1, 100 + k, &t1) && t1.ok);
        turnres a;
        engine_request go = resumed(r1, &t1, ENG_RESUME_FRESH, 0);
        run_turn(e, &go, &a, 0);
        CHECK(!a.start_rc && a.last == ENG_DONE && a.n_slot > t1.t.n && a.cached_prompt == 0 && a.cached_done == 0);
        CHECK(a.prompt_prompt == t1.t.n && a.prompt_done == t1.t.n);
        CHECK(lcp(a.slot.p, a.n_slot, t1.t.p, t1.t.n) == t1.t.n);  // the slot starts with the prompt
        engine_message hist[3] = {first, answer_of(&a), user("and then?")};
        if (a.n_calls) hist[2] = (engine_message){.role = "tool", .content = "result text", .tool_call_id = a.calls[0].id};
        engine_request r2 = rq(hist, 3);
        r2.tools_json = r1.tools_json;
        r2.enable_thinking = r1.enable_thinking;
        CHECK(!tokenize(e, &r2, 200 + k, &t2) && t2.ok);
        CHECK(lcp(t1.t.p, t1.t.n, t2.t.p, t2.t.n) == t1.t.n);                    // (a)
        CHECK(lcp(a.slot.p, a.n_slot, t2.t.p, t2.t.n) == a.n_slot);               // (b): what was generated renders back
        CHECK(t2.t.n > a.n_slot);
    }
    // (d) render_differs changes how that message renders, from that message on, also without any thinking in it
    engine_message q = user("q"), plain = {.role = "assistant", .content = "ok", .reasoning = "why"};
    engine_message odd = {.role = "assistant", .content = "ok stub:render_differs", .reasoning = "why"};
    engine_message odd_no_reasoning = {.role = "assistant", .content = "ok stub:render_differs"};
    engine_message next_q = user("more");
    engine_message h1[3] = {q, plain, next_q}, h2[3] = {q, odd, next_q}, h3[3] = {q, odd_no_reasoning, next_q}, h4[3] = {q, {.role = "assistant", .content = "ok"}, next_q};
    engine_request p = rq(&q, 1), r1 = rq(h1, 3), r2 = rq(h2, 3), r3 = rq(h3, 3), r4 = rq(h4, 3);
    tokres tp, t1, t2, t3, t4;
    CHECK(!tokenize(e, &p, 300, &tp) && !tokenize(e, &r1, 301, &t1) && !tokenize(e, &r2, 302, &t2) && !tokenize(e, &r3, 303, &t3) &&
          !tokenize(e, &r4, 304, &t4));
    CHECK(lcp(tp.t.p, tp.t.n, t1.t.p, t1.t.n) == tp.t.n && lcp(tp.t.p, tp.t.n, t2.t.p, t2.t.n) == tp.t.n);
    int64_t d12 = lcp(t1.t.p, t1.t.n, t2.t.p, t2.t.n), d34 = lcp(t4.t.p, t4.t.n, t3.t.p, t3.t.n);
    CHECK(d12 >= tp.t.n && d12 < t1.t.n && d12 < t2.t.n);
    CHECK(d34 >= tp.t.n && d34 < t4.t.n && d34 < t3.t.n);
    CHECK(t2.t.p[t2.t.n - 1] == t1.t.p[t1.t.n - 1]);  // what follows is rendered the same
    // the thinking of such a message is not rendered at all: other thinking, or none, gives the same tokens; for a message
    // without the marker the thinking is in the tokens
    engine_message odd_other = {.role = "assistant", .content = "ok stub:render_differs", .reasoning = "something else entirely"};
    engine_message plain_other = {.role = "assistant", .content = "ok", .reasoning = "something else entirely"};
    engine_message h5[3] = {q, odd_other, next_q}, h6[3] = {q, plain_other, next_q};
    engine_request r5 = rq(h5, 3), r6 = rq(h6, 3);
    tokres t5, t6;
    CHECK(!tokenize(e, &r5, 305, &t5) && !tokenize(e, &r6, 306, &t6));
    CHECK(t5.t.n == t2.t.n && lcp(t2.t.p, t2.t.n, t5.t.p, t5.t.n) == t2.t.n);  // same tokens whatever the dropped thinking was
    CHECK(t5.t.n == t3.t.n && lcp(t3.t.p, t3.t.n, t5.t.p, t5.t.n) == t3.t.n);  // and as without thinking
    CHECK(t6.t.n != t1.t.n || lcp(t1.t.p, t1.t.n, t6.t.p, t6.t.n) < t1.t.n);   // thinking that is rendered changes the tokens
    engine_destroy(e);
    return 0;
}

// ------------------------------------------------------------------------------------------------ the modes

static int test_extend(void) {
    engine *e = make(NULL, 0, 0);
    CHECK(e);
    engine_message first = user("hello");
    engine_request r1 = rq(&first, 1);
    tokres t1, t2;
    turnres a, b;
    CHECK(!tokenize(e, &r1, 1, &t1));
    engine_request go = resumed(r1, &t1, ENG_RESUME_FRESH, 0);
    int64_t before = engine_stub_processed(e);
    run_turn(e, &go, &a, 0);
    CHECK(!a.start_rc && a.n_slot > 0 && engine_stub_processed(e) - before == t1.t.n);
    engine_message hist[3] = {first, answer_of(&a), user("again")};
    engine_request r2 = rq(hist, 3);
    CHECK(!tokenize(e, &r2, 2, &t2));
    // EXTEND at the slot length: only the new tokens are processed, and the engine says so
    engine_request ex = resumed(r2, &t2, ENG_RESUME_EXTEND, (size_t)a.n_slot);
    before = engine_stub_processed(e);
    run_turn(e, &ex, &b, 0);
    CHECK(!b.start_rc && b.last == ENG_DONE);
    CHECK(b.cached_prompt == a.n_slot && b.cached_done == a.n_slot && b.prompt_prompt == t2.t.n && b.prompt_done == t2.t.n);
    CHECK(engine_stub_processed(e) - before == t2.t.n - a.n_slot);
    // the slot is the prompt and what was generated
    CHECK(b.n_slot > t2.t.n && lcp(b.slot.p, b.n_slot, t2.t.p, t2.t.n) == t2.t.n);
    // a keep that is not the slot length falls back, with cached 0, and processes everything
    turnres c;
    engine_message hist2[5] = {first, answer_of(&a), hist[2], answer_of(&b), user("third")};
    engine_request r3 = rq(hist2, 5);
    tokres t3;
    CHECK(!tokenize(e, &r3, 3, &t3));
    engine_request bad = resumed(r3, &t3, ENG_RESUME_EXTEND, (size_t)b.n_slot - 1);
    before = engine_stub_processed(e);
    run_turn(e, &bad, &c, 0);
    CHECK(!c.start_rc && c.cached_prompt == 0 && c.cached_done == 0 && engine_stub_processed(e) - before == t3.t.n);
    CHECK(lcp(c.slot.p, c.n_slot, t3.t.p, t3.t.n) == t3.t.n);
    // tokens that do not match the slot: the same
    turnres d;
    char pad[300];
    memset(pad, 'q', sizeof pad);
    pad[sizeof pad - 1] = 0;
    engine_message other[3] = {user("hello?"), answer_of(&a), user(pad)};  // longer than the slot, and different from it
    engine_request r4 = rq(other, 3);
    tokres t4;
    CHECK(!tokenize(e, &r4, 4, &t4) && t4.t.n > c.n_slot);
    engine_request wrong = resumed(r4, &t4, ENG_RESUME_EXTEND, (size_t)c.n_slot);
    run_turn(e, &wrong, &d, 0);
    CHECK(!d.start_rc && d.cached_prompt == 0 && d.cached_done == 0);
    engine_destroy(e);
    return 0;
}

static int test_truncate_any(void) {
    engine *e = make("any", 0, 0);
    CHECK(e && engine_trim_kind(e) == ENG_TRIM_ANY);
    engine_message first = user("hello");
    engine_request r1 = rq(&first, 1);
    tokres t1, t2;
    turnres a, b;
    CHECK(!tokenize(e, &r1, 1, &t1));
    engine_request go = resumed(r1, &t1, ENG_RESUME_FRESH, 0);
    run_turn(e, &go, &a, 0);
    CHECK(a.n_points == 0);
    // the same history with another answer: the prompts share what comes before it
    engine_message other = {.role = "assistant", .content = "a different answer"};
    engine_message hist[3] = {first, other, user("again")};
    engine_request r2 = rq(hist, 3);
    CHECK(!tokenize(e, &r2, 2, &t2));
    int64_t common = lcp(a.slot.p, a.n_slot, t2.t.p, t2.t.n);
    CHECK(common > 0 && common < a.n_slot && common < t2.t.n);
    engine_request tr = resumed(r2, &t2, ENG_RESUME_TRUNCATE, (size_t)common);
    int64_t before = engine_stub_processed(e);
    run_turn(e, &tr, &b, 0);
    CHECK(!b.start_rc && b.cached_prompt == common && b.cached_done == common);
    CHECK(engine_stub_processed(e) - before == t2.t.n - common);
    CHECK(lcp(b.slot.p, b.n_slot, t2.t.p, t2.t.n) == t2.t.n && b.n_points == 0);
    // keep == slot length is no truncation: it falls back
    char pad[120];
    memset(pad, 'p', sizeof pad);
    pad[sizeof pad - 1] = 0;
    engine_message h3[4] = {first, other, user("again"), user(pad)};
    engine_request r3 = rq(h3, 4);
    tokres t3;
    turnres c;
    CHECK(!tokenize(e, &r3, 3, &t3));
    engine_request same = resumed(r3, &t3, ENG_RESUME_TRUNCATE, (size_t)b.n_slot);
    run_turn(e, &same, &c, 0);
    CHECK(!c.start_rc && c.cached_prompt == 0);
    // RESTORE under "any" falls back
    turnres d;
    engine_request rs = resumed(r3, &t3, ENG_RESUME_RESTORE, 5);
    run_turn(e, &rs, &d, 0);
    CHECK(!d.start_rc && d.cached_prompt == 0 && d.cached_done == 0);
    engine_destroy(e);
    return 0;
}

static int test_none_falls_back(void) {
    engine *e = make("none", 0, 0);
    CHECK(e && engine_trim_kind(e) == ENG_TRIM_NONE);
    engine_message first = user("hello");
    engine_request r1 = rq(&first, 1);
    tokres t1, t2, t3;
    turnres a, b, c, d;
    CHECK(!tokenize(e, &r1, 1, &t1));
    engine_request go = resumed(r1, &t1, ENG_RESUME_FRESH, 0);
    run_turn(e, &go, &a, 0);
    CHECK(a.n_points == 0);
    // EXTEND works under every capability
    engine_message hist[3] = {first, answer_of(&a), user("again")};
    engine_request r2 = rq(hist, 3);
    CHECK(!tokenize(e, &r2, 2, &t2));
    engine_request ex = resumed(r2, &t2, ENG_RESUME_EXTEND, (size_t)a.n_slot);
    run_turn(e, &ex, &b, 0);
    CHECK(b.cached_prompt == a.n_slot && b.cached_done == a.n_slot);
    // TRUNCATE and RESTORE do not: the turn starts over
    engine_message other = {.role = "assistant", .content = "a different answer"};
    engine_message h3[3] = {first, other, user("again")};
    engine_request r3 = rq(h3, 3);
    CHECK(!tokenize(e, &r3, 3, &t3));
    int64_t common = lcp(b.slot.p, b.n_slot, t3.t.p, t3.t.n);
    CHECK(common > 0 && common < b.n_slot);
    engine_request tr = resumed(r3, &t3, ENG_RESUME_TRUNCATE, (size_t)common);
    int64_t before = engine_stub_processed(e);
    run_turn(e, &tr, &c, 0);
    CHECK(!c.start_rc && c.cached_prompt == 0 && c.cached_done == 0 && engine_stub_processed(e) - before == t3.t.n);
    CHECK(lcp(c.slot.p, c.n_slot, t3.t.p, t3.t.n) == t3.t.n);
    engine_request rs = resumed(r3, &t3, ENG_RESUME_RESTORE, (size_t)common);
    run_turn(e, &rs, &d, 0);
    CHECK(!d.start_rc && d.cached_prompt == 0 && d.cached_done == 0);
    engine_destroy(e);
    return 0;
}

static int test_points(void) {
    engine *e = make("points", 0, 0);
    CHECK(e && engine_trim_kind(e) == ENG_TRIM_POINTS);
    engine_message one[3] = {user("first question"), {.role = "assistant", .content = "ok"}, user("second question")};
    engine_request r1 = rq(one, 3);
    tokres t1, t2;
    turnres a, b;
    CHECK(!tokenize(e, &r1, 1, &t1));
    engine_request go = resumed(r1, &t1, ENG_RESUME_FRESH, 0);
    run_turn(e, &go, &a, 0);
    // a point at the start of every message of the prompt, and one at the start of the answer
    CHECK(a.n_points == 4 && ascending_within(&a));
    for (size_t i = 0; i < a.n_points; i++) CHECK(a.slot.p[a.points[i]] >= 256);  // each is where a message begins
    // diverges in the last message: restore the point at its start
    engine_message two[3] = {one[0], one[1], user("another second question")};
    engine_request r2 = rq(two, 3);
    CHECK(!tokenize(e, &r2, 2, &t2));
    int64_t common = lcp(a.slot.p, a.n_slot, t2.t.p, t2.t.n);
    size_t point = 0;
    for (size_t i = 0; i < a.n_points; i++)
        if ((int64_t)a.points[i] <= common) point = a.points[i];
    CHECK(point > 0 && (int64_t)point < common);
    engine_request rs = resumed(r2, &t2, ENG_RESUME_RESTORE, point);
    int64_t before = engine_stub_processed(e);
    run_turn(e, &rs, &b, 0);
    CHECK(!b.start_rc && b.cached_prompt == (int64_t)point && b.cached_done == (int64_t)point);
    CHECK(engine_stub_processed(e) - before == t2.t.n - (int64_t)point);
    CHECK(lcp(b.slot.p, b.n_slot, t2.t.p, t2.t.n) == t2.t.n && ascending_within(&b));
    // the points of the new state are exactly the message starts of the new prompt: those up to the restored one are kept, the
    // later ones of the old prompt are gone, and the new messages' are added
    size_t starts[8], old_starts[8];
    CHECK(!starts_of(e, two, 3, starts, 100) && !starts_of(e, one, 3, old_starts, 110));
    CHECK(points_are(&b, starts, 4));
    CHECK(old_starts[3] != starts[3]);  // the old answer start is not a message start any more: it must not be reported
    for (size_t i = 0; i < b.n_points; i++) CHECK(b.slot.p[b.points[i]] >= 256);
    // an EXTEND under points keeps the points and adds the new messages'
    engine_message more[5] = {two[0], two[1], two[2], answer_of(&b), user("third")};
    engine_request r5 = rq(more, 5);
    tokres t5;
    turnres x;
    size_t starts5[8];
    CHECK(!tokenize(e, &r5, 3, &t5) && !starts_of(e, more, 5, starts5, 120));
    engine_request ex5 = resumed(r5, &t5, ENG_RESUME_EXTEND, (size_t)b.n_slot);
    run_turn(e, &ex5, &x, 0);
    CHECK(!x.start_rc && x.cached_done == b.n_slot && points_are(&x, starts5, 6));
    // (the slot is that of the extension now; the checks below start from a request on it)
    CHECK(!tokenize(e, &r2, 4, &t2));
    // a keep that is not a point falls back to a fresh start
    turnres c;
    engine_request npt = resumed(r2, &t2, ENG_RESUME_RESTORE, point + 1);
    run_turn(e, &npt, &c, 0);
    CHECK(!c.start_rc && c.cached_prompt == 0 && c.cached_done == 0);
    // TRUNCATE under "points" falls back
    turnres d;
    engine_request tr = resumed(r2, &t2, ENG_RESUME_TRUNCATE, point);
    run_turn(e, &tr, &d, 0);
    CHECK(!d.start_rc && d.cached_prompt == 0);
    // a point that is gone: the same request, the same point, forget_point in the last message
    engine_message gone[3] = {one[0], one[1], user("second question stub:forget_point")};
    engine_request r3 = rq(gone, 3);
    tokres t3;
    turnres f;
    // a clean slot with its points first
    CHECK(!tokenize(e, &r1, 5, &t1));
    engine_request fresh = resumed(r1, &t1, ENG_RESUME_FRESH, 0);
    turnres g;
    run_turn(e, &fresh, &g, 0);
    CHECK(g.n_points == 4);
    point = g.points[1];
    CHECK(!tokenize(e, &r3, 6, &t3));
    CHECK(lcp(g.slot.p, g.n_slot, t3.t.p, t3.t.n) > (int64_t)point);
    engine_request lost = resumed(r3, &t3, ENG_RESUME_RESTORE, point);
    run_turn(e, &lost, &f, 0);
    CHECK(!f.start_rc && f.cached_prompt == 0 && f.cached_done == 0 && lcp(f.slot.p, f.n_slot, t3.t.p, t3.t.n) == t3.t.n);
    engine_destroy(e);
    return 0;
}

static int test_point_limit(void) {
    engine *e = make("points", 2, 0);
    CHECK(e);
    engine_message m[5] = {user("a"), {.role = "assistant", .content = "b"}, user("c"), {.role = "assistant", .content = "d"}, user("e")};
    engine_request r = rq(m, 5);
    tokres t;
    turnres a;
    CHECK(!tokenize(e, &r, 1, &t));
    engine_request go = resumed(r, &t, ENG_RESUME_FRESH, 0);
    run_turn(e, &go, &a, 0);
    // six message starts (five messages and the answer): only the newest two remain
    CHECK(a.n_points == 2 && ascending_within(&a));
    CHECK((int64_t)a.points[1] == t.t.n - 1);  // the start of the answer is the last token of the prompt
    CHECK(a.slot.p[a.points[0]] >= 256);
    // FRESH clears the points of before
    engine_message one = user("short");
    engine_request r2 = rq(&one, 1);
    tokres t2;
    turnres b;
    CHECK(!tokenize(e, &r2, 2, &t2));
    engine_request fr = resumed(r2, &t2, ENG_RESUME_FRESH, 0);
    run_turn(e, &fr, &b, 0);
    CHECK(b.n_points == 2 && (int64_t)b.points[1] == t2.t.n - 1 && (int64_t)b.points[0] < t2.t.n - 1);
    for (size_t i = 0; i < b.n_points; i++) CHECK((int64_t)b.points[i] <= t2.t.n);
    engine_destroy(e);
    return 0;
}

static int test_start_rules(void) {
    engine *e = make(NULL, 0, 0);
    CHECK(e);
    engine_message m = user("hello");
    engine_request r = rq(&m, 1);
    tokres t;
    CHECK(!tokenize(e, &r, 1, &t));
    turnres o;
    // keep >= n_tokens: no turn
    engine_request big = resumed(r, &t, ENG_RESUME_EXTEND, (size_t)t.t.n);
    CHECK(engine_start(e, &big) == -1);
    big.keep = (size_t)t.t.n + 5;
    CHECK(engine_start(e, &big) == -1);
    // FRESH with keep > 0
    engine_request fk = resumed(r, &t, ENG_RESUME_FRESH, 2);
    CHECK(engine_start(e, &fk) == -1);
    // no tokens, a resume mode or a keep
    engine_request nt = r;
    nt.resume = ENG_RESUME_EXTEND;
    CHECK(engine_start(e, &nt) == -1);
    nt.resume = ENG_RESUME_FRESH;
    nt.keep = 1;
    CHECK(engine_start(e, &nt) == -1);
    // tokens, but none
    engine_request empty = resumed(r, &t, ENG_RESUME_FRESH, 0);
    empty.n_tokens = 0;
    CHECK(engine_start(e, &empty) == -1);
    // and the engine is not busy after all these refusals
    engine_request ok = resumed(r, &t, ENG_RESUME_FRESH, 0);
    run_turn(e, &ok, &o, 0);
    CHECK(!o.start_rc && o.last == ENG_DONE);
    // the last token may be the only one processed
    tokres t2;
    engine_message hist[3] = {m, answer_of(&o), user("x")};
    engine_request r2 = rq(hist, 3);
    CHECK(!tokenize(e, &r2, 2, &t2));
    turnres p;
    engine_request last = resumed(r2, &t2, ENG_RESUME_EXTEND, (size_t)o.n_slot);
    last.keep = (size_t)o.n_slot;
    run_turn(e, &last, &p, 0);
    CHECK(!p.start_rc && p.cached_done == o.n_slot);
    engine_destroy(e);
    return 0;
}

// ------------------------------------------------------------------------------------------------ the slot report

static int test_cancel_in_prompt(void) {
    engine *e = make(NULL, 0, 0);
    CHECK(e);
    char big[200];
    snprintf(big, sizeof big, "stub:slow_prompt=40 ");
    size_t k = strlen(big);
    memset(big + k, 'x', 120);
    big[k + 120] = 0;
    // FRESH, cancelled in the middle of the prompt: whole batches of 16, never the planned length
    engine_message slow = user(big);
    engine_request rs = rq(&slow, 1);
    tokres t2;
    turnres b;
    CHECK(!tokenize(e, &rs, 2, &t2) && t2.t.n > 100);
    engine_request fr = resumed(rs, &t2, ENG_RESUME_FRESH, 0);
    int64_t before = engine_stub_processed(e);
    run_turn(e, &fr, &b, 110);
    CHECK(!b.start_rc && b.last == ENG_DONE && b.finish == ENG_FINISH_CANCELLED);
    CHECK(b.n_slot >= 16 && b.n_slot < t2.t.n && b.n_slot % 16 == 0);
    CHECK(lcp(b.slot.p, b.n_slot, t2.t.p, t2.t.n) == b.n_slot);
    CHECK(engine_stub_processed(e) - before == b.n_slot);
    CHECK(b.prompt_done == t2.t.n && b.cached_done == 0);
    engine_destroy(e);
    return 0;
}

static int test_cancel_in_prompt_extend(void) {
    engine *e = make(NULL, 0, 0);
    CHECK(e);
    char big[400];
    snprintf(big, sizeof big, "stub:slow_prompt=40 ");
    memset(big + strlen(big), 'x', 120);
    big[20 + 120] = 0;
    engine_message first = user("hello");
    engine_request r1 = rq(&first, 1);
    tokres t1, t3;
    turnres a, c;
    CHECK(!tokenize(e, &r1, 1, &t1));
    engine_request go = resumed(r1, &t1, ENG_RESUME_FRESH, 0);
    run_turn(e, &go, &a, 0);
    engine_message hist[3] = {first, answer_of(&a), user(big)};
    engine_request re = rq(hist, 3);
    CHECK(!tokenize(e, &re, 3, &t3));
    engine_request ex = resumed(re, &t3, ENG_RESUME_EXTEND, (size_t)a.n_slot);
    int64_t before = engine_stub_processed(e);
    run_turn(e, &ex, &c, 110);
    CHECK(!c.start_rc && c.finish == ENG_FINISH_CANCELLED && c.cached_done == a.n_slot);
    CHECK(c.n_slot >= a.n_slot + 16 && c.n_slot < t3.t.n && (c.n_slot - a.n_slot) % 16 == 0);
    CHECK(lcp(c.slot.p, c.n_slot, t3.t.p, t3.t.n) == c.n_slot);
    CHECK(engine_stub_processed(e) - before == c.n_slot - a.n_slot);
    engine_destroy(e);
    return 0;
}

static int test_fail_prompt_and_state(void) {
    engine *e = make("points", 0, 0);
    CHECK(e);
    engine_message first = user("hello");
    engine_request r1 = rq(&first, 1);
    tokres t1, t2, t3;
    turnres a, b, c, d;
    CHECK(!tokenize(e, &r1, 1, &t1));
    engine_request go = resumed(r1, &t1, ENG_RESUME_FRESH, 0);
    run_turn(e, &go, &a, 0);
    // fail_prompt: after the first batch of the part that is processed, the consistent state, with its points
    char long_msg[200] = "stub:fail_prompt ";
    memset(long_msg + strlen(long_msg), 'y', 80);
    long_msg[17 + 80] = 0;
    engine_message hist[3] = {first, answer_of(&a), user(long_msg)};
    engine_request r2 = rq(hist, 3);
    CHECK(!tokenize(e, &r2, 2, &t2) && t2.t.n - a.n_slot > 16);
    engine_request ex = resumed(r2, &t2, ENG_RESUME_EXTEND, (size_t)a.n_slot);
    run_turn(e, &ex, &b, 0);
    CHECK(!b.start_rc && b.last == ENG_ERROR && b.n_slot == a.n_slot + 16);
    CHECK(lcp(b.slot.p, b.n_slot, t2.t.p, t2.t.n) == b.n_slot && ascending_within(&b));
    // the points: those of the slot before, and the start of the last message, which the first batch reached; not the answer's
    size_t starts[8];
    CHECK(!starts_of(e, hist, 3, starts, 100) && points_are(&b, starts, 3));
    CHECK(b.cached_prompt == a.n_slot);
    // the retry: the state is consistent, so an EXTEND at the reported length works
    engine_message again[3] = {first, answer_of(&a), user("a retry")};
    engine_request r3 = rq(again, 3);
    CHECK(!tokenize(e, &r3, 3, &t3));
    CHECK(lcp(b.slot.p, b.n_slot, t3.t.p, t3.t.n) == a.n_slot + 1);  // the same history, then the last message differs
    int has = 0;
    for (size_t i = 0; i < b.n_points; i++) has |= (int64_t)b.points[i] == a.n_slot;
    CHECK(has);  // the start of the last message was reached: it is a point
    engine_request retry = resumed(r3, &t3, ENG_RESUME_RESTORE, (size_t)a.n_slot);
    run_turn(e, &retry, &c, 0);
    CHECK(!c.start_rc && c.last == ENG_DONE && c.cached_done == a.n_slot);
    // fail_prompt from a fresh start
    engine_message lone = user(long_msg);
    engine_request r4 = rq(&lone, 1);
    tokres t4;
    CHECK(!tokenize(e, &r4, 4, &t4));
    engine_request fr = resumed(r4, &t4, ENG_RESUME_FRESH, 0);
    run_turn(e, &fr, &d, 0);
    CHECK(d.last == ENG_ERROR && d.n_slot == 16 && lcp(d.slot.p, 16, t4.t.p, t4.t.n) == 16);
    engine_destroy(e);
    return 0;
}

static int test_unknown_state_and_context(void) {
    engine *e = make(NULL, 0, 60);
    CHECK(e);
    engine_message first = user("hello");
    engine_request r1 = rq(&first, 1);
    tokres t1, t2, t3;
    turnres a, b, c, d;
    CHECK(!tokenize(e, &r1, 1, &t1));
    engine_request go = resumed(r1, &t1, ENG_RESUME_FRESH, 0);
    run_turn(e, &go, &a, 0);
    CHECK(a.n_slot > 0);
    // a prompt that does not fit: the error leaves the slot as it was
    char huge[200];
    memset(huge, 'z', sizeof huge);
    huge[199] = 0;
    engine_message h[3] = {first, answer_of(&a), user(huge)};
    engine_request r2 = rq(h, 3);
    CHECK(!tokenize(e, &r2, 2, &t2) && t2.t.n > 60);
    engine_request ex = resumed(r2, &t2, ENG_RESUME_EXTEND, (size_t)a.n_slot);
    run_turn(e, &ex, &b, 0);
    CHECK(b.last == ENG_ERROR && b.n_slot == a.n_slot && lcp(b.slot.p, b.n_slot, a.slot.p, a.n_slot) == a.n_slot);
    // an unknown state is reported as -1, and the next EXTEND starts over
    engine_message lose = user("stub:lose_state");
    engine_request r3 = rq(&lose, 1);
    CHECK(!tokenize(e, &r3, 3, &t3));
    engine_request fr = resumed(r3, &t3, ENG_RESUME_FRESH, 0);
    run_turn(e, &fr, &c, 0);
    CHECK(c.last == ENG_DONE && c.n_slot == -1 && c.n_points == 0);
    engine_message after[3] = {lose, answer_of(&c), user("hi")};
    engine_request r4 = rq(after, 3);
    tokres t4;
    CHECK(!tokenize(e, &r4, 4, &t4));
    engine_request again = resumed(r4, &t4, ENG_RESUME_EXTEND, 5);
    run_turn(e, &again, &d, 0);
    CHECK(!d.start_rc && d.cached_prompt == 0 && d.cached_done == 0 && d.n_slot > 0);
    engine_destroy(e);
    return 0;
}

// TRANSITIONAL (PR-b removes the tokens == NULL path, and with it the made-up cached_tokens = prompt/2 that this test checks)
static int test_transitional(void) {
    engine *e = make(NULL, 0, 0);
    CHECK(e);
    engine_message m = user("hello");
    engine_request r = rq(&m, 1);
    tokres t;
    turnres a;
    CHECK(!tokenize(e, &r, 1, &t));
    run_turn(e, &r, &a, 0);  // no tokens: the engine tokenizes itself and starts over
    CHECK(!a.start_rc && a.last == ENG_DONE && a.prompt_done == t.t.n && a.cached_done == 0);
    CHECK(lcp(a.slot.p, a.n_slot, t.t.p, t.t.n) == t.t.n && a.n_slot > t.t.n);
    // more than one message: the made-up number of before
    engine_message hist[3] = {m, answer_of(&a), user("more")};
    engine_request r2 = rq(hist, 3);
    turnres b;
    run_turn(e, &r2, &b, 0);
    CHECK(!b.start_rc && b.cached_done == b.prompt_done / 2 && b.cached_prompt == b.cached_done);
    engine_destroy(e);
    return 0;
}

// A resume is only valid under the key of the turn that made the slot: any other key starts over, and never reuses state.
static int key_case(const char *trim, engine_resume mode) {
    engine *e = make(trim, 0, 0);
    CHECK(e);
    engine_message first = user("hello");
    engine_request r1 = rq(&first, 1);
    r1.adapters = "alpha";
    for (int round = 0; round < 2; round++) {  // 0: another adapter set, 1: the same one
        tokres t1, t2;
        turnres a, b;
        CHECK(!tokenize(e, &r1, 1, &t1));
        engine_request go = resumed(r1, &t1, ENG_RESUME_FRESH, 0);
        run_turn(e, &go, &a, 0);
        CHECK(!a.start_rc && a.n_slot > 0);
        engine_message other = {.role = "assistant", .content = "a different answer"};
        engine_message hist[3] = {first, mode == ENG_RESUME_TRUNCATE ? other : answer_of(&a), user("again")};
        engine_request r2 = rq(hist, 3);
        r2.adapters = round ? "alpha" : "beta";
        CHECK(!tokenize(e, &r2, 2, &t2));
        size_t keep = (size_t)a.n_slot;
        if (mode == ENG_RESUME_TRUNCATE) keep = (size_t)lcp(a.slot.p, a.n_slot, t2.t.p, t2.t.n);
        if (mode == ENG_RESUME_RESTORE) keep = a.points[a.n_points - 1];  // the start of the answer: a prefix of the next prompt
        CHECK(keep > 0 && (int64_t)keep < t2.t.n);
        engine_request resume = resumed(r2, &t2, mode, keep);
        int64_t before = engine_stub_processed(e);
        run_turn(e, &resume, &b, 0);
        CHECK(!b.start_rc && b.last == ENG_DONE);
        if (round) {  // the same key: reused
            CHECK(b.cached_prompt == (int64_t)keep && b.cached_done == (int64_t)keep && engine_stub_processed(e) - before == t2.t.n - (int64_t)keep);
        } else {  // another key: nothing is reused, everything is processed
            CHECK(b.cached_prompt == 0 && b.cached_done == 0 && engine_stub_processed(e) - before == t2.t.n);
            CHECK(lcp(b.slot.p, b.n_slot, t2.t.p, t2.t.n) == t2.t.n);
        }
    }
    engine_destroy(e);
    return 0;
}

static int test_key_mismatch(void) {
    CHECK(!key_case("none", ENG_RESUME_EXTEND));
    CHECK(!key_case("any", ENG_RESUME_EXTEND));
    CHECK(!key_case("any", ENG_RESUME_TRUNCATE));
    CHECK(!key_case("points", ENG_RESUME_EXTEND));
    CHECK(!key_case("points", ENG_RESUME_RESTORE));
    // after a start over under the new key, a resume under that key works (the slot's key is the last turn's)
    engine *e = make("any", 0, 0);
    CHECK(e);
    engine_message first = user("hello");
    engine_request r1 = rq(&first, 1);
    r1.adapters = "alpha";
    tokres t1, t2, t3;
    turnres a, b, c;
    CHECK(!tokenize(e, &r1, 1, &t1));
    engine_request go = resumed(r1, &t1, ENG_RESUME_FRESH, 0);
    run_turn(e, &go, &a, 0);
    engine_message h2[3] = {first, answer_of(&a), user("again")};
    engine_request r2 = rq(h2, 3);
    r2.adapters = "beta";
    CHECK(!tokenize(e, &r2, 2, &t2));
    engine_request x2 = resumed(r2, &t2, ENG_RESUME_EXTEND, (size_t)a.n_slot);
    run_turn(e, &x2, &b, 0);
    CHECK(b.cached_done == 0);  // started over under beta
    engine_message h3[5] = {first, answer_of(&a), h2[2], answer_of(&b), user("third")};
    engine_request r3 = rq(h3, 5);
    r3.adapters = "beta";
    CHECK(!tokenize(e, &r3, 3, &t3));
    engine_request x3 = resumed(r3, &t3, ENG_RESUME_EXTEND, (size_t)b.n_slot);
    run_turn(e, &x3, &c, 0);
    CHECK(c.cached_done == b.n_slot);
    engine_destroy(e);
    return 0;
}

// the other parts of the key: what is in the tokens (the thinking setting, the system prompt), and what only the engine knows
// (model file, template, KV format: the stand-in's key_extra, changed between two turns as a reloaded profile would)
static int test_key_parts(void) {
    engine *e = make("any", 0, 0);
    CHECK(e);
    engine_message sys_a = {.role = "system", .content = "be brief"}, sys_b = {.role = "system", .content = "be long"}, q = user("hello");
    engine_message ha[2] = {sys_a, q};
    engine_request ra = rq(ha, 2);
    tokres ta, tb;
    turnres a, b;
    CHECK(!tokenize(e, &ra, 1, &ta));
    engine_request go = resumed(ra, &ta, ENG_RESUME_FRESH, 0);
    run_turn(e, &go, &a, 0);
    CHECK(a.n_slot > 0);
    // another system prompt
    engine_message hb[4] = {sys_b, q, answer_of(&a), user("again")};
    engine_request rb = rq(hb, 4);
    CHECK(!tokenize(e, &rb, 2, &tb) && lcp(a.slot.p, a.n_slot, tb.t.p, tb.t.n) < a.n_slot);
    engine_request xb = resumed(rb, &tb, ENG_RESUME_EXTEND, (size_t)a.n_slot);
    run_turn(e, &xb, &b, 0);
    CHECK(!b.start_rc && b.cached_done == 0);
    // the thinking setting: another effective setting renders other tokens, and nothing is reused across it
    for (int variant = 0; variant < 2; variant++) {
        engine_request r0 = rq(ha, 2);
        tokres t0, t1;
        turnres c, d;
        CHECK(!tokenize(e, &r0, 3, &t0));
        engine_request fr = resumed(r0, &t0, ENG_RESUME_FRESH, 0);
        run_turn(e, &fr, &c, 0);
        engine_message h1[4] = {sys_a, q, answer_of(&c), user("again")};
        engine_request r1 = rq(h1, 4);
        if (variant == 0)
            r1.enable_thinking = 0;
        else
            r1.reasoning_effort = "low";
        CHECK(!tokenize(e, &r1, 4, &t1) && lcp(c.slot.p, c.n_slot, t1.t.p, t1.t.n) < c.n_slot);
        engine_request x1 = resumed(r1, &t1, ENG_RESUME_EXTEND, (size_t)c.n_slot);
        run_turn(e, &x1, &d, 0);
        CHECK(!d.start_rc && d.cached_done == 0);
    }
    // model, template, KV format: the tokens are the same, the key is not: nothing is reused
    engine_request r0 = rq(ha, 2);
    tokres t0, t1, t2;
    turnres c, d, f;
    CHECK(!tokenize(e, &r0, 5, &t0));
    engine_request fr = resumed(r0, &t0, ENG_RESUME_FRESH, 0);
    run_turn(e, &fr, &c, 0);
    engine_message h1[4] = {sys_a, q, answer_of(&c), user("again")};
    engine_request r1 = rq(h1, 4);
    CHECK(!tokenize(e, &r1, 6, &t1));
    engine_stub_set_key_extra(e, "template=v2");
    tokres k2;
    CHECK(!tokenize(e, &r1, 7, &k2) && strstr(k2.key, "template=v2") && lcp(t1.t.p, t1.t.n, k2.t.p, k2.t.n) == t1.t.n);
    engine_request x1 = resumed(r1, &k2, ENG_RESUME_EXTEND, (size_t)c.n_slot);
    run_turn(e, &x1, &d, 0);
    CHECK(!d.start_rc && d.cached_done == 0 && d.prompt_done == k2.t.n);
    // under the new key the next turn reuses again
    engine_message h2[6] = {sys_a, q, answer_of(&c), h1[3], answer_of(&d), user("third")};
    engine_request r2 = rq(h2, 6);
    CHECK(!tokenize(e, &r2, 8, &t2));
    engine_request x2 = resumed(r2, &t2, ENG_RESUME_EXTEND, (size_t)d.n_slot);
    run_turn(e, &x2, &f, 0);
    CHECK(f.cached_done == d.n_slot);
    engine_destroy(e);
    return 0;
}

// A turn under another key that fails or is cancelled leaves its processed tokens in the slot (the consistent state), so it must leave
// the slot under ITS key too: a later resume under the first key reuses nothing. Scenarios: 0 an error before the first token, 1 a
// failure in the middle of the prompt, 2 a cancel in the middle of the prompt, 3 a cancel in the middle of the answer. control: the
// same resume under the key of the failed turn does reuse (so that the check is not vacuous).
static int after_failure(const char *trim, int scenario, engine_resume mode, int control) {
    engine *e = make(trim, 0, 0);
    CHECK(e);
    engine_message first = user("hello");
    engine_request rA = rq(&first, 1);
    rA.adapters = "alpha";
    tokres tA;
    turnres a;
    CHECK(!tokenize(e, &rA, 1, &tA));
    engine_request go = resumed(rA, &tA, ENG_RESUME_FRESH, 0);
    run_turn(e, &go, &a, 0);
    CHECK(!a.start_rc && a.n_slot > 0);
    char pad[160], text[240];
    memset(pad, 'p', sizeof pad);
    pad[sizeof pad - 1] = 0;
    static const char *const words[] = {"stub:error ", "stub:fail_prompt ", "stub:slow_prompt=40 ", "stub:forever"};
    snprintf(text, sizeof text, "%s%s", words[scenario], scenario == 3 ? "" : pad);
    engine_message hist[3] = {first, answer_of(&a), user(text)};
    engine_request rB = rq(hist, 3);
    rB.adapters = "beta";
    tokres tB;
    turnres b;
    CHECK(!tokenize(e, &rB, 2, &tB));
    engine_request fb = resumed(rB, &tB, ENG_RESUME_FRESH, 0);
    run_turn(e, &fb, &b, scenario == 2 ? 110 : scenario == 3 ? 100 : 0);
    CHECK(!b.start_rc && b.n_slot > 0 && b.cached_done == 0);
    if (scenario < 2)
        CHECK(b.last == ENG_ERROR);
    else
        CHECK(b.last == ENG_DONE && b.finish == ENG_FINISH_CANCELLED);
    // the next request: the same history, longer; its tokens do not depend on the adapter set
    engine_message longer[5] = {hist[0], hist[1], hist[2], scenario == 3 ? answer_of(&b) : (engine_message){.role = "assistant", .content = "ok"}, user("more")};
    engine_request rR = rq(longer, 5);
    rR.adapters = control ? "beta" : "alpha";
    tokres tR;
    CHECK(!tokenize(e, &rR, 3, &tR));
    CHECK(lcp(b.slot.p, b.n_slot, tR.t.p, tR.t.n) == b.n_slot && tR.t.n > b.n_slot);  // the slot is a prefix: only the key can stop the reuse
    size_t keep = (size_t)b.n_slot;
    if (mode == ENG_RESUME_RESTORE) {
        CHECK(b.n_points > 0);
        keep = b.points[b.n_points - 1];
    }
    engine_request resume = resumed(rR, &tR, mode, keep);
    int64_t before = engine_stub_processed(e);
    turnres c;
    run_turn(e, &resume, &c, 0);
    CHECK(!c.start_rc && c.last == ENG_DONE);
    if (control) {
        CHECK(c.cached_prompt == (int64_t)keep && c.cached_done == (int64_t)keep);
    } else {
        CHECK(c.cached_prompt == 0 && c.cached_done == 0 && engine_stub_processed(e) - before == tR.t.n);
        CHECK(lcp(c.slot.p, c.n_slot, tR.t.p, tR.t.n) == tR.t.n);
    }
    engine_destroy(e);
    return 0;
}

static int test_key_after_failure(void) {
    for (int control = 0; control < 2; control++)
        for (int scenario = 0; scenario < 4; scenario++) {
            CHECK(!after_failure("any", scenario, ENG_RESUME_EXTEND, control));
            CHECK(!after_failure("none", scenario, ENG_RESUME_EXTEND, control));
            CHECK(!after_failure("points", scenario, ENG_RESUME_EXTEND, control));
            CHECK(!after_failure("points", scenario, ENG_RESUME_RESTORE, control));
        }
    return 0;
}

int main(void) {
    RUN(test_tokenize_and_count);
    RUN(test_state_key);
    RUN(test_render_rules);
    RUN(test_extend);
    RUN(test_truncate_any);
    RUN(test_none_falls_back);
    RUN(test_points);
    RUN(test_point_limit);
    RUN(test_start_rules);
    RUN(test_cancel_in_prompt);
    RUN(test_cancel_in_prompt_extend);
    RUN(test_fail_prompt_and_state);
    RUN(test_unknown_state_and_context);
    RUN(test_transitional);
    RUN(test_key_mismatch);
    RUN(test_key_parts);
    RUN(test_key_after_failure);
    for (int i = 0; i < n_garbage; i++) free(garbage[i]);
    if (failed) {
        printf("%d test(s) failed\n", failed);
        return 1;
    }
    printf("ok\n");
    return 0;
}
