// The engine contract of src/server/engine.h (tokens, counts, the state key, the capability, tokenizing while a turn runs, the template's re-rendering rules) against one engine, chosen at
// build time: UNDER_REAL is the real engine on the synthetic models (bridge/engine_real.c, tests/synth_qwen4.h and synth_gguf.h with a byte-level vocabulary), without it the stand-in
// (src/server/engine_stub.c) as the control. Usage: test_engine_contract_{real,stub} WORKDIR. Cases marked "real only" need what only the real engine has (its template, its model, its pool).
#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "engine.h"
#ifdef UNDER_REAL
#include "engine_real.h"
#include "chat.h"
#include "sampler.h"
#define bytes sg_bytes // synth_gguf.h names a type `bytes`, which synth_qwen4.h has as a variable
#include "synth_gguf.h"
#undef bytes
#include "synth_qwen4.h"
#include "util.h"
#else
#include "engine_stub.h"
#endif

static int failed;
#define CHECK(x, ...) \
    do { \
        if (!(x)) { \
            printf("FAIL line %d: %s", __LINE__, #x); \
            printf(" " __VA_ARGS__); \
            printf("\n"); \
            failed++; \
            return 1; \
        } \
    } while (0)
#define RUN(f, arg) \
    do { \
        fprintf(stderr, "== %s %s\n", #f, label); \
        if (f(arg)) printf("in %s (%s)\n", #f, label); \
    } while (0)

typedef struct {
    engine *e;
    const char *label;
    int q4;          // the qwen4exp synthetic model (effort line, separate tool turns)
    int real;
} ctx;
static const char *label = "";

static void next(engine *e, engine_event *ev) {
    while (!engine_next(e, ev)) {
        struct pollfd p = {.fd = engine_fd(e), .events = POLLIN};
        if (poll(&p, 1, 120000) != 1) {
            printf("FAIL: no event for 120 s\n");
            exit(1);
        }
    }
}

typedef struct {
    engine_token *p;
    int64_t n;
    char key[512];
    int ok;
} tokres;

static engine_token *dupt(const engine_token *p, int64_t n) {
    engine_token *r = malloc((size_t)(n > 0 ? n : 1) * sizeof *r);
    if (n > 0) memcpy(r, p, (size_t)n * sizeof *r);
    return r;
}

static engine_request mkreq(const engine_message *m, size_t n) {
    engine_request r = {.messages = m, .n_messages = n, .enable_thinking = -1, .tool_choice = ENG_TOOL_AUTO};
    return r;
}

static int tokenize(engine *e, const engine_request *r, uint64_t id, tokres *o) {
    memset(o, 0, sizeof *o);
    if (engine_tokenize(e, r, id)) return -1;
    engine_event ev;
    do next(e, &ev);
    while (ev.type != ENG_TOKENS || ev.count_id != id);
    o->n = ev.n_tokens;
    o->ok = ev.n_tokens >= 0;
    if (ev.state_key) snprintf(o->key, sizeof o->key, "%s", ev.state_key);
    o->p = dupt(ev.tokens, ev.n_tokens);
    return 0;
}

static int64_t count_of(engine *e, const engine_request *r, uint64_t id) {
    if (engine_count(e, r, id)) return -2;
    engine_event ev;
    do next(e, &ev);
    while (ev.type != ENG_COUNT || ev.count_id != id);
    return ev.prompt_tokens;
}

typedef struct {
    int start_rc;
    engine_event_type last;
    engine_finish finish;
    int64_t prompt_prompt, cached_prompt, cached_done, completion;
    engine_token *slot;
    int64_t n_slot;
    char reasoning[4096], content[4096], err[256];
} turnres;

// one turn to its last event (the request needs its tokens: FRESH)
static void run_turn(engine *e, const engine_request *r0, turnres *o) {
    memset(o, 0, sizeof *o);
    o->n_slot = -2;
    tokres t;
    if (tokenize(e, r0, 900001, &t) || !t.ok) { o->start_rc = -9; return; }
    engine_request r = *r0;
    r.tokens = t.p;
    r.n_tokens = (size_t)t.n;
    r.resume = ENG_RESUME_FRESH;
    r.keep = 0;
    o->start_rc = engine_start(e, &r);
    if (o->start_rc) { free(t.p); return; }
    engine_event ev;
    for (;;) {
        next(e, &ev);
        if (ev.type == ENG_PROMPT) { o->prompt_prompt = ev.prompt_tokens; o->cached_prompt = ev.cached_tokens; }
        else if (ev.type == ENG_REASONING) strncat(o->reasoning, ev.text, sizeof o->reasoning - strlen(o->reasoning) - 1);
        else if (ev.type == ENG_CONTENT) strncat(o->content, ev.text, sizeof o->content - strlen(o->content) - 1);
        else if (ev.type == ENG_DONE || ev.type == ENG_ERROR) {
            o->last = ev.type;
            o->finish = ev.finish;
            o->cached_done = ev.cached_tokens;
            o->completion = ev.completion_tokens;
            o->n_slot = ev.n_slot_tokens;
            o->slot = dupt(ev.slot_tokens, ev.n_slot_tokens);
            if (ev.error_message) snprintf(o->err, sizeof o->err, "%s", ev.error_message);
            free(t.p);
            return;
        }
    }
}

static engine_message user_(const char *t) { return (engine_message){.role = "user", .content = t}; }
static engine_message system_(const char *t) { return (engine_message){.role = "system", .content = t}; }
static engine_message asst_(const char *t, const char *reasoning) { return (engine_message){.role = "assistant", .content = t, .reasoning = reasoning}; }

static int same(const tokres *a, const tokres *b) { return a->n == b->n && !memcmp(a->p, b->p, (size_t)a->n * sizeof *a->p); }

// ---- the cases

static int t_tokens_count_key(ctx *c) {
    engine_message m[] = {user_("Tell me about the theory of the thing, in the other way.")};
    engine_request r = mkreq(m, 1);
    tokres a, b;
    CHECK(!tokenize(c->e, &r, 1, &a) && a.ok && a.n > 0, "tokenize failed");
    CHECK(count_of(c->e, &r, 2) == a.n, "count %lld != n_tokens %lld", (long long)count_of(c->e, &r, 3), (long long)a.n);
    CHECK(!tokenize(c->e, &r, 4, &b) && same(&a, &b) && !strcmp(a.key, b.key), "a second tokenization differs");
    CHECK(a.key[0], "an empty state key");
    // a longer prompt: count equals n_tokens there too
    engine_message m2[] = {system_("Be brief."), user_("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen"), asst_("ok", NULL), user_("and then?")};
    engine_request r2 = mkreq(m2, 4);
    free(b.p);
    CHECK(!tokenize(c->e, &r2, 5, &b) && b.ok && count_of(c->e, &r2, 6) == b.n, "count != n_tokens for a longer prompt");
    free(a.p);
    free(b.p);
    return 0;
}

static int t_flips(ctx *c) {
    engine_message m[] = {user_("hello there")};
    engine_request r = mkreq(m, 1);
    tokres base, on, off, sys, pre, eff;
    r.enable_thinking = 1;
    CHECK(!tokenize(c->e, &r, 10, &on) && on.ok);
    r.enable_thinking = 0;
    CHECK(!tokenize(c->e, &r, 11, &off) && off.ok);
    CHECK(!same(&on, &off), "thinking on and off give the same tokens");
    r.enable_thinking = 1;
    engine_message ms[] = {system_("Be brief."), user_("hello there")};
    engine_request rs = mkreq(ms, 2);
    rs.enable_thinking = 1;
    CHECK(!tokenize(c->e, &rs, 12, &sys) && sys.ok && !same(&on, &sys), "a system prompt does not change the tokens");
    engine_request rp = r;
    rp.prefill = "Sure";
    CHECK(!tokenize(c->e, &rp, 13, &pre) && pre.ok && !same(&on, &pre), "a prefill does not change the tokens");
    CHECK(count_of(c->e, &rp, 17) == pre.n, "count != n_tokens for a request with a prefill");
    engine_request re = r;
    re.reasoning_effort = "low";
    CHECK(!tokenize(c->e, &re, 14, &eff) && eff.ok);
    CHECK(!tokenize(c->e, &r, 15, &base) && base.ok && same(&on, &base), "the same request gives other tokens");
    if (c->q4) CHECK(!same(&on, &eff), "the reasoning effort does not change the tokens of a model with an effort line");
    // a different system prompt text changes the tokens too
    engine_message ms2[] = {system_("Be long."), user_("hello there")};
    engine_request rs2 = mkreq(ms2, 2);
    rs2.enable_thinking = 1;
    tokres sys2;
    CHECK(!tokenize(c->e, &rs2, 16, &sys2) && sys2.ok && !same(&sys, &sys2), "another system prompt gives the same tokens");
    free(base.p); free(on.p); free(off.p); free(sys.p); free(pre.p); free(eff.p); free(sys2.p);
    return 0;
}

static int t_key_rules(ctx *c) {
    engine_message m[] = {user_("hello there")};
    engine_request r = mkreq(m, 1);
    tokres a, ad, ad2, smp;
    CHECK(!tokenize(c->e, &r, 20, &a) && a.ok);
    engine_request ra = r;
    ra.adapters = "lora-a";
    CHECK(!tokenize(c->e, &ra, 21, &ad) && ad.ok && same(&a, &ad), "an adapter changed the tokens");
    CHECK(strcmp(a.key, ad.key), "adapters do not change the key");
    engine_request rb = r;
    rb.adapters = "lora-b";
    CHECK(!tokenize(c->e, &rb, 22, &ad2) && strcmp(ad.key, ad2.key), "two adapter sets share a key");
    engine_request re = r;
    re.adapters = "";
    tokres empty;
    CHECK(!tokenize(c->e, &re, 23, &empty) && !strcmp(a.key, empty.key), "an empty adapter set is not the same as none");
    engine_request rt = r;
    rt.set = ENG_SET_TEMPERATURE | ENG_SET_TOP_P | ENG_SET_TOP_K | ENG_SET_MIN_P | ENG_SET_PRESENCE_PENALTY | ENG_SET_SEED;
    rt.temperature = 0.2; rt.top_p = 0.5; rt.top_k = 7; rt.min_p = 0.1; rt.presence_penalty = 0.3; rt.seed = 42;
    CHECK(!tokenize(c->e, &rt, 24, &smp) && same(&a, &smp) && !strcmp(a.key, smp.key), "sampling settings changed the tokens or the key");
    engine_request rt2 = rt;
    rt2.temperature = 1.5;
    tokres smp2;
    CHECK(!tokenize(c->e, &rt2, 25, &smp2) && !strcmp(smp.key, smp2.key), "the temperature is in the key");
    CHECK(engine_trim_kind(c->e) == ENG_TRIM_POINTS || !c->real, "the capability is not POINTS");
    free(a.p); free(ad.p); free(ad2.p); free(empty.p); free(smp.p); free(smp2.p);
    return 0;
}

static __attribute__((unused)) int t_trim_kind(ctx *c) {
    CHECK(engine_trim_kind(c->e) == ENG_TRIM_POINTS, "engine_trim_kind %d", (int)engine_trim_kind(c->e));
    return 0;
}

#ifdef UNDER_REAL
static const char *TOOLS = "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"The weather.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}]";

static int count_tok(const tokres *t, engine_token id) {
    int n = 0;
    for (int64_t i = 0; i < t->n; i++) n += t->p[i] == id;
    return n;
}

// real only: the template renders tools, the assistant's tool calls and the tool results
static int t_tools_render(ctx *c) {
    engine_tool_call call = {.id = "call_1", .name = "get_weather", .arguments = "{\"city\":\"Rome\",\"days\":3}"};
    engine_message m[] = {user_("What is the weather in Rome?"), {.role = "assistant", .content = "", .tool_calls = &call, .n_tool_calls = 1},
                          {.role = "tool", .content = "sunny", .tool_call_id = "call_1"}};
    engine_request r = mkreq(m, 3);
    r.tools_json = TOOLS;
    tokres with_calls, no_tools, no_calls;
    CHECK(!tokenize(c->e, &r, 30, &with_calls) && with_calls.ok);
    engine_request r2 = r;
    r2.tools_json = NULL;
    CHECK(!tokenize(c->e, &r2, 31, &no_tools) && no_tools.ok && no_tools.n < with_calls.n, "the tools block is not in the tokens");
    engine_message m2[] = {m[0], m[2]};
    engine_request r3 = mkreq(m2, 2);
    r3.tools_json = TOOLS;
    CHECK(!tokenize(c->e, &r3, 32, &no_calls) && no_calls.ok && no_calls.n < with_calls.n, "the call text is not in the tokens");
    // the tools block itself shows the format with one <tool_call> tag; the assistant's call adds exactly one more
    CHECK(count_tok(&with_calls, SV_TOOL_CALL) == count_tok(&no_calls, SV_TOOL_CALL) + 1, "the assistant's tool call is not in the tokens (%d call markers, %d without it)", count_tok(&with_calls, SV_TOOL_CALL), count_tok(&no_calls, SV_TOOL_CALL));
    // a forced call starts the answer with the opener of a call, after the closed thinking: a forced call is never part of the thinking, so the answer part is the same with thinking on and off (the system turn may differ)
    engine_request rf = mkreq(m, 1);
    rf.tools_json = TOOLS;
    rf.tool_choice = ENG_TOOL_NAMED;
    rf.tool_name = "get_weather";
    rf.enable_thinking = 1;
    tokres forced, forced_off, plain;
    CHECK(!tokenize(c->e, &rf, 33, &forced) && forced.ok);
    rf.enable_thinking = 0;
    CHECK(!tokenize(c->e, &rf, 35, &forced_off) && forced_off.ok, "the forced call with thinking off was not tokenized");
    // from the tokens before the opener to the end: a call left inside an open thinking block has other tokens before its opener
    int64_t at = forced.n - 1, at_off = forced_off.n - 1;
    while (at > 0 && forced.p[at] != SV_TOOL_CALL) at--;
    while (at_off > 0 && forced_off.p[at_off] != SV_TOOL_CALL) at_off--;
    CHECK(at >= 6 && at_off >= 6 && forced.n - at == forced_off.n - at_off && !memcmp(forced.p + at - 6, forced_off.p + at_off - 6, (size_t)(forced.n - at + 6) * sizeof *forced.p),
          "thinking on changes how a forced call's answer begins (opener at %lld of %lld, and %lld of %lld)", (long long)at, (long long)forced.n, (long long)at_off, (long long)forced_off.n);
    rf.tool_choice = ENG_TOOL_AUTO;
    CHECK(!tokenize(c->e, &rf, 34, &plain) && plain.ok && forced_off.n > plain.n && forced_off.p[plain.n - 1] == plain.p[plain.n - 1] && count_tok(&forced_off, SV_TOOL_CALL) == count_tok(&plain, SV_TOOL_CALL) + 1, "the forced call is not in the tokens");
    free(with_calls.p); free(no_tools.p); free(no_calls.p); free(forced.p); free(forced_off.p); free(plain.p);
    return 0;
}

// real only: the assistant's thinking is in the tokens of the next request
static int t_reasoning_render(ctx *c) {
    engine_message withr[] = {user_("hello"), asst_("fine.", "I think."), user_("and?")};
    engine_message without[] = {user_("hello"), asst_("fine.", NULL), user_("and?")};
    engine_request a = mkreq(withr, 3), b = mkreq(without, 3);
    a.enable_thinking = b.enable_thinking = 1;
    tokres ta, tb;
    CHECK(!tokenize(c->e, &a, 40, &ta) && !tokenize(c->e, &b, 41, &tb) && ta.ok && tb.ok && !same(&ta, &tb), "the assistant's reasoning is not in the tokens");
    free(ta.p); free(tb.p);
    return 0;
}

// real only: another profile (a piece of the template that this request does not even use) is another state key, and the same tokens
static int t_profile_key(ctx *c, const char *path, const char *work) {
    char dir[700], file[800], err[300];
    snprintf(dir, sizeof dir, "%s/profiles2", work);
    mkdir(dir, 0777);
    static const char *const names[] = {"qwen4exp.profile"};
    for (int i = 0; i < 1; i++) {
        snprintf(file, sizeof file, "%s/%s", SLUICE_TEST_PROFILES, names[i]);
        FILE *f = fopen(file, "rb");
        CHECK(f, "cannot read %s", file);
        static char text[1 << 16];
        const size_t n = fread(text, 1, sizeof text - 64, f);
        fclose(f);
        text[n] = 0;
        char *at = strstr(text, "tool.system_join = ");
        CHECK(at, "no tool.system_join in %s", names[i]);
        at += strlen("tool.system_join = ");
        memmove(at + 2, at, strlen(at) + 1);
        memcpy(at, "\\n", 2); // one more line break in the join of the tools block and the system prompt
        snprintf(file, sizeof file, "%s/%s", dir, names[i]);
        f = fopen(file, "wb");
        fwrite(text, 1, strlen(text), f);
        fclose(f);
    }
    setenv("SLUICE_PROFILE_DIR", dir, 1);
    engine_real_options o = {.tokenize_threads = 2};
    o.open = (engine_open_opts){.model = path, .no_config = 1, .n_ctx = 1024, .n_ubatch = 16, .n_threads = 2, .given = 1u << PK_CACHE_MIB, .flag = {[PK_CACHE_MIB] = 64}};
    engine *e2 = engine_real_create(&o, err, sizeof err);
    unsetenv("SLUICE_PROFILE_DIR");
    CHECK(e2, "engine_real_create with the other profile: %s", err);
    engine_message m[] = {user_("hello there")};
    engine_request r = mkreq(m, 1);
    tokres a, b;
    CHECK(!tokenize(c->e, &r, 70, &a) && !tokenize(e2, &r, 71, &b) && a.ok && b.ok);
    CHECK(same(&a, &b), "the other profile changed the tokens of a request that does not use the piece");
    CHECK(strcmp(a.key, b.key), "two profiles share a state key");
    free(a.p); free(b.p);
    engine_destroy(e2);
    return 0;
}
#endif

// a turn started right after the last event of the one before is never refused (the server core does exactly this: end of a job, the next tokenization, engine_start); both
// the bare restart and the one with a tokenization between are run many times
static int t_back_to_back(ctx *c) {
    engine_message m[] = {user_("hello there")};
    engine_request r = mkreq(m, 1);
    r.enable_thinking = 0;
    r.max_tokens = 1;
    tokres t;
    CHECK(!tokenize(c->e, &r, 80, &t) && t.ok);
    engine_request st = r;
    st.tokens = t.p;
    st.n_tokens = (size_t)t.n;
    st.resume = ENG_RESUME_FRESH;
    st.keep = 0;
    for (int i = 0; i < 60; i++) {
        CHECK(engine_start(c->e, &st) == 0, "turn %d, started right after the last event of the one before, was refused", i);
        engine_event ev;
        do next(c->e, &ev);
        while (ev.type != ENG_DONE && ev.type != ENG_ERROR);
        CHECK(ev.type == ENG_DONE, "turn %d ended with an error", i);
    }
    for (int i = 0; i < 20; i++) { // tokenize, then start: the order of the server core
        tokres u;
        CHECK(!tokenize(c->e, &r, 81 + (uint64_t)i, &u) && u.ok);
        engine_request s2 = r;
        s2.tokens = u.p;
        s2.n_tokens = (size_t)u.n;
        s2.resume = ENG_RESUME_FRESH;
        CHECK(engine_start(c->e, &s2) == 0, "turn %d after a tokenization was refused", i);
        engine_event ev;
        do next(c->e, &ev);
        while (ev.type != ENG_DONE && ev.type != ENG_ERROR);
        free(u.p);
    }
    free(t.p);
    return 0;
}

#ifdef UNDER_REAL
// real only: several leading system messages are one system prompt (joined by tool.system_join), and a system message after the conversation began is in the tokens
static int t_system_messages(ctx *c) {
    engine_message two[] = {system_("Be brief."), system_("Be kind."), user_("hello there")};
    engine_message joined[] = {system_("Be brief.\n\nBe kind."), user_("hello there")};
    engine_message one[] = {system_("Be brief."), user_("hello there")};
    engine_message swapped[] = {system_("Be kind."), system_("Be brief."), user_("hello there")};
    tokres a, j, o, s;
    engine_request ra = mkreq(two, 3), rj = mkreq(joined, 2), ro = mkreq(one, 2), rs = mkreq(swapped, 3);
    CHECK(!tokenize(c->e, &ra, 90, &a) && !tokenize(c->e, &rj, 91, &j) && !tokenize(c->e, &ro, 92, &o) && !tokenize(c->e, &rs, 93, &s) && a.ok && j.ok && o.ok && s.ok);
    CHECK(same(&a, &j), "two leading system messages are not the one prompt joined by the profile's tool.system_join");
    CHECK(!same(&a, &o) && a.n > o.n, "the second system message is not in the tokens");
    CHECK(!same(&a, &s), "the order of the system messages does not matter");
    engine_message late[] = {user_("hello there"), asst_("fine.", NULL), system_("Be kind."), user_("and?")};
    engine_message nolate[] = {user_("hello there"), asst_("fine.", NULL), user_("and?")};
    tokres l, n;
    engine_request rl = mkreq(late, 4), rn = mkreq(nolate, 3);
    CHECK(!tokenize(c->e, &rl, 94, &l) && !tokenize(c->e, &rn, 95, &n) && l.ok && n.ok && l.n > n.n && !same(&l, &n), "a system message after the conversation began is not in the tokens");
    // the earlier prompt is still a prefix of the longer one when the system message comes late
    CHECK(!memcmp(l.p, n.p, (size_t)3 * sizeof *n.p), "the first tokens of the conversation changed");
    free(a.p); free(j.p); free(o.p); free(s.p); free(l.p); free(n.p);
    return 0;
}

// rule 7(b) with thinking on. A model that closes its thinking (the profile's think_close) re-renders to the tokens it fed. One that never closes it (a random one, usually) cannot: the
// template adds the closing tag that was never generated, and the prompts diverge at exactly that token, which this case checks and prints
static int t_extension_thinking(ctx *c) {
    int closed = 0, open = 0;
    for (int seed = 1; seed <= 200 && !(closed && open); seed++) {
        engine_message m1[] = {user_("hello there")};
        engine_request r1 = mkreq(m1, 1);
        r1.enable_thinking = 1;
        r1.max_tokens = 12;
        r1.set = ENG_SET_SEED | ENG_SET_TEMPERATURE;
        r1.seed = seed;
        r1.temperature = 1.0;
        turnres t;
        run_turn(c->e, &r1, &t);
        CHECK(t.start_rc == 0 && t.last == ENG_DONE, "turn: start %d: %s", t.start_rc, t.err);
        int has_close = 0;
        for (int64_t i = t.prompt_prompt; i < t.n_slot; i++) has_close |= t.slot[i] == SV_THINK_END;
        if ((has_close && closed) || (!has_close && open)) { free(t.slot); continue; }
        char reasoning[4096], content[4096];
        snprintf(reasoning, sizeof reasoning, "%s", t.reasoning);
        snprintf(content, sizeof content, "%s", t.content);
        engine_message m2[] = {user_("hello there"), asst_(content, reasoning), user_("and then?")};
        engine_request r2 = mkreq(m2, 3);
        r2.enable_thinking = 1;
        tokres second;
        CHECK(!tokenize(c->e, &r2, 100, &second) && second.ok);
        int64_t d = 0;
        while (d < t.n_slot && d < second.n && t.slot[d] == second.p[d]) d++;
        if (has_close) {
            CHECK(d == t.n_slot, "7(b) with thinking on, closed: the re-render differs at token %lld of %lld", (long long)d, (long long)t.n_slot);
            closed = 1;
            fprintf(stderr, "7(b) thinking on, the model closed its thinking: the re-render equals the slot (%lld tokens)\n", (long long)t.n_slot);
        } else {
            CHECK(d == t.prompt_prompt + t.completion, "7(b) with thinking on, never closed: diverges at token %lld, expected %lld (the inserted closing tag)", (long long)d, (long long)(t.prompt_prompt + t.completion));
            CHECK(second.p[d] == SV_THINK_END, "the first differing token is not the closing tag");
            open = 1;
            fprintf(stderr, "7(b) thinking on, no closing tag generated: the re-render diverges at token %lld (prompt %lld + %lld generated), where the template writes the closing tag\n", (long long)d,
                    (long long)t.prompt_prompt, (long long)t.completion);
        }
        free(t.slot);
        free(second.p);
    }
    CHECK(closed && open, "the seeds gave %s", closed ? "no answer without a closing tag" : "no answer that closes its thinking");
    return 0;
}
#endif

// rule 7: a request that extends an earlier one has the earlier tokens as a prefix, and the engine's own answer re-renders as the tokens it fed
static int t_extension(ctx *c) {
    engine_message m1[] = {user_("hello there")};
    engine_request r1 = mkreq(m1, 1);
    r1.enable_thinking = 0;
    r1.max_tokens = 6;
    turnres t;
    run_turn(c->e, &r1, &t);
    CHECK(t.start_rc == 0 && t.last == ENG_DONE, "turn 1: start %d last %d: %s", t.start_rc, (int)t.last, t.err);
    CHECK(t.n_slot > 0 && t.slot, "the slot is not reported");
    char answer[4096];
    snprintf(answer, sizeof answer, "%s", t.content);
    engine_message m2[] = {user_("hello there"), asst_(answer, NULL), user_("and then?")};
    engine_request r2 = mkreq(m2, 3);
    r2.enable_thinking = 0;
    tokres first, second;
    CHECK(!tokenize(c->e, &r1, 50, &first) && !tokenize(c->e, &r2, 51, &second) && first.ok && second.ok);
    // (a) the first prompt is a prefix of the second
    CHECK(second.n > first.n && !memcmp(second.p, first.p, (size_t)first.n * sizeof *first.p), "7(a): the first prompt is not a prefix of the extension");
#ifdef UNDER_REAL
    // (b) the slot (prompt, the answer's tokens, the template's end of the turn) is a prefix of the second prompt: the re-render of the engine's own answer is what it fed
    int64_t d = 0;
    while (d < t.n_slot && d < second.n && t.slot[d] == second.p[d]) d++;
    CHECK(d == t.n_slot, "7(b): the re-render of the engine's own answer differs at token %lld of %lld (slot %lld tokens, next prompt %lld)", (long long)d, (long long)t.n_slot, (long long)t.n_slot, (long long)second.n);
#endif
    free(t.slot); free(first.p); free(second.p);
    return 0;
}

#ifdef UNDER_REAL
// real only: a turn that is slow, and tokenizations that are answered meanwhile, on a pool
static int t_tokenize_while_turn(ctx *c) {
    engine_message m[] = {user_("hello there, how do you do this fine day, my good friend of the past?")};
    engine_request turn = mkreq(m, 1);
    turn.enable_thinking = 0;
    turn.max_tokens = 4;
    tokres t;
    CHECK(!tokenize(c->e, &turn, 60, &t) && t.ok);
    engine_request st = turn;
    st.tokens = t.p;
    st.n_tokens = (size_t)t.n;
    st.resume = ENG_RESUME_FRESH;
    // requests to tokenize while it runs: different lengths, so a shared scratch buffer of the BPE would show
    enum { N = 24 };
    static engine_message msgs[N][1];
    static char texts[N][4096];
    engine_request reqs[N];
    tokres quiet[N];
    for (int i = 0; i < N; i++) {
        size_t o = 0;
        for (int k = 0; k < 3 + i * 4 && o < sizeof texts[i] - 64; k++) o += (size_t)snprintf(texts[i] + o, sizeof texts[i] - o, "the %d thing in %d other ways, ", k * 7 + i, i);
        msgs[i][0] = user_(texts[i]);
        reqs[i] = mkreq(msgs[i], 1);
        reqs[i].enable_thinking = i % 2;
        CHECK(!tokenize(c->e, &reqs[i], 100 + (uint64_t)i, &quiet[i]) && quiet[i].ok);
    }
    engine_real_info before;
    engine_real_info_get(c->e, &before);
    CHECK(!engine_start(c->e, &st), "start");
    int done = 0, got = 0;
    int64_t seen_before_done = 0;
    engine_event ev;
    // wait for the prompt event, then ask for all of them at once
    do next(c->e, &ev);
    while (ev.type != ENG_PROMPT && ev.type != ENG_DONE && ev.type != ENG_ERROR);
    CHECK(ev.type == ENG_PROMPT, "no ENG_PROMPT");
    for (int i = 0; i < N; i++) CHECK(!engine_tokenize(c->e, &reqs[i], 200 + (uint64_t)i), "tokenize refused");
    tokres got_t[N];
    memset(got_t, 0, sizeof got_t);
    while (got < N || !done) {
        next(c->e, &ev);
        if (ev.type == ENG_TOKENS && ev.count_id >= 200 && ev.count_id < 200 + N) {
            const int i = (int)(ev.count_id - 200);
            got_t[i].n = ev.n_tokens;
            got_t[i].p = dupt(ev.tokens, ev.n_tokens);
            got_t[i].ok = 1;
            snprintf(got_t[i].key, sizeof got_t[i].key, "%s", ev.state_key);
            got++;
            if (!done) seen_before_done++;
        } else if (ev.type == ENG_DONE || ev.type == ENG_ERROR) done = 1;
    }
    CHECK(seen_before_done == N, "only %lld of %d tokenizations were answered while the turn ran", (long long)seen_before_done, N);
    for (int i = 0; i < N; i++) CHECK(same(&got_t[i], &quiet[i]) && !strcmp(got_t[i].key, quiet[i].key), "request %d: other tokens while the turn runs", i);
    engine_real_info after;
    engine_real_info_get(c->e, &after);
    CHECK(after.on_worker == 0 && after.on_caller == 0, "tokenizations ran on the worker (%lld) or the caller (%lld)", (long long)after.on_worker, (long long)after.on_caller);
    CHECK(after.pool_threads_seen >= 2 && after.jobs - before.jobs >= N, "the pool: %d threads, %lld jobs", after.pool_threads_seen, (long long)(after.jobs - before.jobs));
    free(t.p);
    for (int i = 0; i < N; i++) { free(quiet[i].p); free(got_t[i].p); }
    return 0;
}
#endif

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_engine_contract WORKDIR\n"); return 2; }
    const char *work = argv[1];
    mkdir(work, 0777);
#ifdef UNDER_REAL
    for (int split = 0; split < 2; split++) {
        char path[600];
        static char err[512];
        if (split) {
            q4write(work, "synth_q4", &(q4opts){.vocab_text = 1}, path, NULL);
        } else {
            snprintf(path, sizeof path, "%s/synth_q4_single.gguf", work);
            cfg k = {.n_layer = 4, .n_expert = 6, .n_used = 3, .H = 8, .HK = 2, .Dh = 32, .salt = 5, .D = 64, .F = 32, .Fs = 32, .vocab_text = 1};
            write_model(path, &k);
            free_ref(&k);
        }
        engine_real_options o = {.tokenize_threads = 2, .test_ascii_only = 1, .test_delay_ms = 0};
        o.open = (engine_open_opts){.model = path, .no_config = 1, .n_ctx = 1024, .n_ubatch = 16, .n_threads = 2, .gpu = 0, .given = 1u << PK_CACHE_MIB, .flag = {[PK_CACHE_MIB] = 64}};
        engine *e = engine_real_create(&o, err, sizeof err);
        if (!e) { printf("FAIL: engine_real_create: %s\n", err); return 1; }
        ctx c = {.e = e, .q4 = 1, .real = 1};
        label = split ? "real qwen4exp" : "real qwen4exp (single-file)";
        c.label = label;
        RUN(t_tokens_count_key, &c);
        RUN(t_flips, &c);
        RUN(t_key_rules, &c);
        RUN(t_trim_kind, &c);
        RUN(t_tools_render, &c);
        RUN(t_reasoning_render, &c);
        RUN(t_extension, &c);
        RUN(t_back_to_back, &c);
        RUN(t_system_messages, &c);
        RUN(t_extension_thinking, &c);
        if (t_profile_key(&c, path, work)) printf("in t_profile_key (%s)\n", label);
        engine_destroy(e);
        o.test_delay_ms = 120;
        e = engine_real_create(&o, err, sizeof err);
        if (!e) { printf("FAIL: engine_real_create (slow): %s\n", err); return 1; }
        c.e = e;
        label = split ? "real qwen4exp, slow turn" : "real qwen4exp (single-file), slow turn";
        RUN(t_tokenize_while_turn, &c);
        engine_destroy(e);
    }
#else
    engine_stub_options so = {0};
    engine *e = engine_stub_create(&so);
    ctx c = {.e = e, .q4 = 0, .real = 0};
    label = "stand-in";
    RUN(t_tokens_count_key, &c);
    RUN(t_flips, &c);
    RUN(t_key_rules, &c);
    RUN(t_extension, &c);
    RUN(t_back_to_back, &c);
    engine_destroy(e);
#endif
    printf(failed ? "FAILED\n" : "ok\n");
    return failed ? 1 : 0;
}
