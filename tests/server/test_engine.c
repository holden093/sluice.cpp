// engine.h's rules for counts, on the stand-in engine: a count is answered while a turn runs, and a count that has not
// been taken does not hold up the next turn.
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "engine_stub.h"

static void next(engine *e, engine_event *ev) {
    while (!engine_next(e, ev)) {
        struct pollfd p = {.fd = engine_fd(e), .events = POLLIN};
        if (poll(&p, 1, 5000) != 1) {
            printf("FAIL: no event\n");
            exit(1);
        }
    }
}

#define CHECK(x) \
    do { \
        if (!(x)) { \
            printf("FAIL line %d: %s\n", __LINE__, #x); \
            return 1; \
        } \
    } while (0)

// a turn needs its tokens: the engine tokenizes the request, and r then carries them (FRESH, keep nothing)
static int prepare(engine *e, engine_request *r, engine_token *buf, size_t cap, uint64_t id) {
    engine_event ev;
    if (engine_tokenize(e, r, id)) return 1;
    do next(e, &ev);
    while (ev.type != ENG_TOKENS || ev.count_id != id);
    if (ev.n_tokens <= 0 || (size_t)ev.n_tokens > cap) return 1;
    memcpy(buf, ev.tokens, (size_t)ev.n_tokens * sizeof *buf);
    r->tokens = buf;
    r->n_tokens = (size_t)ev.n_tokens;
    r->resume = ENG_RESUME_FRESH;
    r->keep = 0;
    return 0;
}

int main(void) {
    engine_stub_options opt = {0};
    engine *e = engine_stub_create(&opt);
    CHECK(e);
    engine_message forever = {.role = "user", .content = "stub:forever"}, hi = {.role = "user", .content = "hi"};
    engine_message slow = {.role = "user", .content = "stub:slow_count=100"};
    engine_request turn = {.messages = &forever, .n_messages = 1}, quick = {.messages = &hi, .n_messages = 1};
    engine_request late = {.messages = &slow, .n_messages = 1};
    engine_event ev;
    engine_token turn_tokens[128], quick_tokens[128];
    CHECK(!prepare(e, &turn, turn_tokens, 128, 1) && !prepare(e, &quick, quick_tokens, 128, 2));

    // answered while the turn runs
    CHECK(!engine_start(e, &turn));
    CHECK(!engine_count(e, &quick, 7));
    do next(e, &ev);
    while (ev.type == ENG_PROMPT || ev.type == ENG_CONTENT);
    CHECK(ev.type == ENG_COUNT && ev.count_id == 7 && ev.prompt_tokens == 6);  // BOS, user, 'h', 'i', end, the answer's role: the stand-in's own tokens
    engine_cancel(e);
    do next(e, &ev);
    while (ev.type != ENG_DONE);

    // the count's event lies behind the turn's end, not yet taken, when the next turn starts
    CHECK(!engine_count(e, &late, 8));
    CHECK(!engine_start(e, &quick));
    usleep(300000);
    CHECK(engine_start(e, &quick));  // the end has not been taken
    do next(e, &ev);
    while (ev.type != ENG_DONE);
    CHECK(!engine_start(e, &quick));
    int counted = 0, ended = 0;
    while (!counted || !ended) {
        next(e, &ev);
        counted |= ev.type == ENG_COUNT && ev.count_id == 8;
        ended |= ev.type == ENG_DONE;
    }

    // destroyed with counts still waiting
    CHECK(!engine_count(e, &late, 9) && !engine_count(e, &late, 10));
    engine_destroy(e);
    printf("ok\n");
    return 0;
}
