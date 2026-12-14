// The decision of prefix reuse (src/server/prefix.c): a table of records and requests, with no engine and no HTTP.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "prefix.h"

#define CHECK(x) \
    do { \
        if (!(x)) { \
            printf("FAIL line %d: %s\n", __LINE__, #x); \
            return 1; \
        } \
    } while (0)

// a record of tokens 1..n (the report of the last turn), under key "k", with the given points
static int make_slot(prefix_slot *s, int n, const size_t *points, size_t n_points, const char *adapters, int thinking, const char *effort) {
    engine_token t[256];
    for (int i = 0; i < n; i++) t[i] = i + 1;
    prefix_query q = {.key = "k", .adapters = adapters, .enable_thinking = thinking, .effort = effort, .tokens = t, .n = 1};
    return prefix_record(s, &q, n, t, points, n_points);
}

// a request of tokens that equal the record's up to `same` and differ after, `n` long
static prefix_query request(engine_token *buf, int same, int n, const char *key, const char *adapters, int thinking, const char *effort) {
    for (int i = 0; i < n; i++) buf[i] = i < same ? i + 1 : 1000 + i;
    return (prefix_query){.key = key, .adapters = adapters, .enable_thinking = thinking, .effort = effort, .tokens = buf, .n = (size_t)n};
}

#define PLAN(mode_, keep_) (plan.mode == (mode_) && plan.keep == (size_t)(keep_))

static int test_misses(void) {
    engine_token buf[256];
    prefix_slot s = {0};
    // no record
    prefix_query q = request(buf, 10, 20, "k", NULL, -1, NULL);
    prefix_plan plan = prefix_decide(&s, &q, ENG_TRIM_ANY);
    CHECK(PLAN(ENG_RESUME_FRESH, 0));
    CHECK(!make_slot(&s, 30, NULL, 0, NULL, -1, NULL));
    // another key: a miss, whatever the tokens say
    q = request(buf, 30, 40, "other", NULL, -1, NULL);
    plan = prefix_decide(&s, &q, ENG_TRIM_ANY);
    CHECK(PLAN(ENG_RESUME_FRESH, 0));
    // another adapter set (NULL and "" are the same set)
    q = request(buf, 30, 40, "k", "alpha", -1, NULL);
    plan = prefix_decide(&s, &q, ENG_TRIM_ANY);
    CHECK(PLAN(ENG_RESUME_FRESH, 0));
    q = request(buf, 30, 40, "k", "", -1, NULL);
    plan = prefix_decide(&s, &q, ENG_TRIM_ANY);
    CHECK(PLAN(ENG_RESUME_EXTEND, 30));
    // another thinking setting, or effort
    q = request(buf, 30, 40, "k", NULL, 0, NULL);
    plan = prefix_decide(&s, &q, ENG_TRIM_ANY);
    CHECK(PLAN(ENG_RESUME_FRESH, 0));
    q = request(buf, 30, 40, "k", NULL, -1, "low");
    plan = prefix_decide(&s, &q, ENG_TRIM_ANY);
    CHECK(PLAN(ENG_RESUME_FRESH, 0));
    // the same, with the record made under an adapter set and a thinking setting
    prefix_clear(&s);
    CHECK(!make_slot(&s, 30, NULL, 0, "alpha", 1, "high"));
    q = request(buf, 30, 40, "k", "alpha", 1, "high");
    plan = prefix_decide(&s, &q, ENG_TRIM_ANY);
    CHECK(PLAN(ENG_RESUME_EXTEND, 30));
    q = request(buf, 30, 40, "k", "alpha", 1, NULL);
    plan = prefix_decide(&s, &q, ENG_TRIM_ANY);
    CHECK(PLAN(ENG_RESUME_FRESH, 0));
    q = request(buf, 30, 40, "k", NULL, 1, "high");
    plan = prefix_decide(&s, &q, ENG_TRIM_ANY);
    CHECK(PLAN(ENG_RESUME_FRESH, 0));
    prefix_clear(&s);
    return 0;
}

static int test_modes(void) {
    engine_token buf[256];
    prefix_slot s = {0};
    const size_t points[] = {3, 10, 20, 29};
    CHECK(!make_slot(&s, 30, points, 4, NULL, -1, NULL));
    prefix_query q;
    prefix_plan plan;
    static const engine_trim trims[] = {ENG_TRIM_NONE, ENG_TRIM_ANY, ENG_TRIM_POINTS};
    for (int t = 0; t < 3; t++) {
        engine_trim trim = trims[t];
        // the request extends the whole slot: EXTEND, whatever the capability
        q = request(buf, 30, 50, "k", NULL, -1, NULL);
        plan = prefix_decide(&s, &q, trim);
        CHECK(PLAN(ENG_RESUME_EXTEND, 30));
        // it extends it by exactly one token: still EXTEND (one token is processed)
        q = request(buf, 30, 31, "k", NULL, -1, NULL);
        plan = prefix_decide(&s, &q, trim);
        CHECK(PLAN(ENG_RESUME_EXTEND, 30));
        // it diverges at 25 and is longer: the capability decides
        q = request(buf, 25, 50, "k", NULL, -1, NULL);
        plan = prefix_decide(&s, &q, trim);
        CHECK(trim == ENG_TRIM_ANY ? PLAN(ENG_RESUME_TRUNCATE, 25) : trim == ENG_TRIM_POINTS ? PLAN(ENG_RESUME_RESTORE, 20) : PLAN(ENG_RESUME_FRESH, 0));
        // it diverges at a point: that point is a prefix of it (the point is a boundary, c == point)
        q = request(buf, 20, 50, "k", NULL, -1, NULL);
        plan = prefix_decide(&s, &q, trim);
        CHECK(trim == ENG_TRIM_ANY ? PLAN(ENG_RESUME_TRUNCATE, 20) : trim == ENG_TRIM_POINTS ? PLAN(ENG_RESUME_RESTORE, 20) : PLAN(ENG_RESUME_FRESH, 0));
        // an identical prompt (the record is longer than the prompt): c = n - 1
        q = request(buf, 29, 29, "k", NULL, -1, NULL);
        plan = prefix_decide(&s, &q, trim);
        CHECK(trim == ENG_TRIM_ANY ? PLAN(ENG_RESUME_TRUNCATE, 28) : trim == ENG_TRIM_POINTS ? PLAN(ENG_RESUME_RESTORE, 20) : PLAN(ENG_RESUME_FRESH, 0));
        // the prompt equals the first 29 tokens of the record, and the record has a point at 29: that is c = n - 1 = 28 < 29: not 29
        q = request(buf, 30, 30, "k", NULL, -1, NULL);
        plan = prefix_decide(&s, &q, trim);
        CHECK(trim == ENG_TRIM_ANY ? PLAN(ENG_RESUME_TRUNCATE, 29) : trim == ENG_TRIM_POINTS ? PLAN(ENG_RESUME_RESTORE, 29) : PLAN(ENG_RESUME_FRESH, 0));
        // diverges at 2, below every point: POINTS and NONE start over; ANY cuts at 2
        q = request(buf, 2, 50, "k", NULL, -1, NULL);
        plan = prefix_decide(&s, &q, trim);
        CHECK(trim == ENG_TRIM_ANY ? PLAN(ENG_RESUME_TRUNCATE, 2) : PLAN(ENG_RESUME_FRESH, 0));
        // diverges at the first token: nothing is shared
        q = request(buf, 0, 50, "k", NULL, -1, NULL);
        plan = prefix_decide(&s, &q, trim);
        CHECK(PLAN(ENG_RESUME_FRESH, 0));
    }
    // a point is never above c: with c = 12 the point is 10, not 20
    q = request(buf, 12, 50, "k", NULL, -1, NULL);
    plan = prefix_decide(&s, &q, ENG_TRIM_POINTS);
    CHECK(PLAN(ENG_RESUME_RESTORE, 10));
    // keep is always below n: a prompt of one token that the record shares has c = 0
    q = request(buf, 1, 1, "k", NULL, -1, NULL);
    plan = prefix_decide(&s, &q, ENG_TRIM_ANY);
    CHECK(PLAN(ENG_RESUME_FRESH, 0));
    // an empty record (a known, empty state) is a miss
    prefix_clear(&s);
    CHECK(!make_slot(&s, 0, NULL, 0, NULL, -1, NULL));
    q = request(buf, 0, 5, "k", NULL, -1, NULL);
    plan = prefix_decide(&s, &q, ENG_TRIM_ANY);
    CHECK(PLAN(ENG_RESUME_FRESH, 0));
    prefix_clear(&s);
    return 0;
}

static int test_record(void) {
    engine_token t[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const size_t points[] = {2, 5};
    prefix_slot s = {0};
    prefix_query q = {.key = "key", .adapters = "ad", .enable_thinking = 1, .effort = "low", .tokens = t, .n = 3};
    // the record is the engine's report, copied
    CHECK(!prefix_record(&s, &q, 8, t, points, 2));
    CHECK(s.valid && s.n == 8 && s.n_points == 2 && s.points[1] == 5 && s.tokens != t && s.tokens[7] == 8);
    CHECK(!strcmp(s.key, "key") && !strcmp(s.adapters, "ad") && !strcmp(s.effort, "low") && s.enable_thinking == 1);
    t[0] = 99;
    CHECK(s.tokens[0] == 1);  // a copy
    // a new report replaces it (also what a cancelled or failed turn reports)
    engine_token u[3] = {7, 8, 9};
    prefix_query q2 = {.key = "key2", .adapters = NULL, .enable_thinking = -1, .effort = NULL, .tokens = u, .n = 1};
    CHECK(!prefix_record(&s, &q2, 3, u, NULL, 0));
    CHECK(s.valid && s.n == 3 && s.n_points == 0 && !strcmp(s.key, "key2") && s.tokens[0] == 7 && !s.adapters && !s.effort);
    // -1: the state is unknown or was cleared: no record
    CHECK(!prefix_record(&s, &q2, -1, NULL, NULL, 0));
    CHECK(!s.valid && s.n == 0);
    prefix_query q3 = {.key = "k", .tokens = u, .n = 2};
    prefix_plan plan = prefix_decide(&s, &q3, ENG_TRIM_ANY);
    CHECK(plan.mode == ENG_RESUME_FRESH && plan.keep == 0);
    // 0 tokens is a known, empty state (and a NULL pointer)
    CHECK(!prefix_record(&s, &q2, 0, NULL, NULL, 0));
    CHECK(s.valid && s.n == 0);
    prefix_clear(&s);
    CHECK(!s.valid && !s.key && !s.tokens);
    return 0;
}

// after an error: exact only for a record of the same state, else cleared
static int test_record_error(void) {
    engine_token t[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const size_t points[] = {2, 5};
    prefix_slot s = {0};
    prefix_query same = {.key = "k", .adapters = "ad", .enable_thinking = 1, .effort = "low", .tokens = t, .n = 3};
    CHECK(!prefix_record(&s, &same, 8, t, points, 2));
    // the same state: the report is recorded as it is (also a shorter one: the consistent state of a failed prompt)
    CHECK(!prefix_record_error(&s, &same, 4, t, points, 1));
    CHECK(s.valid && s.n == 4 && s.n_points == 1 && !strcmp(s.key, "k"));
    // each part that differs clears the record, instead of keeping it under the old state or recording it under the new one
    prefix_query other[4];
    for (int i = 0; i < 4; i++) other[i] = same;
    other[0].key = "k2";
    other[1].adapters = "ad2";
    other[2].enable_thinking = 0;
    other[3].effort = "high";
    for (int i = 0; i < 4; i++) {
        CHECK(!prefix_record(&s, &same, 8, t, points, 2));
        CHECK(!prefix_record_error(&s, &other[i], 8, t, points, 2));
        CHECK(!s.valid && s.n == 0 && !s.key && !s.tokens);
        prefix_query q = other[i];
        prefix_plan plan = prefix_decide(&s, &q, ENG_TRIM_ANY);
        CHECK(plan.mode == ENG_RESUME_FRESH);
    }
    // no record: the state is unknown to the core, it records none
    CHECK(!prefix_record_error(&s, &same, 8, t, points, 2));
    CHECK(!s.valid);
    // an unknown state is cleared as always
    CHECK(!prefix_record(&s, &same, 8, t, points, 2));
    CHECK(!prefix_record_error(&s, &same, -1, NULL, NULL, 0));
    CHECK(!s.valid);
    prefix_clear(&s);
    return 0;
}

int main(void) {
    if (test_misses() || test_modes() || test_record() || test_record_error()) return 1;
    printf("ok\n");
    return 0;
}
