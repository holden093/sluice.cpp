// The depth of the draft loop (src/draft_ctl.c), no model: synthetic verify times T(n), head time H and acceptance are fed to it and the depth it picks is checked against what the
// cost model says (docs/dev/model.md, "The draft loop"): deep when T(n) is flat and drafts are right, none when T(n) grows steeply or drafts are wrong, a plain round every 64 forwards,
// a probe at depth 1 after 32 rounds without drafting, depth 1 and no deeper for a single likely draft, the upper bound respected, and the running acceptance: an over-confident head (it says
// 0.9, drafts are accepted 5% of the time) is stopped, an under-confident one (it says 0.3, drafts are always accepted) is corrected upward. The mutants of tests/draft_mutants.sh that make
// the acceptance estimate a constant must fail this file.
#include "../src/draft_ctl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int checks, failures;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); failures++; } } while (0)

typedef double (*tfun)(int rows);
static double t_flat(int rows) { (void)rows; return 1e-3; }
static double t_steep(int rows) { return 1e-3 * rows; }
static double t_mild(int rows) { return 1e-3 * (1.0 + 0.3 * (rows - 1)); } // a MoE batch: each extra row costs 30% of a token
static const double H = 0.1e-3;

// One round as the loops run it: the cap, the drafts one by one (every draft has probability p and is accepted with probability `acc`, a deterministic pattern), the verify time.
static int round_cap(draft_ctl *c, tfun T, float p, double acc, int *plain_out, int *cap_out) {
    static unsigned long seq;
    const int cap = draft_ctl_begin(c);
    if (cap_out) *cap_out = cap;
    int n = 0, accepted = 0, stop = 0;
    while (n < cap && !stop) {
        draft_ctl_head_time(c, H);
        const int r = draft_ctl_step(c, n + 1, p);
        if (r == DRAFT_DROP) break;
        n++;
        if (r == DRAFT_KEEP_STOP) stop = 1;
    }
    int alive = 1;
    for (int i = 0; i < n; i++) {
        seq = seq * 6364136223846793005ul + 1442695040888963407ul;
        alive = alive && ((double)((seq >> 33) & 0xffff) / 65536.0 < acc);
        accepted += alive;
    }
    draft_ctl_head_time(c, H); // the catch-up
    draft_ctl_end(c, n, accepted, T(n + 1));
    if (plain_out) *plain_out = cap == 0;
    return n;
}
static int round_(draft_ctl *c, tfun T, float p, double acc, int *plain_out) { return round_cap(c, T, p, acc, plain_out, NULL); }

// A round of a head whose first draft and deeper drafts differ: the head reports p1 for the first and p2 for the others, the first is accepted with probability a1 and each later one (given the
// earlier ones) with a2; T(rows) = 1 ms (1 + slope (rows - 1)). Own generator, restarted by the caller (seq = 1) so that a case does not depend on the cases before it.
static unsigned long pos_seq;
static int round_pos(draft_ctl *c, double slope, float p1, float p2, double a1, double a2, int *cap_out) {
    const int cap = draft_ctl_begin(c);
    *cap_out = cap;
    int n = 0, accepted = 0, stop = 0, alive = 1;
    while (n < cap && !stop) {
        draft_ctl_head_time(c, H);
        const int r = draft_ctl_step(c, n + 1, n == 0 ? p1 : p2);
        if (r == DRAFT_DROP) break;
        n++;
        if (r == DRAFT_KEEP_STOP) stop = 1;
    }
    for (int i = 0; i < n; i++) {
        pos_seq = pos_seq * 6364136223846793005ul + 1442695040888963407ul;
        alive = alive && ((double)((pos_seq >> 33) & 0xffff) / 65536.0 < (i == 0 ? a1 : a2));
        accepted += alive;
    }
    draft_ctl_head_time(c, H);
    draft_ctl_end(c, n, accepted, 1e-3 * (1.0 + slope * n));
    return n;
}

int main(void) {
    char buf[2048];
    // 1. flat T(n), drafts nearly always right: deep (the bound, 4)
    {
        draft_ctl *c = draft_ctl_new(4, 1);
        int depth = 0, plain;
        for (int i = 0; i < 40; i++) depth = round_(c, t_flat, 0.95f, 0.95, &plain);
        CHECK(depth == 4, "flat T and right drafts: depth %d, expected 4 (the bound)", depth);
        CHECK(fabs(draft_ctl_T(c, 5) - 1e-3) < 1e-9, "T(5) %.3g", draft_ctl_T(c, 5));
        draft_ctl_format(c, buf, sizeof buf);
        CHECK(strstr(buf, "T(") != NULL, "the stats text has the T(n) table: '%s'", buf);
        draft_ctl_free(c);
    }
    // 2. the bound is respected for any depth wanted
    {
        draft_ctl *c = draft_ctl_new(2, 1);
        int depth = 0, plain;
        for (int i = 0; i < 40; i++) depth = round_(c, t_flat, 0.95f, 0.95, &plain);
        CHECK(depth == 2, "bound 2: depth %d", depth);
        draft_ctl_free(c);
    }
    // 3. steep T(n) (every row costs a full token) and wrong drafts: nothing is drafted but the probes and the forced plain rounds
    {
        draft_ctl *c = draft_ctl_new(4, 1);
        int drafted_rounds = 0, plain;
        for (int i = 0; i < 400; i++) {
            const int d = round_(c, t_steep, 0.3f, 0.02, &plain);
            if (i >= 100 && d > 0) drafted_rounds++;
        }
        // 300 rounds: a probe of depth 1 after every 32 rounds without drafting, at most 10
        CHECK(drafted_rounds >= 1 && drafted_rounds <= 12, "wrong drafts and steep T: %d drafting rounds of 300 (expected the probes only: 1 to 12)", drafted_rounds);
        draft_ctl_free(c);
    }
    // 4. a plain round every 64 forwards, even when drafting pays
    {
        draft_ctl *c = draft_ctl_new(4, 1);
        int plain, n_plain = 0, first = -1, second = -1;
        for (int i = 0; i < 200; i++) {
            round_(c, t_flat, 0.95f, 0.95, &plain);
            if (plain) { n_plain++; if (first < 0) first = i; else if (second < 0) second = i; }
        }
        CHECK(first == 0, "the first round is plain (T(1) is not measured yet): round %d", first);
        CHECK(second == 1 + DRAFT_CTL_PLAIN_EVERY, "the next plain round comes after %d forwards: round %d", DRAFT_CTL_PLAIN_EVERY, second);
        CHECK(n_plain == 4, "plain rounds in 200: %d, expected 4 (0, 65, 130, 195)", n_plain);
        draft_ctl_free(c);
    }
    // 5. a draft that is very unlikely is dropped (T flat: the extra row is free, but the head step is not)
    {
        draft_ctl *c = draft_ctl_new(4, 1);
        int plain;
        for (int i = 0; i < 30; i++) round_(c, t_flat, 0.9f, 0.9, &plain);
        const int cap = draft_ctl_begin(c);
        CHECK(cap > 0, "drafting pays here (flat T, right drafts): cap %d", cap);
        CHECK(draft_ctl_step(c, 1, 0.0f) == DRAFT_DROP, "a draft of probability 0 is dropped");
        draft_ctl_free(c);
    }
    // 6. fixed depth (cost model off): always the bound, every draft kept
    {
        draft_ctl *c = draft_ctl_new(3, 0);
        CHECK(draft_ctl_begin(c) == 3, "fixed: cap");
        CHECK(draft_ctl_step(c, 1, 0.0f) == DRAFT_GO_ON && draft_ctl_step(c, 2, 0.0f) == DRAFT_GO_ON, "fixed: every draft kept");
        draft_ctl_free(c);
    }
    // 7. extrapolation of T(n): only T(1) and T(2) measured, T(4) follows the line through them
    {
        draft_ctl *c = draft_ctl_new(4, 1);
        draft_ctl_begin(c); draft_ctl_end(c, 0, 0, 1e-3);
        draft_ctl_begin(c); draft_ctl_end(c, 1, 0, 1.5e-3);
        CHECK(fabs(draft_ctl_T(c, 3) - 2e-3) < 1e-9, "T(3) from the line through T(1) and T(2): %.4g", draft_ctl_T(c, 3));
        CHECK(draft_ctl_samples(c, 1) == 1 && draft_ctl_samples(c, 2) == 1 && draft_ctl_samples(c, 4) == 0, "sample counts");
        draft_ctl_free(c);
    }
    // 8. a stale T(1): measured once in a slow moment (a cold first round), refreshed only by a plain round, which is rare while drafts keep being tried; T(2) is fresh and lower. T(1) is
    // read as the least of the larger sizes, so a head whose drafts are never right (probability 0.01 of being accepted) is not kept at depth 1 by it (Q4.9f-b: on the tiny model's
    // random head 181 of 198 rounds drafted at 0% acceptance before this)
    {
        draft_ctl *c = draft_ctl_new(4, 1);
        draft_ctl_begin(c); draft_ctl_head_time(c, 0.9e-3); draft_ctl_end(c, 0, 0, 10.5e-3);
        for (int i = 0; i < 60; i++) { // rounds of depth 1 whatever the gate says: only T(2) is measured
            draft_ctl_begin(c);
            draft_ctl_head_time(c, 0.9e-3);
            draft_ctl_step(c, 1, 0.01f);
            draft_ctl_head_time(c, 0.9e-3);
            draft_ctl_end(c, 1, 0, 8.9e-3);
        }
        CHECK(draft_ctl_T(c, 1) <= draft_ctl_T(c, 2) + 1e-12, "T is not decreasing in the rows: T(1) %.4g T(2) %.4g", draft_ctl_T(c, 1), draft_ctl_T(c, 2));
        draft_ctl_begin(c);
        CHECK(draft_ctl_step(c, 1, 0.01f) == DRAFT_DROP, "a draft of probability 0.01 is dropped although the stored T(1) is higher than T(2)");
        draft_ctl_free(c);
    }
    // 9. an over-confident head: it reports 0.9 for every draft, the verify accepts 5% of them. Flat T: the first rounds draft (the head's word and the optimistic prior), then the running
    // acceptance (accepted drafts over predicted probability, and the mean acceptance of drafts reached) must stop the drafting: the head is not even stepped (a cap of 0) but for the probes
    // and the forced plain rounds. With the acceptance estimate a constant, the head keeps drafting at depth 4 (or steps and is dropped every round).
    {
        draft_ctl *c = draft_ctl_new(4, 1);
        int drafted = 0, head_steps = 0, plain, cap;
        for (int i = 0; i < 400; i++) {
            const int d = round_cap(c, t_flat, 0.9f, 0.05, &plain, &cap);
            if (i >= 100 && d > 0) drafted++;
            if (i >= 100 && cap > 0) head_steps++;
        }
        CHECK(drafted <= 40, "over-confident head (0.9, accepted 5%%): %d drafting rounds of 300 (the probes and little else: at most 40; a constant estimate drafts in all 300)", drafted);
        CHECK(head_steps <= 60, "over-confident head: the head stepped in %d rounds of 300 (a cap of 0 for most: at most 60; a constant estimate steps in all 300)", head_steps);
        draft_ctl_free(c);
    }
    // 10. an under-confident head: it reports 0.3, every draft is accepted. T grows 30% of a token a row: a draft of probability 0.3 does not pay, one of 0.95 does. The first probe is accepted, and
    // from then on the acceptance estimate (accepted over predicted: about 3) lifts the head's 0.3 above the line: the depth rises to 3 or 4. With the estimate a constant the head's own 0.3
    // never pays and only the probes draft.
    {
        draft_ctl *c = draft_ctl_new(4, 1);
        int drafted = 0, deep = 0, plain;
        for (int i = 0; i < 300; i++) {
            const int d = round_(c, t_mild, 0.3f, 1.0, &plain);
            if (i >= 100 && d > 0) drafted++;
            if (i >= 100 && d >= 3) deep++;
        }
        CHECK(drafted >= 120, "under-confident head (0.3, always accepted): %d drafting rounds of 200 (corrected upward: at least 120; a constant estimate drafts only in the probes, about 6)", drafted);
        CHECK(deep >= 60, "under-confident head: %d rounds of depth 3 or more of 200 (at least 60)", deep);
        draft_ctl_free(c);
    }
    // 11. the mean acceptance of the drafts reached (the prior of the first rounds, then what the verify says) gates the round before any head step. Two heads whose positions differ; the
    // counts are those of this deterministic run (a constant 0.8 in place of the estimate gives 66 and 107: the prior then holds back drafting that the measured acceptance says pays)
    {
        draft_ctl *c = draft_ctl_new(4, 1);
        int drafted = 0, cap;
        pos_seq = 1;
        for (int i = 0; i < 400; i++) { const int d = round_pos(c, 0.6, 0.9f, 0.2f, 0.7, 0.0, &cap); if (i >= 100 && d > 0) drafted++; }
        CHECK(drafted >= 100, "first draft reported 0.9 and accepted 70%%, later ones never, T +60%% a row: %d drafting rounds of 300 (expected 132)", drafted);
        draft_ctl_free(c);
        c = draft_ctl_new(4, 1);
        drafted = 0;
        pos_seq = 1;
        for (int i = 0; i < 400; i++) { const int d = round_pos(c, 0.6, 0.9f, 0.9f, 0.7, 1.0, &cap); if (i >= 100 && d > 0) drafted++; }
        CHECK(drafted >= 180, "first draft accepted 70%%, later ones always, all reported 0.9, T +60%% a row: %d drafting rounds of 300 (expected 233)", drafted);
        draft_ctl_free(c);
    }
    printf(failures ? "draft_ctl: %d of %d checks FAILED\n" : "draft_ctl: %d checks, PASS\n", failures ? failures : checks, checks);
    return failures ? 1 : 0;
}
