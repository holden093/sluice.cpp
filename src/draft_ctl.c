// The depth of the draft loop: see draft_ctl.h. The cost model follows colibri's gate (spec_draft.h, Apache 2.0): the depth that maximises the expected tokens of a round over its cost,
// from the measured time of a verify batch T(n) and the head's own probabilities; a forced plain round every 64 forwards refreshes T(1).
#include "draft_ctl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EMA 0.2      // weight of a new time sample that is higher than the estimate
#define EMA_DOWN 0.5 // and of one that is lower
#define DECAY 0.98   // per round, the acceptance sums forget
#define PRIOR_SLOPE 0.5 // T(n) = T(1) * (1 + PRIOR_SLOPE * (n - 1)) before two sizes are measured: a MoE verify batch reads more experts per row

static void ema(double *v, int *n, double x);

struct draft_ctl {
    int n_max, cost;
    double T[DRAFT_CTL_MAX + 2];
    int cnt[DRAFT_CTL_MAX + 2];
    double head;
    int head_cnt;
    double sa, sp, rn;            // decayed accepted drafts, predicted probabilities and reached drafts
    long tried[DRAFT_CTL_MAX + 1], acc[DRAFT_CTL_MAX + 1]; // by draft position, for the stats
    long hist[DRAFT_CTL_MAX + 1]; // rounds by depth
    long rounds, n_forced, n_probe;
    int since_plain, since_draft;
    // the round in progress
    int cap, probe, plain_forced;
    double q[DRAFT_CTL_MAX + 1], p[DRAFT_CTL_MAX + 1];
    int n_taken;
    double q1;                    // running mean of the first draft's estimated acceptance as the head reports it, drafts dropped included
    int q1_cnt;
};

draft_ctl *draft_ctl_new(int n_max, int cost_model) {
    if (n_max < 0) n_max = 0;
    if (n_max > DRAFT_CTL_MAX - 1) n_max = DRAFT_CTL_MAX - 1;
    draft_ctl *c = calloc(1, sizeof *c);
    if (!c) abort();
    c->n_max = n_max;
    c->cost = cost_model;
    c->cap = n_max;
    return c;
}

void draft_ctl_free(draft_ctl *c) { free(c); }

double draft_ctl_head(const draft_ctl *c) { return c->head_cnt ? c->head : 0; }
int draft_ctl_samples(const draft_ctl *c, int rows) { return rows >= 1 && rows <= DRAFT_CTL_MAX + 1 ? c->cnt[rows] : 0; }

// T(rows): measured, else interpolated between the nearest measured sizes, else the line through the last two measured sizes below it, else the prior slope. A batch of more rows never
// costs less than one of fewer, so a measured size is read as the least of its own time and those of the larger sizes measured: a T(1) that is stale (measured in a slow moment, such as
// the first, cold round, and refreshed only by a plain round) does not hold the depth back against fresher larger sizes.
double draft_ctl_T(const draft_ctl *c, int rows) {
    if (rows < 1 || rows > DRAFT_CTL_MAX + 1 || !c->cnt[1]) return 0;
    double env[DRAFT_CTL_MAX + 2];
    double run = INFINITY;
    for (int i = DRAFT_CTL_MAX + 1; i >= 1; i--) {
        if (c->cnt[i] && c->T[i] < run) run = c->T[i];
        env[i] = run;
    }
    if (c->cnt[rows]) return env[rows];
    int lo = rows - 1, hi = rows + 1;
    while (lo > 1 && !c->cnt[lo]) lo--;
    while (hi <= DRAFT_CTL_MAX + 1 && !c->cnt[hi]) hi++;
    if (hi <= DRAFT_CTL_MAX + 1) return env[lo] + (env[hi] - env[lo]) * (double)(rows - lo) / (double)(hi - lo);
    int lo2 = lo - 1;
    while (lo2 >= 1 && !c->cnt[lo2]) lo2--;
    double slope = lo2 >= 1 ? (env[lo] - env[lo2]) / (double)(lo - lo2) : PRIOR_SLOPE * env[1];
    if (slope < 0) slope = 0;
    return env[lo] + slope * (double)(rows - lo);
}

static double head_cost(const draft_ctl *c) { return c->head_cnt ? c->head : draft_ctl_T(c, 1); }

// The ratio expected tokens / seconds of a round of depth k with the acceptance estimates q[1..k].
static double ratio(const draft_ctl *c, const double *q, int k) {
    double e = 1, prod = 1;
    for (int i = 1; i <= k; i++) { prod *= q[i]; e += prod; }
    return e / (draft_ctl_T(c, k + 1) + ((double)k + e) * head_cost(c));
}

// The acceptance of a draft that was reached, with an optimistic prior of weight 2 (0.8): the first rounds try drafting, and the estimate falls fast when it does not pay.
static double q_mean(const draft_ctl *c) { return (c->sa + 1.6) / (c->rn + 2.0); }
// The head's top probability is an estimate of the chance that its draft is the token the model picks; this is the running ratio of drafts accepted to probability predicted, so that a head
// that is over- or under-confident is corrected.
static double calib(const draft_ctl *c) { return (c->sa + 0.5) / (c->sp + 0.5); }

int draft_ctl_begin(draft_ctl *c) {
    c->rounds++;
    c->n_taken = 0;
    c->probe = 0;
    c->plain_forced = 0;
    if (!c->cost) return c->cap = c->n_max;
    if (c->n_max == 0) return c->cap = 0;
    if (!c->cnt[1] || c->since_plain >= DRAFT_CTL_PLAIN_EVERY) {
        c->plain_forced = 1;
        c->n_forced++;
        return c->cap = 0;
    }
    double q[DRAFT_CTL_MAX + 1], best = 0;
    double qg = q_mean(c);
    if (c->q1_cnt && c->q1 < qg) qg = c->q1; // the head's own estimate of what it just offered, when lower
    for (int i = 1; i <= c->n_max; i++) q[i] = qg;
    for (int k = 1; k <= c->n_max; k++) { const double r = ratio(c, q, k); if (r > best) best = r; }
    if (best > ratio(c, q, 0)) return c->cap = c->n_max;
    if (c->since_draft >= DRAFT_CTL_PROBE_EVERY) {
        c->probe = 1;
        c->n_probe++;
        return c->cap = 1;
    }
    return c->cap = 0;
}

int draft_ctl_step(draft_ctl *c, int j, float p) {
    if (j < 1 || j > DRAFT_CTL_MAX - 1) return DRAFT_DROP;
    if (!c->cost) return DRAFT_GO_ON;
    c->p[j] = p;
    double qj = (double)p * calib(c);
    if (qj > 1) qj = 1;
    if (qj < 0) qj = 0;
    c->q[j] = qj;
    if (j == 1) ema(&c->q1, &c->q1_cnt, qj);
    if (c->probe) { c->n_taken = j; return DRAFT_KEEP_STOP; } // a probe is for measuring the acceptance: it is kept
    const double r_j = ratio(c, c->q, j), r_prev = ratio(c, c->q, j - 1);
    if (r_j < r_prev) return DRAFT_DROP;
    c->n_taken = j;
    if (j >= c->cap) return DRAFT_KEEP_STOP;
    c->q[j + 1] = qj; // the next draft is assumed as likely as this one
    return ratio(c, c->q, j + 1) > r_j ? DRAFT_GO_ON : DRAFT_KEEP_STOP;
}

// Timing noise only goes up (a cold round, a busy machine): a lower sample pulls the estimate down fast, a higher one up slowly.
static void ema(double *v, int *n, double x) {
    *v = *n ? *v + (x < *v ? EMA_DOWN : EMA) * (x - *v) : x;
    (*n)++;
}

void draft_ctl_head_time(draft_ctl *c, double seconds) { ema(&c->head, &c->head_cnt, seconds); }

void draft_ctl_end(draft_ctl *c, int n_draft, int n_accepted, double verify_seconds) {
    if (n_draft < 0) n_draft = 0;
    if (n_draft > DRAFT_CTL_MAX - 1) n_draft = DRAFT_CTL_MAX - 1;
    if (n_accepted > n_draft) n_accepted = n_draft;
    ema(&c->T[n_draft + 1], &c->cnt[n_draft + 1], verify_seconds);
    c->hist[n_draft]++;
    c->sa *= DECAY;
    c->sp *= DECAY;
    c->rn *= DECAY;
    for (int i = 1; i <= n_draft && i <= n_accepted + 1; i++) {
        c->tried[i]++;
        c->rn += 1;
        c->sp += c->p[i];
        if (i <= n_accepted) { c->acc[i]++; c->sa += 1; }
    }
    if (n_draft == 0) c->since_plain = 0; else c->since_plain++;
    if (n_draft > 0) c->since_draft = 0; else c->since_draft++;
}

int draft_ctl_format(const draft_ctl *c, char *buf, size_t cap) {
    size_t n = 0;
#define ADD(...) do { if (n < cap) { int w = snprintf(buf + n, cap - n, __VA_ARGS__); if (w > 0) n += (size_t)w < cap - n ? (size_t)w : cap - n - 1; } } while (0)
    if (cap) buf[0] = 0;
    ADD("draft depth  %s, rounds by depth:", c->cost ? "cost model" : "fixed");
    for (int k = 0; k <= c->n_max; k++) if (c->hist[k]) ADD(" %d:%ld", k, c->hist[k]);
    ADD(" (%ld plain forced, %ld probes)\n", c->n_forced, c->n_probe);
    ADD("draft T(n)    verify batch of n rows:");
    for (int r = 1; r <= c->n_max + 1; r++) if (c->cnt[r]) ADD(" %d: %.2f ms (x%d)", r, c->T[r] * 1e3, c->cnt[r]);
    if (c->head_cnt) ADD("; head step %.2f ms (x%d)", c->head * 1e3, c->head_cnt);
    ADD("\n");
    ADD("draft accept  by draft position, of those tried:");
    for (int i = 1; i <= c->n_max; i++) if (c->tried[i]) ADD(" %d: %.0f%% of %ld", i, 100.0 * (double)c->acc[i] / (double)c->tried[i], c->tried[i]);
    ADD("\n");
#undef ADD
    return (int)n;
}
