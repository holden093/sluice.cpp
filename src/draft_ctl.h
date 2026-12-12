// The depth of the draft loop (docs/dev/model.md, "The draft loop"): host code, backend-neutral. The loops of main.c and chat.c ask it how deep to draft each round and tell it what the
// round cost; it keeps the measured time of a verify batch of n rows (T(n), per backend, online), the head's step time and the acceptance, and picks the depth k that maximises
// E(k) / cost(k): E(k) = 1 + sum over i <= k of the product of the acceptance estimates q_1..q_i of the drafts (the head's own top probability scaled by the running ratio of accepted
// drafts to predicted ones), cost(k) = T(k + 1) + (k + E(k)) * H with H the head step time (k drafting steps, and the catch-up of every emitted token). Every 64 forwards one round
// is plain (depth 0) to refresh T(1); a round that drafts nothing is followed by a probe at depth 1 after 32 rounds so that the acceptance estimate cannot freeze at "does not pay".
// --draft-max is the upper bound. With cost_model 0 the depth is always n_max (the loop before this module).
#ifndef SLUICE_DRAFT_CTL_H
#define SLUICE_DRAFT_CTL_H

#include <stddef.h>

#define DRAFT_CTL_MAX 63        // rows of a verify batch (MODEL_MAX_DRAFT + 1)
#define DRAFT_CTL_PLAIN_EVERY 64
#define DRAFT_CTL_PROBE_EVERY 32

typedef struct draft_ctl draft_ctl;

draft_ctl *draft_ctl_new(int n_max, int cost_model);
void draft_ctl_free(draft_ctl *c);

// Start of a round: the deepest draft this round may have (0: a plain round).
int draft_ctl_begin(draft_ctl *c);

// After the head produced draft j (1-based) with top probability p: DRAFT_DROP (do not use it, stop), DRAFT_KEEP_STOP (use it, stop) or DRAFT_GO_ON (use it, draft another).
enum { DRAFT_DROP = 0, DRAFT_KEEP_STOP = 1, DRAFT_GO_ON = 2 };
int draft_ctl_step(draft_ctl *c, int j, float p);

// What a round cost: the seconds of one head step (every one, including the catch-up's), and at the end of the round the drafts tried, how many were accepted, and the seconds
// of the verify batch of n_draft + 1 rows. A backend feeds its own times: one draft_ctl per backend loop, the first rounds measure it.
void draft_ctl_head_time(draft_ctl *c, double seconds);
void draft_ctl_end(draft_ctl *c, int n_draft, int n_accepted, double verify_seconds);

// For the tests and --stats.
double draft_ctl_T(const draft_ctl *c, int rows);   // measured or extrapolated seconds of a verify batch of rows (0 until T(1) is measured)
double draft_ctl_head(const draft_ctl *c);
int draft_ctl_samples(const draft_ctl *c, int rows);
// Writes the lines of --stats (T(n) of the sizes measured, acceptance by draft position, depth histogram, plain and probe rounds) into buf; returns the length.
int draft_ctl_format(const draft_ctl *c, char *buf, size_t cap);

#endif
