// The slot record and the decision of prefix reuse (prefix.h).
#include "prefix.h"

#include <stdlib.h>
#include <string.h>

// NULL and "" are the same: no adapters
static int same_text(const char *a, const char *b) { return !strcmp(a ? a : "", b ? b : ""); }

// The effort is compared as given: a missing effort and an effort that was given differ.
static int same_effort(const char *a, const char *b) { return a && b ? !strcmp(a, b) : a == b; }

static char *copy_text(const char *s) {
    if (!s) return NULL;
    char *p = strdup(s);
    return p;
}

void prefix_clear(prefix_slot *s) {
    free(s->key);
    free(s->adapters);
    free(s->effort);
    free(s->tokens);
    free(s->points);
    *s = (prefix_slot){0};
}

prefix_plan prefix_decide(const prefix_slot *s, const prefix_query *q, engine_trim trim) {
    const prefix_plan miss = {ENG_RESUME_FRESH, 0};
    if (!s->valid || !q->n) return miss;
    // the state of the engine is that of the key, the adapters and the thinking setting of the request that made it
    if (!s->key || !q->key || strcmp(s->key, q->key) || !same_text(s->adapters, q->adapters) || s->enable_thinking != q->enable_thinking ||
        !same_effort(s->effort, q->effort))
        return miss;
    size_t l = 0;
    while (l < s->n && l < q->n && s->tokens[l] == q->tokens[l]) l++;
    size_t c = l < q->n - 1 ? l : q->n - 1;  // one token is always processed
    if (c == 0) return miss;
    if (c == s->n) return (prefix_plan){ENG_RESUME_EXTEND, c};
    if (trim == ENG_TRIM_ANY) return (prefix_plan){ENG_RESUME_TRUNCATE, c};
    if (trim == ENG_TRIM_POINTS) {
        size_t best = 0;
        for (size_t i = 0; i < s->n_points; i++)
            if (s->points[i] <= c && s->points[i] > best) best = s->points[i];
        if (best) return (prefix_plan){ENG_RESUME_RESTORE, best};
    }
    return miss;
}

int prefix_record(prefix_slot *s, const prefix_query *q, int64_t n_slot, const engine_token *slot, const size_t *points, size_t n_points) {
    prefix_clear(s);
    if (n_slot < 0) return 0;
    s->n = (size_t)n_slot;
    s->key = copy_text(q->key);
    s->adapters = copy_text(q->adapters);
    s->effort = copy_text(q->effort);
    s->enable_thinking = q->enable_thinking;
    int ok = (!q->key || s->key) && (!q->adapters || s->adapters) && (!q->effort || s->effort);
    if (ok && s->n) {
        s->tokens = malloc(s->n * sizeof *s->tokens);
        ok = s->tokens != NULL;
        if (ok) memcpy(s->tokens, slot, s->n * sizeof *s->tokens);
    }
    if (ok && n_points) {
        s->points = malloc(n_points * sizeof *s->points);
        ok = s->points != NULL;
        if (ok) {
            memcpy(s->points, points, n_points * sizeof *s->points);
            s->n_points = n_points;
        }
    }
    if (!ok) {
        prefix_clear(s);
        return -1;
    }
    s->valid = 1;
    return 0;
}

int prefix_record_error(prefix_slot *s, const prefix_query *q, int64_t n_slot, const engine_token *slot, const size_t *points, size_t n_points) {
    int same = s->valid && s->key && q->key && !strcmp(s->key, q->key) && same_text(s->adapters, q->adapters) &&
               s->enable_thinking == q->enable_thinking && same_effort(s->effort, q->effort);
    if (!same) {
        prefix_clear(s);
        return 0;
    }
    return prefix_record(s, q, n_slot, slot, points, n_points);
}
