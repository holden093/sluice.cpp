// The slot record of the server core and the decision of prefix reuse (docs/dev/server.md, "Prefix reuse"). Pure: no I/O, no
// threads, no engine calls; it only reads and writes its own structures, so the whole decision can be tested without HTTP.
//
// The engine keeps one slot (engine.h). The core keeps a record of it: what the engine reported at the end of the last turn (the
// tokens that the state holds, and its restore points), and what the request of that turn said besides its tokens (the state key,
// the adapter set, the thinking setting). A new request is compared with the record, and the result is the resume mode that the
// core gives to engine_start.
#ifndef SLUICE_SERVER_PREFIX_H
#define SLUICE_SERVER_PREFIX_H

#include <stddef.h>
#include <stdint.h>

#include "engine.h"

// A request, as far as reuse is concerned. The strings may be NULL.
typedef struct {
    const char *key;       // state_key of its ENG_TOKENS
    const char *adapters;  // engine_request.adapters (NULL and "" are the same)
    int enable_thinking;   // engine_request.enable_thinking
    const char *effort;    // engine_request.reasoning_effort
    const engine_token *tokens;
    size_t n;  // at least 1
} prefix_query;

// The record. All zero is "no record".
typedef struct {
    int valid;  // there is a record (the engine reported a known state)
    char *key, *adapters, *effort;
    int enable_thinking;
    engine_token *tokens;
    size_t n;
    size_t *points;
    size_t n_points;
} prefix_slot;

typedef struct {
    engine_resume mode;
    size_t keep;  // < the request's n, 0 for ENG_RESUME_FRESH
} prefix_plan;

// The resume mode for q, given the record and what the engine can do (engine_trim_kind).
//  - A miss (FRESH) when there is no record, or the state key, the adapter set or the thinking setting of q differs from that of
//    the request that made the slot. A record under another key is never used, whatever the tokens say.
//  - Otherwise L is the longest common prefix of the record's tokens and q's, and c = min(L, n - 1) (one token is always processed).
//      c == the slot length:  EXTEND at c.
//      else with ENG_TRIM_ANY:     TRUNCATE to c (FRESH when c is 0).
//      else with ENG_TRIM_POINTS:  RESTORE the largest point <= c, or FRESH when there is none above 0.
//      else (ENG_TRIM_NONE):       FRESH.
//    An identical prompt is c = n - 1: TRUNCATE with ANY, a point with POINTS, FRESH with NONE.
prefix_plan prefix_decide(const prefix_slot *s, const prefix_query *q, engine_trim trim);

// After the last event of a turn that was started for q: the record becomes the engine's report (n_slot < 0: the state is unknown
// or was cleared, and the record is cleared). This holds after a cancel or an error too. 0, or -1 if memory is short (the record is
// then cleared, which only costs a start over).
int prefix_record(prefix_slot *s, const prefix_query *q, int64_t n_slot, const engine_token *slot, const size_t *points, size_t n_points);

// The same, after a turn that ended with ENG_ERROR. The report is exact only if the record's reuse parts (key, adapters, thinking
// setting, effort) are those of the request: then the engine's slot was built, or left alone, under that same state. Otherwise the core
// cannot tell a state that the engine left untouched (a prompt that does not fit) from one that it rebuilt under the request's key
// before it failed, and it must not claim the state for a key that may not have built it: the record is cleared (a start over).
int prefix_record_error(prefix_slot *s, const prefix_query *q, int64_t n_slot, const engine_token *slot, const size_t *points, size_t n_points);

void prefix_clear(prefix_slot *s);

#endif
