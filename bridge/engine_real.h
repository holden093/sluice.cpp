// The real engine behind src/server/engine.h (M2p): the adapter between the server core's engine interface and the engine library (sluicecore: engine_open.c, chat.c, the model).
// It lives in bridge/ and not in src/ because it is the one file that knows both sides: tests/check_layering.py keeps src/'s engine free of the server's headers and the server free of
// the engine's, and a file that includes both fits neither layer (docs/dev/server.md, "The real engine"). Nothing under src/ includes this directory.
#ifndef SLUICE_BRIDGE_REAL_H
#define SLUICE_BRIDGE_REAL_H

#include <stdio.h>

#include "engine.h"
#include "engine_open.h"

typedef struct {
    engine_open_opts open;   // the model, the profile layers and the flags, as on the command line (engine_open.h)
    int tokenize_threads;    // the pool that renders and tokenizes (engine_tokenize, engine_count): at least 2; 0 for 2
    FILE *log;               // NULL, or one line for every start-over, cancel and refusal, and one with the speeds of every request that was processed
    size_t test_restore_points_bytes; // test only: the byte budget of the restore points, in place of restore_points_mib (a test needs a budget of a few points)
    // --- test only (docs/dev/testing.md): they make a model with random weights usable and a turn slow enough to act on
    int test_delay_ms;       // every prompt batch and every generated token waits this long
    int test_ascii_only;     // generation samples only tokens that decode to printable ASCII or a newline (and the stop tokens): random weights then write valid UTF-8
    const char *test_reply_file; // the answer of every turn is the tokens of this file's text (read at the start of the turn), then the end token; NULL: the model's own. With drafting,
                                 // the head's proposals are then the script's own tokens, except every third one
    int test_refuse_reuse;   // every EXTEND and RESTORE starts over (reuse off), cached_tokens 0
} engine_real_options;

// 0 and *out, or NULL with the reason in err. The model is loaded here (a file that cannot be read is fatal, as on the command line). One slot, one turn at a time, on one worker thread;
// the tokenization pool is separate (engine.h: tokenizing never waits for a turn).
engine *engine_real_create(const engine_real_options *o, char *err, size_t errsz);

// For the tests: where the tokenizations ran.
typedef struct {
    int64_t jobs;            // tokenizations and counts that have been answered
    int64_t on_worker;       // ... that ran on the turn's worker thread (must stay 0)
    int64_t on_caller;       // ... that ran on the thread that asked (must stay 0)
    int pool_threads_seen;   // distinct pool threads that ran at least one
    int64_t prompt_processed; // prompt tokens that went through the model in turns (what a reused turn must not process again)
    uint64_t draft_hash;     // a hash of every token that the draft head proposed in the last turn (a restored head must propose what a head that processed the prompt proposes)
    int points_peak;         // the most restore-point states alive at once (read between turns): never above the budget's count
    int on_gpu;              // the loaded model decodes on the GPU
} engine_real_info;
void engine_real_info_get(engine *e, engine_real_info *i);
// The heap that one restore point takes: model_state's recurrent, conv, n-gram history and draft state (model_state_data) plus its copy of the tokens (n_ctx ints); the KV cells are not
// copied. The formula is in docs/dev/server.md ("The real engine"). The same for every point of a model, so the byte budget holds floor(budget / this) points.
size_t engine_real_point_bytes(engine *e);
// The memory report of the model (model_mem_report: the CLI's --stats table) with the restore points as its extra line, the budget under it and the governor's state and last action.
// It waits for a running turn to end. It reads only: it does not restart the idle clock or bring a released cache back.
void engine_real_mem_report(engine *e, char *buf, size_t cap);

#endif
