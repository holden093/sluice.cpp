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
    FILE *log;               // NULL, or one line for every start-over, cancel and refusal
    // --- test only (docs/dev/testing.md): they make a model with random weights usable and a turn slow enough to act on
    int test_delay_ms;       // every prompt batch and every generated token waits this long
    int test_ascii_only;     // generation samples only tokens that decode to printable ASCII or a newline (and the stop tokens): random weights then write valid UTF-8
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
} engine_real_info;
void engine_real_info_get(engine *e, engine_real_info *i);

#endif
