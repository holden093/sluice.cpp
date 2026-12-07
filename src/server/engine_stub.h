// The stand-in engine: canned, deterministic replies, for the tests of the server. The last "user" message chooses the
// reply; it holds one of these words (anything else gets "You said: <message>"):
//   stub:reasoning          thinking, then an answer
//   stub:tool               a call of the first tool in two pieces ("read_file" without tools)
//   stub:error              fails before any piece (500)
//   stub:context_full       fails before any piece (400)
//   stub:late_error         one piece, then a failure
//   stub:slow=N,MS          N pieces "tI ", each after MS milliseconds
//   stub:forever            pieces every 20 ms until cancelled
//   stub:request            the answer is the received request, as JSON
//   stub:refuse_start       engine_start fails (the client gets 500)
// One piece counts as one completion token. max_tokens ends the reply with "length". A stop string is only found inside
// one piece.
#ifndef SLUICE_SERVER_ENG_STUB_H
#define SLUICE_SERVER_ENG_STUB_H

#include <stdio.h>

#include "engine.h"

typedef struct {
    int load_ms;  // reports "loading" for this long after creation
    FILE *log;    // NULL, or gets "start <message>", "cancel <message> after N" and "end <message>" lines
} engine_stub_options;

engine *engine_stub_create(const engine_stub_options *opt);

#endif
