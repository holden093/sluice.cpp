// The stand-in engine: canned, deterministic replies, for the tests of the server. The last "user" message chooses the
// reply; it holds one of these words (anything else gets "You said: <message>"). A history that ends with tool results
// gets "The tool said: <results>" instead.
//   stub:reasoning          thinking (unless it is turned off), then an answer
//   stub:tool               a call of the first tool in two pieces ("read_file" without tools)
//   stub:two_tools          calls of the first two tools, each in two pieces
//                           (with stub:reasoning, either of these thinks first)
// tool_choice is honoured: "none" makes no call; "required" calls the first tool and a named choice that function,
// whatever the message says. With one_tool_call there is at most one. A prefill is continued with "and so on.".
//   stub:error              fails before any piece (500)
//   stub:context_full       fails before any piece (400)
//   stub:late_error         one piece, then a failure
//   stub:slow=N,MS          N pieces "tI ", each after MS milliseconds
//   stub:forever            pieces every 20 ms until cancelled
//   stub:request            the answer is the received request, as JSON
//   stub:say_tool           some text, then a call
//   stub:bad_tool           a call whose arguments are not JSON
//   stub:refuse_start       engine_start fails (the client gets 500)
// Counts are answered one after another on a thread of their own, whatever a turn is doing:
//   stub:slow_count=MS      the count takes MS milliseconds
//   stub:fail_count         the count fails
// The token count of a prompt is made up from its size. One piece counts as one completion token. max_tokens ends the reply with "length". A stop string is only found inside
// one piece.
#ifndef SLUICE_SERVER_ENG_STUB_H
#define SLUICE_SERVER_ENG_STUB_H

#include <stdio.h>

#include "engine.h"

typedef struct {
    int load_ms;  // reports "loading" for this long after creation
    int context;  // the context limit in tokens; 0 for 32768
    FILE *log;    // NULL, or gets "start <message>", "cancel <message> after N" and "end <message>" lines
} engine_stub_options;

engine *engine_stub_create(const engine_stub_options *opt);

#endif
