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
// The prompt is tokenized by the stand-in itself (see engine_stub.c: render): one token per byte of a simple text rendering, with
// marker tokens for roles, ends of messages, thinking and tool calls. One piece counts as one completion token. max_tokens ends the
// reply with "length". A stop string is only found inside one piece.
//   stub:slow_prompt=MS     the prompt is processed in batches of 16 tokens, MS milliseconds each; a cancel acts between batches
//   stub:slow_tokenize=MS   the tokenization takes MS milliseconds (a count that is slow does not delay tokenizations: they have threads of their own, a pool
//                           of 4, so a slow tokenization does not delay another one either; the test hook of the SV1 tests, like --key-file)
//   stub:fail_prompt        the turn ends with ENG_ERROR after the first batch of the prompt
//   stub:forget_point       a RESTORE finds its point gone: the turn starts over (cached 0)
//   stub:lose_state         the turn ends with an unknown state (n_slot_tokens -1)
//   stub:render_differs     in an assistant message: that message renders without its thinking, and with a marker token
// (the template that drops earlier thinking, simulated)
// The stand-in thinks unless the request turns it off (enable_thinking 0, or reasoning_effort "off"); not given means on. Its tokens
// carry that effective setting, and the reasoning effort when thinking is on, so another setting gives other tokens.
// With a log, a tokenization and a count write "tokenize MSG" / "count MSG" (MSG: the start of the last user message) when they begin, so a test can
// tell a request that was refused before tokenizing from one that was refused after it.
// The state key is "stub;adapters=<set>" and, when the options or engine_stub_set_key_extra give one, ";<key_extra>". A resume under a
// key other than the one of the turn that made the slot starts over.
#ifndef SLUICE_SERVER_ENG_STUB_H
#define SLUICE_SERVER_ENG_STUB_H

#include <stdio.h>

#include "engine.h"

typedef struct {
    int load_ms;  // reports "loading" for this long after creation
    int context;  // the context limit in tokens; 0 for 32768
    FILE *log;    // NULL, or gets "start <message>", "cancel <message> after N" and "end <message>" lines, and "fallback ..." lines
    const char *trim;     // "none", "any" or "points" (engine_trim_kind); NULL for "any"
    int max_points;       // with "points": the restore points kept, the oldest dropped; 0 for 8
    const char *key_extra;  // NULL, or put into state_key (what a real engine's file identity or KV format would be); set by the C tests only
    const char *key_file;   // NULL, or a file whose first line is put into state_key, read each time: a reloaded model or profile, for the endpoint tests
} engine_stub_options;

// For the tests: the tokens that the prompts of all turns have really processed (the ones that were not kept).
int64_t engine_stub_processed(engine *e);
// For the tests: changes what key_extra says from now on, as a reloaded profile, template or model would change the state key.
void engine_stub_set_key_extra(engine *e, const char *extra);

engine *engine_stub_create(const engine_stub_options *opt);

#endif
