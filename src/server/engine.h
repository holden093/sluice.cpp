// What the server needs from an engine. engine_stub.c implements it with canned replies; the adapter for the real engine
// will implement it on chat.c.
//
// Threads: the engine computes on its own worker thread. Every function here is called by the server's one loop thread,
// and none of them waits for the worker. The worker hands over its output as events: engine_fd() is readable while events
// wait, and engine_next() takes one. There are no callbacks.
//
// A turn: engine_start, then events, ended by exactly one ENG_DONE or ENG_ERROR (also after engine_cancel). Only
// then can the next turn start. The request given to engine_start stays valid and unchanged until that last event.
//
// A count: engine_count, then exactly one ENG_COUNT. It is not part of a turn and does not take the turn's place: any
// number of turns may start and end while it waits, and its event may come between any two events of a turn.
//
// All strings are UTF-8, and every text piece ends on a character boundary.
#ifndef SLUICE_SERVER_ENG_H
#define SLUICE_SERVER_ENG_H

#include <stddef.h>
#include <stdint.h>

typedef struct engine engine;

typedef struct {
    const char *id, *name, *arguments;  // arguments: a JSON object as text
} engine_tool_call;

typedef struct {
    const char *role;          // "system", "user", "assistant" or "tool"
    const char *content;       // NULL if the message has none
    const char *reasoning;     // an earlier assistant turn's thinking, or NULL
    const char *tool_call_id;  // "tool" messages, else NULL
    int is_error;              // "tool" messages: the call failed, and content says how
    const engine_tool_call *tool_calls;
    size_t n_tool_calls;
} engine_message;

// which sampling fields of engine_request the client gave
enum {
    ENG_SET_TEMPERATURE = 1,
    ENG_SET_TOP_P = 2,
    ENG_SET_TOP_K = 4,
    ENG_SET_MIN_P = 8,
    ENG_SET_PRESENCE_PENALTY = 16,
    ENG_SET_SEED = 32,
};

typedef enum {
    ENG_TOOL_AUTO,      // the model decides
    ENG_TOOL_NONE,      // no call; tools_json is then NULL
    ENG_TOOL_REQUIRED,  // at least one call
    ENG_TOOL_NAMED,     // a call of tool_name
} engine_tool_choice;

typedef struct {
    const engine_message *messages;
    size_t n_messages;
    // The request's tools array as JSON (OpenAI's form, schemas included); NULL without tools or with tool_choice "none".
    // The engine renders it and the history's tool_calls and tool results in the model's own format, from the profile, and
    // parses the model's calls back, using the schemas to type the arguments.
    const char *tools_json;
    // For REQUIRED and NAMED tools_json is set, and the engine must force the call: it starts the model's answer with the
    // profile's opener of a tool call (and, for NAMED, the function's name) instead of leaving the start to the model.
    engine_tool_choice tool_choice;
    const char *tool_name;         // NAMED: a function of tools_json; else NULL
    int one_tool_call;             // at most one call in this answer
    // The text that the answer begins with, or NULL: the engine continues it. Only the continuation is sent back.
    const char *prefill;
    const char *preset;            // one of engine_presets(), or NULL for the server's own settings
    const char *reasoning_effort;  // as sent ("none" arrives as "off"), or NULL; unknown values are the engine's to ignore
    int enable_thinking;           // -1 not given, 0: no ENG_REASONING events and no thinking at all, 1
    unsigned set;                  // ENG_SET_*
    double temperature, top_p, min_p, presence_penalty;
    int64_t top_k;
    int64_t seed;
    // 0 not given. The engine also applies its own limit, and cuts a larger value to what the context still holds; the
    // answer then ends with ENG_FINISH_LENGTH. A prompt that does not fit at all is the error "context_full".
    int64_t max_tokens;
    const char *const *stop;       // the engine stops before the first of these that appears
    size_t n_stop;
} engine_request;

typedef enum {
    ENG_REASONING,  // text: a piece of thinking
    ENG_CONTENT,    // text: a piece of the answer
    ENG_TOOL_CALL,  // a parsed call, or a further piece of one; the engine parses the model's format. The pieces of
                    // one call follow each other: no other event of the turn comes between them.
    ENG_DONE,       // finish and usage
    ENG_ERROR,      // error_*
    // The size of the prompt (prompt_tokens, cached_tokens), once, before the first piece. Optional: without it a client
    // that wants the numbers at the start of a stream gets zeros there.
    ENG_PROMPT,
    ENG_COUNT,      // the answer to engine_count: count_id, and prompt_tokens (-1: it could not be counted)
} engine_event_type;

typedef enum { ENG_FINISH_STOP, ENG_FINISH_TOOL_CALLS, ENG_FINISH_LENGTH, ENG_FINISH_CANCELLED } engine_finish;

typedef struct {
    engine_event_type type;
    const char *text;                 // ENG_TOOL_CALL: a piece of the arguments, may be ""
    int tool_index;                   // numbers the calls of one answer, from 0
    const char *tool_id, *tool_name;  // set on the first event of a call, NULL on later ones
    engine_finish finish;
    int64_t prompt_tokens, completion_tokens, cached_tokens;
    uint64_t count_id;                // ENG_COUNT: the id given to engine_count
    const char *stop_sequence;        // ENG_DONE: the string of engine_request.stop that ended the answer, or NULL
    int error_status;                 // the HTTP status, if no part of the answer has been sent yet
    const char *error_type, *error_message, *error_hint;  // as in docs/dev/server-api.md
} engine_event;

typedef enum { ENG_STARTING, ENG_LOADING, ENG_READY, ENG_CACHE_RELEASED } engine_state;

typedef struct {
    int64_t time;  // seconds since 1970
    const char *kind;  // "grow" or "release"
    int64_t size_bytes;
} engine_cache_event;

// The fields of GET /v1/sluice/status and of the model's entry in GET /v1/models. A negative number or a NULL means that
// there is no value. "busy" and the queue are the server's to add.
typedef struct {
    engine_state state;
    const char *model_file, *quantization, *sha256;
    int64_t context_used, context_limit;
    double generation_live, generation_last, prompt_last;  // tokens/s
    int64_t cache_size_bytes, cache_target_bytes;
    double cache_hit_rate;  // percent
    const char *cache_phase;
    const engine_cache_event *cache_events;
    size_t n_cache_events;
    int64_t memory_available_bytes, memory_cgroup_limit_bytes;
    int64_t gpu_clock_mhz;
    int gpu_throttled;  // -1, 0, 1
    const char *gpu_throttle_reasons;
    const char *thinking_default;
    const char *const *thinking_levels;
    size_t n_thinking_levels;
    int64_t draft_max, drafted, accepted;  // draft_max <= 0: no drafting
} engine_status;

// 0, or -1 if a turn is running or the engine cannot take the request (the server then answers 500).
int engine_start(engine *e, const engine_request *r);
// Asks for the number of tokens of the prompt that this request would make; an ENG_COUNT with this id answers. 0, or -1 if
// it cannot be taken (no event then follows). The request stays valid and unchanged until that event or engine_destroy.
// The engine renders and tokenizes on its own side (a thread of its own, or its worker between two steps of a generation),
// never on the caller's thread, and generates nothing. A count must not wait for a running turn to end, and must not
// change what that turn does; with a thread of its own it may only read what is fixed at load (template, tokenizer,
// profile). It is called once the model is loaded.
int engine_count(engine *e, const engine_request *r, uint64_t id);
// Asks the running turn to stop at the next piece; it still ends with an event. No effect without a turn.
void engine_cancel(engine *e);
int engine_fd(const engine *e);
// 1 and the oldest event, whose strings live until the next call; 0 if none waits.
int engine_next(engine *e, engine_event *ev);
// A snapshot; its pointers live until the next call.
void engine_get_status(engine *e, engine_status *s);
// The preset names, ended by NULL; they live as long as the engine.
const char *const *engine_presets(const engine *e);
// Stops any turn, ends the worker and frees everything.
void engine_destroy(engine *e);

#endif
