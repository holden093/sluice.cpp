// What the server needs from an engine. engine_stub.c implements it with canned replies (for tests); bridge/engine_real.c implements
// it on the model (rendering with chat.c), and sluice-server (bridge/server_main.c) runs the server with it.
//
// Threads: the engine computes on its own worker thread. Every function here is called by the server's one loop thread,
// and none of them waits for the worker. The worker hands over its output as events: engine_fd() is readable while events
// wait, and engine_next() takes one. There are no callbacks.
//
// A turn: engine_start, then events, ended by exactly one ENG_DONE or ENG_ERROR (also after engine_cancel). Only
// then can the next turn start. The request given to engine_start stays valid and unchanged until that last event.
//
// TOKENIZATION IS NOT THE WORKER'S WORK (SV1). A tokenization (engine_tokenize) and a count (engine_count) run on threads of the engine's
// own, a pool of at least two for tokenizations, never on the caller's thread and never on the worker that computes a turn, and they
// do not wait for a turn: one may run, start and end while a turn runs. The server asks for a tokenization as soon as it accepts a chat
// request, also while another turn runs or another request is tokenized, so up to max_queue + 1 + API_MAX_ORPHANS (api.h; 73 at most,
// 13 with the default queue of 4) tokenizations are in flight, the oldest first answered first but a slow one may not hold up a fast
// one: the engine must not serialize them behind one thread. A request that the server has dropped (its client left) still gets its
// event; the request stays valid until then. THREAD-SAFETY OF THE TOKENIZER: the vocabulary, merges and the pre-tokenizer are read-only
// after load, and the tokenizer keeps no state between calls (no scratch buffer shared by calls: each call has its own); the real
// tokenizer (src/tokenizer.c, pretok_*.c) was checked for this, and the real engine runs it on a pool of at least two threads. MEMORY: tokenizing needs about 50 bytes per byte of prompt text (400 MB for 8 MiB, F1-fix-a),
// so one tokenization in flight is bounded by the byte cap of the server (api_set_limits, 4 MiB by default: about 200 MB); the engine
// bounds its pool by its own memory budget (a pool of two at the default cap is about 400 MB) and may delay a tokenization, never
// refuse it for a prompt under the cap.
//
// A count: engine_count, then exactly one ENG_COUNT. It is not part of a turn and does not take the turn's place: any
// number of turns may start and end while it waits, and its event may come between any two events of a turn. A tokenization
// (engine_tokenize, ENG_TOKENS) is the same, and gives the tokens too.
//
// Prefix reuse (the server core, prefix.c and api.c, uses it; the rules are fixed here, and the real engine implements
// exactly these): the engine keeps one SLOT, the tokens that its model state (KV and recurrent state) holds. A turn may keep
// the first `keep` tokens of the slot and process only the rest of the prompt (engine_request.resume). The server asks the
// engine to tokenize a request (engine_tokenize), compares the tokens with the slot that the engine reported at the end of
// the last turn, and chooses the mode; the engine tells what it really reused. Sections: "Tokens and the state key",
// "Capability", "The resume mode of a turn", "The slot report", "Re-rendering".
//
// The real engine (bridge/engine_real.c, docs/dev/server.md "The real engine") implements exactly these rules. Where it chooses within them:
//  - State key: "sluice-real;model=<gguf_identity: the model file, with the n-gram table>;profile=<a hash of the resolved template pieces that rendering uses (chat.*, tool.*,
//    effort, render and stop tokens), never the sampling numbers or the thinking switch>;kv=cell<bytes of one KV cell>;dev=cpu|gpu;adapters=<the request's adapter set, "" for none>".
//    dev is the device that the loaded model decodes on (cpu when a GPU was asked for and there is none). The two devices do not compute bit-equal states, so no state or point of one is resumed on the other.
//    The thinking setting, the reasoning effort, the system prompt, the tools and the prefill are in the tokens, not in the key. Sampling settings never are.
//  - Tokenizing and counting run on a pool of at least two threads of the engine, never on the caller's thread and never on the worker that runs a turn; they read only what is fixed at
//    load and neither wait for a turn nor change it.
//  - The answer: its bytes are cleaned to UTF-8 (U+FFFD); what may begin a stop string is held back; the calls of the profile's format are parsed (ENG_TOOL_CALL, one event per call, typed by the
//    request's schemas) and their text never goes out as content; a forced call is rendered after the closed thinking.
//  - Capability: ENG_TRIM_POINTS for qwen4exp and nemochonk on the CPU and on the GPU path (model_state_save/load restore the whole per-sequence state).
//  - Restore points: one at every turn end of a processed prompt (after each token sequence of the profile's user, assistant and system suffix) and at the end of the prompt, the start
//    of the answer, within a BYTE budget (config key restore_points_mib, default 512 MiB: as many points as fit; it comes out of the expert cache's configured size; docs/runbook/memory.md). One point is the same size for a model
//    (engine_real_point_bytes; the formula is in docs/dev/server.md), so the budget is a count for it. When the budget is full, the real engine keeps the FIRST point (the end of the system prompt and the tools, which a
//    new session of the same client reuses) and drops the oldest of the others. A budget that does not hold one point means no points at all: every turn then runs from the start. The stand-in drops the oldest point (simpler); both obey this contract, because a point that is gone
//    only makes a resume start over. A point is the recurrent, conv and draft state (model_state_save); the KV cells below it stay in the model.
//  - Modes: FRESH starts over. EXTEND is honoured when the request's key equals the slot's, keep is the slot length, the tokens start with the slot's and the model is at keep; RESTORE when
//    a point lies at keep, the key and the tokens agree and model_state_load succeeds (the points above it are dropped); TRUNCATE is refused (POINTS). Anything else starts over, with one
//    log line and cached_tokens 0. The slot report after a cancel or an error is the last consistent state: a cancel in the prompt reports the batches that were processed (the points
//    saved so far are below that), a prompt that does not fit ends with ENG_ERROR and leaves the slot as it was.
//
// All strings are UTF-8, and every text piece ends on a character boundary.
#ifndef SLUICE_SERVER_ENG_H
#define SLUICE_SERVER_ENG_H

#include <stddef.h>
#include <stdint.h>

typedef struct engine engine;

typedef int32_t engine_token;  // a token id of the engine's own vocabulary; the server never reads its meaning

typedef enum {
    ENG_RESUME_FRESH,
    ENG_RESUME_EXTEND,
    ENG_RESUME_TRUNCATE,
    ENG_RESUME_RESTORE,
} engine_resume;

// What the engine can do with its state, fixed after load (engine_trim_kind).
typedef enum {
    ENG_TRIM_NONE,    // it can only extend its state or start over
    ENG_TRIM_ANY,     // it can cut its state back to any length (a pure attention KV cache)
    ENG_TRIM_POINTS,  // it can only go back to restore points that it saved and reported. The real Qwen engines are expected to
                      // need this: a DeltaNet (recurrent) state cannot be cut back to a token, it can only be restored from a
                      // snapshot, taken for instance at a message boundary.
} engine_trim;

typedef struct {
    const char *id, *name, *arguments;  // arguments: a JSON object as text
} engine_tool_call;

typedef struct {
    const uint8_t *bytes;   // decoded image bytes (JPEG/PNG/WEBP/GIF/BMP)
    size_t n_bytes;         // > 0
    const char *media_type; // e.g. "image/jpeg"
    char sha256_hex[65];    // SHA-256 hex digest of decoded bytes
    size_t offset;          // byte offset in engine_message.content where this image sits
} engine_image;

typedef struct {
    const char *role;          // "system", "user", "assistant" or "tool"
    const char *content;       // NULL if the message has none
    const char *reasoning;     // an earlier assistant turn's thinking, or NULL
    const char *tool_call_id;  // "tool" messages, else NULL
    int is_error;              // "tool" messages: the call failed, and content says how
    const engine_tool_call *tool_calls;
    size_t n_tool_calls;
    const engine_image *images;  // optional images in order (NULL when n_images == 0)
    size_t n_images;
} engine_message;

// which sampling fields of engine_request the client gave
enum {
    ENG_SET_TEMPERATURE = 1,
    ENG_SET_TOP_P = 2,
    ENG_SET_TOP_K = 4,
    ENG_SET_MIN_P = 8,
    ENG_SET_PRESENCE_PENALTY = 16,
    ENG_SET_SEED = 32,
    ENG_SET_STEER_SCALE = 64,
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
    // The adapter set (LoRA) that is active for this request: names in the engine's own form, NULL or "" for none. Reserved for
    // backlog LP: no API field sets it yet. The engine must put it into state_key (see engine_tokenize), because an adapter
    // changes the model state that the tokens produce. Sampling settings are never part of it.
    const char *adapters;
    const char *preset;            // one of engine_presets(), or NULL for the server's own settings
    const char *reasoning_effort;  // as sent ("none" arrives as "off"), or NULL; unknown values are the engine's to ignore
    int enable_thinking;           // -1 not given, 0: no ENG_REASONING events and no thinking at all, 1
    unsigned set;                  // ENG_SET_*
    double temperature, top_p, min_p, presence_penalty, steer_scale;
    int64_t top_k;
    int64_t seed;
    // 0 not given. The engine also applies its own limit, and cuts a larger value to what the context still holds; the
    // answer then ends with ENG_FINISH_LENGTH. A prompt that does not fit at all is the error "context_full".
    int64_t max_tokens;
    const char *const *stop;       // the engine stops before the first of these that appears
    size_t n_stop;
    // --- The resume mode of a turn. Every turn has its tokens: the server tokenizes the request first (engine_tokenize), chooses
    // the mode by comparing the tokens with the slot that the engine reported, and gives both back to engine_start. engine_start
    // returns -1 for a request without tokens.
    //
    // `tokens`, `n_tokens` are the prompt as ENG_TOKENS gave it, handed back unchanged. `keep` and `resume` say what of the
    // slot is kept. Always keep < n_tokens, so that at least one token is processed and the next token has logits; otherwise
    // engine_start returns -1.
    //  ENG_RESUME_FRESH     keep == 0. The engine clears the slot and processes every token.
    //  ENG_RESUME_EXTEND    keep equals the slot length that the engine reported at the end of the last turn, and
    //                       tokens[0..keep) equal that slot's tokens. The state stays as it is; tokens[keep..) are processed.
    //  ENG_RESUME_TRUNCATE  (only with ENG_TRIM_ANY) keep is less than the slot length. The engine drops its state after
    //                       `keep`, then processes the rest.
    //  ENG_RESUME_RESTORE   (only with ENG_TRIM_POINTS) keep is one of the points that the engine reported at the end of the
    //                       last turn. The engine restores that point, then processes the rest.
    // THE STATE KEY. A resume (EXTEND, TRUNCATE or RESTORE) is valid only for a request whose state_key (ENG_TOKENS) equals the key
    // of the request of the turn that made the slot; the server resumes only then. The engine checks it too: it remembers the key
    // of the slot's last turn, and a resume under any other key (another adapter set, a reloaded model, profile or template,
    // another KV number format) starts over. It never reuses state across keys, and a restore point belongs to the slot, so to its
    // key. What is in the tokens (the thinking setting, the system prompt) is covered by the comparison of the tokens.
    //
    // "Not possible, start over" is ALWAYS allowed: if the engine cannot honour a mode (it does not match the capability,
    // the point is gone, a snapshot cannot be read, the tokens do not match the slot, the key differs), it starts over as with FRESH, writes
    // one log line, and reports what it actually reused as cached_tokens in ENG_PROMPT and ENG_DONE. The server takes the
    // cached number from the engine, never from its own plan.
    const engine_token *tokens;
    size_t n_tokens;
    engine_resume resume;
    size_t keep;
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
    ENG_TOKENS,     // the answer to engine_tokenize: count_id, tokens, n_tokens, state_key (n_tokens -1: error_*)
} engine_event_type;

typedef enum { ENG_FINISH_STOP, ENG_FINISH_TOOL_CALLS, ENG_FINISH_LENGTH, ENG_FINISH_CANCELLED } engine_finish;

typedef struct {
    engine_event_type type;
    const char *text;                 // ENG_TOOL_CALL: a piece of the arguments, may be ""
    int tool_index;                   // numbers the calls of one answer, from 0
    const char *tool_id, *tool_name;  // set on the first event of a call, NULL on later ones
    engine_finish finish;
    const char *finish_detail;        // ENG_DONE: why a LENGTH end came although neither max_tokens nor the context limit was reached (the GPU's attention reach), or NULL
    int64_t prompt_tokens, completion_tokens, cached_tokens;
    uint64_t count_id;                // ENG_COUNT, ENG_TOKENS: the id given to engine_count or engine_tokenize
    // ENG_TOKENS: the whole prompt as the engine would process it (template, tools, thinking setting, prefill, the generation
    // prompt). n_tokens is -1 on failure, and the event carries error_*. All pointers of the event are valid until the next
    // engine_next.
    const engine_token *tokens;
    int64_t n_tokens;
    // ENG_TOKENS: a NUL-terminated string. Two requests with the same key and the same tokens produce the same model state.
    // The engine puts into it everything OUTSIDE the tokens that changes the state (KV and recurrent state): the model file's
    // identity, the profile's and the template's, the KV number format, and the adapter set of the request. Sampling settings
    // are never in it.
    const char *state_key;
    // The slot report, on every LAST event of a turn (ENG_DONE, also a cancelled one, and ENG_ERROR): the slot that the engine
    // holds afterwards, valid until the next engine_next. slot_tokens are every token that the state now holds, in order: the
    // prompt, and the generated tokens that were fed back. n_slot_tokens is -1 when the state is unknown or was cleared (the
    // server then starts over next time). points are the restore points that the engine now holds, ascending, each at most
    // n_slot_tokens; there are none with ENG_TRIM_NONE and ENG_TRIM_ANY. After a cancel or an error the report is the last
    // CONSISTENT state: the tokens that have really been processed into the state. If a cancel comes in the middle of the
    // prompt after two of four batches, it is `keep` plus the tokens of those two batches, never the planned length.
    const engine_token *slot_tokens;
    int64_t n_slot_tokens;
    const size_t *points;
    size_t n_points;
    const char *stop_sequence;        // ENG_DONE: the string of engine_request.stop that ended the answer, or NULL
    int error_status;                 // the HTTP status, if no part of the answer has been sent yet
    const char *error_type, *error_message, *error_hint;  // as in docs/dev/server-api.md
} engine_event;

typedef enum { ENG_STARTING, ENG_LOADING, ENG_READY, ENG_CACHE_RELEASED } engine_state;

typedef struct {
    int64_t time;  // seconds since 1970
    const char *kind;  // "grow", "shrink", "release" or "drop-points" (size_bytes: then what the restore points still hold)
    int64_t size_bytes;
} engine_cache_event;

// The fields of GET /v1/sluice/status and of the model's entry in GET /v1/models. A negative number or a NULL means that
// there is no value. "busy" and the queue are the server's to add.
typedef struct {
    engine_state state;
    const char *model_file, *quantization, *sha256;
    // context_limit is what the slot can really hold: context_configured (the -c of the run), or less where the model's device cannot attend that far (the GPU's attention reach).
    // Clients size their conversations by it. context_configured is 0 or less when the engine does not say.
    int64_t context_used, context_limit, context_configured;
    double generation_live, generation_last, prompt_last;  // tokens/s
    int64_t cache_size_bytes, cache_target_bytes;
    double cache_hit_rate;  // percent
    int64_t cache_hits, cache_misses, cache_bytes_read; // cumulative expert cache counters; negative: unavailable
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
    // The restore points of the slot: how many it holds, the bytes they hold now, the byte budget (config key restore_points_mib) and the bytes of one. Negative: no value.
    int64_t restore_points, restore_points_bytes, restore_points_budget_bytes, restore_point_bytes;
    // The memory governor, when one runs (else all -1): the process's target, the smallest cache it goes to, the shrink and grow steps it has made, and the restore points it has taken
    // back. cache_target_bytes is the budget it gives the expert cache; cache_events keeps the last actions (kind "shrink", "grow", "release" or "drop-points").
    int64_t governor_target_bytes, governor_min_bytes, governor_shrinks, governor_grows, restore_points_dropped;
} engine_status;

// 0, or -1 if a turn is running, the engine cannot take the request, or the resume fields break their rules (no tokens,
// keep >= n_tokens, FRESH with keep > 0; the server then answers 500).
int engine_start(engine *e, const engine_request *r);
// Asks for the number of tokens of the prompt that this request would make; an ENG_COUNT with this id answers. 0, or -1 if
// it cannot be taken (no event then follows). The request stays valid and unchanged until that event or engine_destroy.
// The engine renders and tokenizes on a thread of its own (see "Tokenization is not the worker's work" above), never on the
// caller's thread and never on the worker that computes a turn, and generates nothing. A count must not wait for a running turn to
// end, and must not change what that turn does; it may only read what is fixed at load (template, tokenizer, profile). It is
// called once the model is loaded.
int engine_count(engine *e, const engine_request *r, uint64_t id);
// Tokens and the state key. Asks for the tokens of the prompt that this request would make, and the key of the state they
// produce; an ENG_TOKENS with this id answers. 0, or -1 if the request cannot be taken (no event then follows). The threading
// rules are those of engine_count and of the section above: on an engine thread of its own (a pool) and never on the caller's
// thread or the worker, without waiting for a running turn and without changing it, reading only what is fixed at load; the request stays valid and unchanged until the event or
// engine_destroy; it generates nothing. engine_count must give exactly n_tokens of engine_tokenize for the same request. The server
// core waits for the tokens before it starts a turn, so a count that is still running (a long prompt) must not hold up a
// tokenization: the engine answers tokenizations on a path of their own, or at least before the counts that came later.
int engine_tokenize(engine *e, const engine_request *r, uint64_t id);
// What the engine can do with its state: fixed after load.
engine_trim engine_trim_kind(const engine *e);
// Asks the running turn to stop at the next piece; it still ends with an event. No effect without a turn.
void engine_cancel(engine *e);
int engine_fd(const engine *e);
// 1 and the oldest event, whose strings live until the next call; 0 if none waits.
int engine_next(engine *e, engine_event *ev);
// Re-rendering (a note for the real engine). The next request renders the previous answer from its messages. If the template
// renders it differently from the tokens that were generated (for example a template that drops the thinking of earlier
// turns), the prompts diverge at that message, and reuse stops there. The engine does not hide this: the server's comparison
// of tokens finds it.
//
// A snapshot; its pointers live until the next call.
void engine_get_status(engine *e, engine_status *s);

typedef struct {
    int n_layers;
    int n_experts;
    int slots_used;
    int slots_total;
    // Pointers valid until the next engine_get_experts() call on this engine.
    const uint8_t *tier;    // [n_layers * n_experts]: 0=RAM, 1=NVMe, 2=prefetched, 3=pinned
    const uint32_t *routed; // [n_layers * n_experts]: lookups since last snapshot
    const uint32_t *misses; // [n_layers * n_experts]: NVMe misses since last snapshot
} engine_experts;

// Opt-in active-expert telemetry toggle (0 = off, zero hot-path overhead; 1 = on).
void engine_set_experts_telemetry(engine *e, int on);
// Fills *out with a snapshot (resetting routed/misses deltas when reset != 0).
// Returns 0 on success, -1 if this engine has no routed experts (or model is loading).
int engine_get_experts(engine *e, engine_experts *out, int reset);

// The preset names, ended by NULL; they live as long as the engine.
const char *const *engine_presets(const engine *e);
// Stops any turn, ends the worker and frees everything.
void engine_destroy(engine *e);

#endif
