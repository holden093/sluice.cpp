#pragma once
#include "model.h"
#include "profile.h"
#include "sampler.h"
#include "tokenizer.h"
#include "tools.h"

// Turn logic and conversation template rendering, with no terminal UI in it: shared by the server's real engine (chat_render_messages),
// one-shot chat prompts in src/main.c (chat_render_prompt), and the multi-turn parity tests (chat_new / chat_run_turn).
typedef struct {
    model *m;
    tokenizer *tk;
    sampler *smp;
    sampler_scored *sbuf;
    float *logits;
    settings *st;          // the settings in force
    const char *preset;    // the preset name, or NULL
    const char *system;    // the system prompt, or NULL
    int n_ctx, n_ubatch, n_predict;
    int draft_max;         // as loaded: drafting and the cache keep what was loaded
    size_t cache_mib;      // as loaded
    double draft_p_min;
    int draft_cost;        // --draft-cost on: the depth of each drafting step comes from the cost model (draft_max is the bound); 0: always draft_max
    int ignore_eos, stats; // stats: one line per turn on stderr
    int status;            // unused legacy field kept zero-initialized by callers
    int (*set_preset)(void *ctx, const char *name, settings *out, char *err, size_t errsz);
    void *set_preset_ctx;
} chat_cfg;

typedef enum { CHAT_OUT, CHAT_ERR } chat_msg_kind; // a message for the normal output (stdout) or for the error output (stderr); the text ends with its newline
typedef enum {
    CHAT_THINK_BEGIN,        // a thinking block starts and is shown
    CHAT_THINK_BEGIN_HIDDEN, // a thinking block starts and is hidden
    CHAT_THINK_END,          // the token that closes a shown block was just delivered
    CHAT_THINK_CUT,          // the reply ended inside a shown block
} chat_think_ev;

typedef struct {
    void *u;
    void (*token)(void *u, const char *piece, size_t n, int hidden); // the text of one generated token; hidden: it belongs to a hidden thinking block
    void (*think)(void *u, chat_think_ev ev);
    void (*reply_end)(void *u);                                      // the reply and the assistant suffix are done: the line break after the reply
    void (*message)(void *u, chat_msg_kind kind, const char *text);
    void (*status)(void *u);                                         // a tick from the prefill and generation loops (every batch, every token)
    void (*turn_end)(void *u, int dropped);                          // a turn ran (completed, stopped, or dropped by Ctrl-C); not called for a refused turn
    int (*interrupted)(void *u);                                     // nonzero while a Ctrl-C is pending
    void (*interrupt_clear)(void *u);                                // the pending Ctrl-C has been taken
    void (*new_conversation)(void *u);                               // started a new conversation
    // Tool calling (only called when tools are active: profile supports them and tools_configure enabled them). n numbers the calls of the session from 1.
    void (*tool_call)(void *u, int n, const char *summary);
    int (*tool_approve)(void *u, const tool_call *c, const char *why, const char *cls);
    void (*tool_result)(void *u, int n, const char *summary, const char *result, int status, int user);
} chat_ui;

// What one run of chat_run_turn used, in tokens (not pieces), filled by every turn and read with chat_last_usage.
typedef struct {
    long prompt_tokens, cached_tokens, completion_tokens;
    double prefill_s, gen_s;
    int passes;
} chat_usage;

typedef struct chat {
    chat_cfg *c;
    chat_ui ui;
    char *system;
    int show_think, in_think, think_end, turns, sess_turns;
    long sess_prompt, sess_gen;
    double sess_prefill_s, sess_gen_s, last_prefill_tps, last_gen_tps;
    uint64_t drafted, accepted;
    struct draft_ctl *dctl;
    int live;
    double live_t0;
    int live_n;
    int int_local;
    int hook_turn, hook_last, attempts;
    model_state *saved;
    int test_interrupt_after;
    char *hint_preset;
    tool_parser *tp;
    char *always[16];
    int n_always, tool_n, last_why, tool_turn_calls;
    size_t tool_turn_bytes;
    chat_usage usage;
} chat;

// The text of the first message of a conversation (first = 1) or a later one with the template pieces of the profile around it; NULL with err on a profile that lacks pieces.
char *chat_render_prompt(const settings *st, const char *system, const char *tools_block, int first, const char *text, char *err, size_t errsz);
// A whole conversation, for the server's engine (docs/dev/server-api.md): chat_render_messages gives the text that the turns of this file would have fed the model for it.
typedef struct {
    const char *name;
    size_t n;
    const char *const *k, *const *v;
} chat_call;
typedef struct {
    const char *role; // "system", "user", "assistant" or "tool"
    const char *content, *reasoning; // reasoning: an assistant's thinking, or NULL (the message then renders as an answer given with thinking off)
    const chat_call *calls;
    size_t n_calls;
    const size_t *image_offsets; // optional ascending byte offsets in content for images (NULL when n_images == 0)
    size_t n_images;
} chat_message;
typedef struct {
    const chat_message *msgs;
    size_t n;
    const char *const *tools; // each tool as the JSON object that the tools block carries
    size_t n_tools;
    const char *prefill;      // the text the answer begins with, or NULL
    int force_call;           // the answer starts with the profile's opener of a call, and with force_name's function when that is set
    const char *force_name;
} chat_conversation;
char *chat_render_messages(const settings *st, const chat_conversation *c, char *err, size_t errsz);
chat_usage chat_last_usage(const chat *ch);

chat *chat_new(chat_cfg *c, const chat_ui *ui);
void chat_free(chat *ch);
void chat_run_turn(chat *ch, const char *text);
void chat_new_conversation(chat *ch);
