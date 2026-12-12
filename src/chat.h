#pragma once
#include "repl.h"
#include "tools.h"

// The turn logic of the interactive modes, with no terminal in it: a conversation on one loaded model (template pieces, prefill, generation with
// or without drafting, the state saved before every turn, the Ctrl-C rule, context limits, the commands that do not need a terminal). A UI (repl.c's
// scrolling-region bar today, the full-screen interface later) gives it the callbacks below and draws whatever they report.
// The Ctrl-C rule: Ctrl-C before the first reply token drops the turn (the state is loaded back); after it the partial reply is kept and the turn is
// closed with the assistant suffix. With drafting the reply stops at the token being handled and the rest of the accepted batch is rolled back.

typedef enum { CHAT_OUT, CHAT_ERR } chat_msg_kind; // a message for the normal output (stdout) or for the error output (stderr); the text ends with its newline
typedef enum {
    CHAT_THINK_BEGIN,        // a thinking block starts and is shown
    CHAT_THINK_BEGIN_HIDDEN, // a thinking block starts and is hidden (/think hide)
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
    int (*interrupted)(void *u);                                     // nonzero while a Ctrl-C is pending (a signal flag, or a key polled by the UI)
    void (*interrupt_clear)(void *u);                                // the pending Ctrl-C has been taken
    void (*new_conversation)(void *u);                               // /reset or /system started a new conversation
    // Tool calling (only called when tools are active: --tools is not off and the profile supports them). n numbers the calls of the session from 1.
    void (*tool_call)(void *u, int n, const char *summary);          // a call is about to run (or to be asked about): "read_file path=src/term.c"
    // 0: no, 1: yes, 2: yes, and always for this class (the same tool and kind of path) in this session. NULL: every call that needs approval is denied.
    int (*tool_approve)(void *u, const tool_call *c, const char *why, const char *cls);
    // The call is done. status: 0 ran, 1 the user said no, 2 refused (never allowed), 3 malformed or unknown. result: the text the model gets (or the error text); user: the call was
    // typed by the user with /tool, so nothing of it goes to the model.
    void (*tool_result)(void *u, int n, const char *summary, const char *result, int status, int user);
} chat_ui;

typedef struct chat {
    repl_cfg *c;
    chat_ui ui;
    char *system;
    int show_think, in_think, think_end, turns, sess_turns; // turns: in this conversation; sess_turns: since the start
    long sess_prompt, sess_gen;
    double sess_prefill_s, sess_gen_s, last_prefill_tps, last_gen_tps;
    uint64_t drafted, accepted;
    struct draft_ctl *dctl; // the depth of the draft loop (draft_ctl.h), made with the first drafting reply
    int live; // a reply is being generated
    double live_t0;
    int live_n;
    int int_local; // an interrupt raised inside chat (the test hooks)
    int hook_turn, hook_last, attempts; // SLUICE_TEST_INTERRUPT_PREFILL=K[:last]: Ctrl-C in the prefill of the K-th turn tried, after its first batch (more than one batch) or after its last batch (test only)
    model_state *saved;          // the state before every turn, restored when Ctrl-C drops the turn
    int test_interrupt_after;           // SLUICE_TEST_INTERRUPT_AFTER: acts as Ctrl-C after this many generated tokens of the first reply (test only)
    char *hint_preset;
    tool_parser *tp;             // NULL unless tools are active
    char *always[16];            // classes the user allowed for the session
    int n_always, tool_n, last_why, tool_turn_calls;
    size_t tool_turn_bytes;
} chat;

typedef struct {
    int n_past, n_ctx, ctx_pct;
    int live;          // a reply is being generated
    double gen_tps;    // live rate during a reply, else the last reply's; 0 when none
    double cache_hit;  // expert cache hit rate in percent, -1 when no lookups yet
} chat_status;

// The text of the first message of a conversation (first = 1) or a later one with the template pieces of the profile around it; NULL with err on a profile that lacks pieces.
char *chat_render_prompt(const settings *st, const char *system, const char *tools_block, int first, const char *text, char *err, size_t errsz);
chat *chat_new(repl_cfg *c, const chat_ui *ui);
void chat_free(chat *ch);
void chat_run_turn(chat *ch, const char *text);   // one user message through the model; reports through the callbacks
char *chat_split_command(char *line);             // cuts a command line at its first blank in place and returns the trimmed argument
int chat_command(chat *ch, const char *line, const char *arg); // /help /quit /exit /reset /stats /system /think /preset /tool or an unknown one; 1 to quit
void chat_new_conversation(chat *ch);
void chat_status_get(const chat *ch, chat_status *s);
// The status bar's fields in priority order (both UIs draw them): f[i] up to 96 bytes, warn[i] set when the field
// needs attention (it starts with '!'). Returns the count (at most 6).
int chat_bar_fields(const chat *ch, char f[][96], int *warn);
double chat_mem_available_gib(void);              // -1 when unreadable
int chat_gpu_state(int *mhz, int *throttled, char *reasons, size_t n); // 0 when unreadable
