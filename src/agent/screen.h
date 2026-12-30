// The chat screen as data: what is shown, and the frame that shows it. No terminal input or output here (ui.h does that).
// All text that is not the program's own (replies, the model's name, paths, what was typed) is made safe with term_clean.
#ifndef SLUICE_AGENT_SCREEN_H
#define SLUICE_AGENT_SCREEN_H

#include <stddef.h>

// How the screen is drawn.
typedef struct {
    int colour;      // 0 none (bold and reverse only), 256, or 24 (truecolour)
    int light;       // the "Warm Paper" palette instead of "Slate & Sage"
    int ascii;       // ASCII characters only
    int transparent; // no opaque canvas background; native terminal background shines through
} look;

int theme_known(const char *name);  // "dark", "light" or "auto"
// From the theme's name, the --ascii flag and the environment (NO_COLOR, TERM, COLORTERM, COLORFGBG, the locale).
look look_detect(const char *theme, int ascii);
// The look used by the layout functions; view_frame sets the view's own.
void layout_look(const look *l);

// What colour says. Without colour the same is said by a tag in words.
typedef enum {
    TONE_PLAIN,
    TONE_OK,
    TONE_WARN,
    TONE_ERR,
    TONE_ACTION,    // an approval is waiting
    TONE_ELEVATED,  // other rights are asked for
    TONE_SYSTEM,    // system access
    TONE_ADDED,     // lines a change adds
    TONE_REMOVED,
    TONE_COUNT
} tone;

// the tag of a tone, "" for TONE_PLAIN; n: the number of lines of TONE_ADDED and TONE_REMOVED
void tone_tag(tone t, long n, char *out, size_t size);

typedef enum {
    G_PROMPT, G_CLOSED, G_OPEN, G_RULE, G_BULLET, G_CODE_TOP, G_CODE_END, G_CODE_BAR, G_CUT, G_DOTS, G_DOT,
    G_OK, G_FAIL, G_BUSY, G_HALF, G_WARN, G_ARROW, G_COUNT
} glyph_id;

const char *glyph(glyph_id g, int ascii);

#define NARROW_BELOW 68  // columns: under this the header is one line, the margins 1 cell, and buttons stand one per row

// Rows of a given width, each a string with its own colour sequences.
typedef struct {
    char **p;
    size_t n, cap;
} rows;

void rows_free(rows *r);
// A reply: headings, lists, fenced code (cut at the edge, not wrapped), `code`, **bold**, *italic*; other text wrapped.
void layout_markdown(rows *out, const char *text, size_t len, int width);
// Text as it is, wrapped; first begins the first row, next every later one.
void layout_plain(rows *out, const char *text, size_t len, int width, const char *first, const char *next, const char *style);

typedef enum { ENTRY_USER, ENTRY_REPLY, ENTRY_THOUGHT, ENTRY_NOTE, ENTRY_TOOL, ENTRY_ASK } entry_kind;

// what an approval card asks for
// ASK_ELEVATED asks nothing: it shows a command that is never run.
typedef enum { ASK_EDIT, ASK_READ, ASK_UNDO, ASK_COMMAND, ASK_SYSTEM, ASK_ELEVATED } ask_kind;

#define CARD_LINES 40  // of a result shown in an open card
#define CHANNEL_USER 1    // the user's service manager and session bus
#define CHANNEL_SYSTEM 2  // the system bus
#define NET_OFF "network off: kernel lacks Landlock abstract-socket scope"
#define CARD_WHY 300   // bytes of the model's reason shown on an approval card
#define AC_MAX_SHOW 6  // max visible rows in the inline autocomplete popup

typedef struct {
    const char *label;
    const char *desc;
} ac_view_item;

typedef struct {
    entry_kind kind;
    char *text;
    size_t len, cap;
    int tokens;  // ENTRY_THOUGHT: pieces received
    int open;    // ENTRY_THOUGHT, ENTRY_TOOL: unfolded
    // ENTRY_TOOL (text holds the result): what was done, why it failed or what it found
    char *title, *note;
    long first_line, last_line, ms;  // 0, 0, -1: not said
    int failed;
    int output;  // ENTRY_TOOL: the card of a command, whose result the pager shows
    // ENTRY_ASK: title is the target, note the reason, text the diff
    ask_kind ask;
    int creates, hidden;
    int channels;  // ASK_SYSTEM: CHANNEL_*, the buses asked for
    long added, removed;
    tone tone;   // ENTRY_NOTE
    // the rows made last time, and what they were made from
    rows made;
    int made_width, made_open, made_tokens;
    size_t made_len;
    int made_look, made_tone, made_height;
} entry;

typedef struct {
    // the header; NULL or negative: left out
    const char *project;
    int rules;  // of AGENTS.md; -1 if there is no such file
    const char *rules_error;  // or why the file cannot be read
    look look;
    int remote;
    int chat_mode;       // 1: plain chat mode (no AGENTS.md or project chrome)
    const char *app_name;  // header title ("sluice-agent", "sluice-cli", or "sluice"); NULL -> "sluice-agent"
    const char *name;  // what the header calls the agent ("Gideon")
    const char *model, *thinking;
    long long context_used, context_limit;
    double speed;  // tokens/s of the last answer
    const char *state;       // the server's state, or NULL
    double speed_live;       // tokens/s of the answer that is coming, or negative
    double speed_prompt;     // encode/prefill tokens/s of the last turn, or negative
    double cache_hit;        // percent of the experts found in memory, or negative
    // Client-side telemetry fallbacks (used in main-screen footer when /v1/sluice/status is absent).
    long long local_ctx_used, local_ctx_limit;
    double local_speed_gen, local_speed_live;
    int compact_at, compact_auto;
    long long compact_reserve;
    int status_unavailable;  // the status could not be had: the header says so
    const char *drawer;      // the lines of the drawer under the header, or NULL when it is closed
    // the conversation
    entry *e;
    size_t n, cap;
    long top;    // the first row shown, while not following
    int follow;  // the end is shown and stays shown
    // the input box
    const char *input;  // "" or UTF-8 with newlines
    size_t cursor;      // a byte offset into input
    const char *hint;  // items, one per line; those that do not fit are left out from the right
    // inline autocomplete popup above the input box (optional)
    const ac_view_item *ac_items;
    size_t ac_n, ac_sel;
    // optional live spinner shown below the conversation while waiting or running tools (main-screen mode)
    const char *spinner;
    // optional dimmed placeholder shown inside an empty idle composer (main-screen mode)
    const char *placeholder;
    // shown over everything while set: a diff or a list, from modal_top on
    const char *modal_title, *modal_text;
    long modal_top;
    int modal_plain;         // the text is not a diff
    const char *modal_find;  // the text searched for (plain only), or NULL
    int modal_seek;          // go to the next match: 1 from the top line on, 2 after it
    int modal_missed;        // the last search found nothing
    long modal_hit;          // the line of the last match, or -1
    // the card whose first row is waited for (an entry, or -1), and whether it has been on the screen
    int net_off;  // commands run without a network, and the cards say why
    const char *home_read;  // what of the home folder commands can read, or NULL
    long watch;
    int seen;
    // of the last frame
    int pane_height, header_rows;
    long *shown;  // for each row of the pane, the entry whose first row it is, or -1
    int shown_n;
    // Active 1-based inclusive mouse drag selection and plain-text copy of the last frame's rows.
    int sel_on, sel_r1, sel_c1, sel_r2, sel_c2;
    rows screen_plain;
} view;

void view_init(view *v);
void view_free(view *v);
entry *view_add(view *v, entry_kind kind, const char *text, size_t len);  // NULL without memory
void entry_append(entry *e, const char *text, size_t len);
// The card of a tool call. first and last: the lines read (0: none); ms: negative if not said.
entry *view_add_card(view *v, const char *title, const char *note, int failed, long first, long last, long ms,
                     const char *result, size_t len);
// An approval card; it takes the keys the caller gives it. view_settle makes it the card of what was done.
entry *view_add_ask(view *v, ask_kind kind, const char *path, const char *why, const char *diff, int creates, int hidden,
                    long added, long removed);
void view_settle(entry *e, const char *title, const char *note, int failed, long first, long last, long ms,
                 const char *details);
// The whole screen as one string to be written at once. NULL without memory.
char *view_frame(view *v, int width, int height, size_t *len);

// Main-screen differential renderer (native terminal scrollback, transparent background).
typedef struct {
    rows prev;
    int prev_w, prev_h;
    int hw_row;      // 0-based line index where the hardware cursor was parked in prev
    int dock_row;    // 0-based start of the composer dock in prev
    int in_modal;    // 1 while a transient alternate-screen modal is open
    int force_full;  // 1 forces a full clear + repaint on the next diff
} main_term;

void main_term_init(main_term *mt);
void main_term_free(main_term *mt);
// Builds the logical document lines for main-screen mode (no cursor-position escapes).
// Sets *cur_row, *cur_col (0-based cursor inside out->p), and *dock_row (first row of composer dock).
int view_main_lines(view *v, int width, int height, rows *out, int *cur_row, int *cur_col, int *dock_row);
// Produces the minimal ANSI update from mt->prev to curr (full repaint on width change, resize, or off-screen edit).
char *main_term_diff(main_term *mt, const rows *curr, int width, int height, int cur_row, int cur_col, int dock_row,
                     size_t *out_len);
// Erases the composer dock and restores cursor/SGR on exit while keeping the conversation in the terminal.
char *main_term_leave(const main_term *mt, size_t *out_len);

// Rows up (negative) or down; reaching the end follows it again.
void view_scroll(view *v, long by);
// The entry that begins on this row of the screen (counted from 1) in the last frame, or -1.
long view_entry_at(const view *v, int screen_row);
// Extracts plain UTF-8 text from the last frame for a 1-based inclusive selection (NULL if empty).
char *view_copy_selection(const view *v, int r1, int c1, int r2, int c2, size_t *out_len);

// The buttons of an approval card (A2): beside each other, or one per row in a narrow window.
void layout_buttons(rows *out, const char *const *labels, size_t n, int window_width);

#endif
