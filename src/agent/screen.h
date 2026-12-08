// The chat screen as data: what is shown, and the frame that shows it. No terminal input or output here (ui.h does that).
// All text that is not the program's own (replies, the model's name, paths, what was typed) is made safe with term_clean.
#ifndef SLUICE_AGENT_SCREEN_H
#define SLUICE_AGENT_SCREEN_H

#include <stddef.h>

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

typedef enum { ENTRY_USER, ENTRY_REPLY, ENTRY_THOUGHT, ENTRY_NOTE } entry_kind;

typedef struct {
    entry_kind kind;
    char *text;
    size_t len, cap;
    int tokens;  // ENTRY_THOUGHT: pieces received
    int open;    // ENTRY_THOUGHT: unfolded
    // the rows made last time, and what they were made from
    rows made;
    int made_width, made_open, made_tokens;
    size_t made_len;
} entry;

typedef struct {
    // the header; NULL or negative: left out
    const char *project;
    int rules;  // of AGENTS.md; -1 if there is no such file
    int remote;
    const char *model, *thinking;
    long long context_used, context_limit;
    double speed;  // tokens/s
    // the conversation
    entry *e;
    size_t n, cap;
    long top;    // the first row shown, while not following
    int follow;  // the end is shown and stays shown
    // the input box
    const char *input;  // "" or UTF-8 with newlines
    size_t cursor;      // a byte offset into input
    const char *hint;  // items, one per line; those that do not fit are left out from the right
    // of the last frame
    int pane_height;
    long *shown;  // for each row of the pane, the entry whose first row it is, or -1
    int shown_n;
} view;

void view_init(view *v);
void view_free(view *v);
entry *view_add(view *v, entry_kind kind, const char *text, size_t len);  // NULL without memory
void entry_append(entry *e, const char *text, size_t len);
// The whole screen as one string to be written at once. NULL without memory.
char *view_frame(view *v, int width, int height, size_t *len);
// Rows up (negative) or down; reaching the end follows it again.
void view_scroll(view *v, long by);
// The entry that begins on this row of the screen (counted from 1) in the last frame, or -1.
long view_entry_at(const view *v, int screen_row);

#endif
