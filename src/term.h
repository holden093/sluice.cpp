#pragma once
#include <signal.h>
#include <stddef.h>
#include <stdint.h>

// The terminal for the interactive UI: restore, signals, raw mode, and key decoding. See term.c.

// ---- state, signals, restore
extern volatile sig_atomic_t term_int;   // set by the SIGINT handler (a UI that reads Ctrl-C as a key never sets it)
extern volatile sig_atomic_t term_winch; // set by the SIGWINCH handler
void term_wr(const char *s, size_t n);   // write(1) the whole buffer
void fmt_int(char *out, size_t n, long v); // 1234567 -> "1,234,567"
int term_geometry(int *rows, int *cols); // the window size of stdout; 0 when unreadable or too small
char *term_clean(const char *s, size_t n, int multiline, int max_cells); // outside text made safe for the terminal (controls, DEL, C1, invalid UTF-8 -> U+FFFD), cut to max_cells (> 0) on a character boundary; malloc'd
int term_text_cells(const char *s);  // the width in cells of such text
int term_u8dec(const unsigned char *p, size_t n, uint32_t *cp); // length of the UTF-8 sequence at p (1-4) and its code point, 0 incomplete, -1 invalid
typedef struct { int last_emoji, joined; } term_wstate; // start every logical line as {0, 0}
int term_cell_width(uint32_t cp, term_wstate *st); // the width of the next code point of a line, with the emoji-cluster rule (a ZWJ joins two emoji into one cell pair)

// Self-pipe, signal handlers (fatal: restore, optional fatal hook, then re-raise; SIGINT and SIGWINCH: flag plus a byte in the pipe that term_wait polls) and atexit(term_restore).
void term_init(void);
// Optional async-signal-safe cleanup callback run by the fatal-signal handler after term_restore() and before re-raising. Passing NULL clears it.
void term_set_fatal_hook(void (*fn)(void));
// Retained no-op stub called by src/chat.c around turns (the old idle callbacks were removed with the legacy terminal UIs).
void term_idle_busy(int busy);
// What a UI needs undone when the program ends, however it ends. A slot holds a byte string (the bar's scroll-region reset, later the alternate
// screen); term_restore() writes every armed slot in registration order after raw mode and bracketed paste are off, and disarms it.
// term_restore_set may be called again to replace the bytes (a resize) even while the slot is armed: the new bytes go into a second buffer and one
// store switches to it, so a fatal-signal handler (even one running on another thread) writes a complete old or a complete new string; two
// calls during one handler run are not covered. All of term_restore is async-signal-safe.
int term_restore_register(void);
int term_restore_set(int id, const char *seq, size_t len); // 0, or -1 (nothing changed) when len is over 96 bytes
void term_restore_arm(int id);
void term_restore(void);
// Full-screen UIs: from now on stderr goes to an in-memory file, and term_restore() writes what it holds to the real stderr after the restore slots, so a die()
// message or a warning shows on the normal screen once the alternate screen is left.
void term_capture_stderr(void);
// Keeps the captured stderr bounded: when it holds more than 128 KiB, only the last 64 KiB stay and the cut is counted (the replay says how much); call it from the UI's tick.
void term_stderr_trim(void);

// ---- raw mode and keys
void term_raw_enter(void); // raw mode and bracketed paste on (the first call), ISIG off: Ctrl-C is the byte 0x03
const unsigned char *term_queue(size_t *n); // the queued input bytes (valid until the next call that reads or consumes)
void term_discard(size_t n);                // drops the first n queued bytes
void term_unread(const char *d, size_t n);  // puts bytes in front of the queue
size_t term_partial_len(void); // length of the incomplete sequence at the front of the queue (what a stale one drops)
int term_pending(void); // bytes are queued that term_key_decode has not consumed
int term_wait(int timeout_ms); // waits for input or the signal pipe: 1 bytes were queued, 0 timeout or a signal, -1 end of input

typedef enum {
    TK_NONE,       // bytes were consumed that mean nothing
    TK_MORE_ESC,   // an escape sequence is not complete yet (nothing consumed)
    TK_MORE_UTF8,  // a UTF-8 character is not complete yet (nothing consumed)
    TK_CHAR,       // a printable character: cp
    TK_UP, TK_DOWN, TK_LEFT, TK_RIGHT, TK_HOME, TK_END, TK_DELETE, TK_BACKSPACE,
    TK_ENTER, TK_NEWLINE, // CR; LF or Alt-Enter
    TK_CTRL_C, TK_CTRL_D, TK_KILL /* Ctrl-U */, TK_REDRAW /* Ctrl-L */,
    TK_PASTE_BEGIN,       // ESC [ 200 ~: the pasted text follows, up to ESC [ 201 ~
    TK_PGUP, TK_PGDN,     // ESC [ 5 ~ and ESC [ 6 ~
    TK_PASTE_END,         // ESC [ 201 ~ met as a key (a UI that polls keys while a reply streams)
    TK_CTRL_T, TK_CTRL_P, TK_CTRL_R, // 0x14, 0x10, 0x12
    TK_F1,                // ESC O P or ESC [ 11 ~
    TK_CTRL_HOME, TK_CTRL_END, // ESC [ 1 ; 5 H and F
    TK_MOUSE,             // SGR mouse report ESC [ < b ; x ; y M|m (only arrives when the UI turned mouse reporting on): mb, mx, my, mrel in the term_key
    TK_ESC,               // a lone Escape (reported by callers after waiting briefly for a sequence)
    TK_TAB, TK_SHIFT_TAB, // 0x09 and ESC [ Z
    TK_CTRL_A, TK_CTRL_E, // 0x01, 0x05 (line start / end)
    TK_CTRL_W, TK_CTRL_Y, TK_CTRL_Z, // 0x17, 0x19, 0x1a (word kill, yank, undo)
    TK_CTRL_LEFT, TK_CTRL_RIGHT,     // ESC [ 1 ; 5 D / C (word navigation)
    TK_ALT_LEFT, TK_ALT_RIGHT,       // ESC [ 1 ; 3 D / C (word navigation)
    TK_ALT_B, TK_ALT_F, TK_ALT_D,    // ESC b / f / d (word nav / forward delete)
    TK_ALT_BACKSPACE,                // ESC 0x7f / ESC 0x08 (word delete backward)
    TK_CTRL_U = TK_KILL              // alias for Ctrl-U (kept at end so enum values do not shift)
} term_key_kind;
typedef struct { uint32_t cp; int mb, mx, my, mrel; } term_key; // mb: the SGR button code (0 left, 64 wheel up, 65 wheel down; +4 shift, +8 alt, +16 ctrl), mx and my: 1-based cell, mrel: a release
term_key_kind term_key_decode(term_key *k); // consumes one key from the input queue; call with queued input only (after term_wait returned 1)
