#pragma once
#include <signal.h>
#include <stddef.h>
#include <stdint.h>

// The terminal for the interactive modes: restore, signals, raw mode, keys and the line editor. See term.c.

// ---- state, signals, restore
extern volatile sig_atomic_t term_int;   // set by the SIGINT handler (a UI that reads Ctrl-C as a key never sets it)
extern volatile sig_atomic_t term_winch; // set by the SIGWINCH handler
void term_wr(const char *s, size_t n);   // write(1) the whole buffer
void fmt_int(char *out, size_t n, long v); // 1234567 -> "1,234,567"
int term_geometry(int *rows, int *cols); // the window size of stdout; 0 when unreadable or too small
int term_winsize(int *rows, int *cols);  // the window size of stdout as reported (0 0 included); 0 when the ioctl fails
char *term_clean(const char *s, size_t n, int multiline, int max_cells); // outside text made safe for the terminal (controls, DEL, C1, invalid UTF-8 -> U+FFFD), cut to max_cells (> 0) on a character boundary; malloc'd
int term_text_cells(const char *s);  // the width in cells of such text
int term_bar_fit(char f[][96], int n, int cols, int *used); // how many of the first n status-bar fields fit in cols cells (a space before, ' | ' between, a space after; cells, not bytes); *used: their width without the two end spaces
int term_u8dec(const unsigned char *p, size_t n, uint32_t *cp); // length of the UTF-8 sequence at p (1-4) and its code point, 0 incomplete, -1 invalid
int term_cpw(uint32_t cp);               // display width of a code point: 0, 1 or 2
typedef struct { int last_emoji, joined; } term_wstate; // start every logical line as {0, 0}
int term_cell_width(uint32_t cp, term_wstate *st); // the width of the next code point of a line, with the emoji-cluster rule of the editor (a ZWJ joins two emoji into one cell pair)

// Self-pipe, signal handlers (fatal: restore, optional fatal hook, then re-raise; SIGINT and SIGWINCH: flag plus a byte in the pipe the prompt polls) and atexit(term_restore).
void term_init(void);
// Optional async-signal-safe cleanup callback run by the fatal-signal handler after term_restore() and before re-raising. Passing NULL clears it.
void term_set_fatal_hook(void (*fn)(void));
// Idle callbacks (E5.2): after `seconds` without input while no turn is running (term_idle_busy), on_idle(ctx) is called once, from the wait for input; the first input
// byte after it calls on_active(ctx) once (before the byte is handled), so work that takes a moment (regrowing the expert cache) overlaps the typing. seconds 0: off.
void term_idle_set(double seconds, void (*on_idle)(void *), void (*on_active)(void *), void *ctx);
void term_idle_busy(int busy); // 1 while a turn runs; 0 restarts the idle clock
int term_busy(void);            // a turn is running (term_idle_busy(1))
void term_bg_set(int (*step)(void *), void *ctx); // background work while the UI waits for input, never during a turn (see term.c)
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
void term_raw_pause(void); // ISIG back on: Ctrl-C is a SIGINT again (during a reply)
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
    TK_PGUP, TK_PGDN,     // ESC [ 5 ~ and ESC [ 6 ~ (the full-screen UI scrolls with them; the line editor ignores them)
    TK_PASTE_END,         // ESC [ 201 ~ met as a key (a UI that polls keys while a reply streams)
    TK_CTRL_T, TK_CTRL_P, TK_CTRL_R, // 0x14, 0x10, 0x12 (the line editor ignores them)
    TK_F1,                // ESC O P or ESC [ 11 ~
    TK_CTRL_HOME, TK_CTRL_END, // ESC [ 1 ; 5 H and F (the line editor takes them as Home and End)
    TK_MOUSE,             // SGR mouse report ESC [ < b ; x ; y M|m (only arrives when the UI turned mouse reporting on): mb, mx, my, mrel in the term_key
    TK_ESC,               // a lone Escape: only the line editor's 50 ms timeout reports it, to the UI key hook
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

// ---- the line editor
typedef struct {
    void (*winch)(void); // the window was resized (called with term_winch set): redraw whatever the UI owns
    int (*cols)(void);   // the window width the editor wraps at (under 11: 80)
    // Optional (the full-screen UI): the editor does not draw itself but hands the UI its rows. `rows` is the input as bytes: the prompt, the items (labels
    // in cyan), every row break as "\r\n" (a typed newline is followed by the continuation prompt ". ", a wrap by nothing); nrows rows in all; the cursor is on row
    // crow (0-based), column ccol (0-based).
    void (*draw)(const char *rows, size_t n, int nrows, int crow, int ccol);
    // Optional: sees every decoded key before the editor does (k: its code point or mouse report; TK_ESC: only the 50 ms timeout of a lone Escape, with an empty k); returns 1 when it took the key. input_len: the items in the editor.
    int (*key)(term_key_kind kind, const term_key *k, size_t input_len);
    // Optional: a message of the editor (a /file error, the paste cut note; text ends with a newline) goes here instead of stderr.
    void (*note)(const char *text);
} term_ui;
void term_set_ui(const term_ui *ui);
void term_use_editor(int on); // 1: lines come from the built-in editor (stdin and stdout are terminals, the bar's escape sequences are on); 0: plain line input
// A whole message: a line, joined with the following ones while it ends in a typed backslash, or a block between typed lines of """. NULL at end of
// input, or with *interrupted set when Ctrl-C arrived at the prompt. *is_command: the first character was typed '/'.
char *term_read_message(int tty, int *interrupted, int *is_command);
void term_paste_new_conversation(void);
int term_paste_find(long n, const char **text, size_t *len);
const char *term_paste_label(long n); // the label of paste or file #n, NULL when there is none
void term_number_files(int on);       // 1: /file chips are numbered like pastes (the --tui UI); 0 (default): -i's unnumbered labels
// The last message of term_read_message as it looked in the box: each paste or file as its label. NULL when it had none (plain line input) or no message was read.
const char *term_message_display(void);
void term_free(void);
