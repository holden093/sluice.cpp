// One thread: the keys are read between the pieces of a reply (the client asks at least every 100 ms whether to stop).
#include "ui.h"

#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#include "client.h"
#include "paths.h"
#include "request.h"
#include "run.h"
#include "screen.h"
#include "term.h"
#include "toolrun.h"
#include "yyjson.h"

#define FRAME_MS 30       // between two frames of a streaming reply
#define ESC_MS 80         // a lone Escape is one that nothing follows
#define STATUS_TIMEOUT 2  // of the questions for the header
#define WHEEL 3
#define MAX_CALLS 64              // in one reply
#define MAX_ARGUMENTS (1u << 20)  // of one call, in bytes
#define MAX_NOTE 500              // of a reason typed for the model, in bytes

typedef struct {
    const ui_config *cfg;
    view v;
    char *input;
    size_t len, cap, cursor;
    char **history;
    long asked;  // the entry of the card that asked for the call at hand, or -1
    size_t n_history;
    long recall;  // the history entry in the box, or -1
    chat_message *talk;
    size_t n_talk, cap_talk;
    char model[200], thinking[32];
    int streaming, stop, quit, browsing, pasting, dirty;
    long thought, reply;  // entries of the reply that is arriving, or -1
    char *tools;          // the declarations sent with every request
    struct {
        char *id, *name, *arguments;
        size_t len;
    } calls[MAX_CALLS];  // the tools the arriving reply asks for, by their index
    int asked_for;       // the calls it asks for beyond MAX_CALLS
    char extra[300];     // and their names
    int big;             // the number (from 1) of a call with too many arguments, or 0
    int over;            // no call of that reply runs
    edit_session *edits;
    tool_grants grants;
    char *undone;  // what the model is to be told before the next message, one note for each undo, by newlines
    // an approval card that waits
    struct {
        int open, noting, answered;
        ask_kind kind;
        tool_answer answer;
        long long shown_at;
        long card;     // its entry, or -1
        char *draft;   // what was in the input box before the reason was typed
    } gate;
    char *modal;  // the text of the viewer, or NULL
    int searching;  // the viewer takes the text to search for
    char find[120];
    struct {
        time_t when;
        char how[96];  // how it ended, and whether it was allowed or approved
        char *line;
    } *ran;  // the commands of this session
    size_t n_ran;
    char modal_title[400];
    long long drawn_at, escape_at;
    char note_text[MAX_NOTE + 8];  // the reason typed for a no
} ui;

static long long now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

static void note(ui *u, tone t, const char *text) {
    entry *e = view_add(&u->v, ENTRY_NOTE, text, strlen(text));
    if (e) e->tone = t;
    u->dirty = 1;
}

static void draw(ui *u) {
    int height = 24, width = 80;
    term_geometry(&height, &width);
    u->v.input = u->input ? u->input : "";
    u->v.cursor = u->cursor;
    // what the keys do now, the most needed first; "Ctrl+D quit" only where Ctrl+D does quit
    char viewer[200];
    snprintf(viewer, sizeof viewer, "%s%.120s%s", u->searching ? "search: " : u->v.modal_missed ? "not found: " : "",
             u->searching || u->v.modal_missed ? u->find : "",
             u->searching ? "\nEnter find\nEsc cancel" : u->v.modal_missed ? "\nq back\n/ search" : "q back\n/ search\nn next\nPgUp/PgDn scroll");
    const int unread = u->gate.open && u->v.watch >= 0 && !u->v.seen;
    u->v.hint = u->modal && u->v.modal_plain ? viewer
                : unread && now_ms() - u->gate.shown_at >= u->cfg->approval_delay_ms
                    ? "Scroll up to read all of it\nCtrl+C stop\nPgUp/PgDn"
                : u->gate.noting  ? "Enter send the note\nEsc back"
                : u->gate.open && now_ms() - u->gate.shown_at < u->cfg->approval_delay_ms
                    ? "Keys are ignored for a moment\nCtrl+C stop"
                : u->gate.open ? "Waiting for your answer\nCtrl+C stop\nPgUp/PgDn scroll"
                : u->streaming  ? "Ctrl+C stop\nPgUp/PgDn scroll"
                : u->browsing ? "t thinking\nany other key types\nPgUp/PgDn scroll"
                : u->len      ? "Enter send\nAlt+Enter new line\nPgUp/PgDn scroll"
                              : "Ctrl+D quit\nEnter send\nAlt+Enter new line\nEsc t thinking\nPgUp/PgDn scroll";
    size_t len;
    const int seen = u->v.seen, missed = u->v.modal_missed;
    char *frame = view_frame(&u->v, width, height, &len);
    if (frame) term_wr(frame, len);
    free(frame);
    u->dirty = seen != u->v.seen || missed != u->v.modal_missed;  // the hint then says something else
    u->drawn_at = now_ms();
    u->v.hint = NULL;  // it may point into this frame's buffer
}

// ---- the input box

static void set_input(ui *u, const char *text) {
    const size_t n = strlen(text);
    if (n + 1 > u->cap) {
        char *p = realloc(u->input, 2 * n + 64);
        if (!p) return;
        u->input = p;
        u->cap = 2 * n + 64;
    }
    memcpy(u->input, text, n + 1);
    u->len = u->cursor = n;
}

static void insert(ui *u, const char *s, size_t n) {
    if (u->len + n + 1 > u->cap) {
        size_t cap = 2 * (u->len + n) + 64;
        char *p = realloc(u->input, cap);
        if (!p) return;
        u->input = p;
        u->cap = cap;
    }
    memmove(u->input + u->cursor + n, u->input + u->cursor, u->len - u->cursor);
    memcpy(u->input + u->cursor, s, n);
    u->len += n;
    u->cursor += n;
    u->input[u->len] = 0;
    u->recall = -1;
}

static void insert_char(ui *u, uint32_t cp) {
    char s[4];
    size_t n = 0;
    if (cp < 0x80) {
        s[n++] = (char)cp;
    } else if (cp < 0x800) {
        s[n++] = (char)(0xc0 | cp >> 6);
        s[n++] = (char)(0x80 | (cp & 0x3f));
    } else if (cp < 0x10000) {
        s[n++] = (char)(0xe0 | cp >> 12);
        s[n++] = (char)(0x80 | (cp >> 6 & 0x3f));
        s[n++] = (char)(0x80 | (cp & 0x3f));
    } else {
        s[n++] = (char)(0xf0 | cp >> 18);
        s[n++] = (char)(0x80 | (cp >> 12 & 0x3f));
        s[n++] = (char)(0x80 | (cp >> 6 & 0x3f));
        s[n++] = (char)(0x80 | (cp & 0x3f));
    }
    insert(u, s, n);
}

static size_t before(const ui *u, size_t at) {
    if (at) at--;
    while (at && ((unsigned char)u->input[at] & 0xc0) == 0x80) at--;
    return at;
}

static size_t after(const ui *u, size_t at) {
    if (at < u->len) at++;
    while (at < u->len && ((unsigned char)u->input[at] & 0xc0) == 0x80) at++;
    return at;
}

static void erase(ui *u, size_t from, size_t to) {
    if (!u->len) return;
    memmove(u->input + from, u->input + to, u->len - to + 1);
    u->len -= to - from;
    u->cursor = from;
    u->recall = -1;
}

static size_t line_start(const ui *u, size_t at) {
    while (at && u->input[at - 1] != '\n') at--;
    return at;
}

static size_t line_end(const ui *u, size_t at) {
    while (at < u->len && u->input[at] != '\n') at++;
    return at;
}

// Up and Down: through the history while the box is empty or shows a part of it, else between the lines of the input.
static void up_down(ui *u, int up) {
    if (!u->len || u->recall >= 0) {
        long next = u->recall < 0 ? (up ? (long)u->n_history - 1 : -1) : u->recall + (up ? -1 : 1);
        if (up && next < 0) return;
        if (next >= (long)u->n_history) next = -1;
        set_input(u, next < 0 ? "" : u->history[next]);
        u->recall = next;
        return;
    }
    const size_t start = line_start(u, u->cursor), column = u->cursor - start;
    size_t to;
    if (up) {
        if (!start) return;
        to = line_start(u, start - 1);
    } else {
        to = line_end(u, u->cursor);
        if (to == u->len) return;
        to++;
    }
    const size_t end = line_end(u, to);
    u->cursor = to + column < end ? to + column : end;
    while (u->cursor > to && ((unsigned char)u->input[u->cursor] & 0xc0) == 0x80) u->cursor--;
}

static void remember(ui *u, const char *text) {
    char **h = realloc(u->history, (u->n_history + 1) * sizeof *h);
    if (!h) return;
    u->history = h;
    if ((h[u->n_history] = strdup(text))) u->n_history++;
}

static int folds(const entry *e) { return e->kind == ENTRY_THOUGHT || e->kind == ENTRY_TOOL; }

// all thoughts and cards: open if one is closed, else closed
static void toggle_thinking(ui *u) {
    int closed = 0;
    for (size_t i = 0; i < u->v.n; i++) closed |= folds(&u->v.e[i]) && !u->v.e[i].open;
    for (size_t i = 0; i < u->v.n; i++)
        if (folds(&u->v.e[i])) u->v.e[i].open = closed;
}

// the lowest card whose line is on the screen
static void toggle_card(ui *u) {
    for (int row = u->v.shown_n - 1; row >= 0; row--) {
        const long i = u->v.shown[row];
        if (i >= 0 && u->v.e[i].kind == ENTRY_TOOL) {
            u->v.e[i].open = !u->v.e[i].open;
            return;
        }
    }
}

// ---- keys

static void stop_reply(ui *u) {
    if (u->streaming) u->stop = 1;
}

static void send_message(ui *u);
static void turn(ui *u);
static void undo(ui *u);
static void send_notes(ui *u);

// ---- the viewer

static void close_modal(ui *u) {
    free(u->modal);
    u->modal = NULL;
    u->v.modal_text = u->v.modal_title = u->v.modal_find = NULL;
    u->v.modal_plain = u->v.modal_missed = u->v.modal_seek = 0;
    u->v.modal_hit = -1;
    u->searching = 0;
    *u->find = 0;
    u->dirty = 1;
}

static void open_modal(ui *u, const char *title, char *text) {  // text is taken over
    if (!text) return;
    close_modal(u);
    snprintf(u->modal_title, sizeof u->modal_title, "%s", title);
    u->modal = text;
    u->v.modal_text = text;
    u->v.modal_title = u->modal_title;
    u->v.modal_top = 0;
}

// the keys that move what is shown; 0 if k is none of them
static int scroll_key(ui *u, term_key_kind k, const term_key *tk) {
    const int page = u->v.pane_height > 2 ? u->v.pane_height - 1 : 1;
    long by = 0;
    if (k == TK_PGUP) by = -page;
    else if (k == TK_PGDN) by = page;
    else if (k == TK_HOME || k == TK_CTRL_HOME) by = -1000000000L;
    else if (k == TK_END || k == TK_CTRL_END) by = 1000000000L;
    else if (k == TK_UP) by = -1;
    else if (k == TK_DOWN) by = 1;
    else if (k == TK_MOUSE && (tk->mb == 64 || tk->mb == 65)) by = tk->mb == 64 ? -WHEEL : WHEEL;
    else return 0;
    if (u->modal)
        u->v.modal_top += by;
    else
        view_scroll(&u->v, by);
    return 1;
}

// what /changes and Ctrl+G show
static void show_changes(ui *u) {
    const size_t n = u->edits ? edit_n_changes(u->edits) : 0, size = 120 + (n + u->grants.n) * (PATH_MAX + 120) + u->n_ran * 400;
    char *text = malloc(size);
    if (!text) return;
    size_t at = 0;
    if (!n) at = (size_t)snprintf(text, size, "No file has been changed in this session.\n");
    for (size_t i = 0; i < n && at < size; i++) {
        const edit_change *c = edit_change_at(u->edits, i);
        char when[16] = "";
        struct tm tm;
        if (localtime_r(&c->when, &tm)) strftime(when, sizeof when, "%H:%M:%S", &tm);
        // a leading space keeps a name from being read as a diff line
        at += (size_t)snprintf(text + at, size - at, " %-8s %s  +%zu -%zu  %s%s\n",
                               !strcmp(c->action, "create") ? "created" : "edited", c->path, c->added, c->removed, when,
                               c->undone ? "  (undone)" : "");
    }
    for (size_t i = 0; i < u->grants.n && at < size; i++) {
        char when[16] = "";
        struct tm tm;
        if (localtime_r(&u->grants.g[i].when, &tm)) strftime(when, sizeof when, "%H:%M:%S", &tm);
        at += (size_t)snprintf(text + at, size - at, " %-8s %s/  hidden folder, read without asking  %s\n", "allowed",
                               u->grants.g[i].folder, when);
    }
    for (size_t i = 0; i < u->n_ran && at < size; i++) {
        char when[16] = "";
        struct tm tm;
        if (localtime_r(&u->ran[i].when, &tm)) strftime(when, sizeof when, "%H:%M:%S", &tm);
        at += (size_t)snprintf(text + at, size - at, " %s  %s  %.*s\n", when, u->ran[i].how,
                               (int)(strcspn(u->ran[i].line, "\n") < 240 ? strcspn(u->ran[i].line, "\n") : 240), u->ran[i].line);
    }
    open_modal(u, "Changes and commands of this session", text);
    u->v.modal_plain = 1;
}

// the output of the lowest command card on the screen, else of the last one
static void show_output(ui *u) {
    long at = -1;
    for (int row = u->v.shown_n - 1; row >= 0 && at < 0; row--) {
        const long i = u->v.shown[row];
        if (i >= 0 && u->v.e[i].kind == ENTRY_TOOL && u->v.e[i].output) at = i;
    }
    for (long i = (long)u->v.n - 1; i >= 0 && at < 0; i--)
        if (u->v.e[i].kind == ENTRY_TOOL && u->v.e[i].output) at = i;
    if (at < 0) {
        note(u, TONE_WARN, "no command has been run in this session");
        return;
    }
    const entry *e = &u->v.e[at];
    open_modal(u, e->title ? e->title : "", strdup(e->text ? e->text : ""));
    u->v.modal_plain = 1;
}

// the keys of the viewer that are not scrolling: q closes; in plain text / searches and n goes on
static void viewer_key(ui *u, term_key_kind k, const term_key *tk) {
    if (u->searching) {
        const size_t n = strlen(u->find);
        if (k == TK_CHAR && tk->cp >= 0x20 && tk->cp < 0x7f && n + 1 < sizeof u->find) {
            u->find[n] = (char)tk->cp;
            u->find[n + 1] = 0;
        } else if (k == TK_BACKSPACE && n) {
            u->find[n - 1] = 0;
        } else if (k == TK_ENTER) {
            u->searching = 0;
            u->v.modal_find = u->find;
            u->v.modal_seek = *u->find ? 1 : 0;
        }
        return;
    }
    if (k == TK_CHAR && (tk->cp | 0x20) == 'q') {
        close_modal(u);
    } else if (k == TK_CHAR && tk->cp == '/' && u->v.modal_plain) {
        u->searching = 1;
        *u->find = 0;
        u->v.modal_find = NULL;
        u->v.modal_missed = 0;
        u->v.modal_hit = -1;
    } else if (k == TK_CHAR && tk->cp == 'n' && u->v.modal_find) {
        u->v.modal_seek = 2;
    } else {
        scroll_key(u, k, tk);
    }
}

// ---- the keys of an approval card

static void answer(ui *u, tool_answer a) {
    u->gate.answer = a;
    u->gate.answered = 1;
    close_modal(u);
}

static void end_note(ui *u) {
    u->gate.noting = 0;
    set_input(u, u->gate.draft ? u->gate.draft : "");
    free(u->gate.draft);
    u->gate.draft = NULL;
}

// the reason for a no: one line in the input box
static void note_key(ui *u, term_key_kind k, const term_key *tk) {
    switch (k) {
    case TK_CHAR:
        if (u->len < MAX_NOTE) insert_char(u, tk->cp);
        break;
    case TK_BACKSPACE: erase(u, before(u, u->cursor), u->cursor); break;
    case TK_DELETE: erase(u, u->cursor, after(u, u->cursor)); break;
    case TK_KILL: erase(u, 0, u->len); break;
    case TK_LEFT: u->cursor = before(u, u->cursor); break;
    case TK_RIGHT: u->cursor = after(u, u->cursor); break;
    case TK_HOME: u->cursor = 0; break;
    case TK_END: u->cursor = u->len; break;
    case TK_ENTER:
        if (u->pasting) {  // a line end inside a paste
            insert(u, " ", 1);
            break;
        }
        snprintf(u->note_text, sizeof u->note_text, "%s", u->input ? u->input : "");
        end_note(u);
        answer(u, ANSWER_NO);
        break;
    case TK_NEWLINE:
        if (u->pasting) insert(u, " ", 1);
        break;
    case TK_PASTE_BEGIN: u->pasting = 1; break;
    case TK_PASTE_END: u->pasting = 0; break;
    default: break;
    }
}

static void gate_key(ui *u, term_key_kind k, const term_key *tk) {
    if (k == TK_CTRL_C) {  // always: it only stops
        if (u->gate.noting) end_note(u);
        u->stop = 1;
        answer(u, ANSWER_CANCELLED);
        return;
    }
    if (u->gate.noting) {
        note_key(u, k, tk);
        return;
    }
    if (scroll_key(u, k, tk)) return;
    // pasted text is never an answer
    if (k == TK_PASTE_BEGIN) u->pasting = 1;
    if (k == TK_PASTE_END) u->pasting = 0;
    if (u->pasting || k != TK_CHAR) return;
    if (now_ms() - u->gate.shown_at < u->cfg->approval_delay_ms) return;
    const uint32_t c = tk->cp | 0x20;  // either case
    if (u->modal) {
        if (c == 'q') close_modal(u);
        return;
    }
    // what cannot be seen as a whole is not approved
    if ((c == 'a' || c == 'w') && u->v.watch >= 0 && !u->v.seen) return;
    if (c == 'a') {
        answer(u, ANSWER_YES);
    } else if (c == 'w' && u->gate.kind == ASK_SYSTEM) {
        answer(u, ANSWER_WITHOUT);
    } else if (c == 'r') {
        answer(u, ANSWER_NO);
    } else if (c == 'f' && u->gate.kind == ASK_READ && u->gate.card >= 0 && u->v.e[u->gate.card].note &&
               *u->v.e[u->gate.card].note) {
        answer(u, ANSWER_FOLDER);
    } else if (c == 'n' && u->gate.kind != ASK_UNDO) {
        u->gate.draft = strdup(u->input ? u->input : "");
        set_input(u, "");
        u->gate.noting = 1;
    } else if (c == 'd' && u->gate.kind == ASK_EDIT && u->gate.card >= 0) {
        const entry *e = &u->v.e[u->gate.card];
        char title[400];
        snprintf(title, sizeof title, "%s", e->title ? e->title : "");
        open_modal(u, title, strdup(e->text ? e->text : ""));
    }
}

static void key(ui *u, term_key_kind k, const term_key *tk) {
    u->dirty = 1;
    if (u->gate.open) {
        if (!u->gate.answered) gate_key(u, k, tk);
        return;
    }
    if (u->modal) {
        if (k == TK_CTRL_C) close_modal(u), stop_reply(u);
        else viewer_key(u, k, tk);
        return;
    }
    if (u->pasting) {  // everything between the paste marks is text
        if (k == TK_PASTE_END)
            u->pasting = 0;
        else if (k == TK_CHAR)
            insert_char(u, tk->cp);
        else if (k == TK_ENTER || (k == TK_NEWLINE && u->pasting == 1))
            insert(u, "\n", 1);
        u->pasting = u->pasting ? (k == TK_ENTER ? 2 : 1) : 0;  // 2: after a CR, whose LF is the same line end
        return;
    }
    if (u->browsing && k == TK_CHAR && tk->cp == 't') {
        toggle_thinking(u);
        return;
    }
    // browsing lasts while one scrolls; anything else goes back to typing
    if (k != TK_PGUP && k != TK_PGDN && k != TK_HOME && k != TK_END && k != TK_NONE) u->browsing = 0;
    const int page = u->v.pane_height > 2 ? u->v.pane_height - 1 : 1;
    switch (k) {
    case TK_CHAR: insert_char(u, tk->cp); break;
    case TK_PASTE_BEGIN: u->pasting = 1; break;
    case TK_NEWLINE: insert(u, "\n", 1); break;
    case TK_ENTER:
        if (u->len)
            send_message(u);
        else
            toggle_card(u);
        break;
    case TK_BACKSPACE: erase(u, before(u, u->cursor), u->cursor); break;
    case TK_DELETE: erase(u, u->cursor, after(u, u->cursor)); break;
    case TK_KILL: erase(u, 0, u->len); break;
    case TK_LEFT: u->cursor = before(u, u->cursor); break;
    case TK_RIGHT: u->cursor = after(u, u->cursor); break;
    case TK_UP: up_down(u, 1); break;
    case TK_DOWN: up_down(u, 0); break;
    case TK_HOME:
        if (u->len)
            u->cursor = line_start(u, u->cursor);
        else
            view_scroll(&u->v, -1000000000L);
        break;
    case TK_END:
        if (u->len)
            u->cursor = line_end(u, u->cursor);
        else
            view_scroll(&u->v, 1000000000L);
        break;
    case TK_CTRL_HOME: view_scroll(&u->v, -1000000000L); break;
    case TK_CTRL_END: view_scroll(&u->v, 1000000000L); break;
    case TK_PGUP: view_scroll(&u->v, -page); break;
    case TK_PGDN: view_scroll(&u->v, page); break;
    case TK_CTRL_T: toggle_thinking(u); break;
    case TK_CTRL_C:
        if (u->streaming)
            stop_reply(u);
        else
            erase(u, 0, u->len);
        break;
    case TK_CTRL_D:  // as in a shell: leaves from an empty line, when nothing is running
        if (!u->len && !u->streaming)
            u->quit = 1;
        else
            erase(u, u->cursor, after(u, u->cursor));
        break;
    case TK_MOUSE:
        if (tk->mb == 64)
            view_scroll(&u->v, -WHEEL);
        else if (tk->mb == 65)
            view_scroll(&u->v, WHEEL);
        else if (!tk->mb && !tk->mrel) {
            const long i = view_entry_at(&u->v, tk->my);
            if (i >= 0 && folds(&u->v.e[i])) u->v.e[i].open = !u->v.e[i].open;
        }
        break;
    default: break;
    }
}

// Takes what the terminal has sent, waiting at most wait_ms for it. -1 when the input is gone.
static int read_keys(ui *u, int wait_ms) {
    int got = term_pending() ? 1 : term_wait(wait_ms);
    if (got < 0) return -1;
    if (got && term_wait(0) < 0) return -1;
    while (term_pending() && !u->quit) {
        size_t queued;
        const unsigned char *head = term_queue(&queued);
        if (queued >= 2 && head[0] == 0x1b && head[1] == 't') {  // Alt+t: as Ctrl+T (nothing in a paste)
            term_discard(2);
            key(u, TK_CTRL_T, &(term_key){0});
            u->escape_at = 0;
            continue;
        }
        if (head[0] == 0x0f && !u->pasting) {  // Ctrl+O: the output of a command
            term_discard(1);
            if (!u->gate.open) show_output(u), u->dirty = 1;
            continue;
        }
        if (head[0] == 0x07 && !u->pasting) {  // Ctrl+G, which the decoder does not know: the changes
            term_discard(1);
            if (!u->gate.open) show_changes(u), u->dirty = 1;
            continue;
        }
        term_key tk;
        const term_key_kind k = term_key_decode(&tk);
        if (k == TK_MORE_ESC || k == TK_MORE_UTF8) {
            if (term_wait(0) > 0) continue;
            if (!u->escape_at) u->escape_at = now_ms();
            if (now_ms() - u->escape_at < ESC_MS) return 0;  // the rest may still come
            size_t n;
            const unsigned char *q = term_queue(&n);
            if (n == 1 && q[0] == 0x1b) {  // the Escape key
                if (u->gate.open) {
                    if (u->gate.noting)
                        end_note(u);
                    else
                        close_modal(u);
                } else if (u->searching) {
                    u->searching = 0;
                } else if (u->modal) {
                    close_modal(u);
                } else {
                    u->browsing = !u->browsing;
                }
                u->dirty = 1;
            }
            term_discard(term_partial_len());
        } else {
            key(u, k, &tk);
        }
        u->escape_at = 0;
    }
    return 0;
}

// Between two pieces of a reply, and while waiting for the server.
static int pump(void *user) {
    ui *u = user;
    if (read_keys(u, 0)) u->quit = u->stop = 1;
    if (term_int) {
        term_int = 0;
        u->stop = 1;
    }
    if (term_winch) {
        term_winch = 0;
        u->dirty = 1;
    }
    if (u->dirty && now_ms() - u->drawn_at >= FRAME_MS) draw(u);
    return u->stop;
}

// ---- the reply

static void on_reasoning(void *user, const char *text, size_t len) {
    ui *u = user;
    if (u->thought < 0 && view_add(&u->v, ENTRY_THOUGHT, "", 0)) u->thought = (long)u->v.n - 1;
    if (u->thought >= 0) {
        entry_append(&u->v.e[u->thought], text, len);
        u->v.e[u->thought].tokens++;
    }
    u->dirty = 1;
}

static void on_content(void *user, const char *text, size_t len) {
    ui *u = user;
    if (u->reply < 0 && view_add(&u->v, ENTRY_REPLY, "", 0)) u->reply = (long)u->v.n - 1;
    if (u->reply >= 0) entry_append(&u->v.e[u->reply], text, len);
    u->dirty = 1;
}

static void on_tool_call(void *user, int index, const char *id, const char *name, const char *arguments) {
    ui *u = user;
    if (index < 0) return;
    if (index >= MAX_CALLS) {
        u->over = 1;
        if (name) {
            u->asked_for++;
            const size_t at = strlen(u->extra);
            snprintf(u->extra + at, sizeof u->extra - at, "%s%.60s", at ? ", " : "", name);
        }
        return;
    }
    if (id && !u->calls[index].id) u->calls[index].id = strdup(id);
    if (name && !u->calls[index].name) u->calls[index].name = strdup(name);
    const size_t n = arguments ? strlen(arguments) : 0;
    if (!n) return;
    if (u->big == index + 1 || u->calls[index].len + n > MAX_ARGUMENTS) {
        if (!u->big) u->big = index + 1;
        u->over = 1;
        free(u->calls[index].arguments);  // not kept, and not sent back
        u->calls[index].arguments = NULL;
        u->calls[index].len = 0;
        return;
    }
    char *grown = realloc(u->calls[index].arguments, u->calls[index].len + n + 1);
    if (!grown) return;  // the arguments are then no JSON, and the call says so
    memcpy(grown + u->calls[index].len, arguments, n + 1);
    u->calls[index].arguments = grown;
    u->calls[index].len += n;
}

static void drop_calls(ui *u) {
    for (int i = 0; i < MAX_CALLS; i++) {
        free(u->calls[i].id);
        free(u->calls[i].name);
        free(u->calls[i].arguments);
    }
    memset(u->calls, 0, sizeof u->calls);
    u->over = u->big = u->asked_for = 0;
    *u->extra = 0;
}

// why no call of a reply over a limit runs
static void over_text(const ui *u, char *out, size_t size) {
    if (u->big)
        snprintf(out, size, "not run: call %d (%.60s) had over 1 MiB of arguments, so no call of this reply was run", u->big,
                 u->calls[u->big - 1].name ? u->calls[u->big - 1].name : "unnamed");
    else
        snprintf(out, size,
                 "not run: the reply asked for more than 64 tool calls (%d), so none was run. Beyond the 64th, and not listed "
                 "in the conversation: %s", MAX_CALLS + u->asked_for, u->extra);
}

// ---- what the header shows

// the JSON of one of the server's pages, or NULL; why gets the reason if the server cannot be reached
static yyjson_doc *ask(ui *u, const char *path, char *why, size_t n) {
    char *body = NULL;
    size_t len = 0;
    const int timeout = u->cfg->timeout_s < STATUS_TIMEOUT ? u->cfg->timeout_s : STATUS_TIMEOUT;
    const int status = agent_get(u->cfg->ep, u->cfg->api_key, path, timeout, &body, &len, why, n);
    yyjson_doc *d = status == 200 && body ? yyjson_read(body, len, 0) : NULL;
    free(body);
    return d;
}

static void refresh(ui *u) {
    char why[700] = "";
    yyjson_doc *d = ask(u, "/v1/sluice/status", why, sizeof why);
    yyjson_val *root = yyjson_doc_get_root(d), *context = yyjson_obj_get(root, "context"), *speed = yyjson_obj_get(root, "speed");
    yyjson_val *used = yyjson_obj_get(context, "used"), *limit = yyjson_obj_get(context, "limit");
    yyjson_val *last = yyjson_obj_get(speed, "generation_last");
    u->v.context_used = yyjson_is_int(used) ? yyjson_get_sint(used) : -1;
    u->v.context_limit = yyjson_is_int(limit) ? yyjson_get_sint(limit) : -1;
    u->v.speed = yyjson_is_num(last) ? yyjson_get_num(last) : -1;
    const settings *st = u->cfg->st;
    const char *level = st->v[PK_THINK].set && st->v[PK_THINK].num == 0 ? "off"
                        : st->v[PK_EFFORT].str ? st->v[PK_EFFORT].str
                                               : yyjson_get_str(yyjson_obj_get(yyjson_obj_get(root, "thinking"), "default"));
    snprintf(u->thinking, sizeof u->thinking, "%s", level ? level : "");
    u->v.thinking = *u->thinking ? u->thinking : NULL;
    yyjson_doc_free(d);
    u->dirty = 1;
}

static void greet(ui *u) {
    char why[700] = "";
    yyjson_doc *d = ask(u, "/v1/models", why, sizeof why);
    const char *id = yyjson_get_str(yyjson_obj_get(yyjson_arr_get(yyjson_obj_get(yyjson_doc_get_root(d), "data"), 0), "id"));
    if (id) {
        snprintf(u->model, sizeof u->model, "%s", id);
        u->v.model = u->model;
    }
    yyjson_doc_free(d);
    if (*why)
        note(u, TONE_ERR, why);
    else
        refresh(u);
}

// ---- a turn

// ---- the conversation

static void message_free(chat_message *m) {
    for (size_t k = 0; k < m->n_calls; k++) free(m->calls[k].id), free(m->calls[k].name), free(m->calls[k].arguments);
    free(m->calls);
    free(m->content);
    free(m->reasoning);
    free(m->tool_call_id);
}

static void forget_last(ui *u) {
    if (u->n_talk) message_free(&u->talk[--u->n_talk]);
}

// a new message with a copy of the content; NULL without memory
static chat_message *keep(ui *u, const char *role, const char *content, size_t len) {
    if (u->n_talk == u->cap_talk) {
        size_t cap = u->cap_talk ? 2 * u->cap_talk : 16;
        chat_message *t = realloc(u->talk, cap * sizeof *t);
        if (!t) return NULL;
        u->talk = t;
        u->cap_talk = cap;
    }
    char *copy = strndup(content, len);
    if (!copy) return NULL;
    u->talk[u->n_talk] = (chat_message){.role = role, .content = copy};
    return &u->talk[u->n_talk++];
}

// the reply that has arrived, with its thinking
static chat_message *keep_reply(ui *u) {
    const entry *r = u->reply >= 0 ? &u->v.e[u->reply] : NULL;
    chat_message *m = keep(u, "assistant", r && r->text ? r->text : "", r ? r->len : 0);
    const entry *t = u->thought >= 0 ? &u->v.e[u->thought] : NULL;
    if (m && t && t->len) m->reasoning = strndup(t->text, t->len);
    return m;
}

// ---- the tools of a reply

// Shows a card and waits for the answer. Nothing typed before the card appeared can answer it.
static tool_answer wait_answer(ui *u, long card, ask_kind kind) {
    const char *pause = getenv("SLUICE_TEST_AGENT_PAUSE_BEFORE_CARD_MS");  // for the test of just that
    if (pause) usleep((useconds_t)atoi(pause) * 1000);
    close_modal(u);
    u->gate.open = 1;
    u->gate.kind = kind;
    u->gate.card = card;
    u->gate.answered = u->gate.noting = 0;
    u->gate.answer = ANSWER_CANCELLED;
    u->browsing = u->pasting = 0;
    u->escape_at = 0;
    *u->note_text = 0;
    u->v.follow = 1;
    u->v.watch = kind == ASK_COMMAND || kind == ASK_SYSTEM ? card : -1;
    u->v.seen = 0;
    u->gate.shown_at = now_ms();
    draw(u);
    tcflush(STDIN_FILENO, TCIFLUSH);  // the keys not yet read,
    term_discard((size_t)-1);         // and those read but not yet taken
    u->gate.shown_at = now_ms();
    int hushed = u->cfg->approval_delay_ms > 0;
    while (!u->gate.answered && !u->quit && !u->stop) {
        if (read_keys(u, u->escape_at ? ESC_MS : 50)) u->quit = u->stop = 1;
        if (term_int) {
            term_int = 0;
            u->stop = 1;
        }
        if (term_winch) {
            term_winch = 0;
            u->dirty = 1;
        }
        if (hushed && now_ms() - u->gate.shown_at >= u->cfg->approval_delay_ms) hushed = 0, u->dirty = 1;
        if (u->dirty) draw(u);
    }
    if (u->gate.noting) end_note(u);
    close_modal(u);
    u->gate.open = 0;
    u->v.watch = -1;
    u->pasting = 0;
    u->dirty = 1;
    return u->gate.answered ? u->gate.answer : ANSWER_CANCELLED;
}

static tool_answer ask_user(void *user, const tool_question *q, char *reason, size_t n) {
    ui *u = user;
    const ask_kind kind = q->kind == QUESTION_EDIT      ? ASK_EDIT
                          : q->kind == QUESTION_READ    ? ASK_READ
                          : q->kind == QUESTION_COMMAND ? ASK_COMMAND
                                                        : ASK_SYSTEM;
    const char *second = kind == ASK_READ ? q->folder : q->why;
    // the second question about a call takes the place of the first card
    if (u->asked >= 0) {
        view_settle(&u->v.e[u->asked], "", NULL, 0, 0, 0, -1, "");
        entry *e = &u->v.e[u->asked];
        e->kind = ENTRY_ASK;
        e->ask = kind;
        free(e->title);
        free(e->note);
        e->title = strdup(q->path);
        e->note = strdup(second);
        entry_append(e, q->diff, strlen(q->diff));
    } else {
        if (!view_add_ask(&u->v, kind, q->path, second, q->diff, q->creates, q->hidden, (long)q->added, (long)q->removed))
            return ANSWER_CANCELLED;  // what cannot be shown is not approved
        u->asked = (long)u->v.n - 1;
    }
    u->v.e[u->asked].channels = (q->user_bus ? CHANNEL_USER : 0) | (q->system_bus ? CHANNEL_SYSTEM : 0);
    const tool_answer a = wait_answer(u, u->asked, kind);
    snprintf(reason, n, "%s", u->note_text);
    return a;
}

// the first line of a command, cut for a card
static void short_of(const char *line, char *out, size_t n) {
    size_t len = strcspn(line, "\n");
    const int cut = len > 160 || line[len];
    if (len > 160) {
        len = 160;
        while (len && ((unsigned char)line[len] & 0xc0) == 0x80) len--;
    }
    snprintf(out, n, "%.*s%s", (int)len, line, cut ? "..." : "");
}

static void command_runs(void *user, const char *line) {
    ui *u = user;
    char name[200], title[240];
    short_of(line, name, sizeof name);
    snprintf(title, sizeof title, "Running %s", name);
    if (u->asked >= 0)
        view_settle(&u->v.e[u->asked], title, NULL, 2, 0, 0, -1, "");
    else if (view_add_card(&u->v, title, NULL, 2, 0, 0, -1, "", 0))
        u->asked = (long)u->v.n - 1;
    u->v.follow = 1;
    draw(u);
}

static void remember_command(ui *u, const tool_outcome *o) {
    void *grown = realloc(u->ran, (u->n_ran + 1) * sizeof *u->ran);
    if (!grown) return;
    u->ran = grown;
    char end[40];
    if (o->cancelled)
        snprintf(end, sizeof end, "stopped");
    else if (o->timed_out)
        snprintf(end, sizeof end, "timed out");
    else if (o->exit_code < 0)
        snprintf(end, sizeof end, "signal %d", o->signal);
    else
        snprintf(end, sizeof end, "exit %d", o->exit_code);
    u->ran[u->n_ran].when = time(NULL);
    const char *opened = o->granted_user_bus && o->granted_system_bus ? ", user and system bus"
                         : o->granted_user_bus                          ? ", user bus"
                         : o->granted_system_bus                        ? ", system bus"
                                                                        : "";
    snprintf(u->ran[u->n_ran].how, sizeof u->ran[u->n_ran].how, "%s  %s%s", end, o->approved ? "approved" : "allowlisted", opened);
    if ((u->ran[u->n_ran].line = strdup(o->command))) u->n_ran++;
}

// the card of a command: how it ended, how long it took, how much it wrote
static void command_card(ui *u, const tool_outcome *o) {
    char name[200], title[460], end[80];
    short_of(o->command, name, sizeof name);
    const char *dot = glyph(G_DOT, u->v.look.ascii);
    if (o->ran) {
        if (o->cancelled)
            snprintf(end, sizeof end, "stopped");
        else if (o->timed_out)
            snprintf(end, sizeof end, "time limit of %d s", u->cfg->command_seconds);
        else if (o->exit_code < 0)
            snprintf(end, sizeof end, "signal %d", o->signal);
        else
            snprintf(end, sizeof end, "exit %d", o->exit_code);
        snprintf(title, sizeof title, "Ran %s %s %s %s %.2f s %s %zu bytes", name, dot, end, dot, (double)o->ms / 1000, dot,
                 o->bytes);
        remember_command(u, o);
    } else {
        snprintf(title, sizeof title, "Not run: %s", name);
    }
    const char *shown = o->ran ? (o->details && *o->details ? o->details : "(no output)\n") : o->result ? o->result : "";
    const int failed = o->failed != 0;
    if (u->asked >= 0)
        view_settle(&u->v.e[u->asked], title, o->ran ? NULL : o->note, failed, 0, 0, -1, shown);
    else
        view_add_card(&u->v, title, o->ran ? NULL : o->note, failed, 0, 0, -1, shown, strlen(shown));
    const long at = u->asked >= 0 ? u->asked : (long)u->v.n - 1;
    if (at >= 0) u->v.e[at].output = o->ran;
    u->asked = -1;
    u->dirty = 1;
}

// the card of what was done: the approval card, if there was one, becomes it
static void add_card(ui *u, const tool_outcome *o) {
    if (o->elevated) {  // not a result to fold away: the command stays there to be copied
        view_add_ask(&u->v, ASK_ELEVATED, agent_project(), o->why, o->command, 0, 0, 0, 0);
        u->asked = -1;
        u->dirty = 1;
        return;
    }
    if (o->command) {
        command_card(u, o);
        return;
    }
    char title[460];
    if (o->wrote)
        snprintf(title, sizeof title, "%.300s (+%zu / -%zu lines %s /undo to revert)", o->title, o->added, o->removed,
                 glyph(G_DOT, u->v.look.ascii));
    else
        snprintf(title, sizeof title, "%s", o->title);
    const char *shown = o->details ? o->details : o->result ? o->result : "";
    if (u->asked >= 0)
        view_settle(&u->v.e[u->asked], title, o->note, o->failed, o->first, o->last, o->ms, shown);
    else
        view_add_card(&u->v, title, o->note, o->failed, o->first, o->last, o->ms, shown, strlen(shown));
    u->asked = -1;
    u->dirty = 1;
}

// ---- undo

// The model has seen its edit succeed: before the next message it learns that the edit is gone.
static void tell_of_undo(ui *u, const char *path, int removed) {
    const size_t had = u->undone ? strlen(u->undone) : 0, size = had + strlen(path) + 200;
    char *all = realloc(u->undone, size);
    if (!all) return;
    u->undone = all;
    snprintf(all + had, size - had, "[sluice-agent] The user undid a change: %s %s.\n", path,
             removed ? "was removed again (your edit had created it)" : "is back to its earlier content, without your edit");
}

// each note as a user message of its own
static void send_notes(ui *u) {
    for (const char *p = u->undone; p && *p;) {
        const size_t n = strcspn(p, "\n");
        keep(u, "user", p, n);
        p += n + (p[n] == '\n');
    }
    free(u->undone);
    u->undone = NULL;
}

static void undo(ui *u) {
    const edit_change *c = NULL;
    for (size_t i = u->edits ? edit_n_changes(u->edits) : 0; i-- > 0 && !c;)
        if (!edit_change_at(u->edits, i)->undone) c = edit_change_at(u->edits, i);
    if (!c) {
        note(u, TONE_WARN, "nothing to undo in this session");
        return;
    }
    char what[200], when[16] = "", path[PATH_MAX], err[700], title[PATH_MAX + 16];
    struct tm tm;
    if (localtime_r(&c->when, &tm)) strftime(when, sizeof when, "%H:%M:%S", &tm);
    snprintf(what, sizeof what, "%s at %s (+%zu -%zu lines)%s", !strcmp(c->action, "create") ? "created" : "edited", when,
             c->added, c->removed, !strcmp(c->action, "create") ? "; undoing removes the file" : "");
    snprintf(title, sizeof title, "%s", c->path);
    if (!view_add_ask(&u->v, ASK_UNDO, title, what, "", 0, 0, 0, 0)) return;
    const long card = (long)u->v.n - 1;
    u->stop = 0;
    const tool_answer a = wait_answer(u, card, ASK_UNDO);
    u->stop = 0;
    const int rc = a == ANSWER_YES ? edit_undo(u->edits, path, sizeof path, err, sizeof err) : 0;
    if (a == ANSWER_YES && !rc) tell_of_undo(u, title, strstr(what, "removes the file") != NULL);
    char line[PATH_MAX + 32];
    snprintf(line, sizeof line, "%s %s", a != ANSWER_YES ? "Not undone:" : rc ? "Undo" : "Reverted", title);
    view_settle(&u->v.e[card], line, a == ANSWER_YES && *err ? err : NULL, a != ANSWER_YES || rc, 0, 0, -1, "");
    u->dirty = 1;
}

// Keeps the reply with its calls, runs them and keeps one result for each. refuse: why none is run, or NULL.
// 0, or -1 if that could not be kept whole (then nothing of the round stays).
static int run_calls(ui *u, const char *refuse) {
    const size_t start = u->n_talk;
    int n = 0;
    for (int i = 0; i < MAX_CALLS; i++) n += u->calls[i].name || u->calls[i].arguments || u->calls[i].id;
    chat_message *m = keep_reply(u);
    chat_call *calls = m ? calloc((size_t)n, sizeof *calls) : NULL;
    if (!calls) goto short_of_memory;
    m->calls = calls;
    for (int i = 0, k = 0; i < MAX_CALLS; i++) {
        if (!u->calls[i].name && !u->calls[i].arguments && !u->calls[i].id) continue;
        char id[48];
        snprintf(id, sizeof id, "call_%zu_%d", start, i);
        calls[k].id = strdup(u->calls[i].id && *u->calls[i].id ? u->calls[i].id : id);
        calls[k].name = strdup(u->calls[i].name && *u->calls[i].name ? u->calls[i].name : "unnamed");
        calls[k].arguments = strdup(u->calls[i].arguments ? u->calls[i].arguments : "");
        m->n_calls = (size_t)++k;
        if (!calls[k - 1].id || !calls[k - 1].name || !calls[k - 1].arguments) goto short_of_memory;
    }
    for (int k = 0; k < n; k++) {
        const chat_call *call = &calls[k];  // m moves when messages are added, its calls do not
        tool_outcome o;
        u->asked = -1;
        const size_t grants = u->grants.n;
        if (refuse)
            tool_skip(call->name, call->arguments, refuse, &o);
        else if (pump(u))
            tool_skip(call->name, call->arguments, "cancelled by the user", &o);
        else {
            draw(u);
            const tool_env env = {.stop = pump, .ask = ask_user, .edits = u->edits, .grants = &u->grants, .user = u,
                                  .allow = u->cfg->allow, .command_seconds = u->cfg->command_seconds, .running = command_runs};
            tool_run(call->name, call->arguments, &env, &o);
        }
        add_card(u, &o);
        if (u->grants.n > grants) {
            char line[PATH_MAX + 120];
            snprintf(line, sizeof line, "The hidden folder %s/ is read without asking until you quit (secret files stay closed).",
                     u->grants.g[u->grants.n - 1].folder);
            note(u, TONE_WARN, line);
        }
        chat_message *r = o.result ? keep(u, "tool", o.result, strlen(o.result)) : NULL;
        tool_outcome_free(&o);
        if (!r || !(r->tool_call_id = strdup(call->id))) goto short_of_memory;
    }
    return 0;
short_of_memory:
    while (u->n_talk > start) forget_last(u);
    note(u, TONE_ERR, "Memory is short: the tool calls could not be kept.");
    return -1;
}

static void send_message(ui *u) {
    if (u->streaming) return;  // the text stays in the box until the reply is over
    if (!u->len || strspn(u->input, " \t\n") == u->len) return;
    if (u->input[0] == '/' && !strchr(u->input, '\n')) {
        if (!strcmp(u->input, "/quit")) {
            u->quit = 1;
        } else if (!strncmp(u->input, "/theme", 6) && (!u->input[6] || u->input[6] == ' ')) {
            const char *name = u->input + 6 + strspn(u->input + 6, " ");
            if (theme_known(name))
                u->v.look = look_detect(name, u->cfg->ascii);
            else
                note(u, TONE_WARN, "/theme takes dark, light or auto");
        } else if (!strcmp(u->input, "/output")) {
            show_output(u);
        } else if (!strcmp(u->input, "/changes")) {
            show_changes(u);
        } else if (!strcmp(u->input, "/undo")) {
            set_input(u, "");
            undo(u);
            return;
        } else {
            note(u, TONE_WARN, "unknown command (/quit, /undo, /changes, /output, /theme)");
        }
        set_input(u, "");
        return;
    }
    send_notes(u);
    if (!keep(u, "user", u->input, u->len)) return;
    remember(u, u->input);
    view_add(&u->v, ENTRY_USER, u->input, u->len);
    set_input(u, "");
    u->recall = -1;
    u->v.follow = 1;  // sending shows the end of the conversation
    turn(u);
}

// The replies and tool calls that answer the last message.
static void turn(ui *u) {
    u->streaming = 1;
    u->stop = 0;
    for (int rounds = 0;; rounds++) {
        char *body = agent_chat_json(u->cfg->st, u->cfg->model, u->cfg->system, u->talk, u->n_talk, u->tools, u->cfg->max_tokens);
        if (!body) {
            note(u, TONE_ERR, "The message is not valid text, or memory is short.");
            if (!rounds) forget_last(u);
            break;
        }
        u->thought = u->reply = -1;
        drop_calls(u);
        draw(u);
        const agent_handlers h = {.user = u, .reasoning = on_reasoning, .content = on_content, .tool_call = on_tool_call,
                                  .stop = pump};
        agent_result res;
        agent_chat(u->cfg->ep, u->cfg->api_key, body, strlen(body), u->cfg->timeout_s, &h, &res);
        free(body);

        int asks = 0;
        for (int i = 0; i < MAX_CALLS; i++) asks |= u->calls[i].name || u->calls[i].arguments || u->calls[i].id;
        // calls are run only from a reply that came to its own end
        if (res.status == AG_OK && asks && (!strcmp(res.finish, "tool_calls") || !strcmp(res.finish, "stop"))) {
            char limit[600] = "";
            if (u->over) {
                over_text(u, limit, sizeof limit);
                note(u, TONE_ERR, u->big ? "A tool call of the reply has over 1 MiB of arguments: none is run."
                                         : "The reply asks for more than 64 tool calls: none is run.");
            }
            const int last = rounds >= u->cfg->tool_rounds;
            if (last)
                snprintf(limit, sizeof limit, "not run: the limit of %d tool rounds for one turn is reached", u->cfg->tool_rounds);
            if (run_calls(u, *limit ? limit : NULL)) break;
            if (last) {
                char line[200];
                snprintf(line, sizeof line, "Stopped at the limit of %d tool rounds for one turn. Send a message to go on.",
                         u->cfg->tool_rounds);
                note(u, TONE_WARN, line);
                break;
            }
            if (!u->stop) continue;
            note(u, TONE_WARN, "(stopped)");
            break;
        }

        // what the model said is part of the conversation; a turn without an answer is not
        const int answered = u->reply >= 0 && u->v.e[u->reply].len && keep_reply(u);
        if (!answered && !rounds) forget_last(u);
        if (res.status == AG_CANCELLED)
            note(u, TONE_WARN, "(stopped)");
        else if (res.status != AG_OK)
            note(u, TONE_ERR, res.error);
        else if (!strcmp(res.finish, "length"))
            note(u, TONE_WARN, "(cut at the token limit)");
        break;
    }
    drop_calls(u);
    u->streaming = 0;
    u->stop = 0;
    if (!u->quit) refresh(u);
}

// Takes the alternate screen. The way back must be armed before: a signal may come at any moment from here on.
static void enter_screen(void) {
    term_wr("\x1b[?1049h\x1b[2J", 12);
    if (getenv("SLUICE_TEST_AGENT_KILL_ON_ENTER")) raise(SIGTERM);  // for the test of just that
}

int ui_run(const ui_config *cfg) {
    ui u = {.cfg = cfg, .recall = -1, .thought = -1, .reply = -1, .asked = -1};
    view_init(&u.v);
    u.v.rules = cfg->rules;
    u.v.remote = cfg->ep->remote;
    u.v.rules_error = cfg->rules_error;
    u.v.look = look_detect(cfg->theme, cfg->ascii);
    if (cfg->rules_error) {
        char why[600];
        snprintf(why, sizeof why, "AGENTS.md: %s. Its allowlist is not used.", cfg->rules_error);
        note(&u, TONE_ERR, why);
    }

    if (cfg->prompt_note) note(&u, TONE_WARN, cfg->prompt_note);

    if (!(u.tools = agent_tools_json())) note(&u, TONE_ERR, "Memory is short: no tools are offered.");

    char why[700] = "";
    if (!(u.edits = edit_session_open(agent_project(), why, sizeof why))) note(&u, TONE_ERR, why);
    u.v.project = agent_project();  // only now: opening the session sets the project again, and frees the old name

    if ((u.v.net_off = run_network_off())) note(&u, TONE_WARN, "Commands run with " NET_OFF ".");
    u.v.home_read = run_home_listed();
    if (*u.v.home_read) {  // also for the commands that get no card
        char line[2200];
        snprintf(line, sizeof line, "Commands can read in your home: %s", u.v.home_read);
        note(&u, TONE_WARN, line);
    }

    term_init();
    const int slot = term_restore_register();
    // leave the alternate screen however the program ends: mouse reports off, cursor shown
    static const char leave[] = "\x1b[?2026l\x1b[?1000l\x1b[?1006l\x1b[0m\x1b[?25h\x1b[?1049l";
    term_restore_set(slot, leave, sizeof leave - 1);
    term_capture_stderr();
    term_raw_enter();
    term_restore_arm(slot);
    enter_screen();
    if (cfg->mouse) term_wr("\x1b[?1000h\x1b[?1006h", 16);

    draw(&u);
    greet(&u);
    while (!u.quit) {
        if (u.dirty) draw(&u);
        if (read_keys(&u, u.escape_at ? ESC_MS : 1000)) break;
        if (term_int) {
            term_int = 0;
            erase(&u, 0, u.len);
            u.dirty = 1;
        }
        if (term_winch) {
            term_winch = 0;
            u.dirty = 1;
        }
        term_stderr_trim();
    }
    term_restore();

    while (u.n_talk) forget_last(&u);
    free(u.tools);
    free(u.undone);
    for (size_t i = 0; i < u.n_ran; i++) free(u.ran[i].line);
    free(u.ran);
    for (size_t i = 0; i < u.grants.n; i++) free(u.grants.g[i].folder);
    if (u.edits) edit_session_close(u.edits);
    close_modal(&u);
    free(u.talk);
    for (size_t i = 0; i < u.n_history; i++) free(u.history[i]);
    free(u.history);
    free(u.input);
    view_free(&u.v);
    return 0;
}
