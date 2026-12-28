#define _GNU_SOURCE
// The full-screen interface (--tui): the conversation pane on top, the input box under it, the status bar on the last line, all on the alternate screen.
// The turns are chat.c (no terminal in it); the terminal state, signals, raw mode, keys and the line editor are term.c. This file lays the screen out and
// draws it.
// The conversation is a list of segments (a note, a user message, a reply, a thinking block); each segment keeps its text and its own rows, laid out for
// the current width and redone only when its text, its fold state or the width changed. A reply is rendered as light markdown while it streams (fenced
// code, headings, lists, **bold**, *italic*, `code`); the text sent to the model and kept in the conversation is never touched. Rows are strings with
// their own SGR sequences, so a frame copies them.
// One thread, one writer; a frame is built in one buffer and written with one write. Every row is placed with an absolute cursor move and cleared first, so
// the terminal never scrolls and no cell is drawn twice.
// Keys: the editor (term.c) owns the input box; the key hook sees every key first and takes the pane keys (PgUp/PgDn, Home/End while the box is empty,
// Ctrl-Home/End, the mouse wheel and clicks, Ctrl-T) and the panel keys (F1, Ctrl-P, Ctrl-R, Esc); while a panel is open it takes all keys. While a reply
// streams, term_pending/term_wait/term_key_decode are polled from the chat callbacks (the tick of every token and prefill batch): the pane keys work,
// Ctrl-C (byte 0x03, ISIG off during the whole session) is the interrupt of chat.c, the other typed keys are held and put back in front of the input
// queue when the turn ends, so the editor takes them.
// Where the terminal is restored: the alternate-screen slot of term_restore() (mouse reporting off, cursor shown, screen left), after raw mode and
// bracketed paste are off; it runs from tui_run on a normal return, from atexit (exit() and die()) and from the fatal-signal handler of term.c, which
// then re-raises.
#include "tui.h"
#include "chat.h"
#include "term.h"
#include "util.h"

#include <stdarg.h>
#include <pthread.h>
#include <string.h>
#include <unistd.h>

#define MIN_ROWS 6
#define MIN_COLS 20
#define PROMPT_QUIT_SECONDS 3.0
#define FRAME_GAP 0.03 // seconds between frames while text streams
#define BAR_GAP 0.25
#define WHEEL_ROWS 3

typedef struct { char *p; size_t n, cap; } buf;

static void b_add(buf *b, const void *d, size_t n) {
    if (b->n + n + 1 > b->cap) {
        b->cap = (b->n + n + 1) * 2;
        b->p = realloc(b->p, b->cap);
        if (!b->p) die("out of memory");
    }
    memcpy(b->p + b->n, d, n);
    b->n += n;
    b->p[b->n] = 0;
}
static void b_str(buf *b, const char *s) { b_add(b, s, strlen(s)); }
static void b_f(buf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void b_f(buf *b, const char *fmt, ...) {
    char t[256];
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(t, sizeof t, fmt, ap);
    va_end(ap);
    if (n > 0 && (size_t)n < sizeof t) b_add(b, t, (size_t)n);
}

// ---- cells and rows

enum { F_BOLD = 1, F_ITAL = 2, F_INV = 4, F_DIM = 8, F_CYAN = 16 };
typedef struct { uint32_t cp; unsigned fl; } cell;
typedef struct { size_t off, len; int cols, head; } srow; // a row of a segment: its bytes in the segment's row buffer, its width in cells, and whether it is a thinking header

typedef enum { S_NOTE, S_USER, S_REPLY, S_THINK, S_PANEL, S_TOOL } skind;
typedef struct {
    skind kind;
    buf t;          // the text (control characters removed)
    long ntok;      // S_THINK: the tokens so far
    int open;       // S_THINK: still streaming
    int exp;        // S_THINK: shown in full
    int hilite;     // S_PANEL: the line drawn in reverse, or -1
    buf rb;         // the laid out rows
    srow *rows;
    size_t nrows, crows;
    int gen, laid_gen, laid_w;
    unsigned char pend[4]; // the start of a UTF-8 character that the last piece ended in the middle of
    int npend;
} seg;

static cell *cl;                 // the logical line being built
static size_t ncl, ccl;
static int RW = 80;              // the width the rows are laid out at

static void cell_add(uint32_t cp, unsigned fl) {
    if (ncl == ccl) { ccl = ccl ? ccl * 2 : 256; cl = realloc(cl, ccl * sizeof *cl); if (!cl) die("out of memory"); }
    cl[ncl++] = (cell){cp, fl};
}
static void cells_utf8(const char *s, size_t n, unsigned fl) {
    for (size_t i = 0; i < n;) {
        uint32_t cp;
        const int l = term_u8dec((const unsigned char *)s + i, n - i, &cp);
        if (l == 0) break; // the rest of a character that has not been completed yet
        i += l < 0 ? 1 : (size_t)l;
        if (l > 0 && !(cp >= 0x80 && cp <= 0x9f)) cell_add(cp, fl); // C1 controls never reach the screen
    }
}
static void cells_blanks(int n, unsigned fl) { while (n-- > 0) cell_add(' ', fl); }

static void sgr_for(buf *o, unsigned fl) {
    b_str(o, "\033[0");
    if (fl & F_BOLD) b_str(o, ";1");
    if (fl & F_DIM) b_str(o, ";2");
    if (fl & F_ITAL) b_str(o, ";3");
    if (fl & F_INV) b_str(o, ";7");
    if (fl & F_CYAN) b_str(o, ";36");
    b_str(o, "m");
}

static void seg_row(seg *s, const buf *row, int cols, int head) {
    if (s->nrows == s->crows) { s->crows = s->crows ? s->crows * 2 : 16; s->rows = realloc(s->rows, s->crows * sizeof *s->rows); if (!s->rows) die("out of memory"); }
    s->rows[s->nrows++] = (srow){s->rb.n, row->n, cols, head};
    b_add(&s->rb, row->p ? row->p : "", row->n);
}

// Wraps the logical line in cl into rows of the segment: a hard wrap at the cell (a continuation row starts with `hang` blanks), or with clip the rest of the
// line is dropped (code: no reflow). An empty line is one empty row.
static void flush_line(seg *s, int hang, int clip, int head) {
    if (hang >= RW) hang = 0;
    buf row = {0};
    int col = 0;
    unsigned cur = 0;
    term_wstate ws = {0, 0};
    int first = 1;
    for (size_t i = 0; i < ncl; i++) {
        const int w = term_cell_width(cl[i].cp, &ws);
        if (w && col + w > RW) {
            if (clip) break;
            if (cur) b_str(&row, "\033[0m");
            seg_row(s, &row, col, head && first);
            first = 0;
            row.n = 0;
            cur = 0;
            col = 0;
            for (int h = 0; h < hang; h++) { b_str(&row, " "); col++; }
        }
        if (cl[i].fl != cur) { cur = cl[i].fl; if (cur) sgr_for(&row, cur); else b_str(&row, "\033[0m"); }
        char u[4];
        int ul;
        const uint32_t c = cl[i].cp;
        if (c < 0x80) { u[0] = (char)c; ul = 1; }
        else if (c < 0x800) { u[0] = (char)(0xc0 | c >> 6); u[1] = (char)(0x80 | (c & 63)); ul = 2; }
        else if (c < 0x10000) { u[0] = (char)(0xe0 | c >> 12); u[1] = (char)(0x80 | ((c >> 6) & 63)); u[2] = (char)(0x80 | (c & 63)); ul = 3; }
        else { u[0] = (char)(0xf0 | c >> 18); u[1] = (char)(0x80 | ((c >> 12) & 63)); u[2] = (char)(0x80 | ((c >> 6) & 63)); u[3] = (char)(0x80 | (c & 63)); ul = 4; }
        b_add(&row, u, (size_t)ul);
        col += w;
    }
    if (cur) b_str(&row, "\033[0m");
    seg_row(s, &row, col, head && first);
    free(row.p);
    ncl = 0;
}

// ---- light markdown

// Inline marks of one line: `code`, **bold**, *italic*. A mark without its closing partner is plain text (a reply still streaming).
static void inl(const char *s, size_t n, unsigned fl) {
    size_t i = 0;
    while (i < n) {
        if (s[i] == '`') {
            const char *e = memchr(s + i + 1, '`', n - i - 1);
            if (e && e > s + i + 1) { cells_utf8(s + i + 1, (size_t)(e - s) - i - 1, fl | F_INV); i = (size_t)(e - s) + 1; continue; }
        } else if (s[i] == '*' && i + 1 < n && s[i + 1] == '*') {
            const char *e = n - i > 4 ? memmem(s + i + 2, n - i - 2, "**", 2) : NULL;
            if (e && e > s + i + 2) { inl(s + i + 2, (size_t)(e - s) - i - 2, fl | F_BOLD); i = (size_t)(e - s) + 2; continue; }
        } else if (s[i] == '*' && i + 1 < n && s[i + 1] != ' ' && s[i + 1] != '\t') {
            size_t j = i + 1;
            while (j < n && !(s[j] == '*' && s[j - 1] != ' ' && (j + 1 >= n || s[j + 1] != '*') && s[j - 1] != '*')) j++;
            if (j < n) { inl(s + i + 1, j - i - 1, fl | F_ITAL); i = j + 1; continue; }
        }
        uint32_t cp;
        const int l = term_u8dec((const unsigned char *)s + i, n - i, &cp);
        if (l == 0) break;
        i += l < 0 ? 1 : (size_t)l;
        if (l > 0 && !(cp >= 0x80 && cp <= 0x9f)) cell_add(cp, fl);
    }
}

static int md_is_fence(const char *l, size_t n, const char **rest) {
    size_t i = 0;
    while (i < n && i < 4 && l[i] == ' ') i++;
    if (i > 3 || n - i < 3 || memcmp(l + i, "```", 3)) return 0;
    i += 3;
    while (i < n && l[i] == '`') i++;
    *rest = l + i;
    return 1;
}

static void md_render(seg *s) {
    const char *t = s->t.p ? s->t.p : "";
    const size_t n = s->t.n;
    size_t i = 0;
    int in_fence = 0, lead = 1;
    while (i < n) {
        const char *nl = memchr(t + i, '\n', n - i);
        const size_t le = nl ? (size_t)(nl - t) : n;
        const char *l = t + i;
        size_t ln = le - i;
        i = nl ? le + 1 : n;
        if (ln && l[ln - 1] == '\r') ln--;
        if (lead && !in_fence && !ln) continue; // the blank lines a reply starts with (after a thinking block) are not shown
        lead = 0;
        const char *rest;
        if (md_is_fence(l, ln, &rest)) {
            size_t rn = ln - (size_t)(rest - l);
            while (rn && (*rest == ' ' || *rest == '\t')) { rest++; rn--; }
            while (rn && (rest[rn - 1] == ' ' || rest[rn - 1] == '\t')) rn--;
            if (!in_fence) {
                in_fence = 1;
                cells_utf8("┌─ ", 7, F_DIM);
                cells_utf8(rest, rn, F_DIM);
                flush_line(s, 0, 1, 0);
                continue;
            }
            if (!rn) {
                in_fence = 0;
                cells_utf8("└─", 6, F_DIM);
                flush_line(s, 0, 1, 0);
                continue;
            }
        }
        if (in_fence) {
            cells_utf8("│ ", 4, F_DIM);
            cells_utf8(l, ln, 0);
            flush_line(s, 0, 1, 0);
            continue;
        }
        size_t k = 0;
        while (k < ln && l[k] == ' ') k++;
        size_t h = k;
        while (h < ln && l[h] == '#') h++;
        if (k <= 3 && h > k && h - k <= 3 && h < ln && l[h] == ' ') { // heading
            inl(l + h + 1, ln - h - 1, F_BOLD);
            flush_line(s, 0, 0, 0);
            continue;
        }
        if (k + 1 < ln && (l[k] == '-' || l[k] == '*' || l[k] == '+') && l[k + 1] == ' ') {
            cells_blanks((int)k, 0);
            cells_utf8("• ", 4, 0);
            inl(l + k + 2, ln - k - 2, 0);
            flush_line(s, (int)k + 2, 0, 0);
            continue;
        }
        size_t d = k;
        while (d < ln && l[d] >= '0' && l[d] <= '9') d++;
        if (d > k && d - k <= 9 && d + 1 < ln && (l[d] == '.' || l[d] == ')') && l[d + 1] == ' ') {
            cells_utf8(l, d + 2, 0);
            inl(l + d + 2, ln - d - 2, 0);
            flush_line(s, (int)d + 2, 0, 0);
            continue;
        }
        inl(l, ln, 0);
        flush_line(s, 0, 0, 0);
    }
}

// Lines of plain text with a style; chips ([pasted #N ...], [file ...]) in cyan when `chips`. hilite: the line drawn in reverse.
static void plain_render(seg *s, unsigned fl, int chips) {
    const char *t = s->t.p ? s->t.p : "";
    const size_t n = s->t.n;
    size_t i = 0;
    int line = 0;
    while (i < n) {
        const char *nl = memchr(t + i, '\n', n - i);
        const size_t le = nl ? (size_t)(nl - t) : n;
        size_t p = i;
        unsigned f = fl | (line == s->hilite ? F_INV : 0);
        while (p < le) {
            size_t q = le;
            unsigned cf = f;
            if (chips && (t[p] == '[') && (le - p > 8) && (!memcmp(t + p, "[pasted #", 9) || !memcmp(t + p, "[file ", 6) || !memcmp(t + p, "[result #", 9))) {
                const char *e = memchr(t + p, ']', le - p);
                if (e) { q = (size_t)(e - t) + 1; cf = f | F_CYAN; }
            } else if (chips) {
                const char *c = memchr(t + p, '[', le - p);
                if (c && c > t + p) q = (size_t)(c - t);
                else if (c) q = p + 1; // a '[' that starts no chip
            }
            cells_utf8(t + p, q - p, cf);
            p = q;
        }
        flush_line(s, 0, 0, 0);
        line++;
        i = nl ? le + 1 : n;
    }
}

static int think_all; // Ctrl-T: new and existing thinking blocks are shown in full

static void think_render(seg *s) {
    char a[24], h[96];
    fmt_int(a, sizeof a, s->ntok);
    snprintf(h, sizeof h, "%s thinking · %s tokens", s->exp ? "▾" : "▸", a);
    cells_utf8(h, strlen(h), F_DIM);
    flush_line(s, 0, 0, 1);
    const char *t = s->t.p ? s->t.p : "";
    size_t n = s->t.n;
    if (s->exp) {
        size_t i = 0;
        while (i < n) {
            const char *nl = memchr(t + i, '\n', n - i);
            const size_t le = nl ? (size_t)(nl - t) : n;
            cells_blanks(2, F_DIM);
            cells_utf8(t + i, le - i, F_DIM);
            flush_line(s, 2, 0, 0);
            i = nl ? le + 1 : n;
        }
    } else if (s->open) { // streaming: the last non-empty line, live
        while (n && (t[n - 1] == '\n' || t[n - 1] == ' ')) n--;
        size_t b = n;
        while (b && t[b - 1] != '\n') b--;
        if (n > b) {
            cells_blanks(2, F_DIM);
            cells_utf8(t + b, n - b, F_DIM);
            flush_line(s, 2, 1, 0);
        }
    }
}

static void seg_layout(seg *s) {
    if (s->laid_gen == s->gen && s->laid_w == RW) return;
    s->laid_gen = s->gen;
    s->laid_w = RW;
    s->nrows = 0;
    s->rb.n = 0;
    ncl = 0;
    switch (s->kind) {
    case S_NOTE: plain_render(s, 0, 0); break;
    case S_PANEL: plain_render(s, 0, 0); break;
    case S_USER: plain_render(s, F_BOLD, 1); break;
    case S_TOOL: plain_render(s, F_DIM, 1); break;
    case S_REPLY: md_render(s); break;
    case S_THINK: think_render(s); break;
    }
}

static void seg_free(seg *s) { free(s->t.p); free(s->rb.p); free(s->rows); }

// ---- the conversation

static chat *C;
static seg *segs;
static size_t nsegs, csegs;
static int cur_reply = -1, cur_think = -1;   // the segments being streamed into, or -1
static int R = 24, W = 80, need_clear, slot, busy, follow = 1, dirty, in_think, mouse_on;
static long top;                      // first visible conversation row while not following
static char *in_p;                    // the input box as the editor drew it (see term_ui.draw)
static size_t in_n;
static int in_rows = 1, in_crow, in_ccol = 2;
static double last_frame;
static volatile int ctrlc;            // a 0x03 byte was read while a reply streamed
static int approving;                 // a tool call waits for y / n / a: the box shows approve_text
static char approve_text[1400]; // the call's reason cut at 300 cells, 4 bytes at most per cell, and the fixed words
static int vis_seg[256];              // the segment of each visible pane row (for a click), -1 when none
static int vis_head[256];
static int vis_row[256];              // the row's index in its segment

static int seg_new(skind kind) {
    if (nsegs == csegs) { csegs = csegs ? csegs * 2 : 64; segs = realloc(segs, csegs * sizeof *segs); if (!segs) die("out of memory"); }
    segs[nsegs] = (seg){.kind = kind, .hilite = -1, .laid_gen = -1};
    return (int)nsegs++;
}

// Streamed text is checked a piece at a time and a piece can end inside a character: the unfinished start waits in s->pend for the next piece.
// A bidi control (U+202A-U+202E, U+2066-U+2069, the marks U+200E, U+200F and U+061C) is shown as U+FFFD, so streamed text cannot reorder the screen.
static int bidi_cp(uint32_t cp) { return (cp >= 0x202a && cp <= 0x202e) || (cp >= 0x2066 && cp <= 0x2069) || cp == 0x200e || cp == 0x200f || cp == 0x061c; }
static void seg_text(seg *s, const char *p, size_t n) { // control characters never reach the screen: only the newline and (as a space) the tab are kept
    unsigned char *in = xmalloc((size_t)s->npend + n + 1);
    memcpy(in, s->pend, (size_t)s->npend);
    if (n) memcpy(in + s->npend, p, n);
    const size_t tot = (size_t)s->npend + n;
    s->npend = 0;
    for (size_t i = 0; i < tot;) {
        const unsigned char c = in[i];
        if (c == '\n') { b_add(&s->t, "\n", 1); i++; continue; }
        if (c == '\t') { b_add(&s->t, " ", 1); i++; continue; }
        if (c < 0x20 || c == 0x7f) { i++; continue; }
        if (c < 0x80) { b_add(&s->t, &c, 1); i++; continue; }
        uint32_t cp;
        const int l = term_u8dec(in + i, tot - i, &cp);
        if (l == 0) { // incomplete at the end of the piece
            s->npend = (int)(tot - i);
            memcpy(s->pend, in + i, (size_t)s->npend);
            break;
        }
        if (l < 0) { b_add(&s->t, &c, 1); i++; continue; } // invalid: kept byte by byte as before
        if (bidi_cp(cp)) b_add(&s->t, "\xef\xbf\xbd", 3);
        else b_add(&s->t, in + i, (size_t)l);
        i += (size_t)l;
    }
    free(in);
    s->gen++;
    dirty = 1;
}

static void note(const char *text) {
    char *safe = term_clean(text, strlen(text), 1, 0);
    const int i = seg_new(S_NOTE);
    seg_text(&segs[i], safe, strlen(safe));
    free(safe);
}

static int total_rows(void) {
    RW = W;
    long n = 0;
    for (size_t i = 0; i < nsegs; i++) { seg_layout(&segs[i]); n += (long)segs[i].nrows; }
    return (int)n;
}

// ---- geometry and scrolling

static int sync_size(void) { // 1 when the size changed
    term_winch = 0;
    int r, c;
    if (!term_winsize(&r, &c)) return 0;
    if (r <= 0 || c <= 0) { r = 24; c = 80; }
    if (r == R && c == W) return 0;
    R = r;
    W = c;
    need_clear = 1;
    return 1;
}

static int input_height(void) {
    int ih = busy ? 1 : in_rows;
    const int cap = R / 2 > 1 ? R / 2 : 1; // up to half the screen rows, then the box scrolls
    return ih > cap ? cap : ih;
}
static int pane_height(void) { return R - 2 - input_height(); }

static long max_top(void) {
    const long h = pane_height(), n = total_rows();
    return n > h ? n - h : 0;
}

static void scroll_to(long t) {
    const long mt = max_top();
    if (follow) top = mt;
    if (t < 0) t = 0;
    if (t >= mt) { follow = 1; top = mt; } // the bottom: following again
    else { follow = 0; top = t; }
    dirty = 1;
}
static long cur_top(void) { const long mt = max_top(); return follow ? mt : (top > mt ? mt : top); }
static void scroll_key(term_key_kind k) {
    const long mt = max_top(), page = pane_height() > 1 ? pane_height() - 1 : 1, cur = cur_top();
    if (k == TK_PGUP) scroll_to(cur - page);
    else if (k == TK_PGDN) scroll_to(cur + page);
    else if (k == TK_HOME || k == TK_CTRL_HOME) { if (mt > 0) { follow = 0; top = 0; dirty = 1; } }
    else if (k == TK_END || k == TK_CTRL_END) { follow = 1; top = mt; dirty = 1; }
}

// ---- panels: a box over the top of the conversation; Esc closes it; while it is open it takes every key

typedef enum { P_NONE, P_TEXT, P_PICK, P_CONFIRM } pkind;
static struct {
    pkind kind;
    char title[256];  // safe text (term_clean), at most the panel width in cells
    seg s;            // the text, laid out at the box width
    long scroll;
    int sel, n_opt;
    char **opt;
} P;

static void panel_close(void) {
    if (P.kind == P_NONE) return;
    free(P.s.t.p);
    free(P.s.rb.p);
    free(P.s.rows);
    for (int i = 0; i < P.n_opt; i++) free(P.opt[i]);
    free(P.opt);
    memset(&P, 0, sizeof P);
    dirty = 1;
}
static void panel_open(pkind kind, const char *title, const char *text) {
    panel_close();
    P.kind = kind;
    char *ct = term_clean(title, strlen(title), 0, 60);
    snprintf(P.title, sizeof P.title, "%s", ct);
    free(ct);
    P.s = (seg){.kind = S_PANEL, .hilite = -1, .laid_gen = -1};
    char *body = term_clean(text, strlen(text), 1, 0); // a file, a tool result or a message may hold anything
    seg_text(&P.s, body, strlen(body));
    free(body);
    dirty = 1;
}
static int panel_width(void) { return W - 2 < 78 ? W - 2 : 78; }

// ---- the frame

static void draw_panel(buf *f, int h) {
    const int pw = panel_width(), inner = pw - 4, col = (W - pw) / 2 + 1;
    if (inner < 8 || h < 4) { // no room for the box: say so on the first row, the panel still closes with Esc
        static const char msg[] = "terminal too small - Esc closes";
        b_f(f, "\033[1;1H\033[2K\033[7m%.*s\033[0m", W < (int)sizeof msg - 1 ? W : (int)sizeof msg - 1, msg);
        return;
    }
    if (P.kind == P_PICK) {
        P.s.t.n = 0;
        for (int i = 0; i < P.n_opt; i++) { b_str(&P.s.t, P.sel == i ? "▶ " : "  "); b_str(&P.s.t, P.opt[i]); b_str(&P.s.t, "\n"); }
        P.s.hilite = P.sel;
        P.s.gen++;
    }
    RW = inner;
    seg_layout(&P.s);
    RW = W;
    const int n = (int)P.s.nrows, vis = h - 2 < n ? h - 2 : n;
    if (P.scroll > n - vis) P.scroll = n - vis;
    if (P.scroll < 0) P.scroll = 0;
    const char *hint = P.kind == P_PICK ? "Up/Down, Enter applies, Esc closes" : P.kind == P_CONFIRM ? "y yes, n or Esc no" : "Esc closes";
    int row = 1;
    char *title = term_clean(P.title, strlen(P.title), 0, pw - 6 > 8 ? pw - 6 : 8); // never wider than the box, cut on a character boundary
    b_f(f, "\033[%d;1H\033[2K\033[%d;%dH\033[0m\033[7m┌─ %s ", row, row, col, title);
    row++;
    int used = 4 + term_text_cells(title);
    free(title);
    for (; used < pw - 1; used++) b_str(f, "─");
    b_str(f, "┐\033[0m");
    for (int i = 0; i < vis; i++) {
        const srow *r = &P.s.rows[P.scroll + i];
        b_f(f, "\033[%d;1H\033[2K\033[%d;%dH\033[0m\033[7m│ \033[0m", row, row, col);
        row++;
        b_add(f, P.s.rb.p + r->off, r->len);
        b_str(f, "\033[0m");
        for (int c = r->cols; c < inner; c++) b_str(f, " ");
        b_str(f, "\033[7m │\033[0m");
    }
    b_f(f, "\033[%d;1H\033[2K\033[%d;%dH\033[0m\033[7m└─ %s ", row, row, col, hint);
    used = 4 + (int)strlen(hint);
    for (; used < pw - 1; used++) b_str(f, "─");
    b_str(f, "┘\033[0m");
}

static void draw_frame(void) {
    sync_size();
    buf f = {0};
    b_str(&f, "\033[?25l\033[0m");
    if (need_clear || R < MIN_ROWS || W < MIN_COLS) { b_str(&f, "\033[2J"); need_clear = 0; }
    if (R < MIN_ROWS || W < MIN_COLS) {
        static const char msg[] = "terminal too small";
        b_str(&f, "\033[1;1H");
        b_add(&f, msg, W < (int)sizeof msg - 1 ? (size_t)(W > 0 ? W : 0) : sizeof msg - 1);
        term_wr(f.p, f.n);
        free(f.p);
        last_frame = now_sec();
        dirty = 0;
        return;
    }
    const int ih = input_height(), h = R - 2 - ih;
    const long nrows = total_rows(), mt = nrows > h ? nrows - h : 0;
    if (follow || top > mt) top = mt;
    // the conversation: the visible rows from the segment that holds row `top`
    {
        long g = 0;
        size_t si = 0;
        int i = 0;
        for (; si < nsegs && i < h; si++) {
            const seg *s = &segs[si];
            if (g + (long)s->nrows <= top) { g += (long)s->nrows; continue; }
            for (size_t r = top > g ? (size_t)(top - g) : 0; r < s->nrows && i < h; r++, i++) {
                b_f(&f, "\033[%d;1H\033[2K", i + 1);
                b_add(&f, s->rb.p + s->rows[r].off, s->rows[r].len);
                if (i < 256) { vis_seg[i] = (int)si; vis_head[i] = s->rows[r].head; vis_row[i] = (int)r; }
            }
            g += (long)s->nrows;
        }
        for (int k = i; k < h; k++) { b_f(&f, "\033[%d;1H\033[2K", k + 1); if (k < 256) vis_seg[k] = -1; }
    }
    // the rule between the conversation and the input box: the scroll hint, or the key help while the box is empty
    b_f(&f, "\033[%d;1H\033[2K\033[2m", h + 1);
    int cells = 0;
    if (!follow && W >= 30) { static const char hint[] = "-- scrolled, End follows "; b_str(&f, hint); cells = (int)sizeof hint - 1; }
    else if (!busy && P.kind == P_NONE && in_p && in_n == 2 && !memcmp(in_p, "> ", 2) && W >= 70) {
        static const char keys[] = "\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80 F1 help \xc2\xb7 Ctrl-P preset \xc2\xb7 Ctrl-T thinking \xc2\xb7 Ctrl-R reset \xc2\xb7 PgUp/PgDn scroll ";
        b_str(&f, keys);
        for (const char *k = keys; *k; k++) if (((unsigned char)*k & 0xc0) != 0x80) cells++; // one cell per character
    }
    for (; cells < W; cells++) b_str(&f, "\xe2\x94\x80");
    b_str(&f, "\033[0m");
    // the input box: the rows the editor drew, or a hint while a reply is generated; when it is taller than the box, the rows around the cursor
    const char *ip = in_p ? in_p : "";
    size_t iln = in_p ? in_n : 0;
    int first = in_crow >= ih ? in_crow - ih + 1 : 0;
    if (busy) { ip = approving ? approve_text : "  generating - Ctrl-C stops the reply"; iln = strlen(ip); first = 0; }
    const char *const end = ip + iln;
    int k = 0;
    const char *p = ip;
    for (int r = 0; k < ih; r++) {
        const char *nl = memmem(p, (size_t)(end - p), "\r\n", 2);
        const char *re = nl ? nl : end;
        if (r >= first) {
            b_f(&f, "\033[%d;1H\033[2K", h + 2 + k);
            if (busy) b_str(&f, "\033[2m");
            b_add(&f, p, (size_t)(re - p));
            b_str(&f, "\033[0m");
            k++;
        }
        if (!nl) break;
        p = nl + 2;
    }
    for (; k < ih; k++) b_f(&f, "\033[%d;1H\033[2K", h + 2 + k);
    // the status bar, the same fields as -i's
    char fl[6][96];
    int warn[6];
    const int n = chat_bar_fields(C, fl, warn);
    b_f(&f, "\033[%d;1H\033[2K\033[7m ", R);
    int used = 0;
    const int fit = term_bar_fit(fl, n, W, &used); // cells, not bytes
    size_t width = (size_t)used;
    for (int i = 0; i < fit; i++) {
        const size_t len = strlen(fl[i]);
        if (i) b_str(&f, " | ");
        if (warn[i]) { b_str(&f, "\033[1m"); b_add(&f, fl[i], len); b_str(&f, "\033[22m"); }
        else b_add(&f, fl[i], len);
    }
    for (size_t w = width + 1; w < (size_t)W; w++) b_str(&f, " ");
    b_str(&f, "\033[0m");
    if (P.kind != P_NONE) draw_panel(&f, h);
    else if (!busy) {
        const int crow = h + 2 + (in_crow - first), ccol = in_ccol + 1 > W ? W : in_ccol + 1;
        b_f(&f, "\033[%d;%dH\033[?25h", crow, ccol);
    }
    term_wr(f.p, f.n);
    free(f.p);
    last_frame = now_sec();
    dirty = 0;
}

// ---- pane keys: scrolling, the mouse, Ctrl-T

static void think_toggle_all(void) {
    think_all = !think_all;
    for (size_t i = 0; i < nsegs; i++) if (segs[i].kind == S_THINK) { segs[i].exp = think_all; segs[i].gen++; }
    dirty = 1;
}

// A mouse report: the wheel scrolls the pane (or the panel), a left click on a thinking header folds or unfolds it. 1 when it was used.
static void open_paste(long n); // /paste N and a click on a chip

// The number of the paste or file chip under column `col` (0-based) of row r of segment s, 0 when there is none: the row's text without its escape sequences.
static long chip_at(const seg *s, size_t r, int col) {
    const char *p = s->rb.p + s->rows[r].off;
    const size_t n = s->rows[r].len;
    char *plain = xmalloc(n + 1);
    int *start = xmalloc((n + 1) * sizeof *start);
    size_t np = 0;
    int c = 0;
    term_wstate ws = {0, 0};
    for (size_t i = 0; i < n;) {
        if (p[i] == '\033') { while (i < n && p[i] != 'm') i++; i++; continue; }
        uint32_t cp;
        const int l = term_u8dec((const unsigned char *)p + i, n - i, &cp);
        const size_t step = l > 0 ? (size_t)l : 1;
        const int w = l > 0 ? term_cell_width(cp, &ws) : 0;
        for (size_t k = 0; k < step && i + k < n; k++) { plain[np] = p[i + k]; start[np++] = c; }
        c += w;
        i += step;
    }
    plain[np] = 0;
    long found = 0;
    for (size_t i = 0; i < np && !found; i++) {
        if (plain[i] != '[' || (strncmp(plain + i, "[pasted #", 9) && strncmp(plain + i, "[file #", 7))) continue;
        const char *e = memchr(plain + i, ']', np - i);
        if (!e) continue;
        const size_t ei = (size_t)(e - plain);
        if (col >= start[i] && col <= start[ei]) found = strtol(plain + i + (plain[i + 1] == 'p' ? 9 : 7), NULL, 10);
    }
    free(plain);
    free(start);
    return found;
}

static int pane_mouse(const term_key *k) {
    const int wheel = (k->mb & 64) ? ((k->mb & 1) ? 1 : -1) : 0;
    if (P.kind != P_NONE) {
        if (wheel) { P.scroll += wheel * WHEEL_ROWS; if (P.scroll < 0) P.scroll = 0; dirty = 1; }
        return 1;
    }
    if (wheel) { scroll_to(cur_top() + wheel * WHEEL_ROWS); return 1; }
    if ((k->mb & 3) == 0 && !(k->mb & 32) && !k->mrel) { // the left button pressed
        const int row = k->my - 1;
        if (row >= 0 && row < pane_height() && row < 256 && vis_seg[row] >= 0 && vis_head[row]) {
            seg *s = &segs[vis_seg[row]];
            s->exp = !s->exp;
            s->gen++;
            dirty = 1;
        } else if (row >= 0 && row < pane_height() && row < 256 && vis_seg[row] >= 0 && segs[vis_seg[row]].kind == S_USER) { // a paste or file chip of a sent message opens like /paste N
            const long n = chip_at(&segs[vis_seg[row]], (size_t)vis_row[row], k->mx - 1);
            if (n > 0) open_paste(n);
        }
    }
    return 1;
}

// ---- what the editor and the signals ask of the screen

static void ui_draw_input(const char *r, size_t n, int nrows_, int crow, int ccol) {
    free(in_p);
    in_p = xmalloc(n + 1);
    memcpy(in_p, r, n);
    in_p[n] = 0;
    in_n = n;
    in_rows = nrows_;
    in_crow = crow;
    in_ccol = ccol;
    draw_frame();
}
static void ui_winch(void) { sync_size(); draw_frame(); }
static int ui_cols(void) { return W; }
static void ui_note(const char *text) { note(text); draw_frame(); }


// ---- the panels' content

static buf cap;       // the text the chat module reports while a command's output is going to a panel
static int capturing;

// Runs a chat command whose output is a panel (/stats, /help): the message goes to cap instead of the conversation.
static void command_panel(const char *title, const char *cmd, const char *prefix) {
    cap.n = 0;
    capturing = 1;
    chat_command(C, cmd, "");
    capturing = 0;
    buf t = {0};
    if (prefix) b_str(&t, prefix);
    if (cap.n) b_add(&t, cap.p, cap.n);
    panel_open(P_TEXT, title, t.p ? t.p : "");
    free(t.p);
}

static void open_help(void) {
    static const char keys[] =
        "F1                    this help (F1 or Esc closes it)\n"
        "Ctrl-P                choose a preset (arrows, Enter)\n"
        "Ctrl-T                show or hide all thinking (a click on a thinking line folds one)\n"
        "Ctrl-R                reset the conversation (asks y/n)\n"
        "PgUp PgDn             scroll the conversation; so do Home and End while the box is empty, Ctrl-Home and Ctrl-End always, and the mouse wheel\n"
        "/settings             the settings in force and where each comes from (a panel)\n"
        "/stats                the statistics (a panel); /paste N shows a paste or file in full (a panel); so does a click on its chip in a sent message\n"
        "/preset               without a name: the preset picker\n"
        "\n";
    command_panel("help", "/help", keys);
}

static void open_settings(void) {
    char *mp = NULL;
    size_t ml = 0;
    FILE *f = open_memstream(&mp, &ml);
    if (!f) die_errno("open_memstream");
    const repl_cfg *c = C->c;
    fprintf(f, "preset %s\n\n", c->preset ? c->preset : "none");
    settings_print(c->st, f);
    fprintf(f, "\nthinking text   %s on screen\ndrafting        up to %d per step (as loaded)\nexpert cache    %zu MiB (as loaded)\ncontext         %d tokens, batch %d\n", C->show_think ? "shown" : "hidden",
            c->draft_max, c->cache_mib, c->n_ctx, c->n_ubatch);
    fclose(f);
    panel_open(P_TEXT, "settings", mp);
    free(mp);
}

static void open_picker(void) {
    const repl_cfg *c = C->c;
    const int n = profile_resolved_n_presets();
    char **names = n ? xmalloc((size_t)n * sizeof *names) : NULL;
    for (int i = 0; i < n; i++) names[i] = xstrdup(profile_resolved_preset_name(i));
    if (!n) { free(names); note("no presets to choose from\n"); return; }
    panel_open(P_PICK, "presets", "");
    P.opt = names;
    P.n_opt = n;
    for (int i = 0; i < n; i++) if (c->preset && !strcmp(c->preset, names[i])) P.sel = i;
}

static void open_confirm(void) { panel_open(P_CONFIRM, "reset", "Start a new conversation? The context is cleared, the system prompt stays.\n\ny = reset    n = keep\n"); }

static void panel_key(term_key_kind k, const term_key *tk) {
    const long page = P.s.nrows > 3 ? 8 : 1;
    if (k == TK_ESC || k == TK_CTRL_C || k == TK_F1) { panel_close(); return; }
    if (k == TK_MOUSE) { pane_mouse(tk); return; }
    if (P.kind == P_CONFIRM) {
        if (k == TK_CHAR && (tk->cp == 'y' || tk->cp == 'Y')) { panel_close(); chat_command(C, "/reset", ""); }
        else if (k == TK_CHAR && (tk->cp == 'n' || tk->cp == 'N')) panel_close();
        return;
    }
    if (P.kind == P_PICK) {
        if (k == TK_UP && P.sel > 0) P.sel--;
        else if (k == TK_DOWN && P.sel < P.n_opt - 1) P.sel++;
        else if (k == TK_HOME || k == TK_CTRL_HOME) P.sel = 0;
        else if (k == TK_END || k == TK_CTRL_END) P.sel = P.n_opt - 1;
        else if (k == TK_ENTER) {
            char *name = xstrdup(P.opt[P.sel]);
            panel_close();
            chat_command(C, "/preset", name);
            free(name);
        }
        return;
    }
    if (k == TK_UP) P.scroll--;
    else if (k == TK_DOWN) P.scroll++;
    else if (k == TK_PGUP) P.scroll -= page;
    else if (k == TK_PGDN) P.scroll += page;
    else if (k == TK_HOME || k == TK_CTRL_HOME) P.scroll = 0;
    else if (k == TK_END || k == TK_CTRL_END) P.scroll = 1 << 20; // clamped at the next draw
}

// The key hook of the editor: every key comes here first. 1 when it was taken.
static int ui_key(term_key_kind k, const term_key *tk, size_t input_len) {
    if (k == TK_PASTE_BEGIN || k == TK_PASTE_END) return 0; // a paste goes to the box even with a panel open
    if (P.kind != P_NONE) { panel_key(k, tk); draw_frame(); return 1; }
    switch (k) {
    case TK_PGUP: case TK_PGDN: case TK_CTRL_HOME: case TK_CTRL_END: scroll_key(k); break;
    case TK_HOME: case TK_END: if (input_len) return 0; scroll_key(k); break;
    case TK_CTRL_A: case TK_CTRL_E: return 0;
    case TK_MOUSE: pane_mouse(tk); break;
    case TK_CTRL_T: think_toggle_all(); break;
    case TK_F1: open_help(); break;
    case TK_CTRL_P: open_picker(); break;
    case TK_CTRL_R: open_confirm(); break;
    case TK_ESC: break;
    default: return 0;
    }
    draw_frame();
    return 1;
}

// ---- what the chat module reports

static void ui_token(void *u, const char *piece, size_t n, int hidden) {
    (void)u;
    if (hidden) return;
    if (in_think && cur_think >= 0) { seg_text(&segs[cur_think], piece, n); segs[cur_think].ntok++; return; }
    if (cur_reply < 0) cur_reply = seg_new(S_REPLY);
    seg_text(&segs[cur_reply], piece, n);
}
static void think_close(void) {
    if (cur_think >= 0) {
        seg *s = &segs[cur_think];
        const char *tag = C->c->st->v[PK_THINK_CLOSE].str;
        const size_t tl = tag ? strlen(tag) : 0;
        if (tl && s->t.n >= tl && !memcmp(s->t.p + s->t.n - tl, tag, tl)) { s->t.n -= tl; s->t.p[s->t.n] = 0; }
        s->open = 0;
        s->gen++;
    }
    cur_think = -1;
    cur_reply = -1;
    in_think = 0;
    dirty = 1;
}
static void ui_think(void *u, chat_think_ev ev) {
    (void)u;
    switch (ev) {
    case CHAT_THINK_BEGIN:
        cur_think = seg_new(S_THINK);
        segs[cur_think].open = 1;
        segs[cur_think].exp = think_all;
        cur_reply = -1;
        in_think = 1;
        dirty = 1;
        break;
    case CHAT_THINK_BEGIN_HIDDEN: note("[thinking hidden]\n"); break;
    case CHAT_THINK_END: case CHAT_THINK_CUT: think_close(); break;
    }
}
static void ui_reply_end(void *u) { (void)u; note("\n"); cur_reply = -1; draw_frame(); }
// ---- tool calls: a line in the conversation for the call and one for its result (a chip; /result N shows the whole result in a panel), approval in the input box

typedef struct { char *summary, *result; int status; } trec;
static trec *tres;
static int ntres, ctres;

static void tool_line(const char *text) {
    const int i = seg_new(S_TOOL);
    seg_text(&segs[i], text, strlen(text));
    cur_reply = -1;
}
// The tool-call line: the summary is cleaned, then cut at 700 cells on a character boundary. malloc'd.
static char *tool_call_text(int n, const char *summary) {
    char *cs = term_clean(summary, strlen(summary), 0, 700);
    const size_t tn = strlen(cs) + 64;
    char *t = xmalloc(tn);
    snprintf(t, tn, "▸ tool %d · %s\n", n, cs);
    free(cs);
    return t;
}
static void ui_tool_call(void *u, int n, const char *summary) {
    (void)u;
    char *t = tool_call_text(n, summary);
    tool_line(t);
    free(t);
    draw_frame();
}
static void ui_tool_result(void *u, int n, const char *summary, const char *result, int status, int user) {
    (void)u;
    (void)n;
    if (ntres == ctres) { ctres = ctres ? ctres * 2 : 16; tres = realloc(tres, (size_t)ctres * sizeof *tres); if (!tres) die("out of memory"); }
    tres[ntres++] = (trec){xstrdup(summary), xstrdup(result), status};
    const int num = ntres; // the number /result takes: the results of this conversation, from 1
    size_t lines = 0;
    for (const char *p = result; *p; p++) lines += *p == '\n';
    char a[24], t[300];
    fmt_int(a, sizeof a, (long)strlen(result));
    static const char *const word[] = {"ran", "not allowed", "refused", "error"};
    snprintf(t, sizeof t, "  [result #%d · %s · %zu lines · %s bytes]\n", num, word[status], lines, a);
    tool_line(t);
    if (user) {
        char title[32];
        snprintf(title, sizeof title, "result #%d", num);
        panel_open(P_TEXT, title, result);
    }
    draw_frame();
}
// The approval line in the input box: the reason is cleaned, then cut at 300 cells on a character boundary.
static void approval_text(const char *why) {
    char *cw = term_clean(why, strlen(why), 0, 300);
    snprintf(approve_text, sizeof approve_text, "  allow this call? %s - y yes, n no, a always for this kind", cw);
    free(cw);
}
static int ui_tool_approve(void *u, const tool_call *c, const char *why, const char *cls) {
    (void)u;
    (void)c;
    (void)cls;
    approval_text(why);
    approving = 1;
    draw_frame();
    int answer = -1;
    double partial = 0;
    while (answer < 0) {
        if (term_winch && sync_size()) dirty = 1;
        if (term_wait(100) < 0) { answer = 0; break; }
        if (dirty) draw_frame();
        while (term_pending() && answer < 0) {
            term_key k;
            const term_key_kind kind = term_key_decode(&k);
            if (kind == TK_MORE_ESC || kind == TK_MORE_UTF8) { if (!partial) partial = now_sec(); else if (now_sec() - partial > 0.05) { term_discard(term_partial_len()); partial = 0; } break; }
            partial = 0;
            if (kind == TK_CHAR && (k.cp == 'y' || k.cp == 'Y')) answer = 1;
            else if (kind == TK_CHAR && (k.cp == 'a' || k.cp == 'A')) answer = 2;
            else if ((kind == TK_CHAR && (k.cp == 'n' || k.cp == 'N')) || kind == TK_ENTER) answer = 0;
            else if (kind == TK_CTRL_C) { ctrlc = 1; answer = 0; }
        }
        if (term_pending() && answer < 0) { const double now = now_sec(); if (partial && now - partial > 0.05) { term_discard(term_partial_len()); partial = 0; } }
    }
    approving = 0;
    draw_frame();
    return answer;
}

static void ui_message(void *u, chat_msg_kind kind, const char *text) {
    (void)u;
    (void)kind;
    if (capturing) b_str(&cap, text);
    else note(text); // note() makes the text safe
}

// Keys polled while a reply streams: the pane keys (scrolling, the mouse, Ctrl-T) work, Ctrl-C stops the reply, every other typed key is held (`held`) and
// put back in front of the input queue when the turn ends, so the editor takes them as if they had been typed then. The input queue is read at every poll;
// a sequence that is not complete yet waits for its rest, and a lone ESC or a stale half sequence is dropped after PARTIAL_MS (the editor's 50 ms), so it
// never blocks the keys behind it. A bracketed paste is held whole, up to its end mark, which may arrive during a later poll.
// The polls happen at the chat module's ticks (every token and prefill batch), so a key can wait as long as one token or batch takes; the 50 ms rule is
// therefore counted in polls, not in wall time (docs/dev/interactive.md).
#define PARTIAL_MS 0.05
static buf held;
static int pasting;
static double partial_since;
static size_t partial_len; // the queue length when the clock was last started

static void poll_keys(void) {
    term_wait(0); // reads whatever arrived (also when a partial sequence is queued)
    for (;;) {
        size_t n;
        const unsigned char *q = term_queue(&n);
        if (!n) { partial_since = 0; partial_len = 0; break; }
        if (pasting) {
            const unsigned char *end = memmem(q, n, "\033[201~", 6);
            const size_t take = end ? (size_t)(end - q) + 6 : (n > 5 ? n - 5 : 0); // the last 5 bytes may be the start of the end mark
            b_add(&held, q, take);
            term_discard(take);
            if (!end) break;
            pasting = 0;
            continue;
        }
        if (n >= 6 && !memcmp(q, "\033[200~", 6)) { b_add(&held, q, 6); term_discard(6); pasting = 1; continue; }
        unsigned char raw[64];
        const size_t rn = n < sizeof raw ? n : sizeof raw;
        memcpy(raw, q, rn);
        term_key k;
        const term_key_kind kind = term_key_decode(&k);
        if (kind == TK_MORE_ESC || kind == TK_MORE_UTF8) {
            const double now = now_sec();
            if (!partial_since || n > partial_len) { partial_since = now; partial_len = n; } // new bytes of the sequence restart the clock, as in the editor
            else if (now - partial_since >= PARTIAL_MS) { term_discard(term_partial_len()); partial_since = 0; partial_len = 0; continue; }
            break;
        }
        partial_since = 0;
        partial_len = 0;
        size_t n2;
        term_queue(&n2);
        const size_t used = n - n2 < rn ? n - n2 : rn;
        switch (kind) {
        case TK_CTRL_C: ctrlc = 1; break;
        case TK_PGUP: case TK_PGDN: case TK_CTRL_HOME: case TK_CTRL_END: scroll_key(kind); break;
        case TK_MOUSE: pane_mouse(&k); break;
        case TK_CTRL_T: think_toggle_all(); break;
        case TK_HOME: case TK_END:
            if (!held.n) { scroll_key(kind); break; } // an empty box: the pane scrolls; text typed ahead: the key moves the cursor, after the reply
            b_add(&held, raw, used);
            break;
        case TK_CHAR: case TK_UP: case TK_DOWN: case TK_LEFT: case TK_RIGHT: case TK_DELETE: case TK_BACKSPACE: case TK_ENTER: case TK_NEWLINE: case TK_CTRL_D:
        case TK_KILL: case TK_REDRAW: case TK_F1: case TK_CTRL_P: case TK_CTRL_R:
            b_add(&held, raw, used); // typed ahead
            break;
        default: break; // bytes that mean nothing, a stray paste end
        }
    }
}

// The turn is over: what was typed or pasted during it goes to the editor, whole or as far as it has arrived.
static void release_held(void) {
    if (held.n) term_unread(held.p, held.n);
    held.n = 0;
    pasting = 0;
    partial_since = 0;
    partial_len = 0;
}

static FILE *poll_log; // SLUICE_TEST_POLL_LOG=path: the gap between two ticks of a reply and whether a reply was live, one line each (test only)

static void ui_status(void *u) {
    (void)u;
    static double last_trim, last_tick;
    if (term_winch && sync_size()) dirty = 1;
    poll_keys();
    const double now = now_sec();
    if (poll_log) {
        chat_status st;
        chat_status_get(C, &st);
        if (last_tick > 0) fprintf(poll_log, "%.1f %d\n", (now - last_tick) * 1000, st.live);
        last_tick = now;
    }
    if (now - last_trim >= 1.0) { term_stderr_trim(); last_trim = now; }
    if ((dirty && now - last_frame >= FRAME_GAP) || now - last_frame >= BAR_GAP) draw_frame();
}
static void ui_turn_end(void *u, int dropped) { (void)u; (void)dropped; draw_frame(); }
static int ui_interrupted(void *u) { (void)u; return ctrlc || term_int; }
static void ui_interrupt_clear(void *u) { (void)u; ctrlc = 0; term_int = 0; }
// /reset, /system, Ctrl-R y: the old conversation leaves the pane (messages, chips, thinking blocks, scroll position); the chat module prints the line that follows.
static void ui_new_conversation(void *u) {
    (void)u;
    term_paste_new_conversation();
    for (size_t i = 0; i < nsegs; i++) seg_free(&segs[i]);
    nsegs = 0;
    for (int i = 0; i < ntres; i++) { free(tres[i].summary); free(tres[i].result); }
    ntres = 0;
    cur_reply = cur_think = -1;
    in_think = 0;
    follow = 1;
    top = 0;
    need_clear = 1;
    dirty = 1;
}

// ---- commands: the panels and /paste need the editor's objects (/file is the editor's own), everything else is the chat module's

// Test only (SLUICE_TEST_TUI_FEED=path): the command /feed puts the file into the conversation as a reply, piece by piece through the same callbacks as
// generated tokens, without the model. \001B and \001E begin and end a thinking block, \001H holds until Ctrl-C, \001T ends a piece (a token), \001S writes 300 lines of 1000 bytes to stderr, \001W starts a thread that keeps writing lines to stderr until the feed ends, \001M a thread that writes 200 KB of filler and then 3000 numbered MARKER lines.
// SLUICE_TEST_TUI_FEED_CHUNK=N also cuts the pieces every N bytes, SLUICE_TEST_TUI_FEED_MS=N waits N ms after each piece (default 2).
static volatile int burst_stop;
static void *burst_main(void *a) { // \001W: writes lines to stderr as fast as it can, from another thread, until the feed ends (the stderr trim must not leave holes)
    (void)a;
    for (long n = 0; !burst_stop; n++) { fprintf(stderr, "burst line %ld %0970d\n", n, 0); usleep(50); }
    return NULL;
}

static void *marker_main(void *a) { // \001M: 200 KB of filler, then 3000 numbered lines, one every millisecond: the stderr trim must keep each exactly once, also those written while it waits
    (void)a;
    for (int k = 0; k < 200; k++) fprintf(stderr, "filler %03d %01000d\n", k, 0);
    for (int n = 0; n < 3000 && !burst_stop; n++) { fprintf(stderr, "MARKER %05d\n", n); usleep(1000); }
    return NULL;
}

static void feed_run(void) {
    const char *path = getenv("SLUICE_TEST_TUI_FEED");
    FILE *f = fopen(path, "rb");
    if (!f) { note("feed: cannot read the file\n"); return; }
    buf d = {0};
    char tmp[4096];
    size_t r;
    while ((r = fread(tmp, 1, sizeof tmp, f)) > 0) b_add(&d, tmp, r);
    fclose(f);
    const char *cs = getenv("SLUICE_TEST_TUI_FEED_CHUNK"), *ms = getenv("SLUICE_TEST_TUI_FEED_MS");
    const size_t chunk = cs ? (size_t)atoi(cs) : 0;
    const int wait_ms = ms ? atoi(ms) : 2;
    size_t i = 0;
    pthread_t burst;
    int bursting = 0;
    while (i < d.n && !ui_interrupted(NULL)) {
        if (d.p[i] == 1 && i + 1 < d.n) {
            const char m = d.p[i + 1];
            i += 2;
            if (m == 'B') ui_think(NULL, CHAT_THINK_BEGIN);
            else if (m == 'E') ui_think(NULL, CHAT_THINK_END);
            else if (m == 'S') { for (int k = 0; k < 300; k++) fprintf(stderr, "stderr line %03d %0980d\n", k, 0); fflush(stderr); }
            else if (m == 'M' && !bursting) { burst_stop = 0; bursting = !pthread_create(&burst, NULL, marker_main, NULL); }
            else if (m == 'W' && !bursting) { burst_stop = 0; bursting = !pthread_create(&burst, NULL, burst_main, NULL); }
            else if (m == 'H') while (!ui_interrupted(NULL)) { ui_status(NULL); usleep(10000); }
            continue;
        }
        size_t j = i;
        while (j < d.n && d.p[j] != 1) j++;
        for (size_t p = i; p < j && !ui_interrupted(NULL);) {
            const size_t l = chunk && j - p > chunk ? chunk : j - p;
            ui_token(NULL, d.p + p, l, 0);
            ui_status(NULL);
            if (wait_ms > 0) usleep((unsigned)wait_ms * 1000);
            p += l;
        }
        i = j;
    }
    if (bursting) { burst_stop = 1; pthread_join(burst, NULL); }
    free(d.p);
    if (in_think) ui_think(NULL, CHAT_THINK_CUT);
    if (ui_interrupted(NULL)) { ui_interrupt_clear(NULL); note("(interrupted)\n"); }
    ui_reply_end(NULL);
}

// The paste or file #n in a panel (titled with its label), or a note when there is none.
static void open_paste(long n) {
    const char *text = NULL;
    size_t len = 0;
    if (!term_paste_find(n, &text, &len)) { char m[64]; snprintf(m, sizeof m, "no paste #%ld in this conversation\n", n); note(m); return; }
    char title[160];
    const char *lb = term_paste_label(n);
    if (lb && *lb == '[') {
        const char *e = strstr(lb, " \xc2\xb7");
        snprintf(title, sizeof title, "%.*s", (int)(e ? (size_t)(e - lb - 1) : strlen(lb) - 2), lb + 1);
    } else snprintf(title, sizeof title, "paste #%ld", n);
    char *t = xmalloc(len + 1);
    memcpy(t, text, len);
    t[len] = 0;
    panel_open(P_TEXT, title, t);
    free(t);
}

static int run_command(char *line) { // 1 to quit
    char *arg = chat_split_command(line);
    if (!strcmp(line, "/paste")) {
        char *end;
        const long n = strtol(arg, &end, 10);
        if (!*arg || *end) note("usage: /paste N\n");
        else open_paste(n);
        return 0;
    }
    if (!strcmp(line, "/result")) {
        char *end;
        const long n = strtol(arg, &end, 10);
        if (!*arg || *end) note("usage: /result N (the number in a [result #N] chip)\n");
        else if (n < 1 || n > ntres) { char m[80]; snprintf(m, sizeof m, "no tool result #%ld in this conversation\n", n); note(m); }
        else { char title[32]; snprintf(title, sizeof title, "result #%ld", n); panel_open(P_TEXT, title, tres[n - 1].result); }
        return 0;
    }
    if (!strcmp(line, "/file")) { note("/file works in the input box only\n"); return 0; }
    if (!strcmp(line, "/stats")) { command_panel("stats", "/stats", NULL); return 0; }
    if (!strcmp(line, "/help")) { open_help(); return 0; }
    if (!strcmp(line, "/settings")) { open_settings(); return 0; }
    if (!strcmp(line, "/preset") && !*arg) { open_picker(); return 0; }
    if (!strcmp(line, "/feed") && getenv("SLUICE_TEST_TUI_FEED")) { feed_run(); return 0; }
    return chat_command(C, line, arg);
}

int tui_refuse(void) {
    const char *term = getenv("TERM");
    if (isatty(0) && isatty(1) && term && *term && strcmp(term, "dumb") != 0) return 0;
    fprintf(stderr, "the full-screen interface needs a terminal. For one answer use -p TEXT or -f FILE (add --chat for the chat template).\n");
    return 1;
}

int tui_run(repl_cfg *c, int mouse) {
    const chat_ui ui = {.u = NULL, .token = ui_token, .think = ui_think, .reply_end = ui_reply_end, .message = ui_message, .status = ui_status, .turn_end = ui_turn_end,
                        .interrupted = ui_interrupted, .interrupt_clear = ui_interrupt_clear, .new_conversation = ui_new_conversation,
                        .tool_call = ui_tool_call, .tool_approve = ui_tool_approve, .tool_result = ui_tool_result};
    C = chat_new(c, &ui);
    mouse_on = mouse;
    term_number_files(1);
    const char *pl = getenv("SLUICE_TEST_POLL_LOG");
    if (pl && !(poll_log = fopen(pl, "w"))) die_errno("open %s", pl);
    term_init();
    slot = term_restore_register();
    static const char leave[] = "\033[0m\033[?25h\033[?1049l", leave_mouse[] = "\033[0m\033[?25h\033[?1006l\033[?1000l\033[?1049l";
    if (mouse ? term_restore_set(slot, leave_mouse, sizeof leave_mouse - 1) : term_restore_set(slot, leave, sizeof leave - 1)) die("the terminal restore string is too long");
    term_restore_arm(slot);
    term_capture_stderr(); // a die() message or a warning is shown after the alternate screen is left (term_restore)
    static const char enter[] = "\033[?1049h\033[2J", enter_mouse[] = "\033[?1000h\033[?1006h";
    term_wr(enter, sizeof enter - 1);
    if (mouse) term_wr(enter_mouse, sizeof enter_mouse - 1);
    const term_ui tu = {.winch = ui_winch, .cols = ui_cols, .draw = ui_draw_input, .key = ui_key, .note = ui_note};
    term_set_ui(&tu);
    term_use_editor(1);
    term_raw_enter();
    sync_size();
    {
        char a[24], kv[32], m[160];
        fmt_int(a, sizeof a, c->n_ctx);
        snprintf(kv, sizeof kv, "%.2f GiB KV", (double)c->n_ctx * (double)model_kv_cell_bytes(c->m) / (1 << 30));
        snprintf(m, sizeof m, "context %s tokens (%s). /help lists the commands, /quit leaves\n\n", a, kv);
        note(m);
    }
    double last_int = 0;
    for (;;) {
        busy = 0;
        in_rows = 1;
        in_crow = 0;
        in_ccol = 2;
        draw_frame();
        int interrupted, is_cmd;
        char *msg = term_read_message(1, &interrupted, &is_cmd);
        if (!msg) {
            if (interrupted) {
                const double now = now_sec();
                term_int = 0;
                if (last_int > 0 && now - last_int < PROMPT_QUIT_SECONDS) break;
                last_int = now;
                note("press Ctrl-C again or /quit to exit\n");
                continue;
            }
            break; // end of input
        }
        last_int = 0;
        size_t n = strlen(msg);
        while (n && (msg[n - 1] == '\n' || msg[n - 1] == ' ' || msg[n - 1] == '\t')) msg[--n] = 0;
        if (!n) { free(msg); continue; }
        {
            const char *disp = term_message_display(); // the message as the box showed it: pastes and files as chips
            size_t dn = disp ? strlen(disp) : n;
            if (!disp) disp = msg;
            while (dn && (disp[dn - 1] == '\n' || disp[dn - 1] == ' ' || disp[dn - 1] == '\t')) dn--;
            const int si = seg_new(S_USER);
            seg_text(&segs[si], "> ", 2);
            seg_text(&segs[si], disp, dn);
            cur_reply = -1;
        }
        follow = 1; // sending a message shows the end of the conversation
        int quit = 0;
        busy = 1;
        term_raw_enter(); // ISIG stays off during the reply: Ctrl-C is the byte 0x03, read by ui_status
        ctrlc = 0;
        draw_frame();
        if (is_cmd) quit = run_command(msg);
        else chat_run_turn(C, msg);
        busy = 0;
        release_held();
        free(msg);
        if (quit) break;
    }
    const char *hist_path = getenv("SLUICE_TEST_DUMP_HISTORY"); // test only: the token ids of the context
    if (hist_path) {
        FILE *f = fopen(hist_path, "w");
        if (!f) die_errno("open %s", hist_path);
        int n;
        const int *h = model_history(c->m, &n);
        const int np = model_n_past(c->m);
        for (int i = 0; i < np && i < n; i++) fprintf(f, "%d\n", h[i]);
        fclose(f);
    }
    term_restore();
    if (poll_log) fclose(poll_log);
    chat_free(C);
    C = NULL;
    term_free();
    panel_close();
    for (size_t i = 0; i < nsegs; i++) seg_free(&segs[i]);
    free(segs);
    free(cl);
    free(cap.p);
    for (int i = 0; i < ntres; i++) { free(tres[i].summary); free(tres[i].result); }
    free(tres);
    free(in_p);
    free(held.p);
    return 0;
}
