#include "screen.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "term.h"

#define MIN_WIDTH 20
#define MIN_HEIGHT 8

// A style is attributes plus a role, which stands for a pair of colours.
enum { BOLD = 1, ITALIC = 2, REVERSE = 4 };
enum { R_TEXT, R_SECOND, R_ACCENT, R_BORDER, R_CODE, R_CARD, R_CARD_ACCENT, R_OK, R_WARN, R_ERR, R_SEL, R_COUNT };
#define ROLE(r) ((r) << 3)

typedef struct {
    unsigned char r, g, b, index;  // truecolour, and the entry of the 256 colours
} colour;

enum { C_CANVAS, C_CARD, C_BORDER, C_TEXT, C_SECOND, C_ACCENT, C_OK, C_OK_BG, C_WARN, C_WARN_BG, C_ERR, C_ERR_BG };

// "Slate & Sage" (dark) and "Warm Paper" (light). The index is the nearest of the 256 colours, except where that would
// lose the difference: the light card (254, not the canvas's 255) and the light success colour (29, not a grey).
static const colour palettes[2][12] = {
    {{0x14, 0x16, 0x19, 233}, {0x1c, 0x1f, 0x24, 234}, {0x2d, 0x32, 0x3b, 236}, {0xe6, 0xe9, 0xef, 255},
     {0x8e, 0x96, 0xa4, 246}, {0x7a, 0xa2, 0xf7, 111}, {0x7f, 0xb0, 0x88, 108}, {0x1b, 0x2a, 0x22, 235},
     {0xe0, 0xa9, 0x6d, 179}, {0x2b, 0x23, 0x19, 235}, {0xe0, 0x7a, 0x7a, 174}, {0x2c, 0x1c, 0x1e, 235}},
    {{0xf7, 0xf6, 0xf2, 255}, {0xee, 0xec, 0xe6, 254}, {0xd5, 0xd1, 0xc8, 252}, {0x1e, 0x22, 0x29, 235},
     {0x5c, 0x64, 0x70, 241}, {0x2b, 0x5b, 0x9e, 25}, {0x2e, 0x6f, 0x40, 29}, {0xe3, 0xf0, 0xe6, 254},
     {0x9a, 0x5b, 0x13, 94}, {0xf7, 0xec, 0xd9, 230}, {0xb3, 0x3a, 0x3a, 131}, {0xf6, 0xe2, 0xe2, 224}},
};

static const struct {
    unsigned char fg, bg;
} roles[R_COUNT] = {
    [R_TEXT] = {C_TEXT, C_CANVAS},       [R_SECOND] = {C_SECOND, C_CANVAS}, [R_ACCENT] = {C_ACCENT, C_CANVAS},
    [R_BORDER] = {C_BORDER, C_CANVAS},   [R_CODE] = {C_ACCENT, C_CARD},     [R_CARD] = {C_TEXT, C_CARD},
    [R_CARD_ACCENT] = {C_ACCENT, C_CARD}, [R_OK] = {C_OK, C_OK_BG},          [R_WARN] = {C_WARN, C_WARN_BG},
    [R_ERR] = {C_ERR, C_ERR_BG},          [R_SEL] = {C_TEXT, C_CARD},
};

static look current;  // of the layout at hand
static int net_off;   // commands run without a network
static const char *home_read;  // what of the home folder they can read

void layout_look(const look *l) { current = *l; }

static int look_key(void) { return 1 + current.colour * 4 + current.light * 2 + current.ascii + current.transparent * 256; }

static const char *const glyphs[G_COUNT][2] = {
    [G_PROMPT] = {"›", ">"},      [G_CLOSED] = {"▸", ">"},   [G_OPEN] = {"▾", "v"},
    [G_RULE] = {"─", "-"},        [G_BULLET] = {"•", "-"},   [G_CODE_TOP] = {"┌─", "+-"},
    [G_CODE_END] = {"└─", "+-"}, [G_CODE_BAR] = {"│", "|"}, [G_CUT] = {"›", ">"},
    [G_DOTS] = {"…", "..."},      [G_DOT] = {"·", "-"},      [G_OK] = {"✓", "[ok]"},
    [G_FAIL] = {"✗", "[x]"},      [G_BUSY] = {"●", "*"},     [G_HALF] = {"◐", "~"},
    [G_WARN] = {"⚠", "!"},        [G_ARROW] = {"▶", "->"},
};

const char *glyph(glyph_id g, int ascii) { return glyphs[g][ascii != 0]; }

#define G(g) glyph(g, current.ascii)

void tone_tag(tone t, long n, char *out, size_t size) {
    static const char *const words[TONE_COUNT] = {"", "[OK]", "[WARN]", "[ERR]", "[ACTION REQUIRED]", "[ELEVATED]",
                                                  "[SYSTEM ACCESS]", "+", "-"};
    if (t == TONE_ADDED || t == TONE_REMOVED)
        snprintf(out, size, "[%s %ld]", words[t], n);
    else
        snprintf(out, size, "%s", words[t]);
}

static int tone_role(tone t) {
    switch (t) {
    case TONE_OK:
    case TONE_ADDED: return R_OK;
    case TONE_WARN:
    case TONE_ACTION:
    case TONE_SYSTEM: return R_WARN;
    case TONE_ERR:
    case TONE_ELEVATED:
    case TONE_REMOVED: return R_ERR;
    default: return R_SECOND;
    }
}

int theme_known(const char *name) { return !strcmp(name, "dark") || !strcmp(name, "light") || !strcmp(name, "auto"); }

look look_detect(const char *theme, int ascii) {
    look l = {0};
    const char *term = getenv("TERM"), *ct = getenv("COLORTERM"), *fgbg = getenv("COLORFGBG");
    if (!getenv("NO_COLOR") && term && *term && strcmp(term, "dumb"))
        l.colour = ct && (!strcmp(ct, "truecolor") || !strcmp(ct, "24bit")) ? 24 : 256;
    l.light = !strcmp(theme, "light");
    if (!strcmp(theme, "auto") && fgbg) {  // "FG;BG" or "FG;x;BG": the background's number
        const char *last = strrchr(fgbg, ';');
        char *end;
        const long bg = last ? strtol(last + 1, &end, 10) : -1;
        l.light = last && end != last + 1 && !*end && (bg == 7 || (bg >= 9 && bg <= 15));
    }
    static const char *const vars[] = {"LC_ALL", "LC_CTYPE", "LANG"};
    const char *locale = NULL;
    for (int i = 0; i < 3 && !(locale && *locale); i++) locale = getenv(vars[i]);
    int utf8 = 0;
    for (const char *p = locale ? locale : ""; *p; p++)
        utf8 |= !strncasecmp(p, "utf-8", 5) || !strncasecmp(p, "utf8", 4);
    l.ascii = ascii || !utf8;
    return l;
}

// ---- strings and rows

typedef struct {
    char *p;
    size_t len, cap;
    int failed;
} str;

static void add(str *s, const char *p, size_t n) {
    if (s->failed) return;
    if (s->len + n + 1 > s->cap) {
        size_t cap = (s->len + n + 1) * 2;
        char *q = realloc(s->p, cap);
        if (!q) {
            s->failed = 1;
            return;
        }
        s->p = q;
        s->cap = cap;
    }
    memcpy(s->p + s->len, p, n);
    s->len += n;
    s->p[s->len] = 0;
}

static void add_s(str *s, const char *p) { add(s, p, strlen(p)); }

static void push(rows *r, str *s) {
    if (r->n == r->cap) {
        size_t cap = r->cap ? 2 * r->cap : 32;
        char **p = realloc(r->p, cap * sizeof *p);
        if (!p) {
            free(s->p);
            *s = (str){0};
            return;
        }
        r->p = p;
        r->cap = cap;
    }
    r->p[r->n] = s->p ? s->p : strdup("");
    if (r->p[r->n]) r->n++;
    *s = (str){0};
}

void rows_free(rows *r) {
    for (size_t i = 0; i < r->n; i++) free(r->p[i]);
    free(r->p);
    *r = (rows){0};
}

// ---- cells: characters with their width and style

typedef struct {
    char u[4];
    uint8_t n, width, style;
} cell;

typedef struct {
    cell *c;
    size_t n, cap;
    term_wstate ws;
} cells;

// adds safe, valid UTF-8 (what term_clean returns)
static void add_cells(cells *l, const char *s, size_t n, int style) {
    for (size_t i = 0; i < n;) {
        uint32_t cp;
        int len = term_u8dec((const unsigned char *)s + i, n - i, &cp);
        if (len <= 0) len = 1, cp = '?';
        if (l->n == l->cap) {
            size_t cap = l->cap ? 2 * l->cap : 128;
            cell *c = realloc(l->c, cap * sizeof *c);
            if (!c) return;
            l->c = c;
            l->cap = cap;
        }
        cell *c = &l->c[l->n++];
        memcpy(c->u, s + i, (size_t)len);
        c->n = (uint8_t)len;
        c->width = (uint8_t)term_cell_width(cp, &l->ws);
        c->style = (uint8_t)style;
        i += (size_t)len;
    }
}

static void put_style(str *s, int style) {
    add_s(s, "\x1b[0");
    if (style & BOLD) add_s(s, ";1");
    if (style & REVERSE) add_s(s, ";7");
    if (current.colour) {
        if (style & ITALIC) add_s(s, ";3");
        const int role = style >> 3;
        const colour *pal = palettes[current.light];
        const colour *fg = &pal[roles[role].fg], *bg = &pal[roles[role].bg];
        // Transparent (main-screen) mode lets the terminal's own background shine through.
        // Only semantic diff/badge roles (R_OK/R_WARN/R_ERR) and selected autocomplete rows (R_SEL) emit a background.
        const int want_bg = !current.transparent || role == R_OK || role == R_WARN || role == R_ERR || role == R_SEL;
        const int want_fg = !current.transparent || role != R_TEXT;
        char code[64];
        if (current.colour == 24) {
            if (want_fg && want_bg)
                snprintf(code, sizeof code, ";38;2;%d;%d;%d;48;2;%d;%d;%d", fg->r, fg->g, fg->b, bg->r, bg->g, bg->b);
            else if (want_fg)
                snprintf(code, sizeof code, ";38;2;%d;%d;%d", fg->r, fg->g, fg->b);
            else if (want_bg)
                snprintf(code, sizeof code, ";48;2;%d;%d;%d", bg->r, bg->g, bg->b);
            else
                code[0] = 0;
        } else {
            if (want_fg && want_bg)
                snprintf(code, sizeof code, ";38;5;%d;48;5;%d", fg->index, bg->index);
            else if (want_fg)
                snprintf(code, sizeof code, ";38;5;%d", fg->index);
            else if (want_bg)
                snprintf(code, sizeof code, ";48;5;%d", bg->index);
            else
                code[0] = 0;
        }
        add_s(s, code);
    }
    add_s(s, "m");
}

static void put_cells(str *s, const cell *c, size_t n) {
    int style = -1;
    for (size_t i = 0; i < n; i++) {
        if (c[i].style != style) put_style(s, style = c[i].style);
        add(s, c[i].u, c[i].n);
    }
    if (n) put_style(s, ROLE(R_TEXT));
}

static int width_of(const cell *c, size_t n) {
    int w = 0;
    for (size_t i = 0; i < n; i++) w += c[i].width;
    return w;
}

// Wraps a line of cells at spaces where it can. first and next are plain text in front of the rows.
static void wrap(rows *out, const cells *l, int width, const char *first, const char *next, int mark_style) {
    size_t at = 0;
    int row = 0;
    do {
        const char *mark = row++ ? next : first;
        str s = {0};
        cells m = {0};
        add_cells(&m, mark, strlen(mark), mark_style);
        put_cells(&s, m.c, m.n);
        const int room = width - width_of(m.c, m.n);
        free(m.c);
        size_t end = at, space = 0;
        int used = 0;
        while (end < l->n && used + l->c[end].width <= room) {
            if (l->c[end].u[0] == ' ') space = end;
            used += l->c[end++].width;
        }
        size_t next_at = end;
        if (end < l->n) {
            if (l->c[end].u[0] == ' ')
                next_at = end + 1;
            else if (space > at)
                end = space, next_at = space + 1;
            else if (end == at)
                end = next_at = at + 1;  // a character wider than the row
        }
        while (end > at && end < l->n && l->c[end - 1].u[0] == ' ') end--;
        put_cells(&s, l->c + at, end - at);
        push(out, &s);
        at = next_at;
    } while (at < l->n);
}

// Safe text of one source line: no control characters or bidi marks (term_clean), tabs as spaces. malloc'd.
static char *safe_line(const char *p, size_t n) {
    char *clean = term_clean(p, n, 1, 0);
    str s = {0};
    add_s(&s, "");
    int col = 0;
    for (const char *q = clean; *q; q++) {
        if (*q == '\t') {
            do add_s(&s, " ");
            while (++col % 4);
        } else if (*q != '\n') {
            if (current.ascii && (unsigned char)*q >= 0x80) {  // one "?" for each character
                if ((*q & 0xc0) != 0x80) add_s(&s, "?"), col++;
                continue;
            }
            add(&s, q, 1);
            col += (*q & 0xc0) != 0x80;
        }
    }
    free(clean);
    return s.p;
}

// the next line of the text, without its end; 0 when there is none
static int next_line(const char **at, const char *end, const char **line, size_t *len) {
    if (*at >= end) return 0;
    const char *nl = memchr(*at, '\n', (size_t)(end - *at));
    *line = *at;
    *len = (size_t)((nl ? nl : end) - *at);
    if (*len && (*line)[*len - 1] == '\r') (*len)--;
    *at = nl ? nl + 1 : end;
    return 1;
}

// ---- Markdown

// the closing mark of an inline span that begins at s, or NULL
static const char *closing(const char *s, const char *mark) {
    const size_t n = strlen(mark);
    if (strncmp(s, mark, n) || !s[n] || s[n] == ' ') return NULL;
    for (const char *p = s + n + 1; (p = strstr(p, mark)); p++)
        if (*mark == '`' || p[-1] != ' ') return p;
    return NULL;
}

static void inline_cells(cells *l, const char *s, int style) {
    while (*s) {
        const char *end;
        if ((end = closing(s, "`"))) {
            add_cells(l, s + 1, (size_t)(end - s - 1), current.colour ? (style & 7) | ROLE(R_CODE) : style | REVERSE);
            s = end + 1;
        } else if ((end = closing(s, "**"))) {
            add_cells(l, s + 2, (size_t)(end - s - 2), style | BOLD);
            s = end + 2;
        } else if (s[0] == '*' && s[1] != '*' && (end = closing(s, "*"))) {
            add_cells(l, s + 1, (size_t)(end - s - 1), style | ITALIC);
            s = end + 1;
        } else {
            size_t n = *s == '*' && s[1] == '*' ? 2 : 1;
            while (((unsigned char)s[n] & 0xc0) == 0x80) n++;
            add_cells(l, s, n, style);
            s += n;
        }
    }
}

void layout_markdown(rows *out, const char *text, size_t len, int width) {
    const char *at = text, *line;
    size_t n;
    int code = 0;
    while (next_line(&at, text + len, &line, &n)) {
        char *s = safe_line(line, n);
        if (!s) return;
        const char *t = s + strspn(s, " ");
        cells l = {0};
        str row = {0};
        const int card = ROLE(R_CARD), edge = ROLE(R_CARD_ACCENT);
        if (!strncmp(t, "```", 3)) {
            if (current.transparent) {
                const int bstyle = ROLE(R_BORDER), lstyle = ROLE(R_SECOND);
                const char *rule = G(G_RULE);
                add_cells(&l, rule, strlen(rule), bstyle);
                add_cells(&l, rule, strlen(rule), bstyle);
                add_cells(&l, rule, strlen(rule), bstyle);
                if (!code && t[3]) add_cells(&l, " ", 1, lstyle), add_cells(&l, t + 3, strlen(t + 3), lstyle);
            } else {
                const char *mark = G(code ? G_CODE_END : G_CODE_TOP);
                add_cells(&l, mark, strlen(mark), edge);
                if (!code && t[3]) add_cells(&l, " ", 1, edge), add_cells(&l, t + 3, strlen(t + 3), edge);
            }
            code = !code;
            wrap(out, &l, width, "", "", 0);
        } else if (code) {
            if (current.transparent) {
                // Copy-clean code lines: no left gutter and no right-side padding.
                add_cells(&l, s, strlen(s), ROLE(R_TEXT));
                size_t k = l.n;
                if (width_of(l.c, k) > width) {
                    while (k && width_of(l.c, k) > width - 1) k--;
                    l.n = k;
                    add_cells(&l, G(G_CUT), strlen(G(G_CUT)), ROLE(R_SECOND));
                }
            } else {
                add_cells(&l, G(G_CODE_BAR), strlen(G(G_CODE_BAR)), edge);
                add_cells(&l, " ", 1, card);
                add_cells(&l, s, strlen(s), card);
                size_t k = l.n;
                if (width_of(l.c, k) > width) {  // code is cut at the edge, not wrapped
                    while (k && width_of(l.c, k) > width - 1) k--;
                    l.n = k;
                    add_cells(&l, G(G_CUT), strlen(G(G_CUT)), edge);
                } else if (current.colour) {
                    while (width_of(l.c, l.n) < width) add_cells(&l, " ", 1, card);
                }
            }
            put_cells(&row, l.c, l.n);
            push(out, &row);
        } else if (*t == '#') {
            while (*t == '#') t++;
            inline_cells(&l, t + (*t == ' '), BOLD);
            wrap(out, &l, width, "", "", 0);
        } else if ((*t == '-' || *t == '*' || *t == '+') && t[1] == ' ') {
            add_cells(&l, s, (size_t)(t - s), 0);
            add_cells(&l, G(G_BULLET), strlen(G(G_BULLET)), 0);
            add_cells(&l, " ", 1, 0);
            inline_cells(&l, t + 2, 0);
            wrap(out, &l, width, "", "  ", 0);
        } else {
            inline_cells(&l, s, 0);
            wrap(out, &l, width, "", "", 0);
        }
        free(l.c);
        free(s);
    }
}

void layout_plain(rows *out, const char *text, size_t len, int width, const char *first, const char *next, const char *style) {
    const char *at = text, *line;
    size_t n;
    const int st = !strcmp(style, "dim")    ? ROLE(R_SECOND)
                   : !strcmp(style, "bold") ? BOLD
                   : !strcmp(style, "ok")   ? ROLE(R_OK)
                   : !strcmp(style, "warn") ? ROLE(R_WARN)
                   : !strcmp(style, "err")  ? ROLE(R_ERR)
                                            : 0;
    int begun = 0;
    while (next_line(&at, text + len, &line, &n)) {
        char *s = safe_line(line, n);
        if (!s) return;
        cells l = {0};
        add_cells(&l, s, strlen(s), st);
        wrap(out, &l, width, begun ? next : first, next, (st & BOLD) | ROLE(R_ACCENT));
        begun = 1;
        free(l.c);
        free(s);
    }
}

// ---- the view

void view_init(view *v) {
    memset(v, 0, sizeof *v);
    v->rules = -1;
    v->context_used = v->context_limit = -1;
    v->speed = -1;
    v->speed_live = v->cache_hit = -1;
    v->name = "Gideon";
    v->follow = 1;
    v->input = "";
    v->hint = "";
    v->watch = v->modal_hit = -1;
}

void view_free(view *v) {
    for (size_t i = 0; i < v->n; i++) {
        free(v->e[i].text);
        free(v->e[i].title);
        free(v->e[i].note);
        rows_free(&v->e[i].made);
    }
    free(v->e);
    free(v->shown);
    view_init(v);
}

void entry_append(entry *e, const char *text, size_t len) {
    if (e->len + len + 1 > e->cap) {
        size_t cap = (e->len + len + 1) * 2;
        char *p = realloc(e->text, cap);
        if (!p) return;
        e->text = p;
        e->cap = cap;
    }
    memcpy(e->text + e->len, text, len);
    e->len += len;
    e->text[e->len] = 0;
}

entry *view_add(view *v, entry_kind kind, const char *text, size_t len) {
    if (v->n == v->cap) {
        size_t cap = v->cap ? 2 * v->cap : 32;
        entry *e = realloc(v->e, cap * sizeof *e);
        if (!e) return NULL;
        v->e = e;
        v->cap = cap;
    }
    entry *e = &v->e[v->n++];
    memset(e, 0, sizeof *e);
    e->kind = kind;
    entry_append(e, text, len);
    return e;
}

// The line of a card, and its result when open (at most CARD_LINES of it).
static void card_rows(entry *e, int width) {
    const int role = e->failed == 2 ? R_ACCENT : e->failed ? R_ERR : R_OK;
    const char *mark = e->failed == 2 ? G(G_BUSY) : !current.colour ? (e->failed ? "[ERR]" : "[OK]") : G(e->failed ? G_FAIL : G_OK);
    cells l = {0};
    char part[64];
    add_cells(&l, G(e->open ? G_OPEN : G_CLOSED), strlen(G(e->open ? G_OPEN : G_CLOSED)), ROLE(R_SECOND));
    add_cells(&l, " ", 1, 0);
    add_cells(&l, mark, strlen(mark), current.colour ? ROLE(role) : BOLD);
    add_cells(&l, " ", 1, 0);
    char *title = safe_line(e->title ? e->title : "", e->title ? strlen(e->title) : 0);
    if (title) add_cells(&l, title, strlen(title), 0);
    free(title);
    if (e->first_line) {
        snprintf(part, sizeof part, " (lines %ld%s%ld)", e->first_line, current.ascii ? "-" : "\u2013", e->last_line);
        add_cells(&l, part, strlen(part), ROLE(R_SECOND));
    }
    if (e->note) {
        snprintf(part, sizeof part, " %s ", G(G_DOT));
        add_cells(&l, part, strlen(part), ROLE(R_SECOND));
        char *note = safe_line(e->note, strlen(e->note));
        if (note) add_cells(&l, note, strlen(note), ROLE(R_SECOND));
        free(note);
    }
    if (e->ms >= 0 && e->first_line) {
        snprintf(part, sizeof part, " %s %ld ms", G(G_DOT), e->ms);
        add_cells(&l, part, strlen(part), ROLE(R_SECOND));
    }
    wrap(&e->made, &l, width, "", "  ", 0);
    free(l.c);
    if (!e->open || !e->len) return;
    size_t shown = 0;
    long lines = 0, more = 0;
    while (shown < e->len && lines < CARD_LINES) {
        const char *nl = memchr(e->text + shown, '\n', e->len - shown);
        shown = nl ? (size_t)(nl - e->text) + 1 : e->len;
        lines++;
    }
    for (size_t i = shown; i < e->len; i++) more += e->text[i] == '\n' || i + 1 == e->len;
    layout_plain(&e->made, e->text, shown, width, "  ", "  ", "dim");
    if (more) {
        char cut[96];
        snprintf(cut, sizeof cut, "%s %ld more lines are not shown here (the model got them)", G(G_DOTS), more);
        layout_plain(&e->made, cut, strlen(cut), width, "  ", "  ", "warn");
    }
}

static int visible_cells(const char *s) {
    term_wstate ws = {0};
    int w = 0;
    const size_t n = strlen(s);
    for (size_t i = 0; i < n;) {
        if (s[i] == '\x1b') {
            while (i < n && s[i] != 'm') i++;
            i++;
            continue;
        }
        uint32_t cp;
        int len = term_u8dec((const unsigned char *)s + i, n - i, &cp);
        if (len <= 0) len = 1, cp = '?';
        w += term_cell_width(cp, &ws);
        i += (size_t)len;
    }
    return w;
}

// The rows of content between two bars: "│ content │" (alt-screen) or clean indented rules (transparent).
static void framed(rows *out, const rows *content, int width, int role) {
    if (current.transparent) {
        const int edge = ROLE(role);
        for (size_t i = 0; i < content->n; i++) {
            str s = {0};
            put_style(&s, edge);
            add_s(&s, current.ascii ? "|" : "\u2502");
            put_style(&s, ROLE(R_TEXT));
            add_s(&s, " ");
            add_s(&s, content->p[i]);
            put_style(&s, ROLE(R_TEXT));
            push(out, &s);
        }
        return;
    }
    const int amber = BOLD | ROLE(role), inner = width - 4;
    for (size_t i = 0; i < content->n; i++) {
        str s = {0};
        put_style(&s, amber);
        add_s(&s, G(G_CODE_BAR));
        put_style(&s, ROLE(R_TEXT));
        add_s(&s, " ");
        add_s(&s, content->p[i]);
        put_style(&s, ROLE(R_TEXT));
        for (int w = visible_cells(content->p[i]); w < inner; w++) add_s(&s, " ");
        add_s(&s, " ");
        put_style(&s, amber);
        add_s(&s, G(G_CODE_BAR));
        put_style(&s, ROLE(R_TEXT));
        push(out, &s);
    }
}

static void frame_edge(rows *out, int top, int width, int role) {
    if (current.transparent) {
        str s = {0};
        put_style(&s, ROLE(role));
        for (int i = 0; i < width; i++) add_s(&s, G(G_RULE));
        put_style(&s, ROLE(R_TEXT));
        push(out, &s);
        return;
    }
    // the code frame's corners, closed on the right
    const char *left = current.ascii ? "+" : top ? "┌" : "└", *right = current.ascii ? "+" : top ? "┐" : "┘";
    str s = {0};
    put_style(&s, BOLD | ROLE(role));
    add_s(&s, left);
    for (int i = 2; i < width; i++) add_s(&s, G(G_RULE));
    add_s(&s, right);
    put_style(&s, ROLE(R_TEXT));
    push(out, &s);
}

// one paragraph of outside text, whatever line ends it holds
static void paragraph(rows *out, const char *label, const char *text, int width) {
    cells l = {0};
    add_cells(&l, label, strlen(label), BOLD);
    char *flat = strdup(text);
    for (char *p = flat; p && *p; p++)
        if (*p == '\n' || *p == '\r') *p = ' ';
    char *safe = flat ? safe_line(flat, strlen(flat)) : NULL;
    if (safe) add_cells(&l, safe, strlen(safe), 0);
    wrap(out, &l, width, "", "  ", 0);
    free(safe);
    free(flat);
    free(l.c);
}

// The lines of a diff, coloured, wrapped (nothing is cut off at the edge). The file names at the top are left out.
// Stops after limit rows; returns the lines that did not fit.
static long diff_rows(rows *out, const char *text, size_t len, int width, size_t limit) {
    const char *at = text, *end = text + len, *p;
    size_t n;
    long left = 0;
    int in_head = 1;
    while (next_line(&at, end, &p, &n)) {
        if (in_head && n >= 3 && (!strncmp(p, "---", 3) || !strncmp(p, "+++", 3))) continue;
        in_head = 0;
        if (limit && out->n >= limit) {
            left++;
            continue;
        }
        const int style = *p == '+' ? ROLE(R_OK) : *p == '-' ? ROLE(R_ERR) : *p == ' ' ? 0 : ROLE(R_SECOND);
        char *safe = safe_line(p, n);
        cells l = {0};
        if (safe) add_cells(&l, safe, strlen(safe), style);
        wrap(out, &l, width, "", " ", style);
        free(l.c);
        free(safe);
    }
    return left;
}

// the lines of a command, in full: nothing is cut
static void command_lines(rows *out, const char *text, size_t len, int width, const char *indent) {
    const char *at = text, *end = text + len, *p;
    size_t n;
    while (next_line(&at, end, &p, &n)) {
        char *safe = safe_line(p, n);
        cells l = {0};
        if (safe) add_cells(&l, safe, strlen(safe), BOLD);
        wrap(out, &l, width, indent, indent, 0);
        free(l.c);
        free(safe);
    }
}

static void reason_of(rows *out, const char *why, int width) {  // the model's words may not push the rest off the screen
    if (!why || !*why) why = "no reason given";
    size_t n = strlen(why);
    if (n > CARD_WHY) {
        n = CARD_WHY;
        while (n && ((unsigned char)why[n] & 0xc0) == 0x80) n--;
    }
    char shown[CARD_WHY + 8];
    snprintf(shown, sizeof shown, "%.*s%s", (int)n, why, why[n] ? "..." : "");
    paragraph(out, "Why: ", shown, width);
}

static void buttons(rows *out, const char *const *keys, size_t n, int inner) {
    int need = 0;
    for (size_t i = 0; i < n; i++) need += (int)strlen(keys[i]) + (i ? 2 : 0);
    // beside each other if they fit and the window is not narrow
    const int window = inner + 4 + (inner + 6 < NARROW_BELOW ? 2 : 4);
    layout_buttons(out, keys, n, need <= inner ? window : 0);
}

static void heading(rows *out, const char *text, int role, int width) {
    cells l = {0};
    add_cells(&l, text, strlen(text), current.colour ? BOLD | ROLE(role) : BOLD | REVERSE);
    wrap(out, &l, width, "", "", 0);
    free(l.c);
}

// a command that waits for a yes, or for the access, or that is never run
static void command_rows(entry *e, int width) {
    const char *command = e->text ? e->text : "", *folder = e->title ? e->title : "";
    rows r = {0};
    if (e->ask == ASK_ELEVATED) {  // no frame and no indent: the command is there to be copied
        heading(&e->made, "[ELEVATED] Not run: it asks for other rights", R_ERR, width);
        reason_of(&e->made, e->note, width);
        layout_plain(&e->made, "If you want it, run it yourself in your own terminal:", 53, width, "", "", "err");
        command_lines(&e->made, command, e->len, width, "");
        return;
    }
    const int system = e->ask == ASK_SYSTEM, role = system ? R_ERR : R_WARN, inner = width - 4;
    const int both = (CHANNEL_USER | CHANNEL_SYSTEM), asked = e->channels;
    heading(&r, !system ? (current.colour ? "Run a command" : "[ACTION REQUIRED] Run a command")
                : asked == both        ? "[SYSTEM ACCESS] This command asks for the user's services and the system bus"
                : asked & CHANNEL_USER ? "[SYSTEM ACCESS] This command asks for the user's services"
                                       : "[SYSTEM ACCESS] This command asks for the system bus", role, inner);
    command_lines(&r, command, e->len, inner, "  ");
    reason_of(&r, e->note, inner);
    if (system) {
        if (asked & CHANNEL_USER)
            paragraph(&r, "Opens: ", "the user's service manager and session bus. Through them a command can run anything as "
                                     "you, outside the sandbox.", inner);
        if (asked & CHANNEL_SYSTEM)
            paragraph(&r, "Opens: ", "the system bus. Through it a command can ask the system to change things, and for a user "
                                     "at this machine even to reboot or suspend it, without a password.", inner);
        paragraph(&r, "Note: ", "processes started through the bus run outside the sandbox; Ctrl+C and the time limit do not "
                               "end them.", inner);
        if (net_off) paragraph(&r, "Sandbox: ", NET_OFF ".", inner);
        if (home_read) paragraph(&r, "Readable in your home: ", home_read, inner);
        static const char *const keys[] = {"[A] grant access and run", "[W] run without it", "[R] do not run",
                                           "[N] reject with a note"};
        buttons(&r, keys, 4, inner);
    } else {
        paragraph(&r, "Folder: ", folder, inner);
        paragraph(&r, "Sandbox: ", net_off ? NET_OFF "; only the project folder is writable; your home folder is hidden; the "
                                             "service buses and daemons are closed."
                                           : "only the project folder is writable; your home folder is hidden; the network is on; "
                                             "the service buses and daemons are closed.", inner);
        if (home_read) paragraph(&r, "Readable in your home: ", home_read, inner);
        static const char *const keys[] = {"[A] approve and run", "[R] reject", "[N] reject with a note"};
        buttons(&r, keys, 3, inner);
    }
    frame_edge(&e->made, 1, width, role);
    framed(&e->made, &r, width, role);
    frame_edge(&e->made, 0, width, role);
    rows_free(&r);
}

static void ask_rows(entry *e, int width, int height) {
    if (e->ask == ASK_COMMAND || e->ask == ASK_SYSTEM || e->ask == ASK_ELEVATED) {
        command_rows(e, width);
        return;
    }
    const int inner = width - 4;
    rows r = {0};
    const char *head = e->ask == ASK_UNDO  ? "Undo a change"
                       : e->ask == ASK_READ ? "Read a hidden file or folder"
                       : e->creates         ? "Create a file"
                                            : "Edit a file";
    cells l = {0};
    char part[128];
    snprintf(part, sizeof part, "%s%s", current.colour ? "" : "[ACTION REQUIRED] ", head);
    add_cells(&l, part, strlen(part), current.colour ? BOLD | ROLE(R_WARN) : BOLD | REVERSE);
    wrap(&r, &l, inner, "", "", 0);
    free(l.c);
    snprintf(part, sizeof part, "%s%s", e->creates ? " (new file)" : "", e->hidden && e->ask != ASK_READ ? " (hidden file)" : "");
    const size_t size = strlen(e->title ? e->title : "") + strlen(part) + 1;
    char *target = malloc(size);
    if (target) snprintf(target, size, "%s%s", e->title ? e->title : "", part);
    paragraph(&r, "File: ", target ? target : "", inner);
    free(target);
    if (e->ask == ASK_EDIT) {  // the model's words may not push the file off the screen
        const char *why = e->note && *e->note ? e->note : "no reason given";
        size_t n = strlen(why);
        if (n > CARD_WHY) {
            n = CARD_WHY;
            while (n && ((unsigned char)why[n] & 0xc0) == 0x80) n--;
        }
        char shown[CARD_WHY + 8];
        snprintf(shown, sizeof shown, "%.*s%s", (int)n, why, why[n] ? "..." : "");
        paragraph(&r, "Why: ", shown, inner);
    }
    if (e->ask == ASK_UNDO && e->note) paragraph(&r, "Change: ", e->note, inner);
    const int folder = e->ask == ASK_READ && e->note && *e->note;
    if (folder) {
        char *name = malloc(strlen(e->note) + 2);
        if (name) sprintf(name, "%s/", e->note);
        paragraph(&r, "Folder: ", name ? name : e->note, inner);
        free(name);
    }
    if (e->ask == ASK_EDIT) {
        if (!current.colour) {
            char gone[40], come[40];
            tone_tag(TONE_REMOVED, e->removed, gone, sizeof gone);
            tone_tag(TONE_ADDED, e->added, come, sizeof come);
            snprintf(part, sizeof part, "%s %s", gone, come);
            layout_plain(&r, part, strlen(part), inner, "", "", "");
        }
        // as much of the change as leaves the file and the keys on the screen
        // the frame, the notice of a cut and the keys (one row, or four stacked) take the rest
        const int rest = (int)r.n + 3 + (inner >= 67 ? 1 : 4);
        const int room = height - rest > 2 ? height - rest : 2;
        rows d = {0};
        const long left = diff_rows(&d, e->text ? e->text : "", e->len, inner, (size_t)room);
        for (size_t i = 0; i < d.n && i < (size_t)room; i++) {  // a long line may wrap past the room
            str s = {0};
            add_s(&s, d.p[i]);
            push(&r, &s);
        }
        const int cut = d.n > (size_t)room;
        rows_free(&d);
        if (left || cut) {
            if (cut)
                snprintf(part, sizeof part, "%s more of the change is not shown: press d", G(G_DOTS));
            else
                snprintf(part, sizeof part, "%s %ld more lines of the change are not shown: press d", G(G_DOTS), left);
            layout_plain(&r, part, strlen(part), inner, "", "", "warn");
        }
    }
    static const char *const edit_keys[] = {"[A] approve and write", "[R] reject", "[N] reject with a note", "[d] diff"};
    static const char *const read_keys[] = {"[A] approve once", "[R] reject", "[N] reject with a note",
                                            "[F] allow this hidden folder for this session"};
    static const char *const undo_keys[] = {"[A] approve and undo", "[R] reject"};
    const char *const *keys = e->ask == ASK_EDIT ? edit_keys : e->ask == ASK_READ ? read_keys : undo_keys;
    const size_t n = e->ask == ASK_EDIT ? 4 : e->ask == ASK_READ ? (folder ? 4 : 3) : 2;
    int need = 0;
    for (size_t i = 0; i < n; i++) need += (int)strlen(keys[i]) + (i ? 2 : 0);
    // beside each other if they fit and the window is not narrow
    const int window = width + (width + 2 < NARROW_BELOW ? 2 : 4);
    layout_buttons(&r, keys, n, need <= inner ? window : 0);
    frame_edge(&e->made, 1, width, R_WARN);
    framed(&e->made, &r, width, R_WARN);
    frame_edge(&e->made, 0, width, R_WARN);
    rows_free(&r);
}

// the rows of one entry, made again only when something that shows has changed
static const rows *entry_rows(entry *e, int width, int height) {
    if (e->made.n && e->made_width == width && e->made_len == e->len && e->made_open == e->open &&
        e->made_tokens == e->tokens && e->made_look == look_key() && e->made_tone == (int)e->tone &&
        (e->kind != ENTRY_ASK || e->made_height == height))
        return &e->made;
    rows_free(&e->made);
    const char *text = e->text ? e->text : "";
    char first[48];
    if (e->kind == ENTRY_USER) {
        snprintf(first, sizeof first, "%s ", G(G_PROMPT));
        layout_plain(&e->made, text, e->len, width, first, "  ", "bold");
    } else if (e->kind == ENTRY_REPLY) {
        layout_markdown(&e->made, text, e->len, width);
    } else if (e->kind == ENTRY_TOOL) {
        card_rows(e, width);
    } else if (e->kind == ENTRY_ASK) {
        ask_rows(e, width, height);
    } else if (e->kind == ENTRY_NOTE) {
        const int role = tone_role(e->tone);
        *first = 0;
        if (!current.colour && e->tone != TONE_PLAIN) {  // the word says what the colour would
            char tag[40];
            long lines = 1;
            for (size_t i = 0; i + 1 < e->len; i++) lines += text[i] == '\n';
            tone_tag(e->tone, lines, tag, sizeof tag);
            snprintf(first, sizeof first, "%s ", tag);
        }
        layout_plain(&e->made, text, e->len, width, first, "",
                     role == R_OK ? "ok" : role == R_WARN ? "warn" : role == R_ERR ? "err" : "dim");
    } else {
        char head[80];
        snprintf(head, sizeof head, "%s Thought %s %d token%s", G(e->open ? G_OPEN : G_CLOSED), G(G_DOT), e->tokens,
                 e->tokens == 1 ? "" : "s");
        cells l = {0};
        add_cells(&l, head, strlen(head), current.transparent ? ROLE(R_SECOND) | ITALIC : ROLE(R_SECOND));
        wrap(&e->made, &l, width, "", "", 0);
        free(l.c);
        if (e->open) layout_plain(&e->made, text, e->len, width, "  ", "  ", "dim");
    }
    e->made_width = width;
    e->made_len = e->len;
    e->made_open = e->open;
    e->made_tokens = e->tokens;
    e->made_look = look_key();
    e->made_tone = (int)e->tone;
    e->made_height = height;
    return &e->made;
}

// a blank row between entries, but not between a reply and its thinking
static int gap_before(const view *v, size_t i) {  // a thought belongs to what follows it; cards stand together
    return i && v->e[i - 1].kind != ENTRY_THOUGHT && !(v->e[i - 1].kind == ENTRY_TOOL && v->e[i].kind == ENTRY_TOOL);
}

static long total_rows(view *v, int width) {
    long total = 0;
    for (size_t i = 0; i < v->n; i++) total += gap_before(v, i) + (long)entry_rows(&v->e[i], width, v->pane_height)->n;
    return total;
}

void view_scroll(view *v, long by) {
    const int width = v->n && v->e[0].made_width ? v->e[0].made_width : 80;
    const long end = total_rows(v, width) - v->pane_height, max = end > 0 ? end : 0;
    long top = v->follow ? max : v->top;
    top = by < -top ? 0 : by > max - top ? max : top + by;
    v->follow = top >= max;
    v->top = top;
}

long view_entry_at(const view *v, int screen_row) {
    const int i = screen_row - 1 - v->header_rows;
    return i >= 0 && i < v->shown_n ? v->shown[i] : -1;
}

// ---- the frame

// clears a row in the colours of a role and goes to its first cell inside the margin
static void at_row(str *f, int row, int role, int margin) {
    char at[32];
    snprintf(at, sizeof at, "\x1b[%d;1H", row);
    add_s(f, at);
    put_style(f, ROLE(role));
    add_s(f, "\x1b[2K");
    snprintf(at, sizeof at, "\x1b[%d;%dH", row, margin + 1);
    add_s(f, at);
}

static int cells_in(const char *text) {
    char *safe = safe_line(text, strlen(text));
    const int n = safe ? term_text_cells(safe) : 0;
    free(safe);
    return n;
}

// safe text cut to a width, from the right end if tail
static void put_cut(str *s, const char *text, int width, int style, int tail) {
    char *safe = safe_line(text, strlen(text));
    cells l = {0};
    if (safe) add_cells(&l, safe, strlen(safe), style);
    size_t from = 0, n = l.n;
    const int dots = cells_in(G(G_DOTS));
    put_style(s, style);
    if (width_of(l.c, n) > width) {
        if (tail) {
            while (from < n && width_of(l.c + from, n - from) > width - dots) from++;
            add_s(s, G(G_DOTS));
        } else {
            while (n && width_of(l.c, n) > width - dots) n--;
        }
    }
    put_cells(s, l.c + from, n - from);
    if (!tail && n < l.n) put_style(s, style), add_s(s, G(G_DOTS));
    free(l.c);
    free(safe);
}

// " · " between the items of a line
static void separator(char *out, size_t n) { snprintf(out, n, " %s ", G(G_DOT)); }

typedef struct {
    char text[200];
    int style;
} item;

// Items in a row, as far as they fit: the rest is left out from the right. The first is cut if need be.
static void put_items(str *f, const item *items, size_t n, int width) {
    char sep[16];
    separator(sep, sizeof sep);
    int used = 0;
    for (size_t i = 0; i < n; i++) {
        const int wide = (used ? 3 : 0) + cells_in(items[i].text);
        if (used && used + wide > width) break;
        if (used) put_style(f, ROLE(R_SECOND)), add_s(f, sep);
        put_cut(f, items[i].text, width - used - (used ? 3 : 0), items[i].style, 0);
        used += wide;
    }
}

// The hint's items, one per line, as far as they fit.
static void put_hint(str *f, const char *hint, int width) {
    item items[8];
    size_t n = 0;
    for (const char *p = hint; *p && n < 8;) {
        const size_t len = strcspn(p, "\n");
        snprintf(items[n].text, sizeof items[n].text, "%.*s", (int)len, p);
        items[n++].style = ROLE(R_SECOND);
        p += len + (p[len] == '\n');
    }
    put_items(f, items, n, width);
}

static void rules_text(const view *v, char *out, size_t n) {
    if (v->rules_error)
        snprintf(out, n, "%sAGENTS.md unreadable: %s", current.colour ? "" : "[ERR] ", v->rules_error);
    else if (v->rules < 0)
        snprintf(out, n, "no AGENTS.md");
    else
        snprintf(out, n, "AGENTS.md (%d rule%s)", v->rules, v->rules == 1 ? "" : "s");
}

// what the server says about itself and the conversation
static size_t server_items(const view *v, item *items) {
    size_t n = 0;
#define ITEM(...) snprintf(items[n].text, sizeof items[n].text, __VA_ARGS__), items[n++].style = ROLE(R_SECOND)
    ITEM("%.40s", v->name ? v->name : "Agent");
    if (v->model) ITEM("%.120s", v->model);
    if (v->status_unavailable) {  // in words; where there is no colour, with the tag that colour would have been
        snprintf(items[n].text, sizeof items[n].text, "%sstatus unavailable", current.colour ? "" : "[WARN] ");
        items[n++].style = ROLE(R_WARN);
    }
    if (v->state) ITEM("%.24s", v->state);
    if (v->thinking) ITEM("thinking %.24s", v->thinking);
    if (v->context_used >= 0 && v->context_limit > 0) ITEM("ctx %lld/%lld", v->context_used, v->context_limit);
    if (v->speed_live >= 0)
        ITEM("%.1f tok/s", v->speed_live);  // the answer that is coming, else the last one
    else if (v->speed >= 0)
        ITEM("%.1f tok/s", v->speed);
    if (v->cache_hit >= 0) ITEM("cache %.0f%%", v->cache_hit);
#undef ITEM
    return n;
}

// the header; returns its rows
// The lines of the drawer under the header, as many as the window can spare. Returns how many.
static int drawer_lines(const view *v, str *f, int first_row, int width, int margin, int room) {
    if (!v->drawer) return 0;
    if (room > 14) room = 14;
    int n = 0;
    for (const char *p = v->drawer; *p && n < room;) {
        const size_t len = strcspn(p, "\n");
        char line[600];
        snprintf(line, sizeof line, "%.*s", (int)(len < sizeof line - 1 ? len : sizeof line - 1), p);
        at_row(f, first_row + n, R_TEXT, margin);
        put_cut(f, line, width - 2 * margin, n ? ROLE(R_SECOND) : BOLD, 0);
        n++;
        p += len + (p[len] == '\n');
    }
    return n;
}

static int header(const view *v, str *f, int width, int margin, int room) {
    const int inner = width - 2 * margin;
    const int badge_style = v->remote ? (current.colour ? BOLD | ROLE(R_WARN) : BOLD | REVERSE) : ROLE(R_OK);
    const char *badge = v->remote ? "[REMOTE]" : "[LOCAL]";
    const int rules_style = v->rules_error ? ROLE(R_ERR) : ROLE(R_SECOND);
    char rules[300];
    rules_text(v, rules, sizeof rules);
    if (width < NARROW_BELOW) {  // one line, what matters most first
        item items[16];
        size_t n = 0;
        snprintf(items[n].text, sizeof items[n].text, "sluice-agent");
        items[n++].style = BOLD;
        snprintf(items[n].text, sizeof items[n].text, "%s", badge);
        items[n++].style = badge_style;
        snprintf(items[n].text, sizeof items[n].text, "%.190s", rules);
        items[n++].style = rules_style;
        const char *project = v->project ? v->project : "", *last = strrchr(project, '/');
        snprintf(items[n].text, sizeof items[n].text, "%.190s", last && last[1] ? last + 1 : project);
        items[n++].style = 0;
        n += server_items(v, items + n);
        at_row(f, 1, R_TEXT, margin);
        put_items(f, items, n, inner);
        return 1 + drawer_lines(v, f, 2, width, margin, room);
    }
    char name[48];
    snprintf(name, sizeof name, "sluice-agent %s ", G(G_DOT));
    const int badge_cells = cells_in(badge) + 2;
    // the rules beside the badge if they leave room for the folder
    const int rules_cells = cells_in(rules) + 2 + badge_cells + cells_in(name) + 8 <= inner ? cells_in(rules) + 2 : 0;
    const int right = badge_cells + rules_cells;
    at_row(f, 1, R_TEXT, margin);
    put_style(f, BOLD);
    add_s(f, name);
    put_cut(f, v->project ? v->project : "", inner - cells_in(name) - right, 0, 1);
    char column[24];
    snprintf(column, sizeof column, "\x1b[1;%dH", margin + inner - right + 1);
    add_s(f, column);
    if (rules_cells) {
        put_style(f, ROLE(R_TEXT));
        add_s(f, "  ");
        put_cut(f, rules, rules_cells - 2, rules_style, 0);
    }
    put_style(f, ROLE(R_TEXT));
    add_s(f, "  ");
    put_style(f, badge_style);
    add_s(f, badge);
    item items[10];
    at_row(f, 2, R_TEXT, margin);
    put_items(f, items, server_items(v, items), inner);
    return 2 + drawer_lines(v, f, 3, width, margin, room);
}

void layout_buttons(rows *out, const char *const *labels, size_t n, int window_width) {
    str row = {0};
    for (size_t i = 0; i < n; i++) {
        char *safe = safe_line(labels[i], strlen(labels[i]));
        if (row.len) add_s(&row, "  ");
        add_s(&row, safe ? safe : "");
        free(safe);
        if (window_width < NARROW_BELOW) push(out, &row);
    }
    if (row.len) push(out, &row);
}

// the input in rows of its own, and where the cursor is among them
static void input_rows(const view *v, int width, rows *out, long *cursor_row, int *cursor_col) {
    const char *text = v->input;
    const size_t len = strlen(text);
    const int room = width - 3;  // the mark, and a place for the cursor after the last cell
    size_t at = 0;
    *cursor_row = 0;
    *cursor_col = 2;
    do {
        cells l = {0};
        int used = 0;
        size_t i = at;
        while (i < len && text[i] != '\n') {
            size_t n = 1;
            while (((unsigned char)text[i + n] & 0xc0) == 0x80) n++;
            char *safe = safe_line(text + i, n);
            const size_t before = l.n;
            if (safe) add_cells(&l, safe, strlen(safe), ROLE(R_CARD));
            free(safe);
            const int w = width_of(l.c + before, l.n - before);
            if (used + w > room && used) {
                l.n = before;
                break;
            }
            if (v->cursor == i) *cursor_row = (long)out->n, *cursor_col = 2 + used;
            used += w;
            i += n;
        }
        if (v->cursor == i && (i == len || text[i] == '\n')) *cursor_row = (long)out->n, *cursor_col = 2 + used;
        str s = {0};
        if (out->n) {
            put_style(&s, ROLE(R_CARD));
            add_s(&s, "  ");
        } else {
            put_style(&s, ROLE(R_CARD_ACCENT));
            add_s(&s, G(G_PROMPT));
            put_style(&s, ROLE(R_CARD));
            add_s(&s, " ");
        }
        put_cells(&s, l.c, l.n);
        put_style(&s, ROLE(R_CARD));
        push(out, &s);
        free(l.c);
        const int newline = i < len && text[i] == '\n';
        at = i + (size_t)newline;
        if (!newline && i >= len) break;
        if (at == len && newline) {  // an empty last line
            str last = {0};
            add_s(&last, "  ");
            if (v->cursor == len) *cursor_row = (long)out->n, *cursor_col = 2;
            push(out, &last);
            break;
        }
    } while (at < len);
}

static int holds(const char *line, size_t n, const char *find) {
    const size_t m = strlen(find);
    for (size_t i = 0; m && i + m <= n; i++)
        if (!strncasecmp(line + i, find, m)) return 1;
    return 0;
}

// Plain text as rows; a search moves modal_top to the line of the next match, and that line is shown reversed.
static void plain_rows(view *v, rows *r, int width) {
    const char *text = v->modal_text, *at = text, *end = text + strlen(text), *p;
    size_t n, lines = 0, cap = 0;
    size_t *start = NULL;  // the first row of each line
    long first = -1, next = -1, from = v->modal_hit;
    while (next_line(&at, end, &p, &n)) {
        if (lines == cap) {
            cap = cap ? 2 * cap : 256;
            size_t *grown = realloc(start, cap * sizeof *grown);
            if (!grown) break;
            start = grown;
        }
        start[lines] = r->n;
        const int match = v->modal_find && holds(p, n, v->modal_find);
        if (match && v->modal_seek) {
            const int after = v->modal_seek == 2 ? (long)lines > from : (long)r->n >= v->modal_top;
            if (first < 0) first = (long)lines;
            if (after && next < 0) next = (long)lines;
        }
        char *safe = safe_line(p, n);
        cells l = {0};
        if (safe) add_cells(&l, safe, strlen(safe), match && (long)lines == from && !v->modal_seek ? REVERSE : 0);
        wrap(r, &l, width, "", "", 0);
        free(l.c);
        free(safe);
        lines++;
    }
    if (v->modal_seek) {
        const long hit = next >= 0 ? next : first;  // round to the first
        v->modal_missed = hit < 0;
        v->modal_seek = 0;
        if (hit >= 0) {
            v->modal_hit = hit;
            v->modal_top = (long)start[hit];
            rows_free(r);
            free(start);
            plain_rows(v, r, width);  // again, with the line marked
            return;
        }
    }
    free(start);
}

// a diff or a text over the whole screen: a title, the lines from modal_top, the hint
static void modal_frame(view *v, str *f, int width, int height, int margin) {
    const int inner = width - 2 * margin, pane = height - 3;
    rows r = {0};
    if (v->modal_plain)
        plain_rows(v, &r, inner);
    else
        diff_rows(&r, v->modal_text, strlen(v->modal_text), inner, 0);
    const long max = (long)r.n > pane ? (long)r.n - pane : 0;
    if (v->modal_top > max) v->modal_top = max;
    if (v->modal_top < 0) v->modal_top = 0;
    v->pane_height = pane;
    at_row(f, 1, R_TEXT, margin);
    put_cut(f, v->modal_title ? v->modal_title : "", inner, BOLD, 1);
    at_row(f, 2, R_TEXT, margin);
    put_style(f, ROLE(R_BORDER));
    for (int i = 0; i < inner; i++) add_s(f, G(G_RULE));
    for (int row = 0; row < pane; row++) {
        at_row(f, 3 + row, R_TEXT, margin);
        if (v->modal_top + row < (long)r.n) add_s(f, r.p[v->modal_top + row]);
    }
    rows_free(&r);
    at_row(f, height, R_TEXT, margin);
    put_hint(f, v->modal_plain && v->hint ? v->hint : "q back\nUp/Down\nPgUp/PgDn scroll", inner);
    v->shown_n = 0;
}

char *view_frame(view *v, int width, int height, size_t *len) {
    str f = {0};
    layout_look(&v->look);
    net_off = v->net_off;
    home_read = v->home_read && *v->home_read ? v->home_read : NULL;
    add_s(&f, "\x1b[?2026h\x1b[?25l");
    if (width < MIN_WIDTH || height < MIN_HEIGHT) {
        put_style(&f, ROLE(R_TEXT));
        add_s(&f, "\x1b[2J\x1b[1;1H");
        put_cut(&f, "too small", width, 0, 0);
        add_s(&f, "\x1b[?25h\x1b[?2026l");
        *len = f.len;
        v->shown_n = 0;
        return f.failed ? (free(f.p), NULL) : f.p;
    }
    const int margin = current.transparent ? 0 : (width < NARROW_BELOW ? 1 : 2), inner = width - 2 * margin;
    if (v->modal_text) {
        modal_frame(v, &f, width, height, margin);
        add_s(&f, "\x1b[?2026l");
        *len = f.len;
        return f.failed ? (free(f.p), NULL) : f.p;
    }
    rows box = {0};
    long cursor_row;
    int cursor_col;
    input_rows(v, inner, &box, &cursor_row, &cursor_col);
    const long box_height = (long)box.n > height / 2 ? height / 2 : (long)box.n;
    // The drawer takes what the header, the rule, the input box, the hint and two rows of the conversation leave, and at most half of
    // the rest; a tall input box shrinks it, never the other way round.
    const int base_rows = width < NARROW_BELOW ? 1 : 2;
    int room = height - base_rows - 1 - (int)box_height - 1 - 2;
    if (room > (height - 6) / 2) room = (height - 6) / 2;
    if (room < 0) room = 0;
    const int top_rows = header(v, &f, width, margin, room);
    v->header_rows = top_rows;
    long box_top = 0;
    if (cursor_row >= box_height) box_top = cursor_row - box_height + 1;

    const int pane = height - top_rows - 1 - (int)box_height - 1;
    // Inline autocomplete popup sits at the bottom of the conversation pane (above the rule), keeping header/input steady.
    int ac_rows = 0;
    size_t ac_from = 0;
    if (v->ac_items && v->ac_n && pane >= 2) {
        ac_rows = (int)(v->ac_n < AC_MAX_SHOW ? v->ac_n : AC_MAX_SHOW);
        if (ac_rows > pane - 1) ac_rows = pane - 1;
        if (ac_rows > 0) {
            const size_t sel = v->ac_sel < v->ac_n ? v->ac_sel : 0;
            if (sel >= (size_t)ac_rows) ac_from = sel - (size_t)ac_rows + 1;
        }
    }
    const int conv_pane = pane - ac_rows;
    v->pane_height = conv_pane;
    long *shown = realloc(v->shown, (size_t)(pane > 0 ? pane : 1) * sizeof *shown);
    if (shown) v->shown = shown;
    v->shown_n = shown ? conv_pane : 0;
    const long total = total_rows(v, inner), max = total > conv_pane ? total - conv_pane : 0;
    if (v->follow || v->top > max) v->top = max;
    long first = 0;  // of the entry at hand, among all rows
    int row = 0;
    for (size_t i = 0; i < v->n && row < conv_pane; i++) {
        const int gap = gap_before(v, i);
        const rows *r = entry_rows(&v->e[i], inner, conv_pane);
        for (long k = 0; k < gap + (long)r->n && row < conv_pane; k++) {
            if (first + k < v->top) continue;
            at_row(&f, top_rows + 1 + row, R_TEXT, margin);
            if (k >= gap) add_s(&f, r->p[k - gap]);
            if (row < v->shown_n) v->shown[row] = k >= gap ? (long)i : -1;
            if ((long)i == v->watch && k == gap) v->seen = 1;
            row++;
        }
        first += gap + (long)r->n;
    }
    for (; row < conv_pane; row++) {
        at_row(&f, top_rows + 1 + row, R_TEXT, margin);
        if (row < v->shown_n) v->shown[row] = -1;
    }
    // Render autocomplete popup rows right above the rule.
    if (ac_rows > 0) {
        int max_lbl = 10;
        for (int r = 0; r < ac_rows; r++) {
            const int cw = cells_in(v->ac_items[ac_from + (size_t)r].label);
            if (cw > max_lbl) max_lbl = cw;
        }
        if (max_lbl > inner / 2) max_lbl = inner / 2;
        for (int r = 0; r < ac_rows; r++) {
            const size_t idx = ac_from + (size_t)r;
            const int selected = idx == v->ac_sel;
            const ac_view_item *it = &v->ac_items[idx];
            at_row(&f, top_rows + 1 + conv_pane + r, selected ? R_CARD : R_TEXT, margin);
            const int lstyle = selected ? (current.colour ? BOLD | ROLE(R_CARD_ACCENT) : BOLD | REVERSE) : ROLE(R_ACCENT);
            const int dstyle = selected ? (current.colour ? ROLE(R_CARD) : REVERSE) : ROLE(R_SECOND);
            put_style(&f, lstyle);
            add_s(&f, selected ? G(G_PROMPT) : " ");
            add_s(&f, " ");
            put_cut(&f, it->label, max_lbl, lstyle, 0);
            const int lw = cells_in(it->label);
            for (int pad = lw; pad < max_lbl; pad++) { put_style(&f, lstyle); add_s(&f, " "); }
            const int desc_room = inner - 2 - max_lbl - 2;
            if (desc_room > 4 && it->desc && *it->desc) {
                put_style(&f, dstyle);
                add_s(&f, "  ");
                put_cut(&f, it->desc, desc_room, dstyle, 0);
            }
            if (selected && current.colour) {
                put_style(&f, ROLE(R_CARD));
            }
        }
    }

    at_row(&f, top_rows + 1 + pane, R_TEXT, margin);
    put_style(&f, ROLE(R_BORDER));
    char below[96] = "";
    if (!v->follow && box.n > 1)
        snprintf(below, sizeof below, " %ld lines %s %ld rows below (End) ", (long)box.n, G(G_DOT), total - v->top - conv_pane);
    else if (!v->follow)
        snprintf(below, sizeof below, " %ld rows below (End) ", total - v->top - conv_pane);
    else if (box.n > 1)
        snprintf(below, sizeof below, " %ld lines ", (long)box.n);
    const int below_cells = cells_in(below);
    if (below_cells > inner) below[0] = 0;
    const int rule_n = inner - (below[0] ? below_cells : 0);
    for (int i = 0; i < rule_n; i++) add_s(&f, G(G_RULE));
    put_style(&f, ROLE(R_SECOND));
    add_s(&f, below);
    for (long i = 0; i < box_height; i++) {
        at_row(&f, top_rows + 2 + pane + (int)i, R_CARD, margin);
        if (box_top + i < (long)box.n) add_s(&f, box.p[box_top + i]);
    }
    rows_free(&box);
    at_row(&f, height, R_TEXT, margin);
    put_hint(&f, v->hint, inner);
    char end[64];
    snprintf(end, sizeof end, "\x1b[%d;%dH\x1b[?25h\x1b[?2026l", top_rows + 2 + pane + (int)(cursor_row - box_top),
             margin + cursor_col + 1);
    put_style(&f, ROLE(R_CARD));
    add_s(&f, end);
    *len = f.len;
    return f.failed ? (free(f.p), NULL) : f.p;
}

entry *view_add_card(view *v, const char *title, const char *note, int failed, long first, long last, long ms,
                     const char *result, size_t len) {
    entry *e = view_add(v, ENTRY_TOOL, result, len);
    if (!e) return NULL;
    e->title = strdup(title);
    e->note = note && *note ? strdup(note) : NULL;
    e->failed = failed;
    e->first_line = first;
    e->last_line = last;
    e->ms = ms;
    return e;
}

entry *view_add_ask(view *v, ask_kind kind, const char *path, const char *why, const char *diff, int creates, int hidden,
                    long added, long removed) {
    entry *e = view_add(v, ENTRY_ASK, diff, strlen(diff));
    if (!e) return NULL;
    e->ask = kind;
    e->title = strdup(path);
    e->note = strdup(why);
    e->creates = creates;
    e->hidden = hidden;
    e->added = added;
    e->removed = removed;
    return e;
}

void view_settle(entry *e, const char *title, const char *note, int failed, long first, long last, long ms,
                 const char *details) {
    free(e->title);
    free(e->note);
    e->kind = ENTRY_TOOL;
    e->title = strdup(title);
    e->note = note && *note ? strdup(note) : NULL;
    e->failed = failed;
    e->first_line = first;
    e->last_line = last;
    e->ms = ms;
    e->open = 0;
    e->len = 0;
    entry_append(e, details, strlen(details));
    rows_free(&e->made);
}

// ---- Main-screen differential renderer (native scrollback, transparent background)

void main_term_init(main_term *mt) {
    memset(mt, 0, sizeof *mt);
    mt->force_full = 1;
}

void main_term_free(main_term *mt) {
    rows_free(&mt->prev);
    memset(mt, 0, sizeof *mt);
}

// Builds a compact 1-line startup banner: "<Gideon|Agent> · <model> · <path> [· AGENTS.md (N rules)] [· [REMOTE]]".
static void main_banner(const view *v, rows *out, int width) {
    str s = {0};
    char sep[16];
    separator(sep, sizeof sep);
    const char *who = v->name && *v->name ? v->name : "Agent";
    put_style(&s, BOLD);
    add_s(&s, who);
    int used = cells_in(who);
    if (v->model && *v->model) {
        const int maxm = width / 3 > 12 ? width / 3 : 12;
        if (used + 3 + 4 < width) {
            put_style(&s, ROLE(R_SECOND));
            add_s(&s, sep);
            put_cut(&s, v->model, width - used - 3 < maxm ? width - used - 3 : maxm, ROLE(R_ACCENT), 0);
            used += 3 + (cells_in(v->model) < maxm ? cells_in(v->model) : maxm);
        }
    }
    if (v->remote && used + 3 + 8 <= width) {
        put_style(&s, ROLE(R_SECOND));
        add_s(&s, sep);
        put_style(&s, current.colour ? BOLD | ROLE(R_WARN) : BOLD | REVERSE);
        add_s(&s, "[REMOTE]");
        used += 3 + 8;
    }
    char rules[200] = "";
    if (v->rules_error)
        snprintf(rules, sizeof rules, "%sAGENTS.md unreadable", current.colour ? "" : "[ERR] ");
    else if (v->rules >= 0)
        snprintf(rules, sizeof rules, "AGENTS.md (%d rule%s)", v->rules, v->rules == 1 ? "" : "s");
    const int rcells = rules[0] ? cells_in(rules) + 3 : 0;
    const char *proj = v->project && *v->project ? v->project : "";
    if (width < NARROW_BELOW) {
        const char *slash = strrchr(proj, '/');
        if (slash && slash[1]) proj = slash + 1;
    }
    const int proom = width - used - 3 - rcells;
    if (*proj && proom >= 6) {
        put_style(&s, ROLE(R_SECOND));
        add_s(&s, sep);
        put_cut(&s, proj, proom, ROLE(R_SECOND), 1);
        used += 3 + (cells_in(proj) < proom ? cells_in(proj) : proom);
    }
    if (rules[0] && used + rcells <= width) {
        put_style(&s, ROLE(R_SECOND));
        add_s(&s, sep);
        put_cut(&s, rules, width - used - 3, v->rules_error ? ROLE(R_ERR) : ROLE(R_SECOND), 0);
    }
    put_style(&s, ROLE(R_TEXT));
    push(out, &s);
}

static void push_rule(rows *out, int width, const char *badge) {
    str s = {0};
    char clean[128] = "";
    if (badge && *badge) snprintf(clean, sizeof clean, "%s", badge);
    int bcells = clean[0] ? cells_in(clean) : 0;
    if (bcells > width) clean[0] = 0, bcells = 0;
    const int left = width - bcells;
    put_style(&s, ROLE(R_BORDER));
    for (int i = 0; i < left; i++) add_s(&s, G(G_RULE));
    if (clean[0]) {
        put_style(&s, ROLE(R_SECOND));
        add_s(&s, clean);
    }
    put_style(&s, ROLE(R_TEXT));
    push(out, &s);
}

// Quiet single-line footer: left = metadata (model, think, ctx, speed, status error), right = short hint.
static void main_footer(const view *v, rows *out, int width) {
    char sep[16];
    separator(sep, sizeof sep);
    item left[8];
    size_t nl = 0;
    if (v->status_unavailable) {
        snprintf(left[nl].text, sizeof left[nl].text, "%sstatus unavailable", current.colour ? "" : "[WARN] ");
        left[nl++].style = ROLE(R_WARN);
    }
    if (v->model && *v->model && nl < 8) {
        snprintf(left[nl].text, sizeof left[nl].text, "%.40s", v->model);
        left[nl++].style = ROLE(R_SECOND);
    }
    if (v->thinking && *v->thinking && nl < 8) {
        snprintf(left[nl].text, sizeof left[nl].text, "think %.16s", v->thinking);
        left[nl++].style = ROLE(R_SECOND);
    }
    if (v->context_used >= 0 && v->context_limit > 0 && nl < 8) {
        const long long pct = v->context_used * 100 / v->context_limit;
        snprintf(left[nl].text, sizeof left[nl].text, "ctx %lld%%", pct);
        left[nl++].style = pct >= 85 ? ROLE(R_WARN) : ROLE(R_SECOND);
    }
    if (v->speed_live >= 0 && nl < 8) {
        snprintf(left[nl].text, sizeof left[nl].text, "%.1f tok/s", v->speed_live);
        left[nl++].style = ROLE(R_SECOND);
    } else if (v->speed >= 0 && nl < 8) {
        snprintf(left[nl].text, sizeof left[nl].text, "%.1f tok/s", v->speed);
        left[nl++].style = ROLE(R_SECOND);
    }
    char right[220] = "";
    if (v->hint && *v->hint) {
        size_t at = 0;
        for (const char *p = v->hint; *p;) {
            const size_t len = strcspn(p, "\n");
            char seg[160];
            snprintf(seg, sizeof seg, "%.*s", (int)(len < sizeof seg - 1 ? len : sizeof seg - 1), p);
            const size_t need = (at ? strlen(sep) : 0) + strlen(seg);
            if (at && at + need > (size_t)width) break;
            if (at) at += (size_t)snprintf(right + at, sizeof right - at, "%s", sep);
            at += (size_t)snprintf(right + at, sizeof right - at, "%s", seg);
            p += len + (p[len] == '\n');
            if (at >= sizeof right - 1) break;
        }
    }
    str s = {0};
    int rcells = right[0] ? cells_in(right) : 0;
    int lroom = width;
    if (rcells && rcells + 2 < width) lroom = width - rcells - 2;
    else if (rcells >= width) lroom = 0;
    int lused = 0;
    if (lroom > 0 && nl > 0) {
        for (size_t i = 0; i < nl; i++) {
            const int iw = (lused ? 3 : 0) + cells_in(left[i].text);
            if (lused && lused + iw > lroom) break;
            if (!lused && iw > lroom) {
                put_cut(&s, left[i].text, lroom, left[i].style, 0);
                lused = lroom;
                break;
            }
            if (lused) put_style(&s, ROLE(R_SECOND)), add_s(&s, sep);
            put_cut(&s, left[i].text, lroom - lused - (lused ? 3 : 0), left[i].style, 0);
            lused += iw;
        }
    }
    if (right[0]) {
        const int rem = width - lused;
        if (lused > 0 && rem > rcells + 1) {
            put_style(&s, ROLE(R_TEXT));
            for (int p = 0; p < rem - rcells; p++) add_s(&s, " ");
            put_cut(&s, right, rcells, ROLE(R_SECOND), 0);
        } else if (lused == 0) {
            put_cut(&s, right, width, ROLE(R_SECOND), 0);
        }
    }
    put_style(&s, ROLE(R_TEXT));
    push(out, &s);
}

int view_main_lines(view *v, int width, int height, rows *out, int *cur_row, int *cur_col, int *dock_row) {
    *out = (rows){0};
    *cur_row = 0;
    *cur_col = 2;
    *dock_row = 0;
    v->shown_n = 0;
    v->header_rows = 0;
    if (width < 4) width = 4;
    if (height < 4) height = 4;
    look l = v->look;
    l.transparent = 1;
    layout_look(&l);
    net_off = v->net_off;
    home_read = v->home_read && *v->home_read ? v->home_read : NULL;

    // 1. Compact 1-line startup banner (scrolls naturally into scrollback).
    main_banner(v, out, width);

    // 2. Conversation entries (cached per entry with transparent look_key).
    const int avail = height > 7 ? height - 6 : height > 4 ? height - 4 : height;
    v->pane_height = avail;
    long watch_first = -1;
    // Track which entry starts on each line so Enter (toggle_card) and --mouse clicks work in main-screen mode.
    long *entry_at = calloc(1, sizeof *entry_at);
    size_t ea_cap = 1, ea_n = 0;
    if (entry_at) entry_at[ea_n++] = -1;  // banner line 0
    for (size_t i = 0; i < v->n; i++) {
        if (i == 0 || gap_before(v, i)) {
            str blank = {0};
            add_s(&blank, "");
            push(out, &blank);
            if (ea_n == ea_cap) {
                size_t nc = ea_cap * 2;
                long *g = realloc(entry_at, nc * sizeof *g);
                if (g) entry_at = g, ea_cap = nc;
            }
            if (ea_n < ea_cap) entry_at[ea_n++] = -1;
        }
        if ((long)i == v->watch) watch_first = (long)out->n;
        const rows *r = entry_rows(&v->e[i], width, avail);
        for (size_t k = 0; k < r->n; k++) {
            str line = {0};
            add_s(&line, r->p[k]);
            push(out, &line);
            if (ea_n == ea_cap) {
                size_t nc = ea_cap * 2;
                long *g = realloc(entry_at, nc * sizeof *g);
                if (g) entry_at = g, ea_cap = nc;
            }
            if (ea_n < ea_cap) entry_at[ea_n++] = k == 0 ? (long)i : -1;
        }
    }

    // 3. Optional live spinner line while waiting for tokens or running tools.
    if (v->spinner && *v->spinner) {
        str sp = {0};
        if (v->n) {
            str blank = {0};
            add_s(&blank, "");
            push(out, &blank);
        }
        char *safe = safe_line(v->spinner, strlen(v->spinner));
        const char *p = safe ? safe : "";
        const char *space = strchr(p, ' ');
        if (space) {
            const int sw = cells_in(p) - cells_in(space);
            put_style(&sp, ROLE(R_ACCENT));
            add(&sp, p, (size_t)(space - p));
            put_cut(&sp, space, width > sw ? width - sw : 0, ROLE(R_SECOND), 0);
        } else {
            put_cut(&sp, p, width, ROLE(R_ACCENT), 0);
        }
        free(safe);
        put_style(&sp, ROLE(R_TEXT));
        push(out, &sp);
    }

    // Blank spacer before composer dock.
    {
        str blank = {0};
        add_s(&blank, "");
        push(out, &blank);
    }
    *dock_row = (int)out->n;

    // 4. Optional inline autocomplete popup directly above the top composer divider.
    if (v->ac_items && v->ac_n && height >= 7) {
        int ac_rows = (int)(v->ac_n < AC_MAX_SHOW ? v->ac_n : AC_MAX_SHOW);
        if (ac_rows > height - 5) ac_rows = height - 5;
        if (ac_rows > 0) {
            size_t ac_from = 0;
            const size_t sel = v->ac_sel < v->ac_n ? v->ac_sel : 0;
            if (sel >= (size_t)ac_rows) ac_from = sel - (size_t)ac_rows + 1;
            int max_lbl = 10;
            for (int r = 0; r < ac_rows; r++) {
                const int cw = cells_in(v->ac_items[ac_from + (size_t)r].label);
                if (cw > max_lbl) max_lbl = cw;
            }
            if (max_lbl > width / 2) max_lbl = width / 2;
            for (int r = 0; r < ac_rows; r++) {
                const size_t idx = ac_from + (size_t)r;
                const int selected = idx == v->ac_sel;
                const ac_view_item *it = &v->ac_items[idx];
                str line = {0};
                const int lstyle = selected ? (current.colour ? BOLD | ROLE(R_SEL) : BOLD | REVERSE) : ROLE(R_ACCENT);
                const int dstyle = selected ? (current.colour ? ROLE(R_SEL) : REVERSE) : ROLE(R_SECOND);
                put_style(&line, lstyle);
                add_s(&line, selected ? G(G_PROMPT) : " ");
                add_s(&line, " ");
                put_cut(&line, it->label, max_lbl, lstyle, 0);
                const int lw = cells_in(it->label);
                for (int pad = lw; pad < max_lbl; pad++) put_style(&line, lstyle), add_s(&line, " ");
                const int desc_room = width - 2 - max_lbl - 2;
                if (desc_room > 4 && it->desc && *it->desc) {
                    put_style(&line, dstyle);
                    add_s(&line, "  ");
                    put_cut(&line, it->desc, desc_room, dstyle, 0);
                }
                put_style(&line, ROLE(R_TEXT));
                push(out, &line);
            }
        }
    }

    // 5. Composer input rows (computed first so top rule can show "N lines").
    rows box = {0};
    long box_cur_row = 0;
    int box_cur_col = 2;
    input_rows(v, width, &box, &box_cur_row, &box_cur_col);
    const long max_box = height / 2 > 1 ? height / 2 : 1;
    const long box_h = (long)box.n > max_box ? max_box : (long)box.n;
    long box_top = 0;
    if (box_cur_row >= box_h) box_top = box_cur_row - box_h + 1;

    char badge[48] = "";
    if (box.n > 1) snprintf(badge, sizeof badge, " %ld lines ", (long)box.n);
    push_rule(out, width, badge);

    const int input_start = (int)out->n;
    const int empty_input = (!v->input || !*v->input);
    for (long i = 0; i < box_h; i++) {
        str line = {0};
        if (empty_input && i == 0 && v->placeholder && *v->placeholder) {
            put_style(&line, ROLE(R_ACCENT));
            add_s(&line, G(G_PROMPT));
            add_s(&line, " ");
            put_cut(&line, v->placeholder, width - 2, ROLE(R_SECOND), 0);
            put_style(&line, ROLE(R_TEXT));
        } else if (box_top + i < (long)box.n) {
            add_s(&line, box.p[box_top + i]);
            put_style(&line, ROLE(R_TEXT));
        }
        push(out, &line);
    }
    rows_free(&box);

    push_rule(out, width, NULL);
    main_footer(v, out, width);

    *cur_row = input_start + (int)(box_cur_row - box_top);
    *cur_col = box_cur_col;
    // Mark watched approval card seen if its top row is inside the visible viewport, and populate v->shown.
    const long vp_top = (long)out->n > height ? (long)out->n - height : 0;
    if (watch_first >= 0 && watch_first >= vp_top) v->seen = 1;
    const int vis_n = (int)((long)out->n > vp_top ? (long)out->n - vp_top : 0);
    if (vis_n > 0 && entry_at) {
        long *shown = realloc(v->shown, (size_t)vis_n * sizeof *shown);
        if (shown) {
            v->shown = shown;
            v->shown_n = vis_n;
            for (int r = 0; r < vis_n; r++) {
                const size_t doc_i = (size_t)(vp_top + r);
                v->shown[r] = doc_i < ea_n ? entry_at[doc_i] : -1;
            }
        }
    }
    free(entry_at);
    return out->n ? 0 : -1;
}

static void add_move_v(str *b, int delta) {
    if (!delta) return;
    char seq[24];
    snprintf(seq, sizeof seq, "\x1b[%d%c", delta < 0 ? -delta : delta, delta < 0 ? 'A' : 'B');
    add_s(b, seq);
}

static void add_cursor_col(str *b, int col) {
    add_s(b, "\r");
    if (col > 0) {
        char seq[24];
        snprintf(seq, sizeof seq, "\x1b[%dC", col);
        add_s(b, seq);
    }
}

static void save_prev(main_term *mt, const rows *curr, int width, int height, int cur_row, int dock_row) {
    rows_free(&mt->prev);
    mt->prev.p = calloc(curr->n ? curr->n : 1, sizeof *mt->prev.p);
    if (mt->prev.p) {
        mt->prev.cap = curr->n ? curr->n : 1;
        for (size_t i = 0; i < curr->n; i++) {
            mt->prev.p[i] = strdup(curr->p[i]);
            if (mt->prev.p[i]) mt->prev.n++;
        }
    }
    mt->prev_w = width;
    mt->prev_h = height;
    mt->hw_row = cur_row;
    mt->dock_row = dock_row;
    mt->force_full = 0;
}

char *main_term_diff(main_term *mt, const rows *curr, int width, int height, int cur_row, int cur_col, int dock_row,
                     size_t *out_len) {
    str b = {0};
    const size_t vp_top = mt->prev.n > (size_t)height ? mt->prev.n - (size_t)height : 0;
    size_t first_diff = 0;
    while (first_diff < mt->prev.n && first_diff < curr->n && !strcmp(mt->prev.p[first_diff], curr->p[first_diff]))
        first_diff++;
    const int incremental = !mt->force_full && mt->prev_w == width && mt->prev_h == height && mt->prev.n > 0 &&
                            first_diff >= vp_top;

    add_s(&b, "\x1b[?2026h\x1b[?25l");
    if (incremental) {
        if (first_diff == mt->prev.n && first_diff == curr->n) {
            add_move_v(&b, cur_row - mt->hw_row);
            add_cursor_col(&b, cur_col);
        } else {
            if (first_diff >= mt->prev.n) {
                add_move_v(&b, ((int)mt->prev.n - 1) - mt->hw_row);
                add_s(&b, "\r\n");
            } else {
                add_move_v(&b, (int)first_diff - mt->hw_row);
                add_s(&b, "\r");
            }
            for (size_t i = first_diff; i < curr->n; i++) {
                add_s(&b, "\x1b[2K");
                add_s(&b, curr->p[i]);
                add_s(&b, "\x1b[0m");
                if (i + 1 < curr->n) add_s(&b, "\r\n");
            }
            int at_row = curr->n ? (int)curr->n - 1 : 0;
            if (curr->n < mt->prev.n) {
                if (curr->n > 0)
                    add_s(&b, "\r\n\x1b[J\x1b[1A");
                else
                    add_s(&b, "\r\x1b[J");
            }
            add_move_v(&b, cur_row - at_row);
            add_cursor_col(&b, cur_col);
        }
    } else {
        add_s(&b, "\x1b[3J\x1b[2J\x1b[H");
        for (size_t i = 0; i < curr->n; i++) {
            add_s(&b, "\x1b[2K");
            add_s(&b, curr->p[i]);
            add_s(&b, "\x1b[0m");
            if (i + 1 < curr->n) add_s(&b, "\r\n");
        }
        const int at_row = curr->n ? (int)curr->n - 1 : 0;
        add_move_v(&b, cur_row - at_row);
        add_cursor_col(&b, cur_col);
    }
    add_s(&b, "\x1b[?25h\x1b[?2026l");
    save_prev(mt, curr, width, height, cur_row, dock_row);
    *out_len = b.len;
    return b.failed ? (free(b.p), NULL) : b.p;
}

char *main_term_leave(const main_term *mt, size_t *out_len) {
    str b = {0};
    add_s(&b, "\x1b[?2026l\x1b[?25l");
    if (mt->prev.n > 0) {
        add_move_v(&b, mt->dock_row - mt->hw_row);
        add_s(&b, "\r\x1b[J");
    }
    add_s(&b, "\x1b[?1000l\x1b[?1006l\x1b[0m\x1b[?25h");
    *out_len = b.len;
    return b.failed ? (free(b.p), NULL) : b.p;
}
