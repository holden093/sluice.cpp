#include "screen.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "term.h"

#define MIN_WIDTH 20
#define MIN_HEIGHT 8

enum { BOLD = 1, ITALIC = 2, REVERSE = 4, DIM = 8, CYAN = 16 };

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
    if (style & DIM) add_s(s, ";2");
    if (style & ITALIC) add_s(s, ";3");
    if (style & REVERSE) add_s(s, ";7");
    if (style & CYAN) add_s(s, ";36");
    add_s(s, "m");
}

static void put_cells(str *s, const cell *c, size_t n) {
    int style = -1;
    for (size_t i = 0; i < n; i++) {
        if (c[i].style != style) put_style(s, style = c[i].style);
        add(s, c[i].u, c[i].n);
    }
    if (style > 0) add_s(s, "\x1b[0m");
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
            add_cells(l, s + 1, (size_t)(end - s - 1), style | REVERSE);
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
        if (!strncmp(t, "```", 3)) {
            add_cells(&l, code ? "└─" : "┌─", strlen("┌─"), DIM);
            if (!code && t[3]) add_cells(&l, " ", 1, DIM), add_cells(&l, t + 3, strlen(t + 3), DIM);
            code = !code;
            wrap(out, &l, width, "", "", 0);
        } else if (code) {
            add_cells(&l, "│ ", strlen("│ "), DIM);
            add_cells(&l, s, strlen(s), 0);
            size_t k = l.n;
            if (width_of(l.c, k) > width) {  // code is cut at the edge, not wrapped
                while (k && width_of(l.c, k) > width - 1) k--;
                put_cells(&row, l.c, k);
                add_s(&row, "\x1b[0;2m›\x1b[0m");
            } else {
                put_cells(&row, l.c, k);
            }
            push(out, &row);
        } else if (*t == '#') {
            while (*t == '#') t++;
            inline_cells(&l, t + (*t == ' '), BOLD);
            wrap(out, &l, width, "", "", 0);
        } else if ((*t == '-' || *t == '*' || *t == '+') && t[1] == ' ') {
            add_cells(&l, s, (size_t)(t - s), 0);
            add_cells(&l, "• ", strlen("• "), 0);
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
    const int st = !strcmp(style, "dim") ? DIM : !strcmp(style, "bold") ? BOLD : 0;
    int begun = 0;
    while (next_line(&at, text + len, &line, &n)) {
        char *s = safe_line(line, n);
        if (!s) return;
        cells l = {0};
        add_cells(&l, s, strlen(s), st);
        wrap(out, &l, width, begun ? next : first, next, st | CYAN);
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
    v->follow = 1;
    v->input = "";
    v->hint = "";
}

void view_free(view *v) {
    for (size_t i = 0; i < v->n; i++) {
        free(v->e[i].text);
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

// the rows of one entry, made again only when something that shows has changed
static const rows *entry_rows(entry *e, int width) {
    if (e->made.n && e->made_width == width && e->made_len == e->len && e->made_open == e->open && e->made_tokens == e->tokens)
        return &e->made;
    rows_free(&e->made);
    const char *text = e->text ? e->text : "";
    if (e->kind == ENTRY_USER) {
        layout_plain(&e->made, text, e->len, width, "› ", "  ", "bold");
    } else if (e->kind == ENTRY_REPLY) {
        layout_markdown(&e->made, text, e->len, width);
    } else if (e->kind == ENTRY_NOTE) {
        layout_plain(&e->made, text, e->len, width, "", "", "dim");
    } else {
        char head[80];
        snprintf(head, sizeof head, "%s Thought · %d token%s", e->open ? "▾" : "▸", e->tokens, e->tokens == 1 ? "" : "s");
        layout_plain(&e->made, head, strlen(head), width, "", "", "dim");
        if (e->open) layout_plain(&e->made, text, e->len, width, "  ", "  ", "dim");
    }
    e->made_width = width;
    e->made_len = e->len;
    e->made_open = e->open;
    e->made_tokens = e->tokens;
    return &e->made;
}

// a blank row between entries, but not between a reply and its thinking
static int gap_before(const view *v, size_t i) { return i && v->e[i - 1].kind != ENTRY_THOUGHT; }

static long total_rows(view *v, int width) {
    long total = 0;
    for (size_t i = 0; i < v->n; i++) total += gap_before(v, i) + (long)entry_rows(&v->e[i], width)->n;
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
    const int i = screen_row - 3;  // below the header
    return i >= 0 && i < v->shown_n ? v->shown[i] : -1;
}

// ---- the frame

static void at_row(str *f, int row) {
    char s[32];
    snprintf(s, sizeof s, "\x1b[%d;1H\x1b[0m\x1b[2K", row);
    add_s(f, s);
}

// safe text cut to a width, from the right end if tail
static void put_cut(str *s, const char *text, int width, int style, int tail) {
    char *safe = safe_line(text, strlen(text));
    cells l = {0};
    if (safe) add_cells(&l, safe, strlen(safe), style);
    size_t from = 0, n = l.n;
    if (width_of(l.c, n) > width) {
        if (tail) {
            while (from < n && width_of(l.c + from, n - from) > width - 1) from++;
            add_s(s, "…");
        } else {
            while (n && width_of(l.c, n) > width - 1) n--;
        }
    }
    put_cells(s, l.c + from, n - from);
    if (!tail && n < l.n) add_s(s, "…");
    free(l.c);
    free(safe);
}

static int cells_in(const char *text) {
    char *safe = safe_line(text, strlen(text));
    const int n = safe ? term_text_cells(safe) : 0;
    free(safe);
    return n;
}

// The hint's items, one per line, as far as they fit: the rest is left out from the right.
static void put_hint(str *f, const char *hint, int width) {
    str shown = {0};
    int used = 0;
    for (const char *p = hint; *p;) {
        const size_t n = strcspn(p, "\n");
        char item[128];
        snprintf(item, sizeof item, "%.*s", (int)n, p);
        const int wide = (used ? 3 : 0) + cells_in(item);
        if (used && used + wide > width) break;
        if (used) add_s(&shown, " · ");
        add_s(&shown, item);
        used += wide;
        p += n + (p[n] == '\n');
    }
    put_cut(f, shown.p ? shown.p : "", width, DIM, 0);
    free(shown.p);
}

static void header(const view *v, str *f, int width) {
    char right[80], rules[48];
    if (v->rules < 0)
        snprintf(rules, sizeof rules, "no AGENTS.md");
    else
        snprintf(rules, sizeof rules, "AGENTS.md (%d rule%s)", v->rules, v->rules == 1 ? "" : "s");
    snprintf(right, sizeof right, "  %s  %s", rules, v->remote ? "[REMOTE]" : "[LOCAL]");
    if (cells_in(right) + 24 > width) snprintf(right, sizeof right, "  %s", v->remote ? "[REMOTE]" : "[LOCAL]");
    const char *name = "sluice-agent · ";
    const int room = width - cells_in(name) - cells_in(right);
    at_row(f, 1);
    put_style(f, BOLD);
    add_s(f, name);
    add_s(f, "\x1b[0m");
    put_cut(f, v->project ? v->project : "", room, 0, 1);
    char column[24];
    snprintf(column, sizeof column, "\x1b[1;%dH", width - cells_in(right) + 1);
    add_s(f, column);
    put_style(f, v->remote ? BOLD | REVERSE : 0);
    add_s(f, right);
    add_s(f, "\x1b[0m");

    char line[600];
    int n = snprintf(line, sizeof line, "Gideon");
#define PART(...) \
    if (n < (int)sizeof line) n += snprintf(line + n, sizeof line - (size_t)n, " · " __VA_ARGS__)
    if (v->model) PART("%.120s", v->model);
    if (v->thinking) PART("thinking %.24s", v->thinking);
    if (v->context_used >= 0 && v->context_limit > 0) PART("ctx %lld/%lld", v->context_used, v->context_limit);
    if (v->speed >= 0) PART("%.1f tok/s", v->speed);
#undef PART
    at_row(f, 2);
    put_cut(f, line, width, DIM, 0);
    add_s(f, "\x1b[0m");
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
            if (safe) add_cells(&l, safe, strlen(safe), 0);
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
        add_s(&s, out->n ? "  " : "\x1b[0;36m›\x1b[0m ");
        put_cells(&s, l.c, l.n);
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

char *view_frame(view *v, int width, int height, size_t *len) {
    str f = {0};
    add_s(&f, "\x1b[?2026h\x1b[?25l");
    if (width < MIN_WIDTH || height < MIN_HEIGHT) {
        add_s(&f, "\x1b[0m\x1b[2J\x1b[1;1H");
        put_cut(&f, "too small", width, 0, 0);
        add_s(&f, "\x1b[?25h\x1b[?2026l");
        *len = f.len;
        v->shown_n = 0;
        return f.failed ? (free(f.p), NULL) : f.p;
    }
    header(v, &f, width);

    rows box = {0};
    long cursor_row;
    int cursor_col;
    input_rows(v, width, &box, &cursor_row, &cursor_col);
    const long box_height = (long)box.n > height / 2 ? height / 2 : (long)box.n;
    long box_top = 0;
    if (cursor_row >= box_height) box_top = cursor_row - box_height + 1;

    const int pane = height - 2 - 1 - (int)box_height - 1;
    v->pane_height = pane;
    long *shown = realloc(v->shown, (size_t)(pane > 0 ? pane : 1) * sizeof *shown);
    if (shown) v->shown = shown;
    v->shown_n = shown ? pane : 0;
    const long total = total_rows(v, width), max = total > pane ? total - pane : 0;
    if (v->follow || v->top > max) v->top = max;
    long first = 0;  // of the entry at hand, among all rows
    int row = 0;
    for (size_t i = 0; i < v->n && row < pane; i++) {
        const int gap = gap_before(v, i);
        const rows *r = entry_rows(&v->e[i], width);
        for (long k = 0; k < gap + (long)r->n && row < pane; k++) {
            if (first + k < v->top) continue;
            at_row(&f, 3 + row);
            if (k >= gap) add_s(&f, r->p[k - gap]);
            if (row < v->shown_n) v->shown[row] = k >= gap ? (long)i : -1;
            row++;
        }
        first += gap + (long)r->n;
    }
    for (; row < pane; row++) {
        at_row(&f, 3 + row);
        if (row < v->shown_n) v->shown[row] = -1;
    }

    at_row(&f, 3 + pane);
    put_style(&f, DIM);
    char below[48] = "";
    if (!v->follow) snprintf(below, sizeof below, " %ld rows below (End) ", total - v->top - pane);
    for (int i = 0; i < width - (int)strlen(below); i++) add_s(&f, "─");
    add_s(&f, below);
    add_s(&f, "\x1b[0m");
    for (long i = 0; i < box_height; i++) {
        at_row(&f, 4 + pane + (int)i);
        if (box_top + i < (long)box.n) add_s(&f, box.p[box_top + i]);
    }
    rows_free(&box);
    at_row(&f, height);
    put_hint(&f, v->hint, width);
    char end[64];
    snprintf(end, sizeof end, "\x1b[0m\x1b[%d;%dH\x1b[?25h\x1b[?2026l", 4 + pane + (int)(cursor_row - box_top), cursor_col + 1);
    add_s(&f, end);
    *len = f.len;
    return f.failed ? (free(f.p), NULL) : f.p;
}
