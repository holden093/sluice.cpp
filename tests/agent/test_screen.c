// Layout, Markdown, cleaning and the frame of the chat screen.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "screen.h"

static int checks, failures;

static int check(int ok, const char *what, int line) {
    checks++;
    if (!ok) {
        failures++;
        printf("FAIL line %d: %s\n", line, what);
    }
    return ok;
}
#define CHECK(x) check(!!(x), #x, __LINE__)

// a row without its colour sequences
static const char *plain(const char *s) {
    static char out[4][4096];
    static int k;
    k = (k + 1) % 4;
    char *w = out[k];
    for (; s && *s && w < out[k] + 4000; s++) {
        if (*s == '\x1b') {
            while (*s && *s != 'm') s++;
            if (!*s) break;
        } else {
            *w++ = *s;
        }
    }
    *w = 0;
    return out[k];
}

static void expect(const rows *r, const char *const *want, int line) {
    size_t n = 0;
    while (want[n]) n++;
    int ok = r->n == n;
    for (size_t i = 0; ok && i < n; i++) ok = !strcmp(plain(r->p[i]), want[i]);
    if (!check(ok, "rows", line))
        for (size_t i = 0; i < r->n || i < n; i++)
            printf("  [%s] wanted [%s]\n", i < r->n ? plain(r->p[i]) : "(none)", i < n ? want[i] : "(none)");
}

#define MD(text, width, ...)                                   \
    do {                                                       \
        rows r = {0};                                          \
        layout_markdown(&r, text, strlen(text), width);        \
        static const char *const want[] = {__VA_ARGS__, NULL}; \
        expect(&r, want, __LINE__);                            \
        rows_free(&r);                                         \
    } while (0)

static int styled(const char *text, const char *before_word) {
    rows r = {0};
    layout_markdown(&r, text, strlen(text), 60);
    int ok = r.n && strstr(r.p[0], before_word) != NULL;
    rows_free(&r);
    return ok;
}

static void test_markdown(void) {
    MD("hello world", 20, "hello world");
    MD("one two three four five", 11, "one two", "three four", "five");
    MD("abcdefghij", 4, "abcd", "efgh", "ij");
    MD("a\n\nb\n", 10, "a", "", "b");
    MD("# Title here", 20, "Title here");
    MD("- first item that wraps\n* second", 12, "• first item", "  that wraps", "• second");
    MD("Some **bold**, *italic* and `co*de`.", 60, "Some bold, italic and co*de.");
    MD("2 * 3 * 4 and **open and `open", 60, "2 * 3 * 4 and **open and `open");
    MD("```c\nint x = 1;  // a line that is far too long\n**raw**\n```\nafter", 16, "┌─ c", "│ int x = 1;  /›", "│ **raw**",
       "└─", "after");
    MD("```\nstill open", 20, "┌─", "│ still open");
    // wide characters take two cells
    MD("日本語日本語", 6, "日本語", "日本語");
    MD("a 日本語", 5, "a", "日本", "語");
    MD("ééé", 3, "ééé");
    MD("\ttab", 20, "    tab");
    MD("crlf\r\nline", 20, "crlf", "line");
    CHECK(styled("a **b** c", "\x1b[0;1mb") && styled("a *i* c", "\x1b[0;3mi") && styled("a `k` c", "\x1b[0;7mk"));
    CHECK(styled("# H", "\x1b[0;1mH"));
}

static void test_cleaning(void) {
    // nothing from outside reaches the terminal as a command, or reorders what is shown
    static const char evil[] = "a\x1b[2Jb\x1b]0;t\x07 c\x9b 1m \xe2\x80\xae d\xff e\x7f f\rg";
    rows r = {0};
    layout_markdown(&r, evil, sizeof evil - 1, 80);
    layout_plain(&r, evil, sizeof evil - 1, 80, "> ", "  ", "");
    CHECK(r.n == 2);
    for (size_t i = 0; i < r.n; i++) {
        const char *s = plain(r.p[i]);  // what is left once our own sequences are gone
        CHECK(!strchr(s, '\x1b') && !strchr(s, '\x07') && !strchr(s, '\x7f') && !strchr(s, '\r') && !strstr(s, "\xe2\x80\xae") &&
              !strchr(s, '\xff') && strstr(s, "\xef\xbf\xbd"));
        CHECK(!strstr(r.p[i], "\x1b[2J") && !strstr(r.p[i], "\x1b]") && !strstr(r.p[i], "\xc2\x9b"));
    }
    rows_free(&r);
}

static void test_plain(void) {
    rows r = {0};
    layout_plain(&r, "**not** bold\nsecond line that wraps", 35, 14, "› ", "  ", "");
    static const char *const want[] = {"› **not** bold", "  second line", "  that wraps", NULL};
    expect(&r, want, __LINE__);
    rows_free(&r);
}

// ---- the frame

#define H 14
#define W 70
static char screen[H + 1][600];
static int cur_row, cur_col;

// what a terminal would show: only the cursor moves and line clearing that the frame uses
static void draw(view *v) {
    size_t len;
    char *f = view_frame(v, W, H, &len);
    memset(screen, 0, sizeof screen);
    int row = 0;
    for (const char *p = f; p && p < f + len;) {
        if (*p == '\x1b') {
            const char *e = p + 2;
            while (*e && !(*e >= '@' && *e <= '~')) e++;
            int a = 0, b = 0;
            if (*e == 'H' && sscanf(p + 2, "%d;%d", &a, &b) == 2) row = a, cur_row = a, cur_col = b;
            p = e + 1;
        } else {
            CHECK(row >= 1 && row <= H && *p != '\n' && *p != '\r');
            if (row >= 1 && row <= H) {
                size_t n = strlen(screen[row]);
                if (n < sizeof screen[row] - 1) screen[row][n] = *p;
            }
            p++;
        }
    }
    free(f);
}

static int on_screen(const char *text) {
    for (int i = 1; i <= H; i++)
        if (strstr(screen[i], text)) return i;
    return 0;
}

static void test_frame(void) {
    view v;
    view_init(&v);
    v.project = "/home/someone/a/very/long/path/to/the/project";
    v.rules = 3;
    v.model = "sluice";
    v.thinking = "high";
    v.context_used = 1234;
    v.context_limit = 32768;
    v.speed = 11.4;
    v.input = "";
    v.hint = "the hint";
    draw(&v);
    CHECK(strstr(screen[1], "sluice-agent · ") && strstr(screen[1], "the/project") && strstr(screen[1], "AGENTS.md (3 rules)") &&
          strstr(screen[1], "[LOCAL]"));
    CHECK(strstr(screen[2], "Gideon") && strstr(screen[2], "sluice") && strstr(screen[2], "high") && strstr(screen[2], "1234/32768"));
    CHECK(on_screen("the hint") == H && strstr(screen[H - 1], "›") && strstr(screen[H - 2], "─") && cur_row == H - 1 && cur_col == 3);
    v.rules = -1;
    v.remote = 1;
    v.model = NULL;
    v.thinking = NULL;
    v.context_used = v.context_limit = -1;
    v.speed = -1;
    draw(&v);
    CHECK(strstr(screen[1], "[REMOTE]") && strstr(screen[1], "no AGENTS.md") && strstr(screen[2], "Gideon") && !strstr(screen[2], "ctx") &&
          !strstr(screen[2], "tok/s") && !strstr(screen[2], "thinking"));

    view_add(&v, ENTRY_USER, "a question", 10);
    entry *t = view_add(&v, ENTRY_THOUGHT, "secret pondering", 16);
    t->tokens = 2;
    view_add(&v, ENTRY_REPLY, "the **answer**", 14);
    draw(&v);
    int q = on_screen("› a question"), th = on_screen("▸ Thought · 2 tokens"), a = on_screen("the answer");
    CHECK(q && th > q && a > th && !on_screen("pondering"));
    CHECK(view_entry_at(&v, th) == 1 && view_entry_at(&v, q) == 0 && view_entry_at(&v, 1) == -1 && view_entry_at(&v, H) == -1);
    v.e[1].open = 1;
    draw(&v);
    CHECK(on_screen("▾ Thought · 2 tokens") && on_screen("secret pondering"));
    v.e[1].open = 0;

    // more than fits: the end is followed; scrolling up stays put while more arrives; down to the end follows again
    char line[32];
    for (int i = 0; i < 30; i++) {
        int n = snprintf(line, sizeof line, "line number %02d", i);
        view_add(&v, ENTRY_NOTE, line, (size_t)n);
    }
    draw(&v);
    CHECK(on_screen("line number 29") && !on_screen("a question") && v.follow);
    view_scroll(&v, -6);
    draw(&v);
    CHECK(!v.follow && !on_screen("line number 29"));
    int keep = on_screen("line number 22");
    view_add(&v, ENTRY_NOTE, "arrived later", 13);
    draw(&v);
    CHECK(keep && on_screen("line number 22") == keep && !on_screen("arrived later") && on_screen("below"));
    view_scroll(&v, -100000);
    draw(&v);
    CHECK(on_screen("a question") && !v.follow);
    view_scroll(&v, 100000);
    draw(&v);
    CHECK(v.follow && on_screen("arrived later"));

    // the input box grows, up to half the window, and shows the cursor
    v.input = "one\ntwo\nthree";
    v.cursor = strlen(v.input);
    draw(&v);
    CHECK(on_screen("› one") == H - 3 && on_screen("  three") == H - 1 && cur_row == H - 1 && cur_col == 8);
    v.input = "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12";
    v.cursor = strlen(v.input);
    draw(&v);
    CHECK(on_screen("  12") == H - 1 && !on_screen("› 1") && strstr(screen[H - 1 - H / 2], "─") && cur_row == H - 1);
    v.cursor = 0;
    draw(&v);
    CHECK(on_screen("› 1") == H - H / 2 && cur_row == H - H / 2 && cur_col == 3);
    v.input = "\x1b[31mred";
    v.cursor = 0;
    v.project = "/tmp/\x1b]0;x\x07";
    v.model = "m\x1b[2J";
    draw(&v);
    CHECK(!on_screen("\x1b") && !on_screen("\x07") && on_screen("\xef\xbf\xbd[31mred"));

    v.input = "";
    v.cursor = 0;
    v.hint = "Ctrl+D quit\nEnter send\nAlt+Enter new line\nEsc t thinking\nPgUp/PgDn scroll";
    draw(&v);  // 70 columns
    CHECK(!strcmp(screen[H], "Ctrl+D quit · Enter send · Alt+Enter new line · Esc t thinking"));
    static const struct {
        int width;
        const char *want;
    } widths[] = {{80, "Ctrl+D quit · Enter send · Alt+Enter new line · Esc t thinking"},
                  {82, "Ctrl+D quit · Enter send · Alt+Enter new line · Esc t thinking · PgUp/PgDn scroll"},
                  {24, "Ctrl+D quit · Enter send"},
                  {20, "Ctrl+D quit"}};
    for (size_t i = 0; i < sizeof widths / sizeof *widths; i++) {
        size_t n;
        char *frame = view_frame(&v, widths[i].width, 8, &n);
        const char *last = frame ? strstr(frame, "\x1b[8;1H") : NULL;
        char row[600] = "";
        size_t k = 0;
        for (const char *p = last ? last + 6 : ""; *p && k < sizeof row - 1;) {
            if (*p == '\x1b') {
                const char *e = p + 2;
                while (*e && !(*e >= '@' && *e <= '~')) e++;
                if (*e == 'H') break;  // the cursor's place: the row is over
                p = e + 1;
            } else {
                row[k++] = *p++;
            }
        }
        row[k] = 0;
        if (!check(!strcmp(row, widths[i].want), "hint", __LINE__)) printf("  width %d: [%s]\n", widths[i].width, row);
        free(frame);
    }

    // a window too small for the layout says so and does not break
    size_t len;
    char *f = view_frame(&v, 10, 4, &len);
    CHECK(f && strstr(f, "too small"));
    free(f);
    view_free(&v);
}

int main(void) {
    test_markdown();
    test_cleaning();
    test_plain();
    test_frame();
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
