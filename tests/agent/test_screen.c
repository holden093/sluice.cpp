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
    CHECK(styled("a **b** c", "\x1b[0;1mb") && styled("a `k` c", "\x1b[0;7mk"));  // without colour: bold and reverse only
    CHECK(!styled("a *i* c", ";3m"));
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
static const char *capture_dir;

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
    CHECK(on_screen("the hint") == H && strstr(screen[H - 1], "›") && strstr(screen[H - 2], "─") && cur_row == H - 1 && cur_col == 5);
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
    CHECK(on_screen("› one") == H - 3 && on_screen("  three") == H - 1 && cur_row == H - 1 && cur_col == 10);
    v.input = "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12";
    v.cursor = strlen(v.input);
    draw(&v);
    CHECK(on_screen("  12") == H - 1 && !on_screen("› 1") && strstr(screen[H - 1 - H / 2], "─") && cur_row == H - 1);
    v.cursor = 0;
    draw(&v);
    CHECK(on_screen("› 1") == H - H / 2 && cur_row == H - H / 2 && cur_col == 5);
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
    } widths[] = {{80, "Ctrl+D quit · Enter send · Alt+Enter new line · Esc t thinking"},  // 76 cells inside the margins
                  {86, "Ctrl+D quit · Enter send · Alt+Enter new line · Esc t thinking · PgUp/PgDn scroll"},
                  {26, "Ctrl+D quit · Enter send"},
                  {20, "Ctrl+D quit"}};
    for (size_t i = 0; i < sizeof widths / sizeof *widths; i++) {
        size_t n;
        char *frame = view_frame(&v, widths[i].width, 8, &n);
        const char *last = frame ? strstr(frame, widths[i].width < 68 ? "\x1b[8;2H" : "\x1b[8;3H") : NULL;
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

static int has(const char *frame, const char *code) { return frame && strstr(frame, code) != NULL; }

// a screen that uses every tone and part
static void fill(view *v) {
    view_init(v);
    v->project = "/home/someone/project";
    v->rules = 3;
    v->model = "sluice";
    v->thinking = "high";
    v->context_used = 1234;
    v->context_limit = 32768;
    v->speed = 11.4;
    v->hint = "Ctrl+D quit\nEnter send";
    view_add(v, ENTRY_USER, "a question with \xc3\xa9", 18);
    entry *t = view_add(v, ENTRY_THOUGHT, "pondering", 9);
    t->tokens = 1;
    static const char reply[] = "# Title\n- a `code` item\n```c\nint x;\n```";
    view_add(v, ENTRY_REPLY, reply, sizeof reply - 1);
    for (int i = TONE_PLAIN; i < TONE_COUNT; i++) {
        char line[32];
        int n = snprintf(line, sizeof line, "tone %d", i);
        entry *e = view_add(v, ENTRY_NOTE, line, (size_t)n);
        e->tone = (tone)i;
    }
}

static char *frame_of(view *v, int width, int height, const char *name) {
    size_t len;
    char *f = view_frame(v, width, height, &len);
    if (f && capture_dir && name) {
        char path[600];
        snprintf(path, sizeof path, "%s/%s.ans", capture_dir, name);
        FILE *out = fopen(path, "w");
        if (out) {
            fwrite(f, 1, len, out);
            fclose(out);
        }
    }
    return f;
}

// a frame without its escape sequences
static int says(const char *frame, const char *text) {
    char *bare = frame ? malloc(strlen(frame) + 1) : NULL, *w = bare;
    for (const char *p = frame; bare && *p; p++) {
        if (*p == '\x1b') {
            for (p += 2; *p && !(*p >= '@' && *p <= '~'); p++) {}
            if (!*p) break;
        } else {
            *w++ = *p;
        }
    }
    int found = 0;
    if (bare) *w = 0, found = strstr(bare, text) != NULL;
    free(bare);
    return found;
}

static void test_themes(void) {
    view v;
    fill(&v);
    static const struct {
        const char *name;
        look l;
        const char *canvas, *text, *accent, *second, *ok, *warn, *err, *card;
    } themes[] = {
        {"dark-truecolour", {24, 0, 0, 0}, "48;2;20;22;25", "38;2;230;233;239", "38;2;122;162;247", "38;2;142;150;164",
         "38;2;127;176;136;48;2;27;42;34", "38;2;224;169;109;48;2;43;35;25", "38;2;224;122;122;48;2;44;28;30", "48;2;28;31;36"},
        {"light-truecolour", {24, 1, 0, 0}, "48;2;247;246;242", "38;2;30;34;41", "38;2;43;91;158", "38;2;92;100;112",
         "38;2;46;111;64;48;2;227;240;230", "38;2;154;91;19;48;2;247;236;217", "38;2;179;58;58;48;2;246;226;226",
         "48;2;238;236;230"},
        {"dark-256", {256, 0, 0, 0}, "48;5;233", "38;5;255", "38;5;111", "38;5;246", "38;5;108;48;5;235", "38;5;179;48;5;235",
         "38;5;174;48;5;235", "48;5;234"},
        {"light-256", {256, 1, 0, 0}, "48;5;255", "38;5;235", "38;5;25", "38;5;241", "38;5;29;48;5;254", "38;5;94;48;5;230",
         "38;5;131;48;5;224", "48;5;254"},
    };
    for (size_t i = 0; i < sizeof themes / sizeof *themes; i++) {
        v.look = themes[i].l;
        char *f = frame_of(&v, 80, 40, themes[i].name);
        check(has(f, themes[i].canvas) && has(f, themes[i].text) && has(f, themes[i].accent) && has(f, themes[i].second) &&
                  has(f, themes[i].ok) && has(f, themes[i].warn) && has(f, themes[i].err) && has(f, themes[i].card),
              themes[i].name, __LINE__);
        // colour says it: no tags in words
        check(!has(f, "[ERR]") && !has(f, "[ACTION REQUIRED]"), "tags in colour", __LINE__);
        if (themes[i].l.colour == 256) check(!has(f, "38;2;") && !has(f, "48;2;"), "truecolour in 256", __LINE__);
        free(f);
    }

    // without colour: no colour code at all, only bold and reverse, and every tone in words
    v.look = (look){0, 0, 0, 0};
    char *f = frame_of(&v, 80, 40, "no-colour");
    int colour = 0, other = 0;
    for (const char *p = f; p && (p = strstr(p, "\x1b[")); p++) {
        const char *e = p + 2;
        while (*e && !(*e >= '@' && *e <= '~')) e++;
        if (*e != 'm') continue;
        for (const char *q = p + 2; q < e;) {
            const long n = strtol(q, (char **)&q, 10);
            colour |= n >= 30;
            other |= n != 0 && n != 1 && n != 7;
            if (*q == ';') q++;
        }
    }
    CHECK(f && !colour && !other);
    static const char *const tags[] = {"[OK] tone 1", "[WARN] tone 2", "[ERR] tone 3", "[ACTION REQUIRED] tone 4",
                                       "[ELEVATED] tone 5", "[SYSTEM ACCESS] tone 6"};
    for (size_t i = 0; i < sizeof tags / sizeof *tags; i++) check(says(f, tags[i]), tags[i], __LINE__);
    CHECK(says(f, "[+ 1] tone 7") && says(f, "[- 1] tone 8"));
    free(f);
    // a remote server's badge stands out in reverse video, in the wide and in the one-line header
    v.remote = 1;
    for (int w = 80; w >= 40; w -= 40) {
        f = frame_of(&v, w, 24, NULL);
        check(has(f, "\x1b[0;1;7m[REMOTE]"), "remote badge without colour", __LINE__);
        free(f);
    }
    v.remote = 0;
    // every tone that has a colour has a tag
    for (int t = TONE_PLAIN + 1; t < TONE_COUNT; t++) {
        char tag[40] = "";
        tone_tag((tone)t, 3, tag, sizeof tag);
        check(tag[0] == '[' && tag[strlen(tag) - 1] == ']', "tag", __LINE__);
    }
    char tag[40];
    tone_tag(TONE_ADDED, 12, tag, sizeof tag);
    CHECK(!strcmp(tag, "[+ 12]"));
    tone_tag(TONE_REMOVED, 3, tag, sizeof tag);
    CHECK(!strcmp(tag, "[- 3]"));

    // ASCII only, whatever the content holds
    for (int g = 0; g < G_COUNT; g++) {
        const char *a = glyph((glyph_id)g, 1);
        check(*a && *glyph((glyph_id)g, 0), "glyph", __LINE__);
        for (const char *p = a; *p; p++) check((unsigned char)*p < 128, "ascii glyph", __LINE__);
    }
    CHECK(!strcmp(glyph(G_CLOSED, 1), ">") && !strcmp(glyph(G_OPEN, 1), "v") && !strcmp(glyph(G_OK, 1), "[ok]") &&
          !strcmp(glyph(G_FAIL, 1), "[x]") && !strcmp(glyph(G_ARROW, 1), "->") && !strcmp(glyph(G_CODE_TOP, 1), "+-"));
    v.look = (look){24, 0, 1, 0};
    v.input = "typed \xe6\x97\xa5";
    v.project = "/home/\xc3\xa9/a/very/long/path/that/needs/cutting/because/it/does/not/fit/at/all/here";
    v.e[1].open = 1;
    for (int w = 120; w >= 40; w -= 40) {
        f = frame_of(&v, w, 30, w == 80 ? "ascii" : NULL);
        int high = 0;
        for (const char *p = f; p && *p; p++) high |= (unsigned char)*p >= 128;
        check(f && !high && says(f, "?"), "ascii frame", __LINE__);
        free(f);
    }
    view_free(&v);
}

static void test_cards(void) {
    view v;
    view_init(&v);
    v.input = "";
    v.hint = "h";
    static const char result[] = "2: bravo\n3: charlie\n";
    view_add_card(&v, "Read notes.txt", NULL, 0, 2, 3, 8, result, sizeof result - 1);
    view_add_card(&v, "Search \"x\"", "2 matches", 0, 0, 0, -1, "a:1: x\n", 7);
    view_add_card(&v, "Read \x1b[2Jkey", "refused: secret", 1, 0, 0, -1, "error: no", 9);
    v.look = (look){24, 0, 0, 0};
    char *f = frame_of(&v, 80, 24, "cards-colour");
    CHECK(says(f, "\xe2\x96\xb8 \xe2\x9c\x93 Read notes.txt (lines 2\xe2\x80\x93" "3) \xc2\xb7 8 ms"));
    CHECK(says(f, "\xe2\x96\xb8 \xe2\x9c\x93 Search \"x\" \xc2\xb7 2 matches"));
    CHECK(says(f, "\xe2\x9c\x97 Read \xef\xbf\xbd[2Jkey \xc2\xb7 refused: secret") && !has(f, "\x1b[2Jkey"));
    CHECK(!says(f, "bravo") && has(f, "38;2;127;176;136") && has(f, "38;2;224;122;122"));
    free(f);
    v.e[0].open = 1;
    f = frame_of(&v, 80, 24, NULL);
    CHECK(says(f, "\xe2\x96\xbe \xe2\x9c\x93 Read") && says(f, "  2: bravo") && says(f, "  3: charlie"));
    free(f);
    v.look = (look){24, 0, 1, 0};
    f = frame_of(&v, 80, 24, "cards-ascii");
    CHECK(says(f, "v [ok] Read notes.txt (lines 2-3) - 8 ms") && says(f, "> [x] Read ?[2Jkey - refused: secret"));
    free(f);
    v.look = (look){0, 0, 0, 0};
    f = frame_of(&v, 80, 24, "cards-no-colour");
    CHECK(says(f, "[OK] Read notes.txt") && says(f, "[ERR] Read") && !says(f, "\xe2\x9c\x93"));
    free(f);
    view_free(&v);

    // a long result is cut with a note
    view_init(&v);
    v.input = "";
    v.hint = "h";
    char big[4000] = "";
    for (int i = 1; i <= 100; i++) snprintf(big + strlen(big), sizeof big - strlen(big), "row %d.\n", i);
    entry *e = view_add_card(&v, "Read big", NULL, 0, 1, 100, 1, big, strlen(big));
    CHECK(e != NULL);
    if (e) e->open = 1;
    f = frame_of(&v, 80, 60, NULL);
    CHECK(says(f, "row 40.") && !says(f, "row 41.") && says(f, "60 more lines are not shown here (the model got them)"));
    free(f);
    view_free(&v);
}

static void test_ask(void) {
    view v;
    view_init(&v);
    v.input = "";
    v.hint = "h";
    static const char diff[] = "--- a/n.txt\n+++ b/n.txt\n@@ -1,2 +1,2 @@\n keep\n-old\n+new\n";
    view_add_ask(&v, ASK_EDIT, "n.txt", "Because\nit is \x1b[2J so", diff, 0, 1, 1, 1);
    v.look = (look){24, 0, 0, 0};
    char *f = frame_of(&v, 80, 30, "ask-colour");
    CHECK(says(f, "Edit a file") && says(f, "File: n.txt (hidden file)") && says(f, "Why: Because it is \xef\xbf\xbd[2J so"));
    CHECK(says(f, "-old") && says(f, "+new") && says(f, " keep") && !says(f, "+++ b/") && !has(f, "\x1b[2J so"));
    CHECK(says(f, "[A] approve and write  [R] reject  [N] reject with a note  [d] diff"));
    CHECK(has(f, "38;2;224;169;109") && has(f, "38;2;224;122;122") && has(f, "38;2;127;176;136") && says(f, "\xe2\x94\x8c") &&
          says(f, "\xe2\x94\x98"));
    free(f);
    v.look = (look){0, 0, 0, 0};
    f = frame_of(&v, 80, 30, "ask-no-colour");
    CHECK(has(f, "\x1b[0;1;7m[ACTION REQUIRED] Edit a file") && says(f, "[- 1] [+ 1]"));
    free(f);
    v.look = (look){24, 0, 1, 0};
    f = frame_of(&v, 50, 30, "ask-narrow-ascii");
    int high = 0;
    for (const char *p = f; p && *p; p++) high |= (unsigned char)*p >= 128;
    CHECK(f && !high && says(f, "[R] reject") && !says(f, "[R] reject  [N]"));
    free(f);
    view_free(&v);

    view_init(&v);
    v.input = "";
    v.hint = "h";
    v.look = (look){24, 0, 0, 0};
    view_add_ask(&v, ASK_EDIT, "new.txt", "", "@@ -0,0 +1,1 @@\n+x\n", 1, 0, 1, 0);
    f = frame_of(&v, 80, 30, NULL);
    CHECK(says(f, "Create a file") && says(f, "File: new.txt (new file)") && says(f, "Why: no reason given"));
    free(f);
    view_free(&v);

    // a long change is cut on the card, which still shows the file and the keys
    view_init(&v);
    v.input = "";
    v.hint = "h";
    v.look = (look){24, 0, 0, 0};
    char big[4000] = "@@ -1,100 +1,100 @@\n";
    for (int i = 1; i <= 100; i++) snprintf(big + strlen(big), sizeof big - strlen(big), "+row %d.\n", i);
    view_add_ask(&v, ASK_EDIT, "big.txt", "w", big, 0, 0, 100, 0);
    f = frame_of(&v, 80, 24, NULL);
    CHECK(says(f, "File: big.txt") && says(f, "+row 1.") && !says(f, "+row 30.") &&
          says(f, "more lines of the change are not shown: press d") && says(f, "[R] reject"));
    free(f);

    // the viewer shows all of it
    v.modal_title = "big.txt";
    v.modal_text = big;
    f = frame_of(&v, 80, 24, NULL);
    CHECK(says(f, "big.txt") && says(f, "+row 1.") && !says(f, "[R] reject"));
    free(f);
    v.modal_top = 1000000;
    f = frame_of(&v, 80, 24, NULL);
    CHECK(says(f, "+row 100.") && v.modal_top < 100);
    free(f);
    v.modal_text = NULL;

    // settled, it is a card like the others
    view_settle(&v.e[0], "Wrote big.txt", NULL, 0, 0, 0, -1, big);
    f = frame_of(&v, 80, 24, NULL);
    CHECK(says(f, "\xe2\x9c\x93 Wrote big.txt") && !says(f, "[R] reject") && !says(f, "row 1."));
    free(f);
    view_free(&v);
}

static void test_ask_flood(void) {
    view v;
    view_init(&v);
    v.input = "";
    v.hint = "h";
    v.look = (look){24, 0, 0, 0};
    static char why[20000], diff[40000];
    memset(why, 'w', sizeof why - 1);
    strcpy(diff, "@@ -1,1 +1,1 @@\n+");
    memset(diff + strlen(diff), 'x', 30000);
    view_add_ask(&v, ASK_EDIT, "the-target.txt", why, diff, 0, 0, 1, 0);
    char *f = frame_of(&v, 80, 24, NULL);
    CHECK(says(f, "Edit a file") && says(f, "File: the-target.txt") && says(f, "more of the change is not shown: press d") &&
          says(f, "[R] reject"));
    free(f);
    view_free(&v);
}

static void test_commands(void) {
    view v;
    view_init(&v);
    v.input = "";
    v.hint = "h";
    v.look = (look){24, 0, 0, 0};
    view_add_ask(&v, ASK_COMMAND, "/home/me/project", "To see.", "ls -la |\nwc -l", 0, 0, 0, 0);
    char *f = frame_of(&v, 100, 30, "command-colour");
    CHECK(says(f, "Run a command") && says(f, "ls -la |") && says(f, "wc -l") && says(f, "Why: To see.") &&
          says(f, "Folder: /home/me/project") && says(f, "Sandbox: ") && says(f, "[A] approve and run  [R] reject"));
    CHECK(has(f, "38;2;224;169;109"));
    free(f);
    view_free(&v);

    view_init(&v);
    v.input = "";
    v.hint = "h";
    v.look = (look){24, 0, 0, 0};
    entry *access_card = view_add_ask(&v, ASK_SYSTEM, "/p", "", "systemctl status x", 0, 0, 0, 0);
    CHECK(access_card != NULL);
    if (access_card) access_card->channels = CHANNEL_SYSTEM;
    f = frame_of(&v, 100, 30, "system-colour");
    CHECK(says(f, "asks for the system bus") && says(f, "reboot or suspend") && !says(f, "session bus"));
    CHECK(says(f, "processes started through the bus run outside the sandbox"));
    free(f);
    if (access_card) access_card->channels = CHANNEL_USER, rows_free(&access_card->made);
    f = frame_of(&v, 100, 30, "system-user");
    CHECK(says(f, "asks for the user's services") && says(f, "session bus") && !says(f, "system bus"));
    free(f);
    if (access_card) access_card->channels = CHANNEL_USER | CHANNEL_SYSTEM, rows_free(&access_card->made);
    f = frame_of(&v, 100, 30, "system-both");
    CHECK(says(f, "asks for the user's services and the system bus") && says(f, "session bus"));
    free(f);
    if (access_card) access_card->channels = CHANNEL_SYSTEM, rows_free(&access_card->made);
    f = frame_of(&v, 100, 30, NULL);
    CHECK(says(f, "[SYSTEM ACCESS]") && says(f, "system bus") && says(f, "[A] grant access and run") &&
          says(f, "[W] run without it") && says(f, "[R] do not run") && has(f, "38;2;224;122;122") &&
          !has(f, "38;2;224;169;109"));
    free(f);
    v.look = (look){0, 0, 0, 0};
    f = frame_of(&v, 100, 30, "system-no-colour");
    CHECK(has(f, "\x1b[0;1;7m[SYSTEM ACCESS]"));
    free(f);
    view_free(&v);

    view_init(&v);
    v.input = "";
    v.hint = "h";
    v.look = (look){24, 0, 0, 0};
    view_add_ask(&v, ASK_ELEVATED, "/p", "root is needed", "sudo id", 0, 0, 0, 0);
    f = frame_of(&v, 100, 30, "elevated-colour");
    CHECK(says(f, "[ELEVATED] Not run") && says(f, "sudo id") && says(f, "Why: root is needed") && !says(f, "[A]") &&
          !says(f, "[R]") && has(f, "38;2;224;122;122"));
    free(f);
    view_free(&v);

    // the watched card: seen once its first row has been on the screen
    view_init(&v);
    v.input = "";
    v.hint = "h";
    static char big[8000];
    for (int i = 0; i < 200; i++) snprintf(big + strlen(big), sizeof big - strlen(big), "part%d \n", i);
    view_add_ask(&v, ASK_COMMAND, "/p", "", big, 0, 0, 0, 0);
    v.watch = 0;
    f = frame_of(&v, 80, 24, NULL);
    CHECK(!v.seen && says(f, "[R] reject") && !says(f, "Run a command"));
    free(f);
    view_scroll(&v, -10000);
    f = frame_of(&v, 80, 24, NULL);
    CHECK(v.seen);
    free(f);

    // a search in plain text goes to the line, and on, and round
    static const char text[] = "one\ntwo needle\nthree\nfour\nfive\nsix NEEDLE\nseven\neight\nnine\nten\neleven\ntwelve\n";
    v.modal_title = "t";
    v.modal_text = text;
    v.modal_plain = 1;
    v.modal_find = "needle";
    v.modal_seek = 1;
    v.modal_top = 0;
    f = frame_of(&v, 80, 8, NULL);
    CHECK(v.modal_top == 1 && !v.modal_missed && !v.modal_seek);
    free(f);
    v.modal_seek = 2;
    f = frame_of(&v, 80, 8, NULL);
    CHECK(v.modal_top == 5);
    free(f);
    v.modal_seek = 2;
    f = frame_of(&v, 80, 8, NULL);
    CHECK(v.modal_top == 1);
    free(f);
    v.modal_find = "zebra";
    v.modal_seek = 1;
    f = frame_of(&v, 80, 8, NULL);
    CHECK(v.modal_top == 1 && v.modal_missed);
    free(f);
    v.modal_text = NULL;
    view_free(&v);
}

static void test_network_off(void) {
    view v;
    view_init(&v);
    v.input = "";
    v.hint = "h";
    v.look = (look){24, 0, 0, 0};
    view_add_ask(&v, ASK_COMMAND, "/p", "", "true", 0, 0, 0, 0);
    char *f = frame_of(&v, 100, 30, NULL);
    CHECK(says(f, "the network is on") && !says(f, "network off") && says(f, "your home folder is hidden"));
    free(f);
    view_free(&v);
    view_init(&v);
    v.input = "";
    v.hint = "h";
    v.look = (look){24, 0, 0, 0};
    v.net_off = 1;
    v.home_read = "~/.cargo, ~/.rustup";
    view_add_ask(&v, ASK_COMMAND, "/p", "", "true", 0, 0, 0, 0);
    entry *e = view_add_ask(&v, ASK_SYSTEM, "/p", "", "true", 0, 0, 0, 0);
    if (e) e->channels = CHANNEL_USER;
    f = frame_of(&v, 100, 60, "network-off");
    const char *first = f ? strstr(f, "network off: kernel lacks Landlock") : NULL;
    CHECK(first && strstr(first + 10, "network off: kernel lacks Landlock") && !says(f, "the network is on"));
    const char *shown = f ? strstr(f, "~/.cargo, ~/.rustup") : NULL;
    CHECK(shown && strstr(shown + 5, "~/.cargo, ~/.rustup"));
    free(f);
    view_free(&v);
}

static void test_telemetry(void) {
    view v;
    fill(&v);
    const look colour = v.look;
    v.input = "";
    v.state = "busy";
    v.context_used = 4205;
    v.context_limit = 32768;
    v.speed = 10.9;
    v.speed_live = 12.5;
    v.cache_hit = 95.2;
    char *f = frame_of(&v, 120, 24, "telemetry");
    CHECK(says(f, "busy") && says(f, "ctx 4205/32768") && says(f, "12.5 tok/s") && says(f, "cache 95%") && !says(f, "10.9 tok/s") &&
          !says(f, "status unavailable"));
    free(f);
    v.speed_live = -1;
    f = frame_of(&v, 120, 24, NULL);
    CHECK(says(f, "10.9 tok/s") && !says(f, "12.5"));
    free(f);
    // what is absent is not shown, and never as zero
    v.state = NULL;
    v.cache_hit = -1;
    v.speed = -1;
    v.context_used = v.context_limit = -1;
    f = frame_of(&v, 120, 24, NULL);
    CHECK(!says(f, "busy") && !says(f, "cache") && !says(f, "tok/s") && !says(f, "ctx") && !says(f, " 0%") && says(f, "Gideon"));
    free(f);
    // the status that cannot be had: in words, with a tag where there is no colour
    v.status_unavailable = 1;
    v.look = (look){256, 0, 0, 0};
    f = frame_of(&v, 120, 24, NULL);
    CHECK(says(f, "status unavailable") && !says(f, "[WARN]"));
    free(f);
    v.look = (look){0, 0, 0, 0};
    f = frame_of(&v, 120, 24, NULL);
    CHECK(says(f, "[WARN] status unavailable"));
    free(f);
    v.look = colour;
    // the drawer: lines under the header, which shrink the conversation
    v.status_unavailable = 0;
    v.drawer = "Status (Ctrl+K or Esc closes)\nstate    busy\ncontext  4205 of 32768 tokens";
    f = frame_of(&v, 120, 24, "drawer");
    CHECK(says(f, "Status (Ctrl+K or Esc closes)") && says(f, "state    busy") && says(f, "context  4205 of 32768 tokens") && v.header_rows == 5);
    free(f);
    f = frame_of(&v, 50, 24, NULL);  // the narrow header is one line
    CHECK(v.header_rows == 4);
    free(f);
    // a drawer is cut to what a small window can spare
    v.drawer = "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12\n13\n14\n15\n16\n17\n18\n19\n20";
    f = frame_of(&v, 120, 20, NULL);
    CHECK(v.header_rows <= 2 + 7 && says(f, "Gideon"));
    free(f);
    view_free(&v);
}

static void test_name_and_drawer_room(void) {
    view v;
    fill(&v);
    v.input = "";
    char *f = frame_of(&v, 120, 24, NULL);
    CHECK(says(f, "Gideon"));
    free(f);
    v.name = "Agent";
    f = frame_of(&v, 120, 24, NULL);
    CHECK(says(f, "Agent") && !says(f, "Gideon"));
    free(f);
    v.project = "p";
    v.rules = -1;
    f = frame_of(&v, 67, 24, NULL);  // the narrow header too
    CHECK(says(f, "Agent") && !says(f, "Gideon"));
    free(f);
    v.name = "Gideon";

    // a tall input box takes the rows from the drawer, and never the other way round: nothing is drawn over
    v.drawer = "Status\nL1\nL2\nL3\nL4\nL5\nL6\nL7\nL8\nL9\nL10";
    char tall[400] = "";
    for (int i = 0; i < 15; i++) strcat(tall, "line\n");
    v.input = tall;
    v.cursor = strlen(tall);
    f = frame_of(&v, 120, 20, "tall");
    CHECK(v.pane_height >= 2 && says(f, "Status") && says(f, "L2") && !says(f, "L5"));  // 20 rows: header 2, input 10, rule, hint
    free(f);
    f = frame_of(&v, 120, 8, NULL);  // the smallest window: the drawer gives way entirely, and the pane is not pushed below nothing
    CHECK(v.pane_height >= 0 && !says(f, "L1"));
    free(f);
    v.input = "";
    v.cursor = 0;
    f = frame_of(&v, 120, 20, NULL);  // an empty box: as before, (height - 6) / 2 rows
    CHECK(says(f, "L6") && !says(f, "L7"));
    free(f);
    view_free(&v);
}

static void test_widths(void) {
    view v;
    fill(&v);
    v.input = "";
    static const struct {
        int width, header_rows, margin;
    } cases[] = {{120, 2, 2}, {80, 2, 2}, {68, 2, 2}, {67, 1, 1}, {40, 1, 1}, {20, 1, 1}};
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        char name[32], at[32];
        snprintf(name, sizeof name, "width-%d", cases[i].width);
        char *f = frame_of(&v, cases[i].width, 24, name);
        snprintf(at, sizeof at, "\x1b[1;%dH", cases[i].margin + 1);
        check(has(f, at), "margin", __LINE__);
        // line 2 is the header's second line only in a wide window
        const char *second = f ? strstr(f, "\x1b[2;1H") : NULL, *third = f ? strstr(f, "\x1b[3;1H") : NULL;
        const char *gideon = second ? strstr(second, "Gideon") : NULL;
        check(cases[i].header_rows == 2 ? gideon && third && gideon < third : !gideon || (third && gideon > third), name, __LINE__);
        free(f);
    }
    // the one line of a narrow header: what matters most stays longest
    char *f = frame_of(&v, 67, 24, NULL);
    CHECK(has(f, "sluice-agent") && has(f, "[LOCAL]") && has(f, "AGENTS.md (3 rules)"));
    free(f);
    f = frame_of(&v, 24, 24, NULL);
    CHECK(has(f, "sluice-agent") && has(f, "[LOCAL]") && !has(f, "AGENTS.md") && !has(f, "tok/s"));
    free(f);
    f = frame_of(&v, 19, 24, "minimum");
    CHECK(has(f, "too small"));
    free(f);

    // an AGENTS.md that cannot be read is said so
    v.rules = -1;
    v.rules_error = "Permission denied";
    f = frame_of(&v, 120, 24, NULL);
    CHECK(has(f, "AGENTS.md unreadable: Permission denied") && !has(f, "no AGENTS.md"));
    free(f);
    v.look = (look){0, 0, 0, 0};
    f = frame_of(&v, 120, 24, NULL);
    CHECK(says(f, "[ERR] AGENTS.md unreadable"));
    free(f);
    view_free(&v);

    // approval buttons: beside each other, or stacked
    static const char *const labels[] = {"[y] yes", "[n] no", "[a] always"};
    rows r = {0};
    layout_buttons(&r, labels, 3, 68);
    CHECK(r.n == 1 && strstr(plain(r.p[0]), "[y] yes") && strstr(plain(r.p[0]), "[a] always"));
    rows_free(&r);
    layout_buttons(&r, labels, 3, 67);
    CHECK(r.n == 3 && !strcmp(plain(r.p[0]), "[y] yes") && !strcmp(plain(r.p[2]), "[a] always"));
    rows_free(&r);
}

static void test_detect(void) {
    static const char *const names[] = {"NO_COLOR", "TERM", "COLORTERM", "COLORFGBG", "LC_ALL", "LC_CTYPE", "LANG"};
    for (size_t i = 0; i < sizeof names / sizeof *names; i++) unsetenv(names[i]);
    setenv("TERM", "xterm", 1);
    setenv("LANG", "en_US.UTF-8", 1);
    look l = look_detect("auto", 0);
    CHECK(l.colour == 256 && !l.light && !l.ascii);
    setenv("COLORTERM", "truecolor", 1);
    CHECK(look_detect("auto", 0).colour == 24);
    setenv("COLORTERM", "24bit", 1);
    CHECK(look_detect("dark", 0).colour == 24 && !look_detect("dark", 0).light);
    setenv("COLORTERM", "yes", 1);
    CHECK(look_detect("dark", 0).colour == 256);
    static const struct {
        const char *value;
        int light;
    } fgbg[] = {{"15;0", 0}, {"0;15", 1}, {"0;default;15", 1}, {"12;8", 0}, {"0;7", 1}, {"15;default", 0}, {"junk", 0}, {"", 0}};
    for (size_t i = 0; i < sizeof fgbg / sizeof *fgbg; i++) {
        setenv("COLORFGBG", fgbg[i].value, 1);
        check(look_detect("auto", 0).light == fgbg[i].light, fgbg[i].value, __LINE__);
        check(!look_detect("dark", 0).light && look_detect("light", 0).light, "a chosen theme", __LINE__);
    }
    setenv("NO_COLOR", "", 1);
    CHECK(look_detect("light", 0).colour == 0);
    setenv("NO_COLOR", "0", 1);
    CHECK(look_detect("dark", 0).colour == 0);
    unsetenv("NO_COLOR");
    setenv("TERM", "dumb", 1);
    CHECK(look_detect("dark", 0).colour == 0);
    setenv("TERM", "xterm", 1);
    CHECK(look_detect("dark", 1).ascii);
    setenv("LANG", "C", 1);
    CHECK(look_detect("dark", 0).ascii);
    setenv("LC_CTYPE", "C.utf8", 1);
    CHECK(!look_detect("dark", 0).ascii);
    setenv("LC_ALL", "POSIX", 1);
    CHECK(look_detect("dark", 0).ascii);
    unsetenv("LC_ALL");
    unsetenv("LC_CTYPE");
    unsetenv("LANG");
    CHECK(look_detect("dark", 0).ascii);
    CHECK(theme_known("dark") && theme_known("light") && theme_known("auto") && !theme_known("solarized") && !theme_known(""));
}

static void test_autocomplete_and_multiline(void) {
    view v;
    view_init(&v);
    v.project = "/proj";
    v.input = "line1\nline2\nline3";
    v.cursor = strlen(v.input);
    v.hint = "Tab accept";
    static const ac_view_item items[] = {
        {"/help", "list commands"},
        {"/copy", "copy last reply"},
        {"/undo", "revert last edit"},
        {"/changes", "list changes"},
        {"/sessions", "list sessions"},
        {"/output", "last output"},
        {"/compact", "summarize turns"},
        {"/quit", "exit"},
    };
    v.ac_items = items;
    v.ac_n = sizeof items / sizeof *items;
    v.ac_sel = 7; // scrolled to bottom item
    draw(&v);
    CHECK(on_screen("3 lines") > 0);
    CHECK(on_screen("/quit") > 0 && on_screen("exit") > 0);
    CHECK(!on_screen("/help")); // scrolled past top of AC_MAX_SHOW
    v.ac_items = NULL;
    v.ac_n = 0;
    v.ac_sel = 0;
    view_free(&v);
}

static void test_markdown_rich(void) {
    // Rich Markdown in transparent truecolour mode: headings, hrule, blockquote, ordered list, checkboxes, table, inline styles.
    look l = {24, 0, 0, 1};
    layout_look(&l);
    rows r = {0};
    const char *md =
        "Intro paragraph.\n"
        "# Heading One\n"
        "### Heading Three\n"
        "---\n"
        "> Quoted *thought*\n"
        "1. First item that wraps cleanly across lines\n"
        "- [ ] Todo item\n"
        "- [x] Done item\n"
        "| Name | Val |\n"
        "| --- | --- |\n"
        "| alpha | 42 |\n"
        "Use `snake_case_var`, _em_, and ~~old~~.\n"
        "See [Docs](https://example.com).\n";
    layout_markdown(&r, md, strlen(md), 40);
    int saw_h1_blank = 0, saw_h1_accent = 0, saw_hrule = 0, saw_quote = 0, saw_ord_wrap = 0;
    int saw_todo = 0, saw_done = 0, saw_table_div = 0, saw_table_row = 0, saw_link = 0, saw_snake = 0;
    int saw_em = 0, saw_strike = 0;
    for (size_t i = 0; i < r.n; i++) {
        char p[600];
        snprintf(p, sizeof p, "%s", plain(r.p[i]));
        if (strstr(p, "Heading One")) {
            saw_h1_blank = (i > 0 && plain(r.p[i - 1])[0] == 0);
            saw_h1_accent = has(r.p[i], "38;2;122;162;247");
        }
        if (strstr(p, "\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80") && !strstr(p, "\xe2\x94\xbc")) saw_hrule = 1;
        if (strstr(p, "\xe2\x96\x8e Quoted")) saw_quote = 1;
        if (strstr(p, "   lines") || strstr(p, "   across")) saw_ord_wrap = 1;
        if (strstr(p, "\xe2\x98\x90 Todo item")) saw_todo = 1;
        if (strstr(p, "\xe2\x98\x91 Done item")) saw_done = 1;
        if (strstr(p, "\xe2\x94\xbc")) saw_table_div = 1;
        if (strstr(p, "alpha") && strstr(p, "42") && strstr(p, "\xe2\x94\x82")) saw_table_row = 1;
        if (strstr(p, "Docs (https://example.com)")) saw_link = 1;
        if (strstr(p, "snake_case_var")) saw_snake = 1;
        if ((has(r.p[i], ";3;") || has(r.p[i], ";3m")) && strstr(p, "em")) saw_em = 1;
        if (strstr(p, "old") && has(r.p[i], "38;2;142;150;164")) saw_strike = 1;
    }
    CHECK(saw_h1_blank && saw_h1_accent && saw_hrule && saw_quote && saw_ord_wrap);
    CHECK(saw_todo && saw_done && saw_table_div && saw_table_row && saw_link && saw_snake && saw_em && saw_strike);
    rows_free(&r);
    look def = {0};
    layout_look(&def);
}

static void test_main_screen(void) {
    view v;
    view_init(&v);
    v.name = "Gideon";
    v.model = "Qwen4-35B-A3B";
    v.project = "/tmp/my-project";
    v.rules = 2;
    v.thinking = "high";
    v.context_used = 4000;
    v.context_limit = 32768;
    v.compact_at = 80;
    v.compact_reserve = 1024;
    v.speed = 21.4;
    v.speed_prompt = 412.0;
    v.look = (look){24, 0, 0, 1};
    v.hint = "/help";
    v.placeholder = "Ask anything\u2026 (/help)";
    view_add(&v, ENTRY_USER, "show code", 9);
    entry *th = view_add(&v, ENTRY_THOUGHT, "hmm", 3);
    th->tokens = 3;
    const char *reply = "Here:\n```c\nint x = 1;\nreturn x;\n```\n";
    view_add(&v, ENTRY_REPLY, reply, strlen(reply));
    view_add_card(&v, "Read a.c", "1 ms", 0, 1, 10, 1, "", 0);
    view_add_card(&v, "Read b.c", "not found", 1, 0, 0, -1, "", 0);
    view_add(&v, ENTRY_USER, "next question", 13);

    rows curr = {0};
    int m_row = 0, m_col = 0, dock_row = 0;
    CHECK(!view_main_lines(&v, 110, 30, &curr, &m_row, &m_col, &dock_row));
    CHECK(curr.n > 10 && dock_row > 0 && m_row > dock_row && m_col == 2);
    // Banner shows agent name, model, project, rules — no [LOCAL] noise, followed by a hairline rule.
    CHECK(has(curr.p[0], "Gideon") && has(curr.p[0], "Qwen4-35B-A3B") && has(curr.p[0], "AGENTS.md (2 rules)") &&
          !has(curr.p[0], "[LOCAL]"));
    CHECK(has(curr.p[1], "\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80"));
    // Transparent mode emits NO opaque canvas background; subtle BCE bands mark user/tool/error/code/input rows.
    int found_user = 0, found_tool_ok = 0, found_tool_err = 0, found_code = 0, found_input = 0;
    int thought_row = -1, reply_row = -1, user2_row = -1;
    for (size_t i = 0; i < curr.n; i++) {
        CHECK(!has(curr.p[i], "48;2;20;22;25") && !has(curr.p[i], "48;5;233"));
        if (has(curr.p[i], "show code")) {
            found_user = 1;
            CHECK(has(curr.p[i], "48;2;33;48;71") && has(curr.p[i], "\x1b[K"));
        }
        if (has(curr.p[i], "Thought")) thought_row = (int)i;
        if (has(curr.p[i], "Here:")) reply_row = (int)i;
        if (has(curr.p[i], "next question")) user2_row = (int)i;
        if (has(curr.p[i], "Read a.c")) {
            found_tool_ok = 1;
            CHECK(has(curr.p[i], "48;2;22;36;54") && has(curr.p[i], "\x1b[K"));
        }
        if (has(curr.p[i], "Read b.c")) {
            found_tool_err = 1;
            CHECK(has(curr.p[i], "48;2;44;28;30") && has(curr.p[i], "\x1b[K"));
        }
        if (has(curr.p[i], "int x = 1;")) {
            found_code = 1;
            // Copy-clean: subtle BCE tint, no left gutter bar, and no right-side space padding.
            CHECK(has(curr.p[i], "48;2;22;36;54") && has(curr.p[i], "\x1b[K") &&
                  !has(curr.p[i], "\u2502") && !has(curr.p[i], "   "));
        }
        if ((int)i == m_row) {
            found_input = 1;
            CHECK(has(curr.p[i], "48;2;25;39;58") && has(curr.p[i], "\x1b[K"));
        }
    }
    CHECK(found_user && found_tool_ok && found_tool_err && found_code && found_input);
    // Interline spacing: 1 blank line after Thought, 2 blank lines before second user turn.
    CHECK(thought_row >= 0 && reply_row == thought_row + 2 && plain(curr.p[thought_row + 1])[0] == 0);
    CHECK(user2_row >= 3 && plain(curr.p[user2_row - 1])[0] == 0 && plain(curr.p[user2_row - 2])[0] == 0);
    // Informative footer shows context size, compaction headroom, decode speed, and encode speed.
    const char *foot = curr.p[curr.n - 1];
    CHECK(has(foot, "ctx 4.0K/32.8K (12%)") && has(foot, "to compact") && has(foot, "dec 21.4 tok/s") &&
          has(foot, "enc 412 tok/s"));

    // Fixed-viewport transparent frame (default UI) keeps pinned banner, pinned footer, BCE bands, no opaque canvas.
    size_t flen = 0;
    char *vf = view_frame(&v, 110, 30, &flen);
    CHECK(vf && has(vf, "Gideon") && has(vf, "ctx 4.0K/32.8K (12%)") && has(vf, "dec 21.4 tok/s") &&
          has(vf, "enc 412 tok/s") && has(vf, "48;2;33;48;71") && has(vf, "48;2;25;39;58") &&
          !has(vf, "48;2;20;22;25") && !has(vf, "48;5;233"));
    free(vf);

    // Drag selection extracts clean plain text from code block rows and highlights with \x1b[7m.
    int code_sr = 0;
    for (size_t i = 0; i < v.screen_plain.n; i++)
        if (v.screen_plain.p[i] && strstr(v.screen_plain.p[i], "int x = 1;")) code_sr = (int)i + 1;
    CHECK(code_sr > 0);
    size_t slen = 0;
    char *sel = view_copy_selection(&v, code_sr, 1, code_sr, 10, &slen);
    CHECK(sel && !strcmp(sel, "int x = 1;") && !has(sel, "\x1b") && !has(sel, "\u2502"));
    free(sel);
    v.sel_on = 1;
    v.sel_r1 = v.sel_r2 = code_sr;
    v.sel_c1 = 1;
    v.sel_c2 = 10;
    char *vh = view_frame(&v, 110, 30, &flen);
    CHECK(vh && has(vh, "\x1b[7m") && has(vh, "\x1b[27m"));
    free(vh);
    v.sel_on = 0;

    // Differential renderer: first frame clears; typing one char does an incremental update (NO \x1b[2J).
    main_term mt;
    main_term_init(&mt);
    size_t len = 0;
    char *f1 = main_term_diff(&mt, &curr, 110, 30, m_row, m_col, dock_row, &len);
    CHECK(f1 && has(f1, "\x1b[?2026h") && has(f1, "\x1b[2J") && !has(f1, "\x1b[?1049h"));
    free(f1);
    rows_free(&curr);

    v.input = "hi";
    v.cursor = 2;
    v.placeholder = NULL;
    CHECK(!view_main_lines(&v, 110, 30, &curr, &m_row, &m_col, &dock_row));
    char *f2 = main_term_diff(&mt, &curr, 110, 30, m_row, m_col, dock_row, &len);
    CHECK(f2 && has(f2, "\x1b[?2026h") && !has(f2, "\x1b[2J") && has(f2, "hi") && m_col == 4);
    free(f2);
    rows_free(&curr);

    // Leave erases composer dock cleanly without touching alt-screen.
    char *lv = main_term_leave(&mt, &len);
    CHECK(lv && has(lv, "\x1b[J") && !has(lv, "\x1b[?1049l"));
    free(lv);
    main_term_free(&mt);
    view_free(&v);
}

int main(int argc, char **argv) {
    capture_dir = argc > 1 ? argv[1] : NULL;
    test_markdown();
    test_cleaning();
    test_plain();
    test_frame();
    test_themes();
    test_name_and_drawer_room();
    test_telemetry();
    test_widths();
    test_cards();
    test_ask();
    test_ask_flood();
    test_commands();
    test_network_off();
    test_detect();
    test_autocomplete_and_multiline();
    test_markdown_rich();
    test_main_screen();
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
