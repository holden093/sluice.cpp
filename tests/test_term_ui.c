// No-model tests of the terminal text rules (TR1): term_clean, the status bar's fit in cells, the cut of the tool-call and approval lines, and the bidi
// controls of streamed text. tui.c is included so that its static helpers can be called; nothing here opens a terminal or a model.
#undef NDEBUG
#include "../src/tui.c"
#include <assert.h>

static int fails;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)
#define CLEAN(in, ml, mc) term_clean(in, strlen(in), ml, mc)
#define EQ(got, want) do { char *g_ = (got); if (strcmp(g_, (want)) != 0) { fprintf(stderr, "FAIL %s:%d: got \"%s\" want \"%s\"\n", __FILE__, __LINE__, g_, (want)); fails++; } free(g_); } while (0)

static int valid_utf8(const char *s) {
    for (size_t i = 0, n = strlen(s); i < n;) {
        uint32_t cp;
        const int l = term_u8dec((const unsigned char *)s + i, n - i, &cp);
        if (l <= 0) return 0;
        i += (size_t)l;
    }
    return 1;
}

static void test_clean(void) {
    // invalid UTF-8 becomes U+FFFD, one per bad byte
    EQ(CLEAN("a\xff" "b", 0, 0), "a\xef\xbf\xbd" "b");
    EQ(CLEAN("\xc3", 0, 0), "\xef\xbf\xbd");                 // a start without its continuation at the end
    EQ(CLEAN("\xe2\x82", 0, 0), "\xef\xbf\xbd\xef\xbf\xbd"); // an incomplete 3-byte sequence: both bytes
    EQ(CLEAN("\x80", 0, 0), "\xef\xbf\xbd");                 // a stray continuation byte
    EQ(CLEAN("\xf0\x9f\x98", 0, 0), "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd"); // an incomplete 4-byte sequence
    EQ(CLEAN("\xc0\xaf", 0, 0), "\xef\xbf\xbd\xef\xbf\xbd"); // overlong '/'
    EQ(CLEAN("\xed\xa0\x80", 0, 0), "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd"); // UTF-16 surrogate
    EQ(CLEAN("\xf4\x90\x80\x80", 0, 0), "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd"); // above U+10FFFF
    // a preset name with control characters and multi-byte text stays safe and valid UTF-8
    {
        char *pn = CLEAN("fast\033[31m\x07\x9b" "X\n\t", 0, 40);
        CHECK(valid_utf8(pn));
        CHECK(strchr(pn, 033) == NULL && strchr(pn, '\x07') == NULL && strchr(pn, '\n') == NULL && strchr(pn, '\t') == NULL);
        CHECK(term_text_cells(pn) <= 40);
        free(pn);
    }
    // controls
    EQ(CLEAN("a\033[2Jb", 0, 0), "a\xef\xbf\xbd[2Jb");
    EQ(CLEAN("a\nb\tc", 0, 0), "a\xef\xbf\xbd" "b\xef\xbf\xbd" "c");
    EQ(CLEAN("a\nb\tc", 1, 0), "a\nb\tc");
    // cut at max_cells on a character boundary, with an ellipsis, never wider than max_cells
    EQ(CLEAN("abcdef", 0, 4), "abc\xe2\x80\xa6");
    EQ(CLEAN("abcd", 0, 4), "abcd");                         // fits exactly: not cut
    EQ(CLEAN("h\xc3\xa9llo w\xc3\xb6rld", 0, 6), "h\xc3\xa9llo\xe2\x80\xa6"); // 2-byte characters: the cut is on a boundary
    // wide characters take 2 cells: U+4E2D (3 bytes) x 4 = 8 cells
    EQ(CLEAN("\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad", 0, 8), "\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad");
    EQ(CLEAN("\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad", 0, 7), "\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad\xe2\x80\xa6"); // 6 + the ellipsis = 7
    EQ(CLEAN("\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad", 0, 4), "\xe4\xb8\xad\xe2\x80\xa6");  // 2 + 1 = 3 (a wide character does not fit in the 4th cell with the ellipsis)
    // combining marks add no cells and are never cut from their base: "e" + U+0301 x 3
    {
        const char *in = "e\xcc\x81" "e\xcc\x81" "e\xcc\x81" "x";
        char *r = CLEAN(in, 0, 3);
        CHECK(term_text_cells(r) <= 3);
        CHECK(valid_utf8(r));
        CHECK(strncmp(r, "e\xcc\x81" "e\xcc\x81", 6) == 0);
        free(r);
        r = CLEAN("e\xcc\x81" "e\xcc\x81", 0, 5);
        EQ(r, "e\xcc\x81" "e\xcc\x81");                       // 2 cells: fits
    }
    // whatever the cut, the result is valid UTF-8 and never wider than max_cells
    {
        const char *in = "a\xe4\xb8\xad" "b\xcc\x81\xf0\x9f\x98\x80" "c\xc3\xa9\xff\x1b" "d\xe4\xb8\xad\xe4\xb8\xad";
        for (int m = 1; m < 24; m++) {
            char *r = CLEAN(in, 0, m);
            CHECK(valid_utf8(r));
            CHECK(term_text_cells(r) <= m);
            free(r);
        }
    }
    // the bidi controls
    EQ(CLEAN("a\xe2\x80\xae" "b", 0, 0), "a\xef\xbf\xbd" "b");
}

static void fields(char f[][96], const char *a, const char *b, const char *c) {
    snprintf(f[0], 96, "%s", a);
    snprintf(f[1], 96, "%s", b);
    snprintf(f[2], 96, "%s", c);
}

static void test_bar(void) {
    // Multi-byte fields: "préset·日本語, think on" is 24 bytes ... but fewer cells.
    char f[3][96];
    fields(f, "pr\xc3\xa9set \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e, think on", "ctx 1,000/8,192 (12%)", "gen 12.3 tok/s");
    const int c0 = term_text_cells(f[0]), c1 = term_text_cells(f[1]), c2 = term_text_cells(f[2]);
    CHECK(c0 == 6 + 1 + 6 + 10 && c0 < (int)strlen(f[0]));
    for (int cols = 11; cols <= 120; cols++) {
        int used = -1;
        const int k = term_bar_fit(f, 3, cols, &used);
        // the drawn bar is: a space, the fields with " | ", then padding up to the width; it never wraps
        const int want_used = k == 0 ? 0 : k == 1 ? c0 : k == 2 ? c0 + 3 + c1 : c0 + 3 + c1 + 3 + c2;
        CHECK(used == want_used);
        CHECK(1 + used + 1 <= cols);
        // the next field did not fit (the rightmost go first)
        if (k < 3) {
            const int nxt = k == 0 ? c0 : k == 1 ? c0 + 3 + c1 : c0 + 3 + c1 + 3 + c2;
            CHECK(nxt + 2 > cols);
        }
    }
    // a 24-byte field in 24 cells: the byte count would have dropped fields that fit in cells
    char g[1][96];
    snprintf(g[0], 96, "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e"); // 6 characters, 12 cells, 18 bytes
    int used = 0;
    CHECK(term_bar_fit(g, 1, 14, &used) == 1 && used == 12);
    CHECK(term_bar_fit(g, 1, 13, &used) == 0);
    CHECK(strlen(g[0]) + 2 > 14);                           // by bytes it would not have fitted at 14
    // 40 3-byte symbols (120 bytes, 40 cells) cleaned to 40 cells then bounded for a 96-byte status field with ", think off"
    {
        char big[200];
        size_t o = 0;
        for (int i = 0; i < 40; i++) { memcpy(big + o, "\xe2\x98\x83", 3); o += 3; }
        big[o] = 0;
        const size_t tail_len = strlen(", think off");
        int mc = 40;
        char *pn = term_clean(big, o, 0, mc);
        while (strlen(pn) + tail_len >= 96 && mc > 1) { free(pn); pn = term_clean(big, o, 0, --mc); }
        char field[96];
        snprintf(field, sizeof field, "%s, think off", pn);
        CHECK(valid_utf8(field));
        CHECK(strstr(field, ", think off") != NULL);
        CHECK(strstr(field, "\xe2\x80\xa6, think off") != NULL);
        free(pn);
    }
}

static void test_tool_lines(void) {
    // the tool-call line: 3-byte characters (1 cell each: U+2603) across the cut at 700 cells
    char big[4000];
    size_t o = 0;
    for (int i = 0; i < 900; i++) { memcpy(big + o, "\xe2\x98\x83", 3); o += 3; }
    big[o] = 0;
    char *t = tool_call_text(7, big);
    CHECK(valid_utf8(t));
    CHECK(strncmp(t, "\xe2\x96\xb8 tool 7 \xc2\xb7 ", 13) == 0 || strstr(t, "tool 7") != NULL);
    CHECK(term_text_cells(t) <= 700 + 12);
    CHECK(strstr(t, "\xe2\x80\xa6\n") != NULL);              // the ellipsis, then the newline
    free(t);
    // a short summary is untouched
    t = tool_call_text(1, "read_file a.c");
    CHECK(strcmp(t, "\xe2\x96\xb8 tool 1 \xc2\xb7 read_file a.c\n") == 0);
    free(t);
    // an escape in the summary is neutralised before the cut
    t = tool_call_text(2, "x\033[2J");
    CHECK(strchr(t, 033) == NULL);
    free(t);
    // the approval line: 400 wide characters (800 cells) cut at 300 cells, on a character boundary
    char w[2000];
    o = 0;
    for (int i = 0; i < 400; i++) { memcpy(w + o, "\xe4\xb8\xad", 3); o += 3; }
    w[o] = 0;
    approval_text(w);
    CHECK(valid_utf8(approve_text));
    const char *a = strstr(approve_text, "allow this call? ") + 17;
    const char *e = strstr(approve_text, " - y yes");
    CHECK(e != NULL);
    char *rs = xstrdup(a);
    rs[e - a] = 0;
    CHECK(term_text_cells(rs) <= 300 && term_text_cells(rs) >= 298);
    CHECK(strstr(rs, "\xe2\x80\xa6") != NULL);
    free(rs);
    // 4-byte characters (U+10400, 1 cell each) must not be cut mid-character or overflow the buffer
    o = 0;
    for (int i = 0; i < 450; i++) { memcpy(w + o, "\xf0\x90\x90\x80", 4); o += 4; }
    w[o] = 0;
    approval_text(w);
    CHECK(valid_utf8(approve_text));
    CHECK(strstr(approve_text, " - y yes, n no, a always for this kind") != NULL); // the fixed words are not cut
}

static void test_bidi(void) {
    static const char *const bidi[] = {"\xe2\x80\xaa", "\xe2\x80\xab", "\xe2\x80\xac", "\xe2\x80\xad", "\xe2\x80\xae", "\xe2\x81\xa6", "\xe2\x81\xa7", "\xe2\x81\xa8", "\xe2\x81\xa9",
                                       "\xe2\x80\x8e", "\xe2\x80\x8f", "\xd8\x9c"};
    for (size_t i = 0; i < sizeof bidi / sizeof *bidi; i++) {
        seg s = {0};
        char in[32];
        snprintf(in, sizeof in, "a%sb", bidi[i]);
        seg_text(&s, in, strlen(in));
        CHECK(s.t.n == 5 && memcmp(s.t.p, "a\xef\xbf\xbd" "b", 5) == 0);
        free(s.t.p);
    }
    // a bidi control split across two pieces is still caught; so is an ordinary character (it is kept whole)
    for (int cut = 1; cut < 3; cut++) {
        seg s = {0};
        const char *in = "x\xe2\x80\xae" "y";
        seg_text(&s, in, (size_t)(1 + cut));
        seg_text(&s, in + 1 + cut, strlen(in) - (size_t)(1 + cut));
        CHECK(s.t.n == 5 && memcmp(s.t.p, "x\xef\xbf\xbd" "y", 5) == 0);
        free(s.t.p);
    }
    {
        seg s = {0};
        const char *in = "\xe4\xb8\xad\xe6\x96\x87";
        for (size_t i = 0; i < strlen(in); i++) seg_text(&s, in + i, 1);
        CHECK(s.t.n == 6 && memcmp(s.t.p, in, 6) == 0);
        free(s.t.p);
    }
    // controls and tabs behave as before
    {
        seg s = {0};
        seg_text(&s, "a\033b\tc\nd\x7f", 9);
        CHECK(s.t.n == 6 && memcmp(s.t.p, "ab c\nd", 6) == 0);
        free(s.t.p);
    }
}

static term_key_kind decode_bytes(const char *s, size_t n, term_key *k) {
    term_discard((size_t)-1);
    term_unread(s, n);
    return term_key_decode(k);
}

static void test_keys(void) {
    term_key k;
    CHECK(decode_bytes("\t", 1, &k) == TK_TAB);
    CHECK(decode_bytes("\x1b[Z", 3, &k) == TK_SHIFT_TAB);
    CHECK(decode_bytes("\x01", 1, &k) == TK_CTRL_A);
    CHECK(decode_bytes("\x05", 1, &k) == TK_CTRL_E);
    CHECK(decode_bytes("\x17", 1, &k) == TK_CTRL_W);
    CHECK(decode_bytes("\x15", 1, &k) == TK_CTRL_U && TK_CTRL_U == TK_KILL);
    CHECK(decode_bytes("\x19", 1, &k) == TK_CTRL_Y);
    CHECK(decode_bytes("\x1a", 1, &k) == TK_CTRL_Z);
    CHECK(decode_bytes("\x1b[1;5D", 6, &k) == TK_CTRL_LEFT);
    CHECK(decode_bytes("\x1b[1;5C", 6, &k) == TK_CTRL_RIGHT);
    CHECK(decode_bytes("\x1b[5D", 4, &k) == TK_CTRL_LEFT);
    CHECK(decode_bytes("\x1b[5C", 4, &k) == TK_CTRL_RIGHT);
    CHECK(decode_bytes("\x1b[1;3D", 6, &k) == TK_ALT_LEFT);
    CHECK(decode_bytes("\x1b[1;3C", 6, &k) == TK_ALT_RIGHT);
    CHECK(decode_bytes("\x1b" "b", 2, &k) == TK_ALT_B);
    CHECK(decode_bytes("\x1b" "f", 2, &k) == TK_ALT_F);
    CHECK(decode_bytes("\x1b" "d", 2, &k) == TK_ALT_D);
    CHECK(decode_bytes("\x1b\x7f", 2, &k) == TK_ALT_BACKSPACE);
    CHECK(decode_bytes("\x1b\x08", 2, &k) == TK_ALT_BACKSPACE);
    // Existing keys preserved.
    CHECK(decode_bytes("\x14", 1, &k) == TK_CTRL_T);
    CHECK(decode_bytes("\x12", 1, &k) == TK_CTRL_R);
    CHECK(decode_bytes("\x03", 1, &k) == TK_CTRL_C);
    CHECK(decode_bytes("\x04", 1, &k) == TK_CTRL_D);
    // ESC + Ctrl-C cancels ESC and leaves Ctrl-C queued.
    CHECK(decode_bytes("\x1b\x03", 2, &k) == TK_NONE);
    CHECK(term_key_decode(&k) == TK_CTRL_C);
    term_discard((size_t)-1);
}

int main(void) {
    test_clean();
    test_bar();
    test_tool_lines();
    test_bidi();
    test_keys();
    if (fails) { fprintf(stderr, "%d failure(s)\n", fails); return 1; }
    puts("test_term_ui: PASS");
    return 0;
}
