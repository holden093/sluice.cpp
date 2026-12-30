// No-model tests of the terminal helpers in src/term.h: term_clean, term_bar_fit, and key decoding.
#undef NDEBUG
#include "term.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    EQ(CLEAN("\xc3", 0, 0), "\xef\xbf\xbd");
    EQ(CLEAN("\xe2\x82", 0, 0), "\xef\xbf\xbd\xef\xbf\xbd");
    EQ(CLEAN("\x80", 0, 0), "\xef\xbf\xbd");
    EQ(CLEAN("\xf0\x9f\x98", 0, 0), "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd");
    EQ(CLEAN("\xc0\xaf", 0, 0), "\xef\xbf\xbd\xef\xbf\xbd");
    EQ(CLEAN("\xed\xa0\x80", 0, 0), "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd");
    EQ(CLEAN("\xf4\x90\x80\x80", 0, 0), "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd");
    {
        char *pn = CLEAN("fast\033[31m\x07\x9b" "X\n\t", 0, 40);
        CHECK(valid_utf8(pn));
        CHECK(strchr(pn, 033) == NULL && strchr(pn, '\x07') == NULL && strchr(pn, '\n') == NULL && strchr(pn, '\t') == NULL);
        CHECK(term_text_cells(pn) <= 40);
        free(pn);
    }
    EQ(CLEAN("a\033[2Jb", 0, 0), "a\xef\xbf\xbd[2Jb");
    EQ(CLEAN("a\nb\tc", 0, 0), "a\xef\xbf\xbd" "b\xef\xbf\xbd" "c");
    EQ(CLEAN("a\nb\tc", 1, 0), "a\nb\tc");
    EQ(CLEAN("abcdef", 0, 4), "abc\xe2\x80\xa6");
    EQ(CLEAN("abcd", 0, 4), "abcd");
    EQ(CLEAN("h\xc3\xa9llo w\xc3\xb6rld", 0, 6), "h\xc3\xa9llo\xe2\x80\xa6");
    EQ(CLEAN("\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad", 0, 8), "\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad");
    EQ(CLEAN("\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad", 0, 7), "\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad\xe2\x80\xa6");
    EQ(CLEAN("\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad", 0, 4), "\xe4\xb8\xad\xe2\x80\xa6");
    {
        const char *in = "e\xcc\x81" "e\xcc\x81" "e\xcc\x81" "x";
        char *r = CLEAN(in, 0, 3);
        CHECK(term_text_cells(r) <= 3);
        CHECK(valid_utf8(r));
        CHECK(strncmp(r, "e\xcc\x81" "e\xcc\x81", 6) == 0);
        free(r);
        r = CLEAN("e\xcc\x81" "e\xcc\x81", 0, 5);
        EQ(r, "e\xcc\x81" "e\xcc\x81");
    }
    {
        const char *in = "a\xe4\xb8\xad" "b\xcc\x81\xf0\x9f\x98\x80" "c\xc3\xa9\xff\x1b" "d\xe4\xb8\xad\xe4\xb8\xad";
        for (int m = 1; m < 24; m++) {
            char *r = CLEAN(in, 0, m);
            CHECK(valid_utf8(r));
            CHECK(term_text_cells(r) <= m);
            free(r);
        }
    }
    EQ(CLEAN("a\xe2\x80\xae" "b", 0, 0), "a\xef\xbf\xbd" "b");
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
    CHECK(decode_bytes("\x14", 1, &k) == TK_CTRL_T);
    CHECK(decode_bytes("\x12", 1, &k) == TK_CTRL_R);
    CHECK(decode_bytes("\x03", 1, &k) == TK_CTRL_C);
    CHECK(decode_bytes("\x04", 1, &k) == TK_CTRL_D);
    CHECK(decode_bytes("\x1b\x03", 2, &k) == TK_NONE);
    CHECK(term_key_decode(&k) == TK_CTRL_C);
    term_discard((size_t)-1);
}

int main(void) {
    test_clean();
    test_keys();
    if (fails) { fprintf(stderr, "%d failure(s)\n", fails); return 1; }
    puts("test_term_ui: PASS");
    return 0;
}
