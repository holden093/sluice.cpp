// Unit tests for the tekken and tekken-num3 pre-tokenizers (src/pretok_tekken.c). No model needed.
#include "pretok.h"
#include "util.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_WORDS = 128 };

typedef struct {
    char *w[MAX_WORDS];
    int n;
    char *joined;
    size_t jlen, jcap;
} cap;

static void on_word(void *ud, const char *word, size_t len) {
    cap *c = ud;
    assert(len > 0);
    assert(c->n < MAX_WORDS);
    char *copy = xmalloc(len + 1);
    memcpy(copy, word, len);
    copy[len] = 0;
    c->w[c->n++] = copy;
    if (c->jlen + len + 1 > c->jcap) {
        c->jcap = (c->jlen + len + 1) * 2;
        c->joined = realloc(c->joined, c->jcap);
        assert(c->joined);
    }
    memcpy(c->joined + c->jlen, word, len);
    c->jlen += len;
    c->joined[c->jlen] = 0;
}

static void cap_free(cap *c) {
    for (int i = 0; i < c->n; i++) free(c->w[i]);
    free(c->joined);
    memset(c, 0, sizeof *c);
}

static void expect_split(const pretok_desc *d, const char *text, const char *const *want, int nwant, const char *want_joined) {
    cap c = {0};
    d->split(text, strlen(text), on_word, &c);
    const char *exp_join = want_joined ? want_joined : text;
    if (c.n != nwant || (c.joined ? strcmp(c.joined, exp_join) : exp_join[0] != 0)) {
        fprintf(stderr, "FAIL %s on \"%s\": got %d words [", d->name, text, c.n);
        for (int i = 0; i < c.n; i++) fprintf(stderr, "%s\"%s\"", i ? ", " : "", c.w[i]);
        fprintf(stderr, "], want %d [", nwant);
        for (int i = 0; i < nwant; i++) fprintf(stderr, "%s\"%s\"", i ? ", " : "", want[i]);
        fprintf(stderr, "]\n");
        cap_free(&c);
        exit(1);
    }
    for (int i = 0; i < nwant; i++) {
        if (strcmp(c.w[i], want[i]) != 0) {
            fprintf(stderr, "FAIL %s word %d on \"%s\": got \"%s\", want \"%s\"\n", d->name, i, text, c.w[i], want[i]);
            cap_free(&c);
            exit(1);
        }
    }
    cap_free(&c);
}

#define EXPECT(d, text, ...) do { \
    const char *const _w[] = {__VA_ARGS__}; \
    expect_split((d), (text), _w, (int)(sizeof _w / sizeof *_w), NULL); \
} while (0)

#define EXPECT_CLEAN(d, text, joined, ...) do { \
    const char *const _w[] = {__VA_ARGS__}; \
    expect_split((d), (text), _w, (int)(sizeof _w / sizeof *_w), (joined)); \
} while (0)

int main(void) {
    const pretok_desc *tk = pretok_find("tekken");
    const pretok_desc *tn = pretok_find("tekken-num3");
    assert(tk == &pretok_tekken && tn == &pretok_tekken_num3);
    assert(tk->ignore_merges == 1 && tn->ignore_merges == 1);

    // Case transitions & titlecase & CJK
    EXPECT(tk, "AbCd", "Ab", "Cd");
    EXPECT(tk, "ABcd", "ABcd");
    EXPECT(tk, "HELLO", "HELLO");
    EXPECT(tk, " HELLO", " HELLO");
    EXPECT(tk, " HelloWorld", " Hello", "World");
    EXPECT(tk, "\xC7\x85" "a", "\xC7\x85" "a"); // ǅa (Lt + Ll)
    EXPECT(tk, "\xC7\x85" "A", "\xC7\x85" "A"); // ǅA (Lt + Lu)
    EXPECT(tk, " \xE4\xB8\xAD\xE6\x96\x87", " \xE4\xB8\xAD\xE6\x96\x87"); // " 中文"
    EXPECT(tk, "A\xE4\xB8\xAD\xE6\x96\x87" "b", "A\xE4\xB8\xAD\xE6\x96\x87" "b");

    // Combining marks and PCRE backtracking (branch 1 backtracks over M, leaving B for branch 2)
    EXPECT(tk, " A\xCC\x81" "B", " A\xCC\x81", "B");
    EXPECT(tk, "\xCC\x81", "\xCC\x81");

    // Digits: tekken (1-per-digit) vs tekken-num3 (right-aligned groups of 3)
    EXPECT(tk, "1234567", "1", "2", "3", "4", "5", "6", "7");
    EXPECT(tn, "1", "1");
    EXPECT(tn, "12", "12");
    EXPECT(tn, "123", "123");
    EXPECT(tn, "1234", "1", "234");
    EXPECT(tn, "12345", "12", "345");
    EXPECT(tn, "123456", "123", "456");
    EXPECT(tn, "1234567", "1", "234", "567");
    EXPECT(tn, "\xC2\xB2\xC2\xB3\xE2\x81\xB4\xE2\x81\xB5", "\xC2\xB2", "\xC2\xB3\xE2\x81\xB4\xE2\x81\xB5"); // ²³⁴⁵ -> ² | ³⁴⁵

    // Punctuation + trailing [\r\n/]*
    EXPECT(tk, " !?//\n", " !?//\n");
    EXPECT(tk, "foo/bar", "foo", "/bar");
    EXPECT(tk, "foo///bar", "foo", "///", "bar");
    EXPECT(tk, " !!\xCC\x81", " !!\xCC\x81");
    EXPECT(tn, "a1234b", "a", "1", "234", "b");

    // Whitespace
    EXPECT(tk, "   Hello", "  ", " Hello");
    EXPECT(tk, "  \n\n  ", "  \n\n", "  ");
    EXPECT(tk, "   ", "   ");

    // Invalid UTF-8 bytes become U+FFFD (EF BF BD) before splitting
    EXPECT_CLEAN(tk, "\xFF" "abc", "\xEF\xBF\xBD" "abc", "\xEF\xBF\xBD" "abc");
    EXPECT_CLEAN(tn, "\x80", "\xEF\xBF\xBD", "\xEF\xBF\xBD");

    // Empty input emits nothing
    cap c = {0};
    tk->split("", 0, on_word, &c);
    tn->split("", 0, on_word, &c);
    assert(c.n == 0);
    cap_free(&c);

    puts("tok_tekken_unit: PASS");
    return 0;
}
