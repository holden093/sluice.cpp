// The Qwen4 tokenizer (Q4.3).
// test_tok_q4                           no model: the qwen4 splitter (invalid UTF-8) and the registry
// test_tok_q4 MODEL.gguf DATA Q4DIR     the vocabulary of MODEL alone (no weights; part 1 of the Qwen4 file is enough):
//   1. identity: each text of the shared set (DATA = tests/data) and of Q4DIR gives exactly the ids recorded from reference/llama.cpp-qwen4
//      (Q4DIR/<name>.ids; tools: docs/dev/model.md "Recording the Qwen4 ids"), id for id;
//   2. the vocabulary self-test: the text of every token tokenizes back to that token's id, except the tokens listed in Q4DIR/vocab_ref.txt,
//      which the reference itself does not give back (the reference's own ids are listed there and compared too);
//   3. control tokens: decode hides them until tokenizer_add_render names them (the six tags of Q4DIR/render_tokens.txt), then they decode to their text.
#define _GNU_SOURCE
#include "gguf.h"
#include "pretok.h"
#include "tokenizer.h"
#include "util.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char words[64][64];
    size_t lens[64];
    int n;
} words;

static void collect(void *ud, const char *w, size_t len) {
    words *c = ud;
    assert(c->n < 64 && len < 64);
    memcpy(c->words[c->n], w, len);
    c->words[c->n][len] = 0;
    c->lens[c->n++] = len;
}

// The words qwen4 cuts from the bytes s (n bytes), as one string with '|' between them.
static const char *cut(const pretok_desc *d, const char *s, size_t n, char *out) {
    words c = {0};
    d->split(s, n, collect, &c);
    out[0] = 0;
    size_t w = 0;
    for (int i = 0; i < c.n; i++) {
        if (i) out[w++] = '|';
        memcpy(out + w, c.words[i], c.lens[i]);
        w += c.lens[i];
    }
    out[w] = 0;
    return out;
}

static int fails;
#define CUT(d, lit, want)                                                                      \
    do {                                                                                       \
        char o[256];                                                                           \
        const char *got = cut(d, lit, sizeof(lit) - 1, o);                                     \
        if (strcmp(got, want)) {                                                               \
            fprintf(stderr, "split of %s: got '%s', want '%s'\n", #lit, got, want);            \
            fails++;                                                                           \
        }                                                                                      \
    } while (0)

static void unit(void) {
    assert(pretok_find("qwen4") == &pretok_qwen4 && pretok_qwen4.ignore_merges == 1 && pretok_qwen35.ignore_merges == 0);
    const pretok_desc *q4 = &pretok_qwen4, *q35 = &pretok_qwen35;
    // Valid text is cut as qwen35 cuts it.
    CUT(q4, "Hello, world 123!", "Hello|,| world| |1|2|3|!");
    CUT(q4, "caf\xc3\xa9 \xe2\x82\xac", "caf\xc3\xa9| \xe2\x82\xac");
    CUT(q4, "\xf0\x9f\x98\x80x", "\xf0\x9f\x98\x80x"); // a symbol joins the letters after it
    // Every undecodable byte becomes U+FFFD (EF BF BD), one for each byte: a lone continuation byte, FF FE, a lead byte at the end or before a letter,
    // an overlong C0 80, a 3-byte lead with one continuation byte, a 4-byte sequence above U+10FFFF (F4 90 80 80) and F8.
    CUT(q4, "a\xff" "b", "a|\xef\xbf\xbd" "b"); // U+FFFD is a symbol: it joins the letters after it
    CUT(q4, "\xff\xfe", "\xef\xbf\xbd\xef\xbf\xbd");
    CUT(q4, "ab\xc3", "ab|\xef\xbf\xbd");
    CUT(q4, "\xc3z", "\xef\xbf\xbd" "z");
    CUT(q4, "\xc0\x80", "\xef\xbf\xbd\xef\xbf\xbd");
    CUT(q4, "\xe2\x82", "\xef\xbf\xbd\xef\xbf\xbd");
    CUT(q4, "\xf4\x90\x80\x80", "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd");
    CUT(q4, "\xf8", "\xef\xbf\xbd");
    // A surrogate (ED A0 80) is accepted by the reference's decoder and so by this one.
    CUT(q4, "\xed\xa0\x80", "\xed\xa0\x80");
    // The qwen35 splitter keeps the byte: the difference this pre-tokenizer exists for.
    char o[256];
    assert(strcmp(cut(q35, "\xff\xfe", 2, o), "\xff\xfe") == 0);
    assert(fails == 0);
    puts("tok_q4 unit: PASS");
}

static char *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) die_errno("open %s", path);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = xmalloc((size_t)n + 1);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) die("read %s", path);
    b[n] = 0;
    fclose(f);
    *len = (size_t)n;
    return b;
}

// (text relative to DATA, ids relative to Q4DIR); the texts of the Qwen3.6 set with the ids the Qwen4 reference gives, and the Qwen4 identity text.
static const char *const SET[][2] = {
    {"tok_corpus.txt", "tok_corpus.ids"},
    {"verify_prompt.txt", "verify_prompt.ids"},
    {"tok_extra.txt", "tok_extra.ids"},
    {"tok_rules.txt", "tok_rules.ids"},
    {"bench/agent.txt", "agent.ids"},
    {"bench/agent2.txt", "agent2.ids"},
    {"bench/code.txt", "code.ids"},
    {"bench/long.txt", "long.ids"},
    {"bench/natural.txt", "natural.ids"},
    {"bench/prose.txt", "prose.ids"},
};

static int parse_ids(const char *text, int *out, int cap) {
    int k = 0;
    const char *c = text;
    while (*c) {
        char *end;
        long v = strtol(c, &end, 10);
        if (end == c) break;
        if (k < cap) out[k] = (int)v;
        k++;
        c = end;
        while (*c == '\n' || *c == ' ' || *c == ',') c++;
    }
    return k;
}

static int check_text(const tokenizer *tk, const char *label, const char *text, size_t tlen, const char *ids_text) {
    int n;
    int *ids = tokenizer_encode(tk, text, tlen, &n);
    int cap = (int)strlen(ids_text) / 2 + 8;
    int *want = xmalloc((size_t)cap * sizeof(int));
    const int nw = parse_ids(ids_text, want, cap);
    int bad = 0;
    if (nw != n) {
        fprintf(stderr, "%s: %d ids, expected %d\n", label, n, nw);
        bad = 1;
    }
    for (int i = 0; !bad && i < n; i++)
        if (ids[i] != want[i]) {
            fprintf(stderr, "%s: id %d is %d, expected %d\n", label, i, ids[i], want[i]);
            bad = 1;
        }
    printf("%s: %d ids%s\n", label, n, bad ? " FAIL" : "");
    free(ids);
    free(want);
    return bad;
}

static void identity(const tokenizer *tk, const char *data, const char *q4) {
    int bad = 0;
    char p[1024];
    for (size_t i = 0; i < sizeof SET / sizeof SET[0] && !bad; i++) {
        size_t tl, il;
        snprintf(p, sizeof p, "%s/%s", data, SET[i][0]);
        char *text = slurp(p, &tl);
        snprintf(p, sizeof p, "%s/%s", q4, SET[i][1]);
        char *ids = slurp(p, &il);
        bad = check_text(tk, SET[i][0], text, tl, ids);
        free(text);
        free(ids);
    }
    // The Qwen4 identity texts: plain text, code, mixed scripts, emoji, control-token strings and invalid UTF-8, one text file each.
    static const char *const Q4[] = {"q4_plain", "q4_code", "q4_scripts", "q4_emoji", "q4_control", "q4_invalid", "q4_chat"};
    for (size_t i = 0; i < sizeof Q4 / sizeof Q4[0] && !bad; i++) {
        size_t tl, il;
        snprintf(p, sizeof p, "%s/%s.txt", q4, Q4[i]);
        char *text = slurp(p, &tl);
        snprintf(p, sizeof p, "%s/%s.ids", q4, Q4[i]);
        char *ids = slurp(p, &il);
        bad = check_text(tk, Q4[i], text, tl, ids);
        free(text);
        free(ids);
    }
    if (bad) exit(1);
    puts("tokenizer qwen4 identity: PASS");
}

// Token text as the text a user would type: the bytes the token decodes to. Only tokens of type normal are part of the self-test (control tokens decode to nothing, the [PAD...] ones have no text).
static void selftest(tokenizer *tk, const char *q4) {
    char p[1024];
    snprintf(p, sizeof p, "%s/vocab_ref.txt", q4);
    size_t rl;
    char *ref = slurp(p, &rl);
    const int nv = tokenizer_n_vocab(tk);
    // vocab_ref.txt: "ID: ids..." per line for the tokens whose text the reference does not tokenize back to [ID].
    int *listed = xcalloc((size_t)nv, sizeof(int));
    int n_listed = 0, bad = 0;
    int *refids = xmalloc(4096 * sizeof(int));
    char piece[1024];
    for (const char *line = ref; *line;) {
        const char *nl = strchr(line, '\n');
        size_t ll = nl ? (size_t)(nl - line) : strlen(line);
        if (ll && line[0] != '#') {
            char *end;
            long id = strtol(line, &end, 10);
            assert(*end == ':' && id >= 0 && id < nv);
            listed[id] = 1;
            n_listed++;
            char ids_line[8192];
            snprintf(ids_line, sizeof ids_line, "%.*s", (int)(ll - (size_t)(end + 1 - line)), end + 1);
            const int nr = parse_ids(ids_line, refids, 4096);
            const size_t w = tokenizer_decode(tk, (int)id, piece, sizeof piece);
            int n;
            int *got = tokenizer_encode(tk, piece, w, &n);
            if (n != nr || memcmp(got, refids, (size_t)n * sizeof(int))) {
                if (bad++ < 20) fprintf(stderr, "token %ld: sluice gives %d ids (first %d), the reference %d (first %d)\n", id, n, n ? got[0] : -1, nr, nr ? refids[0] : -1);
            }
            free(got);
        }
        if (!nl) break;
        line = nl + 1;
    }
    int checked = 0;
    for (int id = 0; id < nv; id++) {
        if (listed[id] || !tokenizer_is_normal(tk, id)) continue;
        const size_t w = tokenizer_decode(tk, id, piece, sizeof piece);
        int n;
        int *got = tokenizer_encode(tk, piece, w, &n);
        checked++;
        if (n != 1 || got[0] != id) {
            if (bad++ < 20) fprintf(stderr, "token %d (%zu bytes) gives %d ids (first %d), expected [%d] and the reference agrees\n", id, w, n, n ? got[0] : -1, id);
        }
        free(got);
    }
    free(refids);
    free(listed);
    free(ref);
    printf("vocabulary self-test: %d tokens give their own id, %d are listed as not given back by the reference\n", checked, n_listed);
    if (bad) {
        printf("vocabulary self-test: %d differences FAIL\n", bad);
        exit(1);
    }
    puts("vocabulary self-test: PASS");
}

static void control_tokens(tokenizer *tk, const char *q4) {
    char p[1024];
    snprintf(p, sizeof p, "%s/render_tokens.txt", q4);
    size_t rl;
    char *list = slurp(p, &rl);
    for (size_t i = 0; i < rl; i++)
        if (list[i] == '\n') list[i] = ',';
    char piece[64];
    static const char *const tags[] = {"<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>"};
    for (size_t i = 0; i < 6; i++) {
        const int id = tokenizer_lookup(tk, tags[i]);
        assert(id >= 0 && tokenizer_is_control(tk, id));
        assert(tokenizer_decode(tk, id, piece, sizeof piece) == 0); // hidden until the profile says to render it
    }
    const int im_end = tokenizer_lookup(tk, "<|im_end|>");
    assert(im_end >= 0 && tokenizer_is_control(tk, im_end));
    tokenizer_add_render_list(tk, list);
    for (size_t i = 0; i < 6; i++) {
        const int id = tokenizer_lookup(tk, tags[i]);
        const size_t w = tokenizer_decode(tk, id, piece, sizeof piece);
        assert(w == strlen(tags[i]) && !memcmp(piece, tags[i], w));
        int n;
        int *ids = tokenizer_encode(tk, tags[i], strlen(tags[i]), &n);
        assert(n == 1 && ids[0] == id); // the ids are not changed by rendering
        free(ids);
    }
    assert(tokenizer_decode(tk, im_end, piece, sizeof piece) == 0); // a token that is not on the list stays hidden
    free(list);
    puts("control tokens: PASS");
}

int main(int argc, char **argv) {
    if (argc == 1) {
        unit();
        return 0;
    }
    if (argc != 4) {
        fprintf(stderr, "usage: test_tok_q4 [MODEL.gguf DATA_DIR Q4_DIR]\n");
        return 2;
    }
    gguf *g = gguf_open(argv[1]);
    tokenizer *tk = tokenizer_create(g);
    identity(tk, argv[2], argv[3]);
    selftest(tk, argv[3]);
    control_tokens(tk, argv[3]);
    tokenizer_free(tk);
    gguf_close(g);
    return 0;
}
