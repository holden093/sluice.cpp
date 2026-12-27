// Fuzzes the tokenizer (src/tokenizer.c) and the two pre-tokenizers (src/pretok*.c). The input is text.
//
// Vocabulary: loaded once, on the first input. Without SLUICE_FUZZ_VOCAB it is a small synthetic one built here, once for each
// architecture's pre-tokenizer (qwen35, qwen4): the 256 byte tokens, merges for common English pairs, and the special tokens of the
// chat templates. With SLUICE_FUZZ_VOCAB=FILE it is the tokenizer of that GGUF (a header-only file made by the script that
// docs/dev/fuzzing.md names). Checks per input:
//   - tokenizer_encode returns ids in range;
//   - for valid UTF-8, decoding the ids and joining the pieces gives the input back (the control tokens are made visible first,
//     because decode hides them by default);
//   - each pre-tokenizer alone cuts the text into non-empty words that cover it in order, without a gap or an overlap (qwen4: the
//     text with each invalid byte turned into U+FFFD, EF BF BD).
// Not covered: tokenizer_add_stop and the profile-driven tokenizer_add_render_list (they take names from a profile).
#include "arch.h"
#include "gguf.h"
#include "pretok.h"
#include "tokenizer.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "support.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

// ---- a growing buffer and a GGUF writer (the file layout of docs: magic, version 3, counts, key-value pairs) ----

typedef struct { uint8_t *p; size_t n, cap; } bytes;

static void put(bytes *b, const void *src, size_t n) {
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2 + 64;
        b->p = realloc(b->p, b->cap);
        if (!b->p) abort();
    }
    if (n) memcpy(b->p + b->n, src, n);
    b->n += n;
}
static void put_u32(bytes *b, uint32_t v) { put(b, &v, 4); }
static void put_u64(bytes *b, uint64_t v) { put(b, &v, 8); }
static void put_str(bytes *b, const char *s, size_t n) { put_u64(b, n); put(b, s, n); }
static void kv_string(bytes *b, const char *k, const char *v) { put_str(b, k, strlen(k)); put_u32(b, 8); put_str(b, v, strlen(v)); }
static void kv_u32(bytes *b, const char *k, uint32_t v) { put_str(b, k, strlen(k)); put_u32(b, 4); put_u32(b, v); }

// ---- the synthetic vocabulary ----

#define MAXV 1024
typedef struct {
    char *tok[MAXV];
    int type[MAXV];
    int n;
    char *merge[MAXV];
    int n_merge;
} vocab;

// GPT-2's byte to character map, written as UTF-8 (printable bytes stand for themselves, the others are U+0100 and up)
static int byte_chars(int b, char *out) {
    const int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    static int extra_of[256];
    static int ready;
    if (!ready) {
        int extra = 0;
        for (int i = 0; i < 256; i++) {
            const int p = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
            extra_of[i] = p ? -1 : extra++;
        }
        ready = 1;
    }
    const int cp = printable ? b : 256 + extra_of[b];
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    out[0] = (char)(0xC0 | (cp >> 6));
    out[1] = (char)(0x80 | (cp & 0x3F));
    return 2;
}

static int vocab_find(const vocab *v, const char *s) {
    for (int i = 0; i < v->n; i++)
        if (!strcmp(v->tok[i], s)) return i;
    return -1;
}
static int vocab_add(vocab *v, const char *s, int type) {
    const int at = vocab_find(v, s);
    if (at >= 0) return at;
    if (v->n == MAXV) abort();
    v->tok[v->n] = strdup(s);
    v->type[v->n] = type;
    return v->n++;
}
// the merges and tokens that build one word, one byte at a time
static void add_word(vocab *v, const char *w) {
    char cur[256] = "";
    for (size_t i = 0; w[i]; i++) {
        char c[3] = {0};
        byte_chars((uint8_t)w[i], c);
        if (!i) { strcpy(cur, c); continue; }
        char pair[600];
        snprintf(pair, sizeof pair, "%s %s", cur, c);
        int known = 0;
        for (int m = 0; m < v->n_merge; m++) known |= !strcmp(v->merge[m], pair);
        if (!known) {
            if (v->n_merge == MAXV) abort();
            v->merge[v->n_merge++] = strdup(pair);
        }
        strcat(cur, c);
        vocab_add(v, cur, 1);
    }
}

static const char *const words[] = {"the", " the", "and", " and", "ing", "tion", " of", " to", " in", "er", "on", "an", "re", "at", "en", "it", "is",
                                    "hello", " world", "def ", "int ", "return", "\n\n", "  ", "123", "'s", "'re", "你", "好"};
static const char *const specials[] = {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
                                       "<tool_response>", "</tool_response>"};

// An image of a GGUF file with only a tokenizer, as the models carry it.
static void synth_vocab(bytes *img, const char *arch, const char *pre, int control_think, char *render, size_t render_cap) {
    vocab v;
    memset(&v, 0, sizeof v);
    for (int b = 0; b < 256; b++) {
        char c[3] = {0};
        byte_chars(b, c);
        vocab_add(&v, c, 1);
    }
    for (size_t i = 0; i < sizeof words / sizeof *words; i++) add_word(&v, words[i]);
    render[0] = 0;
    for (size_t i = 0; i < sizeof specials / sizeof *specials; i++) {
        const int ctl = i < 3 || control_think;
        vocab_add(&v, specials[i], ctl ? 3 : 4);
        if (ctl) { strncat(render, specials[i], render_cap - strlen(render) - 1); strncat(render, "\n", render_cap - strlen(render) - 1); }
    }
    vocab_add(&v, "<|pad|>", 5); // an unused token
    put_u32(img, 0x46554747u);
    put_u32(img, 3);
    put_u64(img, 0);  // tensors
    put_u64(img, 9);  // keys
    kv_string(img, "general.architecture", arch);
    kv_string(img, "tokenizer.ggml.model", "gpt2");
    kv_string(img, "tokenizer.ggml.pre", pre);
    put_str(img, "tokenizer.ggml.tokens", 21); put_u32(img, 9); put_u32(img, 8); put_u64(img, (uint64_t)v.n);
    for (int i = 0; i < v.n; i++) put_str(img, v.tok[i], strlen(v.tok[i]));
    // The reader casts the token types to int32_t (src/tokenizer.c:142), so their bytes must start 4-aligned in the file image: a padding key
    // of 0 to 3 bytes puts them there. (A file that does not do this is finding 1 of docs/roadmap/epic-evidence/F1/a/.)
    {
        const size_t after_pad = 8 + 11 + 4 + 8;   // the padding key: name length and name, type, value length, then the value
        const size_t head = 8 + 25 + 4 + 4 + 8;    // the token_type key: name, array type, element type, count
        size_t pad = 0;
        while ((img->n + after_pad + pad + head) % 4) pad++;
        char fill[4] = "xxx";
        put_str(img, "general.pad", 11); put_u32(img, 8); put_str(img, fill, pad);
    }
    put_str(img, "tokenizer.ggml.token_type", 25); put_u32(img, 9); put_u32(img, 5); put_u64(img, (uint64_t)v.n);
    for (int i = 0; i < v.n; i++) put_u32(img, (uint32_t)v.type[i]);
    put_str(img, "tokenizer.ggml.merges", 21); put_u32(img, 9); put_u32(img, 8); put_u64(img, (uint64_t)v.n_merge);
    for (int i = 0; i < v.n_merge; i++) put_str(img, v.merge[i], strlen(v.merge[i]));
    kv_u32(img, "tokenizer.ggml.eos_token_id", (uint32_t)vocab_find(&v, "<|im_end|>"));
    kv_u32(img, "general.alignment", 32);
    for (int i = 0; i < v.n; i++) free(v.tok[i]);
    for (int i = 0; i < v.n_merge; i++) free(v.merge[i]);
}

// ---- the loaded vocabularies ----

typedef struct {
    gguf *g;
    tokenizer *t;
    int max_len; // the longest token, in bytes
} loaded;

static loaded vocabs[2];
static int n_vocabs, ready;

static void open_tokenizer(const char *path, const char *render_names, loaded *out) {
    out->g = gguf_open(path);
    out->t = tokenizer_create(out->g);
    // decode hides the control tokens: make them visible, so that the round trip holds for text that holds their names
    char *copy = strdup(render_names);
    for (char *save, *line = strtok_r(copy, "\n", &save); line; line = strtok_r(NULL, "\n", &save))
        if (*line) tokenizer_add_render(out->t, line);
    free(copy);
    out->max_len = 8;
    char buf[1 << 16];
    for (int i = 0; i < tokenizer_n_vocab(out->t); i++) {
        const size_t n = tokenizer_decode(out->t, i, buf, sizeof buf);
        if ((int)n > out->max_len) out->max_len = (int)n;
    }
}

// the names of the control tokens of a model file, one per line (for tokenizer_add_render)
static char *control_names(const gguf *g) {
    const gguf_kv *toks = gguf_find_kv(g, "tokenizer.ggml.tokens"), *types = gguf_find_kv(g, "tokenizer.ggml.token_type");
    if (!toks || !types) return strdup("");
    const uint8_t **p = malloc((toks->n + 1) * sizeof *p);
    gguf_string_array(toks, p);
    const int32_t *ty = (const int32_t *)types->data;
    size_t cap = 1;
    for (uint64_t i = 0; i < toks->n; i++) { uint64_t n; memcpy(&n, p[i], 8); cap += n + 1; }
    char *out = calloc(cap, 1), *w = out;
    for (uint64_t i = 0; i < toks->n; i++) {
        uint64_t n;
        memcpy(&n, p[i], 8);
        if (ty[i] != 3 || !n || memchr(p[i] + 8, '\n', n)) continue;
        memcpy(w, p[i] + 8, n);
        w += n;
        *w++ = '\n';
    }
    free(p);
    return out;
}

static void init(void) {
    const char *real = getenv("SLUICE_FUZZ_VOCAB");
    if (real && *real) {
        loaded *l = &vocabs[n_vocabs++];
        gguf *probe = gguf_open(real);
        char *names = control_names(probe);
        gguf_close(probe);
        open_tokenizer(real, names, l);
        free(names);
    } else {
        static const struct { const char *arch, *pre; int control_think; } kinds[2] = {{"qwen35moe", "qwen35", 0}, {"qwen4exp", "qwen4", 1}};
        for (int k = 0; k < 2; k++) {
            bytes img = {0};
            char render[512];
            synth_vocab(&img, kinds[k].arch, kinds[k].pre, kinds[k].control_think, render, sizeof render);
            char path[64];
            const int fd = fz_memfd(img.p, img.n, path, sizeof path);
            if (fd < 0) fz_fail("cannot make a memory file");
            open_tokenizer(path, render, &vocabs[n_vocabs++]);
            close(fd);
            free(img.p);
        }
    }
    ready = 1;
}

// ---- the checks ----

static void round_trip(const loaded *l, const char *text, size_t size) {
    int n = 0;
    int *ids = tokenizer_encode(l->t, text, size, &n);
    const int nv = tokenizer_n_vocab(l->t);
    if (n < 0) fz_fail("encode returned a negative count");
    fz_reach("encoded");
    for (int i = 0; i < n; i++)
        if (tokenizer_is_control(l->t, ids[i])) {
            fz_reach("special-token-encoded");
            break;
        }
    for (int i = 0; i < n; i++)
        if (ids[i] < 0 || ids[i] >= nv) fz_fail("encode returned an id out of range");
    if (fz_utf8_valid((const uint8_t *)text, size)) {
        const size_t cap = (size_t)l->max_len + 8;
        char *piece = malloc(cap), *joined = malloc(size + cap + 1);
        size_t w = 0;
        if (!piece || !joined) abort();
        for (int i = 0; i < n; i++) {
            const size_t k = tokenizer_decode(l->t, ids[i], piece, cap);
            if (w + k > size) { w = size + 1; break; }
            memcpy(joined + w, piece, k);
            w += k;
        }
        if (w != size || (size && memcmp(joined, text, size))) fz_fail("decoding the ids did not give the text back (valid UTF-8)");
        fz_reach("round-trip-compared");
        free(piece);
        free(joined);
    }
    free(ids);
}

typedef struct {
    bytes out;
    int empty;
} cut;

static void on_word(void *ud, const char *w, size_t n) {
    cut *c = ud;
    if (!n) c->empty = 1;
    put(&c->out, w, n);
}

// what the qwen4 splitter is documented to do first: a byte that does not start a valid sequence becomes EF BF BD (src/pretok_qwen4.c, the head comment)
static size_t valid_run(const uint8_t *u, size_t n) {
    if (u[0] < 0x80) return 1;
    size_t k = (u[0] & 0xE0) == 0xC0 ? 2 : (u[0] & 0xF0) == 0xE0 ? 3 : (u[0] & 0xF8) == 0xF0 ? 4 : 0;
    if (!k || n < k) return 0;
    uint32_t cp = k == 2 ? (u[0] & 0x1Fu) : k == 3 ? (u[0] & 0x0Fu) : (u[0] & 0x07u);
    for (size_t j = 1; j < k; j++) {
        if ((u[j] & 0xC0) != 0x80) return 0;
        cp = (cp << 6) | (u[j] & 0x3Fu);
    }
    if ((k == 2 && cp < 0x80) || (k == 3 && cp < 0x800) || (k == 4 && (cp < 0x10000 || cp > 0x10FFFF))) return 0;
    return k;
}

static void split_cover(const pretok_desc *d, const char *text, size_t size) {
    cut c;
    memset(&c, 0, sizeof c);
    d->split(text, size, on_word, &c);
    bytes want = {0};
    if (!strcmp(d->name, "qwen4") || !strcmp(d->name, "tekken") || !strcmp(d->name, "tekken-num3")) {
        for (size_t i = 0; i < size;) {
            const size_t k = valid_run((const uint8_t *)text + i, size - i);
            if (!k) { put(&want, "\xEF\xBF\xBD", 3); i++; }
            else { put(&want, text + i, k); i += k; }
        }
    } else {
        put(&want, text, size);
    }
    if (c.empty) fz_fail("a pre-tokenizer gave an empty word");
    fz_reach("split-compared");
    if (c.out.n != want.n || (want.n && memcmp(c.out.p, want.p, want.n))) fz_fail("the words of a pre-tokenizer do not cover the text in order");
    free(c.out.p);
    free(want.p);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    fz_input();
    if (!ready) {
        init();
        fz_expect("encoded", 10000);
        fz_expect("round-trip-compared", 3755);
        fz_expect("split-compared", 10000);
        fz_expect("special-token-encoded", 3724);
    }
    char *text = fz_exact(data, size);
    for (int i = 0; i < n_vocabs; i++) round_trip(&vocabs[i], text, size);
    split_cover(pretok_find("qwen35"), text, size);
    split_cover(pretok_find("qwen4"), text, size);
    split_cover(pretok_find("tekken"), text, size);
    split_cover(pretok_find("tekken-num3"), text, size);
    free(text);
    return 0;
}
