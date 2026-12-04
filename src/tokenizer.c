// GPT-2 style byte-level BPE. The pre-tokenizer that cuts text into words is chosen from the GGUF (src/pretok.h).
#define _GNU_SOURCE
#include "tokenizer.h"
#include "arch.h"
#include "pretok.h"
#include "util.h"

#include <stdint.h>
#include <string.h>

enum { TOK_NORMAL = 1, TOK_CONTROL = 3, TOK_USER_DEFINED = 4 };

typedef struct {
    const char *s;
    uint32_t len;
    int32_t value;
} entry;

typedef struct {
    entry *slots;
    uint64_t mask;
} table;

struct tokenizer {
    int n_tokens;
    const char **strs;
    uint32_t *lens;
    const int32_t *types;
    table tokens, merges;
    int *specials;
    int n_specials;
    uint8_t *render; // control tokens that decode to their text (the profile's render_tokens), or NULL

    const pretok_desc *pre;
    int eos;
    int stop[TOKENIZER_MAX_STOP], n_stop;
    uint8_t byte_to_cp[256][3];
    uint8_t byte_to_cp_len[256];
    int16_t cp_to_byte[512];
};

static uint64_t hash_bytes(const char *s, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 0x100000001b3ull;
    return h;
}

static void table_init(table *t, uint64_t n) {
    uint64_t cap = 16;
    while (cap < n * 2) cap <<= 1;
    t->slots = xcalloc(cap, sizeof *t->slots);
    t->mask = cap - 1;
}

static void table_put(table *t, const char *s, uint32_t len, int32_t value) {
    uint64_t i = hash_bytes(s, len) & t->mask;
    while (t->slots[i].s) {
        // The first definition wins, as with duplicate merges in the reference.
        if (t->slots[i].len == len && memcmp(t->slots[i].s, s, len) == 0) return;
        i = (i + 1) & t->mask;
    }
    t->slots[i] = (entry){s, len, value};
}

static int32_t table_get(const table *t, const char *s, size_t len) {
    uint64_t i = hash_bytes(s, len) & t->mask;
    while (t->slots[i].s) {
        if (t->slots[i].len == len && memcmp(t->slots[i].s, s, len) == 0) return t->slots[i].value;
        i = (i + 1) & t->mask;
    }
    return -1;
}

static void init_byte_map(tokenizer *t) {
    for (int i = 0; i < 512; i++) t->cp_to_byte[i] = -1;
    int extra = 0;
    for (int b = 0; b < 256; b++) {
        int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        int cp = printable ? b : 256 + extra++;
        t->cp_to_byte[cp] = (int16_t)b;
        if (cp < 0x80) {
            t->byte_to_cp[b][0] = (uint8_t)cp;
            t->byte_to_cp_len[b] = 1;
        } else {
            t->byte_to_cp[b][0] = (uint8_t)(0xC0 | (cp >> 6));
            t->byte_to_cp[b][1] = (uint8_t)(0x80 | (cp & 0x3F));
            t->byte_to_cp_len[b] = 2;
        }
    }
}

static int cmp_special_len(const void *a, const void *b, void *arg) {
    const tokenizer *t = arg;
    int ia = *(const int *)a, ib = *(const int *)b;
    return (t->lens[ib] > t->lens[ia]) - (t->lens[ib] < t->lens[ia]);
}

tokenizer *tokenizer_create(const gguf *g) {
    // The pre-tokenizer first: an unknown one is refused before the vocabulary is read. The architecture is only needed for the default
    // when the key is missing, so a model of an unregistered architecture that names its pre-tokenizer still gets one here (model_load refuses it).
    char err[256];
    const arch_desc *arch = arch_from_gguf(g, err, sizeof err);
    const pretok_desc *pre = pretok_select(g, arch, err, sizeof err);
    if (!pre) die("%s", err);

    const gguf_kv *toks = gguf_find_kv(g, "tokenizer.ggml.tokens");
    const gguf_kv *types = gguf_find_kv(g, "tokenizer.ggml.token_type");
    const gguf_kv *merges = gguf_find_kv(g, "tokenizer.ggml.merges");
    if (!toks || !types || !merges) die("model has no gpt2 tokenizer");

    tokenizer *t = xcalloc(1, sizeof *t);
    t->pre = pre;
    t->n_tokens = (int)toks->n;
    t->strs = xcalloc(toks->n, sizeof *t->strs);
    t->lens = xcalloc(toks->n, sizeof *t->lens);
    t->types = (const int32_t *)types->data;
    table_init(&t->tokens, toks->n);

    const uint8_t **ptr = xcalloc(toks->n, sizeof *ptr);
    gguf_string_array(toks, ptr);
    for (int i = 0; i < t->n_tokens; i++) {
        uint64_t len;
        memcpy(&len, ptr[i], 8);
        t->strs[i] = (const char *)ptr[i] + 8;
        t->lens[i] = (uint32_t)len;
        table_put(&t->tokens, t->strs[i], t->lens[i], i);
    }
    free(ptr);

    table_init(&t->merges, merges->n);
    const uint8_t **mptr = xcalloc(merges->n, sizeof *mptr);
    gguf_string_array(merges, mptr);
    for (uint64_t i = 0; i < merges->n; i++) {
        uint64_t len;
        memcpy(&len, mptr[i], 8);
        table_put(&t->merges, (const char *)mptr[i] + 8, (uint32_t)len, (int32_t)i);
    }
    free(mptr);

    t->specials = xcalloc((size_t)t->n_tokens, sizeof(int));
    for (int i = 0; i < t->n_tokens; i++)
        if (t->types[i] == TOK_CONTROL || t->types[i] == TOK_USER_DEFINED) t->specials[t->n_specials++] = i;
    qsort_r(t->specials, (size_t)t->n_specials, sizeof(int), cmp_special_len, t);

    t->eos = (int)gguf_u32(g, "tokenizer.ggml.eos_token_id");

    init_byte_map(t);
    return t;
}

void tokenizer_free(tokenizer *t) {
    free(t->strs);
    free(t->lens);
    free(t->tokens.slots);
    free(t->merges.slots);
    free(t->specials);
    free(t->render);
    free(t);
}

int tokenizer_n_vocab(const tokenizer *t) { return t->n_tokens; }
int tokenizer_is_control(const tokenizer *t, int token) { return token >= 0 && token < t->n_tokens && t->types[token] == TOK_CONTROL; }

int tokenizer_is_normal(const tokenizer *t, int token) { return token >= 0 && token < t->n_tokens && t->types[token] == TOK_NORMAL; }

int tokenizer_lookup(const tokenizer *t, const char *text) { return table_get(&t->tokens, text, strlen(text)); }

void tokenizer_add_render(tokenizer *t, const char *name) {
    const int id = tokenizer_lookup(t, name);
    if (id < 0) die("render token '%s' (from the model profile) is not in the vocabulary", name);
    if (t->types[id] != TOK_CONTROL) return; // a user-defined token already decodes to its text, a normal one is not a tag
    if (!t->render) t->render = xcalloc((size_t)t->n_tokens, 1);
    t->render[id] = 1;
}

void tokenizer_add_render_list(tokenizer *t, const char *names) {
    if (!names) return;
    char *copy = xstrdup(names);
    for (char *save, *tok = strtok_r(copy, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        while (*tok == ' ') tok++;
        for (char *e = tok + strlen(tok); e > tok && e[-1] == ' ';) *--e = 0;
        if (*tok) tokenizer_add_render(t, tok);
    }
    free(copy);
}

void tokenizer_add_stop(tokenizer *t, const char *name) {
    const int id = tokenizer_lookup(t, name);
    if (id < 0) die("stop token '%s' (from the model profile) is not in the vocabulary", name);
    if (t->n_stop == TOKENIZER_MAX_STOP) die("more than %d stop tokens", TOKENIZER_MAX_STOP);
    t->stop[t->n_stop++] = id;
}

int tokenizer_is_eog(const tokenizer *t, int token) {
    if (token == t->eos) return 1;
    for (int i = 0; i < t->n_stop; i++) if (token == t->stop[i]) return 1;
    return 0;
}

typedef struct {
    int *data;
    int n, cap;
} int_vec;

static void vec_push(int_vec *v, int x) {
    if (v->n == v->cap) {
        v->cap = v->cap ? v->cap * 2 : 256;
        int *p = realloc(v->data, (size_t)v->cap * sizeof(int));
        if (!p) die("out of memory");
        v->data = p;
    }
    v->data[v->n++] = x;
}

// One BPE word. sym holds byte ranges in enc. Merging is O(m^2), and words are short.
static void bpe_word(const tokenizer *t, const char *word, size_t len, int_vec *out, char *enc, uint32_t *sym, char *keybuf) {
    size_t elen = 0;
    int nsym = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t b = (uint8_t)word[i];
        sym[nsym++] = (uint32_t)elen;
        memcpy(enc + elen, t->byte_to_cp[b], t->byte_to_cp_len[b]);
        elen += t->byte_to_cp_len[b];
    }
    sym[nsym] = (uint32_t)elen;

    // ignore_merges (qwen4): a word that is a vocabulary entry is that token, whatever the merges would make of it.
    if (t->pre->ignore_merges) {
        const int whole = table_get(&t->tokens, enc, elen);
        if (whole >= 0) {
            vec_push(out, whole);
            return;
        }
    }

    for (;;) {
        int best = -1;
        int32_t best_rank = INT32_MAX;
        for (int i = 0; i + 1 < nsym; i++) {
            uint32_t a0 = sym[i], a1 = sym[i + 1], b1 = sym[i + 2];
            size_t la = a1 - a0, lb = b1 - a1;
            memcpy(keybuf, enc + a0, la);
            keybuf[la] = ' ';
            memcpy(keybuf + la + 1, enc + a1, lb);
            int32_t r = table_get(&t->merges, keybuf, la + 1 + lb);
            if (r >= 0 && r < best_rank) { best_rank = r; best = i; }
        }
        if (best < 0) break;
        memmove(&sym[best + 1], &sym[best + 2], (size_t)(nsym - best - 1) * sizeof(uint32_t));
        nsym--;
    }

    for (int i = 0; i < nsym; i++) {
        int id = table_get(&t->tokens, enc + sym[i], sym[i + 1] - sym[i]);
        if (id >= 0) {
            vec_push(out, id);
            continue;
        }
        // Unknown merged piece: emit each byte token.
        for (uint32_t p = sym[i]; p < sym[i + 1];) {
            size_t adv;
            pretok_utf8_next(enc + p, sym[i + 1] - p, &adv);
            id = table_get(&t->tokens, enc + p, adv);
            if (id >= 0) vec_push(out, id);
            p += (uint32_t)adv;
        }
    }
}

typedef struct {
    const tokenizer *t;
    int_vec *out;
    char *enc, *keybuf;
    uint32_t *sym;
} word_ctx;

static void emit_word(void *ud, const char *word, size_t len) {
    word_ctx *w = ud;
    bpe_word(w->t, word, len, w->out, w->enc, w->sym, w->keybuf);
}

static void encode_fragment(const tokenizer *t, const char *text, size_t len, int_vec *out) {
    if (len == 0) return;
    // A pre-tokenizer may make its words longer than the text (qwen4: an invalid byte becomes the three bytes of U+FFFD), so room for three times the bytes.
    word_ctx w = {.t = t, .out = out};
    w.enc = xmalloc(len * 6 + 8);
    w.sym = xmalloc((len * 3 + 2) * sizeof(uint32_t));
    w.keybuf = xmalloc(len * 6 + 8);
    t->pre->split(text, len, emit_word, &w);
    free(w.enc);
    free(w.sym);
    free(w.keybuf);
}

int *tokenizer_encode(const tokenizer *t, const char *text, size_t len, int *n) {
    int_vec out = {0};
    size_t start = 0, i = 0;
    while (i < len) {
        int matched = -1;
        for (int k = 0; k < t->n_specials; k++) {
            int id = t->specials[k];
            uint32_t l = t->lens[id];
            if (l > 0 && l <= len - i && text[i] == t->strs[id][0] && memcmp(text + i, t->strs[id], l) == 0) {
                matched = id;
                break;
            }
        }
        if (matched < 0) {
            i++;
            continue;
        }
        encode_fragment(t, text + start, i - start, &out);
        vec_push(&out, matched);
        i += t->lens[matched];
        start = i;
    }
    encode_fragment(t, text + start, len - start, &out);
    *n = out.n;
    return out.data;
}

size_t tokenizer_decode(const tokenizer *t, int token, char *out, size_t cap) {
    if (token < 0 || token >= t->n_tokens) return 0;
    const int rendered = t->types[token] == TOK_USER_DEFINED || (t->render && t->render[token]);
    if (t->types[token] == TOK_CONTROL && !rendered) return 0;
    const char *s = t->strs[token];
    uint32_t n = t->lens[token];
    if (rendered) {
        size_t c = n < cap ? n : cap;
        memcpy(out, s, c);
        return c;
    }
    size_t w = 0;
    for (uint32_t p = 0; p < n && w < cap;) {
        size_t adv;
        uint32_t cp = pretok_utf8_next(s + p, n - p, &adv);
        p += (uint32_t)adv;
        if (cp < 512 && t->cp_to_byte[cp] >= 0) out[w++] = (char)t->cp_to_byte[cp];
    }
    return w;
}
