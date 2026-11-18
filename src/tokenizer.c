// GPT-2 style BPE with the qwen35 pre-tokenizer rules from llama.cpp's unicode.cpp.
#define _GNU_SOURCE
#include "tokenizer.h"
#include "tables.h"
#include "util.h"

#include <stdint.h>
#include <string.h>

enum { TOK_CONTROL = 3, TOK_USER_DEFINED = 4 };
enum { UF_WHITESPACE = 0x100 };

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
    const gguf_kv *toks = gguf_find_kv(g, "tokenizer.ggml.tokens");
    const gguf_kv *types = gguf_find_kv(g, "tokenizer.ggml.token_type");
    const gguf_kv *merges = gguf_find_kv(g, "tokenizer.ggml.merges");
    if (!toks || !types || !merges) die("model has no gpt2 tokenizer");

    tokenizer *t = xcalloc(1, sizeof *t);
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
    free(t);
}

int tokenizer_lookup(const tokenizer *t, const char *text) { return table_get(&t->tokens, text, strlen(text)); }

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

static uint32_t cpt_flags(uint32_t cp) {
    int lo = 0, hi = unicode_n_ranges - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (unicode_ranges[mid].start <= cp) lo = mid;
        else hi = mid - 1;
    }
    uint32_t f = unicode_ranges[lo].flags;
    int a = 0, b = unicode_n_whitespace - 1;
    while (a <= b) {
        int mid = (a + b) / 2;
        if (unicode_whitespace[mid] == cp) { f |= UF_WHITESPACE; break; }
        if (unicode_whitespace[mid] < cp) a = mid + 1;
        else b = mid - 1;
    }
    return f;
}

static uint32_t cpt_lower(uint32_t cp) {
    int a = 0, b = unicode_n_lower - 1;
    while (a <= b) {
        int mid = (a + b) / 2;
        if (unicode_lower[mid].from == cp) return unicode_lower[mid].to;
        if (unicode_lower[mid].from < cp) a = mid + 1;
        else b = mid - 1;
    }
    return cp;
}

static uint32_t utf8_next(const char *s, size_t n, size_t *adv) {
    const uint8_t *u = (const uint8_t *)s;
    if (u[0] < 0x80) { *adv = 1; return u[0]; }
    if ((u[0] & 0xE0) == 0xC0 && n >= 2) { *adv = 2; return ((u[0] & 0x1Fu) << 6) | (u[1] & 0x3Fu); }
    if ((u[0] & 0xF0) == 0xE0 && n >= 3) { *adv = 3; return ((u[0] & 0x0Fu) << 12) | ((u[1] & 0x3Fu) << 6) | (u[2] & 0x3Fu); }
    if ((u[0] & 0xF8) == 0xF0 && n >= 4) {
        *adv = 4;
        return ((u[0] & 0x07u) << 18) | ((u[1] & 0x3Fu) << 12) | ((u[2] & 0x3Fu) << 6) | (u[3] & 0x3Fu);
    }
    *adv = 1; // invalid UTF-8: keep the byte, classify it as U+FFFD
    return 0xFFFD;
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
            utf8_next(enc + p, sym[i + 1] - p, &adv);
            id = table_get(&t->tokens, enc + p, adv);
            if (id >= 0) vec_push(out, id);
            p += (uint32_t)adv;
        }
    }
}

typedef struct {
    const tokenizer *t;
    const char *text;
    size_t len;
    uint32_t *cps;
    uint32_t *flags;
    size_t *bytes; // byte offset of each code point
    int n;
    int_vec *out;
    char *enc;
    uint32_t *sym;
    char *keybuf;
} splitter;

static inline uint32_t get_flags(const splitter *s, int pos) { return pos < s->n ? s->flags[pos] : 0; }
static inline uint32_t get_cpt(const splitter *s, int pos) { return pos < s->n ? s->cps[pos] : 0xFFFFFFFFu; }

static void emit(splitter *s, int start, int end) {
    if (end <= start) return;
    bpe_word(s->t, s->text + s->bytes[start], s->bytes[end] - s->bytes[start], s->out, s->enc, s->sym, s->keybuf);
}

// The qwen35 regex as hand-written rules, mirroring unicode_regex_split_custom_qwen35.
static void split_fragment(splitter *s) {
    const uint32_t L = UFLAG_LETTER, M = UFLAG_ACCENT, N = UFLAG_NUMBER, W = UF_WHITESPACE;
    int pos = 0;
    while (pos < s->n) {
        const uint32_t cpt = get_cpt(s, pos);
        const uint32_t fl = get_flags(s, pos);

        if (cpt == '\'' && pos + 1 < s->n) {
            uint32_t c1 = cpt_lower(get_cpt(s, pos + 1));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                emit(s, pos, pos + 2);
                pos += 2;
                continue;
            }
            if (pos + 2 < s->n) {
                uint32_t c2 = cpt_lower(get_cpt(s, pos + 2));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    emit(s, pos, pos + 3);
                    pos += 3;
                    continue;
                }
            }
        }

        if (!(cpt == '\r' || cpt == '\n' || (fl & N))) {
            if ((fl & (L | M)) || (get_flags(s, pos + 1) & (L | M))) {
                int e = pos + 1;
                while (get_flags(s, e) & (L | M)) e++;
                emit(s, pos, e);
                pos = e;
                continue;
            }
        }

        if (fl & N) {
            emit(s, pos, pos + 1);
            pos++;
            continue;
        }

        uint32_t f2 = cpt == ' ' ? get_flags(s, pos + 1) : fl;
        if (!(f2 & (W | L | M | N)) && fl) {
            int e = pos + (cpt == ' ');
            while (!(f2 & (W | L | M | N)) && f2) f2 = get_flags(s, ++e);
            uint32_t c2 = get_cpt(s, e);
            while (c2 == '\r' || c2 == '\n') c2 = get_cpt(s, ++e);
            emit(s, pos, e);
            pos = e;
            continue;
        }

        int nw = 0, last_nl = 0;
        while (get_flags(s, pos + nw) & W) {
            uint32_t c2 = get_cpt(s, pos + nw);
            if (c2 == '\r' || c2 == '\n') last_nl = pos + nw + 1;
            nw++;
        }
        if (last_nl > 0) {
            emit(s, pos, last_nl);
            pos = last_nl;
            continue;
        }
        if (nw > 1 && get_cpt(s, pos + nw) != 0xFFFFFFFFu) {
            emit(s, pos, pos + nw - 1);
            pos += nw - 1;
            continue;
        }
        if (nw > 0) {
            emit(s, pos, pos + nw);
            pos += nw;
            continue;
        }

        emit(s, pos, pos + 1);
        pos++;
    }
}

static void encode_fragment(const tokenizer *t, const char *text, size_t len, int_vec *out) {
    if (len == 0) return;
    splitter s = {.t = t, .text = text, .len = len, .out = out};
    s.cps = xmalloc((len + 1) * sizeof(uint32_t));
    s.flags = xmalloc((len + 1) * sizeof(uint32_t));
    s.bytes = xmalloc((len + 1) * sizeof(size_t));
    size_t off = 0;
    while (off < len) {
        size_t adv;
        uint32_t cp = utf8_next(text + off, len - off, &adv);
        s.cps[s.n] = cp;
        s.flags[s.n] = cpt_flags(cp);
        s.bytes[s.n] = off;
        s.n++;
        off += adv;
    }
    s.bytes[s.n] = off;
    s.enc = xmalloc(len * 2 + 8);
    s.sym = xmalloc((len + 2) * sizeof(uint32_t));
    s.keybuf = xmalloc(len * 2 + 8);
    split_fragment(&s);
    free(s.cps);
    free(s.flags);
    free(s.bytes);
    free(s.enc);
    free(s.sym);
    free(s.keybuf);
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
    if (token < 0 || token >= t->n_tokens || t->types[token] == TOK_CONTROL) return 0;
    const char *s = t->strs[token];
    uint32_t n = t->lens[token];
    if (t->types[token] == TOK_USER_DEFINED) {
        size_t c = n < cap ? n : cap;
        memcpy(out, s, c);
        return c;
    }
    size_t w = 0;
    for (uint32_t p = 0; p < n && w < cap;) {
        size_t adv;
        uint32_t cp = utf8_next(s + p, n - p, &adv);
        p += (uint32_t)adv;
        if (cp < 512 && t->cp_to_byte[cp] >= 0) out[w++] = (char)t->cp_to_byte[cp];
    }
    return w;
}
