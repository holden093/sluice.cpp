// Tekken and tekken-num3 pre-tokenizers (tokenizer.ggml.pre = "tekken" or "tekken-num3"):
// Mistral's o200k-derived splitting rules from llama.cpp (LLAMA_VOCAB_PRE_TYPE_TEKKEN and
// LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3). Both apply strict UTF-8 cleaning to U+FFFD first and set
// ignore_merges = 1, matching llama.cpp.
//
// Original regex (tekken):
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
// | \p{N}                                      (tekken-num3: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2})
// |  ?[^\s\p{L}\p{N}]+[\r\n/]*
// | \s*[\r\n]+|\s+(?!\S)|\s+
#include "pretok.h"
#include "tables.h"
#include "util.h"

#include <stdlib.h>

typedef struct {
    const char *text;
    uint32_t *cps;
    uint32_t *flags;
    size_t *bytes;
    int n;
    pretok_emit_fn emit;
    void *ud;
} splitter;

static inline int is_L(uint32_t fl) { return (fl & UFLAG_LETTER) != 0; }
static inline int is_N(uint32_t fl) { return (fl & UFLAG_NUMBER) != 0; }
static inline int is_M(uint32_t fl) { return (fl & UFLAG_ACCENT) != 0; }
static inline int is_W(uint32_t fl) { return (fl & PRETOK_WHITESPACE) != 0; }
// Match llama.cpp's cats_from_cpt: Lu/Ll/Lt are mutually exclusive in precedence order.
static inline int is_Lu(uint32_t fl) { return is_L(fl) && (fl & UFLAG_UPPER); }
static inline int is_Ll(uint32_t fl) { return is_L(fl) && !(fl & UFLAG_UPPER) && (fl & UFLAG_LOWER); }
static inline int is_Lt(uint32_t fl) { return is_L(fl) && !(fl & (UFLAG_UPPER | UFLAG_LOWER)) && (fl & UFLAG_TITLE); }
static inline int is_upper(uint32_t fl) { return is_M(fl) || (is_L(fl) && !is_Ll(fl)); }
static inline int is_lower(uint32_t fl) { return is_M(fl) || (is_L(fl) && !is_Lu(fl) && !is_Lt(fl)); }
static inline int is_prefix(uint32_t cp, uint32_t fl) { return cp != '\r' && cp != '\n' && !(fl & (UFLAG_LETTER | UFLAG_NUMBER)); }

static void emit(splitter *s, int start, int end) {
    if (end <= start) return;
    s->emit(s->ud, s->text + s->bytes[start], s->bytes[end] - s->bytes[start]);
}

// Strict UTF-8 sequence length matching pretok_qwen4 / llama.cpp unicode_cpt_from_utf8 (surrogates accepted).
static size_t valid_len(const uint8_t *u, size_t n) {
    if (u[0] < 0x80) return 1;
    if (!(u[0] & 0x40)) return 0;
    if (!(u[0] & 0x20)) {
        if (n < 2 || (u[1] & 0xC0) != 0x80) return 0;
        return (((u[0] & 0x1Fu) << 6) | (u[1] & 0x3Fu)) < 0x80 ? 0 : 2;
    }
    if (!(u[0] & 0x10)) {
        if (n < 3 || (u[1] & 0xC0) != 0x80 || (u[2] & 0xC0) != 0x80) return 0;
        return (((u[0] & 0x0Fu) << 12) | ((u[1] & 0x3Fu) << 6) | (u[2] & 0x3Fu)) < 0x800 ? 0 : 3;
    }
    if (!(u[0] & 0x08)) {
        if (n < 4 || (u[1] & 0xC0) != 0x80 || (u[2] & 0xC0) != 0x80 || (u[3] & 0xC0) != 0x80) return 0;
        const uint32_t cp = ((u[0] & 0x07u) << 18) | ((u[1] & 0x3Fu) << 12) | ((u[2] & 0x3Fu) << 6) | (u[3] & 0x3Fu);
        return cp < 0x10000 || cp > 0x10FFFF ? 0 : 4;
    }
    return 0;
}

// Match [upper]* [lower]+ with greedy backtracking.
static int match_ul(const splitter *s, int start) {
    int u = start;
    while (u < s->n && is_upper(s->flags[u])) u++;
    if (u < s->n && is_lower(s->flags[u])) {
        int e = u;
        while (e < s->n && is_lower(s->flags[e])) e++;
        return e;
    }
    for (int j = u; j > start; j--) {
        if (is_lower(s->flags[j - 1])) return j;
    }
    return -1;
}

// Match [upper]+ [lower]*.
static int match_up(const splitter *s, int start) {
    if (start >= s->n || !is_upper(s->flags[start])) return -1;
    int e = start + 1;
    while (e < s->n && is_upper(s->flags[e])) e++;
    while (e < s->n && is_lower(s->flags[e])) e++;
    return e;
}

static void split_fragment(splitter *s, int num3) {
    int pos = 0;
    while (pos < s->n) {
        const uint32_t cp = s->cps[pos];
        const uint32_t fl = s->flags[pos];
        int e;

        // Branch 1: P? [upper]* [lower]+
        if (is_prefix(cp, fl)) {
            e = match_ul(s, pos + 1);
            if (e > 0) { emit(s, pos, e); pos = e; continue; }
        }
        e = match_ul(s, pos);
        if (e > 0) { emit(s, pos, e); pos = e; continue; }

        // Branch 2: P? [upper]+ [lower]*
        if (is_prefix(cp, fl)) {
            e = match_up(s, pos + 1);
            if (e > 0) { emit(s, pos, e); pos = e; continue; }
        }
        e = match_up(s, pos);
        if (e > 0) { emit(s, pos, e); pos = e; continue; }

        // Branch 3: numbers
        if (is_N(fl)) {
            if (!num3) {
                emit(s, pos, pos + 1);
                pos++;
                continue;
            }
            int k = 1;
            while (pos + k < s->n && is_N(s->flags[pos + k])) k++;
            const int take = (k % 3 == 0) ? 3 : (k % 3);
            emit(s, pos, pos + take);
            pos += take;
            continue;
        }

        // Branch 4: ' '? [^\s\p{L}\p{N}]+ [\r\n/]*
        const int p0 = (cp == ' ') ? pos + 1 : pos;
        if (p0 < s->n && !(s->flags[p0] & (PRETOK_WHITESPACE | UFLAG_LETTER | UFLAG_NUMBER))) {
            e = p0 + 1;
            while (e < s->n && !(s->flags[e] & (PRETOK_WHITESPACE | UFLAG_LETTER | UFLAG_NUMBER))) e++;
            while (e < s->n && (s->cps[e] == '\r' || s->cps[e] == '\n' || s->cps[e] == '/')) e++;
            emit(s, pos, e);
            pos = e;
            continue;
        }

        // Branches 5-7: \s*[\r\n]+ | \s+(?!\S) | \s+
        int nw = 0, last_nl = 0;
        while (pos + nw < s->n && is_W(s->flags[pos + nw])) {
            const uint32_t c2 = s->cps[pos + nw];
            if (c2 == '\r' || c2 == '\n') last_nl = pos + nw + 1;
            nw++;
        }
        if (last_nl > 0) {
            emit(s, pos, last_nl);
            pos = last_nl;
            continue;
        }
        if (nw > 1 && pos + nw < s->n) {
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

static void split_run(const char *text, size_t len, pretok_emit_fn on_word, void *ud, int num3) {
    if (len == 0) return;
    uint8_t *clean = xmalloc(len * 3 + 1);
    size_t w = 0;
    for (size_t i = 0; i < len;) {
        const size_t k = valid_len((const uint8_t *)text + i, len - i);
        if (k == 0) {
            clean[w++] = 0xEF;
            clean[w++] = 0xBF;
            clean[w++] = 0xBD;
            i++;
            continue;
        }
        for (size_t j = 0; j < k; j++) clean[w++] = (uint8_t)text[i + j];
        i += k;
    }
    splitter s = {.text = (const char *)clean, .emit = on_word, .ud = ud};
    s.cps = xmalloc((w + 1) * sizeof(uint32_t));
    s.flags = xmalloc((w + 1) * sizeof(uint32_t));
    s.bytes = xmalloc((w + 1) * sizeof(size_t));
    size_t off = 0;
    while (off < w) {
        size_t adv;
        const uint32_t cp = pretok_utf8_next((const char *)clean + off, w - off, &adv);
        s.cps[s.n] = cp;
        s.flags[s.n] = pretok_cpt_flags(cp);
        s.bytes[s.n] = off;
        s.n++;
        off += adv;
    }
    s.bytes[s.n] = off;
    split_fragment(&s, num3);
    free(s.cps);
    free(s.flags);
    free(s.bytes);
    free(clean);
}

static void split_tekken(const char *text, size_t len, pretok_emit_fn on_word, void *ud) { split_run(text, len, on_word, ud, 0); }
static void split_tekken_num3(const char *text, size_t len, pretok_emit_fn on_word, void *ud) { split_run(text, len, on_word, ud, 1); }

const pretok_desc pretok_tekken = {.name = "tekken", .split = split_tekken, .ignore_merges = 1};
const pretok_desc pretok_tekken_num3 = {.name = "tekken-num3", .split = split_tekken_num3, .ignore_merges = 1};
