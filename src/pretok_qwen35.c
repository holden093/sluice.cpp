// The qwen35 pre-tokenizer: the regex of llama.cpp's unicode_regex_split_custom_qwen35 as hand-written rules.
#include "pretok.h"
#include "tables.h"
#include "util.h"

#include <stdlib.h>

typedef struct {
    const char *text;
    uint32_t *cps;
    uint32_t *flags;
    size_t *bytes; // byte offset of each code point
    int n;
    pretok_emit_fn emit;
    void *ud;
} splitter;

static inline uint32_t qw_flags(const splitter *s, int pos) { return pos < s->n ? s->flags[pos] : 0; }
static inline uint32_t qw_cpt(const splitter *s, int pos) { return pos < s->n ? s->cps[pos] : 0xFFFFFFFFu; }

static void emit(splitter *s, int start, int end) {
    if (end <= start) return;
    s->emit(s->ud, s->text + s->bytes[start], s->bytes[end] - s->bytes[start]);
}

static void split_fragment(splitter *s) {
    const uint32_t L = UFLAG_LETTER, M = UFLAG_ACCENT, N = UFLAG_NUMBER, W = PRETOK_WHITESPACE;
    int pos = 0;
    while (pos < s->n) {
        const uint32_t cpt = qw_cpt(s, pos);
        const uint32_t fl = qw_flags(s, pos);

        if (cpt == '\'' && pos + 1 < s->n) {
            uint32_t c1 = pretok_cpt_lower(qw_cpt(s, pos + 1));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                emit(s, pos, pos + 2);
                pos += 2;
                continue;
            }
            if (pos + 2 < s->n) {
                uint32_t c2 = pretok_cpt_lower(qw_cpt(s, pos + 2));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    emit(s, pos, pos + 3);
                    pos += 3;
                    continue;
                }
            }
        }

        if (!(cpt == '\r' || cpt == '\n' || (fl & N))) {
            if ((fl & (L | M)) || (qw_flags(s, pos + 1) & (L | M))) {
                int e = pos + 1;
                while (qw_flags(s, e) & (L | M)) e++;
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

        uint32_t f2 = cpt == ' ' ? qw_flags(s, pos + 1) : fl;
        if (!(f2 & (W | L | M | N)) && fl) {
            int e = pos + (cpt == ' ');
            while (!(f2 & (W | L | M | N)) && f2) f2 = qw_flags(s, ++e);
            uint32_t c2 = qw_cpt(s, e);
            while (c2 == '\r' || c2 == '\n') c2 = qw_cpt(s, ++e);
            emit(s, pos, e);
            pos = e;
            continue;
        }

        int nw = 0, last_nl = 0;
        while (qw_flags(s, pos + nw) & W) {
            uint32_t c2 = qw_cpt(s, pos + nw);
            if (c2 == '\r' || c2 == '\n') last_nl = pos + nw + 1;
            nw++;
        }
        if (last_nl > 0) {
            emit(s, pos, last_nl);
            pos = last_nl;
            continue;
        }
        if (nw > 1 && qw_cpt(s, pos + nw) != 0xFFFFFFFFu) {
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


static void split_qwen35(const char *text, size_t len, pretok_emit_fn on_word, void *ud) {
    if (len == 0) return;
    splitter s = {.text = text, .emit = on_word, .ud = ud};
    s.cps = xmalloc((len + 1) * sizeof(uint32_t));
    s.flags = xmalloc((len + 1) * sizeof(uint32_t));
    s.bytes = xmalloc((len + 1) * sizeof(size_t));
    size_t off = 0;
    while (off < len) {
        size_t adv;
        uint32_t cp = pretok_utf8_next(text + off, len - off, &adv);
        s.cps[s.n] = cp;
        s.flags[s.n] = pretok_cpt_flags(cp);
        s.bytes[s.n] = off;
        s.n++;
        off += adv;
    }
    s.bytes[s.n] = off;
    split_fragment(&s);
    free(s.cps);
    free(s.flags);
    free(s.bytes);
}

const pretok_desc pretok_qwen35 = {.name = "qwen35", .split = split_qwen35};
