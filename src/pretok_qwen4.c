// The qwen4 pre-tokenizer (tokenizer.ggml.pre = "qwen4"): llama.cpp maps it to the qwen35 splitter with two differences, and this file has both.
//  1. ignore_merges: a word that is a vocabulary entry is one token (the flag in the descriptor; src/tokenizer.c does it).
//  2. Invalid UTF-8: llama.cpp 74e7f44 reads the text with a strict decoder and turns every byte it cannot decode into U+FFFD (EF BF BD) before it
//     cuts words. The qwen35 splitter keeps such a byte and only classifies it as U+FFFD, so for qwen4 the fragment is cleaned here first and then
//     given to the qwen35 splitter. Valid text goes through unchanged.
#include "pretok.h"
#include "util.h"

#include <stdlib.h>

// The length of the valid UTF-8 sequence at s (1 to 4), or 0 when the byte at s cannot start one. The rules are those of unicode_cpt_from_utf8:
// a continuation byte or a byte of 0xF8 and up is invalid, a sequence must have its continuation bytes and must not be overlong; the range
// check of 4-byte sequences is 0x10000..0x10FFFF; surrogates (ED A0..BF xx) are accepted as in the reference.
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

static void split_qwen4(const char *text, size_t len, pretok_emit_fn emit, void *ud) {
    if (len == 0) return;
    uint8_t *clean = xmalloc(len * 3 + 1); // every invalid byte grows to three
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
    pretok_qwen35.split((const char *)clean, w, emit, ud);
    free(clean);
}

const pretok_desc pretok_qwen4 = {.name = "qwen4", .split = split_qwen4, .ignore_merges = 1};
