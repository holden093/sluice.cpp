// The qwen4 pre-tokenizer (tokenizer.ggml.pre = "qwen4"): llama.cpp maps it to the qwen35 splitter with two differences, and this file has both.
//  1. ignore_merges: a word that is a vocabulary entry is one token (the flag in the descriptor; src/tokenizer.c does it).
//  2. Invalid UTF-8: llama.cpp 74e7f44 reads the text with a strict decoder and turns every byte it cannot decode into U+FFFD (EF BF BD) before it
//     cuts words. The qwen35 splitter keeps such a byte and only classifies it as U+FFFD, so for qwen4 the fragment is cleaned here first and then
//     given to the qwen35 splitter. Valid text goes through unchanged.
#include "pretok.h"
#include "util.h"

#include <stdlib.h>

static void split_qwen4(const char *text, size_t len, pretok_emit_fn emit, void *ud) {
    if (len == 0) return;
    uint8_t *clean = xmalloc(len * 3 + 1); // every invalid byte grows to three
    size_t w = 0;
    for (size_t i = 0; i < len;) {
        const size_t k = pretok_valid_len((const uint8_t *)text + i, len - i);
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
