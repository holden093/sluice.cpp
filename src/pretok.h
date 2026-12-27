// Pre-tokenizers: how a text fragment is cut into the words that byte-level BPE merges inside. The GGUF's tokenizer.ggml.pre selects one at load
// (docs/dev/model.md); a new one adds src/pretok_<name>.c with one pretok_desc and a line in the registry of src/pretok.c.
#pragma once
#include "gguf.h"

#include <stddef.h>
#include <stdint.h>

typedef struct arch_desc arch_desc;

// Receives each word of a fragment, in order. The bytes are only valid during the call.
typedef void (*pretok_emit_fn)(void *ud, const char *word, size_t len);

typedef struct {
    const char *name; // the value of tokenizer.ggml.pre
    // Cuts a UTF-8 fragment (no special tokens in it) into words and passes each to emit.
    void (*split)(const char *text, size_t len, pretok_emit_fn emit, void *ud);
    // llama.cpp's ignore_merges: a word that is itself a vocabulary entry is one token and the merges do not run on it.
    int ignore_merges;
} pretok_desc;

const pretok_desc *pretok_find(const char *name);
void pretok_list(char *buf, size_t cap); // "name1, name2"
// The pre-tokenizer named by tokenizer.ggml.pre. Without the key, the architecture's default_pretok (arch may be NULL: then it is an error).
// On failure returns NULL and writes the reason, naming the pre-tokenizer and the supported ones, to err.
const pretok_desc *pretok_select(const gguf *g, const arch_desc *arch, char *err, size_t errsz);

// Unicode helpers the splitters share.
enum { PRETOK_WHITESPACE = 0x100 }; // added to the flags of tables.h
uint32_t pretok_cpt_flags(uint32_t cp);
uint32_t pretok_cpt_lower(uint32_t cp);
uint32_t pretok_utf8_next(const char *s, size_t n, size_t *adv); // invalid bytes come back as U+FFFD, one byte at a time

extern const pretok_desc pretok_qwen35;
extern const pretok_desc pretok_qwen4;
extern const pretok_desc pretok_tekken;
extern const pretok_desc pretok_tekken_num3;
