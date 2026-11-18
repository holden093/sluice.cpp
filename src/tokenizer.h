#pragma once
#include "gguf.h"
#include <stddef.h>

typedef struct tokenizer tokenizer;

tokenizer *tokenizer_create(const gguf *g);
void tokenizer_free(tokenizer *t);

// Tokenizes UTF-8 text. Special tokens in the text are recognized. Returns a
// malloc'd array and stores its length in *n.
int *tokenizer_encode(const tokenizer *t, const char *text, size_t len, int *n);

// Writes the bytes of one token and returns the count. Control tokens produce none.
size_t tokenizer_decode(const tokenizer *t, int token, char *out, size_t cap);

int tokenizer_lookup(const tokenizer *t, const char *text);
// End-of-generation: the GGUF's eos token, and every token added here by its vocabulary text (the profile's stop_tokens). A name that is
// not in the vocabulary is fatal.
#define TOKENIZER_MAX_STOP 8
void tokenizer_add_stop(tokenizer *t, const char *name);
int tokenizer_is_eog(const tokenizer *t, int token);
