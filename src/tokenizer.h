#pragma once
#include "gguf.h"
#include <stddef.h>

typedef struct tokenizer tokenizer;

tokenizer *tokenizer_create(const gguf *g);
void tokenizer_free(tokenizer *t);

// Tokenizes UTF-8 text. Special tokens in the text are recognized. Returns a
// malloc'd array and stores its length in *n.
int *tokenizer_encode(const tokenizer *t, const char *text, size_t len, int *n);

// Writes the bytes of one token and returns the count. Control tokens produce none, except those added with tokenizer_add_render.
size_t tokenizer_decode(const tokenizer *t, int token, char *out, size_t cap);

// A control token whose text the chat logic needs (Qwen4 made <think> and <tool_call> control tokens): decode returns its text, as for a user-defined token.
// The names come from the profile (render_tokens); a name that is not in the vocabulary is fatal. The ids encode as before.
void tokenizer_add_render(tokenizer *t, const char *name);
// Adds every name of a profile list ("a, b, c"; NULL or empty adds none) with tokenizer_add_render.
void tokenizer_add_render_list(tokenizer *t, const char *names);
int tokenizer_n_vocab(const tokenizer *t);
int tokenizer_is_control(const tokenizer *t, int token); // a token of type control (hidden in decode unless rendered)
int tokenizer_is_normal(const tokenizer *t, int token);  // a token of type normal: text that BPE produces (no control, user-defined, unused or byte token)
int tokenizer_lookup(const tokenizer *t, const char *text);
// End-of-generation: the GGUF's eos token, and every token added here by its vocabulary text (the profile's stop_tokens). A name that is
// not in the vocabulary is fatal.
#define TOKENIZER_MAX_STOP 8
void tokenizer_add_stop(tokenizer *t, const char *name);
int tokenizer_is_eog(const tokenizer *t, int token);
