#pragma once
#include "model.h"

// Reuses KV cells and recurrent state between prompts that share a prefix.
//
// Recurrent state cannot rewind, so reuse resumes from checkpoints: at every
// `interval` tokens, and at and just before the end of each prompt. Checkpoints near the end of the
// history are kept in preference to older ones when the budget is reached.
typedef struct prompt_cache prompt_cache;

prompt_cache *pc_create(model *m, size_t budget_bytes, int interval);
void pc_free(prompt_cache *c);

// Decodes ids, skipping what the cache allows, and writes the last token's logits.
// Returns the number of tokens reused.
int pc_decode_prompt(prompt_cache *c, const int *ids, int n, int n_ubatch, float *logits);

// Call after each generated token, so its text can be reused too.
void pc_after_token(prompt_cache *c);

// Checkpoints the current position, if it has none.
void pc_checkpoint(prompt_cache *c);

int pc_n_checkpoints(const prompt_cache *c);
// Heap bytes of the checkpoints held (each one's state and token list).
uint64_t pc_mem_bytes(const prompt_cache *c);

// Loads a saved cache into the model. Returns NULL on success or when the file does
// not exist, otherwise the reason it was refused. A refused file leaves the cache empty.
const char *pc_load(prompt_cache *c, const char *path, uint64_t identity);

// Writes the cache. Cells and checkpoints already in the file are not rewritten.
// Returns the bytes written.
uint64_t pc_save(prompt_cache *c, const char *path, uint64_t identity);
