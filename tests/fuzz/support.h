// Helpers shared by the engine-parser fuzz targets (docs/dev/fuzzing.md).
//
// The engine parsers refuse a bad input with die(), which ends in exit(1) (src/util.c). A fuzzer would call every refusal a crash.
// The targets are linked with -Wl,--wrap=exit: die()'s call to exit() goes to __wrap_exit(), which jumps back to fz_call() while an
// input runs, and calls the real exit() otherwise. Memory allocated before a refusal is lost on purpose, so the targets that
// can refuse (fuzz_gguf, fuzz_tokenizer) run with detect_leaks=0.
#pragma once
#include <stddef.h>
#include <stdint.h>

// Calls fn(arg). Returns 0 when it returned, 1 when it ended in die() (a refusal).
int fz_call(void (*fn)(void *), void *arg);

// A memory file with the bytes: returns its descriptor (or -1) and writes "/proc/self/fd/<fd>" to path. The caller closes it.
int fz_memfd(const uint8_t *data, size_t size, char *path, size_t cap);

// A heap copy of exactly size bytes and nothing after them, so that a read past the end is seen by the address checker.
char *fz_exact(const uint8_t *data, size_t size);
// The same with one NUL after the bytes, for a parser that takes a C string.
char *fz_copy(const uint8_t *data, size_t size);

// Strict UTF-8 (no overlong forms, no surrogates, at most U+10FFFF): 1 when the whole input is valid.
int fz_utf8_valid(const uint8_t *s, size_t n);

// A harness check failed: says what and aborts.
_Noreturn void fz_fail(const char *what);
