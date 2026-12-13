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

// ---- the reach check (docs/dev/fuzzing.md): a replay that only runs the first lines of a harness would pass for nothing ----
// A harness counts every input it is given (fz_input), says at its first input what share of the inputs must have reached each
// stage (fz_expect, in parts per ten thousand of the inputs, and at least one input), and counts each time it gets there (fz_reach). Most stages are counted once per input at most; some are
// counted once per command line or per vocabulary (fuzz_command's command-ask, fuzz_tokenizer's encoded), so their count can be larger than the
// number of inputs: the share that such a stage asks for is capped at one per input, and a harness that stops early on half of the inputs still
// meets it for those stages (the other stages of the same harness catch it). When the environment variable SLUICE_FUZZ_REACH_CHECK is set (the ctest
// replay tests set it), the program checks the counts when it ends and exits with 3 if one is short: a harness that stops early on
// most inputs and goes deep on a few fails. SLUICE_FUZZ_REACH_REPORT=1 prints each stage's count and share (how the shares were
// chosen: half of what the committed corpus measures). A libFuzzer run sets neither.
void fz_input(void);
void fz_expect(const char *stage, unsigned long per_10000);
void fz_reach(const char *stage);

// A directory of this process for the files that a harness makes (a project, a state folder): $SLUICE_FUZZ_WORK, else ./fuzz-work,
// as an absolute path, made on the first call.
const char *fz_work_dir(void);
// Removes a file or folder tree (not links out of it); for the work directory between inputs.
void fz_remove_tree(const char *path);
