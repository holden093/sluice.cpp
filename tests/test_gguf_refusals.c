#define _GNU_SOURCE
// What the GGUF reader and the tokenizer say about each reproducer of the findings of F1-a (docs/dev/fuzzing.md, Findings).
//
// The replay of tests/fuzz/regress/gguf/ only sees a crash, so a check that is taken out and replaced by a later one (the file is still
// refused, by another message and without a memory error) would go unseen. This test opens each input with gguf_open and
// tokenizer_create, keeps what they print before they stop, and compares it with the refusal that the table below expects
// (a substring of the message), or with "accepted" (nothing is printed and the tokenizer is built).
//
//   test_gguf_refusals DIR     DIR holds the inputs, named as in the table; a file of DIR that the table does not name is a failure
//   test_gguf_refusals --list DIR     prints what each input gives (to write the table)
#include "arch.h"
#include "gguf.h"
#include "tokenizer.h"

#include <dirent.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "fuzz/support.h"

typedef struct {
    const char *path;
    gguf *g;
    tokenizer *t;
} job;

static void do_open(void *p) {
    job *j = p;
    j->g = gguf_open(j->path);
}
static void do_tokenizer(void *p) {
    job *j = p;
    j->t = tokenizer_create(j->g);
}

static const struct { const char *file, *expect; } table[] = {
    {"f1a-01-fuzzer-crash-b8c31eeb", "missing u32 key tokenizer.ggml.eos_token_id"},
    {"f1a-01-types_unaligned", NULL},
    {"f1a-02-n_dims_5", "has 5 dimensions (1 to 4 are supported)"},
    {"f1a-02-n_dims_64", "has 64 dimensions (1 to 4 are supported)"},
    {"f1a-02-ndims_0", "has 0 dimensions (1 to 4 are supported)"},
    {"f1a-03-n_kv_2e28", "metadata keys cannot fit in the header of the file"},
    {"f1a-03-n_kv_minus1", "metadata keys cannot fit in the header of the file"},
    {"f1a-04-n_tensors_2e28", "tensors cannot fit in the header of the file"},
    {"f1a-04-n_tensors_minus1", "tensors cannot fit in the header of the file"},
    {"f1a-05-alignment_zero", "general.alignment is 0, not a power of two"},
    {"f1a-05-alignment_3", "general.alignment is 3, not a power of two"},
    {"f1a-05-alignment_u8_at_end", "general.alignment is not a 32-bit unsigned number"},
    {"f1a-06-ne_overflow", "extends past end of file"},
    {"f1a-06-dim_0", "has a dimension of 0 (1 to 2^40 are supported)"},
    {"f1a-06-dim_2e41", "has a dimension of"},
    {"f1a-06-past_eof", "extends past end of file"},
    {"f1a-06-offset_wraps", "extends past end of file"},
    {"f1a-07-merges_not_strings", "tokenizer.ggml.merges is not an array of strings"},
    {"f1a-07-tokens_not_strings_oob", "tokenizer.ggml.tokens is not an array of strings"},
    {"f1a-07-tokens_not_strings_segv", "tokenizer.ggml.tokens is not an array of strings"},
    {"f1a-08-types_not_array", "tokenizer.ggml.token_type is not an array of int32 values"},
    {"f1a-08-types_too_short", "tokenizer.ggml.token_type holds"},
    {"f1a-08-types_u8", "tokenizer.ggml.token_type is not an array of int32 values"},
    {"f1a-09-tokens_count_wraps", "more than the header can hold"},
    {"legacy_q4k_refused", "uses legacy GGUF quantized type (12), which is no longer supported; use a .sluice v1 model file"},
};

// Runs fn with stderr into a memory file; the text is returned (malloc'd)
static char *capture(void (*fn)(void *), void *arg, int *refused) {
    fflush(stderr);
    const int saved = dup(2), mem = memfd_create("err", 0);
    dup2(mem, 2);
    *refused = fz_call(fn, arg);
    fflush(stderr);
    dup2(saved, 2);
    close(saved);
    const off_t n = lseek(mem, 0, SEEK_END);
    char *text = calloc((size_t)n + 1, 1);
    if (text && n > 0 && pread(mem, text, (size_t)n, 0) < 0) text[0] = 0;
    close(mem);
    return text ? text : strdup("");
}

static char *load(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    *n = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc(*n + 1);
    if (!b || fread(b, 1, *n, f) != *n) abort();
    fclose(f);
    return b;
}

// what the two steps print; *accepted is 1 when both went through
static char *run_file(const char *dir, const char *name, int *accepted) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    size_t n;
    char *data = load(path, &n);
    if (!data) {
        *accepted = -1;
        return strdup("cannot read the file");
    }
    char mem[64];
    const int fd = fz_memfd((const uint8_t *)data, n, mem, sizeof mem);
    free(data);
    job j = {.path = mem};
    int refused;
    char *text = capture(do_open, &j, &refused);
    *accepted = 0;
    if (!refused && j.g) {
        free(text);
        text = capture(do_tokenizer, &j, &refused);
        if (!refused) {
            *accepted = 1;
            tokenizer_free(j.t);
        }
        gguf_close(j.g);
    }
    close(fd);
    return text;
}

int main(int argc, char **argv) {
    const int list = argc > 2 && !strcmp(argv[1], "--list");
    const char *dir = argv[argc - 1];
    if (argc < 2) {
        fprintf(stderr, "usage: test_gguf_refusals [--list] DIR\n");
        return 2;
    }
    int bad = 0;
    for (size_t i = 0; i < sizeof table / sizeof *table; i++) {
        int accepted;
        char *text = run_file(dir, table[i].file, &accepted);
        if (list) {
            for (char *e = text + strlen(text); e > text && (e[-1] == '\n'); ) *--e = 0;
            printf("%s: %s: %s\n", table[i].file, accepted ? "accepted" : "refused", text);
        } else if (!table[i].expect) {
            if (accepted != 1) { printf("FAIL %s: expected it to be accepted, got: %s\n", table[i].file, text); bad = 1; }
        } else if (accepted || !strstr(text, table[i].expect)) {
            printf("FAIL %s: expected a refusal with \"%s\", got %s: %s\n", table[i].file, table[i].expect, accepted ? "accepted" : "refused", text);
            bad = 1;
        }
        free(text);
    }
    // a regress file that the table does not name would be skipped: that is a failure too
    DIR *d = opendir(dir);
    if (!d) {
        printf("FAIL cannot open %s\n", dir);
        return 1;
    }
    for (struct dirent *e; (e = readdir(d));) {
        if (e->d_name[0] == '.' || !strcmp(e->d_name, "README.md")) continue;
        int named = 0;
        for (size_t i = 0; i < sizeof table / sizeof *table; i++) named |= !strcmp(table[i].file, e->d_name);
        if (!named) {
            printf("FAIL %s is in %s but has no line in the table of tests/test_gguf_refusals.c: add one (what does the file give?)\n", e->d_name, dir);
            bad = 1;
        }
    }
    closedir(d);
    if (!list && !bad) printf("gguf refusals: %zu inputs, each gives the message that the table expects\n", sizeof table / sizeof *table);
    return bad;
}
