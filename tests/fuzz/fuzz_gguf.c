// Fuzzes the GGUF reader (src/gguf.c) and what is built from it: the input is a GGUF file. It is opened through a memory file
// (gguf_open reads by path). On success every key and tensor is read back, then the profile names, the architecture and the
// tokenizer are made from it and used once. Not covered (docs/dev/fuzzing.md): split models (gguf_open_first), n-gram tables
// (gguf_open_with), model loading.
//
// gguf_open and tokenizer_create end in die() on a bad file: that is a refusal, caught by fz_call (support.h). Memory allocated before
// a refusal is lost, so this target runs with detect_leaks=0.
#include "arch.h"
#include "gguf.h"
#include "profile.h"
#include "tokenizer.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "support.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

typedef struct {
    const char *path;
    size_t size;
    gguf *g;
} job;

static void do_open(void *a) {
    job *j = a;
    j->g = gguf_open(j->path);
}

static void do_keys(void *a) {
    job *j = a;
    const gguf *g = j->g;
    uint64_t sink = 0;
    if (g->n_kv) fz_reach("keys-walked");
    for (int i = 0; i < g->n_kv; i++) {
        const gguf_kv *kv = gguf_find_kv(g, g->kv[i].key);
        if (!kv) fz_fail("a key of the file is not found");
        if (kv->data < g->header || kv->data > g->header + g->header_size) fz_fail("a value lies outside the header");
        if (kv->type == 4 || kv->type == 5) sink += gguf_u32(g, kv->key);
        else if (kv->type == 6) {
            const float f = gguf_f32(g, kv->key);
            uint32_t bits;
            memcpy(&bits, &f, 4);  // the bits, not a conversion: a NaN or a huge value must not be cast to an integer here
            sink += bits;
        }
        else if (kv->type == 8) {
            char *s = gguf_string(g, kv->key);
            if (!s) fz_fail("a string value was not read");
            sink += strlen(s);
            free(s);
        } else if (kv->type == 9 && kv->el_type == 8 && kv->n <= j->size / 8) {
            const uint8_t **out = malloc((kv->n ? kv->n : 1) * sizeof *out);
            if (!out) abort();
            gguf_string_array(kv, out);
            for (uint64_t k = 0; k < kv->n; k++) {
                uint64_t n;
                memcpy(&n, out[k], 8);
                sink += n;
            }
            free(out);
        }
    }
    (void)sink;
}

static void do_tensors(void *a) {
    job *j = a;
    const gguf *g = j->g;
    if (g->n_tensors) fz_reach("tensors-looked-up");
    for (int i = 0; i < g->n_tensors; i++) {
        const gguf_tensor *t = gguf_find_tensor(g, g->tensors[i].name);
        if (!t || strcmp(t->name, g->tensors[i].name)) fz_fail("a tensor of the file is not found");
        (void)gguf_row_bytes(t->type, t->ne[0]);
    }
    (void)gguf_identity(g);
}

static void do_names(void *a) {
    job *j = a;
    char names[3][512];
    const int n = profile_model_names(j->g, names);
    if (n < 0 || n > 3) fz_fail("profile_model_names returned a count out of range");
    char err[256];
    (void)arch_from_gguf(j->g, err, sizeof err);
    settings st;
    settings_init(&st);
    settings_apply_gguf(&st, j->g);
    settings_free(&st);
}

static void do_tokenizer(void *a) {
    job *j = a;
    tokenizer *t = tokenizer_create(j->g);
    static const char text[] = "Hello, world! <|im_start|>user\n\xe4\xbd\xa0\xe5\xa5\xbd \xf0\x9f\x99\x82 it's 123 \xff\xfe.<think>\n";
    int n = 0;
    int *ids = tokenizer_encode(t, text, sizeof text - 1, &n);
    const int nv = tokenizer_n_vocab(t);
    char buf[256];
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= nv) fz_fail("encode returned an id out of range");
        (void)tokenizer_decode(t, ids[i], buf, sizeof buf);
        (void)tokenizer_is_control(t, ids[i]);
        (void)tokenizer_is_eog(t, ids[i]);
    }
    (void)tokenizer_lookup(t, "<|im_end|>");
    free(ids);
    tokenizer_free(t);
    fz_reach("tokenizer-built");
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    fz_input();
    char path[64];
    static int armed;
    if (!armed++) {  // the stages that the corpus must reach (SLUICE_FUZZ_REACH_CHECK, support.h)
        fz_expect("gguf-opened", 3657);
        fz_expect("keys-walked", 3445);
        fz_expect("tensors-looked-up", 1024);
        fz_expect("tokenizer-built", 1572);
    }
    const int fd = fz_memfd(data, size, path, sizeof path);
    if (fd < 0) fz_fail("cannot make a memory file");
    job j = {.path = path, .size = size};
    if (!fz_call(do_open, &j) && j.g) {
        fz_reach("gguf-opened");
        fz_call(do_keys, &j);
        fz_call(do_tensors, &j);
        fz_call(do_names, &j);
        fz_call(do_tokenizer, &j);
        gguf_close(j.g);
    }
    close(fd);
    return 0;
}
