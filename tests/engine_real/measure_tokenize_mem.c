// M2p-a: the memory that one tokenization needs per prompt byte, measured on the synthetic vocabulary (tests/synth_vocab.h; a real vocabulary of 150,000 tokens is the laptop's to measure):
// the peak resident size (VmHWM) before and after tokenizing a text of N bytes, in a process that has only loaded the tokenizer. The model is not decoded, so no emulator is needed.
// Usage: measure_tokenize_mem WORKDIR KIND   (KIND 0: prose, 1: random printable bytes; one kind per process)
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "engine_open.h"
#include "tokenizer.h"
#include "util.h"
#define bytes sg_bytes
#include "synth_gguf.h"
#undef bytes
#include "synth_qwen4.h"

static long hwm_kib(void) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    long v = -1;
    while (f && fgets(line, sizeof line, f)) if (sscanf(line, "VmHWM: %ld kB", &v) == 1) break;
    if (f) fclose(f);
    return v;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2; // one text kind per process: the peak size only grows
    mkdir(argv[1], 0777);
    char path[600], err[300];
    q4write(argv[1], "mem_q4", &(q4opts){.vocab_text = 1}, path, NULL);
    engine_open_opts oo = {.model = path, .no_config = 1, .n_ctx = 256, .n_ubatch = 16, .n_threads = 1, .given = 1u << PK_CACHE_MIB, .flag = {[PK_CACHE_MIB] = 16}};
    engine_open_result r;
    if (engine_open(&oo, &r, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    const size_t N = 4u << 20; // the server core's cap on the bytes of a prompt
    char *text = xmalloc(N + 1);
    static const char *const kinds[] = {"prose", "random printable bytes"};
    for (int k = atoi(argv[2]); k <= atoi(argv[2]); k++) {
        unsigned x = 12345;
        for (size_t i = 0; i < N; i++) {
            x = x * 1103515245u + 12345u;
            text[i] = k == 0 ? "the thing in other ways and an iron ring on one. "[i % 47] : (char)(32 + (x >> 16) % 95);
        }
        text[N] = 0;
        const long before = hwm_kib();
        int n = 0;
        int *ids = tokenizer_encode(r.tk, text, N, &n);
        const long after = hwm_kib();
        printf("%s, %zu bytes: %d tokens; peak resident size %ld KiB -> %ld KiB: %.1f bytes of memory per prompt byte (the token list itself is %.1f of them)\n", kinds[k], N, n, before, after,
               (double)(after - before) * 1024.0 / (double)N, (double)n * 4.0 / (double)N);
        free(ids);
    }
    free(text);
    engine_open_close(&r);
    return 0;
}
