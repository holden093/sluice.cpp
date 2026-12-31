// Writes three synthetic qwen4exp models with the byte-level vocabulary (tests/synth_vocab.h) into DIR and prints their paths, one per line:
// the 2-part qwen4exp (with MTP), a single-file qwen4exp without MTP, and a single-file qwen4exp with MTP. Usage: make_synth DIR
#include <stdio.h>
#include <sys/stat.h>
#define bytes sg_bytes
#include "synth_gguf.h"
#undef bytes
#include "synth_qwen4.h"

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: make_synth DIR\n"); return 2; }
    mkdir(argv[1], 0777);
    char path[600];
    q4write(argv[1], "synth_q4", &(q4opts){.vocab_text = 1}, path, NULL);
    printf("%s\n", path);
    snprintf(path, sizeof path, "%s/synth_q4_single.gguf", argv[1]);
    cfg k = {.n_layer = 4, .n_expert = 6, .n_used = 3, .H = 8, .HK = 2, .Dh = 32, .salt = 5, .D = 64, .F = 32, .Fs = 32, .vocab_text = 1};
    write_model(path, &k);
    free_ref(&k);
    printf("%s\n", path);
    snprintf(path, sizeof path, "%s/synth_q4_mtp.gguf", argv[1]);
    cfg k2 = {.n_layer = 4, .n_expert = 6, .n_used = 3, .H = 8, .HK = 2, .Dh = 32, .salt = 5, .D = 64, .F = 32, .Fs = 32, .vocab_text = 1, .mtp = 1};
    write_model(path, &k2);
    free_ref(&k2);
    printf("%s\n", path);
    return 0;
}
