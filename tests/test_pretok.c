// Pre-tokenizer selection (src/pretok.h) and token identity.
// test_pretok                      selection on fake GGUFs, no model
// test_pretok MODEL.gguf DATA_DIR  also loads only the tokenizer of MODEL (no weights) and checks that each text of the identity set gives
//                                  exactly the token ids recorded in DATA_DIR (tests/data) id for id
#define _GNU_SOURCE
#include "arch.h"
#include "gguf.h"
#include "pretok.h"
#include "tokenizer.h"
#include "util.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

// A GGUF with general.architecture = arch and, when pre is not NULL, tokenizer.ggml.pre = pre (type 4, a u32, when pre_nonstring).
static gguf fake(const char *arch, const char *pre, int pre_nonstring, gguf_kv *kv, uint8_t *d0, uint8_t *d1) {
    uint64_t n = strlen(arch);
    memcpy(d0, &n, 8);
    memcpy(d0 + 8, arch, n);
    kv[0] = (gguf_kv){.key = "general.architecture", .type = 8, .data = d0};
    gguf g = {.n_kv = 1, .kv = kv};
    if (pre) {
        n = strlen(pre);
        memcpy(d1, &n, 8);
        memcpy(d1 + 8, pre, n);
        kv[1] = (gguf_kv){.key = "tokenizer.ggml.pre", .type = pre_nonstring ? 4 : 8, .data = d1};
        g.n_kv = 2;
    }
    return g;
}

static void selection(void) {
    gguf_kv kv[2];
    uint8_t d0[64], d1[64];
    char err[256];
    assert(pretok_find("qwen35") == &pretok_qwen35 && !pretok_find("llama-bpe") && !pretok_find(""));
    char list[64];
    pretok_list(list, sizeof list);
    assert(!strcmp(list, "qwen35, qwen4, tekken, tekken-num3"));

    gguf g = fake("qwen35moe", "qwen35", 0, kv, d0, d1);
    assert(pretok_select(&g, &arch_qwen35moe, err, sizeof err) == &pretok_qwen35);

    // The key decides: a name that is not registered is refused, naming it and the supported list, whatever the architecture's default is.
    g = fake("qwen35moe", "llama-bpe", 0, kv, d0, d1);
    assert(!pretok_select(&g, &arch_qwen35moe, err, sizeof err));
    if (!strstr(err, "'llama-bpe'") || !strstr(err, "supported: qwen35, qwen4, tekken, tekken-num3")) {
        fprintf(stderr, "unexpected message: %s\n", err);
        assert(0);
    }
    g = fake("qwen35moe", "qwen35 ", 0, kv, d0, d1);
    assert(!pretok_select(&g, &arch_qwen35moe, err, sizeof err));

    // A key that is not a string is refused.
    g = fake("qwen35moe", "qwen35", 1, kv, d0, d1);
    assert(!pretok_select(&g, &arch_qwen35moe, err, sizeof err) && strstr(err, "not a string"));

    // Without the key the architecture's default applies; without a default (or an architecture) it is an error.
    g = fake("qwen35moe", NULL, 0, kv, d0, d1);
    assert(pretok_select(&g, &arch_qwen35moe, err, sizeof err) == &pretok_qwen35);
    assert(!pretok_select(&g, NULL, err, sizeof err) && strstr(err, "no tokenizer.ggml.pre"));
    arch_desc nodefault = arch_qwen35moe;
    nodefault.default_pretok = NULL;
    assert(!pretok_select(&g, &nodefault, err, sizeof err) && strstr(err, "no tokenizer.ggml.pre"));

    // tokenizer_create dies on an unknown pre-tokenizer before it looks at the vocabulary.
    int fds[2];
    assert(pipe(fds) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], 2);
        g = fake("qwen35moe", "llama-bpe", 0, kv, d0, d1);
        tokenizer_create(&g);
        _exit(0);
    }
    close(fds[1]);
    char out[512];
    size_t n = 0;
    ssize_t r;
    while ((r = read(fds[0], out + n, sizeof out - 1 - n)) > 0) n += (size_t)r;
    out[n] = 0;
    int st;
    assert(waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 1);
    assert(strstr(out, "unsupported pre-tokenizer 'llama-bpe'") && strstr(out, "supported: qwen35, qwen4, tekken, tekken-num3"));
    puts("pretok selection: PASS");
}

static char *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) die_errno("open %s", path);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = xmalloc((size_t)n + 1);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) die("read %s", path);
    b[n] = 0;
    fclose(f);
    *len = (size_t)n;
    return b;
}

// (text, expected ids), relative to the data directory
static const char *const SET[][2] = {
    {"tok_corpus.txt", "tok_corpus.ids"},
    {"verify_prompt.txt", "tok/verify_prompt.ids"},
    {"tok_extra.txt", "tok/tok_extra.ids"},
    {"tok_rules.txt", "tok/tok_rules.ids"}, // every branch of the qwen35 splitter (docs/dev/model.md)
    {"bench/agent.txt", "tok/agent.ids"},
    {"bench/agent2.txt", "tok/agent2.ids"},
    {"bench/code.txt", "tok/code.ids"},
    {"bench/long.txt", "bench/long.ids"},
    {"bench/natural.txt", "tok/natural.ids"},
    {"bench/prose.txt", "tok/prose.ids"},
};

static void identity(const char *model, const char *dir) {
    gguf *g = gguf_open(model);
    tokenizer *tk = tokenizer_create(g);
    int bad = 0;
    for (size_t i = 0; i < sizeof SET / sizeof SET[0]; i++) {
        char p[1024];
        size_t tlen, ilen;
        snprintf(p, sizeof p, "%s/%s", dir, SET[i][0]);
        char *text = slurp(p, &tlen);
        snprintf(p, sizeof p, "%s/%s", dir, SET[i][1]);
        char *ids_text = slurp(p, &ilen);
        int n;
        int *ids = tokenizer_encode(tk, text, tlen, &n);
        int k = 0;
        const char *c = ids_text;
        while (*c) {
            char *end;
            long want = strtol(c, &end, 10);
            if (end == c) break;
            if (k >= n || ids[k] != (int)want) {
                fprintf(stderr, "%s: id %d is %d, expected %ld\n", SET[i][0], k, k < n ? ids[k] : -1, want);
                bad = 1;
                break;
            }
            k++;
            c = end;
            while (*c == '\n') c++;
        }
        if (!bad && k != n) {
            fprintf(stderr, "%s: %d ids, expected %d\n", SET[i][0], n, k);
            bad = 1;
        }
        printf("%s: %d ids%s\n", SET[i][0], n, bad ? " FAIL" : "");
        free(ids);
        free(text);
        free(ids_text);
        if (bad) break;
    }
    tokenizer_free(tk);
    gguf_close(g);
    if (bad) exit(1);
    puts("token identity: PASS");
}

int main(int argc, char **argv) {
    if (argc == 1) {
        selection();
    } else if (argc == 3) {
        identity(argv[1], argv[2]);
    } else {
        fprintf(stderr, "usage: test_pretok [MODEL.gguf DATA_DIR]\n");
        return 2;
    }
    return 0;
}
