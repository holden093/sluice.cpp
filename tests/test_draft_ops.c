// Draft operations are optional per architecture. No model file: small random qwen4exp GGUFs (tests/synth_gguf.h).
//   1. a model without MTP tensors loads and decodes without drafting.
//   2. --draft-max > 0 (model_params.mtp) on it is refused at load: "--draft-max needs a model with one MTP block, found 0".
//   3. the same on a model that has the MTP block, but whose architecture descriptor has no draft ops (arch_override with draft = NULL): refused, naming the
//      architecture: "--draft-max needs draft operations, which architecture qwen4exp does not have".
//   4. with the draft ops and the block present, the head loads and a draft step runs.
// Refusals run in a child (model_load dies). Usage: test_draft_ops WORKDIR
#define _GNU_SOURCE
#include "model.h"
#include "arch.h"
#include "util.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "synth_gguf.h"

static cfg config(int mtp) { return (cfg){.n_layer = 4, .n_expert = 6, .n_used = 3, .H = 8, .HK = 2, .Dh = 32, .salt = 5, .vocab = 64, .D = 64, .F = 32, .Fs = 32, .mtp = mtp}; }

static model *load_as(const char *path, const char *open_as, int draft, int no_ops, gguf **gp) {
    gguf *g = gguf_open(path);
    static arch_desc bare;
    model_params p = {.n_ctx = 64, .n_ubatch = 16, .expert_cache_bytes = (size_t)64 << 20, .n_threads = 2, .mtp = draft, .draft_max = draft ? 2 : 0};
    if (no_ops) {
        bare = arch_qwen4exp;
        bare.draft = NULL;
        p.arch_override = &bare;
    }
    model *m = model_load(open_as, g, &p); // open_as: the path the loader would open (a missing one shows the refusal comes first)
    if (gp) *gp = g;
    return m;
}
static model *load(const char *path, int draft, int no_ops, gguf **gp) { return load_as(path, path, draft, no_ops, gp); }

static void refusal(const char *path, const char *mode, const char *want) {
    int fds[2];
    assert(pipe(fds) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], 2);
        execl("/proc/self/exe", "test_draft_ops", "--child", path, mode, (char *)NULL);
        _exit(127);
    }
    close(fds[1]);
    char out[1024];
    size_t n = 0;
    ssize_t r;
    while ((r = read(fds[0], out + n, sizeof out - 1 - n)) > 0) n += (size_t)r;
    out[n] = 0;
    close(fds[0]);
    int st;
    assert(waitpid(pid, &st, 0) == pid);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 1 || !strstr(out, want)) {
        fprintf(stderr, "refusal '%s': wanted exit 1 and '%s', got status %d: %s\n", mode, want, st, out);
        exit(1);
    }
    printf("draft ops: %s", out);
}

int main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "--child")) {
        const int bogus = !strncmp(argv[3], "nofile-", 7); // the file model_load would open does not exist: the refusal must come before it opens anything
        gguf *g = NULL;
        model *m = load_as(argv[2], bogus ? "/nonexistent/none.gguf" : argv[2], 1, !strcmp(argv[3], bogus ? "nofile-noops" : "noops"), &g);
        model_free(m);
        gguf_close(g);
        return 0; // loaded: the refusal did not happen
    }
    if (argc != 2) die("usage: test_draft_ops WORKDIR");
    mkdir(argv[1], 0777);
    char plain[512], head[512];
    snprintf(plain, sizeof plain, "%s/nomtp.gguf", argv[1]);
    snprintf(head, sizeof head, "%s/mtp.gguf", argv[1]);
    cfg c0 = config(0), c1 = config(1);
    write_model(plain, &c0);
    write_model(head, &c1);

    gguf *gm = NULL;
    model *m = load(plain, 0, 0, &gm);
    int tok[6] = {3, 9, 27, 14, 5, 40};
    float *lg = xaligned((size_t)model_n_vocab(m) * 4);
    model_decode(m, tok, 6, lg);
    model_decode(m, tok, 1, lg);
    for (int i = 0; i < model_n_vocab(m); i++) assert(isfinite(lg[i]));
    model_free(m);
    gguf_close(gm);
    puts("draft ops: a model without MTP tensors loads and decodes without drafting");

    refusal(plain, "ops", "--draft-max needs a model with one MTP block, found 0");
    refusal(head, "noops", "--draft-max needs draft operations, which architecture qwen4exp does not have");
    refusal(plain, "nofile-ops", "--draft-max needs a model with one MTP block, found 0"); // before the file is opened
    refusal(head, "nofile-noops", "--draft-max needs draft operations, which architecture qwen4exp does not have");

    m = load(head, 1, 0, &gm);
    model_decode(m, tok, 6, lg);
    const size_t HW = (size_t)model_h_width(m);
    float *h = xaligned(HW * 4), *dh = xaligned(HW * 4);
    memcpy(h, model_mtp_pending_h(m), HW * 4);
    model_mtp_step(m, 11, h, lg, dh);
    for (int i = 0; i < model_n_vocab(m); i++) assert(isfinite(lg[i]));
    model_mtp_rewind(m);
    free(h);
    free(dh);
    model_free(m);
    gguf_close(gm);
    puts("draft ops: with the ops and the block, the head loads and a draft step runs");

    // 5. the interplay of the head with reset, rollback and the checkpoint (the pending hidden state and the head's position)
    {
        m = load(head, 1, 0, &gm);
        const size_t D = (size_t)model_h_width(m);
        float *l1 = xaligned((size_t)model_n_vocab(m) * 4), *l2 = xaligned((size_t)model_n_vocab(m) * 4), *pend = xaligned(D * 4), *h2 = xaligned(D * 4);
        float *in = xaligned(D * 4), *out = xaligned(D * 4);
        for (size_t i = 0; i < D; i++) in[i] = 0.01f * (float)(i % 7) - 0.02f;
        // checkpoint: the pending hidden state is saved with the state and comes back with it
        model_decode(m, tok, 4, lg);
        model_state *st = model_state_new(m);
        model_state_save(m, st);
        memcpy(pend, model_mtp_pending_h(m), D * 4);
        model_decode(m, tok + 4, 2, lg);
        assert(memcmp(pend, model_mtp_pending_h(m), D * 4) != 0);
        assert(model_state_load(m, st));
        if (memcmp(pend, model_mtp_pending_h(m), D * 4)) { fprintf(stderr, "the pending hidden state was not restored by the checkpoint\n"); return 1; }
        // the head's position after the checkpoint is the main model's: a draft step equals that of a model that decoded the same 4 tokens
        model_mtp_step(m, 11, in, l1, out);
        gguf *gf = NULL;
        model *f = load(head, 1, 0, &gf);
        model_decode(f, tok, 4, lg);
        model_mtp_step(f, 11, in, l2, h2);
        if (memcmp(l1, l2, (size_t)model_n_vocab(m) * 4)) { fprintf(stderr, "a draft step after a checkpoint load differs from a fresh model's\n"); return 1; }
        // rollback: the head's position follows the main model's, with no model_mtp_rewind
        model_free(f);
        gguf_close(gf);
        f = load(head, 1, 0, &gf);
        model_decode(f, tok, 4, lg);
        model_decode(m, tok, 2, lg);
        model_state_free(st);
        model_free(m);
        gguf_close(gm);
        m = load(head, 1, 0, &gm);
        model_decode(m, tok, 4, lg);
        model_decode_rows(m, tok + 4, 2, 2, 2);
        {
            float *rows = xaligned(2 * D * 4);
            memcpy(rows, model_row_h(m, 0), D * 4);
            memcpy(rows + D, model_row_h(m, 1), D * 4);
            model_mtp_catchup(m, tok + 4, rows, 2, rows + D); // the head is two positions ahead
            free(rows);
        }
        model_rollback(m, 2);
        model_mtp_step(m, 11, in, l1, out);
        model_mtp_step(f, 11, in, l2, h2);
        if (memcmp(l1, l2, (size_t)model_n_vocab(m) * 4)) { fprintf(stderr, "a draft step after model_rollback differs from a model that never decoded the rolled-back tokens\n"); return 1; }
        // reset: position 0 and the pending hidden state cleared
        model_reset(m);
        for (size_t i = 0; i < D; i++) assert(model_mtp_pending_h(m)[i] == 0.0f);
        model_free(f);
        gguf_close(gf);
        model_free(m);
        gguf_close(gm);
        puts("draft ops: the pending hidden state and the head's position follow reset, rollback and the checkpoint");

        // the bench fill moves the head's position with the main model's: a draft step right after it equals one after an explicit rewind
        gguf *ga = NULL, *gb = NULL;
        model *a = load(head, 1, 0, &ga), *b = load(head, 1, 0, &gb);
        model_decode(a, tok, 4, lg);
        model_decode(b, tok, 4, lg);
        model_bench_fill_context(a, 10);
        model_bench_fill_context(b, 10);
        model_mtp_rewind(b);
        model_mtp_step(a, 11, in, l1, out);
        model_mtp_step(b, 11, in, l2, h2);
        if (memcmp(l1, l2, (size_t)model_n_vocab(a) * 4)) { fprintf(stderr, "a draft step after model_bench_fill_context is not at the filled position\n"); return 1; }
        model_free(a);
        gguf_close(ga);
        model_free(b);
        gguf_close(gb);
        free(l1); free(l2); free(pend); free(h2); free(in); free(out);
        puts("draft ops: the bench context fill carries the head's position");
    }
    free(lg);
    free_ref(&c0);
    free_ref(&c1);
    puts("draft_ops: PASS");
    return 0;
}
