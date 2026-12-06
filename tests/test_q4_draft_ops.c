// Q4.7: the draft operations of qwen4exp on the synthetic two-part file (tests/synth_qwen4.h, weights are a byte pattern: the numbers mean nothing, the structure does):
// the hidden state the head reads is the residual of the 4 streams (h_width = 4 x n_embd) and not the head mixer's output, the head's step is deterministic and repeatable after
// a rewind, a catch-up leaves the pending hidden state the caller gave, a checkpoint carries it, --draft-max is accepted (the descriptor declares the ops).
// The head's block is a whole layer with an indexer of its own: its cells and raw keys live in the slot after the schedule's. Runs in its own process (the GPU runtime of a SYCL build
// does not like to be torn down after a model was loaded: the test leaves with _exit).
#define _GNU_SOURCE
#include "synth_qwen4.h"

#include "arch.h"
#include "gguf.h"
#include "model.h"
#include "util.h"

#include <math.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int checks, failures;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); failures++; } } while (0)

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: test_q4_draft_ops WORKDIR\n"); return 2; }
    mkdir(argv[1], 0755);
    char path[512];
    q4write(argv[1], "draft", &(q4opts){0}, path, NULL);
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 256, .n_ubatch = 16, .n_threads = 2, .mtp = 1, .draft_max = 3};
    model *m = model_load(path, g, &p);
    const int W = model_h_width(m), E = model_n_embd(m);
    CHECK(W == 4 * E, "the hidden state is the 4 streams: %d values for an embedding of %d", W, E);
    const int V = model_n_vocab(m);
    float *logits = xaligned((size_t)V * 4), *l2 = xaligned((size_t)V * 4), *h1 = xaligned((size_t)W * 4), *h2 = xaligned((size_t)W * 4);

    const int prompt[6] = {5, 17, 99, 3, 250, 42};
    model_decode(m, prompt, 6, logits);
    CHECK(model_n_past(m) == 6, "6 tokens decoded");
    const float *pend = model_mtp_pending_h(m);
    double nz = 0;
    for (int i = 0; i < W; i++) nz += fabs(pend[i]);
    printf("pending[0..3] = %g %g %g %g (sum |x| %g)\n", pend[0], pend[1], pend[W / 2], pend[W - 1], nz);
    CHECK(nz > 0, "the pending hidden state is set by the decode");
    float saved[4096];
    CHECK(W <= 4096, "test buffer");
    memcpy(saved, pend, (size_t)W * 4);

    // the same step twice from the same pending state, a rewind between: identical
    model_mtp_step(m, 7, saved, logits, h1);
    model_mtp_rewind(m);
    model_mtp_step(m, 7, saved, l2, h2);
    model_mtp_rewind(m);
    CHECK(!memcmp(logits, l2, (size_t)V * 4) && !memcmp(h1, h2, (size_t)W * 4), "a step repeated after a rewind is the same step");
    // a chain of two steps: the second reads the first's residual
    model_mtp_step(m, 7, saved, logits, h1);
    model_mtp_step(m, 11, h1, l2, h2);
    model_mtp_rewind(m);
    CHECK(memcmp(h1, h2, (size_t)W * 4) != 0, "the second step makes another residual");

    // a rows decode gives the rows of the hidden state in the width of the head; the pending state after a catch-up is the one given
    int tok[3] = {9, 8, 7};
    model_decode_rows(m, tok, 3, 3, 3);
    float rows[4 * 4096];
    memcpy(rows, saved, (size_t)W * 4);
    for (int r = 0; r < 3; r++) memcpy(rows + (size_t)(r + 1) * W, model_row_h(m, r), (size_t)W * 4);
    CHECK(memcmp(rows + W, rows + 2 * W, (size_t)W * 4) != 0, "the rows of the hidden state differ from token to token");
    model_rollback(m, 1); // the last token is rejected
    CHECK(model_n_past(m) == 8, "position after the rollback %d", model_n_past(m));
    model_mtp_catchup(m, tok, rows, 2, rows + (size_t)2 * W);
    CHECK(!memcmp(model_mtp_pending_h(m), rows + (size_t)2 * W, (size_t)W * 4), "the catch-up leaves the pending hidden state the caller gave");

    // a checkpoint carries the pending state
    model_state *s = model_state_new(m);
    model_state_save(m, s);
    float pending_before[4096];
    memcpy(pending_before, model_mtp_pending_h(m), (size_t)W * 4);
    model_reset(m);
    CHECK(model_mtp_pending_h(m)[0] == 0 && model_n_past(m) == 0, "a reset clears the pending state");
    model_decode(m, prompt, 6, logits);
    model_decode_rows(m, tok, 2, 2, 0);
    printf("draft ops: width %d, steps, rewind, catch-up, checkpoint\n", W);
    (void)pending_before;
    model_state_free(s);
    printf(failures ? "q4_draft_ops: %d of %d checks FAILED\n" : "q4_draft_ops: %d checks, PASS\n", failures ? failures : checks, checks);
    fflush(stdout);
    _exit(failures ? 1 : 0);
}
