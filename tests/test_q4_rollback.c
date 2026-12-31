// Q4.7: the rollback of every state of qwen4exp when a draft is rejected, on the real model. After 4,000 tokens (the indexer keeps 512 of the 1,000 blocks, so its choice can differ) a batch of 64
// tokens is decoded with rollback points and rolled back:
//   1. the whole state (the checkpoint bytes: the DeltaNet and conv states of 30 layers, the n-gram conv history, the draft head's pending hidden state; and every KV cell with its
//      raw indexer key) has the same hash as before the batch;
//   2. the same batch decoded again gives the same logits, bit for bit;
//   3. a batch that differs from the first one from its second token on (what a rejected draft is replaced with), decoded after the rollback, gives the logits that the same batch
//      gives from a state loaded from the checkpoint taken before: no trace of the rejected tokens is left in any state.
// What this test cannot see: a pooled key of the indexer left stale by a rollback. Pooled keys only rank the blocks the attention reads, and a stale block of 4 cells rarely
// changes which blocks make the cut, so check 3 passes with such a fault (shown by the Q4.7 mutant). q4_idx guards it: it compares the pooled keys themselves after a rollback
// with those of a fresh run.
//   4. a partial rollback (1, half and all but one token of the batch) leaves the state that decoding only the kept tokens leaves, bit for bit (batches below 64 rows: batch invariance).
// usage: test_q4_rollback MODEL_PART1 ORACLE_DIR [IDS_FILE PRE [BATCH]]   (default p8k.ids, 4000 and 64; with other values a model with a smaller context: PRE + 208 ids are read)
// Q4_GPU=1 (Q4.9f): the same on the GPU (BATCH at most 63: the rows a GPU decode keeps rollback points for; PRE + BATCH + 8 within the GPU's attention reach). It exits 77 without a Level Zero GPU.
#define _GNU_SOURCE
#include "../src/model.h"
#include "../src/util.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int PRE = 4000; // tests/test_q4_rollback_tiny.sh: the tiny model has 700 prompt tokens and a sparse limit of 35 tokens, so 480
#define MAXNB 64
static int NB = 64;
static int checks, failures;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); failures++; } } while (0)

static uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const unsigned char *b = p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

// The hash of the whole state: the checkpoint and the cells of the context.
static uint64_t state_hash(model *m) {
    model_state *s = model_state_new(m);
    model_state_save(m, s);
    size_t bytes;
    const void *data = model_state_data(s, &bytes);
    uint64_t h = fnv(14695981039346656037ull, data, bytes);
    const int n = model_n_past(m);
    h = fnv(h, &n, sizeof n);
    char *cell = xmalloc(model_kv_cell_bytes(m));
    for (int c = 0; c < n; c++) {
        model_kv_cell_read(m, c, cell);
        h = fnv(h, cell, model_kv_cell_bytes(m));
    }
    free(cell);
    model_state_free(s);
    return h;
}

static void decode_logits(model *m, const int *tok, int n, int keep, float *out) {
    model_decode_rows(m, tok, n, n, keep);
    for (int r = 0; r < n; r++) model_row_logits(m, r, out + (size_t)r * (size_t)model_n_vocab(m));
}

int main(int argc, char **argv) {
    if (argc != 3 && argc != 5 && argc != 6) { fprintf(stderr, "usage: test_q4_rollback MODEL ORACLE_DIR [IDS_FILE PRE [BATCH]]\n"); return 2; }
    const int gpu = getenv("Q4_GPU") != NULL;
    if (argc == 6) NB = atoi(argv[5]);
    if (NB < 2 || NB > MAXNB || (gpu && NB > 63)) { fprintf(stderr, "a batch of %d is out of range\n", NB); return 2; }
    char path[700];
    snprintf(path, sizeof path, "%s/%s", argv[2], argc >= 5 ? argv[3] : "p8k.ids");
    if (argc >= 5) PRE = atoi(argv[4]);
    if (PRE < (gpu ? 8 : 64) || PRE > 4000) { fprintf(stderr, "PRE %d is out of range\n", PRE); return 2; }
    FILE *f = fopen(path, "r");
    if (!f) {
        if (errno == ENOENT) { printf("no %s: skipped\n", path); return 77; }
        die("open %s", path);
    }
    int ids[4300], n_ids = 0;
    while (n_ids < 4300 && fscanf(f, "%d", &ids[n_ids]) == 1) n_ids++;
    fclose(f);
    if (n_ids < PRE + 208) die("%s has %d ids, PRE %d needs %d", path, n_ids, PRE, PRE + 208);

    gguf *g = gguf_open(argv[1]);
    model_params mp = {.n_ctx = PRE + 400, .n_ubatch = 512, .expert_cache_bytes = (size_t)6 << 30, .n_threads = 8, .mtp = 1, .draft_max = 4, .gpu = gpu};
    model *m = model_load(argv[1], g, &mp);
    if (gpu && !model_on_gpu(m)) { printf("no Level Zero GPU (the model decodes on the CPU): skipped\n"); return 77; }
    const size_t V = (size_t)model_n_vocab(m);
    for (int i = 0; i < PRE; i += 512) model_decode_rows(m, ids + i, i + 512 < PRE ? 512 : PRE - i, 1, 0);
    CHECK(model_n_past(m) == PRE, "position %d", model_n_past(m));
    model_state *s0 = model_state_new(m);
    model_state_save(m, s0);
    const uint64_t h0 = state_hash(m);

    int a[MAXNB], b[MAXNB];
    for (int i = 0; i < NB; i++) { a[i] = ids[PRE + i]; b[i] = i ? ids[PRE + 100 + i] : a[0]; }
    float *la = xmalloc((size_t)NB * V * 4), *la2 = xmalloc((size_t)NB * V * 4), *lb = xmalloc((size_t)NB * V * 4), *lb2 = xmalloc((size_t)NB * V * 4);

    decode_logits(m, a, NB, NB, la);
    CHECK(model_n_past(m) == PRE + NB, "position after the batch %d", model_n_past(m));
    model_rollback(m, NB);
    CHECK(model_n_past(m) == PRE, "position after the rollback %d", model_n_past(m));
    CHECK(state_hash(m) == h0, "the state after the rollback of a whole batch is the one before it");
    decode_logits(m, a, NB, NB, la2);
    CHECK(!memcmp(la, la2, (size_t)NB * V * 4), "the same batch after a rollback gives the same logits");
    model_rollback(m, NB);

    // 4: a partly accepted batch
    const int cut[3] = {1, NB / 2, NB - 1};
    for (int k = 0; k < 3; k++) {
        const int j = cut[k]; // tokens taken back
        decode_logits(m, a, NB, NB, la2);
        model_rollback(m, j);
        const uint64_t partial = state_hash(m);
        CHECK(model_state_load(m, s0) == 1, "the checkpoint loads");
        decode_logits(m, a, NB - j, 0, lb2);
        CHECK(state_hash(m) == partial, "after %d of %d tokens are taken back the state is that of the %d kept tokens", j, NB, NB - j);
        CHECK(model_state_load(m, s0) == 1, "the checkpoint loads");
    }

    // other tokens from the second of the batch on (the first is the same: its row cannot depend on the others), then eight more tokens that read the blocks the batch completed:
    // the indexer pooled the first batch's blocks and must have made them again
    float *lc = xmalloc(8 * V * 4), *lc2 = xmalloc(8 * V * 4);
    int c[8];
    for (int i = 0; i < 8; i++) c[i] = ids[PRE + 200 + i];
    decode_logits(m, b, NB, NB, lb);
    CHECK(!memcmp(la, lb, V * 4), "the first row of a batch does not depend on the tokens after it");
    CHECK(memcmp(la + V, lb + V, V * 4) != 0, "the other tokens give other logits");
    decode_logits(m, c, 8, 0, lc);
    CHECK(model_state_load(m, s0) == 1, "the checkpoint loads");
    decode_logits(m, b, NB, 0, lb2);
    decode_logits(m, c, 8, 0, lc2);
    CHECK(!memcmp(lb, lb2, (size_t)NB * V * 4), "after a rollback the batch of other tokens gives what it gives from the loaded checkpoint, bit for bit");
    CHECK(!memcmp(lc, lc2, 8 * V * 4), "and the tokens after it too: no conv history or cell of the rejected tokens is left");

    model_state_free(s0);
    printf(failures ? "q4_rollback: %d of %d checks FAILED\n" : "q4_rollback: %d checks, PASS\n", failures ? failures : checks, checks);
    return failures ? 1 : 0;
}
