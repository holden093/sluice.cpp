// A prompt-cache file written by an earlier build still loads, and gives what a fresh decode gives. The file under tests/data was written by the 698f758 build
// (the build before the state descriptors and the visit-ordered expert cache) for a small random GGUF that this test writes itself (tests/synth_gguf.h: the
// same file every time, so the file's model identity matches) and a fixed 20-token prompt. No model file needed.
//   test_cache_compat WORKDIR FIXTURE.pc FIXTURE.logits          checks: the build under test loads the file and reuses its cells and checkpoints
//   test_cache_compat --write WORKDIR OUT.pc OUT.logits          writes the fixture (run with the build the fixture should come from)
#define _GNU_SOURCE
#include "model.h"
#include "prompt_cache.h"
#include "synth_gguf.h"

#include <sys/stat.h>

enum { N_PROMPT = 20, INTERVAL = 8 };
#define BUDGET ((size_t)256 << 10) // a few checkpoints: the file stays small

static cfg config(void) { return (cfg){.n_layer = 4, .n_expert = 6, .n_used = 3, .H = 8, .HK = 2, .Dh = 32, .salt = 5, .vocab = 64, .D = 64, .F = 32, .Fs = 32}; }

static model *load(const char *path, gguf **g) {
    *g = gguf_open(path);
    model_params p = {.n_ctx = 64, .n_ubatch = 16, .expert_cache_bytes = (size_t)64 << 20, .n_threads = 2};
    return model_load(path, *g, &p);
}

// The logits agree up to the float noise of a different batching (resuming from a checkpoint decodes the tail in other batches): 1e-3 of the peak, same top token.
static int close_logits(const float *a, const float *b, size_t n) {
    double worst = 0, peak = 0;
    size_t ta = 0, tb = 0;
    for (size_t i = 0; i < n; i++) {
        worst = fmax(worst, fabs((double)a[i] - (double)b[i]));
        peak = fmax(peak, fabs((double)b[i]));
        if (a[i] > a[ta]) ta = i;
        if (b[i] > b[tb]) tb = i;
    }
    if (ta != tb || worst > 1e-3 * peak) {
        fprintf(stderr, "logits differ: max diff %g of peak %g, top token %zu against %zu\n", worst, peak, ta, tb);
        return 0;
    }
    return 1;
}

static void prompt(int *ids, int changed_tail) {
    for (int i = 0; i < N_PROMPT; i++) ids[i] = (i * 7 + 3) % 64;
    for (int i = N_PROMPT - changed_tail; i < N_PROMPT; i++) ids[i] = (ids[i] + 17) % 64;
}

int main(int argc, char **argv) {
    const int write = argc == 5 && !strcmp(argv[1], "--write");
    if (!write && argc != 4) die("usage: test_cache_compat WORKDIR FIXTURE.pc FIXTURE.logits | --write WORKDIR OUT.pc OUT.logits");
    const char *dir = argv[write ? 2 : 1], *pc_file = argv[write ? 3 : 2], *logits_file = argv[write ? 4 : 3];
    mkdir(dir, 0777);
    char path[512];
    snprintf(path, sizeof path, "%s/cache_compat.gguf", dir);
    cfg c = config();
    write_model(path, &c);
    gguf *g;
    model *m = load(path, &g);
    // The file's identity is a hash of the whole (small) GGUF, whose float weights a compiler that fuses multiply-adds (-ffp-contract) rounds in the last place
    // differently: the check uses the identity the file carries (bytes 24..31 of its header) instead of this build's own, which the writing run in the same
    // build gives (tests/test_cache_compat.c --write). The file format, cells and checkpoints are what the test is about.
    uint64_t identity = gguf_identity(g);
    if (!write) {
        FILE *h = fopen(pc_file, "rb");
        uint8_t hdr[32];
        assert(h && fread(hdr, 1, sizeof hdr, h) == sizeof hdr);
        fclose(h);
        memcpy(&identity, hdr + 24, 8);
    }
    int ids[N_PROMPT];
    prompt(ids, 0);
    float *lg = xaligned((size_t)model_n_vocab(m) * 4), *want = xaligned((size_t)model_n_vocab(m) * 4);
    const size_t nv = (size_t)model_n_vocab(m);
    prompt_cache *pc = pc_create(m, BUDGET, INTERVAL);

    if (write) {
        remove(pc_file);
        const int reused = pc_decode_prompt(pc, ids, N_PROMPT, 16, lg);
        assert(reused == 0);
        pc_save(pc, pc_file, identity);
        FILE *f = fopen(logits_file, "wb");
        assert(f && fwrite(lg, 4, nv, f) == nv);
        fclose(f);
        printf("wrote %s and %s (%zu logits)\n", pc_file, logits_file, nv);
        return 0;
    }

    FILE *f = fopen(logits_file, "rb");
    assert(f && fread(want, 4, nv, f) == nv);
    fclose(f);
    const char *why = pc_load(pc, pc_file, identity);
    if (why) {
        fprintf(stderr, "the prompt-cache file written by the earlier build was refused: %s\n", why);
        return 1;
    }
    assert(pc_n_checkpoints(pc) >= 2);
    // the same prompt: resumes from the last checkpoint, reuses the cells before it, and gives the logits the writing build gave
    const int reused = pc_decode_prompt(pc, ids, N_PROMPT, 16, lg);
    if (reused < INTERVAL * 2) {
        fprintf(stderr, "the file's cells and checkpoints were not reused: %d of %d tokens\n", reused, N_PROMPT);
        return 1;
    }
    if (!close_logits(lg, want, nv)) return 1;
    printf("cache compat: the earlier build's file loads (%d checkpoints), %d of %d tokens are reused, the logits are the writing build's (to float noise)\n", pc_n_checkpoints(pc), reused, N_PROMPT);

    // a changed ending resumes from an earlier checkpoint and equals a decode without any cache
    int ids2[N_PROMPT];
    prompt(ids2, 4);
    pc_free(pc);
    model_free(m);
    gguf_close(g);
    m = load(path, &g);
    pc = pc_create(m, BUDGET, INTERVAL);
    assert(!pc_load(pc, pc_file, identity));
    const int reused2 = pc_decode_prompt(pc, ids2, N_PROMPT, 16, lg);
    assert(reused2 >= INTERVAL && reused2 < N_PROMPT - 3);
    model *fresh = load(path, &g);
    model_decode(fresh, ids2, 16, want);
    model_decode(fresh, ids2 + 16, N_PROMPT - 16, want);
    if (!close_logits(lg, want, nv)) return 1;
    printf("cache compat: with the last 4 tokens changed, %d tokens are reused and the logits equal a decode without the cache\n", reused2);
    puts("cache_compat: PASS");
    return 0;
}
