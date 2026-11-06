// Prompt reuse and its cache file, on the real model. Usage: test_prompt_cache model.gguf
#define _GNU_SOURCE
#include "gguf.h"
#include "model.h"
#include "prompt_cache.h"
#include "util.h"

#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { N_PROMPT = 96, UBATCH = 16, INTERVAL = 16 };
static const uint64_t ID = 0x1234;

static int nv;

static void expect_close(const char *what, const float *a, const float *b) {
    float worst = 0, peak = 0;
    int top_a = 0, top_b = 0;
    for (int i = 0; i < nv; i++) {
        const float d = fabsf(a[i] - b[i]);
        if (d > worst) worst = d;
        if (fabsf(b[i]) > peak) peak = fabsf(b[i]);
        if (a[i] > a[top_a]) top_a = i;
        if (b[i] > b[top_b]) top_b = i;
    }
    printf("%-34s max diff %.3g of peak %.3g\n", what, (double)worst, (double)peak);
    if (top_a != top_b || worst > 1e-3f * peak) die("%s: results differ", what);
}

static void patch_file(const char *path, uint64_t off) {
    int fd = open(path, O_RDWR);
    assert(fd >= 0);
    uint8_t b;
    assert(pread(fd, &b, 1, (off_t)off) == 1);
    b ^= 0x40;
    assert(pwrite(fd, &b, 1, (off_t)off) == 1);
    close(fd);
}

static void copy_file(const char *from, const char *to) {
    char cmd[8400];
    snprintf(cmd, sizeof cmd, "cp --sparse=always '%s' '%s'", from, to);
    assert(system(cmd) == 0);
}

static void expect_refused(model *m, const char *path, uint64_t identity, const char *what) {
    prompt_cache *c = pc_create(m, (size_t)1 << 30, INTERVAL);
    const char *err = pc_load(c, path, identity);
    printf("%-34s %s\n", what, err ? err : "ACCEPTED");
    if (!err) die("%s: a bad cache was accepted", what);
    assert(pc_n_checkpoints(c) == 0);
    pc_free(c);
}

int main(int argc, char **argv) {
    if (argc != 2) die("usage: test_prompt_cache model.gguf");
    gguf *g = gguf_open(argv[1]);
    model_params p = {.n_ctx = 256, .n_ubatch = UBATCH, .expert_cache_bytes = (size_t)4096 << 20, .n_threads = 8};
    model *m = model_load(argv[1], g, &p);
    nv = model_n_vocab(m);
    float *direct = xaligned((size_t)nv * 4), *got = xaligned((size_t)nv * 4);

    char path[4096], bad[4100];
    snprintf(path, sizeof path, "%s.pc.tmp", argv[0]);
    snprintf(bad, sizeof bad, "%s.bad", path);
    unlink(path);

    int a[N_PROMPT], b[N_PROMPT];
    for (int i = 0; i < N_PROMPT; i++) a[i] = b[i] = 1000 + 37 * i;
    for (int i = 80; i < N_PROMPT; i++) b[i] += 5; // the final part changes

    // Reference: prompt b from scratch, with no cache.
    for (int i = 0; i < N_PROMPT; i += UBATCH) model_decode(m, b + i, UBATCH, direct);
    model_reset(m);
    model_set_history(m, NULL, 0);

    prompt_cache *c = pc_create(m, (size_t)1 << 30, INTERVAL);
    assert(pc_decode_prompt(c, a, N_PROMPT, UBATCH, got) == 0);
    assert(pc_n_checkpoints(c) > 0);

    // Only the changed part is decoded.
    int reused = pc_decode_prompt(c, b, N_PROMPT, UBATCH, got);
    printf("reused %d of %d, change at 80\n", reused, N_PROMPT);
    assert(reused == 80);
    expect_close("reuse after a changed ending", got, direct);

    // An identical prompt reuses up to its last checkpoint before the final token.
    reused = pc_decode_prompt(c, b, N_PROMPT, UBATCH, got);
    assert(reused == 80);
    expect_close("same prompt again", got, direct);

    // A prefix extended by more tokens continues from the live state.
    reused = pc_decode_prompt(c, b, 64, UBATCH, got);
    assert(reused == 48);
    int extended[N_PROMPT];
    memcpy(extended, b, sizeof b);
    reused = pc_decode_prompt(c, extended, N_PROMPT, UBATCH, got);
    assert(reused == 63 || reused == 64);
    expect_close("extend from the live state", got, direct);

    // The file: a new cache in the same process reuses after loading.
    uint64_t first = pc_save(c, path, ID);
    uint64_t second = pc_save(c, path, ID);
    printf("saved %llu bytes, then %llu\n", (unsigned long long)first, (unsigned long long)second);
    assert(first > 0 && second == 0);
    pc_free(c);

    model_reset(m);
    model_set_history(m, NULL, 0);
    c = pc_create(m, (size_t)1 << 30, INTERVAL);
    const char *err = pc_load(c, path, ID);
    if (err) die("load: %s", err);
    assert(pc_n_checkpoints(c) > 0);
    reused = pc_decode_prompt(c, b, N_PROMPT, UBATCH, got);
    assert(reused >= 80);
    expect_close("reuse after loading the file", got, direct);

    // A small change rewrites only the new cells and checkpoints.
    reused = pc_decode_prompt(c, a, N_PROMPT, UBATCH, got);
    uint64_t again = pc_save(c, path, ID);
    printf("after a changed ending, saved %llu of %llu bytes\n", (unsigned long long)again, (unsigned long long)first);
    assert(again > 0 && again < first);
    pc_free(c);

    // Refusals.
    expect_refused(m, path, ID + 1, "another model");
    copy_file(path, bad);
    patch_file(bad, 8);
    expect_refused(m, bad, ID, "changed version");
    copy_file(path, bad);
    patch_file(bad, 40);
    expect_refused(m, bad, ID, "corrupt header");
    copy_file(path, bad);
    patch_file(bad, 4096 + 8);
    expect_refused(m, bad, ID, "corrupt token history");
    struct stat st;
    assert(stat(path, &st) == 0);
    copy_file(path, bad);
    patch_file(bad, (uint64_t)st.st_size - 100);
    expect_refused(m, bad, ID, "corrupt KV cell");
    copy_file(path, bad);
    assert(truncate(bad, st.st_size - 5000) == 0);
    expect_refused(m, bad, ID, "truncated file");
    copy_file(path, bad);
    patch_file(bad, 4096 + (1 << 18) * 8 + 200);
    expect_refused(m, bad, ID, "corrupt checkpoint");

    // A missing file is simply an empty cache.
    unlink(bad);
    c = pc_create(m, (size_t)1 << 30, INTERVAL);
    assert(pc_load(c, bad, ID) == NULL && pc_n_checkpoints(c) == 0);
    pc_free(c);

    unlink(path);
    free(direct);
    free(got);
    model_free(m);
    gguf_close(g);
    puts("PASS");
    return 0;
}
