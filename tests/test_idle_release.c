// Idle release of the expert cache on a synthetic model (E5.2), CPU path, no model file: model_release_cache shrinks every cache to the floor (never below one
// layer's experts) and a second release is refused; the governor's door (model_set_cache_budget) does not grow a released cache; the next decode regrows it first
// and its logits equal those of a model that never released; model_mem_report says the cache is given back; a release inside a decode dies (a child process
// with the test hook SLUICE_TEST_RELEASE_IN_DECODE). Usage: test_idle_release WORKDIR
#define _GNU_SOURCE
#include "model.h"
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

static cfg config(void) { return (cfg){.n_layer = 4, .n_expert = 6, .n_used = 3, .H = 8, .HK = 2, .Dh = 32, .salt = 5, .vocab = 64, .D = 64, .F = 32, .Fs = 32}; }

static model *load(const char *path) {
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 64, .n_ubatch = 16, .expert_cache_bytes = (size_t)64 << 20, .n_threads = 2};
    return model_load(path, g, &p);
}

static int same(const float *a, const float *b, int n) { return !memcmp(a, b, (size_t)n * sizeof(float)); }

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--decode-child")) { // the test hook releases inside the decode: it must die with the message
        model *m = load(argv[2]);
        const int tok[2] = {3, 9};
        float *lg = xaligned((size_t)model_n_vocab(m) * 4);
        model_decode(m, tok, 2, lg);
        return 0;
    }
    if (argc != 2) die("usage: test_idle_release WORKDIR");
    mkdir(argv[1], 0777);
    char path[512];
    snprintf(path, sizeof path, "%s/idle.gguf", argv[1]);
    cfg c = config();
    write_model(path, &c);
    const int tok[10] = {3, 9, 27, 14, 5, 40, 2, 31, 8, 19};
    model *a = load(path), *b = load(path);
    float *la = xaligned((size_t)model_n_vocab(a) * 4), *lb = xaligned((size_t)model_n_vocab(a) * 4);
    model_decode(a, tok, 6, la);
    model_decode(b, tok, 6, lb);
    assert(same(la, lb, model_n_vocab(a)));
    const expert_stats full = model_expert_stats(a);
    assert(full.pool_bytes > 0 && !model_cache_released(a));

    // release: to the smallest size (one layer's experts, 6 slots of the 24), refused a second time
    const size_t back = model_release_cache(a, 0);
    assert(back != (size_t)-1 && model_cache_released(a));
    const expert_stats low = model_expert_stats(a);
    const size_t slot = full.pool_bytes / 24; // 4 layers x 6 experts, one cache
    assert(low.pool_bytes < full.pool_bytes && low.pool_bytes == (size_t)6 * slot); // the floor: one layer's experts
    assert(model_release_cache(a, 0) == (size_t)-1); // already released: refused, nothing changed
    assert(model_expert_stats(a).pool_bytes == low.pool_bytes);
    printf("idle release: the cache shrank from %.1f KiB to its floor of %.1f KiB (one layer's experts), %zu KiB resident given back; a second release is refused\n",
           (double)full.pool_bytes / 1024, (double)low.pool_bytes / 1024, back >> 10);

    // the governor's door does not grow a released cache
    model_set_cache_budget(a, (size_t)64 << 20);
    assert(model_expert_stats(a).pool_bytes == low.pool_bytes);
    char rep[4096];
    model_mem_report(a, NULL, 0, rep, sizeof rep);
    assert(strstr(rep, "the expert cache is given back while idle"));
    puts("idle release: model_set_cache_budget (the governor) neither grows nor shrinks a released cache; the memory report says it is given back");

    // regrow: begin, wait, back to the size; the next decode equals a model that never released
    model_regrow_start(a);
    model_regrow_wait(a);
    assert(!model_cache_released(a) && model_expert_stats(a).pool_bytes == full.pool_bytes);
    assert(!strstr((model_mem_report(a, NULL, 0, rep, sizeof rep), rep), "given back while idle"));
    model_decode(a, tok + 6, 4, la);
    model_decode(b, tok + 6, 4, lb);
    assert(same(la, lb, model_n_vocab(a)));
    puts("idle release: regrown to the size before; the next decode gives the logits of a model that never released");

    // a decode regrows a released model by itself (no regrow call)
    model_release_cache(a, 0);
    model_reset(a);
    model_reset(b);
    model_decode(a, tok, 6, la);
    model_decode(b, tok, 6, lb);
    assert(!model_cache_released(a) && model_expert_stats(a).pool_bytes == full.pool_bytes && same(la, lb, model_n_vocab(a)));
    puts("idle release: a decode after a release regrows first, by itself, and gives the same logits");

    // a regrow that was begun and not awaited (a key, a command) does not stop a later release: the state follows the cache
    model *c2 = load(path);
    model_decode(c2, tok, 6, la);
    assert(model_release_cache(c2, 0) != (size_t)-1 && model_cache_given_back(c2));
    model_regrow_start(c2);
    assert(model_cache_released(c2) && !model_cache_given_back(c2)); // begun: the governor still leaves it alone, the UI no longer says "given back"
    model_regrow_start(c2); // a second start is harmless
    assert(model_release_cache(c2, 0) != (size_t)-1 && model_cache_given_back(c2) && model_expert_stats(c2).pool_bytes == low.pool_bytes);
    // a capped regrow (the governor's budget): at most 8 of the 24 slots
    model_regrow_start_to(c2, 8 * (full.pool_bytes / 24));
    model_regrow_wait(c2);
    assert(!model_cache_released(c2) && model_expert_stats(c2).pool_bytes == 8 * (full.pool_bytes / 24));
    puts("idle release: a regrow begun and not awaited does not block the next release; a regrow capped at the governor's budget restores at most that many slots");
    model_free(c2);
    model_free(a);
    model_free(b);

    // a release inside a decode dies
    int fds[2];
    assert(pipe(fds) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], 2);
        setenv("SLUICE_TEST_RELEASE_IN_DECODE", "1", 1);
        execl("/proc/self/exe", "test_idle_release", "--decode-child", path, (char *)NULL);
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
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 1 || !strstr(out, "model_release_cache inside a decode: the GPU is not idle")) {
        fprintf(stderr, "release inside a decode: wanted exit 1 and the message, got status %d: %s\n", st, out);
        return 1;
    }
    printf("idle release: a release inside a decode dies: %s", strstr(out, "model_release"));
    puts("idle_release: PASS");
    return 0;
}
