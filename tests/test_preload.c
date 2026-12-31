// The hot-list preload of the expert cache (E5.6) on a synthetic model, no model file: the list is loaded and checked against the model's dimensions; the plan takes the highest counts
// first while the pool has free slots and never evicts (a prompt that came first keeps its experts); it works in chunks (a step returns 1 while there is more), can be cancelled, and dies
// inside a decode (the GPU is not idle). Usage: test_preload WORKDIR
#define _GNU_SOURCE
#include "governor.h"
#include "model.h"
#include "model_impl.h"
#include "util.h"

#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "synth_gguf.h"

static cfg config(void) { return (cfg){.n_layer = 4, .n_expert = 6, .n_used = 3, .H = 8, .HK = 2, .Dh = 32, .salt = 5, .vocab = 64, .D = 64, .F = 32, .Fs = 32}; }

static model *load(const char *path, gguf **gp) {
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 64, .n_ubatch = 16, .expert_cache_bytes = (size_t)64 << 20, .n_threads = 2};
    model *m = model_load(path, g, &p);
    if (gp) *gp = g;
    return m;
}

typedef struct { int il, e, count; } hot;
static const hot LIST[] = {{0, 3, 50}, {0, 1, 40}, {1, 2, 45}, {1, 5, 30}, {2, 0, 60}, {2, 4, 20}, {3, 1, 55}, {3, 3, 10}, {3, 5, 5}, {0, 5, 1}, {1, 0, 2}, {2, 1, 3}, {3, 0, 4}, {2, 2, 6}};

static void write_list(const char *path, const char *header) {
    FILE *f = fopen(path, "w");
    assert(f);
    fputs(header, f);
    for (size_t i = 0; i < sizeof LIST / sizeof *LIST; i++) fprintf(f, "%d %d %d\n", LIST[i].il, LIST[i].e, LIST[i].count);
    fclose(f);
}

// Is the expert resident? (an acquire that hits does not change the cache; a miss loads it, so ask only once per expert and after the checks that need the cache as it was)
static int resident(model *m, int il, int e) {
    expert_cache *c = m->caches[m->layer_cache[il]];
    const expert_stats a = ec_stats(c);
    expert_ptrs p;
    int id = e;
    ec_acquire(c, m->layer_visit0[il], &id, 1, 0, &p);
    ec_release(c);
    return ec_stats(c).hits == a.hits + 1;
}

static int tick_calls_step;
static model *g_m;
static void tick_step(void *ctx) { (void)ctx; tick_calls_step++; model_preload_step(g_m, 2); }

int main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "--decode-child")) { // a step inside a decode must die with the message
        gguf *gm = NULL;
        g_m = load(argv[2], &gm);
        char err[PATH_MAX + 256]; // the messages carry the list's path
        assert(!model_hot_list_load(g_m, argv[3], err, sizeof err));
        model_preload_start(g_m);
        model_set_tick(g_m, tick_step, NULL);
        const int tok[2] = {3, 9};
        float *lg = xaligned((size_t)model_n_vocab(g_m) * 4);
        model_decode(g_m, tok, 2, lg);
        free(lg);
        model_free(g_m);
        gguf_close(gm);
        return 0;
    }
    if (argc != 2) die("usage: test_preload WORKDIR");
    mkdir(argv[1], 0777);
    char path[PATH_MAX], list[PATH_MAX], bad[PATH_MAX];
    snprintf(path, sizeof path, "%s/pre.gguf", argv[1]);
    snprintf(list, sizeof list, "%s/pre.list", argv[1]);
    snprintf(bad, sizeof bad, "%s/bad.list", argv[1]);
    cfg c = config();
    write_model(path, &c);
    char err[PATH_MAX + 256]; // the messages carry the list's path

    // the list is checked against the model: dimensions, an empty or missing list
    write_list(bad, "# layers 40 experts 256\n");
    gguf *gm = NULL;
    model *m = load(path, &gm);
    assert(model_hot_list_load(m, bad, err, sizeof err) == -1 && strstr(err, "another layer or expert count"));
    assert(model_hot_list_load(m, "/nonexistent/list", err, sizeof err) == -1);
    FILE *f = fopen(bad, "w");
    fputs("# layers 4 experts 6\n", f);
    fclose(f);
    assert(model_hot_list_load(m, bad, err, sizeof err) == -1 && strstr(err, "lists no experts"));
    assert(model_preload_step(m, 2) == 0 && "nothing armed: nothing to do");
    puts("preload: a list for other dimensions, a missing one and an empty one are refused");

    // a pool of 10 of the 24 slots: the 10 highest counts load, in chunks, nothing is evicted; the others stay out
    const size_t sl = model_expert_stats(m).pool_bytes / 24;
    model_set_cache_budget(m, 10 * sl);
    assert(model_expert_stats(m).pool_bytes == 10 * sl);
    write_list(list, "# layers 4 experts 6\n# any other comment line\n");
    assert(model_hot_list_load(m, list, err, sizeof err) == 0);
    assert(model_preload_step(m, 2) == 0 && "loaded but not started: nothing happens");
    model_preload_start(m);
    int steps = 0;
    while (model_preload_step(m, 2)) steps++;
    assert(steps >= 5 && "ten experts in chunks of at most two");
    assert(model_preload_loaded(m) == 10 * sl);
    const expert_stats s = model_expert_stats(m);
    assert(s.used_bytes == 10 * sl && s.evictions == 0 && s.misses == 10 && "ten loads into free slots, none evicted");
    static const int top10[][2] = {{2, 0}, {3, 1}, {0, 3}, {1, 2}, {0, 1}, {1, 5}, {2, 4}, {3, 3}, {2, 2}, {3, 5}};
    for (int i = 0; i < 10; i++) assert(resident(m, top10[i][0], top10[i][1]) && "the ten highest counts are resident");
    assert(!resident(m, 3, 0) && "a lower count is not (this acquire loads it: asked last)");
    assert(model_preload_step(m, 2) == 0 && "done stays done");
    model_free(m);
    gguf_close(gm);
    puts("preload: the highest counts load first into free slots only, in chunks, nothing is evicted");

    // a prompt that came first keeps its experts: the preload takes the slots that are free
    m = load(path, &gm);
    model_set_cache_budget(m, 10 * sl);
    float *lg = xaligned((size_t)model_n_vocab(m) * 4);
    const int tok[6] = {3, 9, 27, 14, 5, 40};
    model_decode(m, tok, 6, lg);
    const expert_stats before = model_expert_stats(m);
    assert(before.used_bytes > 0 && before.used_bytes <= 10 * sl);
    assert(model_hot_list_load(m, list, err, sizeof err) == 0);
    model_preload_start(m);
    while (model_preload_step(m, 3)) {}
    const expert_stats after = model_expert_stats(m);
    assert(after.used_bytes <= 10 * sl && after.evictions == before.evictions && "the preload fills free slots, it evicts nothing");
    assert(model_preload_loaded(m) <= 10 * sl - before.used_bytes);
    model_free(m);
    gguf_close(gm);
    puts("preload: after a prompt only the free slots are filled");

    // a prompt that comes while the preload is going (the plan is made, a chunk is done): the experts it loads take free slots, the rest of the preload evicts nothing
    m = load(path, &gm);
    model_set_cache_budget(m, 10 * sl);
    assert(model_hot_list_load(m, list, err, sizeof err) == 0);
    model_preload_start(m);
    assert(model_preload_step(m, 2) == 1);
    model_decode(m, tok, 6, lg);
    const expert_stats mid = model_expert_stats(m);
    while (model_preload_step(m, 3)) {}
    assert(model_expert_stats(m).evictions == mid.evictions && model_expert_stats(m).used_bytes <= 10 * sl && "a prompt in the middle of the preload: nothing is evicted by it");
    free(lg);
    model_free(m);
    gguf_close(gm);
    puts("preload: a prompt in the middle of the preload keeps its experts");

    // an idle release during the preload ends it: what was loaded is given back with the cache, the regrow does not run the preload again
    m = load(path, &gm);
    model_set_cache_budget(m, 10 * sl);
    assert(model_hot_list_load(m, list, err, sizeof err) == 0);
    model_preload_start(m);
    assert(model_preload_step(m, 2) == 1);
    const size_t loaded_before = model_preload_loaded(m);
    assert(model_release_cache(m, 0) != (size_t)-1);
    assert(model_preload_step(m, 2) == 0 && "released while the preload runs: it ends");
    model_regrow_start(m);
    model_regrow_wait(m);
    const expert_stats regrown = model_expert_stats(m);
    assert(model_preload_step(m, 2) == 0 && model_preload_step(m, 2) == 0 && "the regrow does not run the preload again");
    assert(model_preload_loaded(m) == loaded_before && model_expert_stats(m).used_bytes == regrown.used_bytes && model_expert_stats(m).misses == regrown.misses && "nothing was loaded again");
    model_free(m);
    gguf_close(gm);
    puts("preload: an idle release ends the preload and the regrow does not run it again");

    // with the governor: scripted readings (calm for 3 s, then pressure), every tick's budget applied as the interactive run does; the preload fills only free slots under the
    // budget in force, so the cache never holds more than the budget and never evicts for it
    snprintf(bad, sizeof bad, "%s/gov.script", argv[1]);
    FILE *sf = fopen(bad, "w");
    assert(sf);
    fputs("0 8192 0\n3 1024 0\n", sf);
    fclose(sf);
    setenv("SLUICE_TEST_GOV_SCRIPT", bad, 1);
    m = load(path, &gm);
    model_set_cache_budget(m, 24 * sl);
    assert(model_hot_list_load(m, list, err, sizeof err) == 0);
    model_preload_start(m);
    governor gv;
    gov_init(&gv, (size_t)1 << 30, 4 * sl, 24 * sl);
    const double T0 = 1000;
    double t = 0;
    size_t budget = 24 * sl;
    int pressured = 0;
    int more;
    do {
        const unsigned long long ev0 = (unsigned long long)model_expert_stats(m).evictions;
        more = model_preload_step(m, 1);
        assert((unsigned long long)model_expert_stats(m).evictions == ev0 && "a preload step evicts nothing, whatever the budget");
        t += 1;
        gov_reading rd = {.now = T0 + t, .non_cache = 0};
        gov_read_system(&rd);
        const size_t b = gov_update(&gv, &rd);
        if (b != budget && b >= 4 * sl && b <= 24 * sl) { budget = b; model_set_cache_budget(m, b); }
        if (rd.mem_available < ((size_t)2 << 30)) pressured = 1;
        const expert_stats cur = model_expert_stats(m);
        assert(cur.used_bytes <= cur.pool_bytes && cur.pool_bytes <= 24 * sl && "the preload stays inside the pool the governor set");
    } while (more);
    const expert_stats fin = model_expert_stats(m);
    assert(pressured && gv.shrinks > 0 && fin.pool_bytes < 24 * sl && "the scripted pressure shrank the budget during the preload");
    assert(fin.used_bytes <= fin.pool_bytes && fin.used_bytes <= model_preload_loaded(m));
    unsetenv("SLUICE_TEST_GOV_SCRIPT");
    model_free(m);
    gguf_close(gm);
    puts("preload: with the governor on the preload stays inside the budget it applies");

    // cancel: the chunk done stays, nothing more happens
    m = load(path, &gm);
    model_set_cache_budget(m, 10 * sl);
    assert(model_hot_list_load(m, list, err, sizeof err) == 0);
    model_preload_start(m);
    assert(model_preload_step(m, 2) == 1);
    model_preload_cancel(m);
    assert(model_preload_step(m, 2) == 0 && model_preload_loaded(m) == 2 * sl);
    model_free(m);
    gguf_close(gm);
    free_ref(&c);
    puts("preload: a cancelled preload keeps what it loaded and stops");

    // a step inside a decode dies (a child: the GPU is not idle)
    const pid_t pid = fork();
    if (pid == 0) {
        if (!freopen("/dev/null", "w", stderr)) _exit(126); // the parent fails on 126
        execl(argv[0], argv[0], "--decode-child", path, list, (char *)NULL);
        _exit(127);
    }
    int st = 0;
    assert(pid > 0 && waitpid(pid, &st, 0) == pid && WIFEXITED(st));
    assert(WEXITSTATUS(st) != 126 && "the child could not send stderr to /dev/null");
    assert(WEXITSTATUS(st) != 0 && "a preload step inside a decode dies");
    puts("preload: a step inside a decode dies");
    puts("test_preload: PASS");
    return 0;
}
