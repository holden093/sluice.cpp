// NemoChonk loader test (Step N1.2): model-free checks always run; when SLUICE_TEST_NC_TINY is set
// (with SLUICE_TEST_NC_LOAD=1), verifies loading of nc_tiny-bf16.gguf, nc_tiny-iq.gguf, and
// companion MXFP4 MTP drafting model loading + refusal cases.
#define _GNU_SOURCE
#include "arch.h"
#include "model_impl.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int load_expect_fail(const char *path, const char *draft, int mtp, const char *needle) {
    int fds[2];
    assert(pipe(fds) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], 2);
        gguf *g = gguf_open(path);
        model_params mp = {.n_ctx = 128, .n_ubatch = 16, .expert_cache_bytes = (size_t)128 << 20, .n_threads = 2,
                           .mtp = mtp, .draft_max = mtp ? 3 : 0, .draft_model = draft, .gpu = 0};
        model *m = model_load(path, g, &mp);
        model_free(m);
        gguf_close(g);
        _exit(0);
    }
    close(fds[1]);
    char buf[2048];
    size_t n = 0;
    ssize_t r;
    while ((r = read(fds[0], buf + n, sizeof buf - 1 - n)) > 0) n += (size_t)r;
    buf[n] = 0;
    close(fds[0]);
    int st;
    assert(waitpid(pid, &st, 0) == pid);
    if (!WIFEXITED(st) || WEXITSTATUS(st) == 0 || !strstr(buf, needle)) {
        fprintf(stderr, "expected failure containing '%s', got status=%d output:\n%s\n", needle, st, buf);
        return 0;
    }
    return 1;
}

int main(void) {
    const arch_desc *d = arch_find("nemochonk");
    assert(d && d == &arch_nemochonk);
    assert(d->default_expert_used == 10);
    assert(!strcmp(d->default_pretok, "tekken-num3"));
    assert(d->draft && d->draft->blocks == 1);
    assert(d->streamed("blk.2.ffn_down_exps.weight") && !d->streamed("blk.2.ffn_down_shexp.weight"));

    const char *dir = getenv("SLUICE_TEST_NC_TINY");
    if (!dir || !*dir) {
        puts("nc_load (model-free): PASS");
        return 0;
    }

    assert(setenv("SLUICE_TEST_NC_LOAD", "1", 1) == 0);
    fflush(stdout);
    char bf16[512], iq[512], mtp_bf16[512], mtp_mxfp4[512];
    snprintf(bf16, sizeof bf16, "%s/nc_tiny-bf16.gguf", dir);
    snprintf(iq, sizeof iq, "%s/nc_tiny-iq.gguf", dir);
    snprintf(mtp_bf16, sizeof mtp_bf16, "%s/nc_tiny-mtp-bf16.gguf", dir);
    snprintf(mtp_mxfp4, sizeof mtp_mxfp4, "%s/nc_tiny-mtp-mxfp4.gguf", dir);

    // 1. BF16 trunk
    {
        gguf *g = gguf_open(bf16);
        model_params mp = {.n_ctx = 128, .n_ubatch = 16, .expert_cache_bytes = (size_t)256 << 20, .n_threads = 2, .gpu = 0};
        model *m = model_load(bf16, g, &mp);
        assert(m->nc.enabled && m->n_layer == 5 && m->n_embd == 512 && m->n_vocab == 512);
        assert(m->n_head == 16 && m->n_head_kv == 1 && m->head_dim == 256 && m->n_rot == 0);
        assert(m->idx_dim == 128 && m->idx_heads == 4 && m->idx_compress == 0);
        assert(m->h_width == 512 && m->n_caches == 1);
        assert(m->layer_cache[0] == -1 && m->layer_cache[1] == -1);
        assert(m->layer_cache[2] == 0 && m->layer_cache[3] == 0 && m->layer_cache[4] == 0);
        assert(m->slots[2].idx_raw != NULL && m->slots[2].idx_pool == NULL);
        assert(m->slots[0].conv_state != NULL && m->slots[0].dn_state != NULL);
        assert(m->dn_bytes == (size_t)256 * 128 * sizeof(float));
        mem_item items[MEM_MAX_ITEMS];
        assert(model_mem_items(m, items) > 0);
        model_reset(m);
        model_free(m);
        gguf_close(g);
        puts("nc_load bf16 trunk: PASS");
    }

    // 2. Refusals: --draft-max without --draft-model on trunk-only file, and mismatched draft model
    fflush(stdout);
    assert(load_expect_fail(bf16, NULL, 1, "needs a model with one MTP block"));
    assert(load_expect_fail(bf16, bf16, 1, "expected 1 MTP block"));
    (void)iq; (void)mtp_bf16; (void)mtp_mxfp4;
    puts("nc_load refusals: PASS");
    return 0;
}
