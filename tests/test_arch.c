// The architecture registry (src/arch.h): lookup, key prefix, tensor-name resolution, and the refusal of an unknown architecture by model_load
// on a fake GGUF, before anything is allocated. No model needed.
#define _GNU_SOURCE
#include "arch.h"
#include "model.h"
#include "util.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

// Counts the calloc calls model_load makes once counting is on: the model struct is allocated with xcalloc, so a refusal that leaves any is too late.
extern void *__libc_calloc(size_t, size_t);
static int counting, n_calloc;
void *calloc(size_t n, size_t size) {
    if (counting) n_calloc++;
    return __libc_calloc(n, size);
}
static void report_calloc(void) { fprintf(stderr, "calloc calls before exit: %d\n", n_calloc); }

static void expect_name(const arch_desc *d, int il, arch_tensor t, const char *want) {
    char buf[128];
    arch_tensor_name(d, buf, sizeof buf, il, t);
    if (strcmp(buf, want)) {
        fprintf(stderr, "tensor %d of layer %d: wanted '%s', got '%s'\n", (int)t, il, want, buf);
        assert(0);
    }
}

// A GGUF with one key, general.architecture = value (or no key when value is NULL).
// With nonstring set the key is a u32 instead of a string.
static gguf fake_gguf(const char *value, gguf_kv *kv, uint8_t *data, size_t cap, int nonstring) {
    gguf g = {0};
    if (!value && !nonstring) return g;
    if (nonstring) value = "x";
    uint64_t n = strlen(value);
    assert(8 + n <= cap);
    memcpy(data, &n, 8);
    memcpy(data + 8, value, n);
    kv[0] = (gguf_kv){.key = "general.architecture", .type = nonstring ? 4 : 8, .data = data};
    g.n_kv = 1;
    g.kv = kv;
    return g;
}

// Runs model_load on a fake GGUF in a child and returns its stderr; *status is the exit status.
static char *load_child(const char *value, int nonstring, int *status) {
    int fds[2];
    assert(pipe(fds) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], 2);
        gguf_kv kv[1];
        uint8_t data[64];
        gguf g = fake_gguf(value, kv, data, sizeof data, nonstring);
        model_params p = {.n_ctx = 256, .n_ubatch = 16, .n_threads = 1};
        atexit(report_calloc);
        counting = 1;
        model_load("/nonexistent/model.gguf", &g, &p);
        _exit(0);
    }
    close(fds[1]);
    static char out[1024];
    size_t n = 0;
    ssize_t r;
    while ((r = read(fds[0], out + n, sizeof out - 1 - n)) > 0) n += (size_t)r;
    out[n] = 0;
    close(fds[0]);
    int st;
    assert(waitpid(pid, &st, 0) == pid);
    *status = st;
    return out;
}

int main(void) {
    // Lookup.
    const arch_desc *q = arch_find("qwen4exp");
    assert(q && q == &arch_qwen4exp && !strcmp(q->name, "qwen4exp"));
    assert(!arch_find("llama") && !arch_find("") && !arch_find("qwen35moe") && !arch_find("qwen4exp2") && !arch_find("qwen4ex"));
    char list[64];
    arch_list(list, sizeof list);
    assert(!strcmp(list, "qwen4exp, nemochonk"));

    const arch_desc *nc = arch_find("nemochonk");
    assert(nc && nc == &arch_nemochonk && !strcmp(nc->name, "nemochonk"));
    char nckey[96];
    assert(!strcmp(arch_key(nc, nckey, sizeof nckey, "moe_latent_size"), "nemochonk.moe_latent_size"));
    expect_name(nc, 0, ARCH_T_HC_HEAD_READ, "hc_head_read.weight");
    expect_name(nc, 2, ARCH_T_EXP_PROBS_B, "blk.2.exp_probs_b.bias");
    expect_name(nc, 2, ARCH_T_IDX_ATTN_Q_B, "blk.2.indexer.attn_q_b.weight");
    expect_name(nc, 2, ARCH_T_IDX_Q_NORM_B, "blk.2.indexer.q_norm.bias");
    expect_name(nc, 0, ARCH_T_SSM_A, "blk.0.ssm_a.weight");
    expect_name(nc, 0, ARCH_T_SSM_GATE, "blk.0.attn_gate.weight");
    assert(nc->streamed("blk.2.ffn_up_exps.weight") && nc->streamed("token_embd.weight"));
    assert(!nc->streamed("blk.2.ffn_up_shexp.weight") && !nc->streamed("output.weight"));

    // Key prefix.
    char key[96];
    assert(!strcmp(arch_key(q, key, sizeof key, "embedding_length"), "qwen4exp.embedding_length"));
    assert(!strcmp(arch_key(q, key, sizeof key, "ssm.conv_kernel"), "qwen4exp.ssm.conv_kernel"));

    // Tensor names.
    expect_name(q, 0, ARCH_T_TOKEN_EMBD, "token_embd.weight");
    expect_name(q, 7, ARCH_T_OUTPUT, "output.weight");
    expect_name(q, 0, ARCH_T_HC_ATTN_NORM, "blk.0.hc_attn_norm.weight");
    expect_name(q, 39, ARCH_T_GATE_EXPS, "blk.39.ffn_gate_exps.weight");
    expect_name(q, 12, ARCH_T_DOWN_SHEXP, "blk.12.ffn_down_shexp.weight");
    expect_name(q, 3, ARCH_T_SSM_DT, "blk.3.ssm_dt.bias");
    expect_name(q, 3, ARCH_T_SSM_A, "blk.3.ssm_a");
    expect_name(q, 3, ARCH_T_ATTN_OUT, "blk.3.attn_output.weight");
    expect_name(q, 40, ARCH_T_MTP_HC_HEAD_NORM, "blk.40.nextn.hc_head_norm.weight");
    expect_name(q, 40, ARCH_T_MTP_EH_PROJ, "blk.40.nextn.eh_proj.weight");
    assert(q->streamed("blk.5.ffn_up_exps.weight") && q->streamed("token_embd.weight") && q->streamed("per_layer_token_embd.weight"));
    assert(!q->streamed("blk.5.ffn_up_shexp.weight") && !q->streamed("output.weight"));

    // arch_from_gguf.
    gguf_kv kv[1];
    uint8_t data[64];
    char err[256];
    gguf g = fake_gguf("qwen4exp", kv, data, sizeof data, 0);
    assert(arch_from_gguf(&g, err, sizeof err) == q);
    g = fake_gguf("llama", kv, data, sizeof data, 0);
    assert(!arch_from_gguf(&g, err, sizeof err));
    assert(strstr(err, "'llama'") && strstr(err, "supported: qwen4exp, nemochonk"));
    g = fake_gguf(NULL, kv, data, sizeof data, 0);
    assert(!arch_from_gguf(&g, err, sizeof err) && strstr(err, "no architecture key"));

    g = fake_gguf(NULL, kv, data, sizeof data, 1);
    assert(!arch_from_gguf(&g, err, sizeof err) && strstr(err, "general.architecture is not a string"));

    // model_load refuses an unknown architecture, naming it and the supported ones, before it opens the file or allocates anything:
    // not one calloc call (the model struct) happens.
    int st;
    char *msg = load_child("mamba2", 0, &st);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 1);
    if (!strstr(msg, "unsupported model architecture 'mamba2'") || !strstr(msg, "supported: qwen4exp, nemochonk") || strstr(msg, "open ") || !strstr(msg, "calloc calls before exit: 0")) {
        fprintf(stderr, "unexpected refusal: %s\n", msg);
        assert(0);
    }
    msg = load_child(NULL, 0, &st);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 1 && strstr(msg, "no architecture key") && strstr(msg, "calloc calls before exit: 0"));
    msg = load_child(NULL, 1, &st);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 1 && strstr(msg, "general.architecture is not a string") && strstr(msg, "calloc calls before exit: 0"));
    puts("arch: PASS");
    return 0;
}
