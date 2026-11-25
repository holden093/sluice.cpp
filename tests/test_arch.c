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

static void expect_name(const arch_desc *d, int il, arch_tensor t, const char *want) {
    char buf[128];
    arch_tensor_name(d, buf, sizeof buf, il, t);
    if (strcmp(buf, want)) {
        fprintf(stderr, "tensor %d of layer %d: wanted '%s', got '%s'\n", (int)t, il, want, buf);
        assert(0);
    }
}

// A GGUF with one key, general.architecture = value (or no key when value is NULL).
static gguf fake_gguf(const char *value, gguf_kv *kv, uint8_t *data, size_t cap) {
    gguf g = {0};
    if (!value) return g;
    uint64_t n = strlen(value);
    assert(8 + n <= cap);
    memcpy(data, &n, 8);
    memcpy(data + 8, value, n);
    kv[0] = (gguf_kv){.key = "general.architecture", .type = 8, .data = data};
    g.n_kv = 1;
    g.kv = kv;
    return g;
}

// Runs model_load on a fake GGUF in a child and returns its stderr; *status is the exit status.
static char *load_child(const char *value, int *status) {
    int fds[2];
    assert(pipe(fds) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], 2);
        gguf_kv kv[1];
        uint8_t data[64];
        gguf g = fake_gguf(value, kv, data, sizeof data);
        model_params p = {.n_ctx = 256, .n_ubatch = 16, .n_threads = 1};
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
    const arch_desc *q = arch_find("qwen35moe");
    assert(q && q == &arch_qwen35moe && !strcmp(q->name, "qwen35moe"));
    assert(!arch_find("llama") && !arch_find("") && !arch_find("qwen35moe2") && !arch_find("qwen35mo"));
    char list[64];
    arch_list(list, sizeof list);
    assert(!strcmp(list, "qwen35moe"));

    // Key prefix.
    char key[96];
    assert(!strcmp(arch_key(q, key, sizeof key, "embedding_length"), "qwen35moe.embedding_length"));
    assert(!strcmp(arch_key(q, key, sizeof key, "ssm.conv_kernel"), "qwen35moe.ssm.conv_kernel"));

    // Tensor names.
    expect_name(q, 0, ARCH_T_TOKEN_EMBD, "token_embd.weight");
    expect_name(q, 7, ARCH_T_OUTPUT_NORM, "output_norm.weight");
    expect_name(q, 7, ARCH_T_OUTPUT, "output.weight");
    expect_name(q, 0, ARCH_T_ATTN_NORM, "blk.0.attn_norm.weight");
    expect_name(q, 39, ARCH_T_GATE_EXPS, "blk.39.ffn_gate_exps.weight");
    expect_name(q, 12, ARCH_T_DOWN_SHEXP, "blk.12.ffn_down_shexp.weight");
    expect_name(q, 3, ARCH_T_SSM_DT, "blk.3.ssm_dt.bias");
    expect_name(q, 3, ARCH_T_SSM_A, "blk.3.ssm_a");
    expect_name(q, 3, ARCH_T_ATTN_OUT, "blk.3.attn_output.weight");
    expect_name(q, 40, ARCH_T_MTP_SHARED_HEAD_NORM, "blk.40.nextn.shared_head_norm.weight");
    expect_name(q, 40, ARCH_T_MTP_EH_PROJ, "blk.40.nextn.eh_proj.weight");
    assert(q->streamed("blk.5.ffn_up_exps.weight") && q->streamed("token_embd.weight"));
    assert(!q->streamed("blk.5.ffn_up_shexp.weight") && !q->streamed("output.weight"));

    // arch_from_gguf.
    gguf_kv kv[1];
    uint8_t data[64];
    char err[256];
    gguf g = fake_gguf("qwen35moe", kv, data, sizeof data);
    assert(arch_from_gguf(&g, err, sizeof err) == q);
    g = fake_gguf("llama", kv, data, sizeof data);
    assert(!arch_from_gguf(&g, err, sizeof err));
    assert(strstr(err, "'llama'") && strstr(err, "supported: qwen35moe"));
    g = fake_gguf(NULL, kv, data, sizeof data);
    assert(!arch_from_gguf(&g, err, sizeof err) && strstr(err, "no architecture key"));

    // model_load refuses an unknown architecture, naming it and the supported ones, before it opens the file or allocates.
    int st;
    char *msg = load_child("mamba2", &st);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 1);
    if (!strstr(msg, "unsupported model architecture 'mamba2'") || !strstr(msg, "supported: qwen35moe") || strstr(msg, "open ")) {
        fprintf(stderr, "unexpected refusal: %s\n", msg);
        assert(0);
    }
    msg = load_child(NULL, &st);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 1 && strstr(msg, "no architecture key"));
    puts("arch: PASS");
    return 0;
}
