#define _GNU_SOURCE
// Malformed .sluice v1 container refusal tests (mirrors test_gguf_refusals.c).
// Builds a minimal valid .sluice v1 file in memory (dense XE2_Q8/Q4/Q3/Q2 + 4K-aligned routed expert),
// verifies it opens cleanly with embedded hotlist and SHA-256 identity, and mutates every field
// to verify the exact refusal messages.
#include "gguf.h"
#include "sluice_fmt.h"
#include "tokenizer.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "fuzz/support.h"

typedef struct {
    const char *path;
    gguf *g;
    tokenizer *t;
} job;

static void do_open(void *p) { job *j = p; j->g = gguf_open(j->path); }
static void do_tok(void *p) { job *j = p; j->t = tokenizer_create(j->g); }

static char *capture(void (*fn)(void *), void *arg, int *refused) {
    fflush(stderr);
    const int saved = dup(2), mem = memfd_create("err", 0);
    dup2(mem, 2);
    *refused = fz_call(fn, arg);
    fflush(stderr);
    dup2(saved, 2);
    close(saved);
    const off_t n = lseek(mem, 0, SEEK_END);
    char *text = calloc((size_t)n + 1, 1);
    if (text && n > 0 && pread(mem, text, (size_t)n, 0) < 0) text[0] = 0;
    close(mem);
    return text ? text : strdup("");
}

static void wr_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void wr_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

static void write_toc_entry(uint8_t *e, const char *name, uint32_t dtype, uint32_t ndims,
                            uint64_t n0, uint64_t n1, uint64_t n2, uint64_t n3,
                            uint64_t p0, uint32_t pb0, uint32_t pb1, uint32_t pb2, uint32_t estride) {
    memset(e, 0, 128);
    strncpy((char *)e, name, 63);
    wr_u32(e + 64, dtype);
    wr_u32(e + 68, ndims);
    wr_u64(e + 72, n0);
    wr_u64(e + 80, n1);
    wr_u64(e + 88, n2);
    wr_u64(e + 96, n3);
    wr_u64(e + 104, p0);
    wr_u32(e + 112, pb0);
    wr_u32(e + 116, pb1);
    wr_u32(e + 120, pb2);
    wr_u32(e + 124, estride);
}

// Build a valid minimal .sluice v1 image with 2 tensors:
//  0: "dense.weight"  XE2_Q4 [64, 4]      -> pb0=128, pb1=16, pb2=0, estride=0, p0=0
//  1: "blk.0.e.weight" XE2_Q3 [32, 2, 2]  -> pb0=16, pb1=8, pb2=4, estride=4096, p0=4096
static uint8_t *build_valid(size_t *out_len, const char *meta_json, uint32_t flags) {
    const size_t mlen = strlen(meta_json);
    const size_t toc_off = (size_t)xe2_align_up(128 + mlen, 64);
    const size_t nten = 2;
    const size_t toc_len = nten * 128;
    const size_t payload_off = (size_t)xe2_align_up(toc_off + toc_len, 4096);
    const uint32_t exp_align = (flags & SLCE_FLAG_EXPERT_4K_ALIGN) ? 4096u : 64u;
    const uint32_t estride = xe2_expert_stride(T_XE2_Q3, 32, 2, exp_align);
    const size_t exp_p0 = exp_align;
    const size_t payload_len = exp_p0 + (size_t)2 * estride;
    const size_t total = payload_off + payload_len;

    uint8_t *buf = calloc(1, total);
    assert(buf);
    memcpy(buf, "SLCE", 4);
    wr_u32(buf + 4, 1);
    wr_u32(buf + 8, flags);
    wr_u32(buf + 12, 128);
    wr_u64(buf + 16, 128);
    wr_u64(buf + 24, mlen);
    wr_u64(buf + 32, toc_off);
    wr_u64(buf + 40, toc_len);
    wr_u64(buf + 48, payload_off);
    wr_u64(buf + 56, nten);
    for (int i = 0; i < 32; i++) buf[64 + i] = (uint8_t)(0x10 + i);
    for (int i = 0; i < 32; i++) buf[96 + i] = (uint8_t)(0x80 + i);
    memcpy(buf + 128, meta_json, mlen);

    write_toc_entry(buf + toc_off, "dense.weight", T_XE2_Q4, 2, 64, 4, 1, 1, 0, 128, 16, 0, 0);
    write_toc_entry(buf + toc_off + 128, "blk.0.e.weight", T_XE2_Q3, 3, 32, 2, 2, 1, exp_p0, 16, 8, 4, estride);
    *out_len = total;
    return buf;
}

static const char *VALID_META =
    "{\"arch\":{\"architecture\":\"qwen4exp\",\"block_count\":2,\"nextn_predict_layers\":1,"
    "\"expert_count\":4,\"rope.freq_base\":10000000.0,\"ple.layer_multipliers\":[1,2,3]},"
    "\"tokenizer\":{\"pretok\":\"qwen4\",\"bos_token_id\":0,\"eos_token_id\":1,"
    "\"vocab\":[\"a\",\"<|im_end|>\",\"b\"],\"merges\":[\"a b\"],\"special_token_ids\":[1]},"
    "\"hotlist\":{\"top_k\":2,\"layers\":[{\"layer\":0,\"top_experts\":[2,0],\"top_counts\":[99,42]}]}}";

static int failures;

static void expect_refusal(const char *label, const uint8_t *buf, size_t len, const char *substr) {
    char mem[64];
    int fd = fz_memfd(buf, len, mem, sizeof mem);
    job j = {.path = mem};
    int refused = 0;
    char *msg = capture(do_open, &j, &refused);
    if (!refused || !strstr(msg, substr)) {
        fprintf(stderr, "FAIL %-30s expected '%s', got refused=%d msg='%s'\n", label, substr, refused, msg);
        failures++;
    }
    if (!refused && j.g) gguf_close(j.g);
    free(msg);
    close(fd);
}

int main(void) {
    // 1. Valid file opens cleanly, builds tokenizer, loads embedded hotlist, hashes payload_sha256
    size_t len = 0;
    uint8_t *base = build_valid(&len, VALID_META, SLCE_FLAG_EXPERT_4K_ALIGN);
    {
        char mem[64];
        int fd = fz_memfd(base, len, mem, sizeof mem);
        job j = {.path = mem};
        int refused = 0;
        char *msg = capture(do_open, &j, &refused);
        if (refused || !j.g) { fprintf(stderr, "FAIL valid open: %s\n", msg); return 1; }
        free(msg);
        assert(j.g->is_sluice == 1);
        assert(j.g->has_sha256 == 1);
        assert(j.g->n_tensors == 2);
        assert(j.g->tensors[0].plane_bytes[0] == 128 && j.g->tensors[0].plane_bytes[1] == 16 && j.g->tensors[0].expert_stride == 0);
        assert(j.g->tensors[1].expert_stride == 4096 && j.g->tensors[1].offset % 4096 == 0);
        assert(j.g->hotlist_counts && j.g->hotlist_layers == 1 && j.g->hotlist_experts == 4);
        assert(j.g->hotlist_counts[2] == 99 && j.g->hotlist_counts[0] == 42 && j.g->hotlist_counts[1] == 0);
        uint64_t id0 = gguf_identity(j.g);
        msg = capture(do_tok, &j, &refused);
        if (refused || !j.t) { fprintf(stderr, "FAIL valid tokenizer: %s\n", msg); return 1; }
        free(msg);
        assert(tokenizer_n_vocab(j.t) == 3);
        assert(tokenizer_is_control(j.t, 1) == 1);
        assert(tokenizer_is_normal(j.t, 0) == 1);
        tokenizer_free(j.t);
        gguf_close(j.g);
        close(fd);

        // Flip 1 byte of payload_sha256 -> identity MUST change
        uint8_t *m = malloc(len);
        memcpy(m, base, len);
        m[64] ^= 1;
        fd = fz_memfd(m, len, mem, sizeof mem);
        j.path = mem;
        j.g = NULL;
        msg = capture(do_open, &j, &refused);
        assert(!refused && j.g);
        assert(gguf_identity(j.g) != id0);
        gguf_close(j.g);
        free(msg);
        free(m);
        close(fd);
    }

    // 2. Mutations that must be refused
    const size_t toc_off = (size_t)xe2_align_up(128 + strlen(VALID_META), 64);

    // Truncated header
    expect_refusal("truncated header", base, 64, "truncated .sluice header");

    // Bad version (0 and 2)
    {
        uint8_t *m = malloc(len); memcpy(m, base, len); wr_u32(m + 4, 2);
        expect_refusal("bad version 2", m, len, "unsupported .sluice version");
        wr_u32(m + 4, 0);
        expect_refusal("bad version 0", m, len, "unsupported .sluice version");
        free(m);
    }
    // Bad magic starting with GGUF? (separate test: SLCX rejected by GGUF reader)
    {
        uint8_t *m = malloc(len); memcpy(m, base, len); m[3] = 'X';
        expect_refusal("bad magic SLCX", m, len, "is not a GGUF file");
        free(m);
    }
    // Unknown flags
    {
        uint8_t *m = malloc(len); memcpy(m, base, len); wr_u32(m + 8, 2);
        expect_refusal("unknown flags", m, len, "unsupported .sluice flags");
        free(m);
    }
    // Bad header_bytes
    {
        uint8_t *m = malloc(len); memcpy(m, base, len); wr_u32(m + 12, 64);
        expect_refusal("bad header_bytes", m, len, "bad .sluice header_bytes");
        free(m);
    }
    // Unaligned toc_off
    {
        uint8_t *m = malloc(len); memcpy(m, base, len); wr_u64(m + 32, toc_off + 1);
        expect_refusal("unaligned toc_off", m, len, "invalid .sluice metadata/toc boundary");
        free(m);
    }
    // Zero n_tensors
    {
        uint8_t *m = malloc(len); memcpy(m, base, len); wr_u64(m + 56, 0);
        expect_refusal("zero n_tensors", m, len, "invalid .sluice tensor count");
        free(m);
    }
    // Bad toc_len
    {
        uint8_t *m = malloc(len); memcpy(m, base, len); wr_u64(m + 40, 128);
        expect_refusal("bad toc_len", m, len, "toc_len");
        free(m);
    }
    // Unaligned payload_off
    {
        uint8_t *m = malloc(len); memcpy(m, base, len); wr_u64(m + 48, 4096 + 64);
        expect_refusal("unaligned payload_off", m, len, "invalid .sluice payload_off");
        free(m);
    }
    // Truncated TOC / payload past EOF
    expect_refusal("truncated TOC", base, toc_off + 64, "invalid .sluice payload_off");
    expect_refusal("payload truncated", base, len - 4, "extends past end of file");

    // Invalid JSON metadata
    {
        size_t blen = 0;
        uint8_t *b = build_valid(&blen, "{bad json", SLCE_FLAG_EXPERT_4K_ALIGN);
        expect_refusal("invalid json", b, blen, "invalid .sluice metadata JSON");
        free(b);
    }
    // Missing arch
    {
        size_t blen = 0;
        uint8_t *b = build_valid(&blen, "{\"tokenizer\":{\"vocab\":[],\"merges\":[],\"eos_token_id\":0}}", 1);
        expect_refusal("missing arch", b, blen, "missing 'arch' object");
        free(b);
    }
    // Invalid dtype
    {
        uint8_t *m = malloc(len); memcpy(m, base, len); wr_u32(m + toc_off + 64, 105);
        expect_refusal("invalid dtype 105", m, len, "invalid .sluice dtype");
        free(m);
    }
    // Non-multiple-of-32 n_in for XE2
    {
        uint8_t *m = malloc(len); memcpy(m, base, len); wr_u64(m + toc_off + 72, 48);
        expect_refusal("non-multiple-of-32 n_in", m, len, "not a multiple of 32");
        free(m);
    }
    // Invalid ndims
    {
        uint8_t *m = malloc(len); memcpy(m, base, len); wr_u32(m + toc_off + 68, 5);
        expect_refusal("invalid ndims 5", m, len, "has 5 dimensions");
        free(m);
    }
    // Bad dense alignment
    {
        uint8_t *m = malloc(len); memcpy(m, base, len); wr_u64(m + toc_off + 104, 32);
        expect_refusal("unaligned dense p0", m, len, "not 64-byte aligned");
        free(m);
    }
    // Bad expert 4K alignment
    {
        uint8_t *m = malloc(len); memcpy(m, base, len); wr_u64(m + toc_off + 128 + 104, 4096 + 64);
        expect_refusal("unaligned expert p0", m, len, "not 4096-byte aligned");
        free(m);
    }
    // Wrong expert_stride
    {
        uint8_t *m = malloc(len); memcpy(m, base, len); wr_u32(m + toc_off + 128 + 124, 8192);
        expect_refusal("wrong expert_stride", m, len, "expert_stride");
        free(m);
    }
    // Wrong plane_bytes
    {
        uint8_t *m = malloc(len); memcpy(m, base, len); wr_u32(m + toc_off + 112, 100);
        expect_refusal("wrong plane_bytes", m, len, "plane_bytes[0]");
        free(m);
    }
    // Duplicate tensor name
    {
        uint8_t *m = malloc(len); memcpy(m, base, len);
        write_toc_entry(m + toc_off + 128, "dense.weight", T_XE2_Q4, 2, 64, 4, 1, 1, 0, 128, 16, 0, 0);
        expect_refusal("duplicate tensor name", m, len, "duplicate tensor name");
        free(m);
    }
    // Out-of-bounds plane offset
    {
        uint8_t *m = malloc(len); memcpy(m, base, len); wr_u64(m + toc_off + 104, 1024 * 1024);
        expect_refusal("oob dense offset", m, len, "extends past end of file");
        free(m);
    }
    // Non-4K-aligned valid file (flags = 0) opens cleanly
    {
        size_t blen = 0;
        uint8_t *b = build_valid(&blen, VALID_META, 0);
        char mem[64];
        int fd = fz_memfd(b, blen, mem, sizeof mem);
        job j = {.path = mem};
        int refused = 0;
        char *msg = capture(do_open, &j, &refused);
        if (refused || !j.g) { fprintf(stderr, "FAIL flags=0 open: %s\n", msg); failures++; }
        else { assert(j.g->tensors[1].expert_stride == 192); gguf_close(j.g); }
        free(msg); free(b); close(fd);
    }

    free(base);
    if (failures) { fprintf(stderr, "sluice_refusals: %d FAILED\n", failures); return 1; }
    printf("sluice_refusals: PASS (all valid + 22 malformed checks)\n");
    return 0;
}
