// A byte-level GPT-2 vocabulary for the synthetic models (M2p-a), for the tests that tokenize, render a chat prompt and generate. Both writers (synth_gguf.h, synth_qwen4.h) take it with an option,
// and their default is unchanged, so no existing test's expected values move. The vocabulary:
//   ids 0-255      the 256 byte tokens, as GPT-2 writes them (a printable byte as itself, the others as U+0100 and up)
//   ids 256-267    twelve merged tokens: th he the in er an on, Ġt Ġth Ġthe (a space and the letters), ĊĊ (two newlines) and ing; their merges are in tokenizer.ggml.merges
//   ids 268-276    <|im_start|> <|im_end|> <|endoftext|> <think> </think> <tool_call> </tool_call> <tool_response> </tool_response>
//   ids 277-287    eleven unused fillers, so the size is 288
// The special tokens that profiles/qwen4exp.profile and profiles/qwen35moe.profile name (template pieces, stop tokens, thinking and tool-call markers) are control tokens for
// qwen4exp (it asks for the tags to be shown, render_tokens) and, for the thinking and tool tags, user-defined tokens for qwen35moe, as in the real vocabularies. The end of
// generation (eos) is <|im_end|>. tokenizer.ggml.pre is "qwen4" or "qwen35".
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SV_VOCAB 288
#define SV_IM_START 268
#define SV_IM_END 269
#define SV_ENDOFTEXT 270
#define SV_THINK 271
#define SV_THINK_END 272
#define SV_TOOL_CALL 273

typedef struct { unsigned char *p; size_t n, cap; } svb;

static void sv_put(svb *b, const void *d, size_t n) {
    if (b->n + n > b->cap) { b->cap = (b->n + n) * 2 + 64; b->p = realloc(b->p, b->cap); if (!b->p) abort(); }
    memcpy(b->p + b->n, d, n);
    b->n += n;
}
static void sv_u32(svb *b, uint32_t v) { sv_put(b, &v, 4); }
static void sv_u64(svb *b, uint64_t v) { sv_put(b, &v, 8); }
static void sv_str(svb *b, const char *s) { sv_u64(b, strlen(s)); sv_put(b, s, strlen(s)); }

// the GPT-2 form of byte b as UTF-8: a printable byte is itself, the others are U+0100 + the rank among them
static int sv_byte_cp(int b) {
    static int cp[256], ready;
    if (!ready) {
        int extra = 0;
        for (int i = 0; i < 256; i++) cp[i] = ((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255)) ? i : 256 + extra++;
        ready = 1;
    }
    return cp[b];
}
static int sv_utf8(char *out, int cp) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    out[0] = (char)(0xC0 | (cp >> 6));
    out[1] = (char)(0x80 | (cp & 63));
    return 2;
}
static void sv_mapped(char *out, const char *plain) { // plain bytes -> their GPT-2 spelling
    int o = 0;
    for (const unsigned char *s = (const unsigned char *)plain; *s; s++) o += sv_utf8(out + o, sv_byte_cp(*s));
    out[o] = 0;
}

// Appends the key/value pairs tokenizer.ggml.pre, tokens, token_type, merges and eos_token_id (five) to b, in GGUF's encoding. qwen4: 1 for the qwen4exp vocabulary, 0 for qwen35moe's.
// The caller writes tokenizer.ggml.model itself (qwen4exp's writer already does).
static void synth_vocab_kvs(svb *b, int qwen4) {
    // the twelve merges, in rank order: th he the in er an on (space)t (space t)h (space th)e (nl)(nl) in+g; a pair names the symbols as they stand after the earlier merges
    static const char *const merge_a[] = {"t", "h", "th", "i", "e", "a", "o", "\x20", "\x20t", "\x20th", "\n", "in"};
    static const char *const merge_b[] = {"h", "e", "e", "n", "r", "n", "n", "t", "h", "e", "\n", "g"};
    char tok[SV_VOCAB][64];
    int type[SV_VOCAB], n = 0;
    for (int i = 0; i < 256; i++) { char p[2] = {(char)i, 0}; if (i == 0) { tok[n][0] = 0; sv_utf8(tok[n], sv_byte_cp(0)); tok[n][2] = 0; } else sv_mapped(tok[n], p); type[n++] = 1; }
    char left[12][64], right[12][64];
    char res[12][48];
    for (int i = 0; i < 12; i++) {
        sv_mapped(left[i], merge_a[i]);
        sv_mapped(right[i], merge_b[i]);
    }
    for (int i = 0; i < 12; i++) snprintf(res[i], sizeof res[i], "%.20s%.20s", left[i], right[i]);
    for (int i = 0; i < 12; i++) { snprintf(tok[n], sizeof tok[n], "%.40s", res[i]); type[n++] = 1; }
    static const char *const special[] = {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"};
    for (int i = 0; i < 9; i++) { snprintf(tok[n], sizeof tok[n], "%.40s", special[i]); type[n++] = (i < 3 || qwen4) ? 3 : 4; }
    for (int i = 0; n < SV_VOCAB; i++) { snprintf(tok[n], sizeof tok[n], "<unused%d>", i); type[n++] = 5; }
    // tokenizer.ggml.pre
    sv_str(b, "tokenizer.ggml.pre"); sv_u32(b, 8); sv_str(b, qwen4 ? "qwen4" : "qwen35");
    // tokens
    sv_str(b, "tokenizer.ggml.tokens"); sv_u32(b, 9); sv_u32(b, 8); sv_u64(b, SV_VOCAB);
    for (int i = 0; i < SV_VOCAB; i++) sv_str(b, tok[i]);
    sv_str(b, "tokenizer.ggml.token_type"); sv_u32(b, 9); sv_u32(b, 5); sv_u64(b, SV_VOCAB);
    for (int i = 0; i < SV_VOCAB; i++) sv_u32(b, (uint32_t)type[i]);
    sv_str(b, "tokenizer.ggml.merges"); sv_u32(b, 9); sv_u32(b, 8); sv_u64(b, 12);
    for (int i = 0; i < 12; i++) { char m[96]; snprintf(m, sizeof m, "%.40s %.40s", left[i], right[i]); sv_str(b, m); }
    sv_str(b, "tokenizer.ggml.eos_token_id"); sv_u32(b, 4); sv_u32(b, SV_IM_END);
}
#define SV_N_KVS 5
