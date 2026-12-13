// Q4.9b: the GPU backend's own dense path (gpu_sycl_dense in src/sycl/gpu_sycl.cpp: the input format it picks from the weight type, the quantization of the input rows and
// sk_mm) against the CPU on real weights, and its embedding decode (gpu_sycl_embed) against the CPU's row decode, on the tensors of one file:
//   - for each weight type the file holds, the backend's pick of input format (Q8_0 for Q8_0, Q8_K for the K-quants and IQ types, float for BF16 and F32: the pairing of
//     quant_input in src/quant.c) and, per pair, a dense product of 1, 13, 64 and 97 input rows: the quantized input equal to the CPU's value for value and scale for scale,
//     the product within 1e-5 of the CPU's (max difference / max value, test_sycl_kernels' rule); BF16 products read the float input and round it as the CPU does;
//   - IQ3_S, which no Qwen4 file holds, on random blocks (any bytes are valid once the scales are small and finite);
//   - the embedding rows of a few tokens, the first and last of the vocabulary included, against quant_decode_row on rows this test reads itself: equal bit for bit.
// Tensors a file does not hold are skipped; the run says which pairs it covered. Usage: test_sycl_dense <gguf part 1>. Needs a Level Zero GPU and the file (skips with 77 without).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" {
#include "gguf.h"
#include "model_impl.h"
#include "quant.h"
#include "util.h"
}
#include "sycl/gpu_sycl_test.h"
#include "sycl/sycl_mem.h"

static int failures;
static void result(const std::string &what, const char *sub, double rel, long bad) {
    const bool ok = rel <= 1e-5 && bad == 0;
    if (!ok) failures++;
    fprintf(stderr, "%-46s %-52s max diff / max value %.2e  other faults %ld  %s\n", what.c_str(), sub, rel, bad, ok ? "ok" : "FAIL");
}

static const char *type_name(uint32_t t) {
    switch (t) {
        case T_F32: return "f32"; case T_BF16: return "bf16"; case T_Q8_0: return "q8_0"; case T_Q4_K: return "q4_k"; case T_Q5_K: return "q5_k"; case T_Q6_K: return "q6_k";
        case T_IQ3_S: return "iq3_s"; case T_IQ4_XS: return "iq4_xs"; default: return "?";
    }
}
// the pairing the backend must make, written out here independently of the backend
static int want_format(uint32_t t) { return t == T_F32 || t == T_BF16 ? GPU_IN_FLOAT : t == T_Q8_0 ? GPU_IN_Q8_0 : GPU_IN_Q8_K; }
static const char *format_name(int f) { return f == GPU_IN_FLOAT ? "float" : f == GPU_IN_Q8_0 ? "q8_0" : f == GPU_IN_Q8_K ? "q8_k" : "?"; }

struct weights {
    uint32_t type;
    int n_in, n_out;
    size_t row_bytes;
    uint8_t *data;
};

static weights read_weights(const gguf *g, const char *name, int max_rows, int expert) {
    const gguf_tensor *t = gguf_find_tensor(g, name);
    if (!t) return {0, 0, 0, 0, nullptr};
    weights w = {t->type, (int)t->ne[0], std::min((int)t->ne[1], max_rows), gguf_row_bytes(t->type, t->ne[0]), nullptr};
    if (expert >= t->ne[2] && t->ne[2] > 1) die("%s has %lld experts", name, (long long)t->ne[2]);
    w.data = (uint8_t *)sy_alloc_shared(w.row_bytes * (size_t)w.n_out);
    const int fd = open(gguf_part_path(g, t->part), O_RDONLY);
    if (fd < 0) die_errno("open the model");
    read_full(fd, w.data, w.row_bytes * (size_t)w.n_out, t->offset + (t->ne[2] > 1 ? (size_t)expert * w.row_bytes * (size_t)t->ne[1] : 0));
    close(fd);
    return w;
}

static weights random_weights(uint32_t type, int n_in, int rows, unsigned seed) {
    weights w = {type, n_in, rows, gguf_row_bytes(type, n_in), nullptr};
    const size_t bytes = w.row_bytes * (size_t)rows;
    w.data = (uint8_t *)sy_alloc_shared(bytes);
    for (size_t i = 0; i < bytes; i++) w.data[i] = (uint8_t)rand_r(&seed);
    const size_t blk = 110; // IQ3_S: d (half) first
    for (size_t at = 0; at + blk <= bytes; at += blk) {
        const uint16_t d = (uint16_t)(0x2000 + rand_r(&seed) % 0x0800);
        memcpy(w.data + at, &d, 2);
    }
    return w;
}

static void fill_inputs(float *x, size_t n, unsigned seed) {
    for (size_t i = 0; i < n; i++) x[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * (i % 97 == 0 ? 8.0f : 1.0f);
}

static std::set<std::string> covered;

static void check_dense(const std::string &what, const weights &w) {
    const int fmt = want_format(w.type);
    char sub[160];
    snprintf(sub, sizeof sub, "input format %s for %s", format_name(fmt), type_name(w.type));
    result(what, sub, 0, gpu_sycl_input_format(w.type) != fmt);
    const quant_dot_fn dot = quant_dot_for(w.type);
    const size_t qb = quant_input_bytes(w.type, w.n_in);
    for (int n : {1, 13, 64, 97}) {
        std::vector<float> x((size_t)n * (size_t)w.n_in), y((size_t)n * (size_t)w.n_out, NAN);
        fill_inputs(x.data(), x.size(), (unsigned)(w.n_in + w.n_out + n));
        std::vector<int8_t> q((size_t)n * (size_t)w.n_in, 99);
        std::vector<float> d((size_t)n * (size_t)w.n_in / 32, NAN);
        // the CPU: the quantized rows and the products
        std::vector<uint8_t> cq(qb * (size_t)n);
        for (int t = 0; t < n; t++) quant_input(w.type, &x[(size_t)t * (size_t)w.n_in], &cq[(size_t)t * qb], w.n_in);
        std::vector<float> ref((size_t)n * (size_t)w.n_out);
        for (int t = 0; t < n; t++)
            for (int r = 0; r < w.n_out; r++) ref[(size_t)t * (size_t)w.n_out + (size_t)r] = dot(w.n_in, w.data + (size_t)r * w.row_bytes, &cq[(size_t)t * qb]);
        // the backend
        float *xs = (float *)sy_alloc_shared(x.size() * 4), *ys = (float *)sy_alloc_shared(y.size() * 4);
        memcpy(xs, x.data(), x.size() * 4);
        for (size_t i = 0; i < y.size(); i++) ys[i] = NAN;
        const int used = gpu_sycl_dense(w.type, w.data, w.row_bytes, w.n_in, w.n_out, xs, n, ys, q.data(), d.data());
        long bad_q = used != fmt;
        if (fmt == GPU_IN_Q8_0) {
            for (size_t k = 0; k < (size_t)n * (size_t)w.n_in / 32; k++) { // block_q8_0: f16 scale, int8 qs[32]
                uint16_t half;
                memcpy(&half, &cq[k * 34], 2);
                const float s = (float)__builtin_bit_cast(_Float16, half);
                bad_q += memcmp(&s, &d[k], 4) != 0;
                bad_q += memcmp(&cq[k * 34 + 2], &q[k * 32], 32) != 0;
            }
        } else if (fmt == GPU_IN_Q8_K) {
            for (size_t k = 0; k < (size_t)n * (size_t)w.n_in / 256; k++) { // block_q8_k: float d, int8 qs[256], int16 bsums[16]
                bad_q += memcmp(&cq[k * 292], &d[k], 4) != 0;
                bad_q += memcmp(&cq[k * 292 + 4], &q[k * 256], 256) != 0;
            }
        }
        double diff = 0, mx = 0;
        for (size_t i = 0; i < ref.size(); i++) {
            diff = std::max(diff, std::isfinite(ys[i]) ? (double)std::fabs(ys[i] - ref[i]) : (double)INFINITY);
            mx = std::max(mx, (double)std::fabs(ref[i]));
        }
        snprintf(sub, sizeof sub, "%s x %s, n=%d: quantized input differing from the CPU's", type_name(w.type), format_name(fmt), n);
        result(what, sub, 0, bad_q);
        snprintf(sub, sizeof sub, "%s x %s, n=%d: dense product", type_name(w.type), format_name(fmt), n);
        result(what, sub, mx > 0 ? diff / mx : diff, 0);
        sy_free(xs);
        sy_free(ys);
    }
    covered.insert(std::string(type_name(w.type)) + " x " + format_name(fmt));
}

// The backend's embedding decode of some tokens against quant_decode_row on rows read here.
static void check_embedding(const gguf *g, const std::string &file) {
    const gguf_tensor *t = gguf_find_tensor(g, "token_embd.weight");
    if (!t) die("no token_embd.weight");
    const int dim = (int)t->ne[0], vocab = (int)t->ne[1];
    const size_t row_bytes = gguf_row_bytes(t->type, t->ne[0]);
    const int fd = open(gguf_part_path(g, t->part), O_RDONLY);
    if (fd < 0) die_errno("open the model");
    const int tokens[] = {0, 1, 2, 3, 100, 9999, 123456, vocab - 2, vocab - 1, 7};
    const int n = (int)(sizeof tokens / sizeof *tokens);
    std::vector<float> got((size_t)n * (size_t)dim, NAN), want((size_t)n * (size_t)dim);
    std::vector<uint8_t> row(row_bytes);
    for (int i = 0; i < n; i++) {
        read_full(fd, row.data(), row_bytes, t->offset + (uint64_t)tokens[i] * row_bytes);
        quant_decode_row(t->type, row.data(), &want[(size_t)i * (size_t)dim], dim);
    }
    gpu_sycl_embed(t->type, fd, t->offset, row_bytes, tokens, n, dim, got.data());
    long bad = 0;
    for (size_t i = 0; i < got.size(); i++) bad += memcmp(&got[i], &want[i], 4) != 0;
    char sub[120];
    snprintf(sub, sizeof sub, "embedding rows of %d tokens (type %s)", n, type_name(t->type));
    result(file, sub, 0, bad);
    close(fd);
    covered.insert(std::string("embedding ") + type_name(t->type));
}

int main(int argc, char **argv) {
    if (argc != 2 || access(argv[1], R_OK)) {
        fprintf(stderr, "skip: no model\n");
        return 77;
    }
    if (!sy_available()) {
        fprintf(stderr, "no Level Zero GPU (%s): skipped\n", sy_error());
        return 77;
    }
    gguf *g = gguf_open(argv[1]);
    const std::string file = strrchr(argv[1], '/') ? strrchr(argv[1], '/') + 1 : argv[1];
    struct source { const char *tensor; int rows, expert; };
    // dense matrices of either architecture, an expert of each routed tensor as a dense matrix; a tensor the file does not hold is skipped
    const source sources[] = {
        {"blk.0.attn_qkv_gate.weight", 4099, 0}, {"blk.0.attn_qkv.weight", 4099, 0}, {"blk.0.ffn_gate_shexp.weight", 512, 0}, {"blk.0.ffn_down_shexp.weight", 2048, 0},
        {"blk.0.ssm_out.weight", 2048, 0}, {"blk.0.hc_attn_up.weight", 8192, 0}, {"blk.1.hc_attn_up.weight", 8192, 0}, {"blk.1.ple_key.weight", 4099, 0},
        {"blk.1.indexer.k_proj.weight", 128, 0}, {"blk.0.ffn_gate_inp.weight", 256, 0}, {"blk.1.ffn_gate_exps.weight", 512, 3}, {"blk.1.ffn_down_exps.weight", 2048, 3},
        {"blk.3.attn_q.weight", 4099, 0}, {"output.weight", 4099, 0},
    };
    int seen = 0;
    for (const source &s : sources) {
        const weights w = read_weights(g, s.tensor, s.rows, s.expert);
        if (!w.data) continue;
        seen++;
        check_dense(file + " " + s.tensor, w);
        sy_free(w.data);
    }
    if (!seen) die("none of the tensors of the test is in %s", argv[1]);
    { // IQ3_S: no Qwen4 file holds it
        const weights w = random_weights(T_IQ3_S, 512, 261, 7);
        check_dense("random IQ3_S 512 x 261", w);
        sy_free(w.data);
    }
    check_embedding(g, file);
    fprintf(stderr, "pairs covered:");
    for (const std::string &c : covered) fprintf(stderr, " [%s]", c.c_str());
    fprintf(stderr, "\n");
    fprintf(stderr, failures ? "sycl_dense: %d FAILED\n" : "sycl_dense: PASS\n", failures);
    return failures ? 1 : 0;
}
