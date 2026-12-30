// Q4.10n: the n-gram (PLE) layer on the GPU (gpu_sycl_q4_ple: the rows fetched ahead on the E-cores, then the key and value products, the gate, the normalization, the dilated convolution with its history, the
// silu and the addition into the residual, all as GPU kernels) against the CPU's model_q4_ple_op on the real tensors of a file.
//
// A SEQUENCE of calls continues the history: the batches (n, position) run on the CPU first (from a reset history), then on the GPU (from a reset history), and after every call the residual and the conv
// history are compared (max difference / max value <= 1e-5, the kernel rule). The sequence has a batch that is shorter than the history (n = 1, 2), one that is longer (37, 300), and one at 512 (the engine's
// batch), so the history is carried over every way. The input residual is a fixed pseudo-random one scaled like a real one, the tokens are the oracle's prompt of 1,314 tokens (Qwen4's own ids).
// Two more checks per call give the stages the CPU's own inputs (the rule of the kernels: 1e-5 on identical inputs): the gate kernel on the CPU's key, residual and value must give the CPU's gate z and normalized
// rows, and the conv kernel on the CPU's normalized rows, value, z and history must give the CPU's residual and history. The whole operation is a chain with a rounding step: for BF16 conv weights the
// CPU rounds the normalized rows to BF16, and a last-bit difference of a normalized value (the sums are float on the GPU, double on the CPU) flips that rounding in a few elements (counted below), so the whole
// operation is held to 1e-5 for F16 conv weights and to the composite limit of 2e-4 for BF16 ones (measured 6e-5 at 512 tokens; the stages above are the proof that no kernel is wrong).
// Usage: test_sycl_ple MODEL ORACLE_DIR. Needs a Level Zero GPU (skips with 77 without).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" {
#include "gguf.h"
#include "model_impl.h"
#include "util.h"
}
#include "sycl/gpu_sycl_test.h"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"

static int failures;
static void result(const std::string &what, const std::string &sub, double rel, double limit = 1e-5) {
    const bool ok = rel <= limit;
    if (!ok) failures++;
    fprintf(stderr, "%-34s %-52s max diff / max value %.2e  %s\n", what.c_str(), sub.c_str(), rel, ok ? "ok" : "FAIL");
}
static double rel_diff(const float *want, const float *got, size_t n) {
    double d = 0, mx = 0;
    for (size_t i = 0; i < n; i++) {
        if (!std::isfinite(got[i])) return INFINITY;
        d = std::max(d, std::fabs((double)got[i] - (double)want[i]));
        mx = std::max(mx, std::fabs((double)want[i]));
    }
    return mx > 0 ? d / mx : d;
}
static uint16_t bf16_bits(float f) { // round to nearest even, as the CPU's ggml_compute_fp32_to_bf16
    uint32_t u;
    memcpy(&u, &f, 4);
    return (u & 0x7fffffffu) > 0x7f800000u ? (uint16_t)((u >> 16) | 64u) : (uint16_t)((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}
static std::vector<int> read_ids(const std::string &path) {
    FILE *f = fopen(path.c_str(), "r");
    if (!f) die_errno("open %s", path.c_str());
    std::vector<int> v;
    int x;
    while (fscanf(f, "%d", &x) == 1) v.push_back(x);
    fclose(f);
    return v;
}

int main(int argc, char **argv) {
    if (argc < 3 || access(argv[1], R_OK)) {
        fprintf(stderr, "usage: test_sycl_ple MODEL ORACLE_DIR\n");
        return 77;
    }
    if (!sy_available()) {
        fprintf(stderr, "no Level Zero GPU (%s): skipped\n", sy_error());
        return 77;
    }
    std::vector<int> ids = read_ids(std::string(argv[2]) + "/p1314.ids");
    gguf *g = gguf_open(argv[1]);
    model_params mp = {.n_ctx = 1500, .n_ubatch = 512, .expert_cache_bytes = (size_t)2 << 30, .n_threads = 4, .mtp = 0, .draft_max = 0, .draft_model = nullptr, .gpu = 1, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
    model *m = model_load(argv[1], g, &mp);
    if (!m->gpu) die("no GPU backend");
    if (m->ple_layer < 0) die("the model has no n-gram layer");
    const int il = m->ple_layer, hc = m->hc, D = m->n_embd;
    const size_t row = (size_t)hc * (size_t)D;
    memcpy(m->kv_tokens, ids.data(), ids.size() * sizeof(int));
    fprintf(stderr, "n-gram table: %s rows of %d values (%s)\n", m->ple_type == T_BF16 ? "BF16" : m->ple_type == T_IQ4_NL ? "IQ4_NL" : "other", m->ple_row, "the table tensor of the model file as loaded, not --ngram-table");
    fprintf(stderr, "n-gram conv weights: %s; key matrix type %u, value matrix type %u (BF16 = %u)\n", m->ple_conv_type == T_BF16 ? "BF16" : "F16", m->layers[m->ple_layer].ple_key.t->type, m->layers[m->ple_layer].ple_value.t->type, (unsigned)T_BF16);
    struct Step { int n, pos0; };
    const std::vector<Step> seq = {{37, 0}, {1, 37}, {2, 38}, {64, 40}, {300, 104}, {512, 404}, {1, 916}, {63, 917}};
    int total = 0;
    for (const Step &s : seq) total = std::max(total, s.pos0 + s.n);
    std::vector<float> input((size_t)total * row);
    unsigned seed = 12345;
    for (auto &x : input) { // a bell-shaped value of unit scale (sum of 4 uniforms), the scale of a normalized residual
        float acc = 0;
        for (int k = 0; k < 4; k++) acc += (float)rand_r(&seed) / (float)RAND_MAX - 0.5f;
        x = acc * 1.7f;
    }
    const size_t hist_floats = (size_t)hc * (size_t)D * (size_t)m->ple_hist_len;
    std::string file = argv[1];
    file = file.substr(file.find_last_of('/') + 1);
    struct Cpu { std::vector<float> res_in, res_out, hist_before, hist_after, key, value, gate, normalized; };
    std::vector<Cpu> cpu(seq.size());
    // the CPU: the sequence from a reset history, with the layer's intermediate tensors kept (m->ple_probe)
    model_reset(m);
    for (size_t k = 0; k < seq.size(); k++) {
        const Step &s = seq[k];
        Cpu &c = cpu[k];
        c.res_in.assign(input.begin() + (size_t)s.pos0 * row, input.begin() + (size_t)(s.pos0 + s.n) * row);
        c.res_out = c.res_in;
        c.key.resize((size_t)s.n * row);
        c.value.resize((size_t)s.n * (size_t)D);
        c.gate.resize((size_t)s.n * (size_t)hc);
        c.normalized.resize((size_t)s.n * row);
        ple_probe probe = {c.key.data(), c.value.data(), c.gate.data(), c.normalized.data()};
        m->ple_probe = &probe;
        c.hist_before.assign(m->ple_hist, m->ple_hist + hist_floats);
        m->arena_used = 0;
        model_q4_ple_op(m, il, c.res_out.data(), s.n, s.pos0, 0);
        m->ple_probe = nullptr;
        c.hist_after.assign(m->ple_hist, m->ple_hist + hist_floats);
    }
    const layer *l = &m->layers[il];
    const bool bf16 = m->ple_conv_type == T_BF16;
    const int K = m->ple_conv_kernel, dil = m->ple.ngram, H = m->ple_hist_len;
    auto shared = [](const std::vector<float> &v) {
        float *p = (float *)sy_alloc_shared(v.size() * 4);
        memcpy(p, v.data(), v.size() * 4);
        return p;
    };
    // the stages on the CPU's own inputs
    for (size_t k = 0; k < seq.size(); k++) {
        const Step &s = seq[k];
        const Cpu &c = cpu[k];
        char what[96];
        snprintf(what, sizeof what, "%s n=%d pos=%d", file.c_str(), s.n, s.pos0);
        float *dkey = shared(c.key), *dres = shared(c.res_in), *dvalue = shared(c.value), *dnorm = shared(c.normalized), *dgate = shared(c.gate);
        float *dz = (float *)sy_alloc_shared(c.gate.size() * 4), *dout = (float *)sy_alloc_shared(c.normalized.size() * 4);
        { // the key and value products on the CPU's own rows: the backend's own dense path (the XMX batch kernel from 64 rows)
            std::vector<float> emb_c((size_t)s.n * (size_t)m->ple.n_heads * (size_t)m->ple_row);
            m->arena_used = 0;
            model_q4_ple_rows(m, m->pool, s.n, s.pos0, emb_c.data(), nullptr);
            float *demb = shared(emb_c), *dk = (float *)sy_alloc_shared(c.key.size() * 4), *dv = (float *)sy_alloc_shared(c.value.size() * 4);
            gpu_sycl_dense(l->ple_key.t->type, l->ple_key.data, gguf_row_bytes(l->ple_key.t->type, l->ple_key.n_in), l->ple_key.n_in, l->ple_key.n_out, demb, s.n, dk, nullptr, nullptr);
            gpu_sycl_dense(l->ple_value.t->type, l->ple_value.data, gguf_row_bytes(l->ple_value.t->type, l->ple_value.n_in), l->ple_value.n_in, l->ple_value.n_out, demb, s.n, dv, nullptr, nullptr);
            sk_wait();
            result(what, "stage: the key product on the CPU's rows", rel_diff(c.key.data(), dk, c.key.size()));
            result(what, "stage: the value product on the CPU's rows", rel_diff(c.value.data(), dv, c.value.size()));
            sy_free(demb); sy_free(dk); sy_free(dv);
        }
        sk_ple_gate(dkey, dres, dvalue, l->ple_norm_key, l->ple_norm_query, l->ple_norm_conv, dz, dout, s.n, hc, D, m->rms_eps);
        sk_wait();
        result(what, "stage: the gate z on the CPU's key and residual", rel_diff(c.gate.data(), dz, c.gate.size()));
        result(what, "stage: the normalized rows on the same", rel_diff(c.normalized.data(), dout, c.normalized.size()));
        if (bf16) { // how many elements round to another BF16 value than the CPU's
            size_t flips = 0;
            for (size_t i = 0; i < c.normalized.size(); i++) flips += bf16_bits(dout[i]) != bf16_bits(c.normalized[i]);
            fprintf(stderr, "  %s: %zu of %zu normalized values round to another BF16 value than the CPU's\n", what, flips, c.normalized.size());
        }
        float *dhist = shared(c.hist_before);
        sk_ple_conv(dres, dnorm, dvalue, dgate, dhist, l->ple_conv, s.n, hc, D, K, dil, H, bf16);
        sk_wait();
        result(what, "stage: the conv and the add on the CPU's normalized rows", rel_diff(c.res_out.data(), dres, c.res_out.size()));
        result(what, "stage: the history on the same", rel_diff(c.hist_after.data(), dhist, hist_floats));
        sy_free(dkey); sy_free(dres); sy_free(dvalue); sy_free(dnorm); sy_free(dgate); sy_free(dz); sy_free(dout); sy_free(dhist);
    }
    // the whole operation on the GPU, from a reset history
    model_reset(m);
    for (size_t k = 0; k < seq.size(); k++) {
        const Step &s = seq[k];
        std::vector<float> res = cpu[k].res_in;
        gpu_sycl_q4_ple(m, il, res.data(), s.n, s.pos0);
        char what[96];
        snprintf(what, sizeof what, "%s n=%d pos=%d", file.c_str(), s.n, s.pos0);
        result(what, bf16 ? "whole: the residual (composite limit 2e-4)" : "whole: the residual", rel_diff(cpu[k].res_out.data(), res.data(), res.size()), bf16 ? 2e-4 : 1e-5);
        result(what, "whole: the conv history", rel_diff(cpu[k].hist_after.data(), m->ple_hist, hist_floats), bf16 ? 2e-4 : 1e-5);
    }
    { // --stats "(n-gram reads)": the E-core worker's hash and read seconds must be counted on a GPU run (m->t.ple, overlapped work, not time on the critical path)
        const double before = m->t.ple;
        std::vector<float> res(input.begin(), input.begin() + (size_t)37 * row);
        model_reset(m);
        gpu_sycl_q4_ple(m, il, res.data(), 37, 0);
        const double added = m->t.ple - before;
        fprintf(stderr, "stats: m->t.ple grew by %.4f s over one GPU n-gram call\n", added);
        if (!(added > 0)) { failures++; fprintf(stderr, "stats: the n-gram read time is not counted on the GPU path  FAIL\n"); }
    }
    fprintf(stderr, failures ? "sycl_ple: %d FAILED\n" : "sycl_ple: PASS\n", failures);
    return failures ? 1 : 0;
}
