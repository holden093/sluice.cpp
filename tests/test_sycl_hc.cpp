// Q4.9a: the SYCL kernels of qwen4exp's hyper-connections (sk_hc_norm, sk_hc_split, sk_hc_gate_mix, sk_hc_combine) against the CPU's model_q4_hc_mix and
// model_q4_hc_combine (src/model_qwen4.c) on the mixer tensors of a real Qwen4 file: the first layer's attention mixer, the last layer's FFN mixer and the head mixer.
//   - each kernel on the CPU's own inputs (the intermediate tensors of model_q4_hc_mix, seen through its tap) against the CPU's output;
//   - the whole mixer on the device (the kernels and the matrix kernels that exist) against model_q4_hc_mix, and the quantized input of both matrix products equal to
//     the CPU's, value for value;
//   - the compare rule of test_sycl_kernels (max difference / max value <= 1e-5), bit equality where the CPU result is exact (the 1/hc scale and SiLU), and nothing written
//     beyond the asked outputs. Each kernel and each of the two matrix products gets the CPU's own input at every size.
//   - the whole mixer, at every size, when the up product's input is rounded (BF16, Q8_0, Q8_K): sk_mm's down product is summed in another order than the CPU's, a last-bit
//     difference can flip such a rounding, so the limit is 2 x floor + 1e-6. The floor is the deviation of the CPU's OWN mixer from itself when its down product is replaced by
//     sk_mm's (the GPU's down/inject product of this run), everything after it, the up product included, on the CPU. That product feeds the floor only after it passed its own
//     1e-5 check against the CPU's in the same run; if it did not, the whole-mixer check FAILS (it is never skipped). The floor must not exceed 1.5 x the one recorded in
//     tests/hc_floors.txt for the file, mixer and size. Beside it the test prints a CPU-only lower bound: the same deviation with the CPU's down product summed in SUM_ORDERS
//     other fixed orders, no GPU output involved (information, not the limit: it does not reproduce the GPU's flips). With an F32 up matrix there is no rounding and the
//     limit is 1e-5 (docs/dev/sycl-kernels.md, "The composite mixer rule"). SLUICE_HC_RECORD=path writes the measured floors in the format of tests/hc_floors.txt.
// Q4.10h-a: the fused kernels (check_fused): sk_hc_norm_one bit-equal to the CPU's norm; sk_hc_norm_quant (Q8_0 and Q8_K): the norm bit-equal and the quantized input equal to the CPU's quant_input of
//     it; sk_hc_combine_norm with crops of 0, n/2 and n-1: the residual within the kernel rule of model_q4_hc_combine, the norm of the rows from the crop on bit-equal to the CPU's norm of the residual
//     the kernel wrote (also quantized), the rows before the crop combined and not normed, guards after both outputs. Also checks sk_hc_norm_quant_sc, sk_hc_combine_norm_sc, and sk_hc_gate_mix_res
//     (skip-xn Q8_0 fast path: quantized output bit-equal to CPU, guards after q/d/sc untouched, sk_hc_gate_mix_res matches sk_hc_gate_mix). All at 1, 13, 63, 64, 97, 256 and 512 tokens.
// Usage: test_sycl_hc <Qwen4 part 1 .gguf>. Needs a Level Zero GPU and the file (skips with 77 without).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <set>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

extern "C" {
#include "gguf.h"
#include "model_impl.h"
#include "quant.h"
#include "util.h"
}
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"

static int failures;
static std::string g_file_key;                      // the file's name without its directory
static std::map<std::string, double> g_floors;      // "mixer|n" -> the recorded floor of this file (tests/hc_floors.txt)
static std::string g_floors_path;                   // the table that was read
static bool g_floors_readable;
static std::set<std::string> g_floors_duplicate;   // keys of this file that the table holds twice
static void result(const std::string &what, const char *sub, double rel, long bad, double limit = 1e-5) {
    const bool ok = rel <= limit && bad == 0;
    if (!ok) failures++;
    fprintf(stderr, "%-34s %-78s max diff / max value %.2e  other faults %ld  %s\n", what.c_str(), sub, rel, bad, ok ? "ok" : "FAIL");
}

static double rel_diff(const std::vector<float> &want, const float *got) {
    double d = 0, m = 0;
    for (size_t i = 0; i < want.size(); i++) {
        if (!std::isfinite(got[i])) return INFINITY;
        d = std::max(d, std::fabs((double)got[i] - (double)want[i]));
        m = std::max(m, std::fabs((double)want[i]));
    }
    return m > 0 ? d / m : d;
}
static long bits_differing(const std::vector<float> &want, const float *got) {
    long n = 0;
    for (size_t i = 0; i < want.size(); i++) n += memcmp(&want[i], &got[i], 4) != 0;
    return n;
}
static long untouched(const float *y, size_t from, size_t to) {
    long bad = 0;
    for (size_t i = from; i < to; i++) bad += !std::isnan(y[i]);
    return bad;
}
static void fill_inputs(float *x, size_t n, float scale, unsigned seed) {
    for (size_t i = 0; i < n; i++) x[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * scale * (i % 97 == 0 ? 8.0f : 1.0f);
}

// one tensor of the file in device-readable memory
static uint8_t *read_tensor(const gguf *g, const gguf_tensor *t, size_t bytes) {
    uint8_t *w = (uint8_t *)sy_alloc_shared(bytes);
    const int fd = open(gguf_part_path(g, t->part), O_RDONLY);
    if (fd < 0) die_errno("open the model");
    read_full(fd, w, bytes, t->offset);
    close(fd);
    return w;
}
static matrix load_matrix(const gguf *g, const std::string &name) {
    const gguf_tensor *t = gguf_find_tensor(g, name.c_str());
    if (!t) die("no tensor %s", name.c_str());
    matrix m = {};
    m.t = t;
    m.n_in = (int)t->ne[0];
    m.n_out = (int)t->ne[1];
    m.row_bytes = gguf_row_bytes(t->type, t->ne[0]);
    m.data = read_tensor(g, t, m.row_bytes * (size_t)m.n_out);
    m.dot = quant_dot_for(t->type);
    m.dot4 = quant_dot4_for(t->type);
    return m;
}
static float *load_norm(const gguf *g, const std::string &name, size_t n) {
    const gguf_tensor *t = gguf_find_tensor(g, name.c_str());
    if (!t || t->type != T_F32 || (size_t)t->ne[0] != n) die("no F32 tensor %s of %zu values", name.c_str(), n);
    return (float *)read_tensor(g, t, n * 4);
}

// what model_q4_hc_mix computed, by its tap
struct taps { std::vector<float> norm, gate, mixed, inject; };
static void tap(void *ctx, const char *name, int, const float *data, int n, int width) {
    taps *t = (taps *)ctx;
    std::vector<float> *v = !strcmp(name, "hc_norm") ? &t->norm : !strcmp(name, "hc_gate") ? &t->gate : !strcmp(name, "hc_mixed") ? &t->mixed : !strcmp(name, "hc_inject") ? &t->inject : nullptr;
    if (v) v->assign(data, data + (size_t)n * (size_t)width);
}

struct bufs {
    float *x, *y, *z, *w, *d, *sc; // device-readable scratch
    int8_t *q;
};

static bool is_float(uint32_t type) { return type == T_F32 || type == T_BF16 || type == T_F16; }

// Values and scales of the device's quantized input (b.q, b.d: the layout of sk_quant_q8_0 / sk_quant_q8_k) that differ from the CPU's quant_input bytes cq, over `total` values.
static long quant_differing(const bufs &b, uint32_t type, const std::vector<uint8_t> &cq, size_t total) {
    long bad = 0;
    if (type == T_Q8_0) {
        for (size_t k = 0; k < total / 32; k++) { // block_q8_0: f16 scale, int8 qs[32]
            uint16_t half;
            memcpy(&half, cq.data() + k * 34, 2);
            const _Float16 h = __builtin_bit_cast(_Float16, half);
            const float s = (float)h;
            bad += memcmp(&s, &b.d[k], 4) != 0;
            bad += memcmp(cq.data() + k * 34 + 2, b.q + k * 32, 32) != 0;
        }
    } else {
        for (size_t k = 0; k < total / 256; k++) { // block_q8_k: float d, int8 qs[256], int16 bsums[16]
            bad += memcmp(cq.data() + k * 292, &b.d[k], 4) != 0;
            bad += memcmp(cq.data() + k * 292 + 4, b.q + k * 256, 256) != 0;
        }
    }
    return bad;
}

// Quantizes x (n rows of m's inputs) on the device for m's matrix kernel and counts the values and scales that differ from the CPU's quantization of `cpu`.
static long quantize(const bufs &b, const matrix &m, const float *x, const std::vector<float> &cpu, int n) {
    const uint32_t type = m.t->type;
    const size_t qb = quant_input_bytes(type, m.n_in);
    std::vector<uint8_t> cq(qb * (size_t)n), dq(qb * (size_t)n);
    for (int t = 0; t < n; t++) quant_input(type, cpu.data() + (size_t)t * m.n_in, cq.data() + (size_t)t * qb, m.n_in);
    if (is_float(type)) { // the kernel rounds its float input itself, as the CPU's quant_input does
        for (int t = 0; t < n; t++) quant_input(type, x + (size_t)t * m.n_in, dq.data() + (size_t)t * qb, m.n_in);
        return memcmp(cq.data(), dq.data(), cq.size()) != 0;
    }
    const size_t total = (size_t)n * (size_t)m.n_in;
    if (type == T_Q8_0) sk_quant_q8_0(x, b.q, b.d, (int)total);
    else sk_quant_q8_k(x, b.q, b.d, (int)total);
    sk_wait();
    return quant_differing(b, type, cq, total);
}

static void matmul(const bufs &b, const matrix &m, const float *x, float *y, int n) {
    const bool f = is_float(m.t->type);
    sk_mm(m.t->type, m.data, m.row_bytes, f ? x : nullptr, f ? nullptr : b.q, f ? nullptr : b.d, y, m.n_in, m.n_out, n);
    sk_wait();
}

// The CPU's down product with the 256-value chunks of every row added in another fixed order: order 0 is the reverse, orders 1 to SUM_ORDERS - 1 are shuffles of a fixed
// generator. Each chunk is the CPU's own quantized dot (the same weights, the same quantized input, the dot of src/quant.c over 256 values). No GPU output is involved.
#ifndef SUM_ORDERS
#define SUM_ORDERS 16
#endif
static std::vector<std::vector<float>> down_other_orders(const matrix &down, const std::vector<float> &xn, int n) {
    const uint32_t type = down.t->type;
    const int nch = down.n_in / 256, rows = down.n_out;
    const size_t wb = gguf_row_bytes(type, 256), qb256 = quant_input_bytes(type, 256), qb = quant_input_bytes(type, down.n_in);
    const quant_dot_fn dot = quant_dot_for(type);
    std::vector<std::vector<int>> perm(SUM_ORDERS, std::vector<int>(nch));
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (int k = 0; k < SUM_ORDERS; k++) {
        for (int c = 0; c < nch; c++) perm[k][c] = k == 0 ? nch - 1 - c : c;
        for (int c = nch - 1; k > 0 && c > 0; c--) { // Fisher-Yates with xorshift64
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            std::swap(perm[k][c], perm[k][(int)(rng % (uint64_t)(c + 1))]);
        }
    }
    std::vector<std::vector<float>> out(SUM_ORDERS, std::vector<float>((size_t)n * rows));
    std::vector<uint8_t> q(qb);
    std::vector<float> part(nch);
    for (int t = 0; t < n; t++) {
        quant_input(type, &xn[(size_t)t * down.n_in], q.data(), down.n_in);
        for (int r = 0; r < rows; r++) {
            const uint8_t *w = down.data + (size_t)r * down.row_bytes;
            for (int c = 0; c < nch; c++) part[c] = dot(256, w + (size_t)c * wb, q.data() + (size_t)c * qb256);
            for (int k = 0; k < SUM_ORDERS; k++) {
                float acc = part[perm[k][0]];
                for (int c = 1; c < nch; c++) acc += part[perm[k][c]];
                out[k][(size_t)t * rows + r] = acc;
            }
        }
    }
    return out;
}

// The CPU's mixer from its down product on: 1/hc and SiLU, the CPU's up product, mean over the streams of xn * sigmoid(gate) (hc_mix_task's order).
static std::vector<float> cpu_after_down(model *cpu, const matrix &up, const std::vector<float> &xn, const float *down_out, int rows, int n) {
    const int hc = cpu->hc, D = cpu->n_embd, R = cpu->hc_rank;
    const float inv = 1.0f / (float)hc;
    std::vector<float> lo((size_t)n * R), gate((size_t)n * hc * D), mixed((size_t)n * D), sg((size_t)hc * D);
    for (int t = 0; t < n; t++) {
        for (int k = 0; k < R; k++) lo[(size_t)t * R + k] = down_out[(size_t)t * rows + k] * inv;
        vec_silu(R, &lo[(size_t)t * R], &lo[(size_t)t * R]);
    }
    cpu->arena_used = 0;
    model_mat_mul(cpu, &up, lo.data(), n, gate.data());
    cpu->arena_used = 0;
    for (int t = 0; t < n; t++) {
        vec_sigmoid(hc * D, sg.data(), &gate[(size_t)t * hc * D]);
        const float *x = &xn[(size_t)t * hc * D];
        for (int i = 0; i < D; i++) {
            float acc = x[i] * sg[i];
            for (int s = 1; s < hc; s++) {
                const float p = x[(size_t)s * D + i] * sg[(size_t)s * D + i];
                acc += p;
            }
            mixed[(size_t)t * D + i] = acc * inv;
        }
    }
    return mixed;
}

static void check_mixer(model *cpu, const bufs &b, const std::string &what, const float *w_norm, const matrix &down, const matrix &up, int n_inject, int n) {
    const int hc = cpu->hc, D = cpu->n_embd, R = cpu->hc_rank, rows = R + n_inject;
    const size_t nx = (size_t)n * hc * D, nm = (size_t)n * D, ni = (size_t)n * n_inject, nr = (size_t)n * rows, nl = (size_t)n * R;
    const size_t guard = 4096;
    fill_inputs(b.x, nx, 2.0f, (unsigned)(n + n_inject + down.n_out));
    std::vector<float> x(b.x, b.x + nx), mixed(nm), inject(ni ? ni : 1);
    taps t;
    model_q4_hc_mix(cpu, 3, x.data(), n, w_norm, &down, &up, n_inject, mixed.data(), inject.data(), tap, &t);
    inject.resize(ni);
    if (t.norm.size() != nx || t.gate.size() != nx || t.mixed != mixed) die("the tap did not give the mixer's tensors");
    char sub[160];
    auto nan = [](float *p, size_t k) { for (size_t i = 0; i < k; i++) p[i] = NAN; };

    // each kernel on the CPU's own inputs
    nan(b.y, nx + guard);
    sk_hc_norm(b.x, b.y, w_norm, n, hc, D, cpu->rms_eps);
    sk_wait();
    snprintf(sub, sizeof sub, "sk_hc_norm, n=%d (%ld bits differ)", n, bits_differing(t.norm, b.y));
    result(what, sub, rel_diff(t.norm, b.y), untouched(b.y, nx, nx + guard));

    // the CPU's bottleneck rows: down matmul, 1/hc, SiLU
    std::vector<float> down_out(nr), lo(nl), cpu_inject(ni);
    model_mat_mul(cpu, &down, t.norm.data(), n, down_out.data());
    cpu->arena_used = 0;
    const float inv = 1.0f / (float)hc;
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < R; k++) lo[(size_t)i * R + k] = down_out[(size_t)i * rows + k] * inv;
        vec_silu(R, &lo[(size_t)i * R], &lo[(size_t)i * R]);
        for (int s = 0; s < n_inject; s++) cpu_inject[(size_t)i * n_inject + s] = down_out[(size_t)i * rows + R + s] * inv;
    }
    result(what, "the CPU's inject rows are the ones computed here", 0, bits_differing(inject, cpu_inject.data()));
    memcpy(b.z, down_out.data(), nr * 4);
    nan(b.y, nl + guard);
    nan(b.w, ni + guard);
    sk_hc_split(b.z, b.y, n_inject ? b.w : nullptr, n, R, n_inject, hc);
    sk_wait();
    snprintf(sub, sizeof sub, "sk_hc_split bottleneck, n=%d: bits differing", n);
    result(what, sub, rel_diff(lo, b.y), bits_differing(lo, b.y) + untouched(b.y, nl, nl + guard));
    snprintf(sub, sizeof sub, "sk_hc_split inject, n=%d: bits differing", n);
    result(what, sub, n_inject ? rel_diff(inject, b.w) : 0, bits_differing(inject, b.w) + untouched(b.w, ni, ni + guard));

    memcpy(b.y, t.norm.data(), nx * 4);
    memcpy(b.z, t.gate.data(), nx * 4);
    nan(b.w, nm + guard);
    sk_hc_gate_mix(b.y, b.z, b.w, n, hc, D);
    sk_wait();
    snprintf(sub, sizeof sub, "sk_hc_gate_mix, n=%d", n);
    result(what, sub, rel_diff(mixed, b.w), untouched(b.w, nm, nm + guard));

    // both matrix products on the CPU's inputs: the quantized input equals the CPU's, the product is within the kernel rule
    memcpy(b.y, t.norm.data(), nx * 4);
    snprintf(sub, sizeof sub, "down input, n=%d: quantized values differing from the CPU's", n);
    result(what, sub, 0, quantize(b, down, b.y, t.norm, n));
    nan(b.z, nr + guard);
    matmul(b, down, b.y, b.z, n);
    snprintf(sub, sizeof sub, "down sk_mm on the CPU's input, n=%d", n);
    result(what, sub, rel_diff(down_out, b.z), untouched(b.z, nr, nr + guard));
    const std::vector<float> down_dev(b.z, b.z + nr);
    std::vector<float> cpu_gate(t.gate);
    memcpy(b.w, lo.data(), nl * 4);
    snprintf(sub, sizeof sub, "up input, n=%d: quantized values differing from the CPU's", n);
    result(what, sub, 0, quantize(b, up, b.w, lo, n));
    nan(b.z, nx + guard);
    matmul(b, up, b.w, b.z, n);
    snprintf(sub, sizeof sub, "up sk_mm on the CPU's input, n=%d", n);
    result(what, sub, rel_diff(cpu_gate, b.z), untouched(b.z, nx, nx + guard));

    // the written-out CPU operations after the down product are the CPU's own (the floor uses them)
    result(what, "the written-out CPU operations give model_q4_hc_mix's bits", 0, bits_differing(mixed, cpu_after_down(cpu, up, t.norm, down_out.data(), rows, n).data()));

    // the whole mixer on the device
    fill_inputs(b.x, nx, 2.0f, (unsigned)(n + n_inject + down.n_out));
    nan(b.y, nx);
    sk_hc_norm(b.x, b.y, w_norm, n, hc, D, cpu->rms_eps);
    sk_wait();
    snprintf(sub, sizeof sub, "whole mixer, n=%d: down input quantized as the CPU's", n);
    result(what, sub, 0, quantize(b, down, b.y, t.norm, n));
    nan(b.z, nr);
    matmul(b, down, b.y, b.z, n);
    const std::vector<float> chain_down(b.z, b.z + nr);
    nan(b.w, nl);
    nan(b.x, ni + 1);
    sk_hc_split(b.z, b.w, n_inject ? b.x : nullptr, n, R, n_inject, hc);
    sk_wait();
    std::vector<float> inject_dev(b.x, b.x + ni);
    if (n_inject) {
        snprintf(sub, sizeof sub, "whole mixer, n=%d: inject", n);
        result(what, sub, rel_diff(inject, inject_dev.data()), 0);
    }
    // The up matrix's input follows the down product, so from SK_MM_MIN_N tokens it is not the CPU path's to the bit; what the device quantizes must be the CPU's
    // quantization of those same values.
    const std::vector<float> lo_dev(b.w, b.w + nl);
    snprintf(sub, sizeof sub, "whole mixer, n=%d: up input quantized as the CPU's", n);
    result(what, sub, rel_diff(lo, lo_dev.data()), quantize(b, up, b.w, lo_dev, n));
    nan(b.z, nx);
    matmul(b, up, b.w, b.z, n);
    nan(b.w, nm);
    sk_hc_gate_mix(b.y, b.z, b.w, n, hc, D);
    sk_wait();
    const double deviation = rel_diff(mixed, b.w);

    // the limit of the whole mixer. The floor's input is the down/inject product this chain used, once it has passed the kernel rule against the CPU's product.
    const double down_error = rel_diff(down_out, chain_down.data());
    const bool gate = down_error <= 1e-5;
    double floor = 0, cpu_floor = 0, limit = 1e-5;
    snprintf(sub, sizeof sub, "whole mixer, n=%d: the down product feeding the floor within 1e-5 of the CPU's", n);
    result(what, sub, down_error, 0);
    {
        const std::vector<std::vector<float>> other = down_other_orders(down, t.norm, n);
        std::vector<double> each;
        for (const std::vector<float> &d : other) each.push_back(rel_diff(mixed, cpu_after_down(cpu, up, t.norm, d.data(), rows, n).data()));
        std::sort(each.begin(), each.end());
        cpu_floor = each.back();
    }
    if (gate) {
        floor = rel_diff(mixed, cpu_after_down(cpu, up, t.norm, chain_down.data(), rows, n).data());
        if (up.t->type != T_F32) limit = 2.0 * floor + 1e-6;
        const std::string key = what + "|" + std::to_string(n);
        if (const char *rec = getenv("SLUICE_HC_RECORD")) {
            FILE *f = fopen(rec, "a");
            if (!f) die_errno("open %s", rec);
            fprintf(f, "%s|%s|%.3e|%.3e\n", g_file_key.c_str(), key.c_str(), std::max(floor, 1e-9), cpu_floor); // a recorded floor is positive: 0 means a damaged entry
            fclose(f);
        }
        // The cap is never skipped: a table that cannot be read, a file or size without an entry, and an entry that is not positive all FAIL, with the file and the key named.
        const auto at = g_floors.find(key);
        if (!g_floors_readable) {
            snprintf(sub, sizeof sub, "cap: cannot read the table of floors %s", g_floors_path.c_str());
            result(what, sub, 1, 0);
        } else if (at == g_floors.end()) {
            snprintf(sub, sizeof sub, "cap: no entry \"%s|%s|%d\" in %s", g_file_key.c_str(), what.c_str(), n, g_floors_path.c_str());
            result(what, sub, 1, 0);
        } else if (g_floors_duplicate.count(key)) {
            snprintf(sub, sizeof sub, "cap: duplicate entry \"%s|%s|%d\" in %s", g_file_key.c_str(), what.c_str(), n, g_floors_path.c_str());
            result(what, sub, 1, 0);
        } else if (!(at->second > 0)) {
            snprintf(sub, sizeof sub, "cap: the entry \"%s|%s|%d\" in %s is %.3e, not positive", g_file_key.c_str(), what.c_str(), n, g_floors_path.c_str(), at->second);
            result(what, sub, 1, 0);
        } else {
            snprintf(sub, sizeof sub, "floor n=%d (%.2e) within 1.5 x the recorded %.2e (+1e-7)", n, floor, at->second);
            result(what, sub, floor, 0, 1.5 * at->second + 1e-7);
        }
    } else {
        result(what, "whole mixer not judged: its down product failed the check above (no floor from an unverified product)", 1, 0);
    }
    snprintf(sub, sizeof sub, "whole mixer, n=%d: mixed (floor %.2e, CPU-only lower bound %.2e, limit %.2e)", n, floor, cpu_floor, limit);
    result(what, sub, deviation, 0, limit);
    cpu->arena_used = 0;
}

// Q4.10h-a: the fused kernels. The norm of all streams in one launch (sk_hc_norm_one), with the quantization fused (sk_hc_norm_quant, both block formats), and the combine fused with the
// norm of the rows that follow (sk_hc_combine_norm, with a crop and without), on the CPU's own inputs at the real mixer's norm weight.
//   - sk_hc_norm_one is bit-equal to the CPU's norm (model_q4_hc_mix's hc_norm tap), and to sk_hc_norm's;
//   - the quantized input of sk_hc_norm_quant equals the CPU's quant_input of the CPU's norm, value for value and scale for scale, and its float output is the same norm;
//   - sk_hc_combine_norm: the residual is the CPU's model_q4_hc_combine within the kernel rule (1e-5 of the largest value); the norm output is the CPU's norm OF THE RESIDUAL THE KERNEL WROTE,
//     bit for bit (the residuals differ in the last bits: sigmoid is not the CPU's, which the combine's own rule allows), also quantized; the rows before the crop are combined and
//     not normed; nothing is written beyond the buffers (guards).
static void cpu_norm_rows(const model *cpu, const float *x, const float *w, int rows, float *y) {
    for (int r = 0; r < rows; r++) model_rms_norm_mul(cpu->n_embd, y + (size_t)r * cpu->n_embd, x + (size_t)r * cpu->n_embd, w + (size_t)(r % cpu->hc) * cpu->n_embd, cpu->rms_eps);
}
static void check_fused(model *cpu, const bufs &b, const std::string &what, const float *w_norm, int n) {
    const int hc = cpu->hc, D = cpu->n_embd;
    const size_t nx = (size_t)n * hc * D, nm = (size_t)n * D, ni = (size_t)n * hc, guard = 4096;
    char sub[160];
    auto nan = [](float *p, size_t k) { for (size_t i = 0; i < k; i++) p[i] = NAN; };
    fill_inputs(b.x, nx, 2.0f, (unsigned)(n * 7 + 1));
    std::vector<float> x(b.x, b.x + nx), want(nx);
    cpu_norm_rows(cpu, x.data(), w_norm, n * hc, want.data());
    // one launch for all streams
    nan(b.y, nx + guard);
    sk_hc_norm_one(b.x, b.y, w_norm, n, hc, D, cpu->rms_eps);
    sk_wait();
    snprintf(sub, sizeof sub, "sk_hc_norm_one, n=%d (%ld bits differ)", n, bits_differing(want, b.y));
    result(what, sub, rel_diff(want, b.y), bits_differing(want, b.y) + untouched(b.y, nx, nx + guard));
    // with the quantization of the rows
    for (uint32_t wtype : {(uint32_t)T_Q8_0, (uint32_t)T_Q4_K}) {
        const size_t qb = quant_input_bytes(wtype, hc * D);
        std::vector<uint8_t> cq(qb * (size_t)n);
        for (int t = 0; t < n; t++) quant_input(wtype, want.data() + (size_t)t * hc * D, cq.data() + (size_t)t * qb, hc * D);
        nan(b.y, nx + guard);
        memset(b.q, 0x5a, nx);
        sk_hc_norm_quant(wtype, b.x, b.y, w_norm, n, hc, D, cpu->rms_eps, b.q, b.d);
        sk_wait();
        snprintf(sub, sizeof sub, "sk_hc_norm_quant %s, n=%d: norm bits differing", wtype == T_Q8_0 ? "Q8_0" : "Q8_K", n);
        result(what, sub, rel_diff(want, b.y), bits_differing(want, b.y) + untouched(b.y, nx, nx + guard));
        snprintf(sub, sizeof sub, "sk_hc_norm_quant %s, n=%d: quantized values differing from the CPU's", wtype == T_Q8_0 ? "Q8_0" : "Q8_K", n);
        result(what, sub, 0, quant_differing(b, wtype, cq, nx));
    }
    // skip-xn Q8_0 fast path: sk_hc_norm_quant_sc + sk_hc_gate_mix_res
    {
        const size_t qb = quant_input_bytes(T_Q8_0, hc * D), nd = nx / 32;
        std::vector<uint8_t> cq(qb * (size_t)n);
        for (int t = 0; t < n; t++) quant_input(T_Q8_0, want.data() + (size_t)t * hc * D, cq.data() + (size_t)t * qb, hc * D);
        memset(b.q, 0x5a, nx + guard);
        nan(b.d, nd + guard / 32);
        nan(b.sc, ni + guard);
        sk_hc_norm_quant_sc(T_Q8_0, b.x, w_norm, n, hc, D, cpu->rms_eps, b.q, b.d, b.sc);
        sk_wait();
        long q_guard = 0;
        for (size_t i = nx; i < nx + guard; i++) q_guard += b.q[i] != 0x5a;
        snprintf(sub, sizeof sub, "sk_hc_norm_quant_sc Q8_0, n=%d: quantized values differing from the CPU's", n);
        result(what, sub, 0, quant_differing(b, T_Q8_0, cq, nx) + q_guard + untouched(b.d, nd, nd + guard / 32) + untouched(b.sc, ni, ni + guard));
        // reconstruct (res * sc) * w * sigmoid(gate) via sk_hc_gate_mix_res vs sk_hc_gate_mix(want, gate)
        fill_inputs(b.z, nx, 3.0f, (unsigned)(n * 17 + 3));
        nan(b.w, nm + guard);
        memcpy(b.y, want.data(), nx * 4);
        sk_hc_gate_mix(b.y, b.z, b.w, n, hc, D);
        sk_wait();
        std::vector<float> ref_mixed(b.w, b.w + nm);
        nan(b.w, nm + guard);
        std::vector<float> w_dev(w_norm, w_norm + (size_t)hc * D);
        memcpy(b.y, w_dev.data(), (size_t)hc * D * 4);
        sk_hc_gate_mix_res(b.x, b.y, b.sc, b.z, b.w, n, hc, D);
        sk_wait();
        snprintf(sub, sizeof sub, "sk_hc_gate_mix_res, n=%d (%ld bits differ vs sk_hc_gate_mix)", n, bits_differing(ref_mixed, b.w));
        result(what, sub, rel_diff(ref_mixed, b.w), untouched(b.w, nm, nm + guard));
    }
    // the combine fused with the norm of the rows from `crop` on
    std::vector<int> crops = {0};
    if (n > 1) crops.push_back(n / 2);
    if (n > 2) crops.push_back(n - 1);
    for (int crop : crops) {
        for (uint32_t wtype : {(uint32_t)0, (uint32_t)T_Q8_0, (uint32_t)T_Q4_K}) {
            const int m = n - crop;
            const size_t ny = (size_t)m * hc * D;
            fill_inputs(b.x, nx, 6.0f, (unsigned)n + 11);
            for (size_t i = nx; i < nx + guard; i++) b.x[i] = NAN;
            fill_inputs(b.z, nm, 4.0f, (unsigned)n + 12);
            fill_inputs(b.w, ni, 6.0f, (unsigned)n + 13);
            std::vector<float> res(b.x, b.x + nx), block(b.z, b.z + nm), inject(b.w, b.w + ni);
            model_q4_hc_combine(cpu, res.data(), block.data(), inject.data(), n);
            nan(b.y, nx + guard);
            memset(b.q, 0x5a, nx);
            sk_hc_combine_norm(wtype, b.x, b.z, b.w, b.y, w_norm, n, crop, hc, D, cpu->rms_eps, b.q, b.d);
            sk_wait();
            const char *wn = wtype == 0 ? "float" : wtype == T_Q8_0 ? "Q8_0" : "Q8_K";
            snprintf(sub, sizeof sub, "sk_hc_combine_norm %s, n=%d crop=%d: residual (%ld bits differ)", wn, n, crop, bits_differing(res, b.x));
            result(what, sub, rel_diff(res, b.x), untouched(b.x, nx, nx + guard));
            std::vector<float> got(b.x, b.x + nx), norm(ny);
            cpu_norm_rows(cpu, got.data() + (size_t)crop * hc * D, w_norm, m * hc, norm.data());
            snprintf(sub, sizeof sub, "sk_hc_combine_norm %s, n=%d crop=%d: norm of the rows from the crop, bits differing", wn, n, crop);
            result(what, sub, rel_diff(norm, b.y), bits_differing(norm, b.y) + untouched(b.y, ny, nx + guard));
            if (wtype) {
                const size_t qb = quant_input_bytes(wtype, hc * D);
                std::vector<uint8_t> cq(qb * (size_t)m);
                for (int t = 0; t < m; t++) quant_input(wtype, norm.data() + (size_t)t * hc * D, cq.data() + (size_t)t * qb, hc * D);
                snprintf(sub, sizeof sub, "sk_hc_combine_norm %s, n=%d crop=%d: quantized values differing from the CPU's", wn, n, crop);
                result(what, sub, 0, quant_differing(b, wtype, cq, ny));
            }
        }
        // skip-xn Q8_0 combine + norm + quant: sk_hc_combine_norm_sc + sk_hc_gate_mix_res
        {
            const int m = n - crop;
            const size_t ny = (size_t)m * hc * D, nd = ny / 32, nsc = (size_t)m * hc;
            fill_inputs(b.x, nx, 6.0f, (unsigned)n + 21);
            for (size_t i = nx; i < nx + guard; i++) b.x[i] = NAN;
            fill_inputs(b.z, nm, 4.0f, (unsigned)n + 22);
            fill_inputs(b.w, ni, 6.0f, (unsigned)n + 23);
            std::vector<float> res(b.x, b.x + nx), block(b.z, b.z + nm), inject(b.w, b.w + ni);
            model_q4_hc_combine(cpu, res.data(), block.data(), inject.data(), n);
            memset(b.q, 0x5a, nx + guard);
            nan(b.d, nx / 32 + guard / 32);
            nan(b.sc, ni + guard);
            sk_hc_combine_norm_sc(T_Q8_0, b.x, b.z, b.w, w_norm, n, crop, hc, D, cpu->rms_eps, b.q, b.d, b.sc);
            sk_wait();
            snprintf(sub, sizeof sub, "sk_hc_combine_norm_sc Q8_0, n=%d crop=%d: residual (%ld bits differ)", n, crop, bits_differing(res, b.x));
            result(what, sub, rel_diff(res, b.x), untouched(b.x, nx, nx + guard));
            std::vector<float> got(b.x, b.x + nx), norm(ny);
            cpu_norm_rows(cpu, got.data() + (size_t)crop * hc * D, w_norm, m * hc, norm.data());
            const size_t qb = quant_input_bytes(T_Q8_0, hc * D);
            std::vector<uint8_t> cq(qb * (size_t)m);
            for (int t = 0; t < m; t++) quant_input(T_Q8_0, norm.data() + (size_t)t * hc * D, cq.data() + (size_t)t * qb, hc * D);
            long q_guard = 0;
            for (size_t i = ny; i < ny + guard; i++) q_guard += b.q[i] != 0x5a;
            snprintf(sub, sizeof sub, "sk_hc_combine_norm_sc Q8_0, n=%d crop=%d: quantized values differing from the CPU's", n, crop);
            result(what, sub, 0, quant_differing(b, T_Q8_0, cq, ny) + q_guard + untouched(b.d, nd, nd + guard / 32) + untouched(b.sc, nsc, nsc + guard));
            // verify sc feeds sk_hc_gate_mix_res cleanly for the post-crop rows
            const size_t mg = (size_t)m * D;
            fill_inputs(b.z, ny, 3.0f, (unsigned)(n * 29 + crop + 5));
            nan(b.w, mg + guard);
            memcpy(b.y, norm.data(), ny * 4);
            sk_hc_gate_mix(b.y, b.z, b.w, m, hc, D);
            sk_wait();
            std::vector<float> ref_mixed(b.w, b.w + mg);
            nan(b.w, mg + guard);
            memcpy(b.y, w_norm, (size_t)hc * D * 4);
            sk_hc_gate_mix_res(b.x + (size_t)crop * hc * D, b.y, b.sc, b.z, b.w, m, hc, D);
            sk_wait();
            snprintf(sub, sizeof sub, "sk_hc_combine_norm_sc+gate_mix_res, n=%d crop=%d (%ld bits differ)", n, crop, bits_differing(ref_mixed, b.w));
            result(what, sub, rel_diff(ref_mixed, b.w), untouched(b.w, mg, mg + guard));
        }
    }
}

static void check_combine(model *cpu, const bufs &b, int n) {
    const int hc = cpu->hc, D = cpu->n_embd;
    const size_t nx = (size_t)n * hc * D, nm = (size_t)n * D, ni = (size_t)n * hc, guard = 4096;
    fill_inputs(b.y, nx, 6.0f, (unsigned)n + 1);
    for (size_t i = nx; i < nx + guard; i++) b.y[i] = NAN;
    fill_inputs(b.z, nm, 4.0f, (unsigned)n + 2);
    fill_inputs(b.w, ni, 6.0f, (unsigned)n + 3);
    std::vector<float> res(b.y, b.y + nx), block(b.z, b.z + nm), inject(b.w, b.w + ni);
    model_q4_hc_combine(cpu, res.data(), block.data(), inject.data(), n);
    sk_hc_combine(b.y, b.z, b.w, n, hc, D);
    sk_wait();
    char sub[160];
    snprintf(sub, sizeof sub, "sk_hc_combine, n=%d (%ld bits differ)", n, bits_differing(res, b.y));
    result("combine", sub, rel_diff(res, b.y), untouched(b.y, nx, nx + guard));
}

int main(int argc, char **argv) {
    if (argc != 2 || access(argv[1], R_OK)) {
        fprintf(stderr, "skip: no Qwen4 model\n");
        return 77;
    }
    if (!sy_available()) {
        fprintf(stderr, "no Level Zero GPU (%s): skipped\n", sy_error());
        return 77;
    }
    gguf *g = gguf_open(argv[1]);
    g_file_key = strrchr(argv[1], '/') ? strrchr(argv[1], '/') + 1 : argv[1];
    const char *floors_path = getenv("SLUICE_HC_FLOORS") ? getenv("SLUICE_HC_FLOORS") : HC_FLOORS; // the override is for the mutant rows of the cap
    g_floors_path = floors_path;
    if (FILE *f = fopen(floors_path, "r")) { // file|mixer|n|floor
        g_floors_readable = true;
        char line[256];
        while (fgets(line, sizeof line, f)) {
            if (*line == '#') continue;
            line[strcspn(line, "\n")] = 0;
            std::vector<std::string> col; // file, mixer, n, floor, CPU-only lower bound
            for (char *at = line, *tok; (tok = strsep(&at, "|"));) col.push_back(tok);
            if (col.size() == 5 && col[0] == g_file_key) {
                const std::string k = col[1] + "|" + col[2];
                if (g_floors.count(k)) g_floors_duplicate.insert(k);
                g_floors[k] = atof(col[3].c_str());
            }
        }
        fclose(f);
    }
    // the least of a model that model_q4_hc_mix and model_q4_hc_combine read
    model *cpu = (model *)calloc(1, sizeof *cpu);
    cpu->n_threads = 4;
    cpu->pool = pool_create(4);
    cpu->n_embd = (int)gguf_u32(g, "qwen4exp.embedding_length");
    cpu->hc = (int)gguf_u32(g, "qwen4exp.hyper_connection.count");
    cpu->hc_rank = (int)gguf_u32(g, "qwen4exp.hyper_connection.low_rank");
    cpu->rms_eps = gguf_f32(g, "qwen4exp.attention.layer_norm_rms_epsilon");
    cpu->arena_cap = (size_t)1 << 30;
    cpu->arena = (uint8_t *)mmap(NULL, cpu->arena_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (cpu->arena == MAP_FAILED) die_errno("mmap");
    const int hc = cpu->hc, D = cpu->n_embd, R = cpu->hc_rank, last = (int)gguf_u32(g, "qwen4exp.block_count") - 2; // the last block is the MTP head's

    const size_t most = (size_t)513 * hc * D + 8192;
    bufs b;
    b.x = (float *)sy_alloc_shared(most * 4);
    b.y = (float *)sy_alloc_shared(most * 4);
    b.z = (float *)sy_alloc_shared(most * 4);
    b.w = (float *)sy_alloc_shared(most * 4);
    b.d = (float *)sy_alloc_shared((most / 32 + 4096) * 4);
    b.sc = (float *)sy_alloc_shared((size_t)(513 * hc + 4096) * 4);
    b.q = (int8_t *)sy_alloc_shared(most);

    struct mixer { std::string what, norm, down, up; int n_inject; };
    const std::string l = "blk." + std::to_string(last) + ".";
    const mixer mixers[] = {
        {"layer 0 attention mixer", "blk.0.hc_attn_norm.weight", "blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight", hc},
        {"layer " + std::to_string(last) + " FFN mixer", l + "hc_ffn_norm.weight", l + "hc_ffn_down_inject.weight", l + "hc_ffn_up.weight", hc},
        {"head mixer", "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", 0},
    };
    for (const mixer &mx : mixers) {
        const float *w_norm = load_norm(g, mx.norm, (size_t)hc * D);
        const matrix down = load_matrix(g, mx.down), up = load_matrix(g, mx.up);
        if (down.n_in != hc * D || down.n_out != R + mx.n_inject || up.n_in != R || up.n_out != hc * D) die("%s has unexpected shapes", mx.what.c_str());
        fprintf(stderr, "%s: down type %u, up type %u\n", mx.what.c_str(), down.t->type, up.t->type);
        for (int n : {1, 13, 63, 64, 97, 256, 512}) check_mixer(cpu, b, mx.what, w_norm, down, up, mx.n_inject, n);
        for (int n : {1, 13, 63, 64, 97, 256, 512}) check_fused(cpu, b, mx.what, w_norm, n);
    }
    for (int n : {1, 13, 97}) check_combine(cpu, b, n);

    fprintf(stderr, failures ? "sycl_hc: %d FAILED\n" : "sycl_hc: PASS\n", failures);
    return failures ? 1 : 0;
}
