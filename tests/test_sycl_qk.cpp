// Q4.8: the SYCL matrix kernels of the Unsloth Qwen4 file's weight types that the GPU path lacked (Q4_K, Q5_K, BF16) against the CPU kernels of src/quant.c, on real
// tensors of that file and on random blocks, with the compare rule of test_sycl_kernels (max difference / max value <= 1e-5) and its bit-identity rules:
//   - the quantized input of the Q4_K and Q5_K kernels (Q8_K) equals the CPU's, values and scales; BF16 kernels round their float input exactly as the CPU does;
//   - sk_mv in every layout; sk_mm (which below SK_MM_MIN_N inputs must give sk_mv's bits) and every batch configuration;
//   - routed experts: sk_mm_experts and every configuration, the few-member kernel (same bits as the joint_matrix kernel), sk_mm_experts2 (same bits as two launches);
//   - outputs outside the asked rows stay untouched.
// SYCL_CHECK_TIME=1 times the new kernels against IQ4_XS on the same shapes. SYCL_CHECK_CASE=text runs the cases whose name contains it.
// Usage: test_sycl_qk <Unsloth Qwen4 part 1 .gguf>. Needs a Level Zero GPU and the file (skips with 77 without).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <immintrin.h>
#include <unistd.h>
#include <vector>

extern "C" {
#include "gguf.h"
#include "quant.h"
#include "util.h"
}
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"

static int failures;
static const char *tn(uint32_t t) { return t == T_Q4_K ? "q4_k" : t == T_Q5_K ? "q5_k" : t == T_BF16 ? "bf16" : t == T_IQ4_XS ? "iq4_xs" : "?"; }
static bool is_float(uint32_t t) { return t == T_BF16; }

static void result(const char *what, const char *sub, double rel, long bad) {
    const bool ok = rel <= 1e-5 && bad == 0;
    if (!ok) failures++;
    fprintf(stderr, "%-34s %-52s max diff / max value %.2e  other faults %ld  %s\n", what, sub, rel, bad, ok ? "ok" : "FAIL");
}

// one matrix in device-readable memory: `groups` matrices of rows x n_in (a dense matrix has one group)
struct mat {
    uint32_t type;
    int n_in, rows, groups;
    size_t row_bytes;
    std::vector<uint8_t *> w;
};

static void fill_inputs(float *x, size_t n, unsigned seed) {
    for (size_t i = 0; i < n; i++) x[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * (i % 97 == 0 ? 8.0f : 1.0f);
}

static mat load(const gguf *g, const char *name, int rows, int groups) {
    const gguf_tensor *t = gguf_find_tensor(g, name);
    if (!t) die("no tensor %s", name);
    mat m = {t->type, (int)t->ne[0], rows ? rows : (int)t->ne[1], groups, gguf_row_bytes(t->type, t->ne[0]), {}};
    const int fd = open(gguf_part_path(g, t->part), O_RDONLY);
    if (fd < 0) die_errno("open the model");
    for (int e = 0; e < groups; e++) {
        uint8_t *w = (uint8_t *)sy_alloc_shared(m.row_bytes * (size_t)m.rows);
        // expert e of a 3-D tensor: experts 3, 64, 129, 255 and so on, spread over the 256
        const size_t at = t->ne[2] > 1 ? (size_t)((3 + e * 61) % t->ne[2]) * m.row_bytes * (size_t)t->ne[1] : 0;
        read_full(fd, w, m.row_bytes * (size_t)m.rows, t->offset + at);
        m.w.push_back(w);
    }
    close(fd);
    return m;
}

// random blocks: any bytes are valid Q4_K / Q5_K / IQ4_XS data once the half-precision scales are finite and small
static mat random_mat(uint32_t type, int n_in, int rows, int groups, unsigned seed) {
    mat m = {type, n_in, rows, groups, gguf_row_bytes(type, n_in), {}};
    const size_t blk = type == T_Q4_K ? 144 : type == T_Q5_K ? 176 : 136;
    for (int e = 0; e < groups; e++) {
        uint8_t *w = (uint8_t *)sy_alloc_shared(m.row_bytes * (size_t)rows);
        for (size_t i = 0; i < m.row_bytes * (size_t)rows; i++) w[i] = (uint8_t)rand_r(&seed);
        for (size_t b = 0; b < m.row_bytes * (size_t)rows / blk; b++) {
            const uint16_t d = (uint16_t)(0x2000 + rand_r(&seed) % 0x0800), dmin = (uint16_t)(0x2000 + rand_r(&seed) % 0x0800);
            memcpy(w + b * blk, &d, 2);
            if (type != T_IQ4_XS) memcpy(w + b * blk + 2, &dmin, 2);
        }
        m.w.push_back(w);
    }
    return m;
}

struct bufs {
    float *x, *y, *d;
    int8_t *q;
    uint32_t *in_idx, *out_idx, *tiles;
    const void **table;
};

// Quantizes the n inputs on the device and checks them against the CPU's; returns the CPU's quantized inputs.
static std::vector<uint8_t> quantize(const bufs &b, const mat &m, int n, long *bad) {
    const size_t qb = quant_input_bytes(m.type, m.n_in);
    std::vector<uint8_t> cq(qb * (size_t)n);
    for (int t = 0; t < n; t++) quant_input(m.type, b.x + (size_t)t * m.n_in, cq.data() + (size_t)t * qb, m.n_in);
    *bad = 0;
    if (is_float(m.type)) return cq;
    for (size_t i = 0; i < (size_t)n * m.n_in; i++) b.q[i] = 99;
    for (size_t i = 0; i < (size_t)n * m.n_in / 256; i++) b.d[i] = NAN;
    sk_quant_q8_k(b.x, b.q, b.d, n * m.n_in);
    sk_wait();
    for (size_t k = 0; k < (size_t)n * m.n_in / 256; k++) {
        const uint8_t *cb = cq.data() + k * 292; // block_q8_k: float d, int8 qs[256], int16 bsums[16]
        *bad += memcmp(cb, &b.d[k], 4) != 0;
        *bad += memcmp(cb + 4, b.q + k * 256, 256) != 0;
    }
    return cq;
}

static double rel_diff(const std::vector<double> &want, const float *got) {
    double d = 0, m = 0;
    for (size_t i = 0; i < want.size(); i++) {
        const double g = got[i];
        if (!std::isfinite(g)) return INFINITY;
        d = std::max(d, std::fabs(g - want[i]));
        m = std::max(m, std::fabs(want[i]));
    }
    return m > 0 ? d / m : d;
}

static long untouched(const float *y, size_t from, size_t to) {
    long bad = 0;
    for (size_t i = from; i < to; i++) bad += !std::isnan(y[i]);
    return bad;
}

static const float *fx(const bufs &b, const mat &m, int t) { return is_float(m.type) ? b.x + (size_t)t * m.n_in : nullptr; }
static const int8_t *fq(const bufs &b, const mat &m, int t) { return is_float(m.type) ? nullptr : b.q + (size_t)t * m.n_in; }
static const float *fd(const bufs &b, const mat &m, int t) { return is_float(m.type) ? nullptr : b.d + (size_t)t * (m.n_in / 256); }

static bool skip(const char *what) { return getenv("SYCL_CHECK_CASE") && !strstr(what, getenv("SYCL_CHECK_CASE")); }

// Dense: one input through every sk_mv layout; 13 inputs through sk_mm with sk_mv's bits; 64 and 97 through sk_mm and every batch configuration.
static void check_dense(const bufs &b, const char *what, const mat &m) {
    if (skip(what)) return;
    const uint8_t *w = m.w[0];
    const quant_dot_fn dot = quant_dot_for(m.type);
    const size_t qb = quant_input_bytes(m.type, m.n_in);
    char sub[160];
    for (int n : {1, 13, 64, 97}) {
        fill_inputs(b.x, (size_t)n * m.n_in, (unsigned)(m.n_in + m.rows + n));
        long bad_q;
        const std::vector<uint8_t> cq = quantize(b, m, n, &bad_q);
        if (!is_float(m.type)) {
            snprintf(sub, sizeof sub, "quantized input, n=%d", n);
            result(what, sub, 0, bad_q);
        }
        std::vector<double> ref((size_t)n * m.rows);
        for (int t = 0; t < n; t++)
            for (int r = 0; r < m.rows; r++) ref[(size_t)t * m.rows + r] = dot(m.n_in, w + (size_t)r * m.row_bytes, cq.data() + (size_t)t * qb);
        const size_t all = (size_t)(n + 1) * m.rows;
        auto clear = [&] { for (size_t i = 0; i < all; i++) b.y[i] = NAN; };
        if (n == 1) {
            for (int v = 0; v < sk_mv_variants(m.type); v++) {
                clear();
                sk_mv_variant(m.type, v, w, m.row_bytes, fx(b, m, 0), fq(b, m, 0), fd(b, m, 0), b.y, m.n_in, m.rows);
                sk_wait();
                snprintf(sub, sizeof sub, "sk_mv [%s]%s", sk_mv_variant_name(m.type, v), v == sk_mv_default(m.type) ? "*" : "");
                result(what, sub, rel_diff(ref, b.y), untouched(b.y, ref.size(), all));
            }
            continue;
        }
        clear();
        sk_mm(m.type, w, m.row_bytes, fx(b, m, 0), fq(b, m, 0), fd(b, m, 0), b.y, m.n_in, m.rows, n);
        sk_wait();
        snprintf(sub, sizeof sub, "sk_mm, n=%d", n);
        result(what, sub, rel_diff(ref, b.y), untouched(b.y, ref.size(), all));
        if (n < SK_MM_MIN_N) { // every input as sk_mv gives it, bit for bit
            std::vector<float> batch(b.y, b.y + ref.size());
            long differ = 0;
            for (int t = 0; t < n; t++) {
                sk_mv(m.type, w, m.row_bytes, fx(b, m, t), fq(b, m, t), fd(b, m, t), b.y, m.n_in, m.rows);
                sk_wait();
                differ += memcmp(b.y, batch.data() + (size_t)t * m.rows, (size_t)m.rows * 4) != 0;
            }
            snprintf(sub, sizeof sub, "sk_mm, n=%d: inputs differing from sk_mv's bits", n);
            result(what, sub, 0, differ);
        } else if (!is_float(m.type)) {
            for (int v = 0; v < sk_mm_variants(m.type); v++) {
                clear();
                sk_mm_variant(m.type, v, w, m.row_bytes, nullptr, b.q, b.d, b.y, m.n_in, m.rows, n);
                sk_wait();
                snprintf(sub, sizeof sub, "n=%d [%s]", n, sk_mm_variant_name(m.type, v));
                result(what, sub, rel_diff(ref, b.y), untouched(b.y, ref.size(), all));
            }
        }
    }
}

// Routed experts: members cnt[e] of expert e, scattered input and output rows.
static void check_experts(const bufs &b, const char *what, const mat &m, const std::vector<int> &cnt, bool few) {
    if (skip(what)) return;
    const int ne = (int)cnt.size();
    int total = 0;
    for (int c : cnt) total += c;
    const int n_inputs = total + 3;
    int n_tiles = 0, at = 0;
    for (int e = 0; e < ne; e++) {
        b.table[e] = m.w[(size_t)e % m.w.size()];
        for (int m0 = 0; m0 < cnt[e]; m0 += SK_TILE, n_tiles++) {
            b.tiles[4 * n_tiles] = (uint32_t)e;
            b.tiles[4 * n_tiles + 1] = (uint32_t)(at + m0);
            b.tiles[4 * n_tiles + 2] = (uint32_t)std::min(SK_TILE, cnt[e] - m0);
            b.tiles[4 * n_tiles + 3] = 0;
        }
        at += cnt[e];
    }
    for (int i = 0; i < total; i++) {
        b.in_idx[i] = (uint32_t)((i * 7 + 1) % n_inputs);
        b.out_idx[i] = (uint32_t)(total - 1 - i);
    }
    fill_inputs(b.x, (size_t)n_inputs * m.n_in, (unsigned)(m.n_in + total));
    long bad_q;
    const std::vector<uint8_t> cq = quantize(b, m, n_inputs, &bad_q);
    char sub[160];
    result(what, "quantized input", 0, bad_q);
    const quant_dot_fn dot = quant_dot_for(m.type);
    const size_t qb = quant_input_bytes(m.type, m.n_in);
    std::vector<double> ref((size_t)total * m.rows);
    for (int t = 0; t < n_tiles; t++)
        for (uint32_t k = 0; k < b.tiles[4 * t + 2]; k++) {
            const uint32_t mem = b.tiles[4 * t + 1] + k;
            const uint8_t *w = (const uint8_t *)b.table[b.tiles[4 * t]];
            for (int r = 0; r < m.rows; r++) ref[(size_t)b.out_idx[mem] * m.rows + r] = dot(m.n_in, w + (size_t)r * m.row_bytes, cq.data() + (size_t)b.in_idx[mem] * qb);
        }
    const size_t all = (size_t)(total + 1) * m.rows;
    auto clear = [&] { for (size_t i = 0; i < all; i++) b.y[i] = NAN; };
    auto run = [&](int v) {
        clear();
        if (v < 0) sk_mm_experts(m.type, b.table, b.tiles, n_tiles, b.in_idx, b.out_idx, m.row_bytes, nullptr, b.q, b.d, b.y, m.n_in, m.rows, m.rows);
        else sk_mm_experts_variant(m.type, v, b.table, b.tiles, n_tiles, b.in_idx, b.out_idx, m.row_bytes, nullptr, b.q, b.d, b.y, m.n_in, m.rows, m.rows);
        sk_wait();
    };
    run(-1);
    result(what, "sk_mm_experts", rel_diff(ref, b.y), untouched(b.y, ref.size(), all));
    const std::vector<float> first(b.y, b.y + ref.size());
    if (few) {
        result(what, "the call took the few-member kernel", 0, sk_experts_last() != SK_EXP_MV);
        sk_experts_allow_mv(0);
        run(-1);
        sk_experts_allow_mv(1);
        result(what, "few-member kernel against joint_matrix: bits differing", rel_diff(ref, b.y), memcmp(b.y, first.data(), ref.size() * 4) != 0);
    } else {
        for (int v = 0; v < sk_mm_variants(m.type); v++) {
            run(v);
            snprintf(sub, sizeof sub, "[%s]", sk_mm_variant_name(m.type, v));
            result(what, sub, rel_diff(ref, b.y), untouched(b.y, ref.size(), all));
        }
    }
    // gate and up in one launch: the second table is the first one's experts in reverse order
    for (int e = 0; e < ne; e++) b.table[ne + e] = m.w[(size_t)(e + 1) % m.w.size()];
    float *y2 = b.y + all, *y3 = y2 + all;
    for (size_t i = 0; i < 2 * all; i++) y2[i] = NAN;
    sk_mm_experts(m.type, b.table + ne, b.tiles, n_tiles, b.in_idx, b.out_idx, m.row_bytes, nullptr, b.q, b.d, b.y, m.n_in, m.rows, m.rows);
    sk_wait();
    const std::vector<float> second(b.y, b.y + ref.size());
    sk_mm_experts2(m.type, m.type, b.table, b.table + ne, b.tiles, n_tiles, b.in_idx, b.out_idx, m.row_bytes, m.row_bytes, nullptr, b.q, b.d, y2, y3, m.n_in, m.rows, m.rows);
    sk_wait();
    result(what, "sk_mm_experts2 against two launches: bits differing", 0, (memcmp(y2, first.data(), ref.size() * 4) != 0) + (memcmp(y3, second.data(), ref.size() * 4) != 0));
}

// BF16 kernels see the input rounded to BF16 exactly as the CPU rounds it: with weight rows that pick one value each, the output is that rounded value, bit for bit.
static void check_rounding(const bufs &b) {
    if (skip("bf16 rounding")) return;
    const int n_in = 2048, rows = 256;
    uint16_t *w = (uint16_t *)sy_alloc_shared((size_t)rows * n_in * 2);
    memset(w, 0, (size_t)rows * n_in * 2);
    for (int r = 0; r < rows; r++) w[(size_t)r * n_in + (size_t)r * 8 + (size_t)r % 8] = 0x3f80; // 1.0
    for (int n : {1, 13, 97}) {
        unsigned seed = 5;
        for (int i = 0; i < n * n_in; i++) { // any exponent and mantissa, ties included
            uint32_t u = ((uint32_t)rand_r(&seed) << 16) ^ (uint32_t)rand_r(&seed);
            u = (u & 0x807fffffu) | ((100u + (u >> 23) % 50u) << 23);
            if (i % 7 == 0) u = (u & 0xffff0000u) | 0x8000u; // exactly half way between two BF16 values
            memcpy(&b.x[i], &u, 4);
        }
        std::vector<uint16_t> cq((size_t)n * n_in);
        quant_input(T_BF16, b.x, cq.data(), n * n_in);
        for (int i = 0; i < n * rows; i++) b.y[i] = NAN;
        sk_mm(T_BF16, w, (size_t)n_in * 2, b.x, nullptr, nullptr, b.y, n_in, rows, n);
        sk_wait();
        long bad = 0;
        for (int t = 0; t < n; t++)
            for (int r = 0; r < rows; r++) {
                const uint32_t u = (uint32_t)cq[(size_t)t * n_in + (size_t)r * 8 + (size_t)r % 8] << 16;
                bad += memcmp(&u, &b.y[(size_t)t * rows + r], 4) != 0;
            }
        char sub[80];
        snprintf(sub, sizeof sub, "n=%d: rounded inputs differing from the CPU's", n);
        result("bf16 rounding", sub, 0, bad);
    }
    sy_free(w);
}

static double time_us(const std::function<void()> &f, int reps) {
    for (int i = 0; i < reps; i++) f();
    sk_wait();
    double best = 1e30;
    for (int k = 0; k < 5; k++) {
        const double t0 = now_sec();
        for (int i = 0; i < reps; i++) f();
        sk_wait();
        best = std::min(best, now_sec() - t0);
    }
    return best / reps * 1e6;
}

// The new types against IQ4_XS on the same shapes: random weights, microseconds per call.
static void timing(const bufs &b) {
    struct shape { const char *name; int n_in, rows; } shapes[] = {{"gate 2048x512", 2048, 512}, {"down 512x2048", 512, 2048}, {"dense 2048x4096", 2048, 4096}};
    for (const shape &s : shapes)
        for (uint32_t type : {(uint32_t)T_IQ4_XS, (uint32_t)T_Q4_K, (uint32_t)T_Q5_K, (uint32_t)T_BF16}) {
            const mat m = type == T_BF16 ? mat{type, s.n_in, s.rows, 8, (size_t)s.n_in * 2, {}} : random_mat(type, s.n_in, s.rows, 8, 3);
            mat mm = m;
            if (type == T_BF16) mm.w.push_back((uint8_t *)sy_alloc_shared((size_t)s.rows * s.n_in * 2)), memset(mm.w[0], 0x3c, (size_t)s.rows * s.n_in * 2);
            fill_inputs(b.x, (size_t)512 * s.n_in, 9);
            if (type != T_BF16) sk_quant_q8_k(b.x, b.q, b.d, 512 * s.n_in);
            const float *x = type == T_BF16 ? b.x : nullptr;
            const double mv = time_us([&] { sk_mv(type, mm.w[0], mm.row_bytes, x, b.q, b.d, b.y, s.n_in, s.rows); }, 100);
            const double big = time_us([&] { sk_mm(type, mm.w[0], mm.row_bytes, x, b.q, b.d, b.y, s.n_in, s.rows, 512); }, 5);
            double ex = 0, ex97 = 0;
            if (type != T_BF16) {
                for (int e = 0; e < 8; e++) {
                    b.table[e] = mm.w[(size_t)e];
                    b.tiles[4 * e] = (uint32_t)e; b.tiles[4 * e + 1] = (uint32_t)e; b.tiles[4 * e + 2] = 1; b.tiles[4 * e + 3] = 0;
                }
                for (int i = 0; i < 512; i++) b.in_idx[i] = (uint32_t)i, b.out_idx[i] = (uint32_t)i;
                ex = time_us([&] { sk_mm_experts(type, b.table, b.tiles, 8, b.in_idx, b.out_idx, mm.row_bytes, nullptr, b.q, b.d, b.y, s.n_in, s.rows, s.rows); }, 100);
                for (int e = 0; e < 8; e++) b.tiles[4 * e + 1] = (uint32_t)(e * 64), b.tiles[4 * e + 2] = 64;
                ex97 = time_us([&] { sk_mm_experts(type, b.table, b.tiles, 8, b.in_idx, b.out_idx, mm.row_bytes, nullptr, b.q, b.d, b.y, s.n_in, s.rows, s.rows); }, 10);
            }
            fprintf(stderr, "TIME %-16s %-6s sk_mv %8.1f us   sk_mm n=512 %9.1f us   8 experts x 1 member %8.1f us   8 experts x 64 members %8.1f us\n", s.name, tn(type), mv, big, ex, ex97);
            for (uint8_t *w : mm.w) sy_free(w);
        }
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
    const size_t YMAX = (size_t)600 * 8192;
    bufs b;
    b.x = (float *)sy_alloc_shared((size_t)512 * 8192 * 4);
    b.q = (int8_t *)sy_alloc_shared((size_t)512 * 8192);
    b.d = (float *)sy_alloc_shared((size_t)512 * 8192 / 256 * 4);
    b.y = (float *)sy_alloc_shared(YMAX * 4);
    b.in_idx = (uint32_t *)sy_alloc_shared(4096 * 4);
    b.out_idx = (uint32_t *)sy_alloc_shared(4096 * 4);
    b.tiles = (uint32_t *)sy_alloc_shared(4096 * 16);
    b.table = (const void **)sy_alloc_shared(64 * sizeof(void *));

    if (getenv("SYCL_CHECK_TIME")) {
        timing(b);
        return 0;
    }
    int idx_layer = -1;
    for (int il = 0; il < 40 && idx_layer < 0; il++) {
        char n[64];
        snprintf(n, sizeof n, "blk.%d.indexer.k_proj.weight", il);
        if (gguf_find_tensor(g, n)) idx_layer = il;
    }
    char idx_k[64], idx_q[64];
    snprintf(idx_k, sizeof idx_k, "blk.%d.indexer.k_proj.weight", idx_layer);
    snprintf(idx_q, sizeof idx_q, "blk.%d.indexer.q_proj.weight", idx_layer);
    const std::vector<int> mixed = {1, 40, 7, 70}, decode = {1, 1, 1, 1, 1, 1, 1, 1}, verify = {3, 2, 1, 3};

    // Q4_K: the routed down experts
    const mat down = load(g, "blk.0.ffn_down_exps.weight", 0, 4);
    if (down.type != T_Q4_K) die("blk.0.ffn_down_exps is type %u, expected Q4_K", down.type);
    check_dense(b, "q4_k expert as dense 512x2048", down);
    check_experts(b, "q4_k down experts", down, mixed, false);
    check_experts(b, "q4_k down experts, decode", down, decode, true);
    check_experts(b, "q4_k down experts, verify", down, verify, true);
    const mat r4 = random_mat(T_Q4_K, 512, 261, 4, 11);
    check_dense(b, "q4_k random 512x261", r4);
    check_experts(b, "q4_k random experts", r4, mixed, false);
    check_experts(b, "q4_k random experts, decode", r4, decode, true);

    // Q5_K: the DeltaNet's merged input of the trunk and the MTP block, experts included
    check_dense(b, "q5_k attn_qkv_gate 2048x4096", load(g, "blk.0.attn_qkv_gate.weight", 4096, 1));
    check_dense(b, "q5_k mtp hc_down 8192x260", load(g, "blk.40.hc_attn_down_inject.weight", 0, 1));
    const mat gate = load(g, "blk.40.ffn_gate_exps.weight", 0, 4), mdown = load(g, "blk.40.ffn_down_exps.weight", 0, 4);
    if (gate.type != T_Q5_K || mdown.type != T_Q5_K) die("the MTP experts are types %u and %u, expected Q5_K", gate.type, mdown.type);
    check_experts(b, "q5_k mtp gate experts", gate, mixed, false);
    check_experts(b, "q5_k mtp down experts", mdown, mixed, false);
    check_experts(b, "q5_k mtp gate experts, decode", gate, decode, true);
    check_experts(b, "q5_k mtp down experts, verify", mdown, verify, true);
    const mat r5 = random_mat(T_Q5_K, 512, 261, 4, 12);
    check_dense(b, "q5_k random 512x261", r5);
    check_experts(b, "q5_k random experts", r5, mixed, false);

    // BF16: the n-gram and indexer projections
    check_rounding(b);
    const mat pv = load(g, "blk.1.ple_value.weight", 0, 1);
    if (pv.type != T_BF16) die("ple_value is type %u, expected BF16", pv.type);
    check_dense(b, "bf16 ple_value 2048x2048", pv);
    check_dense(b, "bf16 ple_key 2048x8192", load(g, "blk.1.ple_key.weight", 0, 1));
    check_dense(b, "bf16 indexer k_proj 2048x128", load(g, idx_k, 0, 1));
    check_dense(b, "bf16 indexer q_proj 2048x512", load(g, idx_q, 0, 1));

    fprintf(stderr, failures ? "sycl_qk: %d FAILED\n" : "sycl_qk: PASS\n", failures);
    return failures ? 1 : 0;
}
