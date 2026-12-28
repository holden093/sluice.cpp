// LP-B12: lp_sparse_attn (src/sycl/lp_sparse.cpp: the indexer's selection and the attention over the picked cells, as the GPU forward calls it) against a host reference in double, on random data, on
// whatever device tests/lp_cpu_dev.cpp finds (the OpenCL CPU device on carl; exit 77 without a usable one). No model.
//   1. selection: the device's picks are exactly the host's total order (score descending, block id ascending; the host scores in double) and exactly what the CPU's model_topk picks
//      from the device's own scores; the cell lists are exactly the picked blocks' cells and the token's own incomplete block;
//   2. attention: over the device's own lists, within 1e-5 of the largest value of the host's double result (the exp port and the summation order are the device's);
//   3. dense tokens (at most top_blocks blocks visible) get every cell up to themselves; the token with exactly top_blocks and with top_blocks + 1 blocks are the boundary;
//   4. batch invariance: every token's attention output and picks are bit-equal whether it is run alone, in a batch of 4, 64, the whole sequence, or in a batch that straddles the limit, and whether
//      the chunks hold 1 token or 1,024 (TQ = 1: no token's result depends on its neighbours);
//   5. the scratch: a chunk never holds more tokens than its budget allows.
// usage: test_sycl_lp [seed]
//        test_sycl_lp switch matrix|plain   (the test starts itself this way: does the variable SLUICE_LP_SCORE_MX of this process select that block-score kernel?)
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/virtual_mem/physical_mem.hpp>
#include <sycl/ext/oneapi/virtual_mem/virtual_mem.hpp>

#include "kernels_lp.h"
#include "lp_sparse.h"
#include "model_topk.h"
#include "sycl/gpu_sycl_test.h"
#include "sycl/sycl_dev.hpp"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"
extern "C" {
#include "util.h"
#include "model_impl.h"
}

static uint64_t rs = 88172645463325252ull;
static double rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) / 9007199254740992.0; }
static float rndf(float a) { return (float)((rnd() * 2 - 1) * a); }
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static uint16_t f2h(float f) { return sycl::bit_cast<uint16_t>(sycl::half(f)); }
static float h2f(uint16_t h) { return (float)sycl::bit_cast<sycl::half>(h); }

template <class T> static T *sh(size_t n) {
    T *p = (T *)sy_alloc_shared(n * sizeof(T));
    if (!p) die("no shared memory");
    memset(p, 0, n * sizeof(T));
    return p;
}

struct Dims { int H = 4, D = 128, C = 4, K = 8, n_rot = 64, NH = 8, HK = 1, HD = 256, n_ctx; float eps = 1e-6f; };

struct Data {
    Dims d;
    int N;                    // tokens of the sequence (positions 0 .. N - 1)
    uint16_t *pool, *kk, *vv; // device-readable
    float *qn;                // the norm weight
    std::vector<float> iq0;   // [N][H][D] raw products
    std::vector<float> rope;  // [N][n_rot]
    std::vector<float> q;     // [N][NH][HD] attention queries
};

static void make(Data &s, int N, int K) {
    s.d.K = K;
    s.N = N;
    s.d.n_ctx = N + 8;
    const Dims &d = s.d;
    const int nb = N / d.C + 1;
    s.pool = sh<uint16_t>((size_t)nb * d.D);
    s.kk = sh<uint16_t>((size_t)d.HK * d.n_ctx * d.HD);
    s.vv = sh<uint16_t>((size_t)d.HK * d.n_ctx * d.HD);
    s.qn = sh<float>(d.D);
    for (int i = 0; i < d.D; i++) s.qn[i] = 0.5f + (float)rnd();
    for (size_t i = 0; i < (size_t)nb * d.D; i++) s.pool[i] = f2h(rndf(1.0f));
    // blocks that matter more: a few with large keys so the picks are not all near ties
    for (int b = 0; b < nb; b += 7)
        for (int i = 0; i < d.D; i++) s.pool[(size_t)b * d.D + i] = f2h(rndf(3.0f));
    for (size_t i = 0; i < (size_t)d.HK * d.n_ctx * d.HD; i++) { s.kk[i] = f2h(rndf(1.0f)); s.vv[i] = f2h(rndf(1.0f)); }
    s.iq0.resize((size_t)N * d.H * d.D);
    for (auto &x : s.iq0) x = rndf(2.0f);
    s.rope.resize((size_t)N * d.n_rot);
    for (int t = 0; t < N; t++)
        for (int i = 0; i < d.n_rot / 2; i++) {
            const double ang = t * std::pow(10000.0, -2.0 * i / d.n_rot);
            s.rope[(size_t)t * d.n_rot + 2 * i] = (float)std::cos(ang);
            s.rope[(size_t)t * d.n_rot + 2 * i + 1] = (float)std::sin(ang);
        }
    s.q.resize((size_t)N * d.NH * d.HD);
    for (auto &x : s.q) x = rndf(1.5f);
}

struct Run {
    std::vector<float> out;                // [n][NH][HD]
    std::vector<std::vector<int>> picks;   // per token (sparse only)
    std::vector<std::vector<int>> cells;   // per token
    std::vector<std::vector<float>> scores; // per token: the visible scores
    std::vector<char> sparse;
};

struct StageLog { std::vector<std::string> names; };
static void stage_hook(void *ctx, const char *name) {
    StageLog *log = (StageLog *)ctx;
    log->names.push_back(name);
    sk_wait();
}

struct Cap { Run *r; int pos0, t_base; const Dims *d; };
static void on_chunk(void *ctx, int t0, int nt, const int *blocks, const int *count, const int *cells, const int *cnt, const float *scores, int ld, int max_cells) {
    Cap *c = (Cap *)ctx;
    for (int t = 0; t < nt; t++) {
        const int tok = t0 + t, nv = (c->pos0 + tok + 1) / c->d->C;
        // bounds of the lists (round 1b, after a device loss of a 20K run): the picked blocks are distinct ids below the visible blocks, the cells ascend and stay at or below the token's position,
        // the count is within the list's row. Any scores (also NaN or all equal) must keep these: a cell past the cache would be a device-side out-of-bounds read.
        const int pos = c->pos0 + tok;
        CHECK(cnt[t] >= 1 && cnt[t] <= max_cells, "list bounds: token %d has %d cells (row of %d)", pos, cnt[t], max_cells);
        for (int i = 0; i < cnt[t] && i < max_cells; i++) {
            const int cell = cells[(size_t)t * max_cells + i];
            CHECK(cell >= 0 && cell <= pos && (i == 0 || cell > cells[(size_t)t * max_cells + i - 1]), "list bounds: token %d cell %d is %d", pos, i, cell);
        }
        if (nv > c->d->K) {
            CHECK(count[t] == c->d->K, "list bounds: token %d has %d picks", pos, count[t]);
            for (int i = 0; i < count[t] && i < c->d->K; i++) {
                const int b = blocks[(size_t)t * c->d->K + i];
                CHECK(b >= 0 && b < nv && (i == 0 || b > blocks[(size_t)t * c->d->K + i - 1]), "list bounds: token %d pick %d is block %d of %d", pos, i, b, nv);
            }
        }
        c->r->cells[tok].assign(cells + (size_t)t * max_cells, cells + (size_t)t * max_cells + cnt[t]);
        if (nv > c->d->K) {
            c->r->sparse[tok] = 1;
            c->r->picks[tok].assign(blocks + (size_t)t * c->d->K, blocks + (size_t)t * c->d->K + count[t]);
            c->r->scores[tok].assign(scores + (size_t)t * ld, scores + (size_t)t * ld + nv);
        }
    }
}

// the production call for tokens pos0 .. pos0 + n - 1 of the sequence; the chunking is the scratch's
static Run run(const Data &s, lp_scratch *sc, int pos0, int n) {
    const Dims &d = s.d;
    float *iq = sh<float>((size_t)n * d.H * d.D), *rope = sh<float>((size_t)n * d.n_rot), *q = sh<float>((size_t)n * d.NH * d.HD), *out = sh<float>((size_t)n * d.NH * d.HD);
    memcpy(iq, s.iq0.data() + (size_t)pos0 * d.H * d.D, (size_t)n * d.H * d.D * 4);
    memcpy(rope, s.rope.data() + (size_t)pos0 * d.n_rot, (size_t)n * d.n_rot * 4);
    memcpy(q, s.q.data() + (size_t)pos0 * d.NH * d.HD, (size_t)n * d.NH * d.HD * 4);
    Run r;
    r.picks.resize((size_t)n); r.cells.resize((size_t)n); r.scores.resize((size_t)n); r.sparse.assign((size_t)n, 0);
    Cap cap = {&r, pos0, 0, &d};
    lp_args a = {};
    a.iq = iq; a.q_norm = s.qn; a.rope = rope; a.pool = s.pool; a.q = q; a.out = out; a.kv_k = s.kk; a.kv_v = s.vv;
    a.n = n; a.pos0 = pos0; a.layer = 0; a.idx_heads = d.H; a.idx_dim = d.D; a.compress = d.C; a.top_blocks = d.K; a.n_rot = d.n_rot; a.heads = d.NH; a.kv_heads = d.HK; a.head_dim = d.HD; a.n_ctx = d.n_ctx;
    a.eps = d.eps; a.on_chunk = on_chunk; a.ctx = &cap;
    lp_sparse_attn(sc, &a);
    sk_wait();
    r.out.assign(out, out + (size_t)n * d.NH * d.HD);
    sy_free(iq); sy_free(rope); sy_free(q); sy_free(out);
    return r;
}

// host reference of one token in double: normed and rotated query heads, scores of the visible blocks
static std::vector<double> ref_scores(const Data &s, int pos) {
    const Dims &d = s.d;
    const int nv = (pos + 1) / d.C;
    std::vector<double> sc((size_t)nv, 0.0);
    std::vector<double> qh((size_t)d.H * d.D);
    for (int h = 0; h < d.H; h++) {
        const float *x = s.iq0.data() + ((size_t)pos * d.H + h) * d.D;
        double ss = 0;
        for (int i = 0; i < d.D; i++) ss += (double)x[i] * x[i];
        const double inv = 1.0 / std::sqrt(ss / d.D + d.eps);
        for (int i = 0; i < d.D; i++) qh[(size_t)h * d.D + i] = x[i] * inv * s.qn[i];
        double *q = &qh[(size_t)h * d.D];
        const int half = d.n_rot / 2;
        for (int i = 0; i < half; i++) {
            const double c = s.rope[(size_t)pos * d.n_rot + 2 * i], sn = s.rope[(size_t)pos * d.n_rot + 2 * i + 1];
            const double x0 = q[i], x1 = q[i + half];
            q[i] = x0 * c - x1 * sn;
            q[i + half] = x0 * sn + x1 * c;
        }
    }
    for (int b = 0; b < nv; b++) {
        double tot = 0;
        for (int h = 0; h < d.H; h++) {
            double qk = 0;
            for (int i = 0; i < d.D; i++) qk += qh[(size_t)h * d.D + i] * h2f(s.pool[(size_t)b * d.D + i]);
            tot += (qk > 0 ? qk : 0) / std::sqrt((double)d.D);
        }
        sc[(size_t)b] = tot;
    }
    return sc;
}

static std::vector<double> ref_attn(const Data &s, int pos, const std::vector<int> &cells) {
    const Dims &d = s.d;
    std::vector<double> out((size_t)d.NH * d.HD, 0.0);
    for (int head = 0; head < d.NH; head++) {
        const int kh = head / (d.NH / d.HK);
        const float *q = s.q.data() + ((size_t)pos * d.NH + head) * d.HD;
        std::vector<double> sc;
        double mx = -1e300;
        for (int c : cells) {
            double dot = 0;
            for (int i = 0; i < d.HD; i++) dot += (double)q[i] * h2f(s.kk[((size_t)kh * d.n_ctx + c) * d.HD + i]);
            dot /= std::sqrt((double)d.HD);
            sc.push_back(dot);
            mx = std::max(mx, dot);
        }
        double den = 0;
        for (double &v : sc) { v = std::exp(v - mx); den += v; }
        for (size_t j = 0; j < cells.size(); j++)
            for (int i = 0; i < d.HD; i++) {
                const int sl = i / 32, w = i % 32;
                out[(size_t)head * d.HD + i] += sc[j] / den * h2f(s.vv[(((size_t)kh * (d.HD / 32) + sl) * d.n_ctx + cells[j]) * 32 + w]);
            }
    }
    return out;
}

static void check_run(const Data &s, const Run &r, int pos0, int n, const char *what, double &worst_attn, long &near_ties, long &sparse_tokens) {
    const Dims &d = s.d;
    for (int t = 0; t < n; t++) {
        const int pos = pos0 + t, nv = (pos + 1) / d.C;
        const int tail = pos + 1 - nv * d.C;
        const std::vector<int> &cl = r.cells[(size_t)t];
        // the list: picked blocks' cells ascending, then the tail
        std::vector<int> want;
        if (nv <= d.K) {
            for (int c = 0; c <= pos; c++) want.push_back(c);
            CHECK(!r.sparse[(size_t)t], "%s: token %d (%d blocks) must be dense", what, pos, nv);
        } else {
            CHECK(r.sparse[(size_t)t], "%s: token %d (%d blocks) must be sparse", what, pos, nv);
            sparse_tokens++;
            const std::vector<double> sc = ref_scores(s, pos);
            std::vector<int> ord((size_t)nv);
            for (int b = 0; b < nv; b++) ord[(size_t)b] = b;
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return sc[(size_t)a] > sc[(size_t)b]; });
            std::vector<int> host(ord.begin(), ord.begin() + d.K);
            std::sort(host.begin(), host.end());
            const std::vector<int> &dev = r.picks[(size_t)t];
            CHECK((int)dev.size() == d.K, "%s: token %d picked %zu blocks", what, pos, dev.size());
            // The host scores are in double: on another device a float-rounding near tie could differ here alone; then restore a near-tie allowance for this
            // comparison only (the model_topk comparison below stays exact).
            if (dev != host) {
                CHECK(false, "%s: token %d: the device's picks differ from the host's", what, pos);
                near_ties++;
            }
            // the CPU's rule on the same float scores
            const std::vector<float> &fs = r.scores[(size_t)t];
            std::vector<int> cpu(fs.size());
            model_topk(fs.data(), (int)fs.size(), d.K, cpu.data());
            cpu.resize((size_t)d.K);
            std::sort(cpu.begin(), cpu.end());
            CHECK((int)fs.size() == nv && dev == cpu, "%s: token %d: the device's picks differ from model_topk on the device's scores", what, pos);
            for (int b : dev) for (int i = 0; i < d.C; i++) want.push_back(b * d.C + i);
            for (int c = nv * d.C; c <= pos; c++) want.push_back(c);
            (void)tail;
        }
        CHECK(cl == want, "%s: token %d: the list is not the picked blocks' cells plus the tail (%zu vs %zu cells)", what, pos, cl.size(), want.size());
        // the attention over the device's own list
        const std::vector<double> ref = ref_attn(s, pos, cl);
        double mx = 0, md = 0;
        for (size_t i = 0; i < ref.size(); i++) { mx = std::max(mx, std::fabs(ref[i])); md = std::max(md, std::fabs(ref[i] - r.out[(size_t)t * d.NH * d.HD + i])); }
        worst_attn = std::max(worst_attn, md / mx);
        CHECK(md <= 1e-5 * mx + 1e-9, "%s: token %d: attention %.3e of the largest value", what, pos, md / mx);
    }
}

// 6. the flash-style list attention (sk_lp_attn_flash) on lists made here, against the plain list kernel and the host in double: every list length at the edges of the 16-cell matrix rows, the 128-cell blocks and
// the 512-cell splits, scattered picked blocks (rows gathered), runs of consecutive cells (rows loaded in place) and single scattered cells. The keys grow with the cell index and the queries are large, so
// the running maximum moves in every block (the rescale of the accumulator and of the sum) and the split-K partials differ by orders of magnitude.
static void flash_section() {
    Dims d;
    d.HK = 2; d.NH = 16;
    d.n_ctx = 6000;
    Data s;
    s.d = d;
    s.N = 0;
    const size_t kn = (size_t)d.HK * d.n_ctx * d.HD;
    s.kk = sh<uint16_t>(kn);
    s.vv = sh<uint16_t>(kn);
    for (size_t i = 0; i < kn; i++) {
        const int c = (int)((i / d.HD) % d.n_ctx);
        s.kk[i] = f2h(rndf(0.2f) * (1.0f + 4.0f * c / d.n_ctx));
    }
    for (size_t i = 0; i < kn; i++) s.vv[i] = f2h(rndf(1.0f));
    const int max_cells = 2051;
    const int lens[] = {1, 5, 15, 16, 17, 127, 128, 129, 255, 256, 257, 511, 512, 513, 640, 1023, 1024, 1025, 1536, 1537, 2047, 2048, 2049, 2051};
    const int n = (int)(sizeof lens / sizeof *lens) * 3;
    s.q.resize((size_t)n * d.NH * d.HD);
    for (auto &x : s.q) x = rndf(3.0f);
    float *q = sh<float>(s.q.size()), *flash = sh<float>(s.q.size()), *plain = sh<float>(s.q.size());
    int *cells = sh<int>((size_t)n * max_cells), *cnt = sh<int>((size_t)n);
    memcpy(q, s.q.data(), s.q.size() * 4);
    std::vector<std::vector<int>> lists((size_t)n);
    for (int t = 0; t < n; t++) {
        const int len = lens[t / 3], kind = t % 3;
        std::vector<int> &l = lists[(size_t)t];
        if (kind == 1) { // one run of consecutive cells, not starting on a block of 16
            const int first = 3 + (int)(rnd() * (d.n_ctx - len - 3));
            for (int i = 0; i < len; i++) l.push_back(first + i);
        } else { // kind 0: picked blocks of 4 cells; kind 2: single cells
            const int c = kind == 0 ? 4 : 1;
            std::vector<int> ord((size_t)(d.n_ctx / c));
            for (size_t i = 0; i < ord.size(); i++) ord[i] = (int)i;
            const size_t nb = (size_t)(len + c - 1) / c;
            for (size_t i = 0; i < nb; i++) std::swap(ord[i], ord[i + (size_t)(rnd() * (double)(ord.size() - i))]);
            std::sort(ord.begin(), ord.begin() + (long)nb);
            for (size_t i = 0; i < nb; i++)
                for (int j = 0; j < c && (int)l.size() < len; j++) l.push_back(ord[i] * c + j);
        }
        cnt[t] = (int)l.size();
        for (int i = 0; i < max_cells; i++) cells[(size_t)t * max_cells + i] = i < cnt[t] ? l[(size_t)i] : -123456789; // past the list: never to be read
    }
    float *ws = sh<float>(sk_lp_attn_ws_bytes(n, d.HK, max_cells) / 4);
    sk_lp_attn_flash(q, s.kk, s.vv, cells, cnt, flash, n, d.HK, d.n_ctx, max_cells, ws);
    sk_lp_attn_list(q, s.kk, s.vv, cells, cnt, plain, n, d.HK, d.n_ctx, max_cells);
    sk_wait();
    double worst_host = 0, worst_plain = 0;
    int bad = 0;
    for (int t = 0; t < n; t++) {
        // the host reference reads the queries of position t of s.q
        const std::vector<double> ref = ref_attn(s, t, lists[(size_t)t]);
        double mh = 0, mp = 0;
        for (int head = 0; head < d.NH; head++) { // per head: a head's output is judged against its own largest value
            double mx = 0, dh = 0, dp = 0;
            for (int i = 0; i < d.HD; i++) {
                const size_t k = (size_t)head * d.HD + i, at = (size_t)t * d.NH * d.HD + k;
                mx = std::max(mx, std::fabs(ref[k]));
                dh = std::max(dh, std::fabs(ref[k] - flash[at]));
                dp = std::max(dp, (double)std::fabs(plain[at] - flash[at]));
            }
            mh = std::max(mh, dh / mx);
            mp = std::max(mp, dp / mx);
        }
        worst_host = std::max(worst_host, mh);
        worst_plain = std::max(worst_plain, mp);
        if (!(mh <= 1e-5 && mp <= 1e-5) && bad++ < 8)
            CHECK(false, "flash: list %d (%d cells, kind %d): %.3e from the host, %.3e from the plain list kernel", t, cnt[t], t % 3, mh, mp);
        else if (!(mh <= 1e-5 && mp <= 1e-5)) fails++;
    }
    printf("flash list attention: %d lists of 1 to 2051 cells: worst deviation %.3e from the host, %.3e from the plain list kernel (per head, limit 1e-5); %d over the limit\n", n, worst_host, worst_plain, bad);
    // bit-equal alone and in a batch (the split of a token depends on its own list only)
    float *one = sh<float>((size_t)d.NH * d.HD);
    int diff = 0;
    for (int t = 0; t < n; t += 5) {
        sk_lp_attn_flash(q + (size_t)t * d.NH * d.HD, s.kk, s.vv, cells + (size_t)t * max_cells, cnt + t, one, 1, d.HK, d.n_ctx, max_cells, ws);
        sk_wait();
        diff += memcmp(one, flash + (size_t)t * d.NH * d.HD, (size_t)d.NH * d.HD * 4) != 0;
    }
    CHECK(diff == 0, "flash: %d tokens differ between alone and in the batch", diff);
    printf("flash list attention: %d of the tokens run alone differ in bits from the batch (must be 0)\n", diff);
    sy_free(ws);
    sy_free(q); sy_free(flash); sy_free(plain); sy_free(cells); sy_free(cnt); sy_free(one); sy_free(s.kk); sy_free(s.vv);
}

// Sections 1 to 5, the stage hook, the poisoned keys and the ties, with the block-score kernel that is chosen at the call (which names it). Returns the picks of the whole-sequence run and of the K 512 run, so
// that main can compare the two kernels.
struct Picks { Run whole, k512; };
static Picks sparse_sections(const char *which) {
    printf("---- the sparse path with the %s block-score kernel\n", which);
    Picks picks;
    Dims d0;
    const int K = 8;
    Data s;
    const int N = 400; // 100 blocks: dense up to 35, sparse from 36 on
    make(s, N, K);
    const size_t big_budget = (size_t)64 << 20;
    lp_scratch *sc = lp_scratch_new(K, d0.C, N / d0.C + 1, big_budget, 1024, [](size_t n) { return (void *)sy_alloc_shared(n); }, [](void *p, size_t) { sy_free(p); }, d0.HK);
    double worst = 0;
    long near = 0, sparse_tokens = 0;
    // 1-3: the whole sequence in one batch (dense, boundary and sparse tokens)
    const Run whole = run(s, sc, 0, N);
    check_run(s, whole, 0, N, "whole", worst, near, sparse_tokens);
    printf("whole sequence: %d tokens (%ld sparse), worst attention deviation %.3e of the largest value, %ld pick differences\n", N, sparse_tokens, worst, near);
    // the boundary: the token with exactly K blocks visible (position 4K - 1 + ... ) is dense, the next block boundary is sparse
    CHECK(!whole.sparse[(size_t)(d0.C * K - 1)] && !whole.sparse[(size_t)(d0.C * (K + 1) - 2)] && whole.sparse[(size_t)(d0.C * (K + 1) - 1)], "the boundary: positions %d, %d dense and %d sparse", d0.C * K - 1, d0.C * (K + 1) - 2, d0.C * (K + 1) - 1);
    // 4: batch invariance
    long diff_out = 0, diff_pick = 0, tokens = 0;
    auto compare = [&](const Run &r, int pos0, int n) {
        for (int t = 0; t < n; t++) {
            tokens++;
            if (memcmp(r.out.data() + (size_t)t * d0.NH * d0.HD, whole.out.data() + (size_t)(pos0 + t) * d0.NH * d0.HD, (size_t)d0.NH * d0.HD * 4)) diff_out++;
            if (r.picks[(size_t)t] != whole.picks[(size_t)(pos0 + t)] || r.cells[(size_t)t] != whole.cells[(size_t)(pos0 + t)]) diff_pick++;
        }
    };
    for (int bs : {1, 4, 64}) {
        for (int p0 = 0; p0 < N; p0 += bs) {
            const int n = std::min(bs, N - p0);
            if (bs == 1 && p0 % 3) continue; // a third of the single-token runs: each is a launch sequence
            compare(run(s, sc, p0, n), p0, n);
        }
    }
    // batches that straddle the limit (position 35 is the last dense token, 36 the first sparse one) and the block boundary
    for (int p0 : {20, 31, 33, 35, 36}) compare(run(s, sc, p0, 17), p0, 17);
    // the chunking: a budget of one token's row, and a chunk of 3 tokens
    {
        lp_scratch *tiny = lp_scratch_new(K, d0.C, N / d0.C + 1, (size_t)(N / d0.C + 1) * 4, 1024, [](size_t n) { return (void *)sy_alloc_shared(n); }, [](void *p, size_t) { sy_free(p); }, d0.HK);
        CHECK(lp_scratch_chunk(tiny, N / d0.C) == 1, "a one-row budget holds %d tokens a chunk", lp_scratch_chunk(tiny, N / d0.C));
        compare(run(s, tiny, 0, N), 0, N);
        lp_scratch_free(tiny);
        lp_scratch *three = lp_scratch_new(K, d0.C, N / d0.C + 1, big_budget, 3, [](size_t n) { return (void *)sy_alloc_shared(n); }, [](void *p, size_t) { sy_free(p); }, d0.HK);
        compare(run(s, three, 5, 200), 5, 200);
        lp_scratch_free(three);
    }
    printf("batch invariance: %ld tokens in batches of 1, 4, 64, 17 (straddling) and chunks of 1, 3 tokens: %ld outputs and %ld lists differ from the whole batch's (must be 0)\n", tokens, diff_out, diff_pick);
    CHECK(diff_out == 0 && diff_pick == 0, "batch or chunk invariance broken");
    // 5: the chunk rule
    CHECK(lp_scratch_chunk(sc, 5000) == std::min<size_t>(1024, big_budget / 4 / 5000), "chunk of the 64 MiB scratch at 5,000 blocks is %d", lp_scratch_chunk(sc, 5000));
    printf("scratch: %.2f MiB for %d-token chunks of K %d; a 5,000-block row is %d bytes, so the chunk is %d tokens\n", (double)lp_scratch_bytes(sc) / (1 << 20), 1024, K, 5000 * 4, lp_scratch_chunk(sc, 5000));
    // a larger K (the real model's 512 blocks of 4 cells) on one batch: the radix kernel's range
    {
        Data b;
        const int KB = 512, NB = 2400 * 1; // 600 blocks: sparse from block 513 on
        make(b, NB, KB);
        lp_scratch *s2 = lp_scratch_new(KB, 4, NB / 4 + 1, (size_t)32 << 20, 64, [](size_t n) { return (void *)sy_alloc_shared(n); }, [](void *p, size_t) { sy_free(p); }, b.d.HK);
        double w2 = 0;
        long n2 = 0, sp2 = 0;
        const Run r2 = run(b, s2, 2040, 24); // tokens 2040 .. 2063: blocks visible 510 .. 516
        check_run(b, r2, 2040, 24, "K512", w2, n2, sp2);
        printf("K 512: positions 2040..2063 (the limit is position 2051 = 513 blocks): %ld sparse tokens, worst attention deviation %.3e, %ld pick differences, longest list %zu cells\n", sp2, w2, n2, r2.cells[23].size());
        picks.k512 = r2;
        // the stage hook of the sparse path: 24 tokens in 2 chunks of 16 and 8, split lists (nsmax 4), 1 slice a chunk
        {
            StageLog log;
            const int hook_n = 24, hook_pos0 = 2040;
            const int max_cells = KB * 4 + 4 - 1;
            const int nsmax = max_cells / 512 < 1 ? 1 : max_cells / 512 > 4 ? 4 : max_cells / 512;
            lp_scratch *hsc = lp_scratch_new(KB, 4, NB / 4 + 1, (size_t)32 << 20, 16, [](size_t n) { return (void *)sy_alloc_shared(n); }, [](void *p, size_t) { sy_free(p); }, b.d.HK);
            const int chunk = lp_scratch_chunk(hsc, (hook_pos0 + hook_n) / 4);
            std::vector<std::string> want;
            want.push_back("lp_q_norm");
            want.push_back("lp_idx_rope");
            int chunks = 0;
            for (int t0 = 0; t0 < hook_n; t0 += chunk) {
                const int nt = std::min(chunk, hook_n - t0);
                chunks++;
                want.push_back("lp_idx_score");
                want.push_back("lp_idx_topk");
                want.push_back("lp_idx_cells");
                for (int s0 = 0; s0 < nt; s0 += 256) {
                    want.push_back("lp_attn_tokens");
                    if (nsmax > 1) want.push_back("lp_attn_reduce");
                }
            }
            CHECK(chunks == 2 && nsmax > 1, "the hook case must take 2 chunks with split lists (chunk %d, chunks %d, nsmax %d)", chunk, chunks, nsmax);
            sk_lp_stage_hook(stage_hook, &log);
            const Run with_hook = run(b, hsc, hook_pos0, hook_n);
            bool same = log.names.size() == want.size();
            for (size_t i = 0; same && i < want.size(); i++) same = log.names[i] == want[i];
            CHECK(same, "stage hook recorded %zu names, expected %zu", log.names.size(), want.size());
            if (!same) {
                printf("stage hook sequence (%zu):", log.names.size());
                for (const std::string &nm : log.names) printf(" %s", nm.c_str());
                printf("\nexpected (%zu):", want.size());
                for (const std::string &nm : want) printf(" %s", nm.c_str());
                printf("\n");
            } else {
                printf("stage hook: %zu calls in %d chunks of %d and %d tokens (nsmax %d): names in order\n", log.names.size(), chunks, chunk, hook_n - chunk, nsmax);
            }
            sk_lp_stage_hook(nullptr, nullptr);
            log.names.clear();
            const Run no_hook = run(b, hsc, hook_pos0, hook_n);
            CHECK(log.names.empty(), "after sk_lp_stage_hook(nullptr, nullptr) %zu stage names were recorded", log.names.size());
            CHECK(with_hook.out.size() == no_hook.out.size() && memcmp(with_hook.out.data(), no_hook.out.data(), with_hook.out.size() * sizeof(float)) == 0,
                  "stage hook changed the attention output (%zu vs %zu values)", with_hook.out.size(), no_hook.out.size());
            CHECK(with_hook.picks == no_hook.picks && with_hook.cells == no_hook.cells && with_hook.sparse == no_hook.sparse, "stage hook changed the picks or the cell lists");
            printf("stage hook: outputs byte-equal with and without the hook; after clearing the hook 0 names recorded\n");
            lp_scratch_free(hsc);
        }
        lp_scratch_free(s2);
    }
    // poisoned pooled keys (NaN, infinity, all zero, all equal): the scores are garbage, the lists must stay in bounds (checked by on_chunk for every chunk)
    for (uint16_t v : {(uint16_t)0x7e00, (uint16_t)0x7c00, (uint16_t)0xfc00, (uint16_t)0x0000, (uint16_t)0x3c00}) {
        Data t;
        make(t, N, K);
        const int nbt = N / d0.C + 1;
        for (size_t i = 0; i < (size_t)nbt * d0.D; i++) t.pool[i] = v;
        const Run pr = run(t, sc, 0, N);
        long nsp = 0;
        for (int i = 0; i < N; i++) nsp += pr.sparse[(size_t)i];
        CHECK(nsp > 0, "poisoned pool %#x: no sparse token ran", v);
        printf("poisoned pooled keys %#06x: %d tokens (%ld sparse), every list in bounds\n", v, N, nsp);
    }
    // exact ties at the boundary: 11 distinct pooled keys repeated over 100 blocks, so every token's scores take at most 11 distinct values (blocks with the same key score exactly the same) and
    // the 8th and 9th best are equal: the lower block id must win (the total order of the selection, independent of the batch and of the thread schedule)
    {
        Data t;
        make(t, N, K);
        const int nbt = N / d0.C + 1;
        for (int b = 0; b < nbt; b++) memmove(t.pool + (size_t)b * d0.D, t.pool + (size_t)(b % 11) * d0.D, (size_t)d0.D * 2);
        double w3 = 0;
        long near3 = 0, sp3 = 0;
        const Run rt = run(t, sc, 0, N);
        check_run(t, rt, 0, N, "ties", w3, near3, sp3);
        long exact = 0;
        for (int tok = 0; tok < N; tok++) {
            if (!rt.sparse[(size_t)tok]) continue;
            std::vector<float> v = rt.scores[(size_t)tok];
            std::sort(v.begin(), v.end(), std::greater<float>());
            exact += v[(size_t)K - 1] == v[(size_t)K];
        }
        CHECK(exact > 50, "the tie data has %ld boundary ties: not enough to test the tie rule", exact);
        printf("ties: %ld sparse tokens, %ld of them with the 8th and 9th scores exactly equal; picks equal the by-id order (%ld differences)\n", sp3, exact, near3);
        CHECK(near3 == 0, "with exact ties the picks must be exactly the lower ids");
        for (int p0 : {0, 36, 100, 301}) {
            const Run r4 = run(t, sc, p0, std::min(64, N - p0));
            for (int tok = 0; tok < (int)r4.picks.size(); tok++) if (r4.picks[(size_t)tok] != rt.picks[(size_t)(p0 + tok)]) { CHECK(false, "ties: the picks of token %d depend on the batch", p0 + tok); break; }
        }
    }
    lp_scratch_free(sc);
    picks.whole = whole;
    return picks;
}

// 7. the block scores themselves (sk_lp_idx_score, the plain kernel, and sk_lp_idx_score_mx, the matrix-engine kernel, called directly).
typedef void (*score_fn)(const float *, const uint16_t *, float *, int, int, int, int, int, int, int);
static const struct { const char *name; score_fn fn; } score_kernels[2] = {{"plain", sk_lp_idx_score}, {"matrix", sk_lp_idx_score_mx}};
constexpr int SH = 4, SD = 128, SC = 4;      // heads, head dim, cells a block
constexpr uint32_t UNWRITTEN = 0x7fc12345u;  // the scores' memory before a call: a NaN no kernel makes
static uint32_t bits(float f) { return sycl::bit_cast<uint32_t>(f); }

// The scores of n tokens at pos0 against the definition in double. Limit: 2e-6 of the sum of the absolute products (the limit of tools/lp_kernels_test.cpp for the plain kernel). The matrix kernel multiplies
// hi + lo halves of 64 q: the split leaves at most 2^-22 (2.4e-7) of each product and at most 2^-31 absolute per query value (the smallest half over 64), the rest of the limit is the float sum. Without the lo half
// the error of a product is up to 2^-11 (4.9e-4). Memory past row nb of the pool is NaN and memory outside [n][ld] must stay as it was.
static void score_values() {
    struct Case { int n, pos0, nb, ld; } cases[] = {
        {1, 3, 1, 1},        // one token, one block
        {1, 43, 11, 11},     // nb below 16
        {2, 40, 10, 13},     // ld > nb, below 16
        {3, 61, 16, 16},     // exactly one tile, a block boundary inside the group
        {5, 70, 18, 18},     // a last group of one token; a last tile of two blocks
        {8, 130, 34, 40},    // ld > nb across a tile's end
        {16, 4094, 1027, 1027}, // past one work-group's blocks
        {17, 4099, 1029, 1040}, // a token past one work-group's tokens
        {37, 8190, 2056, 2056}, // a multiple of 8, not of 16
        {40, 0, 10, 10},     // tokens that see no block at all, then one more every fourth token
        {21, 501, 90, 96},   // the pool ends before the tokens' last visible block
        {35, 262, 74, 74},
    };
    for (const auto &k : score_kernels) {
        double worst = 0;
        long values = 0, masked = 0, bad = 0, badmask = 0, outside = 0;
        for (const Case &c : cases) {
            rs = 987654321ull + (uint64_t)c.pos0;
            const int guard = 64; // floats after the last row
            float *q = sh<float>((size_t)c.n * SH * SD), *sc = sh<float>((size_t)c.n * c.ld + guard);
            uint16_t *pool = sh<uint16_t>((size_t)(c.nb + 16) * SD);
            for (size_t i = 0; i < (size_t)c.n * SH * SD; i++) q[i] = rndf(i % 5 == 0 ? 0.01f : 2.0f);
            for (size_t i = 0; i < (size_t)(c.nb + 16) * SD; i++) pool[i] = i < (size_t)c.nb * SD ? f2h(rndf(i % 7 == 0 ? 3.0f : 1.0f)) : (uint16_t)0x7e00;
            for (size_t i = 0; i < (size_t)c.n * c.ld + guard; i++) sc[i] = sycl::bit_cast<float>(UNWRITTEN);
            k.fn(q, pool, sc, c.n, c.pos0, SC, c.nb, c.ld, SH, SD);
            sk_wait();
            for (int i = 0; i < guard; i++) outside += bits(sc[(size_t)c.n * c.ld + i]) != UNWRITTEN;
            for (int t = 0; t < c.n; t++)
                for (int b = 0; b < c.ld; b++) {
                    const float got = sc[(size_t)t * c.ld + b];
                    if (!(b < (c.pos0 + t + 1) / SC && b < c.nb)) { masked++; badmask += bits(got) != 0xff800000u; continue; }
                    double want = 0, mag = 0;
                    for (int h = 0; h < SH; h++) {
                        double dot = 0;
                        for (int i = 0; i < SD; i++) {
                            const double p = (double)q[((size_t)t * SH + h) * SD + i] * h2f(pool[(size_t)b * SD + i]);
                            dot += p;
                            mag += std::fabs(p);
                        }
                        want += std::max(dot, 0.0) / std::sqrt((double)SD);
                    }
                    mag /= std::sqrt((double)SD);
                    values++;
                    const double e = std::fabs(got - want) / mag;
                    if (!(e <= 2e-6) && bad++ < 4) printf("  %s: n %d pos0 %d nb %d ld %d: token %d block %d is %.9g, the host has %.9g (%.3e of the absolute products)\n", k.name, c.n, c.pos0, c.nb, c.ld, t, b, got, want, e);
                    if (e == e) worst = std::max(worst, e);
                }
            sy_free(q); sy_free(sc); sy_free(pool);
        }
        CHECK(bad == 0, "scores, %s kernel: %ld of %ld values are more than 2e-6 of the absolute products from the host", k.name, bad, values);
        CHECK(badmask == 0, "scores, %s kernel: %ld of %ld entries that must be -inf are not", k.name, badmask, masked);
        CHECK(outside == 0, "scores, %s kernel: %ld floats after the last row were written", k.name, outside);
        printf("scores, %s kernel: %ld values, worst %.3e of the absolute products (limit 2e-6); %ld entries -inf\n", k.name, values, worst, masked);
    }
}

// Special keys and queries: a NaN in a key makes the head's product NaN, and a NaN product counts as 0 (the relu), in both kernels. Infinite keys: a head counts 0 or +inf; the two kernels may differ there (the hi and
// lo products can be infinities of opposite signs), so only the set of allowed values is checked.
static void score_specials() {
    const int n = 4, nb = 20, pos0 = 100;
    float *q = sh<float>((size_t)n * SH * SD), *sc[2] = {sh<float>((size_t)n * nb), sh<float>((size_t)n * nb)};
    uint16_t *pool = sh<uint16_t>((size_t)nb * SD);
    rs = 4242;
    for (size_t i = 0; i < (size_t)n * SH * SD; i++) q[i] = rndf(2.0f);
    for (size_t i = 0; i < (size_t)nb * SD; i++) pool[i] = f2h(rndf(1.0f));
    pool[3 * SD + 17] = 0x7e00;                                     // one NaN value
    for (int i = 0; i < SD; i++) pool[7 * SD + i] = 0xfe00;         // a whole NaN row
    pool[17 * SD + 127] = 0x7e00;                                   // a NaN in the last, partial tile
    for (int i = 0; i < SD; i++) { pool[9 * SD + i] = 0x7c00; pool[18 * SD + i] = 0; }
    pool[11 * SD + 5] = 0xfc00;
    for (int k = 0; k < 2; k++) score_kernels[k].fn(q, pool, sc[k], n, pos0, SC, nb, nb, SH, SD);
    sk_wait();
    for (int k = 0; k < 2; k++)
        for (int t = 0; t < n; t++) {
            for (int b : {3, 7, 17, 18}) CHECK(sc[k][t * nb + b] == 0.0f, "scores, %s kernel: token %d, block %d (a NaN or zero key) is %g, not 0", score_kernels[k].name, t, b, sc[k][t * nb + b]);
            for (int b : {9, 11}) CHECK(sc[k][t * nb + b] >= 0.0f, "scores, %s kernel: token %d, block %d (an infinite key) is %g", score_kernels[k].name, t, b, sc[k][t * nb + b]);
        }
    printf("scores, special keys: a NaN key counts 0 in both kernels; an infinite key gives a value of 0 or more, or +inf\n");
    sy_free(q); sy_free(sc[0]); sy_free(sc[1]); sy_free(pool);
}

// 8. neighbour independence, bit for bit: 3 probe queries and 3 probe keys, whose 9 scores are first computed alone (one token, one block), are placed at random tokens and blocks between ordinary, huge, infinite and
// NaN neighbours, in calls of different sizes, and in chunks of 1, 3, 4, 7 and 1,024 tokens. Every score of a probe query with a probe key must have the bits of the call that ran alone.
static void score_neighbours() {
    constexpr int NP = 3;
    std::vector<float> pq((size_t)NP * SH * SD);
    std::vector<uint16_t> pk((size_t)NP * SD);
    rs = 1357911;
    for (auto &x : pq) x = rndf(2.0f);
    for (auto &x : pk) x = f2h(rndf(1.0f));
    struct Shape { int n, pos0, nb; } shapes[] = {{37, 303, 85}, {16, 4111, 1031}, {130, 97, 56}, {1024, 2001, 756}, {6, 1029, 258}, {64, 8193, 2063}};
    for (const auto &k : score_kernels) {
        uint32_t alone[NP][NP];
        {
            float *q = sh<float>((size_t)SH * SD), *one = sh<float>(1);
            uint16_t *key = sh<uint16_t>(SD);
            for (int i = 0; i < NP; i++)
                for (int j = 0; j < NP; j++) {
                    memcpy(q, &pq[(size_t)i * SH * SD], (size_t)SH * SD * 4);
                    memcpy(key, &pk[(size_t)j * SD], (size_t)SD * 2);
                    *one = sycl::bit_cast<float>(UNWRITTEN);
                    k.fn(q, key, one, 1, SC - 1, SC, 1, 1, SH, SD);
                    sk_wait();
                    alone[i][j] = bits(*one);
                    CHECK(*one > 0.0f && *one < 1e6f, "neighbours, %s kernel: probe %d %d alone scores %g", k.name, i, j, *one);
                }
            sy_free(q); sy_free(one); sy_free(key);
        }
        long seen = 0, differ = 0;
        for (const Shape &s : shapes)
            for (int kind = 0; kind < 3; kind++) { // the neighbours: ordinary, huge, NaN and infinite
                float *q = sh<float>((size_t)s.n * SH * SD), *sc = sh<float>((size_t)s.n * s.nb);
                uint16_t *pool = sh<uint16_t>((size_t)s.nb * SD);
                std::vector<int> qi((size_t)s.n), ki((size_t)s.nb); // the probe at a token or block, or -1
                for (int t = 0; t < s.n; t++) {
                    qi[(size_t)t] = rnd() < 0.5 ? (int)(rnd() * NP) : -1;
                    for (int i = 0; i < SH * SD; i++) {
                        float &x = q[(size_t)t * SH * SD + i];
                        if (qi[(size_t)t] >= 0) x = pq[(size_t)qi[(size_t)t] * SH * SD + i];
                        else x = kind == 0 ? rndf(2.0f) : kind == 1 ? rndf(1e30f) : i % 3 ? NAN : INFINITY;
                    }
                }
                for (int b = 0; b < s.nb; b++) {
                    ki[(size_t)b] = rnd() < 0.5 ? (int)(rnd() * NP) : -1;
                    for (int i = 0; i < SD; i++)
                        pool[(size_t)b * SD + i] = ki[(size_t)b] >= 0 ? pk[(size_t)ki[(size_t)b] * SD + i] : kind == 0 ? f2h(rndf(1.0f)) : kind == 1 ? (uint16_t)(rnd() < 0.5 ? 0x7bff : 0xfbff) : (uint16_t)(i % 3 ? 0x7e00 : 0x7c00);
                }
                for (int chunk : {1, 3, 4, 7, 1024}) {
                    if (chunk == 1 && s.n > 200) continue;
                    for (size_t i = 0; i < (size_t)s.n * s.nb; i++) sc[i] = sycl::bit_cast<float>(UNWRITTEN);
                    for (int t0 = 0; t0 < s.n; t0 += chunk) k.fn(q + (size_t)t0 * SH * SD, pool, sc + (size_t)t0 * s.nb, std::min(chunk, s.n - t0), s.pos0 + t0, SC, s.nb, s.nb, SH, SD);
                    sk_wait();
                    for (int t = 0; t < s.n; t++)
                        for (int b = 0; b < s.nb && b < (s.pos0 + t + 1) / SC; b++) {
                            if (qi[(size_t)t] < 0 || ki[(size_t)b] < 0) continue;
                            seen++;
                            const uint32_t want = alone[qi[(size_t)t]][ki[(size_t)b]], got = bits(sc[(size_t)t * s.nb + b]);
                            if (got != want && differ++ < 4) printf("  %s: n %d nb %d kind %d chunk %d: token %d block %d has %08x, alone %08x\n", k.name, s.n, s.nb, kind, chunk, t, b, got, want);
                        }
                }
                sy_free(q); sy_free(sc); sy_free(pool);
            }
        CHECK(seen > 1000000 && differ == 0, "neighbours, %s kernel: %ld of %ld scores depend on their neighbours, their place or the chunk", k.name, differ, seen);
        printf("neighbours, %s kernel: %ld scores at random places, with ordinary, huge, NaN and infinite neighbours, in chunks of 1, 3, 4, 7 and 1,024 tokens: %ld differ in bits from the score alone (must be 0)\n", k.name, seen, differ);
    }
}

// 9. no access outside the arrays: the queries, the keys and the scores each end exactly at the end of a mapping whose next pages are reserved and not mapped. A read there gives 0 and no error at once, but the GPU
// driver ends the context: the next kernel fails with DEVICE_LOST (seen with a probe on the laptop's Arc 140V). So a kernel that reads row nb of the pool, or a token past n, fails here although no score shows it.
struct Guarded {
    size_t map, bytes;
    uintptr_t at;
    sycl::ext::oneapi::experimental::physical_mem mem;
    static size_t round(size_t b, size_t g) { return (b + g - 1) / g * g; }
    Guarded(size_t b, size_t g) : map(round(b, g)), bytes(b), at(sycl::ext::oneapi::experimental::reserve_virtual_mem(0, 2 * map, sy_queue().get_context())), mem(sy_queue().get_device(), sy_queue().get_context(), map) {
        mem.map(at, map, sycl::ext::oneapi::experimental::address_access_mode::read_write);
    }
    Guarded(const Guarded &) = delete;
    Guarded &operator=(const Guarded &) = delete;
    ~Guarded() {
        sycl::ext::oneapi::experimental::unmap(reinterpret_cast<void *>(at), map, sy_queue().get_context());
        sycl::ext::oneapi::experimental::free_virtual_mem(at, 2 * map, sy_queue().get_context());
    }
    template <class T> T *end() const { return reinterpret_cast<T *>(at + map - bytes); } // the array of `bytes` bytes that ends where the mapping ends
};
static void score_bounds() {
    if (!sy_queue().get_device().has(sycl::aspect::ext_oneapi_virtual_mem) || !sy_queue().get_device().is_gpu()) {
        printf("bounds: NOT RUN: this device has no virtual memory reservations\n");
        return;
    }
    const size_t gran = sycl::ext::oneapi::experimental::get_mem_granularity(sy_queue().get_device(), sy_queue().get_context());
    struct Case { int n, pos0, nb; } cases[] = {{1, 1023, 250}, {2, 1023, 256}, {5, 1100, 249}, {17, 4300, 1031}, {16, 90, 7}, {33, 2500, 255}};
    for (const auto &k : score_kernels) {
        try {
            for (const Case &c : cases) {
                const size_t nq = (size_t)c.n * SH * SD, np = (size_t)c.nb * SD, ns = (size_t)c.n * c.nb;
                std::vector<float> q(nq, 0.5f), got(ns);
                std::vector<uint16_t> pool(np, 0x3c00);
                Guarded gq(nq * 4, gran), gp(np * 2, gran), gs(ns * 4, gran);
                sy_queue().memcpy(gq.end<float>(), q.data(), nq * 4).wait();
                sy_queue().memcpy(gp.end<uint16_t>(), pool.data(), np * 2).wait();
                k.fn(gq.end<float>(), gp.end<uint16_t>(), gs.end<float>(), c.n, c.pos0, SC, c.nb, c.nb, SH, SD);
                for (int i = 0; i < 3; i++) { // a fault shows at the next kernel; not sk_wait, which would end the program with its own message
                    sk_queue().wait_and_throw();
                    sk_queue().single_task([]() {});
                }
                sk_wait();
                sy_queue().memcpy(got.data(), gs.end<float>(), ns * 4).wait_and_throw();
                long bad = 0;
                for (int t = 0; t < c.n; t++)
                    for (int b = 0; b < c.nb; b++) {
                        const float v = got[(size_t)t * c.nb + b], want = 4 * 64.0f / std::sqrt(128.0f); // 128 products of 0.5 and 1 a head
                        bad += b < (c.pos0 + t + 1) / SC ? !(std::fabs(v - want) <= 1e-4f) : bits(v) != 0xff800000u;
                    }
                CHECK(bad == 0, "bounds, %s kernel: n %d nb %d: %ld wrong scores", k.name, c.n, c.nb, bad);
            }
        } catch (const std::exception &e) { // the device is gone: nothing else can run in this process
            printf("FAIL line %d: bounds, %s kernel: an access outside the arrays (%s)\nlp_sparse: %d checks FAILED\n", __LINE__, k.name, e.what(), fails + 1);
            fflush(stdout);
            _Exit(1);
        }
        printf("bounds, %s kernel: %d calls with every array at the end of its mapping: no access outside them\n", k.name, (int)(sizeof cases / sizeof *cases));
    }
}

// The two kernels on the same data through lp_sparse_attn: the same picks for every token; the scores are not the same bits (so the setter does select another kernel) but within 4e-6 of the row's largest.
static void compare_kernels(const Run &a, const Run &b, const char *what) {
    long tokens = 0, differ = 0, values = 0, other_bits = 0;
    double worst = 0;
    CHECK(a.picks.size() == b.picks.size() && !a.picks.empty(), "%s: the runs of the two kernels have %zu and %zu tokens", what, a.picks.size(), b.picks.size());
    for (size_t t = 0; t < a.picks.size() && t < b.picks.size(); t++) {
        if (!a.sparse[t]) continue;
        tokens++;
        differ += a.picks[t] != b.picks[t];
        CHECK(a.scores[t].size() == b.scores[t].size(), "%s: token %zu has %zu and %zu scores", what, t, a.scores[t].size(), b.scores[t].size());
        double top = 0, d = 0;
        for (size_t i = 0; i < a.scores[t].size() && i < b.scores[t].size(); i++) {
            values++;
            other_bits += bits(a.scores[t][i]) != bits(b.scores[t][i]);
            top = std::max(top, (double)a.scores[t][i]);
            d = std::max(d, std::fabs((double)a.scores[t][i] - b.scores[t][i]));
        }
        worst = std::max(worst, d / top);
    }
    CHECK(differ == 0, "%s: %ld of %ld tokens have other picks with the matrix kernel than with the plain one", what, differ, tokens);
    CHECK(other_bits > 0, "%s: the scores of the two kernels are bit-equal: the setter did not select another kernel", what);
    CHECK(worst <= 4e-6, "%s: the scores of the two kernels are up to %.3e of the row's largest apart", what, worst);
    printf("%s: plain against matrix kernel: %ld of %ld tokens have other picks (must be 0); %ld of %ld scores have other bits, at most %.3e of the row's largest apart\n", what, differ, tokens, other_bits, values, worst);
}

// 10. the kernel that SLUICE_LP_SCORE_MX selects. lp_sparse.cpp reads the variable once a process and lp_score_mx_set overrides it for good, so every value needs a process of its own: the child runs lp_sparse_attn
// first without the setter (the variable decides), then with each kernel set, and compares the bits of the scores.
static int switch_child(const char *expected) {
    const bool matrix = !strcmp(expected, "matrix");
    if (!matrix && strcmp(expected, "plain")) { printf("switch: matrix or plain, not %s\n", expected); return 1; }
    sy_queue(); // exits with 77 without a usable device
    Dims d;
    Data s;
    const int N = 400, K = 8;
    make(s, N, K);
    lp_scratch *sc = lp_scratch_new(K, d.C, N / d.C + 1, (size_t)64 << 20, 1024, [](size_t n) { return (void *)sy_alloc_shared(n); }, [](void *p, size_t) { sy_free(p); }, d.HK);
    const Run chosen = run(s, sc, 0, N); // no lp_score_mx_set before this line
    lp_score_mx_set(0);
    const Run plain = run(s, sc, 0, N);
    lp_score_mx_set(1);
    const Run mx = run(s, sc, 0, N);
    lp_scratch_free(sc);
    long values = 0, apart = 0, from_plain = 0, from_matrix = 0;
    for (size_t t = 0; t < (size_t)N; t++) {
        const size_t n = plain.scores[t].size();
        if (mx.scores[t].size() != n || chosen.scores[t].size() != n) { printf("switch: token %zu has %zu, %zu and %zu scores\n", t, chosen.scores[t].size(), n, mx.scores[t].size()); return 1; }
        for (size_t i = 0; i < n; i++) {
            const uint32_t c = bits(chosen.scores[t][i]), p = bits(plain.scores[t][i]), m = bits(mx.scores[t][i]);
            values++; apart += p != m; from_plain += c != p; from_matrix += c != m;
        }
    }
    const bool ok = apart > 0 && (matrix ? from_matrix : from_plain) == 0;
    printf("  switch child: %ld scores, %ld differ between the kernels; the variable's run differs from the plain kernel in %ld and from the matrix kernel in %ld; expected the %s kernel: %s\n", values, apart, from_plain, from_matrix, expected, ok ? "ok" : "NOT IT");
    return ok ? 0 : 1;
}
// Before the parent has a device queue and before any lp_score_mx_set. The variable of the caller is put back at the end.
static void switch_section() {
    const char *var = "SLUICE_LP_SCORE_MX", *was = getenv(var);
    const std::string old = was ? was : "";
    static const struct { const char *value, *expected; } rows[] = {{nullptr, "matrix"}, {"0", "plain"}, {"00", "matrix"}};
    for (const auto &r : rows) {
        if (r.value) setenv(var, r.value, 1); else unsetenv(var);
        const std::string name = r.value ? std::string("=") + r.value : " unset";
        char prog[] = "test_sycl_lp", mode[] = "switch", expected[16];
        snprintf(expected, sizeof expected, "%s", r.expected);
        char *args[] = {prog, mode, expected, nullptr};
        pid_t pid = 0, got = 0;
        int st = 0;
        fflush(stdout);
        const int e = posix_spawn(&pid, "/proc/self/exe", nullptr, nullptr, args, environ);
        CHECK(e == 0, "%s%s: cannot start the child process: %s", var, name.c_str(), strerror(e));
        if (e) continue;
        do got = waitpid(pid, &st, 0); while (got < 0 && errno == EINTR);
        const bool exited = got == pid && WIFEXITED(st);
        if (exited && WEXITSTATUS(st) == 77) { printf("switch: %s%s: not checked, the child found no usable device\n", var, name.c_str()); continue; }
        CHECK(exited && WEXITSTATUS(st) == 0, "%s%s: the child process (expected the %s kernel) %s %d", var, name.c_str(), r.expected, exited ? "ended with status" : "died with signal", exited ? WEXITSTATUS(st) : WTERMSIG(st));
        if (exited && WEXITSTATUS(st) == 0) printf("switch: %s%s runs the %s kernel\n", var, name.c_str(), r.expected);
    }
    if (was) setenv(var, old.c_str(), 1); else unsetenv(var);
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "switch")) return switch_child(argc > 2 ? argv[2] : "");
    switch_section();
    if (argc > 1) rs ^= (uint64_t)atoll(argv[1]) * 0x9e3779b97f4a7c15ull;
    sy_queue();
    // the choice of the block-score kernel: SLUICE_LP_SCORE_MX, only the exact value 0 selects the plain one
    CHECK(lp_score_mx_from(nullptr) && lp_score_mx_from("") && lp_score_mx_from("1") && lp_score_mx_from("00") && lp_score_mx_from("no") && !lp_score_mx_from("0"), "SLUICE_LP_SCORE_MX: only the exact value 0 selects the plain kernel");
    const uint64_t seed = rs;
    lp_score_mx_set(0);
    const Picks plain = sparse_sections("plain");
    lp_score_mx_set(1);
    rs = seed; // the same data
    const Picks matrix = sparse_sections("matrix");
    compare_kernels(plain.whole, matrix.whole, "K 8");
    compare_kernels(plain.k512, matrix.k512, "K 512");
    score_values();
    score_specials();
    score_neighbours();
    // the memory of the sparse path at the real model's sizes (K 512, 4 cells a block, a 20,000-token context = 5,000 blocks): what a whole batch of 2,048, 4,096 and 8,192 tokens would need for
    // its scores unchunked, and what the scratch holds with the default budget (32 MiB of scores, chunks of at most 1,024 tokens)
    {
        lp_scratch *real = lp_scratch_new(512, 4, 5001, (size_t)32 << 20, 1024, [](size_t n) { return (void *)sy_alloc_shared(n); }, [](void *p, size_t) { sy_free(p); }, 2);
        printf("memory at K 512, 5,000 blocks: scratch %.1f MiB (scores 32 MiB, picks %.1f MiB, lists %.1f MiB, split partials 16.1 MiB); chunk %d tokens\n", (double)lp_scratch_bytes(real) / (1 << 20), 1024.0 * 512 * 4 / (1 << 20),
               1024.0 * (512 * 4 + 3) * 4 / (1 << 20), lp_scratch_chunk(real, 5000));
        for (int n : {2048, 4096, 8192})
            printf("  batch %5d tokens: scores unchunked %6.1f MiB per layer, lists unchunked %5.1f MiB; chunked: %d chunks of %d tokens\n", n, (double)n * 5000 * 4 / (1 << 20), (double)n * 2051 * 4 / (1 << 20),
                   (n + lp_scratch_chunk(real, 5000) - 1) / lp_scratch_chunk(real, 5000), std::min(n, lp_scratch_chunk(real, 5000)));
        // scores 32 MiB, picks and counts, lists and counts of 1,024 tokens, and the attention's split partials: 256 tokens x 2 KV heads x 4 splits x 8 heads x (m, l, 256 values) floats
        const size_t want = ((size_t)32 << 20) + 1024u * (512 + 1) * 4 + 1024u * (512 * 4 + 3 + 1) * 4 + (size_t)256 * 2 * 4 * 8 * 258 * 4;
        CHECK(lp_scratch_bytes(real) == want, "the scratch of the real sizes is %zu bytes, expected %zu with the split partials", lp_scratch_bytes(real), want);
        printf("scratch with the split partials at the real sizes: %zu bytes (%.1f MiB)\n", lp_scratch_bytes(real), (double)lp_scratch_bytes(real) / (1 << 20));
        lp_scratch_free(real);
    }
    // the indexer's query heads share the activation buffer big4: a model whose heads do not fit it is refused at load (no GPU needed: the rule reads only the model's counts)
    {
        model *m = (model *)calloc(1, sizeof(model));
        m->n_head = 8; m->head_dim = 256; m->ssm_inner = 512; m->ssm_groups = 1; m->ssm_state = 128; // widths: attention 2 * 8 * 256 = 4096, DeltaNet 512 + 256 = 768
        m->idx_dim = 128;
        m->idx_heads = 4; // the model's own: 512 values
        CHECK(!gpu_sycl_lp_refusal(m), "4 indexer heads of 128 fit 4096: %s", gpu_sycl_lp_refusal(m));
        m->idx_heads = 32; // 4096: exactly the width
        CHECK(!gpu_sycl_lp_refusal(m), "4096 values fit 4096");
        m->idx_heads = 33;
        CHECK(gpu_sycl_lp_refusal(m), "33 heads of 128 (4224 values) do not fit 4096 and must be refused");
        m->ssm_inner = 4096; // the DeltaNet's channels are the wider: 4096 + 256 = 4352
        CHECK(!gpu_sycl_lp_refusal(m), "4224 values fit 4352");
        m->idx_heads = 35;
        CHECK(gpu_sycl_lp_refusal(m), "4480 values do not fit 4352");
        free(m);
        printf("big4 width: the indexer's heads are refused above max(2 * n_head * head_dim, DeltaNet channels)\n");
    }
    flash_section();
    score_bounds(); // last: a fault here ends the device's context
    if (fails) { printf("lp_sparse: %d checks FAILED\n", fails); return 1; }
    printf("lp_sparse: PASS\n");
    return 0;
}
