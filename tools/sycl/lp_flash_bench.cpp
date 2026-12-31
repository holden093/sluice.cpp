// QSA fix M1: one launch of the flash list attention (lp::flash::attn_tokens of src/sycl/kernels_lp_flash.hpp) timed on cell lists made here and on real lists. A test-only tool (no engine change).
// The shape is one slice of the long prompts: 256 tokens (--tokens), 2 KV heads, lists of at most 2,051 cells (512 blocks of 4 cells and the token's own block), 4 splits, a context of 8,256 cells (--ctx); random q, K and V
// (the time does not depend on the values). Lists:
//   empty    every list has 0 cells: the launch, the Q pack and the epilogue;
//   consec   cells 0 .. 2050: every 16-entry group but the last is 16 consecutive cells;
//   scatter  blocks 0, 3, 6, ..: no 16-entry group is consecutive: every V tile is gathered into local memory, and with keys=gather every K row;
//   real     with --sel FILE --real LAYER:POS: the lists of the tokens POS .. POS + 255 (--tokens) of LAYER from a picks dump (SLUICE_TEST_DUMP_IDX format: int32 layer, position, count, then the blocks).
// Kernels (--keys, default both): blocks (each block of 4 keys loaded in place, the engine's default) and gather (the kernel of before, SLUICE_LP_FLASH_GATHER=1).
// Policies: xmx (the kernel as the engine runs it) and nomat (the same kernel with the matrix loads and multiplies as no-ops: what is left is the gather, the softmax, the barriers and the rescale).
// Time per case: one launch to warm, and launches for --warm-ms milliseconds (default 0; the clock settles), then 7 samples (--samples) of REPS back-to-back launches and one wait; the median, the least and the most, in milliseconds a launch. One RES line a case.
// out_hash is the FNV-1a hash of the bytes of out and of the split partials after the last launch: two builds with equal hashes on a case give bit-equal results on it.
// Usage: lp_flash_bench [--reps N] [--tokens N] [--ctx CELLS] [--samples N] [--warm-ms MS] [--keys blocks|gather|both] [--sel FILE --real LAYER:POS ...]. Needs a Level Zero GPU. Run it under the exclusive quiet lock for timing.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "util.h"
}
#include "sycl/kernels_lp_flash.hpp"
#include "sycl/sycl_dev.hpp"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"

namespace {

namespace fl = lp::flash;
using half = sycl::half;

// The matrix unit of the engine with its loads and multiplies removed; fill, store and load of the accumulator stay.
struct NoMat : fl::Xmx {
    static void a_global(sycl::sub_group, A &, const half *, int) {}
    static void a_local(sycl::sub_group, A &, const half *, int) {}
    static void a_local(sycl::sub_group, A8 &, const half *, int) {}
    static void a_global(sycl::sub_group, A4 &, const half *, int) {}
    static void a_local(sycl::sub_group, A4 &, const half *, int) {}
    static void bp_local(sycl::sub_group, Bp &, const half *, int) {}
    static void br_global(sycl::sub_group, Br &, const half *, int) {}
    static void br_local(sycl::sub_group, Br &, const half *, int) {}
    template <class B> static void mad(sycl::sub_group, C &, const A &, const B &) {}
    template <class B> static void mad(sycl::sub_group, C8 &, const A8 &, const B &) {}
    template <class B> static void mad(sycl::sub_group, C4 &, const A4 &, const B &) {}
};

int N = 256, NCTX = 8256; // --tokens, --ctx
constexpr int KVH = 2, K = 512, CC = 4, MAXC = K * CC + CC - 1;

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Case {
    std::string name;
    std::vector<int> cells, cnt; // [N][MAXC], [N]
};

Case make_case(const char *name) {
    Case c;
    c.name = name;
    c.cells.assign((size_t)N * MAXC, 0);
    c.cnt.assign(N, 0);
    return c;
}

} // namespace

int main(int argc, char **argv) {
    int reps = 4, samples = 7, warm = 0;
    const char *keys = "both";
    const char *sel = nullptr;
    std::vector<std::pair<int, int>> real;
    const char *usage = "usage: lp_flash_bench [--reps N] [--tokens N] [--ctx CELLS] [--samples N] [--warm-ms MS] [--keys blocks|gather|both] [--sel FILE --real LAYER:POS ...]";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) NCTX = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--samples") && i + 1 < argc) samples = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warm-ms") && i + 1 < argc) warm = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--keys") && i + 1 < argc) keys = argv[++i];
        else if (!strcmp(argv[i], "--sel") && i + 1 < argc) sel = argv[++i];
        else if (!strcmp(argv[i], "--real") && i + 1 < argc) {
            int l = -1, p = -1;
            if (sscanf(argv[++i], "%d:%d", &l, &p) != 2 || l < 0 || p < 0) die("%s", usage);
            real.push_back({l, p});
        } else die("%s", usage);
    }
    const bool both = !strcmp(keys, "both");
    if (reps < 1 || samples < 1 || warm < 0 || N < 1 || N > 1024 || (!both && strcmp(keys, "blocks") && strcmp(keys, "gather")) || (!real.empty() && !sel)) die("%s", usage);
    if (NCTX < 8256 || NCTX > 262144) die("lp_flash_bench: --ctx is 8256 to 262144 cells (the made lists reach cell 8,190)");
    for (const auto &r : real)
        if (r.second > NCTX - N) die("lp_flash_bench: position %d and %d tokens do not fit --ctx %d", r.second, N, NCTX);
    if (!sy_available()) die("no Level Zero GPU: %s", sy_error());

    std::vector<Case> cases;
    cases.push_back(make_case("empty"));
    {
        Case c = make_case("consec");
        for (int t = 0; t < N; t++) {
            c.cnt[t] = MAXC;
            for (int i = 0; i < MAXC; i++) c.cells[(size_t)t * MAXC + i] = i;
        }
        cases.push_back(c);
    }
    {
        Case c = make_case("scatter");
        for (int t = 0; t < N; t++) {
            c.cnt[t] = MAXC;
            for (int i = 0; i < K * CC; i++) c.cells[(size_t)t * MAXC + i] = (i / CC) * 3 * CC + i % CC; // block 3 * (i / 4)
            for (int i = 0; i < CC - 1; i++) c.cells[(size_t)t * MAXC + K * CC + i] = 8188 + i;
        }
        cases.push_back(c);
    }
    if (!real.empty()) {
        FILE *f = fopen(sel, "rb");
        if (!f) die("lp_flash_bench: cannot open %s", sel);
        fseek(f, 0, SEEK_END);
        const long bytes = ftell(f);
        fseek(f, 0, SEEK_SET);
        std::vector<int> a((size_t)bytes / 4);
        if (fread(a.data(), 4, a.size(), f) != a.size()) die("lp_flash_bench: read %s", sel);
        fclose(f);
        for (const auto &lp_ : real) {
            char name[64];
            snprintf(name, sizeof name, "real_l%d_p%d", lp_.first, lp_.second);
            Case c = make_case(name);
            int found = 0;
            for (size_t i = 0; i + 3 <= a.size();) {
                const int layer = a[i], pos = a[i + 1], count = a[i + 2];
                if (count < 0 || count > K || i + 3 + (size_t)count > a.size()) die("lp_flash_bench: bad record in %s at int %zu", sel, i);
                if (layer == lp_.first && pos >= lp_.second && pos < lp_.second + N) {
                    const int t = pos - lp_.second, nv = (pos + 1) / CC;
                    int *cl = &c.cells[(size_t)t * MAXC];
                    int m = 0;
                    for (int b = 0; b < count; b++)
                        for (int k = 0; k < CC; k++) cl[m++] = a[i + 3 + b] * CC + k;
                    for (int cell = nv * CC; cell <= pos; cell++) cl[m++] = cell;
                    if (c.cnt[t] != 0) die("lp_flash_bench: layer %d position %d is twice in %s", layer, pos, sel);
                    c.cnt[t] = m;
                    found++;
                }
                i += 3 + (size_t)count;
            }
            if (found != N) die("lp_flash_bench: %d of %d tokens of layer %d from position %d are in %s", found, N, lp_.first, lp_.second, sel);
            cases.push_back(c);
        }
    }
    for (const Case &c : cases) // every list: ascending, distinct, inside the context
        for (int t = 0; t < N; t++) {
            if (c.cnt[t] < 0 || c.cnt[t] > MAXC) die("lp_flash_bench: case %s token %d has %d cells", c.name.c_str(), t, c.cnt[t]);
            for (int i = 0; i < c.cnt[t]; i++) {
                const int v = c.cells[(size_t)t * MAXC + i];
                if (v < 0 || v >= NCTX || (i > 0 && v <= c.cells[(size_t)t * MAXC + i - 1])) die("lp_flash_bench: case %s token %d entry %d is not an ascending cell", c.name.c_str(), t, i);
            }
        }

    const int nsmax = fl::nsplit_max(MAXC);
    const size_t qn = (size_t)N * KVH * 8 * fl::D, kvn = (size_t)KVH * NCTX * fl::D, wsn = fl::ws_floats(N, KVH, nsmax);
    float *q = (float *)sy_alloc_shared(qn * 4), *out = (float *)sy_alloc_shared(qn * 4), *ws = (float *)sy_alloc_shared(wsn * 4);
    half *kk = (half *)sy_alloc_shared(kvn * 2), *kv = (half *)sy_alloc_shared(kvn * 2);
    int *cells = (int *)sy_alloc_shared((size_t)N * MAXC * 4), *cnt = (int *)sy_alloc_shared((size_t)N * 4);
    if (!q || !out || !ws || !kk || !kv || !cells || !cnt) die("lp_flash_bench: no device memory");
    unsigned seed = 7;
    for (size_t i = 0; i < qn; i++) q[i] = (float)rand_r(&seed) / (float)RAND_MAX * 2.0f - 1.0f;
    for (size_t i = 0; i < kvn; i++) kk[i] = half((float)rand_r(&seed) / (float)RAND_MAX * 2.0f - 1.0f);
    for (size_t i = 0; i < kvn; i++) kv[i] = half((float)rand_r(&seed) / (float)RAND_MAX * 2.0f - 1.0f);
    sycl::queue &Q = sk_queue();
    printf("lp_flash_bench: %s, tokens %d, kv_heads %d, n_ctx %d, max_cells %d, nsmax %d, reps %d\n", sy_device_name(), N, KVH, NCTX, MAXC, nsmax, reps);

    for (const Case &c : cases) {
        sk_wait();
        memcpy(cells, c.cells.data(), (size_t)N * MAXC * 4);
        memcpy(cnt, c.cnt.data(), (size_t)N * 4);
        long groups = 0, runs = 0; // the 16-entry groups, and those of 16 consecutive cells (V, and K with keys=gather, load them in place)
        for (int t = 0; t < N; t++)
            for (int j0 = 0; j0 < c.cnt[t]; j0 += 16) {
                groups++;
                if (j0 + 16 <= c.cnt[t] && c.cells[(size_t)t * MAXC + j0 + 15] - c.cells[(size_t)t * MAXC + j0] == 15) runs++;
            }
        for (int v_ = 0; v_ < 4; v_++) {
            const int pol = v_ / 2, gather = v_ % 2; // xmx blocks, xmx gather, nomat blocks, nomat gather
            if (!both && gather != !strcmp(keys, "gather")) continue;
            const auto launch = [&] {
                using fl::Keys;
                const auto fn = pol == 0 ? (gather ? fl::attn_tokens<fl::Xmx, Keys::GATHER> : fl::attn_tokens<fl::Xmx, Keys::BLOCKS>) : (gather ? fl::attn_tokens<NoMat, Keys::GATHER> : fl::attn_tokens<NoMat, Keys::BLOCKS>);
                fn(Q, q, kk, kv, cells, cnt, out, ws, N, KVH, NCTX, MAXC, nsmax);
            };
            memset(out, 0, qn * 4);
            memset(ws, 0, wsn * 4);
            launch();
            sk_wait();
            for (const double w0 = now_ms(); now_ms() - w0 < warm;) {
                launch();
                sk_wait();
            }
            std::vector<double> v;
            for (int s = 0; s < samples; s++) {
                const double t0 = now_ms();
                for (int r = 0; r < reps; r++) launch();
                sk_wait();
                v.push_back((now_ms() - t0) / reps);
            }
            std::sort(v.begin(), v.end());
            double sum = 0.0; // of the split partials: shows that the kernel wrote (the lists of 512 cells or more go to ws)
            for (size_t i = 0; i < wsn; i++) sum += ws[i];
            uint64_t hash = 14695981039346656037ull; // FNV-1a over the bytes of out, then of ws
            for (size_t i = 0; i < qn * 4; i++) hash = (hash ^ ((const uint8_t *)out)[i]) * 1099511628211ull;
            for (size_t i = 0; i < wsn * 4; i++) hash = (hash ^ ((const uint8_t *)ws)[i]) * 1099511628211ull;
            printf("RES case=%s keys=%s policy=%s ms_med=%.2f ms_min=%.2f ms_max=%.2f tokens=%d groups16=%ld runs16=%ld run_share=%.3f ws_sum=%.6g out_hash=%016llx\n", c.name.c_str(), gather ? "gather" : "blocks", pol == 0 ? "xmx" : "nomat",
                   v[(size_t)samples / 2], v[0], v[(size_t)samples - 1], N, groups, runs, groups ? (double)runs / (double)groups : 0.0, sum, (unsigned long long)hash);
            fflush(stdout);
        }
    }
    sk_wait();
    return 0;
}
