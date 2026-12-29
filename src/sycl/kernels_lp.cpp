// The C entry points of the long-prompt kernels (kernels_lp.hpp, kernels_lp_flash.hpp) on sluice's kernel queue (sk_queue(), in order), and the matrix-engine kernel of the block scores (idx_score_mx, below: it
// takes its matrix operations from kernels_lp_flash.hpp). Compiled ahead of time for intel_gpu_lnl_m with the flags of kernels_misc.cpp (-fsycl -fsycl-targets=intel_gpu_lnl_m -fp-model=precise
// -foffload-fp32-prec-div -foffload-fp32-prec-sqrt).
#include <cstdint>

#include "kernels_lp.h"
#include "kernels_lp.hpp"
#include "kernels_lp_flash.hpp"
#include "sycl_kernels.h"
#include "sycl_dev.hpp"

extern "C" {
#include "sycl_guard.h"
#include "util.h"
}

constexpr int FLASH_SLICE = 256; // tokens a launch of the flash list attention: bounds its split partials

static unsigned long flash_launches[2]; // by kernel: the blocks in place, the gather
static sk_lp_stage_fn lp_stage_fn = nullptr;
static void *lp_stage_ctx = nullptr;

namespace lp {
namespace score {
// The block scores of kernels_lp.hpp's idx_score as matrix products (docs/dev/sycl-kernels.md, "The long-prompt kernels"): the pooled keys, exact F16, are the A operand (a tile = 16 blocks), the query heads the
// columns of the B operand (4 tokens x 4 heads = 16 columns), split into two halves (hi + lo) so that the products carry float precision. A work-group owns TT = 16 consecutive tokens (CT = 4 column tiles) and BG
// consecutive blocks; the token tiles run fastest, so that work-groups that run together read the same keys. It packs its queries into local memory once; each of its SGS sub-groups then walks its own tiles of
// blocks: 8 steps of 16 values, one load of the keys a step for all column tiles. The accumulator is stored to local memory and each lane writes the 4 scores of its block. An element of a product is a sum over
// its own row and column in a fixed order, so a score does not depend on the tile's other rows and columns (lp_sparse checks the bits).
constexpr int HEADS = 4, DIM = 128, CT = 4, TT = CT * 4, SGS = 16, WG = SGS * 16, BG = 1024;
constexpr float QSCALE = 64.0f; // the halves hold 64 q: the low half of a small value stays normal, and a value up to 1023 fits (the rms-normed queries are at most sqrt(128) times the norm weight)
constexpr size_t N_Q = static_cast<size_t>(CT) * 16 * DIM;                              // halves of the packed queries: hi, then lo
constexpr size_t O_S = 2 * N_Q * 2, O_K = O_S + static_cast<size_t>(SGS) * 16 * 16 * 4; // byte offsets: the sub-groups' stored accumulators, the staged last tile of keys
constexpr size_t LOCAL = O_K + static_cast<size_t>(16) * DIM * 2;
static_assert(LOCAL < 65536, "two work-groups must fit in the local memory of a core");

template <class M> inline void idx_score_mx(sycl::queue &q, const float *qv, const half *pool, float *scores, int n, int pos0, int C, int nb, int ld) {
    const int tgs = (n + TT - 1) / TT, bgs = (ld + BG - 1) / BG;
    const float w = 1.0f / sycl::sqrt(static_cast<float>(DIM));
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<uint8_t, 1> lm(LOCAL, h);
        const auto kernel = [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const int tid = static_cast<int>(it.get_local_id(0)), sgi = tid / 16, lane = tid % 16;
            const int g = static_cast<int>(it.get_group(0)), t0 = g % tgs * TT, bg0 = g / tgs * BG;
            uint8_t *base = lm.get_multi_ptr<sycl::access::decorated::no>().get();
            half *Qh = reinterpret_cast<half *>(base), *Ql = Qh + N_Q, *kst = reinterpret_cast<half *>(base + O_K);
            float *S = reinterpret_cast<float *>(base + O_S) + sgi * 256;
            for (int idx = tid; idx < static_cast<int>(N_Q); idx += WG) { // column c = token * 4 + head, dim d; the columns of tokens past n are zero
                const int c = idx / DIM, d = idx % DIM, t = t0 + c / HEADS;
                const float v = t < n ? qv[(static_cast<size_t>(t) * HEADS + c % HEADS) * DIM + d] * QSCALE : 0.0f;
                const half hi = static_cast<half>(v);
                const int at = c / 16 * 16 * DIM + d / 2 * 32 + 2 * (c % 16) + (d & 1);
                Qh[at] = hi;
                Ql[at] = static_cast<half>(v - static_cast<float>(hi));
            }
            sycl::group_barrier(it.get_group());
            const int seen = sycl::min(nb, (pos0 + sycl::min(n, t0 + TT)) / C); // blocks that the group's last token sees
            for (int b0 = bg0 + sgi * 16; b0 < sycl::min(ld, bg0 + BG); b0 += SGS * 16) {
                const bool live = b0 < seen; // else every score of the tile is -inf
                typename M::C acc[CT];
                _Pragma("unroll") for (int i = 0; i < CT; i++) M::zero(sg, acc[i]);
                if (live) {
                    const bool whole = b0 + 16 <= nb;
                    if (!whole) { // the last tile of the keys (one sub-group of the group has it): lane r copies row r, a row past nb is zero and is not read
                        for (int i = 0; i < DIM; i++) kst[lane * DIM + i] = b0 + lane < nb ? pool[static_cast<size_t>(b0 + lane) * DIM + i] : half(0.0f);
                        sycl::group_barrier(sg);
                    }
                    _Pragma("nounroll") for (int ks = 0; ks < DIM / 16; ks++) { // unrolled, the kernel spills 2,176 bytes and is slower
                        typename M::A ka;
                        if (whole) M::a_global(sg, ka, pool + static_cast<size_t>(b0) * DIM + ks * 16, DIM);
                        else M::a_local(sg, ka, kst + ks * 16, DIM);
                        _Pragma("unroll") for (int i = 0; i < CT; i++) {
                            typename M::Bp bh, bl;
                            const int at = i * 16 * DIM + ks * 8 * 32;
                            M::bp_local(sg, bh, Qh + at, 32);
                            M::bp_local(sg, bl, Ql + at, 32);
                            M::mad(sg, acc[i], ka, bh);
                            M::mad(sg, acc[i], ka, bl);
                        }
                    }
                }
                const int b = b0 + lane;
                _Pragma("unroll") for (int i = 0; i < CT; i++) {
                    M::store(sg, acc[i], S, 16);
                    sycl::group_barrier(sg);
                    if (b < ld)
                        for (int j = 0; j < 4; j++) {
                            const int t = t0 + i * 4 + j;
                            if (t >= n) break;
                            float score = -INFINITY;
                            if (b < (pos0 + t + 1) / C && b < nb) {
                                score = 0.0f;
                                for (int hh = 0; hh < HEADS; hh++) {
                                    const float qk = S[lane * 16 + j * HEADS + hh] * (1.0f / QSCALE);
                                    score += (qk > 0.0f ? qk : 0.0f) * w;
                                }
                            }
                            scores[static_cast<size_t>(t) * ld + b] = score;
                        }
                    sycl::group_barrier(sg);
                }
            }
        };
        const sycl::nd_range<1> range(static_cast<size_t>(tgs) * bgs * WG, WG);
        if constexpr (M::LARGE_GRF) h.parallel_for(range, sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>}, kernel);
        else h.parallel_for(range, kernel);
    });
}
} // namespace score
} // namespace lp

static void list_guard(const float *q, const uint16_t *kk, const uint16_t *vv, const int *cells, const int *cnt, const float *out, int n, int kv_heads, int n_ctx, int max_cells) {
    const size_t values = static_cast<size_t>(n) * kv_heads * 8 * 256 * 4, kv = (static_cast<size_t>(kv_heads - 1) * n_ctx + 1) * 256 * 2;
    sk_guard("q", q, values);
    sk_guard("kk", kk, kv);
    sk_guard("vv", vv, kv);
    sk_guard("cells", cells, static_cast<size_t>(n) * max_cells * 4);
    sk_guard("cnt", cnt, static_cast<size_t>(n) * 4);
    sk_guard("out", out, values);
}

extern "C" {
void sk_lp_stage_hook(sk_lp_stage_fn fn, void *ctx) { lp_stage_fn = fn; lp_stage_ctx = fn ? ctx : nullptr; }
void sk_lp_stage(const char *name) { if (lp_stage_fn) lp_stage_fn(lp_stage_ctx, name); }
void sk_lp_idx_rope(float *q, const float *rope, int n, int H, int D, int n_rot) {
    sk_enter("sk_lp_idx_rope");
    if (n > 0 && n_rot > 0) {
        sk_guard("q", q, static_cast<size_t>(n) * H * D * 4);
        sk_guard("rope", rope, static_cast<size_t>(n) * n_rot * 4);
    }
    lp::idx_rope(sk_queue(), q, rope, n, H, D, n_rot);
}
void sk_lp_idx_score(const float *q, const uint16_t *pool, float *scores, int n, int pos0, int C, int nb, int ld, int H, int D) {
    sk_enter("sk_lp_idx_score");
    sk_guard("q", q, static_cast<size_t>(n) * H * D * 4);
    if (nb > 0) sk_guard("pool", pool, static_cast<size_t>(nb) * D * 2);
    sk_guard("scores", scores, static_cast<size_t>(n) * ld * 4);
    lp::idx_score(sk_queue(), q, pool, scores, n, pos0, C, nb, ld, H, D);
}
void sk_lp_idx_score_mx(const float *q, const uint16_t *pool, float *scores, int n, int pos0, int C, int nb, int ld, int H, int D) {
    sk_enter("sk_lp_idx_score_mx");
    if (H != lp::score::HEADS || D != lp::score::DIM) die("sycl block scores: %d heads of %d, the matrix kernel takes 4 of 128", H, D);
    sk_guard("q", q, static_cast<size_t>(n) * H * D * 4);
    if (nb > 0) sk_guard("pool", pool, static_cast<size_t>(nb) * D * 2);
    sk_guard("scores", scores, static_cast<size_t>(n) * ld * 4);
    sycl::queue &Q = sk_queue();
    static const bool xmx = Q.get_device().is_gpu(); // as sk_lp_attn_flash
    const sycl::half *k = reinterpret_cast<const sycl::half *>(pool);
    if (xmx) lp::score::idx_score_mx<lp::flash::Xmx>(Q, q, k, scores, n, pos0, C, nb, ld);
    else lp::score::idx_score_mx<lp::flash::Emu>(Q, q, k, scores, n, pos0, C, nb, ld);
}
void sk_lp_idx_topk(const float *scores, int *blocks, int *count, int n, int pos0, int C, int ld, int K) {
    sk_enter("sk_lp_idx_topk");
    sk_guard("scores", scores, static_cast<size_t>(n) * ld * 4);
    sk_guard("blocks", blocks, static_cast<size_t>(n) * K * 4);
    sk_guard("count", count, static_cast<size_t>(n) * 4);
    lp::idx_topk(sk_queue(), scores, blocks, count, n, pos0, C, ld, K);
}
void sk_lp_idx_cells(const int *blocks, const int *count, int *cells, int *cnt, int n, int pos0, int C, int K) {
    sk_enter("sk_lp_idx_cells");
    sk_guard("blocks", blocks, static_cast<size_t>(n) * K * 4);
    sk_guard("count", count, static_cast<size_t>(n) * 4);
    sk_guard("cells", cells, static_cast<size_t>(n) * (K * C + C - 1) * 4);
    sk_guard("cnt", cnt, static_cast<size_t>(n) * 4);
    lp::idx_cells(sk_queue(), blocks, count, cells, cnt, n, pos0, C, K);
}
void sk_lp_attn_list(const float *q, const uint16_t *kk, const uint16_t *vv, const int *cells, const int *cnt, float *out, int n, int kv_heads, int n_ctx, int max_cells) {
    sk_enter("sk_lp_attn_list");
    list_guard(q, kk, vv, cells, cnt, out, n, kv_heads, n_ctx, max_cells);
    lp::attn_list(sk_queue(), q, kk, vv, cells, cnt, out, n, kv_heads, n_ctx, max_cells);
}
size_t sk_lp_attn_ws_bytes(int n, int kv_heads, int max_cells) {
    return lp::flash::ws_floats(n < FLASH_SLICE ? n : FLASH_SLICE, kv_heads, lp::flash::nsplit_max(max_cells)) * sizeof(float);
}
unsigned long sk_lp_flash_launches(int gather) { return flash_launches[gather != 0]; }
static void attn_flash(lp::flash::Keys keys, const float *q, const uint16_t *kk, const uint16_t *vv, const int *cells, const int *cnt, float *out, int n, int kv_heads, int n_ctx, int max_cells, float *ws) {
    sycl::queue &Q = sk_queue();
    namespace fl = lp::flash;
    using half = sycl::half;
    // the matrix-engine kernel on a GPU; the same source with plain-loop matrix operations on a device without one (the OpenCL CPU device of the functional checks)
    static const bool xmx = Q.get_device().is_gpu();
    const int nsmax = fl::nsplit_max(max_cells);
    if (nsmax > 1 && !ws) die("sycl list attention: a list of %d cells is split and no scratch was given", max_cells);
    list_guard(q, kk, vv, cells, cnt, out, n, kv_heads, n_ctx, max_cells);
    if (nsmax > 1) sk_guard("ws", ws, sk_lp_attn_ws_bytes(n, kv_heads, max_cells));
    for (int t0 = 0; t0 < n; t0 += FLASH_SLICE) {
        const int nt = n - t0 < FLASH_SLICE ? n - t0 : FLASH_SLICE;
        const float *qt = q + (size_t)t0 * kv_heads * 8 * fl::D;
        float *ot = out + (size_t)t0 * kv_heads * 8 * fl::D;
        const int *ct = cells + (size_t)t0 * max_cells;
        const half *k = reinterpret_cast<const half *>(kk), *v = reinterpret_cast<const half *>(vv);
        const auto launch = keys == fl::Keys::GATHER ? (xmx ? fl::attn_tokens<fl::Xmx, fl::Keys::GATHER> : fl::attn_tokens<fl::Emu, fl::Keys::GATHER>)
                                                     : (xmx ? fl::attn_tokens<fl::Xmx, fl::Keys::BLOCKS> : fl::attn_tokens<fl::Emu, fl::Keys::BLOCKS>);
        launch(Q, qt, k, v, ct, cnt + t0, ot, ws, nt, kv_heads, n_ctx, max_cells, nsmax);
        flash_launches[keys == fl::Keys::GATHER]++;
        sk_lp_stage("lp_attn_tokens");
        if (nsmax > 1) {
            fl::reduce(Q, ws, cnt + t0, ot, nt, kv_heads, nsmax);
            sk_lp_stage("lp_attn_reduce");
        }
    }
}
void sk_lp_attn_flash(const float *q, const uint16_t *kk, const uint16_t *vv, const int *cells, const int *cnt, float *out, int n, int kv_heads, int n_ctx, int max_cells, float *ws) {
    sk_enter("sk_lp_attn_flash");
    attn_flash(lp::flash::Keys::BLOCKS, q, kk, vv, cells, cnt, out, n, kv_heads, n_ctx, max_cells, ws);
}
void sk_lp_attn_flash_gather(const float *q, const uint16_t *kk, const uint16_t *vv, const int *cells, const int *cnt, float *out, int n, int kv_heads, int n_ctx, int max_cells, float *ws) {
    sk_enter("sk_lp_attn_flash_gather");
    attn_flash(lp::flash::Keys::GATHER, q, kk, vv, cells, cnt, out, n, kv_heads, n_ctx, max_cells, ws);
}
}
