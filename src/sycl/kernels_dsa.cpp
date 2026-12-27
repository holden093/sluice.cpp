// C entry points for NemoChonk MQA-16 flash attention and token-level DSA kernels.
#include <cstdint>

#include "kernels_nemochonk.h"
#include "kernels_dsa.hpp"
#include "sycl_dev.hpp"

extern "C" {
#include "sycl_guard.h"
#include "util.h"
}

static constexpr int NC_FLASH_SLICE = 256;

extern "C" {

void sk_nc_kv_store(const float *k, const float *v, const float *ik, uint16_t *kv_k, uint16_t *kv_v, uint16_t *idx_raw,
                    int n, int pos0, int n_ctx, int head_dim, int idx_dim) {
    sk_enter("sk_nc_kv_store");
    if (n <= 0) return;
    if (head_dim <= 0 || head_dim % 32 != 0) die("sk_nc_kv_store: head_dim %d invalid", head_dim);
    sk_guard("k", k, static_cast<size_t>(n) * head_dim * 4);
    sk_guard("v", v, static_cast<size_t>(n) * head_dim * 4);
    sk_guard("kv_k", kv_k, static_cast<size_t>(pos0 + n) * head_dim * 2);
    sk_guard("kv_v", kv_v, static_cast<size_t>(head_dim / 32) * n_ctx * 32 * 2);
    if (ik && idx_raw) {
        sk_guard("ik", ik, static_cast<size_t>(n) * idx_dim * 4);
        sk_guard("idx_raw", idx_raw, static_cast<size_t>(pos0 + n) * idx_dim * 2);
    }
    nc_dsa::kv_store(sk_queue(), k, v, ik, kv_k, kv_v, idx_raw, n, pos0, n_ctx, head_dim, idx_dim);
}

void sk_nc_dsa_score(const float *iq, const float *iw, const uint16_t *idx_raw, float *scores,
                     int n, int pos0, int n_kv_max, int ld, int ih, int id, float wscale) {
    sk_enter("sk_nc_dsa_score");
    if (n <= 0 || ld <= 0) return;
    if (id != 128) die("sk_nc_dsa_score: id %d != 128", id);
    sk_guard("iq", iq, static_cast<size_t>(n) * ih * id * 4);
    sk_guard("iw", iw, static_cast<size_t>(n) * ih * 4);
    if (n_kv_max > 0) sk_guard("idx_raw", idx_raw, static_cast<size_t>(n_kv_max) * id * 2);
    sk_guard("scores", scores, static_cast<size_t>(n) * ld * 4);
    nc_dsa::dsa_score(sk_queue(), iq, iw, idx_raw, scores, n, pos0, n_kv_max, ld, ih, wscale);
}

void sk_nc_dsa_topk(const float *scores, int *cells, int *cnt, int n, int pos0, int ld, int top_k) {
    sk_enter("sk_nc_dsa_topk");
    if (n <= 0) return;
    if (top_k <= 0) die("sk_nc_dsa_topk: top_k %d <= 0", top_k);
    sk_guard("scores", scores, static_cast<size_t>(n) * ld * 4);
    sk_guard("cells", cells, static_cast<size_t>(n) * top_k * 4);
    sk_guard("cnt", cnt, static_cast<size_t>(n) * 4);
    nc_dsa::dsa_topk(sk_queue(), scores, cells, cnt, n, pos0, ld, top_k);
}

size_t sk_nc_attn_ws_bytes(int n, int max_len) {
    if (n <= 0) return 0;
    const int slice = n < NC_FLASH_SLICE ? n : NC_FLASH_SLICE;
    return nc_dsa::ws_floats(slice, nc_dsa::nsplit_max(max_len)) * sizeof(float);
}

void sk_nc_attn_mqa16(const float *q, const uint16_t *kv_k, const uint16_t *kv_v, const int *cells, const int *cnt,
                      float *out, float *ws, int n, int pos0, int n_ctx, int max_cells) {
    sk_enter("sk_nc_attn_mqa16");
    if (n <= 0) return;
    sycl::queue &Q = sk_queue();
    static const bool xmx = Q.get_device().is_gpu();
    const int max_len = cells ? max_cells : (pos0 + n);
    const int nsmax = nc_dsa::nsplit_max(max_len);
    if (nsmax > 1 && !ws) die("sk_nc_attn_mqa16: max_len %d needs split-K scratch", max_len);
    const size_t q_bytes = static_cast<size_t>(n) * nc_dsa::NQ * nc_dsa::D * 4;
    const size_t kv_bytes = static_cast<size_t>(n_ctx) * nc_dsa::D * 2;
    sk_guard("q", q, q_bytes);
    sk_guard("kv_k", kv_k, kv_bytes);
    sk_guard("kv_v", kv_v, kv_bytes);
    sk_guard("out", out, q_bytes);
    if (cells) {
        if (!cnt) die("sk_nc_attn_mqa16: cells given without cnt");
        sk_guard("cells", cells, static_cast<size_t>(n) * max_cells * 4);
        sk_guard("cnt", cnt, static_cast<size_t>(n) * 4);
    }
    if (nsmax > 1) sk_guard("ws", ws, sk_nc_attn_ws_bytes(n, max_len));
    const sycl::half *kk = reinterpret_cast<const sycl::half *>(kv_k);
    const sycl::half *kv = reinterpret_cast<const sycl::half *>(kv_v);
    for (int t0 = 0; t0 < n; t0 += NC_FLASH_SLICE) {
        const int nt = n - t0 < NC_FLASH_SLICE ? n - t0 : NC_FLASH_SLICE;
        const float *qt = q + static_cast<size_t>(t0) * nc_dsa::NQ * nc_dsa::D;
        float *ot = out + static_cast<size_t>(t0) * nc_dsa::NQ * nc_dsa::D;
        const int *ct = cells ? (cells + static_cast<size_t>(t0) * max_cells) : nullptr;
        const int *cn = cnt ? (cnt + t0) : nullptr;
        if (xmx) nc_dsa::attn_mqa16<nc_dsa::Xmx>(Q, qt, kk, kv, ct, cn, ot, ws, nt, pos0 + t0, n_ctx, max_cells, nsmax);
        else nc_dsa::attn_mqa16<nc_dsa::Emu>(Q, qt, kk, kv, ct, cn, ot, ws, nt, pos0 + t0, n_ctx, max_cells, nsmax);
        if (nsmax > 1) nc_dsa::reduce_mqa16(Q, ws, cn, ot, nt, pos0 + t0, nsmax);
    }
}

} // extern "C"
