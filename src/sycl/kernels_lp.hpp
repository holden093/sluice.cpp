// The kernels of the long prompts on the GPU: the indexer's selection (B1) and the plain attention over a cell list (B2), in every SYCL build (src/sycl/kernels_lp.cpp has their entry points, lp_sparse.cpp calls them).
// They are functions of a sycl::queue, so that they run on any SYCL device (the laptop's GPU, or the OpenCL CPU device, where tools/lp_kernels_test.cpp checks them against host
// references), and compile ahead of time for intel_gpu_lnl_m. Conventions as in kernels_misc.cpp and kernels_attn.cpp: sub-group size 16, IEEE division and
// sqrt (the offload flags of CMakeLists.txt), never native::exp (exp_acc below is the bit-identical copy of kernels_attn.cpp's), pointers are device-readable.
//
// CREDITS (ds4-credit practice; the algorithms are reimplemented here, no code is copied): the by-id radix top-k (lp_idx_topk) follows basalt's partitioned radix select
// (qsa_topk_part.cu, MIT, (c) 2026 Jesus Gulfo), which is itself adapted from NInfer (Apache-2.0); the bisection-threshold alternative that tools/topk_candidates.cpp models and rejects
// is ArcAngel's (src/qwen4.cpp, MIT); the list attention (lp_attn_list) and the block-score kernel follow the designs of ArcAngel and basalt (qsa_prompt_attn.hpp, MIT) in the same way.
//
// THE SELECTION (B1) for n tokens at positions pos0 .. pos0 + n - 1, blocks of C cells (4), a budget of K blocks (512), head dim D (128), H heads (4):
//   lp_idx_rope   q [n][H][D] in place: the NEOX rotation of the first n_rot values of each head by the token's table rope [t][n_rot / 2][2] (cos, sin), as rope_at in model_idx.c.
//                 (The per-head rms norm before it is the existing sk_rmsnorm over n * H rows of D with the indexer's q_norm weight; the products q = x * idx_q are the existing
//                 matrix kernels: hooks in the notes of docs/roadmap/epic-evidence/Q4/longprompt/b0/.)
//   lp_idx_score  scores [n][ld], ld >= nb: block b of token t: sum over heads of max(q . pool[b], 0) * (1 / sqrt(D)) for b < nv = (pos0 + t + 1) / C, else -inf. One sub-group per
//                 (token, block); the dot product is summed 8 values a lane then across the lanes: NOT the CPU's vec_dot order, so a score differs from the CPU's in the last bits.
//                 The default is the matrix-engine kernel of kernels_lp.cpp (idx_score_mx); this plain one is its reference and runs with SLUICE_LP_SCORE_MX=0.
//   lp_idx_topk   per token one work-group: the K highest visible scores by an MSD radix select on the float key (4 passes of 8 bits, local histogram), ties at the boundary
//                 broken BY BLOCK ID (the lower id wins): the total order (score descending, id ascending). Deterministic and independent of the batch and of the thread schedule.
//                 Writes the picked blocks in ascending order, blocks[t][K] with count[t] = min(K, nv): a token with nv <= K picks all its blocks (the dense case).
//   lp_idx_cells  cells [n][max_cells], cnt[n]: the cells of the picked blocks in ascending order, then the token's own incomplete block up to itself (max_cells = K * C + C - 1).
// THE ATTENTION (B2):
//   lp_attn_list  token t attends the cells cells[t][0 .. cnt[t]) only. One work-group per (token, KV head), one sub-group per query head, the head dim 256 spread over the 16
//                 lanes; online softmax with exp_acc. A correct but plain kernel: the flash-style joint_matrix kernel of kernels_attn.cpp takes the same inputs when its K and V
//                 loads go through the list (TQ = 1); this one is the reference the laptop's version is checked against. Layouts of kernels_attn.cpp: K [kh][n_ctx][256] F16,
//                 V [kh][256 / 32][n_ctx][32] F16.
#pragma once
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace lp {

using half = sycl::half;
constexpr int SG = 16;

inline float exp_acc(float x) {  // the port of kernels_attn.cpp (and kernels_misc.cpp): bit-identical, never native::exp
    if (x > 88.72283935546875f) return sycl::bit_cast<float>(0x7f800000u);
    if (x < -103.97207641601562f) return 0.0f;
    const float n = sycl::rint(x * 1.4426950408889634f);
    float r = sycl::fma(n, -0.693145751953125f, x);
    r = sycl::fma(n, -1.4286067653302226e-06f, r);
    float p = 1.9841270e-4f;
    p = sycl::fma(p, r, 1.3888889e-3f);
    p = sycl::fma(p, r, 8.3333333e-3f);
    p = sycl::fma(p, r, 4.1666667e-2f);
    p = sycl::fma(p, r, 1.6666667e-1f);
    p = sycl::fma(p, r, 0.5f);
    p = sycl::fma(p, r, 1.0f);
    p = sycl::fma(p, r, 1.0f);
    const int ni = static_cast<int>(n);
    return sycl::ldexp(sycl::ldexp(p, ni / 2), ni - ni / 2);
}

// order-preserving map float -> uint32 (scores are sums of relu: no NaN, and -0 does not occur)
inline uint32_t key_of(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ---- B1 ------------------------------------------------------------------------------------------------------------------------------------------

inline void idx_rope(sycl::queue &q, float *x, const float *rope, int n, int H, int D, int n_rot) {
    const int half_rot = n_rot / 2;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(n) * H * half_rot), [=](sycl::id<1> id) {
        const size_t g = id[0];
        const int i = static_cast<int>(g % half_rot);
        const size_t th = g / half_rot;  // t * H + h
        const int t = static_cast<int>(th / H);
        float *head = x + th * D;
        const float c = rope[(static_cast<size_t>(t) * half_rot + i) * 2], s = rope[(static_cast<size_t>(t) * half_rot + i) * 2 + 1];
        const float x0 = head[i], x1 = head[i + half_rot];
        head[i] = x0 * c - x1 * s;
        head[i + half_rot] = x0 * s + x1 * c;
    });
}

// D == 128 (8 values a lane)
inline void idx_score(sycl::queue &q, const float *qv, const uint16_t *pool, float *scores, int n, int pos0, int C, int nb, int ld, int H, int D) {
    constexpr int SGS = 8;  // sub-groups (blocks) a work-group
    const int bgroups = (ld + SGS - 1) / SGS;
    const float w = 1.0f / sycl::sqrt(static_cast<float>(D));
    q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * bgroups * SGS * SG, SGS * SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const size_t g = it.get_group(0);
            const int t = static_cast<int>(g / bgroups), b = static_cast<int>(g % bgroups) * SGS + static_cast<int>(sg.get_group_linear_id());
            if (b >= ld) return;
            const int nv = (pos0 + t + 1) / C;
            float score = -INFINITY;
            if (b < nv && b < nb) {
                const half *kp = reinterpret_cast<const half *>(pool) + static_cast<size_t>(b) * D + lane * 8;
                float k8[8];
                for (int i = 0; i < 8; i++) k8[i] = static_cast<float>(kp[i]);
                score = 0.0f;
                for (int hh = 0; hh < H; hh++) {
                    const float *qp = qv + (static_cast<size_t>(t) * H + hh) * D + lane * 8;
                    float part = 0.0f;
                    for (int i = 0; i < 8; i++) part = sycl::fma(qp[i], k8[i], part);
                    const float qk = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                    score += (qk > 0.0f ? qk : 0.0f) * w;
                }
            }
            if (lane == 0) scores[static_cast<size_t>(t) * ld + b] = score;
        });
    });
}

// One work-group (WG threads) a token. scores [n][ld]; blocks [n][K] ascending (the entries past count[t] are unspecified), count[t].
// Fast path (K <= 512, nv > K, boundary 12-bit bucket <= 2048): 2 coalesced global reads of scores (12-bit MSB histogram in SLM, collect above+boundary in SLM,
// finish radix select and tie-break by lowest id in SLM, sort ascending in SLM). Falls back to the 4-pass 8-bit global radix select when K > 512 or the boundary bucket overflows.
// nv <= K picks every block [0, nv) with 0 global reads.
inline void idx_topk(sycl::queue &q, const float *scores, int *blocks, int *count, int n, int pos0, int C, int ld, int K) {
    constexpr int WG = 256, HIST = 4096, CAP = 2048, MAXK = 512;
    q.submit([&](sycl::handler &h) {
        // smem layout: [0..4095] hist (pass 1) -> reused as cand_key[0..2047] + cand_id[0..2047] (pass 2+);
        //              [4096..4607] out_ids[512]; [4608..4863] hist256[256]; [4864..4879] control vars.
        sycl::local_accessor<uint32_t, 1> smem(sycl::range<1>(HIST + MAXK + 256 + 16), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * WG, WG), [=](sycl::nd_item<1> it) {
            const int t = static_cast<int>(it.get_group(0)), tid = static_cast<int>(it.get_local_id(0));
            const int nv = sycl::min((pos0 + t + 1) / C, ld);
            const int need0 = sycl::min(K, nv);
            const float *row = scores + static_cast<size_t>(t) * ld;
            sycl::group<1> grp = it.get_group();
            uint32_t *base = smem.get_multi_ptr<sycl::access::decorated::no>().get();
            uint32_t *hist = base;                     // [4096]
            uint32_t *ckey = base;                     // [2048] (aliases hist[0..2047])
            uint32_t *cid = base + CAP;                // [2048] (aliases hist[2048..4095])
            uint32_t *out_ids = base + HIST;           // [512]
            uint32_t *h256 = base + HIST + MAXK;       // [256]
            uint32_t *sh = base + HIST + MAXK + 256;   // [16]

            if (need0 <= 0) {
                if (tid == 0) count[t] = 0;
                return;
            }
            if (nv <= K) {
                for (int b = tid; b < nv; b += WG) blocks[static_cast<size_t>(t) * K + b] = b;
                if (tid == 0) count[t] = nv;
                return;
            }

            bool fallback = (K > MAXK);
            if (!fallback) {
                for (int i = tid; i < HIST; i += WG) hist[i] = 0;
                sycl::group_barrier(grp);
                for (int b = tid; b < nv; b += WG) {
                    const uint32_t key = key_of(row[b]);
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(hist[key >> 20]).fetch_add(1u);
                }
                sycl::group_barrier(grp);
                if (tid == 0) {
                    uint32_t above = 0;
                    int d = HIST - 1;
                    for (; d > 0 && above + hist[d] < static_cast<uint32_t>(need0); d--) above += hist[d];
                    const uint32_t bcnt = hist[d];
                    sh[0] = static_cast<uint32_t>(d);                    // b_hi
                    sh[1] = above;                                        // strict > b_hi count
                    sh[2] = static_cast<uint32_t>(need0) - above;         // need inside b_hi bucket
                    sh[3] = bcnt;                                         // bucket count
                    sh[4] = 0;                                            // out_ids write cursor
                    sh[5] = 0;                                            // cand write cursor
                    sh[6] = (bcnt <= static_cast<uint32_t>(CAP) && above < static_cast<uint32_t>(MAXK)) ? 0u : 1u;
                }
                sycl::group_barrier(grp);
                fallback = (sh[6] != 0u);
            }

            if (!fallback) {
                const uint32_t b_hi = sh[0];
                const uint32_t bcnt = sh[3];
                const uint32_t need_b = sh[2];
                // Read 2: emit strictly-above ids to out_ids, collect b_hi candidates to (ckey, cid).
                for (int b = tid; b < nv; b += WG) {
                    const uint32_t key = key_of(row[b]);
                    const uint32_t hi = key >> 20;
                    if (hi > b_hi) {
                        const uint32_t p = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(sh[4]).fetch_add(1u);
                        out_ids[p] = static_cast<uint32_t>(b);
                    } else if (hi == b_hi) {
                        const uint32_t p = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(sh[5]).fetch_add(1u);
                        ckey[p] = key;
                        cid[p] = static_cast<uint32_t>(b);
                    }
                }
                sycl::group_barrier(grp);

                // In SLM: refine the lower 20 bits of the threshold key T (passes at shifts 12, 6, 0 using h256).
                if (tid == 0) {
                    sh[7] = b_hi << 20;      // prefix
                    sh[8] = 0xfff00000u;     // mask
                    sh[9] = need_b;          // remaining to find
                }
                sycl::group_barrier(grp);
                for (int pass = 0; pass < 3; pass++) {
                    const int shift = (pass == 0) ? 12 : (pass == 1) ? 6 : 0;
                    const uint32_t bins = (pass == 0) ? 256u : 64u;
                    const uint32_t dmask = bins - 1u;
                    h256[tid] = 0;
                    sycl::group_barrier(grp);
                    const uint32_t prefix = sh[7], mask = sh[8];
                    for (uint32_t i = static_cast<uint32_t>(tid); i < bcnt; i += WG) {
                        const uint32_t key = ckey[i];
                        if ((key & mask) == prefix)
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(h256[(key >> shift) & dmask]).fetch_add(1u);
                    }
                    sycl::group_barrier(grp);
                    if (tid == 0) {
                        uint32_t need = sh[9], ab = 0;
                        int d = static_cast<int>(bins) - 1;
                        for (; d > 0 && ab + h256[d] < need; d--) ab += h256[d];
                        sh[9] = need - ab;
                        sh[7] = prefix | (static_cast<uint32_t>(d) << shift);
                        sh[8] = mask | (dmask << shift);
                    }
                    sycl::group_barrier(grp);
                }

                const uint32_t T = sh[7];
                const uint32_t ties_left = sh[9];
                // Count exact ties and emit strictly-above candidates in SLM.
                if (tid == 0) sh[10] = 0; // total ties == T
                sycl::group_barrier(grp);
                for (uint32_t i = static_cast<uint32_t>(tid); i < bcnt; i += WG) {
                    const uint32_t key = ckey[i];
                    if (key > T) {
                        const uint32_t p = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(sh[4]).fetch_add(1u);
                        out_ids[p] = cid[i];
                    } else if (key == T) {
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(sh[10]).fetch_add(1u);
                    }
                }
                sycl::group_barrier(grp);
                const uint32_t n_ties = sh[10];
                if (n_ties <= ties_left) {
                    for (uint32_t i = static_cast<uint32_t>(tid); i < bcnt; i += WG) {
                        if (ckey[i] == T) {
                            const uint32_t p = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(sh[4]).fetch_add(1u);
                            out_ids[p] = cid[i];
                        }
                    }
                    sycl::group_barrier(grp);
                } else {
                    // Break exact ties by lowest block id using 4-pass 8-bit LSB-first? No, MSD-first ascending radix select on cid among ckey == T!
                    if (tid == 0) {
                        sh[7] = 0;          // id prefix
                        sh[8] = 0;          // id mask
                        sh[9] = ties_left;  // remaining ties to take
                    }
                    sycl::group_barrier(grp);
                    for (int pass = 0; pass < 4; pass++) {
                        const int shift = 24 - 8 * pass;
                        h256[tid] = 0;
                        sycl::group_barrier(grp);
                        const uint32_t prefix = sh[7], mask = sh[8];
                        for (uint32_t i = static_cast<uint32_t>(tid); i < bcnt; i += WG) {
                            if (ckey[i] == T && (cid[i] & mask) == prefix)
                                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(h256[(cid[i] >> shift) & 255u]).fetch_add(1u);
                        }
                        sycl::group_barrier(grp);
                        if (tid == 0) {
                            uint32_t need = sh[9], below = 0;
                            int d = 0;
                            for (; d < 255 && below + h256[d] < need; d++) below += h256[d];
                            sh[9] = need - below;
                            sh[7] = prefix | (static_cast<uint32_t>(d) << shift);
                            sh[8] = mask | (255u << shift);
                        }
                        sycl::group_barrier(grp);
                    }
                    const uint32_t id_cut = sh[7];
                    for (uint32_t i = static_cast<uint32_t>(tid); i < bcnt; i += WG) {
                        if (ckey[i] == T && cid[i] <= id_cut) {
                            const uint32_t p = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(sh[4]).fetch_add(1u);
                            out_ids[p] = cid[i];
                        }
                    }
                    sycl::group_barrier(grp);
                }

                // Bitonic sort out_ids[0..need0) ascending in SLM (power-of-2 M <= 512, padded with 0xffffffffu).
                uint32_t M = 1u;
                while (M < static_cast<uint32_t>(need0)) M <<= 1;
                for (uint32_t i = static_cast<uint32_t>(need0) + tid; i < M; i += WG) out_ids[i] = 0xffffffffu;
                sycl::group_barrier(grp);
                for (uint32_t k = 2u; k <= M; k <<= 1) {
                    for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                        for (uint32_t i = static_cast<uint32_t>(tid); i < M; i += WG) {
                            const uint32_t ixj = i ^ j;
                            if (ixj > i) {
                                const bool asc = (i & k) == 0u;
                                const uint32_t a = out_ids[i], b = out_ids[ixj];
                                if (asc ? (a > b) : (a < b)) {
                                    out_ids[i] = b;
                                    out_ids[ixj] = a;
                                }
                            }
                        }
                        sycl::group_barrier(grp);
                    }
                }
                for (int i = tid; i < need0; i += WG) blocks[static_cast<size_t>(t) * K + i] = static_cast<int>(out_ids[i]);
                if (tid == 0) count[t] = need0;
                return;
            }

            // Fallback: original 4-pass 8-bit global radix select (handles K > 512 or boundary bucket > 2048).
            if (tid == 0) {
                sh[0] = 0;          // prefix of the k-th key
                sh[1] = 0;          // mask
                sh[2] = need0;      // entries still to find among the keys that match the prefix
            }
            sycl::group_barrier(grp);
            for (int pass = 0; pass < 4 && need0 > 0; pass++) {
                const int shift = 24 - 8 * pass;
                h256[tid] = 0;
                sycl::group_barrier(grp);
                const uint32_t prefix = sh[0], mask = sh[1];
                for (int b = tid; b < nv; b += WG) {
                    const uint32_t key = key_of(row[b]);
                    if ((key & mask) == prefix) sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(h256[(key >> shift) & 255]).fetch_add(1u);
                }
                sycl::group_barrier(grp);
                if (tid == 0) {  // the digit at which the running count from the top reaches `need`
                    uint32_t need = sh[2], above = 0;
                    int d = 255;
                    for (; d > 0 && above + h256[d] < need; d--) above += h256[d];
                    sh[2] = need - above;
                    sh[0] = prefix | (static_cast<uint32_t>(d) << shift);
                    sh[1] = mask | (255u << shift);
                }
                sycl::group_barrier(grp);
            }
            const uint32_t T = sh[0];
            int ties_left = static_cast<int>(sh[2]);  // entries equal to T that are taken, the lowest ids first
            // contiguous chunk of ids a thread: the scans below give the id order
            const int chunk = (nv + WG - 1) / WG, lo = sycl::min(tid * chunk, nv), hi = sycl::min(lo + chunk, nv);
            int above = 0, tie = 0;
            for (int b = lo; b < hi && need0 > 0; b++) {
                const uint32_t key = key_of(row[b]);
                above += key > T;
                tie += key == T;
            }
            const int tie_before = sycl::exclusive_scan_over_group(grp, tie, sycl::plus<int>());
            const int take = sycl::max(0, sycl::min(tie, ties_left - tie_before));
            const int out_before = sycl::exclusive_scan_over_group(grp, above + take, sycl::plus<int>());
            int o = out_before, seen = 0;
            for (int b = lo; b < hi && need0 > 0; b++) {
                const uint32_t key = key_of(row[b]);
                if (key > T) blocks[static_cast<size_t>(t) * K + o++] = b;
                else if (key == T && seen++ < take) blocks[static_cast<size_t>(t) * K + o++] = b;
            }
            if (tid == 0) count[t] = need0;
        });
    });
}

inline void idx_cells(sycl::queue &q, const int *blocks, const int *count, int *cells, int *cnt, int n, int pos0, int C, int K) {
    const int max_cells = K * C + C - 1;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(n) * max_cells), [=](sycl::id<1> id) {
        const size_t g = id[0];
        const int t = static_cast<int>(g / max_cells), s = static_cast<int>(g % max_cells);
        const int nb = count[t], pos = pos0 + t, nv = (pos + 1) / C;
        const int total = nb * C + (pos + 1 - nv * C);
        if (s == 0) cnt[t] = total;
        if (s < nb * C) cells[g] = blocks[static_cast<size_t>(t) * K + s / C] * C + s % C;
        else if (s < total) cells[g] = nv * C + (s - nb * C);
    });
}

// ---- B2 ------------------------------------------------------------------------------------------------------------------------------------------

// q, out [n][heads][256] floats; kk [kv_heads][n_ctx][256] F16; vv [kv_heads][8][n_ctx][32] F16; cells [n][max_cells], cnt[n]. heads = 8 * kv_heads.
inline void attn_list(sycl::queue &q, const float *qv, const uint16_t *kk, const uint16_t *vv, const int *cells, const int *cnt, float *out, int n, int kv_heads, int n_ctx,
                      int max_cells) {
    constexpr int D = 256;
    const int heads = 8 * kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(D));
    q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * kv_heads * 8 * SG, 8 * SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const size_t g = it.get_group(0);
            const int t = static_cast<int>(g / kv_heads), kh = static_cast<int>(g % kv_heads), head = kh * 8 + static_cast<int>(sg.get_group_linear_id());
            const half *Kb = reinterpret_cast<const half *>(kk) + static_cast<size_t>(kh) * n_ctx * D;
            const half *Vb = reinterpret_cast<const half *>(vv) + static_cast<size_t>(kh) * (D / 32) * n_ctx * 32;
            const float *qp = qv + (static_cast<size_t>(t) * heads + head) * D + lane * 16;
            float qr[16], acc[16];
            for (int i = 0; i < 16; i++) { qr[i] = qp[i]; acc[i] = 0.0f; }
            float m = -INFINITY, l = 0.0f;
            const int slice = lane / 2, off = (lane % 2) * 16;
            const int *cl = cells + static_cast<size_t>(t) * max_cells;
            for (int j = 0; j < cnt[t]; j++) {
                const int c = cl[j];
                const half *kp = Kb + static_cast<size_t>(c) * D + lane * 16;
                float part = 0.0f;
                for (int i = 0; i < 16; i++) part = sycl::fma(qr[i], static_cast<float>(kp[i]), part);
                const float s = sycl::reduce_over_group(sg, part, sycl::plus<float>()) * scale;
                const float mn = sycl::fmax(m, s);
                const float alpha = exp_acc(m - mn), p = exp_acc(s - mn);  // m = -inf on the first cell: alpha = exp(-inf) = 0
                l = l * alpha + p;
                const half *vp = Vb + (static_cast<size_t>(slice) * n_ctx + c) * 32 + off;
                for (int i = 0; i < 16; i++) acc[i] = sycl::fma(p, static_cast<float>(vp[i]), acc[i] * alpha);
                m = mn;
            }
            float *op = out + (static_cast<size_t>(t) * heads + head) * D + lane * 16;
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
            for (int i = 0; i < 16; i++) op[i] = acc[i] * inv;
        });
    });
}

}  // namespace lp
