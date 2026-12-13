// Q4.10k-b-draft: checks the format-generic expert kernel (src/sycl/kernels_moe_gen.hpp, mode EMU) on a SYCL device (carl: the OpenCL CPU device) against sluice's CPU product.
// usage: kb_test TYPE RAW N_IN N_ROWS E_FIRST E_COUNT M DIR [NT]
//   RAW, TYPE, N_IN, N_ROWS, E_FIRST, E_COUNT, M as kb_ref_cpu; DIR holds its q.bin, d.bin, y.bin (the CPU's product on those exact quantized inputs).
//   Runs the kernel on the same experts and inputs with NT tiles a sub-group (1, 2 or 4; default 2) and reports per matrix: the largest |kernel - CPU| relative to the sum of the absolute
//   terms of that dot product (float summation order is the only difference expected: the integer products are exact), the number of values that differ at all, and bit equality with a
//   host replay of the kernel's own float expression (the order of sub-blocks, FMA-free host arithmetic), which isolates the kernel's indexing from float contraction.
//   kb_test synth TYPE N_IN N_ROWS N_EXPERTS M DIR: random blocks (any type) and random Q8_K-like inputs, against the host replay only.
// Exit 0 when the relative deviation is below 1e-5 and the replay agrees to within FMA contraction (1e-6).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "kernels_moe_gen.hpp"

extern "C" {
#include "tables.h"
}

static sycl::queue Q{sycl::default_selector_v, sycl::property::queue::in_order{}};
template <class T> static T *dev(size_t n) { T *p = sycl::malloc_shared<T>(n ? n : 1, Q); if (!p) { puts("alloc"); exit(2); } return p; }
template <class T> static const T *to_dev(const T *h, size_t n) { T *p = dev<T>(n); memcpy(p, h, n * sizeof(T)); return p; }

static std::vector<uint8_t> slurp(const std::string &p) {
    FILE *f = fopen(p.c_str(), "rb");
    if (!f) { perror(p.c_str()); exit(2); }
    fseek(f, 0, SEEK_END);
    std::vector<uint8_t> v((size_t)ftell(f));
    fseek(f, 0, SEEK_SET);
    if (fread(v.data(), 1, v.size(), f) != v.size()) exit(2);
    fclose(f);
    return v;
}

static const qd_tables TB = {ksigns_iq2xs, iq2xxs_grid, iq2xs_grid, iq2s_grid, iq1s_grid, iq3xxs_grid, iq3s_grid};

template <int T> static void host_decode(const uint8_t *row, uint32_t sb, qd_sub &o) { kb::decode_sub<T>(row, sb, TB, o); }

// the kernel's own float expression, replayed on the host, no FMA (the host is built with -ffp-contract=off)
template <int T> static float replay(const uint8_t *row, const int8_t *q, const float *d, const std::vector<int> &, uint32_t n_in) {
    const uint32_t subs = n_in / 32;
    float acc = 0.0f;
    for (uint32_t sb = 0; sb < subs; sb++) {
        qd_sub o;
        host_decode<T>(row, sb, o);
        int Q0 = 0, Q1 = 0, xs = 0;
        for (int k = 0; k < 32; k++) {
            const int p = (int)o.q[k] * (int)q[sb * 32 + k];
            (k < 16 ? Q0 : Q1) += p;
            xs += q[sb * 32 + k];
        }
        const float dx = d[sb / 8];
        int v;
        if (kb::split16(T)) v = Q0 * o.isc[0] + Q1 * o.isc[1];
        else v = (Q0 + Q1) * o.isc[0];
        if (kb::HASMIN<T>) acc = acc + kb::kterm(o.dscale, o.dmin * (float)o.imin, dx, v, xs);
        else acc = acc + (o.dscale * dx) * (float)v;
    }
    return acc;
}

template <int T, int NT> static int run(const char *raw_path, uint32_t n_in, uint32_t n_rows, uint32_t e0, uint32_t ne, uint32_t M, const std::string &dir, bool synth, uint64_t seed) {
    const size_t row_bytes = (size_t)kb::block_bytes(T) * (n_in / 256), exp_bytes = row_bytes * n_rows;
    std::vector<uint8_t> wraw;
    std::vector<int8_t> q;
    std::vector<float> d, yref;
    if (synth) {
        std::mt19937_64 g(seed);
        wraw.resize(exp_bytes * ne);
        for (size_t e = 0; e < ne; e++)
            for (uint32_t r = 0; r < n_rows; r++)
                for (uint32_t b = 0; b < n_in / 256; b++) {
                    uint8_t *blk = &wraw[e * exp_bytes + r * row_bytes + (size_t)b * kb::block_bytes(T)];
                    for (int tries = 0;; tries++) {  // random bytes with a finite, moderate scale
                        for (int i = 0; i < kb::block_bytes(T); i++) blk[i] = (uint8_t)g();
                        qd_sub o;
                        bool ok = true;
                        for (int s = 0; s < 8; s++) { kb::decode_sub<T>(blk, (uint32_t)s, TB, o); ok &= std::isfinite(o.dscale) && std::fabs(o.dscale) < 1.0f && std::fabs(o.dmin) < 1.0f; }
                        if (ok) break;
                    }
                }
        q.resize((size_t)M * n_in);
        d.resize((size_t)M * (n_in / 256));
        for (auto &x : q) x = (int8_t)(int)((g() % 255) - 127);
        for (auto &x : d) x = (float)((g() % 1000) + 1) / 20000.0f;
    } else {
        FILE *f = fopen(raw_path, "rb");
        if (!f) { perror(raw_path); return 2; }
        wraw.resize(exp_bytes * ne);
        fseek(f, (long)(exp_bytes * e0), SEEK_SET);
        if (fread(wraw.data(), 1, wraw.size(), f) != wraw.size()) { puts("short read"); return 2; }
        fclose(f);
        auto qb = slurp(dir + "/q.bin"), db = slurp(dir + "/d.bin"), yb = slurp(dir + "/y.bin");
        q.resize(qb.size()); memcpy(q.data(), qb.data(), qb.size());
        d.resize(db.size() / 4); memcpy(d.data(), db.data(), db.size());
        yref.resize(yb.size() / 4); memcpy(yref.data(), yb.data(), yb.size());
        if (q.size() != (size_t)M * n_in || yref.size() != (size_t)ne * M * n_rows) { puts("reference sizes do not match the arguments"); return 2; }
    }
    // device data: weights per group, tiles of up to 64 members, the inputs
    uint8_t *wdev = dev<uint8_t>(wraw.size());
    memcpy(wdev, wraw.data(), wraw.size());
    const uint8_t **table = dev<const uint8_t *>(ne);
    for (uint32_t e = 0; e < ne; e++) table[e] = wdev + e * exp_bytes;
    // every expert takes all M members (members of expert e are rows m of the one input set); tiles of 64, members numbered per expert
    std::vector<uint32_t> tl;
    for (uint32_t e = 0; e < ne; e++)
        for (uint32_t m0 = 0; m0 < M; m0 += kb::TILE) { tl.push_back(e); tl.push_back(e * M + m0); tl.push_back(std::min<uint32_t>(kb::TILE, M - m0)); tl.push_back(0); }
    const uint32_t n_tiles = (uint32_t)tl.size() / 4;
    uint32_t *tiles = dev<uint32_t>(tl.size());
    memcpy(tiles, tl.data(), tl.size() * 4);
    uint32_t *in_idx = dev<uint32_t>((size_t)ne * M), *out_idx = dev<uint32_t>((size_t)ne * M);
    for (uint32_t e = 0; e < ne; e++) for (uint32_t m = 0; m < M; m++) { in_idx[e * M + m] = m; out_idx[e * M + m] = e * M + m; }
    int8_t *qd = dev<int8_t>(q.size());
    float *dd = dev<float>(d.size());
    memcpy(qd, q.data(), q.size());
    memcpy(dd, d.data(), d.size() * 4);
    const uint32_t subs = n_in / 32, nbk = n_tiles * 4 * subs;
    uint8_t *bp = dev<uint8_t>((size_t)nbk * 512);
    float *dp = dev<float>((size_t)nbk * 16);
    int *xs = dev<int>((size_t)nbk * 16);
    float *y = dev<float>((size_t)ne * M * n_rows);
    for (size_t i = 0; i < (size_t)ne * M * n_rows; i++) y[i] = NAN;
    kb::pack_inputs(Q, tiles, n_tiles, in_idx, qd, dd, n_in, bp, dp, xs);
    kb::Args a = {table, tiles, bp, dp, xs, y, out_idx, row_bytes, n_in, n_rows, n_rows, {to_dev(ksigns_iq2xs, 128), to_dev(iq2xxs_grid, 256), to_dev(iq2xs_grid, 512), to_dev(iq2s_grid, 1024), to_dev(iq1s_grid, 2048), to_dev(iq3xxs_grid, 256), to_dev(iq3s_grid, 512)}};
    kb::experts<T, NT, kb::EMU>(Q, a, n_tiles);
    Q.wait();
    // compare
    double worst_cpu = 0, worst_replay = 0;
    size_t differ_cpu = 0, differ_replay = 0, nan_out = 0, total = 0;
    for (uint32_t e = 0; e < ne; e++)
        for (uint32_t m = 0; m < M; m++)
            for (uint32_t r = 0; r < n_rows; r++) {
                const float got = y[((size_t)e * M + m) * n_rows + r];
                total++;
                if (!std::isfinite(got)) { nan_out++; continue; }
                const uint8_t *row = wraw.data() + e * exp_bytes + r * row_bytes;
                const float rep = replay<T>(row, q.data() + (size_t)m * n_in, d.data() + (size_t)m * (n_in / 256), {}, n_in);
                // the scale of the rounding of the float sums: the sum of the absolute sub-block terms
                double mag = 0;
                for (uint32_t sb = 0; sb < subs; sb++) {
                    qd_sub o;
                    host_decode<T>(row, sb, o);
                    double part = 0;
                    for (int k = 0; k < 32; k++) part += std::fabs((double)o.q[k] * o.isc[k >> 4] * q[(size_t)m * n_in + sb * 32 + k]);
                    mag += part * std::fabs((double)o.dscale * d[(size_t)m * (n_in / 256) + sb / 8]) + (kb::HASMIN<T> ? std::fabs((double)o.dmin * o.imin * d[(size_t)m * (n_in / 256) + sb / 8]) * 32 * 127 : 0);
                }
                mag = std::max(mag, 1e-30);
                if (!synth) { const float c = yref[((size_t)e * M + m) * n_rows + r]; differ_cpu += got != c; worst_cpu = std::max(worst_cpu, std::fabs((double)got - c) / mag); }
                differ_replay += got != rep;
                worst_replay = std::max(worst_replay, std::fabs((double)got - rep) / mag);
            }
    printf("type %d NT %d %s: values %zu  non-finite %zu  vs replay: differ %zu worst %.3g  %s", T, NT, synth ? "synthetic" : "real", total, nan_out, differ_replay, worst_replay, synth ? "\n" : "");
    if (!synth) printf("vs CPU: differ %zu worst %.3g (of the sum of the absolute terms)\n", differ_cpu, worst_cpu);
    int fail = nan_out != 0 || worst_replay > 1e-6 || (!synth && worst_cpu > 1e-5);
    if (fail) puts("FAIL");
    for (void *p : {(void *)wdev, (void *)table, (void *)tiles, (void *)in_idx, (void *)out_idx, (void *)qd, (void *)dd, (void *)bp, (void *)dp, (void *)xs, (void *)y}) sycl::free(p, Q);
    return fail;
}

template <int T> static int dispatch(int nt, const char *raw, uint32_t n_in, uint32_t n_rows, uint32_t e0, uint32_t ne, uint32_t M, const std::string &dir, bool synth, uint64_t seed) {
    if (nt == 1) return run<T, 1>(raw, n_in, n_rows, e0, ne, M, dir, synth, seed);
    if (nt == 4) return run<T, 4>(raw, n_in, n_rows, e0, ne, M, dir, synth, seed);
    return run<T, 2>(raw, n_in, n_rows, e0, ne, M, dir, synth, seed);
}

int main(int argc, char **argv) {
    printf("device: %s\n", Q.get_device().get_info<sycl::info::device::name>().c_str());
    bool synth = argc > 1 && !strcmp(argv[1], "synth");
    int type, nt = 2;
    uint32_t n_in, n_rows, e0 = 0, ne, M;
    const char *raw = "";
    std::string dir;
    if (synth) {
        if (argc < 8) { puts("usage: kb_test synth TYPE N_IN N_ROWS N_EXPERTS M DIR [NT]"); return 2; }
        type = atoi(argv[2]); n_in = (uint32_t)atoi(argv[3]); n_rows = (uint32_t)atoi(argv[4]); ne = (uint32_t)atoi(argv[5]); M = (uint32_t)atoi(argv[6]); dir = argv[7];
        if (argc > 8) nt = atoi(argv[8]);
    } else {
        if (argc < 9) { puts("usage: kb_test TYPE RAW N_IN N_ROWS E_FIRST E_COUNT M DIR [NT]"); return 2; }
        type = atoi(argv[1]); raw = argv[2]; n_in = (uint32_t)atoi(argv[3]); n_rows = (uint32_t)atoi(argv[4]); e0 = (uint32_t)atoi(argv[5]); ne = (uint32_t)atoi(argv[6]); M = (uint32_t)atoi(argv[7]); dir = argv[8];
        if (argc > 9) nt = atoi(argv[9]);
    }
    switch (type) {
        case QD_Q4_K: return dispatch<QD_Q4_K>(nt, raw, n_in, n_rows, e0, ne, M, dir, synth, 11);
        case QD_IQ3_S: return dispatch<QD_IQ3_S>(nt, raw, n_in, n_rows, e0, ne, M, dir, synth, 12);
        case QD_IQ3_XXS: return dispatch<QD_IQ3_XXS>(nt, raw, n_in, n_rows, e0, ne, M, dir, synth, 13);
        case QD_IQ2_XXS: return dispatch<QD_IQ2_XXS>(nt, raw, n_in, n_rows, e0, ne, M, dir, synth, 14);
        case QD_IQ2_XS: return dispatch<QD_IQ2_XS>(nt, raw, n_in, n_rows, e0, ne, M, dir, synth, 15);
        case QD_IQ2_S: return dispatch<QD_IQ2_S>(nt, raw, n_in, n_rows, e0, ne, M, dir, synth, 16);
        case QD_IQ1_S: return dispatch<QD_IQ1_S>(nt, raw, n_in, n_rows, e0, ne, M, dir, synth, 17);
        case QD_IQ1_M: return dispatch<QD_IQ1_M>(nt, raw, n_in, n_rows, e0, ne, M, dir, synth, 18);
    }
    puts("unknown type");
    return 2;
}
