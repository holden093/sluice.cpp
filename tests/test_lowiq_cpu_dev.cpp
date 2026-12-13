// Q4.12k-b1 round 3: the DEVICE-code half of the batch kernels' arithmetic for the low-bit IQ types, run on a SYCL device that has no matrix engine (the OpenCL CPU device of a machine without
// a GPU, ONEAPI_DEVICE_SELECTOR=opencl:cpu). The XMX kernels (joint_matrix) have no form that device can run, so this is the same per-sub-block logic written as a plain SYCL kernel:
//   decode<T> (src/sycl/kernels_lowiq.h: decode_lowiq<T>, i.e. qdecode.h's qd_decode on the device copy of the grids, the very function the kernels call),
//   the two weight tiles exactly as mm_quant builds them for the two-scale types (lo: words 0..3 kept, 4..7 zero; hi: words 0..3 zero, 4..7 kept),
//   the int32 sum of each tile with the int8 activations (what one dpas step computes), and two_scale_combine (src/sycl/two_scale.h) for the types with a scale per 16 weights, or one step
//   on the whole tile for the others.
// The host then checks every sub-block: the device's integer v equals the host's own, and dscale * v equals, as an exact real number, the exact sum of the decoded weights (qd_value, whose
// bits tests/test_qdecode.c pins to ggml's dequantization) times the activations (tests/lowiq_batch_model.h, qdecode_exact.h). Blocks: every IQ record of the golden set
// (tests/data/qdecode_blocks.bin: random, edge, grid-cover and real blocks) and random blocks of each type.
// usage: ONEAPI_DEVICE_SELECTOR=opencl:cpu test_lowiq_cpu_dev qdecode_blocks.bin [n_random [TYPE:raw tensor file ...]]   (raw files: tools/qdecode_extract.py; every k-th block, at most 60000 of each)
#include <sycl/sycl.hpp>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
extern "C" {
#include "tables.h"
}
#include "sycl/qdecode.h"
#include "qdecode_exact.h"
#include "lowiq_batch_model.h"

// what kernels.cpp provides to kernels_lowiq.h
constexpr uint32_t T_IQ3_XXS = 18, T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ2_S = 22, T_IQ1_M = 29;
struct Sub { uint32_t w[8]; int lo, hi; float d, dm; };
[[noreturn]] static void die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    exit(1);
}
#include "sycl/kernels_lowiq.h"
#include "sycl/two_scale.h"

struct Out { int v, lo, hi; float d; };

template <uint32_t T> static void run(sycl::queue &q, const uint8_t *blocks, size_t nblk, const int8_t *act, Out *out) {
    const uint32_t *grid = lowiq_dev(q);
    const size_t nsub = nblk * 8;
    q.parallel_for(sycl::range<1>(nsub), [=](sycl::id<1> id) {
        const uint32_t sb = static_cast<uint32_t>(id[0]);
        const Sub d = decode_lowiq<T>(blocks, sb, grid);   // row = the consecutive blocks; sub-block sb of the row, as the kernels address it
        const int8_t *a = act + static_cast<size_t>(sb) * 32;
        // the tiles as mm_quant builds them: lo = words 0..3, hi = words 4..7, the other words zero
        uint32_t lo[8], hi[8];
        for (int k = 0; k < 4; k++) { lo[k] = d.w[k]; lo[4 + k] = 0; hi[k] = 0; hi[4 + k] = d.w[4 + k]; }
        int ql = 0, qh = 0;
        for (int i = 0; i < 32; i++) {
            ql += static_cast<int>(static_cast<int8_t>((lo[i >> 2] >> (8 * (i & 3))) & 255u)) * static_cast<int>(a[i]);
            qh += static_cast<int>(static_cast<int8_t>((hi[i >> 2] >> (8 * (i & 3))) & 255u)) * static_cast<int>(a[i]);
        }
        const int v = two_scale_type(T) ? two_scale_combine(ql, qh, d.lo, d.hi) : (ql + qh) * d.lo;
        out[sb] = Out{v, d.lo, d.hi, d.d};
    }).wait();
}

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint64_t xs() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_lowiq_cpu_dev qdecode_blocks.bin [n_random]\n"); return 2; }
    const int n_random = argc > 2 ? atoi(argv[2]) : 2000;
    static const qd_tables TB = {ksigns_iq2xs, iq2xxs_grid, iq2xs_grid, iq2s_grid, iq1s_grid, iq3xxs_grid, iq3s_grid};
    static const int TYPES[5] = {QD_IQ3_XXS, QD_IQ2_XXS, QD_IQ2_XS, QD_IQ2_S, QD_IQ1_M};
    std::vector<uint8_t> blk[5];
    FILE *f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
    uint8_t tb;
    long golden[5] = {0, 0, 0, 0, 0};
    while (fread(&tb, 1, 1, f) == 1) {
        const int bs = qd_block_bytes(tb);
        uint8_t b[256], h[8];
        if (bs <= 0 || fread(b, 1, bs, f) != (size_t)bs || fread(h, 1, 8, f) != 8) { fprintf(stderr, "bad golden file\n"); return 2; }
        for (int t = 0; t < 5; t++)
            if (TYPES[t] == tb) { blk[t].insert(blk[t].end(), b, b + bs); golden[t]++; }
    }
    fclose(f);
    for (int t = 0; t < 5; t++) {
        const int bs = qd_block_bytes(TYPES[t]);
        for (int k = 0; k < n_random; k++) {
            uint8_t b[256];
            for (int i = 0; i < bs; i++) b[i] = (uint8_t)(xs() >> 40);
            if (TYPES[t] == QD_IQ1_M) b[55] &= 0xbf; else b[1] &= 0x7b;   // a finite fp16 d
            blk[t].insert(blk[t].end(), b, b + bs);
        }
    }
    static const char *NAMES5[5] = {"IQ3_XXS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_M"};
    long real[5] = {0, 0, 0, 0, 0};
    for (int a = 3; a < argc; a++) {   // TYPE:file of consecutive real blocks
        const char *colon = strchr(argv[a], ':');
        if (!colon) { fprintf(stderr, "TYPE:file expected: %s\n", argv[a]); return 2; }
        int t = -1;
        for (int k = 0; k < 5; k++) if (strlen(NAMES5[k]) == (size_t)(colon - argv[a]) && !strncmp(NAMES5[k], argv[a], colon - argv[a])) t = k;
        FILE *rf = t < 0 ? nullptr : fopen(colon + 1, "rb");
        if (!rf) { fprintf(stderr, "cannot use %s\n", argv[a]); return 2; }
        const int bs = qd_block_bytes(TYPES[t]);
        fseek(rf, 0, SEEK_END);
        const long total = ftell(rf) / bs;
        fseek(rf, 0, SEEK_SET);
        std::vector<uint8_t> all((size_t)total * bs);
        if (fread(all.data(), 1, all.size(), rf) != all.size()) { fprintf(stderr, "short read %s\n", argv[a]); return 2; }
        fclose(rf);
        const long step = total > 60000 ? (total + 59999) / 60000 : 1;
        for (long k = 0; k < total; k += step) { blk[t].insert(blk[t].end(), all.begin() + k * bs, all.begin() + (k + 1) * bs); real[t]++; }
    }
    sycl::queue q;
    try {
        q = sycl::queue{sycl::cpu_selector_v};   // the OpenCL CPU device (no matrix engine needed: this is the plain-kernel form)
    } catch (const sycl::exception &e) {
        printf("test_lowiq_cpu_dev: no SYCL CPU device (%s): skipped\n", e.what());
        return 77;
    }
    printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    int rc = 0;
    for (int t = 0; t < 5; t++) {
        const int type = TYPES[t], bs = qd_block_bytes(type);
        const size_t nblk = blk[t].size() / bs, nsub = nblk * 8;
        uint8_t *dblk = sycl::malloc_device<uint8_t>(blk[t].size(), q);
        int8_t *dact = sycl::malloc_device<int8_t>(nsub * 32, q);
        Out *dout = sycl::malloc_device<Out>(nsub, q);
        std::vector<int8_t> act(nsub * 32);
        for (size_t i = 0; i < act.size(); i++) act[i] = (int8_t)(xs() >> 33);
        for (size_t s = 0; s < nsub; s += 7) for (int i = 0; i < 32; i++) act[s * 32 + i] = (int8_t)(s % 2 ? 127 : -128);   // the extremes in a share of the sub-blocks
        q.memcpy(dblk, blk[t].data(), blk[t].size()).wait();
        q.memcpy(dact, act.data(), act.size()).wait();
        switch (type) {
            case QD_IQ3_XXS: run<T_IQ3_XXS>(q, dblk, nblk, dact, dout); break;
            case QD_IQ2_XXS: run<T_IQ2_XXS>(q, dblk, nblk, dact, dout); break;
            case QD_IQ2_XS: run<T_IQ2_XS>(q, dblk, nblk, dact, dout); break;
            case QD_IQ2_S: run<T_IQ2_S>(q, dblk, nblk, dact, dout); break;
            default: run<T_IQ1_M>(q, dblk, nblk, dact, dout); break;
        }
        std::vector<Out> out(nsub);
        q.memcpy(out.data(), dout, nsub * sizeof(Out)).wait();
        sycl::free(dblk, q); sycl::free(dact, q); sycl::free(dout, q);
        long bad_v = 0, bad_dec = 0, bad_exact = 0, split = 0, skipped = 0;
        for (size_t sb = 0; sb < nsub; sb++) {
            qd_sub o;
            qd_decode(type, blk[t].data() + (sb >> 3) * bs, (int)(sb & 7), &TB, &o);
            if (!isfinite(o.dscale)) { skipped++; continue; }
            float w[32];
            for (int i = 0; i < 32; i++) w[i] = qd_value(&o, i);
            const int8_t *a = act.data() + sb * 32;
            // the host's own integer, with the same tiles
            int ql = 0, qh = 0;
            for (int i = 0; i < 16; i++) { ql += o.q[i] * a[i]; qh += o.q[16 + i] * a[16 + i]; }
            const int hv = two_scale_type((uint32_t)type) ? two_scale_combine(ql, qh, o.isc[0], o.isc[1]) : (ql + qh) * o.isc[0];
            bad_v += out[sb].v != hv;
            bad_dec += out[sb].lo != o.isc[0] || out[sb].hi != o.isc[1] || memcmp(&out[sb].d, &o.dscale, 4) != 0;
            // exactness of the device's integer: dscale * v equals the exact sum of the decoded weights times a
            int64_t m[40];
            int ex[40], n = 0, r;
            for (int i = 0; i < 32; i++) { if ((r = qx_term(w[i], a[i], &m[n], &ex[n])) < 0) { n = -1; break; } n += r; }
            qx_num lhs, rhs;
            double dd;
            int eq = 0;
            if (n < 0 || qx_sum(n, m, ex, &lhs)) { skipped++; continue; }
            n = 0;
            if ((r = qx_term(out[sb].d, out[sb].v, &m[n], &ex[n])) < 0 || qx_sum(r, m, ex, &rhs) || qx_diff(lhs, rhs, &dd, &eq)) { skipped++; continue; }
            bad_exact += !eq;
            split += out[sb].lo != out[sb].hi;
        }
        printf("%-8s blocks %zu (golden %ld, real %ld)  sub-blocks %zu  differing halves' scales %ld  device v != host v %ld  device decode != host %ld  device dot != exact %ld  skipped %ld\n",
               type == QD_IQ3_XXS ? "IQ3_XXS" : type == QD_IQ2_XXS ? "IQ2_XXS" : type == QD_IQ2_XS ? "IQ2_XS" : type == QD_IQ2_S ? "IQ2_S" : "IQ1_M", nblk, golden[t], real[t], nsub, split, bad_v, bad_dec, bad_exact, skipped);
        if (bad_v || bad_dec || bad_exact || skipped > (long)nsub / 100) rc = 1;
    }
    printf("%s\n", rc ? "FAIL" : "PASS");
    return rc;
}
