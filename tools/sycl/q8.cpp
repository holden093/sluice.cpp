// SY1 step 4: the Q8_0 batch matrix product as the engine's mx.comp does it, in SYCL with joint_matrix.
//   y[input][row] = sum over 32-value sub-blocks sb of (wd[row][sb] * dx[input][sb]) * float(int32 dot)
// on the real weights of one tensor (blk.0.attn_qkv.weight, 8192 rows x 2048, 34-byte Q8_0 blocks, read
// from a file cut out of the GGUF). Inputs are random int8 with one float scale per 32 values (fixed
// seed). One cooperative step is exactly one sub-block of 8 weight rows and 16 inputs (int8 8x16x32); its
// int32 tile is scaled before it joins the float accumulator, as in mx.comp and src/quant.c.
// Usage: q8 <weights.bin> <n inputs> [rows=8192] [n_in=2048]
#include "common.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>

namespace mx = sycl::ext::oneapi::experimental::matrix;
using namespace sycl;

constexpr int BM = 64, BN = 64, KB = 4, NSM = 4, NSN = 4, NTH = 16 * NSM * NSN;
constexpr int WS_BYTES = BM * KB * 32;       // weights, [row][KB * 32], int8
constexpr int XS_WORDS = KB * 8 * BN;        // inputs, packed for the B operand: [sb][k / 4][input] words
constexpr int BLK = 34;

static float half_f(uint16_t h) { return float(sycl::bit_cast<sycl::half>(h)); }

event q8_mm(queue &q, const uint8_t *W, const int8_t *X, const float *XD, float *Y, int rows, int n_in, int n) {
    const int subs = n_in / 32;
    const size_t row_bytes = size_t(subs) * BLK;
    return q.submit([&](handler &cgh) {
        local_accessor<int8_t, 1> ws(WS_BYTES, cgh);
        local_accessor<int8_t, 1> xs(XS_WORDS * 4, cgh);
        local_accessor<float, 1> wsd(KB * BM, cgh), xsd(KB * BN, cgh);
        cgh.parallel_for(nd_range<2>({size_t(n / BN), size_t(rows / BM) * NTH}, {1, NTH}),
                         [=](nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int t = int(it.get_local_id(1));
            const int sgi = t / 16;
            const int sm = sgi % NSM, sn = sgi / NSM;
            const int m0 = int(it.get_group(0)) * BN;
            const int row_base = int(it.get_group(1)) * BM;
            const int rbase = sm * 16, cbase = sn * 16;
            uint32_t *ws32 = reinterpret_cast<uint32_t *>(ws.get_multi_ptr<access::decorated::no>().get());
            uint32_t *xs32 = reinterpret_cast<uint32_t *>(xs.get_multi_ptr<access::decorated::no>().get());

            mx::joint_matrix<sub_group, float, mx::use::accumulator, 8, 16> accf[2];
            mx::joint_matrix<sub_group, float, mx::use::accumulator, 8, 16> wdm, dxm, mcf;
            mx::joint_matrix<sub_group, int32_t, mx::use::accumulator, 8, 16> mc;
            mx::joint_matrix_fill(sg, accf[0], 0.0f);
            mx::joint_matrix_fill(sg, accf[1], 0.0f);

            for (int sb0 = 0; sb0 < subs; sb0 += KB) {
                group_barrier(it.get_group());
                // weights: one (row, sub-block) per thread. Three aligned 16-byte loads cover the 34-byte
                // block wherever it starts; the bytes are shifted into place in registers.
                {
                    const int r = t / KB, s = t % KB;
                    const uint8_t *rowp = W + size_t(row_base + r) * row_bytes;
                    const uint32_t off = uint32_t(sb0 + s) * BLK, o = off & 15u;
                    const uint4 *a0 = reinterpret_cast<const uint4 *>(rowp + (off & ~15u));
                    const uint4 q0 = a0[0], q1 = a0[1], q2 = a0[2];
                    uint32_t Wd[12] = {q0.x(), q0.y(), q0.z(), q0.w(), q1.x(), q1.y(), q1.z(), q1.w(), q2.x(), q2.y(), q2.z(), q2.w()};
                    const uint32_t ow = o >> 2, dsh = (o & 2u) * 8u;
                    wsd[s * BM + r] = half_f(uint16_t((Wd[ow] >> dsh) & 0xffffu));
                    const uint32_t k = (o + 2u) >> 2, vsh = ((o + 2u) & 3u) * 8u;
                    for (int i = 0; i < 8; i++) {
                        const uint32_t lo = Wd[k + i], hi = Wd[sycl::min(k + i + 1u, 11u)];
                        ws32[(r * KB * 32 + s * 32) / 4 + i] = vsh == 0u ? lo : (lo >> vsh) | (hi << (32u - vsh));
                    }
                }
                // inputs: 16-byte loads, written into the packed B layout (4 consecutive k per word)
                for (int e = t; e < BN * KB * 2; e += NTH) {
                    const int tok = e / (KB * 2), part = e % (KB * 2);
                    const uint4 v = *reinterpret_cast<const uint4 *>(X + size_t(m0 + tok) * n_in + size_t(sb0) * 32 + part * 16);
                    const int s = part / 2, kg = (part % 2) * 4;
                    xs32[(s * 8 + kg + 0) * BN + tok] = v.x();
                    xs32[(s * 8 + kg + 1) * BN + tok] = v.y();
                    xs32[(s * 8 + kg + 2) * BN + tok] = v.z();
                    xs32[(s * 8 + kg + 3) * BN + tok] = v.w();
                }
                for (int e = t; e < BN * KB; e += NTH) {
                    const int s = e / BN, tok = e % BN;
                    xsd[s * BN + tok] = XD[size_t(m0 + tok) * subs + sb0 + s];
                }
                group_barrier(it.get_group());
                for (int s = 0; s < KB; s++) {
                    mx::joint_matrix<sub_group, int8_t, mx::use::b, 32, 16, mx::layout::ext_intel_packed> b;
                    mx::joint_matrix_load(sg, b, xs.get_multi_ptr<access::decorated::no>() + (s * 8 * BN + cbase) * 4,
                                          BN * 4);
                    // dx[r][n] = dx of input n: stride 0, row-major
                    mx::joint_matrix_load(sg, dxm, xsd.get_multi_ptr<access::decorated::no>() + (s * BN + cbase), 0,
                                          mx::layout::row_major);
                    for (int a = 0; a < 2; a++) {
                        mx::joint_matrix<sub_group, int8_t, mx::use::a, 8, 32, mx::layout::row_major> am;
                        mx::joint_matrix_load(sg, am,
                                              ws.get_multi_ptr<access::decorated::no>() + ((rbase + 8 * a) * KB * 32 + s * 32),
                                              KB * 32);
                        // wd[r][n] = wd of weight row r: stride 0, column-major
                        mx::joint_matrix_load(sg, wdm, wsd.get_multi_ptr<access::decorated::no>() + (s * BM + rbase + 8 * a), 0,
                                              mx::layout::col_major);
                        mx::joint_matrix_fill(sg, mc, 0);
                        mx::joint_matrix_mad(sg, mc, am, b, mc); // exact int32 dot of this sub-block
                        mx::joint_matrix_copy(sg, mc, mcf);      // float(int32)
                        // w = (wd * dx) * float(dot); acc += w, in this order as in quant.c
                        mx::joint_matrix_apply(sg, wdm, dxm, [](float &w, float &d) { w = w * d; });
                        mx::joint_matrix_apply(sg, wdm, mcf, [](float &w, float &c) { w = w * c; });
                        mx::joint_matrix_apply(sg, accf[a], wdm, [](float &acc, float &w) { acc = acc + w; });
                    }
                }
            }
            // y[input][row]: element (row r, input c) of the tile at y + c * rows + r: column-major, ld = rows
            for (int a = 0; a < 2; a++)
                mx::joint_matrix_store(sg, accf[a],
                                       address_space_cast<access::address_space::global_space, access::decorated::no>(
                                           Y + size_t(m0 + cbase) * rows + row_base + rbase + 8 * a),
                                       rows, mx::layout::col_major);
        });
    });
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: q8 <weights.bin> <n> [rows] [n_in]\n"); return 2; }
    const int n = atoi(argv[2]), rows = argc > 3 ? atoi(argv[3]) : 8192, n_in = argc > 4 ? atoi(argv[4]) : 2048;
    const int subs = n_in / 32;
    const size_t row_bytes = size_t(subs) * BLK, wbytes = size_t(rows) * row_bytes;
    std::vector<uint8_t> w(wbytes);
    FILE *f = fopen(argv[1], "rb");
    if (!f || fread(w.data(), 1, wbytes, f) != wbytes) { fprintf(stderr, "cannot read %zu weight bytes\n", wbytes); return 2; }
    fclose(f);
    // fixed-seed inputs, saved next to the weights for the record
    std::mt19937 rng(20261111);
    std::vector<int8_t> x(size_t(n) * n_in);
    std::vector<float> xd(size_t(n) * subs);
    for (auto &v : x) v = int8_t(int(rng() % 255) - 127);
    for (auto &v : xd) v = 0.001f + 0.05f * float(rng() % 10000) / 10000.0f;
    {
        char nm[128];
        snprintf(nm, sizeof nm, "build/sycl/q8_x_n%d.bin", n);
        FILE *o = fopen(nm, "wb"); fwrite(x.data(), 1, x.size(), o); fwrite(xd.data(), 4, xd.size(), o); fclose(o);
    }
    queue q(gpu_selector_v, property::queue::enable_profiling{});
    printf("device %s, n=%d rows=%d n_in=%d\n", q.get_device().get_info<info::device::name>().c_str(), n, rows, n_in);
    uint8_t *dW = malloc_device<uint8_t>(wbytes, q);
    int8_t *dX = malloc_device<int8_t>(x.size(), q);
    float *dXD = malloc_device<float>(xd.size(), q), *dY = malloc_device<float>(size_t(n) * rows, q);
    q.memcpy(dW, w.data(), wbytes).wait();
    q.memcpy(dX, x.data(), x.size()).wait();
    q.memcpy(dXD, xd.data(), xd.size() * 4).wait();
    printf("start: %s\n", conditions().c_str());
    const double ms = time_median("sycl q8_0 mm", [&] { return q8_mm(q, dW, dX, dXD, dY, rows, n_in, n); });
    printf("RESULT q8_n%d_ms %.4f\n", n, ms);

    std::vector<float> y(size_t(n) * rows);
    q.memcpy(y.data(), dY, y.size() * 4).wait();
    // host reference of the same math, float, sub-blocks in order, for every row and 32 inputs
    double max_rel_terms = 0, max_rel = 0, max_abs = 0, max_ref = 0;
    long checked = 0, over = 0;
    const int ncheck = std::min(n, 32);
    for (int ci = 0; ci < ncheck; ci++) {
        const int in = ncheck == n ? ci : int(size_t(ci) * (n - 1) / (ncheck - 1));
        for (int r = 0; r < rows; r++) {
            const uint8_t *rp = w.data() + size_t(r) * row_bytes;
            float acc = 0.0f;
            double terms = 0;
            for (int sb = 0; sb < subs; sb++) {
                const uint8_t *bp = rp + size_t(sb) * BLK;
                uint16_t hb; memcpy(&hb, bp, 2);
                const int8_t *wq = reinterpret_cast<const int8_t *>(bp + 2);
                int32_t dot = 0;
                for (int k = 0; k < 32; k++) dot += int32_t(wq[k]) * int32_t(x[size_t(in) * n_in + sb * 32 + k]);
                const float term = (half_f(hb) * xd[size_t(in) * subs + sb]) * float(dot);
                acc += term;
                terms += std::fabs(double(term));
            }
            const double g = y[size_t(in) * rows + r], e = std::fabs(g - acc);
            const double rt = terms > 0 ? e / terms : 0, rr = e / std::max(std::fabs(double(acc)), 1e-30);
            max_abs = std::max(max_abs, e);
            max_ref = std::max(max_ref, std::fabs(double(acc)));
            max_rel_terms = std::max(max_rel_terms, rt);
            if (std::fabs(acc) > 1e-3) max_rel = std::max(max_rel, rr);
            if (rt > 1e-5) over++;
            checked++;
        }
    }
    printf("check: %ld outputs (all %d rows x %d inputs), max abs err %.3e (max |ref| %.3e, ratio %.3e: the engine's check), max err / sum|terms| %.3e, max rel err (|ref| > 1e-3) %.3e, over 1e-5 (vs sum|terms|): %ld  %s\n",
           checked, rows, ncheck, max_abs, max_ref, max_abs / max_ref, max_rel_terms, max_rel, over, over == 0 && max_abs / max_ref < 1e-5 ? "PASS" : "FAIL");
    printf("end: %s\n", conditions().c_str());
    return over == 0 && max_abs / max_ref < 1e-5 ? 0 : 1;
}
