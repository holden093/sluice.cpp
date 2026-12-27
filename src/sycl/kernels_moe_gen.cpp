// Q4.10k-b-draft: instantiations and the C entry point of kernels_moe_gen.hpp on sluice's kernel queue (sk_queue(), in order). Compiled ahead of time for intel_gpu_lnl_m with the flags
// of kernels.cpp (-fsycl -fsycl-targets=intel_gpu_lnl_m -fp-model=precise -foffload-fp32-prec-div -foffload-fp32-prec-sqrt).
#include <cstdint>
#include <cstdlib>

#include "kernels_moe_gen.h"
#include "kernels_moe_gen.hpp"
#include "sycl_dev.hpp"
#include "sycl_kernels.h"

extern "C" {
#include "sycl_guard.h"
#include "tables.h"
#include "util.h"
}

namespace {

// device copies of the grid tables of the IQ types (made on first use; the Q4_K path never touches them)
struct DevTables {
    qd_tables t{};
    bool ready = false;
};
DevTables g_tab;

template <class T> const T *to_dev(const T *host, size_t n) {
    T *p = sycl::malloc_device<T>(n, sk_queue());
    if (!p) die("sycl kernels: grid table of %zu entries failed", n);
    sk_queue().memcpy(p, host, n * sizeof(T)).wait();
    return p;
}

const qd_tables &tables() {
    if (!g_tab.ready) {
        g_tab.t = {to_dev(ksigns_iq2xs, 128), to_dev(iq2xxs_grid, 256), to_dev(iq2xs_grid, 512), to_dev(iq2s_grid, 1024), to_dev(iq1s_grid, 2048), to_dev(iq3xxs_grid, 256), to_dev(iq3s_grid, 512)};
        g_tab.ready = true;
    }
    return g_tab.t;
}

struct Scratch { void *p = nullptr; size_t bytes = 0; };
Scratch g_bp, g_dp, g_xs;
void *scratch(Scratch &s, size_t bytes) {
    if (bytes > s.bytes) {
        sk_wait();
        if (s.p) sycl::free(s.p, sk_queue());
        sk_guard_forget();
        s.bytes = bytes;
        s.p = sycl::malloc_device(bytes, sk_queue());
        if (!s.p) die("sycl kernels: scratch of %zu bytes failed", bytes);
    }
    return s.p;
}

template <int T> void run(const kb::Args &a, uint32_t n_tiles, int nt) {
    if (nt == 1) { kb::experts<T, 1, kb::XMX>(sk_queue(), a, n_tiles); return; }
    kb::experts<T, 2, kb::XMX>(sk_queue(), a, n_tiles);
}

// the instantiation of every type is here so that the AOT compile checks them all
void run_type(uint32_t type, const kb::Args &a, uint32_t n_tiles, int nt) {
    switch (type) {
        case QD_Q4_K: run<QD_Q4_K>(a, n_tiles, nt); break;
        case QD_IQ3_S: run<QD_IQ3_S>(a, n_tiles, nt); break;
        case QD_IQ3_XXS: run<QD_IQ3_XXS>(a, n_tiles, nt); break;
        case QD_IQ2_XXS: run<QD_IQ2_XXS>(a, n_tiles, nt); break;
        case QD_IQ2_XS: run<QD_IQ2_XS>(a, n_tiles, nt); break;
        case QD_IQ2_S: run<QD_IQ2_S>(a, n_tiles, nt); break;
        case QD_IQ1_S: run<QD_IQ1_S>(a, n_tiles, nt); break;
        case QD_IQ1_M: run<QD_IQ1_M>(a, n_tiles, nt); break;
        default: die("sycl kernels: the generic expert kernel has no type %u", type);
    }
}

}  // namespace

extern "C" {

int sk_mm_experts_gen_supported(uint32_t type) { return type == QD_Q4_K || type == QD_IQ3_XXS || type == QD_IQ2_XXS || type == QD_IQ2_XS || type == QD_IQ2_S || type == QD_IQ1_M || type == QD_IQ1_S; }

// One pack of the inputs, then one launch: gate and up (two tables of the same type and row layout) or one matrix (table2 null).
static void gen_launch(const char *where, uint32_t type, const void *const *table, const void *const *table2, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, const uint32_t *out_idx, size_t row_bytes,
                       const int8_t *q, const float *d, float *y, float *y2, int n_in, int n_rows, int y_stride) {
    sk_enter(where);
    if (n_in % 256 != 0) die("sycl kernels: generic experts need n_in %% 256 == 0 (%d)", n_in);
    if (n_tiles <= 0) return;
    const size_t align = type == QD_Q4_K ? 4 : 2;
    if (row_bytes % align != 0) die("sycl kernels: rows of %zu bytes are not %zu-byte aligned", row_bytes, align);
    static const int nt_env = [] { const char *e = getenv("SLUICE_GENERIC_EXPERTS_NT"); return e ? atoi(e) : 0; }();
    const int nt = nt_env ? nt_env : type == QD_IQ2_XS || type == QD_IQ2_S || type == QD_IQ1_M ? 2 : 1; // measured: 2 tiles for the types with a scale per 16 weights, 1 for the others (docs/roadmap/epic-evidence/Q4/12k/b2)
    {
        sk_guard_table("table", table, tiles, n_tiles, row_bytes, n_rows);
        if (table2) sk_guard_table("table2", table2, tiles, n_tiles, row_bytes, n_rows);
        size_t members = 0;
        for (int i = 0; i < n_tiles; i++) members = std::max<size_t>(members, tiles[4 * i + 1] + tiles[4 * i + 2]);
        if (in_idx) sk_guard("in_idx", in_idx, members * 4);
        if (out_idx) sk_guard("out_idx", out_idx, members * 4);
        uint32_t in_top = 0, out_top = 0;
        for (int i = 0; i < n_tiles; i++)
            for (uint32_t m = tiles[4 * i + 1], k = 0; k < tiles[4 * i + 2]; k++, m++) {
                in_top = std::max(in_top, in_idx ? in_idx[m] : m);
                out_top = std::max(out_top, out_idx ? out_idx[m] : m);
            }
        const size_t in_rows = static_cast<size_t>(in_top) + 1, out_end = static_cast<size_t>(out_top) * y_stride + n_rows;
        sk_guard("q", q, in_rows * n_in);
        sk_guard("d", d, in_rows * (n_in / 256) * 4);
        sk_guard("y", y, out_end * 4);
        if (table2) sk_guard("y2", y2, out_end * 4);
    }
    const uint32_t subs = static_cast<uint32_t>(n_in) / 32, nbk = static_cast<uint32_t>(n_tiles) * 4 * subs;
    uint8_t *bp = static_cast<uint8_t *>(scratch(g_bp, static_cast<size_t>(nbk) * 512));
    float *dp = static_cast<float *>(scratch(g_dp, static_cast<size_t>(nbk) * 16 * 4));
    int *xs = static_cast<int *>(scratch(g_xs, static_cast<size_t>(nbk) * 16 * 4));
    kb::pack_inputs(sk_queue(), tiles, static_cast<uint32_t>(n_tiles), in_idx, q, d, static_cast<uint32_t>(n_in), bp, dp, xs);
    kb::Args a = {reinterpret_cast<const uint8_t *const *>(table), tiles, bp, dp, xs, y, out_idx, row_bytes, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_rows),
                  static_cast<uint32_t>(y_stride), type == QD_Q4_K ? qd_tables{} : tables()};
    a.table2 = reinterpret_cast<const uint8_t *const *>(table2);
    a.y2 = y2;
    run_type(type, a, static_cast<uint32_t>(n_tiles), nt);
}

void sk_mm_experts_gen(uint32_t type, const void *const *table, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, const uint32_t *out_idx, size_t row_bytes, const int8_t *q,
                       const float *d, float *y, int n_in, int n_rows, int y_stride) {
    gen_launch("sk_mm_experts_gen", type, table, nullptr, tiles, n_tiles, in_idx, out_idx, row_bytes, q, d, y, nullptr, n_in, n_rows, y_stride);
}

void sk_mm_experts_gen2(uint32_t type, const void *const *table_a, const void *const *table_b, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, const uint32_t *out_idx, size_t row_bytes,
                        const int8_t *q, const float *d, float *y_a, float *y_b, int n_in, int n_rows, int y_stride) {
    gen_launch("sk_mm_experts_gen2", type, table_a, table_b, tiles, n_tiles, in_idx, out_idx, row_bytes, q, d, y_a, y_b, n_in, n_rows, y_stride);
}

}
