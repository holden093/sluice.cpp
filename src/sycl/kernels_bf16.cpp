// KO-BF16: the C entry points of sluice's own BF16 GEMM (kernels_bf16.hpp). sk_mm takes it for the large BF16 products when SLUICE_BF16_OWN=1 (off by default; docs/dev/sycl-kernels.md).
// SK_BF16_EMULATE builds the same file with the plain-loop matrix operations, for tests/test_sycl_bf16.cpp on a device without a matrix engine; the programs never define it.
#include "kernels_bf16.hpp"
#include "sycl_dev.hpp"
#include "sycl_guard.h"
#include "sycl_kernels.h"
#include "sycl_pack.h"
extern "C" {
#include "util.h"
}

#include <stdlib.h>

namespace {

#ifdef SK_BF16_EMULATE
using Ops = skbf::EmuOps;
constexpr bool BIG = false;
#else
using Ops = skbf::XmxOps;
constexpr bool BIG = true;
#endif

// Device scratch, grown to the size a call needs (the queue is drained before a buffer is freed): the packed inputs and the split-K partials.
struct Scratch {
    void *p = nullptr;
    size_t bytes = 0;
    void *get(size_t need) {
        if (need > bytes) {
            sk_queue().wait();
            if (p) sycl::free(p, sk_queue());
            bytes = need;
            p = sycl::malloc_device(need, sk_queue());
            if (!p) die("sycl bf16: scratch of %zu bytes failed", need);
        }
        return p;
    }
    void reset() {
        if (p) sycl::free(p, sk_queue());
        p = nullptr;
        bytes = 0;
    }
};
Scratch g_pack, g_part;

} // namespace

extern "C" {

int sk_bf16_own_on(void) { // read per call (a getenv is nothing next to a GEMM; the tests set and clear it)
    const char *e = getenv("SLUICE_BF16_OWN");
    return e && e[0] == '1' && e[1] == 0;
}

int sk_bf16_own_variants(void) { return skbf::N_VARIANTS; }

const char *sk_bf16_own_variant_name(int v) {
    if (v < 0 || v >= skbf::N_VARIANTS) die("sycl bf16: kernel %d of %d", v, skbf::N_VARIANTS);
    return skbf::variant_name(v);
}

int sk_bf16_own_pick(int n_rows, int n_in) { return skbf::pick((uint32_t)n_rows, (uint32_t)n_in); }

void sk_bf16_own_variant(int v, const void *w, size_t row_bytes, const float *x, float *y, int n_in, int n_rows, int n) {
    sk_enter("sk_bf16_own");
    if (v < 0 || v >= skbf::N_VARIANTS) die("sycl bf16: kernel %d of %d", v, skbf::N_VARIANTS);
    if (n_in <= 0 || n_in % 64 != 0 || n_rows < 8 || n <= 0) die("sycl bf16: %d inputs of %d values, %d rows (a multiple of 64 values and 8 rows or more are needed)", n, n_in, n_rows);
    if (reinterpret_cast<uintptr_t>(w) % 16 != 0 || row_bytes % 16 != 0 || reinterpret_cast<uintptr_t>(x) % 16 != 0) die("sycl bf16: weights or inputs are not 16-byte aligned");
    sycl::queue &q = sk_queue();
    skbf::Args a = {};
    a.w = static_cast<const uint8_t *>(w);
    a.row_bytes = row_bytes;
    a.y = y;
    a.n_in = (uint32_t)n_in;
    a.n_rows = (uint32_t)n_rows;
    a.n = (uint32_t)n;
    const size_t tiles = ((size_t)n + skbf::TILE - 1) / skbf::TILE;
    uint32_t *bp = static_cast<uint32_t *>(g_pack.get(tiles * 4 * (size_t)n_in * 32));
    sk_bf16_pack_into(x, n_in, n, bp);
    a.bp = bp;
    const uint32_t parts = skbf::variant_parts(v);
    if (parts > 1) a.part = static_cast<float *>(g_part.get((size_t)parts * (size_t)n * (size_t)n_rows * sizeof(float)));
    skbf::run_variant<Ops, BIG>(q, v, a);
}

void sk_bf16_own_reset(void) {
    sk_queue().wait();
    g_pack.reset();
    g_part.reset();
}

} // extern "C"
