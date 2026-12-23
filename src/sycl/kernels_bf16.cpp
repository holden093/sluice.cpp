// KO-BF16: the C entry points of sluice's own BF16 GEMM (kernels_bf16.hpp). sk_mm takes it for the large BF16 products by default (KO-BF16-SWITCH W1); SLUICE_BF16_OWN=0 turns it off
// (docs/dev/sycl-kernels.md).
// SK_BF16_EMULATE builds the same file with the plain-loop matrix operations, for tests/test_sycl_bf16.cpp on a device without a matrix engine; the programs never define it.
#include "kernels_bf16.hpp"
#include "sycl_dev.hpp"
#include "sycl_guard.h"
#include "sycl_kernels.h"
#include "sycl_pack.h"
extern "C" {
#include "util.h"
}

#include <algorithm>
#include <stdlib.h>

namespace {

#ifdef SK_BF16_EMULATE
using Ops = skbf::EmuOps;
constexpr bool BIG = false;
#else
using Ops = skbf::XmxOps;
constexpr bool BIG = true;
#endif

long g_allocs, g_frees; // every malloc_device and free of the two blocks since the process started (sk_bf16_own_scratch_info)

// Device scratch: the packed inputs (E5: the inputs rounded to BF16, in the same block) and the split-K partials. Without a reservation (the tests, the bench, a switch set after gpu_create) a block grows to the size a call needs (the queue is
// drained before a block is freed). With one (sk_bf16_own_reserve, KO-BF16-TUNE F1) it is allocated once at the reserved size at the next product and never replaced. The launch guard's cached
// ranges are dropped after every free (sk_guard_forget).
struct Scratch {
    void *p = nullptr;
    size_t bytes = 0;    // held
    size_t reserved = 0; // the reservation (0: none)
    void release() {     // the caller has waited for the queue
        if (p) {
            sycl::free(p, sk_queue());
            sk_guard_forget();
            g_frees++;
        }
        p = nullptr;
        bytes = 0;
    }
    void alloc(size_t n) {
        p = sycl::malloc_device(n, sk_queue());
        if (!p) die("sycl bf16: scratch of %zu bytes failed", n);
        bytes = n;
        g_allocs++;
    }
    void *grow(size_t need) {
        if (need > bytes) {
            sk_queue().wait();
            release();
            alloc(need);
        }
        return p;
    }
};
Scratch g_pack, g_part;
bool g_reserved; // sk_bf16_own_reserve was called since the start or the last reset
int g_last = -1;  // the configuration that the last sk_bf16_own_variant ran (sk_bf16_own_last; KO-BF16-TUNE K0), -1 since the start or the last reset

// The bytes of the split-K partials of configuration v at n inputs (0 when v is not split-K): the one formula of sk_bf16_own_variant and sk_bf16_own_part_bytes.
size_t part_need_bytes(int v, int n_rows, int n) {
    const uint32_t parts = skbf::variant_parts(v);
    return parts > 1 ? (size_t)parts * (size_t)n * (size_t)n_rows * sizeof(float) : 0;
}

// KO-BF16-TUNE K2: E5's store, chosen on the host from n_rows and the address of y only, never from n. A strided row-major joint_matrix_store of an 8 x 16 float tile to global memory is
// silently wrong on this device unless the stride in floats is a multiple of 4 and the tile's base is at most (stride - 16) floats past a 64-byte boundary (a wrong store drops the last columns of
// each row, without an error). The table is the probe matrix of KO-BF16-TUNE T2 (784 cells): for a stride `ld` in floats, bit OFF of `ok` is set when the store was right at a base OFF = 0 to 15
// floats past a 64-byte boundary. A stride that is not in the table is not verified.
struct StoreCell { uint32_t ld; uint16_t ok; };
constexpr StoreCell STORE_GROW[] = {{16u, 0x0001u}, {17u, 0x0000u}, {18u, 0x0000u}, {19u, 0x0000u}, {20u, 0x001fu}, {24u, 0x01ffu},  {28u, 0x1fffu},   {32u, 0xffffu},   {36u, 0xffffu},
                                    {41u, 0x0000u}, {48u, 0xffffu}, {64u, 0xffffu}, {100u, 0xffffu}, {260u, 0xffffu}, {512u, 0xffffu}, {2048u, 0xffffu}, {4096u, 0xffffu}, {8192u, 0xffffu}};

uint32_t gcd_u(uint32_t a, uint32_t b) {
    while (b) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// Every tile base of E5 is y + m * n_rows + r with r a multiple of 16 or n_rows - 16, so its offset from a 64-byte boundary is y's offset plus a multiple of gcd(n_rows, 16), modulo 16 floats:
// the block store is taken only if the table says it is right at every such offset (whatever n is).
bool e5_block_ok(uint32_t n_rows, const float *y) {
    const uintptr_t ya = reinterpret_cast<uintptr_t>(y);
    if (ya % 4 != 0) die("sycl bf16: y is not 4-byte aligned");
    const uint32_t y_off = (uint32_t)((ya % 64) / 4), g = gcd_u(n_rows, 16);
    for (const StoreCell &c : STORE_GROW) {
        if (c.ld != n_rows) continue;
        for (uint32_t off = 0; off < 16; off++)
            if (off % g == y_off % g && !((c.ok >> off) & 1u)) return false;
        return true;
    }
    return false; // not verified: the per-lane store
}

} // namespace

extern "C" {

// KO-BF16-SWITCH W1: on by default; off only when SLUICE_BF16_OWN is exactly "0" (one character): unset, empty, "1", "00" or any other value leaves it on. Read per call (a getenv is nothing
// next to a GEMM; the tests set and clear it).
int sk_bf16_own_on(void) {
    const char *e = getenv("SLUICE_BF16_OWN");
    return !(e && e[0] == '0' && e[1] == 0);
}

int sk_bf16_own_variants(void) { return skbf::N_VARIANTS; }

const char *sk_bf16_own_variant_name(int v) {
    if (v < 0 || v >= skbf::N_VARIANTS) die("sycl bf16: kernel %d of %d", v, skbf::N_VARIANTS);
    return skbf::variant_name(v);
}

int sk_bf16_own_pick(int n_rows, int n_in) { return skbf::pick((uint32_t)n_rows, (uint32_t)n_in); }

size_t sk_bf16_own_pack_bytes(int n_in, int n) {
    const size_t tiles = ((size_t)n + skbf::TILE - 1) / skbf::TILE;
    return tiles * 4 * (size_t)n_in * 32;
}

size_t sk_bf16_own_part_bytes(int n_rows, int n_in, int n) { return part_need_bytes(skbf::pick((uint32_t)n_rows, (uint32_t)n_in), n_rows, n); }

void sk_bf16_own_reserve(size_t pack_bytes, size_t part_bytes) {
    sk_queue().wait();
    Scratch *const sc[2] = {&g_pack, &g_part};
    const size_t want[2] = {pack_bytes, part_bytes};
    for (int i = 0; i < 2; i++) {
        Scratch &s = *sc[i];
        s.reserved = std::max(s.reserved, want[i]);
        if (s.p && s.bytes < s.reserved) s.release(); // allocated again at the reserved size at the next product
        else if (s.p && s.bytes > s.reserved) s.reserved = s.bytes;
    }
    g_reserved = true;
}

void sk_bf16_own_scratch_info(sk_bf16_own_scratch *out) {
    out->reserved = g_reserved;
    out->pack_reserved = g_pack.reserved;
    out->part_reserved = g_part.reserved;
    out->pack_held = g_pack.bytes;
    out->part_held = g_part.bytes;
    out->allocs = g_allocs;
    out->frees = g_frees;
}

int sk_bf16_own_e5_block(int n_rows, const float *y) { return n_rows > 0 && e5_block_ok((uint32_t)n_rows, y) ? 1 : 0; }

void sk_bf16_own_variant(int v, const void *w, size_t row_bytes, const float *x, float *y, int n_in, int n_rows, int n) {
    sk_enter("sk_bf16_own");
    if (v < 0 || v >= skbf::N_VARIANTS) die("sycl bf16: kernel %d of %d", v, skbf::N_VARIANTS);
    if (n_in <= 0 || n_in % 64 != 0 || n_rows < 8 || n <= 0) die("sycl bf16: %d inputs of %d values, %d rows (a multiple of 64 values and 8 rows or more are needed)", n, n_in, n_rows);
    if (reinterpret_cast<uintptr_t>(w) % 16 != 0 || row_bytes % 16 != 0 || reinterpret_cast<uintptr_t>(x) % 16 != 0) die("sycl bf16: weights or inputs are not 16-byte aligned");
    if (g_reserved) // allocated once, at the reserved sizes (a block of reservation 0 stays unallocated: a request for it dies below)
        for (Scratch *s : {&g_pack, &g_part})
            if (s->reserved > 0 && !s->p) {
                sk_queue().wait();
                s->alloc(s->reserved);
            }
    // E5 (9, 10) needs 16 rows and 8 inputs or more: below, E3 runs, and sk_bf16_own_last names 8
    const int run = (v == 9 || v == 10) && (n_rows < 16 || n < 8) ? 8 : v;
    sycl::queue &q = sk_queue();
    skbf::Args a = {};
    a.w = static_cast<const uint8_t *>(w);
    a.row_bytes = row_bytes;
    a.y = y;
    a.n_in = (uint32_t)n_in;
    a.n_rows = (uint32_t)n_rows;
    a.n = (uint32_t)n;
    const size_t pack_need = sk_bf16_own_pack_bytes(n_in, n), part_need = part_need_bytes(run, n_rows, n);
    if (g_reserved && pack_need > g_pack.reserved)
        die("sycl bf16: %d inputs of %d values need %zu bytes of packed inputs, above the %zu bytes reserved at the start (a caller that the reservation does not cover)", n, n_in, pack_need, g_pack.reserved);
    if (g_reserved && part_need > g_part.reserved)
        die("sycl bf16: %d inputs x %d rows in %u slices need %zu bytes of split-K partials, above the %zu bytes reserved at the start (a caller that the reservation does not cover)", n, n_rows,
            skbf::variant_parts(run), part_need, g_part.reserved);
    uint32_t *bp = static_cast<uint32_t *>(g_reserved ? g_pack.p : g_pack.grow(pack_need));
    if (part_need > 0) a.part = static_cast<float *>(g_reserved ? g_part.p : g_part.grow(part_need));
    // the launch guard on both blocks (KO-BF16-TUNE K0): a null or short block stops here with the guard's one line, before the pack and the product are launched
    sk_guard("bp", bp, pack_need);
    if (part_need > 0) sk_guard("part", a.part, part_need);
    if (run == 9 || run == 10) {
        // E5 does not pack: its inputs rounded to BF16, row-major, into the same block (n * n_in * 2 bytes, never more than the pack request of the same call)
        if ((size_t)n * (size_t)n_in * 2 > pack_need) die("sycl bf16: E5's %zu bytes of rounded inputs are above the pack request of %zu bytes", (size_t)n * (size_t)n_in * 2, pack_need);
        sk_bf16_round_into(x, n_in, n, reinterpret_cast<uint16_t *>(bp));
        a.bp = bp;
        skbf::run_variant<Ops, BIG>(q, run == 9 && !e5_block_ok((uint32_t)n_rows, y) ? 10 : run, a); // 9: the block store only where the host rule allows it
    } else {
        sk_bf16_pack_into(x, n_in, n, bp);
        a.bp = bp;
        skbf::run_variant<Ops, BIG>(q, run, a);
    }
    g_last = run;
}

int sk_bf16_own_last(void) { return g_last; }

void sk_bf16_own_reset(void) {
    sk_queue().wait();
    for (Scratch *s : {&g_pack, &g_part}) {
        s->release();
        s->reserved = 0;
    }
    g_reserved = false;
    g_last = -1;
}

} // extern "C"
