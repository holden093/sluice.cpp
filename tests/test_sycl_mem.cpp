// Y0: the SYCL memory layer. Fixed regions imported once, the expert cache as pieces (locked anonymous
// mappings imported into Level Zero) allocated lazily and released only at the flush. Needs a Level Zero GPU (skips with 77 without).
// Usage: test_sycl_mem [model.gguf]. Real expert spans come from the model when given, else from
// the synthetic file the cache tests use.
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern "C" {
#include "expert_cache.h"
#include "gguf.h"
#include "model.h"
#include "util.h"
}
#include "sycl/gpu_sycl_test.h"
#include "sycl/sycl_dev.hpp"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"

enum { N_LAYERS = 16, N_EXPERTS = 32, GATE = 300000, UP = 300000, DOWN = 300000 };
static const size_t MiB = (size_t)1 << 20;

static uint8_t byte_at(uint64_t off) { return (uint8_t)(off * 2654435761u >> 13); }
static expert_layer_spec specs[N_LAYERS];

static void expect(bool ok, const char *what) {
    if (!ok) { printf("FAIL: %s\n", what); fflush(stdout); exit(1); }
}

static double vmlck_mib() {
    FILE *f = fopen("/proc/self/status", "r");
    char l[256];
    long kb = -1;
    while (f && fgets(l, sizeof l, f)) if (sscanf(l, "VmLck: %ld kB", &kb) == 1) break;
    if (f) fclose(f);
    return (double)kb / 1024.0;
}
static double avail_mib() {
    FILE *f = fopen("/proc/meminfo", "r");
    char l[256];
    long kb = -1;
    while (f && fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %ld kB", &kb) == 1) break;
    if (f) fclose(f);
    return (double)kb / 1024.0;
}
// Informational process-memory report (round 6 probe, printed only): MemAvailable is system-wide and drifts, so it
// decides nothing in ctest. Prints VmRSS, the Rss that /proc/self/smaps shows over the given piece addresses, and the
// drm-* lines of /proc/self/fdinfo for every render-node fd.
static void mem_report(const char *tag, const std::vector<uint8_t *> &pieces, size_t piece_bytes) {
    long vmrss = -1;
    {
        FILE *f = fopen("/proc/self/status", "r");
        char l[256];
        while (f && fgets(l, sizeof l, f)) if (sscanf(l, "VmRSS: %ld kB", &vmrss) == 1) break;
        if (f) fclose(f);
    }
    long smaps_rss = 0;
    {
        FILE *f = fopen("/proc/self/smaps", "r");
        char l[512];
        bool in = false;
        while (f && fgets(l, sizeof l, f)) {
            unsigned long lo, hi;
            if (sscanf(l, "%lx-%lx ", &lo, &hi) == 2 && strchr(l, '-') && l[0] != 'R') {
                in = false;
                for (uint8_t *q : pieces) if ((unsigned long)q >= lo && (unsigned long)q < hi) in = true;
                (void)piece_bytes;
            } else if (in) {
                long kb;
                if (sscanf(l, "Rss: %ld kB", &kb) == 1) smaps_rss += kb;
            }
        }
        if (f) fclose(f);
    }
    printf("MEM %-28s MemAvail %8.1f MiB | VmRSS %7.1f MiB | smaps Rss over %zu piece mappings %.1f MiB\n", tag, avail_mib(), (double)vmrss / 1024.0, pieces.size(), (double)smaps_rss / 1024.0);
    for (int fd = 3; fd < 64; fd++) {
        char lnk[64], tgt[256];
        snprintf(lnk, sizeof lnk, "/proc/self/fd/%d", fd);
        ssize_t n = readlink(lnk, tgt, sizeof tgt - 1);
        if (n <= 0) continue;
        tgt[n] = 0;
        if (strncmp(tgt, "/dev/dri/", 9) != 0) continue;
        snprintf(lnk, sizeof lnk, "/proc/self/fdinfo/%d", fd);
        FILE *f = fopen(lnk, "r");
        char l[256];
        while (f && fgets(l, sizeof l, f)) if (!strncmp(l, "drm-", 4) && (strstr(l, "total") || strstr(l, "resident") || strstr(l, "shared"))) printf("MEM   fd %d %s: %s", fd, tgt, l);
        if (f) fclose(f);
    }
    fflush(stdout);
}
static std::vector<uint8_t *> live_pieces(const expert_cache *c) {
    std::vector<uint8_t *> v;
    for (int i = 0; i < 4096; i++) { uint8_t *q = ec_piece_ptr(c, i); if (q) v.push_back(q); else if (i > 200) break; }
    return v;
}

static void check_bytes(const uint8_t *p, uint64_t off, size_t n, size_t step) {
    for (size_t i = 0; i < n; i += step)
        if (p[i] != byte_at(off + i)) { printf("FAIL: wrong byte at file offset %llu\n", (unsigned long long)(off + i)); exit(1); }
}
static void check_expert(const expert_ptrs &e, int layer, int id) {
    check_bytes(e.gate, specs[layer].gate_off + (uint64_t)id * GATE, GATE, 97);
    check_bytes(e.up, specs[layer].up_off + (uint64_t)id * UP, UP, 97);
    check_bytes(e.down, specs[layer].down_off + (uint64_t)id * DOWN, DOWN, 97);
    if (id % 7 == 0) { // a full check of some experts
        check_bytes(e.gate, specs[layer].gate_off + (uint64_t)id * GATE, GATE, 1);
        check_bytes(e.down, specs[layer].down_off + (uint64_t)id * DOWN, DOWN, 1);
    }
}
static void request(expert_cache *c, int layer, const std::vector<int> &ids) {
    std::vector<expert_ptrs> out(ids.size());
    ec_acquire(c, layer, ids.data(), (int)ids.size(), 0, out.data());
    for (size_t i = 0; i < ids.size(); i++) check_expert(out[i], layer, ids[i]);
    ec_release(c);
}
static std::vector<int> all_ids() { std::vector<int> v; for (int e = 0; e < N_EXPERTS; e++) v.push_back(e); return v; }
static std::vector<int> perm_ids(int seed) { std::vector<int> v; for (int e = 0; e < N_EXPERTS; e++) v.push_back((e * 5 + seed) % N_EXPERTS); return v; }
static void kernel_guard(sycl::queue &q, const char *what) {
    try { q.wait_and_throw(); } catch (const sycl::exception &e) { printf("FAIL: %s: %s\n", what, e.what()); exit(1); }
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (!sy_available()) { printf("no Level Zero GPU (%s): skipped (ctest gpu_present fails on a machine that should have the GPU; SLUICE_TEST_ALLOW_NO_GPU=1 accepts none)\n", sy_error()); return 77; }
    sycl::queue &q = sy_queue();
    printf("device %s\n", sy_device_name());

    const bool bg_child = (argc == 2 && !strcmp(argv[1], "--bg-unpace"));
    const bool has_model = (argc > 1 && !bg_child);
    // The synthetic model file, as in tests/test_expert_cache.c but bigger so the cache spans several pieces.
    char path[4096];
    snprintf(path, sizeof path, "%s.%d.tmp", argv[0], (int)getpid()); // gpu_present runs this program too, possibly at the same time
    uint64_t off = 1234;
    for (int l = 0; l < N_LAYERS; l++) {
        specs[l].gate_off = off; specs[l].gate_bytes = GATE; off += (uint64_t)GATE * N_EXPERTS + 17;
        specs[l].up_off = off; specs[l].up_bytes = UP; off += (uint64_t)UP * N_EXPERTS + 33;
        specs[l].down_off = off; specs[l].down_bytes = DOWN; off += (uint64_t)DOWN * N_EXPERTS + 5;
    }
    const size_t fsize = (size_t)off + 8192;
    {
        FILE *f = fopen(path, "wb");
        if (!f) die_errno("write %s", path);
        std::vector<uint8_t> blk(MiB);
        for (size_t o = 0; o < fsize; o += MiB) {
            const size_t n = fsize - o < MiB ? fsize - o : MiB;
            for (size_t i = 0; i < n; i++) blk[i] = byte_at(o + i);
            if (fwrite(blk.data(), 1, n, f) != n) die_errno("write %s", path);
        }
        fclose(f);
    }
    pool *p = pool_create(2);

    if (bg_child) {
        const size_t sl = 3 * (303104 + 4096);
        expect(ec_use_shared_pieces(1, 4 * sl) == 1, "bg-unpace ec_use_shared_pieces");
        expert_cache *d = ec_create(p, path, sl * 2 * N_EXPERTS, N_LAYERS, N_EXPERTS, specs); // 16 pieces
        expect(ec_start_small(d, 4) == 1, "bg-unpace ec_start_small");
        const double t0 = now_sec();
        ec_regrow_begin(d, 0);
        ec_regrow_wait(d);
        const double ms = (now_sec() - t0) * 1000.0;
        const expert_pieces pc = ec_pieces(d);
        printf("C7 bg-unpace: %d live pieces in %.1f ms (SLUICE_TEST_BG_PACE_MS=500)\n", pc.live, ms);
        expect(pc.live == 16 && pc.allocated == 16, "bg-unpace allocated all 16 pieces");
        expect(ms < 2500.0, "ec_regrow_wait did not unpace sleeping allocator threads");
        ec_destroy(d);
        ec_use_shared_pieces(0, 0);
        pool_destroy(p);
        unlink(path);
        return 0;
    }

    // A: the allocator returns what was asked for and a kernel can write its last byte.
    {
        const size_t n = 64 * MiB;
        uint8_t *a = (uint8_t *)sy_alloc_shared(n);
        expect(a != nullptr, "sy_alloc_shared returned NULL");
        expect(sy_usable_bytes(a) >= n, "the allocation is smaller than asked");
        memset(a, 1, n);
        q.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) { a[n - 1] = 9; }).wait();
        kernel_guard(q, "last byte write");
        expect(a[n - 1] == 9 && a[n - 2] == 1, "kernel write to the last byte of an allocation");
        sy_free(a);
        printf("A allocator: ok\n");
    }

    // B: a fixed region (map_locked memory) imported once: same pointer, O_DIRECT reads of real spans equal the
    // file, a kernel reads CPU data and the CPU reads kernel data.
    const size_t RB = 256 * MiB;
    uint8_t *region = (uint8_t *)map_shared(RB);
    {
        const char *src = has_model ? argv[1] : path;
        int fd = open(src, O_RDONLY | O_DIRECT), bfd = open(src, O_RDONLY);
        expect(fd >= 0 && bfd >= 0, "open the span source");
        const off_t fsz = lseek(bfd, 0, SEEK_END);
        const size_t span = 2 * MiB, nsp = 64;
        const off_t base = has_model ? (off_t)(1024 * MiB) : 0;
        const size_t stride = (((size_t)fsz - (size_t)base - span) / nsp) & ~(size_t)4095;
        uint8_t *ref = (uint8_t *)aligned_alloc(4096, span);
        for (size_t i = 0; i < nsp; i++) {
            const off_t o = base + (off_t)(i * stride);
            expect(pread(fd, region + i * span, span, o) == (ssize_t)span, "O_DIRECT pread into the imported region");
            expect(pread(bfd, ref, span, o) == (ssize_t)span, "buffered pread");
            expect(memcmp(ref, region + i * span, span) == 0, "O_DIRECT span differs from the file");
        }
        std::vector<unsigned long long> sums(nsp, 0);
        unsigned long long *dsum = sycl::malloc_host<unsigned long long>(nsp, q);
        q.parallel_for(sycl::range<1>(nsp), [=](sycl::id<1> i) {
            unsigned long long s = 0;
            for (size_t k = 0; k < span; k++) s += region[i[0] * span + k];
            dsum[i[0]] = s;
        }).wait();
        kernel_guard(q, "kernel read of the imported region");
        for (size_t i = 0; i < nsp; i++) {
            unsigned long long s = 0;
            for (size_t k = 0; k < span; k++) s += region[i * span + k];
            expect(s == dsum[i], "kernel sum over the imported region differs from the CPU's");
        }
        const size_t wo = RB - 4096;
        q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> i) { region[wo + i[0]] = (uint8_t)(i[0] * 7 + 3); }).wait();
        kernel_guard(q, "kernel write to the imported region");
        for (size_t i = 0; i < 4096; i++) expect(region[wo + i] == (uint8_t)(i * 7 + 3), "CPU read of kernel-written data in the imported region");
        sycl::free(dsum, q);
        free(ref);
        close(fd);
        close(bfd);
        printf("B fixed region: ok\n");
    }

    // B2 (E5.1): the live import bytes follow imports and releases, against sizes the test records itself
    {
        const size_t b0 = sy_live_import_bytes(), n0 = sy_live_imports();
        const size_t sz[3] = {8 * MiB, 16 * MiB + 4096, 24 * MiB};
        void *r[3];
        size_t sum = 0;
        for (int i = 0; i < 3; i++) { r[i] = map_shared(sz[i]); sum += sz[i]; }
        expect(sy_live_import_bytes() == b0 + sum && sy_live_imports() == n0 + 3, "live import bytes after three imports are the sizes imported");
        unmap_shared(r[1], sz[1]);
        expect(sy_live_import_bytes() == b0 + sum - sz[1] && sy_live_imports() == n0 + 2, "a release subtracts the region's bytes");
        unmap_shared(r[0], sz[0]);
        unmap_shared(r[2], sz[2]);
        expect(sy_live_import_bytes() == b0 && sy_live_imports() == n0, "all released: back to the bytes before");
        printf("B2 live import bytes: ok\n");
    }

    // B3: sy_import_region always chunks in 64 MiB pieces, counts as 1 live region, and sy_usable_bytes spans chunks
    {
        const size_t MB192 = 192 * MiB;
        uint8_t *mc = (uint8_t *)map_locked(MB192);
        expect(sy_import_region(nullptr, 4096) == 0, "sy_import_region rejects NULL");
        expect(sy_import_region(mc, 0) == 0, "sy_import_region rejects zero bytes");
        const size_t imp0 = sy_live_imports(), bytes0 = sy_live_import_bytes(), frees0 = sy_free_calls();
        const size_t nch = sy_import_region(mc, MB192);
        expect(nch == 3, "192 MiB sy_import_region returns 3 chunks of 64 MiB");
        expect(sy_live_imports() == imp0 + 1, "multi-chunk import counts as 1 live region");
        expect(sy_live_import_bytes() == bytes0 + MB192, "multi-chunk import adds exact region bytes");
        expect(sy_usable_bytes(mc) == MB192, "sy_usable_bytes at base of 192 MiB multi-chunk region");
        expect(sy_usable_bytes(mc + 100 * MiB) == MB192 - 100 * MiB, "sy_usable_bytes inside second chunk of 192 MiB region");
        // Verify GPU reads/writes across both 64 MiB chunk boundaries
        const size_t b1 = 64 * MiB - 2048, b2 = 128 * MiB - 2048;
        memset(mc + b1, 0x11, 4096);
        memset(mc + b2, 0x22, 4096);
        q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> i) {
            mc[b1 + i[0]] = (uint8_t)(mc[b1 + i[0]] + (i[0] & 0xff));
            mc[b2 + i[0]] = (uint8_t)(mc[b2 + i[0]] + ((i[0] * 3) & 0xff));
        }).wait();
        kernel_guard(q, "kernel read/write across 64 MiB chunk boundaries");
        for (size_t i = 0; i < 4096; i++) {
            expect(mc[b1 + i] == (uint8_t)(0x11 + (i & 0xff)), "first 64 MiB boundary readback");
            expect(mc[b2 + i] == (uint8_t)(0x22 + ((i * 3) & 0xff)), "second 64 MiB boundary readback");
        }
        unmap_shared(mc, MB192);
        expect(sy_live_imports() == imp0 && sy_live_import_bytes() == bytes0, "multi-chunk release restores live counts");
        expect(sy_free_calls() == frees0 + 1, "multi-chunk release counts as 1 free call");
        expect(sy_usable_bytes(mc) == 0 && sy_usable_bytes(mc + 64 * MiB) == 0, "sy_usable_bytes is 0 after unmap_shared");
        printf("B3 chunked sy_import_region (3x64 MiB): ok\n");
    }

    // C: the cache as pieces.
    expect(ec_use_shared_pieces(1, 0) == 1, "ec_use_shared_pieces");
    const size_t slot = 3 * (303104 + 4096);
    expert_cache *c = ec_create(p, path, slot * N_LAYERS * N_EXPERTS, N_LAYERS, N_EXPERTS, specs);
    expert_pieces pc = ec_pieces(c);
    expect(pc.shared && pc.slots_per_piece == (int)((64 * MiB) / slot) && pc.piece_bytes == (size_t)pc.slots_per_piece * slot, "piece layout");
    const int spp = pc.slots_per_piece;
    expect(pc.live == 0 && ec_stats(c).slots == N_LAYERS * N_EXPERTS, "nothing allocated before the first slot is used");
    printf("C pieces of %zu bytes, %d slots each\n", pc.piece_bytes, spp);

    // C1: growth. N slots used allocate ceil(N / spp) pieces; each live piece resolves in the runtime with at least
    // piece_bytes. Deterministic checks decide; the memory report is informational.
    mem_report("before growth", live_pieces(c), pc.piece_bytes);
    const double lck0 = vmlck_mib();
    const double pb_mib = (double)pc.piece_bytes / MiB;
    printf("C1 VmLck %.1f MiB at the start (the pieces are locked anonymous memory: VmLck grows by whole pieces)\n", lck0);
    for (int l = 0; l < 5; l++) request(c, l, all_ids());
    pc = ec_pieces(c);
    const int used = 5 * N_EXPERTS, want = (used + spp - 1) / spp;
    printf("C1 %d slots used, %d pieces live\n", used, pc.live);
    mem_report("after 5 layers (C1)", live_pieces(c), pc.piece_bytes);
    expect(pc.live == want && pc.allocated == (uint64_t)want, "pieces allocated for the slots used");
    for (int i = 0; i < want; i++) expect(sy_usable_bytes(ec_piece_ptr(c, i)) >= pc.piece_bytes, "a live piece does not resolve with piece_bytes in the runtime");
    expect(ec_piece_ptr(c, want) == nullptr, "a piece beyond the slots used is allocated");
    {
        const double grew = vmlck_mib() - lck0;
        printf("C1 VmLck grew %.1f MiB for %d pieces of %.1f MiB\n", grew, want, pb_mib);
        expect(grew >= want * pb_mib - 1 && grew <= want * pb_mib + 1, "VmLck does not track the pieces allocated: they are not locked");
    }
    for (int l = 5; l < N_LAYERS; l++) request(c, l, all_ids());
    pc = ec_pieces(c);
    expect(pc.live == (N_LAYERS * N_EXPERTS + spp - 1) / spp && ec_check(c) == 0, "full cache");
    const int full_pieces = pc.live;
    for (int i = 0; i < full_pieces; i++) expect(sy_usable_bytes(ec_piece_ptr(c, i)) >= pc.piece_bytes, "a live piece does not resolve with piece_bytes in the runtime");
    mem_report("full cache", live_pieces(c), pc.piece_bytes);
    const double lck_full = vmlck_mib();
    expect(lck_full - lck0 >= full_pieces * pb_mib - 1 && lck_full - lck0 <= full_pieces * pb_mib + 1, "VmLck does not track the full cache");

    const size_t frees_before_shrink = sy_free_calls();
    // C2: deferral. A shrink empties pieces but frees none; the flush frees them, after which their addresses no longer resolve.
    ec_set_slots(c, 64);
    pc = ec_pieces(c);
    const int keep = (64 + spp - 1) / spp;
    printf("C2 after the shrink: %d live, %d pending, %llu freed\n", pc.live, pc.pending, (unsigned long long)pc.freed);
    expect(pc.live == full_pieces && pc.pending == full_pieces - keep && pc.freed == 0, "a shrink must not free pieces");
    expect(ec_check(c) == 0, "tables after the shrink");
    expect(sy_free_calls() == frees_before_shrink, "the shrink called sy_free");
    expect(ec_pending_unfreed(c) == pc.pending, "a pending piece was already freed by the shrink"); // the runtime still knows them
    std::vector<uint8_t *> pend_addr;
    for (int i = keep; i < full_pieces; i++) pend_addr.push_back(ec_piece_ptr(c, i));
    for (uint8_t *pa : pend_addr) expect(pa != nullptr, "a pending piece has no address");
    mem_report("after the shrink (C2)", live_pieces(c), pc.piece_bytes);
    ec_flush_frees(c);
    pc = ec_pieces(c);
    expect(sy_free_calls() == frees_before_shrink + (size_t)(full_pieces - keep), "the flush did not free exactly the pending pieces");
    printf("C2 after the flush: %d live, %d pending, %llu freed\n", pc.live, pc.pending, (unsigned long long)pc.freed);
    expect(pc.live == keep && pc.pending == 0 && pc.freed == (uint64_t)(full_pieces - keep), "the flush frees the pending pieces");
    // The pieces are sluice's own mappings now, so a free leaves the process at once: the freed addresses stop resolving
    // in the runtime and VmLck falls by the freed pieces (round 7's malloc_shared pieces came back about 11 s later).
    for (uint8_t *pa : pend_addr) expect(sy_usable_bytes(pa) == 0, "a freed piece still resolves in the runtime (leaked)");
    expect(vmlck_mib() <= lck_full - (full_pieces - keep) * pb_mib + 1, "VmLck did not fall by the freed pieces: they were not unmapped");
    mem_report("after the flush (C2)", live_pieces(c), pc.piece_bytes);
    expect(ec_check(c) == 0, "tables after the flush");
    mem_report("after the flush (C2)", live_pieces(c), pc.piece_bytes);

    // C3: reuse. Grow again (new pieces, likely at the freed addresses), fill with other experts: every lookup is the new data.
    ec_set_slots(c, N_LAYERS * N_EXPERTS);
    for (int l = N_LAYERS - 1; l >= 0; l--) request(c, l, perm_ids(l));
    pc = ec_pieces(c);
    expect(pc.live == full_pieces && ec_check(c) == 0, "regrown cache");
    for (int l = 0; l < N_LAYERS; l++) request(c, l, perm_ids(l + 3)); // all hits or reloads, always checked against the file
    expect(ec_check(c) == 0, "tables after reuse");
    // a pending piece taken back by a grow before the flush: no allocation
    const uint64_t alloc0 = pc.allocated;
    ec_set_slots(c, 64);
    expect(ec_pieces(c).pending == full_pieces - keep, "pending before the grow");
    ec_set_slots(c, N_LAYERS * N_EXPERTS);
    for (int l = 0; l < N_LAYERS; l++) request(c, l, perm_ids(l + 11));
    pc = ec_pieces(c);
    expect(pc.pending == 0 && pc.allocated == alloc0 && pc.live == full_pieces, "a pending piece is taken back instead of allocating");
    expect(ec_check(c) == 0, "tables after taking pieces back");
    // shrink, flush, grow with different experts, several rounds
    for (int round = 0; round < 3; round++) {
        ec_set_slots(c, 96);
        ec_flush_frees(c);
        expect(ec_check(c) == 0, "tables after the shrink and flush");
        ec_set_slots(c, N_LAYERS * N_EXPERTS);
        for (int l = 0; l < N_LAYERS; l++) request(c, (l + round) % N_LAYERS, perm_ids(round * 13 + l));
        expect(ec_check(c) == 0, "tables after the regrow");
    }
    printf("C3 reuse: ok\n");

    // C4 (Y4 round 2): a load needing several new pieces gets them from the allocator threads in parallel (reserve_fresh), not one after
    // the other from the thread that takes the slots. Pieces of 4 slots: one layer of 32 experts needs 8 fresh pieces, and the
    // helpers make all of them (~28 ms each in sluice). Exactly the pieces the slots touch are allocated.
    {
        expect(ec_use_shared_pieces(1, 4 * slot) == 1, "ec_use_shared_pieces with small pieces");
        expert_cache *d = ec_create(p, path, slot * N_LAYERS * N_EXPERTS, N_LAYERS, N_EXPERTS, specs);
        expect(ec_pieces(d).slots_per_piece == 4, "small pieces of 4 slots");
        request(d, 0, all_ids());
        const expert_pieces q1 = ec_pieces(d);
        printf("C4 a layer of %d experts in pieces of 4: %d live, %llu allocated, %llu by the allocator threads\n", N_EXPERTS, q1.live, (unsigned long long)q1.allocated,
               (unsigned long long)q1.allocated_by_helpers);
        expect(q1.live == N_EXPERTS / 4 && q1.allocated == (uint64_t)(N_EXPERTS / 4), "exactly the pieces the slots touch are allocated");
        expect(q1.allocated_by_helpers == q1.allocated, "pieces of the load were allocated by the taker, one after the other, not by the allocator threads");
        expect(ec_check(d) == 0, "tables after a parallel allocation");
        // the same for a prefetch (the cold prompt's path): the next layer's 32 experts take 8 more pieces
        ec_prefetch(d, 1, all_ids().data(), N_EXPERTS);
        const expert_pieces q2 = ec_pieces(d);
        printf("C4 after a prefetch of the next layer: %d live, %llu allocated, %llu by the allocator threads\n", q2.live, (unsigned long long)q2.allocated, (unsigned long long)q2.allocated_by_helpers);
        expect(q2.live == N_EXPERTS / 2 && q2.allocated == (uint64_t)(N_EXPERTS / 2), "exactly the pieces the prefetch's slots touch are allocated");
        expect(q2.allocated_by_helpers == q2.allocated, "pieces of the prefetch were allocated by the thread that took the slots, not by the allocator threads");
        expect(ec_check(d) == 0, "tables after a parallel allocation in a prefetch");
        ec_destroy(d);
        expect(ec_use_shared_pieces(1, 0) == 1, "ec_use_shared_pieces back to the default piece size");
    }

    // C5 (review-4 low 1): prefetch records and free slots in the pieces a shrink empties. After the shrink and
    // after the flush the tables are clean, and every slot handed out when the cache is refilled with other experts
    // lies in a live, non-pending piece and holds the file's data.
    for (int variant = 0; variant < 2; variant++) {
        expert_cache *d = ec_create(p, path, slot * N_LAYERS * N_EXPERTS, N_LAYERS, N_EXPERTS, specs);
        const int dspp = ec_pieces(d).slots_per_piece;
        for (int l = 0; l < 4; l++) request(d, l, all_ids()); // slots 0..127: pieces 0 and 1
        ec_prefetch(d, 4, all_ids().data(), N_EXPERTS);       // slots 128..159: pieces 1 and 2, recorded in pf_slot
        if (variant == 1) {                                   // an acquire keeps two and frees the other 30: free slots in pieces 1, 2
            std::vector<int> two = {3, 9};
            request(d, 4, two);
            expect(ec_stats(d).slots_used == 130, "free slots left by the dropped prefetch");
        }
        expect(ec_check(d) == 0, "tables before the shrink");
        ec_set_slots(d, 64);
        expect(ec_pieces(d).pending == 2 && 64 <= dspp, "pieces 1 and 2 are pending");
        expect(ec_check(d) == 0, variant ? "free list after a shrink with free slots in emptied pieces" : "prefetch records after a shrink over prefetched slots");
        ec_flush_frees(d);
        expect(ec_check(d) == 0 && ec_pieces(d).live == 1, "tables after the flush");
        ec_set_slots(d, N_LAYERS * N_EXPERTS);
        for (int l = 0; l < N_LAYERS; l++) {
            std::vector<int> ids = perm_ids(l + 20 + variant);
            std::vector<expert_ptrs> out(ids.size());
            ec_acquire(d, l, ids.data(), (int)ids.size(), 0, out.data());
            for (size_t i = 0; i < ids.size(); i++) {
                expect(ec_piece_contains(d, out[i].gate) && ec_piece_contains(d, out[i].up) && ec_piece_contains(d, out[i].down), "an acquired expert lies outside a live piece");
                check_expert(out[i], l, ids[i]);
            }
            ec_release(d);
        }
        expect(ec_check(d) == 0, "tables after the refill");
        ec_destroy(d);
    }
    printf("C5 prefetch records and free slots in emptied pieces: ok\n");

    // C6 (Y5a): the prefetch does not block, against the piece cache. Pieces of 4 slots, so a layer of 32 experts lies in 8 pieces. Every
    // consumer waits for the reads it needs: acquire (batch and single token), prefetch, set_slots, flush_frees (a piece is never freed while
    // a reader writes into it) and destroy; two layers ahead; the tables stay consistent. Each case 20 times.
    {
        expect(ec_use_shared_pieces(1, 4 * slot) == 1, "ec_use_shared_pieces with small pieces (C6)");
        const size_t cap = slot * N_LAYERS * N_EXPERTS;
        for (int rep = 0; rep < 20; rep++) {
            std::vector<expert_ptrs> out(N_EXPERTS);
            // (a) acquire right after a prefetch
            expert_cache *d = ec_create(p, path, cap, N_LAYERS, N_EXPERTS, specs);
            ec_prefetch(d, 1, all_ids().data(), N_EXPERTS);
            expect(ec_stats(d).prefetch_seconds == 0.0, "C6a: ec_prefetch returned after accounting its run");
            ec_acquire(d, 1, all_ids().data(), N_EXPERTS, 1, out.data());
            for (int e = 0; e < N_EXPERTS; e++) check_expert(out[e], 1, e);
            ec_release(d);
            expect(ec_stats(d).prefetch_seconds > 0.0 && ec_stats(d).misses == 0, "C6a: the acquire waited for the run");
            // (b) a shrink right after a prefetch empties the pieces above the kept ones; no reader may still write there
            ec_prefetch(d, 2, all_ids().data(), N_EXPERTS);
            ec_set_slots(d, N_EXPERTS);
            expect(ec_check(d) == 0, "C6b: tables after the shrink");
            // (c) the flush right after: the pending pieces are freed with no read in flight
            ec_prefetch(d, 3, all_ids().data(), N_EXPERTS);
            ec_set_slots(d, N_EXPERTS);
            ec_flush_frees(d);
            expect(ec_check(d) == 0 && ec_pending_unfreed(d) == 0, "C6c: tables after shrink and flush");
            request(d, 5, perm_ids(rep));
            // (d) two prefetches back to back, then the second layer
            ec_set_slots(d, N_LAYERS * N_EXPERTS);
            ec_prefetch(d, 6, all_ids().data(), N_EXPERTS);
            ec_prefetch(d, 7, all_ids().data(), N_EXPERTS);
            ec_acquire(d, 7, all_ids().data(), N_EXPERTS, 1, out.data());
            for (int e = 0; e < N_EXPERTS; e++) check_expert(out[e], 7, e);
            ec_release(d);
            // (e) a single-token acquire right after a prefetch of its layer, then two layers ahead in order
            ec_prefetch(d, 8, all_ids().data(), N_EXPERTS);
            std::vector<int> one = {rep % N_EXPERTS};
            request(d, 8, one);
            ec_prefetch_ahead(d, 9, all_ids().data(), N_EXPERTS);
            ec_prefetch_ahead(d, 10, all_ids().data(), N_EXPERTS);
            for (int l = 9; l <= 10; l++) {
                ec_acquire(d, l, all_ids().data(), N_EXPERTS, 1, out.data());
                for (int e = 0; e < N_EXPERTS; e++) check_expert(out[e], l, e);
                ec_release(d);
            }
            expect(ec_check(d) == 0, "C6e: tables");
            // (f) destroy right after a prefetch
            ec_prefetch(d, 11, all_ids().data(), N_EXPERTS);
            ec_destroy(d);
        }
        printf("C6 non-blocking prefetch against the piece cache: ok\n");
        expect(ec_use_shared_pieces(1, 0) == 1, "ec_use_shared_pieces back to the default piece size (C6)");
    }

    // C4: a kernel over cache slots and a fixed region in one dispatch.
    {
        ec_set_slots(c, N_LAYERS * N_EXPERTS);
        std::vector<expert_ptrs> out(N_EXPERTS);
        std::vector<int> ids = all_ids();
        ec_acquire(c, 7, ids.data(), N_EXPERTS, 0, out.data());
        struct Ptrs { const uint8_t *g[N_EXPERTS]; } pt;
        for (int i = 0; i < N_EXPERTS; i++) pt.g[i] = out[i].gate;
        unsigned long long *dsum = sycl::malloc_host<unsigned long long>(N_EXPERTS + 8, q);
        const uint8_t *reg = region;
        q.parallel_for(sycl::range<1>(N_EXPERTS + 8), [=](sycl::id<1> i) {
            unsigned long long s = 0;
            if (i[0] < N_EXPERTS) { for (size_t k = 0; k < GATE; k++) s += pt.g[i[0]][k]; }
            else { const size_t r = i[0] - N_EXPERTS; for (size_t k = 0; k < MiB; k++) s += reg[r * MiB + k]; }
            dsum[i[0]] = s;
        }).wait();
        kernel_guard(q, "kernel over cache slots and a fixed region");
        for (int i = 0; i < N_EXPERTS; i++) {
            unsigned long long s = 0;
            for (size_t k = 0; k < GATE; k++) s += out[i].gate[k];
            expect(s == dsum[i], "kernel sum over a cache slot differs from the CPU's");
        }
        for (int r = 0; r < 8; r++) {
            unsigned long long s = 0;
            for (size_t k = 0; k < MiB; k++) s += region[(size_t)r * MiB + k];
            expect(s == dsum[N_EXPERTS + r], "kernel sum over the fixed region differs from the CPU's");
        }
        ec_release(c);
        sycl::free(dsum, q);
        printf("C4 one dispatch over cache slots and a fixed region: ok\n");
    }

    // C7: allocator threads run at lowered nice without changing main thread priority, and ec_regrow_wait() unpaces immediately.
    {
        const int nice0 = getpriority(PRIO_PROCESS, 0);
        expect(ec_use_shared_pieces(1, 4 * slot) == 1, "C7 ec_use_shared_pieces");
        expert_cache *d = ec_create(p, path, slot * 2 * N_EXPERTS, N_LAYERS, N_EXPERTS, specs);
        const int nice1 = getpriority(PRIO_PROCESS, 0);
        expect(nice1 == nice0, "allocator thread priority change must not alter main thread nice");
        ec_destroy(d);
        expect(ec_use_shared_pieces(1, 0) == 1, "C7 ec_use_shared_pieces back to default");
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) {
            setenv("SLUICE_TEST_BG_PACE_MS", "500", 1);
            setenv("SLUICE_TEST_BG_CONC", "1", 1);
            execl("/proc/self/exe", argv[0], "--bg-unpace", (char *)NULL);
            _exit(127);
        }
        int st = 0;
        expect(pid > 0 && waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0, "C7 bg-unpace child");
        printf("C7 allocator priority (main nice %d unchanged) and unpace: ok\n", nice1);
    }

    expect(sy_usable_bytes(region) == RB && sy_usable_bytes(region + 100 * MiB) == RB - 100 * MiB, "256 MiB map_shared sy_usable_bytes spans chunks");
    ec_destroy(c);
    unmap_shared(region, RB);
    expect(sy_usable_bytes(region) == 0 && sy_usable_bytes(region + 64 * MiB) == 0, "256 MiB map_shared sy_usable_bytes is 0 after unmap_shared");

    if (has_model) {
        // M1 (review-4 low 2): a model with the MTP head imports its fixed regions, and freeing it releases them all.
        {
            gguf *g = gguf_open(argv[1]);
            const size_t before = sy_live_imports();
            model_params mp = {.n_ctx = 64, .n_ubatch = 16, .expert_cache_bytes = (size_t)1024 << 20, .n_threads = 8, .mtp = 1, .draft_max = 0, .draft_model = nullptr, .gpu = 0, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
            model *m = model_load(argv[1], g, &mp);
            const size_t during = sy_live_imports();
            model_free(m);
            printf("M1 live imports: before %zu, with the model %zu, after %zu\n", before, during, sy_live_imports());
            expect(during > before + 3, "the model imported its regions (res, KV, MTP tensors)");
            expect(sy_live_imports() == before, "model_free left imported regions behind");
        }
        // M2 (review-4 medium): deferral through the real path. A tick inside model_decode_rows shrinks the cache budget;
        // the pieces it empties stay pending at every later tick, and are freed when model_decode_rows returns.
        {
            struct TickCtx {
                model *m;
                size_t budget;
                int calls, shrunk;
                int pending_at_shrink;
                uint64_t freed_at_shrink;
                int bad_ticks;
                int ticks_after;
                size_t live_bytes_before, live_bytes_last;
                double vmlck_last;
                int bad_byte_ticks;
            } tc = {};
            gguf *g = gguf_open(argv[1]);
            const double lck_load0 = vmlck_mib();
            model_params mp = {.n_ctx = 64, .n_ubatch = 16, .expert_cache_bytes = (size_t)2048 << 20, .n_threads = 8, .mtp = 0, .draft_max = 0, .draft_model = nullptr, .gpu = 0, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
            model *m = model_load(argv[1], g, &mp);
            tc.m = m;
            const double lck1 = vmlck_mib();
            size_t lo, hi;
            model_cache_limits(m, &lo, &hi);
            tc.budget = lo;
            int toks[16];
            for (int i = 0; i < 16; i++) toks[i] = 1000 + 37 * i;
            model_decode_rows(m, toks, 16, 1, 0);
            expert_pieces p0 = model_cache_pieces(m);
            printf("M2 after the first decode: %d live pieces, %d pending, %llu freed\n", p0.live, p0.pending, (unsigned long long)p0.freed);
            expect(p0.shared && p0.pending == 0 && p0.live > 20, "the first decode filled the cache with pieces");
            size_t live0 = 0;
            uint64_t freed0 = 0;
            model_cache_piece_bytes(m, &live0, &freed0);
            printf("M2 piece bytes after the first decode: live %.1f MiB (%d pieces), freed %llu\n", (double)live0 / MiB, p0.live, (unsigned long long)freed0);
            // every piece is 62..64 MiB (floor(64 MiB / slot) whole slots), so the bytes follow the count
            expect(live0 >= (size_t)p0.live * 62 * MiB && live0 <= (size_t)p0.live * 64 * MiB && freed0 == 0, "model_cache_piece_bytes does not match the live pieces");
            tc.live_bytes_before = live0;
            // The pieces are locked anonymous memory (round 8): process VmLck grows by at least the live piece bytes, they
            // are in RSS (so nothing is added to the governor's reading), and none of their frees returns late.
            const double lck2 = vmlck_mib();
            printf("M2 VmLck: %.1f MiB before the model, %.1f after load (fixed regions), %.1f after the first decode (+%.1f for %.1f MiB of pieces)\n", lck_load0, lck1, lck2, lck2 - lck1, (double)live0 / MiB);
            expect(lck1 > lck_load0 + 1000, "the fixed regions are not locked after the model load");
            expect(lck2 - lck1 >= (double)live0 / MiB - 0.004 * p0.live, "VmLck did not grow by the live piece bytes: the pieces are not locked");
            size_t out_live = 1;
            uint64_t out_freed = 1;
            model_cache_outside_rss(m, &out_live, &out_freed);
            expect(out_live == 0 && out_freed == 0, "locked anonymous pieces are in RSS: nothing may be added to the governor's reading");
            auto tick = [](void *ctx) {
                TickCtx *t = (TickCtx *)ctx;
                t->calls++;
                if (!t->shrunk) {
                    model_set_cache_budget(t->m, t->budget);
                    t->shrunk = 1;
                    const expert_pieces q = model_cache_pieces(t->m);
                    t->pending_at_shrink = q.pending;
                    t->freed_at_shrink = q.freed;
                    size_t lb = 0;
                    uint64_t fb = 0;
                    model_cache_piece_bytes(t->m, &lb, &fb);
                    if (lb < t->live_bytes_before || fb != 0) t->bad_byte_ticks++; // pending pieces are still allocated and counted: no drop, no free
                    t->live_bytes_last = lb;
                    t->vmlck_last = vmlck_mib();
                    return;
                }
                size_t lb = 0;
                uint64_t fb = 0;
                model_cache_piece_bytes(t->m, &lb, &fb);
                if (lb < t->live_bytes_before || fb != 0) t->bad_byte_ticks++; // a later grow may allocate a piece, never free one
                t->live_bytes_last = lb;
                t->vmlck_last = vmlck_mib();
                const expert_pieces q = model_cache_pieces(t->m);
                t->ticks_after++;
                if (q.pending != 0 || q.freed != t->freed_at_shrink) t->bad_ticks++; // E5.5: nothing is emptied or freed inside the forward
            };
            model_set_tick(m, tick, &tc);
            model_decode_rows(m, toks, 16, 1, 0);
            const expert_pieces p1 = model_cache_pieces(m);
            printf("M2 shrink inside the decode: %d pending (freed %llu); %d later ticks, %d with pieces freed or none pending; after the decode: %d live, %d pending, freed %llu\n",
                   tc.pending_at_shrink, (unsigned long long)tc.freed_at_shrink, tc.ticks_after, tc.bad_ticks, p1.live, p1.pending, (unsigned long long)p1.freed);
            expect(tc.shrunk && tc.pending_at_shrink == 0, "the shrink asked for inside the decode emptied a piece (it must wait for the end of the decode)");
            expect(tc.ticks_after > 10 && tc.bad_ticks == 0, "a piece was emptied or freed during the decode");
            expect(p1.pending == 0 && p1.freed > tc.freed_at_shrink, "the decode did not apply the deferred shrink and free the emptied pieces when it returned");
            size_t live1 = 0;
            uint64_t freed1 = 0;
            model_cache_piece_bytes(m, &live1, &freed1);
            printf("M2 piece bytes: live %.1f MiB before the decode, %.1f after; freed %.1f MiB; %d ticks saw the bytes change\n", (double)tc.live_bytes_before / MiB, (double)live1 / MiB, (double)freed1 / MiB, tc.bad_byte_ticks);
            {
                // After the flush VmLck falls by the freed pieces' bytes (within a page per piece): the memory really left the process.
                const double lck3 = vmlck_mib();
                const double want_drop = (double)(tc.live_bytes_last - live1) / MiB;
                const double got_drop = tc.vmlck_last - lck3;
                printf("M2 VmLck at the last tick %.1f MiB, after the decode %.1f MiB: fell %.1f MiB, pieces freed %.1f MiB\n", tc.vmlck_last, lck3, got_drop, want_drop);
                expect(want_drop > 100 && got_drop >= want_drop - 0.004 * (double)(p1.freed - tc.freed_at_shrink) - 0.004 && got_drop <= want_drop + 0.004 * (double)(p1.freed - tc.freed_at_shrink) + 0.004,
                       "VmLck did not fall by the freed pieces' bytes after the flush");
            }
            expect(tc.bad_byte_ticks == 0, "the piece bytes changed inside the decode (pending pieces must still count)");
            expect(freed1 > 0 && live1 + freed1 >= tc.live_bytes_before, "after the decode freed rises (live + freed accounts for every piece allocated)");
            expect(freed1 >= (uint64_t)(p1.freed - tc.freed_at_shrink) * 62 * MiB && freed1 <= (uint64_t)(p1.freed - tc.freed_at_shrink) * 64 * MiB, "freed bytes do not match the pieces freed by the decode");
            expect(live1 >= (size_t)p1.live * 62 * MiB && live1 <= (size_t)p1.live * 64 * MiB, "model_cache_piece_bytes does not match the live pieces after the flush");
            model_set_tick(m, nullptr, nullptr);
            model_free(m);
        }
        // M3: g_gpu_live refcount across two overlapping GPU backends sharing global sk_mm / sk_attn scratch.
        {
            const int live0 = gpu_sycl_live_count();
            gguf *g1 = gguf_open(argv[1]), *g2 = gguf_open(argv[1]);
            model_params mp = {.n_ctx = 64, .n_ubatch = 16, .expert_cache_bytes = (size_t)1024 << 20, .n_threads = 4, .mtp = 0, .draft_max = 0, .draft_model = nullptr, .gpu = 1, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
            model *m1 = model_load(argv[1], g1, &mp);
            expect(model_on_gpu(m1) && gpu_sycl_live_count() == live0 + 1, "m1 GPU backend live count");
            model *m2 = model_load(argv[1], g2, &mp);
            expect(model_on_gpu(m2) && gpu_sycl_live_count() == live0 + 2, "m2 GPU backend live count");
            int toks[16];
            for (int i = 0; i < 16; i++) toks[i] = 1000 + 37 * i;
            std::vector<float> lg1((size_t)model_n_vocab(m1)), lg2((size_t)model_n_vocab(m2));
            model_decode(m1, toks, 16, lg1.data());
            const size_t mm_bytes = sk_mm_scratch_bytes();
            const size_t attn_bytes = sk_attn_scratch_bytes();
            printf("M3 after m1 decode (live=%d): mm_scratch=%zu attn_scratch=%zu\n", gpu_sycl_live_count(), mm_bytes, attn_bytes);
            expect(mm_bytes > 0, "m1 decode allocated sk_mm global scratch");
            model_free(m1);
            expect(gpu_sycl_live_count() == live0 + 1, "g_gpu_live decremented after m1 free");
            expect(sk_mm_scratch_bytes() == mm_bytes && sk_attn_scratch_bytes() == attn_bytes,
                   "destroying m1 must keep global scratch alive while m2 is live");
            model_decode(m2, toks, 16, lg2.data());
            double maxd = 0.0;
            for (size_t i = 0; i < lg1.size(); i++) {
                const double d = std::abs((double)lg1[i] - (double)lg2[i]);
                if (d > maxd) maxd = d;
            }
            printf("M3 m2 decode after m1 free: max logit diff=%.3g (live=%d)\n", maxd, gpu_sycl_live_count());
            expect(maxd == 0.0, "m2 decode matches m1 after m1 destroyed");
            model_free(m2);
            expect(gpu_sycl_live_count() == live0, "g_gpu_live back to baseline after m2 free");
            expect(sk_mm_scratch_bytes() == 0 && sk_attn_scratch_bytes() == 0,
                   "global scratch freed when last GPU backend is destroyed");
        }
    }

    expect(ec_use_shared_pieces(0, 0) == 0, "ec_use_shared_pieces off");
    pool_destroy(p);
    unlink(path);
    printf("test_sycl_mem: PASS\n");
    return 0;
}
