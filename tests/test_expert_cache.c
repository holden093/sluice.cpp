// Expert cache behavior on a small synthetic model file. No model needed.
#define _GNU_SOURCE
#include "expert_cache.h"
#include "util.h"

#include <assert.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* the fail-first log runs this test against sources without ec_set_key: a weak declaration lets it link and fail on the assertion */
#include <stdlib.h>
__attribute__((weak)) void ec_set_key(expert_cache *c, int layer, const uint64_t *key);
/* ec_set_quota (round 3) is weak for the same reason: cases that switch the quota on explicitly still link against the round-2 source, where it is on after the first read-ahead */
__attribute__((weak)) void ec_set_quota(expert_cache *c, int on);
static void quota(expert_cache *c, int on) { if (ec_set_quota) ec_set_quota(c, on); }
/* Y5f: ec_set_repack and ec_repacked are weak too (absent from the Y5e source); the case asserts them present */
typedef void (*t33_fn)(void *ctx, int layer, int part, uint8_t *data, size_t bytes);
__attribute__((weak)) void ec_set_repack(expert_cache *c, t33_fn fn, void *ctx);
__attribute__((weak)) int ec_repacked(const expert_cache *c);
/* round 4: ec_expect_next and ec_readahead_dropped are weak too (absent from the round-3 source) */
__attribute__((weak)) void ec_expect_next(expert_cache *c, int layer);
__attribute__((weak)) uint64_t ec_readahead_dropped(const expert_cache *c);
static void expect_next(expert_cache *c, int layer) { if (ec_expect_next) ec_expect_next(c, layer); }

enum { N_LAYERS = 3, N_EXPERTS = 4, GATE = 5000, UP = 6000, DOWN = 7000 };

// Each byte identifies its file offset, so a wrong read is detected.
static uint8_t byte_at(uint64_t off) { return (uint8_t)(off * 2654435761u >> 13); }

static void check(const uint8_t *p, uint64_t off, size_t n) {
    for (size_t i = 0; i < n; i += 97) {
        if (p[i] != byte_at(off + i)) die("wrong byte at file offset %llu", (unsigned long long)(off + i));
    }
}

static expert_layer_spec specs[N_LAYERS];

static size_t statm_rss(void) {
    FILE *f = fopen("/proc/self/statm", "r");
    unsigned long long total, resident;
    assert(f && fscanf(f, "%llu %llu", &total, &resident) == 2);
    fclose(f);
    return (size_t)resident * 4096;
}

// Resident pages of a cache's slot memory. Only for regions under 2 MiB, which transparent huge pages cannot map.
static size_t resident_pages(const expert_cache *c) {
    uint8_t *base;
    size_t bytes, slot_bytes;
    ec_memory(c, &base, &bytes, &slot_bytes);
    assert(bytes < ((size_t)2 << 20));
    const size_t n = bytes / 4096;
    unsigned char *vec = xmalloc(n);
    assert(mincore(base, bytes, vec) == 0);
    size_t r = 0;
    for (size_t i = 0; i < n; i++) r += vec[i] & 1;
    free(vec);
    return r;
}

static void check_expert(const expert_ptrs *e, int layer, int id) {
    check(e->gate, specs[layer].gate_off + (uint64_t)id * GATE, GATE);
    check(e->up, specs[layer].up_off + (uint64_t)id * UP, UP);
    check(e->down, specs[layer].down_off + (uint64_t)id * DOWN, DOWN);
}

static void check_expert2(const expert_ptrs *e, const expert_layer_spec *sp, int layer, int id, int g, int u, int d) {
    check(e->gate, sp[layer].gate_off + (uint64_t)id * g, (size_t)g);
    check(e->up, sp[layer].up_off + (uint64_t)id * u, (size_t)u);
    check(e->down, sp[layer].down_off + (uint64_t)id * d, (size_t)d);
}

static int proc_threads(void) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    int n = -1;
    assert(f);
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "Threads: %d", &n) == 1) break;
    }
    fclose(f);
    assert(n > 0);
    return n;
}

// The kernel drops a joined thread from the count a moment after the join: wait until the count
// has not changed over 10 reads 5 ms apart (at most about 2 s).
static int stable_threads(void) {
    int last = proc_threads(), same = 0;
    for (int i = 0; i < 400 && same < 10; i++) {
        usleep(5000);
        const int n = proc_threads();
        if (n == last) same++;
        else { last = n; same = 0; }
    }
    assert(same == 10 && "thread count did not settle");
    return last;
}


// E5.12 T35: counts the calls of a part and leaves the bytes alone.
static void t35_hook(void *ctx, int layer, int part, uint8_t *data, size_t bytes) {
    (void)layer; (void)data; (void)bytes;
    atomic_fetch_add(&((_Atomic int *)ctx)[part], 1);
}

// Y5f T33: the repack hook adds 1 to every byte of the gate and up parts after the sleep, counts its calls a part, leaves the down part alone.
static void t33_hook(void *ctx, int layer, int part, uint8_t *data, size_t bytes) {
    (void)layer;
    usleep(300);
    if (part < 2)
        for (size_t i = 0; i < bytes; i++) data[i]++;
    atomic_fetch_add(&((_Atomic int *)ctx)[part], 1);
}

static void t33_check(const expert_ptrs *e, int layer, int id) {
    const struct { const uint8_t *p; uint64_t off; size_t n; uint8_t add; } part[3] = {
        {e->gate, specs[layer].gate_off + (uint64_t)id * GATE, GATE, 1}, {e->up, specs[layer].up_off + (uint64_t)id * UP, UP, 1}, {e->down, specs[layer].down_off + (uint64_t)id * DOWN, DOWN, 0}};
    for (int k = 0; k < 3; k++)
        for (size_t i = 0; i < part[k].n; i++)
            if (part[k].p[i] != (uint8_t)(byte_at(part[k].off + i) + part[k].add)) die("T33: layer %d expert %d part %d byte %zu: %u, want %u", layer, id, k, i, part[k].p[i], (uint8_t)(byte_at(part[k].off + i) + part[k].add));
}

static void request(expert_cache *c, int layer, const int *ids, int n, int batch) {
    expert_ptrs out[N_EXPERTS];
    ec_acquire(c, layer, ids, n, batch, out);
    for (int i = 0; i < n; i++) check_expert(&out[i], layer, ids[i]);
    ec_release(c);
}

// The aligned span the cache charges one expert read with, mirroring expert_cache.c.
static uint64_t span(uint64_t off, uint32_t bytes) {
    return ((off + bytes + 4095) & ~(uint64_t)4095) - (off & ~(uint64_t)4095);
}

static uint64_t expert_span(int layer, int e) {
    return span(specs[layer].gate_off + (uint64_t)e * GATE, GATE) +
           span(specs[layer].up_off + (uint64_t)e * UP, UP) +
           span(specs[layer].down_off + (uint64_t)e * DOWN, DOWN);
}

// Returns 1 if the VMA covering addr has the given token (e.g. "hg") in /proc/self/smaps VmFlags, 0 otherwise.
static int smaps_has_flag(const void *addr, const char *flag) {
    FILE *f = fopen("/proc/self/smaps", "r");
    assert(f);
    const unsigned long long target = (unsigned long long)(uintptr_t)addr;
    char line[512];
    int in_vma = 0, found = 0;
    const size_t flen = strlen(flag);
    while (fgets(line, sizeof line, f)) {
        unsigned long long lo = 0, hi = 0;
        char perm[8];
        if (sscanf(line, "%llx-%llx %7s", &lo, &hi, perm) == 3) {
            in_vma = (target >= lo && target < hi);
            continue;
        }
        if (in_vma && !strncmp(line, "VmFlags:", 8)) {
            const char *p = line + 8;
            while (*p) {
                while (*p == ' ' || *p == '\t' || *p == '\n') p++;
                if (!*p) break;
                const char *s = p;
                while (*p && *p != ' ' && *p != '\t' && *p != '\n') p++;
                if ((size_t)(p - s) == flen && !memcmp(s, flag, flen)) {
                    found = 1;
                    break;
                }
            }
            break;
        }
    }
    fclose(f);
    return found;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--huge-map")) {
        const size_t sz = (size_t)4 << 20;
        void *q = map_locked(sz);
        assert(smaps_has_flag(q, "hg") && "SLUICE_TEST_HUGE_MAP=1 should set hg");
        munmap(q, sz);
        return 0;
    }
    if (argc == 2 && !strcmp(argv[1], "--no-fadvise")) {
        char fp[4096];
        snprintf(fp, sizeof fp, "%s.fadv.tmp", argv[0]);
        const size_t fsz = (size_t)4 << 20, off = 1234, len = fsz - 2345;
        uint8_t *buf = xmalloc(fsz);
        for (size_t i = 0; i < fsz; i++) buf[i] = byte_at(i);
        int fd = open(fp, O_CREAT | O_TRUNC | O_RDWR, 0600);
        assert(fd >= 0 && write(fd, buf, fsz) == (ssize_t)fsz);
        close(fd);
        memset(buf, 0, fsz);
        fd = open(fp, O_RDONLY);
        assert(fd >= 0);
        read_full_dontneed(fd, buf, len, off);
        check(buf, off, len);
        close(fd);
        free(buf);
        unlink(fp);
        return 0;
    }
    unsetenv("SLUICE_TEST_HUGE_MAP");
    unsetenv("SLUICE_TEST_NO_FADVISE");
    (void)argc;
    char path[4096];
    snprintf(path, sizeof path, "%s.tmp", argv[0]);

    // Odd offsets exercise the alignment handling of O_DIRECT reads.
    uint64_t off = 1234;
    for (int l = 0; l < N_LAYERS; l++) {
        specs[l].gate_off = off; specs[l].gate_bytes = GATE; off += GATE * N_EXPERTS + 17;
        specs[l].up_off = off; specs[l].up_bytes = UP; off += UP * N_EXPERTS + 33;
        specs[l].down_off = off; specs[l].down_bytes = DOWN; off += DOWN * N_EXPERTS + 5;
    }
    size_t size = (size_t)off + 8192;
    uint8_t *data = xmalloc(size);
    for (size_t i = 0; i < size; i++) data[i] = byte_at(i);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(data, 1, size, f) != size) die_errno("write %s", path);
    fclose(f);
    free(data);

    pool *p = pool_create(2);

    // T34 (E5.5), in a child with SLUICE_TEST_READ_DELAY_MS (every part read takes 150 ms more, read once at the first read): ec_set_slots with the limit it already has changes
    // nothing and waits for nothing, so the governor's tick (which calls it every time) does not stall a read-ahead in flight; a different limit waits for the reads.
    if (argc == 2 && !strcmp(argv[1], "--nowait")) {
        const size_t sl = 3 * (8192 + 4096);
        expert_cache *w = ec_create(p, path, sl * N_LAYERS * N_EXPERTS, N_LAYERS, N_EXPERTS, specs);
        int all4[N_EXPERTS] = {0, 1, 2, 3};
        struct timespec t0, t1;
        ec_prefetch(w, 1, all4, N_EXPERTS); // reads in flight (about 150 ms)
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < 200; i++) ec_set_slots(w, N_LAYERS * N_EXPERTS);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double same_ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
        assert(same_ms < 60 && "an unchanged limit waits for nothing");
        clock_gettime(CLOCK_MONOTONIC, &t0);
        ec_set_slots(w, N_LAYERS * N_EXPERTS - 1); // another limit waits for the reads in flight
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double diff_ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
        assert(diff_ms > 60 && "a changed limit waits for the reads in flight");
        assert(ec_stats(w).slots == N_LAYERS * N_EXPERTS - 1);
        ec_destroy(w);
        pool_destroy(p);
        unlink(path);
        printf("T34 ec_set_slots: 200 calls with the same limit took %.1f ms, the call that changed it %.0f ms (reads in flight)\n", same_ms, diff_ms);
        return 0;
    }

    // Room for one layer plus one expert: the smallest size that can evict.
    size_t slot = 3 * (8192 + 4096); // each slice rounds up to 8192, plus one alignment page
    expert_cache *c = ec_create(p, path, slot * (N_EXPERTS + 1) + slot / 2, N_LAYERS, N_EXPERTS, specs);
    assert(ec_stats(c).slot_bytes == slot && ec_stats(c).slots == N_EXPERTS + 1);

    int all[N_EXPERTS] = {0, 1, 2, 3};
    request(c, 0, all, N_EXPERTS, 0);
    expert_stats s = ec_stats(c);
    assert(s.misses == 4 && s.hits == 0 && s.evictions == 0);

    // A second request is served from RAM.
    request(c, 0, all, 2, 0);
    s = ec_stats(c);
    assert(s.misses == 4 && s.hits == 2);

    // LRU: ids 2 and 3 are now the coldest, so a new layer evicts 2 first.
    int one[1] = {0};
    request(c, 1, one, 1, 0); // takes the last free slot
    int two[1] = {1};
    request(c, 1, two, 1, 0); // evicts layer 0 expert 2
    s = ec_stats(c);
    assert(s.evictions == 1);
    int hot[2] = {0, 1};
    request(c, 0, hot, 2, 0);
    s = ec_stats(c);
    assert(s.hits == 4 && "recently used experts must survive");
    int gone[1] = {2};
    request(c, 0, gone, 1, 0);
    s = ec_stats(c);
    assert(s.misses == 7 && "the coldest expert must be the one evicted");

    // A pinned request larger than free space evicts others, never its own experts.
    request(c, 2, all, N_EXPERTS, 0);

    // Batch loads become the next eviction candidates, so a scan cannot flush hot data.
    int hot2[1] = {0};
    request(c, 2, hot2, 1, 0); // layer 2 expert 0 is hot and resident
    request(c, 1, all, N_EXPERTS, 1);
    expert_stats before = ec_stats(c);
    request(c, 0, all, N_EXPERTS, 1);
    expert_stats after = ec_stats(c);
    assert(after.misses > before.misses);
    request(c, 2, hot2, 1, 0);
    expert_stats last = ec_stats(c);
    assert(last.hits == after.hits + 1 && "scan-loaded experts must evict first");

    ec_destroy(c);

    // Shrink and grow while running.
    expert_cache *g = ec_create(p, path, slot * N_LAYERS * N_EXPERTS, N_LAYERS, N_EXPERTS, specs);
    assert(ec_stats(g).slots == N_LAYERS * N_EXPERTS);
    for (int l = 0; l < N_LAYERS; l++) request(g, l, all, N_EXPERTS, 0);
    s = ec_stats(g);
    assert(s.slots_used == N_LAYERS * N_EXPERTS && s.evictions == 0);

    // Layer 0 was used longest ago, so shrinking drops it first. Layer 2 stays resident.
    size_t rss_full = statm_rss();
    ec_set_slots(g, N_EXPERTS);
    s = ec_stats(g);
    assert(s.slots == N_EXPERTS && s.slots_used == N_EXPERTS && s.evictions == 2 * N_EXPERTS);
    size_t rss_small = statm_rss();
    printf("rss %zu -> %zu KiB after shrinking\n", rss_full >> 10, rss_small >> 10);
    assert(rss_small < rss_full && "shrinking must return memory");
    uint64_t misses = s.misses;
    request(g, 2, all, N_EXPERTS, 0);
    s = ec_stats(g);
    assert(s.misses == misses && "the most recent layer must survive");

    // Below one layer is refused by rounding up, since a layer must fit pinned.
    ec_set_slots(g, 1);
    assert(ec_stats(g).slots == N_EXPERTS);

    // At the smaller size, new requests evict, and released slots read correctly again.
    request(g, 0, all, N_EXPERTS, 0);
    s = ec_stats(g);
    assert(s.slots_used == N_EXPERTS && s.misses == misses + N_EXPERTS);

    // Growing brings room back without evicting, and data stays correct.
    uint64_t ev = s.evictions;
    ec_set_slots(g, N_LAYERS * N_EXPERTS);
    request(g, 1, all, N_EXPERTS, 0);
    request(g, 2, all, N_EXPERTS, 0);
    s = ec_stats(g);
    assert(s.evictions == ev && s.slots_used == N_LAYERS * N_EXPERTS);
    request(g, 0, all, N_EXPERTS, 0);

    // Beyond the whole model is capped, and repeated cycles keep working.
    ec_set_slots(g, 1000);
    assert(ec_stats(g).slots == N_LAYERS * N_EXPERTS);
    for (int cycle = 0; cycle < 5; cycle++) {
        ec_set_slots(g, N_EXPERTS);
        for (int l = 0; l < N_LAYERS; l++) request(g, l, all, N_EXPERTS, 0);
        ec_set_slots(g, N_LAYERS * N_EXPERTS);
        for (int l = 0; l < N_LAYERS; l++) request(g, l, all, N_EXPERTS, 0);
    }
    ec_destroy(g);

    //
    // Prefetch (Phase 10 Step 2).
    //

    // T1: prefetched data equals the file, and the expert span is charged.
    expert_cache *p1 = ec_create(p, path, slot * 8, N_LAYERS, N_EXPERTS, specs);
    ec_prefetch(p1, 1, all, N_EXPERTS);
    s = ec_stats(p1);
    assert(s.prefetched == N_EXPERTS && s.prefetch_used == 0 && s.misses == 0 && s.bytes_read == 0);
    uint64_t want = 0;
    for (int e = 0; e < N_EXPERTS; e++) want += expert_span(1, e);
    assert(s.prefetch_bytes == want);
    request(p1, 1, all, N_EXPERTS, 0); // the acquire hits, and checks every byte again
    s = ec_stats(p1);
    assert(s.hits == N_EXPERTS && s.misses == 0 && s.prefetch_used == N_EXPERTS);
    ec_destroy(p1);

    // T2: pinned slots survive a prefetch larger than the room between them.
    expert_cache *p2 = ec_create(p, path, slot * 6 + slot / 2, N_LAYERS, N_EXPERTS, specs); // 6 slots
    expert_ptrs out[4];
    ec_acquire(p2, 0, all, 4, 0, out); // pins four, no release: room is 6 - 4 = 2
    for (int i = 0; i < 4; i++) check_expert(&out[i], 0, all[i]);
    ec_prefetch(p2, 1, all, 4);
    s = ec_stats(p2);
    assert(s.prefetched == 2 && s.evictions == 0 && s.slots_used == 6 && "loads exactly the room");
    ec_release(p2);
    request(p2, 0, all, 4, 0); // the pinned data and map entries are untouched
    s = ec_stats(p2);
    assert(s.misses == 4 && s.hits == 4 && s.evictions == 0);
    ec_destroy(p2);

    // T3: a later ec_acquire of the prefetched layer hits: hits up by n, misses unchanged.
    expert_cache *p3 = ec_create(p, path, slot * 8, N_LAYERS, N_EXPERTS, specs);
    ec_prefetch(p3, 2, all, N_EXPERTS);
    s = ec_stats(p3);
    assert(s.prefetch_used == 0 && s.misses == 0);
    uint64_t hits0 = s.hits;
    request(p3, 2, all, N_EXPERTS, 0);
    s = ec_stats(p3);
    assert(s.hits == hits0 + N_EXPERTS && s.misses == 0 && s.prefetch_used == N_EXPERTS);
    ec_destroy(p3);

    // T4: a prefetch of a layer never evicts a present expert of that layer,
    // even when that expert was the coldest slot in a full cache.
    expert_cache *p4 = ec_create(p, path, slot * 5 + slot / 2, N_LAYERS, N_EXPERTS, specs); // 5 slots
    request(p4, 1, one, 1, 0); // layer 1 expert 0, and it will age to the LRU tail
    for (int e = 0; e < 4; e++) {
        int id[1] = {e};
        request(p4, 0, id, 1, 0); // fills the cache, each push makes L1e0 colder
    }
    assert(ec_stats(p4).slots_used == 5);
    ec_prefetch(p4, 1, all, 4); // moves L1e0 to the MRU end, then loads 1, 2, 3
    s = ec_stats(p4);
    assert(s.prefetched == 3 && s.evictions == 3);
    hits0 = s.hits;
    uint64_t misses0 = s.misses;
    request(p4, 1, one, 1, 0); // layer 1 expert 0 is still mapped
    s = ec_stats(p4);
    assert(s.hits == hits0 + 1 && s.misses == misses0 && "a prefetch keeps the layer's present experts");
    ec_destroy(p4);

    // T5: room <= 0 loads nothing and changes no stats.
    expert_cache *p5 = ec_create(p, path, slot * 4, N_LAYERS, N_EXPERTS, specs); // exactly one layer
    expert_ptrs out5[4];
    ec_acquire(p5, 0, all, 4, 0, out5); // four pinned, zero room
    ec_prefetch(p5, 1, all, 4);
    s = ec_stats(p5);
    assert(s.prefetched == 0 && s.prefetch_bytes == 0 && s.prefetch_used == 0 && s.evictions == 0 &&
           s.misses == 4 && s.slots_used == 4 && "a full pinned cache blocks prefetch with no effect");
    ec_release(p5);
    request(p5, 1, all, 4, 0);
    assert(ec_stats(p5).misses == 8 && "the blocked prefetch loaded nothing");
    ec_destroy(p5);

    // T6: prefetch is charged to its own stats; hits, misses, bytes_read and io_seconds
    // (the time the GPU waits) do not move.
    expert_cache *p6 = ec_create(p, path, slot * 8, N_LAYERS, N_EXPERTS, specs);
    request(p6, 0, all, N_EXPERTS, 0);
    expert_stats p6b = ec_stats(p6);
    assert(p6b.bytes_read > 0 && p6b.io_seconds > 0.0);
    ec_prefetch(p6, 1, all, 4);
    ec_prefetch_wait(p6); // prefetch_seconds is added when the run is waited for
    s = ec_stats(p6);
    assert(s.prefetched == 4 && s.prefetch_seconds > 0.0);
    want = 0;
    for (int e = 0; e < N_EXPERTS; e++) want += expert_span(1, e);
    assert(s.prefetch_bytes == want);
    assert(s.hits == p6b.hits && s.misses == p6b.misses &&
           s.bytes_read == p6b.bytes_read && s.io_seconds == p6b.io_seconds &&
           "prefetch must not be charged to the blocking stats");
    ec_destroy(p6);

    // T7: a prefetched slot acquired in a batch and released goes to the cold end,
    // so the next eviction takes it before an older non-prefetched slot.
    expert_cache *p7 = ec_create(p, path, slot * 5 + slot / 2, N_LAYERS, N_EXPERTS, specs); // 5 slots
    request(p7, 1, one, 1, 0);  // A: older non-prefetched slot
    request(p7, 2, one, 1, 0);  // B
    ec_prefetch(p7, 0, hot, 2); // P0 = L0e0, P1 = L0e1
    expert_ptrs out7[2];
    ec_acquire(p7, 0, hot, 2, 1, out7); // hits both prefetched slots, in a batch
    assert(ec_stats(p7).prefetch_used == 2);
    ec_release(p7); // both fresh: back to the cold end, P0 then P1, so P1 is the coldest
    int c1[1] = {1}, c2[1] = {2};
    request(p7, 2, c1, 1, 0); // C takes the last free slot
    request(p7, 2, c2, 1, 0); // D: full cache, the eviction takes the cold end, P1
    misses0 = ec_stats(p7).misses;
    request(p7, 0, c1, 1, 0);
    assert(ec_stats(p7).misses == misses0 + 1 && "the batch-released prefetched slot must be the eviction");
    hits0 = ec_stats(p7).hits;
    request(p7, 1, one, 1, 0);
    assert(ec_stats(p7).hits == hits0 + 1 && "an older non-prefetched expert must survive it");
    ec_destroy(p7);

    // T8: present unpinned experts of the layer reduce the room (6 slots, 3 pinned, 2 moved).
    expert_cache *p8 = ec_create(p, path, slot * 6 + slot / 2, N_LAYERS, N_EXPERTS, specs);
    request(p8, 1, hot, 2, 0); // layer 1 experts 0 and 1, present and unpinned
    expert_ptrs out8[3];
    ec_acquire(p8, 0, all, 3, 0, out8); // three pinned: room = 6 - 3 - 2 = 1
    ec_prefetch(p8, 1, all, 4);         // two absent candidates, room for one
    s = ec_stats(p8);
    assert(s.prefetched == 6 - 3 - 2 && s.evictions == 0 && "present experts reduce the room");
    ec_release(p8);
    hits0 = s.hits;
    misses0 = s.misses;
    request(p8, 1, hot, 2, 0);
    s = ec_stats(p8);
    assert(s.hits == hits0 + 2 && s.misses == misses0 && "both present experts still hit");
    ec_destroy(p8);

    // T9: a second acquire of the same prefetched expert is no new use, and its release in a
    // batch puts it at the MRU end.
    expert_cache *p9 = ec_create(p, path, slot * 5 + slot / 2, N_LAYERS, N_EXPERTS, specs); // 5 slots
    int three[3] = {0, 1, 2};
    request(p9, 2, three, 3, 0); // filler
    request(p9, 0, one, 1, 0);   // A
    ec_prefetch(p9, 1, one, 1);  // X = L1e0, the fifth slot
    for (int r = 0; r < 2; r++) {
        expert_ptrs o9[1];
        ec_acquire(p9, 1, one, 1, 1, o9);
        ec_release(p9);
    }
    assert(ec_stats(p9).prefetch_used == 1 && "a prefetched slot is used once");
    request(p9, 0, c1, 1, 0); // full cache: evicts the tail, which is a filler slot, not X
    hits0 = ec_stats(p9).hits;
    request(p9, 1, one, 1, 0);
    assert(ec_stats(p9).hits == hits0 + 1 && "after a non-fresh hit the slot is at the MRU end");
    ec_destroy(p9);

    // T10: loaded slots go in at the MRU end, so one call does not evict its own loads.
    expert_cache *p10 = ec_create(p, path, slot * 6 + slot / 2, N_LAYERS, N_EXPERTS, specs);
    request(p10, 0, all, 4, 0);
    request(p10, 2, hot, 2, 0); // full
    ec_prefetch(p10, 1, all, 4);
    s = ec_stats(p10);
    assert(s.prefetched == 4 && s.evictions == 4);
    misses0 = s.misses;
    request(p10, 1, all, 4, 0);
    s = ec_stats(p10);
    assert(s.misses == misses0 && s.prefetch_used == 4 && "all four prefetched experts are still mapped");
    ec_destroy(p10);

    // T11: prefetched experts the acquire does not use are dropped, not evicted.
    expert_cache *p11 = ec_create(p, path, slot * 8, N_LAYERS, N_EXPERTS, specs);
    ec_prefetch(p11, 1, all, 4);
    assert(ec_stats(p11).slots_used == 4);
    request(p11, 1, one, 1, 0);
    s = ec_stats(p11);
    assert(s.slots_used == 1 && "the three unused prefetched slots are freed");
    assert(s.evictions == 0 && s.hits == 1 && s.misses == 0 && s.prefetch_used == 1);
    int rest[3] = {1, 2, 3};
    request(p11, 1, rest, 3, 0);
    s = ec_stats(p11);
    assert(s.misses == 3 && s.hits == 1 && s.evictions == 0 && s.slots_used == 4 && "the dropped experts miss");
    ec_destroy(p11);

    // T12 (X6, X4): a shrink between the prefetch and the acquire evicts prefetched slots. They
    // must leave the prefetch record, or the drop would free them a second time.
    expert_cache *p12 = ec_create(p, path, slot * 8, N_LAYERS, N_EXPERTS, specs);
    expert_ptrs out12[4];
    ec_acquire(p12, 0, all, 4, 0, out12); // layer 0 pinned while layer 1 is prefetched, as in gpu_decode_rows
    ec_prefetch(p12, 1, all, 4);          // L1e0..e3, e0 coldest
    ec_release(p12);                      // layer 0 goes to the MRU end, above the prefetched slots
    ec_set_slots(p12, 5);                 // evicts the three coldest, L1e0..e2, all prefetched
    s = ec_stats(p12);
    assert(s.slots_used == 5 && s.evictions == 3);
    int e3[1] = {3};
    request(p12, 1, e3, 1, 0); // hits the prefetched survivor; the drop finds nothing left to free
    s = ec_stats(p12);
    assert(s.slots_used == 5 && s.hits == 1 && s.prefetch_used == 1 && "five mapped experts, five slots");
    misses0 = s.misses;
    request(p12, 1, one, 1, 0); // an evicted prefetched expert misses and reads correct bytes
    assert(ec_stats(p12).misses == misses0 + 1);
    for (int l = 0; l < 3; l++) request(p12, l, all, 4, 0); // fills the cache to its limit: no slot handed out twice
    for (int l = 0; l < 3; l++) request(p12, l, all, 4, 0);
    assert(ec_stats(p12).slots_used == 5);
    ec_destroy(p12);

    // T13 (X2): an acquire that drops unused prefetched slots keeps their pages, so that reusing a
    // slot does not fault and the GPU's import of the cache memory is not invalidated. A part is read
    // from its page-aligned start and spans 2 or 3 pages here (5000, 6000, 7000 bytes), so a slot
    // touches 6 to 9 pages when fresh, and a reused slot adds at most one page per part: 3.
    expert_cache *p13 = ec_create(p, path, slot * 8, N_LAYERS, N_EXPERTS, specs);
    ec_prefetch(p13, 1, all, 4);
    ec_prefetch_wait(p13);
    size_t res13_0 = resident_pages(p13);
    assert(res13_0 >= 4 * 6);
    request(p13, 1, one, 1, 0); // uses one, drops three
    size_t res13_1 = resident_pages(p13);
    printf("resident pages %zu -> %zu after dropping 3 prefetched slots\n", res13_0, res13_1);
    assert(res13_1 >= res13_0 && "dropped slots must keep their pages");
    request(p13, 1, rest, 3, 0); // three misses into the dropped slots
    size_t res13_2 = resident_pages(p13);
    printf("resident pages %zu after reusing them\n", res13_2);
    assert(res13_2 - res13_1 <= 3 * 3 && "reused slots add at most one page per part");
    assert(res13_2 - res13_1 < 3 * 6 && "three fresh slots would add at least 18 pages");
    ec_destroy(p13);

    // T14 (X1): a prefetch frees the unused slots of the previous one, keeping their pages, and
    // the next loads reuse them.
    expert_cache *p14 = ec_create(p, path, slot * 8, N_LAYERS, N_EXPERTS, specs);
    ec_prefetch(p14, 0, all, 4);
    ec_prefetch_wait(p14);
    size_t res14_0 = resident_pages(p14);
    ec_prefetch(p14, 1, hot, 2);
    ec_prefetch_wait(p14);
    size_t res14_1 = resident_pages(p14);
    printf("resident pages %zu -> %zu after the second prefetch\n", res14_0, res14_1);
    assert(res14_1 >= res14_0 && "a prefetch must not lower the resident count");
    assert(res14_1 - res14_0 <= 2 * 3 && "the two loads reuse dropped slots: at most one more page per part");
    assert(res14_1 - res14_0 < 2 * 6 && "two fresh slots would add at least 12 pages");
    s = ec_stats(p14);
    assert(s.slots_used == 2 && s.evictions == 0 && s.prefetched == 6 && "only the second prefetch stays");
    request(p14, 0, all, 4, 0);
    s = ec_stats(p14);
    assert(s.misses == 4 && s.hits == 0 && "the first prefetch's experts were freed");
    ec_destroy(p14);

    // T16: a shrink returns the pages free slots kept, and only a shrink does.
    expert_cache *p16 = ec_create(p, path, slot * 8, N_LAYERS, N_EXPERTS, specs);
    ec_prefetch(p16, 1, all, 4);
    ec_prefetch_wait(p16);
    request(p16, 1, one, 1, 0); // three free slots keep their pages
    size_t res16_0 = resident_pages(p16);
    ec_set_slots(p16, 8);       // same size: nothing changes
    assert(resident_pages(p16) == res16_0 && "an unchanged size must not release pages");
    ec_set_slots(p16, 10);      // growing releases nothing
    assert(resident_pages(p16) == res16_0 && "growing must not release pages");
    ec_set_slots(p16, 8);
    ec_set_slots(p16, N_EXPERTS); // a shrink with no eviction needed (one slot is in use)
    size_t res16_1 = resident_pages(p16);
    printf("resident pages %zu -> %zu after shrinking over 3 free slots\n", res16_0, res16_1);
    assert(res16_1 + 3 * 6 <= res16_0 && "the shrink must release the three kept slots");
    s = ec_stats(p16);
    assert(s.evictions == 0 && s.slots_used == 1 && s.slots == N_EXPERTS);
    ec_set_slots(p16, N_EXPERTS);
    assert(resident_pages(p16) == res16_1 && "the same size again changes nothing");
    request(p16, 1, rest, 3, 0); // the released slots are still usable
    ec_destroy(p16);

    // T15: more reads per layer (192) than reader threads, many rounds, shrink and grow, and the
    // reader threads are gone after ec_destroy.
    enum { E2 = 64, L2 = 4, G2 = 700, U2 = 900, D2 = 1100 };
    expert_layer_spec sp2[L2];
    uint64_t off2 = 777;
    for (int l = 0; l < L2; l++) {
        sp2[l].gate_off = off2; sp2[l].gate_bytes = G2; off2 += (uint64_t)G2 * E2 + 13;
        sp2[l].up_off = off2; sp2[l].up_bytes = U2; off2 += (uint64_t)U2 * E2 + 29;
        sp2[l].down_off = off2; sp2[l].down_bytes = D2; off2 += (uint64_t)D2 * E2 + 7;
    }
    char path2[4100];
    snprintf(path2, sizeof path2, "%s.tmp2", argv[0]);
    size_t size2 = (size_t)off2 + 8192;
    uint8_t *data2 = xmalloc(size2);
    for (size_t i = 0; i < size2; i++) data2[i] = byte_at(i);
    f = fopen(path2, "wb");
    if (!f || fwrite(data2, 1, size2, f) != size2) die_errno("write %s", path2);
    fclose(f);
    free(data2);

    int all64[E2];
    for (int e = 0; e < E2; e++) all64[e] = e;
    int threads_before = stable_threads();
    const size_t slot2 = 3 * (4096 + 4096);
    expert_cache *q2 = ec_create(p, path2, slot2 * 192 + slot2 / 2, L2, E2, sp2);
    assert(ec_stats(q2).slot_bytes == slot2 && ec_stats(q2).slots == 192);
    expert_ptrs o2[E2];
    for (int r = 0; r < 24; r++) {
        const int l = r % L2, nx = (r + 1) % L2;
        ec_acquire(q2, l, all64, E2, 1, o2);
        for (int e = 0; e < E2; e++) check_expert2(&o2[e], sp2, l, e, G2, U2, D2);
        ec_release(q2);
        ec_prefetch(q2, nx, all64, E2);
        expert_stats a = ec_stats(q2);
        ec_acquire(q2, nx, all64, E2, 1, o2);
        for (int e = 0; e < E2; e++) check_expert2(&o2[e], sp2, nx, e, G2, U2, D2);
        ec_release(q2);
        expert_stats b = ec_stats(q2);
        assert(b.misses == a.misses && b.hits >= a.hits + E2 && "prefetched experts hit");
        if (r % 2) {
            ec_set_slots(q2, E2);
            assert(ec_stats(q2).slots == E2);
            ec_set_slots(q2, 192);
        }
        int one2[1] = {(r * 7) % E2};
        ec_acquire(q2, l, one2, 1, 1, o2);
        check_expert2(&o2[0], sp2, l, one2[0], G2, U2, D2);
        ec_release(q2);
    }
    ec_destroy(q2);
    // The kernel drops a joined thread from the count just after the join returns: allow it a moment.
    for (int i = 0; i < 200 && proc_threads() != threads_before; i++) usleep(5000);
    assert(proc_threads() == threads_before && "ec_destroy must stop its reader threads");

    {   // T35 (E5.12): a batch's reads merge the experts with consecutive ids into one read for each part (runs of at most 8, in id order, a gap ends a run); a single token's do not.
        // These experts are smaller than a page, so neighbours share pages (the copy between slots) and some share all of theirs.
        _Atomic int hooks[3] = {0, 0, 0};
        expert_cache *mc = ec_create(p, path2, slot2 * 192 + slot2 / 2, L2, E2, sp2);
        ec_set_repack(mc, t35_hook, hooks);
        const int ids[] = {32, 1, 0, 2, 31, 3, 11, 10, 20, 30, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49};
        expert_ptrs om[20];
        ec_acquire(mc, 2, ids, 20, 1, om);
        for (int i = 0; i < 20; i++) check_expert2(&om[i], sp2, 2, ids[i], G2, U2, D2);
        ec_release(mc);
        expert_stats ms = ec_stats(mc);
        // runs: {0..3}, {10,11}, {20}, {30,31,32}, {40..47}, {48,49}: 6 runs, 5 of them with more than one expert, 3 parts each
        assert(ms.reads == 18 && ms.merged_reads == 15 && "T35: the batch's reads merge by consecutive id");
        assert(hooks[0] == 20 && hooks[1] == 20 && hooks[2] == 20 && "T35: the hook runs once for each expert and part");
        const int tok3[3] = {5, 6, 7};
        expert_ptrs o1[3];
        ec_acquire(mc, 3, tok3, 3, 0, o1);
        for (int i = 0; i < 3; i++) check_expert2(&o1[i], sp2, 3, tok3[i], G2, U2, D2);
        ec_release(mc);
        ms = ec_stats(mc);
        assert(ms.reads == 18 + 9 && ms.merged_reads == 15 && "T35: a single token's reads stay one for each part of each expert");
        assert(ec_check(mc) == 0);
        ec_destroy(mc);
        puts("T35 merged reads ok");
    }

    // T17 (the phase-10 plan's S4b T16 a-e): the prefetch does not block. Every consumer of the cache waits for the run it started: acquire (batch and single token),
    // prefetch, set_slots and destroy. Checked on T15's 64-expert file; prefetch_seconds is added only at the wait, so it is 0 right
    // after ec_prefetch and positive once a consumer has waited. Each case 20 times.
    {
        const size_t sl = slot2 * 192;
        for (int rep = 0; rep < 20; rep++) {
            expert_stats st;
            expert_ptrs ob[E2];
            // (a) acquire right after a prefetch, no explicit wait
            expert_cache *xc = ec_create(p, path2, sl, L2, E2, sp2);
            ec_prefetch(xc, 1, all64, E2);
            assert(ec_stats(xc).prefetch_seconds == 0.0 && "ec_prefetch must return before its run is accounted");
            ec_acquire(xc, 1, all64, E2, 1, ob);
            for (int e = 0; e < E2; e++) check_expert2(&ob[e], sp2, 1, e, G2, U2, D2);
            ec_release(xc);
            st = ec_stats(xc);
            assert(st.prefetch_seconds > 0.0 && "T16a: the acquire must wait for the run");
            assert(st.misses == 0 && st.hits == E2);
            ec_destroy(xc);
            // (b) set_slots right after a prefetch
            xc = ec_create(p, path2, sl, L2, E2, sp2);
            ec_prefetch(xc, 1, all64, E2);
            ec_set_slots(xc, E2);
            assert(ec_stats(xc).prefetch_seconds > 0.0 && "T16b: set_slots must wait for the run");
            ec_acquire(xc, 1, all64, E2, 1, ob);
            for (int e = 0; e < E2; e++) check_expert2(&ob[e], sp2, 1, e, G2, U2, D2);
            ec_release(xc);
            assert(ec_stats(xc).misses == 0);
            ec_destroy(xc);
            // (c) two prefetches of different layers back to back, then acquire of the second
            xc = ec_create(p, path2, sl, L2, E2, sp2);
            ec_prefetch(xc, 1, all64, E2);
            ec_prefetch(xc, 2, all64, E2);
            ec_acquire(xc, 2, all64, E2, 1, ob);
            for (int e = 0; e < E2; e++) check_expert2(&ob[e], sp2, 2, e, G2, U2, D2);
            ec_release(xc);
            st = ec_stats(xc);
            assert(st.prefetched == 2 * E2 && st.misses == 0 && st.hits == E2 && st.prefetch_seconds > 0.0 && "T16c");
            ec_destroy(xc);
            // (f) a hit-only acquire of a lower layer right after an ec_prefetch run drops that run's slots (an ec_prefetch run is dropped whole),
            //     so it must wait for all of it, not only for the reads of its own layer
            xc = ec_create(p, path2, sl, L2, E2, sp2);
            int pair34[2] = {3, 4};
            ec_acquire(xc, 1, pair34, 2, 0, ob);
            ec_release(xc);
            ec_prefetch(xc, 2, all64, E2);
            ec_acquire(xc, 1, pair34, 2, 1, ob);
            ec_release(xc);
            st = ec_stats(xc);
            assert(st.prefetch_seconds > 0.0 && ec_stats(xc).slots_used == 2 && "T16f: the acquire must wait for the whole ec_prefetch run");
            ec_destroy(xc);
            // (g) ec_prefetch_ahead right after an ec_prefetch run waits for that run
            xc = ec_create(p, path2, sl, L2, E2, sp2);
            ec_prefetch(xc, 1, all64, E2);
            ec_prefetch_ahead(xc, 2, all64, E2);
            assert(ec_stats(xc).prefetch_seconds > 0.0 && "T16g: ec_prefetch_ahead must wait for an ec_prefetch run");
            ec_prefetch_wait(xc);
            ec_destroy(xc);
            // (e) a single-token acquire right after a prefetch of its layer
            xc = ec_create(p, path2, sl, L2, E2, sp2);
            ec_prefetch(xc, 3, all64, E2);
            int one3[1] = {(rep * 11) % E2};
            ec_acquire(xc, 3, one3, 1, 0, ob);
            check_expert2(&ob[0], sp2, 3, one3[0], G2, U2, D2);
            ec_release(xc);
            st = ec_stats(xc);
            assert(st.hits == 1 && st.misses == 0 && st.prefetch_seconds > 0.0 && "T16e: the single-token acquire must wait for the run");
            // the other prefetched experts are intact too
            ec_acquire(xc, 3, all64, E2, 1, ob);
            for (int e = 0; e < E2; e++) check_expert2(&ob[e], sp2, 3, e, G2, U2, D2);
            ec_release(xc);
            ec_destroy(xc);
        }
        // (d) destroy right after a prefetch, the reader threads settle
        const int th0 = stable_threads();
        for (int rep = 0; rep < 20; rep++) {
            expert_cache *dc = ec_create(p, path2, sl, L2, E2, sp2);
            ec_prefetch(dc, 1, all64, E2);
            ec_destroy(dc);
        }
        for (int i = 0; i < 200 && proc_threads() != th0; i++) usleep(5000);
        assert(proc_threads() == th0 && "T16d: destroy right after a prefetch must stop the readers");
    }

    // T18: reading several layers ahead (ec_prefetch_ahead). The reads of later layers go on while an earlier layer is acquired, slots read
    // ahead are never victims, and the room rule counts them and keeps a layer free for the next acquire. Each case 20 times.
    {
        const size_t sl = slot2 * 192;
        for (int rep = 0; rep < 20; rep++) {
            expert_stats st;
            expert_ptrs ob[E2];
            // (a) two layers ahead, then acquired in order: every byte right, no misses, the second layer's slots survive the first acquire
            expert_cache *xc = ec_create(p, path2, sl, L2, E2, sp2);
            expect_next(xc, 1); // acquires come in order from layer 1
            ec_prefetch_ahead(xc, 1, all64, E2);
            ec_prefetch_ahead(xc, 2, all64, E2);
            assert(ec_stats(xc).prefetched == 2 * E2 && "T18a: room for both layers");
            ec_acquire(xc, 1, all64, E2, 1, ob);
            for (int e = 0; e < E2; e++) check_expert2(&ob[e], sp2, 1, e, G2, U2, D2);
            ec_release(xc);
            ec_acquire(xc, 2, all64, E2, 1, ob);
            for (int e = 0; e < E2; e++) check_expert2(&ob[e], sp2, 2, e, G2, U2, D2);
            ec_release(xc);
            st = ec_stats(xc);
            assert(st.misses == 0 && st.hits == 2 * E2 && st.prefetch_used == 2 * E2 && st.evictions == 0 && "T18a");
            assert(ec_check(xc) == 0);
            ec_destroy(xc);
            // (b) layer 0 pinned, a resident layer 3: layer 1 is read ahead, and layer 2 finds no room (192 - 64 pinned - 64 ahead - 64 kept free)
            xc = ec_create(p, path2, sl, L2, E2, sp2);
            ec_acquire(xc, 3, all64, E2, 0, ob);
            ec_release(xc);
            ec_acquire(xc, 0, all64, E2, 0, ob);
            ec_prefetch_ahead(xc, 1, all64, E2);
            ec_prefetch_ahead(xc, 2, all64, E2);
            st = ec_stats(xc);
            assert(st.prefetched == E2 && st.evictions == 0 && "T18b: the second layer ahead must find no room and evict nothing");
            for (int e = 0; e < E2; e++) check_expert2(&ob[e], sp2, 0, e, G2, U2, D2); // the pinned layer is intact
            ec_release(xc);
            ec_acquire(xc, 1, all64, E2, 1, ob);
            for (int e = 0; e < E2; e++) check_expert2(&ob[e], sp2, 1, e, G2, U2, D2);
            ec_release(xc);
            st = ec_stats(xc);
            assert(st.prefetch_used == E2 && st.evictions == 0 && "T18b");
            assert(ec_check(xc) == 0);
            ec_destroy(xc);
            // (d) slots read ahead are not victims: layers 0 and 1 resident in a cache of two layers, layer 3 read ahead (it evicts layer 0), layer 1
            //     used again so layer 3's slots are the coldest; acquiring layer 2 must evict layer 1's slots, not layer 3's
            xc = ec_create(p, path2, slot2 * 128, L2, E2, sp2);
            ec_acquire(xc, 0, all64, E2, 0, ob);
            ec_release(xc);
            ec_acquire(xc, 1, all64, E2, 0, ob);
            ec_release(xc);
            ec_prefetch_ahead(xc, 3, all64, E2);
            expect_next(xc, 1);
            ec_acquire(xc, 1, all64, E2, 0, ob);
            ec_release(xc);
            ec_acquire(xc, 2, all64, E2, 1, ob);
            for (int e = 0; e < E2; e++) check_expert2(&ob[e], sp2, 2, e, G2, U2, D2);
            ec_release(xc);
            const uint64_t miss0 = ec_stats(xc).misses;
            ec_acquire(xc, 3, all64, E2, 1, ob);
            for (int e = 0; e < E2; e++) check_expert2(&ob[e], sp2, 3, e, G2, U2, D2);
            ec_release(xc);
            st = ec_stats(xc);
            assert(st.misses == miss0 && st.prefetch_used == E2 && "T18d: layer 2's misses must not evict the slots read ahead");
            assert(ec_check(xc) == 0);
            ec_destroy(xc);
            // (c) an acquire of layer 1 leaves layer 2's reads running and its slots alone; layer 2 is then acquired correctly
            xc = ec_create(p, path2, sl, L2, E2, sp2);
            expect_next(xc, 1);
            ec_prefetch_ahead(xc, 1, all64, E2);
            ec_prefetch_ahead(xc, 2, all64, E2);
            int part[8] = {1, 5, 9, 13, 17, 21, 25, 29};
            ec_acquire(xc, 1, part, 8, 1, ob); // drops layer 1's 56 unused slots; layer 2's stay
            ec_release(xc);
            ec_acquire(xc, 2, all64, E2, 1, ob);
            for (int e = 0; e < E2; e++) check_expert2(&ob[e], sp2, 2, e, G2, U2, D2);
            ec_release(xc);
            st = ec_stats(xc);
            assert(st.misses == 0 && st.prefetch_used == 8 + E2 && "T18c");
            assert(ec_check(xc) == 0);
            ec_destroy(xc);
        }
    }

    // EC_TEST_ONLY=19..32 runs just that case of those below (fail-first logs against older sources).
    const char *only_env = getenv("EC_TEST_ONLY");
    const int only = only_env ? atoi(only_env) : 0;
    // T19 (Y5a round 2, the reviewer's probe): read-ahead never evicts a resident expert of an upcoming layer. 4 layers of 64, 192 slots, layers 1
    // and 2 resident, layer 0 pinned; the pump order ahead(1), ahead(2), ahead(3); then layer 1 is acquired in a batch: no miss, no eviction.
    if (!only || only == 19) {
        expert_cache *xc = ec_create(p, path2, slot2 * 192, L2, E2, sp2);
        expert_ptrs ob[E2];
        ec_acquire(xc, 1, all64, E2, 0, ob); ec_release(xc);
        ec_acquire(xc, 2, all64, E2, 0, ob); ec_release(xc);
        ec_acquire(xc, 0, all64, E2, 0, ob);
        const expert_stats s0 = ec_stats(xc);
        ec_prefetch_ahead(xc, 1, all64, E2);
        ec_prefetch_ahead(xc, 2, all64, E2);
        ec_prefetch_ahead(xc, 3, all64, E2);
        const expert_stats s1 = ec_stats(xc);
        assert(s1.evictions == s0.evictions && "T19: read-ahead evicted a resident expert of an upcoming layer");
        ec_release(xc);
        ec_acquire(xc, 1, all64, E2, 1, ob);
        for (int e = 0; e < E2; e++) check_expert2(&ob[e], sp2, 1, e, G2, U2, D2);
        assert(ec_stats(xc).misses == s1.misses && "T19: the acquire of layer 1 missed experts that were resident before the read-ahead");
        ec_release(xc);
        ec_acquire(xc, 2, all64, E2, 1, ob);
        ec_release(xc);
        assert(ec_stats(xc).misses == s1.misses && "T19: layer 2 lost residents");
        assert(ec_check(xc) == 0);
        ec_destroy(xc);
    }

    // T20 (Y5a round 2): per-layer quota during batches. 8 layers of 64, slots for 6 layers (quota (384 - 2 * 64) / 8 = 32), passes of batch acquires
    // with the pump reading two layers ahead, as the SYCL backend does. In a warm pass every layer reads about the same number of experts: at
    // most one layer reads nothing and none reads more than 1.5 times the mean. A global LRU with batch loads at the cold end keeps the early layers
    // whole and re-reads the late ones in full.
    if (!only || only == 20) {
        enum { E3 = 64, L3 = 8, AH = 2 };
        expert_layer_spec sp3[L3];
        uint64_t off3 = 777;
        for (int l = 0; l < L3; l++) {
            sp3[l].gate_off = off3; sp3[l].gate_bytes = G2; off3 += (uint64_t)G2 * E3 + 13;
            sp3[l].up_off = off3; sp3[l].up_bytes = U2; off3 += (uint64_t)U2 * E3 + 29;
            sp3[l].down_off = off3; sp3[l].down_bytes = D2; off3 += (uint64_t)D2 * E3 + 7;
        }
        char path3[4100];
        snprintf(path3, sizeof path3, "%s.tmp3", argv[0]);
        const size_t size3 = (size_t)off3 + 8192;
        uint8_t *data3 = xmalloc(size3);
        for (size_t i = 0; i < size3; i++) data3[i] = byte_at(i);
        FILE *f3 = fopen(path3, "wb");
        if (!f3 || fwrite(data3, 1, size3, f3) != size3) die_errno("write %s", path3);
        fclose(f3);
        free(data3);
        expert_cache *xc = ec_create(p, path3, slot2 * 384, L3, E3, sp3);
        quota(xc, 1);
        expert_ptrs ob[E3];
        long reads[L3];
        for (int pass = 0; pass < 8; pass++) {
            memset(reads, 0, sizeof reads);
            int pf = 0;
            for (int il = -1; il < L3; il++) {
                if (il >= 0) {
                    if (il) ec_release(xc);
                    const uint64_t m0 = ec_stats(xc).misses;
                    ec_acquire(xc, il, all64, E3, 1, ob);
                    reads[il] += (long)(ec_stats(xc).misses - m0);
                    for (int e = 0; e < E3; e++) check_expert2(&ob[e], sp3, il, e, G2, U2, D2);
                }
                for (; pf < L3 && pf <= il + AH; pf++) {
                    const uint64_t p0 = ec_stats(xc).prefetched;
                    ec_prefetch_ahead(xc, pf, all64, E3);
                    reads[pf] += (long)(ec_stats(xc).prefetched - p0);
                }
            }
            ec_release(xc);
            assert(ec_check(xc) == 0);
        }
        long total = 0, mx = 0;
        int zero = 0;
        for (int l = 0; l < L3; l++) { total += reads[l]; if (reads[l] > mx) mx = reads[l]; zero += reads[l] == 0; }
        printf("T20 warm pass reads per layer:");
        for (int l = 0; l < L3; l++) printf(" %ld", reads[l]);
        printf(" (total %ld)\n", total);
        assert(total > 0 && zero <= 1 && "T20: more than one layer is fully cached while others re-read");
        assert(2 * mx * L3 <= 3 * total && "T20: one layer re-reads more than 1.5 times the mean");
        ec_destroy(xc);
        unlink(path3);

        // T21: single-token acquires keep the global LRU even when the quota is on. 3 layers of 4, 8 slots: layer 2 holds the coldest slot and only
        // that one (at its quota), layers 0 and 1 hold more. A single-token miss takes the coldest slot (layer 2's), not the coldest of an over-quota layer.
        xc = ec_create(p, path, slot * 8, N_LAYERS, N_EXPERTS, specs);
        quota(xc, 1);
        expert_ptrs o4[N_EXPERTS];
        int e0[1] = {0}, quad[4] = {0, 1, 2, 3}, tri[3] = {0, 1, 2}, q3[1] = {3};
        ec_acquire(xc, 2, e0, 1, 0, o4); ec_release(xc);
        ec_acquire(xc, 0, quad, 4, 0, o4); ec_release(xc);
        ec_acquire(xc, 1, tri, 3, 0, o4); ec_release(xc);
        ec_acquire(xc, 1, q3, 1, 0, o4); ec_release(xc); // a single-token miss with the cache full
        const expert_stats s5 = ec_stats(xc);
        assert(s5.evictions == 1);
        ec_acquire(xc, 0, e0, 1, 0, o4); ec_release(xc);
        assert(ec_stats(xc).hits == s5.hits + 1 && "T21: a single-token miss evicted a hot expert of an over-quota layer");
        ec_acquire(xc, 2, e0, 1, 0, o4); ec_release(xc);
        assert(ec_stats(xc).misses == s5.misses + 1 && "T21: the globally coldest expert should have been the victim");
        ec_destroy(xc);
    }

    // T22 (Y5a round 2, review low 3): an acquire of layer L that uses part of L's read-ahead frees the rest of them at once.
    if (!only || only == 22) {
        expert_cache *xc = ec_create(p, path2, slot2 * 192, L2, E2, sp2);
        expert_ptrs ob[E2];
        expect_next(xc, 1);
        ec_prefetch_ahead(xc, 1, all64, E2);
        int part[8] = {2, 4, 6, 8, 10, 12, 14, 16};
        ec_acquire(xc, 1, part, 8, 1, ob);
        assert(ec_stats(xc).slots_used == 8 && "T22: the unused read-ahead slots of the acquired layer were kept");
        ec_release(xc);
        const uint64_t ev0 = ec_stats(xc).evictions;
        ec_prefetch_ahead(xc, 2, all64, E2);
        ec_prefetch_ahead(xc, 3, all64, E2);
        assert(ec_stats(xc).evictions == ev0 && ec_stats(xc).slots_used == 8 + 64 + 64 && "T22: the freed slots were not reused by the next read-ahead");
        ec_destroy(xc);
    }

    // T23 (Y5a round 2): the quota evicts the least used expert of an over-quota layer first (ec_set_key), ties by LRU. 3 layers of 4, 8 slots, quota 1.
    if (!only || only == 23) {
        assert(ec_set_key && "T23: ec_set_key does not exist");
        expert_cache *xc = ec_create(p, path, slot * 8, N_LAYERS, N_EXPERTS, specs);
        quota(xc, 1);
        static const uint64_t h0[4] = {5, 1, 9, 3}, h1[4] = {7, 7, 7, 7};
        ec_set_key(xc, 0, h0);
        ec_set_key(xc, 1, h1);
        expert_ptrs o5[N_EXPERTS];
        for (int l = 0; l < 2; l++)
            for (int e = 0; e < 4; e++) { int id[1] = {e}; ec_acquire(xc, l, id, 1, 0, o5); ec_release(xc); }
        int z[1] = {0};
        ec_acquire(xc, 2, z, 1, 1, o5); // a batch miss with the cache full: the victim is layer 0's least used expert (1), not the coldest slot (0)
        ec_release(xc);
        const expert_stats s6 = ec_stats(xc);
        int one_[1] = {1};
        ec_acquire(xc, 0, z, 1, 0, o5); ec_release(xc);
        assert(ec_stats(xc).hits == s6.hits + 1 && "T23: the coldest expert was evicted instead of the least used one");
        ec_acquire(xc, 0, one_, 1, 0, o5); ec_release(xc);
        assert(ec_stats(xc).misses == s6.misses + 1 && "T23: the least used expert of the over-quota layer should have been the victim");
        ec_destroy(xc);
    }

    // T24 (round 3): the quota is switched on by ec_set_quota only, never by a prefetch call, and a cache with it off keeps the Y4 rule for batch
    // loads (the next victim). 3 layers of 4, 8 slots. (a) off: a batch load goes to the cold end and is the next victim, also after ec_prefetch
    // calls (the classic ec_prefetch pattern). (b) on: a batch load of a layer within its quota is kept and the globally coldest slot is the next victim.
    if (!only || only == 24) {
        for (int on = 0; on < 2; on++) {
            expert_cache *xc = ec_create(p, path, slot * 8, N_LAYERS, N_EXPERTS, specs);
            expert_ptrs o6[N_EXPERTS];
            quota(xc, on);
            if (!on) { // the classic pattern: ec_prefetch of a layer nobody uses, then batch acquires and single-token decodes
                int e1[1] = {0};
                ec_prefetch(xc, 2, e1, 1);
                ec_prefetch_wait(xc);
            }
            int quad_[4] = {0, 1, 2, 3}, tri_[3] = {0, 1, 2}, z0[1] = {0}, z3[1] = {3};
            ec_acquire(xc, 1, quad_, 4, 0, o6); ec_release(xc);
            ec_acquire(xc, 2, tri_, 3, 0, o6); ec_release(xc); // 7 slots in use (one of them layer 2's prefetched e0, already counted)
            const expert_stats a0 = ec_stats(xc);
            ec_acquire(xc, 0, z0, 1, 1, o6); ec_release(xc);      // a batch load
            ec_acquire(xc, 2, z3, 1, 0, o6); ec_release(xc);      // a single-token miss with the cache full: the victim
            const expert_stats a1 = ec_stats(xc);
            assert(a1.evictions == a0.evictions + 1);
            const uint64_t h = ec_stats(xc).hits;
            ec_acquire(xc, 0, z0, 1, 0, o6); ec_release(xc);
            const int kept = ec_stats(xc).hits == h + 1;
            if (on) assert(kept && "T24: with the quota on, a batch load within its layer's quota was taken as the next victim (a decode takes under-quota batch loads)");
            else assert(!kept && "T24: with the quota off, a batch load must be the next victim (Y4 cold-end rule)");
            ec_destroy(xc);
        }
    }

    // T25 (round 3): the quota scan never takes a protected slot, even the least used of an over-quota layer. 3 layers of 4, 8 slots, quota 1: layers 1
    // and 2 full (over quota), layer 1 heat {0, 5, 5, 5}, layer 2 heat 9; L1e0 is protected by a read-ahead call; a batch miss of layer 0 takes L1e1.
    if (!only || only == 25) {
        expert_cache *xc = ec_create(p, path, slot * 8, N_LAYERS, N_EXPERTS, specs);
        expert_ptrs o7[N_EXPERTS];
        quota(xc, 1);
        assert(ec_set_key && "T25: ec_set_key does not exist");
        static const uint64_t h1[4] = {0, 5, 5, 5}, h2[4] = {9, 9, 9, 9};
        ec_set_key(xc, 1, h1);
        ec_set_key(xc, 2, h2);
        for (int l = 1; l < 3; l++)
            for (int e = 0; e < 4; e++) { int id[1] = {e}; ec_acquire(xc, l, id, 1, 0, o7); ec_release(xc); }
        int z0[1] = {0}, z1[1] = {1};
        ec_prefetch_ahead(xc, 1, z0, 1); // L1e0 is present: protected until layer 1 is acquired
        ec_acquire(xc, 0, z0, 1, 1, o7); ec_release(xc);
        const expert_stats b0 = ec_stats(xc);
        ec_acquire(xc, 1, z0, 1, 0, o7); ec_release(xc);
        assert(ec_stats(xc).hits == b0.hits + 1 && "T25: the quota scan took a protected slot");
        ec_acquire(xc, 1, z1, 1, 0, o7); ec_release(xc);
        assert(ec_stats(xc).misses == b0.misses + 1 && "T25: L1e1 (least used unprotected) should have been the victim");
        ec_destroy(xc);
    }

    // T26 (round 3, extended in round 4): sweep. Prompt passes with the pump pattern at read-ahead depth 1-4, random routing and heat, decode tokens, shrink to the
    // minimum and regrow, from the minimum cache size (n_experts slots) up to every layer resident, odd sizes, one cache and two caches
    // (layers split by parity, as sluice splits layers over caches); ec_check and the bytes after every step. It must never die.
    if (!only || only == 26) {
        enum { SL = 6, SE = 32, SG = 700, SU = 900, SD = 1100 };
        expert_layer_spec sps[SL];
        uint64_t offs = 999;
        for (int l = 0; l < SL; l++) {
            sps[l].gate_off = offs; sps[l].gate_bytes = SG; offs += (uint64_t)SG * SE + 11;
            sps[l].up_off = offs; sps[l].up_bytes = SU; offs += (uint64_t)SU * SE + 23;
            sps[l].down_off = offs; sps[l].down_bytes = SD; offs += (uint64_t)SD * SE + 3;
        }
        char path4[4100];
        snprintf(path4, sizeof path4, "%s.tmp4", argv[0]);
        const size_t size4 = (size_t)offs + 8192;
        uint8_t *data4 = xmalloc(size4);
        for (size_t i = 0; i < size4; i++) data4[i] = byte_at(i);
        FILE *f4 = fopen(path4, "wb");
        if (!f4 || fwrite(data4, 1, size4, f4) != size4) die_errno("write %s", path4);
        fclose(f4);
        free(data4);
        static const int sizes[] = {SE, SE + 1, SE + 15, 2 * SE + 1, 3 * SE + 1, 4 * SE - 1, 5 * SE + 7, SL * SE};
        static uint64_t heat[SL][SE];
        unsigned rs = 12345;
#define RND() (rs = rs * 1103515245u + 12345u, (rs >> 8) & 0xffffff)
        const size_t sl4 = 3 * (4096 + 4096);
        long total_prefetched = 0;
        for (int seed = 0; seed < 5; seed++)
        for (int qon = 0; qon < 2; qon++)
        for (int shape = 0; shape < 2; shape++)
            for (unsigned si = 0; si < sizeof sizes / sizeof *sizes; si++)
                for (int ahead = 1; ahead <= 4; ahead++) {
                    rs = 12345u + 7919u * (unsigned)seed;
                    const int ncache = shape ? 2 : 1;
                    expert_cache *cs[2];
                    expert_layer_spec lsp[2][SL];
                    int nl[2] = {0, 0};
                    for (int gl = 0; gl < SL; gl++) { lsp[gl % ncache][nl[gl % ncache]++] = sps[gl]; }
                    for (int k = 0; k < ncache; k++) {
                        cs[k] = ec_create(p, path4, sl4 * (size_t)sizes[si], nl[k], SE, lsp[k]);
                        quota(cs[k], qon);
                    }
                    memset(heat, 0, sizeof heat);
                    if (ec_set_key) for (int gl = 0; gl < SL; gl++) ec_set_key(cs[gl % ncache], gl / ncache, heat[gl]);
                    expert_ptrs o[SE];
                    for (int prompt = 0; prompt < 2; prompt++) {
                        { // as --preload-mib: a single-expert non-batch acquire of a random layer before the pass (the order of acquires is arbitrary)
                            const int pl = (int)(RND() % SL), pe = (int)(RND() % SE);
                            ec_acquire(cs[pl % ncache], pl / ncache, &pe, 1, 0, o);
                            ec_release(cs[pl % ncache]);
                        }
                        for (int k = 0; k < ncache; k++) expect_next(cs[k], 0); // as gpu_sycl.cpp before the first pump of a batch
                        int ids[SL][SE], n[SL];
                        for (int gl = 0; gl < SL; gl++) {
                            n[gl] = 0;
                            const int keep = 50 + (int)(RND() % 51);
                            for (int e = 0; e < SE; e++) if ((int)(RND() % 100) < keep) ids[gl][n[gl]++] = e;
                            if (!n[gl]) ids[gl][n[gl]++] = 0;
                        }
                        int pf = 0, pinned = -1;
                        for (int il = -1; il < SL; il++) {
                            if (il >= 0) {
                                if (pinned >= 0) ec_release(cs[pinned]);
                                pinned = il % ncache;
                                ec_acquire(cs[pinned], il / ncache, ids[il], n[il], 1, o);
                                for (int i = 0; i < n[il]; i++) {
                                    const uint8_t *g_ = o[i].gate;
                                    const uint64_t eo = sps[il].gate_off + (uint64_t)ids[il][i] * SG;
                                    for (int b = 0; b < SG; b += 61) assert(g_[b] == byte_at(eo + (uint64_t)b) && "T26: wrong bytes");
                                    heat[il][ids[il][i]] += 1 + RND() % 50;
                                }
                            }
                            for (; pf < SL && pf <= il + ahead; pf++) {
                                int cand[SE];
                                for (int e = 0; e < SE; e++) cand[e] = e;
                                for (int e = SE - 1; e > 0; e--) { int j = (int)(RND() % (unsigned)(e + 1)), t = cand[e]; cand[e] = cand[j]; cand[j] = t; }
                                ec_prefetch_ahead(cs[pf % ncache], pf / ncache, cand, SE);
                            }
                        }
                        if (pinned >= 0) ec_release(cs[pinned]);
                        for (int k = 0; k < ncache; k++) assert(ec_check(cs[k]) == 0 && "T26: ec_check after a prompt");
                        for (int t = 0; t < 8; t++)
                            for (int gl = 0; gl < SL; gl++) {
                                int d[4], nd = 0;
                                while (nd < 4) { int e = (int)(RND() % SE), dup = 0; for (int q = 0; q < nd; q++) dup |= d[q] == e; if (!dup) d[nd++] = e; }
                                ec_acquire(cs[gl % ncache], gl / ncache, d, 4, 0, o);
                                ec_release(cs[gl % ncache]);
                            }
                        for (int k = 0; k < ncache; k++) assert(ec_check(cs[k]) == 0 && "T26: ec_check after decodes");
                        if (RND() % 3 == 0) {
                            for (int k = 0; k < ncache; k++) { ec_set_slots(cs[k], SE); assert(ec_check(cs[k]) == 0); ec_set_slots(cs[k], sizes[si]); assert(ec_check(cs[k]) == 0); }
                        }
                    }
                    for (int k = 0; k < ncache; k++) { total_prefetched += (long)ec_stats(cs[k]).prefetched; ec_destroy(cs[k]); }
                }
#undef RND
        printf("T26 sweep done, %ld experts read ahead in total\n", total_prefetched);
        unlink(path4);
    }

    // T27 (round 3): the reviewer's mechanism. A layer that gets no room must not make the call for the next layer fill the limit: the acquire of
    // layer 1 finds its slots. 6 layers of 32 (file of T26's shape rebuilt here), (a) 33 slots: layer 0 pinned, ahead(1) reads the one spare slot and ahead(2) nothing,
    // acquire(1) succeeds; (b) 96 slots: ahead(1) reads, ahead(2) cannot, and every slot read for layer 1 is still there at its acquire.
    if (!only || only == 27) {
        enum { XE = 32, XL = 3 };
        expert_layer_spec spx[XL];
        uint64_t offx = 555;
        for (int l = 0; l < XL; l++) {
            spx[l].gate_off = offx; spx[l].gate_bytes = G2; offx += (uint64_t)G2 * XE + 13;
            spx[l].up_off = offx; spx[l].up_bytes = U2; offx += (uint64_t)U2 * XE + 29;
            spx[l].down_off = offx; spx[l].down_bytes = D2; offx += (uint64_t)D2 * XE + 7;
        }
        char path5[4100];
        snprintf(path5, sizeof path5, "%s.tmp5", argv[0]);
        const size_t size5 = (size_t)offx + 8192;
        uint8_t *data5 = xmalloc(size5);
        for (size_t i = 0; i < size5; i++) data5[i] = byte_at(i);
        FILE *f5 = fopen(path5, "wb");
        if (!f5 || fwrite(data5, 1, size5, f5) != size5) die_errno("write %s", path5);
        fclose(f5);
        free(data5);
        int allx[XE];
        for (int e = 0; e < XE; e++) allx[e] = e;
        const size_t slx = 3 * (4096 + 4096);
        expert_ptrs ox[XE];
        for (int variant = 0; variant < 2; variant++) {
            expert_cache *xc = ec_create(p, path5, slx * (variant ? 96 : 33), XL, XE, spx);
            quota(xc, 1);
            ec_acquire(xc, 0, allx, XE, 1, ox);
            ec_prefetch_ahead(xc, 1, allx, XE);
            ec_prefetch_ahead(xc, 2, allx, XE);
            const expert_stats x0 = ec_stats(xc);
            ec_release(xc);
            ec_acquire(xc, 1, allx, XE, 1, ox); // must not die: "expert cache has no free slot"
            for (int e = 0; e < XE; e++) check_expert2(&ox[e], spx, 1, e, G2, U2, D2);
            ec_release(xc);
            const expert_stats x1 = ec_stats(xc);
            assert(x1.prefetch_used == x0.prefetched && "T27: slots read for layer 1 were lost");
            if (variant == 1) assert(x0.prefetched == XE && x1.misses == x0.misses && "T27b: layer 1 should have been read ahead whole and layer 2 not at all");
            assert(ec_check(xc) == 0);
            ec_destroy(xc);
        }
        unlink(path5);
    }

    // T28 (round 3): protection counts in the budget. 33 slots, layers of 32: layer 2 is resident whole, then a read-ahead call for layer 2 while
    // layer 0 is next: it may protect only what the budget allows (one expert), not all 32, or the acquire of layer 0 finds no victim.
    if (!only || only == 28) {
        enum { YE = 32, YL = 3 };
        expert_layer_spec spy[YL];
        uint64_t offy = 333;
        for (int l = 0; l < YL; l++) {
            spy[l].gate_off = offy; spy[l].gate_bytes = G2; offy += (uint64_t)G2 * YE + 13;
            spy[l].up_off = offy; spy[l].up_bytes = U2; offy += (uint64_t)U2 * YE + 29;
            spy[l].down_off = offy; spy[l].down_bytes = D2; offy += (uint64_t)D2 * YE + 7;
        }
        char path6[4100];
        snprintf(path6, sizeof path6, "%s.tmp6", argv[0]);
        const size_t size6 = (size_t)offy + 8192;
        uint8_t *data6 = xmalloc(size6);
        for (size_t i = 0; i < size6; i++) data6[i] = byte_at(i);
        FILE *f6 = fopen(path6, "wb");
        if (!f6 || fwrite(data6, 1, size6, f6) != size6) die_errno("write %s", path6);
        fclose(f6);
        free(data6);
        int ally[YE];
        for (int e = 0; e < YE; e++) ally[e] = e;
        expert_ptrs oy[YE];
        expert_cache *xc = ec_create(p, path6, 3 * (4096 + 4096) * 33, YL, YE, spy);
        quota(xc, 1);
        ec_acquire(xc, 2, ally, YE, 0, oy); ec_release(xc);
        ec_acquire(xc, 2, ally, YE, 0, oy); ec_release(xc);
        ec_prefetch_ahead(xc, 2, ally, YE); // layer 0 is next: this is a call beyond it
        ec_acquire(xc, 0, ally, YE, 1, oy);  // must not die: "expert cache has no free slot"
        for (int e = 0; e < YE; e++) check_expert2(&oy[e], spy, 0, e, G2, U2, D2);
        ec_release(xc);
        assert(ec_check(xc) == 0);
        ec_destroy(xc);
        unlink(path6);
    }

    // T29 (round 4): an out-of-order acquire. 3 layers of 32, 96 slots: layers 0 and 1 are read ahead for a pass that is then abandoned and a
    // single-expert acquire of layer 2 comes first (as --preload-mib does): it must succeed, it drops all read-ahead slots (64, counted), and a
    // full pass with read-ahead afterwards finds every slot it needs.
    if (!only || only == 29) {
        enum { QE = 32, QL = 3 };
        expert_layer_spec spq[QL];
        uint64_t offq = 777;
        for (int l = 0; l < QL; l++) {
            spq[l].gate_off = offq; spq[l].gate_bytes = G2; offq += (uint64_t)G2 * QE + 13;
            spq[l].up_off = offq; spq[l].up_bytes = U2; offq += (uint64_t)U2 * QE + 29;
            spq[l].down_off = offq; spq[l].down_bytes = D2; offq += (uint64_t)D2 * QE + 7;
        }
        char path7[4100];
        snprintf(path7, sizeof path7, "%s.tmp7", argv[0]);
        const size_t size7 = (size_t)offq + 8192;
        uint8_t *data7 = xmalloc(size7);
        for (size_t i = 0; i < size7; i++) data7[i] = byte_at(i);
        FILE *f7 = fopen(path7, "wb");
        if (!f7 || fwrite(data7, 1, size7, f7) != size7) die_errno("write %s", path7);
        fclose(f7);
        free(data7);
        int allq[QE];
        for (int e = 0; e < QE; e++) allq[e] = e;
        expert_ptrs oq[QE];
        expert_cache *xc = ec_create(p, path7, 3 * (4096 + 4096) * 96, QL, QE, spq);
        quota(xc, 1);
        assert(ec_readahead_dropped && ec_expect_next && "T29: ec_expect_next / ec_readahead_dropped do not exist");
        expect_next(xc, 0);
        ec_prefetch_ahead(xc, 0, allq, QE);
        ec_prefetch_ahead(xc, 1, allq, QE);
        assert(ec_stats(xc).prefetched == 2 * QE);
        int e5[1] = {5};
        ec_acquire(xc, 2, e5, 1, 0, oq); // out of order
        ec_release(xc);
        assert(ec_readahead_dropped(xc) == 2 * QE && "T29: the out-of-order acquire should drop the 64 read-ahead slots");
        for (int pass = 0; pass < 2; pass++) {
            expect_next(xc, 0);
            int pf = 0;
            for (int il = -1; il < QL; il++) {
                if (il >= 0) {
                    if (il) ec_release(xc);
                    ec_acquire(xc, il, allq, QE, 1, oq);
                    for (int e = 0; e < QE; e++) check_expert2(&oq[e], spq, il, e, G2, U2, D2);
                }
                for (; pf < QL && pf <= il + 2; pf++) ec_prefetch_ahead(xc, pf, allq, QE);
            }
            ec_release(xc);
            assert(ec_check(xc) == 0);
        }
        assert(ec_readahead_dropped(xc) == 2 * QE && "T29: a normal pass dropped read-ahead slots");
        ec_destroy(xc);

        // T31 (round 4, review-3 low 3): the call for the expected next acquire gets the full room n_slots - pinned - held. 64 slots, layers of 32:
        // (a) mid-pass: layer 0 pinned, the call for layer 1 reads all 32; (b) after a full pass (wrap): layer 2 read ahead and protected, then the
        // call for layer 0, which is the next acquire again, reads all 32 absent experts although 32 slots are held.
        xc = ec_create(p, path7, 3 * (4096 + 4096) * 64, QL, QE, spq);
        quota(xc, 0);
        expect_next(xc, 0);
        ec_acquire(xc, 0, allq, QE, 1, oq);
        ec_prefetch_ahead(xc, 1, allq, QE);
        assert(ec_stats(xc).prefetched == QE && "T31a: the call for the next acquire did not get the full room");
        ec_release(xc);
        ec_acquire(xc, 1, allq, QE, 0, oq); ec_release(xc);
        ec_acquire(xc, 2, allq, QE, 0, oq); ec_release(xc); // layers 1 and 2 are resident, the next acquire is layer 0 again
        const uint64_t pre0 = ec_stats(xc).prefetched;
        ec_prefetch_ahead(xc, 2, allq, QE); // beyond the next acquire: protects the 32 present experts
        ec_prefetch_ahead(xc, 0, allq, QE); // the next acquire: full room, 64 - 0 - 32
        assert(ec_stats(xc).prefetched == pre0 + QE && "T31b: after the wrap the call for layer 0 did not get the full room");
        assert(ec_check(xc) == 0);
        ec_destroy(xc);
        unlink(path7);
    }

    // T32 (round 5): the out-of-order safety net with things held. The patterns of the reviewer's stress_r4.c: (a) PRELOAD: before a pass a
    // single-expert acquire of a random layer, and NO ec_expect_next, so the pump's first calls (layers 0..depth) are made for the wrong layer and
    // acquire 0 finds read-ahead slots queued or being read and protections of later layers held; (b) MID: an out-of-order acquire of a random layer
    // in the middle of a pass, with the later layers already read ahead; (c) both. Depths 1-4, quota off and on, sizes from n_experts up (32, 33,
    // 47, odd), several seeds, 6 layers of 32; ec_check and the bytes after every step. The net must fire (dropped > 0) and nothing may die.
    if (!only || only == 32) {
        enum { ZL = 6, ZE = 32, ZG = 700, ZU = 900, ZD = 1100 };
        expert_layer_spec spz[ZL];
        uint64_t offz = 999;
        for (int l = 0; l < ZL; l++) {
            spz[l].gate_off = offz; spz[l].gate_bytes = ZG; offz += (uint64_t)ZG * ZE + 11;
            spz[l].up_off = offz; spz[l].up_bytes = ZU; offz += (uint64_t)ZU * ZE + 23;
            spz[l].down_off = offz; spz[l].down_bytes = ZD; offz += (uint64_t)ZD * ZE + 3;
        }
        char path8[4100];
        snprintf(path8, sizeof path8, "%s.tmp8", argv[0]);
        const size_t size8 = (size_t)offz + 8192;
        uint8_t *data8 = xmalloc(size8);
        for (size_t i = 0; i < size8; i++) data8[i] = byte_at(i);
        FILE *f8 = fopen(path8, "wb");
        if (!f8 || fwrite(data8, 1, size8, f8) != size8) die_errno("write %s", path8);
        fclose(f8);
        free(data8);
        static const int zsizes[] = {ZE, ZE + 1, ZE + 15, 2 * ZE + 1, 3 * ZE + 1, 4 * ZE - 1, 5 * ZE + 7, ZL * ZE};
        static uint64_t zkey[ZL][ZE];
        unsigned zs = 1;
#define ZRND() (zs = zs * 1103515245u + 12345u, (zs >> 8) & 0xffffff)
#define ZCHK(e_, l_, id_) do { const uint8_t *gp_ = (e_)->gate; const uint64_t go_ = spz[l_].gate_off + (uint64_t)(id_) * ZG; \
        for (int b_ = 0; b_ < ZG; b_ += 41) assert(gp_[b_] == byte_at(go_ + (uint64_t)b_) && "T32: wrong bytes"); } while (0)
        const size_t slz = 3 * (4096 + 4096);
        uint64_t dropped_total = 0;
        int configs = 0;
        for (int seed = 0; seed < 1; seed++)
        for (int mode = 1; mode <= 3; mode++) // bit 0 PRELOAD, bit 1 MID
        for (int qon = 0; qon < 2; qon++)
        for (unsigned si = 0; si < sizeof zsizes / sizeof *zsizes; si++)
        for (int ahead = 1; ahead <= 4; ahead++) {
            zs = 4242u + 977u * (unsigned)seed + 31u * (unsigned)si;
            expert_cache *xc = ec_create(p, path8, slz * (size_t)zsizes[si], ZL, ZE, spz);
            quota(xc, qon);
            memset(zkey, 0, sizeof zkey);
            if (ec_set_key) for (int l = 0; l < ZL; l++) ec_set_key(xc, l, zkey[l]);
            expert_ptrs o[ZE];
            for (int prompt = 0; prompt < 6; prompt++) {
                int ids[ZL][ZE], n[ZL];
                for (int l = 0; l < ZL; l++) {
                    n[l] = 0;
                    const int keep = 50 + (int)(ZRND() % 51);
                    for (int e = 0; e < ZE; e++) if ((int)(ZRND() % 100) < keep) ids[l][n[l]++] = e;
                    if (!n[l]) ids[l][n[l]++] = 0;
                }
                if (mode & 1) { // as --preload-mib: one expert of a random layer, single-token mode
                    const int pl = (int)(ZRND() % ZL), e0 = (int)(ZRND() % ZE);
                    ec_acquire(xc, pl, &e0, 1, 0, o);
                    ZCHK(&o[0], pl, e0);
                    ec_release(xc);
                }
                const int ooo = (mode & 2) ? (int)(ZRND() % ZL) : -1;
                int pf = 0;
                for (int il = -1; il < ZL; il++) {
                    if (il >= 0) {
                        if (il) ec_release(xc);
                        if (il == ooo) { // an acquire of another layer in the middle of the pass
                            const int pl = (int)(ZRND() % ZL), k = 1 + (int)(ZRND() % ZE);
                            int dd[ZE];
                            for (int e = 0; e < k; e++) dd[e] = (e * 7 + pl) % ZE; // e * 7 mod 32 is a permutation: unique ids
                            ec_acquire(xc, pl, dd, k, (int)(ZRND() % 2), o);
                            for (int e = 0; e < k; e++) ZCHK(&o[e], pl, dd[e]);
                            ec_release(xc);
                            assert(ec_check(xc) == 0 && "T32: ec_check after the out-of-order acquire");
                        }
                        ec_acquire(xc, il, ids[il], n[il], 1, o);
                        for (int i = 0; i < n[il]; i++) { ZCHK(&o[i], il, ids[il][i]); zkey[il][ids[il][i]] += 1 + ZRND() % 50; }
                    }
                    for (; pf < ZL && pf <= il + ahead; pf++) {
                        int cand[ZE];
                        for (int e = 0; e < ZE; e++) cand[e] = e;
                        for (int e = ZE - 1; e > 0; e--) { int j = (int)(ZRND() % (unsigned)(e + 1)), t = cand[e]; cand[e] = cand[j]; cand[j] = t; }
                        ec_prefetch_ahead(xc, pf, cand, ZE);
                    }
                }
                ec_release(xc);
                assert(ec_check(xc) == 0 && "T32: ec_check after the pass");
                for (int t = 0; t < 4; t++)
                    for (int l = 0; l < ZL; l++) {
                        int d[4], nd = 0;
                        while (nd < 4) { int e = (int)(ZRND() % ZE), dup = 0; for (int q = 0; q < nd; q++) dup |= d[q] == e; if (!dup) d[nd++] = e; }
                        ec_acquire(xc, l, d, 4, 0, o);
                        for (int q = 0; q < 4; q++) ZCHK(&o[q], l, d[q]);
                        ec_release(xc);
                    }
                assert(ec_check(xc) == 0 && "T32: ec_check after the decodes");
                if (ZRND() % 4 == 0) {
                    ec_set_slots(xc, ZE + (int)(ZRND() % (unsigned)(zsizes[si] - ZE + 1)));
                    assert(ec_check(xc) == 0);
                    ec_set_slots(xc, zsizes[si]);
                    assert(ec_check(xc) == 0);
                }
            }
            if (ec_readahead_dropped) dropped_total += ec_readahead_dropped(xc);
            configs++;
            ec_destroy(xc);
        }
#undef ZRND
#undef ZCHK
        printf("T32 net sweep: %d configs, %llu read-ahead slots dropped by out-of-order acquires\n", configs, (unsigned long long)dropped_total);
        assert(dropped_total > 500 && "T32: the safety net hardly fired (the case would be vacuous)");
        unlink(path8);
    }
    unlink(path2);

    // T33 (Y5f): the repack hook. Every part read from the file is hooked exactly once, on the reading thread, before the read counts as finished: the hook adds 1 to
    // each byte of the gate and up parts (so a missed hook shows as the file's byte, a second one as +2) and sleeps first (so an acquire that did not wait for the
    // hook sees the file's bytes). Single-token reads (the pool), batch reads (the reader threads), prefetch, read-ahead, hits and reloads after an eviction.
    {
        assert(ec_set_repack && ec_repacked && "T33: ec_set_repack missing");
        static _Atomic int hook_calls[3];
        expert_cache *rc = ec_create(p, path, slot * 6 + slot / 2, N_LAYERS, N_EXPERTS, specs); // 6 slots: one layer and t33_two more, so layers 1 and 2 evict each other
        assert(!ec_repacked(rc));
        ec_set_repack(rc, t33_hook, hook_calls);
        assert(ec_repacked(rc));
#define T33_CHECK(o, layer, id) t33_check(&(o), layer, id)
        expert_ptrs ro[N_EXPERTS];
        int t33_two[2] = {0, 1};
        ec_acquire(rc, 0, t33_two, 2, 0, ro); // single-token misses
        for (int i = 0; i < 2; i++) T33_CHECK(ro[i], 0, t33_two[i]);
        ec_release(rc);
        ec_acquire(rc, 1, all, N_EXPERTS, 1, ro); // a batch: reader threads
        for (int i = 0; i < N_EXPERTS; i++) T33_CHECK(ro[i], 1, all[i]);
        ec_release(rc);
        ec_acquire(rc, 0, t33_two, 2, 0, ro); // hits: not hooked again (still +1)
        for (int i = 0; i < 2; i++) T33_CHECK(ro[i], 0, t33_two[i]);
        ec_release(rc);
        ec_prefetch(rc, 2, all, N_EXPERTS); // prefetch, then the acquire waits for the reads and their hooks
        ec_acquire(rc, 2, all, N_EXPERTS, 0, ro);
        for (int i = 0; i < N_EXPERTS; i++) T33_CHECK(ro[i], 2, all[i]);
        ec_release(rc);
        expert_stats rs = ec_stats(rc);
        assert((uint64_t)(hook_calls[0] + hook_calls[1] + hook_calls[2]) == 3 * (rs.misses + rs.prefetched) && "T33: one hook call a part read");
        expect_next(rc, 0);
        ec_prefetch_ahead(rc, 1, all, N_EXPERTS); // read-ahead of an evicted layer: reloaded and hooked once more
        ec_acquire(rc, 1, all, N_EXPERTS, 0, ro);
        for (int i = 0; i < N_EXPERTS; i++) T33_CHECK(ro[i], 1, all[i]);
        ec_release(rc);
        ec_acquire(rc, 2, all, N_EXPERTS, 1, ro); // reloads after the evictions
        for (int i = 0; i < N_EXPERTS; i++) T33_CHECK(ro[i], 2, all[i]);
        ec_release(rc);
        rs = ec_stats(rc);
        assert(rs.evictions > 0 && "T33: the case evicted nothing");
        assert((uint64_t)(hook_calls[0] + hook_calls[1] + hook_calls[2]) == 3 * (rs.misses + rs.prefetched) && "T33: one hook call a part read, after reloads");
        assert(hook_calls[0] == hook_calls[1] && hook_calls[1] == hook_calls[2]);
        assert(ec_check(rc) == 0);
        ec_destroy(rc);
        // a cache that has read experts takes no hook
        expert_cache *rd = ec_create(p, path, slot * 6 + slot / 2, N_LAYERS, N_EXPERTS, specs);
        request(rd, 0, t33_two, 2, 0);
        ec_destroy(rd);
        puts("T33 repack hook ok");
    }

    pool_destroy(p);
    unlink(path);
    {   // T34: a child process with the read delay (the setting is read once, at the first read)
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) {
            setenv("SLUICE_TEST_READ_DELAY_MS", "150", 1);
            execl(argv[0], argv[0], "--nowait", (char *)NULL);
            _exit(127);
        }
        int st = 0;
        assert(pid > 0 && waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0 && "T34 child");
    }
    {   // T36: map_locked() leaves MADV_HUGEPAGE off by default; map_locked_opt(, 1) and SLUICE_TEST_HUGE_MAP=1 set hg.
        const size_t sz = (size_t)4 << 20;
        void *a = map_locked(sz);
        assert(!smaps_has_flag(a, "hg") && "map_locked() must not set hg by default");
        munmap(a, sz);
        void *b = map_locked_opt(sz, 1);
        assert(smaps_has_flag(b, "hg") && "map_locked_opt(, 1) must set hg");
        munmap(b, sz);
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) {
            setenv("SLUICE_TEST_HUGE_MAP", "1", 1);
            execl(argv[0], argv[0], "--huge-map", (char *)NULL);
            _exit(127);
        }
        int st = 0;
        assert(pid > 0 && waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0 && "T36 child");
        puts("T36 map_locked huge pages off by default ok");
    }
    {   // T37: read_full_dontneed() + fd_drop_cache() verify data integrity and drop page cache.
        char fp[4096];
        snprintf(fp, sizeof fp, "%s.fadv.tmp", argv[0]);
        const size_t fsz = (size_t)16 << 20, foff = 1234, len = fsz - 2345;
        uint8_t *buf = xmalloc(fsz);
        for (size_t i = 0; i < fsz; i++) buf[i] = byte_at(i);
        int fd = open(fp, O_CREAT | O_TRUNC | O_RDWR, 0600);
        assert(fd >= 0);
        for (size_t w = 0; w < fsz; ) {
            const ssize_t r = write(fd, buf + w, fsz - w);
            assert(r > 0);
            w += (size_t)r;
        }
        close(fd);
        memset(buf, 0, fsz);
        fd = open(fp, O_RDONLY);
        assert(fd >= 0);
        read_full_dontneed(fd, buf, len, foff);
        check(buf, foff, len);
        fd_drop_cache(fd, 0, 0);
        void *map = mmap(NULL, fsz, PROT_READ, MAP_SHARED, fd, 0);
        assert(map != MAP_FAILED);
        const size_t npages = fsz / 4096;
        unsigned char *vec = xmalloc(npages);
        assert(mincore(map, fsz, vec) == 0);
        size_t res = 0;
        for (size_t i = 0; i < npages; i++) res += (vec[i] & 1);
        munmap(map, fsz);
        free(vec);
        free(buf);
        close(fd);
        unlink(fp);
        printf("T37 read_full_dontneed + fd_drop_cache: %zu of %zu pages resident\n", res, npages);
        assert(res <= 2 && "T37: expected page cache to be dropped");
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) {
            setenv("SLUICE_TEST_NO_FADVISE", "1", 1);
            execl(argv[0], argv[0], "--no-fadvise", (char *)NULL);
            _exit(127);
        }
        int st = 0;
        assert(pid > 0 && waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0 && "T37 child");
        puts("T37 read_full_dontneed ok");
    }
    puts("PASS");
    return 0;
}
