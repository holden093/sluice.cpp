// Expert cache behavior on a small synthetic model file. No model needed.
#define _GNU_SOURCE
#include "expert_cache.h"
#include "util.h"

#include <assert.h>
#include <fcntl.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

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

int main(int argc, char **argv) {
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
    size_t res14_0 = resident_pages(p14);
    ec_prefetch(p14, 1, hot, 2);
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
    unlink(path2);

    pool_destroy(p);
    unlink(path);
    puts("PASS");
    return 0;
}
