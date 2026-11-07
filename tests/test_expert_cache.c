// Expert cache behavior on a small synthetic model file. No model needed.
#define _GNU_SOURCE
#include "expert_cache.h"
#include "util.h"

#include <assert.h>
#include <fcntl.h>
#include <stdint.h>
#include <string.h>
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

static void check_expert(const expert_ptrs *e, int layer, int id) {
    check(e->gate, specs[layer].gate_off + (uint64_t)id * GATE, GATE);
    check(e->up, specs[layer].up_off + (uint64_t)id * UP, UP);
    check(e->down, specs[layer].down_off + (uint64_t)id * DOWN, DOWN);
}

static void request(expert_cache *c, int layer, const int *ids, int n, int batch) {
    expert_ptrs out[N_EXPERTS];
    ec_acquire(c, layer, ids, n, batch, out);
    for (int i = 0; i < n; i++) check_expert(&out[i], layer, ids[i]);
    ec_release(c);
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

    pool_destroy(p);
    unlink(path);
    puts("PASS");
    return 0;
}
