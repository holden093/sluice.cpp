// The expert cache with a schedule that revisits a layer: 5 visits of 4 layers, 0 1 2 1 3 (layer 1 twice). Requests name a visit (the order: what an
// acquire waits for and drops, what is expected next, what read-ahead is held for) and the visit's layer gives the weights, the slot map and the quota
// identity. No model needed. Usage: test_expert_visits (writes <argv[0]>.tmp)
#define _GNU_SOURCE
#include "expert_cache.h"
#include "util.h"

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

// A repack hook that only sleeps: every read takes at least SLOW_MS, so an acquire that does not wait for reads it needs returns before the bytes are there.
enum { SLOW_MS = 200 };
static void slow_hook(void *ctx, int layer, int part, uint8_t *data, size_t bytes) {
    (void)ctx; (void)layer; (void)part; (void)data; (void)bytes;
    usleep(SLOW_MS * 1000);
}

enum { N_LAYERS = 4, N_EXPERTS = 4, N_VISITS = 5, GATE = 5000, UP = 6000, DOWN = 7000 };
static const int VL[N_VISITS] = {0, 1, 2, 1, 3}; // the layer of each visit

static uint8_t byte_at(uint64_t off) { return (uint8_t)(off * 2654435761u >> 13); }
static expert_layer_spec specs[N_LAYERS];

static void check(const uint8_t *p, uint64_t off, size_t n) {
    for (size_t i = 0; i < n; i += 97)
        if (p[i] != byte_at(off + i)) die("wrong byte at file offset %llu", (unsigned long long)(off + i));
}

static void check_expert(const expert_ptrs *e, int layer, int id) {
    check(e->gate, specs[layer].gate_off + (uint64_t)id * GATE, GATE);
    check(e->up, specs[layer].up_off + (uint64_t)id * UP, UP);
    check(e->down, specs[layer].down_off + (uint64_t)id * DOWN, DOWN);
}

// acquire visit v for ids, check the bytes of the visit's layer, release
static void visit(expert_cache *c, int v, const int *ids, int n, int in_batch) {
    expert_ptrs out[N_EXPERTS];
    ec_acquire(c, v, ids, n, in_batch, out);
    for (int i = 0; i < n; i++) check_expert(&out[i], VL[v], ids[i]);
    ec_release(c);
}

static expert_cache *make(pool *p, const char *path, int slots) {
    const size_t slot = 3 * (8192 + 4096);
    expert_cache *c = ec_create_visits(p, path, slot * (size_t)slots + slot / 2, N_LAYERS, N_EXPERTS, specs, N_VISITS, VL);
    assert(ec_n_visits(c) == N_VISITS && ec_stats(c).slots == slots);
    return c;
}

int main(int argc, char **argv) {
    (void)argc;
    char path[4096];
    snprintf(path, sizeof path, "%s.tmp", argv[0]);
    uint64_t off = 1234;
    for (int l = 0; l < N_LAYERS; l++) {
        specs[l].gate_off = off; specs[l].gate_bytes = GATE; off += GATE * N_EXPERTS + 17;
        specs[l].up_off = off; specs[l].up_bytes = UP; off += UP * N_EXPERTS + 33;
        specs[l].down_off = off; specs[l].down_bytes = DOWN; off += DOWN * N_EXPERTS + 5;
    }
    const size_t size = (size_t)off + 8192;
    uint8_t *data = xmalloc(size);
    for (size_t i = 0; i < size; i++) data[i] = byte_at(i);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(data, 1, size, f) != size) die_errno("write %s", path);
    fclose(f);
    free(data);
    pool *p = pool_create(2);
    const int all[4] = {0, 1, 2, 3}, some[2] = {0, 1}, rest[2] = {2, 3};

    // 1. a pass in schedule order, twice (the second wraps): bytes of the visit's layer, no out-of-order acquire, and the revisit of layer 1 hits
    {
        expert_cache *c = make(p, path, 16);
        for (int pass = 0; pass < 2; pass++)
            for (int v = 0; v < N_VISITS; v++) visit(c, v, all, 4, 0);
        const expert_stats st = ec_stats(c);
        assert(ec_readahead_dropped(c) == 0);
        assert(st.misses == 16 && st.hits == 40 - 16); // 4 layers x 4 experts read once; the revisit and the second pass are hits
        assert(ec_check(c) == 0);
        ec_destroy(c);
        puts("expert visits: a pass over 0 1 2 1 3 (and again, wrapping) reads each expert of each layer once; the revisit of layer 1 hits; no acquire out of order");
    }

    // 2. expect follows visits: with read-ahead held for the next visits, acquiring in visit order drops none (an expect computed from the layer would be 2
    //    after visit 3, not visit 4)
    {
        expert_cache *c = make(p, path, 16);
        ec_expect_next(c, 0);
        visit(c, 0, all, 4, 1);
        ec_prefetch_ahead(c, 4, all, 4); // layer 3, held for visit 4
        visit(c, 1, all, 4, 1);
        visit(c, 2, all, 4, 1);
        visit(c, 3, all, 4, 1);
        assert(ec_readahead_dropped(c) == 0);
        visit(c, 4, all, 4, 1); // the visit after visit 3 (layer 1) is expected, though layer 1 + 1 is layer 2
        assert(ec_readahead_dropped(c) == 0);
        assert(ec_stats(c).prefetch_used == 4);
        assert(ec_check(c) == 0);
        ec_destroy(c);
        puts("expert visits: expect follows the visit (after the revisit of layer 1 comes visit 4): read-ahead held for it is used, none dropped");
    }

    // 3. read-ahead held for the revisit survives the earlier visit of the same layer, and is used by the revisit
    {
        expert_cache *c = make(p, path, 16);
        ec_expect_next(c, 0);
        visit(c, 0, all, 4, 1);
        ec_prefetch_ahead(c, 3, rest, 2); // experts 2 and 3 of layer 1, held for visit 3
        ec_prefetch_wait(c);
        assert(ec_stats(c).prefetched == 2);
        visit(c, 1, some, 2, 1); // visit 1 is layer 1 too, but wants experts 0 and 1: the slots held for visit 3 stay
        assert(ec_readahead_dropped(c) == 0);
        visit(c, 2, all, 4, 1);
        const expert_stats before = ec_stats(c);
        visit(c, 3, rest, 2, 1);
        const expert_stats after = ec_stats(c);
        assert(after.misses == before.misses && after.hits == before.hits + 2); // both were read ahead
        assert(after.prefetch_used - before.prefetch_used == 2 && ec_stats(c).prefetch_used == 2);
        assert(ec_readahead_dropped(c) == 0 && ec_check(c) == 0);
        ec_destroy(c);
        puts("expert visits: the experts read ahead for the revisit survive the earlier visit of the same layer and are the revisit's hits");
    }

    // 4. the quota weighs visits: layer 1 (two of five visits) keeps a bigger share than the others
    {
        expert_cache *c = make(p, path, 16); // 16 - 2 * 4 = 8 slots to share
        assert(ec_layer_quota(c, 0) == 8 / 5 && ec_layer_quota(c, 2) == 8 / 5 && ec_layer_quota(c, 3) == 8 / 5);
        assert(ec_layer_quota(c, 1) == 8 * 2 / 5);
        assert(ec_layer_quota(c, 1) == 3 && ec_layer_quota(c, 0) == 1);
        ec_destroy(c);
        expert_cache *tiny = make(p, path, 9); // 9 - 8 = 1 slot: every layer's quota is at least 1
        for (int l = 0; l < N_LAYERS; l++) assert(ec_layer_quota(tiny, l) >= 1);
        ec_destroy(tiny);
        // with every layer visited once the share is the plain one
        expert_cache *plain = ec_create(p, path, 3 * (8192 + 4096) * 16 + 3 * (8192 + 4096) / 2, N_LAYERS, N_EXPERTS, specs);
        assert(ec_layer_quota(plain, 0) == 8 / 4 && ec_layer_quota(plain, 3) == 8 / 4);
        ec_destroy(plain);
        puts("expert visits: the quota of a layer is its visits' share (layer 1: 3 slots, the others 1; one visit each: 8 / 4)");
    }

    // 5. an acquire out of order (visit 3 first) is the safety net: it waits for everything and drops what was read ahead, and the pass goes on
    {
        expert_cache *c = make(p, path, 16);
        ec_expect_next(c, 0);
        ec_prefetch_ahead(c, 2, all, 4);
        visit(c, 3, some, 2, 1);
        assert(ec_readahead_dropped(c) > 0);
        visit(c, 4, all, 4, 1);
        visit(c, 0, all, 4, 1);
        assert(ec_check(c) == 0);
        ec_destroy(c);
        puts("expert visits: an acquire out of visit order drops the read-ahead slots (counted) and the pass goes on");
    }
    // 6. protection follows visits: layer 1 is visited at 1 and 4 of 0 1 2 3 1; its resident experts are protected for visit 1 and then for visit 4 (read ahead from
    //    the start of a second pass) and must still be there when visit 4 comes, whatever the loads of visits 2 and 3 take
    {
        static const int VL2[5] = {0, 1, 2, 3, 1};
        const size_t slot = 3 * (8192 + 4096);
        expert_cache *c = ec_create_visits(p, path, slot * 12 + slot / 2, N_LAYERS, N_EXPERTS, specs, 5, VL2);
        assert(ec_stats(c).slots == 12);
        expert_ptrs out[N_EXPERTS];
        const int ids[5][4] = {{0, 1}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1}, {0, 1, 2, 3}};
        const int n[5] = {2, 4, 4, 2, 4};
        for (int v = 0; v < 5; v++) { // pass 1: 2 + 4 + 4 + 2 = 12 slots, nothing evicted
            ec_acquire(c, v, ids[v], n[v], 0, out);
            for (int i = 0; i < n[v]; i++) check_expert(&out[i], VL2[v], ids[v][i]);
            ec_release(c);
        }
        assert(ec_stats(c).evictions == 0);
        ec_expect_next(c, 0);
        ec_prefetch_ahead(c, 1, all, 4); // layer 1's resident experts, held for visit 1 ...
        ec_prefetch_ahead(c, 4, all, 4); // ... and for visit 4
        // pass 2, visits 0 1 2 as hits; visit 1 touches only experts 0 and 1 of layer 1, so 2 and 3 stay the coldest, and only their protection keeps them
        const int ids2[3][4] = {{0, 1}, {0, 1}, {0, 1, 2, 3}};
        const int n2[3] = {2, 2, 4};
        for (int v = 0; v < 3; v++) {
            ec_acquire(c, v, ids2[v], n2[v], 0, out);
            ec_release(c);
        }
        const int l3[4] = {0, 1, 2, 3};
        ec_acquire(c, 3, l3, 4, 0, out); // two hits and two misses: two victims, which must not be layer 1's protected experts
        for (int i = 0; i < 4; i++) check_expert(&out[i], 3, l3[i]);
        ec_release(c);
        const expert_stats before = ec_stats(c);
        ec_acquire(c, 4, all, 4, 0, out);
        for (int i = 0; i < 4; i++) check_expert(&out[i], 1, all[i]);
        ec_release(c);
        assert(ec_stats(c).misses == before.misses && ec_stats(c).hits == before.hits + 4);
        assert(ec_readahead_dropped(c) == 0 && ec_check(c) == 0);
        ec_destroy(c);
        puts("expert visits: resident experts held for the revisit stay protected through the visits in between (and through the earlier visit's acquire)");
    }

    // 7. waits follow visits: with every read taking 200 ms, the revisit's acquire waits for the reads held for it (right bytes), and the earlier visit of the same
    //    layer does not wait for them
    {
        expert_cache *c = make(p, path, 16);
        ec_set_repack(c, slow_hook, NULL);
        ec_expect_next(c, 0);
        expert_ptrs out[N_EXPERTS];
        ec_acquire(c, 0, some, 2, 1, out);
        ec_release(c);
        ec_acquire(c, 1, some, 2, 1, out); // layer 1 experts 0 and 1: two slow reads
        ec_release(c);
        ec_expect_next(c, 3);
        ec_prefetch_ahead(c, 3, rest, 2); // layer 1 experts 2 and 3, held for visit 3: slow reads in flight
        ec_acquire(c, 3, rest, 2, 1, out); // the revisit, at once: it waits for its reads, and then the bytes are right
        for (int i = 0; i < 2; i++) check_expert(&out[i], 1, rest[i]);
        ec_release(c);
        assert(ec_readahead_dropped(c) == 0);
        double t;
        ec_destroy(c);
        // the visit before the revisit, of the same layer, does not wait for the reads held for the revisit
        expert_cache *d = make(p, path, 16);
        ec_set_repack(d, slow_hook, NULL);
        ec_expect_next(d, 0);
        ec_acquire(d, 0, some, 2, 1, out);
        ec_release(d);
        ec_acquire(d, 1, some, 2, 1, out);
        ec_release(d);
        ec_acquire(d, 2, some, 2, 1, out);
        ec_release(d);
        ec_prefetch_ahead(d, 3, rest, 2);
        ec_expect_next(d, 1);
        t = now();
        ec_acquire(d, 1, some, 2, 1, out); // layer 1's experts 0 and 1 are resident: hits; the slow reads of visit 3 are not waited for
        ec_release(d);
        const double hit = now() - t;
        if (hit > SLOW_MS * 1e-3 * 0.5) {
            fprintf(stderr, "an acquire of visit 1 waited %.0f ms for reads held for visit 3\n", hit * 1e3);
            return 1;
        }
        ec_prefetch_wait(d);
        ec_destroy(d);
        puts("expert visits: an acquire waits for the reads of its own visit and the earlier ones only (200 ms reads: the revisit gets its bytes, the earlier visit of the layer does not wait)");
    }
    // 8. the memory accessor (E5.1): the cache reports what it allocated and what is resident; reads raise the resident part, a shrink gives it back
    {
        expert_cache *c = make(p, path, 16);
        size_t alloc0, touched0, alloc1, touched1, alloc2, touched2;
        ec_mem_usage(c, &alloc0, &touched0);
        assert(alloc0 > 0 || ec_pieces(c).shared); // the plain mode holds its whole region from the start; shared pieces come when a slot needs them
        assert(touched0 <= alloc0 || alloc0 == 0);
        for (int v = 0; v < N_VISITS; v++) visit(c, v, all, 4, 0);
        ec_mem_usage(c, &alloc1, &touched1);
        assert(alloc1 >= alloc0 && touched1 <= alloc1 && touched1 > touched0);
        assert(touched1 >= (size_t)ec_stats(c).slots_used * 4096); // each used slot holds at least its pages
        ec_set_slots(c, 8);
        ec_flush_frees(c);
        ec_mem_usage(c, &alloc2, &touched2);
        assert(touched2 < touched1 && touched2 <= alloc2); // the freed slots' memory is no longer counted
        ec_destroy(c);
        puts("expert visits: ec_mem_usage reports allocated and resident bytes; reads raise the resident part and a shrink gives it back");
    }
    // 9. idle release (E5.2): pinned experts refuse it cleanly, the floor is one layer's experts, a second release is refused, the regrow restores the size and
    //    the bytes read afterwards are right
    {
        expert_cache *c = make(p, path, 16);
        for (int v = 0; v < N_VISITS; v++) visit(c, v, all, 4, 0);
        assert(ec_stats(c).slots == 16);
        expert_ptrs out[N_EXPERTS];
        ec_acquire(c, 0, all, 4, 0, out); // pinned
        assert(ec_n_pinned(c) == 4 && ec_idle_release(c, 0) == -1 && !ec_released(c) && ec_stats(c).slots == 16); // refused, nothing changed
        ec_release(c);
        assert(ec_n_pinned(c) == 0);
        const int freed = ec_idle_release(c, 0); // the floor 0 is raised to one layer's experts
        assert(freed >= 0 && ec_released(c) && ec_stats(c).slots == N_EXPERTS);
        assert(ec_idle_release(c, 0) == -1); // already released
        size_t a_low, t_low, a_full, t_full;
        ec_mem_usage(c, &a_low, &t_low);
        ec_regrow_begin(c, 0);
        ec_regrow_wait(c);
        assert(!ec_released(c) && ec_stats(c).slots == 16 && ec_check(c) == 0);
        ec_mem_usage(c, &a_full, &t_full);
        assert(a_full >= a_low);
        for (int v = 0; v < N_VISITS; v++) visit(c, v, all, 4, 0); // the weights read after the regrow are the file's
        ec_regrow_begin(c, 0); // not released: nothing happens
        ec_regrow_wait(c);
        assert(ec_stats(c).slots == 16);
        // a capped regrow (the governor's budget) restores at most that many slots, and the cache can be released again after a regrow
        assert(ec_idle_release(c, 0) >= 0 && ec_stats(c).slots == N_EXPERTS);
        ec_regrow_begin(c, 8);
        ec_regrow_wait(c);
        assert(!ec_released(c) && ec_stats(c).slots == 8 && ec_check(c) == 0);
        for (int v = 0; v < N_VISITS; v++) visit(c, v, all, 4, 0);
        assert(ec_idle_release(c, 0) >= 0 && ec_released(c) && ec_stats(c).slots == N_EXPERTS);
        ec_regrow_begin(c, 100); // a cap above the size before the release changes nothing: back to 8
        ec_regrow_wait(c);
        assert(ec_stats(c).slots == 8);
        ec_destroy(c);
        puts("expert visits: idle release: refused while experts are pinned, floor = one layer's experts, a second release refused, regrow restores 16 slots and reads are right");
    }
    pool_destroy(p);
    unlink(path);
    puts("expert_visits: PASS");
    return 0;
}
