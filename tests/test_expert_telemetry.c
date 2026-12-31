// Tests for opt-in zero-overhead expert residency & routing telemetry.
#define _GNU_SOURCE
#include "expert_cache.h"
#include "model.h"
#include "util.h"

#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { N_LAYERS = 4, N_EXPERTS = 6, GATE = 4096, UP = 4096, DOWN = 4096 };

static uint8_t byte_at(uint64_t off) { return (uint8_t)(off * 2654435761u >> 13); }

static expert_layer_spec specs[N_LAYERS];
static char g_path[4096];

static void setup_model_file(const char *argv0) {
    snprintf(g_path, sizeof g_path, "%s.telem.tmp", argv0);
    uint64_t off = 1024;
    for (int l = 0; l < N_LAYERS; l++) {
        specs[l].gate_off = off; specs[l].gate_bytes = GATE; off += (uint64_t)GATE * N_EXPERTS + 64;
        specs[l].up_off = off;   specs[l].up_bytes = UP;     off += (uint64_t)UP * N_EXPERTS + 64;
        specs[l].down_off = off; specs[l].down_bytes = DOWN; off += (uint64_t)DOWN * N_EXPERTS + 64;
    }
    const size_t size = (size_t)off + 8192;
    uint8_t *buf = xmalloc(size);
    for (size_t i = 0; i < size; i++) buf[i] = byte_at(i);
    FILE *f = fopen(g_path, "wb");
    if (!f || fwrite(buf, 1, size, f) != size) die_errno("write %s", g_path);
    fclose(f);
    free(buf);
}

static size_t slot_sz(void) {
    return 3 * (4096 + 4096); // aligned up to 4096 + one alignment sector per part
}

static void assert_all_valid(const ec_expert_snapshot *s, int n_layers, int n_experts) {
    assert(s->n_layers == n_layers);
    assert(s->n_experts == n_experts);
    assert(s->slots_total >= n_experts);
    assert(s->slots_used >= 0 && s->slots_used <= s->slots_total);
    const size_t total = (size_t)n_layers * (size_t)n_experts;
    for (size_t i = 0; i < total; i++) {
        assert(s->tier[i] <= EC_TIER_PINNED);
    }
}

typedef struct {
    expert_cache *c;
    atomic_int stop;
    atomic_uint iters;
} stress_ctx;

static void *worker_fn(void *arg) {
    stress_ctx *ctx = arg;
    expert_cache *c = ctx->c;
    expert_ptrs out[N_EXPERTS];
    unsigned int iter = 0;
    const int full = N_LAYERS * N_EXPERTS;

    while (iter < 200u || !atomic_load_explicit(&ctx->stop, memory_order_relaxed)) {
        const int l = (int)(iter % N_LAYERS);
        const int e0 = (int)((iter * 3u) % N_EXPERTS);
        const int e1 = (int)((e0 + 1) % N_EXPERTS);
        int ids[2] = {e0, e1};

        ec_acquire(c, l, ids, 2, (iter & 1u) != 0, out);
        ec_release(c);

        if ((iter % 5u) == 0u) {
            const int nl = (l + 1) % N_LAYERS;
            int pf[3] = {0, 2, 4};
            ec_prefetch(c, nl, pf, 3);
            ec_prefetch_wait(c);
        }
        if ((iter % 17u) == 0u) {
            ec_set_slots(c, N_EXPERTS + (int)(iter % (unsigned int)(full - N_EXPERTS + 1)));
        }
        if ((iter % 31u) == 0u) {
            (void)ec_idle_release(c, N_EXPERTS);
            ec_regrow_begin(c, full);
            ec_regrow_wait(c);
        }
        iter++;
        atomic_store_explicit(&ctx->iters, iter, memory_order_relaxed);
    }
    return NULL;
}

static void *reader_fn(void *arg) {
    stress_ctx *ctx = arg;
    expert_cache *c = ctx->c;
    const size_t total = N_LAYERS * N_EXPERTS;
    uint8_t tier[N_LAYERS * N_EXPERTS];
    uint32_t routed[N_LAYERS * N_EXPERTS];
    uint32_t misses[N_LAYERS * N_EXPERTS];
    unsigned int r = 0;

    while (r < 2000u || atomic_load_explicit(&ctx->iters, memory_order_relaxed) < 200u) {
        if ((r % 13u) == 0u) ec_set_telemetry(c, 1);
        else if ((r % 29u) == 0u) ec_set_telemetry(c, 0);

        const int with_counts = (r % 3u) != 0u;
        ec_expert_snapshot snap = {
            .tier = tier,
            .routed = with_counts ? routed : NULL,
            .misses = with_counts ? misses : NULL,
        };
        assert(ec_expert_map_snapshot(c, &snap, total, (r % 7u) == 0u) == 0);
        assert_all_valid(&snap, N_LAYERS, N_EXPERTS);
        r++;
    }
    atomic_store_explicit(&ctx->stop, 1, memory_order_release);
    return NULL;
}

static void test_null_guards(void) {
    assert(ec_telemetry_enabled(NULL) == 0);
    ec_set_telemetry(NULL, 1);
    ec_set_telemetry(NULL, 0);
    uint8_t tier[4];
    ec_expert_snapshot s = {.tier = tier};
    assert(ec_expert_map_snapshot(NULL, &s, 4, 0) == -1);

    model_set_expert_telemetry(NULL, 1);
    assert(model_expert_telemetry_enabled(NULL) == 0);
    int nl = 99, ne = 99;
    model_expert_dims(NULL, &nl, &ne);
    assert(nl == 0 && ne == 0);
    model_expert_dims(NULL, NULL, NULL);
    assert(model_expert_map_snapshot(NULL, &s, 4, 0) == -1);
}

int main(int argc, char **argv) {
    (void)argc;
    test_null_guards();
    setup_model_file(argv[0]);

    pool *p = pool_create(2);
    const size_t total = N_LAYERS * N_EXPERTS;
    const size_t sl = slot_sz();
    uint8_t tier[N_LAYERS * N_EXPERTS];
    uint32_t routed[N_LAYERS * N_EXPERTS];
    uint32_t misses[N_LAYERS * N_EXPERTS];
    expert_ptrs out[N_EXPERTS];

    expert_cache *c = ec_create(p, g_path, sl * total, N_LAYERS, N_EXPERTS, specs);

    // Invalid snapshot args rejected.
    ec_expert_snapshot bad = {.tier = NULL};
    assert(ec_expert_map_snapshot(c, &bad, total, 0) == -1);
    assert(ec_expert_map_snapshot(c, NULL, total, 0) == -1);
    ec_expert_snapshot small = {.tier = tier};
    assert(ec_expert_map_snapshot(c, &small, total - 1, 0) == -1);

    // (1) Off by default: acquires produce zero routed/misses writes.
    assert(ec_telemetry_enabled(c) == 0);
    int l0_init[2] = {0, 1};
    ec_acquire(c, 0, l0_init, 2, 0, out);
    ec_release(c);
    ec_acquire(c, 0, l0_init, 2, 0, out);
    ec_release(c);

    ec_expert_snapshot snap = {.tier = tier, .routed = routed, .misses = misses};
    memset(routed, 0xaa, sizeof routed);
    memset(misses, 0xaa, sizeof misses);
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    assert_all_valid(&snap, N_LAYERS, N_EXPERTS);
    for (size_t i = 0; i < total; i++) {
        assert(routed[i] == 0u);
        assert(misses[i] == 0u);
    }

    // (2) Toggle on -> existing cached experts immediately report EC_TIER_RAM, uncached EC_TIER_NVME.
    ec_set_telemetry(c, 1);
    assert(ec_telemetry_enabled(c) == 1);
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    assert(snap.slots_used == 2 && snap.slots_total == (int)total);
    assert(tier[0 * N_EXPERTS + 0] == EC_TIER_RAM);
    assert(tier[0 * N_EXPERTS + 1] == EC_TIER_RAM);
    for (size_t i = 2; i < total; i++) assert(tier[i] == EC_TIER_NVME);

    // (3) Pinned -> EC_TIER_PINNED, released -> EC_TIER_RAM, prefetched -> EC_TIER_PREFETCH,
    // dropped prefetch -> EC_TIER_NVME, exact hit/miss counts, reset=0 preserves, reset=1 clears.
    int l0_mix[2] = {0, 2}; // 0 hit, 2 miss
    ec_acquire(c, 0, l0_mix, 2, 0, out);
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    assert(snap.slots_used == 3);
    assert(tier[0] == EC_TIER_PINNED);
    assert(tier[1] == EC_TIER_RAM);
    assert(tier[2] == EC_TIER_PINNED);
    assert(tier[3] == EC_TIER_NVME);
    assert(routed[0] == 1u && misses[0] == 0u);
    assert(routed[1] == 0u && misses[1] == 0u);
    assert(routed[2] == 1u && misses[2] == 1u);
    ec_release(c);

    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    assert(tier[0] == EC_TIER_RAM && tier[2] == EC_TIER_RAM);

    int l1_pf[3] = {1, 2, 3};
    ec_prefetch(c, 1, l1_pf, 3);
    ec_prefetch_wait(c);
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    assert(snap.slots_used == 6);
    assert(tier[1 * N_EXPERTS + 1] == EC_TIER_PREFETCH);
    assert(tier[1 * N_EXPERTS + 2] == EC_TIER_PREFETCH);
    assert(tier[1 * N_EXPERTS + 3] == EC_TIER_PREFETCH);
    assert(tier[1 * N_EXPERTS + 0] == EC_TIER_NVME);

    // Acquire only expert 1 from layer 1: hits prefetched slot, drops unused 2 and 3.
    int l1_one[1] = {1};
    ec_acquire(c, 1, l1_one, 1, 0, out);
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    assert(snap.slots_used == 4);
    assert(tier[1 * N_EXPERTS + 1] == EC_TIER_PINNED);
    assert(tier[1 * N_EXPERTS + 2] == EC_TIER_NVME);
    assert(tier[1 * N_EXPERTS + 3] == EC_TIER_NVME);
    assert(routed[1 * N_EXPERTS + 1] == 1u && misses[1 * N_EXPERTS + 1] == 0u);
    ec_release(c);

    // reset=0 preserves counts.
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    assert(routed[0] == 1u && routed[2] == 1u && misses[2] == 1u);
    assert(routed[1 * N_EXPERTS + 1] == 1u);

    // (4) Enabling twice while on does NOT wipe counts.
    ec_set_telemetry(c, 1);
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    assert(routed[0] == 1u && routed[2] == 1u && misses[2] == 1u && routed[1 * N_EXPERTS + 1] == 1u);

    // reset=1 returns current counts and clears them.
    assert(ec_expert_map_snapshot(c, &snap, total, 1) == 0);
    assert(routed[0] == 1u && routed[2] == 1u && misses[2] == 1u && routed[1 * N_EXPERTS + 1] == 1u);
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    for (size_t i = 0; i < total; i++) assert(routed[i] == 0u && misses[i] == 0u);

    // Accumulate again, toggle off, do acquires (must not record), toggle back on (must reset).
    ec_acquire(c, 0, l0_init, 2, 0, out);
    ec_release(c);
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    assert(routed[0] == 1u && routed[1] == 1u);

    ec_set_telemetry(c, 0);
    assert(ec_telemetry_enabled(c) == 0);
    ec_acquire(c, 2, l0_init, 2, 0, out);
    ec_release(c);
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    assert(routed[0] == 1u && routed[2 * N_EXPERTS + 0] == 0u && misses[2 * N_EXPERTS + 0] == 0u);

    ec_set_telemetry(c, 1);
    assert(ec_telemetry_enabled(c) == 1);
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    for (size_t i = 0; i < total; i++) assert(routed[i] == 0u && misses[i] == 0u);

    // Optional NULL routed/misses pointers.
    ec_expert_snapshot tier_only = {.tier = tier, .routed = NULL, .misses = NULL};
    assert(ec_expert_map_snapshot(c, &tier_only, total, 1) == 0);
    assert_all_valid(&tier_only, N_LAYERS, N_EXPERTS);

    // (5) ec_set_slots shrink, ec_idle_release, ec_regrow_begin, ec_regrow_wait.
    int all6[N_EXPERTS] = {0, 1, 2, 3, 4, 5};
    for (int l = 0; l < N_LAYERS; l++) {
        ec_acquire(c, l, all6, N_EXPERTS, 0, out);
        ec_release(c);
    }
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    assert(snap.slots_used == (int)total && snap.slots_total == (int)total);

    ec_set_slots(c, 2 * N_EXPERTS);
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    assert(snap.slots_total == 2 * N_EXPERTS && snap.slots_used == 2 * N_EXPERTS);
    int ram_count = 0;
    for (size_t i = 0; i < total; i++) {
        assert(tier[i] == EC_TIER_RAM || tier[i] == EC_TIER_NVME);
        ram_count += (tier[i] == EC_TIER_RAM);
    }
    assert(ram_count == 2 * N_EXPERTS);

    assert(ec_idle_release(c, N_EXPERTS) == 0); // non-shared cache returns 0 pieces freed
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    assert(snap.slots_total == N_EXPERTS && snap.slots_used == N_EXPERTS);
    ram_count = 0;
    for (size_t i = 0; i < total; i++) ram_count += (tier[i] == EC_TIER_RAM);
    assert(ram_count == N_EXPERTS);

    // ec_idle_release saved rel_slots = 2 * N_EXPERTS, so regrow restores to 2 * N_EXPERTS.
    ec_regrow_begin(c, (int)total);
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    assert(snap.slots_total == 2 * N_EXPERTS && snap.slots_used == N_EXPERTS);
    ec_regrow_wait(c);
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    assert(snap.slots_total == 2 * N_EXPERTS && snap.slots_used == N_EXPERTS);
    ec_set_slots(c, (int)total);
    assert(ec_expert_map_snapshot(c, &snap, total, 0) == 0);
    assert(snap.slots_total == (int)total && snap.slots_used == N_EXPERTS);
    assert(ec_check(c) == 0);

    // (6) Concurrent stress test.
    stress_ctx ctx = {.c = c};
    atomic_init(&ctx.stop, 0);
    atomic_init(&ctx.iters, 0);
    pthread_t wt, rt;
    assert(pthread_create(&wt, NULL, worker_fn, &ctx) == 0);
    assert(pthread_create(&rt, NULL, reader_fn, &ctx) == 0);
    assert(pthread_join(rt, NULL) == 0);
    assert(pthread_join(wt, NULL) == 0);
    assert(atomic_load(&ctx.iters) > 0u);
    assert(ec_check(c) == 0);

    ec_destroy(c);
    pool_destroy(p);
    unlink(g_path);
    printf("test_expert_telemetry: PASS (%u worker iters)\n", atomic_load(&ctx.iters));
    return 0;
}
