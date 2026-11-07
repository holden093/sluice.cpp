#pragma once
#include "pool.h"
#include <stddef.h>
#include <stdint.h>

// RAM cache of routed experts, filled from NVMe with O_DIRECT.
//
// Requests are per layer. Requested experts are pinned until ec_release, so all
// of a layer's experts are resident together. Eviction is LRU, except that during
// multi-token batches a newly loaded expert becomes the next eviction candidate.
// A prompt touches nearly every expert, and this stops it flushing the hot set.

typedef struct expert_cache expert_cache;

typedef struct {
    uint64_t gate_off, up_off, down_off; // file offset of expert 0
    uint32_t gate_bytes, up_bytes, down_bytes; // bytes of one expert
} expert_layer_spec;

typedef struct {
    const uint8_t *gate, *up, *down;
} expert_ptrs;

typedef struct {
    uint64_t hits, misses, evictions, bytes_read;
    double io_seconds;
    int slots, slots_used, max_slots;
    size_t slot_bytes;
    size_t pool_bytes, used_bytes; // totals, filled by model_expert_stats
} expert_stats;

expert_cache *ec_create(pool *p, const char *path, size_t bytes, int n_layers, int n_experts, const expert_layer_spec *specs);
void ec_destroy(expert_cache *c);

// ids must hold unique experts. Fills out[i] for ids[i].
void ec_acquire(expert_cache *c, int layer, const int *ids, int n, int in_batch, expert_ptrs *out);
void ec_release(expert_cache *c);

// Changes the cache to hold n slots, at least one layer's worth. Shrinking evicts the
// coldest experts and returns their memory to the system. Nothing may be pinned.
void ec_set_slots(expert_cache *c, int n);

expert_stats ec_stats(const expert_cache *c);

// The cache's slot memory: base, bytes reserved for every slot, and bytes per slot. It never
// moves, so the GPU backend can import it.
void ec_memory(const expert_cache *c, uint8_t **base, size_t *bytes, size_t *slot_bytes);
