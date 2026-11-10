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
// Batch reads and prefetches use 32 reader threads per cache; single-token reads use the pool.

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
    uint64_t prefetched, prefetch_used, prefetch_bytes; // reads done by ec_prefetch, the hits
    double prefetch_seconds;                            // that used them, and their cost
    int slots, slots_used, max_slots;
    size_t slot_bytes;
    size_t pool_bytes, used_bytes; // totals, filled by model_expert_stats
} expert_stats;

expert_cache *ec_create(pool *p, const char *path, size_t bytes, int n_layers, int n_experts, const expert_layer_spec *specs);
void ec_destroy(expert_cache *c);

// ids must hold unique experts. Fills out[i] for ids[i].
void ec_acquire(expert_cache *c, int layer, const int *ids, int n, int in_batch, expert_ptrs *out);
void ec_release(expert_cache *c);

// Reads candidate experts ahead of time, without pinning them. ids are the experts of
// one cache-local layer, in priority order, unique. Experts already present move to the
// MRU end (unpinned ones only) so later evictions in this call cannot take them; at most
// n_slots - n_pinned - moved absent experts are then loaded, in ids order. A prefetched
// slot counts as a hit for the next ec_acquire of that layer and goes to the cold end
// when that acquire happens in a batch, as if the acquire had read it. The reads are
// charged to the prefetch stats, never to misses, bytes_read or io_seconds. Slots left unused
// when the next ec_acquire or ec_prefetch runs are freed (not counted as evictions) but keep
// their pages for the next load: releasing pages of memory the GPU imports stalls its next job.
// Kept pages are not counted in slots_used. Only the
// decoding thread calls it, like the rest of the cache.
void ec_prefetch(expert_cache *c, int layer, const int *ids, int n);

// Changes the cache to hold n slots, at least one layer's worth. Shrinking evicts the
// coldest experts and returns their memory to the system, and that of free slots that still
// hold pages. A size that is not smaller releases nothing. Nothing may be pinned.
void ec_set_slots(expert_cache *c, int n);

expert_stats ec_stats(const expert_cache *c);

// The cache's slot memory: base, bytes reserved for every slot, and bytes per slot. It never
// moves, so the GPU backend can import it.
void ec_memory(const expert_cache *c, uint8_t **base, size_t *bytes, size_t *slot_bytes);
