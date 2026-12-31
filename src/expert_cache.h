#pragma once
#include "pool.h"
#include <stddef.h>
#include <stdint.h>

// RAM cache of routed experts, filled from NVMe with O_DIRECT.
//
// Requests are per layer. Requested experts are pinned until ec_release, so all
// of a layer's experts are resident together. Eviction is LRU for single-token decodes.
// During multi-token batches, once the SYCL backend has switched it on with ec_set_quota (with the governor too since E5.5, and never in a CPU-only build, which keeps the Y4 rules), the cache keeps a per-layer quota
// q = (slots - 2 * experts per layer) / layers: one pinned layer and one layer's acquire reserve are
// left out. A batch load takes its victim from a layer holding more than q (the least used expert
// by ec_set_key, ties the coldest), else the coldest slot; never a pinned, read-ahead or protected
// slot. A batch-loaded expert of a layer within its quota is kept like a used one, one of an
// over-quota layer becomes the next eviction candidate. So the layers share the cache evenly and
// each re-reads the same share of its experts per prompt, instead of the late layers re-reading all.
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
    uint64_t quota_batches;                             // ec_set_quota(on) calls: the batches that ran with the per-layer quota (--stats 'pools' line, the governor test)
    uint64_t prefetched, prefetch_used, prefetch_bytes; // reads done by ec_prefetch, the hits
    double prefetch_seconds;                            // that used them, and their cost (the run's duration, added at ec_prefetch_wait)
    double prefetch_wait_seconds;                       // time the decoding thread was blocked in ec_prefetch_wait on an unfinished run
    uint64_t repacks;                                   // calls of the repack hook (one per part read, see ec_set_repack)
    uint64_t reads, merged_reads;                       // file reads issued for expert parts (E5.12), and those of them that cover more than one expert (a run of consecutive ids in a batch)
    int slots, slots_used, max_slots;
    size_t slot_bytes;
    size_t pool_bytes, used_bytes; // totals, filled by model_expert_stats
} expert_stats;

// One visit per layer, in layer order (the plain schedule).
// The experts of a split model lie in several files: the high byte of an offset of expert_layer_spec names the file (0: the path the cache was created with; others: ec_add_file,
// before the first read). Offsets in the read log keep that byte.
#define EC_FILE_SHIFT 56
#define EC_MAX_FILES 16
static inline uint64_t ec_file_offset(int file, uint64_t off) { return off | (uint64_t)file << EC_FILE_SHIFT; }
void ec_add_file(expert_cache *c, int file, const char *path);

expert_cache *ec_create(pool *p, const char *path, size_t bytes, int n_layers, int n_experts, const expert_layer_spec *specs);
// The cache's visits in schedule order: visit_layer[v] is the cache-local layer (0..n_layers-1, an index into specs) the v-th visit of this cache uses; a layer may
// appear more than once (a revisit) and every layer must appear. Requests name a visit: it gives the order (what an acquire waits for, drops and releases,
// what is expected next) while the layer gives the weights, the slot map and the quota identity. A layer visited k times of n_visits weighs k / n_visits in the quota.
expert_cache *ec_create_visits(pool *p, const char *path, size_t bytes, int n_layers, int n_experts, const expert_layer_spec *specs, int n_visits, const int *visit_layer);
int ec_n_visits(const expert_cache *c);
// The per-layer quota of a batch for a cache-local layer, at the cache's current size: (slots - 2 * experts) * visits of the layer / visits of the cache, at least 1 (for tests).
int ec_layer_quota(const expert_cache *c, int layer);
void ec_destroy(expert_cache *c);

// ids must hold unique experts. Fills out[i] for ids[i]. The experts of visit (a cache-local visit index; the layer when every layer is visited once).
void ec_acquire(expert_cache *c, int visit, const int *ids, int n, int in_batch, expert_ptrs *out);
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
void ec_prefetch(expert_cache *c, int visit, const int *ids, int n);
// Waits until every queued prefetch read has finished (no-op if none is in flight). ec_prefetch, ec_set_slots, ec_flush_frees and
// ec_destroy call it first; ec_acquire waits for the reads of its own layer and the earlier ones (all of them after an ec_prefetch).
void ec_prefetch_wait(expert_cache *c);
// Like ec_prefetch, for reading several layers ahead: it does not wait for earlier reads and keeps the slots earlier calls read ahead (an
// acquire of a layer drops the unused ones of that layer and the earlier ones). Those slots are not eviction victims and the room rule
// counts them. Rule, at every call: the pinned layer, the slots held for the layers ahead (read ahead and unused, plus protected) and this
// call's loads stay at most n_slots, and at most n_slots - n_experts when the call is for a layer other than the expected next acquire
// (ec_expect_next). The present experts of the layer are protected (not victims) in ids order as far as that budget goes, until an acquire of
// their layer or a later one; the rest stay ordinary victims; then absent experts are loaded in ids order as far as the budget goes. So a call
// for a farther layer never takes resident experts of a nearer one. Condition for "the next acquire always finds n_experts slots that are free
// or neither read ahead nor protected": the acquire is for the expected layer, at any cache size from n_experts slots and any depth; an acquire
// of another layer drops everything read ahead and protected first (counted by ec_readahead_dropped), so it finds the whole cache. With no
// budget a call reads and protects nothing.
void ec_prefetch_ahead(expert_cache *c, int visit, const int *ids, int n);
// The caller's ordering key of one layer's experts (n_experts entries, owned by the caller, read live, may be NULL; higher = more worth keeping):
// during batches the quota takes the lowest-key expert of an over-quota layer first, ties by LRU. This is the only order the cache keeps; the
// SYCL backend uses the same key to order its read-ahead candidates. Without a key every expert counts 0, so it is the coldest first.
void ec_set_key(expert_cache *c, int layer, const uint64_t *key);
// Switches the per-layer quota for batches on or off (default off; off = the plain rules of the Y4 build: a batch load is the next victim and
// victims are the coldest slots). Only the SYCL backend switches it on, for batches that read ahead (no governor); prefetch calls never do.
void ec_set_quota(expert_cache *c, int on);
// The cache-local layer the next ec_acquire is expected to be (default 0; every acquire sets it to the layer after its own, wrapping). The room
// rule of ec_prefetch_ahead gives the call for that layer the full room and reserves a layer for calls beyond it. The SYCL backend calls it with 0
// before the first read-ahead call of a batch. An acquire of any other layer first waits for all reads and drops every slot read ahead by
// ec_prefetch_ahead and every protection, so the rule holds whatever the order of acquires.
void ec_expect_next(expert_cache *c, int visit);
// Read-ahead slots dropped by acquires that came out of order (0 in normal passes). Printed at ec_destroy under SLUICE_GPU_TIMING.
uint64_t ec_readahead_dropped(const expert_cache *c);

// Changes the cache to hold n slots, at least one layer's worth. Shrinking evicts the
// coldest experts and returns their memory to the system, and that of free slots that still
// hold pages. A size that is not smaller releases nothing. Nothing may be pinned.
void ec_set_slots(expert_cache *c, int n);

// Installs a hook that rewrites the bytes of a part (0 gate, 1 up, 2 down) of one expert in the slot right after the read of that part, on the thread that read it
// and before the read counts as finished: every acquire or prefetch wait that returns has the hooked bytes in all its slots, once per read (a slot read again for
// another expert is hooked again, on its fresh bytes). layer is cache-local; data and bytes are the part's own bytes (the sector padding around them is not
// passed). Available for optional backend slot repacking hooks. The hook runs concurrently for different parts. Must be set
// before the first read (dies otherwise); fn NULL removes it (at any time, nothing may be reading). A cache with a hook holds bytes the CPU kernels cannot read: ec_repacked says so.
typedef void (*ec_repack_fn)(void *ctx, int layer, int part, uint8_t *data, size_t bytes);
void ec_set_repack(expert_cache *c, ec_repack_fn fn, void *ctx);
int ec_repacked(const expert_cache *c);

// Test hooks (E5.10): parts read on a reader thread and parts read on any other thread (a decode's misses used to be read on the compute pool), and the number of CPUs that the reader
// threads, which serve every miss, may run on (all online CPUs, so the E-cores read while the computation pool stays on cpu0-3).
uint64_t ec_parts_read_by_readers(const expert_cache *c);
uint64_t ec_parts_read_elsewhere(const expert_cache *c);
int ec_miss_cpus(const expert_cache *c);

expert_stats ec_stats(const expert_cache *c);

// Opt-in, zero-overhead-when-off expert residency and routing telemetry.
// All snapshot and toggle calls are thread-safe against concurrent cache activity
// without holding locks in the acquire hot path or snapshot path.
enum {
    EC_TIER_RAM = 0,
    EC_TIER_NVME = 1,
    EC_TIER_PREFETCH = 2,
    EC_TIER_PINNED = 3,
};

typedef struct {
    int n_layers;
    int n_experts;
    int slots_used;
    int slots_total;
    uint8_t *tier;     // [n_layers * n_experts] EC_TIER_*
    uint32_t *routed;  // [n_layers * n_experts] routed lookups since last reset (optional, may be NULL)
    uint32_t *misses;  // [n_layers * n_experts] miss counts since last reset (optional, may be NULL)
} ec_expert_snapshot;

void ec_set_telemetry(expert_cache *c, int on);
int ec_telemetry_enabled(const expert_cache *c);
int ec_expert_map_snapshot(expert_cache *c, ec_expert_snapshot *out, size_t cap, int reset);
// Memory of the cache: bytes allocated (the pieces made so far, or the whole region in the plain mode) and the part of them resident in RAM now (mincore).
void ec_mem_usage(const expert_cache *c, size_t *alloc, size_t *touched);

// SYCL cache memory (SLUICE_SYCL builds). Switched on before ec_create, the cache holds no single region:
// its slots live in pieces of locked anonymous memory imported into Level Zero (64 MiB by default, or one slot if larger; piece_bytes
// overrides it, 0 = default), each of floor(piece / slot_bytes) whole slots, slot s in piece s / slots_per_piece.
// A piece is allocated when take_slot first needs a slot in it. A shrink (ec_set_slots) empties the pieces above
// the kept ones, clearing every slot, map and prefetch entry that points into them, and parks them on a pending
// list; nothing is freed there, so a free never lands inside a forward (the pieces are imported locked anonymous
// mappings, released and unmapped by ec_flush_frees). ec_flush_frees frees the pending pieces and is called only
// where the GPU is idle (the end of model_decode_rows). A grow before the
// flush takes a pending piece back instead of allocating. Returns the setting now in force (0 without SYCL).
int ec_use_shared_pieces(int on, size_t piece_bytes);
// Shared-piece mode, fixed cache: allocates every piece of the current slot limit now (in parallel) and returns when all are live. Call right after ec_create,
// before the cache is used; afterwards nothing is imported while the GPU runs. A cache with the governor is not preallocated and grows lazily.
void ec_preallocate(expert_cache *c);
// Returns the number of pieces freed.
int ec_flush_frees(expert_cache *c);

// Idle release (E5.2): with the GPU idle, ec_idle_release shrinks the cache to floor_slots (at least one layer's experts), frees the emptied pieces now (an explicit
// flush) and remembers its size; it returns the pieces freed, or -1 and changes nothing when experts are pinned or the cache is already released.
// ec_regrow_begin restores the size (or a smaller one) at once and starts making the pieces that were live, in parallel (allocator threads), and ec_regrow_wait returns when they
// are ready, so no piece is imported inside a forward. ec_released says whether the cache is between the two (the governor must not grow it then).
int ec_idle_release(expert_cache *c, int floor_slots);
void ec_regrow_begin(expert_cache *c, int max_slots); // max_slots 0: the size before the release; else at most that many slots (the governor's budget)
void ec_regrow_wait(expert_cache *c);
int ec_released(const expert_cache *c);
int ec_regrow_ready(const expert_cache *c); // a regrow that has begun has all its pieces (ec_regrow_wait would not wait); 1 for a cache that is not released
// Start small (E5.4): right after ec_create, the cache starts as if released at size small_slots (at least one layer's experts) and remembers the size ec_create gave it:
// the pieces for the small size are made by ec_preallocate (a fixed cache) or when needed, and ec_regrow_begin / ec_regrow_wait bring it to the full size (or the governor's
// budget) like after an idle release. Returns 1 when the cache started small (a shared-piece cache that is larger than that) or, when it cannot start smaller (its floor is its size),
// when it is marked for the regrow with no change of its size, so that its pieces are made by the background growth and not inside a forward; 0 when nothing changed.
int ec_start_small(expert_cache *c, int small_slots);
// Test/measurement (SLUICE_TEST_IDLE_LOG): seconds summed over the pieces made since the start, in mmap+mlock and in the import, and the count of pieces timed.
void ec_piece_times(double *map_s, double *import_s, unsigned long long *pieces);
int ec_n_pinned(const expert_cache *c);

typedef struct {
    int shared, slots_per_piece;
    size_t piece_bytes;
    int live, pending;            // allocated pieces (pending ones included), and the emptied ones awaiting the flush
    int outside_rss;              // 1 if the pieces are memory the kernel does not count in RSS (and can swap); 0 for locked anonymous memory
    uint64_t allocated, freed;    // pieces allocated and freed so far
    int limit_pieces;             // pieces the current slot limit needs
    uint64_t allocated_by_helpers; // of those, allocated by the allocator threads (a load's pieces are made in parallel, see reserve_fresh), not by the thread that needed them
} expert_pieces;
expert_pieces ec_pieces(const expert_cache *c);
// Address of slot s (any mode). Valid while the slot's piece is live.
uint8_t *ec_slot_ptr(const expert_cache *c, int s);
// Pending pieces whose memory the SYCL runtime still resolves, i.e. not yet freed (for tests).
int ec_pending_unfreed(const expert_cache *c);
// 1 if p lies inside a live piece that is not pending (any mode: the whole region when not shared).
int ec_piece_contains(const expert_cache *c, const void *p);
// Address of piece i (shared mode), NULL if it is not allocated or i is out of range (for tests).
uint8_t *ec_piece_ptr(const expert_cache *c, int i);
// Consistency of the slot, map, LRU-free-list and prefetch tables; prints each problem. Returns the problem count.
int ec_check(const expert_cache *c);

// The cache's slot memory (not with ec_use_shared_pieces: dies): base, bytes reserved for every slot, and bytes per slot. It never
// moves, so the GPU backend can import it.
void ec_memory(const expert_cache *c, uint8_t **base, size_t *bytes, size_t *slot_bytes);
