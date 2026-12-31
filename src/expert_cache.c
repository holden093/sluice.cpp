#define _GNU_SOURCE
#include "expert_cache.h"
#include "util.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/uio.h>
#include <unistd.h>

#ifdef SLUICE_SYCL
#include "sycl/sycl_mem.h"
#endif

#define SECTOR 4096u
#define NIL (-1)
#define EC_READERS 32
// Shared-piece mode: a piece is a 64 MiB locked mapping imported into Level Zero, about 28 ms in sluice, and an import while GPU work is in flight
// stalls the GPU (Y4 round 2 review: the cold 1,314-token prompt waited 1.0-2.4 s for it). The rule in force:
//  - a fixed cache (model_params.fixed_cache, no governor) has every piece of its slot limit made at load by ec_preallocate, in parallel by the
//    EC_ALLOCATORS allocator threads, and finished before model_load returns: nothing is imported afterwards;
//  - with the governor the cache grows lazily: reserve_fresh asks, before a load's slots are taken, for exactly the pieces its fresh slots touch
//    and the allocator threads make them in parallel while the taker waits. Nothing is allocated that the slots about to be taken do not need.
#define EC_ALLOCATORS 4     // the default; SLUICE_TEST_ALLOCATORS=N (1..EC_ALLOCATORS_MAX) changes it for the regrow thread-scaling measurement
#define EC_ALLOCATORS_MAX 16

typedef struct {
    int visit, layer, slot, expert; // visit: the schedule position the read is for (its pending count); layer: whose weights
    int run; // E5.12: the number of experts, this one and the following entries, that one read for each part covers (they are consecutive ids of this layer); 0: this entry is read by the run before it
} ec_ent;

typedef struct {
    int layer, expert; // owner (a cache-local physical layer), or layer == NIL when free
    int visit;         // while read ahead or protected: the visit it is held for (an acquire of that visit or a later one ends it)
    int prev, next;    // LRU list links, MRU at head
    int protect; // a resident expert of a layer read ahead: not a victim until an acquire of its layer (or a later one)
    int pinned, fresh, prefetched, ahead; // ahead: read by ec_prefetch_ahead, which only an acquire of this layer or a later one drops
    int paged; // 1 from the load until the memory is released: the slot's pages may be resident
} slot;

static void *reader_main(void *arg);
static void *allocator_main(void *arg);
static void live_add(expert_cache *c);
static void live_remove(expert_cache *c);

struct expert_cache {
    int more_fd[EC_MAX_FILES]; // ec_add_file: the descriptors of files 1 and up, 0 when not added
    pool *pool;
    ec_repack_fn repack;     // ec_set_repack: run on each part right after its read
    void *repack_ctx;
    atomic_ullong repacks;   // hook calls
    atomic_ullong reads, merged_reads; // E5.12: file reads issued for expert parts, and the ones of them that cover more than one expert
    int log_id, log_batch; // SLUICE_TEST_READ_LOG: the number of this cache, and whether the acquire that queued the reads in flight is in a batch
    atomic_ullong parts_readers, parts_other; // parts read on a reader thread / on any other thread (the caller, the pool): test hooks of E5.10 round 3
    // Reader threads for batch reads and prefetches: plain threads on every CPU, asleep between runs.
    pthread_t readers[EC_READERS];
    int n_readers;
    pthread_mutex_t rmu;
    pthread_cond_t rwake, rdone;
    int stop;
    // The read queue (all under rmu). Entries are appended by the decoding thread and read by the readers, which claim tasks in order: entry
    // t / 3, part t % 3. ec_prefetch returns once its entries are queued, and a consumer waits (ec_prefetch_wait, or the layers it needs) for
    // the tasks to finish. The queue lives in the cache struct, not on the caller's stack. It is a ring of ent_cap entries indexed modulo
    // ent_cap (n_ent and q_next only grow, they are never reset). The decoding thread alone changes the cache tables; a reader only writes the bytes of its entry's slot.
    ec_ent *ent;             // a ring of ent_cap entries, entry i at ent[i % ent_cap]
    long ent_cap;
    long n_ent;              // entries appended so far
    long q_next;             // next unclaimed task
    int q_unfinished;        // tasks appended and not finished
    int *layer_pend;         // [visit]: unfinished tasks of reads for that visit
    int q_demand;            // the queued work is an ec_acquire's own reads (not a prefetch)
    double q_t0, q_acc;      // start of the busy period, and the finished prefetch busy periods not yet added to the stats
    int pf_blocking;         // SLUICE_PREFETCH_BLOCKING: every prefetch call waits for its reads (the old behaviour; test and diagnosis)
    int q_old;               // an ec_prefetch (not ahead) run is queued: its slots are dropped by any acquire, so acquire waits for all
    // Per-layer quota (batches only, see the head comment in expert_cache.h): switched on and off by ec_set_quota, which only the SYCL backend
    // calls (never under the governor); a cache that is never switched on keeps the Y4 rules, a CPU-only build included.
    int expect;              // the cache-local visit the next acquire is expected to be: the one after the last acquired (wrapping), or what ec_expect_next said
    uint64_t dropped;        // read-ahead slots dropped by acquires that came out of order
    int quota_on;
    const uint64_t **key;    // [layer]: the caller's use key of each expert (model-owned, may be NULL); the quota evicts the lowest key of a layer first
    int *layer_n;            // [layer]: slots owned by that layer (pinned, read ahead and protected ones included)
    int *pr_slot, n_pr;      // slots protected by ec_prefetch_ahead (resident experts of the layers read ahead), until an acquire of their layer
    int fd;
    int n_layers, n_experts;
    int n_visits, *vlayer, *vcount; // the visits of this cache in schedule order: vlayer[v] the (cache-local) layer visit v uses, vcount[l] how many visits layer l has
    expert_layer_spec *specs;
    uint8_t *mem;
    // Shared-piece mode (ec_use_shared_pieces): mem is NULL and slot s is piece[s / spp] + (s % spp) * slot_bytes.
    int shared, spp, n_pieces, n_live, n_pending;
    size_t piece_bytes;
    uint8_t **piece;
    uint8_t *pstate; // per piece: PC_NONE, PC_LIVE, PC_PENDING, PC_BUSY. pstate, piece, n_live, n_pending, the piece counters, want_hi and
                     // budget_pieces are under pmu (the allocator threads change them)
    uint64_t pieces_allocated, pieces_freed, pieces_by_helpers;
    pthread_mutex_t pmu;
    pthread_cond_t pcv;       // a piece changed state
    pthread_t allocators[EC_ALLOCATORS_MAX];
    int n_allocators, al_stop;
    int al_bg, al_busy;       // al_bg: 1 while idle background regrow is active; al_busy: helpers currently in piece_alloc()
    struct timespec al_next_bg; // pool-global earliest CLOCK_REALTIME start for the next bg piece (under pmu)
    int want_lo, want_hi;     // pieces in [want_lo, want_hi) are being reserved for the load in progress
    int budget_pieces;        // pieces the current slot limit needs
    int rel_slots, rel_live;  // ec_release: the slot limit and the live pieces before ec_idle_release (0: not released)
    size_t slot_bytes;
    int n_slots;  // current limit
    int max_slots;
    int n_used;   // slots ever handed out, including those on the free list
    int *free_slots;
    int n_free;
    slot *slots;
    _Atomic int *map; // [layer * n_experts + expert] -> slot or NIL (relaxed atomics for lock-free snapshots)
    _Atomic unsigned char *slot_tier; // [max_slots] EC_TIER_*
    _Atomic int telem_on;             // 0: off (zero counter writes on acquire), 1: on
    pthread_mutex_t telem_mu;         // serializes 0->1 counter zeroing in ec_set_telemetry only (never taken in acquire or snapshot)
    _Atomic unsigned int *telem_routed; // [n_layers * n_experts]
    _Atomic unsigned int *telem_misses; // [n_layers * n_experts]
    _Atomic int pub_slots_total;
    _Atomic int pub_slots_used;
    int lru_head, lru_tail;
    int *pinned;
    int n_pinned;
    int in_batch;
    int *miss_idx, *miss_slot, *miss_expert; // scratch for ec_acquire
    int *pf_slot, n_pf; // slots ec_prefetch loaded and no acquire has taken yet
    expert_stats stats;
};

#define PIECES_OUTSIDE_RSS 0 /* locked anonymous pieces are in RSS; round 7's malloc_shared pieces were not (1) */
enum { PC_NONE = 0, PC_LIVE = 1, PC_PENDING = 2, PC_BUSY = 3 }; // BUSY: being allocated by an allocator thread or by the taker, piece[i] still NULL
static int g_shared_pieces;
static size_t g_piece_override;

int ec_use_shared_pieces(int on, size_t piece_bytes) {
#ifdef SLUICE_SYCL
    g_shared_pieces = on ? 1 : 0;
    g_piece_override = piece_bytes;
#else
    (void)on; (void)piece_bytes;
    g_shared_pieces = 0;
#endif
    return g_shared_pieces;
}

static inline int map_load(const expert_cache *c, int idx) {
    return atomic_load_explicit(&c->map[idx], memory_order_relaxed);
}
static inline void map_store(expert_cache *c, int idx, int s) {
    atomic_store_explicit(&c->map[idx], s, memory_order_relaxed);
}
static inline void slot_tier_store(expert_cache *c, int s, uint8_t tier) {
    atomic_store_explicit(&c->slot_tier[s], tier, memory_order_relaxed);
}
static inline void pub_slots_update(expert_cache *c) {
    const int used = c->n_used - c->n_free;
    atomic_store_explicit(&c->pub_slots_total, c->n_slots, memory_order_relaxed);
    atomic_store_explicit(&c->pub_slots_used, used > 0 ? used : 0, memory_order_relaxed);
}

static inline uint8_t *slot_ptr(const expert_cache *c, int s) {
    if (!c->shared) return c->mem + (size_t)s * c->slot_bytes;
    return c->piece[s / c->spp] + (size_t)(s % c->spp) * c->slot_bytes;
}
uint8_t *ec_slot_ptr(const expert_cache *c, int s) { return slot_ptr(c, s); }

static inline uint64_t align_down(uint64_t v) { return v & ~(uint64_t)(SECTOR - 1); }
static inline uint64_t align_up(uint64_t v) { return (v + SECTOR - 1) & ~(uint64_t)(SECTOR - 1); }
static inline size_t gate_slot_span(const expert_layer_spec *sp) { return sp->gate_bytes ? align_up(sp->gate_bytes) + SECTOR : 0; }

static uint64_t aligned_span(uint64_t off, uint32_t bytes) { return align_up(off + bytes) - align_down(off); }

static void lru_unlink(expert_cache *c, int s) {
    slot *x = &c->slots[s];
    if (x->prev != NIL) c->slots[x->prev].next = x->next; else c->lru_head = x->next;
    if (x->next != NIL) c->slots[x->next].prev = x->prev; else c->lru_tail = x->prev;
    x->prev = x->next = NIL;
}

static void lru_push_mru(expert_cache *c, int s) {
    slot *x = &c->slots[s];
    x->prev = NIL;
    x->next = c->lru_head;
    if (c->lru_head != NIL) c->slots[c->lru_head].prev = s; else c->lru_tail = s;
    c->lru_head = s;
}

static void lru_push_cold(expert_cache *c, int s) {
    slot *x = &c->slots[s];
    x->next = NIL;
    x->prev = c->lru_tail;
    if (c->lru_tail != NIL) c->slots[c->lru_tail].next = s; else c->lru_head = s;
    c->lru_tail = s;
}

// A piece is sluice's own locked anonymous mapping (map_shared: map_locked, mlock2 ONFAULT, like the host build's
// cache), imported once into Level Zero at the same address, so a SYCL kernel reads and writes it. It is counted in RSS
// and cannot be swapped (round 8: malloc_shared pieces were swapped under memory pressure, 47k-113k major faults and up
// to 3.4M pages written to swap in the reviewer's runs). Each piece is a fresh mapping, never a re-import of a range.
// Freeing releases the import and unmaps it at once; the memory is back in MemAvailable immediately.
// With SLUICE_TEST_IDLE_LOG the time of the two steps of a piece is summed (mmap + mlock, then the import into Level Zero, which pins and zero-fills its pages), for
// the regrow time breakdown (ec_piece_times). Without it a piece is map_shared, as before.
static atomic_ullong g_ns_map, g_ns_import, g_pieces_timed;
static int piece_timing(void) {
    static int on = -1;
    if (on < 0) on = getenv("SLUICE_TEST_IDLE_LOG") != NULL;
    return on;
}
#ifdef SLUICE_SYCL
static unsigned long long mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (unsigned long long)ts.tv_sec * 1000000000ull + (unsigned long long)ts.tv_nsec;
}
#endif
void ec_piece_times(double *map_s, double *import_s, unsigned long long *pieces) {
    *map_s = (double)atomic_load(&g_ns_map) * 1e-9;
    *import_s = (double)atomic_load(&g_ns_import) * 1e-9;
    *pieces = atomic_load(&g_pieces_timed);
}

#ifdef SLUICE_SYCL // used by piece_alloc below, which has no other body in a CPU-only build
// Whether a piece asks for transparent huge pages (MADV_HUGEPAGE): no by default. A huge-page fault that cannot find a free 2 MiB block stalls in direct compaction and falls back, which made a regrow of 7.1 GiB take 3.8-4.2 s instead of 1.2-1.3 s (E5.4). SLUICE_TEST_PIECE_HUGE=1 asks again (read once).
static int piece_huge(void) {
    static int on = -1;
    if (on < 0) on = getenv("SLUICE_TEST_PIECE_HUGE") ? atoi(getenv("SLUICE_TEST_PIECE_HUGE")) != 0 : 0;
    return on;
}

// Test switch: SLUICE_TEST_PIECE_DELAY_MS=N (read once) makes every piece take N ms longer (after its import), so a growth in the background is still in flight when a message or an exit arrives.
static int piece_delay_ms(void) {
    static int ms = -1;
    if (ms < 0) ms = getenv("SLUICE_TEST_PIECE_DELAY_MS") ? atoi(getenv("SLUICE_TEST_PIECE_DELAY_MS")) : 0;
    return ms;
}
#endif

static uint8_t *piece_alloc(size_t bytes) {
#ifdef SLUICE_SYCL
    uint8_t *p;
    if (piece_timing()) {
        const unsigned long long t0 = mono_ns();
        p = map_locked_opt(bytes, piece_huge());
        static int prepop = -1;
        if (prepop < 0) prepop = getenv("SLUICE_TEST_PREPOPULATE") != NULL; // measurement only: fault the pages in on this thread first (MADV_POPULATE_WRITE, Linux 5.14)
        if (prepop && madvise(p, bytes, 23 /* MADV_POPULATE_WRITE */)) die_errno("madvise populate");
        const unsigned long long t1 = mono_ns();
        if (sy_available() && !sy_import_region(p, bytes)) die("SYCL import of %zu bytes failed: %s", bytes, sy_error());
        atomic_fetch_add(&g_ns_map, t1 - t0);
        atomic_fetch_add(&g_ns_import, mono_ns() - t1);
        atomic_fetch_add(&g_pieces_timed, 1);
    } else {
        p = map_locked_opt(bytes, piece_huge()); // map_shared's two steps
        if (sy_available() && !sy_import_region(p, bytes)) die("SYCL import of %zu bytes failed: %s", bytes, sy_error());
    }
    if (piece_delay_ms() > 0) { // after the import: an exit now tears the runtime down under this thread, which then imports once more, as the next piece would
        usleep((useconds_t)piece_delay_ms() * 1000);
        void *probe = map_shared((size_t)1 << 20); // dies ("SYCL import ... failed") when the runtime is gone
        unmap_shared(probe, (size_t)1 << 20);
        if (piece_timing()) fprintf(stderr, "piece: finished its import after the delay\n"); // seen only when the exit waited for the piece in flight
    }
    if (((uintptr_t)p & (SECTOR - 1)) || sy_usable_bytes(p) < bytes) die("expert cache piece is misaligned or not imported at its full size");
    return p;
#else
    (void)bytes;
    die("no SYCL in this build");
#endif
}

static void piece_free(uint8_t *p, size_t bytes) {
#ifdef SLUICE_SYCL
    unmap_shared(p, bytes);
#else
    (void)p; (void)bytes;
#endif
}

expert_cache *ec_create(pool *p, const char *path, size_t bytes, int n_layers, int n_experts, const expert_layer_spec *specs) {
    int *identity = xmalloc((size_t)n_layers * sizeof(int));
    for (int l = 0; l < n_layers; l++) identity[l] = l;
    expert_cache *c = ec_create_visits(p, path, bytes, n_layers, n_experts, specs, n_layers, identity);
    free(identity);
    return c;
}

expert_cache *ec_create_visits(pool *p, const char *path, size_t bytes, int n_layers, int n_experts, const expert_layer_spec *specs, int n_visits, const int *visit_layer) {
    expert_cache *c = xcalloc(1, sizeof *c);
    c->pool = p;
    c->n_layers = n_layers;
    c->n_visits = n_visits;
    c->vlayer = xmalloc((size_t)n_visits * sizeof(int));
    c->vcount = xcalloc((size_t)n_layers, sizeof(int));
    for (int v = 0; v < n_visits; v++) {
        if (visit_layer[v] < 0 || visit_layer[v] >= n_layers) die("expert cache: visit %d is of layer %d, the cache has %d layers", v, visit_layer[v], n_layers);
        c->vlayer[v] = visit_layer[v];
        c->vcount[visit_layer[v]]++;
    }
    for (int l = 0; l < n_layers; l++) if (!c->vcount[l]) die("expert cache: layer %d is never visited", l);
    c->n_experts = n_experts;
    c->specs = xmalloc((size_t)n_layers * sizeof *specs);
    memcpy(c->specs, specs, (size_t)n_layers * sizeof *specs);

    c->fd = open(path, O_RDONLY | O_DIRECT);
    if (c->fd < 0) die_errno("open %s with O_DIRECT", path);

    // One slot size fits every expert given to this cache, so callers group similar
    // experts. Spans vary by alignment, so take the worst case.
    uint64_t slot_bytes = 0;
    for (int l = 0; l < n_layers; l++) {
        const expert_layer_spec *s = &specs[l];
        uint64_t b = gate_slot_span(s) + (align_up(s->up_bytes) + SECTOR) + (align_up(s->down_bytes) + SECTOR);
        if (b > slot_bytes) slot_bytes = b;
    }
    c->slot_bytes = slot_bytes;
    c->n_slots = (int)(bytes / slot_bytes);
    // All experts of a layer can be pinned at once during a prompt batch.
    if (c->n_slots < n_experts) {
        die("expert cache of %zu MiB is too small: one layer needs %llu MiB",
            bytes >> 20, (unsigned long long)(slot_bytes * (uint64_t)n_experts) >> 20);
    }
    const int max_slots = n_layers * n_experts;
    if (c->n_slots > max_slots) c->n_slots = max_slots;
    c->max_slots = max_slots;

    if (g_shared_pieces) {
        size_t pb = g_piece_override ? g_piece_override : (size_t)64 << 20;
        c->spp = (int)(pb / slot_bytes);
        if (c->spp < 1) c->spp = 1;
        c->piece_bytes = (size_t)c->spp * slot_bytes;
        c->n_pieces = (max_slots + c->spp - 1) / c->spp;
        c->piece = xcalloc((size_t)c->n_pieces, sizeof *c->piece);
        c->pstate = xcalloc((size_t)c->n_pieces, 1);
        c->shared = 1;
        c->budget_pieces = (c->n_slots + c->spp - 1) / c->spp;
        pthread_mutex_init(&c->pmu, NULL);
        pthread_cond_init(&c->pcv, NULL);
    } else {
        // Room for every expert. Only touched pages use memory, so the cache can grow.
        c->mem = map_locked((size_t)max_slots * slot_bytes);
    }
    c->slots = xcalloc((size_t)max_slots, sizeof *c->slots);
    c->free_slots = xmalloc((size_t)max_slots * sizeof(int));
    for (int i = 0; i < max_slots; i++) {
        c->slots[i].layer = NIL;
        c->slots[i].prev = c->slots[i].next = NIL;
    }
    c->map = xmalloc((size_t)max_slots * sizeof *c->map);
    c->slot_tier = xmalloc((size_t)max_slots * sizeof *c->slot_tier);
    c->telem_routed = xcalloc((size_t)max_slots, sizeof *c->telem_routed);
    c->telem_misses = xcalloc((size_t)max_slots, sizeof *c->telem_misses);
    for (int i = 0; i < max_slots; i++) {
        atomic_init(&c->map[i], NIL);
        atomic_init(&c->slot_tier[i], EC_TIER_NVME);
        atomic_init(&c->telem_routed[i], 0u);
        atomic_init(&c->telem_misses[i], 0u);
    }
    atomic_init(&c->telem_on, 0);
    pthread_mutex_init(&c->telem_mu, NULL);
    atomic_init(&c->pub_slots_total, c->n_slots);
    atomic_init(&c->pub_slots_used, 0);
    c->lru_head = c->lru_tail = NIL;
    c->pinned = xmalloc((size_t)n_experts * sizeof(int));
    c->miss_idx = xmalloc((size_t)n_experts * sizeof(int));
    c->miss_slot = xmalloc((size_t)n_experts * sizeof(int));
    c->miss_expert = xmalloc((size_t)n_experts * sizeof(int));
    c->pf_slot = xmalloc((size_t)max_slots * sizeof(int));
    c->ent_cap = max_slots + 128; // unfinished entries fit: at most one per slot, plus the few a reader has finished out of order
    c->ent = xmalloc((size_t)c->ent_cap * sizeof *c->ent);
    c->layer_pend = xcalloc((size_t)n_visits, sizeof(int));
    c->layer_n = xcalloc((size_t)n_layers, sizeof(int));
    c->expect = 0;
    c->key = xcalloc((size_t)n_layers, sizeof(*c->key));
    c->pr_slot = xmalloc((size_t)max_slots * sizeof(int));
    c->pf_blocking = getenv("SLUICE_PREFETCH_BLOCKING") != NULL; // test/diagnostic switch: ec_prefetch waits for its own reads (the old behaviour)
    c->stats.slots = c->n_slots;
    { static atomic_int next_log_id; c->log_id = atomic_fetch_add(&next_log_id, 1); }
    c->stats.slot_bytes = slot_bytes;

    pthread_mutex_init(&c->rmu, NULL);
    pthread_cond_init(&c->rwake, NULL);
    pthread_cond_init(&c->rdone, NULL);
    // Without an explicit mask the readers would inherit the creating thread's single CPU.
    cpu_set_t all;
    long n_cpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_cpu < 1) n_cpu = 1;
    CPU_ZERO(&all);
    for (long i = 0; i < n_cpu && i < CPU_SETSIZE; i++) CPU_SET((int)i, &all);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    const int aerr = pthread_attr_setaffinity_np(&attr, sizeof all, &all);
    if (aerr) { errno = aerr; die_errno("pthread_attr_setaffinity_np expert reader"); }
    for (int i = 0; i < EC_READERS; i++) {
        const int err = pthread_create(&c->readers[i], &attr, reader_main, c);
        if (err) { errno = err; die_errno("pthread_create expert reader"); }
        c->n_readers++;
    }
    if (c->shared) {
        live_add(c);
        static int n_alloc = -1; // read once
        if (n_alloc < 0) {
            const char *e = getenv("SLUICE_TEST_ALLOCATORS");
            n_alloc = e && atoi(e) >= 1 && atoi(e) <= EC_ALLOCATORS_MAX ? atoi(e) : EC_ALLOCATORS;
        }
        for (int i = 0; i < n_alloc; i++) {
            const int err = pthread_create(&c->allocators[i], &attr, allocator_main, c);
            if (err) { errno = err; die_errno("pthread_create piece allocator"); }
            c->n_allocators++;
        }
    }
    pthread_attr_destroy(&attr);
    return c;
}

void ec_destroy(expert_cache *c) {
    ec_prefetch_wait(c);
    if (c->shared) live_remove(c);
    if (c->dropped && getenv("SLUICE_GPU_TIMING")) fprintf(stderr, "expert cache: %llu read-ahead slots dropped by out-of-order acquires\n", (unsigned long long)c->dropped);
    if (c->shared) {
        pthread_mutex_lock(&c->pmu);
        c->al_stop = 1;
        c->al_bg = 0;
        c->al_next_bg = (struct timespec){0};
        pthread_cond_broadcast(&c->pcv);
        pthread_mutex_unlock(&c->pmu);
        for (int i = 0; i < c->n_allocators; i++) pthread_join(c->allocators[i], NULL);
    }
    pthread_mutex_lock(&c->rmu);
    c->stop = 1;
    pthread_cond_broadcast(&c->rwake);
    pthread_mutex_unlock(&c->rmu);
    for (int i = 0; i < c->n_readers; i++) pthread_join(c->readers[i], NULL);
    pthread_mutex_destroy(&c->rmu);
    pthread_cond_destroy(&c->rwake);
    pthread_cond_destroy(&c->rdone);
    close(c->fd);
    for (int i = 1; i < EC_MAX_FILES; i++)
        if (c->more_fd[i]) close(c->more_fd[i]);
    if (c->shared) {
        for (int i = 0; i < c->n_pieces; i++) if (c->piece[i]) piece_free(c->piece[i], c->piece_bytes); // the GPU is idle at teardown
        free(c->piece);
        free(c->pstate);
        pthread_mutex_destroy(&c->pmu);
        pthread_cond_destroy(&c->pcv);
    } else {
        munmap(c->mem, (size_t)c->max_slots * c->slot_bytes);
    }
    free(c->free_slots);
    free(c->miss_idx);
    free(c->miss_slot);
    free(c->miss_expert);
    free(c->pf_slot);
    free(c->ent);
    free(c->layer_pend);
    free(c->vlayer);
    free(c->vcount);
    free(c->layer_n);
    free(c->key);
    free(c->pr_slot);
    free(c->specs);
    free(c->slots);
    free(c->map);
    free(c->slot_tier);
    free(c->telem_routed);
    free(c->telem_misses);
    pthread_mutex_destroy(&c->telem_mu);
    free(c->pinned);
    free(c);
}

// Idle background regrow pacing (read once): delay between pieces and max concurrent helpers.
static int bg_pace_ms(void) {
    static int ms = -1;
    if (ms < 0) {
        const char *e = getenv("SLUICE_TEST_BG_PACE_MS");
        ms = (e && *e) ? atoi(e) : 2;
        if (ms < 0) ms = 0;
    }
    return ms;
}

static int bg_conc(void) {
    static int n = -1;
    if (n < 0) {
        const char *e = getenv("SLUICE_TEST_BG_CONC");
        n = (e && *e) ? atoi(e) : 1;
        if (n < 1) n = 1;
        if (n > EC_ALLOCATORS_MAX) n = EC_ALLOCATORS_MAX;
    }
    return n;
}

static int ts_before(const struct timespec *a, const struct timespec *b) {
    return a->tv_sec < b->tv_sec || (a->tv_sec == b->tv_sec && a->tv_nsec < b->tv_nsec);
}

// Allocates the lowest unallocated piece of [want_lo, want_hi) (within the slot limit), outside the lock. pmu held on entry and on
// return. Returns 0 if there is none.
static int alloc_wanted_locked(expert_cache *c, int helper) {
    if (helper && c->al_bg && c->al_busy >= bg_conc()) return 0;
    const int hi = c->want_hi < c->budget_pieces ? c->want_hi : c->budget_pieces;
    int i = -1;
    for (int k = c->want_lo; k < hi; k++) if (c->pstate[k] == PC_NONE) { i = k; break; }
    if (i < 0) return 0;
    c->pstate[i] = PC_BUSY;
    c->al_busy++;
    pthread_mutex_unlock(&c->pmu);
    uint8_t *p = piece_alloc(c->piece_bytes);
    pthread_mutex_lock(&c->pmu);
    c->al_busy--;
    // test hook SLUICE_TEST_HOLD_PMU_MS=N and SLUICE_TEST_HOLD_PMU_AFTER=K (read once): the allocator that finishes the K-th piece holds the cache lock for N ms (an exit meanwhile must not hang)
    static int hold_ms = -1, hold_after;
    if (hold_ms < 0) {
        hold_ms = getenv("SLUICE_TEST_HOLD_PMU_MS") ? atoi(getenv("SLUICE_TEST_HOLD_PMU_MS")) : 0;
        hold_after = getenv("SLUICE_TEST_HOLD_PMU_AFTER") ? atoi(getenv("SLUICE_TEST_HOLD_PMU_AFTER")) : 1;
    }
    if (hold_ms > 0 && c->pieces_allocated + 1 == (unsigned long long)hold_after) { const int ms = hold_ms; hold_ms = 0; usleep((useconds_t)ms * 1000); }
    c->piece[i] = p;
    c->pstate[i] = PC_LIVE;
    c->n_live++;
    c->pieces_allocated++;
    c->pieces_by_helpers += helper;
    if (helper && c->al_bg && !c->al_stop) {
        const int ms = bg_pace_ms();
        if (ms > 0) {
            struct timespec dl;
            clock_gettime(CLOCK_REALTIME, &dl);
            dl.tv_sec += ms / 1000;
            dl.tv_nsec += (long)(ms % 1000) * 1000000L;
            if (dl.tv_nsec >= 1000000000L) {
                dl.tv_sec += 1;
                dl.tv_nsec -= 1000000000L;
            }
            c->al_next_bg = dl;
        }
    }
    pthread_cond_broadcast(&c->pcv);
    return 1;
}

// exit() (die(), or a quit) with the background growth in flight: the process's exit handlers tear the SYCL runtime down under the allocator threads, which then fail
// in an import (E5.4). This handler, registered after the runtime's own (so it runs first), stops new pieces and waits for the ones being made, for at most 3 s (a
// piece the exiting thread is making itself would never finish). An allocator thread that calls exit() (die() in an import) skips it.
#define EC_LIVE_MAX 16
static expert_cache *g_live[EC_LIVE_MAX];
static int g_n_live_caches;
static pthread_mutex_t g_live_mu = PTHREAD_MUTEX_INITIALIZER;
static __thread int t_is_allocator;

static void quiesce_at_exit(void) {
    if (t_is_allocator) return;
    struct timespec dl;
    clock_gettime(CLOCK_REALTIME, &dl);
    dl.tv_sec += 3;
    if (pthread_mutex_trylock(&g_live_mu)) return; // a thread is adding or removing a cache: not worth a hang at exit
    for (int i = 0; i < g_n_live_caches; i++) {
        expert_cache *c = g_live[i];
        // pmu with the same 3 s limit: a thread that holds it for good (a die() inside an allocator, a test hook) must not hang the exit
        while (pthread_mutex_trylock(&c->pmu)) {
            struct timespec now;
            clock_gettime(CLOCK_REALTIME, &now);
            if (now.tv_sec > dl.tv_sec || (now.tv_sec == dl.tv_sec && now.tv_nsec >= dl.tv_nsec)) {
                if (piece_timing()) fprintf(stderr, "exit: gave up waiting for the expert cache lock after 3 s\n");
                pthread_mutex_unlock(&g_live_mu);
                return;
            }
            usleep(1000);
        }
        c->al_bg = 0;
        c->al_next_bg = (struct timespec){0};
        c->want_lo = c->want_hi = 0;
        pthread_cond_broadcast(&c->pcv);
        if (piece_timing()) { // test log (SLUICE_TEST_IDLE_LOG): how many pieces are in flight
            int busy = 0;
            for (int k = 0; k < c->n_pieces; k++) busy += c->pstate[k] == PC_BUSY;
            if (busy) fprintf(stderr, "exit: waiting for %d expert cache pieces in flight\n", busy);
        }
        for (int k = 0; k < c->n_pieces; k++)
            while (c->pstate[k] == PC_BUSY)
                if (pthread_cond_timedwait(&c->pcv, &c->pmu, &dl)) break;
        pthread_mutex_unlock(&c->pmu);
    }
    pthread_mutex_unlock(&g_live_mu);
}

static void live_add(expert_cache *c) {
    static int registered;
    pthread_mutex_lock(&g_live_mu);
    if (!registered) { registered = 1; atexit(quiesce_at_exit); }
    if (g_n_live_caches < EC_LIVE_MAX) g_live[g_n_live_caches++] = c;
    pthread_mutex_unlock(&g_live_mu);
}

static void live_remove(expert_cache *c) {
    pthread_mutex_lock(&g_live_mu);
    for (int i = 0; i < g_n_live_caches; i++)
        if (g_live[i] == c) { g_live[i] = g_live[--g_n_live_caches]; break; }
    pthread_mutex_unlock(&g_live_mu);
}

static void *allocator_main(void *arg) {
    expert_cache *c = arg;
    t_is_allocator = 1;
    {
        struct sched_param sp = {0};
        (void)pthread_setschedparam(pthread_self(), SCHED_BATCH, &sp);
        (void)setpriority(PRIO_PROCESS, 0, 10);
    }
    pthread_mutex_lock(&c->pmu);
    while (!c->al_stop) {
        if (c->al_bg && c->want_hi > c->want_lo && c->al_next_bg.tv_sec != 0) {
            struct timespec now;
            clock_gettime(CLOCK_REALTIME, &now);
            if (ts_before(&now, &c->al_next_bg)) {
                const struct timespec dl = c->al_next_bg;
                if (pthread_cond_timedwait(&c->pcv, &c->pmu, &dl) == ETIMEDOUT &&
                    c->al_next_bg.tv_sec == dl.tv_sec && c->al_next_bg.tv_nsec == dl.tv_nsec)
                    c->al_next_bg = (struct timespec){0};
                continue;
            }
            c->al_next_bg = (struct timespec){0};
        }
        if (!alloc_wanted_locked(c, 1)) {
            pthread_cond_wait(&c->pcv, &c->pmu);
            continue;
        }
        if (c->al_bg && !c->al_stop && bg_pace_ms() == 0) {
            pthread_mutex_unlock(&c->pmu);
            sched_yield();
            pthread_mutex_lock(&c->pmu);
        }
    }
    pthread_mutex_unlock(&c->pmu);
    return NULL;
}

// The load in progress will take `fresh` never-used slots from n_used on: allocates the pieces they lie in, in parallel, and
// returns when all of them are live (a pending one is left for ensure_piece to take back). The taker only waits: the helpers do the work.
static void reserve_fresh(expert_cache *c, int fresh) {
    if (!c->shared || fresh <= 0) return;
    int first = c->n_used / c->spp, last = (c->n_used + fresh - 1) / c->spp;
    if (last >= c->n_pieces) last = c->n_pieces - 1;
    pthread_mutex_lock(&c->pmu);
    c->al_bg = 0;
    c->al_next_bg = (struct timespec){0};
    c->want_lo = first;
    c->want_hi = last + 1;
    pthread_cond_broadcast(&c->pcv);
    for (int k = first; k <= last && k < c->budget_pieces; k++)
        while (c->pstate[k] == PC_BUSY || c->pstate[k] == PC_NONE) pthread_cond_wait(&c->pcv, &c->pmu);
    c->want_lo = c->want_hi = 0;
    pthread_mutex_unlock(&c->pmu);
}

// Fixed cache: makes every piece of the slot limit now and returns when all are live (the cache is empty, so nothing else touches the table).
void ec_preallocate(expert_cache *c) {
    if (!c->shared) return;
    pthread_mutex_lock(&c->pmu);
    const int hi = c->budget_pieces < c->n_pieces ? c->budget_pieces : c->n_pieces;
    c->al_bg = 0;
    c->al_next_bg = (struct timespec){0};
    c->want_lo = 0;
    c->want_hi = hi;
    pthread_cond_broadcast(&c->pcv);
    for (int k = 0; k < hi; k++)
        while (c->pstate[k] == PC_BUSY || c->pstate[k] == PC_NONE) pthread_cond_wait(&c->pcv, &c->pmu);
    c->want_lo = c->want_hi = 0;
    pthread_mutex_unlock(&c->pmu);
}

// Fresh slots a load of nmiss misses will take: the free list is used first, evictions take no fresh slot.
static void reserve_for(expert_cache *c, int nmiss) {
    if (!c->shared) return;
    int takeable = c->n_slots - (c->n_used - c->n_free);
    if (takeable < 0) takeable = 0;
    reserve_fresh(c, (nmiss < takeable ? nmiss : takeable) - c->n_free);
}

// The slot's piece must be allocated before the slot is used: a pending piece is taken back, a busy one waited for, a missing one
// allocated here (normally reserve_for has done it).
static void ensure_piece(expert_cache *c, int s) {
    const int i = s / c->spp;
    pthread_mutex_lock(&c->pmu);
    for (;;) {
        if (c->pstate[i] == PC_LIVE) break;
        if (c->pstate[i] == PC_PENDING) {
            c->pstate[i] = PC_LIVE;
            c->n_pending--;
            break;
        }
        if (c->pstate[i] == PC_BUSY) {
            pthread_cond_wait(&c->pcv, &c->pmu);
            continue;
        }
        c->pstate[i] = PC_BUSY;
        pthread_mutex_unlock(&c->pmu);
        uint8_t *p = piece_alloc(c->piece_bytes);
        pthread_mutex_lock(&c->pmu);
        c->piece[i] = p;
        c->pstate[i] = PC_LIVE;
        c->n_live++;
        c->pieces_allocated++;
        pthread_cond_broadcast(&c->pcv);
        break;
    }
    pthread_mutex_unlock(&c->pmu);
}

// The per-layer quota of a batch: what a layer keeps of the limit after one pinned layer and one layer's acquire reserve, shared by the layers of
// the cache. Layers holding more than this give up slots first.
// A layer weighs its visits: a layer visited k times of the cache's n_visits keeps k / n_visits of what is left (with one visit each, the same share).
static int quota_of(const expert_cache *c, int layer) {
    const int q = (int)((long)(c->n_slots - 2 * c->n_experts) * c->vcount[layer] / c->n_visits);
    return q < 1 ? 1 : q;
}

// Claims a slot: a free one, else a never-used one, else a victim. Never a read-ahead or protected slot (pinned ones are not in the list).
// batch (with the quota on): the coldest slot of a layer holding more than its quota, else the coldest slot; otherwise the coldest slot.
static int take_slot(expert_cache *c, int batch) {
    int s;
    if (c->n_used - c->n_free < c->n_slots) {
        s = c->n_free ? c->free_slots[--c->n_free] : c->n_used++;
        pub_slots_update(c);
    } else {
        s = NIL;
        if (batch && c->quota_on) {
            uint64_t best = UINT64_MAX;
            for (int t = c->lru_tail; t != NIL; t = c->slots[t].prev) {
                const slot *x = &c->slots[t];
                if (x->prefetched || x->protect) continue;
                if (c->layer_n[x->layer] <= quota_of(c, x->layer)) continue;
                const uint64_t h = c->key[x->layer] ? c->key[x->layer][x->expert] : 0;
                if (s == NIL || h < best) { s = t; best = h; if (!h) break; }
            }
        }
        if (s == NIL) {
            s = c->lru_tail;
            while (s != NIL && (c->slots[s].prefetched || c->slots[s].protect)) s = c->slots[s].prev;
        }
        if (s == NIL) die("expert cache has no free slot");
        lru_unlink(c, s);
        slot *x = &c->slots[s];
        map_store(c, x->layer * c->n_experts + x->expert, NIL);
        slot_tier_store(c, s, EC_TIER_NVME);
        c->layer_n[x->layer]--;
        c->stats.evictions++;
    }
    if (c->shared) ensure_piece(c, s);
    return s;
}

// A locked page cannot be dropped, so unlock around it, leaving the range locked on fault.
static void release_slot_memory(expert_cache *c, int s) {
    uint8_t *p = slot_ptr(c, s);
#ifndef SLUICE_NO_MLOCK // -DSLUICE_SANITIZE: nothing is locked (util.c map_locked)
    if (munlock(p, c->slot_bytes)) die_errno("munlock expert slot");
#endif
    if (madvise(p, c->slot_bytes, MADV_DONTNEED)) die_errno("madvise expert slot");
#ifndef SLUICE_NO_MLOCK
    if (mlock2(p, c->slot_bytes, MLOCK_ONFAULT)) { // as map_locked (util.c): a low memlock limit leaves the cache unlocked, it does not end the run
        static int warned;
        if (!warned) fprintf(stderr, "warning: mlock2 of an expert slot failed (%s), the cache can be swapped\n", strerror(errno));
        warned = 1;
    }
#endif
    c->slots[s].paged = 0;
}

// Frees the prefetched slots nobody has acquired: unmap, back on the free list. Not evictions. Slots read by ec_prefetch_ahead stay when
// the visit they are read for is above upto. Their reads have finished (the caller waited for them).
static void drop_prefetched(expert_cache *c, int upto) {
    int w = 0;
    int dropped = 0;
    for (int i = 0; i < c->n_pf; i++) {
        const int s = c->pf_slot[i];
        slot *x = &c->slots[s];
        if (!x->prefetched || x->pinned) continue;
        if (x->ahead && x->visit > upto) { c->pf_slot[w++] = s; continue; }
        lru_unlink(c, s);
        map_store(c, x->layer * c->n_experts + x->expert, NIL);
        slot_tier_store(c, s, EC_TIER_NVME);
        c->layer_n[x->layer]--;
        x->layer = NIL;
        x->prefetched = 0;
        x->ahead = 0;
        c->free_slots[c->n_free++] = s;
        dropped = 1;
    }
    c->n_pf = w;
    if (dropped) pub_slots_update(c);
}


// Reads part (0 gate, 1 up, 2 down) of one expert into its slot. Thread-safe: each part has one writer.
// Test switch: SLUICE_TEST_READ_DELAY_MS=N (read once) makes every expert part read take N ms longer, so a read-ahead is still in flight when a test looks.
static int read_delay_ms(void) {
    static int ms = -1;
    if (ms < 0) ms = getenv("SLUICE_TEST_READ_DELAY_MS") ? atoi(getenv("SLUICE_TEST_READ_DELAY_MS")) : 0;
    return ms;
}

static __thread int t_is_reader; // set on the reader threads

// Test switch SLUICE_TEST_READ_LOG=FILE (read once, E5.12): one binary record for every expert part read by a reader thread: cache id, visit, layer, expert, part, the aligned file
// range (base, span), the start and end time, the number of reads in flight when it started, whether the read was an acquire's own (demand), and whether that acquire was in a batch (batch: 1) or a single token (0: the decode, the preload). tools/read_log.py reads it.
typedef struct { int32_t cache, visit, layer, expert, part, demand, inflight, batch; uint64_t base, span; double t0, t1; } read_rec;
static FILE *read_log_file;
static pthread_mutex_t read_log_mu = PTHREAD_MUTEX_INITIALIZER;
static atomic_int read_log_inflight;
static int read_log_on(void) {
    static int init;
    if (!init) {
        init = 1;
        const char *p = getenv("SLUICE_TEST_READ_LOG");
        if (p && !(read_log_file = fopen(p, "wb"))) die_errno("open %s", p);
    }
    return read_log_file != NULL;
}

static void part_range(const expert_cache *c, int layer, int expert, int part, uint64_t *base, uint64_t *span) {
    const expert_layer_spec *sp = &c->specs[layer];
    uint64_t off = part == 0 ? sp->gate_off : part == 1 ? sp->up_off : sp->down_off;
    const uint32_t bytes = part == 0 ? sp->gate_bytes : part == 1 ? sp->up_bytes : sp->down_bytes;
    if (!bytes) { *base = *span = 0; return; }
    off += (uint64_t)expert * bytes;
    *base = align_down(off);
    *span = aligned_span(off, bytes);
}

void ec_add_file(expert_cache *c, int file, const char *path) {
    if (file < 1 || file >= EC_MAX_FILES) die("expert cache: %s is file %d of the model, at most %d files are read", path, file + 1, EC_MAX_FILES);
    if (c->more_fd[file]) return;
    c->more_fd[file] = open(path, O_RDONLY | O_DIRECT);
    if (c->more_fd[file] < 0) die_errno("open %s with O_DIRECT", path);
}

// The descriptor an encoded offset names, and the offset in that file.
static int file_of(const expert_cache *c, uint64_t at, uint64_t *off) {
    const int file = (int)(at >> EC_FILE_SHIFT);
    *off = at & (((uint64_t)1 << EC_FILE_SHIFT) - 1);
    if (!file) return c->fd;
    if (file >= EC_MAX_FILES || !c->more_fd[file]) die("expert cache: no file %d was added", file);
    return c->more_fd[file];
}

// Reads n bytes at off; the file may end before them once `need` bytes are there (the page-aligned span of an expert at the end of a part of a split model).
static void read_span(int fd, uint8_t *dst, size_t n, size_t need, uint64_t off) {
    size_t got = 0;
    while (got < need) {
        const ssize_t r = pread(fd, dst + got, n - got, (off_t)(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            die_errno("pread at offset %llu", (unsigned long long)(off + got));
        }
        if (r == 0) die("unexpected end of file at offset %llu", (unsigned long long)(off + got));
        got += (size_t)r;
    }
}

static void load_part(expert_cache *c, int layer, int slot_idx, int expert, int part) {
    atomic_fetch_add(t_is_reader ? &c->parts_readers : &c->parts_other, 1);
    if (read_delay_ms() > 0) usleep((useconds_t)read_delay_ms() * 1000);
    const expert_layer_spec *sp = &c->specs[layer];
    uint64_t off;
    uint32_t bytes;
    size_t start = 0;
    switch (part) {
        case 0: off = sp->gate_off; bytes = sp->gate_bytes; break;
        case 1: off = sp->up_off; bytes = sp->up_bytes; start = gate_slot_span(sp); break;
        default: off = sp->down_off; bytes = sp->down_bytes; start = gate_slot_span(sp) + align_up(sp->up_bytes) + SECTOR; break;
    }
    if (!bytes) return;
    off += (uint64_t)expert * bytes;
    uint64_t base = align_down(off);
    uint64_t span = aligned_span(off, bytes);
    uint8_t *dst = slot_ptr(c, slot_idx) + start;
    uint64_t at;
    const int fd = file_of(c, base, &at);
    read_span(fd, dst, (size_t)span, (size_t)(off - base) + bytes, at);
    if (c->repack) {
        c->repack(c->repack_ctx, layer, part, dst + (off - base), bytes);
        atomic_fetch_add(&c->repacks, 1);
    }
}

// E5.12: reads part of k experts of one layer, with consecutive ids, in one preadv: the experts' ranges follow each other in the file (their weights are one tensor), so one read
// from the first start to the last end fills every slot. A 4 KiB page that two neighbours share (the weights of an expert do not start on a page) is read once, into the
// first slot, and copied to the start of the next. The sizes and alignment are those of the single reads: a slot's bytes are the same either way.
static void readv_full(int fd, struct iovec *iov, int n, uint64_t off, uint64_t need) { // as read_span: need bytes from off must be there
    const uint64_t end = off + need;
    while (n && off < end) {
        ssize_t r = preadv(fd, iov, n, (off_t)off);
        if (r < 0) {
            if (errno == EINTR) continue;
            die_errno("preadv at offset %llu", (unsigned long long)off);
        }
        if (r == 0) die("unexpected end of file at offset %llu", (unsigned long long)off);
        off += (uint64_t)r;
        size_t left = (size_t)r;
        while (n && left >= iov->iov_len) {
            left -= iov->iov_len;
            iov++;
            n--;
        }
        if (n && left) {
            iov->iov_base = (char *)iov->iov_base + left;
            iov->iov_len -= left;
        }
    }
}

#define EC_RUN_MAX_CAP 64 // below IOV_MAX
static int merge_max(void) {
    static int m = -1;
    if (m < 0) {
        const char *e = getenv("SLUICE_TEST_NO_MERGE");
        const char *x = getenv("SLUICE_TEST_MERGE_MAX");
        m = e && *e && *e != '0' ? 1 : x ? atoi(x) : 8;
        if (m < 1) m = 1;
        if (m > EC_RUN_MAX_CAP) m = EC_RUN_MAX_CAP;
    }
    return m;
}

static void load_run(expert_cache *c, long i0, int k, int part, uint64_t *log_base, uint64_t *log_span) {
    const ec_ent e0 = c->ent[i0 % c->ent_cap];
    if (k == 1) {
        if (log_base) part_range(c, e0.layer, e0.expert, part, log_base, log_span);
        load_part(c, e0.layer, e0.slot, e0.expert, part);
        atomic_fetch_add(&c->reads, 1);
        return;
    }
    atomic_fetch_add(t_is_reader ? &c->parts_readers : &c->parts_other, (unsigned long long)k);
    if (read_delay_ms() > 0) usleep((useconds_t)read_delay_ms() * 1000);
    const expert_layer_spec *sp = &c->specs[e0.layer];
    uint32_t bytes;
    uint64_t part_off;
    size_t start = 0;
    switch (part) {
        case 0: part_off = sp->gate_off; bytes = sp->gate_bytes; break;
        case 1: part_off = sp->up_off; bytes = sp->up_bytes; start = gate_slot_span(sp); break;
        default: part_off = sp->down_off; bytes = sp->down_bytes; start = gate_slot_span(sp) + align_up(sp->up_bytes) + SECTOR; break;
    }
    if (!bytes) return;
    struct iovec iov[EC_RUN_MAX_CAP];
    uint8_t *dst[EC_RUN_MAX_CAP];
    uint64_t base[EC_RUN_MAX_CAP], off[EC_RUN_MAX_CAP], span[EC_RUN_MAX_CAP], ov[EC_RUN_MAX_CAP];
    for (int j = 0; j < k; j++) {
        const ec_ent e = c->ent[(i0 + j) % c->ent_cap];
        if (e.expert != e0.expert + j || e.layer != e0.layer) die("expert cache: a merged read of experts that are not consecutive");
        off[j] = part_off + (uint64_t)e.expert * bytes;
        base[j] = align_down(off[j]);
        span[j] = aligned_span(off[j], bytes);
        dst[j] = slot_ptr(c, e.slot) + start;
        ov[j] = j ? base[j - 1] + span[j - 1] - base[j] : 0; // the page shared with the expert before (0 or one sector)
        if (ov[j] > SECTOR || (j && base[j - 1] + span[j - 1] < base[j])) die("expert cache: a merged read of experts that do not touch");
        iov[j] = (struct iovec){dst[j] + ov[j], (size_t)(span[j] - ov[j])};
    }
    if (log_base) {
        *log_base = base[0];
        *log_span = base[k - 1] + span[k - 1] - base[0];
    }
    uint64_t at;
    const int fd = file_of(c, base[0], &at);
    readv_full(fd, iov, k, at, off[k - 1] + bytes - base[0]);
    for (int j = 1; j < k; j++)
        if (ov[j]) memcpy(dst[j], dst[j - 1] + span[j - 1] - ov[j], (size_t)ov[j]);
    if (c->repack)
        for (int j = 0; j < k; j++) {
            c->repack(c->repack_ctx, e0.layer, part, dst[j] + (off[j] - base[j]), bytes);
            atomic_fetch_add(&c->repacks, 1);
        }
    atomic_fetch_add(&c->reads, 1);
    atomic_fetch_add(&c->merged_reads, 1);
}

static void *reader_main(void *arg) {
    expert_cache *c = arg;
    t_is_reader = 1;
    pthread_mutex_lock(&c->rmu);
    for (;;) {
        long t;
        ec_ent e;
        for (;;) {
            while (!c->stop && c->q_next >= 3 * c->n_ent) pthread_cond_wait(&c->rwake, &c->rmu);
            if (c->stop) goto out;
            t = c->q_next++;
            e = c->ent[(t / 3) % c->ent_cap];
            if (e.run) break; // an entry with run 0 is read by the run before it
        }
        pthread_mutex_unlock(&c->rmu);
        if (read_log_on()) {
            read_rec r = {.cache = c->log_id, .visit = e.visit, .layer = e.layer, .expert = e.expert, .part = (int)(t % 3), .demand = c->q_demand, .inflight = atomic_fetch_add(&read_log_inflight, 1) + 1, .batch = c->log_batch};
            r.t0 = now_sec();
            load_run(c, t / 3, e.run, r.part, &r.base, &r.span);
            r.t1 = now_sec();
            atomic_fetch_sub(&read_log_inflight, 1);
            pthread_mutex_lock(&read_log_mu);
            fwrite(&r, sizeof r, 1, read_log_file);
            pthread_mutex_unlock(&read_log_mu);
        } else load_run(c, t / 3, e.run, (int)(t % 3), NULL, NULL);
        pthread_mutex_lock(&c->rmu);
        c->layer_pend[e.visit] -= e.run;
        c->q_unfinished -= e.run;
        if (c->q_unfinished == 0 && !c->q_demand) c->q_acc += now_sec() - c->q_t0; // the busy period ends with its last read
        if (c->layer_pend[e.visit] == 0 || c->q_unfinished == 0) pthread_cond_broadcast(&c->rdone);
    }
out:
    pthread_mutex_unlock(&c->rmu);
    return NULL;
}

// Queues the reads of n experts of one layer and returns at once. demand: the reads are an ec_acquire's own (the queue must be empty).
// merge: the experts are read in runs of consecutive ids (E5.12: a batch's reads; a single token's misses keep one read for each part of each expert, to be spread over the readers).
static void q_append(expert_cache *c, int visit, const int *slots, const int *experts, int n, int demand, int merge) {
    if (n <= 0) return;
    int ord[n];
    for (int i = 0; i < n; i++) ord[i] = i;
    if (merge && merge_max() > 1)
        for (int i = 1; i < n; i++) { // by expert id: insertion sort (n is at most the number of experts of a layer)
            const int v = ord[i];
            int j = i;
            for (; j > 0 && experts[ord[j - 1]] > experts[v]; j--) ord[j] = ord[j - 1];
            ord[j] = v;
        }
    pthread_mutex_lock(&c->rmu);
    if (c->q_unfinished == 0) {
        c->q_demand = demand;
        c->q_t0 = now_sec();
    } else if (demand) die("expert cache: demand reads queued behind prefetch reads");
    const int cap = merge ? merge_max() : 1;
    long head = -1;
    for (int i = 0; i < n; i++) {
        const int o = ord[i];
        ec_ent *en = &c->ent[(c->n_ent++) % c->ent_cap];
        *en = (ec_ent){visit, c->vlayer[visit], slots[o], experts[o], 1};
        if (head >= 0 && cap > 1) {
            ec_ent *h = &c->ent[head % c->ent_cap];
            if (h->run < cap && experts[o] == h->expert + h->run) { // the next id of the run: its range follows the run's
                h->run++;
                en->run = 0;
                continue;
            }
        }
        head = c->n_ent - 1;
    }

    c->q_unfinished += 3 * n;
    c->layer_pend[visit] += 3 * n;
    pthread_cond_broadcast(&c->rwake);
    pthread_mutex_unlock(&c->rmu);
}

// Blocks until the queued reads of visits 0..upto have finished (upto < 0: all of them). Returns the time spent blocked.
static double q_wait(expert_cache *c, int upto) {
    pthread_mutex_lock(&c->rmu);
    const double t = now_sec();
    for (;;) {
        int busy = 0;
        if (upto < 0) busy = c->q_unfinished > 0;
        else for (int l = 0; l <= upto && l < c->n_visits && !busy; l++) busy = c->layer_pend[l] > 0;
        if (!busy) break;
        pthread_cond_wait(&c->rdone, &c->rmu);
    }
    const double blocked = now_sec() - t;
    pthread_mutex_unlock(&c->rmu);
    return blocked;
}

// Adds the finished prefetch busy periods to the stats (the decoding thread's), with the time this wait was blocked.
static void q_fold(expert_cache *c, double blocked) {
    pthread_mutex_lock(&c->rmu);
    c->stats.prefetch_seconds += c->q_acc;
    c->q_acc = 0;
    pthread_mutex_unlock(&c->rmu);
    c->stats.prefetch_wait_seconds += blocked;
}

void ec_set_key(expert_cache *c, int layer, const uint64_t *key) { c->key[layer] = key; }

int ec_n_visits(const expert_cache *c) { return c->n_visits; }

int ec_layer_quota(const expert_cache *c, int layer) { return quota_of(c, layer); }

void ec_set_quota(expert_cache *c, int on) {
    c->quota_on = on != 0;
    c->stats.quota_batches += on != 0;
}

void ec_expect_next(expert_cache *c, int visit) { c->expect = visit; }

uint64_t ec_readahead_dropped(const expert_cache *c) { return c->dropped; }

void ec_prefetch_wait(expert_cache *c) {
    q_fold(c, q_wait(c, -1));
    c->q_old = 0;
}

void ec_acquire(expert_cache *c, int visit, const int *ids, int n, int in_batch, expert_ptrs *out) {
    const int layer = c->vlayer[visit]; // whose weights; the visit is the position in the order
    // The reads of this visit (and of earlier ones, whose unused slots are dropped below) must have finished; an ec_prefetch run is dropped
    // wholesale, so all of it must. Reads of later visits (ec_prefetch_ahead) go on.
    q_fold(c, q_wait(c, c->q_old ? -1 : visit));
    if (c->q_old && c->q_unfinished == 0) c->q_old = 0;
    if (c->n_pinned) die("ec_acquire with experts still pinned");
    c->in_batch = in_batch;
    if (visit != c->expect) {
        // Out of order (model_preload acquires only layers with picks; a decode that starts anywhere): the room rule of the read-ahead calls
        // assumed another layer was next. Drop all read-ahead slots and protections, so this acquire sees the cache minus nothing held.
        q_fold(c, q_wait(c, -1));
        c->q_old = 0;
        int w = 0;
        int freed_any = 0;
        for (int i = 0; i < c->n_pf; i++) {
            const int s = c->pf_slot[i];
            slot *x = &c->slots[s];
            if (!x->prefetched || x->pinned) continue;
            if (!x->ahead) { c->pf_slot[w++] = s; continue; } // an ec_prefetch run is dropped by the rule below, as in Y4
            lru_unlink(c, s);
            map_store(c, x->layer * c->n_experts + x->expert, NIL);
            slot_tier_store(c, s, EC_TIER_NVME);
            c->layer_n[x->layer]--;
            x->layer = NIL;
            x->prefetched = 0;
            x->ahead = 0;
            c->free_slots[c->n_free++] = s;
            c->dropped++;
            freed_any = 1;
        }
        c->n_pf = w;
        if (freed_any) pub_slots_update(c);
        for (int i = 0; i < c->n_pr; i++) c->slots[c->pr_slot[i]].protect = 0;
        c->n_pr = 0;
    }
    c->expect = visit + 1 >= c->n_visits ? 0 : visit + 1;
    { // the protection of the resident experts held for this visit and the earlier ones ends here
        int w = 0;
        for (int i = 0; i < c->n_pr; i++) {
            slot *x = &c->slots[c->pr_slot[i]];
            if (!x->protect) continue;
            if (x->visit <= visit) { x->protect = 0; continue; }
            c->pr_slot[w++] = c->pr_slot[i];
        }
        c->n_pr = w;
    }

    int *miss_idx = c->miss_idx, *miss_slot = c->miss_slot, *miss_expert = c->miss_expert;
    int nmiss = 0;

    const int telem = atomic_load_explicit(&c->telem_on, memory_order_relaxed);
    // Pin the hits first, so that no miss can evict an expert this layer needs.
    for (int i = 0; i < n; i++) {
        const int idx = layer * c->n_experts + ids[i];
        int s = map_load(c, idx);
        if (s != NIL) {
            lru_unlink(c, s);
            // A prefetched slot was read early: it still counts fresh, so releasing it
            // in a batch puts it at the cold end like one this call loaded.
            const int was_pf = c->slots[s].prefetched;
            if (was_pf) {
                c->slots[s].prefetched = 0;
                c->slots[s].ahead = 0;
                c->stats.prefetch_used++;
            }
            c->slots[s].pinned = 1;
            c->slots[s].fresh = was_pf;
            slot_tier_store(c, s, EC_TIER_PINNED);
            c->pinned[c->n_pinned++] = s;
            c->stats.hits++;
            if (__builtin_expect(telem, 0))
                atomic_fetch_add_explicit(&c->telem_routed[idx], 1u, memory_order_relaxed);
        } else {
            miss_idx[nmiss++] = i;
            c->stats.misses++;
            if (__builtin_expect(telem, 0)) {
                atomic_fetch_add_explicit(&c->telem_routed[idx], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&c->telem_misses[idx], 1u, memory_order_relaxed);
            }
        }
    }
    // Prefetched experts this layer did not use are dropped; their slots keep their pages for the next load.
    if (c->n_pf) drop_prefetched(c, visit);
    if (nmiss) q_fold(c, q_wait(c, -1)); // our own reads go behind none: the queue is empty (take_slot below also skips slots still being read)
    reserve_for(c, nmiss);
    for (int m = 0; m < nmiss; m++) {
        int s = take_slot(c, in_batch);
        int e = ids[miss_idx[m]];
        c->slots[s] = (slot){.layer = layer, .expert = e, .prev = NIL, .next = NIL, .pinned = 1, .fresh = 1, .prefetched = 0, .ahead = 0, .protect = 0, .paged = 1};
        c->layer_n[layer]++;
        slot_tier_store(c, s, EC_TIER_PINNED);
        map_store(c, layer * c->n_experts + e, s);
        c->pinned[c->n_pinned++] = s;
        miss_slot[m] = s;
        miss_expert[m] = e;
    }

    const expert_layer_spec *sp = &c->specs[layer];
    if (nmiss) {
        double t0 = now_sec();
        // A single-token miss (the decode) reads on the reader threads too, not on the compute pool: up to 3 reads of each missing expert in flight (the pool had one a worker: 4 with -t 4),
        // on any of the CPUs the readers may use (all online ones, the E-cores included), while the pool, which is cpu0-3 on the GPU path, stays the computation. The readers sleep on a
        // condition variable when nothing is queued.
        c->log_batch = in_batch;
        q_append(c, visit, miss_slot, miss_expert, nmiss, 1, in_batch); // batch or single token: the same reads on the reader threads
        q_wait(c, -1);
        c->stats.io_seconds += now_sec() - t0;
        for (int m = 0; m < nmiss; m++) {
            int e = miss_expert[m];
            c->stats.bytes_read += (sp->gate_bytes ? aligned_span(sp->gate_off + (uint64_t)e * sp->gate_bytes, sp->gate_bytes) : 0) +
                                   aligned_span(sp->up_off + (uint64_t)e * sp->up_bytes, sp->up_bytes) +
                                   aligned_span(sp->down_off + (uint64_t)e * sp->down_bytes, sp->down_bytes);
        }
    }

    size_t up_start = gate_slot_span(sp);
    size_t down_start = up_start + align_up(sp->up_bytes) + SECTOR;
    for (int i = 0; i < n; i++) {
        int e = ids[i];
        const uint8_t *base = slot_ptr(c, map_load(c, layer * c->n_experts + e));
        uint64_t g = sp->gate_off + (uint64_t)e * sp->gate_bytes;
        uint64_t u = sp->up_off + (uint64_t)e * sp->up_bytes;
        uint64_t d = sp->down_off + (uint64_t)e * sp->down_bytes;
        out[i].gate = sp->gate_bytes ? base + (g - align_down(g)) : NULL;
        out[i].up = base + up_start + (u - align_down(u));
        out[i].down = base + down_start + (d - align_down(d));
    }
}

void ec_release(expert_cache *c) {
    for (int i = 0; i < c->n_pinned; i++) {
        int s = c->pinned[i];
        slot *x = &c->slots[s];
        x->pinned = 0;
        slot_tier_store(c, s, EC_TIER_RAM);
        // A batch load is the next victim, unless its layer is under its quota: then it is kept like any used expert.
        if (x->fresh && c->in_batch && !(c->quota_on && c->layer_n[x->layer] <= quota_of(c, x->layer))) lru_push_cold(c, s);
        else lru_push_mru(c, s);
    }
    c->n_pinned = 0;
}

// Picks the slots for the absent experts of ids (room permitting), fills the tables, queues the reads and returns. ahead: ec_prefetch_ahead.
static void prefetch_impl(expert_cache *c, int visit, const int *ids, int n, int ahead) {
    const int layer = c->vlayer[visit];
    // Slots read ahead and not yet used, and protected ones: count them (they are not victims), forget the records of ones that left.
    int n_out = 0, n_prot = 0, w = 0;
    for (int i = 0; i < c->n_pf; i++) {
        const int s = c->pf_slot[i];
        if (!c->slots[s].prefetched) continue;
        c->pf_slot[w++] = s;
        n_out++;
    }
    c->n_pf = w;
    w = 0;
    for (int i = 0; i < c->n_pr; i++) {
        if (!c->slots[c->pr_slot[i]].protect) continue;
        c->pr_slot[w++] = c->pr_slot[i];
        n_prot++;
    }
    c->n_pr = w;
    int room, moved = 0;
    if (ahead) {
        // Read ahead holds slots until their layer comes, so every call works inside one budget: the pinned layer, the slots held for the
        // layers ahead (read ahead and unused, plus protected) and the loads of this call stay within n_slots, and within n_slots - n_experts
        // when the call is for a layer beyond the next acquire (a layer in between has not been acquired yet, whatever its own call got).
        // Then the acquire that follows (after the pinned layer's release) always has n_experts slots that are free or victims: its hits are
        // among the held ones, its misses find slots that are neither read ahead nor protected. A call with no budget reads and protects
        // nothing (the depth falls by itself); a call for the next acquire itself needs no reserve (nothing is held beyond it).
        room = c->n_slots - c->n_pinned - n_out - n_prot - (visit == c->expect ? 0 : c->n_experts);
        // Present experts of this layer, in ids order, as far as the budget goes: to the MRU end, and protected until an acquire of their layer
        // (a later call for a farther layer must not take them); the rest stay ordinary victims.
        for (int i = 0; i < n && room > 0; i++) {
            const int s = map_load(c, layer * c->n_experts + ids[i]);
            if (s == NIL || c->slots[s].pinned || c->slots[s].prefetched) continue;
            lru_unlink(c, s);
            lru_push_mru(c, s);
            if (!c->slots[s].protect) { c->slots[s].protect = 1; c->slots[s].visit = visit; c->pr_slot[c->n_pr++] = s; room--; }
            else if (c->slots[s].visit < visit) c->slots[s].visit = visit; // held for a later visit of the layer too
        }
    } else {
        // ec_prefetch (the classic path): the rule of the Y4 build. Present experts go to the MRU end first, so take_slot cannot evict one of them
        // while this call fills the cache.
        for (int i = 0; i < n; i++) {
            const int s = map_load(c, layer * c->n_experts + ids[i]);
            if (s != NIL && !c->slots[s].pinned && !c->slots[s].prefetched) {
                lru_unlink(c, s);
                lru_push_mru(c, s);
                moved++;
            }
        }
        room = c->n_slots - c->n_pinned - n_out - n_prot - moved;
    }
    int *load_slot = c->miss_slot, *load_expert = c->miss_expert; // scratch: n <= n_experts; the queue copies them
    int nload = 0;
    if (c->shared) {
        int nabsent = 0;
        for (int i = 0; i < n && nabsent < room; i++) nabsent += map_load(c, layer * c->n_experts + ids[i]) == NIL;
        reserve_for(c, nabsent);
    }
    for (int i = 0; i < n && nload < room; i++) {
        const int e = ids[i];
        if (map_load(c, layer * c->n_experts + e) != NIL) continue;
        const int s = take_slot(c, 1);
        c->slots[s] = (slot){.layer = layer, .visit = visit, .expert = e, .prev = NIL, .next = NIL, .fresh = 1, .prefetched = 1, .ahead = ahead, .protect = 0, .paged = 1};
        c->layer_n[layer]++;
        slot_tier_store(c, s, EC_TIER_PREFETCH);
        map_store(c, layer * c->n_experts + e, s);
        lru_push_mru(c, s);
        c->pf_slot[c->n_pf++] = s;
        load_slot[nload] = s;
        load_expert[nload++] = e;
    }
    if (!nload) return;
    const expert_layer_spec *sp = &c->specs[layer];
    if (!ahead) c->q_old = 1;
    q_append(c, visit, load_slot, load_expert, nload, 0, 1);
    for (int m = 0; m < nload; m++) {
        const int e = load_expert[m];
        c->stats.prefetch_bytes += (sp->gate_bytes ? aligned_span(sp->gate_off + (uint64_t)e * sp->gate_bytes, sp->gate_bytes) : 0) +
                                   aligned_span(sp->up_off + (uint64_t)e * sp->up_bytes, sp->up_bytes) +
                                   aligned_span(sp->down_off + (uint64_t)e * sp->down_bytes, sp->down_bytes);
    }
    c->stats.prefetched += nload;
    if (c->pf_blocking) ec_prefetch_wait(c);
}

void ec_prefetch(expert_cache *c, int visit, const int *ids, int n) {
    ec_prefetch_wait(c); // one run at a time; drop_prefetched frees slots the last run was filling
    drop_prefetched(c, INT_MAX);
    prefetch_impl(c, visit, ids, n, 0);
}

void ec_prefetch_ahead(expert_cache *c, int visit, const int *ids, int n) {
    if (c->q_old) ec_prefetch_wait(c); // an ec_prefetch run is not mixed with these
    prefetch_impl(c, visit, ids, n, 1);
}

// Shared mode: empties every live piece above the kept ones. All the tables that name its slots are cleared
// before the piece goes on the pending list, so no later lookup can reach it. Nothing is freed here.
static void empty_high_pieces(expert_cache *c, int n) {
    const int keep = (n + c->spp - 1) / c->spp;
    const int limit = keep * c->spp;
    int emptied = 0;
    pthread_mutex_lock(&c->pmu);
    c->budget_pieces = keep < (c->max_slots + c->spp - 1) / c->spp ? keep : (c->max_slots + c->spp - 1) / c->spp; // no piece above it is allocated from now on
    for (int i = keep; i < c->n_pieces; i++) {
        while (c->pstate[i] == PC_BUSY) pthread_cond_wait(&c->pcv, &c->pmu); // an allocator is finishing it
        if (c->pstate[i] != PC_LIVE) continue;
        for (int s = i * c->spp; s < (i + 1) * c->spp && s < c->max_slots && s < c->n_used; s++) {
            slot *x = &c->slots[s];
            if (x->layer == NIL) continue;
            if (x->pinned) die("ec_set_slots with a pinned slot");
            lru_unlink(c, s);
            map_store(c, x->layer * c->n_experts + x->expert, NIL);
            slot_tier_store(c, s, EC_TIER_NVME);
            c->layer_n[x->layer]--;
            x->layer = NIL;
            x->prefetched = 0;
            x->ahead = 0;
            x->protect = 0;
            c->stats.evictions++;
        }
        c->pstate[i] = PC_PENDING;
        c->n_pending++;
        emptied++;
    }
    pthread_mutex_unlock(&c->pmu);
    if (c->n_used > limit) {
        int w = 0;
        for (int i = 0; i < c->n_free; i++) if (c->free_slots[i] < limit) c->free_slots[w++] = c->free_slots[i];
        c->n_free = w;
        c->n_used = limit;
        pub_slots_update(c);
    }
    int w = 0;
    for (int i = 0; i < c->n_pf; i++) if (c->pf_slot[i] < limit) c->pf_slot[w++] = c->pf_slot[i];
    c->n_pf = w;
    (void)emptied;
}

void ec_set_slots(expert_cache *c, int n) {
    if (n < c->n_experts) n = c->n_experts;
    if (n > c->max_slots) n = c->max_slots;
    // An unchanged limit changes nothing and waits for nothing (E5.5): the governor calls this every tick, and the wait below stalled the read-ahead pipeline each time.
    if (n == c->n_slots) return;
    ec_prefetch_wait(c); // empty_high_pieces and the eviction loop change slots the run may still be filling
    if (c->n_pinned) die("ec_set_slots with experts pinned");
    if (c->shared) {
        if (n >= c->n_slots) { // a larger limit lets the allocators work up to it again
            pthread_mutex_lock(&c->pmu);
            c->budget_pieces = (n + c->spp - 1) / c->spp;
            pthread_mutex_unlock(&c->pmu);
        }
        empty_high_pieces(c, n);
    }
    while (c->n_used - c->n_free > n) {
        const int s = c->lru_tail;
        lru_unlink(c, s);
        slot *x = &c->slots[s];
        map_store(c, x->layer * c->n_experts + x->expert, NIL);
        slot_tier_store(c, s, EC_TIER_NVME);
        c->layer_n[x->layer]--;
        x->layer = NIL;
        x->prefetched = 0;
        x->ahead = 0;
        x->protect = 0;
        if (!c->shared) release_slot_memory(c, s);
        c->free_slots[c->n_free++] = s;
        c->stats.evictions++;
    }
    // A shrink also returns the pages that free slots kept, so at most n slots hold pages. An
    // unchanged or larger size releases nothing: the governor calls this every tick.
    if (n < c->n_slots && !c->shared) {
        for (int i = 0; i < c->n_free; i++) {
            if (c->slots[c->free_slots[i]].paged) release_slot_memory(c, c->free_slots[i]);
        }
    }
    const int used = c->n_used - c->n_free;
    if (n < c->n_slots) {
        atomic_store_explicit(&c->pub_slots_used, used > 0 ? used : 0, memory_order_relaxed);
        atomic_store_explicit(&c->pub_slots_total, n, memory_order_relaxed);
    } else {
        atomic_store_explicit(&c->pub_slots_total, n, memory_order_relaxed);
        atomic_store_explicit(&c->pub_slots_used, used > 0 ? used : 0, memory_order_relaxed);
    }
    c->n_slots = n;
    c->stats.slots = n;
}

// Idle release (E5.2). The GPU must be idle and nothing pinned. Shrinks to floor_slots (at least one layer's experts, ec_set_slots clamps), frees the emptied
// pieces now (a flush here, not at the end of a decode), and remembers the size to come back to. Returns the pieces freed, or -1 (nothing changed) when experts
// are pinned or the cache is already released.
int ec_idle_release(expert_cache *c, int floor_slots) {
    if (c->n_pinned || c->rel_slots) return -1;
    ec_prefetch_wait(c);
    c->rel_slots = c->n_slots;
    pthread_mutex_lock(&c->pmu);
    c->rel_live = c->n_live;
    pthread_mutex_unlock(&c->pmu);
    ec_set_slots(c, floor_slots);
    return ec_flush_frees(c);
}

// Starts bringing the cache back to its size before ec_idle_release (or to max_slots when that is smaller and above 0: the governor's budget): the slot limit is restored at once and the allocator threads make the pieces that were live
// (in parallel); ec_regrow_wait returns when they are. Nothing happens in a cache that is not released.
void ec_regrow_begin(expert_cache *c, int max_slots) {
    if (!c->rel_slots) return;
    ec_set_slots(c, max_slots > 0 && max_slots < c->rel_slots ? max_slots : c->rel_slots);
    if (!c->shared) return;
    pthread_mutex_lock(&c->pmu);
    const int hi = c->rel_live < c->budget_pieces ? c->rel_live : c->budget_pieces; // never more than the limit now in force needs
    c->al_bg = 1;
    c->want_lo = 0;
    c->want_hi = hi < c->n_pieces ? hi : c->n_pieces;
    pthread_cond_broadcast(&c->pcv);
    pthread_mutex_unlock(&c->pmu);
}

void ec_regrow_wait(expert_cache *c) {
    if (!c->rel_slots) return;
    if (c->shared) {
        pthread_mutex_lock(&c->pmu);
        c->al_bg = 0;
        c->al_next_bg = (struct timespec){0};
        pthread_cond_broadcast(&c->pcv);
        const int hi = c->want_hi;
        for (int k = 0; k < hi; k++)
            while (c->pstate[k] == PC_BUSY || c->pstate[k] == PC_NONE) pthread_cond_wait(&c->pcv, &c->pmu);
        c->want_lo = c->want_hi = 0;
        pthread_mutex_unlock(&c->pmu);
    }
    c->rel_slots = c->rel_live = 0;
}

int ec_released(const expert_cache *c) { return c->rel_slots != 0; }

int ec_regrow_ready(const expert_cache *c) {
    if (!c->rel_slots || !c->shared) return 1;
    expert_cache *w = (expert_cache *)c; // the lock is not part of the cache's state
    pthread_mutex_lock(&w->pmu);
    int ready = 1;
    for (int k = 0; k < c->want_hi; k++)
        if (c->pstate[k] == PC_BUSY || c->pstate[k] == PC_NONE) { ready = 0; break; }
    pthread_mutex_unlock(&w->pmu);
    return ready;
}

int ec_start_small(expert_cache *c, int small_slots) {
    if (!c->shared || c->rel_slots || c->n_used || c->n_live) return 0;
    if (small_slots < c->n_experts) small_slots = c->n_experts;
    if (small_slots >= c->n_slots) {
        // E5 fix: a pool that cannot start smaller (its floor is its size: the pool of the odd-sized layers is a few full layers) keeps its size, but its pieces are made by the
        // background growth like those of the other pools, not inside the first forward: it counts as released with no change of the slot limit.
        c->rel_slots = c->n_slots;
        c->rel_live = c->budget_pieces < c->n_pieces ? c->budget_pieces : c->n_pieces;
        return 1;
    }
    c->rel_slots = c->n_slots;
    c->rel_live = c->budget_pieces < c->n_pieces ? c->budget_pieces : c->n_pieces; // the pieces of the full size, made at the regrow
    ec_set_slots(c, small_slots);
    return 1;
}
int ec_n_pinned(const expert_cache *c) { return c->n_pinned; }

// Frees the pending pieces: each is an imported locked anonymous mapping, released from Level Zero and unmapped. This
// runs only where the GPU is idle: model_decode_rows calls it after the last layer, never from the governor tick or a forward.
int ec_flush_frees(expert_cache *c) {
    ec_prefetch_wait(c); // a piece must not be freed while a reader writes into it
    if (!c->shared) return 0;
    pthread_mutex_lock(&c->pmu);
    if (!c->n_pending) { pthread_mutex_unlock(&c->pmu); return 0; }
    int freed = 0;
    for (int i = 0; i < c->n_pieces; i++) {
        if (c->pstate[i] != PC_PENDING) continue;
        piece_free(c->piece[i], c->piece_bytes);
        c->piece[i] = NULL;
        c->pstate[i] = PC_NONE;
        c->n_live--;
        c->n_pending--;
        c->pieces_freed++;
        freed++;
    }
    pthread_mutex_unlock(&c->pmu);
    return freed;
}

expert_pieces ec_pieces(const expert_cache *c) {
    if (c->shared) pthread_mutex_lock((pthread_mutex_t *)&c->pmu);
    const expert_pieces r = (expert_pieces){.shared = c->shared, .outside_rss = c->shared && PIECES_OUTSIDE_RSS, .slots_per_piece = c->spp, .piece_bytes = c->piece_bytes, .live = c->n_live,
                           .pending = c->n_pending, .allocated = c->pieces_allocated, .freed = c->pieces_freed, .allocated_by_helpers = c->pieces_by_helpers,
                           .limit_pieces = c->shared ? (c->n_slots + c->spp - 1) / c->spp : 0};
    if (c->shared) pthread_mutex_unlock((pthread_mutex_t *)&c->pmu);
    return r;
}

int ec_pending_unfreed(const expert_cache *c) {
    int n = 0;
#ifdef SLUICE_SYCL
    if (c->shared) pthread_mutex_lock((pthread_mutex_t *)&c->pmu);
    for (int i = 0; i < c->n_pieces; i++)
        if (c->pstate[i] == PC_PENDING && c->piece[i] && sy_usable_bytes(c->piece[i]) >= c->piece_bytes) n++;
    if (c->shared) pthread_mutex_unlock((pthread_mutex_t *)&c->pmu);
#else
    (void)c;
#endif
    return n;
}

uint8_t *ec_piece_ptr(const expert_cache *c, int i) {
    if (!c->shared || i < 0 || i >= c->n_pieces) return NULL;
    pthread_mutex_lock((pthread_mutex_t *)&c->pmu);
    uint8_t *p = c->piece[i];
    pthread_mutex_unlock((pthread_mutex_t *)&c->pmu);
    return p;
}

int ec_piece_contains(const expert_cache *c, const void *p) {
    const uint8_t *q = p;
    if (!c->shared) return q >= c->mem && q < c->mem + (size_t)c->max_slots * c->slot_bytes;
    int found = 0;
    pthread_mutex_lock((pthread_mutex_t *)&c->pmu);
    for (int i = 0; i < c->n_pieces && !found; i++)
        if (c->pstate[i] == PC_LIVE && q >= c->piece[i] && q < c->piece[i] + c->piece_bytes) found = 1;
    pthread_mutex_unlock((pthread_mutex_t *)&c->pmu);
    return found;
}

int ec_check(const expert_cache *c) {
    int bad = 0;
#define BAD(...) (bad++, fprintf(stderr, "ec_check: " __VA_ARGS__), fputc('\n', stderr))
#define USABLE(s) (!c->shared || c->pstate[(s) / c->spp] == PC_LIVE)
    int in_use = 0;
    for (int s = 0; s < c->max_slots; s++) {
        const slot *x = &c->slots[s];
        if (x->layer == NIL) continue;
        in_use++;
        if (s >= c->n_used) BAD("slot %d in use beyond n_used %d", s, c->n_used);
        else if (!USABLE(s)) BAD("slot %d in use in an emptied or freed piece", s);
        if (map_load(c, x->layer * c->n_experts + x->expert) != s) BAD("slot %d (L%d e%d) not in the map", s, x->layer, x->expert);
    }
    for (int i = 0; i < c->max_slots; i++) {
        const int s = map_load(c, i);
        if (s == NIL) continue;
        if (s < 0 || s >= c->max_slots || c->slots[s].layer != i / c->n_experts || c->slots[s].expert != i % c->n_experts)
            BAD("map entry %d points at slot %d that does not own it", i, s);
        else if (!USABLE(s)) BAD("map entry %d points into an emptied or freed piece", i);
    }
    for (int i = 0; i < c->n_free; i++) {
        const int s = c->free_slots[i];
        if (s < 0 || s >= c->n_used) BAD("free list entry %d beyond n_used", s);
        else {
            if (c->slots[s].layer != NIL) BAD("free list entry %d is in use", s);
            if (!USABLE(s)) BAD("free list entry %d in an emptied or freed piece", s);
        }
    }
    for (int l = 0; l < c->n_layers; l++) {
        int n = 0;
        for (int s = 0; s < c->max_slots; s++) n += c->slots[s].layer == l;
        if (n != c->layer_n[l]) BAD("layer %d owns %d slots but the count says %d", l, n, c->layer_n[l]);
    }
    if (in_use + c->n_free != c->n_used) BAD("in use %d + free %d != n_used %d", in_use, c->n_free, c->n_used);
    for (int i = 0; i < c->n_pf; i++) {
        const int s = c->pf_slot[i];
        if (s < 0 || s >= c->max_slots || !USABLE(s)) BAD("prefetch record %d points into an emptied or freed piece", s);
    }
    for (int s = c->lru_head; s != NIL; s = c->slots[s].next) {
        if (c->slots[s].layer == NIL || !USABLE(s)) BAD("LRU entry %d free or in a dead piece", s);
    }
    if (c->shared) {
        pthread_mutex_lock((pthread_mutex_t *)&c->pmu);
        int live = 0, pend = 0;
        for (int i = 0; i < c->n_pieces; i++) {
            live += c->pstate[i] == PC_LIVE || c->pstate[i] == PC_PENDING;
            pend += c->pstate[i] == PC_PENDING;
            if ((c->pstate[i] == PC_NONE || c->pstate[i] == PC_BUSY) != (c->piece[i] == NULL)) BAD("piece %d state and pointer disagree", i);
        }
        if (live != c->n_live || pend != c->n_pending) BAD("piece counts %d/%d != %d/%d", live, pend, c->n_live, c->n_pending);
        pthread_mutex_unlock((pthread_mutex_t *)&c->pmu);
    }
#undef USABLE
#undef BAD
    return bad;
}

void ec_set_repack(expert_cache *c, ec_repack_fn fn, void *ctx) {
    if (fn && (c->stats.misses || c->stats.prefetched)) die("ec_set_repack: the cache has already read experts");
    c->repack = fn;
    c->repack_ctx = ctx;
}

int ec_repacked(const expert_cache *c) { return c->repack != NULL; }

uint64_t ec_parts_read_by_readers(const expert_cache *c) { return atomic_load(&c->parts_readers); }
uint64_t ec_parts_read_elsewhere(const expert_cache *c) { return atomic_load(&c->parts_other); }

int ec_miss_cpus(const expert_cache *c) {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (c->n_readers < 1 || pthread_getaffinity_np(c->readers[0], sizeof set, &set) != 0) return 0;
    return CPU_COUNT(&set);
}

static size_t resident_bytes(const void *p, size_t len) {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    unsigned char vec[1 << 14];
    size_t pages = 0;
    for (size_t off = 0; off < len; off += sizeof vec * page) {
        const size_t n = (len - off + page - 1) / page < sizeof vec ? (len - off + page - 1) / page : sizeof vec;
        if (mincore((char *)p + off, n * page, vec)) return pages * page; // a piece freed meanwhile (governor): counts what was seen
        for (size_t i = 0; i < n; i++) pages += vec[i] & 1;
    }
    return pages * page;
}

void ec_mem_usage(const expert_cache *c, size_t *alloc, size_t *touched) {
    *alloc = *touched = 0;
    if (!c->shared) {
        *alloc = (size_t)c->max_slots * c->slot_bytes;
        *touched = resident_bytes(c->mem, *alloc);
        return;
    }
    for (int i = 0; i < c->n_pieces; i++) {
        if (!c->piece[i]) continue;
        *alloc += c->piece_bytes;
        *touched += resident_bytes(c->piece[i], c->piece_bytes);
    }
}

expert_stats ec_stats(const expert_cache *c) {
    expert_stats s = c->stats;
    s.repacks = atomic_load(&c->repacks);
    s.reads = atomic_load(&c->reads);
    s.merged_reads = atomic_load(&c->merged_reads);
    s.slots_used = c->n_used - c->n_free;
    s.max_slots = c->max_slots;
    return s;
}

void ec_set_telemetry(expert_cache *c, int on) {
    if (!c) return;
    pthread_mutex_lock(&c->telem_mu);
    if (!on) {
        atomic_store_explicit(&c->telem_on, 0, memory_order_relaxed);
    } else if (!atomic_load_explicit(&c->telem_on, memory_order_relaxed)) {
        const int total = c->n_layers * c->n_experts;
        for (int i = 0; i < total; i++) {
            atomic_store_explicit(&c->telem_routed[i], 0u, memory_order_relaxed);
            atomic_store_explicit(&c->telem_misses[i], 0u, memory_order_relaxed);
        }
        atomic_store_explicit(&c->telem_on, 1, memory_order_release);
    }
    pthread_mutex_unlock(&c->telem_mu);
}

int ec_telemetry_enabled(const expert_cache *c) {
    return c ? atomic_load_explicit(&c->telem_on, memory_order_acquire) : 0;
}

int ec_expert_map_snapshot(expert_cache *c, ec_expert_snapshot *out, size_t cap, int reset) {
    if (!c || !out || !out->tier) return -1;
    if (c->n_layers < 0 || c->n_experts < 0) return -1;
    if (c->n_experts > 0 && (size_t)c->n_layers > SIZE_MAX / (size_t)c->n_experts) return -1;
    const size_t total = (size_t)c->n_layers * (size_t)c->n_experts;
    if (cap < total) return -1;

    out->n_layers = c->n_layers;
    out->n_experts = c->n_experts;
    int stot = atomic_load_explicit(&c->pub_slots_total, memory_order_relaxed);
    int sused = atomic_load_explicit(&c->pub_slots_used, memory_order_relaxed);
    if (stot < 0) stot = 0;
    if (sused < 0) sused = 0;
    if (sused > stot) sused = stot;
    out->slots_total = stot;
    out->slots_used = sused;

    for (size_t idx = 0; idx < total; idx++) {
        const int s = atomic_load_explicit(&c->map[idx], memory_order_relaxed);
        if (s == NIL || s < 0 || s >= c->max_slots) {
            out->tier[idx] = EC_TIER_NVME;
        } else {
            const uint8_t t = atomic_load_explicit(&c->slot_tier[s], memory_order_relaxed);
            out->tier[idx] = t <= EC_TIER_PINNED ? t : EC_TIER_NVME;
        }
        if (out->routed) {
            out->routed[idx] = (uint32_t)(reset
                ? atomic_exchange_explicit(&c->telem_routed[idx], 0u, memory_order_relaxed)
                : atomic_load_explicit(&c->telem_routed[idx], memory_order_relaxed));
        }
        if (out->misses) {
            out->misses[idx] = (uint32_t)(reset
                ? atomic_exchange_explicit(&c->telem_misses[idx], 0u, memory_order_relaxed)
                : atomic_load_explicit(&c->telem_misses[idx], memory_order_relaxed));
        }
    }
    return 0;
}

void ec_memory(const expert_cache *c, uint8_t **base, size_t *bytes, size_t *slot_bytes) {
    if (c->shared) die("ec_memory: the SYCL expert cache has no single region, use ec_slot_ptr");
    *base = c->mem;
    *bytes = (size_t)c->max_slots * c->slot_bytes;
    *slot_bytes = c->slot_bytes;
}
