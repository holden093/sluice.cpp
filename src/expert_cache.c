#define _GNU_SOURCE
#include "expert_cache.h"
#include "util.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifdef ENGINE_SYCL
#include "sycl/sycl_mem.h"
#endif

#define SECTOR 4096u
#define NIL (-1)
#define EC_READERS 32

typedef struct {
    int layer, expert; // owner, or layer == NIL when free
    int prev, next;    // LRU list links, MRU at head
    int pinned, fresh, prefetched;
    int paged; // 1 from the load until the memory is released: the slot's pages may be resident
} slot;

typedef struct load_ctx load_ctx;
static void *reader_main(void *arg);

struct expert_cache {
    pool *pool;
    // Reader threads for batch reads and prefetches: plain threads on every CPU, asleep between runs.
    pthread_t readers[EC_READERS];
    int n_readers;
    pthread_mutex_t rmu;
    pthread_cond_t rwake, rdone;
    int stop;
    long run_id;             // bumped for each run, under rmu
    const load_ctx *run_ctx; // the run's context
    int run_tasks;           // its task count
    atomic_int run_next;     // next unclaimed task
    int run_pending;         // readers that have not finished the current run, under rmu
    int fd;
    int n_layers, n_experts;
    expert_layer_spec *specs;
    uint8_t *mem;
    // Shared-piece mode (ec_use_shared_pieces): mem is NULL and slot s is piece[s / spp] + (s % spp) * slot_bytes.
    int shared, spp, n_pieces, n_live, n_pending;
    size_t piece_bytes;
    uint8_t **piece;
    uint8_t *pstate; // per piece: PC_NONE, PC_LIVE, PC_PENDING
    uint64_t pieces_allocated, pieces_freed;
    size_t slot_bytes;
    int n_slots;  // current limit
    int max_slots;
    int n_used;   // slots ever handed out, including those on the free list
    int *free_slots;
    int n_free;
    slot *slots;
    int *map; // [layer * n_experts + expert] -> slot or NIL
    int lru_head, lru_tail;
    int *pinned;
    int n_pinned;
    int in_batch;
    int *miss_idx, *miss_slot, *miss_expert; // scratch for ec_acquire
    int *pf_slot, n_pf; // slots ec_prefetch loaded and no acquire has taken yet
    expert_stats stats;
};

#define PIECES_OUTSIDE_RSS 0 /* locked anonymous pieces are in RSS; round 7's malloc_shared pieces were not (1) */
enum { PC_NONE = 0, PC_LIVE = 1, PC_PENDING = 2 };
static int g_shared_pieces;
static size_t g_piece_override;

int ec_use_shared_pieces(int on, size_t piece_bytes) {
#ifdef ENGINE_SYCL
    g_shared_pieces = on ? 1 : 0;
    g_piece_override = piece_bytes;
#else
    (void)on; (void)piece_bytes;
    g_shared_pieces = 0;
#endif
    return g_shared_pieces;
}

static inline uint8_t *slot_ptr(const expert_cache *c, int s) {
    if (!c->shared) return c->mem + (size_t)s * c->slot_bytes;
    return c->piece[s / c->spp] + (size_t)(s % c->spp) * c->slot_bytes;
}
uint8_t *ec_slot_ptr(const expert_cache *c, int s) { return slot_ptr(c, s); }

static inline uint64_t align_down(uint64_t v) { return v & ~(uint64_t)(SECTOR - 1); }
static inline uint64_t align_up(uint64_t v) { return (v + SECTOR - 1) & ~(uint64_t)(SECTOR - 1); }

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

// A piece is the engine's own locked anonymous mapping (map_shared: map_locked, mlock2 ONFAULT, like the host build's
// cache), imported once into Level Zero at the same address, so a SYCL kernel reads and writes it. It is counted in RSS
// and cannot be swapped (round 8: malloc_shared pieces were swapped under memory pressure, 47k-113k major faults and up
// to 3.4M pages written to swap in the reviewer's runs). Each piece is a fresh mapping, never a re-import of a range.
// Freeing releases the import and unmaps it at once; the memory is back in MemAvailable immediately.
static uint8_t *piece_alloc(size_t bytes) {
#ifdef ENGINE_SYCL
    uint8_t *p = map_shared(bytes);
    if (((uintptr_t)p & (SECTOR - 1)) || sy_usable_bytes(p) < bytes) die("expert cache piece is misaligned or not imported at its full size");
    return p;
#else
    (void)bytes;
    die("no SYCL in this build");
#endif
}

static void piece_free(uint8_t *p, size_t bytes) {
#ifdef ENGINE_SYCL
    unmap_shared(p, bytes);
#else
    (void)p; (void)bytes;
#endif
}

expert_cache *ec_create(pool *p, const char *path, size_t bytes, int n_layers, int n_experts, const expert_layer_spec *specs) {
    expert_cache *c = xcalloc(1, sizeof *c);
    c->pool = p;
    c->n_layers = n_layers;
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
        uint64_t b = (align_up(s->gate_bytes) + SECTOR) + (align_up(s->up_bytes) + SECTOR) + (align_up(s->down_bytes) + SECTOR);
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
    c->map = xmalloc((size_t)max_slots * sizeof(int));
    for (int i = 0; i < max_slots; i++) c->map[i] = NIL;
    c->lru_head = c->lru_tail = NIL;
    c->pinned = xmalloc((size_t)n_experts * sizeof(int));
    c->miss_idx = xmalloc((size_t)n_experts * sizeof(int));
    c->miss_slot = xmalloc((size_t)n_experts * sizeof(int));
    c->miss_expert = xmalloc((size_t)n_experts * sizeof(int));
    c->pf_slot = xmalloc((size_t)n_experts * sizeof(int));
    c->stats.slots = c->n_slots;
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
    pthread_attr_destroy(&attr);
    return c;
}

void ec_destroy(expert_cache *c) {
    pthread_mutex_lock(&c->rmu);
    c->stop = 1;
    pthread_cond_broadcast(&c->rwake);
    pthread_mutex_unlock(&c->rmu);
    for (int i = 0; i < c->n_readers; i++) pthread_join(c->readers[i], NULL);
    pthread_mutex_destroy(&c->rmu);
    pthread_cond_destroy(&c->rwake);
    pthread_cond_destroy(&c->rdone);
    close(c->fd);
    if (c->shared) {
        for (int i = 0; i < c->n_pieces; i++) if (c->piece[i]) piece_free(c->piece[i], c->piece_bytes); // the GPU is idle at teardown
        free(c->piece);
        free(c->pstate);
    } else {
        munmap(c->mem, (size_t)c->max_slots * c->slot_bytes);
    }
    free(c->free_slots);
    free(c->miss_idx);
    free(c->miss_slot);
    free(c->miss_expert);
    free(c->pf_slot);
    free(c->specs);
    free(c->slots);
    free(c->map);
    free(c->pinned);
    free(c);
}

// The slot's piece must be allocated before the slot is used: a pending piece is taken back, a missing one allocated.
static void ensure_piece(expert_cache *c, int s) {
    const int i = s / c->spp;
    if (c->pstate[i] == PC_LIVE) return;
    if (c->pstate[i] == PC_PENDING) {
        c->pstate[i] = PC_LIVE;
        c->n_pending--;
        return;
    }
    c->piece[i] = piece_alloc(c->piece_bytes);
    c->pstate[i] = PC_LIVE;
    c->n_live++;
    c->pieces_allocated++;
}

// Claims a slot: a free one, else a never-used one, else the coldest slot in the list.
static int take_slot(expert_cache *c) {
    int s;
    if (c->n_used - c->n_free < c->n_slots) {
        s = c->n_free ? c->free_slots[--c->n_free] : c->n_used++;
    } else {
        s = c->lru_tail;
        if (s == NIL) die("expert cache has no free slot");
        lru_unlink(c, s);
        slot *x = &c->slots[s];
        c->map[x->layer * c->n_experts + x->expert] = NIL;
        c->stats.evictions++;
    }
    if (c->shared) ensure_piece(c, s);
    return s;
}

// A locked page cannot be dropped, so unlock around it, leaving the range locked on fault.
static void release_slot_memory(expert_cache *c, int s) {
    uint8_t *p = slot_ptr(c, s);
    if (munlock(p, c->slot_bytes)) die_errno("munlock expert slot");
    if (madvise(p, c->slot_bytes, MADV_DONTNEED)) die_errno("madvise expert slot");
    if (mlock2(p, c->slot_bytes, MLOCK_ONFAULT)) die_errno("mlock2 expert slot");
    c->slots[s].paged = 0;
}

// Frees the prefetched slots nobody has acquired: unmap, back on the free list. Not evictions.
static void drop_prefetched(expert_cache *c) {
    for (int i = 0; i < c->n_pf; i++) {
        const int s = c->pf_slot[i];
        slot *x = &c->slots[s];
        if (!x->prefetched || x->pinned) continue;
        lru_unlink(c, s);
        c->map[x->layer * c->n_experts + x->expert] = NIL;
        x->layer = NIL;
        x->prefetched = 0;
        c->free_slots[c->n_free++] = s;
    }
    c->n_pf = 0;
}

struct load_ctx {
    expert_cache *c;
    int layer;
    const int *slots;
    const int *experts;
};

// Thread-safe: each slice has one writer, and a task only touches its slot.
static void load_task(void *arg, int task, int thread) {
    (void)thread;
    load_ctx *l = arg;
    expert_cache *c = l->c;
    const expert_layer_spec *sp = &c->specs[l->layer];
    int idx = task / 3, part = task % 3;
    uint64_t off;
    uint32_t bytes;
    size_t start = 0;
    switch (part) {
        case 0: off = sp->gate_off; bytes = sp->gate_bytes; break;
        case 1: off = sp->up_off; bytes = sp->up_bytes; start = align_up(sp->gate_bytes) + SECTOR; break;
        default: off = sp->down_off; bytes = sp->down_bytes; start = align_up(sp->gate_bytes) + SECTOR + align_up(sp->up_bytes) + SECTOR; break;
    }
    off += (uint64_t)l->experts[idx] * bytes;
    uint64_t base = align_down(off);
    uint64_t span = aligned_span(off, bytes);
    uint8_t *dst = slot_ptr(c, l->slots[idx]) + start;
    read_full(c->fd, dst, (size_t)span, base);
}

static void *reader_main(void *arg) {
    expert_cache *c = arg;
    long seen = 0;
    pthread_mutex_lock(&c->rmu);
    for (;;) {
        while (!c->stop && c->run_id == seen) pthread_cond_wait(&c->rwake, &c->rmu);
        if (c->stop) break;
        seen = c->run_id;
        const load_ctx *l = c->run_ctx;
        const int tasks = c->run_tasks;
        pthread_mutex_unlock(&c->rmu);
        for (;;) {
            const int t = atomic_fetch_add(&c->run_next, 1);
            if (t >= tasks) break;
            load_task((void *)l, t, 0);
        }
        pthread_mutex_lock(&c->rmu);
        if (--c->run_pending == 0) pthread_cond_signal(&c->rdone);
    }
    pthread_mutex_unlock(&c->rmu);
    return NULL;
}

// Runs load_task for tasks 0..tasks-1 on the reader threads and returns when all have finished.
static void readers_run(expert_cache *c, const load_ctx *l, int tasks) {
    pthread_mutex_lock(&c->rmu);
    c->run_ctx = l;
    c->run_tasks = tasks;
    atomic_store(&c->run_next, 0);
    c->run_pending = c->n_readers;
    c->run_id++;
    pthread_cond_broadcast(&c->rwake);
    while (c->run_pending) pthread_cond_wait(&c->rdone, &c->rmu);
    pthread_mutex_unlock(&c->rmu);
}

void ec_acquire(expert_cache *c, int layer, const int *ids, int n, int in_batch, expert_ptrs *out) {
    if (c->n_pinned) die("ec_acquire with experts still pinned");
    c->in_batch = in_batch;

    int *miss_idx = c->miss_idx, *miss_slot = c->miss_slot, *miss_expert = c->miss_expert;
    int nmiss = 0;

    // Pin the hits first, so that no miss can evict an expert this layer needs.
    for (int i = 0; i < n; i++) {
        int s = c->map[layer * c->n_experts + ids[i]];
        if (s != NIL) {
            lru_unlink(c, s);
            // A prefetched slot was read early: it still counts fresh, so releasing it
            // in a batch puts it at the cold end like one this call loaded.
            const int was_pf = c->slots[s].prefetched;
            if (was_pf) {
                c->slots[s].prefetched = 0;
                c->stats.prefetch_used++;
            }
            c->slots[s].pinned = 1;
            c->slots[s].fresh = was_pf;
            c->pinned[c->n_pinned++] = s;
            c->stats.hits++;
        } else {
            miss_idx[nmiss++] = i;
            c->stats.misses++;
        }
    }
    // Prefetched experts this layer did not use are dropped; their slots keep their pages for the next load.
    if (c->n_pf) drop_prefetched(c);
    for (int m = 0; m < nmiss; m++) {
        int s = take_slot(c);
        int e = ids[miss_idx[m]];
        c->slots[s] = (slot){.layer = layer, .expert = e, .prev = NIL, .next = NIL, .pinned = 1, .fresh = 1, .prefetched = 0, .paged = 1};
        c->map[layer * c->n_experts + e] = s;
        c->pinned[c->n_pinned++] = s;
        miss_slot[m] = s;
        miss_expert[m] = e;
    }

    const expert_layer_spec *sp = &c->specs[layer];
    if (nmiss) {
        load_ctx l = {c, layer, miss_slot, miss_expert};
        double t0 = now_sec();
        if (in_batch) readers_run(c, &l, nmiss * 3);
        else pool_run(c->pool, load_task, &l, nmiss * 3);
        c->stats.io_seconds += now_sec() - t0;
        for (int m = 0; m < nmiss; m++) {
            int e = miss_expert[m];
            c->stats.bytes_read += aligned_span(sp->gate_off + (uint64_t)e * sp->gate_bytes, sp->gate_bytes) +
                                   aligned_span(sp->up_off + (uint64_t)e * sp->up_bytes, sp->up_bytes) +
                                   aligned_span(sp->down_off + (uint64_t)e * sp->down_bytes, sp->down_bytes);
        }
    }

    size_t up_start = align_up(sp->gate_bytes) + SECTOR;
    size_t down_start = up_start + align_up(sp->up_bytes) + SECTOR;
    for (int i = 0; i < n; i++) {
        int e = ids[i];
        const uint8_t *base = slot_ptr(c, c->map[layer * c->n_experts + e]);
        uint64_t g = sp->gate_off + (uint64_t)e * sp->gate_bytes;
        uint64_t u = sp->up_off + (uint64_t)e * sp->up_bytes;
        uint64_t d = sp->down_off + (uint64_t)e * sp->down_bytes;
        out[i].gate = base + (g - align_down(g));
        out[i].up = base + up_start + (u - align_down(u));
        out[i].down = base + down_start + (d - align_down(d));
    }
}

void ec_release(expert_cache *c) {
    for (int i = 0; i < c->n_pinned; i++) {
        int s = c->pinned[i];
        slot *x = &c->slots[s];
        x->pinned = 0;
        if (x->fresh && c->in_batch) lru_push_cold(c, s);
        else lru_push_mru(c, s);
    }
    c->n_pinned = 0;
}

void ec_prefetch(expert_cache *c, int layer, const int *ids, int n) {
    drop_prefetched(c);
    // Present experts go to the MRU end first, so take_slot cannot evict one of them
    // while this call fills the cache.
    int moved = 0;
    for (int i = 0; i < n; i++) {
        int s = c->map[layer * c->n_experts + ids[i]];
        if (s != NIL && !c->slots[s].pinned) {
            lru_unlink(c, s);
            lru_push_mru(c, s);
            moved++;
        }
    }
    const int room = c->n_slots - c->n_pinned - moved;
    int *load_slot = c->miss_slot, *load_expert = c->miss_expert; // scratch: n <= n_experts
    int nload = 0;
    for (int i = 0; i < n && nload < room; i++) {
        const int e = ids[i];
        if (c->map[layer * c->n_experts + e] != NIL) continue;
        const int s = take_slot(c);
        c->slots[s] = (slot){.layer = layer, .expert = e, .prev = NIL, .next = NIL, .fresh = 1, .prefetched = 1, .paged = 1};
        c->map[layer * c->n_experts + e] = s;
        lru_push_mru(c, s);
        c->pf_slot[c->n_pf++] = s;
        load_slot[nload] = s;
        load_expert[nload++] = e;
    }
    if (!nload) return;
    const expert_layer_spec *sp = &c->specs[layer];
    load_ctx l = {c, layer, load_slot, load_expert};
    double t0 = now_sec();
    readers_run(c, &l, nload * 3);
    c->stats.prefetch_seconds += now_sec() - t0;
    for (int m = 0; m < nload; m++) {
        const int e = load_expert[m];
        c->stats.prefetch_bytes += aligned_span(sp->gate_off + (uint64_t)e * sp->gate_bytes, sp->gate_bytes) +
                                   aligned_span(sp->up_off + (uint64_t)e * sp->up_bytes, sp->up_bytes) +
                                   aligned_span(sp->down_off + (uint64_t)e * sp->down_bytes, sp->down_bytes);
    }
    c->stats.prefetched += nload;
}

// Shared mode: empties every live piece above the kept ones. All the tables that name its slots are cleared
// before the piece goes on the pending list, so no later lookup can reach it. Nothing is freed here.
static void empty_high_pieces(expert_cache *c, int n) {
    const int keep = (n + c->spp - 1) / c->spp;
    const int limit = keep * c->spp;
    int emptied = 0;
    for (int i = keep; i < c->n_pieces; i++) {
        if (c->pstate[i] != PC_LIVE) continue;
        for (int s = i * c->spp; s < (i + 1) * c->spp && s < c->max_slots && s < c->n_used; s++) {
            slot *x = &c->slots[s];
            if (x->layer == NIL) continue;
            if (x->pinned) die("ec_set_slots with a pinned slot");
            lru_unlink(c, s);
            c->map[x->layer * c->n_experts + x->expert] = NIL;
            x->layer = NIL;
            x->prefetched = 0;
            c->stats.evictions++;
        }
        c->pstate[i] = PC_PENDING;
        c->n_pending++;
        emptied++;
    }
    if (c->n_used > limit) {
        int w = 0;
        for (int i = 0; i < c->n_free; i++) if (c->free_slots[i] < limit) c->free_slots[w++] = c->free_slots[i];
        c->n_free = w;
        c->n_used = limit;
    }
    int w = 0;
    for (int i = 0; i < c->n_pf; i++) if (c->pf_slot[i] < limit) c->pf_slot[w++] = c->pf_slot[i];
    c->n_pf = w;
    (void)emptied;
}

void ec_set_slots(expert_cache *c, int n) {
    if (c->n_pinned) die("ec_set_slots with experts pinned");
    if (n < c->n_experts) n = c->n_experts;
    if (n > c->max_slots) n = c->max_slots;
    if (c->shared) empty_high_pieces(c, n);
    while (c->n_used - c->n_free > n) {
        const int s = c->lru_tail;
        lru_unlink(c, s);
        slot *x = &c->slots[s];
        c->map[x->layer * c->n_experts + x->expert] = NIL;
        x->layer = NIL;
        x->prefetched = 0;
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
    c->n_slots = n;
    c->stats.slots = n;
}

// Frees the pending pieces: each is an imported locked anonymous mapping, released from Level Zero and unmapped. This
// runs only where the GPU is idle: model_decode_rows calls it after the last layer, never from the governor tick or a forward.
int ec_flush_frees(expert_cache *c) {
    if (!c->shared || !c->n_pending) return 0;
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
    return freed;
}

expert_pieces ec_pieces(const expert_cache *c) {
    return (expert_pieces){.shared = c->shared, .outside_rss = c->shared && PIECES_OUTSIDE_RSS, .slots_per_piece = c->spp, .piece_bytes = c->piece_bytes, .live = c->n_live,
                           .pending = c->n_pending, .allocated = c->pieces_allocated, .freed = c->pieces_freed};
}

int ec_pending_unfreed(const expert_cache *c) {
    int n = 0;
#ifdef ENGINE_SYCL
    for (int i = 0; i < c->n_pieces; i++)
        if (c->pstate[i] == PC_PENDING && c->piece[i] && sy_usable_bytes(c->piece[i]) >= c->piece_bytes) n++;
#else
    (void)c;
#endif
    return n;
}

uint8_t *ec_piece_ptr(const expert_cache *c, int i) {
    return c->shared && i >= 0 && i < c->n_pieces ? c->piece[i] : NULL;
}

int ec_piece_contains(const expert_cache *c, const void *p) {
    const uint8_t *q = p;
    if (!c->shared) return q >= c->mem && q < c->mem + (size_t)c->max_slots * c->slot_bytes;
    for (int i = 0; i < c->n_pieces; i++)
        if (c->pstate[i] == PC_LIVE && q >= c->piece[i] && q < c->piece[i] + c->piece_bytes) return 1;
    return 0;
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
        if (c->map[x->layer * c->n_experts + x->expert] != s) BAD("slot %d (L%d e%d) not in the map", s, x->layer, x->expert);
    }
    for (int i = 0; i < c->max_slots; i++) {
        const int s = c->map[i];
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
    if (in_use + c->n_free != c->n_used) BAD("in use %d + free %d != n_used %d", in_use, c->n_free, c->n_used);
    for (int i = 0; i < c->n_pf; i++) {
        const int s = c->pf_slot[i];
        if (s < 0 || s >= c->max_slots || !USABLE(s)) BAD("prefetch record %d points into an emptied or freed piece", s);
    }
    for (int s = c->lru_head; s != NIL; s = c->slots[s].next) {
        if (c->slots[s].layer == NIL || !USABLE(s)) BAD("LRU entry %d free or in a dead piece", s);
    }
    if (c->shared) {
        int live = 0, pend = 0;
        for (int i = 0; i < c->n_pieces; i++) {
            live += c->pstate[i] != PC_NONE;
            pend += c->pstate[i] == PC_PENDING;
            if ((c->pstate[i] == PC_NONE) != (c->piece[i] == NULL)) BAD("piece %d state and pointer disagree", i);
        }
        if (live != c->n_live || pend != c->n_pending) BAD("piece counts %d/%d != %d/%d", live, pend, c->n_live, c->n_pending);
    }
#undef USABLE
#undef BAD
    return bad;
}

expert_stats ec_stats(const expert_cache *c) {
    expert_stats s = c->stats;
    s.slots_used = c->n_used - c->n_free;
    s.max_slots = c->max_slots;
    return s;
}

void ec_memory(const expert_cache *c, uint8_t **base, size_t *bytes, size_t *slot_bytes) {
    if (c->shared) die("ec_memory: the SYCL expert cache has no single region, use ec_slot_ptr");
    *base = c->mem;
    *bytes = (size_t)c->max_slots * c->slot_bytes;
    *slot_bytes = c->slot_bytes;
}
