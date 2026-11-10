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

    // Room for every expert. Only touched pages use memory, so the cache can grow.
    c->mem = map_locked((size_t)max_slots * slot_bytes);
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
    munmap(c->mem, (size_t)c->max_slots * c->slot_bytes);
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

// Claims a slot: a free one, else a never-used one, else the coldest slot in the list.
static int take_slot(expert_cache *c) {
    if (c->n_used - c->n_free < c->n_slots) {
        if (c->n_free) return c->free_slots[--c->n_free];
        return c->n_used++;
    }
    int s = c->lru_tail;
    if (s == NIL) die("expert cache has no free slot");
    lru_unlink(c, s);
    slot *x = &c->slots[s];
    c->map[x->layer * c->n_experts + x->expert] = NIL;
    c->stats.evictions++;
    return s;
}

// A locked page cannot be dropped, so unlock around it, leaving the range locked on fault.
static void release_slot_memory(expert_cache *c, int s) {
    uint8_t *p = c->mem + (size_t)s * c->slot_bytes;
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
    uint8_t *dst = c->mem + (size_t)l->slots[idx] * c->slot_bytes + start;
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
        const uint8_t *base = c->mem + (size_t)c->map[layer * c->n_experts + e] * c->slot_bytes;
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

void ec_set_slots(expert_cache *c, int n) {
    if (c->n_pinned) die("ec_set_slots with experts pinned");
    if (n < c->n_experts) n = c->n_experts;
    if (n > c->max_slots) n = c->max_slots;
    while (c->n_used - c->n_free > n) {
        const int s = c->lru_tail;
        lru_unlink(c, s);
        slot *x = &c->slots[s];
        c->map[x->layer * c->n_experts + x->expert] = NIL;
        x->layer = NIL;
        x->prefetched = 0;
        release_slot_memory(c, s);
        c->free_slots[c->n_free++] = s;
        c->stats.evictions++;
    }
    // A shrink also returns the pages that free slots kept, so at most n slots hold pages. An
    // unchanged or larger size releases nothing: the governor calls this every tick.
    if (n < c->n_slots) {
        for (int i = 0; i < c->n_free; i++) {
            if (c->slots[c->free_slots[i]].paged) release_slot_memory(c, c->free_slots[i]);
        }
    }
    c->n_slots = n;
    c->stats.slots = n;
}

expert_stats ec_stats(const expert_cache *c) {
    expert_stats s = c->stats;
    s.slots_used = c->n_used - c->n_free;
    s.max_slots = c->max_slots;
    return s;
}

void ec_memory(const expert_cache *c, uint8_t **base, size_t *bytes, size_t *slot_bytes) {
    *base = c->mem;
    *bytes = (size_t)c->max_slots * c->slot_bytes;
    *slot_bytes = c->slot_bytes;
}
