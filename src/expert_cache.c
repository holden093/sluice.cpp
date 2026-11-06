#define _GNU_SOURCE
#include "expert_cache.h"
#include "util.h"

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <unistd.h>

#define SECTOR 4096u
#define NIL (-1)

typedef struct {
    uint32_t offset[3]; // within the slot, of each aligned slice
} slot_layout;

typedef struct {
    int layer, expert; // owner, or layer == NIL when free
    int prev, next;    // LRU list links, MRU at head
    int pinned, fresh;
} slot;

struct expert_cache {
    pool *pool;
    int fd;
    int n_layers, n_experts;
    expert_layer_spec *specs;
    uint8_t *mem;
    size_t slot_bytes;
    int n_slots, n_used;
    slot *slots;
    int *map; // [layer * n_experts + expert] -> slot or NIL
    int lru_head, lru_tail;
    int *pinned;
    int n_pinned;
    int in_batch;
    slot_layout *layouts;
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
    int max_slots = n_layers * n_experts;
    if (c->n_slots > max_slots) c->n_slots = max_slots;

    c->mem = map_locked((size_t)c->n_slots * slot_bytes);
    c->slots = xcalloc((size_t)c->n_slots, sizeof *c->slots);
    for (int i = 0; i < c->n_slots; i++) {
        c->slots[i].layer = NIL;
        c->slots[i].prev = c->slots[i].next = NIL;
    }
    c->map = xmalloc((size_t)max_slots * sizeof(int));
    for (int i = 0; i < max_slots; i++) c->map[i] = NIL;
    c->lru_head = c->lru_tail = NIL;
    c->pinned = xmalloc((size_t)n_experts * sizeof(int));
    c->stats.slots = c->n_slots;
    c->stats.slot_bytes = slot_bytes;
    return c;
}

void ec_destroy(expert_cache *c) {
    close(c->fd);
    free(c->specs);
    free(c->slots);
    free(c->map);
    free(c->pinned);
    free(c);
}

// Claims a slot: a never-used one, else the coldest slot in the list.
static int take_slot(expert_cache *c) {
    if (c->n_used < c->n_slots) return c->n_used++;
    int s = c->lru_tail;
    if (s == NIL) die("expert cache has no free slot");
    lru_unlink(c, s);
    slot *x = &c->slots[s];
    c->map[x->layer * c->n_experts + x->expert] = NIL;
    c->stats.evictions++;
    return s;
}

typedef struct {
    expert_cache *c;
    int layer;
    const int *slots;
    const int *experts;
    const uint8_t **dest;
} load_ctx;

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
    l->dest[task] = dst + (off - base);
}

void ec_acquire(expert_cache *c, int layer, const int *ids, int n, int in_batch, expert_ptrs *out) {
    if (c->n_pinned) die("ec_acquire with experts still pinned");
    c->in_batch = in_batch;

    int *miss_idx = xmalloc((size_t)n * sizeof(int));
    int *miss_slot = xmalloc((size_t)n * sizeof(int));
    int *miss_expert = xmalloc((size_t)n * sizeof(int));
    int nmiss = 0;

    // Pin the hits first, so that no miss can evict an expert this layer needs.
    for (int i = 0; i < n; i++) {
        int s = c->map[layer * c->n_experts + ids[i]];
        if (s != NIL) {
            lru_unlink(c, s);
            c->slots[s].pinned = 1;
            c->slots[s].fresh = 0;
            c->pinned[c->n_pinned++] = s;
            c->stats.hits++;
        } else {
            miss_idx[nmiss++] = i;
            c->stats.misses++;
        }
    }
    for (int m = 0; m < nmiss; m++) {
        int s = take_slot(c);
        int e = ids[miss_idx[m]];
        c->slots[s] = (slot){.layer = layer, .expert = e, .prev = NIL, .next = NIL, .pinned = 1, .fresh = 1};
        c->map[layer * c->n_experts + e] = s;
        c->pinned[c->n_pinned++] = s;
        miss_slot[m] = s;
        miss_expert[m] = e;
    }

    const expert_layer_spec *sp = &c->specs[layer];
    if (nmiss) {
        const uint8_t **dest = xmalloc((size_t)nmiss * 3 * sizeof *dest);
        load_ctx l = {c, layer, miss_slot, miss_expert, dest};
        double t0 = now_sec();
        pool_run(c->pool, load_task, &l, nmiss * 3);
        c->stats.io_seconds += now_sec() - t0;
        for (int m = 0; m < nmiss; m++) {
            int e = miss_expert[m];
            c->stats.bytes_read += aligned_span(sp->gate_off + (uint64_t)e * sp->gate_bytes, sp->gate_bytes) +
                                   aligned_span(sp->up_off + (uint64_t)e * sp->up_bytes, sp->up_bytes) +
                                   aligned_span(sp->down_off + (uint64_t)e * sp->down_bytes, sp->down_bytes);
        }
        free(dest);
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
    free(miss_idx);
    free(miss_slot);
    free(miss_expert);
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

expert_stats ec_stats(const expert_cache *c) {
    expert_stats s = c->stats;
    s.slots_used = c->n_used;
    return s;
}
