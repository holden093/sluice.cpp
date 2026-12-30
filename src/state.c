// State descriptors (model_impl.h state_ops): what each layer kind keeps between tokens, and how it is allocated, reset, saved into a checkpoint,
// snapshotted for drafting rollback and serialised into prompt-cache cells. Layers have two state kinds: Gated DeltaNet (a conv history and the DeltaNet
// state per slot) and full attention (F16 KV cells). The memory layout, the checkpoint bytes (conv then DeltaNet) and the cell bytes (for each layer
// all keys, then all values) are the ones the file formats fix; nothing here is called from an inner loop.
#include "model_impl.h"
#include "util.h"

#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

// Bytes of [p, p + len) that are resident (mincore, in whole pages): what the kernel has given the mapping so far. A mapping that cannot be queried counts 0.
size_t mem_touched(const void *p, size_t len) {
    if (!p || !len) return 0;
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    const uintptr_t a = (uintptr_t)p & ~(uintptr_t)(page - 1), e = ((uintptr_t)p + len + page - 1) & ~(uintptr_t)(page - 1);
    enum { CHUNK_PAGES = 1 << 16 };
    unsigned char vec[CHUNK_PAGES];
    size_t pages = 0;
    for (uintptr_t x = a; x < e; x += (size_t)CHUNK_PAGES * page) {
        const size_t n = (e - x) / page < CHUNK_PAGES ? (e - x) / page : CHUNK_PAGES;
        if (mincore((void *)x, n * page, vec)) return pages * page;
        for (size_t i = 0; i < n; i++) pages += vec[i] & 1;
    }
    return pages * page;
}

// The indexer cache of an attention slot (qwen4exp: pooled + raw; nemochonk: raw only, idx_compress == 0): F16 raw keys of every cell, F16 pooled keys of every complete block.
size_t idx_raw_bytes(const model *m) { return (size_t)m->n_ctx * (size_t)m->idx_dim * sizeof(uint16_t); }
size_t idx_pool_bytes(const model *m) { return m->idx_compress > 0 ? ((size_t)m->n_ctx / (size_t)m->idx_compress + 1) * (size_t)m->idx_dim * sizeof(uint16_t) : 0; }

// The memory the slots hold, by what it is: the KV cells of the attention slots (allocated, resident) and the rollback snapshots of the recurrent ones.
void state_mem(const model *m, size_t *kv_alloc, size_t *kv_touched, size_t *snap_alloc, size_t *snap_touched) {
    *kv_alloc = *kv_touched = *snap_alloc = *snap_touched = 0;
    if (m->ple_snap) { // qwen4exp's n-gram history rollback points (src/model_qwen4.c): shared (page-rounded) with a GPU rollback backend, else heap
        const size_t b0 = (size_t)m->snap_cap * (size_t)m->hc * (size_t)m->n_embd * (size_t)m->ple_hist_len * sizeof(float);
        const size_t b = m->gpu_rollback ? (b0 + 4095) & ~(size_t)4095 : b0;
        *snap_alloc += b;
        *snap_touched += mem_touched(m->ple_snap, b);
    }
    for (int i = 0; i <= m->n_slots; i++) {
        const slot_state *s = &m->slots[i];
        if (s->kv_k) {
            const size_t b = (size_t)m->n_ctx * (size_t)(m->n_head_kv * m->head_dim) * sizeof(uint16_t);
            *kv_alloc += 2 * b;
            *kv_touched += mem_touched(s->kv_k, b) + mem_touched(s->kv_v, b);
        }
        if (s->idx_raw) { // the indexer cache: the raw keys of every cell and (when pooled) the pooled keys of every block
            *kv_alloc += idx_raw_bytes(m) + (s->idx_pool ? idx_pool_bytes(m) : 0);
            *kv_touched += mem_touched(s->idx_raw, idx_raw_bytes(m)) + (s->idx_pool ? mem_touched(s->idx_pool, idx_pool_bytes(m)) : 0);
        }
        if (s->conv_snap) { // shared (map_shared, page-rounded) with a GPU rollback backend, else C heap, exactly as gdn_snap_alloc made them
            const size_t c = m->gpu_rollback ? ((size_t)m->snap_cap * m->conv_bytes + 4095) & ~(size_t)4095 : (size_t)m->snap_cap * m->conv_bytes;
            const size_t d = m->gpu_rollback ? ((size_t)m->snap_cap * m->dn_bytes + 4095) & ~(size_t)4095 : (size_t)m->snap_cap * m->dn_bytes;
            *snap_alloc += c + d;
            *snap_touched += mem_touched(s->conv_snap, c) + mem_touched(s->dn_snap, d);
        }
    }
}

// With a GPU backend that keeps rollback points the snapshots are shared (imported) memory, since its kernels write them.
static size_t snap_map_bytes(size_t bytes) { return (bytes + 4095) & ~(size_t)4095; }

// ---- Gated DeltaNet ------------------------------------------------------------------------------------------------------------------------

static size_t gdn_fixed_bytes(const model *m) { return m->conv_bytes + m->dn_bytes; }

static void gdn_alloc(model *m, slot_state *s) {
    s->conv_state = model_res_alloc(m, m->conv_bytes);
    memset(s->conv_state, 0, m->conv_bytes);
    s->dn_state = model_res_alloc(m, m->dn_bytes);
    memset(s->dn_state, 0, m->dn_bytes);
    m->resident += m->conv_bytes + m->dn_bytes;
}

static void gdn_free(model *m, slot_state *s) { (void)m; (void)s; } // the resident region is unmapped whole

static void gdn_reset(model *m, slot_state *s) {
    memset(s->conv_state, 0, m->conv_bytes);
    memset(s->dn_state, 0, m->dn_bytes);
}

static void gdn_save(const model *m, const slot_state *s, char *out) {
    memcpy(out, s->conv_state, m->conv_bytes);
    memcpy(out + m->conv_bytes, s->dn_state, m->dn_bytes);
}

static void gdn_load(model *m, slot_state *s, const char *in) {
    memcpy(s->conv_state, in, m->conv_bytes);
    memcpy(s->dn_state, in + m->conv_bytes, m->dn_bytes);
}

static void gdn_snap_alloc(model *m, slot_state *s, int n_keep) {
    if (m->gpu_rollback) {
        s->conv_snap = map_shared(snap_map_bytes((size_t)n_keep * m->conv_bytes));
        s->dn_snap = map_shared(snap_map_bytes((size_t)n_keep * m->dn_bytes));
    } else {
        s->conv_snap = xaligned((size_t)n_keep * m->conv_bytes);
        s->dn_snap = xaligned((size_t)n_keep * m->dn_bytes);
    }
}

static void gdn_snap_free(model *m, slot_state *s) {
    if (m->gpu_rollback) {
        if (s->conv_snap) unmap_shared(s->conv_snap, snap_map_bytes((size_t)m->snap_cap * m->conv_bytes));
        if (s->dn_snap) unmap_shared(s->dn_snap, snap_map_bytes((size_t)m->snap_cap * m->dn_bytes));
    } else {
        free(s->conv_snap);
        free(s->dn_snap);
    }
    s->conv_snap = s->dn_snap = NULL;
}

static void gdn_restore(model *m, slot_state *s, int n) {
    memcpy(s->conv_state, (char *)s->conv_snap + (size_t)(n - 1) * m->conv_bytes, m->conv_bytes);
    memcpy(s->dn_state, (char *)s->dn_snap + (size_t)(n - 1) * m->dn_bytes, m->dn_bytes);
}

// ---- full attention (F16 KV cells) ---------------------------------------------------------------------------------------------------------

static size_t kv_slot_bytes(const model *m) { return (size_t)m->n_ctx * (size_t)(m->n_head_kv * m->head_dim) * sizeof(uint16_t); }

static size_t attn_cell_bytes(const model *m) { return 2 * (size_t)m->n_head_kv * (size_t)m->head_dim * sizeof(uint16_t) + (size_t)m->idx_dim * sizeof(uint16_t); } // + the indexer's raw key of the cell

static void attn_alloc(model *m, slot_state *s) {
    s->kv_k = map_shared(kv_slot_bytes(m));
    s->kv_v = map_shared(kv_slot_bytes(m));
    if (m->idx_dim > 0) {
        s->idx_raw = map_shared(idx_raw_bytes(m));
        if (m->idx_compress > 0) s->idx_pool = map_shared(idx_pool_bytes(m));
        s->idx_pooled = 0;
    }
}

static void attn_free(model *m, slot_state *s) {
    if (!s->kv_k) return;
    unmap_shared(s->kv_k, kv_slot_bytes(m));
    unmap_shared(s->kv_v, kv_slot_bytes(m));
    s->kv_k = s->kv_v = NULL;
    if (s->idx_raw) {
        unmap_shared(s->idx_raw, idx_raw_bytes(m));
        if (s->idx_pool) unmap_shared(s->idx_pool, idx_pool_bytes(m));
        s->idx_raw = s->idx_pool = NULL;
    }
}

static void attn_cell_read(const model *m, const slot_state *s, int cell, void *out) {
    const int D = m->head_dim, slices = D / MIX_DIMS_PER_TASK;
    uint16_t *p = out;
    for (int kh = 0; kh < m->n_head_kv; kh++, p += D) memcpy(p, kv_key(m, s, kh, cell), (size_t)D * sizeof(uint16_t));
    for (int kh = 0; kh < m->n_head_kv; kh++)
        for (int sl = 0; sl < slices; sl++, p += MIX_DIMS_PER_TASK)
            memcpy(p, kv_value(m, s, kh, sl, cell), MIX_DIMS_PER_TASK * sizeof(uint16_t));
    if (m->idx_dim > 0) memcpy(p, s->idx_raw + (size_t)cell * (size_t)m->idx_dim, (size_t)m->idx_dim * sizeof(uint16_t));
}

static void attn_cell_write(model *m, slot_state *s, int cell, const void *in) {
    const int D = m->head_dim, slices = D / MIX_DIMS_PER_TASK;
    const uint16_t *p = in;
    for (int kh = 0; kh < m->n_head_kv; kh++, p += D) memcpy(kv_key(m, s, kh, cell), p, (size_t)D * sizeof(uint16_t));
    for (int kh = 0; kh < m->n_head_kv; kh++)
        for (int sl = 0; sl < slices; sl++, p += MIX_DIMS_PER_TASK)
            memcpy(kv_value(m, s, kh, sl, cell), p, MIX_DIMS_PER_TASK * sizeof(uint16_t));
    if (m->idx_dim > 0) { // the raw indexer key; a pooled key that covers this cell is stale
        memcpy(s->idx_raw + (size_t)cell * (size_t)m->idx_dim, p, (size_t)m->idx_dim * sizeof(uint16_t));
        if (m->idx_compress > 0 && s->idx_pooled > cell / m->idx_compress) s->idx_pooled = cell / m->idx_compress;
    }
}

static void attn_cell_fill(model *m, slot_state *s, int from, int to) {
    const int slices = m->head_dim / MIX_DIMS_PER_TASK;
    for (int kh = 0; kh < m->n_head_kv; kh++)
        for (int r = from; r < to; r++) {
            memcpy(kv_key(m, s, kh, r), kv_key(m, s, kh, r % from), (size_t)m->head_dim * sizeof(uint16_t));
            for (int sl = 0; sl < slices; sl++)
                memcpy(kv_value(m, s, kh, sl, r), kv_value(m, s, kh, sl, r % from), MIX_DIMS_PER_TASK * sizeof(uint16_t));
        }
    if (m->idx_dim > 0) {
        for (int r = from; r < to; r++) memcpy(s->idx_raw + (size_t)r * (size_t)m->idx_dim, s->idx_raw + (size_t)(r % from) * (size_t)m->idx_dim, (size_t)m->idx_dim * sizeof(uint16_t));
        if (m->idx_compress > 0 && s->idx_pooled > from / m->idx_compress) s->idx_pooled = from / m->idx_compress;
    }
}

static void attn_reset(model *m, slot_state *s) { (void)m; (void)s; } // cells are valid up to n_kv_valid, nothing to clear

static const state_ops kinds[ARCH_KIND_COUNT] = {
    [ARCH_KIND_GDN] = {.name = "gdn", .recurrent = 1, .fixed_bytes = gdn_fixed_bytes, .alloc = gdn_alloc, .free = gdn_free, .reset = gdn_reset, .save = gdn_save, .load = gdn_load,
                       .snap_alloc = gdn_snap_alloc, .snap_free = gdn_snap_free, .restore = gdn_restore},
    [ARCH_KIND_ATTN] = {.name = "attn", .recurrent = 0, .cell_bytes = attn_cell_bytes, .alloc = attn_alloc, .free = attn_free, .reset = attn_reset,
                        .cell_read = attn_cell_read, .cell_write = attn_cell_write, .cell_fill = attn_cell_fill},
};

const state_ops *state_ops_for(int kind) {
    if (kind < 0 || kind >= ARCH_KIND_COUNT) die("no state descriptor for layer kind %d", kind);
    return &kinds[kind];
}
