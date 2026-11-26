// State descriptors (model_impl.h state_ops): what each layer kind keeps between tokens, and how it is allocated, reset, saved into a checkpoint,
// snapshotted for drafting rollback and serialised into prompt-cache cells. qwen35moe has two kinds: Gated DeltaNet (a conv history and the DeltaNet
// state per slot) and full attention (F16 KV cells). The memory layout, the checkpoint bytes (conv then DeltaNet) and the cell bytes (for each layer
// all keys, then all values) are the ones the file formats fix; nothing here is called from an inner loop.
#include "model_impl.h"
#include "util.h"

#include <string.h>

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

static size_t attn_cell_bytes(const model *m) { return 2 * (size_t)m->n_head_kv * (size_t)m->head_dim * sizeof(uint16_t); }

static void attn_alloc(model *m, slot_state *s) {
    s->kv_k = map_shared(kv_slot_bytes(m));
    s->kv_v = map_shared(kv_slot_bytes(m));
}

static void attn_free(model *m, slot_state *s) {
    if (!s->kv_k) return;
    unmap_shared(s->kv_k, kv_slot_bytes(m));
    unmap_shared(s->kv_v, kv_slot_bytes(m));
    s->kv_k = s->kv_v = NULL;
}

static void attn_cell_read(const model *m, const slot_state *s, int cell, void *out) {
    const int D = m->head_dim, slices = D / MIX_DIMS_PER_TASK;
    uint16_t *p = out;
    for (int kh = 0; kh < m->n_head_kv; kh++, p += D) memcpy(p, kv_key(m, s, kh, cell), (size_t)D * sizeof(uint16_t));
    for (int kh = 0; kh < m->n_head_kv; kh++)
        for (int sl = 0; sl < slices; sl++, p += MIX_DIMS_PER_TASK)
            memcpy(p, kv_value(m, s, kh, sl, cell), MIX_DIMS_PER_TASK * sizeof(uint16_t));
}

static void attn_cell_write(model *m, slot_state *s, int cell, const void *in) {
    const int D = m->head_dim, slices = D / MIX_DIMS_PER_TASK;
    const uint16_t *p = in;
    for (int kh = 0; kh < m->n_head_kv; kh++, p += D) memcpy(kv_key(m, s, kh, cell), p, (size_t)D * sizeof(uint16_t));
    for (int kh = 0; kh < m->n_head_kv; kh++)
        for (int sl = 0; sl < slices; sl++, p += MIX_DIMS_PER_TASK)
            memcpy(kv_value(m, s, kh, sl, cell), p, MIX_DIMS_PER_TASK * sizeof(uint16_t));
}

static void attn_cell_fill(model *m, slot_state *s, int from, int to) {
    const int slices = m->head_dim / MIX_DIMS_PER_TASK;
    for (int kh = 0; kh < m->n_head_kv; kh++)
        for (int r = from; r < to; r++) {
            memcpy(kv_key(m, s, kh, r), kv_key(m, s, kh, r % from), (size_t)m->head_dim * sizeof(uint16_t));
            for (int sl = 0; sl < slices; sl++)
                memcpy(kv_value(m, s, kh, sl, r), kv_value(m, s, kh, sl, r % from), MIX_DIMS_PER_TASK * sizeof(uint16_t));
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
