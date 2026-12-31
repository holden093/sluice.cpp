// The state descriptors (src/state.c, model_impl.h state_ops) and the schedule's state slots, on small random GGUFs written by the test (tests/synth_gguf.h);
// no model file, CPU only.
//   1. sizes: a Gated DeltaNet slot is conv + DeltaNet state, an attention cell is keys and values of every KV head, and the model's checkpoint and cell sizes
//      are their sums over the slots.
//   2. layouts: the bytes of a checkpoint (model_state_save) and of a prompt-cache cell (model_kv_cell_read) equal a layout written out here from the raw slot
//      memory, in the order the file formats fix: per recurrent layer conv then DeltaNet; per attention layer all keys, then all values.
//   3. save/load and snapshot/restore: a checkpoint restores a sequence exactly; rolling back kept tokens gives the state of the shorter decode; cell write
//      then read round-trips.
//   4. a layer visited twice on slots of its own (Gated DeltaNet and full attention; one batch and several, the cases the E4c.4 review used) gives, bit for bit,
//      the logits of two separate layers with its weights; on one shared slot it is refused.
// Usage: test_state WORKDIR
#define _GNU_SOURCE
#include "model_impl.h"
#include "synth_gguf.h"

#include <sys/stat.h>

// ---- helpers -------------------------------------------------------------------------------------------------------------------------------

static arch_step sched[ARCH_MAX_STEPS];
static int sched_n;
static int build_test_schedule(const arch_desc *d, const arch_params *p, int n_layer, arch_step *out, char *err, size_t errsz) {
    (void)d; (void)p; (void)n_layer; (void)err; (void)errsz;
    memcpy(out, sched, (size_t)sched_n * sizeof *sched);
    return sched_n;
}
static arch_desc test_arch;

// n visits: physical[i], kind[i], slot[i]; pass and prev_bank follow from the repeats
static void set_schedule(const int *physical, const int *kind, const int *slot, int n) {
    for (int i = 0; i < n; i++) {
        int visits = 0, first = -1;
        for (int j = 0; j < i; j++) if (physical[j] == physical[i]) { visits++; if (first < 0) first = j; }
        sched[i] = (arch_step){.physical = physical[i], .kind = kind[i], .slot = slot[i], .pass = visits, .prev_bank = visits ? first : -1};
    }
    sched_n = n;
    test_arch = arch_qwen4exp;
    test_arch.build_schedule = build_test_schedule;
}

static int load_mtp; // model_params.mtp for load_with
static model *load_with(const char *path, int use_test_arch, gguf **gp) {
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 64, .n_ubatch = 16, .expert_cache_bytes = (size_t)64 << 20, .n_threads = 2, .mtp = load_mtp, .arch_override = use_test_arch ? &test_arch : NULL};
    model *m = model_load(path, g, &p);
    if (gp) *gp = g;
    return m;
}

static float *decode_all(model *m, const int *tok, const int *batches, int nb) {
    float *lg = xaligned((size_t)model_n_vocab(m) * 4);
    int at = 0;
    for (int i = 0; i < nb; i++) {
        model_decode(m, tok + at, batches[i], lg);
        at += batches[i];
    }
    return lg;
}

static void same_bits(const char *what, const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++)
        if (!isfinite(a[i]) || memcmp(&a[i], &b[i], 4)) {
            fprintf(stderr, "%s: logit %d is %.9g, expected %.9g\n", what, i, (double)a[i], (double)b[i]);
            exit(1);
        }
}

static void same_bytes(const char *what, const void *a, const void *b, size_t n) {
    if (memcmp(a, b, n)) {
        size_t i = 0;
        while (((const char *)a)[i] == ((const char *)b)[i]) i++;
        fprintf(stderr, "%s: bytes differ from byte %zu of %zu\n", what, i, n);
        exit(1);
    }
}

// ---- 1, 2, 3 -------------------------------------------------------------------------------------------------------------------------------

static cfg mixed(void) {
    // layers: Gated DeltaNet, attention, Gated DeltaNet, attention (the plain rule with interval 2)
    return (cfg){.n_layer = 4, .n_expert = 6, .n_used = 3, .H = 8, .HK = 2, .Dh = 32, .salt = 5, .vocab = 64, .D = 64, .F = 32, .Fs = 32};
}

// The checkpoint a model should have, written out from the raw slot memory: for each recurrent layer, conv then DeltaNet
static size_t reference_checkpoint(const model *m, char *out) {
    char *p = out;
    for (int il = 0; il < m->n_layer; il++) {
        if (!m->layers[il].recurrent) continue;
        const slot_state *s = &m->slots[il]; // the plain schedule: slot il is layer il
        memcpy(p, s->conv_state, m->conv_bytes);
        memcpy(p + m->conv_bytes, s->dn_state, m->dn_bytes);
        p += m->conv_bytes + m->dn_bytes;
    }
    return (size_t)(p - out);
}

// One cache cell written out from the raw KV memory: for each attention layer, the keys [kv head][D] of the cell, then the values [kv head][slice][32],
// then the indexer's raw key [idx_dim].
// The memory layout (docs/dev/model.md): keys [kv head][cell][D], values [kv head][D / 32][cell][32].
static size_t reference_cell(const model *m, int cell, char *out) {
    char *p = out;
    const int D = m->head_dim, slices = D / 32;
    for (int il = 0; il < m->n_layer; il++) {
        if (m->layers[il].recurrent) continue;
        const slot_state *s = &m->slots[il];
        for (int kh = 0; kh < m->n_head_kv; kh++, p += (size_t)D * 2) memcpy(p, s->kv_k + ((size_t)kh * (size_t)m->n_ctx + (size_t)cell) * (size_t)D, (size_t)D * 2);
        for (int kh = 0; kh < m->n_head_kv; kh++)
            for (int sl = 0; sl < slices; sl++, p += 64)
                memcpy(p, s->kv_v + (((size_t)kh * (size_t)slices + (size_t)sl) * (size_t)m->n_ctx + (size_t)cell) * 32, 64);
        if (m->idx_dim > 0) {
            memcpy(p, s->idx_raw + (size_t)cell * (size_t)m->idx_dim, (size_t)m->idx_dim * 2);
            p += (size_t)m->idx_dim * 2;
        }
    }
    return (size_t)(p - out);
}

// With the draft head loaded its KV is the slot after the schedule's: it is in the cell bytes, and its pending hidden state ends the checkpoint.
static void test_mtp(const char *dir) {
    char path[512];
    snprintf(path, sizeof path, "%s/state_mtp.gguf", dir);
    cfg c = mixed();
    c.mtp = 1;
    write_model(path, &c);
    load_mtp = 1;
    gguf *g = NULL;
    model *m = load_with(path, 0, &g);
    load_mtp = 0;
    const size_t cell = 2 * (size_t)c.HK * (size_t)c.Dh * 2 + (size_t)SG_IDX_D * 2;
    const size_t conv = (size_t)(KCONV - 1) * CHANNELS * 4, dn = (size_t)VHEADS * SSTATE * SSTATE * 4;
    const size_t ple = (size_t)SG_HC * (size_t)c.D * (size_t)((SG_PLE_CONV - 1) * SG_PLE_NGRAM) * 4;
    const size_t hw = (size_t)SG_HC * (size_t)c.D * 4;
    assert(m->n_slots == 4 && m->head_slot == 4 && m->slots[4].kind == ARCH_KIND_ATTN);
    assert(model_kv_cell_bytes(m) == 3 * cell); // the two attention layers and the head
    int tok[6];
    for (int i = 0; i < 6; i++) tok[i] = (i * 7 + 2) % 64;
    float *lg = xaligned((size_t)model_n_vocab(m) * 4);
    model_decode(m, tok, 6, lg); // model_decode runs the head on every token
    char got[3 * 288], ref[3 * 288];
    assert(3 * cell == sizeof got);
    model_kv_cell_read(m, 4, got);
    size_t n = reference_cell(m, 4, ref); // the schedule's attention layers
    // the head's cell, from its KV memory: keys [kv head][cell][D], values [kv head][slice][cell][32], then indexer raw key
    const slot_state *h = &m->slots[m->head_slot];
    char *p = ref + n;
    for (int kh = 0; kh < c.HK; kh++, p += (size_t)c.Dh * 2) memcpy(p, h->kv_k + ((size_t)kh * (size_t)m->n_ctx + 4) * (size_t)c.Dh, (size_t)c.Dh * 2);
    for (int kh = 0; kh < c.HK; kh++)
        for (int sl = 0; sl < c.Dh / 32; sl++, p += 64) memcpy(p, h->kv_v + (((size_t)kh * (size_t)(c.Dh / 32) + (size_t)sl) * (size_t)m->n_ctx + 4) * 32, 64);
    if (m->idx_dim > 0) memcpy(p, h->idx_raw + (size_t)4 * (size_t)m->idx_dim, (size_t)m->idx_dim * 2);
    same_bytes("a cell with the draft head's KV last", got, ref, 3 * cell);
    int nonzero = 0;
    for (size_t i = n; i < 3 * cell; i++) nonzero |= ref[i] != 0;
    assert(nonzero); // the head's cell is real data
    model_state *st = model_state_new(m);
    model_state_save(m, st);
    size_t nbytes;
    const char *data = model_state_data(st, &nbytes);
    assert(nbytes == 2 * (conv + dn) + ple + hw);
    same_bytes("the pending hidden state ends the checkpoint", data + 2 * (conv + dn) + ple, model_mtp_pending_h(m), hw);
    puts("state: with the draft head loaded its KV is the last slot (in the cells) and its pending hidden state ends the checkpoint");
    model_state_free(st);
    model_free(m);
    gguf_close(g);
    free(lg);
    free_ref(&c);
}

static void test_layouts(const char *dir) {
    char path[512];
    snprintf(path, sizeof path, "%s/state_a.gguf", dir);
    cfg c = mixed();
    write_model(path, &c);
    gguf *gm = NULL, *gd = NULL;
    model *m = load_with(path, 0, &gm);

    // 1. sizes
    const size_t conv = (size_t)(KCONV - 1) * CHANNELS * 4, dn = (size_t)VHEADS * SSTATE * SSTATE * 4;
    const size_t cell = 2 * (size_t)c.HK * (size_t)c.Dh * 2 + (size_t)SG_IDX_D * 2;
    const size_t ple = (size_t)SG_HC * (size_t)c.D * (size_t)((SG_PLE_CONV - 1) * SG_PLE_NGRAM) * 4;
    const state_ops *g = state_ops_for(ARCH_KIND_GDN), *a = state_ops_for(ARCH_KIND_ATTN);
    assert(g->recurrent && !a->recurrent);
    assert(g->fixed_bytes(m) == conv + dn && !a->fixed_bytes); // attention has no fixed state
    assert(a->cell_bytes(m) == cell && !g->cell_bytes);
    assert(m->n_recurrent == 2 && m->n_slots == 4);
    assert(model_kv_cell_bytes(m) == 2 * cell);
    printf("state: gdn slot %zu + %zu bytes, attention cell %zu bytes, 2 + 2 slots, ple %zu: checkpoint %zu, cell %zu\n", conv, dn, cell, ple, 2 * (conv + dn) + ple, 2 * cell);

    // 2. layouts, after a decode that makes every slot nonzero
    int tok[12];
    for (int i = 0; i < 12; i++) tok[i] = (i * 5 + 3) % 64;
    float *lg = xaligned((size_t)model_n_vocab(m) * 4);
    model_decode(m, tok, 9, lg);
    model_state *st = model_state_new(m);
    model_state_save(m, st);
    size_t nbytes;
    const char *data = model_state_data(st, &nbytes);
    assert(nbytes == 2 * (conv + dn) + ple);
    char *ref = malloc(nbytes + 4096);
    assert(reference_checkpoint(m, ref) == 2 * (conv + dn));
    same_bytes("checkpoint recurrent slots against the layout written out from the slots", data, ref, 2 * (conv + dn));
    char *cell_got = malloc(2 * cell), *cell_ref = malloc(2 * cell);
    for (int cl = 0; cl < 9; cl += 4) {
        model_kv_cell_read(m, cl, cell_got);
        assert(reference_cell(m, cl, cell_ref) == 2 * cell);
        same_bytes("cell nbytes against the layout written out from the KV memory", cell_got, cell_ref, 2 * cell);
    }
    puts("state: checkpoint and cell bytes equal the fixed file layouts (conv then DeltaNet per recurrent layer; keys then values per attention layer)");

    // 3a. save / load: decode on, load the checkpoint, decode the same tokens again: the logits repeat
    float *l1 = xaligned((size_t)model_n_vocab(m) * 4), *l2 = xaligned((size_t)model_n_vocab(m) * 4);
    model_decode(m, tok + 9, 3, l1);
    assert(model_state_load(m, st) == 1 && m->n_past == 9);
    model_decode(m, tok + 9, 3, l2);
    same_bits("decode after loading a checkpoint", l2, l1, model_n_vocab(m));
    char *after = malloc(nbytes + 4096);
    reference_checkpoint(m, after);
    model_state_free(st);

    // 3b. cell write then read round-trips, on another model's cell nbytes
    model_kv_cell_read(m, 3, cell_got);
    for (size_t i = 0; i < 2 * cell; i++) cell_got[i] = (char)(cell_got[i] ^ 0x5a);
    model_kv_cell_write(m, 40, cell_got);
    model_kv_cell_read(m, 40, cell_ref);
    same_bytes("cell write then read", cell_ref, cell_got, 2 * cell);
    reference_cell(m, 40, cell_ref);
    same_bytes("cell write against the layout written out from the KV memory", cell_ref, cell_got, 2 * cell);

    // 3b2. the bench context fill repeats the first cells: cell 15 of a fill to 20 cells of a 6-token context is cell 15 % 6 = 3
    model_reset(m);
    model_decode(m, tok, 6, lg);
    model_bench_fill_context(m, 20);
    assert(m->n_past == 20);
    model_kv_cell_read(m, 15, cell_got);
    model_kv_cell_read(m, 3, cell_ref);
    same_bytes("a cell of the bench context fill", cell_got, cell_ref, 2 * cell);

    // 3c. snapshot / restore: 7 tokens, then 4 more with 3 kept; roll back 2 -> the state of a decode of 9 tokens
    model_reset(m);
    model_decode(m, tok, 6, lg);
    model_decode_rows(m, tok + 6, 3, 1, 3);
    model_rollback(m, 2);
    char *rolled = malloc(nbytes + 4096), *direct = malloc(nbytes + 4096);
    reference_checkpoint(m, rolled);
    model *d = load_with(path, 0, &gd);
    model_decode(d, tok, 7, lg);
    reference_checkpoint(d, direct);
    same_bytes("recurrent state after rolling back 2 of 3 kept tokens", rolled, direct, 2 * (conv + dn));
    assert(m->n_past == 7);
    model_decode(m, tok + 7, 2, l1);
    model_decode(d, tok + 7, 2, l2);
    same_bits("decode after a rollback", l1, l2, model_n_vocab(m));
    puts("state: save/load, cell write/read and rollback to the kept tokens restore the state exactly");
    model_free(m);
    gguf_close(gm);
    model_free(d);
    gguf_close(gd);
    free(ref); free(cell_got); free(cell_ref); free(after); free(rolled); free(direct);
    free(lg); free(l1); free(l2);
    free_ref(&c);
}

// ---- 4 -------------------------------------------------------------------------------------------------------------------------------------

// Layer 1 of `kind` visited twice (slots 1 and 2, after PLE layer 0) against a model with three layers where layers 1 and 2 have its weights, over the given batches
static void test_repeat(const char *dir, const char *what, int kind, const int *batches, int nb, int salt) {
    char pa[512], pb[512];
    snprintf(pa, sizeof pa, "%s/rep_a.gguf", dir);
    snprintf(pb, sizeof pb, "%s/rep_b.gguf", dir);
    cfg a = {.n_layer = 2, .n_expert = 6, .n_used = 3, .H = 8, .HK = 2, .Dh = 32, .salt = salt, .vocab = 64, .D = 64, .F = 32, .Fs = 32, .has_kinds = 1};
    a.kinds[0] = ARCH_KIND_GDN;
    a.kinds[1] = kind;
    write_model(pa, &a);
    cfg b = a;
    b.emb = b.post_norm = b.out_norm = b.gate_inp = b.gate_e = b.up_e = b.down_e = b.output = NULL; // b owns its own reference arrays
    b.n_layer = 3;
    b.has_src = 1;
    b.kinds[2] = kind;
    b.src[0] = 0;
    b.src[1] = 1;
    b.src[2] = 1;
    write_model(pb, &b);
    int tok[16], n = 0;
    for (int i = 0; i < nb; i++) n += batches[i];
    assert(n <= 16);
    for (int i = 0; i < n; i++) tok[i] = (i * 11 + 1) % 64;

    const int phys_a[3] = {0, 1, 1}, kinds[3] = {ARCH_KIND_GDN, kind, kind}, own[3] = {0, 1, 2}, phys_b[3] = {0, 1, 2};
    gguf *ga = NULL, *gb = NULL;
    set_schedule(phys_a, kinds, own, 3); // layer 0 once (PLE), layer 1 twice on slots 1 and 2
    model *ma = load_with(pa, 1, &ga);
    assert(ma->n_slots == 3 && ma->slots[1].kind == kind && ma->slots[2].kind == kind);
    float *la = decode_all(ma, tok, batches, nb);
    set_schedule(phys_b, kinds, own, 3); // three layers
    model *mb = load_with(pb, 1, &gb);
    float *lb = decode_all(mb, tok, batches, nb);
    same_bits(what, la, lb, model_n_vocab(ma));
    // the two visits keep their own state
    if (kind == ARCH_KIND_GDN) assert(memcmp(ma->slots[1].dn_state, ma->slots[2].dn_state, ma->dn_bytes) != 0);
    else assert(memcmp(ma->slots[1].kv_k, ma->slots[2].kv_k, 2 * (size_t)ma->n_head_kv * (size_t)ma->head_dim * 2) != 0);
    for (int ic = 0; ic < ma->n_caches; ic++) assert(ec_readahead_dropped(ma->caches[ic]) == 0); // the revisit's acquires are in visit order
    printf("state: %s on slots of its own is bit-identical to two layers with its weights (%d batches)\n", what, nb);
    model_free(ma);
    gguf_close(ga);
    model_free(mb);
    gguf_close(gb);
    free(la);
    free(lb);
    free_ref(&a);
    free_ref(&b);
}

static void test_imrope_and_ext_emb(const char *dir) {
    // 1. Exact IMRoPE math check for Qwen4 sections [11, 11, 10, 0], n_rot = 64.
    model dummy = {0};
    dummy.n_rot = 64;
    dummy.freq_base = 10000000.0f;
    dummy.rope_sections[0] = 11;
    dummy.rope_sections[1] = 11;
    dummy.rope_sections[2] = 10;
    dummy.rope_sections[3] = 0;

    float plain[64], mrope[64], ref[64];
    model_rope_table(&dummy, 17, plain);
    model_rope_table_mrope(&dummy, 17, 17, 17, mrope);
    assert(memcmp(plain, mrope, sizeof plain) == 0); // bit-identical for text positions

    // Exact ops.cpp:6387-6412 interleaved formula for (pos_t=10, pos_h=13, pos_w=17)
    const float theta_scale = powf(dummy.freq_base, -2.0f / (float)dummy.n_rot);
    float tt = 10.0f, th = 13.0f, tw = 17.0f;
    for (int i = 0; i < 32; i++) {
        float theta = tt;
        if (i % 3 == 1 && i < 3 * 11) theta = th;
        else if (i % 3 == 2 && i < 3 * 10) theta = tw;
        else if (i % 3 == 0 && i < 3 * 11) theta = tt;
        ref[2 * i] = cosf(theta);
        ref[2 * i + 1] = sinf(theta);
        tt *= theta_scale;
        th *= theta_scale;
        tw *= theta_scale;
    }
    model_rope_table_mrope(&dummy, 10, 13, 17, mrope);
    assert(memcmp(ref, mrope, sizeof ref) == 0);

    // Zero sections fall back bit-identically to model_rope_table(pos_t)
    memset(dummy.rope_sections, 0, sizeof dummy.rope_sections);
    model_rope_table(&dummy, 10, plain);
    model_rope_table_mrope(&dummy, 10, 13, 17, mrope);
    assert(memcmp(plain, mrope, sizeof plain) == 0);

    // 2. model_decode_rows_emb + rope_pos tracking + state save/load + rollback
    char path[512];
    snprintf(path, sizeof path, "%s/imrope_ext.gguf", dir);
    cfg c = mixed();
    write_model(path, &c);
    gguf *g = NULL;
    model *m = load_with(path, 0, &g);
    const int D = model_n_embd(m), V = model_n_vocab(m);
    const int prefix[3] = {1, 2, 3};
    const int img_tok = 40;
    const int img_ids[6] = {img_tok, img_tok, img_tok, img_tok, img_tok, img_tok};
    const int pos3[6 * 3] = {
        3, 3, 3,  3, 3, 4,  3, 3, 5,
        3, 4, 3,  3, 4, 4,  3, 4, 5,
    };
    float *emb = xmalloc((size_t)6 * (size_t)D * sizeof(float));
    for (int i = 0; i < 6 * D; i++) emb[i] = 0.25f * sinf((float)i * 0.13f);
    model_ext_emb ext = {.data = emb, .n_rows = 6, .img_tok = img_tok};

    float *lg_noext = xaligned((size_t)V * sizeof(float));
    float *lg_ext = xaligned((size_t)V * sizeof(float));
    model_decode(m, prefix, 3, lg_noext);
    assert(model_n_past(m) == 3 && model_rope_pos(m) == 3);
    model_decode_rows_emb(m, img_ids, NULL, NULL, 6, 1, 0);
    model_row_logits(m, 0, lg_noext);
    assert(model_n_past(m) == 9 && model_rope_pos(m) == 9);

    model_reset(m);
    assert(model_n_past(m) == 0 && model_rope_pos(m) == 0);
    model_decode(m, prefix, 3, lg_ext);
    model_decode_rows_emb(m, img_ids, &ext, pos3, 6, 1, 0);
    model_row_logits(m, 0, lg_ext);
    assert(model_n_past(m) == 9 && model_rope_pos(m) == 6); // 3 + max(2, 3) == 6
    assert(memcmp(lg_noext, lg_ext, (size_t)V * sizeof(float)) != 0);

    model_state *s_img = model_state_new(m);
    model_state_save(m, s_img);
    const int tail[2] = {5, 7};
    model_decode_rows_emb(m, tail, NULL, NULL, 2, 1, 2);
    assert(model_n_past(m) == 11 && model_rope_pos(m) == 8);
    model_rollback(m, 1);
    assert(model_n_past(m) == 10 && model_rope_pos(m) == 7);
    assert(model_state_load(m, s_img) == 1);
    assert(model_n_past(m) == 9 && model_rope_pos(m) == 6);

    model_state_free(s_img);
    free(lg_ext);
    free(lg_noext);
    free(emb);
    model_free(m);
    gguf_close(g);
    free_ref(&c);
    printf("state: IMRoPE formula, ext_emb injection, and rope_pos save/load/rollback pass\n");
}

int main(int argc, char **argv) {
    if (argc != 2) die("usage: test_state WORKDIR");
    mkdir(argv[1], 0777);
    test_layouts(argv[1]);
    test_mtp(argv[1]);
    test_imrope_and_ext_emb(argv[1]);
    const int one[1] = {9}, three[3] = {5, 3, 1}, four[4] = {6, 4, 1, 1};
    test_repeat(argv[1], "a Gated DeltaNet layer visited twice, 1 batch", ARCH_KIND_GDN, one, 1, 21);
    test_repeat(argv[1], "a Gated DeltaNet layer visited twice, 3 batches", ARCH_KIND_GDN, three, 3, 22);
    test_repeat(argv[1], "a Gated DeltaNet layer visited twice, 4 batches", ARCH_KIND_GDN, four, 4, 23);
    test_repeat(argv[1], "a full-attention layer visited twice, 1 batch", ARCH_KIND_ATTN, one, 1, 24);
    test_repeat(argv[1], "a full-attention layer visited twice, 3 batches", ARCH_KIND_ATTN, three, 3, 25);
    test_repeat(argv[1], "a full-attention layer visited twice, 4 batches", ARCH_KIND_ATTN, four, 4, 26);
    puts("state: PASS");
    return 0;
}
