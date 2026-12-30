// .sluice v1 container reader: parses the 128-byte header, canonical JSON metadata, 128-byte TOC
// entries, and optional embedded hotlist into a `gguf` struct so model_load, tokenizer, and
// expert_cache work identically for `.sluice` and GGUF files.
#define _GNU_SOURCE
#include "sluice_fmt.h"
#include "util.h"
#include "yyjson.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define SLCE_MAX_META_BYTES (64u << 20)
#define SLCE_MAX_TENSORS    (1u << 20)

static uint32_t rd_u32_le(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd_u64_le(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

// Growable byte buffer used to construct the synthetic GGUF-encoded KV data slab stored in g->header.
typedef struct {
    uint8_t *data;
    size_t len, cap;
} slab;

static void slab_reserve(slab *s, size_t need) {
    if (s->len + need <= s->cap) return;
    size_t cap = s->cap ? s->cap * 2 : 4096;
    while (cap < s->len + need) {
        if (cap > (SIZE_MAX >> 1)) die("sluice_fmt: metadata slab overflow");
        cap *= 2;
    }
    uint8_t *p = realloc(s->data, cap);
    if (!p) die("out of memory");
    s->data = p;
    s->cap = cap;
}

static size_t slab_put(slab *s, const void *src, size_t n) {
    slab_reserve(s, n);
    size_t off = s->len;
    if (n) memcpy(s->data + off, src, n);
    s->len += n;
    return off;
}

static size_t slab_put_str(slab *s, const char *str, size_t n) {
    uint64_t len64 = (uint64_t)n;
    size_t off = slab_put(s, &len64, 8);
    slab_put(s, str, n);
    return off;
}

// Growable KV metadata array holding slab offsets until the slab is finalized (so realloc is safe).
typedef struct {
    char *key;
    uint32_t type;
    uint64_t n;
    uint32_t el_type;
    size_t off;
} kv_rec;

typedef struct {
    kv_rec *v;
    int len, cap;
} kv_list;

static void kv_push(kv_list *l, const char *key, uint32_t type, uint32_t el_type, uint64_t n, size_t off) {
    if (l->len == l->cap) {
        int cap = l->cap ? l->cap * 2 : 64;
        kv_rec *p = realloc(l->v, (size_t)cap * sizeof *p);
        if (!p) die("out of memory");
        l->v = p;
        l->cap = cap;
    }
    l->v[l->len++] = (kv_rec){.key = xstrdup(key), .type = type, .el_type = el_type, .n = n, .off = off};
}

static int is_f32_arch_key(const char *k) {
    return !strcmp(k, "rope.freq_base") || !strcmp(k, "attention.layer_norm_rms_epsilon");
}

static int is_u64_arr_key(const char *k) {
    return !strncmp(k, "ple.layer_multipliers", 21) ||
           !strncmp(k, "ple.head_offsets", 16) ||
           !strncmp(k, "ple.head_vocab_sizes", 20);
}

static int sluice_dtype_ok(uint32_t t) {
    return t == T_F32 || t == T_F16 || t == T_BF16 || gguf_is_xe2(t);
}

// Simple open-addressed string hash set for duplicate tensor name rejection.
typedef struct {
    const char **slots;
    size_t mask;
} name_set;

static uint64_t fnv_str(const char *s, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 0x100000001b3ull;
    return h;
}

static void name_set_init(name_set *ns, size_t count) {
    size_t cap = 16;
    while (cap < count * 2) cap <<= 1;
    ns->slots = xcalloc(cap, sizeof *ns->slots);
    ns->mask = cap - 1;
}

static int name_set_insert(name_set *ns, const char *name, size_t len) {
    size_t i = (size_t)(fnv_str(name, len) & ns->mask);
    while (ns->slots[i]) {
        if (!strcmp(ns->slots[i], name)) return 0; // duplicate
        i = (i + 1) & ns->mask;
    }
    ns->slots[i] = name;
    return 1;
}

static void parse_hotlist(gguf *g, const char *path, yyjson_val *hl, int n_layer, int n_expert) {
    if (!hl || yyjson_is_null(hl)) return;
    if (!yyjson_is_obj(hl)) die("%s: metadata hotlist is not an object", path);
    if (n_layer <= 0 || n_expert <= 0) return;
    yyjson_val *layers = yyjson_obj_get(hl, "layers");
    if (!layers || !yyjson_is_arr(layers)) return;
    uint32_t *counts = xcalloc((size_t)n_layer * (size_t)n_expert, sizeof *counts);
    size_t idx, max;
    yyjson_val *ent;
    int any = 0;
    yyjson_arr_foreach(layers, idx, max, ent) {
        if (!yyjson_is_obj(ent)) continue;
        yyjson_val *lv = yyjson_obj_get(ent, "layer");
        yyjson_val *exps = yyjson_obj_get(ent, "top_experts");
        yyjson_val *cnts = yyjson_obj_get(ent, "top_counts");
        if (!lv || !yyjson_is_int(lv) || !exps || !yyjson_is_arr(exps) || !cnts || !yyjson_is_arr(cnts)) continue;
        int64_t il = yyjson_get_sint(lv);
        if (il < 0 || il >= n_layer) continue; // skip MTP block (e.g. layer 40)
        size_t ne = yyjson_arr_size(exps);
        size_t nc = yyjson_arr_size(cnts);
        size_t k = ne < nc ? ne : nc;
        for (size_t j = 0; j < k; j++) {
            yyjson_val *ev = yyjson_arr_get(exps, j);
            yyjson_val *cv = yyjson_arr_get(cnts, j);
            if (!ev || !cv || !yyjson_is_int(ev) || !yyjson_is_int(cv)) continue;
            int64_t e = yyjson_get_sint(ev);
            uint64_t c = yyjson_is_uint(cv) ? yyjson_get_uint(cv) : (yyjson_get_sint(cv) > 0 ? (uint64_t)yyjson_get_sint(cv) : 0);
            if (e < 0 || e >= n_expert) continue;
            counts[(size_t)il * (size_t)n_expert + (size_t)e] = c > UINT32_MAX ? UINT32_MAX : (uint32_t)c;
            any = 1;
        }
    }
    if (any) {
        g->hotlist_counts = counts;
        g->hotlist_layers = n_layer;
        g->hotlist_experts = n_expert;
    } else {
        free(counts);
    }
}

gguf *sluice_open_one(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) die_errno("open %s", path);
    struct stat st;
    if (fstat(fd, &st)) die_errno("fstat");
    const uint64_t file_size = (uint64_t)st.st_size;
    if (file_size < SLCE_HEADER_BYTES) { close(fd); die("%s: truncated .sluice header (%llu bytes, need %u)", path, (unsigned long long)file_size, SLCE_HEADER_BYTES); }

    uint8_t hdr[SLCE_HEADER_BYTES];
    read_full(fd, hdr, SLCE_HEADER_BYTES, 0);

    if (memcmp(hdr, SLCE_MAGIC, 4) != 0) { close(fd); die("%s: not a .sluice file (bad magic)", path); }
    const uint32_t version = rd_u32_le(hdr + 4);
    if (version != SLCE_VERSION) { close(fd); die("%s: unsupported .sluice version %u (expected %u)", path, version, SLCE_VERSION); }
    const uint32_t flags = rd_u32_le(hdr + 8);
    if ((flags & ~SLCE_FLAG_EXPERT_4K_ALIGN) != 0) { close(fd); die("%s: unsupported .sluice flags 0x%x", path, flags); }
    const uint32_t header_bytes = rd_u32_le(hdr + 12);
    if (header_bytes != SLCE_HEADER_BYTES) { close(fd); die("%s: bad .sluice header_bytes %u (expected %u)", path, header_bytes, SLCE_HEADER_BYTES); }

    const uint64_t metadata_off = rd_u64_le(hdr + 16);
    const uint64_t metadata_len = rd_u64_le(hdr + 24);
    const uint64_t toc_off = rd_u64_le(hdr + 32);
    const uint64_t toc_len = rd_u64_le(hdr + 40);
    const uint64_t payload_off = rd_u64_le(hdr + 48);
    const uint64_t n_tensors = rd_u64_le(hdr + 56);

    uint64_t tmp = 0;
    if (metadata_off != SLCE_HEADER_BYTES || metadata_len == 0 || metadata_len > SLCE_MAX_META_BYTES) {
        close(fd);
        die("%s: invalid .sluice metadata range (off=%llu len=%llu)", path, (unsigned long long)metadata_off, (unsigned long long)metadata_len);
    }
    if ((toc_off & 63u) != 0 || __builtin_add_overflow(metadata_off, metadata_len, &tmp) || tmp > toc_off || toc_off > file_size) {
        close(fd);
        die("%s: invalid .sluice metadata/toc boundary (meta_end=%llu toc_off=%llu file=%llu)", path, (unsigned long long)tmp, (unsigned long long)toc_off, (unsigned long long)file_size);
    }
    if (n_tensors == 0 || n_tensors > SLCE_MAX_TENSORS) {
        close(fd);
        die("%s: invalid .sluice tensor count %llu", path, (unsigned long long)n_tensors);
    }
    uint64_t want_toc_len = 0;
    if (__builtin_mul_overflow(n_tensors, (uint64_t)SLCE_TOC_ENTRY_BYTES, &want_toc_len) || toc_len != want_toc_len) {
        close(fd);
        die("%s: .sluice toc_len %llu does not match %llu * %u", path, (unsigned long long)toc_len, (unsigned long long)n_tensors, SLCE_TOC_ENTRY_BYTES);
    }
    if ((payload_off & 4095u) != 0 || __builtin_add_overflow(toc_off, toc_len, &tmp) || tmp > payload_off || payload_off > file_size) {
        close(fd);
        die("%s: invalid .sluice payload_off %llu (toc_end=%llu file=%llu)", path, (unsigned long long)payload_off, (unsigned long long)tmp, (unsigned long long)file_size);
    }

    char *meta_buf = xmalloc((size_t)metadata_len + 1);
    read_full(fd, meta_buf, (size_t)metadata_len, metadata_off);
    meta_buf[metadata_len] = 0;

    uint8_t *toc_buf = xmalloc((size_t)toc_len);
    read_full(fd, toc_buf, (size_t)toc_len, toc_off);
    close(fd);

    yyjson_read_err jerr;
    yyjson_doc *doc = yyjson_read_opts(meta_buf, (size_t)metadata_len, 0, NULL, &jerr);
    if (!doc) {
        free(meta_buf);
        free(toc_buf);
        die("%s: invalid .sluice metadata JSON at byte %zu: %s", path, jerr.pos, jerr.msg ? jerr.msg : "parse error");
    }
    yyjson_val *root = yyjson_doc_get_root(doc);
    if (!yyjson_is_obj(root)) {
        yyjson_doc_free(doc);
        free(meta_buf);
        free(toc_buf);
        die("%s: .sluice metadata root is not a JSON object", path);
    }
    yyjson_val *arch_obj = yyjson_obj_get(root, "arch");
    yyjson_val *tok_obj = yyjson_obj_get(root, "tokenizer");
    if (!arch_obj || !yyjson_is_obj(arch_obj)) {
        yyjson_doc_free(doc);
        free(meta_buf);
        free(toc_buf);
        die("%s: .sluice metadata is missing 'arch' object", path);
    }
    yyjson_val *arch_name_v = yyjson_obj_get(arch_obj, "architecture");
    const char *arch_name = arch_name_v && yyjson_is_str(arch_name_v) ? yyjson_get_str(arch_name_v) : NULL;
    if (!arch_name || !*arch_name) {
        yyjson_doc_free(doc);
        free(meta_buf);
        free(toc_buf);
        die("%s: .sluice metadata arch.architecture is missing or not a string", path);
    }
    if (!tok_obj || !yyjson_is_obj(tok_obj)) {
        yyjson_doc_free(doc);
        free(meta_buf);
        free(toc_buf);
        die("%s: .sluice metadata is missing 'tokenizer' object", path);
    }
    yyjson_val *vocab_v = yyjson_obj_get(tok_obj, "vocab");
    yyjson_val *merges_v = yyjson_obj_get(tok_obj, "merges");
    yyjson_val *eos_v = yyjson_obj_get(tok_obj, "eos_token_id");
    if (!vocab_v || !yyjson_is_arr(vocab_v) || !merges_v || !yyjson_is_arr(merges_v) || !eos_v || !yyjson_is_int(eos_v)) {
        yyjson_doc_free(doc);
        free(meta_buf);
        free(toc_buf);
        die("%s: .sluice metadata tokenizer is missing vocab, merges, or eos_token_id", path);
    }

    slab sl = {0};
    kv_list kvs = {0};

    // general.architecture
    kv_push(&kvs, "general.architecture", 8, 0, 0, slab_put_str(&sl, arch_name, strlen(arch_name)));

    int n_block = 0, n_mtp = 0, n_expert = 0;
    {
        size_t idx, max;
        yyjson_val *key_v, *val_v;
        yyjson_obj_foreach(arch_obj, idx, max, key_v, val_v) {
            const char *k = yyjson_get_str(key_v);
            if (!strcmp(k, "architecture")) continue;
            char full[256];
            if ((size_t)snprintf(full, sizeof full, "%s.%s", arch_name, k) >= sizeof full) continue;

            if (!strcmp(k, "block_count") && yyjson_is_int(val_v)) n_block = (int)yyjson_get_sint(val_v);
            else if (!strcmp(k, "nextn_predict_layers") && yyjson_is_int(val_v)) n_mtp = (int)yyjson_get_sint(val_v);
            else if (!strcmp(k, "expert_count") && yyjson_is_int(val_v)) n_expert = (int)yyjson_get_sint(val_v);

            if (yyjson_is_bool(val_v)) {
                uint8_t b = yyjson_get_bool(val_v) ? 1 : 0;
                kv_push(&kvs, full, 7, 0, 0, slab_put(&sl, &b, 1));
            } else if (yyjson_is_real(val_v) || (yyjson_is_num(val_v) && is_f32_arch_key(k))) {
                float f = (float)yyjson_get_num(val_v);
                kv_push(&kvs, full, 6, 0, 0, slab_put(&sl, &f, 4));
            } else if (yyjson_is_int(val_v)) {
                uint64_t u = yyjson_is_uint(val_v) ? yyjson_get_uint(val_v) : (uint64_t)yyjson_get_sint(val_v);
                uint32_t v32 = (uint32_t)u;
                kv_push(&kvs, full, 4, 0, 0, slab_put(&sl, &v32, 4));
            } else if (yyjson_is_str(val_v)) {
                kv_push(&kvs, full, 8, 0, 0, slab_put_str(&sl, yyjson_get_str(val_v), yyjson_get_len(val_v)));
            } else if (yyjson_is_arr(val_v)) {
                size_t an = yyjson_arr_size(val_v);
                if (an == 0) continue;
                yyjson_val *first = yyjson_arr_get_first(val_v);
                if (yyjson_is_bool(first)) {
                    size_t off = sl.len;
                    slab_reserve(&sl, an);
                    size_t ai, am;
                    yyjson_val *el;
                    yyjson_arr_foreach(val_v, ai, am, el) {
                        uint8_t b = yyjson_get_bool(el) ? 1 : 0;
                        slab_put(&sl, &b, 1);
                    }
                    kv_push(&kvs, full, 9, 7, an, off);
                } else if (yyjson_is_int(first)) {
                    int use_u64 = is_u64_arr_key(k);
                    size_t ai, am;
                    yyjson_val *el;
                    if (!use_u64) {
                        yyjson_arr_foreach(val_v, ai, am, el) {
                            if (yyjson_is_uint(el) && yyjson_get_uint(el) > UINT32_MAX) { use_u64 = 1; break; }
                        }
                    }
                    size_t off = sl.len;
                    if (use_u64) {
                        slab_reserve(&sl, an * 8);
                        yyjson_arr_foreach(val_v, ai, am, el) {
                            uint64_t u = yyjson_is_uint(el) ? yyjson_get_uint(el) : (uint64_t)yyjson_get_sint(el);
                            slab_put(&sl, &u, 8);
                        }
                        kv_push(&kvs, full, 9, 10, an, off);
                    } else {
                        slab_reserve(&sl, an * 4);
                        yyjson_arr_foreach(val_v, ai, am, el) {
                            uint32_t u = yyjson_is_uint(el) ? (uint32_t)yyjson_get_uint(el) : (uint32_t)yyjson_get_sint(el);
                            slab_put(&sl, &u, 4);
                        }
                        kv_push(&kvs, full, 9, 4, an, off);
                    }
                }
            }
        }
    }

    // Tokenizer metadata
    {
        yyjson_val *pre_v = yyjson_obj_get(tok_obj, "pretok");
        if (pre_v && yyjson_is_str(pre_v))
            kv_push(&kvs, "tokenizer.ggml.pre", 8, 0, 0, slab_put_str(&sl, yyjson_get_str(pre_v), yyjson_get_len(pre_v)));

        yyjson_val *bos_v = yyjson_obj_get(tok_obj, "bos_token_id");
        if (bos_v && yyjson_is_int(bos_v)) {
            uint32_t bos = (uint32_t)yyjson_get_uint(bos_v);
            kv_push(&kvs, "tokenizer.ggml.bos_token_id", 4, 0, 0, slab_put(&sl, &bos, 4));
        }
        uint32_t eos = (uint32_t)yyjson_get_uint(eos_v);
        kv_push(&kvs, "tokenizer.ggml.eos_token_id", 4, 0, 0, slab_put(&sl, &eos, 4));

        // tokens string array
        size_t nv = yyjson_arr_size(vocab_v);
        size_t tok_off = sl.len;
        {
            size_t ai, am;
            yyjson_val *el;
            yyjson_arr_foreach(vocab_v, ai, am, el) {
                if (!yyjson_is_str(el)) {
                    yyjson_doc_free(doc); free(meta_buf); free(toc_buf); free(sl.data);
                    for (int i = 0; i < kvs.len; i++) free(kvs.v[i].key);
                    free(kvs.v);
                    die("%s: .sluice tokenizer.vocab[%zu] is not a string", path, ai);
                }
                slab_put_str(&sl, yyjson_get_str(el), yyjson_get_len(el));
            }
        }
        kv_push(&kvs, "tokenizer.ggml.tokens", 9, 8, nv, tok_off);

        // merges string array
        size_t nm = yyjson_arr_size(merges_v);
        size_t mrg_off = sl.len;
        {
            size_t ai, am;
            yyjson_val *el;
            yyjson_arr_foreach(merges_v, ai, am, el) {
                if (!yyjson_is_str(el)) {
                    yyjson_doc_free(doc); free(meta_buf); free(toc_buf); free(sl.data);
                    for (int i = 0; i < kvs.len; i++) free(kvs.v[i].key);
                    free(kvs.v);
                    die("%s: .sluice tokenizer.merges[%zu] is not a string", path, ai);
                }
                slab_put_str(&sl, yyjson_get_str(el), yyjson_get_len(el));
            }
        }
        kv_push(&kvs, "tokenizer.ggml.merges", 9, 8, nm, mrg_off);

        // token_type int32 array: use explicit token_types if present, else special_token_ids -> TOK_CONTROL (3)
        int32_t *tt = xmalloc((nv ? nv : 1) * sizeof *tt);
        for (size_t i = 0; i < nv; i++) tt[i] = 1; // TOK_NORMAL
        yyjson_val *tt_v = yyjson_obj_get(tok_obj, "token_types");
        if (tt_v && yyjson_is_arr(tt_v) && yyjson_arr_size(tt_v) >= nv) {
            size_t ai, am;
            yyjson_val *el;
            yyjson_arr_foreach(tt_v, ai, am, el) {
                if (ai >= nv) break;
                if (yyjson_is_int(el)) tt[ai] = (int32_t)yyjson_get_sint(el);
            }
        } else {
            yyjson_val *sp_v = yyjson_obj_get(tok_obj, "special_token_ids");
            if (sp_v && yyjson_is_arr(sp_v)) {
                size_t ai, am;
                yyjson_val *el;
                yyjson_arr_foreach(sp_v, ai, am, el) {
                    if (!yyjson_is_int(el)) continue;
                    int64_t id = yyjson_get_sint(el);
                    if (id >= 0 && (uint64_t)id < nv) tt[id] = 3; // TOK_CONTROL
                }
            }
        }
        size_t tt_off = slab_put(&sl, tt, nv * sizeof *tt);
        free(tt);
        kv_push(&kvs, "tokenizer.ggml.token_type", 9, 5, nv, tt_off);
    }

    gguf *g = xcalloc(1, sizeof *g);
    g->is_sluice = 1;
    g->sluice_flags = flags;
    memcpy(g->payload_sha256, hdr + 64, 32);
    g->has_sha256 = 1;
    g->file_size = file_size;
    g->n_parts = 1;
    g->header = sl.data;
    g->header_size = sl.len;
    g->n_kv = kvs.len;
    g->kv = xcalloc((size_t)g->n_kv, sizeof *g->kv);
    for (int i = 0; i < kvs.len; i++) {
        g->kv[i] = (gguf_kv){
            .key = kvs.v[i].key,
            .type = kvs.v[i].type,
            .el_type = kvs.v[i].el_type,
            .n = kvs.v[i].n,
            .data = g->header + kvs.v[i].off,
        };
    }
    free(kvs.v);

    // Optional embedded hotlist
    parse_hotlist(g, path, yyjson_obj_get(root, "hotlist"), n_block - n_mtp, n_expert);

    yyjson_doc_free(doc);
    free(meta_buf);

    // Parse and strictly validate the 128-byte TOC entries
    g->n_tensors = (int)n_tensors;
    g->tensors = xcalloc((size_t)n_tensors, sizeof *g->tensors);
    name_set ns;
    name_set_init(&ns, (size_t)n_tensors);

    const uint64_t exp_align = (flags & SLCE_FLAG_EXPERT_4K_ALIGN) ? 4096ull : 64ull;
    for (uint64_t i = 0; i < n_tensors; i++) {
        const uint8_t *e = toc_buf + i * SLCE_TOC_ENTRY_BYTES;
        const void *nul = memchr(e, 0, 64);
        if (!nul || nul == e) {
            free(ns.slots); free(toc_buf); gguf_close(g);
            die("%s: .sluice TOC entry %llu has an empty or unterminated name", path, (unsigned long long)i);
        }
        const size_t nlen = (size_t)((const uint8_t *)nul - e);
        char *name = xmalloc(nlen + 1);
        memcpy(name, e, nlen);
        name[nlen] = 0;
        if (!name_set_insert(&ns, name, nlen)) {
            free(name); free(ns.slots); free(toc_buf); gguf_close(g);
            die("%s: .sluice duplicate tensor name at entry %llu", path, (unsigned long long)i);
        }

        const uint32_t dtype = rd_u32_le(e + 64);
        const uint32_t ndims = rd_u32_le(e + 68);
        if (!sluice_dtype_ok(dtype)) {
            char msg[160]; snprintf(msg, sizeof msg, "tensor %s has invalid .sluice dtype %u", name, dtype);
            free(name); free(ns.slots); free(toc_buf); gguf_close(g);
            die("%s: %s", path, msg);
        }
        if (ndims < 1 || ndims > 4) {
            char msg[160]; snprintf(msg, sizeof msg, "tensor %s has %u dimensions (1 to 4 are supported)", name, ndims);
            free(name); free(ns.slots); free(toc_buf); gguf_close(g);
            die("%s: %s", path, msg);
        }
        uint64_t ne[4];
        for (int d = 0; d < 4; d++) {
            ne[d] = rd_u64_le(e + 72 + d * 8);
            if ((uint32_t)d < ndims) {
                if (ne[d] < 1 || ne[d] > (1ull << 40)) {
                    char msg[160]; snprintf(msg, sizeof msg, "tensor %s has invalid dimension %llu", name, (unsigned long long)ne[d]);
                    free(name); free(ns.slots); free(toc_buf); gguf_close(g);
                    die("%s: %s", path, msg);
                }
            } else if (ne[d] != 1) {
                char msg[160]; snprintf(msg, sizeof msg, "tensor %s has non-1 trailing dimension %llu", name, (unsigned long long)ne[d]);
                free(name); free(ns.slots); free(toc_buf); gguf_close(g);
                die("%s: %s", path, msg);
            }
        }
        if (gguf_is_xe2(dtype) && (ne[0] % 32 != 0)) {
            char msg[160]; snprintf(msg, sizeof msg, "tensor %s has n_in %llu, which is not a multiple of 32 for XE2 dtype %u", name, (unsigned long long)ne[0], dtype);
            free(name); free(ns.slots); free(toc_buf); gguf_close(g);
            die("%s: %s", path, msg);
        }

        const uint64_t plane_off0 = rd_u64_le(e + 104);
        const uint32_t pb[3] = {rd_u32_le(e + 112), rd_u32_le(e + 116), rd_u32_le(e + 120)};
        const uint32_t estride = rd_u32_le(e + 124);

        uint64_t rows = 1;
        if (estride > 0) {
            if (ndims < 3) {
                char msg[160]; snprintf(msg, sizeof msg, "tensor %s sets expert_stride=%u with ndims=%u (< 3)", name, estride, ndims);
                free(name); free(ns.slots); free(toc_buf); gguf_close(g);
                die("%s: %s", path, msg);
            }
            rows = ne[1];
        } else {
            if (__builtin_mul_overflow(ne[1], ne[2], &rows) || __builtin_mul_overflow(rows, ne[3], &rows)) {
                char msg[160]; snprintf(msg, sizeof msg, "tensor %s row count overflows", name);
                free(name); free(ns.slots); free(toc_buf); gguf_close(g);
                die("%s: %s", path, msg);
            }
        }
        for (int p = 0; p < 3; p++) {
            uint64_t want_pb = 0;
            if (__builtin_mul_overflow(rows, (uint64_t)xe2_plane_row_bytes(dtype, p, (int64_t)ne[0]), &want_pb) || want_pb != (uint64_t)pb[p]) {
                char msg[192]; snprintf(msg, sizeof msg, "tensor %s plane_bytes[%d]=%u does not match expected %llu", name, p, pb[p], (unsigned long long)want_pb);
                free(name); free(ns.slots); free(toc_buf); gguf_close(g);
                die("%s: %s", path, msg);
            }
        }

        uint64_t size = 0;
        if (estride == 0) {
            if ((plane_off0 & 63u) != 0) {
                char msg[160]; snprintf(msg, sizeof msg, "tensor %s plane_off[0]=%llu is not 64-byte aligned", name, (unsigned long long)plane_off0);
                free(name); free(ns.slots); free(toc_buf); gguf_close(g);
                die("%s: %s", path, msg);
            }
            if (pb[1] == 0 && pb[2] == 0) size = pb[0];
            else if (pb[2] == 0) size = xe2_align_up(pb[0], 64) + pb[1];
            else size = xe2_align_up(pb[0], 64) + xe2_align_up(pb[1], 64) + pb[2];
        } else {
            if ((plane_off0 & (exp_align - 1)) != 0) {
                char msg[160]; snprintf(msg, sizeof msg, "tensor %s plane_off[0]=%llu is not %llu-byte aligned", name, (unsigned long long)plane_off0, (unsigned long long)exp_align);
                free(name); free(ns.slots); free(toc_buf); gguf_close(g);
                die("%s: %s", path, msg);
            }
            const uint64_t raw_es = xe2_align_up(pb[0], 64) + xe2_align_up(pb[1], 64) + xe2_align_up(pb[2], 64);
            const uint64_t want_es = xe2_align_up(raw_es, exp_align);
            if ((uint64_t)estride != want_es) {
                char msg[192]; snprintf(msg, sizeof msg, "tensor %s expert_stride=%u does not match expected %llu", name, estride, (unsigned long long)want_es);
                free(name); free(ns.slots); free(toc_buf); gguf_close(g);
                die("%s: %s", path, msg);
            }
            if (__builtin_mul_overflow(ne[2], (uint64_t)estride, &size)) {
                char msg[160]; snprintf(msg, sizeof msg, "tensor %s expert byte size overflows", name);
                free(name); free(ns.slots); free(toc_buf); gguf_close(g);
                die("%s: %s", path, msg);
            }
        }

        uint64_t abs_off = 0, end_off = 0;
        if (__builtin_add_overflow(payload_off, plane_off0, &abs_off) || __builtin_add_overflow(abs_off, size, &end_off) || end_off > file_size) {
            char msg[192]; snprintf(msg, sizeof msg, "tensor %s extends past end of file (end=%llu file=%llu)", name, (unsigned long long)end_off, (unsigned long long)file_size);
            free(name); free(ns.slots); free(toc_buf); gguf_close(g);
            die("%s: %s", path, msg);
        }

        g->tensors[i] = (gguf_tensor){
            .name = name,
            .n_dims = (int)ndims,
            .ne = {(int64_t)ne[0], (int64_t)ne[1], (int64_t)ne[2], (int64_t)ne[3]},
            .type = dtype,
            .offset = abs_off,
            .part = 0,
            .size = size,
            .plane_bytes = {pb[0], pb[1], pb[2]},
            .expert_stride = estride,
        };
    }
    free(ns.slots);
    free(toc_buf);
    return g;
}
