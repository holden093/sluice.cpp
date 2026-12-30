#include "gguf.h"
#include "sluice_fmt.h"
#include "util.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

size_t gguf_row_bytes(uint32_t type, int64_t n) {
    switch (type) {
        case T_F32:    return (size_t)n * 4;
        case T_F16:    return (size_t)n * 2;
        case T_Q5_K:   return (size_t)(n / 256) * 176;
        case T_IQ4_NL: return (size_t)(n / 32) * 18;
        case T_BF16:   return (size_t)n * 2;
        case T_Q8_0:   return (size_t)(n / 32) * 34;
        case T_Q3_K:   return (size_t)(n / 256) * 110;
        case T_Q4_K:   return (size_t)(n / 256) * 144;
        case T_Q6_K:   return (size_t)(n / 256) * 210;
        case T_IQ3_S:  return (size_t)(n / 256) * 110;
        case T_IQ4_XS: return (size_t)(n / 256) * 136;
        case T_IQ1_M:  return (size_t)(n / 256) * 56;
        case T_IQ1_S:  return (size_t)(n / 256) * 50;
        case T_IQ2_XXS: return (size_t)(n / 256) * 66;
        case T_IQ2_XS: return (size_t)(n / 256) * 74;
        case T_IQ2_S:  return (size_t)(n / 256) * 82;
        case T_IQ3_XXS: return (size_t)(n / 256) * 98;
        case T_MXFP4:  return (size_t)(n / 32) * 17;
        case T_XE2_Q8: return (size_t)(n / 32) * 34;
        case T_XE2_Q4: return (size_t)(n / 32) * 18;
        case T_XE2_Q3: return (size_t)(n / 32) * 14;
        case T_XE2_Q2: return (size_t)(n / 32) * 10;
    }
    die("unsupported tensor type %u", type);
}

typedef struct { uint8_t *p, *end; } cursor;

static void need(cursor *c, size_t n) {
    if ((size_t)(c->end - c->p) < n) die("GGUF header is larger than the read window");
}
static uint32_t rd_u32(cursor *c) { need(c, 4); uint32_t v; memcpy(&v, c->p, 4); c->p += 4; return v; }
static uint64_t rd_u64(cursor *c) { need(c, 8); uint64_t v; memcpy(&v, c->p, 8); c->p += 8; return v; }

static char *rd_str(cursor *c) {
    uint64_t n = rd_u64(c);
    need(c, n);
    char *s = xmalloc(n + 1);
    memcpy(s, c->p, n);
    s[n] = 0;
    c->p += n;
    return s;
}

static size_t scalar_size(uint32_t t) {
    static const uint8_t sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t > 12 || sz[t] == 0) die("bad GGUF scalar type %u", t);
    return sz[t];
}

// Strings hold 11 MiB of tokenizer data. Read generously, then trim.
#define HEADER_WINDOW (64u << 20)

static gguf *open_one(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) die_errno("open %s", path);
    struct stat st;
    if (fstat(fd, &st)) die_errno("fstat");

    if (st.st_size >= 4) {
        uint8_t magic[4];
        read_full(fd, magic, 4, 0);
        if (memcmp(magic, SLCE_MAGIC, 4) == 0) {
            close(fd);
            return sluice_open_one(path);
        }
    }

    size_t window = (uint64_t)st.st_size < HEADER_WINDOW ? (size_t)st.st_size : HEADER_WINDOW;
    uint8_t *buf = xmalloc(window + 1);
    read_full(fd, buf, window, 0);
    close(fd);
    buf[window] = 0;

    cursor c = {buf, buf + window};
    if (rd_u32(&c) != 0x46554747u) die("%s is not a GGUF file", path);
    uint32_t version = rd_u32(&c);
    if (version != 3) die("unsupported GGUF version %u", version);

    // The counts decide the size of two allocations, so they are checked against what the header can hold before: a key-value pair takes at
    // least 12 bytes (a name length of 8, a type of 4) and a tensor entry at least 24 (a name length, n_dims, the type and the offset).
    const uint64_t n_tensors = rd_u64(&c), n_kv = rd_u64(&c);
    if (n_kv > (uint64_t)(c.end - c.p) / 12) die("%s: %llu metadata keys cannot fit in the header of the file", path, (unsigned long long)n_kv);
    if (n_tensors > (uint64_t)(c.end - c.p) / 24) die("%s: %llu tensors cannot fit in the header of the file", path, (unsigned long long)n_tensors);
    gguf *g = xcalloc(1, sizeof *g);
    g->n_tensors = (int)n_tensors;
    g->n_kv = (int)n_kv;
    g->kv = xcalloc((size_t)g->n_kv, sizeof *g->kv);
    g->tensors = xcalloc((size_t)g->n_tensors, sizeof *g->tensors);
    g->file_size = (uint64_t)st.st_size;

    uint64_t alignment = 32;
    for (int i = 0; i < g->n_kv; i++) {
        gguf_kv *kv = &g->kv[i];
        kv->key = rd_str(&c);
        kv->type = rd_u32(&c);
        if (kv->type == 8) {
            kv->data = c.p;
            uint64_t n = rd_u64(&c);
            need(&c, n);
            c.p += n;
        } else if (kv->type == 9) {
            kv->el_type = rd_u32(&c);
            kv->n = rd_u64(&c);
            kv->data = c.p;
            if (kv->el_type == 8) {
                for (uint64_t j = 0; j < kv->n; j++) {
                    uint64_t n = rd_u64(&c);
                    need(&c, n);
                    c.p += n;
                }
            } else {
                const size_t es = scalar_size(kv->el_type);
                if (kv->n > (uint64_t)(c.end - c.p) / es) die("%s: the array %s holds %llu values, more than the header can hold", path, kv->key, (unsigned long long)kv->n);
                c.p += es * kv->n;
            }
        } else {
            kv->data = c.p;
            size_t bytes = scalar_size(kv->type);
            need(&c, bytes);
            c.p += bytes;
        }
        if (strcmp(kv->key, "general.alignment") == 0) {
            uint32_t a;
            if (kv->type != 4) die("%s: general.alignment is not a 32-bit unsigned number", path);
            memcpy(&a, kv->data, 4);
            if (!a || (a & (a - 1))) die("%s: general.alignment is %u, not a power of two", path, a);
            alignment = a;
        }
    }

    for (int i = 0; i < g->n_tensors; i++) {
        gguf_tensor *t = &g->tensors[i];
        t->name = rd_str(&c);
        const uint32_t n_dims = rd_u32(&c);
        if (n_dims < 1 || n_dims > 4) die("%s: tensor %s has %u dimensions (1 to 4 are supported)", path, t->name, n_dims);
        t->n_dims = (int)n_dims;
        for (int d = 0; d < 4; d++) t->ne[d] = 1;
        for (int d = 0; d < t->n_dims; d++) {
            const uint64_t ne = rd_u64(&c);
            if (ne < 1 || ne > (1ull << 40)) die("%s: tensor %s has a dimension of %llu (1 to 2^40 are supported)", path, t->name, (unsigned long long)ne);
            t->ne[d] = (int64_t)ne;
        }
        t->type = rd_u32(&c);
        t->offset = rd_u64(&c);
    }

    uint64_t base = ((uint64_t)(c.p - buf) + alignment - 1) / alignment * alignment;
    for (int i = 0; i < g->n_tensors; i++)
        if (__builtin_add_overflow(g->tensors[i].offset, base, &g->tensors[i].offset)) die("tensor %s extends past end of file", g->tensors[i].name);

    // Sizes come from the type so a lying offset cannot read past a tensor.
    for (int i = 0; i < g->n_tensors; i++) {
        gguf_tensor *t = &g->tensors[i];
        if (t->type > 30 && t->type != T_MXFP4) die("tensor %s: bad type", t->name);
        if (t->type == T_F32 || t->type == T_F16 || t->type == T_Q5_K || t->type == T_IQ4_NL || t->type == T_BF16 || t->type == T_Q8_0 || t->type == T_Q3_K ||
            t->type == T_Q4_K || t->type == T_Q6_K || t->type == T_IQ3_S || t->type == T_IQ4_XS || t->type == T_IQ1_M || t->type == T_IQ1_S ||
            t->type == T_IQ2_XXS || t->type == T_IQ2_XS || t->type == T_IQ2_S || t->type == T_IQ3_XXS || t->type == T_MXFP4) {
            uint64_t rows = (uint64_t)t->ne[1], size;
            if (__builtin_mul_overflow(rows, (uint64_t)t->ne[2], &rows) || __builtin_mul_overflow(rows, (uint64_t)t->ne[3], &rows) ||
                __builtin_mul_overflow(rows, gguf_row_bytes(t->type, t->ne[0]), &size) || __builtin_add_overflow(t->offset, size, &size) || size > g->file_size)
                die("tensor %s extends past end of file", t->name);
            t->size = size - t->offset;
        }
    }

    g->header = buf;
    g->header_size = window;
    g->n_parts = 1;
    return g;
}

static void *grow_(void *p, size_t n) {
    p = realloc(p, n);
    if (!p) die("out of memory");
    return p;
}

static int kv_int(const gguf *g, const char *key, int dflt) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    if (!kv) return dflt;
    if (kv->type == 2 || kv->type == 3) { uint16_t v; memcpy(&v, kv->data, 2); return v; }
    if (kv->type == 4 || kv->type == 5) { uint32_t v; memcpy(&v, kv->data, 4); return (int)v; }
    die("%s has an unexpected type", key);
}

const char *gguf_part_path(const gguf *g, int k) { return g->part_path[k]; }

// "...-00001-of-00003.gguf" -> the path of part k of n; NULL when the name does not have that form.
static char *part_name(const char *path, int k, int n) {
    const size_t len = strlen(path);
    if (len < 21 || strcmp(path + len - 5, ".gguf")) return NULL;
    const char *p = path + len - 5 - 15; // "-00001-of-00003"
    int a, b;
    if (sscanf(p, "-%5d-of-%5d", &a, &b) != 2 || p[15 - 0] != '.') return NULL;
    if (k < 0 || n < 1 || n > 99999 || k >= n) return NULL; // five digits each: the name keeps the length of path
    char *out = xmalloc(len + 1);
    memcpy(out, path, (size_t)(p - path));
    memcpy(out + (p - path), "-00000-of-00000.gguf", 21);
    for (int i = 0, v = k + 1; i < 5; i++, v /= 10) out[(p - path) + 5 - i] = (char)('0' + v % 10);
    for (int i = 0, v = n; i < 5; i++, v /= 10) out[(p - path) + 14 - i] = (char)('0' + v % 10);
    return out;
}

// Bytes of a metadata value as it is in the file.
static size_t kv_bytes(const gguf_kv *kv) {
    if (kv->type == 8) {
        uint64_t n;
        memcpy(&n, kv->data, 8);
        return 8 + (size_t)n;
    }
    if (kv->type != 9) return scalar_size(kv->type);
    if (kv->el_type != 8) return scalar_size(kv->el_type) * (size_t)kv->n;
    const uint8_t *p = kv->data;
    for (uint64_t i = 0; i < kv->n; i++) {
        uint64_t n;
        memcpy(&n, p, 8);
        p += 8 + n;
    }
    return (size_t)(p - kv->data);
}

// Frees a gguf whose tensor names may have moved to another one.
static void free_one(gguf *g, int free_names) {
    for (int i = 0; i < g->n_kv; i++) free((void *)g->kv[i].key);
    if (free_names)
        for (int i = 0; i < g->n_tensors; i++) free((void *)g->tensors[i].name);
    free(g->kv);
    free(g->tensors);
    free(g->header);
    free(g);
}

static int same_tensors(const gguf *a, const gguf *b) {
    if (a->n_tensors != b->n_tensors) return 0;
    for (int i = 0; i < a->n_tensors; i++)
        if (!gguf_find_tensor(b, a->tensors[i].name)) return 0;
    return 1;
}

// Any key the table file has besides the split ones must equal the model's.
static void check_table_keys(const gguf *g, const gguf *tab, const char *path, const char *table) {
    for (int i = 0; i < tab->n_kv; i++) {
        const gguf_kv *a = &tab->kv[i], *b = gguf_find_kv(g, a->key);
        if (strncmp(a->key, "split.", 6) && b && (a->type != b->type || kv_bytes(a) != kv_bytes(b) || memcmp(a->data, b->data, kv_bytes(a))))
            die("the n-gram table %s does not match the model %s: they disagree on %s", table, path, a->key);
    }
}

gguf *gguf_open_first(const char *path) {
    gguf *g = open_one(path);
    g->part_path = xcalloc(1, sizeof *g->part_path);
    g->part_size = xcalloc(1, sizeof *g->part_size);
    g->part_path[0] = xstrdup(path);
    g->part_size[0] = g->file_size;
    return g;
}

gguf *gguf_open_with(const char *path, const char *table) {
    gguf *g = gguf_open_first(path);
    const int count = kv_int(g, "split.count", 1);
    if (count <= 1) {
        if (!table) return g;
        // A one-file model: the tensors of the table file take the place of the model's tensors of the same name, as the second part of a split one.
        gguf *tab = open_one(table);
        check_table_keys(g, tab, path, table);
        g->n_parts = 2;
        g->part_path = grow_(g->part_path, 2 * sizeof *g->part_path);
        g->part_size = grow_(g->part_size, 2 * sizeof *g->part_size);
        g->part_path[1] = xstrdup(table);
        g->part_size[1] = tab->file_size;
        g->table = xstrdup(table);
        g->table_hash = gguf_identity(tab);
        for (int i = 0; i < tab->n_tensors; i++) {
            gguf_tensor *own = NULL;
            for (int j = 0; j < g->n_tensors && !own; j++)
                if (!strcmp(g->tensors[j].name, tab->tensors[i].name)) own = &g->tensors[j];
            if (!own) {
                if (!g->is_sluice)
                    die("the n-gram table %s does not match the model %s: it holds %s, which the model does not have", table, path, tab->tensors[i].name);
                // .sluice files omit the external n-gram table; append it as part 1.
                g->tensors = grow_(g->tensors, (size_t)(g->n_tensors + 1) * sizeof *g->tensors);
                gguf_tensor t = tab->tensors[i];
                t.part = 1;
                g->tensors[g->n_tensors++] = t;
                continue;
            }
            const char *name = own->name;
            *own = tab->tensors[i];
            free((void *)own->name);
            own->name = name;
            own->part = 1;
        }
        free_one(tab, 0);
        return g;
    }
    const int no = kv_int(g, "split.no", 0);
    if (no != 0) die("%s is part %d of %d of a split model: open the first part (-00001-of-%05d.gguf)", path, no + 1, count, count);
    char *probe = part_name(path, 0, count);
    if (!probe) die("%s belongs to a split model of %d files but its name is not <name>-00001-of-%05d.gguf: the other parts cannot be found", path, count, count);
    free(probe);
    gguf *tab = table ? open_one(table) : NULL;
    if (tab) check_table_keys(g, tab, path, table);
    int used = 0;
    g->n_parts = count;
    g->part_path = grow_(g->part_path, (size_t)count * sizeof *g->part_path);
    g->part_size = grow_(g->part_size, (size_t)count * sizeof *g->part_size);
    int total = g->n_tensors;
    for (int k = 1; k < count; k++) {
        char *sp = part_name(path, k, count);
        const int readable = !access(sp, R_OK);
        gguf *s = readable ? open_one(sp) : NULL;
        // the table file stands in for the part with the same tensors, or for a part that is not there
        const int replaced = tab && !used && (!s || same_tensors(s, tab));
        if (!s && !replaced) {
            if (tab) die("the model is split in %d files and part %d is missing: cannot open %s (the n-gram table file %s takes the place of one part only)", count, k + 1, sp, table);
            die("the model is split in %d files and part %d is missing: cannot open %s. If that part is the n-gram table, give the file of a table with --ngram-table FILE (or the config key ngram_table): a table of "
                "another distribution of the same model does as well (docs/runbook/running.md, The n-gram table)", count, k + 1, sp);
        }
        if (replaced) {
            if (s) free_one(s, 1);
            s = tab;
            used = 1;
            g->table = xstrdup(table);
            g->table_hash = gguf_identity(tab);
            free(sp);
            sp = xstrdup(table);
        } else {
            if (kv_int(s, "split.count", 1) != count) die("%s says it is one of %d files, the first part says %d", sp, kv_int(s, "split.count", 1), count);
            if (kv_int(s, "split.no", -1) != k) die("%s has split.no %d, expected %d", sp, kv_int(s, "split.no", -1), k);
            if (kv_int(s, "split.tensors.count", -1) != kv_int(g, "split.tensors.count", -2)) die("%s and the first part disagree on split.tensors.count", sp);
        }
        g->tensors = grow_(g->tensors, (size_t)(g->n_tensors + s->n_tensors) * sizeof *g->tensors);
        for (int i = 0; i < s->n_tensors; i++) {
            gguf_tensor t = s->tensors[i];
            t.part = k;
            if (gguf_find_tensor(g, t.name)) die("tensor %s is in more than one part of the model%s%s", t.name, g->table ? ", counting the table file " : "", g->table ? g->table : "");
            g->tensors[g->n_tensors++] = t;
        }
        total += s->n_tensors;
        g->part_path[k] = sp;
        g->part_size[k] = s->file_size;
        free_one(s, 0); // the names now belong to g
    }
    if (tab && !used)
        die("the n-gram table %s does not match the model %s: it holds %s, which no part file of the model holds alone", table, path, tab->n_tensors ? tab->tensors[0].name : "no tensor");
    const int want = kv_int(g, "split.tensors.count", -1);
    if (want >= 0 && total < want && g->table)
        die("the model is split in %d files; its parts that are there and the n-gram table file %s hold %d tensors, split.tensors.count says %d: a part other than the n-gram table is missing, or %s is not the table of this model",
            count, g->table, total, want, g->table);
    if (want >= 0 && total != want)
        die("the %d parts hold %d tensors, split.tensors.count says %d%s%s", count, total, want, g->table ? "; with the table file " : "", g->table ? g->table : "");
    return g;
}

gguf *gguf_open(const char *path) { return gguf_open_with(path, NULL); }

void gguf_close(gguf *g) {
    if (g->part_path)
        for (int i = 0; i < g->n_parts; i++) free(g->part_path[i]);
    free(g->part_path);
    free(g->part_size);
    free(g->table);
    free(g->hotlist_counts);
    for (int i = 0; i < g->n_kv; i++) free((void *)g->kv[i].key);
    for (int i = 0; i < g->n_tensors; i++) free((void *)g->tensors[i].name);
    free(g->kv);
    free(g->tensors);
    free(g->header);
    free(g);
}

const gguf_kv *gguf_find_kv(const gguf *g, const char *key) {
    for (int i = 0; i < g->n_kv; i++)
        if (strcmp(g->kv[i].key, key) == 0) return &g->kv[i];
    return NULL;
}

const gguf_tensor *gguf_find_tensor(const gguf *g, const char *name) {
    for (int i = 0; i < g->n_tensors; i++)
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    return NULL;
}

uint32_t gguf_u32(const gguf *g, const char *key) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    if (!kv || (kv->type != 4 && kv->type != 5)) die("missing u32 key %s", key);
    uint32_t v;
    memcpy(&v, kv->data, 4);
    return v;
}

float gguf_f32(const gguf *g, const char *key) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    if (!kv || kv->type != 6) die("missing f32 key %s", key);
    float v;
    memcpy(&v, kv->data, 4);
    return v;
}

char *gguf_string(const gguf *g, const char *key) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    if (!kv || kv->type != 8) return NULL;
    uint64_t n;
    memcpy(&n, kv->data, 8);
    char *s = xmalloc(n + 1);
    memcpy(s, kv->data + 8, n);
    s[n] = 0;
    return s;
}

void gguf_string_array(const gguf_kv *kv, const uint8_t **out) {
    const uint8_t *p = kv->data;
    for (uint64_t i = 0; i < kv->n; i++) {
        out[i] = p;
        uint64_t n;
        memcpy(&n, p, 8);
        p += 8 + n;
    }
}

uint64_t gguf_identity(const gguf *g) {
    if (g->has_sha256) {
        uint64_t h = 0xcbf29ce484222325ull;
        for (int i = 0; i < 32; i++) h = (h ^ g->payload_sha256[i]) * 0x100000001b3ull;
        if (g->table) h = (h ^ g->table_hash) * 0x100000001b3ull;
        return h ? h : 1;
    }
    uint64_t h = 0xcbf29ce484222325ull ^ g->file_size;
    for (size_t i = 0; i < g->header_size; i++) h = (h ^ g->header[i]) * 0x100000001b3ull;
    if (g->table) h = (h ^ g->table_hash) * 0x100000001b3ull; // another table gives other states: a prompt cache made without it must not be reused
    return h;
}
