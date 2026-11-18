#include "gguf.h"
#include "util.h"

#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

size_t gguf_row_bytes(uint32_t type, int64_t n) {
    switch (type) {
        case T_F32:    return (size_t)n * 4;
        case T_BF16:   return (size_t)n * 2;
        case T_Q8_0:   return (size_t)(n / 32) * 34;
        case T_Q3_K:   return (size_t)(n / 256) * 110;
        case T_Q4_K:   return (size_t)(n / 256) * 144;
        case T_Q6_K:   return (size_t)(n / 256) * 210;
        case T_IQ3_S:  return (size_t)(n / 256) * 110;
        case T_IQ4_XS: return (size_t)(n / 256) * 136;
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

gguf *gguf_open(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) die_errno("open %s", path);
    struct stat st;
    if (fstat(fd, &st)) die_errno("fstat");

    size_t window = (uint64_t)st.st_size < HEADER_WINDOW ? (size_t)st.st_size : HEADER_WINDOW;
    uint8_t *buf = xmalloc(window + 1);
    read_full(fd, buf, window, 0);
    close(fd);
    buf[window] = 0;

    cursor c = {buf, buf + window};
    if (rd_u32(&c) != 0x46554747u) die("%s is not a GGUF file", path);
    uint32_t version = rd_u32(&c);
    if (version != 3) die("unsupported GGUF version %u", version);

    gguf *g = xcalloc(1, sizeof *g);
    g->n_tensors = (int)rd_u64(&c);
    g->n_kv = (int)rd_u64(&c);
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
                size_t bytes = scalar_size(kv->el_type) * kv->n;
                need(&c, bytes);
                c.p += bytes;
            }
        } else {
            kv->data = c.p;
            size_t bytes = scalar_size(kv->type);
            need(&c, bytes);
            c.p += bytes;
        }
        if (strcmp(kv->key, "general.alignment") == 0) memcpy(&alignment, kv->data, 4), alignment &= 0xffffffffu;
    }

    for (int i = 0; i < g->n_tensors; i++) {
        gguf_tensor *t = &g->tensors[i];
        t->name = rd_str(&c);
        t->n_dims = (int)rd_u32(&c);
        for (int d = 0; d < 4; d++) t->ne[d] = 1;
        for (int d = 0; d < t->n_dims; d++) t->ne[d] = (int64_t)rd_u64(&c);
        t->type = rd_u32(&c);
        t->offset = rd_u64(&c);
    }

    uint64_t base = ((uint64_t)(c.p - buf) + alignment - 1) / alignment * alignment;
    for (int i = 0; i < g->n_tensors; i++) g->tensors[i].offset += base;

    // Sizes come from the type so a lying offset cannot read past a tensor.
    for (int i = 0; i < g->n_tensors; i++) {
        gguf_tensor *t = &g->tensors[i];
        if (t->type > 30) die("tensor %s: bad type", t->name);
        if (t->type == T_F32 || t->type == T_BF16 || t->type == T_Q8_0 || t->type == T_Q3_K ||
            t->type == T_Q4_K || t->type == T_Q6_K || t->type == T_IQ3_S || t->type == T_IQ4_XS) {
            uint64_t rows = (uint64_t)(t->ne[1] * t->ne[2] * t->ne[3]);
            t->size = rows * gguf_row_bytes(t->type, t->ne[0]);
            if (t->offset + t->size > g->file_size) die("tensor %s extends past end of file", t->name);
        }
    }

    g->header = buf;
    g->header_size = window;
    return g;
}

void gguf_close(gguf *g) {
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
    uint64_t h = 0xcbf29ce484222325ull ^ g->file_size;
    for (size_t i = 0; i < g->header_size; i++) h = (h ^ g->header[i]) * 0x100000001b3ull;
    return h;
}
