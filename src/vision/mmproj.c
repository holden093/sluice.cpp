#define _POSIX_C_SOURCE 200809L
#include "mmproj_internal.h"

#include "sha256.h"
#include "util.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_THREAD_LOCALS 0
#undef STBI_NO_THREAD_LOCALS
#define STBI_ASSERT(x) do { if (!(x)) abort(); } while (0)
#include "stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#define MMPROJ_DEFAULT_MAX_PIXELS (768LL * 768LL)
#define MMPROJ_DEFAULT_MIN_PIXELS (56LL * 56LL)
#define MMPROJ_HEADER_WINDOW      (64u << 20)
#define MMPROJ_MAX_DIM            65536

void mmproj_set_err(char *err, size_t errsz, const char *fmt, ...) {
    if (!err || errsz == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errsz, fmt, ap);
    va_end(ap);
}

mmproj_opts mmproj_opts_default(void) {
    mmproj_opts o;
    memset(&o, 0, sizeof(o));
    o.device = MMPROJ_DEV_AUTO;
    o.cache_dir = NULL;
    o.n_threads = 0;
    o.max_pixels = MMPROJ_DEFAULT_MAX_PIXELS;
    o.min_pixels = MMPROJ_DEFAULT_MIN_PIXELS;
    return o;
}

/* ---- Minimal non-aborting GGUF v3 reader ---- */

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
} rd_cur;

typedef struct {
    char *key;
    uint32_t type;
    uint32_t el_type;
    uint64_t n;
    const uint8_t *data;
} mp_kv;

typedef struct {
    char *name;
    int n_dims;
    int64_t ne[4];
    uint32_t type;
    uint64_t offset;
    size_t bytes;
} mp_tensor;

typedef struct {
    uint8_t *buf;
    size_t buf_len;
    uint64_t file_size;
    mp_kv *kv;
    int n_kv;
    mp_tensor *tensors;
    int n_tensors;
} mp_gguf;

static int rd_need(const rd_cur *c, size_t n) {
    return (size_t)(c->end - c->p) >= n;
}

static int rd_u32(rd_cur *c, uint32_t *out) {
    if (!rd_need(c, 4)) return -1;
    memcpy(out, c->p, 4);
    c->p += 4;
    return 0;
}

static int rd_u64(rd_cur *c, uint64_t *out) {
    if (!rd_need(c, 8)) return -1;
    memcpy(out, c->p, 8);
    c->p += 8;
    return 0;
}

static int rd_str_alloc(rd_cur *c, char **out) {
    uint64_t n = 0;
    if (rd_u64(c, &n) != 0) return -1;
    if (n > (uint64_t)(c->end - c->p)) return -1;
    char *s = (char *)malloc((size_t)n + 1);
    if (!s) return -1;
    if (n > 0) memcpy(s, c->p, (size_t)n);
    s[n] = '\0';
    c->p += (size_t)n;
    *out = s;
    return 0;
}

static size_t mp_scalar_size(uint32_t t) {
    static const uint8_t sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t > 12) return 0;
    return sz[t];
}

static size_t mp_elem_bytes(uint32_t type) {
    if (type == MMPROJ_GGUF_F32) return 4;
    if (type == MMPROJ_GGUF_BF16) return 2;
    return 0;
}

static void mp_gguf_free(mp_gguf *g) {
    if (!g) return;
    if (g->kv) {
        for (int i = 0; i < g->n_kv; i++) free(g->kv[i].key);
        free(g->kv);
    }
    if (g->tensors) {
        for (int i = 0; i < g->n_tensors; i++) free(g->tensors[i].name);
        free(g->tensors);
    }
    free(g->buf);
    memset(g, 0, sizeof(*g));
}

static int mp_gguf_parse_fd(int fd, uint64_t file_size, mp_gguf *g, char *err, size_t errsz) {
    memset(g, 0, sizeof(*g));
    g->file_size = file_size;
    if (file_size < 24) {
        mmproj_set_err(err, errsz, "mmproj file too small (%llu bytes)", (unsigned long long)file_size);
        return -1;
    }

    size_t window = file_size < MMPROJ_HEADER_WINDOW ? (size_t)file_size : MMPROJ_HEADER_WINDOW;
    uint8_t *buf = (uint8_t *)malloc(window);
    if (!buf) {
        mmproj_set_err(err, errsz, "out of memory reading GGUF header");
        return -1;
    }
    size_t got = 0;
    while (got < window) {
        ssize_t r = pread(fd, buf + got, window - got, (off_t)got);
        if (r < 0) {
            if (errno == EINTR) continue;
            mmproj_set_err(err, errsz, "read GGUF header failed: %s", strerror(errno));
            free(buf);
            return -1;
        }
        if (r == 0) break;
        got += (size_t)r;
    }
    if (got < 24) {
        mmproj_set_err(err, errsz, "truncated GGUF header");
        free(buf);
        return -1;
    }
    g->buf = buf;
    g->buf_len = got;

    rd_cur c = { buf, buf + got };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (rd_u32(&c, &magic) != 0 || magic != 0x46554747u) {
        mmproj_set_err(err, errsz, "file is not a GGUF file");
        mp_gguf_free(g);
        return -1;
    }
    if (rd_u32(&c, &version) != 0 || version != 3) {
        mmproj_set_err(err, errsz, "unsupported GGUF version %u (expected 3)", version);
        mp_gguf_free(g);
        return -1;
    }
    if (rd_u64(&c, &n_tensors) != 0 || rd_u64(&c, &n_kv) != 0) {
        mmproj_set_err(err, errsz, "truncated GGUF header counts");
        mp_gguf_free(g);
        return -1;
    }
    if (n_kv > (uint64_t)(c.end - c.p) / 12u || n_kv > (uint64_t)INT_MAX) {
        mmproj_set_err(err, errsz, "invalid GGUF kv count %llu", (unsigned long long)n_kv);
        mp_gguf_free(g);
        return -1;
    }
    if (n_tensors > (uint64_t)(c.end - c.p) / 24u || n_tensors > (uint64_t)INT_MAX) {
        mmproj_set_err(err, errsz, "invalid GGUF tensor count %llu", (unsigned long long)n_tensors);
        mp_gguf_free(g);
        return -1;
    }

    g->n_kv = (int)n_kv;
    g->n_tensors = (int)n_tensors;
    if (n_kv > 0) {
        g->kv = (mp_kv *)calloc((size_t)n_kv, sizeof(*g->kv));
        if (!g->kv) {
            mmproj_set_err(err, errsz, "out of memory allocating GGUF kv table");
            mp_gguf_free(g);
            return -1;
        }
    }
    if (n_tensors > 0) {
        g->tensors = (mp_tensor *)calloc((size_t)n_tensors, sizeof(*g->tensors));
        if (!g->tensors) {
            mmproj_set_err(err, errsz, "out of memory allocating GGUF tensor table");
            mp_gguf_free(g);
            return -1;
        }
    }

    uint64_t alignment = 32;
    for (int i = 0; i < g->n_kv; i++) {
        mp_kv *kv = &g->kv[i];
        if (rd_str_alloc(&c, &kv->key) != 0 || rd_u32(&c, &kv->type) != 0) {
            mmproj_set_err(err, errsz, "truncated GGUF kv entry %d", i);
            mp_gguf_free(g);
            return -1;
        }
        if (kv->type == 8u) {
            kv->data = c.p;
            uint64_t len = 0;
            if (rd_u64(&c, &len) != 0 || len > (uint64_t)(c.end - c.p)) {
                mmproj_set_err(err, errsz, "truncated GGUF string kv '%s'", kv->key);
                mp_gguf_free(g);
                return -1;
            }
            c.p += (size_t)len;
        } else if (kv->type == 9u) {
            if (rd_u32(&c, &kv->el_type) != 0 || rd_u64(&c, &kv->n) != 0) {
                mmproj_set_err(err, errsz, "truncated GGUF array kv '%s'", kv->key);
                mp_gguf_free(g);
                return -1;
            }
            kv->data = c.p;
            if (kv->el_type == 8u) {
                for (uint64_t j = 0; j < kv->n; j++) {
                    uint64_t len = 0;
                    if (rd_u64(&c, &len) != 0 || len > (uint64_t)(c.end - c.p)) {
                        mmproj_set_err(err, errsz, "truncated GGUF string array kv '%s'", kv->key);
                        mp_gguf_free(g);
                        return -1;
                    }
                    c.p += (size_t)len;
                }
            } else {
                size_t es = mp_scalar_size(kv->el_type);
                if (es == 0 || kv->n > (uint64_t)(c.end - c.p) / es) {
                    mmproj_set_err(err, errsz, "invalid GGUF array kv '%s' (el_type=%u, n=%llu)",
                                   kv->key, kv->el_type, (unsigned long long)kv->n);
                    mp_gguf_free(g);
                    return -1;
                }
                c.p += es * (size_t)kv->n;
            }
        } else {
            size_t es = mp_scalar_size(kv->type);
            if (es == 0 || !rd_need(&c, es)) {
                mmproj_set_err(err, errsz, "invalid GGUF scalar kv '%s' (type=%u)", kv->key, kv->type);
                mp_gguf_free(g);
                return -1;
            }
            kv->data = c.p;
            c.p += es;
        }
        if (strcmp(kv->key, "general.alignment") == 0) {
            if (kv->type != 4u) {
                mmproj_set_err(err, errsz, "general.alignment is not u32");
                mp_gguf_free(g);
                return -1;
            }
            uint32_t a = 0;
            memcpy(&a, kv->data, 4);
            if (a == 0 || (a & (a - 1)) != 0) {
                mmproj_set_err(err, errsz, "general.alignment %u is not a power of two", a);
                mp_gguf_free(g);
                return -1;
            }
            alignment = a;
        }
    }

    for (int i = 0; i < g->n_tensors; i++) {
        mp_tensor *t = &g->tensors[i];
        uint32_t nd = 0;
        if (rd_str_alloc(&c, &t->name) != 0 || rd_u32(&c, &nd) != 0) {
            mmproj_set_err(err, errsz, "truncated GGUF tensor entry %d", i);
            mp_gguf_free(g);
            return -1;
        }
        if (nd < 1 || nd > 4) {
            mmproj_set_err(err, errsz, "tensor '%s' has unsupported rank %u", t->name, nd);
            mp_gguf_free(g);
            return -1;
        }
        t->n_dims = (int)nd;
        for (int d = 0; d < 4; d++) t->ne[d] = 1;
        for (int d = 0; d < t->n_dims; d++) {
            uint64_t ne = 0;
            if (rd_u64(&c, &ne) != 0 || ne == 0 || ne > (1ull << 40)) {
                mmproj_set_err(err, errsz, "tensor '%s' has invalid dim %d = %llu",
                               t->name, d, (unsigned long long)ne);
                mp_gguf_free(g);
                return -1;
            }
            t->ne[d] = (int64_t)ne;
        }
        if (rd_u32(&c, &t->type) != 0 || rd_u64(&c, &t->offset) != 0) {
            mmproj_set_err(err, errsz, "truncated GGUF tensor '%s' type/offset", t->name);
            mp_gguf_free(g);
            return -1;
        }
    }

    uint64_t hdr_bytes = (uint64_t)(c.p - g->buf);
    uint64_t rem = hdr_bytes % alignment;
    uint64_t data_base = hdr_bytes + (rem ? alignment - rem : 0);
    if (data_base > file_size) {
        mmproj_set_err(err, errsz, "GGUF data section offset %llu exceeds file size %llu",
                       (unsigned long long)data_base, (unsigned long long)file_size);
        mp_gguf_free(g);
        return -1;
    }

    for (int i = 0; i < g->n_tensors; i++) {
        mp_tensor *t = &g->tensors[i];
        size_t eb = mp_elem_bytes(t->type);
        if (eb == 0) {
            mmproj_set_err(err, errsz, "tensor '%s' has unsupported dtype %u (expected F32 or BF16)",
                           t->name, t->type);
            mp_gguf_free(g);
            return -1;
        }
        uint64_t elems = (uint64_t)t->ne[0];
        if (__builtin_mul_overflow(elems, (uint64_t)t->ne[1], &elems) ||
            __builtin_mul_overflow(elems, (uint64_t)t->ne[2], &elems) ||
            __builtin_mul_overflow(elems, (uint64_t)t->ne[3], &elems) ||
            __builtin_mul_overflow(elems, (uint64_t)eb, &elems)) {
            mmproj_set_err(err, errsz, "tensor '%s' byte size overflows", t->name);
            mp_gguf_free(g);
            return -1;
        }
        uint64_t abs_off = 0, end_off = 0;
        if (__builtin_add_overflow(data_base, t->offset, &abs_off) ||
            __builtin_add_overflow(abs_off, elems, &end_off) ||
            end_off > file_size) {
            mmproj_set_err(err, errsz, "tensor '%s' extends past end of file", t->name);
            mp_gguf_free(g);
            return -1;
        }
        t->offset = abs_off;
        t->bytes = (size_t)elems;
    }

    return 0;
}

static const mp_kv *mp_find_kv(const mp_gguf *g, const char *key) {
    for (int i = 0; i < g->n_kv; i++) {
        if (strcmp(g->kv[i].key, key) == 0) return &g->kv[i];
    }
    return NULL;
}

static const mp_tensor *mp_find_tensor(const mp_gguf *g, const char *name) {
    for (int i = 0; i < g->n_tensors; i++) {
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    }
    return NULL;
}

static char *mp_kv_strdup(const mp_gguf *g, const char *key) {
    const mp_kv *kv = mp_find_kv(g, key);
    if (!kv || kv->type != 8u) return NULL;
    uint64_t n = 0;
    memcpy(&n, kv->data, 8);
    char *s = (char *)malloc((size_t)n + 1);
    if (!s) return NULL;
    if (n > 0) memcpy(s, kv->data + 8, (size_t)n);
    s[n] = '\0';
    return s;
}

static int mp_kv_get_int(const mp_gguf *g, const char *key, int required, int dflt, int *out, char *err, size_t errsz) {
    const mp_kv *kv = mp_find_kv(g, key);
    if (!kv) {
        if (required) {
            mmproj_set_err(err, errsz, "missing required metadata key '%s'", key);
            return -1;
        }
        *out = dflt;
        return 0;
    }
    if (kv->type == 4u) {
        uint32_t v = 0;
        memcpy(&v, kv->data, 4);
        if (v > (uint32_t)INT_MAX) {
            mmproj_set_err(err, errsz, "metadata key '%s' exceeds INT_MAX", key);
            return -1;
        }
        *out = (int)v;
        return 0;
    }
    if (kv->type == 5u) {
        int32_t v = 0;
        memcpy(&v, kv->data, 4);
        *out = (int)v;
        return 0;
    }
    mmproj_set_err(err, errsz, "metadata key '%s' is not an integer (type=%u)", key, kv->type);
    return -1;
}

static int mp_kv_get_f32(const mp_gguf *g, const char *key, int required, float dflt, float *out, char *err, size_t errsz) {
    const mp_kv *kv = mp_find_kv(g, key);
    if (!kv) {
        if (required) {
            mmproj_set_err(err, errsz, "missing required metadata key '%s'", key);
            return -1;
        }
        *out = dflt;
        return 0;
    }
    if (kv->type != 6u) {
        mmproj_set_err(err, errsz, "metadata key '%s' is not float32 (type=%u)", key, kv->type);
        return -1;
    }
    float v = 0.0f;
    memcpy(&v, kv->data, 4);
    *out = v;
    return 0;
}

static int mp_kv_get_bool(const mp_gguf *g, const char *key, int dflt, int *out, char *err, size_t errsz) {
    const mp_kv *kv = mp_find_kv(g, key);
    if (!kv) {
        *out = dflt;
        return 0;
    }
    if (kv->type != 7u) {
        mmproj_set_err(err, errsz, "metadata key '%s' is not bool (type=%u)", key, kv->type);
        return -1;
    }
    *out = kv->data[0] ? 1 : 0;
    return 0;
}

static int mp_kv_get_f32_3(const mp_gguf *g, const char *key, const float dflt[3], float out[3], char *err, size_t errsz) {
    const mp_kv *kv = mp_find_kv(g, key);
    if (!kv) {
        out[0] = dflt[0];
        out[1] = dflt[1];
        out[2] = dflt[2];
        return 0;
    }
    if (kv->type != 9u || kv->el_type != 6u || kv->n != 3u) {
        mmproj_set_err(err, errsz, "metadata key '%s' must be float32[3]", key);
        return -1;
    }
    memcpy(out, kv->data, 12);
    return 0;
}

static int mp_push_owned_f32(mmproj *mp, float *ptr) {
    if (mp->n_owned_f32 == mp->cap_owned_f32) {
        size_t nc = mp->cap_owned_f32 ? mp->cap_owned_f32 * 2 : 64;
        float **np = (float **)realloc(mp->owned_f32, nc * sizeof(*np));
        if (!np) return -1;
        mp->owned_f32 = np;
        mp->cap_owned_f32 = nc;
    }
    mp->owned_f32[mp->n_owned_f32++] = ptr;
    return 0;
}

static int mp_bind_matrix(const mp_gguf *g, const uint8_t *base, const char *name,
                          int64_t ne0, int64_t ne1, mmproj_tensor_ref *out,
                          char *err, size_t errsz) {
    const mp_tensor *t = mp_find_tensor(g, name);
    if (!t) {
        mmproj_set_err(err, errsz, "missing required tensor '%s'", name);
        return -1;
    }
    if (t->n_dims != 2 || t->ne[0] != ne0 || t->ne[1] != ne1) {
        mmproj_set_err(err, errsz, "tensor '%s' has shape [%lld,%lld] (expected [%lld,%lld])",
                       name, (long long)t->ne[0], (long long)t->ne[1],
                       (long long)ne0, (long long)ne1);
        return -1;
    }
    out->data = base + t->offset;
    out->type = t->type;
    out->n_dims = t->n_dims;
    for (int d = 0; d < 4; d++) out->ne[d] = t->ne[d];
    out->bytes = t->bytes;
    return 0;
}

static int mp_bind_f32_vec(mmproj *mp, const mp_gguf *g, const uint8_t *base,
                           const char *name, int64_t ne0, const float **out,
                           char *err, size_t errsz) {
    const mp_tensor *t = mp_find_tensor(g, name);
    if (!t) {
        mmproj_set_err(err, errsz, "missing required tensor '%s'", name);
        return -1;
    }
    if (t->n_dims != 1 || t->ne[0] != ne0) {
        mmproj_set_err(err, errsz, "tensor '%s' has shape [%lld] (expected [%lld])",
                       name, (long long)t->ne[0], (long long)ne0);
        return -1;
    }
    if (t->type == MMPROJ_GGUF_F32) {
        *out = (const float *)(base + t->offset);
        return 0;
    }
    if (t->type == MMPROJ_GGUF_BF16) {
        float *f = (float *)malloc((size_t)ne0 * sizeof(float));
        if (!f) {
            mmproj_set_err(err, errsz, "out of memory converting '%s'", name);
            return -1;
        }
        const uint16_t *src = (const uint16_t *)(base + t->offset);
        for (int64_t i = 0; i < ne0; i++) f[i] = mmproj_bf16_to_f32(src[i]);
        if (mp_push_owned_f32(mp, f) != 0) {
            free(f);
            mmproj_set_err(err, errsz, "out of memory tracking '%s'", name);
            return -1;
        }
        *out = f;
        return 0;
    }
    mmproj_set_err(err, errsz, "tensor '%s' has unsupported dtype %u", name, t->type);
    return -1;
}

static float mp_read_val(const uint8_t *base, const mp_tensor *t, size_t idx) {
    if (t->type == MMPROJ_GGUF_F32) {
        float v = 0.0f;
        memcpy(&v, base + t->offset + idx * 4, 4);
        return v;
    }
    uint16_t b = 0;
    memcpy(&b, base + t->offset + idx * 2, 2);
    return mmproj_bf16_to_f32(b);
}

mmproj *mmproj_load(const char *path, const mmproj_opts *opts, char *err, size_t errsz) {
    if (!path || !path[0]) {
        mmproj_set_err(err, errsz, "mmproj path is empty");
        return NULL;
    }

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        mmproj_set_err(err, errsz, "cannot open mmproj '%s': %s", path, strerror(errno));
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        mmproj_set_err(err, errsz, "fstat mmproj '%s' failed: %s", path, strerror(errno));
        close(fd);
        return NULL;
    }
    if (st.st_size <= 0) {
        mmproj_set_err(err, errsz, "mmproj '%s' is empty", path);
        close(fd);
        return NULL;
    }

    mp_gguf g;
    if (mp_gguf_parse_fd(fd, (uint64_t)st.st_size, &g, err, errsz) != 0) {
        close(fd);
        return NULL;
    }

    mmproj *mp = (mmproj *)calloc(1, sizeof(*mp));
    if (!mp) {
        mmproj_set_err(err, errsz, "out of memory allocating mmproj");
        mp_gguf_free(&g);
        close(fd);
        return NULL;
    }

    mp->opts = opts ? *opts : mmproj_opts_default();
    if (mp->opts.max_pixels <= 0) mp->opts.max_pixels = MMPROJ_DEFAULT_MAX_PIXELS;
    if (mp->opts.min_pixels <= 0) mp->opts.min_pixels = MMPROJ_DEFAULT_MIN_PIXELS;
    if (mp->opts.min_pixels > mp->opts.max_pixels) {
        mmproj_set_err(err, errsz, "min_pixels (%lld) exceeds max_pixels (%lld)",
                       (long long)mp->opts.min_pixels, (long long)mp->opts.max_pixels);
        goto fail;
    }
    if (mp->opts.cache_dir && mp->opts.cache_dir[0]) {
        mp->cache_dir_copy = strdup(mp->opts.cache_dir);
        if (!mp->cache_dir_copy) {
            mmproj_set_err(err, errsz, "out of memory copying cache_dir");
            goto fail;
        }
        mp->opts.cache_dir = mp->cache_dir_copy;
    }

    {
        char *arch = mp_kv_strdup(&g, "general.architecture");
        if (arch && strcmp(arch, "clip") != 0) {
            mmproj_set_err(err, errsz, "unsupported mmproj architecture '%s' (expected 'clip')", arch);
            free(arch);
            goto fail;
        }
        free(arch);

        int has_vision = 1;
        if (mp_kv_get_bool(&g, "clip.has_vision_encoder", 1, &has_vision, err, errsz) != 0) goto fail;
        if (!has_vision) {
            mmproj_set_err(err, errsz, "mmproj has clip.has_vision_encoder = false");
            goto fail;
        }

        char *ptype = mp_kv_strdup(&g, "clip.projector_type");
        if (!ptype || strcmp(ptype, "qwen3vl_merger") != 0) {
            mmproj_set_err(err, errsz, "unsupported clip.projector_type '%s' (expected 'qwen3vl_merger')",
                           ptype ? ptype : "(missing)");
            free(ptype);
            goto fail;
        }
        free(ptype);
    }

    {
        const float dflt_ms[3] = {0.5f, 0.5f, 0.5f};
        mmproj_hparams *hp = &mp->hp;
        if (mp_kv_get_int(&g, "clip.vision.block_count", 1, 0, &hp->n_layer, err, errsz) != 0 ||
            mp_kv_get_int(&g, "clip.vision.embedding_length", 1, 0, &hp->n_embd, err, errsz) != 0 ||
            mp_kv_get_int(&g, "clip.vision.feed_forward_length", 1, 0, &hp->n_ff, err, errsz) != 0 ||
            mp_kv_get_int(&g, "clip.vision.attention.head_count", 1, 0, &hp->n_head, err, errsz) != 0 ||
            mp_kv_get_int(&g, "clip.vision.patch_size", 1, 0, &hp->patch_size, err, errsz) != 0 ||
            mp_kv_get_int(&g, "clip.vision.spatial_merge_size", 0, 2, &hp->merge_size, err, errsz) != 0 ||
            mp_kv_get_int(&g, "clip.vision.projection_dim", 1, 0, &hp->projection_dim, err, errsz) != 0 ||
            mp_kv_get_int(&g, "clip.vision.image_size", 0, 768, &hp->image_size, err, errsz) != 0 ||
            mp_kv_get_f32(&g, "clip.vision.attention.layer_norm_epsilon", 0, 1e-6f, &hp->eps, err, errsz) != 0 ||
            mp_kv_get_f32_3(&g, "clip.vision.image_mean", dflt_ms, hp->image_mean, err, errsz) != 0 ||
            mp_kv_get_f32_3(&g, "clip.vision.image_std", dflt_ms, hp->image_std, err, errsz) != 0) {
            goto fail;
        }
        hp->rope_theta = 10000.0f;

        if (hp->n_layer <= 0 || hp->n_embd <= 0 || hp->n_ff <= 0 || hp->n_head <= 0 ||
            hp->patch_size <= 0 || hp->projection_dim <= 0) {
            mmproj_set_err(err, errsz, "invalid non-positive vision hyperparameter");
            goto fail;
        }
        if (hp->merge_size != 2) {
            mmproj_set_err(err, errsz, "unsupported spatial_merge_size %d (expected 2)", hp->merge_size);
            goto fail;
        }
        if (hp->n_embd % hp->n_head != 0) {
            mmproj_set_err(err, errsz, "embedding_length %d not divisible by head_count %d",
                           hp->n_embd, hp->n_head);
            goto fail;
        }
        hp->d_head = hp->n_embd / hp->n_head;
        if (hp->d_head < 4 || (hp->d_head % 4) != 0) {
            mmproj_set_err(err, errsz, "head_dim %d must be a positive multiple of 4 for 2D Vision RoPE",
                           hp->d_head);
            goto fail;
        }
        for (int c = 0; c < 3; c++) {
            if (!(hp->image_std[c] > 0.0f) || !isfinite(hp->image_std[c]) || !isfinite(hp->image_mean[c])) {
                mmproj_set_err(err, errsz, "invalid image_mean/image_std for channel %d", c);
                goto fail;
            }
        }

        const mp_kv *ds = mp_find_kv(&g, "clip.vision.is_deepstack_layers");
        if (ds) {
            if (ds->type != 9u || ds->el_type != 7u) {
                mmproj_set_err(err, errsz, "clip.vision.is_deepstack_layers must be bool array");
                goto fail;
            }
            for (uint64_t i = 0; i < ds->n; i++) {
                if (ds->data[i]) {
                    mmproj_set_err(err, errsz, "deepstack vision layers are not supported");
                    goto fail;
                }
            }
        }
    }

    mp->mmap_size = (size_t)st.st_size;
    mp->mmap_base = mmap(NULL, mp->mmap_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mp->mmap_base == MAP_FAILED) {
        mp->mmap_base = NULL;
        mmproj_set_err(err, errsz, "mmap mmproj '%s' failed: %s", path, strerror(errno));
        goto fail;
    }
    close(fd);
    fd = -1;

    const uint8_t *base = (const uint8_t *)mp->mmap_base;
    const mmproj_hparams *hp = &mp->hp;

    /* Validate and pre-sum v.patch_embd.weight + v.patch_embd.weight.1 */
    {
        const mp_tensor *pw0 = mp_find_tensor(&g, "v.patch_embd.weight");
        const mp_tensor *pw1 = mp_find_tensor(&g, "v.patch_embd.weight.1");
        if (!pw0) {
            mmproj_set_err(err, errsz, "missing required tensor 'v.patch_embd.weight'");
            goto fail;
        }
        if (!pw1) {
            mmproj_set_err(err, errsz, "missing required tensor 'v.patch_embd.weight.1'");
            goto fail;
        }
        if (pw0->n_dims != 4 || pw0->ne[0] != hp->patch_size || pw0->ne[1] != hp->patch_size ||
            pw0->ne[2] != 3 || pw0->ne[3] != hp->n_embd) {
            mmproj_set_err(err, errsz,
                           "v.patch_embd.weight has shape [%lld,%lld,%lld,%lld] (expected [%d,%d,3,%d])",
                           (long long)pw0->ne[0], (long long)pw0->ne[1],
                           (long long)pw0->ne[2], (long long)pw0->ne[3],
                           hp->patch_size, hp->patch_size, hp->n_embd);
            goto fail;
        }
        if (pw1->n_dims != 4 || pw1->ne[0] != pw0->ne[0] || pw1->ne[1] != pw0->ne[1] ||
            pw1->ne[2] != pw0->ne[2] || pw1->ne[3] != pw0->ne[3]) {
            mmproj_set_err(err, errsz, "v.patch_embd.weight.1 shape does not match v.patch_embd.weight");
            goto fail;
        }
        size_t n_el = (size_t)hp->patch_size * (size_t)hp->patch_size * 3u * (size_t)hp->n_embd;
        mp->patch_embd_sum = (float *)malloc(n_el * sizeof(float));
        if (!mp->patch_embd_sum) {
            mmproj_set_err(err, errsz, "out of memory allocating patch_embd_sum");
            goto fail;
        }
        for (size_t i = 0; i < n_el; i++) {
            mp->patch_embd_sum[i] = mp_read_val(base, pw0, i) + mp_read_val(base, pw1, i);
        }
    }

    if (mp_bind_f32_vec(mp, &g, base, "v.patch_embd.bias", hp->n_embd, &mp->patch_embd_b, err, errsz) != 0) goto fail;

    /* Position embeddings: [D, side*side] */
    {
        const mp_tensor *pe = mp_find_tensor(&g, "v.position_embd.weight");
        if (!pe) {
            mmproj_set_err(err, errsz, "missing required tensor 'v.position_embd.weight'");
            goto fail;
        }
        if (pe->n_dims != 2 || pe->ne[0] != hp->n_embd || pe->ne[1] < 1) {
            mmproj_set_err(err, errsz, "v.position_embd.weight has shape [%lld,%lld] (expected [%d, N^2])",
                           (long long)pe->ne[0], (long long)pe->ne[1], hp->n_embd);
            goto fail;
        }
        int side = (int)llround(sqrt((double)pe->ne[1]));
        if (side <= 0 || (int64_t)side * side != pe->ne[1]) {
            mmproj_set_err(err, errsz, "v.position_embd.weight ne[1]=%lld is not a perfect square",
                           (long long)pe->ne[1]);
            goto fail;
        }
        mp->hp.n_pos_side = side;
        if (pe->type == MMPROJ_GGUF_F32) {
            mp->pos_embd = (const float *)(base + pe->offset);
        } else {
            size_t n_el = (size_t)pe->ne[0] * (size_t)pe->ne[1];
            float *f = (float *)malloc(n_el * sizeof(float));
            if (!f) {
                mmproj_set_err(err, errsz, "out of memory converting v.position_embd.weight");
                goto fail;
            }
            for (size_t i = 0; i < n_el; i++) f[i] = mp_read_val(base, pe, i);
            if (mp_push_owned_f32(mp, f) != 0) {
                free(f);
                mmproj_set_err(err, errsz, "out of memory tracking v.position_embd.weight");
                goto fail;
            }
            mp->pos_embd = f;
        }
    }

    if (mp_bind_f32_vec(mp, &g, base, "v.post_ln.weight", hp->n_embd, &mp->post_ln_w, err, errsz) != 0 ||
        mp_bind_f32_vec(mp, &g, base, "v.post_ln.bias",   hp->n_embd, &mp->post_ln_b, err, errsz) != 0) {
        goto fail;
    }

    {
        int64_t merged_d = (int64_t)hp->n_embd * hp->merge_size * hp->merge_size;
        if (mp_bind_matrix(&g, base, "mm.0.weight", merged_d, merged_d, &mp->mm0_w, err, errsz) != 0 ||
            mp_bind_f32_vec(mp, &g, base, "mm.0.bias", merged_d, &mp->mm0_b, err, errsz) != 0 ||
            mp_bind_matrix(&g, base, "mm.2.weight", merged_d, hp->projection_dim, &mp->mm2_w, err, errsz) != 0 ||
            mp_bind_f32_vec(mp, &g, base, "mm.2.bias", hp->projection_dim, &mp->mm2_b, err, errsz) != 0) {
            goto fail;
        }
    }

    mp->layers = (mmproj_layer *)calloc((size_t)hp->n_layer, sizeof(*mp->layers));
    if (!mp->layers) {
        mmproj_set_err(err, errsz, "out of memory allocating vision layers");
        goto fail;
    }
    for (int il = 0; il < hp->n_layer; il++) {
        mmproj_layer *l = &mp->layers[il];
        char name[96];
        snprintf(name, sizeof(name), "v.blk.%d.ln1.weight", il);
        if (mp_bind_f32_vec(mp, &g, base, name, hp->n_embd, &l->ln1_w, err, errsz) != 0) goto fail;
        snprintf(name, sizeof(name), "v.blk.%d.ln1.bias", il);
        if (mp_bind_f32_vec(mp, &g, base, name, hp->n_embd, &l->ln1_b, err, errsz) != 0) goto fail;
        snprintf(name, sizeof(name), "v.blk.%d.attn_qkv.weight", il);
        if (mp_bind_matrix(&g, base, name, hp->n_embd, (int64_t)hp->n_embd * 3, &l->qkv_w, err, errsz) != 0) goto fail;
        snprintf(name, sizeof(name), "v.blk.%d.attn_qkv.bias", il);
        if (mp_bind_f32_vec(mp, &g, base, name, (int64_t)hp->n_embd * 3, &l->qkv_b, err, errsz) != 0) goto fail;
        snprintf(name, sizeof(name), "v.blk.%d.attn_out.weight", il);
        if (mp_bind_matrix(&g, base, name, hp->n_embd, hp->n_embd, &l->o_w, err, errsz) != 0) goto fail;
        snprintf(name, sizeof(name), "v.blk.%d.attn_out.bias", il);
        if (mp_bind_f32_vec(mp, &g, base, name, hp->n_embd, &l->o_b, err, errsz) != 0) goto fail;
        snprintf(name, sizeof(name), "v.blk.%d.ln2.weight", il);
        if (mp_bind_f32_vec(mp, &g, base, name, hp->n_embd, &l->ln2_w, err, errsz) != 0) goto fail;
        snprintf(name, sizeof(name), "v.blk.%d.ln2.bias", il);
        if (mp_bind_f32_vec(mp, &g, base, name, hp->n_embd, &l->ln2_b, err, errsz) != 0) goto fail;
        snprintf(name, sizeof(name), "v.blk.%d.ffn_up.weight", il);
        if (mp_bind_matrix(&g, base, name, hp->n_embd, hp->n_ff, &l->ffn_up_w, err, errsz) != 0) goto fail;
        snprintf(name, sizeof(name), "v.blk.%d.ffn_up.bias", il);
        if (mp_bind_f32_vec(mp, &g, base, name, hp->n_ff, &l->ffn_up_b, err, errsz) != 0) goto fail;
        snprintf(name, sizeof(name), "v.blk.%d.ffn_down.weight", il);
        if (mp_bind_matrix(&g, base, name, hp->n_ff, hp->n_embd, &l->ffn_down_w, err, errsz) != 0) goto fail;
        snprintf(name, sizeof(name), "v.blk.%d.ffn_down.bias", il);
        if (mp_bind_f32_vec(mp, &g, base, name, hp->n_embd, &l->ffn_down_b, err, errsz) != 0) goto fail;
    }

    mp_gguf_free(&g);

    if (dl_sha256_file(path, mp->sha256_hex, NULL) != 0) {
        mmproj_set_err(err, errsz, "failed to compute SHA-256 of '%s'", path);
        mmproj_free(mp);
        return NULL;
    }

    int nt = mp->opts.n_threads;
    if (nt <= 0) {
        pool_topo topo;
        int cpus[POOL_MAX_CPUS];
        if (pool_discover_cpus(NULL, &topo) == 0 && topo.n_all > 0) {
            nt = pool_default_cpus(&topo, 0, 0, 8, cpus, POOL_MAX_CPUS);
        } else {
            long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
            nt = ncpu > 0 ? (int)(ncpu > 8 ? 8 : ncpu) : 1;
        }
    }
    if (nt < 1) nt = 1;
    mp->n_threads = nt;
    if (nt > 1) {
        mp->work_pool = pool_create(nt);
    }

    if (mp->opts.device == MMPROJ_DEV_CPU) {
        snprintf(mp->dev_name, sizeof(mp->dev_name), "cpu");
    } else {
        char nerr[256];
        mp->npu = mmproj_npu_create(mp->opts.cache_dir, nerr, sizeof(nerr));
        if (mp->npu) {
            snprintf(mp->dev_name, sizeof(mp->dev_name), "npu");
        } else if (mp->opts.device == MMPROJ_DEV_NPU) {
            mmproj_set_err(err, errsz, "NPU requested but unavailable: %s", nerr);
            mmproj_free(mp);
            return NULL;
        } else {
            fprintf(stderr, "[mmproj] NPU unavailable (%s); falling back to CPU\n", nerr);
            snprintf(mp->dev_name, sizeof(mp->dev_name), "cpu");
        }
    }
    return mp;

fail:
    mp_gguf_free(&g);
    if (fd >= 0) close(fd);
    mmproj_free(mp);
    return NULL;
}

void mmproj_set_log(mmproj *mp, FILE *out) {
    if (mp) mp->log_out = out;
}

void mmproj_free(mmproj *mp) {
    if (!mp) return;
    if (mp->npu) mmproj_npu_destroy(mp->npu);
    if (mp->work_pool) pool_destroy(mp->work_pool);
    free(mp->layers);
    free(mp->patch_embd_sum);
    if (mp->owned_f32) {
        for (size_t i = 0; i < mp->n_owned_f32; i++) free(mp->owned_f32[i]);
        free(mp->owned_f32);
    }
    if (mp->mmap_base && mp->mmap_size > 0) {
        munmap(mp->mmap_base, mp->mmap_size);
    }
    free(mp->cache_dir_copy);
    free(mp);
}

const char *mmproj_sha256_hex(const mmproj *mp) { return mp ? mp->sha256_hex : ""; }
int mmproj_n_embd(const mmproj *mp) { return mp ? mp->hp.projection_dim : 0; }
int mmproj_patch_size(const mmproj *mp) { return mp ? mp->hp.patch_size : 0; }
int mmproj_merge_size(const mmproj *mp) { return mp ? mp->hp.merge_size : 0; }
const char *mmproj_device_name(const mmproj *mp) { return mp ? mp->dev_name : ""; }

/* ---- Qwen3-VL smart_resize (exact match to mtmd-image.cpp:865-890) ---- */

int mmproj_smart_resize_raw(int in_w, int in_h, int factor,
                            int64_t min_pixels, int64_t max_pixels,
                            int *out_w, int *out_h) {
    if (in_w <= 0 || in_h <= 0 || factor <= 0 || !out_w || !out_h) return -1;
    const double h = (double)in_h;
    const double w = (double)in_w;
    const double f = (double)factor;
    int h_bar = (int)nearbyint(h / f) * factor;
    int w_bar = (int)nearbyint(w / f) * factor;
    const int64_t area = (int64_t)h_bar * (int64_t)w_bar;
    if (max_pixels > 0 && area > max_pixels) {
        const double beta = sqrt(h * w / (double)max_pixels);
        h_bar = (int)floor(h / beta / f) * factor;
        w_bar = (int)floor(w / beta / f) * factor;
    } else if (min_pixels > 0 && area < min_pixels) {
        const double beta = sqrt((double)min_pixels / (h * w));
        h_bar = (int)ceil(h * beta / f) * factor;
        w_bar = (int)ceil(w * beta / f) * factor;
    }
    *out_w = w_bar < factor ? factor : w_bar;
    *out_h = h_bar < factor ? factor : h_bar;
    return 0;
}

int mmproj_smart_resize(const mmproj *mp, int in_w, int in_h, int *out_w, int *out_h) {
    if (!mp) return -1;
    int factor = mp->hp.patch_size * mp->hp.merge_size;
    return mmproj_smart_resize_raw(in_w, in_h, factor,
                                   mp->opts.min_pixels, mp->opts.max_pixels,
                                   out_w, out_h);
}

/* ---- Pillow-compatible fixed-point bicubic resize (mtmd-image.cpp:210-495) ---- */

static double bicubic_weight(double x) {
    static const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

static uint8_t clip8(int val) {
    if (val < 0) return 0;
    if (val > 255) return 255;
    return (uint8_t)val;
}

static int precompute_bicubic(int in_size, int out_size,
                              int **bounds_out, int32_t **weights_out, int *ksize_out) {
    static const int precision = 22; /* 32 - 8 - 2 */
    double scale = (double)in_size / (double)out_size;
    double filterscale = scale < 1.0 ? 1.0 : scale;
    double support = 2.0 * filterscale;
    int ksize = (int)ceil(support) * 2 + 1;

    int *bounds = (int *)malloc((size_t)out_size * 2 * sizeof(int));
    int32_t *weights = (int32_t *)malloc((size_t)out_size * (size_t)ksize * sizeof(int32_t));
    double *pre = (double *)malloc((size_t)out_size * (size_t)ksize * sizeof(double));
    if (!bounds || !weights || !pre) {
        free(bounds);
        free(weights);
        free(pre);
        return -1;
    }

    for (int xx = 0; xx < out_size; xx++) {
        double center = ((double)xx + 0.5) * scale;
        double ss = 1.0 / filterscale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        int xcnt = xmax - xmin;

        double ww = 0.0;
        double *row = pre + (size_t)xx * (size_t)ksize;
        for (int x = 0; x < xcnt; x++) {
            double w = bicubic_weight(((double)(x + xmin) - center + 0.5) * ss);
            row[x] = w;
            ww += w;
        }
        if (ww != 0.0) {
            for (int x = 0; x < xcnt; x++) row[x] /= ww;
        }
        for (int x = xcnt; x < ksize; x++) row[x] = 0.0;

        bounds[xx * 2 + 0] = xmin;
        bounds[xx * 2 + 1] = xcnt;
    }

    double fxp_scale = ldexp(1.0, precision);
    size_t total = (size_t)out_size * (size_t)ksize;
    for (size_t i = 0; i < total; i++) {
        double rounded = pre[i] * fxp_scale + (pre[i] < 0.0 ? -0.5 : 0.5);
        weights[i] = (int32_t)rounded;
    }

    free(pre);
    *bounds_out = bounds;
    *weights_out = weights;
    *ksize_out = ksize;
    return 0;
}

int mmproj_resize_bicubic(const uint8_t *src, int src_w, int src_h,
                          uint8_t *dst, int dst_w, int dst_h,
                          char *err, size_t errsz) {
    static const int precision = 22;
    if (!src || !dst || src_w <= 0 || src_h <= 0 ||
        dst_w <= 0 || dst_h <= 0 || dst_w > MMPROJ_MAX_DIM || dst_h > MMPROJ_MAX_DIM) {
        mmproj_set_err(err, errsz, "invalid resize dimensions %dx%d -> %dx%d",
                       src_w, src_h, dst_w, dst_h);
        return -1;
    }
    if (src_w == dst_w && src_h == dst_h) {
        memcpy(dst, src, (size_t)src_w * (size_t)src_h * 3u);
        return 0;
    }

    int need_h = (dst_w != src_w);
    int need_v = (dst_h != src_h);
    int *bh = NULL, *bv = NULL;
    int32_t *wh = NULL, *wv = NULL;
    int kh = 0, kv = 0;
    uint8_t *tmp = NULL;
    int32_t *acc = NULL;
    int rc = -1;

    if (need_h && precompute_bicubic(src_w, dst_w, &bh, &wh, &kh) != 0) {
        mmproj_set_err(err, errsz, "out of memory precomputing horizontal bicubic weights");
        goto done;
    }
    if (need_v && precompute_bicubic(src_h, dst_h, &bv, &wv, &kv) != 0) {
        mmproj_set_err(err, errsz, "out of memory precomputing vertical bicubic weights");
        goto done;
    }

    const uint8_t *vsrc = src;
    if (need_h) {
        uint8_t *hout = need_v ? (uint8_t *)malloc((size_t)dst_w * (size_t)src_h * 3u) : dst;
        if (!hout) {
            mmproj_set_err(err, errsz, "out of memory in horizontal bicubic pass");
            goto done;
        }
        if (need_v) tmp = hout;
        for (int yy = 0; yy < src_h; yy++) {
            const uint8_t *srow = src + (size_t)yy * (size_t)src_w * 3u;
            uint8_t *drow = hout + (size_t)yy * (size_t)dst_w * 3u;
            for (int xx = 0; xx < dst_w; xx++) {
                int xmin = bh[xx * 2 + 0];
                int xcnt = bh[xx * 2 + 1];
                const int32_t *k = wh + (size_t)xx * (size_t)kh;
                const uint8_t *p = srow + (size_t)xmin * 3u;
                int32_t ss0 = 1 << (precision - 1);
                int32_t ss1 = 1 << (precision - 1);
                int32_t ss2 = 1 << (precision - 1);
                for (int x = 0; x < xcnt; x++) {
                    ss0 += (int32_t)p[0] * k[x];
                    ss1 += (int32_t)p[1] * k[x];
                    ss2 += (int32_t)p[2] * k[x];
                    p += 3;
                }
                drow[xx * 3 + 0] = clip8(ss0 >> precision);
                drow[xx * 3 + 1] = clip8(ss1 >> precision);
                drow[xx * 3 + 2] = clip8(ss2 >> precision);
            }
        }
        vsrc = hout;
    }

    if (need_v) {
        size_t row_elems = (size_t)dst_w * 3u;
        acc = (int32_t *)malloc(row_elems * sizeof(int32_t));
        if (!acc) {
            mmproj_set_err(err, errsz, "out of memory in vertical bicubic pass");
            goto done;
        }
        for (int yy = 0; yy < dst_h; yy++) {
            int ymin = bv[yy * 2 + 0];
            int ycnt = bv[yy * 2 + 1];
            const int32_t *k = wv + (size_t)yy * (size_t)kv;
            for (size_t i = 0; i < row_elems; i++) acc[i] = 1 << (precision - 1);
            for (int y = 0; y < ycnt; y++) {
                const uint8_t *srow = vsrc + (size_t)(ymin + y) * row_elems;
                int32_t w = k[y];
                for (size_t i = 0; i < row_elems; i++) acc[i] += (int32_t)srow[i] * w;
            }
            uint8_t *drow = dst + (size_t)yy * row_elems;
            for (size_t i = 0; i < row_elems; i++) drow[i] = clip8(acc[i] >> precision);
        }
    }

    rc = 0;

done:
    free(acc);
    free(tmp);
    free(bh);
    free(bv);
    free(wh);
    free(wv);
    return rc;
}

/* ---- 2D Vision RoPE matching ggml_mrope_cache_init(is_imrope=false, indep_sects=true) ---- */

void mmproj_build_rope_2d(int n_pos, int d_head, float freq_base,
                          const int *pos_y, const int *pos_x,
                          float *out_cos, float *out_sin) {
    const int n_dims = d_head / 2;
    const int half_dims = d_head / 4; /* sections = {d_head/4, d_head/4, d_head/4, d_head/4} */
    const float theta_scale = powf(freq_base, -2.0f / (float)n_dims);
    const int sec_w = half_dims * 2;
    const int sec_e = half_dims * 3;

    for (int p = 0; p < n_pos; p++) {
        float theta_t = (float)pos_y[p];
        float theta_h = (float)pos_x[p];
        float theta_w = (float)pos_y[p];
        float theta_e = (float)pos_x[p];
        float *c_row = out_cos + (size_t)p * (size_t)n_dims;
        float *s_row = out_sin + (size_t)p * (size_t)n_dims;

        for (int sector = 0; sector < n_dims; sector++) {
            if (sector == 0) {
                theta_t = (float)pos_y[p];
            } else if (sector == half_dims) {
                theta_h = (float)pos_x[p];
            } else if (sector == sec_w) {
                theta_w = (float)pos_y[p];
            } else if (sector == sec_e) {
                theta_e = (float)pos_x[p];
            }
            float theta = theta_t;
            if (sector >= half_dims && sector < sec_w) theta = theta_h;
            else if (sector >= sec_w && sector < sec_e) theta = theta_w;
            else if (sector >= sec_e) theta = theta_e;

            c_row[sector] = cosf(theta);
            s_row[sector] = sinf(theta);

            theta_t *= theta_scale;
            theta_h *= theta_scale;
            theta_w *= theta_scale;
            theta_e *= theta_scale;
        }
    }
}

void mmproj_rope_rotate_vec(const float *src, float *dst, int d_head,
                            const float *cos_row, const float *sin_row) {
    const int n_dims = d_head / 2;
    for (int ic = 0; ic < n_dims; ic++) {
        float c = cos_row[ic];
        float s = sin_row[ic];
        float x0 = src[ic];
        float x1 = src[ic + n_dims];
        dst[ic]          = x0 * c - x1 * s;
        dst[ic + n_dims] = x0 * s + x1 * c;
    }
}

/* ---- Magic-byte image detection and decoding (stb_image + runtime dlopen TIFF/WebP) ---- */

#define MMPROJ_DL_MAX_DIM    16384u
#define MMPROJ_DL_MAX_PIXELS 64000000ull

const char *mmproj_detect_image_mime(const void *bytes, size_t len) {
    if (!bytes || len == 0) return NULL;
    const uint8_t *b = (const uint8_t *)bytes;
    if (len >= 8 && b[0] == 0x89 && b[1] == 0x50 && b[2] == 0x4e && b[3] == 0x47 &&
        b[4] == 0x0d && b[5] == 0x0a && b[6] == 0x1a && b[7] == 0x0a)
        return "image/png";
    if (len >= 3 && b[0] == 0xff && b[1] == 0xd8 && b[2] == 0xff)
        return "image/jpeg";
    if (len >= 6 && (memcmp(b, "GIF87a", 6) == 0 || memcmp(b, "GIF89a", 6) == 0))
        return "image/gif";
    if (len >= 2 && b[0] == 'B' && b[1] == 'M')
        return "image/bmp";
    if (len >= 12 && memcmp(b, "RIFF", 4) == 0 && memcmp(b + 8, "WEBP", 4) == 0)
        return "image/webp";
    if (len >= 4 && ((b[0] == 'I' && b[1] == 'I' && b[2] == 0x2a && b[3] == 0x00) ||
                     (b[0] == 'M' && b[1] == 'M' && b[2] == 0x00 && b[3] == 0x2a) ||
                     (b[0] == 'I' && b[1] == 'I' && b[2] == 0x2b && b[3] == 0x00) ||
                     (b[0] == 'M' && b[1] == 'M' && b[2] == 0x00 && b[3] == 0x2b)))
        return "image/tiff";
    if (len >= 2 && b[0] == 'P' && (b[1] == '5' || b[1] == '6') &&
        (len == 2 || b[2] == ' ' || b[2] == '\t' || b[2] == '\r' || b[2] == '\n' || b[2] == '#'))
        return b[1] == '5' ? "image/x-portable-graymap" : "image/x-portable-pixmap";
    if (len >= 4 && memcmp(b, "8BPS", 4) == 0)
        return "image/vnd.adobe.photoshop";
    return NULL;
}

static int mmproj_dl_sym(void *handle, const char *name, void *out_fn) {
    void *sym = dlsym(handle, name);
    if (!sym) return -1;
    memcpy(out_fn, &sym, sizeof(sym));
    return 0;
}

static int mmproj_check_dl_dims(uint64_t w, uint64_t h, const char *fmt, char *err, size_t errsz) {
    if (w < 1 || h < 1 || w > MMPROJ_DL_MAX_DIM || h > MMPROJ_DL_MAX_DIM ||
        w * h > MMPROJ_DL_MAX_PIXELS) {
        mmproj_set_err(err, errsz, "%s image dimensions %llux%llu out of supported bounds (1..%u, max %llu pixels)",
                       fmt, (unsigned long long)w, (unsigned long long)h,
                       MMPROJ_DL_MAX_DIM, (unsigned long long)MMPROJ_DL_MAX_PIXELS);
        return -1;
    }
    return 0;
}

/* ---- Runtime dlopen libtiff decoder ---- */

#define MMPROJ_TIFFTAG_IMAGEWIDTH   256u
#define MMPROJ_TIFFTAG_IMAGELENGTH  257u
#define MMPROJ_ORIENTATION_TOPLEFT  1

typedef void *mm_thandle_t;
typedef uint64_t mm_toff_t;
typedef int64_t mm_tmsize_t;
typedef void (*mm_tiff_err_fn)(const char *, const char *, va_list);
typedef mm_tmsize_t (*mm_tiff_rw_fn)(mm_thandle_t, void *, mm_tmsize_t);
typedef mm_toff_t (*mm_tiff_seek_fn)(mm_thandle_t, mm_toff_t, int);
typedef int (*mm_tiff_close_fn)(mm_thandle_t);
typedef mm_toff_t (*mm_tiff_size_fn)(mm_thandle_t);
typedef int (*mm_tiff_map_fn)(mm_thandle_t, void **, mm_toff_t *);
typedef void (*mm_tiff_unmap_fn)(mm_thandle_t, void *, mm_toff_t);

typedef struct {
    const uint8_t *data;
    size_t len;
    size_t pos;
} mm_tiff_mem;

typedef struct {
    int tried;
    int ok;
    void *handle;
    void *(*client_open)(const char *, const char *, mm_thandle_t,
                         mm_tiff_rw_fn, mm_tiff_rw_fn, mm_tiff_seek_fn,
                         mm_tiff_close_fn, mm_tiff_size_fn,
                         mm_tiff_map_fn, mm_tiff_unmap_fn);
    void (*close_fn)(void *);
    int (*get_field)(void *, uint32_t, ...);
    int (*read_rgba_oriented)(void *, uint32_t, uint32_t, uint32_t *, int, int);
    mm_tiff_err_fn (*set_error_handler)(mm_tiff_err_fn);
    mm_tiff_err_fn (*set_warning_handler)(mm_tiff_err_fn);
} mm_tiff_api;

static pthread_mutex_t g_tiff_mu = PTHREAD_MUTEX_INITIALIZER;
static mm_tiff_api g_tiff_api;

static mm_tmsize_t mm_tiff_read(mm_thandle_t h, void *buf, mm_tmsize_t size) {
    mm_tiff_mem *m = (mm_tiff_mem *)h;
    if (!m || !buf || size < 0) return -1;
    if (m->pos >= m->len) return 0;
    size_t avail = m->len - m->pos;
    size_t want = (size_t)size;
    if (want > avail) want = avail;
    if (want > 0) memcpy(buf, m->data + m->pos, want);
    m->pos += want;
    return (mm_tmsize_t)want;
}

static mm_tmsize_t mm_tiff_write(mm_thandle_t h, void *buf, mm_tmsize_t size) {
    (void)h; (void)buf; (void)size;
    return -1;
}

static mm_toff_t mm_tiff_seek(mm_thandle_t h, mm_toff_t off, int whence) {
    mm_tiff_mem *m = (mm_tiff_mem *)h;
    if (!m) return (mm_toff_t)-1;
    uint64_t next = 0;
    if (whence == SEEK_SET) {
        next = off;
    } else if (whence == SEEK_CUR) {
        int64_t rel = (int64_t)off;
        if (rel >= 0) {
            if ((uint64_t)rel > UINT64_MAX - (uint64_t)m->pos) return (mm_toff_t)-1;
            next = (uint64_t)m->pos + (uint64_t)rel;
        } else {
            uint64_t back = (uint64_t)(-(rel + 1)) + 1u;
            if (back > (uint64_t)m->pos) return (mm_toff_t)-1;
            next = (uint64_t)m->pos - back;
        }
    } else if (whence == SEEK_END) {
        int64_t rel = (int64_t)off;
        if (rel >= 0) {
            if ((uint64_t)rel > UINT64_MAX - (uint64_t)m->len) return (mm_toff_t)-1;
            next = (uint64_t)m->len + (uint64_t)rel;
        } else {
            uint64_t back = (uint64_t)(-(rel + 1)) + 1u;
            if (back > (uint64_t)m->len) return (mm_toff_t)-1;
            next = (uint64_t)m->len - back;
        }
    } else {
        return (mm_toff_t)-1;
    }
    if (next > (uint64_t)m->len) return (mm_toff_t)-1;
    m->pos = (size_t)next;
    return (mm_toff_t)m->pos;
}

static int mm_tiff_close(mm_thandle_t h) {
    (void)h;
    return 0;
}

static mm_toff_t mm_tiff_size(mm_thandle_t h) {
    mm_tiff_mem *m = (mm_tiff_mem *)h;
    return m ? (mm_toff_t)m->len : 0;
}

static int mm_tiff_map(mm_thandle_t h, void **base, mm_toff_t *size) {
    (void)h; (void)base; (void)size;
    return 0;
}

static void mm_tiff_unmap(mm_thandle_t h, void *base, mm_toff_t size) {
    (void)h; (void)base; (void)size;
}

static int mm_tiff_load_locked(char *err, size_t errsz) {
    if (g_tiff_api.tried) {
        if (!g_tiff_api.ok) {
            mmproj_set_err(err, errsz, "TIFF decoding requires libtiff (libtiff.so.6 or libtiff.so.5), which is unavailable");
            return -1;
        }
        return 0;
    }
    g_tiff_api.tried = 1;
    void *h = dlopen("libtiff.so.6", RTLD_LAZY);
    if (!h) h = dlopen("libtiff.so.5", RTLD_LAZY);
    if (!h) {
        mmproj_set_err(err, errsz, "TIFF decoding requires libtiff (libtiff.so.6 or libtiff.so.5): %s", dlerror());
        return -1;
    }
    if (mmproj_dl_sym(h, "TIFFClientOpen", &g_tiff_api.client_open) != 0 ||
        mmproj_dl_sym(h, "TIFFClose", &g_tiff_api.close_fn) != 0 ||
        mmproj_dl_sym(h, "TIFFGetField", &g_tiff_api.get_field) != 0 ||
        mmproj_dl_sym(h, "TIFFReadRGBAImageOriented", &g_tiff_api.read_rgba_oriented) != 0 ||
        mmproj_dl_sym(h, "TIFFSetErrorHandler", &g_tiff_api.set_error_handler) != 0 ||
        mmproj_dl_sym(h, "TIFFSetWarningHandler", &g_tiff_api.set_warning_handler) != 0) {
        mmproj_set_err(err, errsz, "loaded libtiff is missing required symbols");
        dlclose(h);
        memset(&g_tiff_api, 0, sizeof(g_tiff_api));
        g_tiff_api.tried = 1;
        return -1;
    }
    g_tiff_api.handle = h;
    g_tiff_api.ok = 1;
    return 0;
}

static int mmproj_decode_tiff_mem(const void *bytes, size_t len,
                                  uint8_t **out_rgb, int *out_w, int *out_h,
                                  char *err, size_t errsz) {
    pthread_mutex_lock(&g_tiff_mu);
    if (mm_tiff_load_locked(err, errsz) != 0) {
        pthread_mutex_unlock(&g_tiff_mu);
        return -1;
    }

    mm_tiff_err_fn prev_err = g_tiff_api.set_error_handler(NULL);
    mm_tiff_err_fn prev_warn = g_tiff_api.set_warning_handler(NULL);

    mm_tiff_mem mem = { .data = (const uint8_t *)bytes, .len = len, .pos = 0 };
    void *tif = g_tiff_api.client_open("memory.tiff", "rm", &mem,
                                       mm_tiff_read, mm_tiff_write, mm_tiff_seek,
                                       mm_tiff_close, mm_tiff_size,
                                       mm_tiff_map, mm_tiff_unmap);
    if (!tif) {
        g_tiff_api.set_error_handler(prev_err);
        g_tiff_api.set_warning_handler(prev_warn);
        pthread_mutex_unlock(&g_tiff_mu);
        mmproj_set_err(err, errsz, "failed to decode TIFF image header");
        return -1;
    }

    uint32_t w = 0, h = 0;
    int got_w = g_tiff_api.get_field(tif, MMPROJ_TIFFTAG_IMAGEWIDTH, &w);
    int got_h = g_tiff_api.get_field(tif, MMPROJ_TIFFTAG_IMAGELENGTH, &h);
    if (!got_w || !got_h || mmproj_check_dl_dims(w, h, "TIFF", err, errsz) != 0) {
        if (!got_w || !got_h) mmproj_set_err(err, errsz, "TIFF image is missing width or height tag");
        g_tiff_api.close_fn(tif);
        g_tiff_api.set_error_handler(prev_err);
        g_tiff_api.set_warning_handler(prev_warn);
        pthread_mutex_unlock(&g_tiff_mu);
        return -1;
    }

    size_t npix = (size_t)w * (size_t)h;
    uint32_t *rgba = (uint32_t *)malloc(npix * sizeof(uint32_t));
    uint8_t *rgb = (uint8_t *)malloc(npix * 3u);
    if (!rgba || !rgb) {
        free(rgba);
        free(rgb);
        g_tiff_api.close_fn(tif);
        g_tiff_api.set_error_handler(prev_err);
        g_tiff_api.set_warning_handler(prev_warn);
        pthread_mutex_unlock(&g_tiff_mu);
        mmproj_set_err(err, errsz, "out of memory decoding %ux%u TIFF image", w, h);
        return -1;
    }

    int ok = g_tiff_api.read_rgba_oriented(tif, w, h, rgba, MMPROJ_ORIENTATION_TOPLEFT, 0);
    g_tiff_api.close_fn(tif);
    g_tiff_api.set_error_handler(prev_err);
    g_tiff_api.set_warning_handler(prev_warn);
    pthread_mutex_unlock(&g_tiff_mu);

    if (!ok) {
        free(rgba);
        free(rgb);
        mmproj_set_err(err, errsz, "failed to decode TIFF pixel data");
        return -1;
    }

    for (size_t i = 0; i < npix; i++) {
        uint32_t p = rgba[i];
        rgb[i * 3u + 0] = (uint8_t)(p & 0xffu);
        rgb[i * 3u + 1] = (uint8_t)((p >> 8) & 0xffu);
        rgb[i * 3u + 2] = (uint8_t)((p >> 16) & 0xffu);
    }
    free(rgba);
    *out_rgb = rgb;
    *out_w = (int)w;
    *out_h = (int)h;
    return 0;
}

/* ---- Runtime dlopen libwebp decoder ---- */

typedef struct {
    int tried;
    int ok;
    void *handle;
    int (*get_info)(const uint8_t *, size_t, int *, int *);
    uint8_t *(*decode_rgb)(const uint8_t *, size_t, int *, int *);
    void (*webp_free)(void *);
} mm_webp_api;

static pthread_mutex_t g_webp_mu = PTHREAD_MUTEX_INITIALIZER;
static mm_webp_api g_webp_api;

static int mm_webp_load(char *err, size_t errsz) {
    pthread_mutex_lock(&g_webp_mu);
    if (g_webp_api.tried) {
        int ok = g_webp_api.ok;
        pthread_mutex_unlock(&g_webp_mu);
        if (!ok) {
            mmproj_set_err(err, errsz, "WebP decoding requires libwebp (libwebp.so.7 or libwebp.so.6), which is unavailable");
            return -1;
        }
        return 0;
    }
    g_webp_api.tried = 1;
    void *h = dlopen("libwebp.so.7", RTLD_LAZY);
    if (!h) h = dlopen("libwebp.so.6", RTLD_LAZY);
    if (!h) {
        mmproj_set_err(err, errsz, "WebP decoding requires libwebp (libwebp.so.7 or libwebp.so.6): %s", dlerror());
        pthread_mutex_unlock(&g_webp_mu);
        return -1;
    }
    if (mmproj_dl_sym(h, "WebPGetInfo", &g_webp_api.get_info) != 0 ||
        mmproj_dl_sym(h, "WebPDecodeRGB", &g_webp_api.decode_rgb) != 0 ||
        mmproj_dl_sym(h, "WebPFree", &g_webp_api.webp_free) != 0) {
        mmproj_set_err(err, errsz, "loaded libwebp is missing required symbols");
        dlclose(h);
        memset(&g_webp_api, 0, sizeof(g_webp_api));
        g_webp_api.tried = 1;
        pthread_mutex_unlock(&g_webp_mu);
        return -1;
    }
    g_webp_api.handle = h;
    g_webp_api.ok = 1;
    pthread_mutex_unlock(&g_webp_mu);
    return 0;
}

static int mmproj_decode_webp_mem(const void *bytes, size_t len,
                                  uint8_t **out_rgb, int *out_w, int *out_h,
                                  char *err, size_t errsz) {
    if (mm_webp_load(err, errsz) != 0) return -1;

    int w = 0, h = 0;
    if (!g_webp_api.get_info((const uint8_t *)bytes, len, &w, &h)) {
        mmproj_set_err(err, errsz, "failed to parse WebP image header");
        return -1;
    }
    if (w <= 0 || h <= 0 || mmproj_check_dl_dims((uint64_t)w, (uint64_t)h, "WebP", err, errsz) != 0) {
        if (w <= 0 || h <= 0) mmproj_set_err(err, errsz, "invalid WebP dimensions %dx%d", w, h);
        return -1;
    }

    int dw = 0, dh = 0;
    uint8_t *decoded = g_webp_api.decode_rgb((const uint8_t *)bytes, len, &dw, &dh);
    if (!decoded) {
        mmproj_set_err(err, errsz, "failed to decode WebP image data");
        return -1;
    }
    if (dw <= 0 || dh <= 0 || mmproj_check_dl_dims((uint64_t)dw, (uint64_t)dh, "WebP", err, errsz) != 0) {
        if (dw <= 0 || dh <= 0) mmproj_set_err(err, errsz, "invalid decoded WebP dimensions %dx%d", dw, dh);
        g_webp_api.webp_free(decoded);
        return -1;
    }

    size_t nbytes = (size_t)dw * (size_t)dh * 3u;
    uint8_t *rgb = (uint8_t *)malloc(nbytes);
    if (!rgb) {
        g_webp_api.webp_free(decoded);
        mmproj_set_err(err, errsz, "out of memory decoding %dx%d WebP image", dw, dh);
        return -1;
    }
    memcpy(rgb, decoded, nbytes);
    g_webp_api.webp_free(decoded);
    *out_rgb = rgb;
    *out_w = dw;
    *out_h = dh;
    return 0;
}

int mmproj_decode_image_mem(const void *bytes, size_t len,
                            uint8_t **out_rgb, int *out_w, int *out_h,
                            char *err, size_t errsz) {
    if (!bytes || len == 0 || !out_rgb || !out_w || !out_h) {
        mmproj_set_err(err, errsz, "invalid image decode arguments");
        return -1;
    }
    *out_rgb = NULL;
    *out_w = 0;
    *out_h = 0;
    const char *mime = mmproj_detect_image_mime(bytes, len);
    if (mime && strcmp(mime, "image/tiff") == 0) {
        return mmproj_decode_tiff_mem(bytes, len, out_rgb, out_w, out_h, err, errsz);
    }
    if (mime && strcmp(mime, "image/webp") == 0) {
        return mmproj_decode_webp_mem(bytes, len, out_rgb, out_w, out_h, err, errsz);
    }
    if (len > (size_t)INT_MAX) {
        mmproj_set_err(err, errsz, "encoded image size %zu exceeds INT_MAX", len);
        return -1;
    }
    int w = 0, h = 0, comp = 0;
    unsigned char *rgb = stbi_load_from_memory((const unsigned char *)bytes, (int)len, &w, &h, &comp, 3);
    if (!rgb || w <= 0 || h <= 0) {
        if (rgb) stbi_image_free(rgb);
        const char *reason = stbi_failure_reason();
        mmproj_set_err(err, errsz, "failed to decode image: %s", reason ? reason : "unknown error");
        return -1;
    }
    if (w > MMPROJ_MAX_DIM || h > MMPROJ_MAX_DIM ||
        (uint64_t)w > UINT64_MAX / (uint64_t)h ||
        (uint64_t)w * (uint64_t)h > UINT64_MAX / 3u) {
        stbi_image_free(rgb);
        mmproj_set_err(err, errsz, "decoded image %dx%d exceeds max dimension %d", w, h, MMPROJ_MAX_DIM);
        return -1;
    }
    *out_rgb = rgb;
    *out_w = w;
    *out_h = h;
    return 0;
}

int mmproj_decode_image_file(const char *path,
                             uint8_t **out_rgb, int *out_w, int *out_h,
                             char *err, size_t errsz) {
    if (!path || !path[0]) {
        mmproj_set_err(err, errsz, "image path is empty");
        return -1;
    }
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        mmproj_set_err(err, errsz, "cannot open image '%s': %s", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        mmproj_set_err(err, errsz, "invalid image file '%s'", path);
        close(fd);
        return -1;
    }
    size_t len = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(len);
    if (!buf) {
        mmproj_set_err(err, errsz, "out of memory reading image '%s'", path);
        close(fd);
        return -1;
    }
    size_t got = 0;
    while (got < len) {
        ssize_t r = read(fd, buf + got, len - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            mmproj_set_err(err, errsz, "read image '%s' failed: %s", path, strerror(errno));
            free(buf);
            close(fd);
            return -1;
        }
        if (r == 0) break;
        got += (size_t)r;
    }
    close(fd);
    int rc = mmproj_decode_image_mem(buf, got, out_rgb, out_w, out_h, err, errsz);
    free(buf);
    return rc;
}

/* ---- Preprocessing: smart_resize -> bicubic -> normalize -> patch_embd -> pos_embd -> RoPE ---- */

void mmproj_preproc_free(mmproj_preproc *pp) {
    if (!pp) return;
    free(pp->patch_inp);
    free(pp->rope_cos);
    free(pp->rope_sin);
    free(pp->pos_y);
    free(pp->pos_x);
    memset(pp, 0, sizeof(*pp));
}

int mmproj_preprocess_rgb(const mmproj *mp, const uint8_t *rgb, int w, int h,
                          mmproj_preproc *pp, char *err, size_t errsz) {
    memset(pp, 0, sizeof(*pp));
    if (!mp || !rgb || w <= 0 || h <= 0) {
        mmproj_set_err(err, errsz, "invalid rgb image arguments");
        return -1;
    }

    const mmproj_hparams *hp = &mp->hp;
    const int P = hp->patch_size;
    const int M = hp->merge_size;
    const int D = hp->n_embd;
    const int n_dims = hp->d_head / 2;

    int rw = 0, rh = 0;
    if (mmproj_smart_resize(mp, w, h, &rw, &rh) != 0) {
        mmproj_set_err(err, errsz, "smart_resize failed for %dx%d", w, h);
        return -1;
    }

    const int patch_w = rw / P;
    const int patch_h = rh / P;
    const int grid_w = patch_w / M;
    const int grid_h = patch_h / M;
    const int n_pos = patch_w * patch_h;

    uint8_t *resized = (uint8_t *)malloc((size_t)rw * (size_t)rh * 3u);
    float *norm_img = (float *)malloc((size_t)rw * (size_t)rh * 3u * sizeof(float));
    float *patch_vec = (float *)malloc((size_t)3u * (size_t)P * (size_t)P * sizeof(float));
    pp->patch_inp = (float *)malloc((size_t)n_pos * (size_t)D * sizeof(float));
    pp->rope_cos  = (float *)malloc((size_t)n_pos * (size_t)n_dims * sizeof(float));
    pp->rope_sin  = (float *)malloc((size_t)n_pos * (size_t)n_dims * sizeof(float));
    pp->pos_y     = (int *)malloc((size_t)n_pos * sizeof(int));
    pp->pos_x     = (int *)malloc((size_t)n_pos * sizeof(int));
    if (!resized || !norm_img || !patch_vec || !pp->patch_inp ||
        !pp->rope_cos || !pp->rope_sin || !pp->pos_y || !pp->pos_x) {
        mmproj_set_err(err, errsz, "out of memory during image preprocessing");
        free(resized);
        free(norm_img);
        free(patch_vec);
        mmproj_preproc_free(pp);
        return -1;
    }

    if (mmproj_resize_bicubic(rgb, w, h, resized, rw, rh, err, errsz) != 0) {
        free(resized);
        free(norm_img);
        free(patch_vec);
        mmproj_preproc_free(pp);
        return -1;
    }

    /* Convert u8 HWC -> CHW float normalized by (x/255 - mean) / std */
    const size_t plane = (size_t)rw * (size_t)rh;
    const float inv255 = 1.0f / 255.0f;
    for (int c = 0; c < 3; c++) {
        const float mean = hp->image_mean[c];
        const float inv_std = 1.0f / hp->image_std[c];
        float *dst = norm_img + (size_t)c * plane;
        for (size_t i = 0; i < plane; i++) {
            dst[i] = ((float)resized[i * 3u + (size_t)c] * inv255 - mean) * inv_std;
        }
    }
    free(resized);

    /* Extract patches in exact 2x2 block order (ty, tx, dy, dx), apply conv2d (pre-summed) + bias + bilinear align_corners pos_embd */
    const int side = hp->n_pos_side;
    const float sf_x = (patch_w > 1 && side > 1) ? (float)(patch_w - 1) / (float)(side - 1) : (float)patch_w / (float)side;
    const float sf_y = (patch_h > 1 && side > 1) ? (float)(patch_h - 1) / (float)(side - 1) : (float)patch_h / (float)side;
    const int klen = 3 * P * P;

    int idx = 0;
    for (int ty = 0; ty < grid_h; ty++) {
        for (int tx = 0; tx < grid_w; tx++) {
            for (int dy = 0; dy < M; dy++) {
                for (int dx = 0; dx < M; dx++) {
                    const int py = ty * M + dy;
                    const int px = tx * M + dx;
                    pp->pos_y[idx] = py;
                    pp->pos_x[idx] = px;

                    /* Pack patch pixels in ggml conv2d weight order: kw (inner), kh, c (outer) */
                    for (int c = 0; c < 3; c++) {
                        const float *ch_plane = norm_img + (size_t)c * plane;
                        for (int ky = 0; ky < P; ky++) {
                            const float *srow = ch_plane + (size_t)(py * P + ky) * (size_t)rw + (size_t)(px * P);
                            float *drow = patch_vec + ((size_t)c * (size_t)P + (size_t)ky) * (size_t)P;
                            memcpy(drow, srow, (size_t)P * sizeof(float));
                        }
                    }

                    /* Bilinear align_corners coords into [side, side] */
                    int64_t x0, x1, y0, y1;
                    float wx, wy;
                    const int exact_pos = (patch_w == side && patch_h == side);
                    if (exact_pos) {
                        x0 = x1 = px;
                        y0 = y1 = py;
                        wx = 0.0f;
                        wy = 0.0f;
                    } else {
                        const float fy = (float)py / sf_y;
                        y0 = (int64_t)floorf(fy);
                        y1 = y0 + 1;
                        if (y0 < 0) y0 = 0;
                        if (y0 > side - 1) y0 = side - 1;
                        if (y1 < 0) y1 = 0;
                        if (y1 > side - 1) y1 = side - 1;
                        wy = fy - (float)y0;
                        if (wy < 0.0f) wy = 0.0f;
                        if (wy > 1.0f) wy = 1.0f;

                        const float fx = (float)px / sf_x;
                        x0 = (int64_t)floorf(fx);
                        x1 = x0 + 1;
                        if (x0 < 0) x0 = 0;
                        if (x0 > side - 1) x0 = side - 1;
                        if (x1 < 0) x1 = 0;
                        if (x1 > side - 1) x1 = side - 1;
                        wx = fx - (float)x0;
                        if (wx < 0.0f) wx = 0.0f;
                        if (wx > 1.0f) wx = 1.0f;
                    }

                    const float *pe_a = mp->pos_embd + (size_t)(y0 * side + x0) * (size_t)D;
                    const float *pe_b = mp->pos_embd + (size_t)(y0 * side + x1) * (size_t)D;
                    const float *pe_c = mp->pos_embd + (size_t)(y1 * side + x0) * (size_t)D;
                    const float *pe_d = mp->pos_embd + (size_t)(y1 * side + x1) * (size_t)D;
                    const float wa = (1.0f - wx) * (1.0f - wy);
                    const float wb = wx * (1.0f - wy);
                    const float wc = (1.0f - wx) * wy;
                    const float wd = wx * wy;

                    float *out_row = pp->patch_inp + (size_t)idx * (size_t)D;
                    for (int d = 0; d < D; d++) {
                        const float *w_row = mp->patch_embd_sum + (size_t)d * (size_t)klen;
                        float acc = mp->patch_embd_b[d];
                        for (int k = 0; k < klen; k++) acc += w_row[k] * patch_vec[k];
                        float pe = exact_pos ? pe_a[d]
                                             : (pe_a[d] * wa + pe_b[d] * wb + pe_c[d] * wc + pe_d[d] * wd);
                        out_row[d] = acc + pe;
                    }
                    idx++;
                }
            }
        }
    }

    free(norm_img);
    free(patch_vec);

    mmproj_build_rope_2d(n_pos, hp->d_head, hp->rope_theta,
                         pp->pos_y, pp->pos_x, pp->rope_cos, pp->rope_sin);

    pp->patch_h = patch_h;
    pp->patch_w = patch_w;
    pp->grid_h = grid_h;
    pp->grid_w = grid_w;
    pp->n_pos = n_pos;
    return 0;
}

/* ---- Page-aligned mmap embedding buffer ---- */

int mmproj_emb_alloc_mmap(mmproj_img_emb *out, int n_tokens, int n_embd,
                          char *err, size_t errsz) {
    if (!out || n_tokens <= 0 || n_embd <= 0) {
        mmproj_set_err(err, errsz, "invalid embedding buffer dimensions %dx%d", n_tokens, n_embd);
        return -1;
    }
    long ps = sysconf(_SC_PAGESIZE);
    size_t page_sz = (ps > 0) ? (size_t)ps : 4096u;
    size_t raw = (size_t)n_tokens * (size_t)n_embd * sizeof(float);
    size_t rem = raw % page_sz;
    size_t map_bytes = raw + (rem ? page_sz - rem : 0);

    void *p = mmap(NULL, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        mmproj_set_err(err, errsz, "mmap %zu bytes for image embeddings failed: %s",
                       map_bytes, strerror(errno));
        return -1;
    }
    out->data = (float *)p;
    out->mmap_bytes = map_bytes;
    out->is_mmap = 1;
    out->n_tokens = n_tokens;
    out->n_embd = n_embd;
    return 0;
}

void mmproj_img_emb_free(mmproj_img_emb *e) {
    if (!e) return;
    if (e->data) {
        if (e->is_mmap && e->mmap_bytes > 0) {
            munmap(e->data, e->mmap_bytes);
        } else {
            free(e->data);
        }
    }
    memset(e, 0, sizeof(*e));
}

/* ---- Top-level encode entry points ---- */

int mmproj_encode_rgb(mmproj *mp, const uint8_t *rgb, int w, int h,
                      mmproj_img_emb *out, char *err, size_t errsz) {
    if (!out) {
        mmproj_set_err(err, errsz, "output mmproj_img_emb is NULL");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (!mp || !rgb || w <= 0 || h <= 0) {
        mmproj_set_err(err, errsz, "invalid mmproj_encode_rgb arguments");
        return -1;
    }

    double t0 = now_sec();
    mmproj_preproc pp;
    if (mmproj_preprocess_rgb(mp, rgb, w, h, &pp, err, errsz) != 0) {
        return -1;
    }
    double t1 = now_sec();

    int rc = 0;
    if (mp->npu) {
        char nerr[512];
        rc = mmproj_npu_encode(mp, &pp, out, nerr, sizeof(nerr));
        if (rc != 0) {
            if (mp->opts.device == MMPROJ_DEV_AUTO) {
                fprintf(stderr, "[mmproj] NPU encode failed (%s); falling back to CPU\n", nerr);
                rc = mmproj_encode_cpu(mp, &pp, out, err, errsz);
            } else {
                mmproj_set_err(err, errsz, "%s", nerr);
            }
        }
    } else {
        rc = mmproj_encode_cpu(mp, &pp, out, err, errsz);
    }
    out->preproc_ms = (t1 - t0) * 1000.0;
    mmproj_preproc_free(&pp);
    return rc;
}

int mmproj_encode_bytes(mmproj *mp, const void *bytes, size_t len,
                        mmproj_img_emb *out, char *err, size_t errsz) {
    if (out) memset(out, 0, sizeof(*out));
    uint8_t *rgb = NULL;
    int w = 0, h = 0;
    if (mmproj_decode_image_mem(bytes, len, &rgb, &w, &h, err, errsz) != 0) {
        return -1;
    }
    int rc = mmproj_encode_rgb(mp, rgb, w, h, out, err, errsz);
    free(rgb);
    return rc;
}

int mmproj_encode_file(mmproj *mp, const char *path,
                       mmproj_img_emb *out, char *err, size_t errsz) {
    if (out) memset(out, 0, sizeof(*out));
    uint8_t *rgb = NULL;
    int w = 0, h = 0;
    if (mmproj_decode_image_file(path, &rgb, &w, &h, err, errsz) != 0) {
        return -1;
    }
    int rc = mmproj_encode_rgb(mp, rgb, w, h, out, err, errsz);
    free(rgb);
    return rc;
}
