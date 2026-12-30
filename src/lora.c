#define _GNU_SOURCE
#include "lora.h"
#include "util.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// ---- Self-contained SHA-256 (FIPS 180-4) ----

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} sha256_ctx;

static const uint32_t sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

static uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

static void sha256_transform(sha256_ctx *c, const uint8_t block[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; i++) {
        m[i] = ((uint32_t)block[i * 4] << 24) | ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) | (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        const uint32_t s0 = rotr32(m[i - 15], 7) ^ rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        const uint32_t s1 = rotr32(m[i - 2], 17) ^ rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    uint32_t a = c->state[0], b = c->state[1], cc = c->state[2], d = c->state[3];
    uint32_t e = c->state[4], f = c->state[5], g = c->state[6], h = c->state[7];
    for (int i = 0; i < 64; i++) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + s1 + ch + sha256_k[i] + m[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        const uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = cc; cc = b; b = a; a = t1 + t2;
    }
    c->state[0] += a; c->state[1] += b; c->state[2] += cc; c->state[3] += d;
    c->state[4] += e; c->state[5] += f; c->state[6] += g; c->state[7] += h;
}

static void sha256_init(sha256_ctx *c) {
    c->datalen = 0;
    c->bitlen = 0;
    c->state[0] = 0x6a09e667u; c->state[1] = 0xbb67ae85u; c->state[2] = 0x3c6ef372u; c->state[3] = 0xa54ff53au;
    c->state[4] = 0x510e527fu; c->state[5] = 0x9b05688cu; c->state[6] = 0x1f83d9abu; c->state[7] = 0x5be0cd19u;
}

static void sha256_update(sha256_ctx *c, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        c->data[c->datalen++] = data[i];
        if (c->datalen == 64) {
            sha256_transform(c, c->data);
            c->bitlen += 512;
            c->datalen = 0;
        }
    }
}

static void sha256_final(sha256_ctx *c, uint8_t out[32]) {
    size_t i = c->datalen;
    c->data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) c->data[i++] = 0;
        sha256_transform(c, c->data);
        i = 0;
    }
    while (i < 56) c->data[i++] = 0;
    const uint64_t total_bits = c->bitlen + (uint64_t)c->datalen * 8;
    for (int j = 0; j < 8; j++) c->data[63 - j] = (uint8_t)(total_bits >> (j * 8));
    sha256_transform(c, c->data);
    for (int j = 0; j < 8; j++) {
        out[j * 4] = (uint8_t)(c->state[j] >> 24);
        out[j * 4 + 1] = (uint8_t)(c->state[j] >> 16);
        out[j * 4 + 2] = (uint8_t)(c->state[j] >> 8);
        out[j * 4 + 3] = (uint8_t)(c->state[j]);
    }
}

void lora_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
    sha256_ctx c;
    sha256_init(&c);
    sha256_update(&c, data, len);
    sha256_final(&c, out);
}

static void hex_encode(const uint8_t in[32], char out[65]) {
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out[i * 2] = hex[(in[i] >> 4) & 0xf];
        out[i * 2 + 1] = hex[in[i] & 0xf];
    }
    out[64] = '\0';
}

// ---- Exact F16 / BF16 -> F32 conversion ----

static float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ffu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static float bf16_bits_to_f32(uint16_t b) {
    const uint32_t bits = (uint32_t)b << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// ---- Spec parsing ----

static int parse_scale_str(const char *s, float *out) {
    if (!s || !*s) return -1;
    if (isspace((unsigned char)s[0])) return -1;
    errno = 0;
    char *end = NULL;
    const double v = strtod(s, &end);
    if (errno == ERANGE || end == s || *end != '\0' || !isfinite(v)) return -1;
    const float fv = (float)v;
    if (!isfinite(fv)) return -1;
    *out = fv == 0.0f ? 0.0f : fv; // normalize -0.0f -> +0.0f
    return 0;
}

int lora_parse_spec(const char *arg, lora_spec *out, char *err, size_t errsz) {
    out->path = NULL;
    out->scale = 1.0f;
    if (!arg || !*arg) {
        snprintf(err, errsz, "empty LoRA path");
        return -1;
    }
    // If the entire argument exists on disk as written, keep colons as part of the path.
    if (access(arg, F_OK) == 0) {
        out->path = xstrdup(arg);
        out->scale = 1.0f;
        return 0;
    }
    const char *colon = strrchr(arg, ':');
    if (!colon) {
        out->path = xstrdup(arg);
        out->scale = 1.0f;
        return 0;
    }
    if (colon == arg) {
        snprintf(err, errsz, "empty LoRA path in '%s'", arg);
        return -1;
    }
    float scale = 1.0f;
    if (parse_scale_str(colon + 1, &scale) != 0) {
        snprintf(err, errsz, "invalid LoRA scale in '%s' (expected finite number after ':')", arg);
        return -1;
    }
    const size_t plen = (size_t)(colon - arg);
    out->path = xmalloc(plen + 1);
    memcpy(out->path, arg, plen);
    out->path[plen] = '\0';
    out->scale = scale;
    return 0;
}

void lora_free_specs(lora_spec *specs, int n_specs) {
    if (!specs) return;
    for (int i = 0; i < n_specs; i++) free(specs[i].path);
    free(specs);
}

int lora_parse_config_list(const char *value, lora_spec **out, int *n_out, char *err, size_t errsz) {
    *out = NULL;
    *n_out = 0;
    if (!value) return 0;
    lora_spec *list = NULL;
    int n = 0, cap = 0;
    const char *p = value;
    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        const char *start = p;
        while (*p && *p != ',') p++;
        const char *end = p;
        while (end > start && isspace((unsigned char)end[-1])) end--;
        if (*p == ',') p++;
        if (end == start) continue;
        const size_t len = (size_t)(end - start);
        char *item = xmalloc(len + 1);
        memcpy(item, start, len);
        item[len] = '\0';
        lora_spec sp = {0};
        if (lora_parse_spec(item, &sp, err, errsz) != 0) {
            free(item);
            lora_free_specs(list, n);
            return -1;
        }
        free(item);
        if (n == cap) {
            cap = cap ? cap * 2 : 4;
            lora_spec *nl = realloc(list, (size_t)cap * sizeof *nl);
            if (!nl) die("out of memory");
            list = nl;
        }
        list[n++] = sp;
    }
    *out = list;
    *n_out = n;
    return 0;
}

// ---- Target name allow-list (generic GGUF tensor names only) ----

int lora_target_supported(const char *name) {
    if (!name) return 0;
    if (strcmp(name, "output.weight") == 0) return 1;
    if (strncmp(name, "blk.", 4) != 0) return 0;
    const char *p = name + 4;
    if (!isdigit((unsigned char)*p)) return 0;
    while (isdigit((unsigned char)*p)) p++;
    return strcmp(p, ".attn_q.weight") == 0 ||
           strcmp(p, ".attn_k.weight") == 0 ||
           strcmp(p, ".attn_v.weight") == 0 ||
           strcmp(p, ".attn_output.weight") == 0;
}

// ---- Safe non-aborting GGUF v3 reader for adapter files ----

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
} rcur;

static int r_need(rcur *c, size_t n) { return (size_t)(c->end - c->p) >= n; }
static int r_u32(rcur *c, uint32_t *out) {
    if (!r_need(c, 4)) return -1;
    memcpy(out, c->p, 4);
    c->p += 4;
    return 0;
}
static int r_u64(rcur *c, uint64_t *out) {
    if (!r_need(c, 8)) return -1;
    memcpy(out, c->p, 8);
    c->p += 8;
    return 0;
}
static int r_str(rcur *c, char **out) {
    uint64_t n = 0;
    if (r_u64(c, &n) != 0 || !r_need(c, (size_t)n)) return -1;
    char *s = xmalloc((size_t)n + 1);
    if (n) memcpy(s, c->p, (size_t)n);
    s[n] = '\0';
    c->p += n;
    *out = s;
    return 0;
}
static size_t gguf_scalar_bytes(uint32_t t) {
    static const uint8_t sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    return (t <= 12) ? sz[t] : 0;
}

typedef struct {
    char *name;
    int n_dims;
    int64_t ne[4];
    uint32_t type;
    uint64_t rel_off;
} raw_tensor;

typedef struct {
    char *base;
    raw_tensor *a;
    raw_tensor *b;
} raw_pair;

static int ends_with(const char *s, const char *suf) {
    const size_t ls = strlen(s), lf = strlen(suf);
    return ls >= lf && strcmp(s + ls - lf, suf) == 0;
}

static int read_file_all(const char *path, uint8_t **buf_out, size_t *len_out, uint8_t sha[32], char *err, size_t errsz) {
    *buf_out = NULL;
    *len_out = 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        snprintf(err, errsz, "cannot open LoRA adapter '%s': %s", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        const char *msg = fstat(fd, &st) != 0 ? strerror(errno) : "not a regular file";
        close(fd);
        snprintf(err, errsz, "cannot read LoRA adapter '%s': %s", path, msg);
        return -1;
    }
    // Cap adapter file size at 2 GiB so a bad path never exhausts RAM.
    if (st.st_size <= 0 || (uint64_t)st.st_size > (2ull << 30)) {
        close(fd);
        snprintf(err, errsz, "LoRA adapter '%s': unsupported file size %lld", path, (long long)st.st_size);
        return -1;
    }
    const size_t sz = (size_t)st.st_size;
    uint8_t *buf = malloc(sz);
    if (!buf) {
        close(fd);
        snprintf(err, errsz, "out of memory reading LoRA adapter '%s'", path);
        return -1;
    }
    size_t got = 0;
    while (got < sz) {
        const ssize_t r = read(fd, buf + got, sz - got);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            free(buf);
            close(fd);
            snprintf(err, errsz, "short read on LoRA adapter '%s'", path);
            return -1;
        }
        got += (size_t)r;
    }
    close(fd);
    lora_sha256(buf, sz, sha);
    *buf_out = buf;
    *len_out = sz;
    return 0;
}

static int convert_to_f32(const uint8_t *src, uint32_t type, size_t count, float **out, const char *tname, char *err, size_t errsz) {
    float *dst = malloc(count * sizeof(float));
    if (!dst) {
        snprintf(err, errsz, "out of memory allocating LoRA tensor '%s'", tname);
        return -1;
    }
    if (type == T_F32) {
        memcpy(dst, src, count * sizeof(float));
    } else if (type == T_F16) {
        for (size_t i = 0; i < count; i++) {
            uint16_t h;
            memcpy(&h, src + i * 2, 2);
            dst[i] = f16_bits_to_f32(h);
        }
    } else if (type == T_BF16) {
        for (size_t i = 0; i < count; i++) {
            uint16_t b;
            memcpy(&b, src + i * 2, 2);
            dst[i] = bf16_bits_to_f32(b);
        }
    } else {
        free(dst);
        snprintf(err, errsz, "LoRA tensor '%s': unsupported type %u (expected F32, F16, or BF16)", tname, type);
        return -1;
    }
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(dst[i])) {
            free(dst);
            snprintf(err, errsz, "LoRA tensor '%s' contains non-finite value at element %zu", tname, i);
            return -1;
        }
    }
    *out = dst;
    return 0;
}

static size_t lora_elem_bytes(uint32_t type) {
    if (type == T_F32) return 4;
    if (type == T_F16 || type == T_BF16) return 2;
    return 0;
}

static int load_one_adapter(const gguf *model_g, const lora_spec *spec, lora_adapter *ad, char *err, size_t errsz) {
    memset(ad, 0, sizeof *ad);
    ad->path = xstrdup(spec->path);
    ad->user_scale = spec->scale == 0.0f ? 0.0f : spec->scale;
    if (!isfinite(ad->user_scale)) {
        snprintf(err, errsz, "invalid non-finite LoRA scale for '%s'", spec->path);
        return -1;
    }

    uint8_t *buf = NULL;
    size_t sz = 0;
    if (read_file_all(spec->path, &buf, &sz, ad->file_sha256, err, errsz) != 0) return -1;

    raw_tensor *rts = NULL;
    int n_tensors = 0;
    raw_pair *rps = NULL;
    int n_rps = 0;
    char *general_type = NULL, *adapter_type = NULL, *adapter_arch = NULL, *model_arch = NULL;
    int has_alpha = 0;
    float alpha = 0.0f;
    int rc = -1;

    rcur c = {buf, buf + sz};
    uint32_t magic = 0, version = 0;
    uint64_t nt_u64 = 0, nkv_u64 = 0;
    if (r_u32(&c, &magic) != 0 || magic != 0x46554747u) {
        snprintf(err, errsz, "'%s' is not a GGUF file", spec->path);
        goto done;
    }
    if (r_u32(&c, &version) != 0 || version != 3) {
        snprintf(err, errsz, "'%s': unsupported GGUF version %u (expected 3)", spec->path, version);
        goto done;
    }
    if (r_u64(&c, &nt_u64) != 0 || r_u64(&c, &nkv_u64) != 0) {
        snprintf(err, errsz, "'%s': truncated GGUF header", spec->path);
        goto done;
    }
    if (nkv_u64 > (uint64_t)(c.end - c.p) / 12 || nt_u64 > (uint64_t)(c.end - c.p) / 24) {
        snprintf(err, errsz, "'%s': corrupt GGUF header counts", spec->path);
        goto done;
    }

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < nkv_u64; i++) {
        char *key = NULL;
        uint32_t kv_type = 0;
        if (r_str(&c, &key) != 0 || r_u32(&c, &kv_type) != 0) {
            free(key);
            snprintf(err, errsz, "'%s': corrupt GGUF metadata entry", spec->path);
            goto done;
        }
        if (kv_type == 8) {
            char *val = NULL;
            if (r_str(&c, &val) != 0) {
                snprintf(err, errsz, "'%s': corrupt string value for '%s'", spec->path, key);
                free(key);
                goto done;
            }
            if (strcmp(key, "general.type") == 0) { free(general_type); general_type = val; val = NULL; }
            else if (strcmp(key, "adapter.type") == 0) { free(adapter_type); adapter_type = val; val = NULL; }
            else if (strcmp(key, "general.architecture") == 0) { free(adapter_arch); adapter_arch = val; val = NULL; }
            free(val);
        } else if (kv_type == 9) {
            uint32_t el_type = 0;
            uint64_t arr_n = 0;
            if (r_u32(&c, &el_type) != 0 || r_u64(&c, &arr_n) != 0) {
                snprintf(err, errsz, "'%s': corrupt array metadata '%s'", spec->path, key);
                free(key);
                goto done;
            }
            if (el_type == 8) {
                for (uint64_t j = 0; j < arr_n; j++) {
                    uint64_t sl = 0;
                    if (r_u64(&c, &sl) != 0 || !r_need(&c, (size_t)sl)) {
                        snprintf(err, errsz, "'%s': corrupt string array '%s'", spec->path, key);
                        free(key);
                        goto done;
                    }
                    c.p += sl;
                }
            } else {
                const size_t es = gguf_scalar_bytes(el_type);
                if (!es || arr_n > (uint64_t)(c.end - c.p) / es) {
                    snprintf(err, errsz, "'%s': corrupt array '%s'", spec->path, key);
                    free(key);
                    goto done;
                }
                c.p += es * (size_t)arr_n;
            }
        } else {
            const size_t sb = gguf_scalar_bytes(kv_type);
            if (!sb || !r_need(&c, sb)) {
                snprintf(err, errsz, "'%s': corrupt scalar metadata '%s'", spec->path, key);
                free(key);
                goto done;
            }
            if (strcmp(key, "general.alignment") == 0) {
                if (kv_type != 4) {
                    free(key);
                    snprintf(err, errsz, "'%s': general.alignment must be u32", spec->path);
                    goto done;
                }
                uint32_t a = 0;
                memcpy(&a, c.p, 4);
                if (!a || (a & (a - 1))) {
                    free(key);
                    snprintf(err, errsz, "'%s': general.alignment %u is not a power of two", spec->path, a);
                    goto done;
                }
                alignment = a;
            } else if (strcmp(key, "adapter.lora.alpha") == 0) {
                if (kv_type != 6) {
                    free(key);
                    snprintf(err, errsz, "'%s': adapter.lora.alpha must be f32", spec->path);
                    goto done;
                }
                memcpy(&alpha, c.p, 4);
                if (!isfinite(alpha)) {
                    free(key);
                    snprintf(err, errsz, "'%s': adapter.lora.alpha is not finite", spec->path);
                    goto done;
                }
                has_alpha = 1;
            }
            c.p += sb;
        }
        free(key);
    }

    if (!general_type || strcmp(general_type, "adapter") != 0) {
        snprintf(err, errsz, "'%s': general.type must be 'adapter' (got '%s')", spec->path, general_type ? general_type : "");
        goto done;
    }
    if (!adapter_type || strcmp(adapter_type, "lora") != 0) {
        snprintf(err, errsz, "'%s': adapter.type must be 'lora' (got '%s')", spec->path, adapter_type ? adapter_type : "");
        goto done;
    }
    if (adapter_arch && *adapter_arch) {
        model_arch = gguf_string(model_g, "general.architecture");
        if (!model_arch || strcmp(adapter_arch, model_arch) != 0) {
            snprintf(err, errsz, "'%s': LoRA architecture '%s' does not match model architecture '%s'",
                     spec->path, adapter_arch, model_arch ? model_arch : "");
            goto done;
        }
    }
    ad->alpha = has_alpha ? alpha : 0.0f;

    n_tensors = (int)nt_u64;
    if (n_tensors == 0) {
        snprintf(err, errsz, "'%s': LoRA adapter contains no tensors", spec->path);
        goto done;
    }
    rts = xcalloc((size_t)n_tensors, sizeof *rts);
    for (int i = 0; i < n_tensors; i++) {
        raw_tensor *t = &rts[i];
        uint32_t nd = 0;
        if (r_str(&c, &t->name) != 0 || r_u32(&c, &nd) != 0) {
            snprintf(err, errsz, "'%s': corrupt tensor descriptor %d", spec->path, i);
            goto done;
        }
        if (nd < 1 || nd > 4) {
            snprintf(err, errsz, "'%s': tensor '%s' has %u dims (expected 2)", spec->path, t->name, nd);
            goto done;
        }
        t->n_dims = (int)nd;
        for (int d = 0; d < 4; d++) t->ne[d] = 1;
        for (int d = 0; d < t->n_dims; d++) {
            uint64_t ne = 0;
            if (r_u64(&c, &ne) != 0 || ne == 0 || ne > (1ull << 30)) {
                snprintf(err, errsz, "'%s': tensor '%s' has invalid dimension %llu", spec->path, t->name, (unsigned long long)ne);
                goto done;
            }
            t->ne[d] = (int64_t)ne;
        }
        if (r_u32(&c, &t->type) != 0 || r_u64(&c, &t->rel_off) != 0) {
            snprintf(err, errsz, "'%s': corrupt tensor metadata for '%s'", spec->path, t->name);
            goto done;
        }
    }

    const uint64_t hdr_bytes = (uint64_t)(c.p - buf);
    const uint64_t data_base = ((hdr_bytes + alignment - 1) / alignment) * alignment;
    if (data_base > sz) {
        snprintf(err, errsz, "'%s': truncated GGUF data section", spec->path);
        goto done;
    }

    // Group .lora_a and .lora_b tensors by base name.
    rps = xcalloc((size_t)n_tensors, sizeof *rps);
    for (int i = 0; i < n_tensors; i++) {
        raw_tensor *t = &rts[i];
        int is_a = 0, is_b = 0;
        size_t base_len = 0;
        if (ends_with(t->name, ".lora_a")) {
            is_a = 1;
            base_len = strlen(t->name) - strlen(".lora_a");
        } else if (ends_with(t->name, ".lora_b")) {
            is_b = 1;
            base_len = strlen(t->name) - strlen(".lora_b");
        } else {
            snprintf(err, errsz, "'%s': unexpected LoRA tensor suffix in '%s'", spec->path, t->name);
            goto done;
        }
        if (t->n_dims != 2) {
            snprintf(err, errsz, "'%s': LoRA tensor '%s' has %d dims (only 2D tensors are supported)", spec->path, t->name, t->n_dims);
            goto done;
        }
        if (lora_elem_bytes(t->type) == 0) {
            snprintf(err, errsz, "'%s': LoRA tensor '%s' has unsupported type %u (expected F32, F16, or BF16)", spec->path, t->name, t->type);
            goto done;
        }
        char *base = xmalloc(base_len + 1);
        memcpy(base, t->name, base_len);
        base[base_len] = '\0';
        int idx = -1;
        for (int j = 0; j < n_rps; j++) {
            if (strcmp(rps[j].base, base) == 0) { idx = j; break; }
        }
        if (idx < 0) {
            idx = n_rps++;
            rps[idx].base = base;
        } else {
            free(base);
        }
        if (is_a) {
            if (rps[idx].a) {
                snprintf(err, errsz, "'%s': duplicate lora_a tensor for '%s'", spec->path, rps[idx].base);
                goto done;
            }
            rps[idx].a = t;
        } else if (is_b) {
            if (rps[idx].b) {
                snprintf(err, errsz, "'%s': duplicate lora_b tensor for '%s'", spec->path, rps[idx].base);
                goto done;
            }
            rps[idx].b = t;
        }
    }

    ad->pairs = xcalloc((size_t)n_rps, sizeof *ad->pairs);
    ad->n_pairs = n_rps;
    for (int i = 0; i < n_rps; i++) {
        raw_pair *rp = &rps[i];
        if (!rp->a || !rp->b) {
            snprintf(err, errsz, "'%s': unpaired LoRA tensor for '%s' (missing %s)",
                     spec->path, rp->base, rp->a ? "lora_b" : "lora_a");
            goto done;
        }
        if (!lora_target_supported(rp->base)) {
            snprintf(err, errsz, "'%s': unsupported LoRA target tensor '%s' (supported: output.weight and blk.<L>.attn_{q,k,v,output}.weight)",
                     spec->path, rp->base);
            goto done;
        }
        const gguf_tensor *wt = gguf_find_tensor(model_g, rp->base);
        if (!wt) {
            snprintf(err, errsz, "'%s': LoRA target tensor '%s' does not exist in model", spec->path, rp->base);
            goto done;
        }
        // In ggml column-major layout: w is [n_in, n_out], lora_a is [n_in, rank], lora_b is [rank, n_out].
        if (wt->ne[0] != rp->a->ne[0] || wt->ne[1] != rp->b->ne[1]) {
            snprintf(err, errsz, "'%s': shape mismatch for '%s': model is [%lld, %lld], adapter A=[%lld, %lld] B=[%lld, %lld]",
                     spec->path, rp->base,
                     (long long)wt->ne[0], (long long)wt->ne[1],
                     (long long)rp->a->ne[0], (long long)rp->a->ne[1],
                     (long long)rp->b->ne[0], (long long)rp->b->ne[1]);
            goto done;
        }
        if (rp->a->ne[1] != rp->b->ne[0]) {
            snprintf(err, errsz, "'%s': rank mismatch for '%s': A.ne[1]=%lld != B.ne[0]=%lld",
                     spec->path, rp->base, (long long)rp->a->ne[1], (long long)rp->b->ne[0]);
            goto done;
        }
        if (wt->ne[2] != 1 || wt->ne[3] != 1) {
            snprintf(err, errsz, "'%s': target tensor '%s' is not 2D", spec->path, rp->base);
            goto done;
        }

        const int n_in = (int)wt->ne[0];
        const int n_out = (int)wt->ne[1];
        const int rank = (int)rp->a->ne[1];
        uint64_t a_cnt = 0, b_cnt = 0, a_bytes = 0, b_bytes = 0, a_end = 0, b_end = 0;
        if (__builtin_mul_overflow((uint64_t)n_in, (uint64_t)rank, &a_cnt) ||
            __builtin_mul_overflow(a_cnt, (uint64_t)lora_elem_bytes(rp->a->type), &a_bytes) ||
            __builtin_add_overflow(data_base, rp->a->rel_off, &a_end) ||
            __builtin_add_overflow(a_end, a_bytes, &a_end) || a_end > sz) {
            snprintf(err, errsz, "'%s': tensor '%s' extends past end of file", spec->path, rp->a->name);
            goto done;
        }
        if (__builtin_mul_overflow((uint64_t)rank, (uint64_t)n_out, &b_cnt) ||
            __builtin_mul_overflow(b_cnt, (uint64_t)lora_elem_bytes(rp->b->type), &b_bytes) ||
            __builtin_add_overflow(data_base, rp->b->rel_off, &b_end) ||
            __builtin_add_overflow(b_end, b_bytes, &b_end) || b_end > sz) {
            snprintf(err, errsz, "'%s': tensor '%s' extends past end of file", spec->path, rp->b->name);
            goto done;
        }

        lora_pair *p = &ad->pairs[i];
        p->name = xstrdup(rp->base);
        p->n_in = n_in;
        p->n_out = n_out;
        p->rank = rank;
        // Match llama.cpp: scale = alpha ? (user_scale * alpha / rank) : user_scale
        p->scale = (ad->alpha != 0.0f) ? (ad->user_scale * ad->alpha / (float)rank) : ad->user_scale;
        if (!isfinite(p->scale)) {
            snprintf(err, errsz, "'%s': effective LoRA scale for '%s' is not finite", spec->path, rp->base);
            goto done;
        }
        if (convert_to_f32(buf + data_base + rp->a->rel_off, rp->a->type, (size_t)a_cnt, &p->a, rp->a->name, err, errsz) != 0) goto done;
        if (convert_to_f32(buf + data_base + rp->b->rel_off, rp->b->type, (size_t)b_cnt, &p->b, rp->b->name, err, errsz) != 0) goto done;
    }

    rc = 0;
done:
    free(model_arch);
    free(adapter_arch);
    free(adapter_type);
    free(general_type);
    if (rps) {
        for (int i = 0; i < n_rps; i++) free(rps[i].base);
        free(rps);
    }
    if (rts) {
        for (int i = 0; i < n_tensors; i++) free(rts[i].name);
        free(rts);
    }
    free(buf);
    return rc;
}

static void free_adapter_contents(lora_adapter *ad) {
    if (!ad) return;
    free(ad->path);
    if (ad->pairs) {
        for (int i = 0; i < ad->n_pairs; i++) {
            free(ad->pairs[i].name);
            free(ad->pairs[i].a);
            free(ad->pairs[i].b);
        }
        free(ad->pairs);
    }
    memset(ad, 0, sizeof *ad);
}

static void rebuild_targets_and_fingerprint(lora_set *ls) {
    sha256_ctx ctx;
    sha256_init(&ctx);
    int any_active = 0;
    for (int i = 0; i < ls->n_adapters; i++) {
        const lora_adapter *ad = &ls->adapters[i];
        if (ad->user_scale == 0.0f || ad->n_pairs == 0) continue;
        any_active = 1;
        // Include adapter file SHA-256 and IEEE-754 bytes of normalized user_scale in order.
        sha256_update(&ctx, ad->file_sha256, 32);
        uint32_t sbits = 0;
        const float sc = ad->user_scale == 0.0f ? 0.0f : ad->user_scale;
        memcpy(&sbits, &sc, 4);
        sha256_update(&ctx, (const uint8_t *)&sbits, 4);
        for (int j = 0; j < ad->n_pairs; j++) {
            const lora_pair *p = &ad->pairs[j];
            int idx = -1;
            for (int k = 0; k < ls->n_targets; k++) {
                if (strcmp(ls->targets[k].name, p->name) == 0) { idx = k; break; }
            }
            if (idx < 0) {
                idx = ls->n_targets++;
                ls->targets = realloc(ls->targets, (size_t)ls->n_targets * sizeof *ls->targets);
                if (!ls->targets) die("out of memory");
                ls->targets[idx] = (lora_target){.name = p->name, .n_in = p->n_in, .n_out = p->n_out, .pairs = NULL, .n_pairs = 0};
            }
            lora_target *tg = &ls->targets[idx];
            tg->n_pairs++;
            tg->pairs = realloc(tg->pairs, (size_t)tg->n_pairs * sizeof *tg->pairs);
            if (!tg->pairs) die("out of memory");
            tg->pairs[tg->n_pairs - 1] = p;
        }
    }
    ls->active = any_active && ls->n_targets > 0;
    if (ls->active) {
        uint8_t dig[32];
        sha256_final(&ctx, dig);
        hex_encode(dig, ls->fingerprint);
    } else {
        ls->fingerprint[0] = '\0';
    }
}

lora_set *lora_load(const gguf *model_g, const lora_spec *specs, int n_specs, char *err, size_t errsz) {
    if (n_specs <= 0) return NULL;
    lora_set *ls = xcalloc(1, sizeof *ls);
    ls->adapters = xcalloc((size_t)n_specs, sizeof *ls->adapters);
    ls->n_adapters = n_specs;
    for (int i = 0; i < n_specs; i++) {
        if (load_one_adapter(model_g, &specs[i], &ls->adapters[i], err, errsz) != 0) {
            lora_free(ls);
            return NULL;
        }
    }
    rebuild_targets_and_fingerprint(ls);
    return ls;
}

void lora_free(lora_set *ls) {
    if (!ls) return;
    for (int i = 0; i < ls->n_adapters; i++) free_adapter_contents(&ls->adapters[i]);
    free(ls->adapters);
    for (int i = 0; i < ls->n_targets; i++) free(ls->targets[i].pairs);
    free(ls->targets);
    free(ls);
}

int lora_active(const lora_set *ls) { return ls != NULL && ls->active != 0; }

const char *lora_fingerprint(const lora_set *ls) { return lora_active(ls) ? ls->fingerprint : ""; }

uint64_t lora_identity_mix(uint64_t base_identity, const lora_set *ls) {
    if (!lora_active(ls)) return base_identity;
    uint64_t h = base_identity;
    for (const char *s = ls->fingerprint; *s; s++) h = (h ^ (uint8_t)*s) * 0x100000001b3ull;
    return h;
}

const lora_target *lora_find(const lora_set *ls, const char *tensor_name) {
    if (!lora_active(ls) || !tensor_name) return NULL;
    for (int i = 0; i < ls->n_targets; i++) {
        if (strcmp(ls->targets[i].name, tensor_name) == 0) return &ls->targets[i];
    }
    return NULL;
}

void lora_apply(const lora_set *ls, const char *tensor_name, const float *x, float *y, int n_rows) {
    if (!lora_active(ls) || n_rows <= 0 || !tensor_name) return;
    const lora_target *tg = lora_find(ls, tensor_name);
    if (!tg) return;
    for (int pi = 0; pi < tg->n_pairs; pi++) {
        const lora_pair *p = tg->pairs[pi];
        const int n_in = p->n_in;
        const int n_out = p->n_out;
        const int rank = p->rank;
        const float scale = p->scale;
        if (scale == 0.0f) continue;
        float stack_tmp[256];
        float *tmp = rank <= 256 ? stack_tmp : xmalloc((size_t)rank * sizeof(float));
        for (int row = 0; row < n_rows; row++) {
            const float *xr = x + (size_t)row * (size_t)n_in;
            float *yr = y + (size_t)row * (size_t)n_out;
            // tmp[r] = sum_i A[r][i] * x[row][i]
            for (int r = 0; r < rank; r++) {
                const float *ar = p->a + (size_t)r * (size_t)n_in;
                float acc = 0.0f;
                for (int i = 0; i < n_in; i++) acc += ar[i] * xr[i];
                tmp[r] = acc;
            }
            // y[row][o] += scale * sum_r B[o][r] * tmp[r]
            for (int o = 0; o < n_out; o++) {
                const float *br = p->b + (size_t)o * (size_t)rank;
                float acc = 0.0f;
                for (int r = 0; r < rank; r++) acc += br[r] * tmp[r];
                yr[o] += scale * acc;
            }
        }
        if (tmp != stack_tmp) free(tmp);
    }
}

void lora_summary(const lora_set *ls, char *buf, size_t cap) {
    if (!cap) return;
    if (!ls || ls->n_adapters == 0) { buf[0] = '\0'; return; }
    size_t off = 0;
    int n = snprintf(buf + off, cap - off, "%d adapter%s, %d active target%s",
                     ls->n_adapters, ls->n_adapters == 1 ? "" : "s",
                     ls->n_targets, ls->n_targets == 1 ? "" : "s");
    if (n > 0) off += (size_t)n < cap - off ? (size_t)n : cap - off - 1;
    if (ls->active && off + 1 < cap) {
        snprintf(buf + off, cap - off, ", id=%.16s", ls->fingerprint);
    }
}
