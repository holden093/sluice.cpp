// Activation steering loader, SHA-256 fingerprinting, and deterministic CPU apply (src/steer.h).
// Supports:
//   - GGUF v2/v3 control vectors (`direction.<layer>` tensors, F32/F16/BF16, llama.cpp --control-vector compatible)
//   - Raw SLVS v1 f32 format (24-byte LE header: magic "SLVS", u32 version=1, u32 n_layer, u32 n_embd, u32 site, u32 flags=0, then float[n_layer * n_embd])
#include "steer.h"
#include "gguf.h"
#include "util.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

struct steer_vec {
    int n_layer;
    int n_embd;
    int mode;
    int format;
    int site;
    int layer_first;
    int layer_last;
    int active_count;
    uint8_t file_sha256[32];
    char file_sha256_hex[65];
    uint8_t *active; // [n_layer]: 1 when layer vector is loaded, in range, and (for PROJECT) non-zero
    float *vecs;     // [n_layer][n_embd] F32 (inactive rows zeroed; PROJECT rows unit-normalized)
};

// ---- Self-contained FIPS 180-4 SHA-256 ----------------------------------------------------------------------------

typedef struct {
    uint32_t h[8];
    uint64_t total;
    uint8_t buf[64];
    size_t used;
} sha256_ctx;

static uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void sha256_init(sha256_ctx *c) {
    c->h[0] = 0x6a09e667u;
    c->h[1] = 0xbb67ae85u;
    c->h[2] = 0x3c6ef372u;
    c->h[3] = 0xa54ff53au;
    c->h[4] = 0x510e527fu;
    c->h[5] = 0x9b05688cu;
    c->h[6] = 0x1f83d9abu;
    c->h[7] = 0x5be0cd19u;
    c->total = 0;
    c->used = 0;
}

static void sha256_block(sha256_ctx *c, const uint8_t b[64]) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)b[i * 4] << 24) | ((uint32_t)b[i * 4 + 1] << 16) |
               ((uint32_t)b[i * 4 + 2] << 8) | (uint32_t)b[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = c->h[0], bb = c->h[1], cc = c->h[2], d = c->h[3];
    uint32_t e = c->h[4], f = c->h[5], g = c->h[6], hh = c->h[7];
    for (int i = 0; i < 64; i++) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & bb) ^ (a & cc) ^ (bb & cc);
        const uint32_t t2 = S0 + maj;
        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = cc;
        cc = bb;
        bb = a;
        a = t1 + t2;
    }
    c->h[0] += a;
    c->h[1] += bb;
    c->h[2] += cc;
    c->h[3] += d;
    c->h[4] += e;
    c->h[5] += f;
    c->h[6] += g;
    c->h[7] += hh;
}

static void sha256_update(sha256_ctx *c, const void *data, size_t len) {
    const uint8_t *p = data;
    c->total += len;
    while (len > 0) {
        const size_t take = (64 - c->used < len) ? (64 - c->used) : len;
        memcpy(c->buf + c->used, p, take);
        c->used += take;
        p += take;
        len -= take;
        if (c->used == 64) {
            sha256_block(c, c->buf);
            c->used = 0;
        }
    }
}

static void sha256_final(sha256_ctx *c, uint8_t out[32]) {
    const uint64_t bits = c->total * 8u;
    const uint8_t pad = 0x80u;
    const uint8_t zero = 0;
    sha256_update(c, &pad, 1);
    while (c->used != 56) sha256_update(c, &zero, 1);
    uint8_t len_be[8];
    for (int i = 0; i < 8; i++) len_be[i] = (uint8_t)(bits >> (56 - i * 8));
    sha256_update(c, len_be, 8);
    for (int i = 0; i < 8; i++) {
        out[i * 4] = (uint8_t)(c->h[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(c->h[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(c->h[i] >> 8);
        out[i * 4 + 3] = (uint8_t)(c->h[i]);
    }
}

void steer_sha256(const void *data, size_t len, uint8_t digest[32]) {
    sha256_ctx c;
    sha256_init(&c);
    sha256_update(&c, data, len);
    sha256_final(&c, digest);
}

static void to_hex(const uint8_t d[32], char out[65]) {
    static const char H[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out[i * 2] = H[d[i] >> 4];
        out[i * 2 + 1] = H[d[i] & 15];
    }
    out[64] = '\0';
}

// ---- Float conversion helpers -------------------------------------------------------------------------------------

static float fp16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            uint32_t mm = m;
            uint32_t ee = 127u - 15u + 1u;
            while ((mm & 0x400u) == 0) {
                mm <<= 1;
                ee--;
            }
            u = s | (ee << 23) | ((mm & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

// ---- Parsing helpers ----------------------------------------------------------------------------------------------

int steer_parse_mode(const char *s, int *out) {
    if (!s || !out) return -1;
    if (!strcmp(s, "add")) { *out = STEER_ADD; return 0; }
    if (!strcmp(s, "project")) { *out = STEER_PROJECT; return 0; }
    return -1;
}

static int parse_nonneg_int(const char *s, int *out) {
    if (!s || !*s) return -1;
    long v = 0;
    for (const char *p = s; *p; p++) {
        if (*p < '0' || *p > '9') return -1;
        v = v * 10 + (*p - '0');
        if (v > INT_MAX) return -1;
    }
    *out = (int)v;
    return 0;
}

int steer_parse_layers(const char *s, int *first, int *last) {
    if (!s || !*s || !first || !last) return -1;
    const char *dash = strchr(s, '-');
    if (!dash) {
        int a = 0;
        if (parse_nonneg_int(s, &a) < 0) return -1;
        *first = a;
        *last = a;
        return 0;
    }
    const size_t n1 = (size_t)(dash - s);
    if (n1 == 0 || n1 > 16 || !dash[1] || strchr(dash + 1, '-')) return -1;
    char buf[20];
    memcpy(buf, s, n1);
    buf[n1] = '\0';
    int a = 0, b = 0;
    if (parse_nonneg_int(buf, &a) < 0 || parse_nonneg_int(dash + 1, &b) < 0) return -1;
    if (a > b) return -1;
    *first = a;
    *last = b;
    return 0;
}

// ---- Bounds-checked binary cursor ---------------------------------------------------------------------------------

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
} bcur;

static int cur_take(bcur *c, size_t n, const uint8_t **out) {
    if ((size_t)(c->end - c->p) < n) return 0;
    *out = c->p;
    c->p += n;
    return 1;
}

static int cur_u32(bcur *c, uint32_t *out) {
    const uint8_t *p = NULL;
    if (!cur_take(c, 4, &p)) return 0;
    memcpy(out, p, 4);
    return 1;
}

static int cur_u64(bcur *c, uint64_t *out) {
    const uint8_t *p = NULL;
    if (!cur_take(c, 8, &p)) return 0;
    memcpy(out, p, 8);
    return 1;
}

static int gguf_scalar_bytes(uint32_t t, size_t *out) {
    switch (t) {
        case 0: case 1: case 7: *out = 1; return 1;
        case 2: case 3: *out = 2; return 1;
        case 4: case 5: case 6: *out = 4; return 1;
        case 10: case 11: case 12: *out = 8; return 1;
        default: return 0;
    }
}

static int cur_skip_gguf_val(bcur *c, uint32_t t, int depth) {
    if (depth > 8) return 0;
    if (t == 8) { // string
        uint64_t len = 0;
        const uint8_t *p = NULL;
        if (!cur_u64(c, &len) || len > (uint64_t)(c->end - c->p)) return 0;
        return cur_take(c, (size_t)len, &p);
    }
    if (t == 9) { // array
        uint32_t et = 0;
        uint64_t n = 0;
        if (!cur_u32(c, &et) || !cur_u64(c, &n)) return 0;
        size_t esz = 0;
        if (gguf_scalar_bytes(et, &esz)) {
            if (esz && n > (uint64_t)(c->end - c->p) / esz) return 0;
            const uint8_t *p = NULL;
            return cur_take(c, (size_t)n * esz, &p);
        }
        for (uint64_t i = 0; i < n; i++) {
            if (!cur_skip_gguf_val(c, et, depth + 1)) return 0;
        }
        return 1;
    }
    size_t sz = 0;
    const uint8_t *p = NULL;
    return gguf_scalar_bytes(t, &sz) && cur_take(c, sz, &p);
}

static int parse_direction_layer(const char *name, int *out_layer) {
    static const char PFX[] = "direction.";
    const size_t pl = sizeof PFX - 1;
    if (strncmp(name, PFX, pl) != 0) return -1;
    const char *num = name + pl;
    if (!*num) return -1;
    // Reject leading zeros on multi-digit numbers? Allow simple decimal digits (llama.cpp uses "direction.%d").
    return parse_nonneg_int(num, out_layer);
}

static int set_err(char *err, size_t errsz, const char *msg) {
    if (err && errsz) snprintf(err, errsz, "%s", msg);
    return -1;
}

static int load_raw_slvs(const uint8_t *buf, size_t size, int n_layer, int n_embd, int layer_first, int layer_last, steer_vec *sv, char *err, size_t errsz) {
    if (size < 24) return set_err(err, errsz, "raw steering file is truncated (header < 24 bytes)");
    uint32_t ver = 0, fn_layer = 0, fn_embd = 0, site = 0, flags = 0;
    memcpy(&ver, buf + 4, 4);
    memcpy(&fn_layer, buf + 8, 4);
    memcpy(&fn_embd, buf + 12, 4);
    memcpy(&site, buf + 16, 4);
    memcpy(&flags, buf + 20, 4);
    if (ver != 1) {
        if (err && errsz) snprintf(err, errsz, "raw steering file: unsupported version %u (expected 1)", ver);
        return -1;
    }
    if (flags != 0) {
        if (err && errsz) snprintf(err, errsz, "raw steering file: unsupported flags 0x%x (expected 0)", flags);
        return -1;
    }
    if (site == STEER_SITE_ATTN) {
        if (err && errsz) snprintf(err, errsz, "raw steering file: site=1 (attn) is not supported yet; only site=0 (ffn) is supported");
        return -1;
    }
    if (site != STEER_SITE_FFN) {
        if (err && errsz) snprintf(err, errsz, "raw steering file: invalid site %u (only 0=ffn is supported)", site);
        return -1;
    }
    if ((int)fn_layer != n_layer || (int)fn_embd != n_embd) {
        if (err && errsz) snprintf(err, errsz, "raw steering file shape [%u x %u] does not match model [%d x %d]", fn_layer, fn_embd, n_layer, n_embd);
        return -1;
    }
    const uint64_t expected = 24u + (uint64_t)fn_layer * (uint64_t)fn_embd * 4u;
    if ((uint64_t)size != expected) {
        if (err && errsz) snprintf(err, errsz, "raw steering file size %zu does not match expected %llu bytes", size, (unsigned long long)expected);
        return -1;
    }
    sv->format = STEER_FMT_RAW;
    sv->site = (int)site;
    const float *src = (const float *)(buf + 24);
    for (int l = 0; l < n_layer; l++) {
        if (layer_first >= 0 && l < layer_first) continue;
        if (layer_last >= 0 && l > layer_last) continue;
        float *dst = sv->vecs + (size_t)l * (size_t)n_embd;
        for (int j = 0; j < n_embd; j++) {
            float v = 0;
            memcpy(&v, &src[(size_t)l * (size_t)n_embd + (size_t)j], 4);
            if (!isfinite(v)) {
                if (err && errsz) snprintf(err, errsz, "raw steering file: non-finite value at layer %d index %d", l, j);
                return -1;
            }
            dst[j] = v;
        }
        sv->active[l] = 1;
    }
    return 0;
}

typedef struct {
    int layer;
    uint32_t type;
    uint64_t offset;
    uint64_t nbytes;
} cv_tensor;

static int load_gguf_cv(const uint8_t *buf, size_t size, int n_layer, int n_embd, int layer_first, int layer_last, steer_vec *sv, char *err, size_t errsz) {
    bcur c = {buf, buf + size};
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!cur_u32(&c, &magic) || !cur_u32(&c, &version) || !cur_u64(&c, &n_tensors) || !cur_u64(&c, &n_kv))
        return set_err(err, errsz, "GGUF control vector: truncated header");
    if (version != 2 && version != 3) {
        if (err && errsz) snprintf(err, errsz, "GGUF control vector: unsupported version %u (expected 2 or 3)", version);
        return -1;
    }
    if (n_kv > (uint64_t)(c.end - c.p) / 12u || n_tensors > (uint64_t)(c.end - c.p) / 24u)
        return set_err(err, errsz, "GGUF control vector: header counts exceed file size");

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        uint64_t klen = 0;
        const uint8_t *kp = NULL;
        uint32_t ktype = 0;
        if (!cur_u64(&c, &klen) || !cur_take(&c, (size_t)klen, &kp) || !cur_u32(&c, &ktype))
            return set_err(err, errsz, "GGUF control vector: truncated metadata key");
        if (klen == 17 && !memcmp(kp, "general.alignment", 17) && ktype == 4) {
            uint32_t al = 0;
            if (!cur_u32(&c, &al) || al == 0 || (al & (al - 1)) != 0)
                return set_err(err, errsz, "GGUF control vector: invalid general.alignment");
            alignment = al;
        } else {
            if (!cur_skip_gguf_val(&c, ktype, 0))
                return set_err(err, errsz, "GGUF control vector: corrupt metadata value");
        }
    }

    cv_tensor *ts = n_tensors ? xcalloc((size_t)n_tensors, sizeof *ts) : NULL;
    size_t n_dir = 0;
    int rc = 0;
    for (uint64_t i = 0; i < n_tensors; i++) {
        uint64_t nlen = 0;
        const uint8_t *np = NULL;
        uint32_t ndims = 0, ttype = 0;
        uint64_t off = 0;
        if (!cur_u64(&c, &nlen) || nlen == 0 || nlen > 256 || !cur_take(&c, (size_t)nlen, &np) || !cur_u32(&c, &ndims)) {
            set_err(err, errsz, "GGUF control vector: truncated tensor header");
            rc = -1;
            break;
        }
        if (ndims < 1 || ndims > 4) {
            set_err(err, errsz, "GGUF control vector: invalid tensor rank");
            rc = -1;
            break;
        }
        uint64_t total_el = 1;
        uint64_t ne0 = 0;
        for (uint32_t d = 0; d < ndims; d++) {
            uint64_t ne = 0;
            if (!cur_u64(&c, &ne) || ne == 0 || ne > (uint64_t)size) {
                set_err(err, errsz, "GGUF control vector: invalid tensor dimension");
                rc = -1;
                break;
            }
            if (d == 0) ne0 = ne;
            if (ne > UINT64_MAX / total_el) {
                set_err(err, errsz, "GGUF control vector: tensor size overflow");
                rc = -1;
                break;
            }
            total_el *= ne;
        }
        if (rc < 0) break;
        if (!cur_u32(&c, &ttype) || !cur_u64(&c, &off)) {
            set_err(err, errsz, "GGUF control vector: truncated tensor descriptor");
            rc = -1;
            break;
        }
        char name[257];
        memcpy(name, np, (size_t)nlen);
        name[nlen] = '\0';
        int layer = -1;
        if (parse_direction_layer(name, &layer) < 0) {
            continue; // ignore non-direction metadata tensors if any
        }
        if (layer < 0 || layer >= n_layer) {
            if (err && errsz) snprintf(err, errsz, "GGUF control vector: tensor %s exceeds model layer count %d", name, n_layer);
            rc = -1;
            break;
        }
        if (sv->active[layer]) {
            if (err && errsz) snprintf(err, errsz, "GGUF control vector: duplicate tensor %s", name);
            rc = -1;
            break;
        }
        if (ne0 != (uint64_t)n_embd || total_el != (uint64_t)n_embd) {
            if (err && errsz) snprintf(err, errsz, "GGUF control vector: tensor %s has %llu elements (ne[0]=%llu), expected %d", name, (unsigned long long)total_el, (unsigned long long)ne0, n_embd);
            rc = -1;
            break;
        }
        size_t el_bytes = 0;
        if (ttype == T_F32) el_bytes = 4;
        else if (ttype == T_F16 || ttype == T_BF16) el_bytes = 2;
        else {
            if (err && errsz) snprintf(err, errsz, "GGUF control vector: tensor %s has unsupported type %u (expected F32, F16, or BF16)", name, ttype);
            rc = -1;
            break;
        }
        ts[n_dir++] = (cv_tensor){.layer = layer, .type = ttype, .offset = off, .nbytes = (uint64_t)n_embd * el_bytes};
        sv->active[layer] = 2; // mark seen before data copy
    }
    if (rc < 0) {
        free(ts);
        return -1;
    }
    if (n_dir == 0) {
        free(ts);
        return set_err(err, errsz, "GGUF control vector: no direction.<layer> tensors found");
    }

    const uint64_t hdr_len = (uint64_t)(c.p - buf);
    const uint64_t data_base = (hdr_len + alignment - 1u) & ~(alignment - 1u);
    if (data_base > (uint64_t)size) {
        free(ts);
        return set_err(err, errsz, "GGUF control vector: data section starts past end of file");
    }

    sv->format = STEER_FMT_GGUF;
    sv->site = STEER_SITE_FFN;
    for (int l = 0; l < n_layer; l++) sv->active[l] = 0;

    for (size_t i = 0; i < n_dir; i++) {
        const cv_tensor *t = &ts[i];
        if (t->offset > (uint64_t)size - data_base || t->nbytes > (uint64_t)size - data_base - t->offset) {
            if (err && errsz) snprintf(err, errsz, "GGUF control vector: tensor direction.%d extends past end of file", t->layer);
            free(ts);
            return -1;
        }
        if (layer_first >= 0 && t->layer < layer_first) continue;
        if (layer_last >= 0 && t->layer > layer_last) continue;

        const uint8_t *src = buf + data_base + t->offset;
        float *dst = sv->vecs + (size_t)t->layer * (size_t)n_embd;
        for (int j = 0; j < n_embd; j++) {
            float v = 0;
            if (t->type == T_F32) {
                memcpy(&v, src + (size_t)j * 4, 4);
            } else if (t->type == T_F16) {
                uint16_t h = 0;
                memcpy(&h, src + (size_t)j * 2, 2);
                v = fp16_to_f32(h);
            } else {
                uint16_t b = 0;
                memcpy(&b, src + (size_t)j * 2, 2);
                v = bf16_to_f32(b);
            }
            if (!isfinite(v)) {
                if (err && errsz) snprintf(err, errsz, "GGUF control vector: non-finite value in direction.%d[%d]", t->layer, j);
                free(ts);
                return -1;
            }
            dst[j] = v;
        }
        sv->active[t->layer] = 1;
    }
    free(ts);
    return 0;
}

steer_vec *steer_load(const char *path, int n_layer, int n_embd, int mode, int layer_first, int layer_last, char *err, size_t errsz) {
    if (!path || !*path) { set_err(err, errsz, "steering file path is empty"); return NULL; }
    if (n_layer <= 0 || n_embd <= 0) { set_err(err, errsz, "invalid model dimensions for steering"); return NULL; }
    if (mode != STEER_ADD && mode != STEER_PROJECT) { set_err(err, errsz, "invalid steering mode (expected add or project)"); return NULL; }
    if ((layer_first >= 0 && layer_last >= 0 && layer_first > layer_last) || layer_first >= n_layer) {
        if (err && errsz) snprintf(err, errsz, "invalid steering layer range %d-%d for model with %d layers", layer_first, layer_last, n_layer);
        return NULL;
    }

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (err && errsz) snprintf(err, errsz, "cannot open steering file %s: %s", path, strerror(errno));
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 4) {
        close(fd);
        if (err && errsz) snprintf(err, errsz, "steering file %s is empty or unreadable", path);
        return NULL;
    }
    // Cap at 512 MiB to prevent runaway allocations on accidental bad path.
    if ((uint64_t)st.st_size > (512ull << 20)) {
        close(fd);
        if (err && errsz) snprintf(err, errsz, "steering file %s is too large (%lld bytes)", path, (long long)st.st_size);
        return NULL;
    }
    const size_t fsz = (size_t)st.st_size;
    uint8_t *buf = xmalloc(fsz);
    size_t got = 0;
    while (got < fsz) {
        ssize_t r = read(fd, buf + got, fsz - got);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            close(fd);
            free(buf);
            if (err && errsz) snprintf(err, errsz, "failed reading steering file %s", path);
            return NULL;
        }
        got += (size_t)r;
    }
    close(fd);

    steer_vec *sv = xcalloc(1, sizeof *sv);
    sv->n_layer = n_layer;
    sv->n_embd = n_embd;
    sv->mode = mode;
    sv->layer_first = layer_first;
    sv->layer_last = layer_last;
    sv->active = xcalloc((size_t)n_layer, 1);
    sv->vecs = xcalloc((size_t)n_layer * (size_t)n_embd, sizeof(float));

    steer_sha256(buf, fsz, sv->file_sha256);
    to_hex(sv->file_sha256, sv->file_sha256_hex);

    int rc = -1;
    if (!memcmp(buf, "GGUF", 4)) {
        rc = load_gguf_cv(buf, fsz, n_layer, n_embd, layer_first, layer_last, sv, err, errsz);
    } else if (!memcmp(buf, "SLVS", 4)) {
        rc = load_raw_slvs(buf, fsz, n_layer, n_embd, layer_first, layer_last, sv, err, errsz);
    } else {
        set_err(err, errsz, "steering file is neither GGUF (control vector) nor raw SLVS format");
    }
    free(buf);
    if (rc < 0) {
        steer_free(sv);
        return NULL;
    }

    int count = 0;
    for (int l = 0; l < n_layer; l++) {
        if (!sv->active[l]) continue;
        float *v = sv->vecs + (size_t)l * (size_t)n_embd;
        if (mode == STEER_PROJECT) {
            double ss = 0.0;
            for (int j = 0; j < n_embd; j++) ss += (double)v[j] * (double)v[j];
            const double norm = sqrt(ss);
            if (!(norm > 1e-12)) {
                // Zero-norm vector is safely skipped (no-op, no NaN).
                sv->active[l] = 0;
                memset(v, 0, (size_t)n_embd * sizeof(float));
                continue;
            }
            const double inv = 1.0 / norm;
            for (int j = 0; j < n_embd; j++) v[j] = (float)((double)v[j] * inv);
        }
        count++;
    }
    sv->active_count = count;
    return sv;
}

void steer_free(steer_vec *sv) {
    if (!sv) return;
    free(sv->active);
    free(sv->vecs);
    free(sv);
}

int steer_n_layer(const steer_vec *sv) { return sv ? sv->n_layer : 0; }
int steer_n_embd(const steer_vec *sv) { return sv ? sv->n_embd : 0; }
int steer_mode(const steer_vec *sv) { return sv ? sv->mode : STEER_ADD; }
int steer_format(const steer_vec *sv) { return sv ? sv->format : -1; }
int steer_site(const steer_vec *sv) { return sv ? sv->site : STEER_SITE_FFN; }
int steer_layer_first(const steer_vec *sv) { return sv ? sv->layer_first : -1; }
int steer_layer_last(const steer_vec *sv) { return sv ? sv->layer_last : -1; }
int steer_active_count(const steer_vec *sv) { return sv ? sv->active_count : 0; }
const char *steer_file_sha256(const steer_vec *sv) { return sv ? sv->file_sha256_hex : ""; }

int steer_layer_active(const steer_vec *sv, int layer, float scale) {
    if (!sv || scale == 0.0f || layer < 0 || layer >= sv->n_layer) return 0;
    return sv->active[layer] != 0;
}

const float *steer_layer_vec(const steer_vec *sv, int layer) {
    if (!sv || layer < 0 || layer >= sv->n_layer || !sv->active[layer]) return NULL;
    return sv->vecs + (size_t)layer * (size_t)sv->n_embd;
}

const float *steer_all_vecs(const steer_vec *sv) {
    return sv ? sv->vecs : NULL;
}

void steer_apply_cpu(const float *vec, int mode, float scale, float *h, int n_rows, int n_embd) {
    if (!vec || scale == 0.0f || !h || n_rows <= 0 || n_embd <= 0) return;
    if (mode == STEER_ADD) {
        for (int r = 0; r < n_rows; r++) {
            float *row = h + (size_t)r * (size_t)n_embd;
            for (int j = 0; j < n_embd; j++) {
                const float p = scale * vec[j];
                row[j] += p;
            }
        }
        return;
    }
    // STEER_PROJECT: fixed STEER_DOT_LANES summation order matching src/sycl/kernels_steer.cpp.
    for (int r = 0; r < n_rows; r++) {
        float *row = h + (size_t)r * (size_t)n_embd;
        float part[STEER_DOT_LANES];
        for (int l = 0; l < STEER_DOT_LANES; l++) {
            float acc = 0.0f;
            for (int j = l; j < n_embd; j += STEER_DOT_LANES) {
                const float p = vec[j] * row[j];
                acc += p;
            }
            part[l] = acc;
        }
        float dot = 0.0f;
        for (int l = 0; l < STEER_DOT_LANES; l++) dot += part[l];
        const float coef = scale * dot;
        for (int j = 0; j < n_embd; j++) {
            const float p = coef * vec[j];
            row[j] -= p;
        }
    }
}

static void put_u32_le(uint8_t out[4], uint32_t v) {
    out[0] = (uint8_t)(v & 0xffu);
    out[1] = (uint8_t)((v >> 8) & 0xffu);
    out[2] = (uint8_t)((v >> 16) & 0xffu);
    out[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void steer_fp_digest(const steer_vec *sv, float scale, uint8_t digest[32]) {
    sha256_ctx c;
    sha256_init(&c);
    sha256_update(&c, sv->file_sha256, 32);
    // Canonicalize -0.0f to +0.0f (and scale == 0.0f already skipped by caller).
    float cs = (scale == 0.0f) ? 0.0f : scale;
    uint32_t sb = 0;
    memcpy(&sb, &cs, 4);
    uint8_t meta[20];
    put_u32_le(meta + 0, (uint32_t)sv->mode);
    put_u32_le(meta + 4, sb);
    put_u32_le(meta + 8, (uint32_t)sv->layer_first);
    put_u32_le(meta + 12, (uint32_t)sv->layer_last);
    put_u32_le(meta + 16, (uint32_t)sv->site);
    sha256_update(&c, meta, sizeof meta);
    sha256_final(&c, digest);
}

void steer_fingerprint(const steer_vec *sv, float scale, char out_hex[65]) {
    if (!sv || scale == 0.0f || sv->active_count == 0) {
        out_hex[0] = '\0';
        return;
    }
    uint8_t d[32];
    steer_fp_digest(sv, scale, d);
    to_hex(d, out_hex);
}

uint64_t steer_fingerprint_u64(const steer_vec *sv, float scale) {
    if (!sv || scale == 0.0f || sv->active_count == 0) return 0;
    uint8_t d[32];
    steer_fp_digest(sv, scale, d);
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)d[i] << (i * 8);
    return v;
}
