#define _POSIX_C_SOURCE 200809L
#include "mmproj.h"
#include "vision/mmproj_internal.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

/* ---- Tiny GGUF v3 writer for synthetic & refusal tests ---- */

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
} wbuf;

static void wb_reserve(wbuf *b, size_t extra) {
    if (b->len + extra <= b->cap) return;
    size_t nc = b->cap ? b->cap * 2 : 4096;
    while (nc < b->len + extra) nc *= 2;
    uint8_t *p = (uint8_t *)realloc(b->buf, nc);
    assert(p != NULL);
    b->buf = p;
    b->cap = nc;
}

static void wb_bytes(wbuf *b, const void *p, size_t n) {
    wb_reserve(b, n);
    if (n > 0) memcpy(b->buf + b->len, p, n);
    b->len += n;
}

static void wb_u8(wbuf *b, uint8_t v)   { wb_bytes(b, &v, 1); }
static void wb_u32(wbuf *b, uint32_t v) { wb_bytes(b, &v, 4); }
static void wb_u64(wbuf *b, uint64_t v) { wb_bytes(b, &v, 8); }
static void wb_f32(wbuf *b, float v)    { wb_bytes(b, &v, 4); }

static void wb_str(wbuf *b, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    wb_u64(b, n);
    wb_bytes(b, s, (size_t)n);
}

static void wb_kv_str(wbuf *b, const char *k, const char *v) {
    wb_str(b, k); wb_u32(b, 8); wb_str(b, v);
}
static void wb_kv_u32(wbuf *b, const char *k, uint32_t v) {
    wb_str(b, k); wb_u32(b, 4); wb_u32(b, v);
}
static void wb_kv_f32(wbuf *b, const char *k, float v) {
    wb_str(b, k); wb_u32(b, 6); wb_f32(b, v);
}
static void wb_kv_bool(wbuf *b, const char *k, uint8_t v) {
    wb_str(b, k); wb_u32(b, 7); wb_u8(b, v);
}
static void wb_kv_f32_arr(wbuf *b, const char *k, const float *v, uint64_t n) {
    wb_str(b, k); wb_u32(b, 9); wb_u32(b, 6); wb_u64(b, n);
    wb_bytes(b, v, (size_t)n * 4);
}

static void wb_align(wbuf *b, size_t a) {
    size_t rem = b->len % a;
    if (rem) {
        size_t pad = a - rem;
        wb_reserve(b, pad);
        memset(b->buf + b->len, 0, pad);
        b->len += pad;
    }
}

static uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rb = 0x7fffu + lsb;
    return (uint16_t)((u + rb) >> 16);
}

typedef struct {
    char name[64];
    int n_dims;
    int64_t ne[4];
    uint32_t type;
    float *f32;
    size_t n_el;
    uint64_t offset;
} syn_tensor;

typedef struct {
    syn_tensor *t;
    int n;
    int cap;
} syn_list;

static float det_rand(uint64_t *rng, float scale) {
    *rng = *rng * 6364136223846793005ull + 1442695040888963407ull;
    int32_t s = (int32_t)((*rng >> 40) & 0xFFFFu) - 32768;
    return ((float)s / 32768.0f) * scale;
}

static void sl_add(syn_list *sl, const char *name, int n_dims,
                   int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
                   uint32_t type, uint64_t *rng, float scale, float bias_val) {
    if (sl->n == sl->cap) {
        sl->cap = sl->cap ? sl->cap * 2 : 64;
        sl->t = (syn_tensor *)realloc(sl->t, (size_t)sl->cap * sizeof(*sl->t));
        assert(sl->t != NULL);
    }
    syn_tensor *st = &sl->t[sl->n++];
    memset(st, 0, sizeof(*st));
    snprintf(st->name, sizeof(st->name), "%s", name);
    st->n_dims = n_dims;
    st->ne[0] = ne0; st->ne[1] = ne1; st->ne[2] = ne2; st->ne[3] = ne3;
    st->type = type;
    st->n_el = (size_t)ne0 * (size_t)ne1 * (size_t)ne2 * (size_t)ne3;
    st->f32 = (float *)malloc(st->n_el * sizeof(float));
    assert(st->f32 != NULL);
    for (size_t i = 0; i < st->n_el; i++) {
        st->f32[i] = bias_val + det_rand(rng, scale);
    }
}

static void sl_free(syn_list *sl) {
    for (int i = 0; i < sl->n; i++) free(sl->t[i].f32);
    free(sl->t);
    memset(sl, 0, sizeof(*sl));
}

static const syn_tensor *sl_find(const syn_list *sl, const char *name) {
    for (int i = 0; i < sl->n; i++) {
        if (strcmp(sl->t[i].name, name) == 0) return &sl->t[i];
    }
    assert(0 && "missing synthetic tensor");
    return NULL;
}

typedef struct {
    int n_layer;
    int D;
    int n_ff;
    int n_head;
    int d_head;
    int patch;
    int merge;
    int proj;
    int pos_side;
    float eps;
    int use_bf16;
} syn_cfg;

static void build_syn_tensors(const syn_cfg *cfg, syn_list *sl, uint64_t seed) {
    memset(sl, 0, sizeof(*sl));
    uint64_t rng = seed;
    const uint32_t mat_t = cfg->use_bf16 ? MMPROJ_GGUF_BF16 : MMPROJ_GGUF_F32;
    const int D = cfg->D;
    const int P = cfg->patch;
    const int M = cfg->merge;
    const int MD = D * M * M;

    sl_add(sl, "v.patch_embd.weight",   4, P, P, 3, D, MMPROJ_GGUF_F32, &rng, 0.1f, 0.0f);
    sl_add(sl, "v.patch_embd.weight.1", 4, P, P, 3, D, MMPROJ_GGUF_F32, &rng, 0.1f, 0.0f);
    sl_add(sl, "v.patch_embd.bias",     1, D, 1, 1, 1, MMPROJ_GGUF_F32, &rng, 0.05f, 0.0f);
    sl_add(sl, "v.position_embd.weight",2, D, (int64_t)cfg->pos_side * cfg->pos_side, 1, 1, MMPROJ_GGUF_F32, &rng, 0.05f, 0.0f);
    sl_add(sl, "v.post_ln.weight",      1, D, 1, 1, 1, MMPROJ_GGUF_F32, &rng, 0.1f, 1.0f);
    sl_add(sl, "v.post_ln.bias",        1, D, 1, 1, 1, MMPROJ_GGUF_F32, &rng, 0.05f, 0.0f);
    sl_add(sl, "mm.0.weight",           2, MD, MD, 1, 1, mat_t, &rng, 0.08f, 0.0f);
    sl_add(sl, "mm.0.bias",             1, MD, 1, 1, 1, MMPROJ_GGUF_F32, &rng, 0.05f, 0.0f);
    sl_add(sl, "mm.2.weight",           2, MD, cfg->proj, 1, 1, mat_t, &rng, 0.08f, 0.0f);
    sl_add(sl, "mm.2.bias",             1, cfg->proj, 1, 1, 1, MMPROJ_GGUF_F32, &rng, 0.05f, 0.0f);

    for (int il = 0; il < cfg->n_layer; il++) {
        char name[64];
        snprintf(name, sizeof(name), "v.blk.%d.ln1.weight", il);
        sl_add(sl, name, 1, D, 1, 1, 1, MMPROJ_GGUF_F32, &rng, 0.1f, 1.0f);
        snprintf(name, sizeof(name), "v.blk.%d.ln1.bias", il);
        sl_add(sl, name, 1, D, 1, 1, 1, MMPROJ_GGUF_F32, &rng, 0.05f, 0.0f);
        snprintf(name, sizeof(name), "v.blk.%d.attn_qkv.weight", il);
        sl_add(sl, name, 2, D, 3 * D, 1, 1, mat_t, &rng, 0.1f, 0.0f);
        snprintf(name, sizeof(name), "v.blk.%d.attn_qkv.bias", il);
        sl_add(sl, name, 1, 3 * D, 1, 1, 1, MMPROJ_GGUF_F32, &rng, 0.05f, 0.0f);
        snprintf(name, sizeof(name), "v.blk.%d.attn_out.weight", il);
        sl_add(sl, name, 2, D, D, 1, 1, mat_t, &rng, 0.1f, 0.0f);
        snprintf(name, sizeof(name), "v.blk.%d.attn_out.bias", il);
        sl_add(sl, name, 1, D, 1, 1, 1, MMPROJ_GGUF_F32, &rng, 0.05f, 0.0f);
        snprintf(name, sizeof(name), "v.blk.%d.ln2.weight", il);
        sl_add(sl, name, 1, D, 1, 1, 1, MMPROJ_GGUF_F32, &rng, 0.1f, 1.0f);
        snprintf(name, sizeof(name), "v.blk.%d.ln2.bias", il);
        sl_add(sl, name, 1, D, 1, 1, 1, MMPROJ_GGUF_F32, &rng, 0.05f, 0.0f);
        snprintf(name, sizeof(name), "v.blk.%d.ffn_up.weight", il);
        sl_add(sl, name, 2, D, cfg->n_ff, 1, 1, mat_t, &rng, 0.1f, 0.0f);
        snprintf(name, sizeof(name), "v.blk.%d.ffn_up.bias", il);
        sl_add(sl, name, 1, cfg->n_ff, 1, 1, 1, MMPROJ_GGUF_F32, &rng, 0.05f, 0.0f);
        snprintf(name, sizeof(name), "v.blk.%d.ffn_down.weight", il);
        sl_add(sl, name, 2, cfg->n_ff, D, 1, 1, mat_t, &rng, 0.1f, 0.0f);
        snprintf(name, sizeof(name), "v.blk.%d.ffn_down.bias", il);
        sl_add(sl, name, 1, D, 1, 1, 1, MMPROJ_GGUF_F32, &rng, 0.05f, 0.0f);
    }
}

static void write_syn_gguf(const char *path, const syn_cfg *cfg, const syn_list *sl,
                           const char *arch, const char *ptype,
                           const char *skip_tensor, const char *corrupt_shape_tensor) {
    wbuf hdr = {0}, data = {0};
    const float ms[3] = {0.5f, 0.5f, 0.5f};

    int n_out_t = 0;
    for (int i = 0; i < sl->n; i++) {
        if (skip_tensor && strcmp(sl->t[i].name, skip_tensor) == 0) continue;
        n_out_t++;
    }

    wb_u32(&hdr, 0x46554747u); /* "GGUF" */
    wb_u32(&hdr, 3u);
    wb_u64(&hdr, (uint64_t)n_out_t);
    wb_u64(&hdr, 16u);

    wb_kv_str(&hdr, "general.architecture", arch);
    wb_kv_str(&hdr, "general.type", "mmproj");
    wb_kv_bool(&hdr, "clip.has_vision_encoder", 1);
    wb_kv_u32(&hdr, "clip.vision.projection_dim", (uint32_t)cfg->proj);
    wb_kv_u32(&hdr, "clip.vision.image_size", (uint32_t)(cfg->pos_side * cfg->patch));
    wb_kv_u32(&hdr, "clip.vision.patch_size", (uint32_t)cfg->patch);
    wb_kv_u32(&hdr, "clip.vision.embedding_length", (uint32_t)cfg->D);
    wb_kv_u32(&hdr, "clip.vision.feed_forward_length", (uint32_t)cfg->n_ff);
    wb_kv_u32(&hdr, "clip.vision.block_count", (uint32_t)cfg->n_layer);
    wb_kv_u32(&hdr, "clip.vision.attention.head_count", (uint32_t)cfg->n_head);
    wb_kv_f32_arr(&hdr, "clip.vision.image_mean", ms, 3);
    wb_kv_f32_arr(&hdr, "clip.vision.image_std", ms, 3);
    wb_kv_str(&hdr, "clip.projector_type", ptype);
    wb_kv_bool(&hdr, "clip.use_gelu", 1);
    wb_kv_u32(&hdr, "clip.vision.spatial_merge_size", (uint32_t)cfg->merge);
    wb_kv_f32(&hdr, "clip.vision.attention.layer_norm_epsilon", cfg->eps);
    /* note: kv count above = 16 */

    for (int i = 0; i < sl->n; i++) {
        const syn_tensor *st = &sl->t[i];
        if (skip_tensor && strcmp(st->name, skip_tensor) == 0) continue;
        wb_align(&data, 32);
        uint64_t off = (uint64_t)data.len;
        if (st->type == MMPROJ_GGUF_BF16) {
            for (size_t k = 0; k < st->n_el; k++) {
                uint16_t b = f32_to_bf16_rn(st->f32[k]);
                wb_bytes(&data, &b, 2);
            }
        } else {
            wb_bytes(&data, st->f32, st->n_el * 4);
        }

        wb_str(&hdr, st->name);
        wb_u32(&hdr, (uint32_t)st->n_dims);
        for (int d = 0; d < st->n_dims; d++) {
            int64_t dim = st->ne[d];
            if (corrupt_shape_tensor && strcmp(st->name, corrupt_shape_tensor) == 0 && d == 0) {
                dim += 1;
            }
            wb_u64(&hdr, (uint64_t)dim);
        }
        wb_u32(&hdr, st->type);
        wb_u64(&hdr, off);
    }
    wb_align(&hdr, 32);

    FILE *fp = fopen(path, "wb");
    assert(fp != NULL);
    assert(fwrite(hdr.buf, 1, hdr.len, fp) == hdr.len);
    assert(fwrite(data.buf, 1, data.len, fp) == data.len);
    fclose(fp);
    free(hdr.buf);
    free(data.buf);
}

/* ---- Independent naive reference for Vision RoPE (direct from ggml ops.cpp) ---- */

static void ref_mrope_cache_init(int64_t p_t, int64_t p_h, int64_t p_w, int64_t p_e,
                                 const int sections[4], int ne0, float freq_base, float *cache) {
    int n_dims = ne0 / 2;
    float theta_scale = powf(freq_base, -2.0f / (float)n_dims);
    float theta_t = (float)p_t;
    float theta_h = (float)p_h;
    float theta_w = (float)p_w;
    float theta_e = (float)p_e;
    int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    int sec_w = sections[0] + sections[1];
    int sec_e = sec_w + sections[2];
    for (int i0 = 0; i0 < ne0; i0 += 2) {
        int sector = (i0 / 2) % sect_dims;
        if (sector == 0) theta_t = (float)p_t;
        else if (sector == sections[0]) theta_h = (float)p_h;
        else if (sector == sec_w) theta_w = (float)p_w;
        else if (sector == sec_e) theta_e = (float)p_e;
        float theta = theta_t;
        if (sector >= sections[0] && sector < sec_w) theta = theta_h;
        else if (sector >= sec_w && sector < sec_e) theta = theta_w;
        else if (sector >= sec_e) theta = theta_e;
        cache[i0 + 0] = cosf(theta);
        cache[i0 + 1] = sinf(theta);
        theta_t *= theta_scale;
        theta_h *= theta_scale;
        theta_w *= theta_scale;
        theta_e *= theta_scale;
    }
}

static void ref_rotate_pairs(int n, int n_offset, const float *cache, const float *src, float *dst) {
    for (int i0 = 0; i0 < n; i0 += 2) {
        int ic = i0 / 2;
        float c = cache[i0 + 0];
        float s = cache[i0 + 1];
        float x0 = src[ic];
        float x1 = src[ic + n_offset];
        dst[ic]            = x0 * c - x1 * s;
        dst[ic + n_offset] = x0 * s + x1 * c;
    }
}

/* ---- Independent naive reference forward on already-exact-size RGB image ---- */

static float bf16_rt(float f, int use_bf16) {
    if (!use_bf16) return f;
    return mmproj_bf16_to_f32(f32_to_bf16_rn(f));
}

static void naive_ln(const float *x, const float *w, const float *b, float *y, int M, int D, float eps) {
    for (int m = 0; m < M; m++) {
        double sum = 0.0;
        for (int d = 0; d < D; d++) sum += (double)x[m * D + d];
        double mean = sum / (double)D;
        double var = 0.0;
        for (int d = 0; d < D; d++) {
            double df = (double)x[m * D + d] - mean;
            var += df * df;
        }
        float inv = 1.0f / sqrtf((float)(var / (double)D) + eps);
        for (int d = 0; d < D; d++) {
            y[m * D + d] = (x[m * D + d] - (float)mean) * inv * w[d] + b[d];
        }
    }
}

static void naive_lin(const float *x, const float *w, const float *b, float *y,
                      int M, int K, int N, int use_bf16, int gelu) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double acc = b[n];
            for (int k = 0; k < K; k++) {
                acc += (double)x[m * K + k] * (double)bf16_rt(w[n * K + k], use_bf16);
            }
            float v = (float)acc;
            if (gelu) v = 0.5f * v * (1.0f + tanhf(0.7978845608f * v * (1.0f + 0.044715f * v * v)));
            y[m * N + n] = v;
        }
    }
}

static void naive_forward(const syn_cfg *cfg, const syn_list *sl, const uint8_t *rgb, int W, int H, float *out) {
    const int D = cfg->D, P = cfg->patch, M = cfg->merge;
    const int pw = W / P, ph = H / P;
    const int gw = pw / M, gh = ph / M;
    const int n_pos = pw * ph;
    const int n_tok = gw * gh;
    const int MD = D * M * M;
    const int side = cfg->pos_side;

    const float *pw0 = sl_find(sl, "v.patch_embd.weight")->f32;
    const float *pw1 = sl_find(sl, "v.patch_embd.weight.1")->f32;
    const float *pb  = sl_find(sl, "v.patch_embd.bias")->f32;
    const float *pe  = sl_find(sl, "v.position_embd.weight")->f32;

    float *x = (float *)calloc((size_t)n_pos * (size_t)D, sizeof(float));
    int *py_arr = (int *)malloc((size_t)n_pos * sizeof(int));
    int *px_arr = (int *)malloc((size_t)n_pos * sizeof(int));
    assert(x && py_arr && px_arr);

    float sf_x = (pw > 1 && side > 1) ? (float)(pw - 1) / (float)(side - 1) : (float)pw / (float)side;
    float sf_y = (ph > 1 && side > 1) ? (float)(ph - 1) / (float)(side - 1) : (float)ph / (float)side;

    int idx = 0;
    for (int ty = 0; ty < gh; ty++) {
        for (int tx = 0; tx < gw; tx++) {
            for (int dy = 0; dy < M; dy++) {
                for (int dx = 0; dx < M; dx++) {
                    int py = ty * M + dy;
                    int px = tx * M + dx;
                    py_arr[idx] = py;
                    px_arr[idx] = px;
                    for (int d = 0; d < D; d++) {
                        double acc = pb[d];
                        for (int c = 0; c < 3; c++) {
                            for (int ky = 0; ky < P; ky++) {
                                for (int kx = 0; kx < P; kx++) {
                                    float pix = ((float)rgb[((py * P + ky) * W + (px * P + kx)) * 3 + c] / 255.0f - 0.5f) / 0.5f;
                                    size_t wi = ((size_t)d * 3u + (size_t)c) * (size_t)(P * P) + (size_t)(ky * P + kx);
                                    acc += (double)pix * (double)(pw0[wi] + pw1[wi]);
                                }
                            }
                        }
                        if (pw == side && ph == side) {
                            acc += pe[(py * side + px) * D + d];
                        } else {
                            float fy = (float)py / sf_y, fx = (float)px / sf_x;
                            int y0 = (int)floorf(fy), x0 = (int)floorf(fx);
                            int y1 = y0 + 1, x1 = x0 + 1;
                            if (y0 < 0) y0 = 0;
                            if (y0 >= side) y0 = side - 1;
                            if (y1 < 0) y1 = 0;
                            if (y1 >= side) y1 = side - 1;
                            if (x0 < 0) x0 = 0;
                            if (x0 >= side) x0 = side - 1;
                            if (x1 < 0) x1 = 0;
                            if (x1 >= side) x1 = side - 1;
                            float wy = fy - (float)y0, wx = fx - (float)x0;
                            if (wy < 0) wy = 0;
                            if (wy > 1) wy = 1;
                            if (wx < 0) wx = 0;
                            if (wx > 1) wx = 1;
                            float a = pe[(y0 * side + x0) * D + d];
                            float b = pe[(y0 * side + x1) * D + d];
                            float c = pe[(y1 * side + x0) * D + d];
                            float e = pe[(y1 * side + x1) * D + d];
                            acc += a * (1 - wx) * (1 - wy) + b * wx * (1 - wy) + c * (1 - wx) * wy + e * wx * wy;
                        }
                        x[idx * D + d] = (float)acc;
                    }
                    idx++;
                }
            }
        }
    }

    float *norm = (float *)malloc((size_t)n_pos * (size_t)D * sizeof(float));
    float *qkv  = (float *)malloc((size_t)n_pos * (size_t)(3 * D) * sizeof(float));
    float *attn = (float *)malloc((size_t)n_pos * (size_t)D * sizeof(float));
    float *proj = (float *)malloc((size_t)n_pos * (size_t)D * sizeof(float));
    float *ffn  = (float *)malloc((size_t)n_pos * (size_t)cfg->n_ff * sizeof(float));
    float *rcache = (float *)malloc((size_t)cfg->d_head * sizeof(float));
    float *sc   = (float *)malloc((size_t)n_pos * sizeof(float));
    const int sects[4] = {cfg->d_head / 4, cfg->d_head / 4, cfg->d_head / 4, cfg->d_head / 4};

    for (int il = 0; il < cfg->n_layer; il++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "v.blk.%d.ln1.weight", il); const float *ln1w = sl_find(sl, nm)->f32;
        snprintf(nm, sizeof(nm), "v.blk.%d.ln1.bias", il);   const float *ln1b = sl_find(sl, nm)->f32;
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_qkv.weight", il); const float *qkvw = sl_find(sl, nm)->f32;
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_qkv.bias", il);   const float *qkvb = sl_find(sl, nm)->f32;
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_out.weight", il); const float *ow = sl_find(sl, nm)->f32;
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_out.bias", il);   const float *ob = sl_find(sl, nm)->f32;
        snprintf(nm, sizeof(nm), "v.blk.%d.ln2.weight", il); const float *ln2w = sl_find(sl, nm)->f32;
        snprintf(nm, sizeof(nm), "v.blk.%d.ln2.bias", il);   const float *ln2b = sl_find(sl, nm)->f32;
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_up.weight", il);   const float *upw = sl_find(sl, nm)->f32;
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_up.bias", il);     const float *upb = sl_find(sl, nm)->f32;
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_down.weight", il); const float *dnw = sl_find(sl, nm)->f32;
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_down.bias", il);   const float *dnb = sl_find(sl, nm)->f32;

        naive_ln(x, ln1w, ln1b, norm, n_pos, D, cfg->eps);
        naive_lin(norm, qkvw, qkvb, qkv, n_pos, D, 3 * D, cfg->use_bf16, 0);
        for (int p = 0; p < n_pos; p++) {
            ref_mrope_cache_init(py_arr[p], px_arr[p], py_arr[p], px_arr[p], sects, cfg->d_head, 10000.0f, rcache);
            for (int h = 0; h < cfg->n_head; h++) {
                float *qh = qkv + p * 3 * D + h * cfg->d_head;
                float *kh = qkv + p * 3 * D + D + h * cfg->d_head;
                ref_rotate_pairs(cfg->d_head, cfg->d_head / 2, rcache, qh, qh);
                ref_rotate_pairs(cfg->d_head, cfg->d_head / 2, rcache, kh, kh);
            }
        }
        float scale = 1.0f / sqrtf((float)cfg->d_head);
        for (int h = 0; h < cfg->n_head; h++) {
            for (int q = 0; q < n_pos; q++) {
                float mx = -1e30f;
                for (int k = 0; k < n_pos; k++) {
                    double dot = 0.0;
                    for (int d = 0; d < cfg->d_head; d++) {
                        dot += (double)qkv[q * 3 * D + h * cfg->d_head + d] *
                               (double)qkv[k * 3 * D + D + h * cfg->d_head + d];
                    }
                    sc[k] = (float)dot * scale;
                    if (sc[k] > mx) mx = sc[k];
                }
                double sm = 0.0;
                for (int k = 0; k < n_pos; k++) { sc[k] = expf(sc[k] - mx); sm += sc[k]; }
                for (int k = 0; k < n_pos; k++) sc[k] /= (float)sm;
                for (int d = 0; d < cfg->d_head; d++) {
                    double a = 0.0;
                    for (int k = 0; k < n_pos; k++) a += (double)sc[k] * (double)qkv[k * 3 * D + 2 * D + h * cfg->d_head + d];
                    attn[q * D + h * cfg->d_head + d] = (float)a;
                }
            }
        }
        naive_lin(attn, ow, ob, proj, n_pos, D, D, cfg->use_bf16, 0);
        for (int i = 0; i < n_pos * D; i++) x[i] += proj[i];
        naive_ln(x, ln2w, ln2b, norm, n_pos, D, cfg->eps);
        naive_lin(norm, upw, upb, ffn, n_pos, D, cfg->n_ff, cfg->use_bf16, 1);
        naive_lin(ffn, dnw, dnb, proj, n_pos, cfg->n_ff, D, cfg->use_bf16, 0);
        for (int i = 0; i < n_pos * D; i++) x[i] += proj[i];
    }

    naive_ln(x, sl_find(sl, "v.post_ln.weight")->f32, sl_find(sl, "v.post_ln.bias")->f32, norm, n_pos, D, cfg->eps);
    float *mm0 = (float *)malloc((size_t)n_tok * (size_t)MD * sizeof(float));
    naive_lin(norm, sl_find(sl, "mm.0.weight")->f32, sl_find(sl, "mm.0.bias")->f32, mm0, n_tok, MD, MD, cfg->use_bf16, 1);
    naive_lin(mm0, sl_find(sl, "mm.2.weight")->f32, sl_find(sl, "mm.2.bias")->f32, out, n_tok, MD, cfg->proj, cfg->use_bf16, 0);

    free(mm0); free(sc); free(rcache); free(ffn); free(proj); free(attn); free(qkv); free(norm);
    free(px_arr); free(py_arr); free(x);
}

/* ---- Tests ---- */

static void test_smart_resize(void) {
    struct { int iw, ih, ow, oh; } cases[] = {
        { 640,  480,  640, 480 },
        { 1920, 1080, 1024, 576 },
        { 100,  100,  96,  96 },
        { 2000, 300,  1984, 288 },
        { 768,  768,  768, 768 },
        { 10,   10,   64,  64 },
        { 16,   16,   64,  64 },
        { 48,   48,   64,  64 },
        { 512,  512,  512, 512 },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        int ow = 0, oh = 0;
        assert(mmproj_smart_resize_raw(cases[i].iw, cases[i].ih, 32, 56 * 56, 768 * 768, &ow, &oh) == 0);
        assert(ow == cases[i].ow && oh == cases[i].oh);
    }
    int ow = 0, oh = 0;
    assert(mmproj_smart_resize_raw(0, 100, 32, 56 * 56, 768 * 768, &ow, &oh) != 0);
    assert(mmproj_smart_resize_raw(100, -1, 32, 56 * 56, 768 * 768, &ow, &oh) != 0);
    printf("PASS: smart_resize\n");
}

static void test_rope_2d(void) {
    int dims[] = { 8, 72 };
    for (size_t ti = 0; ti < 2; ti++) {
        int d_head = dims[ti];
        int n_dims = d_head / 2;
        int sects[4] = { d_head / 4, d_head / 4, d_head / 4, d_head / 4 };
        int py[4] = { 0, 1, 13, 47 };
        int px[4] = { 0, 5, 29, 46 };
        float cos_t[4 * 36], sin_t[4 * 36];
        mmproj_build_rope_2d(4, d_head, 10000.0f, py, px, cos_t, sin_t);

        for (int p = 0; p < 4; p++) {
            float cache[72];
            ref_mrope_cache_init(py[p], px[p], py[p], px[p], sects, d_head, 10000.0f, cache);
            for (int k = 0; k < n_dims; k++) {
                assert(fabsf(cos_t[p * n_dims + k] - cache[2 * k + 0]) == 0.0f);
                assert(fabsf(sin_t[p * n_dims + k] - cache[2 * k + 1]) == 0.0f);
            }
            float src[72], dst_a[72], dst_b[72];
            for (int d = 0; d < d_head; d++) src[d] = (float)(d * 3 - 17) * 0.07f;
            mmproj_rope_rotate_vec(src, dst_a, d_head, cos_t + p * n_dims, sin_t + p * n_dims);
            ref_rotate_pairs(d_head, n_dims, cache, src, dst_b);
            for (int d = 0; d < d_head; d++) {
                assert(fabsf(dst_a[d] - dst_b[d]) == 0.0f);
            }
        }
    }
    printf("PASS: rope_2d (exact bit match for d_head=8 and d_head=72)\n");
}

static void test_refusals(void) {
    char err[256];
    mmproj_opts opts = mmproj_opts_default();
    opts.min_pixels = 16;
    opts.max_pixels = 65536;

    /* Missing file */
    assert(mmproj_load("/nonexistent/mmproj_does_not_exist.gguf", &opts, err, sizeof(err)) == NULL);
    assert(err[0] != '\0');

    /* Bad magic */
    char tmp[] = "/tmp/test_mmproj_bad_XXXXXX";
    int fd = mkstemp(tmp);
    assert(fd >= 0);
    const char garbage[] = "NOT_A_GGUF_FILE_1234567890";
    assert(write(fd, garbage, sizeof(garbage)) == (ssize_t)sizeof(garbage));
    close(fd);
    assert(mmproj_load(tmp, &opts, err, sizeof(err)) == NULL);

    syn_cfg cfg = { .n_layer = 2, .D = 16, .n_ff = 32, .n_head = 2, .d_head = 8,
                    .patch = 4, .merge = 2, .proj = 12, .pos_side = 4, .eps = 1e-6f, .use_bf16 = 1 };
    syn_list sl;
    build_syn_tensors(&cfg, &sl, 12345ull);

    /* Wrong architecture */
    write_syn_gguf(tmp, &cfg, &sl, "llama", "qwen3vl_merger", NULL, NULL);
    assert(mmproj_load(tmp, &opts, err, sizeof(err)) == NULL);

    /* Wrong projector_type */
    write_syn_gguf(tmp, &cfg, &sl, "clip", "mlp", NULL, NULL);
    assert(mmproj_load(tmp, &opts, err, sizeof(err)) == NULL);

    /* Missing tensor */
    write_syn_gguf(tmp, &cfg, &sl, "clip", "qwen3vl_merger", "v.post_ln.weight", NULL);
    assert(mmproj_load(tmp, &opts, err, sizeof(err)) == NULL);

    /* Wrong shape */
    write_syn_gguf(tmp, &cfg, &sl, "clip", "qwen3vl_merger", NULL, "v.blk.0.attn_out.weight");
    assert(mmproj_load(tmp, &opts, err, sizeof(err)) == NULL);

    /* Bad image bytes */
    uint8_t *rgb = NULL;
    int w = 0, h = 0;
    assert(mmproj_decode_image_mem(garbage, sizeof(garbage), &rgb, &w, &h, err, sizeof(err)) != 0);
    assert(rgb == NULL);

    /* Truncated TIFF must fail cleanly without crashing or stderr chatter */
    const uint8_t bad_tiff[8] = { 'I', 'I', 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00 };
    assert(mmproj_decode_image_mem(bad_tiff, sizeof(bad_tiff), &rgb, &w, &h, err, sizeof(err)) != 0);
    assert(rgb == NULL && err[0] != '\0');

    sl_free(&sl);
    unlink(tmp);
    printf("PASS: refusals\n");
}

static void put_u16(uint8_t *p, uint16_t v, int be) {
    if (be) { p[0] = (uint8_t)(v >> 8); p[1] = (uint8_t)v; }
    else    { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
}

static void put_u32(uint8_t *p, uint32_t v, int be) {
    if (be) {
        p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16);
        p[2] = (uint8_t)(v >> 8);  p[3] = (uint8_t)v;
    } else {
        p[0] = (uint8_t)v;         p[1] = (uint8_t)(v >> 8);
        p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
    }
}

static void put_ifd_entry(uint8_t *p, uint16_t tag, uint16_t type, uint32_t count,
                          uint32_t val, int be) {
    put_u16(p + 0, tag, be);
    put_u16(p + 2, type, be);
    put_u32(p + 4, count, be);
    if (type == 3u && count == 1u) {
        put_u16(p + 8, (uint16_t)val, be);
        put_u16(p + 10, 0u, be);
    } else {
        put_u32(p + 8, val, be);
    }
}

static size_t build_rgb_tiff_2x2(uint8_t *buf, size_t cap, const uint8_t px[12], int be) {
    /* Header(8) + IFD(2 + 8*12 + 4 = 102) + BitsPerSample(6) + Pixels(12) = 128 bytes */
    const uint32_t ifd_off = 8u;
    const uint32_t bps_off = ifd_off + 2u + 8u * 12u + 4u;
    const uint32_t pix_off = bps_off + 6u;
    const uint32_t total   = pix_off + 12u;
    assert(cap >= total);
    memset(buf, 0, total);
    buf[0] = be ? 'M' : 'I';
    buf[1] = be ? 'M' : 'I';
    put_u16(buf + 2, 42u, be);
    put_u32(buf + 4, ifd_off, be);
    put_u16(buf + ifd_off, 8u, be);
    uint8_t *e = buf + ifd_off + 2u;
    put_ifd_entry(e + 0 * 12, 256u, 4u, 1u, 2u, be);      /* ImageWidth = 2 */
    put_ifd_entry(e + 1 * 12, 257u, 4u, 1u, 2u, be);      /* ImageLength = 2 */
    put_ifd_entry(e + 2 * 12, 258u, 3u, 3u, bps_off, be); /* BitsPerSample = 8,8,8 */
    put_ifd_entry(e + 3 * 12, 259u, 3u, 1u, 1u, be);      /* Compression = None */
    put_ifd_entry(e + 4 * 12, 262u, 3u, 1u, 2u, be);      /* Photometric = RGB */
    put_ifd_entry(e + 5 * 12, 273u, 4u, 1u, pix_off, be); /* StripOffsets */
    put_ifd_entry(e + 6 * 12, 277u, 3u, 1u, 3u, be);      /* SamplesPerPixel = 3 */
    put_ifd_entry(e + 7 * 12, 279u, 4u, 1u, 12u, be);     /* StripByteCounts */
    put_u32(e + 8 * 12, 0u, be);
    put_u16(buf + bps_off + 0, 8u, be);
    put_u16(buf + bps_off + 2, 8u, be);
    put_u16(buf + bps_off + 4, 8u, be);
    memcpy(buf + pix_off, px, 12u);
    return total;
}

static uint32_t png_crc32(const uint8_t *data, size_t len) {
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < len; i++) {
        c ^= data[i];
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ ((c & 1u) ? 0xedb88320u : 0u);
    }
    return c ^ 0xffffffffu;
}

static uint32_t png_adler32(const uint8_t *data, size_t len) {
    uint32_t a = 1u, b = 0u;
    for (size_t i = 0; i < len; i++) {
        a = (a + data[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

static size_t png_chunk(uint8_t *dst, const char tag[4], const uint8_t *data, uint32_t len) {
    put_u32(dst, len, 1);
    memcpy(dst + 4, tag, 4);
    if (len > 0) memcpy(dst + 8, data, len);
    uint32_t crc = png_crc32(dst + 4, (size_t)len + 4u);
    put_u32(dst + 8 + len, crc, 1);
    return (size_t)len + 12u;
}

static size_t build_rgb_png_2x2(uint8_t *buf, size_t cap, const uint8_t px[12]) {
    assert(cap >= 128u);
    static const uint8_t sig[8] = { 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a };
    size_t off = 0;
    memcpy(buf + off, sig, 8);
    off += 8;
    uint8_t ihdr[13] = { 0 };
    put_u32(ihdr + 0, 2u, 1);
    put_u32(ihdr + 4, 2u, 1);
    ihdr[8] = 8; /* bit depth */
    ihdr[9] = 2; /* color type RGB */
    off += png_chunk(buf + off, "IHDR", ihdr, 13u);

    /* Two scanlines, each: filter(0) + 2*3 bytes = 7 bytes; total raw = 14 bytes */
    uint8_t raw[14];
    raw[0] = 0;
    memcpy(raw + 1, px, 6);
    raw[7] = 0;
    memcpy(raw + 8, px + 6, 6);

    uint8_t zbuf[2 + 5 + 14 + 4];
    zbuf[0] = 0x78;
    zbuf[1] = 0x01;
    zbuf[2] = 0x01; /* final uncompressed block */
    zbuf[3] = 14;   zbuf[4] = 0;
    zbuf[5] = (uint8_t)(~14u & 0xffu); zbuf[6] = (uint8_t)((~14u >> 8) & 0xffu);
    memcpy(zbuf + 7, raw, 14);
    put_u32(zbuf + 21, png_adler32(raw, 14u), 1);
    off += png_chunk(buf + off, "IDAT", zbuf, (uint32_t)sizeof(zbuf));
    off += png_chunk(buf + off, "IEND", NULL, 0u);
    return off;
}

static void test_image_formats(void) {
    static const uint8_t png_m[8]   = { 0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a };
    static const uint8_t jpg_m[3]   = { 0xff, 0xd8, 0xff };
    static const uint8_t gif87_m[6] = { 'G', 'I', 'F', '8', '7', 'a' };
    static const uint8_t gif89_m[6] = { 'G', 'I', 'F', '8', '9', 'a' };
    static const uint8_t bmp_m[2]   = { 'B', 'M' };
    static const uint8_t webp_m[12] = { 'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'E', 'B', 'P' };
    static const uint8_t tiff_le[4] = { 'I', 'I', 0x2a, 0x00 };
    static const uint8_t tiff_be[4] = { 'M', 'M', 0x00, 0x2a };
    static const uint8_t btf_le[4]  = { 'I', 'I', 0x2b, 0x00 };
    static const uint8_t btf_be[4]  = { 'M', 'M', 0x00, 0x2b };
    static const uint8_t pgm_m[3]   = { 'P', '5', '\n' };
    static const uint8_t ppm_m[3]   = { 'P', '6', ' ' };
    static const uint8_t psd_m[4]   = { '8', 'B', 'P', 'S' };
    static const uint8_t bad_pnm[3] = { 'P', '5', '0' };
    static const uint8_t txt_m[4]   = { 'h', 'i', '!', '\n' };

    assert(strcmp(mmproj_detect_image_mime(png_m, sizeof(png_m)), "image/png") == 0);
    assert(strcmp(mmproj_detect_image_mime(jpg_m, sizeof(jpg_m)), "image/jpeg") == 0);
    assert(strcmp(mmproj_detect_image_mime(gif87_m, sizeof(gif87_m)), "image/gif") == 0);
    assert(strcmp(mmproj_detect_image_mime(gif89_m, sizeof(gif89_m)), "image/gif") == 0);
    assert(strcmp(mmproj_detect_image_mime(bmp_m, sizeof(bmp_m)), "image/bmp") == 0);
    assert(strcmp(mmproj_detect_image_mime(webp_m, sizeof(webp_m)), "image/webp") == 0);
    assert(strcmp(mmproj_detect_image_mime(tiff_le, sizeof(tiff_le)), "image/tiff") == 0);
    assert(strcmp(mmproj_detect_image_mime(tiff_be, sizeof(tiff_be)), "image/tiff") == 0);
    assert(strcmp(mmproj_detect_image_mime(btf_le, sizeof(btf_le)), "image/tiff") == 0);
    assert(strcmp(mmproj_detect_image_mime(btf_be, sizeof(btf_be)), "image/tiff") == 0);
    assert(strcmp(mmproj_detect_image_mime(pgm_m, sizeof(pgm_m)), "image/x-portable-graymap") == 0);
    assert(strcmp(mmproj_detect_image_mime(ppm_m, sizeof(ppm_m)), "image/x-portable-pixmap") == 0);
    assert(strcmp(mmproj_detect_image_mime(psd_m, sizeof(psd_m)), "image/vnd.adobe.photoshop") == 0);
    assert(mmproj_detect_image_mime(bad_pnm, sizeof(bad_pnm)) == NULL);
    assert(mmproj_detect_image_mime(txt_m, sizeof(txt_m)) == NULL);
    assert(mmproj_detect_image_mime(NULL, 0) == NULL);

    /* Asymmetric 2x2 RGB pixels: TL=red, TR=green, BL=blue, BR=(10,20,30) */
    const uint8_t px[12] = {
        255,   0,   0,
          0, 255,   0,
          0,   0, 255,
         10,  20,  30
    };
    char err[256];

    for (int be = 0; be <= 1; be++) {
        uint8_t tiff[160];
        size_t tlen = build_rgb_tiff_2x2(tiff, sizeof(tiff), px, be);
        assert(strcmp(mmproj_detect_image_mime(tiff, tlen), "image/tiff") == 0);
        uint8_t *rgb = NULL;
        int w = 0, h = 0;
        int rc = mmproj_decode_image_mem(tiff, tlen, &rgb, &w, &h, err, sizeof(err));
        assert(rc == 0 && rgb != NULL && w == 2 && h == 2);
        assert(memcmp(rgb, px, sizeof(px)) == 0);
        free(rgb);
    }

    /* Extensionless minimal 2x2 PNG file */
    uint8_t png[160];
    size_t plen = build_rgb_png_2x2(png, sizeof(png), px);
    assert(strcmp(mmproj_detect_image_mime(png, plen), "image/png") == 0);
    char tmp[] = "/tmp/test_mmproj_png_noext_XXXXXX";
    int fd = mkstemp(tmp);
    assert(fd >= 0);
    assert(write(fd, png, plen) == (ssize_t)plen);
    close(fd);
    uint8_t *rgb = NULL;
    int w = 0, h = 0;
    assert(mmproj_decode_image_file(tmp, &rgb, &w, &h, err, sizeof(err)) == 0);
    assert(rgb != NULL && w == 2 && h == 2 && memcmp(rgb, px, sizeof(px)) == 0);
    free(rgb);
    unlink(tmp);

    /* Malformed WebP must fail cleanly via dlopen libwebp or clean unavailable error */
    const uint8_t bad_webp[16] = { 'R', 'I', 'F', 'F', 8, 0, 0, 0, 'W', 'E', 'B', 'P', 'V', 'P', '8', ' ' };
    rgb = NULL;
    err[0] = '\0';
    assert(mmproj_decode_image_mem(bad_webp, sizeof(bad_webp), &rgb, &w, &h, err, sizeof(err)) != 0);
    assert(rgb == NULL && err[0] != '\0');

    /* Truncated magic-byte prefixes must not misidentify or read out of bounds */
    assert(mmproj_detect_image_mime(png_m, 7) == NULL);
    assert(mmproj_detect_image_mime(jpg_m, 2) == NULL);
    assert(mmproj_detect_image_mime(gif87_m, 5) == NULL);
    assert(mmproj_detect_image_mime(bmp_m, 1) == NULL);
    assert(mmproj_detect_image_mime(webp_m, 11) == NULL);
    assert(mmproj_detect_image_mime(tiff_le, 3) == NULL);
    assert(mmproj_detect_image_mime(psd_m, 3) == NULL);
    assert(strcmp(mmproj_detect_image_mime(pgm_m, 2), "image/x-portable-graymap") == 0);

    /* Minimal valid 2x2 uncompressed 24-bit BMP (bottom-up rows, 4-byte row stride) */
    uint8_t bmp[54 + 16];
    memset(bmp, 0, sizeof(bmp));
    bmp[0] = 'B'; bmp[1] = 'M';
    put_u32(bmp + 2, (uint32_t)sizeof(bmp), 0);
    put_u32(bmp + 10, 54u, 0);
    put_u32(bmp + 14, 40u, 0);
    put_u32(bmp + 18, 2u, 0);
    put_u32(bmp + 22, 2u, 0);
    put_u16(bmp + 26, 1u, 0);
    put_u16(bmp + 28, 24u, 0);
    put_u32(bmp + 34, 16u, 0);
    /* Bottom row (y=1): BL=(0,0,255), BR=(10,20,30) in BGR */
    bmp[54 + 0] = 255; bmp[54 + 1] = 0;  bmp[54 + 2] = 0;
    bmp[54 + 3] = 30;  bmp[54 + 4] = 20; bmp[54 + 5] = 10;
    /* Top row (y=0): TL=(255,0,0), TR=(0,255,0) in BGR */
    bmp[54 + 8]  = 0; bmp[54 + 9]  = 0;   bmp[54 + 10] = 255;
    bmp[54 + 11] = 0; bmp[54 + 12] = 255; bmp[54 + 13] = 0;
    rgb = NULL;
    assert(strcmp(mmproj_detect_image_mime(bmp, sizeof(bmp)), "image/bmp") == 0);
    assert(mmproj_decode_image_mem(bmp, sizeof(bmp), &rgb, &w, &h, err, sizeof(err)) == 0);
    assert(rgb != NULL && w == 2 && h == 2 && memcmp(rgb, px, sizeof(px)) == 0);
    free(rgb);

    /* Corrupt/truncated PNG, JPEG, and BMP must fail cleanly without crashing */
    const uint8_t trunc_png[12] = { 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13 };
    const uint8_t trunc_jpg[8]  = { 0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 'J', 'F' };
    const uint8_t trunc_bmp[10] = { 'B', 'M', 0x46, 0, 0, 0, 0, 0, 0, 0 };
    assert(mmproj_decode_image_mem(trunc_png, sizeof(trunc_png), &rgb, &w, &h, err, sizeof(err)) != 0 && rgb == NULL && err[0] != '\0');
    assert(mmproj_decode_image_mem(trunc_jpg, sizeof(trunc_jpg), &rgb, &w, &h, err, sizeof(err)) != 0 && rgb == NULL && err[0] != '\0');
    assert(mmproj_decode_image_mem(trunc_bmp, sizeof(trunc_bmp), &rgb, &w, &h, err, sizeof(err)) != 0 && rgb == NULL && err[0] != '\0');
    assert(mmproj_decode_image_mem(NULL, 0, &rgb, &w, &h, err, sizeof(err)) != 0 && rgb == NULL);
    assert(mmproj_decode_image_file("", &rgb, &w, &h, err, sizeof(err)) != 0 && rgb == NULL);
    assert(mmproj_decode_image_file("/nonexistent/sluice_no_such_image.png", &rgb, &w, &h, err, sizeof(err)) != 0 && rgb == NULL);

    /* Extreme dimension / size-limit refusal (no giant allocation) */
    uint8_t huge_bmp[54];
    memset(huge_bmp, 0, sizeof(huge_bmp));
    huge_bmp[0] = 'B'; huge_bmp[1] = 'M';
    put_u32(huge_bmp + 2, 54u, 0);
    put_u32(huge_bmp + 10, 54u, 0);
    put_u32(huge_bmp + 14, 40u, 0);
    put_u32(huge_bmp + 18, 70000u, 0);
    put_u32(huge_bmp + 22, 70000u, 0);
    put_u16(huge_bmp + 26, 1u, 0);
    put_u16(huge_bmp + 28, 24u, 0);
    assert(mmproj_decode_image_mem(huge_bmp, sizeof(huge_bmp), &rgb, &w, &h, err, sizeof(err)) != 0 && rgb == NULL && err[0] != '\0');

    uint8_t huge_png[33];
    static const uint8_t png_sig[8] = { 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a };
    memcpy(huge_png, png_sig, 8);
    uint8_t huge_ihdr[13] = { 0 };
    put_u32(huge_ihdr + 0, 70000u, 1);
    put_u32(huge_ihdr + 4, 1u, 1);
    huge_ihdr[8] = 8;
    huge_ihdr[9] = 2;
    png_chunk(huge_png + 8, "IHDR", huge_ihdr, 13u);
    assert(mmproj_decode_image_mem(huge_png, sizeof(huge_png), &rgb, &w, &h, err, sizeof(err)) != 0 && rgb == NULL && err[0] != '\0');

    /* Oversized TIFF (20000x20000 > MMPROJ_DL_MAX_DIM=16384 and MMPROJ_DL_MAX_PIXELS=64M) */
    uint8_t huge_tiff[160];
    size_t htlen = build_rgb_tiff_2x2(huge_tiff, sizeof(huge_tiff), px, 0);
    put_ifd_entry(huge_tiff + 10 + 0 * 12, 256u, 4u, 1u, 20000u, 0);
    put_ifd_entry(huge_tiff + 10 + 1 * 12, 257u, 4u, 1u, 20000u, 0);
    assert(mmproj_decode_image_mem(huge_tiff, htlen, &rgb, &w, &h, err, sizeof(err)) != 0 && rgb == NULL && err[0] != '\0');

    /* Resize dimension limits */
    uint8_t dummy_px[12] = { 0 };
    assert(mmproj_resize_bicubic(dummy_px, 2, 2, dummy_px, 65537, 2, err, sizeof(err)) != 0 && err[0] != '\0');
    assert(mmproj_resize_bicubic(dummy_px, 2, 2, dummy_px, 2, 65537, err, sizeof(err)) != 0 && err[0] != '\0');
    assert(mmproj_resize_bicubic(dummy_px, 0, 2, dummy_px, 2, 2, err, sizeof(err)) != 0 && err[0] != '\0');
    assert(mmproj_resize_bicubic(NULL, 2, 2, dummy_px, 2, 2, err, sizeof(err)) != 0 && err[0] != '\0');

    printf("PASS: image_formats (magic bytes, LE+BE TIFF, PNG, BMP, truncations, dim limits)\n");
}

static void test_synthetic_oracle(int use_bf16) {
    syn_cfg cfg = { .n_layer = 2, .D = 16, .n_ff = 32, .n_head = 2, .d_head = 8,
                    .patch = 4, .merge = 2, .proj = 12, .pos_side = 4, .eps = 1e-6f,
                    .use_bf16 = use_bf16 };
    syn_list sl;
    build_syn_tensors(&cfg, &sl, 0xCAFEBABE1234ull);

    char tmp[] = "/tmp/test_mmproj_syn_XXXXXX";
    int fd = mkstemp(tmp);
    assert(fd >= 0);
    close(fd);
    write_syn_gguf(tmp, &cfg, &sl, "clip", "qwen3vl_merger", NULL, NULL);

    /* Test both exact square (16x16 == pos_side*patch) and interpolated non-square (24x16) */
    int sizes[2][2] = { { 16, 16 }, { 24, 16 } };
    for (int si = 0; si < 2; si++) {
        int W = sizes[si][0], H = sizes[si][1];
        uint8_t *rgb = (uint8_t *)malloc((size_t)W * (size_t)H * 3u);
        for (int i = 0; i < W * H * 3; i++) rgb[i] = (uint8_t)((i * 37 + si * 19 + 13) & 0xFF);

        float ref_out[64 * 12];
        naive_forward(&cfg, &sl, rgb, W, H, ref_out);

        for (int nt = 1; nt <= 4; nt += 3) {
            char err[256];
            mmproj_opts opts = mmproj_opts_default();
            opts.device = MMPROJ_DEV_CPU;
            opts.n_threads = nt;
            opts.min_pixels = 64;
            opts.max_pixels = 65536;
            mmproj *mp = mmproj_load(tmp, &opts, err, sizeof(err));
            assert(mp != NULL);
            assert(strlen(mmproj_sha256_hex(mp)) == 64);
            assert(mmproj_n_embd(mp) == 12);
            assert(mmproj_patch_size(mp) == 4);
            assert(mmproj_merge_size(mp) == 2);
            assert(strcmp(mmproj_device_name(mp), "cpu") == 0);

            mmproj_img_emb emb;
            assert(mmproj_encode_rgb(mp, rgb, W, H, &emb, err, sizeof(err)) == 0);
            assert(emb.is_mmap == 1 && emb.mmap_bytes > 0);
            assert(((uintptr_t)emb.data % 4096u) == 0);
            assert(emb.patch_w == W / 4 && emb.patch_h == H / 4);
            assert(emb.grid_w == W / 8 && emb.grid_h == H / 8);
            assert(emb.n_tokens == emb.grid_w * emb.grid_h);
            assert(emb.n_embd == 12);
            assert(strcmp(emb.dev_used, "cpu") == 0);

            float max_diff = 0.0f;
            int total = emb.n_tokens * emb.n_embd;
            for (int i = 0; i < total; i++) {
                assert(isfinite(emb.data[i]));
                float d = fabsf(emb.data[i] - ref_out[i]);
                if (d > max_diff) max_diff = d;
            }
            assert(max_diff < 1e-5f);
            mmproj_img_emb_free(&emb);
            mmproj_free(mp);
        }
        free(rgb);
    }

    sl_free(&sl);
    unlink(tmp);
    printf("PASS: synthetic_oracle (%s, 16x16 & 24x16, 1t & 4t)\n", use_bf16 ? "BF16" : "F32");
}

static void test_npu_api_and_fallback(void) {
    /* Verify preinit is idempotent and returns 0 or 1 cleanly. */
    int p1 = mmproj_npu_preinit();
    int p2 = mmproj_npu_preinit();
    assert((p1 == 0 || p1 == 1) && p1 == p2);
    int avail = mmproj_npu_available();
    assert(avail == 0 || avail == 1);

    /* Synthetic model with explicit MMPROJ_DEV_CPU must stay on CPU even if NPU exists. */
    syn_cfg cfg = { .n_layer = 2, .D = 16, .n_ff = 32, .n_head = 2, .d_head = 8,
                    .patch = 4, .merge = 2, .proj = 12, .pos_side = 4, .eps = 1e-6f,
                    .use_bf16 = 0 };
    syn_list sl;
    build_syn_tensors(&cfg, &sl, 0x55667788ull);
    char tmp[] = "/tmp/test_mmproj_npu_XXXXXX";
    int fd = mkstemp(tmp);
    assert(fd >= 0);
    close(fd);
    write_syn_gguf(tmp, &cfg, &sl, "clip", "qwen3vl_merger", NULL, NULL);

    char err[256];
    mmproj_opts opts = mmproj_opts_default();
    opts.device = MMPROJ_DEV_CPU;
    opts.cache_dir = "/dev/null/impossible_cache_dir";
    opts.min_pixels = 64;
    opts.max_pixels = 65536;
    mmproj *mp = mmproj_load(tmp, &opts, err, sizeof(err));
    assert(mp != NULL);
    assert(strcmp(mmproj_device_name(mp), "cpu") == 0);
    mmproj_set_log(mp, NULL);
    FILE *tf = tmpfile();
    assert(tf != NULL);
    mmproj_set_log(mp, tf);
    mmproj_set_log(mp, NULL);
    fclose(tf);
    mmproj_free(mp);

    /* Invalid/readonly cache dir must NOT crash or fail mmproj_load in AUTO mode. */
    opts.device = MMPROJ_DEV_AUTO;
    opts.cache_dir = "/dev/null/impossible_cache_dir";
    mp = mmproj_load(tmp, &opts, err, sizeof(err));
    assert(mp != NULL);
    const char *dn = mmproj_device_name(mp);
    assert(strcmp(dn, "npu") == 0 || strcmp(dn, "cpu") == 0);
    mmproj_free(mp);

    /* Also exercise mmproj_npu_create with invalid cache dir directly if NPU exists. */
    if (avail) {
        mmproj_npu_ctx *nc = mmproj_npu_create("/dev/null/impossible_cache_dir", err, sizeof(err));
        assert(nc != NULL);
        mmproj_npu_destroy(nc);
    }

    sl_free(&sl);
    unlink(tmp);
    printf("PASS: npu_api_and_fallback (preinit=%d avail=%d)\n", p1, avail);
}

static size_t peak_rss_kib(void) {
    struct rusage ru;
    memset(&ru, 0, sizeof(ru));
    if (getrusage(RUSAGE_SELF, &ru) == 0) return (size_t)ru.ru_maxrss;
    return 0;
}

static int run_real(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s --real <mmproj.gguf> <image> [--max-pixels N] [--min-pixels N] [--threads T] [--device auto|npu|cpu] [--cache-dir DIR] [--dump-emb OUT.bin]\n", argv[0]);
        return 2;
    }
    const char *mmproj_path = argv[2];
    const char *img_path = argv[3];
    const char *dump_path = NULL;
    mmproj_opts opts = mmproj_opts_default();

    for (int i = 4; i < argc; i++) {
        if (strcmp(argv[i], "--max-pixels") == 0 && i + 1 < argc) {
            opts.max_pixels = strtoll(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--min-pixels") == 0 && i + 1 < argc) {
            opts.min_pixels = strtoll(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            opts.n_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--cache-dir") == 0 && i + 1 < argc) {
            opts.cache_dir = argv[++i];
        } else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            const char *d = argv[++i];
            if (strcmp(d, "auto") == 0) opts.device = MMPROJ_DEV_AUTO;
            else if (strcmp(d, "npu") == 0) opts.device = MMPROJ_DEV_NPU;
            else if (strcmp(d, "cpu") == 0) opts.device = MMPROJ_DEV_CPU;
            else { fprintf(stderr, "unknown --device '%s'\n", d); return 2; }
        } else if (strcmp(argv[i], "--dump-emb") == 0 && i + 1 < argc) {
            dump_path = argv[++i];
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    char err[512];
    mmproj *mp = mmproj_load(mmproj_path, &opts, err, sizeof(err));
    if (!mp) {
        fprintf(stderr, "mmproj_load failed: %s\n", err);
        return 1;
    }
    printf("loaded: sha256=%s n_embd=%d patch=%d merge=%d dev=%s\n",
           mmproj_sha256_hex(mp), mmproj_n_embd(mp), mmproj_patch_size(mp),
           mmproj_merge_size(mp), mmproj_device_name(mp));

    mmproj_img_emb emb;
    if (mmproj_encode_file(mp, img_path, &emb, err, sizeof(err)) != 0) {
        fprintf(stderr, "mmproj_encode_file failed: %s\n", err);
        mmproj_free(mp);
        return 1;
    }

    size_t n_el = (size_t)emb.n_tokens * (size_t)emb.n_embd;
    double sum = 0.0, sq = 0.0;
    float mn = emb.data[0], mx = emb.data[0];
    size_t n_bad = 0;
    for (size_t i = 0; i < n_el; i++) {
        float v = emb.data[i];
        if (!isfinite(v)) { n_bad++; continue; }
        sum += (double)v;
        sq += (double)v * (double)v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    double mean = sum / (double)n_el;
    double var = sq / (double)n_el - mean * mean;
    double std = var > 0.0 ? sqrt(var) : 0.0;
    double norm = sqrt(sq);

    printf("emb: patch=%dx%d grid=%dx%d tokens=%d embd=%d is_mmap=%d mmap_bytes=%zu dev=%s\n",
           emb.patch_w, emb.patch_h, emb.grid_w, emb.grid_h,
           emb.n_tokens, emb.n_embd, emb.is_mmap, emb.mmap_bytes, emb.dev_used);
    printf("timing: preproc=%.2f ms encode=%.2f ms merge=%.2f ms total=%.2f ms rss_mb=%.1f\n",
           emb.preproc_ms, emb.encode_ms, emb.merge_ms,
           emb.preproc_ms + emb.encode_ms + emb.merge_ms,
           (double)peak_rss_kib() / 1024.0);
    if (strcmp(emb.dev_used, "npu") == 0) {
        int64_t bucket = 0;
        double c_ms = 0.0, r_ms = 0.0, i_ms = 0.0;
        size_t blob_bytes = 0;
        int hits = 0, misses = 0;
        mmproj_npu_last_stats(mp, &bucket, &c_ms, &r_ms, &i_ms, &blob_bytes, &hits, &misses);
        printf("npu: bucket=%lld chunks=%d hits=%d misses=%d compile=%.2f ms reload=%.2f ms init=%.2f ms blob_mb=%.2f\n",
               (long long)bucket, hits + misses, hits, misses,
               c_ms, r_ms, i_ms, (double)blob_bytes / (1024.0 * 1024.0));
    }
    printf("stats: norm=%.6f mean=%.6f std=%.6f min=%.6f max=%.6f nonfinite=%zu\n",
           norm, mean, std, mn, mx, n_bad);
    printf("first8:");
    for (int i = 0; i < 8 && (size_t)i < n_el; i++) printf(" %.6f", emb.data[i]);
    printf("\n");

    if (dump_path) {
        FILE *fp = fopen(dump_path, "wb");
        if (!fp) {
            perror("fopen dump");
            mmproj_img_emb_free(&emb);
            mmproj_free(mp);
            return 1;
        }
        int32_t hdr[8] = {
            0x45564C53, /* "SLVE" */
            emb.n_tokens, emb.n_embd,
            emb.grid_h, emb.grid_w,
            emb.patch_h, emb.patch_w,
            0
        };
        assert(fwrite(hdr, sizeof(int32_t), 8, fp) == 8);
        assert(fwrite(emb.data, sizeof(float), n_el, fp) == n_el);
        fclose(fp);
        printf("dumped: %s (%zu bytes)\n", dump_path, 32 + n_el * sizeof(float));
    }

    mmproj_img_emb_free(&emb);
    mmproj_free(mp);
    return (n_bad == 0 && norm > 0.0) ? 0 : 1;
}

static int load_slve_ref(const char *path, int32_t hdr[8], float **out_data) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fread(hdr, sizeof(int32_t), 8, fp) != 8 || hdr[0] != 0x45564C53) {
        fclose(fp);
        return -1;
    }
    if (hdr[1] <= 0 || hdr[2] <= 0) {
        fclose(fp);
        return -1;
    }
    size_t n_el = (size_t)hdr[1] * (size_t)hdr[2];
    float *buf = (float *)malloc(n_el * sizeof(float));
    if (!buf) {
        fclose(fp);
        return -1;
    }
    if (fread(buf, sizeof(float), n_el, fp) != n_el) {
        free(buf);
        fclose(fp);
        return -1;
    }
    fclose(fp);
    *out_data = buf;
    return 0;
}

static int run_parity(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s --parity <mmproj.gguf> <image> [--max-pixels N] [--min-pixels N] [--ref-emb FILE.bin] [--cache-dir DIR]\n", argv[0]);
        return 2;
    }
    const char *mmproj_path = argv[2];
    const char *img_path = argv[3];
    const char *ref_path = NULL;
    mmproj_opts opts = mmproj_opts_default();
    opts.device = MMPROJ_DEV_NPU;

    for (int i = 4; i < argc; i++) {
        if (strcmp(argv[i], "--max-pixels") == 0 && i + 1 < argc) {
            opts.max_pixels = strtoll(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--min-pixels") == 0 && i + 1 < argc) {
            opts.min_pixels = strtoll(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--ref-emb") == 0 && i + 1 < argc) {
            ref_path = argv[++i];
        } else if (strcmp(argv[i], "--cache-dir") == 0 && i + 1 < argc) {
            opts.cache_dir = argv[++i];
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    char err[512];
    mmproj_opts ref_opts = opts;
    ref_opts.device = MMPROJ_DEV_CPU;
    float *ref_data = NULL;
    int32_t ref_hdr[8] = {0};
    mmproj_img_emb ref_emb;
    memset(&ref_emb, 0, sizeof(ref_emb));

    if (ref_path) {
        if (load_slve_ref(ref_path, ref_hdr, &ref_data) != 0) {
            fprintf(stderr, "failed to load reference embedding '%s'\n", ref_path);
            return 1;
        }
        printf("ref: loaded %s (tokens=%d embd=%d grid=%dx%d patch=%dx%d)\n",
               ref_path, ref_hdr[1], ref_hdr[2], ref_hdr[4], ref_hdr[3], ref_hdr[6], ref_hdr[5]);
    } else {
        mmproj *mp_cpu = mmproj_load(mmproj_path, &ref_opts, err, sizeof(err));
        if (!mp_cpu) {
            fprintf(stderr, "CPU mmproj_load failed: %s\n", err);
            return 1;
        }
        if (mmproj_encode_file(mp_cpu, img_path, &ref_emb, err, sizeof(err)) != 0) {
            fprintf(stderr, "CPU mmproj_encode_file failed: %s\n", err);
            mmproj_free(mp_cpu);
            return 1;
        }
        ref_hdr[1] = ref_emb.n_tokens;
        ref_hdr[2] = ref_emb.n_embd;
        ref_hdr[3] = ref_emb.grid_h;
        ref_hdr[4] = ref_emb.grid_w;
        ref_hdr[5] = ref_emb.patch_h;
        ref_hdr[6] = ref_emb.patch_w;
        ref_data = ref_emb.data;
        printf("ref: computed on CPU (tokens=%d embd=%d encode=%.2f ms merge=%.2f ms)\n",
               ref_emb.n_tokens, ref_emb.n_embd, ref_emb.encode_ms, ref_emb.merge_ms);
        mmproj_free(mp_cpu);
    }

    mmproj *mp_npu = mmproj_load(mmproj_path, &opts, err, sizeof(err));
    if (!mp_npu) {
        fprintf(stderr, "NPU mmproj_load failed: %s\n", err);
        if (ref_path) free(ref_data); else mmproj_img_emb_free(&ref_emb);
        return 1;
    }
    assert(strcmp(mmproj_device_name(mp_npu), "npu") == 0);

    mmproj_img_emb got;
    if (mmproj_encode_file(mp_npu, img_path, &got, err, sizeof(err)) != 0) {
        fprintf(stderr, "NPU mmproj_encode_file failed: %s\n", err);
        mmproj_free(mp_npu);
        if (ref_path) free(ref_data); else mmproj_img_emb_free(&ref_emb);
        return 1;
    }
    assert(strcmp(got.dev_used, "npu") == 0);

    int shape_ok = (got.n_tokens == ref_hdr[1] && got.n_embd == ref_hdr[2] &&
                    got.grid_h == ref_hdr[3] && got.grid_w == ref_hdr[4] &&
                    got.patch_h == ref_hdr[5] && got.patch_w == ref_hdr[6]);
    if (!shape_ok) {
        fprintf(stderr, "shape mismatch: got tokens=%d embd=%d grid=%dx%d patch=%dx%d, ref tokens=%d embd=%d grid=%dx%d patch=%dx%d\n",
                got.n_tokens, got.n_embd, got.grid_w, got.grid_h, got.patch_w, got.patch_h,
                ref_hdr[1], ref_hdr[2], ref_hdr[4], ref_hdr[3], ref_hdr[6], ref_hdr[5]);
        mmproj_img_emb_free(&got);
        mmproj_free(mp_npu);
        if (ref_path) free(ref_data); else mmproj_img_emb_free(&ref_emb);
        return 1;
    }

    size_t n_el = (size_t)got.n_tokens * (size_t)got.n_embd;
    double dot = 0.0, ng2 = 0.0, nr2 = 0.0, diff2 = 0.0;
    float max_abs = 0.0f;
    size_t nonfinite = 0;
    for (size_t i = 0; i < n_el; i++) {
        float g = got.data[i];
        float r = ref_data[i];
        if (!isfinite(g) || !isfinite(r)) { nonfinite++; continue; }
        double d = (double)g - (double)r;
        dot += (double)g * (double)r;
        ng2 += (double)g * (double)g;
        nr2 += (double)r * (double)r;
        diff2 += d * d;
        float ad = fabsf(g - r);
        if (ad > max_abs) max_abs = ad;
    }
    double cos_sim = (ng2 > 0.0 && nr2 > 0.0) ? (dot / (sqrt(ng2) * sqrt(nr2))) : 0.0;
    double rel_l2 = (nr2 > 0.0) ? sqrt(diff2 / nr2) : 0.0;

    int64_t bucket = 0;
    double c_ms = 0.0, r_ms = 0.0, i_ms = 0.0;
    size_t blob_bytes = 0;
    int hits = 0, misses = 0;
    mmproj_npu_last_stats(mp_npu, &bucket, &c_ms, &r_ms, &i_ms, &blob_bytes, &hits, &misses);

    printf("emb: patch=%dx%d grid=%dx%d tokens=%d embd=%d dev=%s bucket=%lld\n",
           got.patch_w, got.patch_h, got.grid_w, got.grid_h,
           got.n_tokens, got.n_embd, got.dev_used, (long long)bucket);
    printf("cache: hits=%d misses=%d compile=%.2f ms reload=%.2f ms init=%.2f ms blob_mb=%.2f\n",
           hits, misses, c_ms, r_ms, i_ms, (double)blob_bytes / (1024.0 * 1024.0));
    printf("timing: preproc=%.2f ms encode=%.2f ms merge=%.2f ms total=%.2f ms rss_mb=%.1f\n",
           got.preproc_ms, got.encode_ms, got.merge_ms,
           got.preproc_ms + got.encode_ms + got.merge_ms,
           (double)peak_rss_kib() / 1024.0);
    printf("parity: cosine=%.6f rel_l2=%.6f max_abs=%.6f nonfinite=%zu norm_npu=%.6f norm_ref=%.6f\n",
           cos_sim, rel_l2, max_abs, nonfinite, sqrt(ng2), sqrt(nr2));
    printf("first8_npu:");
    for (int i = 0; i < 8 && (size_t)i < n_el; i++) printf(" %.6f", got.data[i]);
    printf("\nfirst8_ref:");
    for (int i = 0; i < 8 && (size_t)i < n_el; i++) printf(" %.6f", ref_data[i]);
    printf("\n");

    int pass = (nonfinite == 0 && cos_sim >= 0.998);
    printf("%s: NPU parity (threshold cos >= 0.998, nonfinite == 0)\n", pass ? "PASS" : "FAIL");

    mmproj_img_emb_free(&got);
    mmproj_free(mp_npu);
    if (ref_path) free(ref_data); else mmproj_img_emb_free(&ref_emb);
    return pass ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--real") == 0) {
        return run_real(argc, argv);
    }
    if (argc >= 2 && strcmp(argv[1], "--parity") == 0) {
        return run_parity(argc, argv);
    }
    test_smart_resize();
    test_rope_2d();
    test_refusals();
    test_image_formats();
    test_synthetic_oracle(0);
    test_synthetic_oracle(1);
    test_npu_api_and_fallback();
    return 0;
}
