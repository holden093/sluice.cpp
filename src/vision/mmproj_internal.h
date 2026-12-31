#pragma once
#include "mmproj.h"
#include "pool.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define MMPROJ_GGUF_F32  0u
#define MMPROJ_GGUF_BF16 30u

typedef struct {
    const void *data;   /* points into mmap_base */
    uint32_t type;      /* MMPROJ_GGUF_F32 or MMPROJ_GGUF_BF16 */
    int n_dims;
    int64_t ne[4];      /* ggml order: ne[0] innermost */
    size_t bytes;
} mmproj_tensor_ref;

typedef struct {
    const float *ln1_w;
    const float *ln1_b;
    mmproj_tensor_ref qkv_w;
    const float *qkv_b;
    mmproj_tensor_ref o_w;
    const float *o_b;
    const float *ln2_w;
    const float *ln2_b;
    mmproj_tensor_ref ffn_up_w;
    const float *ffn_up_b;
    mmproj_tensor_ref ffn_down_w;
    const float *ffn_down_b;
} mmproj_layer;

typedef struct {
    int n_layer;
    int n_embd;
    int n_ff;
    int n_head;
    int d_head;
    int patch_size;
    int merge_size;
    int projection_dim;
    int image_size;
    int n_pos_side;     /* sqrt(position_embd.ne[1]), e.g. 48 for 768/16 */
    float eps;
    float image_mean[3];
    float image_std[3];
    float rope_theta;   /* 10000.0f for qwen3vl */
} mmproj_hparams;

typedef struct {
    float *patch_inp;   /* [n_pos, n_embd] in 2x2 spatial block order (ty, tx, dy, dx) */
    float *rope_cos;    /* [n_pos, d_head/2] */
    float *rope_sin;    /* [n_pos, d_head/2] */
    int *pos_y;         /* [n_pos] patch y coordinate in block order */
    int *pos_x;         /* [n_pos] patch x coordinate in block order */
    int patch_h;
    int patch_w;
    int grid_h;
    int grid_w;
    int n_pos;
} mmproj_preproc;

typedef struct mmproj_npu_ctx mmproj_npu_ctx;

struct mmproj {
    mmproj_hparams hp;
    mmproj_opts opts;
    char *cache_dir_copy;
    char sha256_hex[65];
    char dev_name[16];

    void *mmap_base;
    size_t mmap_size;

    /* Owned F32 copies for pre-summed patch conv and any BF16 norm/bias tensors */
    float *patch_embd_sum;  /* [n_embd, 3 * patch_size * patch_size] */
    float **owned_f32;
    size_t n_owned_f32;
    size_t cap_owned_f32;

    const float *patch_embd_b;  /* [n_embd] */
    const float *pos_embd;      /* [n_pos_side * n_pos_side, n_embd] */
    const float *post_ln_w;     /* [n_embd] */
    const float *post_ln_b;     /* [n_embd] */
    mmproj_tensor_ref mm0_w;    /* [n_embd * 4, n_embd * 4] */
    const float *mm0_b;         /* [n_embd * 4] */
    mmproj_tensor_ref mm2_w;    /* [n_embd * 4, projection_dim] */
    const float *mm2_b;         /* [projection_dim] */

    mmproj_layer *layers;       /* [n_layer] */

    mmproj_npu_ctx *npu;        /* non-NULL when NPU backend is active */
    FILE *log_out;              /* optional progress log stream (NULL disables) */

    pool *work_pool;
    int n_threads;
};

static inline float mmproj_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t mmproj_f32_to_f16(float f) {
    uint32_t x = 0;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        const uint32_t shift = (uint32_t)(1 - exp + 13);
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t lsb = (mant >> shift) & 1u;
        return (uint16_t)(sign | ((mant + (half - 1u) + lsb) >> shift));
    }
    if (exp >= 31) {
        if (exp == 143 && mant != 0) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7C00u);
    }
    const uint32_t lsb = (mant >> 13) & 1u;
    uint32_t h = (mant + 0x0FFFu + lsb) >> 13;
    if (h >= 0x400u) {
        h = 0;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | h);
}

static inline float mmproj_f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &f, 4);
    return out;
}

static inline float mmproj_gelu_f32(float x) {
    /* Matches llama.cpp ggml_gelu_f32 (FFN_GELU = gelu_pytorch_tanh), used by qwen3vl.cpp
     * for both ViT MLP and mm merger when clip.use_gelu is true. */
    static const float k_sqrt_2_over_pi = 0.79788456080286535587989211986876f;
    static const float k_coef_a = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k_sqrt_2_over_pi * x * (1.0f + k_coef_a * x * x)));
}

void mmproj_set_err(char *err, size_t errsz, const char *fmt, ...)
    __attribute__((format(printf, 3, 4)));

int mmproj_smart_resize_raw(int in_w, int in_h, int factor,
                            int64_t min_pixels, int64_t max_pixels,
                            int *out_w, int *out_h);

/* Pillow-compatible fixed-point bicubic resampling (a = -0.5, PRECISION_BITS = 22). */
int mmproj_resize_bicubic(const uint8_t *src, int src_w, int src_h,
                          uint8_t *dst, int dst_w, int dst_h,
                          char *err, size_t errsz);

/* Exact 2D Vision RoPE tables matching ggml_mrope_cache_init(is_imrope=false, indep_sects=true). */
void mmproj_build_rope_2d(int n_pos, int d_head, float freq_base,
                          const int *pos_y, const int *pos_x,
                          float *out_cos, float *out_sin);

/* Exact rotate_pairs(d_head, d_head/2, ...) matching GGML_ROPE_TYPE_VISION. */
void mmproj_rope_rotate_vec(const float *src, float *dst, int d_head,
                            const float *cos_row, const float *sin_row);

/* Decode/resize/normalize/patch-embed/pos-embd/RoPE-table prep in 2x2 spatial block order. */
int mmproj_preprocess_rgb(const mmproj *mp, const uint8_t *rgb, int w, int h,
                          mmproj_preproc *pp, char *err, size_t errsz);
void mmproj_preproc_free(mmproj_preproc *pp);

/* Allocate page-aligned anonymous mmap output buffer for zero-copy GPU/NPU handoff. */
int mmproj_emb_alloc_mmap(mmproj_img_emb *out, int n_tokens, int n_embd,
                          char *err, size_t errsz);

/* CPU FP32 reference forward helpers (used by Step 1 and as Step 2 NPU fallback). */
void mmproj_layernorm_cpu(pool *p, const float *x, const float *w, const float *b,
                          float *y, int M, int D, float eps);
int mmproj_vit_cpu(const mmproj *mp, const mmproj_preproc *pp, float *vit_out,
                   char *err, size_t errsz);
int mmproj_merger_cpu(const mmproj *mp, const float *vit_out, int n_pos,
                      float *emb_out, char *err, size_t errsz);
int mmproj_encode_cpu(mmproj *mp, const mmproj_preproc *pp,
                      mmproj_img_emb *out, char *err, size_t errsz);

/* Pure C11 dlopen NPU 4 backend (vision_npu_dl.c). */
mmproj_npu_ctx *mmproj_npu_create(const char *cache_dir_override, char *err, size_t errsz);
void mmproj_npu_destroy(mmproj_npu_ctx *nc);
int mmproj_npu_encode(mmproj *mp, const mmproj_preproc *pp,
                      mmproj_img_emb *out, char *err, size_t errsz);
void mmproj_npu_last_stats(const mmproj *mp, int64_t *bucket_out,
                           double *compile_ms_out, double *reload_ms_out,
                           double *init_ms_out, size_t *blob_bytes_out,
                           int *cache_hits_out, int *cache_misses_out);
