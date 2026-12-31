#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    MMPROJ_DEV_AUTO = 0,
    MMPROJ_DEV_NPU  = 1,
    MMPROJ_DEV_CPU  = 2,
} mmproj_device;

typedef struct {
    mmproj_device device;
    const char *cache_dir;  /* optional NPU native blob cache dir (NULL = default/no cache) */
    int n_threads;          /* CPU worker threads (<= 0 = auto) */
    int64_t max_pixels;     /* default 768*768 (589824) when <= 0 */
    int64_t min_pixels;     /* default 56*56 (3136) when <= 0 */
} mmproj_opts;

typedef struct {
    float *data;            /* [n_tokens, n_embd] row-major FP32 */
    size_t mmap_bytes;      /* mapped length when is_mmap != 0 */
    int is_mmap;            /* 1 if page-aligned anonymous mmap (zero-copy ready) */
    int n_tokens;           /* (patch_h / merge) * (patch_w / merge) */
    int n_embd;             /* projection_dim (e.g. 2048 for Qwen4-35B-A3B) */
    int grid_h;             /* merged token grid height (patch_h / merge) */
    int grid_w;             /* merged token grid width (patch_w / merge) */
    int patch_h;            /* ViT patch grid height */
    int patch_w;            /* ViT patch grid width */
    char dev_used[16];      /* "cpu" or "npu" */
    double preproc_ms;
    double encode_ms;
    double merge_ms;
} mmproj_img_emb;

typedef struct mmproj mmproj;

/* Returns default options (AUTO, 768*768 max_pixels, 56*56 min_pixels, auto threads). */
mmproj_opts mmproj_opts_default(void);

/* Load a qwen3vl_merger mmproj GGUF file. Returns NULL and writes err on failure. */
mmproj *mmproj_load(const char *path, const mmproj_opts *opts, char *err, size_t errsz);
void mmproj_set_log(mmproj *mp, FILE *out);
void mmproj_free(mmproj *mp);

/* Loaded projector metadata. */
const char *mmproj_sha256_hex(const mmproj *mp);
int mmproj_n_embd(const mmproj *mp);
int mmproj_patch_size(const mmproj *mp);
int mmproj_merge_size(const mmproj *mp);
const char *mmproj_device_name(const mmproj *mp);

/* Compute Qwen3-VL smart_resize dimensions aligned to patch_size * merge_size.
 * Returns 0 on success, -1 on invalid inputs. */
int mmproj_smart_resize(const mmproj *mp, int in_w, int in_h, int *out_w, int *out_h);

/* Detect image MIME type strictly from magic bytes (PNG, JPEG, GIF, BMP, WebP, TIFF, PNM, PSD).
 * Returns a static MIME string or NULL if unrecognized. */
const char *mmproj_detect_image_mime(const void *bytes, size_t len);

/* Decode encoded image bytes (JPEG/PNG/BMP/GIF/TGA/PSD/PNM, plus WebP/TIFF via runtime dlopen)
 * to packed 8-bit RGB. Caller frees *out_rgb with free(). Returns 0 on success, -1 on failure. */
int mmproj_decode_image_mem(const void *bytes, size_t len,
                            uint8_t **out_rgb, int *out_w, int *out_h,
                            char *err, size_t errsz);
int mmproj_decode_image_file(const char *path,
                             uint8_t **out_rgb, int *out_w, int *out_h,
                             char *err, size_t errsz);

/* Encode an image into merged vision embeddings (page-aligned mmap buffer).
 * Caller releases *out with mmproj_img_emb_free(). Returns 0 on success, -1 on failure. */
int mmproj_encode_rgb(mmproj *mp, const uint8_t *rgb, int w, int h,
                      mmproj_img_emb *out, char *err, size_t errsz);
int mmproj_encode_bytes(mmproj *mp, const void *bytes, size_t len,
                        mmproj_img_emb *out, char *err, size_t errsz);
int mmproj_encode_file(mmproj *mp, const char *path,
                       mmproj_img_emb *out, char *err, size_t errsz);

void mmproj_img_emb_free(mmproj_img_emb *e);

/* Runtime NPU pre-initialization hook (dlopen libze_loader.so.1 + zeInit(0) BEFORE SYCL).
 * Returns 1 if Level Zero initialized, 0 if unavailable. */
int mmproj_npu_preinit(void);

/* Returns 1 if a ZE_DEVICE_TYPE_VPU device is discoverable via dlopen, 0 otherwise. */
int mmproj_npu_available(void);

#ifdef __cplusplus
}
#endif
