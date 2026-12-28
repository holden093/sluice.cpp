#pragma once
// Activation steering (control vectors): load GGUF (`direction.<layer>`, llama.cpp --control-vector compatible)
// or raw SLVS f32 files, apply `add` or `project` mode to hidden states on CPU, and fingerprint active steering
// configuration for prompt-cache and server prefix-reuse keying.
//
// Scale 0.0f or no loaded vector is a strict byte-identical no-op.
#include <stddef.h>
#include <stdint.h>

enum {
    STEER_ADD = 0,     // h[j] += scale * v[l][j]
    STEER_PROJECT = 1, // h[j] -= scale * dot(v[l], h) * v[l][j], v[l] unit-normalized at load
};

enum {
    STEER_FMT_GGUF = 0,
    STEER_FMT_RAW = 1,
};

enum {
    STEER_SITE_FFN = 0,
    STEER_SITE_ATTN = 1,
};

// Fixed lane count for deterministic CPU/GPU dot-product summation order in STEER_PROJECT.
#define STEER_DOT_LANES 32

// Bit flags for CLI override tracking (kept separate from CK_* bitmasks).
enum {
    STEER_GIVEN_PATH = 1u << 0,
    STEER_GIVEN_SCALE = 1u << 1,
    STEER_GIVEN_MODE = 1u << 2,
    STEER_GIVEN_LAYERS = 1u << 3,
};

typedef struct steer_vec steer_vec;

// Parses "add" or "project". Returns 0 on success, -1 on error.
int steer_parse_mode(const char *s, int *out);

// Parses "A-B" or "A" (0-indexed inclusive layer range, 0 <= A <= B). Returns 0 on success, -1 on error.
int steer_parse_layers(const char *s, int *first, int *last);

// Loads a control vector file (GGUF or raw SLVS f32 format) and validates dimensions and layer indices against the model.
// layer_first / layer_last are inclusive (pass -1, -1 for all layers present in the file).
// Returns NULL with a human-readable message in err on failure.
steer_vec *steer_load(const char *path, int n_layer, int n_embd, int mode, int layer_first, int layer_last, char *err, size_t errsz);
void steer_free(steer_vec *sv);

// Accessors.
int steer_n_layer(const steer_vec *sv);
int steer_n_embd(const steer_vec *sv);
int steer_mode(const steer_vec *sv);
int steer_format(const steer_vec *sv);
int steer_site(const steer_vec *sv);
int steer_layer_first(const steer_vec *sv);
int steer_layer_last(const steer_vec *sv);
int steer_active_count(const steer_vec *sv);
const char *steer_file_sha256(const steer_vec *sv);

// Returns 1 if steering is active for `layer` at `scale`, else 0.
int steer_layer_active(const steer_vec *sv, int layer, float scale);

// Returns pointer to [n_embd] F32 vector for `layer` (unit-normalized for STEER_PROJECT), or NULL if inactive/absent.
const float *steer_layer_vec(const steer_vec *sv, int layer);

// Returns contiguous [n_layer][n_embd] F32 table (inactive rows zeroed) for device upload.
const float *steer_all_vecs(const steer_vec *sv);

// Applies steering in place on `h` ([n_rows][n_embd]) for one vector `vec` ([n_embd]).
// When vec is NULL or scale == 0.0f, returns immediately without touching `h`.
// In STEER_PROJECT mode, uses STEER_DOT_LANES deterministic summation order matching src/sycl/kernels_steer.cpp.
void steer_apply_cpu(const float *vec, int mode, float scale, float *h, int n_rows, int n_embd);

// Computes deterministic SHA-256 hex fingerprint over (file bytes + mode + canonical scale + layer range + site).
// When sv is NULL or scale == 0.0f, writes "" (empty string).
void steer_fingerprint(const steer_vec *sv, float scale, char out_hex[65]);

// First 8 bytes (little-endian) of the fingerprint SHA-256, or 0 when sv is NULL or scale == 0.0f.
uint64_t steer_fingerprint_u64(const steer_vec *sv, float scale);

// Raw SHA-256 helper (used internally and available to tests).
void steer_sha256(const void *data, size_t len, uint8_t digest[32]);
