#pragma once
// Runtime LoRA adapters (llama.cpp-compatible GGUF format: general.type="adapter", adapter.type="lora").
// Weights on disk and in memory are never altered; active adapters are applied as additive low-rank updates:
//   y[t][o] += scale_eff * sum_r B[o][r] * (sum_i A[r][i] * x[t][i])
// where scale_eff = (alpha != 0) ? (user_scale * alpha / rank) : user_scale.
// In ggml column-major layout (ne[0] fastest), lora_a is [n_in, rank] (row-major [rank][n_in]) and
// lora_b is [rank, n_out] (row-major [n_out][rank]).
#include "gguf.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char *path;   // owned when produced by lora_parse_* helpers
    float scale;  // user scale (default 1.0f)
} lora_spec;

typedef struct {
    char *name;       // target base weight tensor name (e.g. "output.weight", "blk.39.attn_q.weight")
    int n_in;
    int n_out;
    int rank;
    float scale;      // effective scale: (alpha != 0) ? (user_scale * alpha / rank) : user_scale
    float *a;         // [rank][n_in], row-major F32
    float *b;         // [n_out][rank], row-major F32
} lora_pair;

typedef struct {
    char *path;
    float user_scale;
    float alpha;
    uint8_t file_sha256[32];
    lora_pair *pairs;
    int n_pairs;
} lora_adapter;

// Grouped active pairs (user_scale != 0) sharing the same target base tensor name.
typedef struct {
    const char *name;
    int n_in;
    int n_out;
    const lora_pair **pairs;
    int n_pairs;
} lora_target;

typedef struct lora_set {
    lora_adapter *adapters;
    int n_adapters;
    lora_target *targets;     // active targets only (user_scale != 0)
    int n_targets;
    int active;               // 1 iff at least one active target/pair exists
    char fingerprint[65];     // lowercase hex SHA-256 over active adapters' file hashes + scales, or "" when inactive
} lora_set;

// Parses "PATH[:SCALE]". If the whole string names an existing path on disk, it is treated as PATH with scale 1.0.
// Otherwise, if a ':' is present, the text after the last ':' must be a finite number (empty/NaN/Inf/junk are refused).
// Returns 0 on success, -1 with reason in err. Caller frees out->path with free().
int lora_parse_spec(const char *arg, lora_spec *out, char *err, size_t errsz);

// Parses a comma-separated list of "PATH[:SCALE]" specs (config key `lora`).
// Returns 0 on success, -1 with reason in err. Caller frees with lora_free_specs().
int lora_parse_config_list(const char *value, lora_spec **out, int *n_out, char *err, size_t errsz);
void lora_free_specs(lora_spec *specs, int n_specs);

// Loads and validates one or more GGUF LoRA adapter files against the loaded model's GGUF metadata and tensor shapes.
// Refuses cleanly (returns NULL with reason in err) on corrupt/missing files, wrong general.type / adapter.type,
// mismatched general.architecture (when present in adapter), unsupported tensor types (only F32/F16/BF16),
// unsupported target tensors, unpaired lora_a/lora_b, duplicates, non-2D tensors, or shape mismatches.
// Adapters with scale 0 are still validated, but contribute nothing to active targets or the fingerprint.
lora_set *lora_load(const gguf *model_g, const lora_spec *specs, int n_specs, char *err, size_t errsz);
void lora_free(lora_set *ls);

// 1 if at least one adapter pair with non-zero scale is active, 0 otherwise.
int lora_active(const lora_set *ls);

// Lowercase hex SHA-256 fingerprint over active adapter file bytes + scales (in order), or "" when inactive.
const char *lora_fingerprint(const lora_set *ls);

// Mixes the active adapter fingerprint into a model identity hash for prompt-cache / prefix-reuse invalidation.
// Strictly returns base_identity unchanged when ls is NULL or inactive (e.g. scale 0).
uint64_t lora_identity_mix(uint64_t base_identity, const lora_set *ls);

// Looks up the active target group for tensor_name, or NULL if inactive / absent.
const lora_target *lora_find(const lora_set *ls, const char *tensor_name);

// Applies all active LoRA pairs for tensor_name:
//   y[row][o] += scale * sum_r B[o][r] * (sum_i A[r][i] * x[row][i])
// Strict no-op when ls is NULL, inactive, n_rows <= 0, or tensor_name has no active pairs.
void lora_apply(const lora_set *ls, const char *tensor_name, const float *x, float *y, int n_rows);

// Writes a short human-readable summary of loaded adapters into buf.
void lora_summary(const lora_set *ls, char *buf, size_t cap);

// Self-contained SHA-256 helper (used internally for adapter fingerprinting and exposed for tests).
void lora_sha256(const uint8_t *data, size_t len, uint8_t out[32]);

// 1 if tensor_name is a supported runtime LoRA target (output.weight or blk.<L>.attn_{q,k,v,output}.weight), 0 otherwise.
int lora_target_supported(const char *tensor_name);

#ifdef __cplusplus
}
#endif
