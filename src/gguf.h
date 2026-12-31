#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Tensor types supported by sluice (GGUF accepts F32/F16/BF16; .sluice v1 adds XE2_*).
enum {
    T_F32 = 0, T_F16 = 1, T_BF16 = 30,
    T_XE2_Q8 = 101, T_XE2_Q4 = 102, T_XE2_Q3 = 103, T_XE2_Q2 = 104,
};

// Byte size of a GGUF scalar metadata type (0..12); returns 0 for invalid or non-scalar (string/array) types.
static inline size_t gguf_scalar_size(uint32_t t) {
    static const uint8_t sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    return t <= 12 ? sz[t] : 0;
}

// Software IEEE-754 F16 -> F32 conversion (preserves sNaN payload bits: 0x7f800000u | (m << 13)).
static inline float gguf_f16_to_f32(uint16_t h) {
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
            bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// BF16 -> F32 conversion.
static inline float gguf_bf16_to_f32(uint16_t b) {
    const uint32_t bits = (uint32_t)b << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline int gguf_is_xe2(uint32_t t) { return t >= T_XE2_Q8 && t <= T_XE2_Q2; }
static inline uint64_t xe2_align_up(uint64_t x, uint64_t a) { return (x + a - 1) & ~(a - 1); }
static inline size_t xe2_plane_row_bytes(uint32_t type, int plane, int64_t n_in) {
    switch (type) {
        case T_F32:    return plane == 0 ? (size_t)n_in * 4 : 0;
        case T_F16:
        case T_BF16:   return plane == 0 ? (size_t)n_in * 2 : 0;
        case T_XE2_Q8: return plane == 0 ? (size_t)n_in : plane == 1 ? (size_t)(n_in / 32) * 2 : 0;
        case T_XE2_Q4: return plane == 0 ? (size_t)(n_in / 2) : plane == 1 ? (size_t)(n_in / 32) * 2 : 0;
        case T_XE2_Q3: return plane == 0 ? (size_t)(n_in / 4) : plane == 1 ? (size_t)(n_in / 8) : plane == 2 ? (size_t)(n_in / 32) * 2 : 0;
        case T_XE2_Q2: return plane == 0 ? (size_t)(n_in / 4) : plane == 1 ? (size_t)(n_in / 32) * 2 : 0;
        default:       return 0;
    }
}

static inline uint32_t xe2_expert_stride(uint32_t type, int n_in, int n_rows, uint32_t align) {
    const uint64_t p0 = xe2_align_up((uint64_t)n_rows * xe2_plane_row_bytes(type, 0, n_in), 64);
    const uint64_t p1 = xe2_align_up((uint64_t)n_rows * xe2_plane_row_bytes(type, 1, n_in), 64);
    const uint64_t p2 = xe2_align_up((uint64_t)n_rows * xe2_plane_row_bytes(type, 2, n_in), 64);
    return (uint32_t)xe2_align_up(p0 + p1 + p2, align);
}

typedef struct {
    const char *name;
    int n_dims;
    int64_t ne[4];
    uint32_t type;
    uint64_t offset; // absolute file offset, in the file of its part
    int part;        // the file of a multi-file GGUF the tensor is in (0: the first, the one that was opened)
    uint64_t size;   // bytes
    uint32_t plane_bytes[3]; // .sluice split-plane byte sizes (per tensor, or per expert if expert_stride > 0); 0 for GGUF
    uint32_t expert_stride;  // .sluice per-expert byte stride (0 for dense/GGUF)
} gguf_tensor;

typedef struct {
    const char *key;
    uint32_t type;
    uint64_t n;       // element count, for arrays
    uint32_t el_type; // element type, for arrays
    const uint8_t *data;
} gguf_kv;

typedef struct {
    uint8_t *header;
    size_t header_size;
    uint64_t file_size;
    int n_kv, n_tensors;
    gguf_kv *kv;
    gguf_tensor *tensors;
    int n_parts;     // files of the model: 1, or split.count (the -00001-of-0000N naming); the tensors of all of them are in tensors[]
    char **part_path; // [n_parts] the path of each file
    uint64_t *part_size; // [n_parts]
    char *table;          // a file given to gguf_open_with that stands in for one part, or NULL
    uint64_t table_hash;  // of that file's header and size
    int is_sluice;
    uint32_t sluice_flags;
    uint8_t payload_sha256[32];
    int has_sha256;
    uint32_t *hotlist_counts; // optional embedded [hotlist_layers * hotlist_experts] from .sluice metadata
    int hotlist_layers, hotlist_experts;
} gguf;

// Bytes of one row of n elements. Aborts on an unsupported type.
size_t gguf_row_bytes(uint32_t type, int64_t n);

// Opens a model file. A split model (split.count above 1) is opened by its first part, named <base>-00001-of-0000N.gguf: the other parts are found beside it,
// checked (split.no, split.count, the sum of split.tensors.count) and their tensors added with part set. A missing or wrong part is a die() naming the file.
gguf *gguf_open(const char *path);
// The same, with `table` standing in for the part file that holds the same tensors (a separate n-gram table): that part may then be missing. In a one-file model
// that has the tensor inside, the tensor is read from the table file instead. The table file's own
// split keys are ignored; any other key it has must equal the model's. A table that stands in for no part, or contradicts the model, is a die() naming both files.
gguf *gguf_open_with(const char *path, const char *table);
// The opened file alone, without the other parts of a split model: for its metadata.
gguf *gguf_open_first(const char *path);
// The path of part k (0: the opened file).
const char *gguf_part_path(const gguf *g, int k);
void gguf_close(gguf *g);
const gguf_kv *gguf_find_kv(const gguf *g, const char *key);
const gguf_tensor *gguf_find_tensor(const gguf *g, const char *name);
uint32_t gguf_u32(const gguf *g, const char *key);
float gguf_f32(const gguf *g, const char *key);
// A string value as a malloc'd C string, or NULL if the key is absent or not a string.
char *gguf_string(const gguf *g, const char *key);

// Hash of the file size and all metadata, which includes every tensor's type and offset.
uint64_t gguf_identity(const gguf *g);

// Array of strings: fills out[i] with a pointer to a length-prefixed string.
void gguf_string_array(const gguf_kv *kv, const uint8_t **out);
