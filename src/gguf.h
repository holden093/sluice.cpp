#pragma once
#include <stddef.h>
#include <stdint.h>

// GGML tensor types present in the model files sluice reads.
enum {
    T_F32 = 0, T_Q8_0 = 8, T_Q3_K = 11, T_Q4_K = 12, T_Q6_K = 14,
    T_IQ3_S = 21, T_IQ4_XS = 23, T_BF16 = 30,
};

typedef struct {
    const char *name;
    int n_dims;
    int64_t ne[4];
    uint32_t type;
    uint64_t offset; // absolute file offset
    uint64_t size;   // bytes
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
} gguf;

// Bytes of one row of n elements. Aborts on an unsupported type.
size_t gguf_row_bytes(uint32_t type, int64_t n);

gguf *gguf_open(const char *path);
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
