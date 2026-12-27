#pragma once
#include <stddef.h>
#include <stdint.h>

// GGML tensor types present in the model files sluice reads.
enum {
    T_F32 = 0, T_F16 = 1, T_Q8_0 = 8, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ4_NL = 20,
    T_IQ3_S = 21, T_IQ4_XS = 23, T_BF16 = 30,
    T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ1_S = 19, T_IQ2_S = 22, T_IQ1_M = 29, T_MXFP4 = 39,
};

typedef struct {
    const char *name;
    int n_dims;
    int64_t ne[4];
    uint32_t type;
    uint64_t offset; // absolute file offset, in the file of its part
    int part;        // the file of a multi-file GGUF the tensor is in (0: the first, the one that was opened)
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
    int n_parts;     // files of the model: 1, or split.count (the -00001-of-0000N naming); the tensors of all of them are in tensors[]
    char **part_path; // [n_parts] the path of each file
    uint64_t *part_size; // [n_parts]
    char *table;          // a file given to gguf_open_with that stands in for one part, or NULL
    uint64_t table_hash;  // of that file's header and size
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
