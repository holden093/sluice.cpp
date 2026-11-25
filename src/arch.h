// Model architectures. model_load picks one descriptor from general.architecture at load time; everything that names a GGUF key or a
// tensor of one architecture lives in that architecture's file (src/arch_<name>.c), not in the core. Nothing here runs in a hot path.
// A new architecture adds a file with one arch_desc and one line in the registry of src/arch.c (docs/dev/model.md).
#pragma once
#include "gguf.h"

#include <stddef.h>
#include <stdint.h>

// Hyperparameters, as read from the GGUF.
typedef struct {
    int n_embd, n_expert, n_ff;
    int n_expert_used;    // experts routed per token
    int n_head, n_head_kv, head_dim;
    int ssm_state, ssm_groups, ssm_vheads, ssm_kernel, ssm_inner;
    float rms_eps, freq_base;
    int n_rot;
    uint32_t n_block;     // blocks in the file, the MTP block included
    uint32_t n_mtp;       // MTP blocks at the end of n_block
    uint32_t attn_every;  // every attn_every-th layer is full attention, the rest are recurrent
} arch_params;

// The tensors a model is made of. Per-layer ones are named by the layer index passed to the resolver.
typedef enum {
    ARCH_T_TOKEN_EMBD, ARCH_T_OUTPUT_NORM, ARCH_T_OUTPUT,
    ARCH_T_ATTN_NORM, ARCH_T_POST_NORM,
    ARCH_T_GATE_INP, ARCH_T_GATE_SHEXP, ARCH_T_UP_SHEXP, ARCH_T_DOWN_SHEXP, ARCH_T_GATE_INP_SHEXP,
    ARCH_T_GATE_EXPS, ARCH_T_UP_EXPS, ARCH_T_DOWN_EXPS,
    ARCH_T_SSM_QKV, ARCH_T_SSM_GATE, ARCH_T_SSM_BETA, ARCH_T_SSM_ALPHA, ARCH_T_SSM_OUT,
    ARCH_T_SSM_CONV1D, ARCH_T_SSM_DT, ARCH_T_SSM_A, ARCH_T_SSM_NORM,
    ARCH_T_ATTN_Q, ARCH_T_ATTN_K, ARCH_T_ATTN_V, ARCH_T_ATTN_OUT, ARCH_T_Q_NORM, ARCH_T_K_NORM,
    ARCH_T_MTP_EH_PROJ, ARCH_T_MTP_ENORM, ARCH_T_MTP_HNORM, ARCH_T_MTP_SHARED_HEAD_NORM,
    ARCH_T_COUNT
} arch_tensor;

typedef struct arch_desc arch_desc;
struct arch_desc {
    const char *name;       // the value of general.architecture
    const char *key_prefix; // GGUF keys of this architecture start with "<key_prefix>."
    int default_expert_used;    // experts used per token when the GGUF has no <prefix>.expert_used_count
    const char *default_pretok; // the pre-tokenizer (src/pretok.h) used when the GGUF has no tokenizer.ggml.pre
    // Reads the hyperparameters; dies with the missing key's name when one is absent.
    void (*read_params)(const arch_desc *d, const gguf *g, arch_params *out);
    // The GGUF name of tensor t in layer il (il is ignored for the tensors outside the layers); writes it to buf and returns buf.
    char *(*tensor_name)(char *buf, size_t cap, int il, arch_tensor t);
    // True for tensors read from the file on demand (routed experts, embeddings) instead of being kept resident.
    int (*streamed)(const char *tensor_name);
};

// The descriptor of an architecture, or NULL when it is not registered.
const arch_desc *arch_find(const char *name);
// The descriptor for the model's general.architecture. On failure returns NULL and writes the reason (naming the architecture and the
// supported ones) to err.
const arch_desc *arch_from_gguf(const gguf *g, char *err, size_t errsz);
// "name1, name2" of the registered architectures.
void arch_list(char *buf, size_t cap);
// "<key_prefix>.<suffix>" (a GGUF key of the architecture), written to buf and returned.
char *arch_key(const arch_desc *d, char *buf, size_t cap, const char *suffix);
// A tensor's name, as the descriptor resolves it.
char *arch_tensor_name(const arch_desc *d, char *buf, size_t cap, int il, arch_tensor t);

extern const arch_desc arch_qwen35moe;
