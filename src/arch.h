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

// The layer schedule: the order in which the forward pass visits layers. One entry per visit.
typedef enum { ARCH_KIND_GDN, ARCH_KIND_ATTN, ARCH_KIND_COUNT } arch_kind;
typedef struct {
    int physical;   // the layer whose weights this visit uses (blk.<physical>)
    int kind;       // arch_kind: which whole-layer operations run
    int slot;       // the state this visit reads and writes (conv/DeltaNet state or KV cells): one slot per visit, never shared
    int pass;       // which visit of the physical layer this is: 0 for the first, 1 for its second, ...
    int prev_bank;  // schedule index of the visit whose state bank this one continues from, or -1 (always -1 for pass 0). Only range-checked until an architecture uses it: nothing reads it yet
} arch_step;
#define ARCH_MAX_STEPS 512

typedef struct arch_desc arch_desc;
// Optional draft operations (MTP drafting): defined in model_impl.h, implemented where the model's forward helpers are (model.c). An architecture
// without them (draft == NULL) loads and runs without drafting; --draft-max > 0 is refused at load with a message naming the architecture.
struct draft_ops;
extern const struct draft_ops draft_mtp_ops; // qwen35moe's MTP head (model.c)
struct arch_desc {
    const char *name;       // the value of general.architecture
    const char *key_prefix; // GGUF keys of this architecture start with "<key_prefix>."
    int default_expert_used;    // experts used per token when the GGUF has no <prefix>.expert_used_count
    const char *default_pretok; // the pre-tokenizer (src/pretok.h) used when the GGUF has no tokenizer.ggml.pre
    // Reads the hyperparameters; dies with the missing key's name when one is absent.
    void (*read_params)(const arch_desc *d, const gguf *g, arch_params *out);
    // The GGUF name of tensor t in layer il (il is ignored for the tensors outside the layers); writes it to buf and returns buf.
    char *(*tensor_name)(char *buf, size_t cap, int il, arch_tensor t);
    // Writes the schedule of a model with n_layer layers (not counting an MTP block) to out (room for ARCH_MAX_STEPS) and returns the number of
    // entries, or -1 with the reason in err. The result is checked with arch_schedule_check.
    int (*build_schedule)(const arch_desc *d, const arch_params *p, int n_layer, arch_step *out, char *err, size_t errsz);
    // True for tensors read from the file on demand (routed experts, embeddings) instead of being kept resident.
    int (*streamed)(const char *tensor_name);
    // The draft operations, or NULL (no drafting).
    const struct draft_ops *draft;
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
// Checks a schedule against the n_layer physical layers. 1 when it is usable; else 0 and the reason in err. Rules: 1..ARCH_MAX_STEPS entries; physical in
// range and every physical layer visited; a known kind; the visits of one layer have one kind and are numbered pass 0, 1, ... in order; every visit has a
// state slot of its own (a slot holds one visit's state, so a layer visited again needs another slot); prev_bank is -1 or an index into the schedule, and -1
// for pass 0.
int arch_schedule_check(const arch_step *s, int n, int n_layer, char *err, size_t errsz);
// Builds the descriptor's schedule and checks it. Same result convention.
int arch_schedule(const arch_desc *d, const arch_params *p, int n_layer, arch_step *out, char *err, size_t errsz);

// A tensor's name, as the descriptor resolves it.
char *arch_tensor_name(const arch_desc *d, char *buf, size_t cap, int il, arch_tensor t);

extern const arch_desc arch_qwen35moe;
