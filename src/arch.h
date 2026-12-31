// Model architectures. model_load picks one descriptor from general.architecture at load time; everything that names a GGUF key or a
// tensor of one architecture lives in that architecture's file (src/arch_<name>.c), not in the core. Load-time resolvers run once; arch_desc.forward runs once per batch, extra ops run at state transitions, and draft ops run during drafting.
// A new architecture adds a file with one arch_desc and one line in the registry of src/arch.c (docs/dev/model.md).
#pragma once
#include "gguf.h"

#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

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
    int gdn_gate_sigmoid; // the gated DeltaNet output norm gates with sigmoid(z) instead of silu(z) (qwen4exp)
    // qwen4exp (src/arch_qwen4exp.c): hyper-connections, the sparse-attention indexer, the n-gram (PLE) embedding. Zero in every other architecture.
    struct {
        int hc, hc_rank;                     // residual streams, bottleneck rank of the mixers
        int rope_sections[4];                // IMRoPE dimension sections (e.g. [11, 11, 10, 0]); all 0 when absent
        int idx_heads, idx_dim, idx_top_k;   // indexer query heads, key width, token budget
        int compress[64];                    // per block: the indexer's block size (0: no indexer)
        int is_attn[64];                     // per block: 1 for a full-attention block (recurrent_layers false)
        int ple_layer, ple_ngram, ple_heads, ple_conv, ple_eos, ple_image, ple_row; // n-gram embedding: the layer, n-gram size, heads per n-gram, conv kernel, token ids, row width
        uint64_t ple_mult[8];                // layer_multipliers, one per n-gram position
        uint64_t ple_off[16], ple_vocab[16]; // per head: first row and number of rows
        int ple_n_heads;                     // (ngram - 1) * heads
    } q4;
    // nemochonk (src/arch_nemochonk.c): static 3-stream residual, GDP recurrent layers, token-level DSA MQA, Shortcut Latent MoE. Zero in every other architecture.
    struct {
        int enabled;
        int n_stream;              // 3 (hyper_connection.count)
        int n_householder;         // 3 (GDP rank-1 updates per token)
        int moe_latent;            // 768 (moe_latent_size)
        int n_expert_shared;       // 1
        int exp_gating;            // 2 (SIGMOID)
        int exp_weights_norm;      // 1 (NORMALIZED_SIGMOID)
        float exp_weights_scale;   // 3.16
        int router_bias_on_logits; // 0 ("score") or 1 ("logit")
        float ln_eps;              // 1e-6 (LayerNorm epsilon for DSA indexer)
        float ssm_decay_min;       // 0.0f if absent, < 0 if clamped
        float relu_clamp;          // 16.0f
        int idx_heads, idx_dim, idx_top_k;
        int is_attn[64];           // 1: MQA/DSA (n_head_kv[il] == 1), 0: GDP (n_head_kv[il] == 0)
        int n_ff_dense[64];        // per-block dense FFN width (0 if none)
        int n_ff_exp[64];          // per-block MoE expert width (0 if none)
    } nc;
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
    // qwen4exp: merged projections, hyper-connection mixers, the indexer, the n-gram layer, the MTP head's mixer
    ARCH_T_ATTN_QKV_GATE, ARCH_T_SSM_BETA_ALPHA,
    ARCH_T_HC_ATTN_NORM, ARCH_T_HC_ATTN_DOWN_INJECT, ARCH_T_HC_ATTN_UP, ARCH_T_HC_FFN_NORM, ARCH_T_HC_FFN_DOWN_INJECT, ARCH_T_HC_FFN_UP,
    ARCH_T_OUT_HC_NORM, ARCH_T_OUT_HC_DOWN, ARCH_T_OUT_HC_UP,
    ARCH_T_IDX_Q_PROJ, ARCH_T_IDX_K_PROJ, ARCH_T_IDX_Q_NORM, ARCH_T_IDX_K_NORM,
    ARCH_T_PLE_KEY, ARCH_T_PLE_VALUE, ARCH_T_PLE_CONV1D, ARCH_T_PLE_NORM_KEY, ARCH_T_PLE_NORM_QUERY, ARCH_T_PLE_NORM_CONV, ARCH_T_PLE_TABLE,
    ARCH_T_MTP_HC_HEAD_NORM, ARCH_T_MTP_HC_HEAD_DOWN, ARCH_T_MTP_HC_HEAD_UP,
    // nemochonk: static 3-stream residual, dense/latent MoE, LayerNorm DSA indexer
    ARCH_T_HC_HEAD_READ, ARCH_T_HC_ATTN_READ, ARCH_T_HC_ATTN_WRITE, ARCH_T_HC_ATTN_MIX,
    ARCH_T_HC_FFN_READ, ARCH_T_HC_FFN_WRITE, ARCH_T_HC_FFN_MIX, ARCH_T_HC_MOE_READ,
    ARCH_T_FFN_NORM, ARCH_T_FFN_UP, ARCH_T_FFN_DOWN,
    ARCH_T_FFN_PRE_EXP_NORM, ARCH_T_EXP_PROBS_B, ARCH_T_FFN_LATENT_DOWN, ARCH_T_FFN_LATENT_UP, ARCH_T_FFN_ROUTED_NORM,
    ARCH_T_IDX_Q_NORM_B, ARCH_T_IDX_K_NORM_B, ARCH_T_IDX_ATTN_Q_B, ARCH_T_IDX_ATTN_K, ARCH_T_IDX_PROJ,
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

// A supported n-gram table file: its size and the FNV-1a 64 of the 1 MiB at byte 1 MiB and of its last 1 MiB.
typedef struct {
    uint64_t size, head, tail;
} arch_table;

// 1 when the file is one of the n listed tables (model_ple.c).
int ple_table_known(const char *path, const arch_table *list, int n);
// Optional draft operations (MTP drafting): defined in model_impl.h, implemented where the model's forward helpers are (model.c). An architecture
// without them (draft == NULL) loads and runs without drafting; --draft-max > 0 is refused at load with a message naming the architecture.
struct draft_ops;
struct extra_ops;
struct model;
extern const struct draft_ops draft_mtp_hc_ops; // qwen4exp's MTP head, a block of hyper-connection streams (model.c, model_qwen4.c)
extern const struct draft_ops draft_mtp_nc_ops; // nemochonk's MTP head, single-stream MQA/DSA + MoE (model_nemochonk.c)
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
    // Optional: checks that the file has every tensor of the model, with the shapes and types the architecture expects, and no other (err names the first problem);
    // writes one line of memory by kind to report when it is not NULL. Returns 1 when the file is complete.
    int (*check)(const arch_desc *d, const gguf *g, const arch_params *p, char *err, size_t errsz, FILE *report);
    // Optional: the forward pass of this architecture is not built yet: model_load checks the file (check), reports and stops with this message.
    const char *not_ready;
    // Optional, with not_ready: the name of an environment variable that lets model_load go on anyway (a test switch for a forward that is not finished; the run prints a warning).
    const char *not_ready_switch;
    // The draft operations, or NULL (no drafting).
    const struct draft_ops *draft;
    // The model reads an n-gram table that may come from a separate file (--ngram-table).
    int ngram_table;
    // The supported table files (docs/models/supported-files.md): a named file that is none of them gets a warning.
    const arch_table *tables;
    int n_tables;
    // Optional: the forward pass of the layers, in place of the core's schedule loop (qwen4exp: hyper-connection streams): given the embeddings emb [n][n_embd] of the batch at pos0,
    // runs every layer and returns the [n_output][n_embd] rows that output.weight reads (in the model's arena). NULL: the core's loop.
    float *(*forward)(struct model *m, const float *emb, int n, int n_output, int n_keep, int pos0);
    // Optional: state beyond the schedule's slots that checkpoints, resets and rollback must carry (qwen4exp: the n-gram layer's conv history).
    const struct extra_ops *extra;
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

// Reads integer element i from a GGUF array kv (u8/i8/bool/u32/i32/u64/i64).
static inline uint64_t arch_kv_elem(const gguf_kv *kv, uint64_t i) {
    const uint8_t *p = kv->data;
    switch (kv->el_type) {
        case 4: case 5: { uint32_t v; memcpy(&v, p + 4 * i, 4); return v; }
        case 10: case 11: { uint64_t v; memcpy(&v, p + 8 * i, 8); return v; }
        case 7: case 0: case 1: return p[i];
    }
    return 0;
}

// Human-readable name of a GGML/.sluice tensor type for diagnostics.
static inline const char *arch_type_name(uint32_t t) {
    switch (t) {
        case T_F32: return "F32";
        case T_F16: return "F16";
        case T_BF16: return "BF16";
        case T_XE2_Q8: return "XE2_Q8";
        case T_XE2_Q4: return "XE2_Q4";
        case T_XE2_Q3: return "XE2_Q3";
        case T_XE2_Q2: return "XE2_Q2";
        default: return "an unknown type";
    }
}

extern const arch_desc arch_qwen4exp;
extern const arch_desc arch_nemochonk;
