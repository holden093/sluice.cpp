// Internals of the model, shared by src/model.c and the GPU backend in src/sycl/gpu_sycl.cpp.
// Nothing outside those two files includes this.
#pragma once
#include "arch.h"
#include "expert_cache.h"
#include "gguf.h"
#include "model.h"
#include "model_ple.h"
#include "pool.h"
#include "quant.h"

#include <stdio.h>

// The GPU kernel sets (src/sycl): each is specialised for a count of experts used per token (top-k routing), a most experts per layer, query heads per KV
// head and a head size. gpu_impl_for picks the set that fits a model, or returns NULL and says which count has none (model_gpu_fit adds the layer schedule:
// the GPU runs each layer once, in order). The CPU path sizes everything from the model and has no such limits.
// Every size the kernels of a set assume is a field here and is checked by gpu_impl_for at load (docs/dev/gpu-backend.md lists each with its source line).
typedef struct {
    const char *name;
    int n_used, min_experts, max_experts, group, head_dim;
    int max_embd;        // hidden size: at most this (fused rmsnorm+quant row buffer, kernels_misc.cpp)
    int embd_multiple;   // hidden size is a multiple of this
    int ff_multiple;     // expert width is a multiple of this (the batch kernels read n_in in 64s, kernels.cpp)
    int ssm_state;       // DeltaNet key/state columns (gdn, conv-tile, gated-norm kernels), when the model has recurrent layers
    int ssm_v_dim;       // DeltaNet value/state rows per head (0 means ssm_state: square state)
    int min_conv, max_conv; // conv kernel width
    int shexp_multiple;  // shared expert width is a multiple of this (batch kernels read n_in in 64s, kernels.cpp); checked from the tensor shapes at load
} gpu_impl;
const gpu_impl *gpu_impl_for(const model *m, char *why, size_t cap);
#define ROWS_PER_TASK 64
// Fewer inputs than this use single dots. See results.md, Phase 5.
#define DOT4_MIN_INPUTS 4
// Batches at least this long load experts as a scan, next to be evicted.
#define SCAN_MIN_TOKENS 16
// Cells per task when a scan is split across threads.
#define SCAN_CELLS_PER_TASK 1024
// Value dims per task. 32 F16 values are one cache line.
#define MIX_DIMS_PER_TASK 32

typedef struct {
    const gguf_tensor *t;
    uint8_t *data;
    const uint8_t *plane[3]; // split-plane pointers (XE2_*); plane[0] == data, [1..2] == NULL for GGUF
    int n_in, n_out;
    size_t row_bytes;
    quant_dot_fn dot;
    quant_dot4_fn dot4;
} matrix;

// The state of one slot of the schedule, by kind: a Gated DeltaNet slot keeps conv and DeltaNet state (advanced token by token, rolled back from snapshots),
// a full-attention slot keeps KV cells. The kind's state_ops (src/state.c) allocate, reset, save, snapshot and serialise it.
typedef struct {
    int kind;     // arch_kind of the slot's visits, -1 for a slot number no visit uses
    float *conv_state; // [channels][kernel - 1]
    float *dn_state;   // [heads][S][S]
    float *conv_snap, *dn_snap; // [snap_cap] of the above, index k - 1 undoes k tokens
    uint16_t *kv_k; // [heads_kv][ctx][head_dim]
    uint16_t *kv_v; // [heads_kv][head_dim / MIX_DIMS_PER_TASK][ctx][MIX_DIMS_PER_TASK]
    // qwen4exp's indexer cache of an attention slot: the raw key of every cell (F16, [ctx][idx_dim]) and the pooled key of every complete block of idx_compress cells
    // (F16, [ctx / idx_compress][idx_dim]); the first idx_pooled blocks have a valid pooled key (the others are made from the raw keys when a forward needs them)
    uint16_t *idx_raw, *idx_pool;
    int idx_pooled;
} slot_state;

typedef struct {
    const char *name;
    int recurrent;                                  // 1: fixed-size state (checkpoints, snapshots); 0: one entry per cache cell (KV)
    size_t (*fixed_bytes)(const model *m);          // bytes of a slot's checkpoint state (0 for cell state)
    size_t (*cell_bytes)(const model *m);           // bytes of one cache cell of one slot, in the prompt-cache file (0 for fixed state)
    void (*alloc)(model *m, slot_state *s);         // at load: the slot's memory, zeroed where it is recurrent
    void (*free)(model *m, slot_state *s);          // at model_free
    void (*reset)(model *m, slot_state *s);         // a new sequence
    void (*save)(const model *m, const slot_state *s, char *out);   // fixed_bytes of checkpoint state
    void (*load)(model *m, slot_state *s, const char *in);
    void (*snap_alloc)(model *m, slot_state *s, int n_keep);        // rollback points for n_keep tokens (shared memory when the GPU keeps them)
    void (*snap_free)(model *m, slot_state *s);                     // those of snap_cap tokens
    void (*restore)(model *m, slot_state *s, int n);                // undoes the last n tokens of the batch the snapshots were taken in
    void (*cell_read)(const model *m, const slot_state *s, int cell, void *out);       // cell_bytes of the cell
    void (*cell_write)(model *m, slot_state *s, int cell, const void *in);
    void (*cell_fill)(model *m, slot_state *s, int from, int to);   // cells [from, to) repeat the first `from` cells (bench context fill)
} state_ops;
const state_ops *state_ops_for(int kind);
size_t mem_touched(const void *p, size_t len);
size_t idx_raw_bytes(const model *m);  // the indexer cache of an attention slot (state.c)
size_t idx_pool_bytes(const model *m);
void state_mem(const model *m, size_t *kv_alloc, size_t *kv_touched, size_t *snap_alloc, size_t *snap_touched);
// A block of the resident region (zeroed, never freed before the model): where recurrent state lives.
void *model_res_alloc(model *m, size_t n);

typedef struct {
    int recurrent; // the layer's kind is Gated DeltaNet (its visits keep recurrent state); else full attention (KV cells)
    float *attn_norm, *post_norm;
    // qwen4exp: the hyper-connection mixers of the attention and the FFN block (down_inject: 256 down rows then the 4 inject rows), norms [hc][n_embd]
    float *hc_attn_norm, *hc_ffn_norm;
    matrix hc_attn_down, hc_attn_up, hc_ffn_down, hc_ffn_up;
    // the n-gram layer (only the layer that holds it): the key and value projections, the conv weights as floats [channels][kernel], the three grouped norms [hc][n_embd]
    matrix ple_key, ple_value;
    // the indexer of an attention layer: the query and key projections (BF16 [n_embd][heads * dim] and [n_embd][dim]) and their norms; idx_k.t is NULL for a layer without one
    matrix idx_q, idx_k;
    float *idx_q_norm, *idx_k_norm;
    float *ple_conv, *ple_norm_key, *ple_norm_query, *ple_norm_conv;

    // Linear attention (Gated DeltaNet)
    matrix wqkv, wqkv_gate, ssm_beta, ssm_alpha, ssm_out;
    float *ssm_conv1d; // [channels][kernel]
    float *ssm_dt, *ssm_a, *ssm_norm;

    // Full attention
    matrix wq, wk, wv, wo;
    float *q_norm, *k_norm;

    // nemochonk: static 3-stream residual weights, dense/latent MoE, LayerNorm DSA indexer
    float *hc_attn_read, *hc_attn_write, *hc_attn_mix;
    float *hc_ffn_read, *hc_ffn_write, *hc_ffn_mix, *hc_moe_read;
    float *ffn_norm, *ffn_pre_exp_norm, *ffn_routed_norm, *exp_probs_b;
    matrix ffn_up, ffn_down, ffn_latent_down, ffn_latent_up;
    float *idx_q_norm_b, *idx_k_norm_b;
    matrix idx_proj;
    int nc_has_ffn, nc_is_moe;

    // MoE
    matrix gate_inp, gate_shexp, up_shexp, down_shexp;
    matrix gate_inp_shexp;
    uint8_t *mem_gate, *mem_up, *mem_down; // whole expert tensors, MTP head only
    size_t mem_bytes[3];                    // their mapped sizes, for model_free
    size_t expert_bytes_gate, expert_bytes_up, expert_bytes_down;
    uint32_t type_gate, type_up, type_down;
    size_t row_gate, row_up, row_down;
    quant_dot_fn dot_gate, dot_up, dot_down;
    quant_dot4_fn dot4_gate, dot4_up, dot4_down;
} layer;

// A tap sees a named intermediate tensor of a layer (names: docs/dev/testing.md, the q4_layers taps; qwen4exp), width floats per token.
typedef void (*q4_tap_fn)(void *ctx, const char *name, int il, const float *data, int n_tokens, int width);
struct model {
    const arch_desc *arch; // chosen at load from general.architecture; used at load time only
    arch_step *sched;      // the layer schedule, built and checked at load by the descriptor
    int n_sched;
    pool *pool;
    int n_threads;
    int n_vocab, n_embd, n_layer, n_expert, n_used, n_ff; // n_used: experts used per token
    int n_head, n_head_kv, head_dim;
    int ssm_state, ssm_groups, ssm_vheads, ssm_kernel, ssm_inner;
    float rms_eps, freq_base;
    int n_rot;
    int rope_sections[4]; // IMRoPE dimension sections (qwen4exp); all 0 when absent
    int n_ctx, n_ubatch, n_past, rope_pos;
    int *kv_tokens;  // [n_ctx] token held by each KV cell
    int *kv_rope_pos3; // [n_ctx][3] logical M-RoPE (pos_t, pos_h, pos_w) per cell (qwen4exp, or NULL)
    int n_kv_valid;  // cells of kv_tokens that match the current history
    // Transient multimodal decode inputs (valid only during a single decode_rows call):
    const int *mrope_pos3;  // [n][3] per-token M-RoPE positions, or NULL
    const float *ext_emb;   // [ext_n][n_embd] contiguous FP32, or NULL
    int ext_n, ext_row_off, ext_tok;
    int snap_cap, n_kept;
    int gpu_rollback; // the GPU backend keeps rollback points (SYCL, Y5e): a decode with n_keep > 0 of fewer than 64 tokens runs on it, and the snapshots are shared memory it writes
    int gpu_keep;     // n_keep of the decode the GPU backend is running (set by decode_rows before gpu_decode_rows)
    size_t conv_bytes, dn_bytes; // recurrent state of one slot of kind GDN
    int n_recurrent;             // slots of recurrent state
    slot_state *slots;           // [n_slots + 1 with the MTP head]: the state of each slot of the schedule, indexed by arch_step.slot; the MTP head's KV is the slot after them
    int n_slots, head_slot;
    float *h;        // [n_h][n_embd], valid until the next decode
    int n_h;

    int embd_fd;             // the descriptor of the part that holds the token embedding (one of part_fd)
    int *part_fd, n_part_fd; // one plain descriptor per file of the model: a resident tensor is read from its own part
    uint64_t embd_off;
    size_t embd_row;
    uint64_t embd_plane_off[3]; // per-plane file offsets for split-plane XE2_* token_embd
    size_t embd_plane_row[3];   // per-plane row byte sizes for split-plane XE2_* token_embd
    uint32_t embd_type; // the type of token_embd (BF16 or XE2_*): model_read_embed_row
    uint32_t ple_type;  // the type of the n-gram table's rows (BF16)
    uint32_t ple_conv_type; // the type of the n-gram conv weights (F16 or BF16): with BF16 the conv's inputs are rounded to BF16

    layer *layers;
    float *output_norm;
    matrix output;
    // qwen4exp (hc > 0): residual streams, bottleneck rank, the head mixer that stands in for the output norm, the n-gram layer (-1: none)
    int hc, hc_rank, ple_layer, ple_image, gdn_gate_sigmoid;
    int q4_inner_taps; // a test sets it: model_q4_run_layer then also gives its tap the tensors inside the blocks (hc_down, blk_out, dn_*, at_*, ffn_*); the layer tests that count taps leave it 0
    q4_tap_fn q4_tap;  // those taps while a layer runs (NULL otherwise)
    void *q4_tap_ctx;
    float *out_hc_norm;
    matrix out_hc_down, out_hc_up;
    // qwen4exp's n-gram layer: the hash, the table reader (part 2), the conv history [hc * n_embd][ple_hist_len] of the tokens before the batch and its rollback points
    ple_hash_params ple;
    struct ple_reader *ple_rd;
    struct ple_probe *ple_probe; // test only (Q4.10n): when set, the CPU's n-gram layer copies its intermediate tensors there
    struct ple_pre *ple_pre; // the E-core worker that fetches the rows of a batch ahead (Q4.10n), created at the first job or hint
    int ple_ahead; // N1: the read-ahead of the next batch's rows: 0 not read yet, 1 on, 2 off (SLUICE_PLE_AHEAD=0), read at the model's first hint
    int ple_conv_kernel, ple_hist_len, ple_row; // ple_row: values of one table row (128)
    float *ple_hist, *ple_snap;
    // the indexer (idx_dim > 0): heads, key width, block size, blocks selected per token
    int idx_dim, idx_heads, idx_compress, idx_top_blocks;
    // One pool per expert size, since a cache has a single slot size.
    expert_cache **caches;
    int n_caches;
    int *layer_cache, *layer_local; // per layer: pool index, index within pool
    int *visit_cache, *visit_local; // per schedule position: its pool and its index among that pool's visits (what the cache is asked for: ec_acquire's visit)
    int *layer_visit0;              // per layer: the visit index (within its pool) of its first visit
    double *cache_share;            // per pool, share of the model
    size_t *cache_boost;            // per pool: bytes of a pool that holds all its layers' experts (the Y5c rule, create_caches), else 0: it keeps that size when the budget changes
    double *cache_rest;             // per pool: its share of what the budget has left after the boosted pools
    size_t boost_total;
    void (*tick)(void *);
    void *tick_ctx;
    uint32_t *expert_counts;        // [n_layer][n_expert]
    // The hot-list preload (E5.6): a list of counters [n_layer][n_expert], and the plan that fills the cache's free slots in its rank order, a chunk at a time while the UI waits for input
    uint32_t *hot_counts;
    int pre_state;                  // 0 none, 1 list loaded (not planned), 2 planned and running, 3 done or cancelled
    int *pre_ids, *pre_n, *pre_pos; // [layer][n_expert] experts in rank order, how many, how many done
    int pre_il;
    size_t pre_bytes, pre_loaded;
    double pre_t0;
    size_t resident;
    uint64_t load_read_since_drop; // model_load(): bytes read since the last periodic fd_drop_cache()

    // MTP head. It is layers[n_layer], with its own KV. mtp_past is its next position.
    size_t deferred_budget;           // a budget the governor asked for inside a decode: applied when the decode is done (E5.5)
    int has_deferred;
    int resizes;                      // model_set_cache_budget calls that changed a cache's slot limit (the governor's resizes, reported with --stats)
    int starting;                     // the released state is the start small of model_params.start_cache_bytes (its regrow has not completed yet)
    int decoding, released, regrowing; // a model_decode_rows is running (the cache cannot be released then); the expert cache is released (idle) and not regrown yet; its regrow has begun
    size_t released_bytes;            // what the release gave back (resident bytes), for the status bar and /stats
    size_t (*regrow_cap)(void *ctx);  // the governor's budget at a regrow (0: none), asked by every regrow that names no size; set by model_set_regrow_hooks
    void (*regrow_done)(void *ctx);   // a regrow is complete (the governor restarts its no-pressure wait)
    void *regrow_ctx;
    int draft_max, dump_attn; // model_params at load: whether a decode can fall back to the CPU (model_gpu_always)
    int mtp, head, n_load;
    int h_width;           // values of the hidden state the draft head reads and returns for a token: n_embd, or the streams' n_embd * hc (qwen4exp)
    const float *hid;      // [n_h][h_width], the rows model_row_h returns; NULL: m->h (n_embd wide)
    // qwen4exp's MTP head: its own head mixer (nextn.hc_head_*)
    float *mtp_hc_norm;
    matrix mtp_hc_down, mtp_hc_up;
    // NemoChonk: static 3-stream wide residual, GDP, token-level DSA, shortcut latent MoE, optional companion draft GGUF
    struct {
        int enabled, n_stream, n_householder, moe_latent, exp_weights_norm, router_bias_on_logits, idx_top_k;
        float exp_weights_scale, ln_eps, ssm_decay_min, relu_clamp;
        int mtp_il;
    } nc;
    float *hc_head_read;
    gguf *draft_g;
    int draft_fd;
    const struct draft_ops *draft; // the arch's draft ops when drafting is on (mtp), else NULL
    int mtp_past;
    unsigned mtp_epoch; // bumped when the head's sequence starts over (draft reset, checkpoint load, cache fill): the GPU head's reduced-vocabulary counts are cleared by it (src/sycl/mtp_vocab.h)
    uint8_t *head_used; // [n_expert]
    matrix eh_proj;
    float *enorm, *hnorm, *shared_head_norm;
    float *mtp_pending; // [n_embd]
    float *mtp_rows;    // [n_ubatch + 1][n_embd], copies of main h for catch-up
    int *mtp_batch_tokens;

    uint8_t *arena;
    size_t arena_cap, arena_used;
    float **attn_scores; // per thread, [n_ctx][n_head / n_head_kv rounded up to a multiple of 8]
    float *rope_table;   // [n_rot / 2][2], cos and sin for the current position

    model_timers t;

    FILE *dbg_layer, *dbg_experts, *dbg_attn;
    int dbg_attn_from;

    // Resident tensors and recurrent state, in one page-aligned locked region so the GPU
    // can import it. res_used is the bytes handed out so far.
    uint8_t *res;
    size_t res_cap, res_used;

    struct gpu *gpu; // NULL unless the model was loaded with model_params.gpu
    int gpu_logits;  // output rows of the last decode whose logits the GPU computed
    struct steer_vec *steer; // loaded activation steering vector (src/steer.h), or NULL
    float steer_scale;       // active steering scale (0.0f = strict no-op)
    struct lora_set *lora;   // runtime LoRA adapters (owned by model, freed in model_free), or NULL
    int lora_active;         // cached lora_active(lora) for fast no-op check in mat_mul
};

// KV layout keeps each scan's reads contiguous, so the prefetcher can follow them.
static inline uint16_t *kv_key(const model *m, const slot_state *s, int kh, int cell) {
    return s->kv_k + ((size_t)kh * (size_t)m->n_ctx + (size_t)cell) * (size_t)m->head_dim;
}

static inline uint16_t *kv_value(const model *m, const slot_state *s, int kh, int slice, int cell) {
    const size_t slices = (size_t)m->head_dim / MIX_DIMS_PER_TASK;
    return s->kv_v + (((size_t)kh * slices + (size_t)slice) * (size_t)m->n_ctx + (size_t)cell) * MIX_DIMS_PER_TASK;
}


// 1 when the model is within the GPU backend's fixed counts, else 0 and the reason in why.
int model_gpu_fit(const model *m, char *why, size_t cap);
int model_gpu_sparse(const model *m);
int model_gpu_over_budget(const model *m, int pos0, int n, char *why, size_t cap);

// cos and sin of each rotated pair at pos, [n_rot / 2][2]. Shared with the GPU backend.
void model_rope_table(const model *m, int pos, float *out);
// Interleaved M-RoPE table (LLAMA_ROPE_TYPE_IMROPE) for (pos_t, pos_h, pos_w), [n_rot / 2][2].
// Delegates directly to model_rope_table() when rope_sections are all 0 or pos_t == pos_h == pos_w.
void model_rope_table_mrope(const model *m, int pos_t, int pos_h, int pos_w, float *out);

// Draft operations of an architecture (arch_desc.draft). The core calls them at the points where drafting touches the model: load, free, reset, the
// checkpoint (the pending hidden state travels with the recurrent state), rollback, the bench fill, the draft step, the verify hand-over (rewind,
// catch-up) and the decode that keeps the head in step. qwen4exp's MTP head is draft_mtp_hc_ops (model.c, model_qwen4.c); nemochonk's is draft_mtp_nc_ops (model_nemochonk.c).
// State an architecture keeps next to the schedule's slots (arch_desc.extra): the core calls these where it saves, loads, resets, snapshots and rolls back the
// recurrent slots, and the bytes come after the slots' in a checkpoint (before the draft state). qwen4exp's is the n-gram layer's conv history.
typedef struct extra_ops {
    const char *name;
    void (*alloc)(model *m);                  // at load, in the resident region, zeroed
    size_t (*state_bytes)(const model *m);    // bytes in a checkpoint
    void (*reset)(model *m);                  // a new sequence
    void (*save)(const model *m, void *dst);
    void (*load)(model *m, const void *src);
    void (*snap_alloc)(model *m, int n_keep); // rollback points for n_keep tokens
    void (*snap_free)(model *m);
    void (*restore)(model *m, int n);         // undoes the last n tokens of the batch the snapshots were taken in
} extra_ops;
extern const extra_ops q4_extra_ops; // model_qwen4.c

typedef struct draft_ops {
    const char *name;
    int blocks;                                               // blocks at the end of the file the head needs (n_mtp must equal it)
    void (*load)(model *m, const gguf *g, int n_ubatch);
    void (*free)(model *m);
    void (*reset)(model *m);                                  // new sequence: position 0, pending hidden state cleared
    size_t (*state_bytes)(const model *m);                    // bytes the draft state adds to a checkpoint (after the recurrent slots)
    void (*state_save)(const model *m, void *dst);
    void (*state_load)(model *m, const void *src, int n_past);
    void (*rollback)(model *m);                               // after model_rollback: the head's position follows the main model's
    void (*fill)(model *m, int n_cells);                      // after the bench context fill
    // One pass of the head over n tokens: h_in [n][h_width] the hidden state before each token, h_out [n][h_width] the head's own, logits of the last row when not NULL.
    void (*forward)(model *m, const int *tokens, const float *h_in, int n, float *h_out, float *logits);
    void (*step)(model *m, int tok, const float *h_in, float *logits, float *h_out);
    void (*rewind)(model *m);
    void (*catchup)(model *m, const int *tokens, const float *h_in, int n, const float *h_next);
    const float *(*pending)(const model *m);
    void (*decode)(model *m, const int *tokens, int n, float *logits_out); // model_decode with the head kept in step
} draft_ops;

// The CPU operators the qwen4exp forward (src/model_qwen4.c) shares with the core (model.c).
void *model_arena_alloc(model *m, size_t n);
float *model_load_f32(model *m, const gguf *g, const char *name);          // resident tensors for the draft head's loader
void model_load_matrix(model *m, const gguf *g, const char *name, matrix *out);
float *model_load_f32_from(model *m, const gguf *g, int fd_override, const char *name);
void model_load_matrix_from(model *m, const gguf *g, int fd_override, const char *name, matrix *out);
void model_load_read_bytes(model *m, int fd, void *buf, size_t n, uint64_t off);
void model_nc_load_layers(model *m, const gguf *g, const arch_params *ap, expert_layer_spec *specs);
float *model_nc_forward(struct model *m, const float *emb, int n, int n_output, int n_keep, int pos0);
void model_mat_mul(model *m, const matrix *w, const float *in, int n, float *out);
void model_read_embed_row(const model *m, int tok, float *out);
void model_rms_norm_mul(int dim, float *y, const float *x, const float *w, float eps);
void model_attn_linear(model *m, layer *l, slot_state *st, const float *x, int n, int n_keep, float *out);
void model_attn_full(model *m, layer *l, slot_state *st, const float *x, int n, int pos0, float *out);
void model_attn_scan(model *m, slot_state *st, const float *q, int pos, const int *cells, int n_cells, float *out);
void model_gdn_gated_norm(model *m, const float *ssm_norm, float *attn, float *z, int n);
void model_ffn(model *m, layer *l, int il, int si, const float *x, int n, float *out);

void model_q4_mtp_load(model *m, const gguf *g); // the head's tensors (model_qwen4.c)
void model_q4_mtp_forward(model *m, const int *tokens, const float *h_in, int n, float *h_out, float *logits);

// qwen4exp forward (model_qwen4.c). The residual is [n][hc][n_embd] floats, one row of hc streams per token.
// model_q4_forward runs every layer on the embeddings emb [n][n_embd] and returns the head mixer's output for the last n_output tokens ([n_output][n_embd], in the arena).
float *model_q4_forward(model *m, const float *emb, int n, int n_output, int n_keep, int pos0); // arch_desc.forward of qwen4exp
// A tap sees a named intermediate tensor of a layer (the names of the reference's dumps: hc_norm, hc_inject, hc_gate, hc_mixed, hc_combine, l_last); width floats per token.
// One layer on its own: res ([n][hc][n_embd]) is its input and is replaced by its output; the attention mixer's tensors come first, then the FFN mixer's (the
// same name twice, as in the reference's dump). crop: leading rows the MoE block does not compute (0 except in the last layer of a batch). n_keep: rollback points kept. The layer that holds the n-gram operator runs it first (the tokens of the batch are m->kv_tokens[pos0 ..]). The layer's state (conv/DeltaNet or KV cells) must be fresh (pos0 = 0) unless the caller chains layers.
void model_q4_run_layer(model *m, int il, float *res, int n, int pos0, int crop, int n_keep, q4_tap_fn tap, void *tap_ctx);
// The residual at the start of a forward: the embedding repeated over the streams.
void model_q4_embed_rows(model *m, const int *tokens, int n, float *out);
// The hyper-connection operators, exported for the unit test (tests/test_q4_ops.c): x [n][hc][n_embd] -> mixed [n][n_embd] and, with n_inject = hc, inject [n][hc];
// n_inject = 0 is the head mixer. The combine adds block [n][n_embd] to every stream of res, weighted by 2 * sigmoid(inject).
void model_q4_hc_mix(model *m, int il, const float *x, int n, const float *w_norm, const matrix *down, const matrix *up, int n_inject, float *mixed, float *inject, q4_tap_fn tap, void *tap_ctx);
void model_q4_hc_combine(model *m, float *res, const float *block, const float *inject, int n);
// Two matrices over the first n_first rows of a merged projection and over the rest (the same memory).
void model_q4_split_rows(const matrix *both, int n_first, matrix *first, matrix *second);
// The n-gram operator alone (tests/test_q4_ple.c): res [n][hc][n_embd] of layer il gets the embedding's contribution; the tokens are m->kv_tokens[pos0 ..].
void model_q4_ple_op(model *m, int il, float *res, int n, int pos0, int n_keep);
// Test hook (tests/test_sycl_ple.cpp): the CPU's n-gram layer copies key [n][hc*D], value [n][D], gate [n][hc] (z) and normalized [n][hc*D] (the conv's input) into the buffers of m->ple_probe.
typedef struct ple_probe { float *key, *value, *gate, *normalized; } ple_probe;
// The token-only part of the n-gram layer (Q4.10n): the table rows of the n tokens m->kv_tokens[pos0 ..] decoded to floats, emb [n][ple.n_heads][ple_row]; p is the pool the reads use;
// *seconds (may be NULL) gets the time of the hash and the reads.
void model_q4_ple_rows(model *m, struct pool *p, int n, int pos0, float *emb, double *seconds);
// The same on the E-core worker, asynchronously: _start returns at once, _wait returns when the rows are in emb (and the seconds the hash and reads took), _free stops the worker.
// _start is the current batch's job alone (the test hook gpu_sycl_q4_ple; it settles an ahead job first); the forward starts a batch with _batch.
void model_q4_ple_pre_start(model *m, int n, int pos0, float *emb);
double model_q4_ple_pre_wait(model *m);
void model_q4_ple_pre_free(model *m);
// N1, the read-ahead of the next batch's rows (src/model_qwen4.c, docs/dev/gpu-backend.md): _hint is the qwen4exp part of model_decode_hint (the model-free tests call it directly: they have
// no GPU backend); _batch starts a batch whose ids q4_run wrote into m->kv_tokens[pos0 ..] and returns the buffer of its rows (emb, or emb_ahead when the ahead job read exactly this batch;
// an ahead job then goes into the other one); _settle stops and drops the ahead job and the pending hint (model_reset, model_set_history, model_state_load, model_rollback, gpu_destroy, the
// CPU's n-gram layer, _free); _idle (tests) waits until no job is pending or running.
void model_q4_ple_pre_hint(model *m, const int *ids, int n);
float *model_q4_ple_pre_batch(model *m, const int *tokens, int n, int pos0, float *emb, float *emb_ahead);
void model_q4_ple_pre_settle(model *m);
void model_q4_ple_pre_idle(model *m);

// The indexer of qwen4exp (src/model_idx.c): per token, which cells the attention of an indexed layer reads. A token whose context holds no more blocks than the budget reads
// them all (count -1: the dense scan); else the top idx_top_blocks blocks by score and the cells of its own incomplete block (cells[t], ascending).
typedef struct {
    int *count;   // [n]: -1 dense, else the number of selected cells
    int **cells;  // [n]
} idx_sel;
// Stores the raw indexer keys of the batch (x is the layer's mixed input [n][n_embd]) in the slot, pools the blocks the batch completes, and selects. Rows of sel are in the arena.
void model_idx_prepare(model *m, const layer *l, slot_state *st, const float *x, int n, int pos0, idx_sel *sel);
// The first half of model_idx_prepare, without any selection: the raw keys of the batch (F16, into st->idx_raw) and the pooled keys of the blocks complete after it (st->idx_pool). The GPU's
// sparse path (LP-B12, SLUICE_GPU_SPARSE=1) calls this, then selects and attends on the device (src/sycl/lp_sparse.cpp). Returns the number of complete blocks after the batch.
int model_idx_keys(model *m, const layer *l, slot_state *st, const float *x, int n, int pos0);
// model_idx_prepare for the CPU forward: also tells the test hook the attention's queries.
void model_idx_prepare_q(model *m, const layer *l, slot_state *st, const float *x, const float *attn_q, int n, int pos0, idx_sel *sel);
// Test hooks of the CPU forward (LP-B12, tests/lp_hybrid.cpp; both NULL in every other run). selected is called by model_idx_prepare_q after the CPU's selection and before the dump of the picks:
// x is the attention's input [n][n_embd], q the attention's queries [n][heads][head_dim] (rotated), and the hook may read or REPLACE the cells of the sparse tokens (sel->count[t] >= 0; the arrays are
// big enough for any selection). attended is called by attn_full after the scan with the CPU's output a [n][heads][head_dim], which it may read or replace.
typedef struct {
    void (*selected)(model *m, const layer *l, slot_state *st, const float *x, const float *q, int n, int pos0, idx_sel *sel);
    void (*attended)(model *m, const layer *l, slot_state *st, int n, int pos0, const idx_sel *sel, float *a);
} model_test_hooks_t;
extern model_test_hooks_t model_test_hooks;
// The number of entries of the reference's score array for a batch that leaves nblocks complete blocks: max(64, round_up(nblocks + 1, 64)).
int model_idx_pool_pad(int nblocks);
// Scores of blocks [b0, b1) of one token: q [heads][dim] (normed and rotated), the slot's pooled keys.
void model_idx_score(const model *m, const slot_state *st, const float *q, int b0, int b1, float *out);
