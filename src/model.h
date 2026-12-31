#pragma once
#include "expert_cache.h"
#include "gguf.h"
#include "model_ple.h"
#include "pool.h"

struct arch_desc;
struct lora_set;
#include <stdio.h>

typedef struct model model;

// The largest draft_max model_load accepts (--draft-max): the verify batch (1 + drafts) stays below 64 rows, where the GPU path keeps rollback points, and the
// rollback snapshots (about 63 MiB a slot, locked and imported into the GPU at load) stay bounded.
#define MODEL_MAX_DRAFT 62

typedef struct {
    int n_ctx;
    int n_ubatch;
    size_t expert_cache_bytes;
    int n_threads;
    int mtp; // load the MTP draft head, and run it on every decoded token
    int draft_max; // --draft-max: the largest n_keep of a verify decode; a GPU backend that keeps rollback points allocates and imports its snapshots at load
    const char *draft_model; // --draft-model: companion GGUF carrying the MTP head when the main model file has none
    int gpu; // decode on the integrated GPU (src/sycl/gpu_sycl.cpp) where it can, else on the CPU
    int dump_attn; // --dump-attn: the CPU decodes (the attention dump is a CPU debug path), so a GPU backend must leave the expert slots in the GGUF layout
    const struct arch_desc *arch_override; // tests: use this architecture descriptor instead of the one named by the GGUF (NULL: the GGUF's)
    size_t start_cache_bytes; // 0: the cache starts at its full size; else (SYCL, interactive runs) it starts at this size and model_regrow_start brings it to its size in the background (E5.4)
    int fixed_cache; // the expert cache keeps its size (no governor, no --mem-target-gib): a SYCL build then allocates every cache piece at load
    const int *cpus; // optional CPU list of length n_cpus (NULL: default 0..n_threads-1)
    int n_cpus;
    int no_pin; // 1: do not pin pool worker threads to specific CPUs
} model_params;

// Cumulative seconds on the main thread, except the pool's busy total, which
// sums all threads. io and the pool fields overlap the stages they run inside.
typedef struct {
    double embed, routing, experts, shared, deltanet, deltanet_update, attention, attention_scan, lm_head, mtp;
    double gpu; // waiting for the GPU, which covers all stages except embed and routing
    double io;
    double ple; // the n-gram table reads (qwen4exp): the E-core worker's hash and read seconds of the batches' jobs and of the read-ahead's jobs (overlapped work, not a wait)
    double ple_wait; // the forward blocked for n-gram rows (qwen4exp on the GPU): at the n-gram layer, and at a batch's start for its read-ahead or to drop one (N1)
    uint64_t ple_ahead_used, ple_ahead_dropped; // batches whose rows came from the read-ahead; read-aheads dropped (N1)
    double idx; // the indexer (qwen4exp): keys, pooling, scores, selection, inside attention
    double pool_wake, pool_wait, pool_wall, pool_busy;
    uint64_t pool_runs;
} model_timers;

model *model_load(const char *path, const gguf *g, const model_params *p);
void model_free(model *m);
// Transfers ownership of ls (may be NULL) to m; model_free frees it. Also attaches active adapters to the GPU backend if present.
void model_set_lora(model *m, struct lora_set *ls);
const struct lora_set *model_lora(const model *m);

int model_n_vocab(const model *m);
int model_n_past(const model *m);
int model_rope_pos(const model *m); // logical M-RoPE position (equals model_n_past for text-only)
int model_n_threads(const model *m);
int model_n_ctx(const model *m);

// Optional external FP32 embedding rows for multimodal decode (e.g. from mmproj_img_emb).
// Substituted in order for tokens matching img_tok instead of reading token_embd.
typedef struct {
    const float *data;   // [n_rows][n_embd] contiguous FP32 (page-aligned mmap base when is_mmap != 0)
    size_t mmap_bytes;   // byte size of mmap region when is_mmap != 0
    int is_mmap;         // 1 if data is a page-aligned mmap region eligible for zero-copy GPU import
    int n_rows;          // total rows in data
    int row_offset;      // starting row index for the current batch (used across n_ubatch splits)
    int img_tok;         // placeholder token id matching external rows (e.g. <|image_pad|>)
} model_ext_emb;

// Zero-copy import/release of a page-aligned host mmap region on the GPU backend (no-op on CPU).
// Returns 1 if imported, 0 if skipped/CPU/unavailable. Caller must release BEFORE munmap.
int model_gpu_import_region(const model *m, void *ptr, size_t bytes);
void model_gpu_release_region(const model *m, void *ptr);

// Decodes tokens at the current position and writes the last token's logits.
// n must not exceed n_ubatch, and the context must have room.
void model_decode(model *m, const int *tokens, int n, float *logits);

// A hint for the n-gram read-ahead (qwen4exp on the GPU, N1): after the batch of the NEXT model_decode or
// model_decode_rows, the batch after it starts right behind it and is these n_next tokens. The model copies
// them. Advice only: a wrong or missing hint never changes a result. Ignored without an n-gram layer, on
// the CPU, with SLUICE_PLE_AHEAD=0, for fewer than 64 or more than n_ubatch tokens, and when that batch
// would end past the context; a second hint before the next decode replaces the first.
void model_decode_hint(model *m, const int *next_tokens, int n_next);

// Decodes tokens with optional external embeddings (ext) and optional per-token M-RoPE positions
// (mrope_pos3: [n][3] holding {pos_t, pos_h, pos_w} per token, or NULL for sequential text).
void model_decode_rows_emb(model *m, const int *tokens, const model_ext_emb *ext,
                           const int *mrope_pos3, int n, int n_output, int n_keep);

// Decodes tokens at the current position without computing logits. The last
// n_output rows get an output, read with model_row_h and model_row_logits until
// the next decode. The last n_keep tokens can be undone with model_rollback.
// Keeping costs about 63 MiB per token, so pass 0 when it is not needed.
void model_decode_rows(model *m, const int *tokens, int n, int n_output, int n_keep);

// Row 0 is the first of the n_output rows. h is the state after output_norm, [n_embd].
const float *model_row_h(const model *m, int row);
void model_row_logits(model *m, int row, float *logits);
// The tokens of context that this run can hold (n_ctx, or less on the GPU); why: the reason when the GPU's attention reach is the limit, else "" (model.c).
int model_context_reach(const model *m, char *why, size_t cap);
// 1 and the reason when the model runs on the GPU and a prompt of n_tokens is longer than the GPU answers (qwen4exp with SLUICE_GPU_SPARSE=0: 2,051 tokens; by default the GPU's sparse path answers any context); 0 otherwise.
int model_gpu_prompt_refusal(const model *m, int n_tokens, char *why, size_t cap);
// 1 when this file can draft (its architecture has draft operations and the file holds the MTP blocks they need); 0 otherwise. Used where drafting comes from a default, not from --draft-max.
int model_file_can_draft(const gguf *g);
int model_on_gpu(const model *m); // 1: this model decodes on the GPU (0 also where the GPU was asked for and there is none)

// MTP draft head. model_decode runs it on every token, so its KV and pending h stay
// in step. For model_decode_rows the caller does this with model_mtp_catchup.
//
// model_mtp_step decodes tok with h_in at the head's next position, and writes its
// logits and next h. h_in and h_out may be the same buffer.
void model_mtp_step(model *m, int tok, const float *h_in, float *logits, float *h_out);
// Moves the head back to the main model's position, dropping drafted cells.
void model_mtp_rewind(model *m);
// Decodes accepted tokens, each paired with the main h of the position before it.
// h_in is [n][n_embd], and pending h becomes h_next.
void model_mtp_catchup(model *m, const int *tokens, const float *h_in, int n, const float *h_next);
// h of the last decoded position, zero at the start of a sequence.
const float *model_mtp_pending_h(const model *m);
int model_n_embd(const model *m);
// The values of the hidden state of one position that the draft head takes (model_row_h, model_mtp_*): n_embd, or n_embd times the residual streams for qwen4exp.
int model_h_width(const model *m);
// Experts of the head that have been used (out of the model's expert count).
int model_mtp_experts_used(const model *m);

// Undoes the last n tokens of the latest model_decode_rows, up to its n_keep.
// The other kept points are gone afterwards.
void model_rollback(model *m, int n);

// Recurrent state, conv state, position and token history. A state stays usable
// only while the KV cells below its position hold its tokens, and
// model_state_load returns 0 and changes nothing when they do not.
typedef struct model_state model_state;
model_state *model_state_new(const model *m);
void model_state_free(model_state *s);
void model_state_save(const model *m, model_state *s);
int model_state_load(model *m, const model_state *s);

// For the prompt cache file. model_state_data returns the state's recurrent and conv
// values as one block. model_state_set_position marks a block just filled from disk
// as belonging to the first pos tokens of the current history.
void *model_state_data(const model_state *s, size_t *bytes);
void model_state_set_position(const model *m, model_state *s, int pos);

// Tokens held by the valid KV cells. model_set_history replaces them, leaving the
// position at 0 with cleared state. Their cells must be written by the caller.
const int *model_history(const model *m, int *n);
void model_set_history(model *m, const int *tokens, int n);
size_t model_kv_cell_bytes(const model *m);
void model_kv_cell_read(const model *m, int cell, void *out);
void model_kv_cell_write(model *m, int cell, const void *in);

// Clears KV position, recurrent state and conv state. The expert cache stays warm.
void model_reset(model *m);

// Timing only: fills the KV cache to n_cells by repeating the cells decoded so far
// and moves the position there. Logits after this call are meaningless.
void model_bench_fill_context(model *m, int n_cells);

model_timers model_get_timers(const model *m);
// The n-gram table reader's counters (qwen4exp), zero for a model without one.
ple_stats model_ple_stats(const model *m);

// Expert cache budget, split across the pools in proportion to their share of the
// model. Each pool keeps room for one layer. Resident is what is in use now.
void model_set_cache_budget(model *m, size_t bytes);
int model_n_pools(const model *m);
int model_regrow_ready(const model *m); // a regrow has begun and its pieces are all there (model_regrow_wait would not wait)
void model_pool_slots(const model *m, int i, int *slots, int *max_slots);
uint64_t model_pool_quota_batches(const model *m, int i); // batches that ran with pool i's per-layer quota // pool i's slot limit now and its most (every expert of its layers)
int model_cache_resizes(const model *m); // how many calls of model_set_cache_budget changed a cache's slot limit

// Idle release of the expert cache (E5.2). With the GPU idle (dies when called inside a decode) model_release_cache shrinks every expert cache to floor_bytes
// (at least one layer's experts each), frees the emptied pieces now and trims the scratch arena; it returns the resident bytes given back, or (size_t)-1 and
// changes nothing when experts are pinned or the model is already released. model_regrow_start restores the sizes and starts making the pieces (in parallel);
// model_regrow_wait returns when they are ready (model_regrow_cache does both). model_decode_rows waits for a regrow by itself and regrows a released model
// first, so no import happens inside a forward. While released the governor must not grow the cache: model_cache_released tells it.
size_t model_release_cache(model *m, size_t floor_bytes);
// The governor and the regrow: cap(ctx) is the budget a regrow that names no size is limited to (0: none), done(ctx) is called when a regrow is complete.
// model_set_cache_budget does nothing while the cache is released or regrowing: the regrow takes the governor's budget through cap.
// The hot-list preload (E5.6, ds4's idea): model_hot_list_load reads a list of "layer expert count" lines (a '#' line may name 'layers N experts M': it must match the model); model_preload_start
// arms it; model_preload_step (the UI's idle loop, between turns, never inside a decode) acquires one chunk of the hottest experts into free slots (never evicts: only free slots under the
// current limit are filled, so the governor's budget holds) and returns 1 while there is more to do now, 2 while it must wait (a cache growing at start, a released cache), 0 when done.
// Returns the bytes loaded so far; the experts load layer by layer, each layer in rank order, as model_preload does.
int model_hot_list_load(model *m, const char *path, char *err, size_t errsz);
int model_has_hot_list(const model *m);
void model_preload_start(model *m);
int model_preload_step(model *m, int max_experts);
void model_preload_cancel(model *m);
size_t model_preload_loaded(const model *m);
const char *model_arch_name(const model *m);
void model_set_regrow_hooks(model *m, size_t (*cap)(void *ctx), void (*done)(void *ctx), void *ctx);
void model_regrow_start(model *m);                      // to the size before the release
void model_regrow_start_to(model *m, size_t max_bytes); // to at most max_bytes (the governor's budget; 0: no cap)
void model_regrow_wait(model *m);
void model_regrow_cache(model *m);
int model_cache_released(const model *m);   // released and not regrown yet (a regrow that has begun counts: the governor leaves the cache alone)
int model_cache_starting(const model *m); // the cache started small (model_params.start_cache_bytes) and has not reached its size yet (its growth may be held or under way)
int model_cache_given_back(const model *m); // given back and its regrow not begun: what the status bar and /stats show
size_t model_cache_released_bytes(const model *m);
void model_cache_limits(const model *m, size_t *min_bytes, size_t *max_bytes);
size_t model_cache_resident(const model *m);
// Expert cache pieces summed over the caches (SYCL builds with a device; all zero otherwise): live, pending
// (emptied by a shrink, freed at the end of the next decode), allocated and freed so far.
expert_pieces model_cache_pieces(const model *m);
// Bytes of the cache pieces allocated now (pending ones included, they are still allocated) and cumulative bytes freed.
// Both 0 when the cache is not in shared pieces. Pieces are outside RSS, so the governor adds them to its reading.
void model_cache_piece_bytes(const model *m, size_t *live_bytes, uint64_t *freed_bytes);
// The same, only for caches whose pieces are outside RSS (what the governor must add to RSS, and what returns late):
// 0 when the pieces are locked anonymous memory, which RSS already counts.
void model_cache_outside_rss(const model *m, size_t *live_bytes, uint64_t *freed_bytes);

// Called on the decoding thread between layers, when the cache can be resized.
void model_set_tick(model *m, void (*fn)(void *), void *ctx);

// Returns decode scratch memory to the system.
void model_trim_scratch(model *m);

// Use counts of each expert, remembered between runs. model_counts_load returns NULL
// on success or when the file does not exist, otherwise the reason it was ignored.
const char *model_counts_load(model *m, const char *path, uint64_t identity);
void model_counts_save(const model *m, const char *path, uint64_t identity);

// Loads the most used experts into the cache, up to this many bytes. Returns the bytes loaded.
size_t model_preload(model *m, size_t bytes);

// Totals over the expert pools.
expert_stats model_expert_stats(const model *m);
size_t model_resident_bytes(const model *m);

// Opt-in expert residency and routing telemetry across all expert cache pools.
void model_set_expert_telemetry(model *m, int on);
int model_expert_telemetry_enabled(const model *m);
void model_expert_dims(const model *m, int *n_layers, int *n_experts);
int model_expert_map_snapshot(model *m, ec_expert_snapshot *out, size_t cap, int reset);

// Where the memory is, by kind (E5.1). One item per kind: bytes allocated and the part resident in RAM now (mincore, read when asked, nothing counted in a hot
// path); locked kinds are the sluice-owned regions (mlock ONFAULT: pages are locked as touched, but VmLck counts a locked range whole, so the allocated bytes of the locked kinds add up to VmLck). The scratch arena's alloc is its virtual reserve.
typedef struct {
    const char *kind;
    uint64_t alloc, touched;
    int locked;
} mem_item;
enum { MEM_MAX_ITEMS = 13 };
int model_mem_items(const model *m, mem_item *out); // returns the number of items
// The report as text: the items, the sum of the locked kinds against VmLck, the sum of all against VmRSS (both shown with the difference and what it is),
// and the GPU imports. extra_kind/extra_bytes: one more host kind the caller owns (the prompt cache's checkpoints), or NULL.
void model_mem_report(const model *m, const char *extra_kind, uint64_t extra_bytes, char *buf, size_t cap);

// Debug dumps of each layer's output and routed experts, in the reference tool's format.
void model_set_debug(model *m, FILE *layer_out, FILE *experts_out);
// For debugging: each attention scan at or after from_pos (queries and results),
// and the attention layers' KV cells. See model.c for the formats.
void model_set_attn_dump(model *m, FILE *out, int from_pos);
void model_dump_kv(const model *m, FILE *out);

// Activation steering (src/steer.h): loads a GGUF control vector or raw SLVS file and sets the active scale.
// Passing path == NULL clears steering. Returns 0 on success, -1 with err populated on failure.
int model_set_steer(model *m, const char *path, float scale, int mode, int layer_first, int layer_last, char *err, size_t errsz);
void model_set_steer_scale(model *m, float scale);
float model_steer_scale(const model *m);
int model_steer_loaded(const model *m);
void model_steer_fingerprint(const model *m, char out_hex[65]);
void model_steer_fingerprint_at(const model *m, float scale, char out_hex[65]);
uint64_t model_steer_fingerprint_u64(const model *m);
