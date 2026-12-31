#pragma once
// GPU backend: the forward pass on the integrated GPU, the default (--cpu turns it off): SYCL (src/sycl/gpu_sycl.cpp) in the default
// build, a stub (src/sycl/gpu_stub.c) in a CPU-only build (SLUICE_SYCL=OFF); both implement this interface. Weights,
// KV, recurrent state and expert cache slots stay where the CPU path keeps them, imported
// without copies, so the two paths share all state and either can run any decode. Experts
// are still loaded by the CPU from NVMe: after each layer's routing the GPU waits while the
// CPU pins that layer's experts and writes their addresses.

#include <stddef.h>

struct model;
struct lora_set;
typedef struct gpu gpu;

// 1 when this build has a GPU backend (SYCL), 0 in a CPU-only build (the stub): the default thread count follows the backend that decodes (main.c).
int gpu_backend_present(void);

// Dies if there is no integrated GPU or a weight type has no GPU kernel.
gpu *gpu_create(struct model *m);
void gpu_destroy(gpu *g);

// model_decode_rows for n_keep == 0. With at most GPU_LOGIT_ROWS output rows it also
// computes their logits, and sets model.gpu_logits to their count.
void gpu_decode_rows(struct model *m, const int *tokens, int n, int n_output);
#define GPU_LOGIT_ROWS 8

// Q4.9f-c-draft: one pass of qwen4exp's MTP head on the GPU (the default; SLUICE_Q4_MTP_GPU=0 switches it off), the arguments of model_q4_mtp_forward. Returns 1 when it ran (h_out, logits and m->mtp_past are the CPU head's), 0 when the CPU head must (no GPU,
// the switch off, a context or weight type the GPU kernels do not take). The stub returns 0. h_out NULL (with logits NULL) asks for the head's state only (its cells, indexer keys and position): the short pass; the caller then passes a buffer when 0 comes back,
// because the CPU head writes h_out (mtp_catchup, model.c).
int gpu_q4_mtp(struct model *m, const int *tokens, const float *h_in, int n, float *h_out, float *logits);

// NemoChonk MTP head on the GPU (SLUICE_NC_MTP_GPU=0 switches it off). Returns 1 when it ran on GPU, 0 when CPU head must run.
int gpu_nc_mtp(struct model *m, const int *tokens, const float *h_in, int n, float *h_out, float *logits);

// Imported regions so far and still live (SLUICE_TEST_MEM_TRACE, tools/soak.py); 0 and 0 without a GPU backend.
void gpu_import_counts(size_t *total, size_t *live);
// Bytes of the imported regions that are live now (views of memory sluice owns, not extra memory), and the backend's own region: the activations, allocated and resident.
size_t gpu_import_live_bytes(void);
void gpu_mem(const gpu *g, size_t *act_alloc, size_t *act_touched, size_t *heap_bytes); // heap_bytes: the backend's C heap arrays (heat, keys, handoff scratch)

// Logits of output row `row` of the last GPU decode, for row < model.gpu_logits.
const float *gpu_row_logits(const gpu *g, int row);

// Attaches (or clears when ls is NULL or inactive) runtime LoRA adapters on the GPU backend.
void gpu_lora_attach(gpu *g, const struct lora_set *ls);

// Zero-copy import/release of a page-aligned host mmap buffer (returns 1 if imported, 0 otherwise).
int gpu_import_region(void *ptr, size_t bytes);
void gpu_release_region(void *ptr);

