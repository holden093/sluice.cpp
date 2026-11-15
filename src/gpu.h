#pragma once
// GPU backend: the forward pass on the integrated GPU, the default (--cpu turns it off): Vulkan (src/gpu.c) in the default build, SYCL
// (src/sycl/gpu_sycl.cpp) in a build with ENGINE_SYCL=ON, which replaces it and implements this same interface. Weights,
// KV, recurrent state and expert cache slots stay where the CPU path keeps them, imported
// without copies, so the two paths share all state and either can run any decode. Experts
// are still loaded by the CPU from NVMe: after each layer's routing the GPU waits while the
// CPU pins that layer's experts and writes their addresses.

struct model;
typedef struct gpu gpu;

// Dies if there is no integrated GPU or a weight type has no GPU kernel.
gpu *gpu_create(struct model *m);
void gpu_destroy(gpu *g);

// model_decode_rows for n_keep == 0. With at most GPU_LOGIT_ROWS output rows it also
// computes their logits, and sets model.gpu_logits to their count.
void gpu_decode_rows(struct model *m, const int *tokens, int n, int n_output);
#define GPU_LOGIT_ROWS 8

// Logits of output row `row` of the last GPU decode, for row < model.gpu_logits.
const float *gpu_row_logits(const gpu *g, int row);

// For tests/test_gpu.c: each GPU matrix kernel against the CPU's quantization and dot
// products on real weights. Prints one line per case and returns 1 if all match.
int gpu_check_kernels(struct model *m);
