// Test access to the SYCL GPU backend's state (SLUICE_SYCL builds only; implemented in gpu_sycl.cpp).
#ifndef GPU_SYCL_TEST_H
#define GPU_SYCL_TEST_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
struct model;
// The ordering key the backend holds for expert e of layer il, and the session heat it was built from (0 and 0 without a GPU backend).
uint64_t gpu_sycl_order_key(const struct model *m, int il, int e, uint32_t *heat);
// 1 when, in the last decode, layer 0's reads were queued before the CPU first waited for the GPU (0 if they were not queued or after).
int gpu_sycl_layer0_prefetch_first(const struct model *m);
// Bytes of the activation region of a model with these counts (n_used experts routed per token, ...) and widest shared expert fs; no device needed.
size_t gpu_sycl_act_bytes(const struct model *m, int fs);
// Elements of the handoff's per-expert arrays and of the prefetch candidate list the backend allocates for this model.
typedef struct { size_t count, group_of, uniq, start, fill, cand, ptrs; } gpu_scratch_sizes;
gpu_scratch_sizes gpu_sycl_scratch_sizes(const struct model *m);
// The arrays themselves, as the backend allocates them at load (the test checks that each is as long as its size says), and their release. ptrs holds expert_ptrs.
typedef struct { gpu_scratch_sizes sz; int *count, *group_of, *uniq, *start, *fill, *cand; void *ptrs; } gpu_scratch;
gpu_scratch gpu_sycl_scratch_new(const struct model *m);
void gpu_sycl_scratch_free(gpu_scratch *s);
#ifdef __cplusplus
}
#endif
#endif
