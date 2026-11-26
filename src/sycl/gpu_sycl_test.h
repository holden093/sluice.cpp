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
#ifdef __cplusplus
}
#endif
#endif
