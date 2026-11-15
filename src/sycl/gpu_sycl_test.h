// Test access to the SYCL GPU backend's state (ENGINE_SYCL builds only; implemented in gpu_sycl.cpp).
#ifndef GPU_SYCL_TEST_H
#define GPU_SYCL_TEST_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
struct model;
// The ordering key the backend holds for expert e of layer il, and the session heat it was built from (0 and 0 without a GPU backend).
uint64_t gpu_sycl_order_key(const struct model *m, int il, int e, uint32_t *heat);
#ifdef __cplusplus
}
#endif
#endif
