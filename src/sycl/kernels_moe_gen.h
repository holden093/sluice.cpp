// Q4.10k-b: C entry point of the format-generic routed-expert prompt kernel (kernels_moe_gen.hpp says what it does). Added to the SYCL sources of CMakeLists.txt; called from
// gpu_sycl.cpp (experts_gate_up and the down matrix of record_b / q4_moe) when use_generic says so: IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S and IQ1_M unless the few-member kernel takes the tiles, Q4_K only with SLUICE_GENERIC_EXPERTS=1.
#ifndef SLUICE_KERNELS_MOE_GEN_H
#define SLUICE_KERNELS_MOE_GEN_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// 1 for the weight types that the engine gives to this kernel (ggml type ids): Q4_K now. The IQ types of the DASLab files are instantiated (kernels_moe_gen.cpp) and checked on the GPU
// by test_sycl_moegen, and wait for the loader and the GPU start check. 0 for the others (the caller then uses sk_mm_experts).
int sk_mm_experts_gen_supported(uint32_t type);
// The arguments of sk_mm_experts with the input already in its Q8_K form (q, d as sk_mm_experts takes them; n_in % 256 == 0), and without a type flag for planar rows (not for this kernel).
// The kernel packs the inputs for the matrix unit itself (a scratch grown on demand). The tile size is SK_TILE = 64 members. SLUICE_GENERIC_EXPERTS_NT = 1 or 2 tiles a
// sub-group (unset: 1 for Q4_K, 2 for the other types). Spills and timings: docs/dev/sycl-kernels.md.
void sk_mm_experts_gen2(uint32_t type, const void *const *table_a, const void *const *table_b, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, const uint32_t *out_idx, size_t row_bytes,
                        const int8_t *q, const float *d, float *y_a, float *y_b, int n_in, int n_rows, int y_stride); // gate and up in one launch (one pack of the inputs)
void sk_mm_experts_gen(uint32_t type, const void *const *table, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, const uint32_t *out_idx, size_t row_bytes, const int8_t *q,
                       const float *d, float *y, int n_in, int n_rows, int y_stride);
#ifdef __cplusplus
}
#endif
#endif
