#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
// Q4.12k-a: IQ1_S (ggml type 19, block_iq1_s: d fp16, qs[32], qh[8] words; 50 bytes per 256 weights). Scalar reference dequantization of a row of n weights
// (n a multiple of 256), equal bit for bit to llama.cpp's dequantize_row_iq1_s (qdecode_check, test_qdecode). The CPU dot kernel (AVX-VNNI-INT8) comes later;
// IQ1_S is not in quant_decode_row or the dot tables yet.
enum { IQ1S_BLOCK_BYTES = 50 };
void iq1s_dequantize_row(const void *row, float *out, int n);
#ifdef __cplusplus
}
#endif
