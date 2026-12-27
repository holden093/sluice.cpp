// Q4.12k-b1 round 3: the shapes of the low-bit IQ kernel check (tests/test_sycl_kernels.cpp check_lowiq), and the rule they must follow, checked on the host (tests/test_qdecode.c) because the
// check itself needs a GPU.
// RULE: n_in is a multiple of 256 (including odd-block widths such as 768 = 3 * 256). The kernels' row_align (src/sycl/kernels.cpp) is 2 bytes for all six low-bit IQ types
// (IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M, IQ1_S; their blocks are 98, 66, 74, 82, 56 and 50 bytes, all even), their decoders in qdecode.h read bytes, and sk_mm needs n_in % 64 == 0:
// every multiple of 256 has a 2-byte aligned row for all six types. (kernels_moe_gen.cpp likewise allows 2-byte rows for every non-Q4_K type.)
#pragma once
#include "../src/sycl/qdecode.h"

typedef struct { int n_in, rows; } lowiq_shape;
enum { LOWIQ_NSHAPES = 4 };
// 512 (down width), 768 (odd 256-block latent width, 2-byte row alignment), 2048 (gate/up width), and 261 rows (not a multiple of any row tile)
static const lowiq_shape LOWIQ_SHAPES[LOWIQ_NSHAPES] = {{512, 261}, {512, 64}, {768, 64}, {2048, 64}};

// 1 when the type's row of n_in weights has a legal size for the dense, batch, and routed-expert kernels
static inline int lowiq_row_ok(int type, int n_in) {
    return n_in > 0 && n_in % 256 == 0 && n_in % 64 == 0 && ((n_in / 256) * qd_block_bytes(type)) % 2 == 0;
}
