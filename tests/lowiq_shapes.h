// Q4.12k-b1 round 3: the shapes of the low-bit IQ kernel check (tests/test_sycl_kernels.cpp check_lowiq), and the rule they must follow, checked on the host (tests/test_qdecode.c) because the
// check itself needs a GPU.
// RULE: n_in is a multiple of 512, that is an EVEN number of 256-weight blocks. The kernels' row_align (src/sycl/kernels.cpp) is 4 bytes for IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S and IQ1_M (their
// blocks are 98, 66, 74, 82 and 56 bytes, so a row of one block is only 2-byte aligned for four of them), and sk_mm needs n_in % 64 == 0: with an even block count every row is a multiple of
// 4 bytes for all five types. (IQ3_S, 110 bytes a block, takes 2: not used here.)
#pragma once
#include "../src/sycl/qdecode.h"

typedef struct { int n_in, rows; } lowiq_shape;
// 2048 x 64 (2048 is the real gate/up input width), 512 x 64 (512 is the real down input width) and 512 x 261 (261 rows is not a multiple of any row tile)
static const lowiq_shape LOWIQ_SHAPES[3] = {{512, 261}, {512, 64}, {2048, 64}};

// 1 when the type's row of n_in weights has a legal size for the batch and routed-expert kernels
static inline int lowiq_row_ok(int type, int n_in) {
    return n_in > 0 && n_in % 256 == 0 && n_in % 64 == 0 && ((n_in / 256) * qd_block_bytes(type)) % 4 == 0;
}
