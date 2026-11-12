// Stands in for src/gpu.c when the engine is built without Vulkan (ENGINE_VULKAN=OFF): the
// default GPU decode falls back to the CPU with one stderr line.
#include "gpu.h"
#include "util.h"

gpu *gpu_create(struct model *m) {
    (void)m;
    fprintf(stderr, "note: this build has no GPU backend, decoding on the CPU\n");
    return NULL;
}

void gpu_destroy(gpu *g) { (void)g; }

void gpu_decode_rows(struct model *m, const int *tokens, int n, int n_output) {
    (void)m; (void)tokens; (void)n; (void)n_output;
    die("gpu_decode_rows without a GPU backend");
}

const float *gpu_row_logits(const gpu *g, int row) {
    (void)g; (void)row;
    die("gpu_row_logits without a GPU backend");
}

int gpu_check_kernels(struct model *m) {
    (void)m;
    return 1;
}
