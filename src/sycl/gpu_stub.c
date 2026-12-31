// The GPU backend of a CPU-only build (SLUICE_SYCL=OFF), in place of gpu_sycl.cpp: the
// default GPU decode falls back to the CPU with one stderr line.
#include "gpu.h"
#include "util.h"

int gpu_backend_present(void) { return 0; }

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

int gpu_q4_mtp(struct model *m, const int *tokens, const float *h_in, int n, float *h_out, float *logits) {
    (void)m; (void)tokens; (void)h_in; (void)n; (void)h_out; (void)logits;
    return 0;
}

void gpu_lora_attach(gpu *g, const struct lora_set *ls) { (void)g; (void)ls; }
int gpu_import_region(void *ptr, size_t bytes) { (void)ptr; (void)bytes; return 0; }
void gpu_release_region(void *ptr) { (void)ptr; }
int gpu_nc_mtp(struct model *m, const int *tokens, const float *h_in, int n, float *h_out, float *logits) {
    (void)m; (void)tokens; (void)h_in; (void)n; (void)h_out; (void)logits;
    return 0;
}

void gpu_import_counts(size_t *total, size_t *live) { *total = 0; *live = 0; }
size_t gpu_import_live_bytes(void) { return 0; }
void gpu_mem(const gpu *g, size_t *act_alloc, size_t *act_touched, size_t *heap_bytes) { (void)g; *act_alloc = *act_touched = *heap_bytes = 0; }

const float *gpu_row_logits(const gpu *g, int row) {
    (void)g; (void)row;
    die("gpu_row_logits without a GPU backend");
}
