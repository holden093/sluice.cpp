// GPU matrix kernels against the CPU on real weights. Usage: test_gpu model.gguf
// Exits 77 (skipped) without an integrated GPU.
#include "gguf.h"
#include "gpu.h"
#include "model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: test_gpu model.gguf\n");
        return 2;
    }
    FILE *p = popen("vulkaninfo --summary 2>/dev/null", "r");
    char line[512];
    int found = 0;
    while (p && fgets(line, sizeof line, p)) found |= strstr(line, "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU") != NULL;
    if (p) pclose(p);
    if (!found) {
        printf("no integrated GPU: skipped\n");
        return 77;
    }
    gguf *g = gguf_open(argv[1]);
    // Batches of up to 128 rows cover whole and partial tiles of the batch kernel and its expert
    // tiles; GPU_CHECK_NMAX=2048 with GPU_CHECK_TIME=1 times batches of 512 and 2048.
    const int nmax = getenv("GPU_CHECK_NMAX") ? atoi(getenv("GPU_CHECK_NMAX")) : 128;
    model_params mp = {.n_ctx = 256, .n_ubatch = nmax, .expert_cache_bytes = (size_t)2048 << 20, .n_threads = 4, .gpu = 1};
    model *m = model_load(argv[1], g, &mp);
    const int ok = gpu_check_kernels(m);
    model_free(m);
    gguf_close(g);
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
