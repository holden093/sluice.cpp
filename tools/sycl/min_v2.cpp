// Minimal reproduction for the oneAPI 2026.2 v2 adapter crash (T0 round 4); not linked into sluice.
// Build: icpx -fsycl tools/sycl/min_v2.cpp -lze_loader -o build/min_v2   Run: build/min_v2 [import]
// Step 1: a plain parallel_for that reads a USM host allocation. Step 2 (argument "import"): the same kernel over memory imported with
// zeMemAllocHost + ze_external_memmap_sysmem_ext_desc_t (the call that src/sycl/sycl_mem.cpp makes).
#include <sycl/sycl.hpp>
#include <level_zero/ze_api.h>
#include <sys/mman.h>
#include <cstdio>
#include <cstring>
int main(int argc, char **argv) {
    sycl::queue q{sycl::gpu_selector_v};
    const size_t n = 64, span = 1 << 20;
    auto *dsum = sycl::malloc_host<unsigned long long>(n, q);
    uint8_t *host = sycl::malloc_host<uint8_t>(n * span, q);
    memset(host, 1, n * span);
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { unsigned long long s = 0; for (size_t k = 0; k < span; k++) s += host[i[0] * span + k]; dsum[i[0]] = s; }).wait();
    printf("step 1 (USM host allocation): ok, sum %llu\n", dsum[0]); fflush(stdout);
    if (argc > 1 && !strcmp(argv[1], "import")) {
        const size_t RB = (size_t)256 << 20;
        uint8_t *p = (uint8_t *)mmap(nullptr, RB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        memset(p, 2, RB);
        auto ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
        ze_external_memmap_sysmem_ext_desc_t sd = {ZE_STRUCTURE_TYPE_EXTERNAL_MEMMAP_SYSMEM_EXT_DESC, nullptr, p, RB};
        ze_host_mem_alloc_desc_t d = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, &sd, 0};
        void *out = nullptr;
        ze_result_t rc = zeMemAllocHost(ctx, &d, RB, 4096, &out);
        printf("import rc %d same pointer %d\n", (int)rc, out == (void *)p); fflush(stdout);
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { unsigned long long s = 0; for (size_t k = 0; k < span; k++) s += p[i[0] * span + k]; dsum[i[0]] = s; }).wait();
        printf("step 2 (imported region): ok, sum %llu\n", dsum[0]);
    }
    return 0;
}
