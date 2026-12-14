// The GPU backend of the sluice programs on the OpenCL CPU device, for tests on a machine without a Level Zero GPU (cmake/gpu_reach.cmake). It replaces src/sycl/sycl_mem.cpp in the link of
// sluice_cpudev and sluice_server_cpudev only: every symbol of sycl_mem.h and sycl_dev.hpp is defined here. sy_available() is 1, so the model code and gpu_sycl.cpp take their GPU paths; the
// kernels run on the CPU device (a JIT build). Imports do nothing and every address counts as imported: the CPU device reads host memory directly. Nothing here is part of the sluice programs.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sycl/sycl.hpp>

#include "sycl/sycl_dev.hpp"
#include "sycl/sycl_mem.h"

sycl::queue &sy_queue() {
    static sycl::queue *q;
    if (q) return *q;
    for (const auto &d : sycl::device::get_devices(sycl::info::device_type::cpu))
        if (d.get_backend() == sycl::backend::opencl) return *(q = new sycl::queue(d));
    fprintf(stderr, "skipped: no OpenCL CPU device\n");
    exit(77);
}
ze_context_handle_t sy_ze_context() { return nullptr; }

extern "C" {
int sy_available(void) { return 1; }
const char *sy_error(void) { return "test stub"; }
const char *sy_device_name(void) { static std::string n = sy_queue().get_device().get_info<sycl::info::device::name>(); return n.c_str(); }
void *sy_alloc_shared(size_t bytes) { return sycl::malloc_shared(bytes ? bytes : 1, sy_queue()); }
void sy_free(void *p) { if (p) sycl::free(p, sy_queue()); }
size_t sy_usable_bytes(const void *) { return (size_t)1 << 40; }
size_t sy_free_calls(void) { return 0; }
size_t sy_import_region(void *, size_t) { return 1; }
void sy_release_region(void *) {}
int sy_unmap_region(void *, size_t) { return 0; }
size_t sy_live_imports(void) { return 0; }
size_t sy_total_imports(void) { return 0; }
size_t sy_live_import_bytes(void) { return 0; }
}
