// Q4.9f-c-draft: the SYCL queue and memory of the MTP head test (test_sycl_q4mtp) on a machine without a Level Zero GPU (carl: the OpenCL CPU device). Like tests/sycl_cpu_dev.cpp (Q4.9f-a, from which it is
// derived: the device choice is the same) it replaces src/sycl/sycl_mem.cpp in the link of that one executable, but sy_available() is 1: sluice's own GPU backend (gpu_sycl.cpp) is created and runs its kernels on
// the OpenCL CPU device for a model loaded with gpu = 1. Imports are accepted without doing anything and every address counts as imported (the CPU device reads the host memory directly). Nothing here is
// part of the sluice binary.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sycl/sycl.hpp>

#include "sycl/sycl_dev.hpp"
#include "sycl/sycl_mem.h"

static sycl::queue *g_q;

// The device is chosen here, never by the environment of the runtime: the Level Zero GPU when there is one; else the OpenCL CPU device, but only in a JIT build (Q4SNAP_JIT, set by
// cmake/q4_9fc.cmake; the Q4SNAP names are those of Q4.9f-a's shim) or when SLUICE_TEST_Q4SNAP_DEVICE=opencl_cpu asks for it (the AOT image of the default build has no code for it). SLUICE_TEST_Q4SNAP_DEVICE=
// level_zero allows the GPU only. Without a usable device the test exits 77 with the reason; a probe kernel makes sure the binary has code for the device before any check runs.
static sycl::queue *pick(const sycl::device &d, const char *why) {
    sycl::queue *q = new sycl::queue(d);
    try {
        q->single_task([]() {}).wait();
    } catch (const sycl::exception &e) {
        fprintf(stderr, "skipped: this binary has no code for the %s (%s): %s\n", why, d.get_info<sycl::info::device::name>().c_str(), e.what());
        exit(77);
    }
    fprintf(stderr, "sycl_q4mtp: kernels run on the %s: %s\n", why, d.get_info<sycl::info::device::name>().c_str());
    return q;
}
sycl::queue &sy_queue() {
    if (g_q) return *g_q;
    const char *want = getenv("SLUICE_TEST_Q4SNAP_DEVICE");
    const bool cpu_ok = (want && !strcmp(want, "opencl_cpu"))
#ifdef Q4SNAP_JIT
                        || !want
#endif
        ;
    const bool gpu_ok = !want || !strcmp(want, "level_zero");
    if (gpu_ok)
        for (const auto &d : sycl::device::get_devices(sycl::info::device_type::gpu))
            if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) return *(g_q = pick(d, "Level Zero GPU"));
    if (cpu_ok)
        for (const auto &d : sycl::device::get_devices(sycl::info::device_type::cpu))
            if (d.get_backend() == sycl::backend::opencl) return *(g_q = pick(d, "OpenCL CPU device"));
    fprintf(stderr, "skipped: no device this build may use (Level Zero GPU: %s; OpenCL CPU device: %s)\n", gpu_ok ? "none present" : "not asked for",
            cpu_ok ? "none present" : "only in a JIT build (-DSLUICE_SYCL_TARGET=) or with SLUICE_TEST_Q4SNAP_DEVICE=opencl_cpu");
    exit(77);
}
ze_context_handle_t sy_ze_context() { return nullptr; }

extern "C" {
int sy_available(void) { return 1; }
const char *sy_error(void) { return "test stub: the kernels run on the device sy_queue chose"; }
const char *sy_device_name(void) { static std::string n = sy_queue().get_device().get_info<sycl::info::device::name>(); return n.c_str(); }
void *sy_alloc_shared(size_t bytes) { return sycl::malloc_shared(bytes ? bytes : 1, sy_queue()); }
void sy_free(void *p) { if (p) sycl::free(p, sy_queue()); }
size_t sy_usable_bytes(const void *) { return (size_t)1 << 40; } // host memory: every byte is usable by the CPU device
size_t sy_free_calls(void) { return 0; }
size_t sy_import_region(void *, size_t) { return 1; }
void sy_release_region(void *) {}
int sy_unmap_region(void *, size_t) { return 0; }
size_t sy_live_imports(void) { return 0; }
size_t sy_total_imports(void) { return 0; }
size_t sy_live_import_bytes(void) { return 0; }
}
