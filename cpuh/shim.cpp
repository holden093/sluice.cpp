// Q4.10k-d-draft test shim: sy_queue() on the OpenCL CPU device (carl has no Level Zero GPU), the two import counters of sycl_guard.cpp.
#include "sycl_dev.hpp"
#include "sycl_mem.h"
sycl::queue &sy_queue() {
    static sycl::queue q(sycl::cpu_selector_v);
    return q;
}
size_t sy_live_imports(void) { return 0; }
size_t sy_total_imports(void) { return 0; }
