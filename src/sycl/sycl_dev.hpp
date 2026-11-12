#pragma once
// The SYCL queue and Level Zero handles of sycl_mem.cpp, for tests and later kernels.
#include <sycl/sycl.hpp>
#include <level_zero/ze_api.h>

sycl::queue &sy_queue();
ze_context_handle_t sy_ze_context();
// The in-order kernel queue of kernels.cpp (sk_wait waits on it); kernels_misc.cpp enqueues on the same queue.
sycl::queue &sk_queue();
