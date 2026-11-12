#pragma once
// The SYCL queue and Level Zero handles of sycl_mem.cpp, for tests and later kernels.
#include <sycl/sycl.hpp>
#include <level_zero/ze_api.h>

sycl::queue &sy_queue();
ze_context_handle_t sy_ze_context();
