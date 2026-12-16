#pragma once
// SYCL error guard (E5.0). Every sk_* entry that submits work calls sk_enter(name): it records the kernel name (for the error message) and, with
// SLUICE_TEST_SYCL_FAIL set, injects a failure. The entry points of the backend (gpu_create, gpu_decode_rows) catch sycl::exception and call
// sk_fail, which prints one error naming the kernel and the memory state and exits non-zero (a return through exit(), with the terminal restored
// by the atexit registry, not an abort). The kernel queue has an async handler that records asynchronous errors, which sk_wait reports.
#ifdef __cplusplus
#include <exception>
#include <stddef.h>
#include <stdint.h>
extern "C" {
#endif

extern const char *sk_where; // the last sk_* entry (a string literal)
extern int sk_layer;         // the layer being decoded, or -1
extern int sk_inject_on;     // SLUICE_TEST_SYCL_FAIL is set
void sk_inject_hit(const char *kernel);

extern int sk_depth;         // sk_* entries active (a wrapper calls its variant, sk_mm_experts2 calls sk_mm_experts)

// Prints "error: GPU failure in <kernel> (layer N): <err>" and the memory state, then exit(1). what: how the error arrived ("" or "asynchronously").
_Noreturn void sk_fail(const char *err, const char *what);
// An asynchronous error recorded by the queue's handler since the last check: reports it with sk_fail.
void sk_check_async(void);
// Records an asynchronous error (the queue's handler, and the injection of one).
void sk_record_async(const char *err);

#ifdef __cplusplus
}

extern "C" {
// The launch guard (on always, host side). A kernel is never launched with a pointer that is null, lies outside every Level Zero allocation of the kernel queue's context, or whose
// allocation ends before the bytes the launch will touch: the process stops with one error naming the kernel (the outermost sk_enter), the argument and the layer. The allocation
// ranges are cached; sk_guard_forget() drops them and follows the frees of sluice's own buffers (freed USM memory that the runtime keeps mapped still passes: the driver reports it as allocated). On a queue that is not a Level Zero GPU (the CPU-device tests) only null is checked.
void sk_guard(const char *arg, const void *p, size_t bytes);
// The routed experts' weight table and tiles (group, first member, members, 0): the table, the tiles and, for every group a tile names, rows * row_bytes of its weights.
void sk_guard_table(const char *arg, const void *const *table, const uint32_t *tiles, int n_tiles, size_t row_bytes, int n_rows);
void sk_guard_forget(void);
}

// SLUICE_GPU_TRACE=1 (a diagnostic, off by default): when an outermost entry of layer 0 returns, its name and the batch's shape are printed and the queue is waited for, so a device loss in layer 0
// is reported at the kernel that caused it. The shape is set by the decode.
extern "C" {
extern int sk_trace_on, sk_batch_n, sk_batch_keep, sk_batch_pos;
void sk_trace_point(void);
}

// sk_enter("name") as the first statement of an entry: the outermost entry's name is the one an error reports (a wrapper's, not its variant's), every entry
// counts for the injection. The name stays after the entry returns (the asynchronous report names the kernel submitted last).
struct sk_scope {
    explicit sk_scope(const char *kernel) {
        if (sk_depth == 0) sk_where = kernel;
        if (__builtin_expect(sk_inject_on, 0)) sk_inject_hit(kernel); // may throw: then no entry was entered
        sk_depth++;
    }
    ~sk_scope() {
        if (--sk_depth == 0 && __builtin_expect(sk_trace_on, 0) && sk_layer == 0 && !std::uncaught_exceptions()) sk_trace_point();
    }
    sk_scope(const sk_scope &) = delete;
};
#define sk_enter(name) sk_scope sk_scope_(name)
#endif
