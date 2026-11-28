#pragma once
// SYCL error guard (E5.0). Every sk_* entry that submits work calls sk_enter(name): it records the kernel name (for the error message) and, with
// SLUICE_TEST_SYCL_FAIL set, injects a failure. The entry points of the backend (gpu_create, gpu_decode_rows) catch sycl::exception and call
// sk_fail, which prints one error naming the kernel and the memory state and exits non-zero (a return through exit(), with the terminal restored
// by the atexit registry, not an abort). The kernel queue has an async handler that records asynchronous errors, which sk_wait reports.
#ifdef __cplusplus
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

// sk_enter("name") as the first statement of an entry: the outermost entry's name is the one an error reports (a wrapper's, not its variant's), every entry
// counts for the injection. The name stays after the entry returns (the asynchronous report names the kernel submitted last).
struct sk_scope {
    explicit sk_scope(const char *kernel) {
        if (sk_depth == 0) sk_where = kernel;
        if (__builtin_expect(sk_inject_on, 0)) sk_inject_hit(kernel); // may throw: then no entry was entered
        sk_depth++;
    }
    ~sk_scope() { sk_depth--; }
    sk_scope(const sk_scope &) = delete;
};
#define sk_enter(name) sk_scope sk_scope_(name)
#endif
