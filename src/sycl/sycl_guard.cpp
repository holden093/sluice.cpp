// SYCL error guard: see sycl_guard.h.
#include "sycl_guard.h"
#include "sycl_dev.hpp"
#include "sycl_mem.h"

#include <sycl/sycl.hpp>

#include <level_zero/ze_api.h>

#include <algorithm>
#include <atomic>
#include <exception>
#include <map>
#include <mutex>
#include <stdexcept>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern "C" {

const char *sk_where = "(none)";
int sk_layer = -1;
int sk_inject_on = 0;
int sk_depth = 0;
int sk_trace_on = 0, sk_batch_n = 0, sk_batch_keep = 0, sk_batch_pos = 0;

}

namespace {

// SLUICE_TEST_SYCL_FAIL=KIND:WHERE[:N]  KIND oor (OUT_OF_RESOURCES thrown by the entry), lost (DEVICE_LOST thrown by the entry), escape (a std::runtime_error, which no guard
// catches: it reaches the terminate backstop), async (OUT_OF_RESOURCES recorded as an
// asynchronous error, reported at the next wait); WHERE a kernel name (sk_mm) or #N (the Nth sk_enter of the process); N the Nth call of that kernel (default 1).
struct Inject {
    int kind = 0; // 1 oor, 2 lost, 3 async, 4 escape
    char where[64] = "";
    long nth = 1, seen = 0, total = 0;
    int by_index = 0;
    int fired = 0;
};

std::mutex amu;
char async_msg[512];
const char *async_where = "";
std::atomic<int> async_set{0};

// Runs before main: reads SLUICE_GPU_TRACE and SLUICE_TEST_SYCL_FAIL.
Inject inject_from_env() {
    Inject inj;
    const char *t = getenv("SLUICE_GPU_TRACE");
    sk_trace_on = t && atoi(t) != 0;
    const char *s = getenv("SLUICE_TEST_SYCL_FAIL");
    if (!s || !*s) return inj;
    char kind[16] = "";
    char rest[128] = "";
    if (sscanf(s, "%15[^:]:%127s", kind, rest) != 2) {
        fprintf(stderr, "error: SLUICE_TEST_SYCL_FAIL=%s: wanted KIND:WHERE[:N]\n", s);
        exit(1);
    }
    inj.kind = !strcmp(kind, "oor") ? 1 : !strcmp(kind, "lost") ? 2 : !strcmp(kind, "async") ? 3 : !strcmp(kind, "escape") ? 4 : 0;
    if (!inj.kind) {
        fprintf(stderr, "error: SLUICE_TEST_SYCL_FAIL=%s: kind must be oor, lost, async or escape\n", s);
        exit(1);
    }
    char *colon = strchr(rest, ':');
    if (colon) { *colon = 0; inj.nth = atol(colon + 1); }
    if (rest[0] == '#') { inj.by_index = 1; inj.nth = atol(rest + 1); }
    else snprintf(inj.where, sizeof inj.where, "%s", rest);
    if (inj.nth < 1) inj.nth = 1;
    sk_inject_on = 1;
    return inj;
}
Inject inj = inject_from_env();

void memory_state(char *buf, size_t cap) {
    double avail = -1, rss = -1, lck = -1;
    if (FILE *f = fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb;
        while (fgets(line, sizeof line, f))
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) { avail = (double)kb / (1 << 20); break; }
        fclose(f);
    }
    if (FILE *f = fopen("/proc/self/status", "r")) {
        char line[256];
        unsigned long long kb;
        while (fgets(line, sizeof line, f)) {
            if (sscanf(line, "VmRSS: %llu kB", &kb) == 1) rss = (double)kb / (1 << 20);
            else if (sscanf(line, "VmLck: %llu kB", &kb) == 1) lck = (double)kb / (1 << 20);
        }
        fclose(f);
    }
    snprintf(buf, cap, "MemAvailable %.2f GiB, VmRSS %.2f GiB, VmLck %.2f GiB, imports %zu live of %zu total", avail, rss, lck, sy_live_imports(), sy_total_imports());
}

std::mutex gmu;
std::map<uintptr_t, uintptr_t> granges; // allocation base -> end, as the driver reported it

[[noreturn]] void guard_fail(const char *arg, const void *p, size_t bytes, const char *why, size_t have) {
    fprintf(stderr, "error: GPU launch guard: kernel %s (layer %d): argument '%s' (%p, %zu bytes) %s", sk_where, sk_layer, arg, p, bytes, why);
    if (have) fprintf(stderr, " (%zu bytes from that address)", have);
    fprintf(stderr, "; the kernel was not launched. This is a bug in sluice: please report this line.\n");
    exit(1);
}

// The Level Zero context of the kernel queue, or null on a device without one.
ze_context_handle_t guard_context() {
    static const ze_context_handle_t ctx = [] {
        sycl::queue &q = sk_queue();
        if (!q.get_device().is_gpu() || q.get_backend() != sycl::backend::ext_oneapi_level_zero) return ze_context_handle_t(nullptr);
        return sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
    }();
    return ctx;
}

// The end of the allocation that holds p, or 0. gmu held.
uintptr_t range_end(ze_context_handle_t ctx, uintptr_t p, bool fresh) {
    auto it = granges.upper_bound(p);
    if (it != granges.begin()) {
        --it;
        if (p < it->second) {
            if (!fresh) return it->second;
            granges.erase(it);
        }
    }
    void *base = nullptr;
    size_t size = 0;
    if (zeMemGetAddressRange(ctx, reinterpret_cast<const void *>(p), &base, &size) != ZE_RESULT_SUCCESS || !base || !size) return 0;
    const uintptr_t b = reinterpret_cast<uintptr_t>(base);
    granges[b] = b + size;
    return p < b + size ? b + size : 0;
}

} // namespace

extern "C" {

void sk_guard_forget(void) {
    std::lock_guard<std::mutex> l(gmu);
    granges.clear();
}

void sk_guard(const char *arg, const void *p, size_t bytes) {
    if (!p) guard_fail(arg, p, bytes, "is null", 0);
    const ze_context_handle_t ctx = guard_context();
    if (!ctx) return;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p), need = a + std::max<size_t>(bytes, 1);
    std::lock_guard<std::mutex> l(gmu);
    uintptr_t end = range_end(ctx, a, false);
    if (end && end < need) end = range_end(ctx, a, true); // a cached range may be an older allocation at the same base
    if (!end) guard_fail(arg, p, bytes, "is in no device allocation", 0);
    while (end < need) { // a buffer imported in pieces: the next allocation must start where this one ends
        const uintptr_t next = range_end(ctx, end, false);
        if (!next) guard_fail(arg, p, bytes, "is longer than its allocation", end - a);
        end = next;
    }
}

void sk_guard_table(const char *arg, const void *const *table, const uint32_t *tiles, int n_tiles, size_t row_bytes, int n_rows) {
    if (n_tiles <= 0) return;
    sk_guard("tiles", tiles, static_cast<size_t>(n_tiles) * 16);
    uint32_t top = 0;
    for (int i = 0; i < n_tiles; i++) top = std::max(top, tiles[4 * i]);
    sk_guard(arg, table, (static_cast<size_t>(top) + 1) * sizeof *table);
    const void *last = nullptr;
    for (int i = 0; i < n_tiles; i++) { // the tiles of one expert follow each other
        const void *w = table[tiles[4 * i]];
        if (w && w == last) continue;
        sk_guard(arg, w, row_bytes * static_cast<size_t>(n_rows));
        last = w;
    }
}

void sk_record_async(const char *err) {
    std::lock_guard<std::mutex> l(amu);
    if (async_set.load()) return; // the first one is reported
    snprintf(async_msg, sizeof async_msg, "%s", err);
    async_where = sk_where;
    async_set.store(1);
}

void sk_check_async(void) {
    if (!async_set.load()) return;
    char err[512];
    {
        std::lock_guard<std::mutex> l(amu);
        snprintf(err, sizeof err, "%s (the kernel submitted last when it was recorded: %s)", async_msg, async_where);
    }
    sk_fail(err, " (asynchronous)");
}

void sk_trace_point(void) {
    fprintf(stderr, "gputrace: %s layer %d n=%d keep=%d pos=%d\n", sk_where, sk_layer, sk_batch_n, sk_batch_keep, sk_batch_pos); // before the wait: the last line names the kernel
    try {
        sk_queue().wait_and_throw();
    } catch (const sycl::exception &e) {
        sk_fail(e.what(), "");
    }
    sk_check_async();
}

void sk_fail(const char *err, const char *what) {
    char mem[256];
    memory_state(mem, sizeof mem);
    fprintf(stderr, "error: GPU failure%s in %s (layer %d): %s\n  memory: %s\n  The GPU driver ran out of resources or lost the device, usually under host memory pressure: free memory, lower --cache-mib or --mem-target-gib, or run with --cpu.\n",
            what, sk_where, sk_layer, err, mem);
    exit(1);
}

void sk_inject_hit(const char *kernel) {
    if (inj.fired) return;
    inj.total++;
    if (inj.by_index) {
        if (inj.total != inj.nth) return;
    } else {
        if (strcmp(kernel, inj.where)) return;
        if (++inj.seen != inj.nth) return;
    }
    inj.fired = 1;
    if (inj.kind == 3) {
        // a host task that throws: SYCL reports it as an asynchronous error of the queue, to the queue's async handler at the next wait
        sk_queue().submit([](sycl::handler &h) {
            h.host_task([] { throw sycl::exception(sycl::make_error_code(sycl::errc::runtime), "injected asynchronous error: UR_RESULT_ERROR_OUT_OF_RESOURCES (SLUICE_TEST_SYCL_FAIL)"); });
        });
        return;
    }
    if (inj.kind == 4) throw std::runtime_error("injected: an exception no guard catches (SLUICE_TEST_SYCL_FAIL)");
    throw sycl::exception(sycl::make_error_code(sycl::errc::runtime),
                          inj.kind == 1 ? "injected: Native API failed. Native API returns: UR_RESULT_ERROR_OUT_OF_RESOURCES (SLUICE_TEST_SYCL_FAIL)"
                                        : "injected: Native API failed. Native API returns: UR_RESULT_ERROR_DEVICE_LOST (SLUICE_TEST_SYCL_FAIL)");
}

} // extern "C"
