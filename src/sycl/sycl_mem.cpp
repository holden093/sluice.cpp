// See sycl_mem.h.
#include "sycl_mem.h"
#include "sycl_dev.hpp"
#include "sycl_guard.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <sched.h>
#include <sys/mman.h>
#include <memory>
#include <string>
#include <vector>

namespace {
std::unique_ptr<sycl::queue> g_queue;
ze_context_handle_t g_ctx = nullptr;
std::string g_error = "not initialized";
std::string g_name;
int g_state = -1; // -1 not tried, 0 failed, 1 ready
std::map<void *, std::vector<void *>> g_imports; // region -> imported chunks
std::map<void *, size_t> g_import_bytes; // region -> bytes, for live total and multi-chunk sy_usable_bytes (g_mu)
size_t g_total_imports; // regions imported so far, released or not (g_mu)
std::mutex g_mu; // g_imports, g_import_bytes, g_total_imports, g_zombies and g_free_calls: the expert cache's allocator threads import pieces while the main thread frees or counts them
struct Zombie { void *p; size_t n; double t; };
std::vector<Zombie> g_zombies; // freed imports whose munmap is deferred
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// Deferred munmap after zeMemFree, opt-in: the container's driver 1.14.37020 crashes at exit when imported memory is
// munmapped within about a second of its free; the host driver (26.35, L0 1.17) does not. SLUICE_SYCL_UNMAP_DELAY_MS,
// read once, sets the delay; unset or 0 unmaps at once.
double unmap_delay() {
    static double d = -1;
    if (d < 0) { const char *e = getenv("SLUICE_SYCL_UNMAP_DELAY_MS"); d = e ? atof(e) / 1000.0 : 0; }
    return d;
}
void reap_zombies() { // g_mu held
    const double t = now_s();
    size_t w = 0;
    for (const Zombie &z : g_zombies) {
        if (t - z.t >= unmap_delay()) munmap(z.p, z.n);
        else g_zombies[w++] = z;
    }
    g_zombies.resize(w);
}
const size_t CHUNK = (size_t)64 << 20;
const size_t PAGE = 4096;

void *import_one(void *p, size_t n, ze_result_t *rc) {
    ze_external_memmap_sysmem_ext_desc_t sd = {ZE_STRUCTURE_TYPE_EXTERNAL_MEMMAP_SYSMEM_EXT_DESC, nullptr, p, n};
    ze_host_mem_alloc_desc_t d = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, &sd, 0};
    void *out = nullptr;
    *rc = zeMemAllocHost(g_ctx, &d, n, PAGE, &out);
    if (*rc != ZE_RESULT_SUCCESS) return nullptr;
    if (out != p) { // the import must keep the address, or the CPU and the kernel see different pointers
        zeMemFree(g_ctx, out);
        *rc = ZE_RESULT_ERROR_INVALID_ARGUMENT;
        return nullptr;
    }
    return out;
}
} // namespace

// Initializes lazily; dies with a message when there is no device, instead of dereferencing a null queue.
sycl::queue &sy_queue() {
    if (!sy_available()) {
        fprintf(stderr, "sy_queue: no SYCL device: %s\n", g_error.c_str());
        abort();
    }
    return *g_queue;
}
ze_context_handle_t sy_ze_context() {
    sy_queue();
    return g_ctx;
}

int sy_available(void) {
    if (g_state >= 0) return g_state;
    g_state = 0;
    try {
        bool found = false;
        for (const auto &d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
            if (d.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
            if (!d.has(sycl::aspect::usm_shared_allocations) || !d.has(sycl::aspect::usm_host_allocations)) continue;
            g_queue = std::make_unique<sycl::queue>(d);
            g_name = d.get_info<sycl::info::device::name>();
            found = true;
            break;
        }
        if (!found) {
            g_error = "no Level Zero GPU with USM shared and host allocations";
            return 0;
        }
        g_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(g_queue->get_context());
    } catch (const sycl::exception &e) {
        g_error = std::string("SYCL: ") + e.what();
        return 0;
    }
    g_state = 1;
    return 1;
}

const char *sy_error(void) { return g_error.c_str(); }
const char *sy_device_name(void) { return g_name.c_str(); }

void *sy_alloc_shared(size_t bytes) {
    if (!sy_available()) return nullptr;
    { std::lock_guard<std::mutex> lk(g_mu); reap_zombies(); }
    try {
        return sycl::malloc_shared(bytes, *g_queue);
    } catch (const sycl::exception &e) {
        g_error = std::string("malloc_shared: ") + e.what();
        return nullptr;
    }
}

size_t g_free_calls = 0;
size_t sy_free_calls(void) { std::lock_guard<std::mutex> lk(g_mu); return g_free_calls; }

void sy_free(void *p) {
    if (p) { { std::lock_guard<std::mutex> lk(g_mu); g_free_calls++; } sycl::free(p, *g_queue); sk_guard_forget(); }
}

size_t sy_usable_bytes(const void *p) {
    if (!p || !g_ctx) return 0;
    const uintptr_t addr = (uintptr_t)p;
    size_t reg_rem = 0;
    bool in_import = false;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_import_bytes.upper_bound(const_cast<void *>(p));
        if (it != g_import_bytes.begin()) {
            --it;
            const uintptr_t reg_base = (uintptr_t)it->first;
            const size_t reg_bytes = it->second;
            if (addr >= reg_base && addr - reg_base < reg_bytes) {
                reg_rem = reg_bytes - (addr - reg_base);
                in_import = true;
            }
        }
    }
    void *base = nullptr;
    size_t size = 0;
    if (zeMemGetAddressRange(g_ctx, p, &base, &size) != ZE_RESULT_SUCCESS) return 0;
    if (in_import) return reg_rem;
    return size - (addr - (uintptr_t)base);
}

size_t sy_import_region(void *p, size_t bytes) {
    if (!p) { g_error = "sy_import_region: null pointer"; return 0; }
    if (bytes == 0) { g_error = "sy_import_region: zero bytes"; return 0; }
    if (!sy_available()) return 0;
    { std::lock_guard<std::mutex> lk(g_mu); reap_zombies(); }
    bytes = (bytes + PAGE - 1) & ~(PAGE - 1);
    std::vector<void *> chunks;
    ze_result_t rc = ZE_RESULT_SUCCESS;
    for (size_t o = 0; o < bytes; o += CHUNK) {
        const size_t n = bytes - o < CHUNK ? bytes - o : CHUNK;
        void *c = import_one((char *)p + o, n, &rc);
        if (!c) {
            for (void *u : chunks) zeMemFree(g_ctx, u);
            g_error = "zeMemAllocHost memmap import failed, rc 0x" + std::to_string((unsigned)rc);
            return 0;
        }
        chunks.push_back(c);
        if (o + n < bytes) sched_yield();
    }
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_imports[p] = chunks;
        g_import_bytes[p] = bytes;
        g_total_imports++;
    }
    return chunks.size();
}

static void release_locked(void *p) { // g_mu held
    auto it = g_imports.find(p);
    if (it == g_imports.end()) return;
    g_free_calls++; // counts released regions as well as sy_free calls: the cache's pieces are imported regions now
    for (void *c : it->second) zeMemFree(g_ctx, c);
    sk_guard_forget();
    g_imports.erase(it);
    g_import_bytes.erase(p);
}
void sy_release_region(void *p) {
    std::lock_guard<std::mutex> lk(g_mu);
    release_locked(p);
}

size_t sy_total_imports(void) { std::lock_guard<std::mutex> lk(g_mu); return g_total_imports; }
size_t sy_live_imports(void) { std::lock_guard<std::mutex> lk(g_mu); return g_imports.size(); }
size_t sy_live_import_bytes(void) {
    std::lock_guard<std::mutex> lk(g_mu);
    size_t t = 0;
    for (const auto &e : g_import_bytes) t += e.second;
    return t;
}

int sy_unmap_region(void *p, size_t n) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_imports.count(p)) return 0;
    release_locked(p);
    if (unmap_delay() <= 0) {
        munmap(p, n);
        return 1;
    }
    g_zombies.push_back({p, n, now_s()});
    return 1;
}
