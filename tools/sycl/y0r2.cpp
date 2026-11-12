// Y0 round 2 probes: memory schemes that might return memory per slot. Usage: y0r2 <mode> [arg]
// modes: commit <scheme> | chunk32 <scheme> | access <scheme> | cpu <scheme> | madv | extprops | ptrimport | udmabuf | s4b <scheme> | realloc <model>
// schemes: shared device host(sycl::malloc_host) l0host l0shared l0hostctx(plain zeContextCreate)
#include <sycl/sycl.hpp>
#include <level_zero/ze_api.h>
#include <linux/udmabuf.h>
#include <immintrin.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef MLOCK_ONFAULT
#define MLOCK_ONFAULT 1
#endif
static const size_t GiB = 1ull << 30, MiB = 1ull << 20;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static long kb(const char *file, const char *key) {
    FILE *f = fopen(file, "r"); char l[512]; long v = -1; size_t n = strlen(key);
    while (f && fgets(l, sizeof l, f)) if (!strncmp(l, key, n)) { v = atol(l + n); break; }
    if (f) fclose(f); return v;
}
static double avail() { return kb("/proc/meminfo", "MemAvailable:") / 1024.0; }
static void st(const char *tag) {
    printf("%-44s MemAvail %8.1f Shmem %8.1f | VmRSS %7.1f MiB\n", tag, avail(), kb("/proc/meminfo", "Shmem:") / 1024.0,
           kb("/proc/self/status", "VmRSS:") / 1024.0);
    fflush(stdout);
}
#define ZC(x) do { ze_result_t r_ = (x); if (r_) { printf("L0 error 0x%x at %s:%d: %s\n", (unsigned)r_, __FILE__, __LINE__, #x); exit(3); } } while (0)

static sycl::queue *Q;
static ze_context_handle_t ctx; static ze_device_handle_t dev; static ze_driver_handle_t drv;
static void l0init(bool plain) {
    auto sctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(Q->get_context());
    dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(Q->get_device());
    drv = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(Q->get_device().get_platform());
    if (plain) { ze_context_desc_t cd = {ZE_STRUCTURE_TYPE_CONTEXT_DESC, nullptr, 0}; ZC(zeContextCreate(drv, &cd, &ctx)); printf("plain zeContextCreate context\n"); }
    else { ctx = sctx; printf("SYCL native L0 context\n"); }
}
struct Scheme { std::string name; bool cpu; void *(*alloc)(size_t); void (*fre)(void *); };
static void *a_shared(size_t n) { return sycl::malloc_shared(n, *Q); }
static void *a_device(size_t n) { return sycl::malloc_device(n, *Q); }
static void *a_host(size_t n) { return sycl::malloc_host(n, *Q); }
static void f_sycl(void *p) { sycl::free(p, *Q); }
static void *a_l0host(size_t n) { void *p = nullptr; ze_host_mem_alloc_desc_t d = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
    return zeMemAllocHost(ctx, &d, n, 4096, &p) ? nullptr : p; }
static void *a_l0shared(size_t n) { void *p = nullptr; ze_device_mem_alloc_desc_t d = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
    ze_host_mem_alloc_desc_t h = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
    return zeMemAllocShared(ctx, &d, &h, n, 4096, dev, &p) ? nullptr : p; }
static void f_l0(void *p) { ZC(zeMemFree(ctx, p)); }
static Scheme getscheme(const std::string &s) {
    if (s == "shared") return {s, true, a_shared, f_sycl};
    if (s == "device") return {s, false, a_device, f_sycl};
    if (s == "host") return {s, true, a_host, f_sycl};
    if (s == "l0host") { l0init(false); return {s, true, a_l0host, f_l0}; }
    if (s == "l0shared") { l0init(false); return {s, true, a_l0shared, f_l0}; }
    if (s == "l0hostctx") { l0init(true); return {s, true, a_l0host, f_l0}; }
    printf("unknown scheme\n"); exit(1);
}
static void fill_cpu(char *p, size_t n) { for (size_t i = 0; i < n; i += 4096) p[i] = 0x5a; }
static void fill_dev(char *p, size_t n) { Q->parallel_for(sycl::range<1>(n / 4096), [=](sycl::id<1> i) { p[i[0] * 4096] = 0x5a; }).wait(); }
struct PtrSet { unsigned *p[32]; };
static double ksum(PtrSet ps, int np, size_t chunk, unsigned long long *out) {  // reads every 64th word of np chunks
    double t = now();
    Q->parallel_for(sycl::range<1>((size_t)np * 1024), [=](sycl::id<1> i) {
        size_t c = i[0] / 1024, r = i[0] % 1024; const unsigned *b = ps.p[c] + r * (chunk / 4 / 1024);
        unsigned long long s = 0; for (size_t k = 0; k < chunk / 4 / 1024; k += 64) s += b[k];
        out[i[0]] = s; }).wait();
    return now() - t;
}

int main(int argc, char **argv) {
    std::string mode = argc > 1 ? argv[1] : "", arg = argc > 2 ? argv[2] : "";
    sycl::queue q{sycl::gpu_selector_v}; Q = &q;
    printf("device %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    st("start");
    if (mode == "commit") {  // 14 GiB then 224 x 64 MiB: commit at allocation?
        Scheme s = getscheme(arg);
        char *p = (char *)s.alloc(14 * GiB); printf("alloc 14 GiB -> %p\n", (void *)p); st("after 14 GiB alloc");
        if (p && s.cpu) { fill_cpu(p, GiB); st("after CPU touch 1 GiB"); }
        if (p && !s.cpu) { fill_dev(p, GiB); st("after kernel touch 1 GiB"); }
        if (p) s.fre(p); st("after free");
        static char *c[224]; int n = 0;
        for (; n < 224; n++) { c[n] = (char *)s.alloc(64 * MiB); if (!c[n]) break; }
        printf("%d x 64 MiB allocated\n", n); st("after chunks alloc");
        for (int i = 0; i < n; i++) s.fre(c[i]); st("after chunks free");
    } else if (mode == "chunk32") {
        Scheme s = getscheme(arg); char *c[32];
        for (int i = 0; i < 32; i++) { c[i] = (char *)s.alloc(64 * MiB); s.cpu ? fill_cpu(c[i], 64 * MiB) : fill_dev(c[i], 64 * MiB); }
        st("32 x 64 MiB filled"); double a0 = avail();
        for (int i = 8; i < 16; i++) s.fre(c[i]);
        st("freed 8 (512 MiB), right away"); double a1 = avail(); q.wait(); sleep(3); st("  +q.wait +3 s"); double a2 = avail();
        printf("RESULT %s: MemAvailable rise right away %.1f MiB, after 3 s %.1f MiB (returns memory if >= 400)\n", arg.c_str(), a1 - a0, a2 - a0);
        for (int i = 0; i < 32; i++) if (i < 8 || i >= 16) s.fre(c[i]);
        sleep(1); st("freed all"); printf("RESULT %s: rise after freeing everything %.1f MiB\n", arg.c_str(), avail() - a0);
    } else if (mode == "access") {  // item 7 style correctness
        Scheme s = getscheme(arg); size_t n = 64 * MiB; unsigned *u = (unsigned *)s.alloc(n);
        unsigned long long *out = sycl::malloc_host<unsigned long long>(1024, q); long bad = 0;
        if (s.cpu) {
            for (size_t i = 0; i < n / 4; i++) u[i] = (unsigned)(i % 251) + 1;
            q.parallel_for(sycl::range<1>(1024), [=](sycl::id<1> i) { unsigned long long a = 0; for (size_t k = i[0] * (n / 4 / 1024); k < (i[0] + 1) * (n / 4 / 1024); k++) a += u[k]; out[i[0]] = a; }).wait();
            for (size_t j = 0; j < 1024; j++) { unsigned long long e = 0; for (size_t k = j * (n / 4 / 1024); k < (j + 1) * (n / 4 / 1024); k++) e += u[k]; bad += e != out[j]; }
            printf("RESULT %s: kernel-read of CPU data mismatches %ld of 1024\n", arg.c_str(), bad);
            q.parallel_for(sycl::range<1>(n / 4), [=](sycl::id<1> i) { u[i] = (unsigned)i[0] * 3u; }).wait();
            bad = 0; for (size_t i = 0; i < n / 4; i++) bad += u[i] != (unsigned)i * 3u;
            printf("RESULT %s: CPU-read of kernel data mismatches %ld\n", arg.c_str(), bad);
        } else {
            q.parallel_for(sycl::range<1>(n / 4), [=](sycl::id<1> i) { u[i] = (unsigned)i[0] * 3u; }).wait();
            unsigned *h = (unsigned *)malloc(n); q.memcpy(h, u, n).wait();
            for (size_t i = 0; i < n / 4; i++) bad += h[i] != (unsigned)i * 3u;
            printf("RESULT %s (not CPU-accessible): kernel write, memcpy back mismatches %ld\n", arg.c_str(), bad);
        }
        s.fre(u);
    } else if (mode == "cpu") {
        Scheme s = getscheme(arg); size_t sz = GiB;
        char *h = (char *)s.alloc(sz);
        char *m = (char *)mmap(0, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        madvise(m, sz, MADV_HUGEPAGE); mlock2(m, sz, MLOCK_ONFAULT);
        for (size_t i = 0; i < sz; i += 8) { ((unsigned long long *)h)[i / 8] = i * 2654435761u; ((unsigned long long *)m)[i / 8] = i * 2654435761u; }
        for (int rep = 0; rep < 5; rep++) for (int w = 0; w < 2; w++) {
            char *src = w ? m : h; double t = now(); __m256i acc = _mm256_setzero_si256();
            for (size_t i = 0; i < sz; i += 32) acc = _mm256_add_epi8(acc, _mm256_loadu_si256((const __m256i *)(src + i)));
            double tr = now() - t; volatile long long sink = _mm256_extract_epi64(acc, 0); (void)sink;
            printf("rep %d %-10s avx2 read-sum %.2f GB/s\n", rep, w ? "mmap" : arg.c_str(), sz / tr / 1e9);
        }
        s.fre(h);
    } else if (mode == "madv") {  // madvise on malloc_shared / l0shared
        Scheme s = getscheme(arg); size_t sz = 2 * GiB; char *p = (char *)s.alloc(sz);
        fill_cpu(p, sz); st("filled 2 GiB"); double a0 = avail();
        struct { const char *n; int adv; } t[] = {{"DONTNEED", MADV_DONTNEED}, {"FREE", MADV_FREE}, {"PAGEOUT", MADV_PAGEOUT}, {"REMOVE", MADV_REMOVE}};
        for (auto &x : t) { errno = 0; int r = madvise(p + 512 * MiB, 512 * MiB, x.adv); printf("madvise %s on 512 MiB of %s: rc %d errno %d (%s)\n", x.n, arg.c_str(), r, r ? errno : 0, r ? strerror(errno) : "ok"); }
        st("after madvise tries"); printf("RESULT %s: MemAvailable rise %.1f MiB\n", arg.c_str(), avail() - a0);
        s.fre(p);
    } else if (mode == "extprops") {
        l0init(false);
        ze_device_external_memory_properties_t ep = {ZE_STRUCTURE_TYPE_DEVICE_EXTERNAL_MEMORY_PROPERTIES, nullptr};
        ZC(zeDeviceGetExternalMemoryProperties(dev, &ep));
        printf("memoryAllocationImportTypes 0x%x (opaque_fd=%d dma_buf=%d)\n", ep.memoryAllocationImportTypes, !!(ep.memoryAllocationImportTypes & 1), !!(ep.memoryAllocationImportTypes & 2));
        printf("memoryAllocationExportTypes 0x%x (opaque_fd=%d dma_buf=%d)\n", ep.memoryAllocationExportTypes, !!(ep.memoryAllocationExportTypes & 1), !!(ep.memoryAllocationExportTypes & 2));
        uint32_t n = 0; ZC(zeDriverGetExtensionProperties(drv, &n, nullptr));
        ze_driver_extension_properties_t *e = (ze_driver_extension_properties_t *)calloc(n, sizeof *e);
        ZC(zeDriverGetExtensionProperties(drv, &n, e));
        printf("%u driver extensions:\n", n); for (uint32_t i = 0; i < n; i++) printf("  %s v0x%x\n", e[i].name, e[i].version);
        const char *fn[] = {"zexDriverImportExternalPointer", "zexDriverReleaseImportedPointer", "zexDriverGetHostPointerBaseAddress"};
        for (auto f : fn) { void *a = nullptr; ze_result_t r = zeDriverGetExtensionFunctionAddress(drv, f, &a); printf("extension function %s: rc 0x%x addr %p\n", f, (unsigned)r, a); }
    } else if (mode == "ptrimport") {  // engine-style mmap region through host pointer import
        l0init(false);
        typedef ze_result_t (*imp_t)(ze_driver_handle_t, void *, size_t); typedef ze_result_t (*rel_t)(ze_driver_handle_t, void *);
        void *a = nullptr, *b = nullptr;
        zeDriverGetExtensionFunctionAddress(drv, "zexDriverImportExternalPointer", &a); zeDriverGetExtensionFunctionAddress(drv, "zexDriverReleaseImportedPointer", &b);
        printf("zexDriverImportExternalPointer %p, zexDriverReleaseImportedPointer %p\n", a, b);
        size_t sz = 256 * MiB; char *m = (char *)mmap(0, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        madvise(m, sz, MADV_HUGEPAGE); printf("mlock2 %d\n", mlock2(m, sz, MLOCK_ONFAULT)); fill_cpu(m, sz);
        if (!a) { printf("RESULT no host-pointer import function reported\n"); return 0; }
        ze_result_t r = ((imp_t)a)(drv, m, sz); printf("RESULT import rc 0x%x\n", (unsigned)r);
        if (!r) {
            ze_memory_allocation_properties_t ap = {ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES, nullptr};
            ze_device_handle_t od = nullptr; ze_result_t r2 = zeMemGetAllocProperties(ctx, m + MiB, &ap, &od);
            printf("zeMemGetAllocProperties(imported ptr + 1 MiB): rc 0x%x type %d (1=unknown 2=host 3=device 4=shared) base-id %llu\n", (unsigned)r2, (int)ap.type, (unsigned long long)ap.id);
            typedef ze_result_t (*base_t)(ze_driver_handle_t, void *, void **); void *g = nullptr; zeDriverGetExtensionFunctionAddress(drv, "zexDriverGetHostPointerBaseAddress", &g);
            void *base = nullptr; if (g) { ze_result_t r3 = ((base_t)g)(drv, m + MiB, &base); printf("zexDriverGetHostPointerBaseAddress rc 0x%x base %p (region %p)\n", (unsigned)r3, base, (void *)m); }
            unsigned *dd = sycl::malloc_device<unsigned>(sz / 4, q); double t0 = now(); q.memcpy(dd, m, sz).wait(); printf("q.memcpy device<-imported: %.1f GB/s\n", sz / (now() - t0) / 1e9);
            sycl::free(dd, q);
            unsigned *u = (unsigned *)m; q.submit([&](sycl::handler &h) { h.parallel_for(sycl::range<1>(sz / 4096), [=](sycl::id<1> i) { u[i[0] * 1024] = 7; }); });
            try { q.wait_and_throw(); printf("kernel on imported mmap ptr ok\n"); } catch (sycl::exception &e) { printf("kernel EXCEPTION %s\n", e.what()); }
            if (b) ((rel_t)b)(drv, m);
        }
    } else if (mode == "udmabuf") {
        l0init(false);
        size_t total = 2 * GiB, slot = (size_t)(arg.empty() ? 64 : atoi(arg.c_str())) * MiB; int ns = (int)(total / slot);
        int mfd = memfd_create("y0", MFD_ALLOW_SEALING | MFD_CLOEXEC); if (mfd < 0) { perror("memfd_create"); return 1; }
        if (ftruncate(mfd, total)) { perror("ftruncate"); return 1; }
        printf("F_ADD_SEALS SHRINK %d\n", fcntl(mfd, F_ADD_SEALS, F_SEAL_SHRINK));
        int ud = open("/dev/udmabuf", O_RDWR); printf("open /dev/udmabuf %d errno %d\n", ud, ud < 0 ? errno : 0); if (ud < 0) return 1;
        char *map = (char *)mmap(0, total, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
        st("memfd 2 GiB created (no touch)");
        // whole-size dma-buf first
        { struct udmabuf_create uc = {(unsigned)mfd, UDMABUF_FLAGS_CLOEXEC, 0, total}; int f = ioctl(ud, UDMABUF_CREATE, &uc); printf("UDMABUF_CREATE 2 GiB single: %d errno %d\n", f, f < 0 ? errno : 0); if (f >= 0) close(f); }
        st("after single 2 GiB create test");
        int bufs[64]; void *ptr[64]; ze_external_memory_import_fd_t imp[64];
        for (int i = 0; i < ns; i++) {
            struct udmabuf_create uc = {(unsigned)mfd, UDMABUF_FLAGS_CLOEXEC, (uint64_t)i * slot, slot};
            bufs[i] = ioctl(ud, UDMABUF_CREATE, &uc); if (bufs[i] < 0) { printf("UDMABUF_CREATE slot %d failed errno %d (%s)\n", i, errno, strerror(errno)); return 1; }
            imp[i] = {ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD, nullptr, ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF, bufs[i]};
            ze_device_mem_alloc_desc_t d = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, &imp[i], 0, 0};
            ze_result_t r = zeMemAllocDevice(ctx, &d, slot, 4096, dev, &ptr[i]);
            if (r) { printf("RESULT import slot %d zeMemAllocDevice rc 0x%x\n", i, (unsigned)r); if (i == 0) {
                    ze_host_mem_alloc_desc_t hd = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, &imp[i], 0}; r = zeMemAllocHost(ctx, &hd, slot, 4096, &ptr[i]); printf("RESULT import slot 0 zeMemAllocHost rc 0x%x\n", (unsigned)r); }
                if (r) return 1; }
            if (i == 0) printf("RESULT import slot 0 ok, ptr %p\n", ptr[i]);
        }
        printf("imported %d x %zu MiB dma-bufs\n", ns, slot / MiB); st("after imports (no CPU touch)");
        for (size_t i = 0; i < total; i += 4096) map[i] = 0x5a; st("after CPU fill 2 GiB through memfd map");
        // CPU write -> kernel read, kernel write -> CPU read
        long bad = 0; unsigned long long *out = sycl::malloc_host<unsigned long long>(ns, q);
        for (int i = 0; i < ns; i++) for (size_t k = 0; k < slot; k += 4096) ((unsigned *)(map + i * slot + k))[1] = (unsigned)(i * 1000 + k / 4096);
        for (int i = 0; i < ns; i++) { unsigned *u = (unsigned *)ptr[i]; unsigned long long *o = out + i;
            q.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) { unsigned long long a = 0; for (size_t k = 0; k < slot; k += 4096) a += u[k / 4 + 1]; *o = a; }).wait(); }
        for (int i = 0; i < ns; i++) { unsigned long long e = 0; for (size_t k = 0; k < slot; k += 4096) e += (unsigned)(i * 1000 + k / 4096); bad += e != out[i]; }
        printf("RESULT kernel read of CPU-written memfd data: mismatches %ld of %d\n", bad, ns);
        for (int i = 0; i < ns; i++) { unsigned *u = (unsigned *)ptr[i]; q.parallel_for(sycl::range<1>(slot / 4096), [=](sycl::id<1> j) { u[j[0] * 1024 + 2] = (unsigned)(j[0] + 77); }).wait(); }
        bad = 0; for (int i = 0; i < ns; i++) for (size_t k = 0; k < slot; k += 4096) bad += ((unsigned *)(map + i * slot + k))[2] != (unsigned)(k / 4096 + 77);
        printf("RESULT CPU read of kernel-written data through memfd map: mismatches %ld\n", bad);
        // punch 512 MiB (slots 8.. ) while imported
        int p0 = (int)(256 * MiB / slot), pn = (int)(512 * MiB / slot); double a0 = avail();
        errno = 0; int r = fallocate(mfd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t)p0 * slot, (off_t)pn * slot);
        printf("punch 512 MiB while imported: rc %d errno %d (%s)\n", r, r ? errno : 0, r ? strerror(errno) : "ok"); sleep(1);
        st("after punch while imported"); printf("RESULT punch-while-imported MemAvailable rise %.1f MiB\n", avail() - a0);
        { unsigned long long nzs = 0; for (int i = p0; i < p0 + pn; i++) for (size_t k = 0; k < slot; k += 4096) nzs += map[i * slot + k] != 0;
          printf("punched range nonzero pages via CPU map: %llu of %zu\n", nzs, 512 * MiB / 4096); }
        // kernel after punch on the rest and on the punched range
        PtrSet dummy; (void)dummy; bad = 0;
        for (int i = 0; i < ns; i++) { unsigned *u = (unsigned *)ptr[i]; unsigned long long *o = out + i;
            try { q.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) { unsigned long long a = 0; for (size_t k = 0; k < slot; k += 4096) a += u[k / 4]; *o = a; }).wait(); }
            catch (sycl::exception &e) { printf("kernel EXCEPTION slot %d: %s\n", i, e.what()); exit(2); } }
        for (int i = 0; i < ns; i++) { unsigned long long e = 0; for (size_t k = 0; k < slot; k += 4096) e += (unsigned char)map[i * slot + k]; bad += e != out[i]; }
        printf("RESULT after punch: kernel sums vs CPU map sums mismatches %ld of %d (punched slots %d..%d read via kernel: sum %llu)\n", bad, ns, p0, p0 + pn - 1, out[p0]);
        // scheme B: free the import and close the dma-buf first, then punch the next 512 MiB
        int q0 = (int)(1024 * MiB / slot); a0 = avail();
        for (int i = q0; i < q0 + pn; i++) { ZC(zeMemFree(ctx, ptr[i])); close(bufs[i]); }
        sleep(1); st("after zeMemFree + close of 8 slots (no punch)"); printf("RESULT free+close only MemAvailable rise %.1f MiB\n", avail() - a0);
        r = fallocate(mfd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t)q0 * slot, (off_t)pn * slot);
        printf("punch 512 MiB after free+close: rc %d errno %d\n", r, r ? errno : 0); sleep(1);
        st("after free+close+punch"); printf("RESULT free+close+punch MemAvailable rise %.1f MiB\n", avail() - a0);
        // re-create those slots and use them again
        bad = 0;
        for (int i = q0; i < q0 + pn; i++) {
            struct udmabuf_create uc = {(unsigned)mfd, UDMABUF_FLAGS_CLOEXEC, (uint64_t)i * slot, slot}; bufs[i] = ioctl(ud, UDMABUF_CREATE, &uc);
            imp[i] = {ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD, nullptr, ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF, bufs[i]};
            ze_device_mem_alloc_desc_t d = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, &imp[i], 0, 0}; ZC(zeMemAllocDevice(ctx, &d, slot, 4096, dev, &ptr[i]));
            for (size_t k = 0; k < slot; k += 4096) ((unsigned *)(map + i * slot + k))[3] = (unsigned)(k / 4096 + 5);
            unsigned *u = (unsigned *)ptr[i]; unsigned long long *o = out + i;
            q.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) { unsigned long long a = 0; for (size_t k = 0; k < slot; k += 4096) a += u[k / 4 + 3]; *o = a; }).wait();
            unsigned long long e = 0; for (size_t k = 0; k < slot; k += 4096) e += (unsigned)(k / 4096 + 5); bad += e != out[i];
        }
        printf("RESULT re-created released slots, kernel read of refilled data mismatches %ld of %d\n", bad, pn);
        st("after re-create");
    } else if (mode == "memmap") {  // ZE_extension_external_memmap_sysmem: import engine-style mmap memory ("host" or "device" alloc)
        l0init(false); bool dev_alloc = arg == "device"; size_t C = 64 * MiB;
        auto imp = [&](void *m, size_t n, void **out) { ze_external_memmap_sysmem_ext_desc_t sd = {ZE_STRUCTURE_TYPE_EXTERNAL_MEMMAP_SYSMEM_EXT_DESC, nullptr, m, n};
            if (dev_alloc) { ze_device_mem_alloc_desc_t d = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, &sd, 0, 0}; return zeMemAllocDevice(ctx, &d, n, 4096, dev, out); }
            ze_host_mem_alloc_desc_t d = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, &sd, 0}; return zeMemAllocHost(ctx, &d, n, 4096, out); };
        size_t total = 14 * GiB; char *m = (char *)mmap(0, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        madvise(m, total, MADV_HUGEPAGE); printf("mlock2 onfault 14 GiB: %d\n", mlock2(m, total, MLOCK_ONFAULT)); st("mmap 14 GiB (untouched)");
        void *probe = nullptr; ze_result_t r = imp(m, C, &probe); printf("RESULT %s import of one untouched 64 MiB chunk: rc 0x%x ptr %p (same as input: %d)\n", arg.c_str(), (unsigned)r, probe, probe == (void *)m);
        if (r) return 0;
        st("after importing 1 untouched 64 MiB"); zeMemFree(ctx, probe);
        { void *w = nullptr; double a0 = avail(); r = imp(m + C, total - C, &w); printf("RESULT import of whole untouched 14 GiB: rc 0x%x\n", (unsigned)r); sleep(1); st("after importing 14 GiB untouched"); printf("RESULT MemAvailable change %.1f MiB\n", avail() - a0); if (!r) zeMemFree(ctx, w); sleep(1); st("after freeing the big import"); }
        void *ptr[32]; for (int i = 0; i < 32; i++) { fill_cpu(m + i * C, C); }
        st("32 x 64 MiB filled (CPU)"); double a0 = avail();
        for (int i = 0; i < 32; i++) { r = imp(m + i * C, C, &ptr[i]); if (r) { printf("import chunk %d rc 0x%x\n", i, (unsigned)r); return 1; } }
        st("32 chunks imported"); printf("RESULT importing 32 filled chunks changed MemAvailable by %.1f MiB\n", avail() - a0);
        // correctness
        unsigned long long *out = sycl::malloc_host<unsigned long long>(32 * 1024, q); long bad = 0;
        for (int i = 0; i < 32; i++) for (size_t k = 0; k < C; k += 4096) ((unsigned *)(m + i * C + k))[1] = (unsigned)(i * 7 + k / 4096);
        for (int i = 0; i < 32; i++) { unsigned *u = (unsigned *)ptr[i]; unsigned long long *o = out + i;
            try { q.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) { unsigned long long a = 0; for (size_t k = 0; k < C; k += 4096) a += u[k / 4 + 1]; *o = a; }).wait(); }
            catch (sycl::exception &e) { printf("RESULT kernel EXCEPTION: %s\n", e.what()); return 2; } }
        for (int i = 0; i < 32; i++) { unsigned long long e = 0; for (size_t k = 0; k < C; k += 4096) e += (unsigned)(i * 7 + k / 4096); bad += e != out[i]; }
        printf("RESULT kernel read of CPU-written mmap data via import: mismatches %ld of 32\n", bad);
        for (int i = 0; i < 32; i++) { unsigned *u = (unsigned *)ptr[i]; q.parallel_for(sycl::range<1>(C / 4096), [=](sycl::id<1> j) { u[j[0] * 1024 + 2] = (unsigned)(j[0] + 9); }).wait(); }
        bad = 0; for (int i = 0; i < 32; i++) for (size_t k = 0; k < C; k += 4096) bad += ((unsigned *)(m + i * C + k))[2] != (unsigned)(k / 4096 + 9);
        printf("RESULT CPU read of kernel-written data: mismatches %ld\n", bad);
        // timing
        PtrSet ps; for (int i = 0; i < 32; i++) ps.p[i] = (unsigned *)ptr[i];
        ksum(ps, 32, C, out); for (int k = 0; k < 3; k++) printf("S4b before release, 32 chunks: %.4f s\n", ksum(ps, 32, C, out));
        // release 8: free import, then MADV_DONTNEED (munlock first)
        a0 = avail();
        for (int i = 8; i < 16; i++) zeMemFree(ctx, ptr[i]);
        sleep(1); st("zeMemFree of 8 imports"); printf("RESULT zeMemFree alone MemAvailable rise %.1f MiB\n", avail() - a0);
        int rc = 0, e = 0; errno = 0; for (int i = 8; i < 16; i++) { munlock(m + i * C, C); if (madvise(m + i * C, C, MADV_DONTNEED)) { rc = -1; e = errno; } mlock2(m + i * C, C, MLOCK_ONFAULT); }
        sleep(1); st("after MADV_DONTNEED of the 8"); printf("RESULT munlock+MADV_DONTNEED rc %d errno %d, MemAvailable rise %.1f MiB (zeMemFree + DONTNEED together)\n", rc, rc ? e : 0, avail() - a0);
        long nzp = 0; for (int i = 8; i < 16; i++) for (size_t k = 0; k < C; k += 4096) nzp += m[i * C + k] != 0; printf("released range nonzero pages: %ld\n", nzp);
        PtrSet live; int nl = 0; for (int i = 0; i < 32; i++) if (i < 8 || i >= 16) live.p[nl++] = ps.p[i];
        for (int k = 0; k < 4; k++) printf("S4b after release, 24 live chunks, run %d: %.4f s\n", k, ksum(live, 24, C, out));
        // refill & re-import the released part
        double t0 = now(); for (int i = 8; i < 16; i++) { fill_cpu(m + i * C, C); ZC(imp(m + i * C, C, &ptr[i])); ps.p[i] = (unsigned *)ptr[i]; }
        printf("refill+re-import of 8 chunks: %.4f s\n", now() - t0); st("after refill/re-import");
        for (int k = 0; k < 3; k++) printf("S4b after refill, 32 chunks, run %d: %.4f s\n", k, ksum(ps, 32, C, out));
        // does DONTNEED on an imported (live) range work, and what does the kernel then see?
        a0 = avail(); errno = 0; rc = madvise(m + 20 * C, C, MADV_DONTNEED); printf("MADV_DONTNEED on a live imported chunk: rc %d errno %d; MemAvailable change %.1f MiB\n", rc, rc ? errno : 0, avail() - a0);
        try { for (int k = 0; k < 2; k++) printf("kernel after DONTNEED of a live imported chunk: %.4f s\n", ksum(ps, 32, C, out)); } catch (sycl::exception &x) { printf("kernel EXCEPTION %s\n", x.what()); }
        printf("CPU view of that chunk (word 1) = %u\n", ((unsigned *)(m + 20 * C))[1]);
    } else if (mode == "s4b") {
        // S4b check for malloc_host-like schemes (32 x 64 MiB): kernel times before/after releasing 8, refill, time again
        Scheme s = getscheme(arg); size_t C = 64 * MiB; PtrSet ps; unsigned long long *out = sycl::malloc_host<unsigned long long>(32 * 1024, q);
        for (int i = 0; i < 32; i++) { ps.p[i] = (unsigned *)s.alloc(C); s.cpu ? fill_cpu((char *)ps.p[i], C) : fill_dev((char *)ps.p[i], C); }
        ksum(ps, 32, C, out);
        for (int r = 0; r < 3; r++) printf("before release, 32 chunks: %.4f s\n", ksum(ps, 32, C, out));
        PtrSet live; int nl = 0; for (int i = 0; i < 32; i++) if (i < 8 || i >= 16) live.p[nl++] = ps.p[i]; else s.fre(ps.p[i]);
        for (int r = 0; r < 4; r++) printf("after releasing 8, 24 live chunks, run %d: %.4f s\n", r, ksum(live, 24, C, out));
        for (int i = 0; i < 8; i++) { live.p[nl] = (unsigned *)s.alloc(C); s.cpu ? fill_cpu((char *)live.p[nl], C) : fill_dev((char *)live.p[nl], C); nl++; }
        for (int r = 0; r < 3; r++) printf("after refilling 8, 32 chunks, run %d: %.4f s\n", r, ksum(live, 32, C, out));
        for (int i = 0; i < nl; i++) s.fre(live.p[i]);
    } else if (mode == "realloc") {  // probe 5: whole-cache reallocation cost, 14 GiB -> 12 GiB with real expert reads
        size_t span = 2 * MiB, big = 14 * GiB, small = 12 * GiB;
        int fd = open(arg.c_str(), O_RDONLY | O_DIRECT); if (fd < 0) { perror("open"); return 1; }
        off_t fsz = lseek(fd, 0, SEEK_END);
        auto refill = [&](char *p, size_t n) { size_t ns = n / span; size_t stride = ((size_t)(fsz - 64 * MiB) / ns) & ~(size_t)4095;
            for (size_t i = 0; i < ns; i++) if (pread(fd, p + i * span, span, (off_t)(32 * MiB + i * stride)) != (ssize_t)span) { perror("pread"); exit(1); } };
        double t = now(); char *p = (char *)sycl::malloc_host(big, q); double ta = now() - t; st("malloc_host 14 GiB");
        t = now(); refill(p, small); double tr = now() - t; st("12 GiB refilled (O_DIRECT)");
        printf("initial: alloc 14 GiB %.2f s, fill 12 GiB %.2f s (%.2f GB/s)\n", ta, tr, small / tr / 1e9);
        t = now(); sycl::free(p, q); double tf = now() - t; st("freed");
        t = now(); p = (char *)sycl::malloc_host(small, q); double ta2 = now() - t; st("malloc_host 12 GiB");
        t = now(); refill(p, small); double tr2 = now() - t; st("12 GiB refilled");
        printf("RESULT shrink 14->12 GiB by whole reallocation: free %.2f s, allocate %.2f s, refill 12 GiB %.2f s (%.2f GB/s), total %.2f s\n", tf, ta2, tr2, small / tr2 / 1e9, tf + ta2 + tr2);
        sycl::free(p, q);
    }
    return 0;
}
