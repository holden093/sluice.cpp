// Y0 round 8 probe: can a 64 MiB cache piece be locked (not swappable) and still be used by SYCL kernels?
// Usage: y0r8 <scheme> <test> [model.gguf]
//   schemes: a-mlock2 (malloc_shared + mlock2 ONFAULT), a-mlock (malloc_shared + mlock), b-import (map_locked mapping
//            imported with ze_external_memmap_sysmem_ext_desc_t), ctrl (plain unlocked mmap, no SYCL: pressure control)
//   tests:   basic | io | cycles | free | pressure
#include <sycl/sycl.hpp>
#include <level_zero/ze_api.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>
#ifndef MLOCK_ONFAULT
#define MLOCK_ONFAULT 1
#endif
static const size_t MiB = 1ull << 20, GiB = 1ull << 30, PIECE = 64 * MiB;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static long kv(const char *file, const char *key) {
    FILE *f = fopen(file, "r"); char l[512]; long v = -1; size_t n = strlen(key);
    while (f && fgets(l, sizeof l, f)) if (!strncmp(l, key, n)) { v = atol(l + n); break; }
    if (f) fclose(f); return v;
}
static double avail() { return (double)kv("/proc/meminfo", "MemAvailable:") / 1024.0; }
static double vmlck() { return (double)kv("/proc/self/status", "VmLck:") / 1024.0; }
static double vmrss() { return (double)kv("/proc/self/status", "VmRSS:") / 1024.0; }
static long vmstat(const char *k) { return kv("/proc/vmstat", k); }
static long majflt() { struct rusage ru; getrusage(RUSAGE_SELF, &ru); return ru.ru_majflt; }
#define CHECK(c, msg) do { if (!(c)) { printf("FAIL: %s (line %d)\n", msg, __LINE__); fflush(stdout); exit(1); } } while (0)

static sycl::queue *Q;
static ze_context_handle_t ctx;
static std::string scheme;

static void smaps_of(void *p) {
    FILE *f = fopen("/proc/self/smaps", "r"); char l[1024]; bool in = false; unsigned long a = (unsigned long)p;
    while (f && fgets(l, sizeof l, f)) {
        unsigned long s, e; char perm[8];
        if (sscanf(l, "%lx-%lx %7s", &s, &e, perm) == 3 && !strstr(l, " kB")) { in = a >= s && a < e; if (in) printf("  smaps: %s", l); }
        else if (in && (strstr(l, "Rss:") || strstr(l, "Locked:") || strstr(l, "VmFlags") || strstr(l, "Size:") || strstr(l, "Anonymous:"))) printf("  smaps: %s", l);
    }
    if (f) fclose(f);
}

// A piece of the scheme. alloc returns NULL on failure; release undoes alloc.
static void *alloc_piece() {
    if (scheme == "a-mlock2" || scheme == "a-mlock") {
        void *p = sycl::malloc_shared(PIECE, *Q);
        if (!p) return nullptr;
        int r = scheme == "a-mlock2" ? mlock2(p, PIECE, MLOCK_ONFAULT) : mlock(p, PIECE);
        static int shown = 0;
        if (!shown++) printf("  %s on a malloc_shared piece: rc %d errno %d\n", scheme.c_str(), r, r ? errno : 0);
        return p;
    }
    void *p = mmap(nullptr, PIECE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    if (scheme != "ctrl") { madvise(p, PIECE, MADV_HUGEPAGE); mlock2(p, PIECE, MLOCK_ONFAULT); }
    if (scheme == "b-import") {
        ze_external_memmap_sysmem_ext_desc_t sd = {ZE_STRUCTURE_TYPE_EXTERNAL_MEMMAP_SYSMEM_EXT_DESC, nullptr, p, PIECE};
        ze_host_mem_alloc_desc_t d = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, &sd, 0};
        void *out = nullptr;
        ze_result_t rc = zeMemAllocHost(ctx, &d, PIECE, 4096, &out);
        if (rc != ZE_RESULT_SUCCESS || out != p) { printf("  import failed rc 0x%x out %p want %p\n", (unsigned)rc, out, p); munmap(p, PIECE); return nullptr; }
    }
    return p;
}
static double release_piece(void *p) {
    double t = now();
    if (scheme == "a-mlock2" || scheme == "a-mlock") { munlock(p, PIECE); sycl::free(p, *Q); }
    else { if (scheme == "b-import") zeMemFree(ctx, p); munlock(p, PIECE); munmap(p, PIECE); }
    return now() - t;
}
static void fill(unsigned *p, unsigned seed) { for (size_t k = 0; k < PIECE / 4; k += 16) p[k] = seed * 2654435761u + (unsigned)k; }
static void touch(char *p) { for (size_t i = 0; i < PIECE; i += 4096) p[i] = 1; }
struct PS { unsigned *p[64]; };
static double ksum(const PS &ps, int np, unsigned long long *out) {
    double t = now();
    Q->parallel_for(sycl::range<1>((size_t)np * 1024), [=](sycl::id<1> i) {
        size_t c = i[0] / 1024, r = i[0] % 1024; const unsigned *b = ps.p[c] + r * (PIECE / 4 / 1024);
        unsigned long long s = 0; for (size_t k = 0; k < PIECE / 4 / 1024; k += 16) s += b[k]; out[i[0]] = s; }).wait();
    return now() - t;
}
static unsigned long long cpusum(const unsigned *b) {
    unsigned long long s = 0;
    for (size_t k = 0; k < PIECE / 4; k += 16) s += b[k];
    return s;
}
static long check(const PS &ps, int np, unsigned long long *out) {
    long bad = 0;
    for (int c = 0; c < np; c++) {
        unsigned long long s = 0;
        for (int r = 0; r < 1024; r++) s += out[c * 1024 + r];
        bad += s != cpusum(ps.p[c]);
    }
    return bad;
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    scheme = argc > 1 ? argv[1] : "";
    std::string test = argc > 2 ? argv[2] : "";
    const char *model = argc > 3 ? argv[3] : "models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf";
    sycl::queue q{sycl::gpu_selector_v}; Q = &q;
    ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
    unsigned long long *out = sycl::malloc_host<unsigned long long>(256 * 1024, q);
    printf("scheme %s test %s device %s\n", scheme.c_str(), test.c_str(), q.get_device().get_info<sycl::info::device::name>().c_str());
    printf("VmLck %.1f MiB VmRSS %.1f MiB MemAvailable %.1f MiB\n", vmlck(), vmrss(), avail());
    if (test == "basic") {
        double l0 = vmlck();
        void *p = alloc_piece(); CHECK(p, "alloc");
        printf("after alloc: VmLck %.1f MiB (was %.1f)\n", vmlck(), l0); smaps_of(p);
        unsigned *u = (unsigned *)p;
        fill(u, 7);
        printf("after CPU fill: VmLck %.1f MiB, VmRSS %.1f MiB\n", vmlck(), vmrss()); smaps_of(p);
        double l1 = vmlck(); touch((char *)p);
        printf("after touching every page: VmLck %.1f MiB (rise %.1f MiB vs before alloc), VmRSS %.1f MiB\n", vmlck(), vmlck() - l0, vmrss()); smaps_of(p);
        PS ps; ps.p[0] = u;
        ksum(ps, 1, out);
        printf("kernel read of CPU data: mismatches %ld\n", check(ps, 1, out));
        q.parallel_for(sycl::range<1>(PIECE / 4096), [=](sycl::id<1> j) { u[j[0] * 1024 + 3] = (unsigned)j[0] + 5; }).wait();
        long bad = 0; for (size_t j = 0; j < PIECE / 4096; j++) bad += u[j * 1024 + 3] != (unsigned)j + 5;
        printf("CPU read of kernel writes: mismatches %ld\n", bad);
        CHECK(bad == 0, "kernel write / CPU read");
        double rise = vmlck() - l0;
        printf("RESULT %s basic: VmLck rise %.1f MiB for one 64 MiB piece (%s)\n", scheme.c_str(), rise, rise >= 63 ? "locked" : "NOT locked");
        (void)l1;
        release_piece(p);
        printf("after release: VmLck %.1f MiB\n", vmlck());
    } else if (test == "io") {
        int fd = open(model, O_RDONLY | O_DIRECT), bfd = open(model, O_RDONLY);
        CHECK(fd >= 0 && bfd >= 0, "open model");
        off_t fsz = lseek(bfd, 0, SEEK_END);
        void *p = alloc_piece(); CHECK(p, "alloc");
        char *ref = (char *)aligned_alloc(4096, 2 * MiB); long bad = 0;
        size_t stride = (((size_t)fsz - 512 * MiB) / 32) & ~(size_t)4095;
        double t = now();
        for (int s = 0; s < 32; s++) CHECK(pread(fd, (char *)p + s * 2 * MiB, 2 * MiB, (off_t)(256 * MiB + s * stride)) == (ssize_t)(2 * MiB), "O_DIRECT pread");
        double dt = now() - t;
        for (int s = 0; s < 32; s++) { CHECK(pread(bfd, ref, 2 * MiB, (off_t)(256 * MiB + s * stride)) == (ssize_t)(2 * MiB), "pread"); bad += memcmp(ref, (char *)p + s * 2 * MiB, 2 * MiB) != 0; }
        printf("RESULT %s io: O_DIRECT 64 MiB in %.3f s (%.2f GB/s), spans differing from the file: %ld of 32; VmLck %.1f MiB\n", scheme.c_str(), dt, 64.0 * MiB / dt / 1e9, bad, vmlck());
        CHECK(bad == 0, "O_DIRECT data");
        release_piece(p);
    } else if (test == "cycles") {
        PS ps; void *c[32]; long bad = 0; double first_after_free[20]; double steady[20]; double fsum = 0, fmax = 0;
        for (int i = 0; i < 32; i++) { c[i] = alloc_piece(); CHECK(c[i], "alloc"); ps.p[i] = (unsigned *)c[i]; fill(ps.p[i], i); }
        ksum(ps, 32, out); bad += check(ps, 32, out);
        for (int cy = 0; cy < 20; cy++) {
            int lo = (cy * 8) % 32;
            for (int i = lo; i < lo + 8; i++) { double t = release_piece(c[i]); fsum += t; if (t > fmax) fmax = t; }
            PS live; int nl = 0; for (int i = 0; i < 32; i++) if (i < lo || i >= lo + 8) live.p[nl++] = ps.p[i];
            first_after_free[cy] = ksum(live, 24, out); steady[cy] = ksum(live, 24, out); bad += check(live, 24, out);
            for (int i = lo; i < lo + 8; i++) { c[i] = alloc_piece(); CHECK(c[i], "re-alloc"); ps.p[i] = (unsigned *)c[i]; fill(ps.p[i], 1000 * (cy + 1) + i); }
            ksum(ps, 32, out); bad += check(ps, 32, out);
            if (cy % 5 == 0 || cy == 19) printf("cycle %2d: first kernel after free %.4f s, steady %.4f s, bad so far %ld, VmLck %.0f MiB\n", cy, first_after_free[cy], steady[cy], bad, vmlck());
        }
        double a = 0, b = 0; for (int i = 0; i < 20; i++) { a += first_after_free[i]; b += steady[i]; }
        printf("RESULT %s cycles: 20 cycles, mismatches %ld; first kernel after a free mean %.4f s vs steady %.4f s; free of 8 pieces mean %.4f s (max one piece %.4f s)\n", scheme.c_str(), bad, a / 20, b / 20, fsum / 20, fmax);
        CHECK(bad == 0, "cycle data");
        for (int i = 0; i < 32; i++) release_piece(c[i]);
    } else if (test == "free") {
        // MemAvailable after freeing 8 pieces, sampled every 0.5 s for 20 s; and the cost of a free with a kernel in flight
        PS ps; void *c[32];
        for (int i = 0; i < 32; i++) { c[i] = alloc_piece(); CHECK(c[i], "alloc"); ps.p[i] = (unsigned *)c[i]; touch((char *)c[i]); }
        ksum(ps, 32, out);
        sleep(2);
        double base = avail(); double t = now();
        double tf = 0; for (int i = 8; i < 16; i++) tf += release_piece(c[i]);
        printf("free of 8 pieces took %.4f s; MemAvailable before %.1f MiB\n", tf, base);
        double rose = -1; double peak = 0;
        for (int s = 0; s <= 40; s++) { double a = avail() - base; if (a > peak) peak = a; if (rose < 0 && a >= 512) rose = now() - t; if (s % 8 == 0) printf("  +%4.1f s MemAvailable change %+.1f MiB\n", now() - t, a); usleep(500000); }
        printf("RESULT %s free: MemAvailable rise >= 512 MiB %s (peak %+.1f MiB in 20 s)\n", scheme.c_str(), rose < 0 ? "never" : ("after " + std::to_string(rose) + " s").c_str(), peak);
        // free with another kernel in flight: a long kernel over the live pieces, then free pieces not used by it
        PS live; int nl = 0; for (int i = 0; i < 32; i++) if (i < 8 || i >= 16) live.p[nl++] = ps.p[i];
        for (int rep = 0; rep < 3; rep++) {
            double tk0 = now();
            auto ev = q.parallel_for(sycl::range<1>(24 * 1024), [=](sycl::id<1> i) {
                size_t cc = i[0] / 1024, r = i[0] % 1024; const unsigned *b = live.p[cc] + r * (PIECE / 4 / 1024);
                unsigned long long s = 0; for (int pass = 0; pass < 40; pass++) for (size_t k = 0; k < PIECE / 4 / 1024; k += 1) s += b[k] + pass; out[i[0]] = s; });
            void *x = alloc_piece(); CHECK(x, "alloc");
            double tfree = release_piece(x);
            ev.wait();
            printf("  free of one piece with a kernel in flight: %.4f s (the kernel took %.4f s in total)\n", tfree, now() - tk0);
        }
        for (int i = 0; i < 32; i++) if (i < 8 || i >= 16) release_piece(c[i]);
    } else if (test == "pressure") {
        // hold 8 GiB of touched pieces, run memhog 1.0 30 (its own process), record swap and major faults, then re-read every piece
        int np = argc > 4 ? atoi(argv[4]) : 128; std::vector<void *> c(np);
        for (int i = 0; i < np; i++) { c[i] = alloc_piece(); CHECK(c[i], "alloc"); touch((char *)c[i]); fill((unsigned *)c[i], i); }
        double l = vmlck();
        printf("holding %d pieces (%d GiB): VmLck %.0f MiB, VmRSS %.0f MiB, MemAvailable %.0f MiB, swap used %ld kB\n", np, np / 16, l, vmrss(), avail(), kv("/proc/meminfo", "SwapTotal:") - kv("/proc/meminfo", "SwapFree:"));
        long so0 = vmstat("pswpout "), si0 = vmstat("pswpin "), mf0 = majflt();
        pid_t pid = fork();
        if (pid == 0) { int fdn = open("/dev/null", O_WRONLY); dup2(fdn, 1); execlp("python3", "python3", "-I", "tools/memhog.py", "1.0", "30", (char *)nullptr); _exit(127); }
        printf("memhog pid %d\n", (int)pid);
        double t0 = now(); long so_peak = 0; double avmin = 1e9;
        int st = 0;
        while (waitpid(pid, &st, WNOHANG) == 0) { double a = avail(); if (a < avmin) avmin = a; usleep(100000); }
        double th = now() - t0;
        long so1 = vmstat("pswpout "), si1 = vmstat("pswpin "), mf1 = majflt();
        (void)so_peak;
        printf("memhog exit status %d after %.1f s; lowest MemAvailable %.0f MiB\n", WIFEXITED(st) ? WEXITSTATUS(st) : -1, th, avmin);
        printf("during the hog: system pswpout +%ld pages, pswpin +%ld pages, probe major faults +%ld\n", so1 - so0, si1 - si0, mf1 - mf0);
        // re-read every piece
        long mf2 = majflt(); long so2 = vmstat("pswpout "); double t1 = now(); unsigned long long tot = 0; long bad = 0;
        for (int i = 0; i < np; i++) { unsigned *u = (unsigned *)c[i]; unsigned long long s = 0; for (size_t k = 0; k < PIECE / 4; k += 16) s += u[k]; tot += s; bad += s != [&]{ unsigned long long e = 0; for (size_t k = 0; k < PIECE / 4; k += 16) e += (unsigned)i * 2654435761u + (unsigned)k; return e; }(); }
        double dt = now() - t1;
        printf("RESULT %s pressure: swap during hog pswpout +%ld pswpin +%ld; probe major faults during hog +%ld; re-read of 8 GiB after the hog took %.2f s with +%ld major faults, pswpout +%ld, mismatches %ld; VmLck at the end %.0f MiB\n",
               scheme.c_str(), so1 - so0, si1 - si0, mf1 - mf0, dt, majflt() - mf2, vmstat("pswpout ") - so2, bad, vmlck());
        (void)tot;
        for (int i = 0; i < np; i++) release_piece(c[i]);
    }
    return 0;
}
