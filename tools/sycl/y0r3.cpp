// Y0 round 3: sycl::malloc_shared as the shared CPU/GPU region, 64 MiB pieces. Usage: y0r3 <mode> [args]
// modes: alloc | release | cycles <n> <model> | io <model> | cpu <model> | mixed <model>
#include <sycl/sycl.hpp>
#include <level_zero/ze_api.h>
#include <immintrin.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
extern "C" {
#include "quant.h"
}
#ifndef MLOCK_ONFAULT
#define MLOCK_ONFAULT 1
#endif
static const size_t MiB = 1ull << 20, GiB = 1ull << 30, C = 64 * MiB, SPAN = 2 * MiB;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static long kb(const char *file, const char *key) {
    FILE *f = fopen(file, "r"); char l[512]; long v = -1; size_t n = strlen(key);
    while (f && fgets(l, sizeof l, f)) if (!strncmp(l, key, n)) { v = atol(l + n); break; }
    if (f) fclose(f); return v;
}
static double avail() { return kb("/proc/meminfo", "MemAvailable:") / 1024.0; }
static double shmem() { return kb("/proc/meminfo", "Shmem:") / 1024.0; }
static double rss() { return kb("/proc/self/status", "VmRSS:") / 1024.0; }
static void st(const char *tag) { printf("%-40s MemAvail %8.1f Shmem %8.1f VmRSS %8.1f MiB\n", tag, avail(), shmem(), rss()); fflush(stdout); }
static sycl::queue *Q;
struct PS { unsigned *p[32]; };
// full-word sum of np pieces: 1024 work items per piece
static double ksum(PS ps, int np, unsigned long long *out) {
    double t = now();
    Q->parallel_for(sycl::range<1>((size_t)np * 1024), [=](sycl::id<1> i) {
        size_t c = i[0] / 1024, r = i[0] % 1024; const unsigned *b = ps.p[c] + r * (C / 4 / 1024);
        unsigned long long s = 0; for (size_t k = 0; k < C / 4 / 1024; k++) s += b[k]; out[i[0]] = s; }).wait();
    return now() - t;
}
static unsigned long long cpusum(const unsigned *p, size_t n) { unsigned long long s = 0; for (size_t k = 0; k < n; k++) s += p[k]; return s; }
static unsigned long long kpiece(unsigned long long *out, int c) { unsigned long long s = 0; for (int r = 0; r < 1024; r++) s += out[c * 1024 + r]; return s; }

struct File {
    int fd = -1; off_t size = 0; size_t stride = 0;
    void open_(const char *path) { fd = open(path, O_RDONLY | O_DIRECT); if (fd < 0) { perror("open"); exit(1); } size = lseek(fd, 0, SEEK_END); stride = ((size_t)(size - 256 * MiB) / (256 * 32)) & ~(size_t)4095; }
    off_t off(int id, int s) const { return (off_t)(64 * MiB + ((size_t)id * 32 + s) * stride); }
    double read(int id, char *dst) const { double t = now(); for (int s = 0; s < 32; s++) if (pread(fd, dst + s * SPAN, SPAN, off(id, s)) != (ssize_t)SPAN) { printf("pread fail errno %d\n", errno); exit(4); } return now() - t; }
    long verify(int id, const char *piece, char *scratch) const { long bad = 0; for (int s = 0; s < 32; s++) { if (pread(fd, scratch, SPAN, off(id, s)) != (ssize_t)SPAN) exit(5); bad += memcmp(scratch, piece + s * SPAN, SPAN) != 0; } return bad; }
};
static char *spiece() { char *p = (char *)sycl::malloc_shared(C, *Q); if (!p) { printf("malloc_shared failed\n"); exit(6); } return p; }
static void fill_cpu(char *p, size_t n) { for (size_t i = 0; i < n; i += 4096) p[i] = 0x5a; }

int main(int argc, char **argv) {
    std::string mode = argc > 1 ? argv[1] : "";
    setvbuf(stdout, nullptr, _IONBF, 0);
    sycl::queue q{sycl::gpu_selector_v}; Q = &q;
    printf("device %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    unsigned long long *out = sycl::malloc_host<unsigned long long>(32 * 1024, q);
    st("start");
    if (mode == "alloc") {  // (a)
        double a0 = avail();
        char *one = spiece(); st("after 1 piece (64 MiB) allocated"); printf("RESULT a: one 64 MiB piece changed MemAvailable by %.1f MiB\n", avail() - a0);
        static char *c[224]; c[0] = one; double t = now();
        for (int i = 1; i < 224; i++) c[i] = spiece();
        printf("224 pieces allocated in %.2f s\n", now() - t); st("after 224 pieces (14 GiB) allocated");
        printf("RESULT a: 224 pieces changed MemAvailable by %.1f MiB (%.2f GiB)\n", avail() - a0, (avail() - a0) / 1024);
        double a1 = avail(); for (int i = 0; i < 32; i++) fill_cpu(c[i], C); st("after CPU-touching 32 pieces");
        printf("RESULT a: touching 32 pieces changed MemAvailable by %.1f MiB\n", avail() - a1);
        PS ps; for (int i = 0; i < 32; i++) ps.p[i] = (unsigned *)c[i]; ksum(ps, 32, out); st("after a kernel over those 32");
        for (int i = 0; i < 224; i++) sycl::free(c[i], q); sleep(1); st("after freeing all"); printf("RESULT a: free all rise %.1f MiB\n", avail() - a0);
        // incremental growth: allocate 8 pieces at a time, 3 steps
        a0 = avail(); char *g[24]; for (int s = 0; s < 3; s++) { for (int i = 0; i < 8; i++) g[s * 8 + i] = spiece(); printf("RESULT a: lazy step %d (8 pieces, 512 MiB): MemAvailable change %.1f MiB\n", s, avail() - a0); a0 = avail(); }
        for (int i = 0; i < 24; i++) sycl::free(g[i], q);
    } else if (mode == "release") {  // (b), 3 runs in-process
        for (int run = 0; run < 3; run++) {
            char *c[32]; PS ps; for (int i = 0; i < 32; i++) { c[i] = spiece(); fill_cpu(c[i], C); ps.p[i] = (unsigned *)c[i]; }
            ksum(ps, 32, out); sleep(1); double a0 = avail(), s0 = shmem(); printf("run %d: 32 pieces filled+kernel: MemAvail %.1f Shmem %.1f\n", run, a0, s0);
            for (int i = 8; i < 16; i++) sycl::free(c[i], q);
            double a1 = avail(); PS live; int nl = 0; for (int i = 0; i < 32; i++) if (i < 8 || i >= 16) live.p[nl++] = ps.p[i];
            double t[4]; for (int k = 0; k < 4; k++) t[k] = ksum(live, 24, out);
            printf("run %d: kernels over 24 live after free: %.4f %.4f %.4f %.4f s\n", run, t[0], t[1], t[2], t[3]);
            double a2 = avail(); sleep(3); double a3 = avail();
            printf("run %d: MemAvail rise right after free %.1f, after kernels %.1f, after kernels + 3 s %.1f MiB; Shmem change %.1f MiB\n", run, a1 - a0, a2 - a0, a3 - a0, shmem() - s0);
            printf("RESULT b run %d: rise after kernel+3 s = %.1f MiB (%s >= 400)\n", run, a3 - a0, a3 - a0 >= 400 ? "PASS" : "FAIL");
            for (int i = 0; i < 32; i++) if (i < 8 || i >= 16) sycl::free(c[i], q); sleep(1);
        }
    } else if (mode == "cycles") {  // (c) and (e)
        int ncy = atoi(argv[2]); File f; f.open_(argv[3]); char *scratch = (char *)aligned_alloc(4096, SPAN);
        char *c[32]; int id[32]; unsigned long long ex[32]; PS ps; int nextid = 0; long total_bad = 0;
        for (int i = 0; i < 32; i++) { c[i] = spiece(); id[i] = nextid++; f.read(id[i], c[i]); ex[i] = cpusum((unsigned *)c[i], C / 4); total_bad += f.verify(id[i], c[i], scratch); ps.p[i] = (unsigned *)c[i]; }
        ksum(ps, 32, out); for (int i = 0; i < 32; i++) total_bad += kpiece(out, i) != ex[i];
        sleep(1); double base = avail(); printf("initial: 32 pieces filled, bad %ld, base MemAvail %.1f Shmem %.1f\n", total_bad, base, shmem());
        double maxgrow = -1e9;
        for (int cy = 0; cy < ncy; cy++) {
            int lo = (cy * 8) % 32; double a0 = avail();
            for (int i = lo; i < lo + 8; i++) sycl::free(c[i], q);
            double a_free = avail(); PS live; int nl = 0; int li[32];
            for (int i = 0; i < 32; i++) if (i < lo || i >= lo + 8) { live.p[nl] = ps.p[i]; li[nl++] = i; }
            double tk[4]; for (int k = 0; k < 4; k++) tk[k] = ksum(live, 24, out);
            long bad = 0; for (int j = 0; j < nl; j++) bad += kpiece(out, j) != ex[li[j]];
            sleep(1); double a_k = avail();
            for (int i = lo; i < lo + 8; i++) { c[i] = spiece(); ps.p[i] = (unsigned *)c[i]; }
            double a_alloc = avail(); double tr = 0;
            for (int i = lo; i < lo + 8; i++) { id[i] = nextid++; tr += f.read(id[i], c[i]); ex[i] = cpusum((unsigned *)c[i], C / 4); bad += f.verify(id[i], c[i], scratch); }
            double ts[3]; for (int k = 0; k < 3; k++) ts[k] = ksum(ps, 32, out);
            for (int i = 0; i < 32; i++) bad += kpiece(out, i) != ex[i];
            sleep(1); double a_end = avail(); total_bad += bad; if (a_end - base < maxgrow || cy == 0) maxgrow = a_end - base; 
            printf("cycle %2d: free8 rise %6.1f | after kernel(24) %6.1f | alloc8 delta %7.1f | level vs base %7.1f | Shmem %7.1f | 1st kernel %.4f steady %.4f %.4f %.4f | full 32: %.4f %.4f %.4f | fill 512 MiB %.2f s (%.2f GB/s) | bad %ld\n",
                   cy, a_free - a0, a_k - a0, a_alloc - a_k, a_end - base, shmem(), tk[0], tk[1], tk[2], tk[3], ts[0], ts[1], ts[2], tr, 8 * C / tr / 1e9, bad);
        }
        printf("RESULT c: %d cycles, total bad %ld, lowest MemAvailable vs base %.1f MiB\n", ncy, total_bad, maxgrow);
    } else if (mode == "io") {  // (d)
        File f; f.open_(argv[2]); size_t nsp = 8;  // 8 pieces = 512 MiB
        char *sh[8], *mm[8]; char *scratch = (char *)aligned_alloc(4096, SPAN);
        for (int i = 0; i < 8; i++) { sh[i] = spiece(); mm[i] = (char *)mmap(0, C, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); madvise(mm[i], C, MADV_HUGEPAGE); mlock2(mm[i], C, MLOCK_ONFAULT); }
        for (int rep = 0; rep < 3; rep++) for (int w = 0; w < 2; w++) {
            double t = 0; long bad = 0;
            for (int i = 0; i < (int)nsp; i++) { char *d = w ? mm[i] : sh[i]; t += f.read(100 + rep * 8 + i, d); }
            for (int i = 0; i < (int)nsp; i++) bad += f.verify(100 + rep * 8 + i, w ? mm[i] : sh[i], scratch);
            printf("rep %d %-14s %zu MiB in %.3f s = %.2f GB/s, mismatching spans vs file: %ld of %zu\n", rep, w ? "mmap-anon" : "malloc_shared", nsp * C / MiB, t, nsp * C / t / 1e9, bad, nsp * 32);
        }
        PS ps; for (int i = 0; i < 8; i++) ps.p[i] = (unsigned *)sh[i]; ksum(ps, 8, out); long kb_ = 0; for (int i = 0; i < 8; i++) kb_ += kpiece(out, i) != cpusum((unsigned *)sh[i], C / 4);
        printf("RESULT d: kernel sums of the O_DIRECT-read malloc_shared pieces vs CPU: %ld mismatches of 8\n", kb_);
    } else if (mode == "cpu") {  // (f)
        File f; f.open_(argv[2]); size_t sz = GiB; char *h = (char *)sycl::malloc_shared(sz, q);
        char *m = (char *)mmap(0, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); madvise(m, sz, MADV_HUGEPAGE); mlock2(m, sz, MLOCK_ONFAULT);
        for (size_t o = 0; o < sz; o += 8 * MiB) { if (pread(f.fd, h + o, 8 * MiB, (off_t)(1 * GiB + o)) != (ssize_t)(8 * MiB) || pread(f.fd, m + o, 8 * MiB, (off_t)(1 * GiB + o)) != (ssize_t)(8 * MiB)) { perror("pread"); return 1; } }
        printf("memcmp of the two copies: %d\n", memcmp(h, m, sz));
        for (int rep = 0; rep < 5; rep++) for (int w = 0; w < 2; w++) {
            char *src = w ? m : h; double t = now(); __m256i acc = _mm256_setzero_si256();
            for (size_t i = 0; i < sz; i += 32) acc = _mm256_add_epi8(acc, _mm256_loadu_si256((const __m256i *)(src + i)));
            double tr = now() - t; volatile long long sink = _mm256_extract_epi64(acc, 0); (void)sink;
            printf("rep %d %-14s avx2 read-sum %.2f GB/s\n", rep, w ? "mmap-anon" : "malloc_shared", sz / tr / 1e9);
        }
        // engine quant_dot Q8_0, n = 4096 columns: 4352 bytes per row, rows from the model bytes
        int n = 4096; size_t rowb = (size_t)n / 32 * 34, rows = sz / rowb - 1; quant_dot_fn dot = quant_dot_for(8);
        float *x = (float *)malloc(sizeof(float) * (size_t)n); for (int i = 0; i < n; i++) x[i] = (float)((i * 37) % 101 - 50) / 50.0f;
        void *qin = malloc(quant_input_bytes(8, n)); quant_input(8, x, qin, n);
        float *r1 = (float *)malloc(rows * 4), *r2 = (float *)malloc(rows * 4);
        for (int rep = 0; rep < 5; rep++) for (int w = 0; w < 2; w++) {
            char *src = w ? m : h; float *r = w ? r2 : r1; double t = now();
            for (size_t i = 0; i < rows; i++) r[i] = dot(n, src + i * rowb, qin);
            double tr = now() - t; printf("rep %d %-14s quant_dot Q8_0 n=4096, %zu rows: %.4f s = %.2f GB/s of weights\n", rep, w ? "mmap-anon" : "malloc_shared", rows, tr, rows * rowb / tr / 1e9);
        }
        printf("quant_dot results bitwise equal: %s\n", memcmp(r1, r2, rows * 4) ? "DIFFER" : "equal");
    } else if (mode == "mixed") {  // (g)
        File f; f.open_(argv[2]); ze_context_handle_t ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
        size_t W = 2 * GiB; char *w = (char *)mmap(0, W, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); madvise(w, W, MADV_HUGEPAGE); mlock2(w, W, MLOCK_ONFAULT);
        for (size_t o = 0; o < W; o += 8 * MiB) if (pread(f.fd, w + o, 8 * MiB, (off_t)(2 * GiB + o)) != (ssize_t)(8 * MiB)) { perror("pread"); return 1; }
        st("weights region read (2 GiB)");
        ze_external_memmap_sysmem_ext_desc_t sd = {ZE_STRUCTURE_TYPE_EXTERNAL_MEMMAP_SYSMEM_EXT_DESC, nullptr, w, W};
        ze_host_mem_alloc_desc_t d = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, &sd, 0}; void *wp = nullptr;
        ze_result_t r = zeMemAllocHost(ctx, &d, W, 4096, &wp); printf("one-time import of 2 GiB weights: rc 0x%x ptr equal %d\n", (unsigned)r, wp == (void *)w); if (r || wp != w) return 1;
        st("after import");
        unsigned long long wexp[32]; for (int i = 0; i < 32; i++) wexp[i] = cpusum((unsigned *)(w + i * C), C / 4);
        PS wps; for (int i = 0; i < 32; i++) wps.p[i] = (unsigned *)(w + i * C);
        char *c[32]; int id[32]; unsigned long long ex[32]; PS ps; int nextid = 0; char *scratch = (char *)aligned_alloc(4096, SPAN); long bad = 0;
        for (int i = 0; i < 32; i++) { c[i] = spiece(); id[i] = nextid++; f.read(id[i], c[i]); ex[i] = cpusum((unsigned *)c[i], C / 4); ps.p[i] = (unsigned *)c[i]; }
        unsigned long long *out2 = sycl::malloc_host<unsigned long long>(64 * 1024, q);
        auto both = [&](int ncache, int *idx) {  // one dispatch over 32 weight chunks and ncache cache pieces
            PS cp; for (int j = 0; j < ncache; j++) cp.p[j] = ps.p[idx[j]]; double t = now();
            q.parallel_for(sycl::range<1>((size_t)(32 + ncache) * 1024), [=](sycl::id<1> i) {
                size_t cc = i[0] / 1024, rr = i[0] % 1024; const unsigned *b = (cc < 32 ? wps.p[cc] : cp.p[cc - 32]) + rr * (C / 4 / 1024);
                unsigned long long s = 0; for (size_t k = 0; k < C / 4 / 1024; k++) s += b[k]; out2[i[0]] = s; }).wait(); return now() - t; };
        int all[32]; for (int i = 0; i < 32; i++) all[i] = i;
        for (int cy = 0; cy < 6; cy++) {
            double rss0 = rss(); int lo = (cy * 8) % 32; double tk;
            if (cy > 0) {
                for (int i = lo; i < lo + 8; i++) sycl::free(c[i], q);
                int live[24], nl = 0; for (int i = 0; i < 32; i++) if (i < lo || i >= lo + 8) live[nl++] = i;
                tk = both(24, live); long b2 = 0;
                for (int i = 0; i < 32; i++) { unsigned long long s = 0; for (int rr = 0; rr < 1024; rr++) s += out2[i * 1024 + rr]; b2 += s != wexp[i]; }
                for (int j = 0; j < 24; j++) { unsigned long long s = 0; for (int rr = 0; rr < 1024; rr++) s += out2[(32 + j) * 1024 + rr]; b2 += s != ex[live[j]]; }
                bad += b2; printf("cycle %d: dispatch after releasing 8 cache pieces (weights 32 + cache 24): %.4f s, bad %ld, weights VmRSS change %.1f MiB\n", cy, tk, b2, rss() - rss0);
                for (int i = lo; i < lo + 8; i++) { c[i] = spiece(); ps.p[i] = (unsigned *)c[i]; id[i] = nextid++; f.read(id[i], c[i]); ex[i] = cpusum((unsigned *)c[i], C / 4); }
            }
            tk = both(32, all); long b2 = 0;
            for (int i = 0; i < 32; i++) { unsigned long long s = 0; for (int rr = 0; rr < 1024; rr++) s += out2[i * 1024 + rr]; b2 += s != wexp[i];
                s = 0; for (int rr = 0; rr < 1024; rr++) s += out2[(32 + i) * 1024 + rr]; b2 += s != ex[i]; }
            bad += b2; printf("cycle %d: dispatch over weights 32 + cache 32 pieces: %.4f s, bad %ld\n", cy, tk, b2);
        }
        // kernel writes into both, CPU reads
        unsigned *wu = (unsigned *)w, *cu = (unsigned *)c[3]; q.parallel_for(sycl::range<1>(1024), [=](sycl::id<1> j) { wu[j[0] * 1024 + 5] = 11u + (unsigned)j[0]; cu[j[0] * 1024 + 5] = 22u + (unsigned)j[0]; }).wait();
        long wb = 0; for (unsigned j = 0; j < 1024; j++) wb += wu[j * 1024 + 5] != 11u + j || cu[j * 1024 + 5] != 22u + j;
        printf("kernel writes to weights import and cache piece, CPU read mismatches %ld\n", wb);
        printf("RESULT g: total bad %ld; kernel-write mismatches %ld\n", bad, wb);
    }
    return 0;
}
