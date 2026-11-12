// Y0 Part 1 probe: sycl::malloc_host as the shared CPU/GPU region. Usage: y0probe <mode> <model.gguf>
// modes: alloc (items 1,3), chunks (5), io (2), release (4,7), cpu (6)
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <immintrin.h>

#ifndef MLOCK_ONFAULT
#define MLOCK_ONFAULT 1
#endif
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static long kb(const char *file, const char *key) {
    FILE *f = fopen(file, "r"); char l[256]; long v = -1; size_t n = strlen(key);
    while (f && fgets(l, sizeof l, f)) if (!strncmp(l, key, n)) { v = atol(l + n); break; }
    if (f) fclose(f); return v;
}
static void stat(const char *tag) {
    printf("%-34s VmRSS %8.1f MiB  VmLck %8.1f MiB  MemAvail %8.1f MiB\n", tag,
           kb("/proc/self/status", "VmRSS:") / 1024.0, kb("/proc/self/status", "VmLck:") / 1024.0,
           kb("/proc/meminfo", "MemAvailable:") / 1024.0);
    fflush(stdout);
}
static const size_t GiB = 1ull << 30, MiB = 1ull << 20;

int main(int argc, char **argv) {
    std::string mode = argc > 1 ? argv[1] : "alloc";
    const char *model = argc > 2 ? argv[2] : "models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf";
    sycl::queue q{sycl::gpu_selector_v};
    printf("device %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    stat("start");
    if (mode == "alloc") {
        size_t sz = 14 * GiB;
        double t = now();
        char *p = (char *)sycl::malloc_host(sz, q);
        printf("malloc_host 14 GiB: %p, %.3f s\n", (void *)p, now() - t);
        stat("after malloc_host");
        for (size_t i = 0; i < GiB; i += 4096) p[i] = 1;
        stat("after touching 1 GiB");
        int r = madvise(p, sz, MADV_HUGEPAGE);
        printf("madvise(MADV_HUGEPAGE) whole = %d errno %d\n", r, r ? errno : 0);
        r = mlock2(p + 2 * GiB, GiB, MLOCK_ONFAULT);
        printf("mlock2(ONFAULT) 1 GiB untouched = %d errno %d\n", r, r ? errno : 0);
        stat("after mlock2 onfault 1GiB");
        r = mlock2(p, sz, MLOCK_ONFAULT);
        printf("mlock2(ONFAULT) whole 14 GiB = %d errno %d\n", r, r ? errno : 0);
        stat("after mlock2 onfault whole");
        for (size_t i = GiB; i < 2 * GiB; i += 4096) p[i] = 1;
        stat("after touching another 1 GiB");
        munlock(p, sz);
        sycl::free(p, q);
        stat("after free");
    } else if (mode == "chunks") {
        size_t n = 224, c = 64 * MiB;
        char **ps = (char **)malloc(n * sizeof(char *));
        double t = now();
        for (size_t i = 0; i < n; i++) { ps[i] = (char *)sycl::malloc_host(c, q); if (!ps[i]) { printf("chunk %zu failed\n", i); n = i; break; } }
        printf("%zu x 64 MiB malloc_host: %.3f s\n", n, now() - t);
        stat("after chunks");
        for (size_t i = 0; i < 16; i++) for (size_t j = 0; j < c; j += 4096) ps[i][j] = 1;
        stat("after touching 1 GiB of chunks");
        for (size_t i = 0; i < n; i++) sycl::free(ps[i], q);
        stat("after free");
    } else if (mode == "io") {
        size_t span = 2 * MiB, nspan = 128;  // 256 MiB
        int fd = open(model, O_RDONLY | O_DIRECT); if (fd < 0) { perror("open"); return 1; }
        int fb = open(model, O_RDONLY);
        size_t fsz = lseek(fb, 0, SEEK_END);
        char *h = (char *)sycl::malloc_host(nspan * span, q);
        char *m = (char *)mmap(0, nspan * span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        madvise(m, nspan * span, MADV_HUGEPAGE);
        // spans from the tensor area (past the 8 MiB header), 4096-aligned, stride spreads over the file
        size_t stride = ((fsz - 64 * MiB) / nspan) & ~(size_t)4095;
        for (int rep = 0; rep < 3; rep++) {
            for (int which = 0; which < 2; which++) {
                char *dst = which ? m : h;
                double t = now();
                for (size_t i = 0; i < nspan; i++) {
                    ssize_t r = pread(fd, dst + i * span, span, (off_t)(32 * MiB + i * stride));
                    if (r != (ssize_t)span) { printf("pread short %zd errno %d\n", r, errno); return 1; }
                }
                double dt = now() - t;
                printf("rep %d %-12s %zu MiB in %.3f s = %.2f GB/s\n", rep, which ? "mmap-anon" : "malloc_host", nspan * span / MiB, dt, nspan * span / dt / 1e9);
            }
        }
        printf("malloc_host == mmap contents: %s\n", memcmp(h, m, nspan * span) ? "DIFFER" : "equal");
        char *buf = (char *)aligned_alloc(4096, span); int bad = 0;
        for (size_t i = 0; i < nspan; i += 9) { pread(fb, buf, span, (off_t)(32 * MiB + i * stride)); bad += memcmp(buf, h + i * span, span) != 0; }
        printf("buffered-read spot check (every 9th span) mismatches: %d\n", bad);
        // misaligned offset into O_DIRECT (file offset + dest)
        ssize_t r = pread(fd, h + 1, span, (off_t)(32 * MiB)); printf("O_DIRECT misaligned dest -> %zd errno %d\n", r, r < 0 ? errno : 0);
        r = pread(fd, h, span, (off_t)(32 * MiB + 512)); printf("O_DIRECT misaligned file offset -> %zd errno %d\n", r, r < 0 ? errno : 0);
        sycl::free(h, q);
    } else if (mode == "release") {
        size_t sz = 14 * GiB, slot = 4 * MiB, nslot = 64;
        char *p = (char *)sycl::malloc_host(sz, q);
        stat("after malloc_host 14 GiB");
        int r = madvise(p, sz, MADV_HUGEPAGE); printf("hugepage %d\n", r);
        r = mlock2(p, sz, MLOCK_ONFAULT); printf("mlock2 onfault %d errno %d\n", r, r ? errno : 0);
        size_t n = slot * nslot;  // 256 MiB
        unsigned *u = (unsigned *)p;
        for (size_t i = 0; i < n / 4; i++) u[i] = (unsigned)(i % 251) + 1;  // CPU writes (item 7)
        stat("after CPU fill 256 MiB");
        unsigned long long *out = sycl::malloc_host<unsigned long long>(nslot, q);
        auto run = [&](const char *tag) {
            double t = now();
            try {
                q.parallel_for(sycl::range<1>(nslot), [=](sycl::id<1> i) {
                    unsigned long long s = 0; const unsigned *b = u + i[0] * (slot / 4);
                    for (size_t k = 0; k < slot / 4; k++) s += b[k];
                    out[i[0]] = s;
                }).wait();
            } catch (sycl::exception &e) { printf("%s: kernel EXCEPTION %s\n", tag, e.what()); exit(2); }
            printf("%s: kernel %.4f s\n", tag, now() - t);
        };
        run("warmup"); run("before release");
        int bad = 0;
        for (size_t s = 0; s < nslot; s++) { unsigned long long e = 0; for (size_t k = 0; k < slot / 4; k++) e += u[s * (slot / 4) + k]; bad += e != out[s]; }
        printf("item7 kernel-read of CPU data: mismatches %d of %zu\n", bad, nslot);
        // kernel writes, CPU reads
        q.parallel_for(sycl::range<1>(n / 4), [=](sycl::id<1> i) { u[i] = (unsigned)i[0] * 3u; }).wait();
        bad = 0; for (size_t i = 0; i < n / 4; i += 997) bad += u[i] != (unsigned)i * 3u;
        printf("item7 CPU-read of kernel data: mismatches %d\n", bad);
        for (size_t i = 0; i < n / 4; i++) u[i] = (unsigned)(i % 251) + 1;
        run("before release (refilled)");
        stat("before release");
        double t = now(); int rc = 0, rc2 = 0;
        for (size_t s = 0; s < nslot; s += 2) {  // release every other slot
            rc |= munlock(p + s * slot, slot);
            rc2 |= madvise(p + s * slot, slot, MADV_DONTNEED);
            mlock2(p + s * slot, slot, MLOCK_ONFAULT);
        }
        printf("release 32 slots (4 MiB each): munlock|=%d madvise|=%d errno %d, %.4f s\n", rc, rc2, rc2 ? errno : 0, now() - t);
        stat("after release (32 x 4 MiB = 128 MiB)");
        int nz = 0; for (size_t s = 0; s < nslot; s += 2) for (size_t k = 0; k < slot / 4; k += 1) nz += u[s * (slot / 4) + k] != 0;
        printf("released slots nonzero words: %d\n", nz);
        stat("after reading released slots");
        run("first kernel after release"); run("second kernel after release");
        bad = 0;
        for (size_t s = 0; s < nslot; s++) { unsigned long long e = 0; for (size_t k = 0; k < slot / 4; k++) e += u[s * (slot / 4) + k]; bad += e != out[s]; }
        printf("kernel sums vs CPU after release: mismatches %d\n", bad);
        // kernel writes into released range, CPU reads
        q.parallel_for(sycl::range<1>(slot / 4), [=](sycl::id<1> i) { u[i] = 7u + (unsigned)i[0]; }).wait();
        bad = 0; for (size_t k = 0; k < slot / 4; k++) bad += u[k] != 7u + (unsigned)k;
        printf("kernel write into released slot, CPU read mismatches: %d\n", bad);
        // repeated release/refill cycles with kernel between: stall check
        for (int c = 0; c < 3; c++) {
            for (size_t s = 0; s < nslot; s += 2) { munlock(p + s * slot, slot); madvise(p + s * slot, slot, MADV_DONTNEED); }
            for (size_t i = 0; i < n / 4; i++) u[i] = (unsigned)(i % 251) + 1;
            char tag[40]; snprintf(tag, sizeof tag, "cycle %d kernel after release+refill", c); run(tag);
        }
        sycl::free(out, q); sycl::free(p, q);
    } else if (mode == "cpu") {
        size_t sz = 1 * GiB;
        char *h = (char *)sycl::malloc_host(sz, q);
        char *m = (char *)mmap(0, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        madvise(m, sz, MADV_HUGEPAGE); mlock2(m, sz, MLOCK_ONFAULT);
        int fd = open(model, O_RDONLY | O_DIRECT);
        for (size_t o = 0; o < sz; o += 8 * MiB) { pread(fd, h + o, 8 * MiB, (off_t)(64 * MiB + o)); pread(fd, m + o, 8 * MiB, (off_t)(64 * MiB + o)); }
        char *d = (char *)aligned_alloc(4096, sz);
        for (int rep = 0; rep < 5; rep++) for (int w = 0; w < 2; w++) {
            char *src = w ? m : h;
            double t = now(); memcpy(d, src, sz); double tc = now() - t;
            t = now(); __m256i acc = _mm256_setzero_si256();
            for (size_t i = 0; i < sz; i += 32) acc = _mm256_add_epi8(acc, _mm256_loadu_si256((const __m256i *)(src + i)));
            double tr = now() - t; volatile long long sink = _mm256_extract_epi64(acc, 0); (void)sink;
            printf("rep %d %-12s memcpy %.2f GB/s  avx2 read-sum %.2f GB/s\n", rep, w ? "mmap" : "malloc_host", sz / tc / 1e9, sz / tr / 1e9);
        }
    }
    return 0;
}
