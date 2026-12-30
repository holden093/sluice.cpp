#define _GNU_SOURCE
#include "util.h"

#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <stdarg.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

void die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("error: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

void die_errno(const char *fmt, ...) {
    int e = errno;
    va_list ap;
    va_start(ap, fmt);
    fputs("error: ", stderr);
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, ": %s\n", strerror(e));
    va_end(ap);
    exit(1);
}

void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory allocating %zu bytes", n);
    return p;
}

void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) die("out of memory allocating %zu bytes", n * sz);
    return p;
}

char *xstrdup(const char *s) {
    char *p = strdup(s);
    if (!p) die("out of memory");
    return p;
}

void *xaligned(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 64)) die("out of memory allocating %zu bytes", n);
    return p;
}

void *map_locked_opt(size_t n, int huge) {
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) die_errno("mmap %zu bytes", n);
    if (huge) madvise(p, n, MADV_HUGEPAGE);
#ifndef SLUICE_NO_MLOCK // -DSLUICE_SANITIZE only: ASan makes munlock a no-op, so a locked range could not be dropped (docs/dev/testing.md)
    if (mlock2(p, n, MLOCK_ONFAULT)) {
        // Inference still works unlocked. It can only get slower under memory pressure.
        fprintf(stderr, "warning: mlock2 failed (%s), memory can be swapped\n", strerror(errno));
    }
#endif
    return p;
}

#ifdef SLUICE_SYCL
#include "sycl/sycl_mem.h"
#endif

// Whether map_locked() asks for transparent huge pages (MADV_HUGEPAGE): no by default.
// Huge-page faults stall in direct compaction and fall back under memory pressure.
// SLUICE_TEST_HUGE_MAP=1 re-enables them (read once).
static int huge_map_default(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("SLUICE_TEST_HUGE_MAP");
        on = (e && *e && atoi(e) != 0) ? 1 : 0;
    }
    return on;
}

void *map_locked(size_t n) { return map_locked_opt(n, huge_map_default()); }

void *map_shared(size_t n) {
    void *p = map_locked(n);
#ifdef SLUICE_SYCL
    if (sy_available() && !sy_import_region(p, n)) die("SYCL import of %zu bytes failed: %s", n, sy_error());
#endif
    return p;
}

void unmap_shared(void *p, size_t n) {
#ifdef SLUICE_SYCL
    if (sy_unmap_region(p, n)) return;
#endif
    munmap(p, n);
}

void read_full(int fd, void *buf, size_t n, uint64_t off) {
    char *p = buf;
    while (n) {
        ssize_t r = pread(fd, p, n, (off_t)off);
        if (r < 0) {
            if (errno == EINTR) continue;
            die_errno("pread at offset %llu", (unsigned long long)off);
        }
        if (r == 0) die("unexpected end of file at offset %llu", (unsigned long long)off);
        p += r;
        off += (uint64_t)r;
        n -= (size_t)r;
    }
}

static int fadvise_disabled(void) {
    static int off = -1;
    if (off < 0) {
        const char *e = getenv("SLUICE_TEST_NO_FADVISE");
        off = (e && *e && atoi(e) != 0) ? 1 : 0;
    }
    return off;
}

void fd_drop_cache(int fd, uint64_t off, size_t len) {
    if (fd < 0 || fadvise_disabled()) return;
    (void)posix_fadvise(fd, (off_t)off, (off_t)len, POSIX_FADV_DONTNEED);
}

void read_full_dontneed(int fd, void *buf, size_t n, uint64_t off) {
    const size_t CHUNK = (size_t)64 << 20;
    char *p = buf;
    while (n) {
        const size_t take = n < CHUNK ? n : CHUNK;
        read_full(fd, p, take, off);
        if (take >= ((size_t)1 << 20)) {
            const uint64_t base = off & ~(uint64_t)4095;
            const uint64_t end = (off + take + 4095u) & ~(uint64_t)4095;
            fd_drop_cache(fd, base, (size_t)(end - base));
        }
        p += take;
        off += take;
        n -= take;
    }
}

double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int load_timing_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("SLUICE_LOAD_TIMING");
        on = (v && *v && atoi(v) != 0) ? 1 : 0;
    }
    return on;
}

uint32_t crc32c(const void *data, size_t n) {
    const unsigned char *p = data;
    uint64_t c = 0xFFFFFFFFu;
    for (; n >= 8; n -= 8, p += 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        c = _mm_crc32_u64(c, v);
    }
    for (; n; n--, p++) c = _mm_crc32_u8((uint32_t)c, *p);
    return (uint32_t)c ^ 0xFFFFFFFFu;
}
