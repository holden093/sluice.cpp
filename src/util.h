#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

_Noreturn void die(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
_Noreturn void die_errno(const char *fmt, ...) __attribute__((format(printf, 1, 2)));

void *xmalloc(size_t n);
void *xcalloc(size_t n, size_t sz);
char *xstrdup(const char *s);

// 64-byte aligned allocation for SIMD and cache-line separation.
void *xaligned(size_t n);

// Anonymous mapping that holds its pages in RAM as they are touched.
// Transparent huge pages (MADV_HUGEPAGE) are off by default; SLUICE_TEST_HUGE_MAP=1 enables them.
void *map_locked(size_t n);
// map_locked with the choice of asking for transparent huge pages (MADV_HUGEPAGE) or not.
void *map_locked_opt(size_t n, int huge);

// map_locked memory the SYCL backend can also use (huge pages off by default; SLUICE_TEST_HUGE_MAP=1 enables them):
// with SLUICE_SYCL and a device it is imported once into Level Zero (same address) and never released while mapped;
// else exactly map_locked. unmap_shared undoes it.
void *map_shared(size_t n);
void unmap_shared(void *p, size_t n);

void read_full(int fd, void *buf, size_t n, uint64_t off);
// Advisory page-cache drop (POSIX_FADV_DONTNEED; disabled by SLUICE_TEST_NO_FADVISE=1).
void fd_drop_cache(int fd, uint64_t off, size_t len);
// Reads n bytes in chunks of at most 64 MiB and drops page cache for chunks >= 1 MiB.
void read_full_dontneed(int fd, void *buf, size_t n, uint64_t off);
double now_sec(void);
int load_timing_on(void);
uint32_t crc32c(const void *data, size_t n);
