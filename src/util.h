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
void *map_locked(size_t n);
// map_locked with the choice of asking for transparent huge pages (MADV_HUGEPAGE) or not.
void *map_locked_opt(size_t n, int huge);

// map_locked memory the SYCL backend can also use: with SLUICE_SYCL and a device it is imported once into
// Level Zero (same address) and never released while mapped; else exactly map_locked. unmap_shared undoes it.
void *map_shared(size_t n);
void unmap_shared(void *p, size_t n);

void read_full(int fd, void *buf, size_t n, uint64_t off);
double now_sec(void);
int load_timing_on(void);
uint32_t crc32c(const void *data, size_t n);
