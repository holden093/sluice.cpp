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

void read_full(int fd, void *buf, size_t n, uint64_t off);
double now_sec(void);
uint32_t crc32c(const void *data, size_t n);
