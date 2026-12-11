#define _GNU_SOURCE
#include "support.h"

#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <limits.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static sigjmp_buf jump;
static volatile int active;

int fz_call(void (*fn)(void *), void *arg) {
    if (sigsetjmp(jump, 0)) {
        active = 0;
        return 1;
    }
    active = 1;
    fn(arg);
    active = 0;
    return 0;
}

void __real_exit(int code) __attribute__((noreturn));
void __wrap_exit(int code) __attribute__((noreturn));
void __wrap_exit(int code) {
    if (active) siglongjmp(jump, 1);
    __real_exit(code);
}

int fz_memfd(const uint8_t *data, size_t size, char *path, size_t cap) {
    int fd = memfd_create("fuzz", MFD_CLOEXEC);
    if (fd < 0) return -1;
    for (size_t off = 0; off < size;) {
        ssize_t w = write(fd, data + off, size - off);
        if (w <= 0) {
            close(fd);
            return -1;
        }
        off += (size_t)w;
    }
    snprintf(path, cap, "/proc/self/fd/%d", fd);
    return fd;
}

char *fz_exact(const uint8_t *data, size_t size) {
    char *p = malloc(size ? size : 1);
    if (!p) abort();
    if (size) memcpy(p, data, size);
    return p;
}

char *fz_copy(const uint8_t *data, size_t size) {
    char *p = malloc(size + 1);
    if (!p) abort();
    if (size) memcpy(p, data, size);
    p[size] = 0;
    return p;
}

int fz_utf8_valid(const uint8_t *s, size_t n) {
    for (size_t i = 0; i < n;) {
        const uint8_t c = s[i];
        size_t k;
        uint32_t cp;
        if (c < 0x80) { i++; continue; }
        if (c >= 0xC2 && c <= 0xDF) { k = 2; cp = c & 0x1Fu; }
        else if (c >= 0xE0 && c <= 0xEF) { k = 3; cp = c & 0x0Fu; }
        else if (c >= 0xF0 && c <= 0xF4) { k = 4; cp = c & 0x07u; }
        else return 0;
        if (n - i < k) return 0;
        for (size_t j = 1; j < k; j++) {
            if ((s[i + j] & 0xC0) != 0x80) return 0;
            cp = (cp << 6) | (s[i + j] & 0x3Fu);
        }
        if ((k == 3 && cp < 0x800) || (k == 4 && cp < 0x10000) || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return 0;
        i += k;
    }
    return 1;
}

_Noreturn void fz_fail(const char *what) {
    fprintf(stderr, "fuzz check failed: %s\n", what);
    abort();
}

#define MAX_REACH 48
static struct { const char *name; unsigned long n, min; } reach[MAX_REACH];
static int n_reach, reach_armed;

static unsigned long n_inputs;

void fz_input(void) { n_inputs++; }

// the count that a stage needs: its share of the inputs (parts per ten thousand), rounded down, and never less than one
static unsigned long needed(unsigned long per_10000) {
    const unsigned long n = n_inputs * per_10000 / 10000;
    return n ? n : 1;
}

static void reach_check(void) {
    if (getenv("SLUICE_FUZZ_REACH_REPORT"))
        for (int i = 0; i < n_reach; i++)
            fprintf(stderr, "reach report: %s %lu %lu %lu\n", reach[i].name, reach[i].n, n_inputs, n_inputs ? reach[i].n * 10000 / n_inputs : 0);
    if (!getenv("SLUICE_FUZZ_REACH_CHECK")) return;
    int bad = 0;
    for (int i = 0; i < n_reach; i++)
        if (reach[i].n < needed(reach[i].min)) {
            fprintf(stderr, "reach check: the stage '%s' was reached %lu times in %lu inputs, at least %lu (%lu in ten thousand of the inputs) wanted: the harness stops too early\n",
                    reach[i].name, reach[i].n, n_inputs, needed(reach[i].min), reach[i].min);
            bad = 1;
        }
    if (bad) _exit(3);
}

void fz_expect(const char *stage, unsigned long per_10000) {
    if (n_reach == MAX_REACH) abort();
    if (!reach_armed) {
        atexit(reach_check);
        reach_armed = 1;
    }
    reach[n_reach].name = stage;
    reach[n_reach].min = per_10000;
    n_reach++;
}

void fz_reach(const char *stage) {
    for (int i = 0; i < n_reach; i++)
        if (!strcmp(reach[i].name, stage)) {
            reach[i].n++;
            return;
        }
}

const char *fz_work_dir(void) {
    static char dir[PATH_MAX];
    if (dir[0]) return dir;
    const char *want = getenv("SLUICE_FUZZ_WORK");
    char rel[PATH_MAX];
    snprintf(rel, sizeof rel, "%s", want && *want ? want : "fuzz-work");
    mkdir(rel, 0700);
    if (!realpath(rel, dir)) {
        fprintf(stderr, "cannot make the work directory %s\n", rel);
        abort();
    }
    return dir;
}

void fz_remove_tree(const char *path) {
    struct stat st;
    if (lstat(path, &st)) return;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        struct dirent *e;
        while (d && (e = readdir(d))) {
            if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
            char sub[PATH_MAX];
            snprintf(sub, sizeof sub, "%s/%s", path, e->d_name);
            fz_remove_tree(sub);
        }
        if (d) closedir(d);
        rmdir(path);
    } else {
        unlink(path);
    }
}
