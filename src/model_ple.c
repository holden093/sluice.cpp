// The n-gram hash and the row reader of the qwen4exp table (src/model_ple.h). The hash follows the reference's llm_graph_input_qwen4exp_ple::set_input.
#define _GNU_SOURCE
#include "model_ple.h"
#include "arch.h"
#include <sys/stat.h>
#include "util.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void ple_hash_rows(const ple_hash_params *p, int tok, const int *prev, int64_t *out) {
    int64_t ctx[8];
    ctx[0] = tok;
    int cut = 0;
    for (int s = 1; s < p->ngram; s++) {
        const int t = prev[s - 1];
        cut = cut || t < 0 || t == p->eos;
        ctx[s] = cut ? p->eos : t;
    }
    for (int n = 2; n <= p->ngram; n++) {
        uint64_t mixed = (uint64_t)ctx[0] * p->mult[0];
        for (int j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * p->mult[j];
        for (int g = 0; g < p->heads; g++) {
            const int h = (n - 2) * p->heads + g;
            out[h] = (int64_t)(mixed % p->vocab[h] + p->off[h]);
        }
    }
}

#define ALIGN 4096

struct ple_reader {
    int fd, direct, n_threads;
    uint64_t tensor_off, n_rows, file_size;
    size_t row_bytes;
    uint8_t *bufs;          // [n_threads + 1][buf_bytes], 4 KiB aligned
    size_t buf_bytes;       // the most a read of one row spans: the row and the alignment of both ends, rounded up to a page
    int cache_rows;
    int64_t *cache_key;     // [cache_rows], -1 empty
    uint8_t *cache_data;    // [cache_rows][row_bytes]
    ple_stats st;
};

ple_reader *ple_reader_open(const char *path, uint64_t tensor_off, size_t row_bytes, uint64_t n_rows, int n_threads, int cache_rows, int direct) {
    ple_reader *r = xcalloc(1, sizeof *r);
    r->fd = -1;
    if (direct) r->fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    r->direct = r->fd >= 0;
    if (r->fd < 0) r->fd = open(path, O_RDONLY | O_CLOEXEC);
    if (r->fd < 0) die_errno("open %s", path);
    off_t end = lseek(r->fd, 0, SEEK_END);
    if (end < 0) die_errno("seek %s", path);
    r->file_size = (uint64_t)end;
    if (tensor_off + n_rows * row_bytes > r->file_size) die("%s: the n-gram table needs %llu bytes from offset %llu, the file has %llu", path, (unsigned long long)(n_rows * row_bytes), (unsigned long long)tensor_off, (unsigned long long)r->file_size);
    r->tensor_off = tensor_off;
    r->row_bytes = row_bytes;
    r->n_rows = n_rows;
    r->n_threads = n_threads < 1 ? 1 : n_threads;
    // The reader takes a row of any size from 1 byte to 1 MiB (the buffers are sized from the row, in whole pages). The loader (arch_qwen4exp.c) hands it IQ4_NL, Q8_0 or BF16 tables, whose
    // rows are whole blocks of 32 values, at most 4,096 values (2,304 bytes of IQ4_NL, 4,352 of Q8_0 in 34-byte blocks, 8,192 of BF16); any other type would be read the same way, a row at a time.
    if (row_bytes < 1 || row_bytes > ((size_t)1 << 20)) die("%s: an n-gram table row of %zu bytes is outside the 1 to 1,048,576 the reader takes", path, row_bytes);
    r->buf_bytes = (row_bytes + ALIGN - 1 + ALIGN - 1) & ~(size_t)(ALIGN - 1);
    r->bufs = aligned_alloc(ALIGN, (size_t)(r->n_threads + 1) * r->buf_bytes);
    if (!r->bufs) die("out of memory");
    r->cache_rows = cache_rows;
    if (cache_rows > 0) {
        r->cache_key = xmalloc((size_t)cache_rows * sizeof(int64_t));
        for (int i = 0; i < cache_rows; i++) r->cache_key[i] = -1;
        r->cache_data = xmalloc((size_t)cache_rows * row_bytes);
    }
    return r;
}

void ple_reader_close(ple_reader *r) {
    if (!r) return;
    close(r->fd);
    free(r->bufs);
    free(r->cache_key);
    free(r->cache_data);
    free(r);
}

int ple_reader_direct(const ple_reader *r) { return r->direct; }
ple_stats ple_reader_stats(const ple_reader *r) { return r->st; }

typedef struct {
    ple_reader *r;
    const int64_t *rows; // the distinct rows to read
    uint8_t *out;        // [n][row_bytes]
    int *status;         // per task: 0 ok, else errno + 1000 for a failed read, 1 for a short read
    size_t *got;
} read_ctx;

static void read_task(void *arg, int task, int thread) {
    read_ctx *c = arg;
    ple_reader *r = c->r;
    const uint64_t off = r->tensor_off + (uint64_t)c->rows[task] * r->row_bytes;
    const uint64_t a = off & ~(uint64_t)(ALIGN - 1);
    const size_t need = (size_t)(off + r->row_bytes - a);
    const size_t span = (need + ALIGN - 1) & ~(size_t)(ALIGN - 1);
    uint8_t *buf = r->bufs + (size_t)(thread % (r->n_threads + 1)) * r->buf_bytes;
    ssize_t got = pread(r->fd, buf, span, (off_t)a);
    if (got < 0 && errno == EINVAL && r->direct) got = -2; // the file system refuses the aligned read: reported, not retried
    c->got[task] = got > 0 ? (size_t)got : 0;
    if (got < (ssize_t)need) { c->status[task] = got < 0 ? 1000 + errno : 1; return; }
    memcpy(c->out + (size_t)task * r->row_bytes, buf + (off - a), r->row_bytes);
    c->status[task] = 0;
}

typedef struct { int64_t row; int idx; } pair;
static int cmp_pair(const void *a, const void *b) {
    const pair *x = a, *y = b;
    return x->row < y->row ? -1 : x->row > y->row ? 1 : x->idx - y->idx;
}

int ple_reader_get(ple_reader *r, pool *p, const int64_t *rows, int n, uint8_t *out, char *err, size_t errsz) {
    const double t0 = now_sec();
    const size_t rb = r->row_bytes;
    r->st.rows += (uint64_t)n;
    pair *pr = xmalloc((size_t)n * sizeof *pr);
    for (int i = 0; i < n; i++) {
        if (rows[i] < 0 || (uint64_t)rows[i] >= r->n_rows) {
            snprintf(err, errsz, "n-gram row %lld is outside the table of %llu rows", (long long)rows[i], (unsigned long long)r->n_rows);
            free(pr);
            return -1;
        }
        pr[i] = (pair){rows[i], i};
    }
    qsort(pr, (size_t)n, sizeof *pr, cmp_pair);
    // The distinct rows, each served by the cache or read.
    int nu = 0;
    int64_t *urow = xmalloc((size_t)n * sizeof(int64_t));
    int *first = xmalloc((size_t)n * sizeof(int)); // index of the first pair of each distinct row
    for (int i = 0; i < n; i++)
        if (i == 0 || pr[i].row != pr[i - 1].row) { urow[nu] = pr[i].row; first[nu++] = i; }
    r->st.unique += (uint64_t)nu;
    uint8_t *ub = xmalloc((size_t)nu * rb);
    int64_t *miss = xmalloc((size_t)nu * sizeof(int64_t));
    int *miss_u = xmalloc((size_t)nu * sizeof(int));
    int nm = 0;
    for (int u = 0; u < nu; u++) {
        const int slot = r->cache_rows > 0 ? (int)((uint64_t)urow[u] % (uint64_t)r->cache_rows) : -1;
        if (slot >= 0 && r->cache_key[slot] == urow[u]) {
            memcpy(ub + (size_t)u * rb, r->cache_data + (size_t)slot * rb, rb);
            r->st.cache_hits++;
        } else {
            miss[nm] = urow[u];
            miss_u[nm++] = u;
        }
    }
    int rc = 0;
    if (nm) {
        uint8_t *mo = xmalloc((size_t)nm * rb);
        int *status = xcalloc((size_t)nm, sizeof(int));
        size_t *got = xcalloc((size_t)nm, sizeof(size_t));
        read_ctx c = {r, miss, mo, status, got};
        pool_run(p, read_task, &c, nm);
        for (int k = 0; k < nm; k++) {
            r->st.reads++;
            const uint64_t off = r->tensor_off + (uint64_t)miss[k] * rb;
            r->st.bytes += (((off + rb - (off & ~(uint64_t)(ALIGN - 1))) + ALIGN - 1) & ~(uint64_t)(ALIGN - 1));
            if (status[k] && !rc) {
                if (status[k] >= 1000) snprintf(err, errsz, "reading n-gram row %lld: %s", (long long)miss[k], strerror(status[k] - 1000));
                else snprintf(err, errsz, "reading n-gram row %lld: short read (%zu bytes at offset %llu, the file has %llu)", (long long)miss[k], got[k], (unsigned long long)off, (unsigned long long)r->file_size);
                rc = -1;
            }
        }
        if (!rc)
            for (int k = 0; k < nm; k++) {
                memcpy(ub + (size_t)miss_u[k] * rb, mo + (size_t)k * rb, rb);
                if (r->cache_rows > 0) {
                    const int slot = (int)((uint64_t)miss[k] % (uint64_t)r->cache_rows);
                    r->cache_key[slot] = miss[k];
                    memcpy(r->cache_data + (size_t)slot * rb, mo + (size_t)k * rb, rb);
                }
            }
        free(mo); free(status); free(got);
    }
    if (!rc) {
        int u = -1;
        for (int i = 0; i < n; i++) {
            if (i == 0 || pr[i].row != pr[i - 1].row) u++;
            memcpy(out + (size_t)pr[i].idx * rb, ub + (size_t)u * rb, rb);
        }
    }
    free(pr); free(urow); free(first); free(ub); free(miss); free(miss_u);
    r->st.seconds += now_sec() - t0;
    return rc;
}

// FNV-1a 64 of the MiB at byte `at`.
static uint64_t sample_hash(int fd, uint8_t *buf, uint64_t at) {
    read_full(fd, buf, 1 << 20, at);
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < (size_t)1 << 20; i++) h = (h ^ buf[i]) * 0x100000001b3ull;
    return h;
}

int ple_table_known(const char *path, const arch_table *list, int n) {
    const int fd = open(path, O_RDONLY);
    if (fd < 0) die_errno("open %s", path);
    struct stat st;
    if (fstat(fd, &st)) die_errno("stat %s", path);
    const uint64_t size = (uint64_t)st.st_size;
    uint8_t *buf = xmalloc(1 << 20);
    int known = 0;
    for (int i = 0; i < n && !known; i++) // the samples are read only for a file of a listed size
        known = list[i].size == size && size >= 2 << 20 && sample_hash(fd, buf, 1 << 20) == list[i].head && sample_hash(fd, buf, size - (1 << 20)) == list[i].tail;
    free(buf);
    close(fd);
    return known;
}
