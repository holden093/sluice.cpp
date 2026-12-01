// Phase 10 Step 3a: read-rate probe. Reads the model's real routed-expert spans, laid out as
// `load_task` in src/expert_cache.c reads them (one aligned O_DIRECT span per expert and part,
// a layer at a time, all of a layer's reads done before the next layer starts), with three
// methods: the engine's thread pool, plain pthreads, and raw io_uring. It reports GB/s per
// method and queue depth, so the ring's gain over the current pattern can be decided.
// The engine does not link this. See docs/history/2026-11-gpu/results.md, Phase 10 Step 3a.
//
//   io_probe MODEL [--reps N] [--gib G] [--check]
//
// --check: no timing. Layer 0 and the last layer, with pool 8, threads 8 and uring 8: every 97th
// read is compared with a buffered read of the part located again from the tensor table.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "arch.h"
#include "gguf.h"
#include "pool.h"
#include "util.h"

#define ALIGN 4096ull
#define TOKENS 2048
#define TARGET_TOK_S 400.0
#define PARTS 3
#define CHECK_STRIDE 97
#define N_DEPTH 7
#define N_SETTING (1 + 2 * N_DEPTH)

static const int depths[N_DEPTH] = {1, 2, 4, 8, 16, 32, 64};

typedef struct {
    uint64_t base;   // aligned file offset of the span
    uint64_t off;    // file offset the probe reads from
    uint64_t len;    // span bytes
    uint64_t bufoff; // offset in the buffer
} rd;

typedef struct {
    int n_layer, n_expert;
    int n_reads;   // per layer
    const arch_desc *d; // the model's architecture (tensor names)
    rd **reads;    // [layer][n_reads]
    uint64_t *sum; // span bytes per layer
    uint64_t *raw; // raw bytes per expert per layer
} plan;

static uint64_t align_up(uint64_t x) { return (x + ALIGN - 1) & ~(ALIGN - 1); }

static plan build_plan(const gguf *g) {
    plan p;
    // The architecture descriptor reads the keys (block count, MTP blocks, experts per layer) and names the expert tensors, as model_load does.
    char arch_err[256];
    const arch_desc *d = arch_from_gguf(g, arch_err, sizeof arch_err);
    if (!d) die("%s", arch_err);
    arch_params ap;
    d->read_params(d, g, &ap);
    p.d = d;
    p.n_layer = (int)(ap.n_block - ap.n_mtp);
    p.n_expert = ap.n_expert;
    p.n_reads = p.n_expert * PARTS;
    p.reads = xcalloc((size_t)p.n_layer, sizeof *p.reads);
    p.sum = xcalloc((size_t)p.n_layer, sizeof *p.sum);
    p.raw = xcalloc((size_t)p.n_layer, sizeof *p.raw);
    static const arch_tensor parts[PARTS] = {ARCH_T_GATE_EXPS, ARCH_T_UP_EXPS, ARCH_T_DOWN_EXPS};
    for (int il = 0; il < p.n_layer; il++) {
        uint64_t part_off[PARTS], part_bytes[PARTS];
        for (int k = 0; k < PARTS; k++) {
            char name[96];
            arch_tensor_name(d, name, sizeof name, il, parts[k]);
            const gguf_tensor *t = gguf_find_tensor(g, name);
            if (!t) die("tensor %s not found", name);
            part_off[k] = t->offset;
            part_bytes[k] = t->size / (uint64_t)p.n_expert;
            p.raw[il] += part_bytes[k];
        }
        p.reads[il] = xmalloc((size_t)p.n_reads * sizeof(rd));
        uint64_t pos = 0;
        for (int task = 0; task < p.n_reads; task++) {
            int e = task / PARTS, k = task % PARTS;
            uint64_t off = part_off[k] + (uint64_t)e * part_bytes[k];
            uint64_t base = off & ~(ALIGN - 1);
            uint64_t span = align_up(off + part_bytes[k]) - base;
            p.reads[il][task] = (rd){.base = base, .off = base, .len = span, .bufoff = pos};
            pos += span;
        }
        p.sum[il] = pos;
    }
    return p;
}

//
// Methods
//

typedef struct {
    int fd;
    char *buf;
    const rd *r;
    int n;
    uint64_t done; // bytes returned, atomic
} layer_ctx;

static void do_read(layer_ctx *c, int i) {
    const rd *r = &c->r[i];
    read_full(c->fd, c->buf + r->bufoff, r->len, r->off);
    __atomic_fetch_add(&c->done, r->len, __ATOMIC_RELAXED);
}

static void pool_task(void *ctx, int task, int thread) {
    (void)thread;
    do_read(ctx, task);
}

static uint64_t run_pool(pool *p, int fd, char *buf, const plan *pl, int il) {
    layer_ctx c = {.fd = fd, .buf = buf, .r = pl->reads[il], .n = pl->n_reads};
    pool_run(p, pool_task, &c, c.n);
    return c.done;
}

typedef struct {
    int fd;
    char *buf;
    const plan *pl;
    const int *layers;
    int n_layers;
    int *counters; // per layer claim counter
    uint64_t *done;
    pthread_barrier_t *all, *layer;
} th_ctx;

static void *thread_main(void *arg) {
    th_ctx *t = arg;
    pthread_barrier_wait(t->all);
    for (int li = 0; li < t->n_layers; li++) {
        layer_ctx c = {.fd = t->fd, .buf = t->buf, .r = t->pl->reads[t->layers[li]], .n = t->pl->n_reads};
        for (;;) {
            int i = __atomic_fetch_add(&t->counters[li], 1, __ATOMIC_RELAXED);
            if (i >= c.n) break;
            read_full(c.fd, c.buf + c.r[i].bufoff, c.r[i].len, c.r[i].off);
            __atomic_fetch_add(t->done, c.r[i].len, __ATOMIC_RELAXED);
        }
        pthread_barrier_wait(t->layer);
    }
    pthread_barrier_wait(t->all);
    return NULL;
}

// Runs the layers with D pthreads on CPUs 0-7. Returns bytes; *secs is the timed span.
static uint64_t run_threads(int D, int fd, char *buf, const plan *pl, const int *layers, int n_layers, double *secs) {
    pthread_barrier_t all, layer;
    pthread_barrier_init(&all, NULL, (unsigned)D + 1);
    pthread_barrier_init(&layer, NULL, (unsigned)D);
    uint64_t done = 0;
    int *counters = xcalloc((size_t)n_layers, sizeof(int));
    th_ctx t = {fd, buf, pl, layers, n_layers, counters, &done, &all, &layer};
    pthread_t *th = xmalloc((size_t)D * sizeof *th);
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < 8; i++) CPU_SET(i, &set);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    if (pthread_attr_setaffinity_np(&attr, sizeof set, &set)) die("pthread_attr_setaffinity_np failed");
    for (int i = 0; i < D; i++)
        if (pthread_create(&th[i], &attr, thread_main, &t)) die("pthread_create failed");
    pthread_barrier_wait(&all);
    double t0 = now_sec();
    pthread_barrier_wait(&all);
    *secs = now_sec() - t0;
    for (int i = 0; i < D; i++) pthread_join(th[i], NULL);
    pthread_attr_destroy(&attr);
    pthread_barrier_destroy(&all);
    pthread_barrier_destroy(&layer);
    free(th);
    free(counters);
    return done;
}

typedef struct {
    int fd;
    unsigned *sq_head, *sq_tail, *sq_mask, *sq_array;
    unsigned *cq_head, *cq_tail, *cq_mask;
    struct io_uring_sqe *sqes;
    struct io_uring_cqe *cqes;
    void *sq_map, *cq_map;
    size_t sq_size, cq_size, sqes_size;
} ring;

static int sys_setup(unsigned entries, struct io_uring_params *p) { return (int)syscall(__NR_io_uring_setup, entries, p); }

static int sys_enter(int fd, unsigned to_submit, unsigned min_complete) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, IORING_ENTER_GETEVENTS, NULL, 0);
}

static void ring_open(ring *r, unsigned entries) {
    struct io_uring_params p;
    memset(&p, 0, sizeof p);
    int fd = sys_setup(entries, &p);
    if (fd < 0) {
        if (errno == EPERM || errno == ENOSYS)
            die("io_uring_setup: %s. Stop: changing kernel.io_uring_disabled needs the user", strerror(errno));
        die_errno("io_uring_setup");
    }
    r->fd = fd;
    r->sq_size = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    r->cq_size = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    int single = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
    if (single && r->cq_size > r->sq_size) r->sq_size = r->cq_size;
    r->sq_map = mmap(NULL, r->sq_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    if (r->sq_map == MAP_FAILED) die_errno("mmap sq ring");
    if (single) {
        r->cq_map = r->sq_map;
    } else {
        r->cq_map = mmap(NULL, r->cq_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
        if (r->cq_map == MAP_FAILED) die_errno("mmap cq ring");
    }
    r->sqes_size = p.sq_entries * sizeof(struct io_uring_sqe);
    r->sqes = mmap(NULL, r->sqes_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if ((void *)r->sqes == MAP_FAILED) die_errno("mmap sqes");
    char *sq = r->sq_map, *cq = r->cq_map;
    r->sq_head = (unsigned *)(sq + p.sq_off.head);
    r->sq_tail = (unsigned *)(sq + p.sq_off.tail);
    r->sq_mask = (unsigned *)(sq + p.sq_off.ring_mask);
    r->sq_array = (unsigned *)(sq + p.sq_off.array);
    r->cq_head = (unsigned *)(cq + p.cq_off.head);
    r->cq_tail = (unsigned *)(cq + p.cq_off.tail);
    r->cq_mask = (unsigned *)(cq + p.cq_off.ring_mask);
    r->cqes = (struct io_uring_cqe *)(cq + p.cq_off.cqes);
}

static void ring_close(ring *r) {
    munmap(r->sqes, r->sqes_size);
    if (r->cq_map != r->sq_map) munmap(r->cq_map, r->cq_size);
    munmap(r->sq_map, r->sq_size);
    close(r->fd);
}

// One layer with at most D reads in flight, refilled on each completion, drained at the end.
static uint64_t run_uring_layer(ring *rg, int D, int fd, char *buf, const plan *pl, int il) {
    const rd *r = pl->reads[il];
    int n = pl->n_reads, next = 0, inflight = 0, done = 0;
    unsigned to_submit = 0;
    uint64_t bytes = 0;
    while (done < n) {
        unsigned tail = *rg->sq_tail;
        while (inflight < D && next < n) {
            unsigned idx = tail & *rg->sq_mask;
            struct io_uring_sqe *s = &rg->sqes[idx];
            memset(s, 0, sizeof *s);
            s->opcode = IORING_OP_READ;
            s->fd = fd;
            s->off = r[next].off;
            s->addr = (uint64_t)(uintptr_t)(buf + r[next].bufoff);
            s->len = (uint32_t)r[next].len;
            s->user_data = (uint64_t)next;
            rg->sq_array[idx] = idx;
            tail++;
            next++;
            inflight++;
            to_submit++;
        }
        __atomic_store_n(rg->sq_tail, tail, __ATOMIC_RELEASE);
        int ret = sys_enter(rg->fd, to_submit, 1);
        if (ret < 0) {
            if (errno == EINTR) continue;
            die_errno("io_uring_enter");
        }
        to_submit -= (unsigned)ret;
        unsigned head = *rg->cq_head;
        while (head != __atomic_load_n(rg->cq_tail, __ATOMIC_ACQUIRE)) {
            struct io_uring_cqe *c = &rg->cqes[head & *rg->cq_mask];
            int i = (int)c->user_data;
            if (c->res < 0)
                die("io_uring read at offset %llu failed: %s", (unsigned long long)r[i].off, strerror(-c->res));
            if ((uint64_t)c->res != r[i].len)
                die("io_uring read at offset %llu returned %d of %llu bytes", (unsigned long long)r[i].off, c->res,
                    (unsigned long long)r[i].len);
            bytes += r[i].len;
            head++;
            inflight--;
            done++;
        }
        __atomic_store_n(rg->cq_head, head, __ATOMIC_RELEASE);
    }
    return bytes;
}

typedef struct {
    int D, fd;
    char *buf;
    const plan *pl;
    const int *layers;
    int n_layers;
    uint64_t bytes;
    double secs;
} ur_arg;

// io_uring keeps its worker context per thread, so every measurement opens, uses and closes
// its ring on a thread of its own (on CPUs 0-7), independent of the rings opened before it.
static void *uring_main(void *p) {
    ur_arg *a = p;
    ring rg;
    ring_open(&rg, (unsigned)a->D);
    double t0 = now_sec();
    for (int i = 0; i < a->n_layers; i++) a->bytes += run_uring_layer(&rg, a->D, a->fd, a->buf, a->pl, a->layers[i]);
    a->secs = now_sec() - t0;
    ring_close(&rg);
    return NULL;
}

static uint64_t run_uring(int D, int fd, char *buf, const plan *pl, const int *layers, int n_layers, double *secs) {
    ur_arg a = {.D = D, .fd = fd, .buf = buf, .pl = pl, .layers = layers, .n_layers = n_layers};
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < 8; i++) CPU_SET(i, &set);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    if (pthread_attr_setaffinity_np(&attr, sizeof set, &set)) die("pthread_attr_setaffinity_np failed");
    pthread_t th;
    if (pthread_create(&th, &attr, uring_main, &a)) die("pthread_create failed");
    pthread_join(th, NULL);
    pthread_attr_destroy(&attr);
    *secs = a.secs;
    return a.bytes;
}

// method: 0 pool, 1 threads, 2 uring. Fills secs and returns bytes returned.
static uint64_t measure(int method, int D, int fd, char *buf, const plan *pl, const int *layers, int n_layers, double *secs) {
    uint64_t bytes = 0;
    if (method == 1) return run_threads(D, fd, buf, pl, layers, n_layers, secs);
    if (method == 2) return run_uring(D, fd, buf, pl, layers, n_layers, secs);
    pool *p = pool_create(D);
    double t0 = now_sec();
    for (int i = 0; i < n_layers; i++) bytes += run_pool(p, fd, buf, pl, layers[i]);
    *secs = now_sec() - t0;
    pool_destroy(p);
    return bytes;
}

static const char *method_name(int m) { return m == 0 ? "pool" : m == 1 ? "threads" : "uring"; }

// Setting s: 0 is pool 8, then threads 1..64, then uring 1..64.
static void setting(int s, int *method, int *D) {
    if (s == 0) {
        *method = 0;
        *D = 8;
    } else {
        *method = 1 + (s - 1) / N_DEPTH;
        *D = depths[(s - 1) % N_DEPTH];
    }
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

//
// Check
//

static int check(const gguf *g, int fd, int fd2, char *buf, const plan *pl, size_t bufsize) {
    static const arch_tensor parts[PARTS] = {ARCH_T_GATE_EXPS, ARCH_T_UP_EXPS, ARCH_T_DOWN_EXPS};
    char name[96];
    arch_tensor_name(pl->d, name, sizeof name, 0, parts[0]);
    const gguf_tensor *t0 = gguf_find_tensor(g, name);
    if (!t0) die("tensor %s not found", name);
    if (pl->reads[0][0].base != (t0->offset & ~(ALIGN - 1))) {
        printf("check FAIL: layer 0 read 0 base %llu, expected %llu\n", (unsigned long long)pl->reads[0][0].base,
               (unsigned long long)(t0->offset & ~(ALIGN - 1)));
        return 1;
    }
    int layers[2] = {0, pl->n_layer - 1};
    for (int li = 0; li < 2; li++) {
        int il = layers[li];
        uint64_t want = pl->sum[il];
        for (int method = 0; method < 3; method++) {
            memset(buf, 0xA5, bufsize);
            double secs;
            uint64_t got = measure(method, 8, fd, buf, pl, &il, 1, &secs);
            if (got != want) {
                printf("check FAIL: layer %d %s 8 returned %llu bytes, requested %llu\n", il, method_name(method),
                       (unsigned long long)got, (unsigned long long)want);
                return 1;
            }
            for (int i = 0; i < pl->n_reads; i += CHECK_STRIDE) {
                const rd *r = &pl->reads[il][i];
                int e = i / PARTS, k = i % PARTS;
                arch_tensor_name(pl->d, name, sizeof name, il, parts[k]);
                const gguf_tensor *t = gguf_find_tensor(g, name);
                if (!t) die("tensor %s not found", name);
                uint64_t part_bytes = t->size / (uint64_t)pl->n_expert;
                uint64_t off = t->offset + (uint64_t)e * part_bytes;
                if ((off % ALIGN) + part_bytes > r->len) {
                    printf("check FAIL: layer %d %s 8 read %d: part (offset %llu, %llu bytes) does not fit its %llu-byte span\n", il,
                           method_name(method), i, (unsigned long long)off, (unsigned long long)part_bytes,
                           (unsigned long long)r->len);
                    return 1;
                }
                char *ref = xmalloc((size_t)part_bytes);
                read_full(fd2, ref, (size_t)part_bytes, off);
                if (memcmp(ref, buf + r->bufoff + (off % ALIGN), (size_t)part_bytes)) {
                    printf("check FAIL: layer %d %s 8 read %d (expert %d part %d, offset %llu, %llu bytes) differs from buffered read\n", il,
                           method_name(method), i, e, k, (unsigned long long)off, (unsigned long long)part_bytes);
                    return 1;
                }
                free(ref);
            }
            printf("layer %d %s 8: %llu bytes, parts match\n", il, method_name(method), (unsigned long long)got);
        }
    }
    printf("check PASS\n");
    return 0;
}

int main(int argc, char **argv) {
    const char *path = NULL;
    int reps = 3, do_check = 0;
    double gib = 2;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gib") && i + 1 < argc) gib = atof(argv[++i]);
        else if (!strcmp(argv[i], "--check")) do_check = 1;
        else if (argv[i][0] != '-' && !path) path = argv[i];
        else die("usage: io_probe MODEL [--reps N] [--gib G] [--check]");
    }
    if (!path || reps < 1 || gib <= 0) die("usage: io_probe MODEL [--reps N] [--gib G] [--check]");

    gguf *g = gguf_open(path);
    plan pl = build_plan(g);

    // Header.
    uint64_t total = 0, max_sum = 0;
    for (int il = 0; il < pl.n_layer; il++) {
        total += pl.sum[il];
        if (pl.sum[il] > max_sum) max_sum = pl.sum[il];
    }
    printf("layers %d, experts %d, reads per layer %d\n", pl.n_layer, pl.n_expert, pl.n_reads);
    int *seen = xcalloc((size_t)pl.n_layer, sizeof(int));
    for (int a = 0; a < pl.n_layer; a++) {
        if (seen[a]) continue;
        printf("group: layers");
        for (int b = a; b < pl.n_layer; b++) {
            if (!seen[b] && pl.raw[b] == pl.raw[a] && pl.sum[b] == pl.sum[a]) {
                seen[b] = 1;
                printf(" %d", b);
            }
        }
        double need = (double)pl.sum[a] / (TOKENS / TARGET_TOK_S / pl.n_layer) / 1e9;
        printf("; %llu raw bytes per expert, %llu span bytes per layer; need at 400 tok/s %.2f GB/s\n",
               (unsigned long long)pl.raw[a], (unsigned long long)pl.sum[a], need);
    }
    free(seen);
    printf("total span bytes %llu (%.2f GB, %.2f GiB)\n", (unsigned long long)total, (double)total / 1e9,
           (double)total / (double)(1ull << 30));
    printf("need at 400 tok/s: batch average %.2f GB/s (total / %.2f s)\n", (double)total / (TOKENS / TARGET_TOK_S) / 1e9,
           TOKENS / TARGET_TOK_S);

    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) die_errno("open %s (O_DIRECT)", path);
    char *buf = aligned_alloc(ALIGN, (size_t)max_sum);
    if (!buf) die("out of memory for the %llu-byte buffer", (unsigned long long)max_sum);
    memset(buf, 0, (size_t)max_sum);

    FILE *f = fopen("/proc/sys/kernel/io_uring_disabled", "r");
    if (f) {
        int v = -1;
        if (fscanf(f, "%d", &v) != 1) v = -1;
        fclose(f);
        printf("io_uring_disabled = %d\n", v);
    } else {
        printf("io_uring_disabled = (unreadable)\n");
    }
    fflush(stdout);

    if (do_check) {
        int fd2 = open(path, O_RDONLY);
        if (fd2 < 0) die_errno("open %s", path);
        int rc = check(g, fd, fd2, buf, &pl, (size_t)max_sum);
        close(fd2);
        return rc;
    }

    // k layers make at least G GiB.
    int k = 0;
    uint64_t acc = 0;
    while (k < pl.n_layer && (double)acc < gib * (double)(1ull << 30)) acc += pl.sum[k++ % pl.n_layer];
    if (k < 1) k = 1;
    printf("measurement: %d consecutive layers (>= %.2f GiB), %d reps\n", k, gib, reps);
    // The first second or so of reads in a process runs slower whatever the method, so one untimed
    // pass with the current pattern (pool 8) over the same layers comes first.
    {
        int *wl = xmalloc((size_t)k * sizeof(int));
        for (int i = 0; i < k; i++) wl[i] = i % pl.n_layer;
        double ws;
        uint64_t wb = measure(0, 8, fd, buf, &pl, wl, k, &ws);
        printf("warm-up (not timed): pool 8, layers 0-%d, %llu bytes, %.3f s\n", k - 1, (unsigned long long)wb, ws);
        free(wl);
    }
    printf("method depth rep layers bytes seconds GB/s load1\n");
    fflush(stdout);

    double *gbps = xmalloc((size_t)N_SETTING * (size_t)reps * sizeof(double));
    int index = 0;
    int *layers = xmalloc((size_t)k * sizeof(int));
    for (int rep = 0; rep < reps; rep++) {
        for (int j = 0; j < N_SETTING; j++) {
            int s = (rep % 2) ? N_SETTING - 1 - j : j;
            int method, D;
            setting(s, &method, &D);
            int start = (index * k) % pl.n_layer;
            index++;
            uint64_t want = 0;
            for (int i = 0; i < k; i++) {
                layers[i] = (start + i) % pl.n_layer;
                want += pl.sum[layers[i]];
            }
            double secs;
            uint64_t got = measure(method, D, fd, buf, &pl, layers, k, &secs);
            if (got != want)
                die("%s %d returned %llu bytes, requested %llu", method_name(method), D, (unsigned long long)got,
                    (unsigned long long)want);
            double rate = (double)got / secs / 1e9;
            double load[1] = {0};
            if (getloadavg(load, 1) < 1) load[0] = -1;
            gbps[s * reps + rep] = rate;
            printf("%s %d %d %d %llu %.3f %.3f %.2f\n", method_name(method), D, rep, k, (unsigned long long)got, secs, rate,
                   load[0]);
            fflush(stdout);
        }
    }

    printf("\nsummary (GB/s over %d reps)\nmethod depth median min max ratio_to_pool8\n", reps);
    double base = 0;
    for (int s = 0; s < N_SETTING; s++) {
        double v[reps];
        memcpy(v, &gbps[s * reps], (size_t)reps * sizeof(double));
        qsort(v, (size_t)reps, sizeof(double), cmp_double);
        double med = (reps % 2) ? v[reps / 2] : (v[reps / 2 - 1] + v[reps / 2]) / 2;
        if (s == 0) base = med;
        int method, D;
        setting(s, &method, &D);
        printf("%s %d %.3f %.3f %.3f %.2f\n", method_name(method), D, med, v[0], v[reps - 1], med / base);
    }
    free(layers);
    free(gbps);
    close(fd);
    gguf_close(g);
    return 0;
}
