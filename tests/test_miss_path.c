// E5.10 round 3: the decode's cache-miss reads. A single-token miss (the decode, in_batch = 0) is read by the reader threads, which may run on every online CPU (the E-cores
// too), while the compute pool stays small (here 2 workers; on the GPU path 4, cpu0-3). Synthetic model file, no model needed.
//  - the parts of single-token misses are all read on reader threads (3 a missing expert), none on the calling thread or the pool, and arrive intact;
//  - the readers' CPU set is every online CPU (ec_miss_cpus), more than the pool's workers;
//  - after the misses nothing busy-waits: the process uses almost no CPU time during 400 ms of idleness (the readers sleep on a condition variable).
// The two hooks are weak so that the fail-first log can link this test against the sources of round 2, where the decode's misses ran on the pool: it fails on the assertions.
#define _GNU_SOURCE
#include "expert_cache.h"
#include "util.h"

#include <assert.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

__attribute__((weak)) uint64_t ec_parts_read_by_readers(const expert_cache *c);
__attribute__((weak)) uint64_t ec_parts_read_elsewhere(const expert_cache *c);
__attribute__((weak)) int ec_miss_cpus(const expert_cache *c);

enum { N_LAYERS = 3, N_EXPERTS = 8, GATE = 5000, UP = 6000, DOWN = 7000 };
static uint8_t byte_at(uint64_t off) { return (uint8_t)(off * 2654435761u >> 13); }
static expert_layer_spec specs[N_LAYERS];

static void check_part(const uint8_t *p, uint64_t off, size_t n, const char *what) {
    for (size_t i = 0; i < n; i += 61)
        if (p[i] != byte_at(off + i)) die("miss path: wrong byte in %s at %zu", what, i);
}

static double cpu_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    (void)argc;
    char path[4096];
    snprintf(path, sizeof path, "%s.tmp", argv[0]);
    uint64_t off = 1234;
    for (int l = 0; l < N_LAYERS; l++) {
        specs[l].gate_off = off; specs[l].gate_bytes = GATE; off += GATE * N_EXPERTS + 17;
        specs[l].up_off = off; specs[l].up_bytes = UP; off += UP * N_EXPERTS + 33;
        specs[l].down_off = off; specs[l].down_bytes = DOWN; off += DOWN * N_EXPERTS + 5;
    }
    const size_t size = (size_t)off + 8192;
    uint8_t *data = xmalloc(size);
    for (size_t i = 0; i < size; i++) data[i] = byte_at(i);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(data, 1, size, f) != size) die_errno("write %s", path);
    fclose(f);
    free(data);

    pool *p = pool_create(2);
    const size_t slot = 3 * (8192 + 4096);
    expert_cache *c = ec_create(p, path, slot * N_LAYERS * N_EXPERTS, N_LAYERS, N_EXPERTS, specs);
    assert(ec_parts_read_by_readers && ec_parts_read_elsewhere && ec_miss_cpus && "the miss-path hooks exist");

    // 1. decode misses: one layer at a time, 4 distinct experts, single token
    uint64_t want = 0;
    for (int l = 0; l < N_LAYERS; l++) {
        int ids[4] = {l, l + 1, l + 3, 7};
        expert_ptrs out[4];
        ec_acquire(c, l, ids, 4, 0, out);
        for (int i = 0; i < 4; i++) {
            check_part(out[i].gate, specs[l].gate_off + (uint64_t)ids[i] * GATE, GATE, "gate");
            check_part(out[i].up, specs[l].up_off + (uint64_t)ids[i] * UP, UP, "up");
            check_part(out[i].down, specs[l].down_off + (uint64_t)ids[i] * DOWN, DOWN, "down");
        }
        ec_release(c);
        want += 12;
    }
    assert(ec_parts_read_by_readers(c) == want && ec_parts_read_elsewhere(c) == 0 && "the parts of single-token misses are read on the reader threads, none elsewhere");
    printf("miss path: %llu parts of single-token misses read on reader threads, %llu elsewhere\n", (unsigned long long)ec_parts_read_by_readers(c), (unsigned long long)ec_parts_read_elsewhere(c));

    // 2. the readers may use every online CPU
    const long online = sysconf(_SC_NPROCESSORS_ONLN);
    assert(ec_miss_cpus(c) == (online < CPU_SETSIZE ? online : CPU_SETSIZE) && "the miss reads may run on every online CPU");
    printf("miss path: readers may run on %d CPUs (online %ld), the compute pool has 2 workers\n", ec_miss_cpus(c), online);

    // 3. idle: no busy waiting
    const double c0 = cpu_seconds();
    usleep(400 * 1000);
    const double idle = cpu_seconds() - c0;
    assert(idle < 0.06 && "idle readers use no CPU");
    printf("miss path: %.0f ms of CPU time during 400 ms of idleness\n", idle * 1e3);

    ec_destroy(c);
    pool_destroy(p);
    unlink(path);
    printf("test_miss_path: PASS\n");
    return 0;
}
