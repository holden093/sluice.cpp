// A shrink of the expert cache must not end the program when the memlock limit does not let a slot be locked again (M2p-d): the slot is left unlocked with a warning, as the mapping itself
// is (util.c). The test lowers the limit itself, so it does not depend on the machine's. It leaves with 77 where the limit cannot stop a lock (CAP_IPC_LOCK, a build without mlock).
// Usage: test_memlock
#define _GNU_SOURCE
#include "expert_cache.h"
#include "util.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

enum { N_LAYERS = 3, N_EXPERTS = 4, GATE = 5000, UP = 6000, DOWN = 7000 };

static uint8_t byte_at(uint64_t off) { return (uint8_t)(off * 2654435761u >> 13); }

static expert_layer_spec specs[N_LAYERS];

static void use_all(expert_cache *c) {
    const int all[N_EXPERTS] = {0, 1, 2, 3};
    for (int l = 0; l < N_LAYERS; l++) {
        expert_ptrs e[N_EXPERTS];
        ec_acquire(c, l, all, N_EXPERTS, 0, e);
        for (int i = 0; i < N_EXPERTS; i++)
            for (size_t k = 0; k < GATE; k += 97) assert(e[i].gate[k] == byte_at(specs[l].gate_off + (uint64_t)i * GATE + k));
        ec_release(c);
    }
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
    use_all(c); // every slot holds pages

    const struct rlimit none = {0, 0};
    if (setrlimit(RLIMIT_MEMLOCK, &none)) die_errno("setrlimit RLIMIT_MEMLOCK");
    void *probe = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (probe == MAP_FAILED) die_errno("mmap");
    if (!mlock2(probe, 4096, MLOCK_ONFAULT)) {
        printf("SKIP: a lock succeeds with a memlock limit of 0 (CAP_IPC_LOCK)\n");
        return 77;
    }
    ec_set_slots(c, N_EXPERTS + 1); // the shrink gives slots back and locks them again: this is what must not end the program
    assert(ec_stats(c).slots == N_EXPERTS + 1);
    use_all(c);
    ec_set_slots(c, N_LAYERS * N_EXPERTS); // and it grows and shrinks again
    use_all(c);
    ec_set_slots(c, N_EXPERTS);
    use_all(c);
    ec_destroy(c);
    pool_destroy(p);
    unlink(path);
    printf("ok\n");
    return 0;
}
