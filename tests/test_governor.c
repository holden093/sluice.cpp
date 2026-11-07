// Memory governor decisions on scripted readings. No model needed.
#include "governor.h"

#include <assert.h>
#include <stdio.h>

#define GIB ((size_t)1 << 30)

static gov_reading calm(double t, size_t non_cache) {
    return (gov_reading){.now = t, .non_cache = non_cache, .mem_available = 10 * GIB, .psi_full_avg10 = 0};
}

int main(void) {
    governor g;
    gov_init(&g, 16 * GIB, GIB, 14 * GIB);

    // Room within the target: everything else counts first.
    gov_reading r = calm(0, 2 * GIB);
    assert(gov_update(&g, &r) == 14 * GIB);
    r = calm(1, 6 * GIB);
    assert(gov_update(&g, &r) == 10 * GIB);

    // KV growth squeezes the cache down to its minimum, never below.
    r = calm(2, 15 * GIB + GIB / 2);
    assert(gov_update(&g, &r) == GIB);
    r = calm(3, 40 * GIB);
    assert(gov_update(&g, &r) == GIB);
    assert(g.shrinks == 0);

    // Less other memory gives the room back at once, since there is no pressure.
    r = calm(4, 2 * GIB);
    assert(gov_update(&g, &r) == 14 * GIB);

    // Pressure: step down, at most once per interval.
    r = calm(10, 2 * GIB);
    r.psi_full_avg10 = 20;
    size_t b1 = gov_update(&g, &r);
    assert(b1 < 14 * GIB && g.shrinks == 1);
    r.now = 10.5;
    assert(gov_update(&g, &r) == b1 && g.shrinks == 1);
    r.now = 13;
    size_t b2 = gov_update(&g, &r);
    assert(b2 < b1 && g.shrinks == 2);

    // Low MemAvailable is pressure too, with no PSI at all.
    r = calm(16, 2 * GIB);
    r.mem_available = GIB;
    size_t b3 = gov_update(&g, &r);
    assert(b3 < b2 && g.shrinks == 3);

    // Sustained pressure stops at the minimum.
    for (int i = 0; i < 40; i++) {
        r.now += 3;
        assert(gov_update(&g, &r) >= GIB);
    }
    assert(g.budget == GIB);
    const double t_end = r.now;

    // No recovery until the calm period has passed.
    r = calm(t_end + 10, 2 * GIB);
    assert(gov_update(&g, &r) == GIB && g.grows == 0);
    r = calm(t_end + 31, 2 * GIB);
    size_t g1 = gov_update(&g, &r);
    assert(g1 > GIB && g.grows == 1);

    // Then slow growth: not faster than one step per interval, and only a small step.
    r = calm(t_end + 32, 2 * GIB);
    assert(gov_update(&g, &r) == g1 && g.grows == 1);
    r = calm(t_end + 37, 2 * GIB);
    size_t g2 = gov_update(&g, &r);
    assert(g2 > g1 && (double)g2 < (double)g1 * 1.2);

    // New pressure during recovery resets the wait.
    r = calm(t_end + 40, 2 * GIB);
    r.psi_full_avg10 = 50;
    size_t p = gov_update(&g, &r);
    assert(p <= g2);
    r = calm(t_end + 50, 2 * GIB);
    assert(gov_update(&g, &r) == p);

    // Recovery reaches the maximum in the end.
    for (double t = t_end + 80; t < t_end + 2000; t += 5) {
        r = calm(t, 2 * GIB);
        gov_update(&g, &r);
    }
    assert(g.budget == 14 * GIB);

    // The system reading parses this machine's files.
    gov_reading sys = {0};
    gov_read_system(&sys);
    assert(sys.mem_available > 0 && sys.psi_full_avg10 >= 0);
    puts("PASS");
    return 0;
}
