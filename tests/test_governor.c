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

    // Round 7: the reading counts memory outside RSS (SYCL cache pieces) and memory freed but not yet returned.
    // gov_non_cache: host case (no pieces) is rss - cache; with pieces it adds them; clamped at 0.
    assert(gov_non_cache(6 * GIB, 0, 4 * GIB) == 2 * GIB);
    assert(gov_non_cache(GIB, 5 * GIB, 4 * GIB + GIB / 2) == GIB + GIB / 2);
    assert(gov_non_cache(GIB, 0, 4 * GIB) == 0);
    assert(gov_non_cache(GIB, 2 * GIB, 4 * GIB) == 0);
    {
        // A target-7 governor whose reading holds pieces gets target minus the true non-cache, not the whole target.
        governor t7;
        gov_init(&t7, 7 * GIB, GIB, 14 * GIB);
        gov_reading q = calm(0, gov_non_cache(GIB, 5 * GIB, 4 * GIB + GIB / 2)); // rss 1, pieces 5, cache 4.5: non-cache 1.5
        assert(gov_update(&t7, &q) == 7 * GIB - (GIB + GIB / 2));
        q = calm(1, gov_non_cache(GIB, 0, 4 * GIB + GIB / 2)); // the old reading, pieces unseen: non-cache 0
        assert(gov_update(&t7, &q) == 7 * GIB && "the old formula lets the budget reach the whole target");
    }
    {
        gov_return w = {0};
        assert(gov_returning(&w, 100, 0) == 0);                    // the first call only records
        assert(gov_returning(&w, 101, 0) == 0);
        assert(gov_returning(&w, 102, 2 * GIB) == 2 * GIB);        // a free of 2 GiB
        assert(gov_returning(&w, 110, 2 * GIB) == 2 * GIB);        // still inside the window
        assert(gov_returning(&w, 116.9, 2 * GIB) == 2 * GIB);
        assert(gov_returning(&w, 117.1, 2 * GIB) == 0);            // 15 s after it: returned
        assert(gov_returning(&w, 118, 2 * GIB) == 0);
        assert(gov_returning(&w, 120, 3 * GIB) == GIB);            // a new free of 1 GiB
        assert(gov_returning(&w, 130, 4 * GIB) == 2 * GIB);        // a second free inside the window adds and restarts it
        assert(gov_returning(&w, 144, 4 * GIB) == 2 * GIB);        // 14 s after the restart
        assert(gov_returning(&w, 145.1, 4 * GIB) == 0);
        gov_return w2 = {0};
        assert(gov_returning(&w2, 5, 7 * GIB) == 0 && "frees before the governor started do not count");
    }
    {
        // Memory that is returning counts as available, but only inside a pressure episode (within RETURN_WINDOW of the
        // last pressure): frees from the target path must not hide later pressure (round 7 memhog run).
        governor a;
        gov_init(&a, 16 * GIB, GIB, 14 * GIB);
        gov_reading q = calm(10, 2 * GIB);
        q.mem_available = GIB;
        q.returning = GIB;
        assert(gov_update(&a, &q) < 14 * GIB && a.shrinks == 1);   // no episode yet: the first step is taken at once
        q.now = 13;
        assert(gov_update(&a, &q) < 14 * GIB && a.shrinks == 1);   // episode: 1 + 1 GiB >= 1.5 GiB, no further step
        q.now = 16;
        q.returning = GIB / 4;
        assert(gov_update(&a, &q) < 14 * GIB && a.shrinks == 2);   // 1.25 GiB < 1.5 GiB: a step
        q.now = 40;                                                 // the episode is over (>= 15 s since the last pressure)
        q.returning = GIB;
        assert(gov_update(&a, &q) < 14 * GIB && a.shrinks == 3);   // available 1 GiB alone is pressure again
        // PSI is ignored while memory returns inside an episode, if available + returning is enough.
        governor b;
        gov_init(&b, 16 * GIB, GIB, 14 * GIB);
        q = calm(10, 2 * GIB);
        q.psi_full_avg10 = 50;
        assert(gov_update(&b, &q) < 14 * GIB && b.shrinks == 1);   // PSI 50 starts the episode
        q.now = 13;
        q.returning = GIB;
        assert(gov_update(&b, &q) < 14 * GIB && b.shrinks == 1);   // returning: PSI ignored
        q.now = 16;
        q.returning = 0;
        assert(gov_update(&b, &q) < 14 * GIB && b.shrinks == 2);   // without returning, PSI 50 steps
        // A pressure tick without a step (inside SHRINK_INTERVAL) extends the episode: it runs from the last pressure,
        // not from the last step.
        governor f;
        gov_init(&f, 16 * GIB, GIB, 14 * GIB);
        q = calm(0, 2 * GIB);
        q.psi_full_avg10 = 50;
        assert(gov_update(&f, &q) < 14 * GIB && f.shrinks == 1);   // step at t=0
        q.now = 1;
        assert(gov_update(&f, &q) < 14 * GIB && f.shrinks == 1);   // pressure at t=1, no step: last_pressure = 1
        q.now = 15.5;
        q.returning = GIB;
        q.mem_available = GIB;
        assert(gov_update(&f, &q) < 14 * GIB && f.shrinks == 1);   // 14.5 s after the last pressure: still an episode, no step
        // Without an episode, returning does not hide PSI.
        governor e;
        gov_init(&e, 16 * GIB, GIB, 14 * GIB);
        q = calm(10, 2 * GIB);
        q.psi_full_avg10 = 50;
        q.returning = GIB;
        assert(gov_update(&e, &q) < 14 * GIB && e.shrinks == 1);
        // The target path does not look at returning.
        governor c1, c2;
        gov_init(&c1, 16 * GIB, GIB, 14 * GIB);
        gov_init(&c2, 16 * GIB, GIB, 14 * GIB);
        gov_reading r1 = calm(1, 6 * GIB), r2 = calm(1, 6 * GIB);
        r2.returning = 3 * GIB;
        assert(gov_update(&c1, &r1) == gov_update(&c2, &r2) && c1.budget == 10 * GIB);
    }

    // One stall is one step: avg10 is a 10 s average and stays high for seconds after a spike (the model load: 0.7 s of stall, then none). While the stall counter does not move, further
    // readings of the same tail are not new pressure (M1+2: they shrank an 8 GiB cache to 2 GiB on a machine with 10 GiB free).
    gov_init(&g, 16 * GIB, GIB, 14 * GIB);
    r = calm(100, 2 * GIB);
    r.psi_full_avg10 = 14;
    r.psi_full_total = 5000000;
    const size_t after_spike = gov_update(&g, &r);
    assert(after_spike < 14 * GIB && g.shrinks == 1);
    const double tail[] = {13.5, 11.1, 9.1, 7.4, 6.1};
    for (int i = 0; i < 5; i++) {
        r.now = 102 + 2 * i;
        r.psi_full_avg10 = tail[i];
        r.psi_full_total += 1000; // 1 ms in 2 s: 0.05 %
        assert(gov_update(&g, &r) == after_spike && g.shrinks == 1);
    }
    // A stall that goes on (5 % of the time or more since the last step) still steps down every interval.
    r.now = 112;
    r.psi_full_avg10 = 8;
    r.psi_full_total += 700000; // 0.7 s in the 12 s since the step
    assert(gov_update(&g, &r) < after_spike && g.shrinks == 2);
    r.now = 114;
    r.psi_full_total += 150000; // 150 ms in 2 s: 7.5 %
    gov_update(&g, &r);
    assert(g.shrinks == 3);
    // Low MemAvailable does not depend on the stall counter.
    r.now = 116;
    r.mem_available = GIB;
    gov_update(&g, &r);
    assert(g.shrinks == 4);

    // Load-time stalls (Cause 2): real 150-200 ms stalls per 0.5 s during model load while MemAvailable is well above 1.5 GiB
    // must not shrink the default governor from its starting budget, nor should the decaying avg10 tail after the grace window.
    {
        const double T0 = 1000.0;
        const size_t MIB = (size_t)1 << 20;
        const size_t start = 8 * GIB;
        governor lg;
        gov_init(&lg, 15 * GIB, 435 * MIB, 17400 * MIB);
        gov_set_start(&lg, start, T0);
        uint64_t total = 10925038224ull;
        // 2 to 15 s after start: 175 ms stall in every 0.5 s, MemAvailable comfortably above floor (9.5 GiB).
        for (int i = 0; i < 26; i++) {
            const double t = T0 + 2.0 + 0.5 * i;
            total += 175000;
            const double avg10 = (double)(i + 1) * 1.0 < 24.0 ? (double)(i + 1) * 1.0 : 24.0;
            gov_reading lr = {.now = t, .non_cache = 6 * GIB, .mem_available = 9500 * MIB, .psi_full_avg10 = avg10, .psi_full_total = total};
            assert(gov_update(&lg, &lr) == start && lg.shrinks == 0);
        }
        // 15.5 to 30 s: stalls stopped, avg10 decays from 24 down through 5 (crosses past the grace window end).
        double avg10 = 24.0;
        for (int i = 0; i < 30; i++) {
            const double t = T0 + 15.5 + 0.5 * i;
            total += 1000; // 1 ms in 0.5 s: 0.2 %
            avg10 *= 0.94;
            gov_reading lr = {.now = t, .non_cache = 6 * GIB, .mem_available = 9500 * MIB, .psi_full_avg10 = avg10, .psi_full_total = total};
            const size_t b = gov_update(&lg, &lr);
            assert(lg.shrinks == 0);
            assert(t < T0 + 30.0 ? b == start : b >= start); // at 30 s without pressure, calm recovery may begin growing
        }
        assert(avg10 < 5.0);

        // Low MemAvailable during the load grace window must still shrink immediately, even right after a suppressed PSI tick.
        governor lm;
        gov_init(&lm, 15 * GIB, 435 * MIB, 17400 * MIB);
        gov_set_start(&lm, start, T0);
        gov_reading lr = {.now = T0 + 1.5, .non_cache = 6 * GIB, .mem_available = 9500 * MIB, .psi_full_avg10 = 20.0, .psi_full_total = 5000000};
        assert(gov_update(&lm, &lr) == start && lm.shrinks == 0);
        lr.now = T0 + 2.0;
        lr.mem_available = GIB;
        lr.psi_full_avg10 = 0;
        const size_t after_low = gov_update(&lm, &lr);
        assert(after_low < start && lm.shrinks == 1);
        // Once real pressure ends the grace window, continuing real PSI stalls shrink immediately too.
        lr.now = T0 + 4.5;
        lr.mem_available = 9500 * MIB;
        lr.psi_full_avg10 = 20.0;
        lr.psi_full_total += 800000; // 800 ms in 2.5 s: 32 %
        assert(gov_update(&lm, &lr) < after_low && lm.shrinks == 2);

        // Post-load stalls after the grace window ends must still shrink promptly.
        governor pl;
        gov_init(&pl, 15 * GIB, 435 * MIB, 17400 * MIB);
        gov_set_start(&pl, start, T0);
        gov_reading pr = {.now = T0 + 10.0, .non_cache = 6 * GIB, .mem_available = 9500 * MIB, .psi_full_avg10 = 0, .psi_full_total = 5000000};
        assert(gov_update(&pl, &pr) == start && pl.shrinks == 0);
        pr.now = T0 + 22.0;
        pr.psi_full_avg10 = 15.0;
        pr.psi_full_total += 175000;
        const size_t after_post1 = gov_update(&pl, &pr);
        assert(after_post1 < start && pl.shrinks == 1);
        pr.now = T0 + 24.5;
        pr.psi_full_total += 800000;
        assert(gov_update(&pl, &pr) < after_post1 && pl.shrinks == 2);

        // Boundary check: a decaying avg10 tail with zero new stalls right after grace ends must not shrink.
        governor tb;
        gov_init(&tb, 15 * GIB, 435 * MIB, 17400 * MIB);
        gov_set_start(&tb, start, T0);
        gov_reading tr = {.now = T0 + 19.5, .non_cache = 6 * GIB, .mem_available = 9500 * MIB, .psi_full_avg10 = 18.0, .psi_full_total = 9000000};
        assert(gov_update(&tb, &tr) == start && tb.shrinks == 0);
        tr.now = T0 + 20.5;
        tr.psi_full_avg10 = 15.0;
        tr.psi_full_total = 9001000; // 1 ms in 1 s: 0.1 %
        assert(gov_update(&tb, &tr) == start && tb.shrinks == 0);
    }

    // The system reading parses this machine's files.
    gov_reading sys = {0};
    gov_read_system(&sys);
    assert(sys.mem_available > 0 && sys.psi_full_avg10 >= 0);
    // The stall counter exists only on a kernel with PSI (CONFIG_PSI, not psi=0); there it has moved at least once since boot. Without it the governor takes the counter as unknown.
    FILE *psi = fopen("/proc/pressure/memory", "r");
    char line[128];
    if (psi && fgets(line, sizeof line, psi)) assert(sys.psi_full_total > 0);
    else puts("no PSI on this kernel (/proc/pressure/memory): the check of the stall counter is skipped");
    if (psi) fclose(psi);
    puts("PASS");
    return 0;
}
