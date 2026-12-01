// The governor on scripted readings (E5.3), no model: the test hook SLUICE_TEST_GOV_SCRIPT feeds MemAvailable and PSI to gov_read_system, and the rules of the
// governor with the idle release are checked on them. Usage: test_governor_script WORKDIR
//   hook:  the readings follow the script (the last line not after the call's time applies, /proc before the first line); no getenv per tick (read once)
//   (a)    a pause (a gap between ticks) does not let the governor grow at once: its no-pressure wait starts again
//   (b)    sustained scripted pressure shrinks the budget to the smallest cache, which is the idle floor when that is larger, never below
//   (c)    after a regrow (gov_restart_wait) there is no immediate 1.05x jump: the 30 s without pressure start again from the regrow
#define _GNU_SOURCE
#include "governor.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>

#define GIB ((size_t)1 << 30)
#define MIB ((size_t)1 << 20)

// One tick at time t (seconds since the first reading), the process memory outside the cache non_cache: the system part comes from the script.
static size_t tick(governor *g, double t0, double t, size_t non_cache) {
    gov_reading r = {.now = t0 + t, .non_cache = non_cache};
    gov_read_system(&r);
    return gov_update(g, &r);
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: test_governor_script WORKDIR\n"); return 1; }
    mkdir(argv[1], 0777);
    char path[512];
    snprintf(path, sizeof path, "%s/script.txt", argv[1]);
    FILE *f = fopen(path, "w");
    assert(f);
    // calm to 100 s, pressure (MemAvailable 1 GiB, below the governor's 1.5 GiB) from 100 s to 400 s, calm again after, PSI high from 600 s for 10 s
    fputs("0 8192 0\n100 1024 0\n400 8192 0\n600 8192 30\n610 8192 0\n", f);
    fclose(f);
    setenv("SLUICE_TEST_GOV_SCRIPT", path, 1);

    const double T0 = 1000; // absolute time of the first reading: the script's seconds count from it
    gov_reading r = {.now = T0};
    gov_read_system(&r);
    assert(r.mem_available == 8192 * MIB && r.psi_full_avg10 == 0);
    r.now = T0 + 50;
    gov_read_system(&r);
    assert(r.mem_available == 8192 * MIB);
    r.now = T0 + 100;
    gov_read_system(&r);
    assert(r.mem_available == 1024 * MIB && r.psi_full_avg10 == 0);
    r.now = T0 + 399.9;
    gov_read_system(&r);
    assert(r.mem_available == 1024 * MIB);
    r.now = T0 + 400;
    gov_read_system(&r);
    assert(r.mem_available == 8192 * MIB);
    r.now = T0 + 605;
    gov_read_system(&r);
    assert(r.psi_full_avg10 == 30);
    r.now = T0 + 611;
    gov_read_system(&r);
    assert(r.psi_full_avg10 == 0);
    puts("governor script: the readings follow the script, by seconds since the first call");

    // (b) the floor. Target 16 GiB, model minimum 1 GiB, max 14 GiB; the idle floor 3 GiB is the smallest the governor may shrink to.
    assert(gov_min_cache(GIB, 3 * GIB, 14 * GIB) == 3 * GIB && gov_min_cache(GIB, 0, 14 * GIB) == GIB && gov_min_cache(GIB, 20 * GIB, 14 * GIB) == 14 * GIB);
    governor g;
    gov_init(&g, 16 * GIB, gov_min_cache(GIB, 3 * GIB, 14 * GIB), 14 * GIB);
    size_t b = tick(&g, T0, 0, 2 * GIB);
    assert(b == 14 * GIB);
    for (double t = 100; t < 400; t += 1) { // the scripted pressure: a step every 2 s (SHRINK_INTERVAL), 0.8x each
        b = tick(&g, T0, t, 2 * GIB);
        assert(b >= 3 * GIB);
    }
    assert(b == 3 * GIB && g.shrinks > 5);
    puts("governor script: scripted pressure shrinks the budget to the idle floor and no further");

    // the no-pressure wait: calm from 400 s, growth only 30 s later
    b = tick(&g, T0, 410, 2 * GIB);
    assert(b == 3 * GIB && g.grows == 0);
    b = tick(&g, T0, 431, 2 * GIB);
    assert(b > 3 * GIB && g.grows == 1);

    // (c) a regrow restarts the wait: calm for 100 s, then the cache is regrown at 500 s; no jump at the next tick, the first growth 30 s after the regrow
    governor h;
    gov_init(&h, 16 * GIB, GIB, 14 * GIB);
    tick(&h, T0, 0, 2 * GIB);
    for (double t = 100; t < 400; t += 1) tick(&h, T0, t, 2 * GIB); // pressure: shrunk
    const int shrinks = h.shrinks;
    assert(shrinks > 0);
    tick(&h, T0, 450, 2 * GIB);
    tick(&h, T0, 470, 2 * GIB);
    governor k = h;
    gov_restart_wait(&k, T0 + 500); // the regrow at 500 s
    const size_t before = k.pressure_limit;
    assert(tick(&k, T0, 501, 2 * GIB) <= before && k.grows == h.grows); // no growth right after it
    assert(tick(&k, T0, 520, 2 * GIB) <= before && k.grows == h.grows); // nor 20 s later
    tick(&k, T0, 531, 2 * GIB);
    assert(k.grows == h.grows + 1 && k.pressure_limit > before);        // 31 s after it: one step
    puts("governor script: after a regrow the 30 s without pressure start again (no jump at the next tick)");

    // (a) a pause: ticks at 700 s and then at 900 s (a 200 s gap, the user was away): calm both times, the governor was below its maximum
    governor p;
    gov_init(&p, 16 * GIB, GIB, 14 * GIB);
    for (double t = 100; t < 400; t += 1) tick(&p, T0, t, 2 * GIB);
    tick(&p, T0, 650, 2 * GIB); // first tick after the pressure: no wait over yet
    const int grows0 = p.grows;
    tick(&p, T0, 651, 2 * GIB);
    // the same governor with a long pause before the next tick: the wait starts again at the tick after the gap
    governor q = p;
    tick(&q, T0, 900, 2 * GIB); // a 249 s gap
    assert(q.grows == grows0 && "growth right after a pause");
    tick(&q, T0, 925, 2 * GIB);
    assert(q.grows == grows0);   // 25 s after the pause: still waiting
    tick(&q, T0, 931, 2 * GIB);
    assert(q.grows == grows0 + 1); // 31 s after it: grows
    puts("governor script: a pause between ticks restarts the no-pressure wait (no growth at the first tick after it)");
    // (d) pressure at the first tick after a pause, and right after a regrow, shrinks at once (the regrow cap is that first tick; as at 93d1e18)
    {
        governor u;
        gov_init(&u, 16 * GIB, GIB, 14 * GIB);
        tick(&u, T0, 0, 2 * GIB);                       // calm
        tick(&u, T0, 50, 2 * GIB);
        governor v = u;
        size_t cut = tick(&v, T0, 120, 2 * GIB);        // the script's pressure (1 GiB available) is on from 100 s; a 70 s gap: the first tick shrinks
        assert(cut < 14 * GIB && v.shrinks == 1 && "pressure at the first tick after a pause");
        governor w = u;
        gov_restart_wait(&w, T0 + 110);                 // a regrow just completed under pressure
        assert(tick(&w, T0, 112, 2 * GIB) < 14 * GIB && w.shrinks == 1 && "pressure right after a regrow");
    }
    puts("governor script: pressure at the first tick after a pause or right after a regrow shrinks at once");
    // (E5.5 round 2) the cgroup limits: the room is the smallest of memory.max - memory.current and memory.high - memory.current over the cgroup and its ancestors; "max" and
    // missing files mean no limit; the fake tree is read through the test hook, MemAvailable is bounded by it
    {
        char root[600], d1[700], d2[800];
        snprintf(root, sizeof root, "%s/cg", argv[1]);
        snprintf(d1, sizeof d1, "%s/a", root);
        snprintf(d2, sizeof d2, "%s/a/b", root);
        mkdir(root, 0777); mkdir(d1, 0777); mkdir(d2, 0777);
        #define WR(dir, name, text) do { char pth[900]; snprintf(pth, sizeof pth, "%s/%s", dir, name); FILE *ff = fopen(pth, "w"); assert(ff); fputs(text "\n", ff); fclose(ff); } while (0)
        WR(d2, "memory.current", "4294967296");   // 4 GiB used by the process's cgroup
        WR(d2, "memory.max", "max");              // no limit of its own
        WR(d1, "memory.current", "6442450944");   // 6 GiB in the parent
        WR(d1, "memory.max", "17179869184");      // 16 GiB: room 10 GiB
        WR(d1, "memory.high", "8589934592");      // 8 GiB high: room 2 GiB
        WR(root, "memory.current", "1073741824"); // the top has no limit file: skipped
        setenv("SLUICE_TEST_CGROUP_ROOT", root, 1);
        setenv("SLUICE_TEST_CGROUP_REL", "/a/b", 1);
        assert(gov_cgroup_room() == 2 * GIB && "the smallest room over the chain is the parent's memory.high");
        assert(gov_cgroup_limit() == 8 * GIB && "the smallest memory.max or memory.high of the chain: the parent's memory.high of 8 GiB");
        WR(d1, "memory.high", "max");
        assert(gov_cgroup_limit() == 16 * GIB && "without memory.high the smallest memory.max");
        assert(gov_cgroup_room() == 10 * GIB && "without memory.high the parent's memory.max applies");
        WR(d1, "memory.current", "17179869184"); // the parent is at its limit
        assert(gov_cgroup_room() == 0);
        WR(d1, "memory.current", "6442450944");
        WR(d1, "memory.max", "max");
        assert(gov_cgroup_room() == SIZE_MAX && gov_cgroup_limit() == SIZE_MAX && "no memory.max or memory.high anywhere: no limit");
        WR(d1, "memory.max", "17179869184");
        // gov_read_system with MemAvailable above the room reads the room (the scripted hook is lifted for this reading)
        gov_reading rc = {.now = 1, .mem_available = 20 * GIB};
        gov_apply_cgroup(&rc);
        assert(rc.mem_available == 10 * GIB && "MemAvailable is bounded by the cgroup's room");
        rc.mem_available = 3 * GIB;
        gov_apply_cgroup(&rc);
        assert(rc.mem_available == 3 * GIB && "a smaller MemAvailable stays");
        // E5.7 round 2: an explicit target is capped to 75% of the limit, and the room below the limit caps the budget itself (cache now + room - 1.5 GiB), so one reading at the start of a growth stops short
        assert(rc.cg_limited && rc.cg_room == 10 * GIB);
        assert(gov_cgroup_target_cap() == 12 * GIB && "75% of the 16 GiB limit");
        governor gc;
        gov_init(&gc, 16 * GIB, GIB, 14 * GIB);
        gov_reading rg = {.now = 5, .non_cache = 3 * GIB, .mem_available = 20 * GIB, .cache = 2 * GIB};
        assert(gov_update(&gc, &rg) == 13 * GIB && "not limited: the target's room, 16 - 3 GiB");
        rg.cg_limited = 1;
        rg.cg_room = 4 * GIB;
        assert(gov_update(&gc, &rg) == 2 * GIB + 4 * GIB - 1536 * MIB && "limited: the cache now plus the room less the desktop's 1.5 GiB");
        rg.cg_room = GIB;
        assert(gov_update(&gc, &rg) == 2 * GIB && "less than 1.5 GiB of room: no growth (the budget is the cache now)");
        rg.cache = 12 * GIB;
        rg.cg_room = 6 * GIB;
        assert(gov_update(&gc, &rg) == 13 * GIB && "a room that is enough leaves the target's budget");
        puts("governor script: the cgroup's room bounds MemAvailable, memory.max the default target");
        unsetenv("SLUICE_TEST_CGROUP_ROOT");
    }
    // (E5.5) the default governor starts at a given size and grows from there by its slow steps, 30 s after the last pressure
    {
        governor s;
        gov_init(&s, 24 * GIB, GIB, 14 * GIB);
        gov_set_start(&s, 8 * GIB, T0);
        gov_reading rs = {.now = T0 + 1, .non_cache = 5 * GIB, .mem_available = 16 * GIB};
        assert(gov_update(&s, &rs) == 8 * GIB && s.grows == 0 && "starts at 8 GiB, not at its most");
        rs.now = T0 + 20;
        assert(gov_update(&s, &rs) == 8 * GIB && "no growth in the first 30 s");
        rs.now = T0 + 31;
        const size_t g1 = gov_update(&s, &rs);
        assert(g1 > 8 * GIB && (double)g1 < 8.5 * (double)GIB && s.grows == 1 && "one slow step after 30 s");
        for (int t = 40; t < 600; t += 5) { rs.now = T0 + t; gov_update(&s, &rs); }
        assert(s.budget == 14 * GIB && "it reaches its most");
        gov_set_start(&s, 100 * GIB, T0 + 700);
        assert(s.budget == 14 * GIB && "a start above the most is the most");
        puts("governor script: the default governor starts at its given size and grows from there");
    }
    // (E5.5) hysteresis: the budget the governor applies moves only by GOV_APPLY_STEP or more, or to one of its two limits
    {
        const size_t mn = GIB, mx = 14 * GIB, A = 8 * GIB;
        assert(gov_filter(0, 8 * GIB + 5, mn, mx) == 8 * GIB + 5 && "nothing applied yet: the first budget");
        assert(gov_filter(A, A + 10 * MIB, mn, mx) == A && gov_filter(A, A - 10 * MIB, mn, mx) == A && "jitter of tens of MiB changes nothing");
        assert(gov_filter(A, A + GOV_APPLY_STEP - 1, mn, mx) == A && gov_filter(A, A - GOV_APPLY_STEP + 1, mn, mx) == A);
        assert(gov_filter(A, A + GOV_APPLY_STEP, mn, mx) == A + GOV_APPLY_STEP && gov_filter(A, A - GOV_APPLY_STEP, mn, mx) == A - GOV_APPLY_STEP && "a step of the size is applied");
        assert(gov_filter(mx - 20 * MIB, mx, mn, mx) == mx && gov_filter(mn + 20 * MIB, mn, mn, mx) == mn && "the limits are reached exactly");
        // on scripted readings with jitter the applied budget changes a few times, not at every tick
        governor j;
        gov_init(&j, 16 * GIB, mn, mx);
        size_t applied = 0;
        int changes = 0;
        for (int t = 0; t < 400; t++) {
            gov_reading rj = {.now = T0 + t, .non_cache = 6 * GIB + (size_t)((t * 37) % 90) * MIB, .mem_available = 8 * GIB}; // 16 GiB target: room about 10 GiB, jitter of 90 MiB
            const size_t bj = gov_update(&j, &rj);
            const size_t next = gov_filter(applied, bj, mn, mx);
            if (next != applied) changes++;
            applied = next;
        }
        assert(changes <= 3 && "hysteresis: the cache is not resized at every tick");
        puts("governor script: the applied budget ignores jitter below GOV_APPLY_STEP and reaches the limits exactly");
    }
    puts("governor_script: PASS");
    return 0;
}
