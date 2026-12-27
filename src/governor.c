#include "governor.h"

#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define PSI_HIGH 5.0                       // percent of time all tasks stalled on memory
#define AVAILABLE_LOW ((size_t)1536 << 20) // leave the desktop this much
#define PSI_WINDOW 10.0                    // seconds that avg10 covers
#define SHRINK_INTERVAL 2.0                // seconds between pressure steps
#define RECOVER_AFTER 30.0                 // seconds without pressure before growing
#define LOAD_GRACE_S 20.0                  // seconds after gov_set_start during which PSI stalls alone do not shrink (low MemAvailable still does)
#define GROW_INTERVAL 5.0
#define SHRINK_FACTOR 0.8
#define GROW_FACTOR 1.05
#define RETURN_WINDOW 15.0                 // seconds freed memory is assumed to be returning
#define TICK_GAP 60.0                      // seconds between two ticks that mean the session was idle: the no-pressure wait starts again

void gov_init(governor *g, size_t target, size_t min_cache, size_t max_cache) {
    memset(g, 0, sizeof *g);
    g->target = target;
    g->min_cache = min_cache;
    g->max_cache = max_cache;
    g->pressure_limit = max_cache;
    g->budget = max_cache;
    g->last_pressure = -1e30;
    g->last_change = -1e30;
    g->stall_since = -1e30;
    g->load_grace_until = -1e30;
}

void gov_set_start(governor *g, size_t start, double now) {
    if (start < g->min_cache) start = g->min_cache;
    if (start > g->max_cache) start = g->max_cache;
    g->pressure_limit = start;
    g->budget = start;
    g->last_pressure = now; // the RECOVER_AFTER wait before the first growth starts now (a shrink is not delayed)
    g->load_grace_until = now + LOAD_GRACE_S;
}

size_t gov_min_cache(size_t model_min, size_t idle_floor, size_t max_cache) {
    size_t m = idle_floor > model_min ? idle_floor : model_min;
    return m > max_cache ? max_cache : m;
}

size_t gov_filter(size_t applied, size_t budget, size_t min_cache, size_t max_cache) {
    if (applied == 0 || budget == min_cache || budget == max_cache) return budget;
    const size_t d = budget > applied ? budget - applied : applied - budget;
    return d >= GOV_APPLY_STEP ? budget : applied;
}

void gov_restart_wait(governor *g, double now) {
    g->last_pressure = now; // only the grow wait: pressure seen right after a pause or a regrow still shrinks at once (the regrow cap is such a tick)
}

size_t gov_non_cache(size_t rss, size_t piece_bytes, size_t cache) {
    const size_t process = rss + piece_bytes;
    return process > cache ? process - cache : 0;
}

size_t gov_returning(gov_return *w, double now, uint64_t freed_total) {
    if (!w->started) {
        w->started = 1;
        w->seen = freed_total;
        return 0;
    }
    if (freed_total > w->seen) {
        w->bytes += (size_t)(freed_total - w->seen);
        w->since = now;
        w->seen = freed_total;
    }
    if (w->bytes && now - w->since >= RETURN_WINDOW) w->bytes = 0;
    return w->bytes;
}

size_t gov_held_to_free(const gov_reading *r, size_t target, size_t min_cache, size_t budget, size_t budget_before, int shrank) {
    const size_t want = r->non_cache + min_cache;
    size_t need = want > target ? want - target : 0;
    if (!need && shrank && budget <= min_cache && budget_before <= min_cache) need = 1;
    return need;
}

size_t gov_update(governor *g, const gov_reading *r) {
    // Ticks come from decodes only (there is no background thread), so a long gap between two of them is the user's pause. Growth right after a pause is the
    // first step of a prompt that is about to read experts anyway, but the 30 s without pressure were not observed: they start again. (After an idle release the
    // regrow restarts them too: gov_restart_wait.)
    if (g->last_tick > 0 && r->now - g->last_tick > TICK_GAP) gov_restart_wait(g, r->now);
    g->last_tick = r->now > 0 ? r->now : g->last_tick;
    // While freed memory is on its way back after a pressure step, MemAvailable undercounts and PSI reflects the old
    // state: inside that episode (RETURN_WINDOW since the last pressure) only the available-plus-returning test applies.
    // Outside an episode returning is ignored, so frees from the target path cannot hide pressure from outside (the
    // round-7 memhog run: they delayed the first step by 10-18 s). Returning bytes never count as process memory.
    const int episode = r->returning > 0 && r->now - g->last_pressure < RETURN_WINDOW;
    // avg10 is a 10 s average: after one spike it stays above PSI_HIGH for seconds. After a change of the limit (or a load-grace PSI reading) it counts as pressure again only if
    // the stall counter has moved by PSI_HIGH percent of the time since then (of 10 s at most).
    int tail = 0;
    if (r->psi_full_total && g->stall_at_change) {
        const double since = r->now - g->stall_since < PSI_WINDOW ? r->now - g->stall_since : PSI_WINDOW;
        tail = (double)(r->psi_full_total - g->stall_at_change) < PSI_HIGH / 100 * since * 1e6;
    }
    const int in_load_grace = r->now < g->load_grace_until;
    const int pressure = episode ? r->mem_available + r->returning < AVAILABLE_LOW
                                 : (!in_load_grace && r->psi_full_avg10 >= PSI_HIGH && !tail) || r->mem_available < AVAILABLE_LOW;
    if (pressure) {
        if (r->now - g->last_change >= SHRINK_INTERVAL) {
            // Step down from what is really in use, so an already-low limit keeps falling.
            const size_t from = g->budget < g->pressure_limit ? g->budget : g->pressure_limit;
            g->pressure_limit = (size_t)((double)from * SHRINK_FACTOR);
            g->last_change = r->now;
            g->stall_at_change = r->psi_full_total;
            g->stall_since = r->now;
            g->load_grace_until = -1e30; // real pressure ends the load grace window
            g->shrinks++;
        }
        g->last_pressure = r->now;
    } else {
        if (in_load_grace && !episode && r->psi_full_avg10 >= PSI_HIGH) {
            // Record the load-time stall counter without updating last_change, so the decaying avg10 tail after the grace window does not shrink and low MemAvailable is not delayed.
            g->stall_at_change = r->psi_full_total;
            g->stall_since = r->now;
        }
        if (g->pressure_limit < g->max_cache && r->now - g->last_pressure >= RECOVER_AFTER && r->now - g->last_change >= GROW_INTERVAL) {
            const double grown = (double)g->pressure_limit * GROW_FACTOR;
            g->pressure_limit = grown > (double)g->max_cache ? g->max_cache : (size_t)grown;
            g->last_change = r->now;
            g->stall_at_change = r->psi_full_total;
            g->stall_since = r->now;
            g->grows++;
        }
    }
    if (g->pressure_limit < g->min_cache) g->pressure_limit = g->min_cache;

    const size_t room = g->target > r->non_cache ? g->target - r->non_cache : 0;
    size_t budget = room < g->pressure_limit ? room : g->pressure_limit;
    // The cgroup's room caps the budget too (not only the pressure test above): the cache may grow by what the cgroup has left minus the desktop's share, so a single reading
    // at the start of a background growth already stops short of the limit.
    if (r->cg_limited) {
        const size_t grow = r->cg_room > AVAILABLE_LOW ? r->cg_room - AVAILABLE_LOW : 0;
        if (budget > r->cache + grow) budget = r->cache + grow;
    }
    if (budget < g->min_cache) budget = g->min_cache;
    if (budget > g->max_cache) budget = g->max_cache;
    g->budget = budget;
    return budget;
}

// The scripted readings of SLUICE_TEST_GOV_SCRIPT, read once.
typedef struct { double t; size_t avail; double psi; } script_line;
static script_line script[256];
static int n_script = -1;
static double script_t0 = -1;
static void load_script(void) {
    n_script = 0;
    const char *path = getenv("SLUICE_TEST_GOV_SCRIPT");
    if (!path || !*path) return;
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "error: SLUICE_TEST_GOV_SCRIPT=%s: cannot open\n", path); exit(1); }
    double t, psi;
    unsigned long long mib;
    while (n_script < 256 && fscanf(f, "%lf %llu %lf", &t, &mib, &psi) == 3) script[n_script++] = (script_line){t, (size_t)mib << 20, psi};
    fclose(f);
}

// The cgroup chain of the process: the directories from its own cgroup up to the root of the hierarchy, found once.
static char cg_dir[24][1100];
static int cg_n = -1;
static int cg_hidden; // the process's own cgroup is outside the namespace the mount shows (cg_find)
// The host's cgroup tree, for a process whose cgroup namespace hides its own cgroup (a container started by distrobox or toolbox, which also mount the host's tree).
// The path in /proc/self/cgroup is then relative to the namespace root and starts with `up` components "/.." (the own cgroup is `up` levels above the root, in a sibling
// branch). The rule: (1) a cgroup2 mount in /proc/self/mountinfo whose root field is only "/.." components, at least `up` of them, shows the host's tree, D levels above the
// namespace root (D = the number of "/.."). (2) The namespace root is the directory at depth D in that tree that has the inode of the namespace root as we see it
// (/sys/fs/cgroup; a cgroup directory has the same inode in every mount). (3) The own cgroup is that directory with its last `up` components removed and the rest of the
// path added; its ancestors are the directories above it, up to the mount. Limits are then read exactly as on the host. If there is no such mount, no directory has the
// inode, or the directory does not exist, the lookup fails and the caller falls back.
static int cg_find_ino(const char *dir, int depth, int want, unsigned long long ino, char *out, size_t outsz) {
    if (depth == want) {
        struct stat st;
        if (stat(dir, &st) || (unsigned long long)st.st_ino != ino) return 0;
        snprintf(out, outsz, "%s", dir);
        return 1;
    }
    DIR *d = opendir(dir);
    if (!d) return 0;
    struct dirent *e;
    int found = 0;
    while (!found && (e = readdir(d))) {
        if (e->d_name[0] == '.' || (e->d_type != DT_DIR && e->d_type != DT_UNKNOWN)) continue;
        char sub[1100];
        if (snprintf(sub, sizeof sub, "%s/%s", dir, e->d_name) >= (int)sizeof sub) continue;
        found = cg_find_ino(sub, depth + 1, want, ino, out, outsz);
    }
    closedir(d);
    return found;
}

// rel starts with "/..". On success: own = the host-tree directory of the own cgroup, mount = the mount point of the host's tree.
static int cg_host_tree(const char *rel, char *own, size_t ownsz, char *mount, size_t mountsz) {
    int up = 0;
    const char *tail = rel;
    while (!strncmp(tail, "/..", 3) && (tail[3] == '/' || tail[3] == 0)) { up++; tail += 3; }
    if (!up) return 0;
    for (const char *c = tail; (c = strstr(c, "/..")); c += 3)
        if (c[3] == '/' || c[3] == 0) return 0; // a later ".." component: not a path we can resolve
    const char *nsroot = getenv("SLUICE_TEST_CGROUP_NSROOT");
    if (!nsroot || !*nsroot) nsroot = "/sys/fs/cgroup";
    const char *mi = getenv("SLUICE_TEST_CGROUP_MOUNTINFO");
    if (!mi || !*mi) mi = "/proc/self/mountinfo";
    struct stat nst;
    if (stat(nsroot, &nst)) return 0;
    FILE *f = fopen(mi, "r");
    if (!f) return 0;
    char line[2048];
    int ok = 0;
    while (!ok && fgets(line, sizeof line, f)) {
        char root[512], mp[512];
        if (sscanf(line, "%*s %*s %*s %511s %511s", root, mp) != 2) continue;
        if (!strstr(line, " - cgroup2 ")) continue;
        int dd = 0;
        const char *r = root;
        while (!strncmp(r, "/..", 3) && (r[3] == '/' || r[3] == 0)) { dd++; r += 3; }
        if (*r || dd < up) continue; // the root must be only "/.." and reach at least as far up as the own cgroup
        char nsdir[1100];
        if (!cg_find_ino(mp, 0, dd, (unsigned long long)nst.st_ino, nsdir, sizeof nsdir)) continue;
        // nsdir = mp/c1/.../cD: remove the last `up` components, add the tail
        char *cut = nsdir + strlen(nsdir);
        for (int k = 0; k < up && cut > nsdir + strlen(mp); k++) { while (cut > nsdir && *--cut != '/') {} }
        *cut = 0;
        if (snprintf(own, ownsz, "%s%s", nsdir, tail) >= (int)ownsz) continue;
        snprintf(mount, mountsz, "%s", mp);
        struct stat ost;
        ok = !stat(own, &ost);
    }
    fclose(f);
    return ok;
}

static void cg_find(void) {
    cg_n = 0;
    const char *root = getenv("SLUICE_TEST_CGROUP_ROOT");
    char rel[1024] = ""; // as long as the line of /proc/self/cgroup below
    if (root && *root) {
        const char *r = getenv("SLUICE_TEST_CGROUP_REL");
        snprintf(rel, sizeof rel, "%s", r ? r : "");
    } else {
        root = "/sys/fs/cgroup";
        FILE *f = fopen("/proc/self/cgroup", "r");
        char line[1024];
        while (f && fgets(line, sizeof line, f)) {
            if (strncmp(line, "0::", 3)) continue; // the unified hierarchy
            line[strcspn(line, "\n")] = 0;
            snprintf(rel, sizeof rel, "%s", line + 3);
            break;
        }
        if (f) fclose(f);
        if (!rel[0]) return; // no cgroup v2: no limit
    }
    if (!strncmp(rel, "/..", 3) && (rel[3] == '/' || rel[3] == 0)) { // the first component is exactly ".." (a host cgroup named "..foo" is a host path)
        char own[1100], mount[512];
        if (cg_host_tree(rel, own, sizeof own, mount, sizeof mount)) {
            // the own directory first, then each parent, up to the mount of the host's tree
            while (cg_n < 24) {
                snprintf(cg_dir[cg_n++], sizeof cg_dir[0], "%s", own);
                char *slash = strrchr(own, '/');
                if (!slash || (size_t)(slash - own) < strlen(mount)) break;
                *slash = 0;
            }
            return;
        }
        // not found: the own cgroup's limits cannot be read from here. Joining the path to the mount would name directories that do not exist, so the limit of the namespace root is
        // read instead, and one warning says so.
        cg_hidden = 1;
        fprintf(stderr, "warning: the memory limit of this process's cgroup (%s) is outside this cgroup namespace and the host's cgroup tree was not found, so it is not used; "
                        "only the limit of the namespace root and the system's available memory are used (set --mem-target-gib or --cache-mib yourself)\n", rel);
        rel[0] = 0;
    }
    // own directory first, then each parent, up to the root
    while (cg_n < 24) {
        snprintf(cg_dir[cg_n++], sizeof cg_dir[0], "%s%s", root, rel);
        char *slash = strrchr(rel, '/');
        if (!slash) break;
        *slash = 0;
    }
}

// A cgroup file's number: SIZE_MAX for "max" and for a missing or unreadable file.
static size_t cg_num(const char *dir, const char *file) {
    char path[1200], buf[64];
    snprintf(path, sizeof path, "%s/%s", dir, file);
    FILE *f = fopen(path, "r");
    if (!f) return SIZE_MAX;
    size_t v = SIZE_MAX;
    if (fgets(buf, sizeof buf, f) && strncmp(buf, "max", 3)) v = (size_t)strtoull(buf, NULL, 10);
    fclose(f);
    return v;
}

int gov_cgroup_hidden(void) {
    if (cg_n < 0) cg_find();
    return cg_hidden;
}

size_t gov_cgroup_room(void) {
    if (cg_n < 0) cg_find();
    size_t room = SIZE_MAX;
    for (int i = 0; i < cg_n; i++) {
        const size_t cur = cg_num(cg_dir[i], "memory.current");
        if (cur == SIZE_MAX) continue;
        const size_t lim[2] = {cg_num(cg_dir[i], "memory.max"), cg_num(cg_dir[i], "memory.high")};
        for (int k = 0; k < 2; k++) {
            if (lim[k] == SIZE_MAX) continue;
            const size_t r = lim[k] > cur ? lim[k] - cur : 0;
            if (r < room) room = r;
        }
    }
    return room;
}

size_t gov_cgroup_limit(void) {
    if (cg_n < 0) cg_find();
    size_t lim = SIZE_MAX;
    for (int i = 0; i < cg_n; i++) {
        const size_t m = cg_num(cg_dir[i], "memory.max"), h = cg_num(cg_dir[i], "memory.high"); // memory.high is the limit the kernel throttles at: the target stays under it too
        if (m < lim) lim = m;
        if (h < lim) lim = h;
    }
    return lim;
}

void gov_apply_cgroup(gov_reading *r) {
    const size_t room = gov_cgroup_room(); // a limit on the process's cgroup (a systemd scope, a container) is the memory it has, whatever the system has free
    r->cg_limited = room != SIZE_MAX;
    r->cg_room = room;
    if (room < r->mem_available) r->mem_available = room;
}

size_t gov_cgroup_target_cap(void) {
    const size_t lim = gov_cgroup_limit();
    return lim == SIZE_MAX ? SIZE_MAX : lim / 4 * 3;
}

void gov_read_system(gov_reading *r) {
    if (n_script < 0) load_script();
    if (n_script > 0) {
        if (script_t0 < 0) script_t0 = r->now;
        int k = -1;
        for (int i = 0; i < n_script; i++) if (script[i].t <= r->now - script_t0) k = i;
        if (k >= 0) {
            r->psi_full_avg10 = script[k].psi;
            r->mem_available = script[k].avail;
            return;
        }
    }
    r->psi_full_avg10 = 0;
    r->psi_full_total = 0;
    r->mem_available = SIZE_MAX;
    FILE *f = fopen("/proc/pressure/memory", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof line, f)) {
            double v;
            unsigned long long total;
            const int n = sscanf(line, "full avg10=%lf avg60=%*f avg300=%*f total=%llu", &v, &total);
            if (n >= 1) r->psi_full_avg10 = v;
            if (n == 2) r->psi_full_total = total;
        }
        fclose(f);
    }
    f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof line, f)) {
            unsigned long long kb;
            if (sscanf(line, "MemAvailable: %llu", &kb) == 1) { r->mem_available = (size_t)kb << 10; break; }
        }
        fclose(f);
    }
    gov_apply_cgroup(r);
}
