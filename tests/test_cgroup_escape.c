// The governor's cgroup limits when the process's cgroup path leaves the cgroup namespace (a container). Fake trees, no model.
//   host (default): the host's cgroup tree is mounted (mountinfo says a cgroup2 mount whose root is /../../..). The namespace root is hostmount/a/b/c (the test's nsroot
//     is a symlink to it, so both have one inode), the own cgroup is /../../x.slice/s.scope, i.e. hostmount/a/x.slice/s.scope. The limits of the own cgroup and of its
//     ancestors are read: the own cgroup 8 GiB with 2 GiB used, x.slice 6 GiB with 3 GiB used: the limit is 6 GiB and the room 3 GiB. The old rule (the namespace root only)
//     would give 16 GiB and 12 GiB.
//   nohost: no such mount. The limit of the namespace root (16 GiB, room 12) is used and the path is reported as hidden, with one warning.
// Usage: test_cgroup_escape WORKDIR [nohost]
#define _GNU_SOURCE
#include "governor.h"

#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#define GIB ((size_t)1 << 30)

static void mk(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void mk(const char *fmt, ...) {
    char p[4400];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(p, sizeof p, fmt, ap);
    va_end(ap);
    mkdir(p, 0777);
}

static void wr(const char *dir, const char *name, const char *text) {
    char p[4400];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "w");
    assert(f);
    fputs(text, f);
    fputc('\n', f);
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_cgroup_escape WORKDIR [nohost]\n"); return 1; }
    const int nohost = argc > 2 && !strcmp(argv[2], "nohost");
    const int laterdots = argc > 2 && !strcmp(argv[2], "laterdots");
    const int dotname = argc > 2 && !strcmp(argv[2], "dotname");
    char w[4096], d[4300];
    mkdir(argv[1], 0777);
    if (!realpath(argv[1], w)) { perror("realpath"); return 1; } // absolute: the symlink and the mountinfo line must not depend on the working directory
    mk("%s/hostmount", w); mk("%s/hostmount/a", w); mk("%s/hostmount/a/b", w); mk("%s/hostmount/a/b/c", w);
    mk("%s/hostmount/a/x.slice", w); mk("%s/hostmount/a/x.slice/s.scope", w);
    snprintf(d, sizeof d, "%s/hostmount/a/b/c", w);
    wr(d, "memory.current", "4294967296");
    wr(d, "memory.max", "17179869184");
    snprintf(d, sizeof d, "%s/hostmount/a/x.slice", w);
    wr(d, "memory.current", "3221225472");
    wr(d, "memory.max", "6442450944");
    snprintf(d, sizeof d, "%s/hostmount/a/x.slice/s.scope", w);
    wr(d, "memory.current", "2147483648");
    wr(d, "memory.max", "8589934592");
    char ns[4200], target[4300], mi[4200], root[4200];
    snprintf(ns, sizeof ns, "%s/nsroot", w);
    snprintf(target, sizeof target, "%s/hostmount/a/b/c", w);
    unlink(ns);
    assert(symlink(target, ns) == 0);
    snprintf(mi, sizeof mi, "%s/mountinfo", w);
    FILE *f = fopen(mi, "w");
    assert(f);
    fprintf(f, "30 25 0:5 / /proc rw - proc proc rw\n");
    if (!nohost) fprintf(f, "40 35 0:32 /../../.. %s/hostmount rw,nosuid shared:1 - cgroup2 cgroup2 rw\n", w);
    fclose(f);
    snprintf(root, sizeof root, "%s/unused-root", w);
    mkdir(root, 0777);
    if (dotname) { // a host cgroup whose name starts with ".." is a host path: read under the root, not hidden
        char dn[4300];
        snprintf(dn, sizeof dn, "%s/..foo", root);
        mkdir(dn, 0777);
        wr(dn, "memory.current", "1073741824");
        wr(dn, "memory.max", "2147483648");
        setenv("SLUICE_TEST_CGROUP_ROOT", root, 1);
        setenv("SLUICE_TEST_CGROUP_REL", "/..foo", 1);
        assert(gov_cgroup_hidden() == 0 && gov_cgroup_limit() == 2 * GIB && gov_cgroup_room() == GIB && "a name that starts with .. is a host path");
        puts("cgroup escape (..foo): a host cgroup named ..foo is read as a host path");
        puts("test_cgroup_escape: PASS");
        return 0;
    }
    setenv("SLUICE_TEST_CGROUP_ROOT", root, 1); // the hook that selects the test mode; the namespace root's own limits are in nsroot
    if (laterdots) { // a later ".." component is not resolved: /../../x.slice/../s.scope would name hostmount/a/s.scope, which exists here, and must NOT be read from the host tree
        mk("%s/hostmount/a/s.scope", w);
        snprintf(d, sizeof d, "%s/hostmount/a/s.scope", w);
        wr(d, "memory.current", "0");
        wr(d, "memory.max", "1073741824");
        wr(root, "memory.current", "4294967296");
        wr(root, "memory.max", "17179869184");
        setenv("SLUICE_TEST_CGROUP_REL", "/../../x.slice/../s.scope", 1);
        setenv("SLUICE_TEST_CGROUP_ROOT", root, 1);
        setenv("SLUICE_TEST_CGROUP_NSROOT", ns, 1);
        setenv("SLUICE_TEST_CGROUP_MOUNTINFO", mi, 1);
        assert(gov_cgroup_hidden() == 1 && gov_cgroup_limit() == 16 * GIB && "a later .. component: hidden, the namespace root's limit, not the 1 GiB of the directory it would name");
        puts("cgroup escape (later ..): not resolved, hidden");
        puts("test_cgroup_escape: PASS");
        return 0;
    }
    setenv("SLUICE_TEST_CGROUP_REL", "/../../x.slice/s.scope", 1);
    setenv("SLUICE_TEST_CGROUP_NSROOT", ns, 1);
    setenv("SLUICE_TEST_CGROUP_MOUNTINFO", mi, 1);
    if (nohost) {
        wr(root, "memory.current", "4294967296");
        wr(root, "memory.max", "17179869184");
        assert(gov_cgroup_hidden() == 1 && "no host tree: the path is hidden");
        assert(gov_cgroup_limit() == 16 * GIB && gov_cgroup_room() == 12 * GIB && "the limit of the namespace root is used");
        puts("cgroup escape (no host tree): hidden, the namespace root's limit, one warning");
    } else {
        // Regression test: a cgroup relative path of >= 512 bytes must not be truncated (cg_find used rel[512] before 7bf358ae).
        // Fork BEFORE the parent calls gov_cgroup_hidden(), so the child starts with cg_n uninitialized (-1).
        char lroot[4200], cur[4400], lrel[1024];
        snprintf(lroot, sizeof lroot, "%s/longroot", w);
        mkdir(lroot, 0777);
        wr(lroot, "memory.current", "1073741824");
        wr(lroot, "memory.max", "17179869184"); // 16 GiB at the root: truncation above byte 512 would miss the leaf limit below
        lrel[0] = 0;
        snprintf(cur, sizeof cur, "%s", lroot);
        char seg[100];
        memset(seg, 'c', 88);
        seg[88] = 0;
        for (int i = 0; i < 6; i++) {
            size_t len = strlen(lrel);
            snprintf(lrel + len, sizeof lrel - len, "/%s_%d", seg, i);
            len = strlen(cur);
            snprintf(cur + len, sizeof cur - len, "/%s_%d", seg, i);
            mkdir(cur, 0777);
        }
        assert(strlen(lrel) >= 512);
        assert(strlen(lroot) + strlen(lrel) < 1090);
        wr(cur, "memory.current", "2147483648"); // 2 GiB
        wr(cur, "memory.max", "5368709120");     // 5 GiB -> room 3 GiB
        fflush(stdout);
        pid_t pid = fork();
        assert(pid >= 0);
        if (pid == 0) {
            setenv("SLUICE_TEST_CGROUP_ROOT", lroot, 1);
            setenv("SLUICE_TEST_CGROUP_REL", lrel, 1);
            unsetenv("SLUICE_TEST_CGROUP_NSROOT");
            unsetenv("SLUICE_TEST_CGROUP_MOUNTINFO");
            assert(gov_cgroup_hidden() == 0);
            assert(gov_cgroup_limit() == 5 * GIB && "a cgroup path >= 512 bytes reads the leaf's own memory.max");
            assert(gov_cgroup_room() == 3 * GIB && "a cgroup path >= 512 bytes reads the leaf's own room");
            _exit(0);
        }
        int status = 0;
        assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
        puts("cgroup long path (>= 512 bytes): the leaf's own limit and room are read");

        assert(gov_cgroup_hidden() == 0 && "the host tree is found: not hidden");
        assert(gov_cgroup_limit() == 6 * GIB && "the smallest limit of the own cgroup and its ancestors: x.slice 6 GiB");
        assert(gov_cgroup_room() == 3 * GIB && "the smallest room: x.slice 6 - 3 GiB");
        puts("cgroup escape (host tree): the limits of the own cgroup and its ancestors are read");
    }
    puts("test_cgroup_escape: PASS");
    return 0;
}
