#define _GNU_SOURCE
#include "run.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "paths.h"

typedef struct {
    char **v;
    size_t n, cap;
    int failed;
} words;

static void add(words *w, const char *s) {
    if (w->n + 2 > w->cap) {
        size_t cap = w->cap ? 2 * w->cap : 64;
        char **v = realloc(w->v, cap * sizeof *v);
        if (!v) {
            w->failed = 1;
            return;
        }
        w->v = v;
        w->cap = cap;
    }
    char *copy = strdup(s);
    if (!copy) {
        w->failed = 1;
        return;
    }
    w->v[w->n++] = copy;
    w->v[w->n] = NULL;
}

static void add3(words *w, const char *a, const char *b, const char *c) {
    add(w, a);
    if (b) add(w, b);
    if (c) add(w, c);
}

static void words_free(words *w) {
    for (size_t i = 0; i < w->n; i++) free(w->v[i]);
    free(w->v);
}

static void mask(void *user, const char *path, int is_dir) {
    if (is_dir)
        add3(user, "--tmpfs", path, NULL);
    else
        add3(user, "--ro-bind", "/dev/null", path);
}

// PATH without relative entries and without entries in the project, where the model could put programs of its own
static void search_path(char *out, size_t n) {
    const char *path = getenv("PATH");
    if (!path) path = "/usr/local/bin:/usr/bin:/bin";
    const char *project = agent_project();
    size_t len = strlen(project), at = 0;
    *out = 0;
    while (*path) {
        size_t k = strcspn(path, ":");
        char dir[4096];
        if (k && k < sizeof dir && path[0] == '/') {
            memcpy(dir, path, k);
            dir[k] = 0;
            char *real = realpath(dir, NULL);
            const char *d = real ? real : dir;
            int inside = !strncmp(d, project, len) && (!d[len] || d[len] == '/');
            free(real);
            if (!inside && at + k + 2 < n) at += (size_t)snprintf(out + at, n - at, "%s%s", at ? ":" : "", dir);
        }
        path += k + (path[k] == ':');
    }
    if (!at) snprintf(out, n, "/usr/bin:/bin");
}

// the environment of the sandbox: these four, nothing else
static void environment(words *env) {
    char path[8192], line[8300];
    search_path(path, sizeof path);
    snprintf(line, sizeof line, "PATH=%s", path);
    add(env, line);
    static const char *const names[] = {"HOME", "LANG", "TERM"};
    for (size_t i = 0; i < 3; i++) {
        const char *v = getenv(names[i]);
        if (v && (size_t)snprintf(line, sizeof line, "%s=%s", names[i], v) < sizeof line) add(env, line);
    }
}

// The daemons whose sockets give more than the user's own rights to whoever may talk to them.
static const char *const daemon_sockets[] = {"/run/docker.sock",
                                             "/var/run/docker.sock",
                                             "/run/podman",
                                             "/run/containerd",
                                             "/run/libvirt",
                                             "/var/snap/lxd/common/lxd/unix.socket",
                                             "/var/lib/lxd/unix.socket",
                                             "/var/lib/incus/unix.socket"};

static int within(const char *path, const char *dir) {
    const size_t n = strlen(dir);
    return !strncmp(path, dir, n) && (!path[n] || path[n] == '/');
}

#define SYSTEM_BUS "/run/dbus/system_bus_socket"

// Covers the sockets directly in a directory.
static void cover_sockets(words *a, const char *dir) {
    DIR *d = opendir(dir);
    struct dirent *e;
    while (d && (e = readdir(d))) {
        char path[4200];
        struct stat st;
        snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
        if (!lstat(path, &st) && S_ISSOCK(st.st_mode)) mask(a, path, 0);
    }
    if (d) closedir(d);
}

// The system's services: their bus (polkit lets a user at the machine reboot or suspend it without a password) and the
// sockets by which systemd's own parts take the same requests. With system_bus the bus's socket alone is put back. 1 if
// it was. The name lookups, user records and journal sockets below /run/systemd stay.
static int close_system(words *a, int system_bus) {
    static const char *const bus_dirs[] = {"/run/dbus", "/var/run/dbus"};
    char first[4096] = "";
    for (int i = 0; i < 2; i++) {
        char *real = realpath(bus_dirs[i], NULL);
        if (real && strcmp(real, first) && strlen(real) < sizeof first) {
            add3(a, "--tmpfs", real, NULL);
            if (!*first) memcpy(first, real, strlen(real) + 1);
        }
        free(real);
    }
    cover_sockets(a, "/run/systemd");
    cover_sockets(a, "/run/systemd/netif");
    if (!system_bus || access(SYSTEM_BUS, F_OK)) return 0;
    add3(a, "--ro-bind", SYSTEM_BUS, SYSTEM_BUS);
    return 1;
}

// The user's runtime directories: /run/user/UID, and XDG_RUNTIME_DIR if it is a private directory of the user's. own gets
// the one that holds the service bus. Returns how many.
static int runtime_dirs(char dirs[2][4096], const char **own) {
    char usual[64];
    snprintf(usual, sizeof usual, "/run/user/%u", (unsigned)geteuid());
    const char *candidates[2] = {getenv("XDG_RUNTIME_DIR"), usual};
    int n = 0;
    *own = NULL;
    for (int i = 0; i < 2; i++) {
        struct stat st;
        char *real = candidates[i] && candidates[i][0] == '/' ? realpath(candidates[i], NULL) : NULL;
        if (real && !stat(real, &st) && S_ISDIR(st.st_mode) && st.st_uid == geteuid() && !(st.st_mode & 077) &&
            strlen(real) < sizeof dirs[0] && (!n || strcmp(real, dirs[0]))) {
            memcpy(dirs[n], real, strlen(real) + 1);
            if (!*own) *own = dirs[n];
            n++;
        }
        free(real);
    }
    return n;
}

// Closes the ways to other programs of the machine that would run things outside the sandbox: the runtime directory (the
// user's service manager, session bus, rootless containers, key agents) and the sockets of container daemons. With
// user_bus, the two sockets by which systemctl --user and busctl --user work are put back. 1 if they were.
static int close_ways_out(words *a, char dirs[2][4096], int n, const char *own, int user_bus) {
    for (int i = 0; i < n; i++) add3(a, "--tmpfs", dirs[i], NULL);
    char done[sizeof daemon_sockets / sizeof *daemon_sockets][256];
    size_t covered = 0;
    for (size_t i = 0; i < sizeof daemon_sockets / sizeof *daemon_sockets; i++) {
        struct stat st;
        char *real = realpath(daemon_sockets[i], NULL);  // fails for what is not there or cannot be reached anyway
        size_t k = 0;
        while (real && k < covered && strcmp(done[k], real)) k++;
        if (real && k == covered && strlen(real) < sizeof done[0] && !stat(real, &st)) {
            memcpy(done[covered++], real, strlen(real) + 1);
            mask(a, real, S_ISDIR(st.st_mode));
        }
        free(real);
    }
    if (!user_bus || !own) return 0;
    static const char *const sockets[] = {"bus", "systemd/private"};
    int bound = 0;
    for (int i = 0; i < 2; i++) {
        char path[4200];
        snprintf(path, sizeof path, "%s/%s", own, sockets[i]);
        if (access(path, F_OK)) continue;
        add3(a, "--ro-bind", path, path);
        if (!i) {
            char address[4300];
            snprintf(address, sizeof address, "unix:path=%s", path);
            add3(a, "--setenv", "DBUS_SESSION_BUS_ADDRESS", address);
        }
        bound = 1;
    }
    return bound;
}

// bound and system_bound get whether the user's and the system's bus are in the sandbox
static int sandbox(words *a, const words *env, const char *bwrap, const command *c, int want_bus, int want_system,
                   int *bound, int *system_bound, char *err, size_t errn) {
    const char *project = agent_project();
    add(a, bwrap);
    add3(a, "--ro-bind", "/", "/");
    add3(a, "--dev", "/dev", NULL);
    add3(a, "--proc", "/proc", NULL);
    add3(a, "--tmpfs", "/tmp", NULL);
    add3(a, "--bind", project, project);
    char dirs[2][4096];
    const char *own;
    const int n_dirs = runtime_dirs(dirs, &own);
    for (int i = 0; i < n_dirs; i++)
        if (within(project, dirs[i])) {
            snprintf(err, errn, "the project is inside the user's runtime directory, which commands do not get to see");
            return -1;
        }
    // A command that runs without a question must not come by a secret, however it looks for files: they are covered.
    if (c->cls == CMD_ALLOWED && agent_secrets_each(mask, a)) {
        snprintf(err, errn, "the project is too large to cover its secret files: approve the command as a shell command");
        return -1;
    }
    add3(a, "--chdir", project, NULL);
    // own process and IPC namespaces: the rest of the machine's processes cannot be seen, and all of the command's die.
    // systemctl --user cannot work from a process namespace of its own (it must see the manager's process), and a command
    // with the user's bus can do as it likes anyway: it shares the machine's.
    const int shared = want_bus && own;
    if (!shared) add(a, "--unshare-pid");
    add(a, "--unshare-ipc");
    add3(a, "--die-with-parent", "--new-session", NULL);
    add3(a, "--cap-drop", "ALL", NULL);
    add(a, "--clearenv");
    for (size_t i = 0; i < env->n; i++) {
        const char *eq = strchr(env->v[i], '=');
        char name[16];
        snprintf(name, sizeof name, "%.*s", (int)(eq - env->v[i]), env->v[i]);
        add3(a, "--setenv", name, eq + 1);
    }
    *system_bound = close_system(a, want_system);
    *bound = close_ways_out(a, dirs, n_dirs, own, want_bus);
    if (*bound) add3(a, "--setenv", "XDG_RUNTIME_DIR", own);
    add(a, "--");
    if (c->cls == CMD_ALLOWED) {
        for (int i = 0; i < c->argc; i++) add(a, c->argv[i]);
    } else {
        add3(a, "/bin/sh", "-c", c->line);
    }
    return 0;
}

static long long now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

static void deliver(const run_options *o, run_result *res, size_t cap, const char *p, size_t n) {
    size_t before = res->bytes;
    res->bytes += n;
    if (before < cap && o->output) o->output(o->user, p, n < cap - before ? n : cap - before);
    if (res->bytes > cap && !res->truncated) {
        res->truncated = 1;
        char note[80];
        int len = snprintf(note, sizeof note, "\n[output truncated after %zu bytes]\n", cap);
        if (o->output) o->output(o->user, note, (size_t)len);
    }
}

// Kills a process and all that descend from it, for a command that shares the machine's processes. A process whose
// parents have already ended is no longer found.
static void kill_tree(pid_t root_pid) {
    enum { MAX_TREE = 4096 };
    static pid_t tree[MAX_TREE];
    size_t n = 1;
    tree[0] = root_pid;
    kill(root_pid, SIGSTOP);
    for (size_t before = 0; before != n;) {  // until a round finds nothing new
        before = n;
        DIR *d = opendir("/proc");
        struct dirent *e;
        while (d && (e = readdir(d)) && n < MAX_TREE) {
            char path[300], line[600];
            const pid_t pid = (pid_t)atoi(e->d_name);
            if (pid <= 1) continue;
            snprintf(path, sizeof path, "/proc/%d/stat", (int)pid);
            FILE *f = fopen(path, "r");
            if (!f) continue;
            const char *end = fgets(line, sizeof line, f) ? strrchr(line, ')') : NULL;
            fclose(f);
            int parent = 0;
            if (!end || sscanf(end + 1, " %*c %d", &parent) != 1) continue;
            size_t i = 0, k = 0;
            while (i < n && tree[i] != (pid_t)parent) i++;
            while (k < n && tree[k] != pid) k++;
            if (i < n && k == n) {
                kill(pid, SIGSTOP);  // so that it makes no more while the rest are looked for
                tree[n++] = pid;
            }
        }
        if (d) closedir(d);
    }
    for (size_t i = 0; i < n; i++) kill(tree[i], SIGKILL);
}

// Reads the output until the command has ended; kills it when the time is up or the caller says stop.
static void follow(const run_options *o, run_result *res, pid_t pid, int fd, int shared_pids) {
    const size_t cap = o->max_output ? o->max_output : RUN_MAX_OUTPUT;
    const long long end = now_ms() + 1000LL * (o->timeout_s > 0 ? o->timeout_s : RUN_TIMEOUT_S);
    long long drain_until = 0;  // set once the command has ended
    int status = 0, open = 1, killed = 0;
    char buf[8192];
    while (open || !drain_until) {
        struct pollfd p = {.fd = open ? fd : -1, .events = POLLIN};
        poll(&p, 1, open ? 100 : 10);
        while (open) {
            ssize_t n = read(fd, buf, sizeof buf);
            if (n > 0)
                deliver(o, res, cap, buf, (size_t)n);
            else if (!n || (errno != EAGAIN && errno != EINTR))
                open = 0;
            if (n <= 0 || (!killed && now_ms() >= end)) break;
        }
        if (!drain_until && waitpid(pid, &status, WNOHANG) == pid) drain_until = now_ms() + 500;
        if (drain_until && now_ms() >= drain_until) break;
        if (!drain_until && !killed) {
            if (o->stop && o->stop(o->user)) res->cancelled = 1;
            if (now_ms() >= end) res->timed_out = 1;
            if (res->cancelled || res->timed_out) {
                // bwrap's death ends its namespace, and with it every process of the command (--die-with-parent)
                killed = 1;
                if (shared_pids) kill_tree(pid);
                kill(-pid, SIGKILL);
                kill(pid, SIGKILL);
            }
        }
    }
    if (killed) {
        res->exit_code = -1;
        res->signal = SIGKILL;
    } else if (WIFSIGNALED(status)) {
        res->exit_code = -1;
        res->signal = WTERMSIG(status);
    } else {
        res->exit_code = WEXITSTATUS(status);
        // bwrap and the shell report a command ended by signal N as the status 128+N
        if (res->exit_code > 128 && res->exit_code <= 128 + 64) res->signal = res->exit_code - 128;
    }
}

static int spawn(pid_t *pid, int out, words *argv, words *env) {
    posix_spawn_file_actions_t files;
    posix_spawnattr_t attr;
    sigset_t all, none;
    sigfillset(&all);
    sigemptyset(&none);
    int rc = posix_spawn_file_actions_init(&files);
    if (rc) return rc;
    rc = posix_spawnattr_init(&attr);
    if (!rc) {
        rc = posix_spawn_file_actions_addopen(&files, 0, "/dev/null", O_RDONLY, 0);
        if (!rc) rc = posix_spawn_file_actions_adddup2(&files, out, 1);
        if (!rc) rc = posix_spawn_file_actions_adddup2(&files, out, 2);
        if (!rc) rc = posix_spawn_file_actions_addclosefrom_np(&files, 3);  // nothing of the agent's goes along
        if (!rc) rc = posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK);
        if (!rc) rc = posix_spawnattr_setsigdefault(&attr, &all);
        if (!rc) rc = posix_spawnattr_setsigmask(&attr, &none);
        if (!rc) rc = posix_spawn(pid, argv->v[0], &files, &attr, argv->v, env->v);
        posix_spawnattr_destroy(&attr);
    }
    posix_spawn_file_actions_destroy(&files);
    return rc;
}

int command_run(const command *c, const run_options *opt, run_result *res, char *err, size_t errn) {
    memset(res, 0, sizeof *res);
    if (c->cls == CMD_ELEVATED || c->cls == CMD_SECRET) {
        snprintf(err, errn, "%s", c->why);
        return -1;
    }
    if (c->cls != CMD_ALLOWED && !opt->approved) {
        snprintf(err, errn, "the command needs the user's yes: %s", c->why);
        return -1;
    }
    const char *bwrap = opt->bwrap;
    if (!bwrap) bwrap = !access("/usr/bin/bwrap", X_OK) ? "/usr/bin/bwrap" : "/bin/bwrap";
    if (access(bwrap, X_OK)) {
        snprintf(err, errn, "bubblewrap (bwrap) is not installed at %.200s: nothing runs without the sandbox", bwrap);
        return -1;
    }

    words argv = {0}, env = {0};
    environment(&env);
    int rc = -1, fds[2], bound = 0, system_bound = 0;
    const int granted = opt->approved && opt->system_access;
    const int want_bus = granted || (c->cls == CMD_ALLOWED && c->user_bus);
    const int want_system = granted || (c->cls == CMD_ALLOWED && c->system_bus);
    if (!sandbox(&argv, &env, bwrap, c, want_bus, want_system, &bound, &system_bound, err, errn)) {
        pid_t pid;
        if (argv.failed || env.failed) {
            snprintf(err, errn, "out of memory");
        } else if (pipe2(fds, O_CLOEXEC)) {
            snprintf(err, errn, "cannot make a pipe: %s", strerror(errno));
        } else {
            int e = spawn(&pid, fds[1], &argv, &env);
            close(fds[1]);
            if (e) {
                snprintf(err, errn, "cannot start the sandbox: %s", strerror(e));
            } else {
                fcntl(fds[0], F_SETFL, O_NONBLOCK);
                res->system_access = granted;
                res->user_bus = bound;
                res->system_bus = system_bound;
                int shared = 1;
                for (size_t i = 0; i < argv.n; i++) shared &= strcmp(argv.v[i], "--unshare-pid") != 0;
                follow(opt, res, pid, fds[0], shared);
                rc = 0;
            }
            close(fds[0]);
        }
    }
    words_free(&argv);
    words_free(&env);
    return rc;
}
