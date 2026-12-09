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
#include <pwd.h>
#include <stdint.h>
#include <sys/prctl.h>
#include <strings.h>
#include <sys/syscall.h>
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

// Other daemons with powers: those whose socket does not belong to root are named here.
static const char *const other_sockets[] = {"/run/nvidia-persistenced/socket"};

// Under these directories sockets stay as they are: name lookups, user records, the journal, and what is handled on its
// own (the system's bus, the users' runtime directories).
static const char *const kept_dirs[] = {"/run/dbus",  "/run/user",  "/run/systemd/resolve", "/run/systemd/userdb",
                                        "/run/systemd/journal", "/run/uuidd", "/run/nscd"};

static void mask(void *user, const char *path, int is_dir);

// Every socket of root's below dir is covered: a daemon of root's that listens (snapd, lxd-installer, multipathd, polkit's
// helper, ...) would do for the caller what the sandbox does not let it do itself.
static void cover_root_sockets(words *a, const char *dir, int depth) {
    DIR *d = opendir(dir);
    struct dirent *e;
    while (d && (e = readdir(d))) {
        char path[4200];
        struct stat st;
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..") ||
            snprintf(path, sizeof path, "%s/%s", dir, e->d_name) >= (int)sizeof path || lstat(path, &st))
            continue;
        if (S_ISDIR(st.st_mode)) {
            size_t i = 0;
            while (i < sizeof kept_dirs / sizeof *kept_dirs && strcmp(path, kept_dirs[i])) i++;
            if (i == sizeof kept_dirs / sizeof *kept_dirs && depth < 4) cover_root_sockets(a, path, depth + 1);
        } else if (S_ISSOCK(st.st_mode) && st.st_uid == 0) {
            // the sockets directly in these two are covered with the system's services
            if (strcmp(dir, "/run/systemd") && strcmp(dir, "/run/systemd/netif")) mask(a, path, 0);
        }
    }
    if (d) closedir(d);
}

// ---- abstract unix sockets
//
// They have no file, so no mount can hide them, and with the network shared they are all in reach (an X display listens on
// one). Landlock can shut them off (its "scope", ABI 6, Linux 6.12), but a Landlock rule also forbids mounting: it must be
// set after bwrap has built the sandbox. So bwrap starts this very program again (run_helper), which sets the rule and then
// starts the command. Without ABI 6 the command gets no network instead, and so no abstract sockets either.

#define HELPER "--sluice-sandbox-exec"
#define HELPER_FD 3                  // the program itself, open
#define LANDLOCK_VERSION_FLAG 1u     // LANDLOCK_CREATE_RULESET_VERSION
#define LANDLOCK_SCOPE_ABSTRACT 1ull  // LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET

int run_network_off(void) {
    if (getenv("SLUICE_TEST_AGENT_NO_LANDLOCK")) return 1;  // for the test: as on an older kernel
    return syscall(SYS_landlock_create_ruleset, NULL, 0, LANDLOCK_VERSION_FLAG) < 6;
}

void run_helper(int argc, char **argv) {
    if (argc < 3 || strcmp(argv[1], HELPER)) return;
    close(HELPER_FD);
    const int fault = getenv("SLUICE_TEST_AGENT_LANDLOCK_FAILS") != NULL;  // for the test: the rule cannot be set
    struct {
        uint64_t handled_access_fs, handled_access_net, scoped;
    } attr = {0, 0, LANDLOCK_SCOPE_ABSTRACT};
    const long rules = syscall(SYS_landlock_create_ruleset, &attr, sizeof attr, 0);
    if (rules < 0 || fault || prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) || syscall(SYS_landlock_restrict_self, (int)rules, 0)) {
        fprintf(stderr, "sluice-agent: abstract sockets cannot be shut off, so the command is not run: %s\n", strerror(errno));
        _exit(126);
    }
    close((int)rules);
    execvp(argv[2], argv + 2);
    fprintf(stderr, "sluice-agent: %s: %s\n", argv[2], strerror(errno));
    _exit(127);
}

static int within(const char *path, const char *dir);

// ---- the user's home
//
// No command sees it: it is an empty folder of the sandbox's own, with the project put back at its place if it is inside.
// The user may list folders of it for reading (a toolchain, say). What is secret, holds a secret place or lies in one cannot
// be listed, and secret files inside what is listed are covered.

#define MAX_HOME_READ 32

static const char *const secret_places[] = {
    ".ssh",          ".gnupg",          ".config/gh",             ".aws",            ".azure",
    ".kube",         ".docker",         ".netrc",                 ".git-credentials", ".config/sluice",
    ".cache/huggingface", ".local/share/keyrings", ".password-store", ".mozilla",     ".config/chromium",
    ".config/google-chrome"};

static struct {
    char *real, *rel;  // the path with links resolved, and the same below the home folder
} listed[MAX_HOME_READ];
static size_t n_listed;
static char listed_text[2048];

// the real home folders: HOME, and the one of the user's account if that is another
static size_t home_folders(char out[2][4096]) {
    const struct passwd *pw = getpwuid(geteuid());
    const char *given[2] = {getenv("HOME"), pw ? pw->pw_dir : NULL};
    size_t n = 0;
    for (int i = 0; i < 2; i++) {
        struct stat st;
        char *real = given[i] && given[i][0] == '/' ? realpath(given[i], NULL) : NULL;
        // "/" as a home would hide the whole system
        if (real && strcmp(real, "/") && !stat(real, &st) && S_ISDIR(st.st_mode) && strlen(real) < sizeof out[0] &&
            (!n || strcmp(real, out[0])))
            memcpy(out[n++], real, strlen(real) + 1);
        free(real);
    }
    return n;
}

// 1 if a is b or is inside it, by whole names and whatever the case
static int inside(const char *a, const char *b) {
    const size_t n = strlen(b);
    return !strncasecmp(a, b, n) && (!a[n] || a[n] == '/');
}

static int refuse(char *err, size_t errn, const char *path, const char *why) {
    snprintf(err, errn, "%.300s cannot be opened to commands: %s", *path ? path : "an empty name", why);
    return -1;
}

int run_home_read(const char *path, char *err, size_t errn) {
    char homes[2][4096], full[8192];
    const size_t n = home_folders(homes);
    const char *home = getenv("HOME");
    if (path[0] == '~' && (!path[1] || path[1] == '/') && home)
        snprintf(full, sizeof full, "%s%s", home, path + 1);
    else if (path[0] == '/')
        snprintf(full, sizeof full, "%s", path);
    else
        return refuse(err, errn, path, "give it as ~/... or as an absolute path");
    char *real = realpath(full, NULL);
    if (!real) return refuse(err, errn, path, strerror(errno));
    const char *rel = NULL;  // below the nearest home folder that holds it
    int rc = 0;
    for (size_t h = 0; !rc && h < n; h++) {
        if (within(homes[h], real)) rc = refuse(err, errn, path, "it is, or holds, a whole home folder");
        if (rc || !within(real, homes[h]) || !real[strlen(homes[h])]) continue;
        const char *below = real + strlen(homes[h]) + 1;
        // judged against every home folder that holds it
        for (size_t i = 0; !rc && i < sizeof secret_places / sizeof *secret_places; i++)
            if (inside(below, secret_places[i]) || inside(secret_places[i], below))
                rc = refuse(err, errn, path, "it is, holds or lies in a place for secrets");
        if (!rel || strlen(below) < strlen(rel)) rel = below;
    }
    if (!rc && !rel) rc = refuse(err, errn, path, "it is not inside your home folder");
    if (!rc && agent_secret_name(rel)) rc = refuse(err, errn, path, "its name is secret by the read tools' rules");
    if (!rc && n_listed == MAX_HOME_READ) rc = refuse(err, errn, path, "too many are listed");
    if (!rc) {
        listed[n_listed].real = strdup(real);
        listed[n_listed].rel = strdup(rel);
        if (listed[n_listed].real && listed[n_listed].rel) {
            const size_t at = strlen(listed_text);
            snprintf(listed_text + at, sizeof listed_text - at, "%s~/%s", at ? ", " : "", rel);
            n_listed++;
        } else {
            rc = refuse(err, errn, path, "memory is short");
        }
    }
    free(real);
    return rc;
}

const char *run_home_listed(void) { return listed_text; }

void run_home_forget(void) {
    while (n_listed) {
        n_listed--;
        free(listed[n_listed].real);
        free(listed[n_listed].rel);
    }
    *listed_text = 0;
}

static void mask(void *user, const char *path, int is_dir);

// 0, or -1: the project holds a home folder, or what was listed cannot be gone through for secrets
static int hide_home(words *a, const char *project, char *err, size_t errn) {
    char homes[2][4096];
    const size_t n = home_folders(homes);
    for (size_t i = 0; i < n; i++)
        if (!strcmp(project, "/") || within(homes[i], project)) {
            snprintf(err, errn, "the project folder holds your home folder, which no command sees: nothing is run there");
            return -1;
        }
    // the outer one first, if one is inside the other
    for (size_t i = 0; i < n; i++) {
        const size_t k = n == 2 && within(homes[0], homes[1]) ? 1 - i : i;
        add3(a, "--perms", "0700", NULL);
        add3(a, "--tmpfs", homes[k], NULL);
    }
    for (size_t i = 0; i < n_listed; i++) {
        char *now = realpath(listed[i].real, NULL);
        const int same = now && !strcmp(now, listed[i].real);  // not swapped for a link meanwhile
        free(now);
        if (!same) continue;
        struct stat st;
        add3(a, "--ro-bind", listed[i].real, listed[i].real);
        if (!stat(listed[i].real, &st) && S_ISDIR(st.st_mode)) {
            if (agent_secrets_under(listed[i].real, listed[i].rel, mask, a)) {
                snprintf(err, errn, "~/%.200s is too large to be gone through for secret files: list a smaller folder",
                         listed[i].rel);
                return -1;
            }
            char cargo[4200];  // cargo keeps its token under a name the rules do not know
            snprintf(cargo, sizeof cargo, "%s/credentials.toml", listed[i].real);
            if (!access(cargo, F_OK)) mask(a, cargo, 0);
        }
    }
    return 0;
}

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
// user_bus, the session bus is put back, by which systemctl --user and busctl --user work. 1 if it was.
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
    cover_root_sockets(a, "/run", 0);
    cover_root_sockets(a, "/var/snap", 0);
    for (size_t i = 0; i < sizeof other_sockets / sizeof *other_sockets; i++)
        if (!access(other_sockets[i], F_OK)) mask(a, other_sockets[i], 0);
    if (!user_bus || !own) return 0;
    // The session bus alone. systemctl is told to use it rather than the manager's own socket, which would need the
    // manager's process in sight; so the command keeps a process list of its own.
    char path[4200], address[4300];
    snprintf(path, sizeof path, "%s/bus", own);
    if (access(path, F_OK)) return 0;
    add3(a, "--ro-bind", path, path);
    snprintf(address, sizeof address, "unix:path=%s", path);
    add3(a, "--setenv", "DBUS_SESSION_BUS_ADDRESS", address);
    add3(a, "--setenv", "SYSTEMCTL_FORCE_BUS", "1");
    return 1;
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
    if (hide_home(a, project, err, errn)) return -1;
    add3(a, "--bind", project, project);  // after the home folder, which it may be inside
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
    // Own process and IPC namespaces, always: the rest of the machine's processes cannot be seen, and when bwrap ends,
    // however it ends, every process of the command ends with it, also one that has left its parents.
    add(a, "--unshare-pid");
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
    const int net_off = run_network_off();
    if (net_off) add(a, "--unshare-net");
    if (getenv("SLUICE_TEST_AGENT_LANDLOCK_FAILS")) add3(a, "--setenv", "SLUICE_TEST_AGENT_LANDLOCK_FAILS", "1");
    add(a, "--");
    if (!net_off) add3(a, "/proc/self/fd/3", HELPER, NULL);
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

// Reads the output until the command has ended; kills it when the time is up or the caller says stop.
static void follow(const run_options *o, run_result *res, pid_t pid, int fd) {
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

// self: this program, open, for the helper inside the sandbox; or -1
static int spawn(pid_t *pid, int out, int self, words *argv, words *env) {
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
        if (!rc && self >= 0) rc = posix_spawn_file_actions_adddup2(&files, self, HELPER_FD);
        // nothing of the agent's goes along
        if (!rc) rc = posix_spawn_file_actions_addclosefrom_np(&files, self >= 0 ? HELPER_FD + 1 : 3);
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
    const int grant_user = opt->approved && opt->grant_user_bus, grant_system = opt->approved && opt->grant_system_bus;
    const int want_bus = grant_user || (c->cls == CMD_ALLOWED && c->user_bus);
    const int want_system = grant_system || (c->cls == CMD_ALLOWED && c->system_bus);
    if (!sandbox(&argv, &env, bwrap, c, want_bus, want_system, &bound, &system_bound, err, errn)) {
        pid_t pid;
        if (argv.failed || env.failed) {
            snprintf(err, errn, "out of memory");
        } else if (pipe2(fds, O_CLOEXEC)) {
            snprintf(err, errn, "cannot make a pipe: %s", strerror(errno));
        } else {
            const int net_off = run_network_off();
            const int self = net_off ? -1 : open("/proc/self/exe", O_RDONLY | O_CLOEXEC);
            int e = net_off || self >= 0 ? spawn(&pid, fds[1], self, &argv, &env) : errno;
            if (self >= 0) close(self);
            close(fds[1]);
            if (e) {
                snprintf(err, errn, "cannot start the sandbox: %s", strerror(e));
            } else {
                fcntl(fds[0], F_SETFL, O_NONBLOCK);
                res->network_off = net_off;
                res->granted_user_bus = grant_user;
                res->granted_system_bus = grant_system;
                res->user_bus = bound;
                res->system_bus = system_bound;
                follow(opt, res, pid, fds[0]);
                rc = 0;
            }
            close(fds[0]);
        }
    }
    words_free(&argv);
    words_free(&env);
    return rc;
}
