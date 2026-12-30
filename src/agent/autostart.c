// Transparent local sluice-server auto-start and clean teardown for sluice-agent.
#define _GNU_SOURCE
#include "autostart.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "catalog.h"
#include "client.h"
#include "term.h"

#define AUTOSTART_POLL_MS 100
#define AUTOSTART_TIMEOUT_MS 600000
#define AUTOSTART_STOP_MS 3000
#define AUTOSTART_LOG_TAIL 2048

static _Atomic pid_t g_fatal_pgid;
static _Atomic int g_fatal_sock_set;
static char g_fatal_sock[108];

static volatile sig_atomic_t g_start_int;

static void on_start_sig(int sig) {
    (void)sig;
    g_start_int = 1;
}

static long long mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

void agent_server_fatal_kill(void) {
    const pid_t pgid = atomic_load_explicit(&g_fatal_pgid, memory_order_acquire);
    if (pgid > 0) kill(-pgid, SIGTERM);
    if (atomic_load_explicit(&g_fatal_sock_set, memory_order_acquire) && g_fatal_sock[0])
        unlink(g_fatal_sock);
}

static void fatal_arm(pid_t pgid, const char *sock_path) {
    snprintf(g_fatal_sock, sizeof g_fatal_sock, "%s", sock_path ? sock_path : "");
    atomic_store_explicit(&g_fatal_sock_set, g_fatal_sock[0] != 0, memory_order_release);
    atomic_store_explicit(&g_fatal_pgid, pgid, memory_order_release);
    term_set_fatal_hook(agent_server_fatal_kill);
}

static void fatal_disarm(void) {
    term_set_fatal_hook(NULL);
    atomic_store_explicit(&g_fatal_pgid, 0, memory_order_release);
    atomic_store_explicit(&g_fatal_sock_set, 0, memory_order_release);
    g_fatal_sock[0] = 0;
}

int agent_engine_flags_any(const agent_engine_flags *f) {
    if (!f) return 0;
    return f->config_path || f->no_config || f->model_explicit || f->ctx_size || f->batch_size || f->threads ||
           f->cpus || f->no_pin || f->cpu || f->gpu || f->cache_mib || f->draft_max || f->draft_model ||
           f->ngram_table || f->preset || f->temp || f->top_p || f->top_k || f->min_p || f->presence_penalty ||
           f->think || f->effort || f->n_lora > 0 || f->steer || f->steer_scale || f->steer_mode ||
           f->steer_layers || f->mem_target_gib || f->idle_release || f->idle_floor_mib || f->grow_background ||
           f->preload_hot || f->restore_points_mib;
}

void agent_engine_flags_free(agent_engine_flags *f) {
    if (!f) return;
    free(f->lora);
    f->lora = NULL;
    f->n_lora = 0;
}

static void cleanup_paths(agent_server *as) {
    if (as->sock_path[0]) unlink(as->sock_path);
    if (as->log_path[0]) unlink(as->log_path);
    as->sock_path[0] = 0;
    as->log_path[0] = 0;
    as->pid = 0;
    as->pgid = 0;
    as->active = 0;
    fatal_disarm();
}

void agent_server_stop(agent_server *as) {
    if (!as || !as->active) return;
    const pid_t pid = as->pid;
    const pid_t pgid = as->pgid > 0 ? as->pgid : pid;
    if (pid > 0) {
        if (kill(-pgid, SIGTERM) < 0 && errno != ESRCH) kill(pid, SIGTERM);
        const long long deadline = mono_ms() + AUTOSTART_STOP_MS;
        int reaped = 0;
        for (;;) {
            int st = 0;
            const pid_t r = waitpid(pid, &st, WNOHANG);
            if (r == pid || (r < 0 && errno == ECHILD)) {
                reaped = 1;
                break;
            }
            if (r < 0 && errno == EINTR) continue;
            if (mono_ms() >= deadline) break;
            usleep(25000);
        }
        if (!reaped) {
            if (kill(-pgid, SIGKILL) < 0 && errno != ESRCH) kill(pid, SIGKILL);
            for (;;) {
                int st = 0;
                const pid_t r = waitpid(pid, &st, 0);
                if (r == pid || (r < 0 && errno == ECHILD)) break;
                if (r < 0 && errno == EINTR) continue;
                break;
            }
        }
    }
    cleanup_paths(as);
}

static int file_exists_regular(const char *path) {
    struct stat st;
    return path && *path && stat(path, &st) == 0 && S_ISREG(st.st_mode) && access(path, R_OK) == 0;
}

static int validate_model_ready(const agent_engine_flags *flags, char *err, size_t errn) {
    if (flags && flags->no_config) {
        if (!flags->model_explicit || !flags->model || !*flags->model) {
            snprintf(err, errn, "--no-config requires a model path (-m/--model or positional argument)");
            return -1;
        }
        return 0;
    }
    char cfg_path[PATH_MAX], cfg_err[512] = "";
    int is_explicit = 0;
    if (dl_config_resolve_path(flags ? flags->config_path : NULL, cfg_path, sizeof cfg_path, &is_explicit, cfg_err,
                               sizeof cfg_err) != 0) {
        if (is_explicit) {
            snprintf(err, errn, "%s", cfg_err[0] ? cfg_err : "cannot read config.json");
            return -1;
        }
        if (!flags || !flags->model_explicit || !flags->model || !*flags->model) {
            snprintf(err, errn,
                     "no running sluice-server found and no config.json found (pass --url, --config, or a model path)");
            return -1;
        }
        return 0;
    }
    dl_catalog cat;
    memset(&cat, 0, sizeof cat);
    if (dl_catalog_load(cfg_path, &cat, cfg_err, sizeof cfg_err) != 0) {
        snprintf(err, errn, "invalid config %s: %s", cfg_path, cfg_err);
        return -1;
    }
    const char *eff = (flags && flags->model_explicit && flags->model && *flags->model) ? flags->model : cat.default_model;
    if (!eff || !*eff) {
        dl_catalog_free(&cat);
        snprintf(err, errn, "no model specified and default_model is empty in %s", cfg_path);
        return -1;
    }
    const dl_entry *e = dl_catalog_find(&cat, eff);
    if (e) {
        char mpath[PATH_MAX];
        if (dl_resolve_entry_path(&cat, e, NULL, mpath, sizeof mpath) != 0 || !file_exists_regular(mpath)) {
            snprintf(err, errn, "model '%s' is not downloaded (run: sluice-download %s)", eff, eff);
            dl_catalog_free(&cat);
            return -1;
        }
        if (e->table && *e->table && (!flags || !flags->ngram_table)) {
            const dl_entry *te = dl_catalog_find(&cat, e->table);
            if (te) {
                char tpath[PATH_MAX];
                if (dl_resolve_entry_path(&cat, te, NULL, tpath, sizeof tpath) != 0 || !file_exists_regular(tpath)) {
                    snprintf(err, errn, "model '%s' needs n-gram table '%s' which is not downloaded (run: sluice-download %s)",
                             eff, e->table, e->table);
                    dl_catalog_free(&cat);
                    return -1;
                }
            }
        }
    }
    dl_catalog_free(&cat);
    return 0;
}

static int ensure_private_dir(const char *dir, char *err, size_t errn) {
    if (mkdir(dir, 0700) == 0) return 0;
    if (errno != EEXIST) {
        snprintf(err, errn, "cannot create runtime directory %s: %s", dir, strerror(errno));
        return -1;
    }
    struct stat st;
    if (lstat(dir, &st) != 0 || !S_ISDIR(st.st_mode)) {
        snprintf(err, errn, "runtime path %s exists and is not a directory", dir);
        return -1;
    }
    if (st.st_uid != getuid()) {
        snprintf(err, errn, "runtime directory %s is not owned by the current user", dir);
        return -1;
    }
    return 0;
}

static int make_session_paths(agent_server *as, char *err, size_t errn) {
    char dir[512];
    char cand[512];
    const long pid = (long)getpid();
    const char *run = getenv("XDG_RUNTIME_DIR");
    int chosen = 0;
    if (run && run[0] == '/') {
        const int dn = snprintf(dir, sizeof dir, "%s/sluice", run);
        const int sn = snprintf(cand, sizeof cand, "%s/session-%ld.sock", dir, pid);
        if (dn > 0 && (size_t)dn < sizeof dir && sn > 0 && (size_t)sn < sizeof as->sock_path) {
            if (ensure_private_dir(dir, err, errn) == 0) chosen = 1;
        }
    }
    if (!chosen) {
        const int dn = snprintf(dir, sizeof dir, "/tmp/sluice-%lu", (unsigned long)getuid());
        const int sn = snprintf(cand, sizeof cand, "%s/session-%ld.sock", dir, pid);
        if (dn < 0 || (size_t)dn >= sizeof dir || sn < 0 || (size_t)sn >= sizeof as->sock_path) {
            snprintf(err, errn, "session socket path is too long");
            return -1;
        }
        if (ensure_private_dir(dir, err, errn) != 0) return -1;
    }
    const int written = snprintf(as->sock_path, sizeof as->sock_path, "%s/session-%ld.sock", dir, pid);
    if (written < 0 || (size_t)written >= sizeof as->sock_path) {
        snprintf(err, errn, "session socket path is too long");
        return -1;
    }
    const int ln = snprintf(as->log_path, sizeof as->log_path, "%s/session-%ld.log", dir, pid);
    if (ln < 0 || (size_t)ln >= sizeof as->log_path) {
        snprintf(err, errn, "session log path is too long");
        return -1;
    }
    return 0;
}

static void find_server_bin(char *out, size_t out_size) {
    const char *env_bin = getenv("SLUICE_TEST_AGENT_SERVER_BIN");
    if (env_bin && *env_bin) {
        snprintf(out, out_size, "%s", env_bin);
        return;
    }
    char exe[PATH_MAX];
    const ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n > 0) {
        exe[n] = 0;
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = 0;
            char cand[PATH_MAX];
            const int cn = snprintf(cand, sizeof cand, "%s/sluice-server", exe);
            if (cn > 0 && (size_t)cn < sizeof cand && access(cand, X_OK) == 0) {
                snprintf(out, out_size, "%s", cand);
                return;
            }
        }
    }
    snprintf(out, out_size, "sluice-server");
}

static void arg_push(char ***argv, size_t *n, size_t *cap, const char *s) {
    if (*n + 2 > *cap) {
        const size_t ncap = *cap ? *cap * 2 : 32;
        char **p = realloc(*argv, ncap * sizeof *p);
        if (!p) return;
        *argv = p;
        *cap = ncap;
    }
    (*argv)[(*n)++] = (char *)s;
    (*argv)[*n] = NULL;
}

static char **build_server_argv(const char *bin, const char *sock_path, const agent_engine_flags *f) {
    char **argv = NULL;
    size_t n = 0, cap = 0;
    arg_push(&argv, &n, &cap, bin);
    arg_push(&argv, &n, &cap, "--unix");
    arg_push(&argv, &n, &cap, sock_path);
    if (!f) return argv;
    if (f->config_path) { arg_push(&argv, &n, &cap, "--config"); arg_push(&argv, &n, &cap, f->config_path); }
    if (f->no_config) arg_push(&argv, &n, &cap, "--no-config");
    if (f->model_explicit && f->model && *f->model) {
        arg_push(&argv, &n, &cap, "-m");
        arg_push(&argv, &n, &cap, f->model);
    }
    if (f->ctx_size) { arg_push(&argv, &n, &cap, "-c"); arg_push(&argv, &n, &cap, f->ctx_size); }
    if (f->batch_size) { arg_push(&argv, &n, &cap, "-b"); arg_push(&argv, &n, &cap, f->batch_size); }
    if (f->threads) { arg_push(&argv, &n, &cap, "-t"); arg_push(&argv, &n, &cap, f->threads); }
    if (f->cpus) { arg_push(&argv, &n, &cap, "--cpus"); arg_push(&argv, &n, &cap, f->cpus); }
    if (f->no_pin) arg_push(&argv, &n, &cap, "--no-pin");
    if (f->cpu) arg_push(&argv, &n, &cap, "--cpu");
    if (f->gpu) arg_push(&argv, &n, &cap, "--gpu");
    if (f->cache_mib) { arg_push(&argv, &n, &cap, "--cache-mib"); arg_push(&argv, &n, &cap, f->cache_mib); }
    if (f->draft_max) { arg_push(&argv, &n, &cap, "--draft-max"); arg_push(&argv, &n, &cap, f->draft_max); }
    if (f->draft_model) { arg_push(&argv, &n, &cap, "--draft-model"); arg_push(&argv, &n, &cap, f->draft_model); }
    if (f->ngram_table) { arg_push(&argv, &n, &cap, "--ngram-table"); arg_push(&argv, &n, &cap, f->ngram_table); }
    const char *preset = f->preset ? f->preset : f->default_preset;
    if (preset && *preset) { arg_push(&argv, &n, &cap, "-P"); arg_push(&argv, &n, &cap, preset); }
    if (f->temp) { arg_push(&argv, &n, &cap, "--temp"); arg_push(&argv, &n, &cap, f->temp); }
    if (f->top_p) { arg_push(&argv, &n, &cap, "--top-p"); arg_push(&argv, &n, &cap, f->top_p); }
    if (f->top_k) { arg_push(&argv, &n, &cap, "--top-k"); arg_push(&argv, &n, &cap, f->top_k); }
    if (f->min_p) { arg_push(&argv, &n, &cap, "--min-p"); arg_push(&argv, &n, &cap, f->min_p); }
    if (f->presence_penalty) { arg_push(&argv, &n, &cap, "--presence-penalty"); arg_push(&argv, &n, &cap, f->presence_penalty); }
    if (f->think) { arg_push(&argv, &n, &cap, "--think"); arg_push(&argv, &n, &cap, f->think); }
    if (f->effort) { arg_push(&argv, &n, &cap, "--effort"); arg_push(&argv, &n, &cap, f->effort); }
    for (size_t i = 0; i < f->n_lora; i++) {
        arg_push(&argv, &n, &cap, "--lora");
        arg_push(&argv, &n, &cap, f->lora[i]);
    }
    if (f->steer) { arg_push(&argv, &n, &cap, "--steer"); arg_push(&argv, &n, &cap, f->steer); }
    if (f->steer_scale) { arg_push(&argv, &n, &cap, "--steer-scale"); arg_push(&argv, &n, &cap, f->steer_scale); }
    if (f->steer_mode) { arg_push(&argv, &n, &cap, "--steer-mode"); arg_push(&argv, &n, &cap, f->steer_mode); }
    if (f->steer_layers) { arg_push(&argv, &n, &cap, "--steer-layers"); arg_push(&argv, &n, &cap, f->steer_layers); }
    if (f->mem_target_gib) { arg_push(&argv, &n, &cap, "--mem-target-gib"); arg_push(&argv, &n, &cap, f->mem_target_gib); }
    if (f->idle_release) { arg_push(&argv, &n, &cap, "--idle-release"); arg_push(&argv, &n, &cap, f->idle_release); }
    if (f->idle_floor_mib) { arg_push(&argv, &n, &cap, "--idle-floor-mib"); arg_push(&argv, &n, &cap, f->idle_floor_mib); }
    if (f->grow_background) { arg_push(&argv, &n, &cap, "--grow-background"); arg_push(&argv, &n, &cap, f->grow_background); }
    if (f->preload_hot) { arg_push(&argv, &n, &cap, "--preload-hot"); arg_push(&argv, &n, &cap, f->preload_hot); }
    if (f->restore_points_mib) {
        arg_push(&argv, &n, &cap, "--restore-points-mib");
        arg_push(&argv, &n, &cap, f->restore_points_mib);
    }
    return argv;
}

static char *read_log_tail(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return NULL;
    }
    off_t len = st.st_size;
    off_t off = 0;
    if (len > AUTOSTART_LOG_TAIL) {
        off = len - AUTOSTART_LOG_TAIL;
        len = AUTOSTART_LOG_TAIL;
    }
    char *raw = malloc((size_t)len + 1);
    if (!raw) {
        close(fd);
        return NULL;
    }
    ssize_t got = pread(fd, raw, (size_t)len, off);
    close(fd);
    if (got <= 0) {
        free(raw);
        return NULL;
    }
    while (got > 0 && (raw[got - 1] == '\n' || raw[got - 1] == '\r' || raw[got - 1] == ' ')) got--;
    raw[got] = 0;
    char *clean = term_clean(raw, (size_t)got, 1, 0);
    free(raw);
    return clean;
}

static int health_ok(const endpoint *ep, int timeout_s) {
    char *body = NULL;
    size_t len = 0;
    char why[128] = "";
    const int st = agent_get(ep, NULL, "/health", timeout_s, &body, &len, why, sizeof why);
    free(body);
    return st == 200;
}

static void show_loading(int tty, int *shown) {
    if (!tty || *shown) return;
    fputs("\rStarting sluice-server...", stderr);
    fflush(stderr);
    *shown = 1;
}

static void clear_loading(int tty, int *shown) {
    if (!tty || !*shown) return;
    fputs("\r\033[2K", stderr);
    fflush(stderr);
    *shown = 0;
}

int agent_server_ensure(agent_server *as, const char *url, const agent_engine_flags *flags,
                        const volatile sig_atomic_t *interrupted, char *err, size_t errn) {
    memset(as, 0, sizeof *as);
    if (err && errn) err[0] = 0;

    // Case 1: explicit --url / --port — never auto-start or stop.
    if (url && *url) return endpoint_parse(&as->ep, url, err, errn);

    // Case 2: no URL and no config/model/engine overrides — reuse running default server.sock if healthy.
    if (!agent_engine_flags_any(flags)) {
        endpoint probe;
        char perr[256] = "";
        if (endpoint_parse(&probe, NULL, perr, sizeof perr) == 0 && access(probe.path, F_OK) == 0 &&
            health_ok(&probe, 1)) {
            as->ep = probe;
            return 0;
        }
    }

    // Case 3: auto-start a private sluice-server on a session-scoped Unix socket.
    if (validate_model_ready(flags, err, errn) != 0) return -1;
    if (make_session_paths(as, err, errn) != 0) return -1;
    unlink(as->sock_path);

    char bin[PATH_MAX];
    find_server_bin(bin, sizeof bin);
    char **sargv = build_server_argv(bin, as->sock_path, flags);
    if (!sargv) {
        cleanup_paths(as);
        snprintf(err, errn, "out of memory");
        return -1;
    }

    const int log_fd = open(as->log_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (log_fd < 0) {
        free(sargv);
        const int e = errno;
        cleanup_paths(as);
        snprintf(err, errn, "cannot create server log %s: %s", as->log_path, strerror(e));
        return -1;
    }

    char unix_url[128];
    snprintf(unix_url, sizeof unix_url, "unix:%s", as->sock_path);
    endpoint probe;
    if (endpoint_parse(&probe, unix_url, err, errn) != 0) {
        close(log_fd);
        free(sargv);
        cleanup_paths(as);
        return -1;
    }

    const pid_t parent_pid = getpid();
    const pid_t pid = fork();
    if (pid < 0) {
        const int e = errno;
        close(log_fd);
        free(sargv);
        cleanup_paths(as);
        snprintf(err, errn, "cannot start sluice-server (fork failed): %s", strerror(e));
        return -1;
    }
    if (pid == 0) {
        setpgid(0, 0);
        prctl(PR_SET_PDEATHSIG, SIGTERM);
        if (getppid() != parent_pid) _exit(1);
        const int devnull = open("/dev/null", O_RDWR | O_CLOEXEC);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            dup2(devnull, STDOUT_FILENO);
            if (devnull > STDERR_FILENO) close(devnull);
        }
        dup2(log_fd, STDERR_FILENO);
        if (log_fd > STDERR_FILENO) close(log_fd);
        if (strchr(bin, '/'))
            execv(bin, sargv);
        else
            execvp(bin, sargv);
        dprintf(STDERR_FILENO, "sluice-agent: failed to execute %s: %s\n", bin, strerror(errno));
        _exit(127);
    }

    close(log_fd);
    free(sargv);
    setpgid(pid, pid);
    as->active = 1;
    as->pid = pid;
    as->pgid = pid;
    fatal_arm(pid, as->sock_path);

    g_start_int = 0;
    struct sigaction sa, old_int, old_term;
    memset(&sa, 0, sizeof sa);
    sigemptyset(&sa.sa_mask);
    sa.sa_handler = on_start_sig;
    sigaction(SIGINT, &sa, &old_int);
    sigaction(SIGTERM, &sa, &old_term);

    const int tty = isatty(STDERR_FILENO);
    int shown = 0;
    const long long deadline = mono_ms() + AUTOSTART_TIMEOUT_MS;
    int rc = -1;

    for (;;) {
        if (g_start_int || (interrupted && *interrupted)) {
            clear_loading(tty, &shown);
            agent_server_stop(as);
            snprintf(err, errn, "cancelled while starting sluice-server");
            rc = -2;
            break;
        }
        int status = 0;
        const pid_t w = waitpid(pid, &status, WNOHANG);
        if (w == pid) {
            clear_loading(tty, &shown);
            char *tail = read_log_tail(as->log_path);
            if (WIFEXITED(status)) {
                if (tail && *tail)
                    snprintf(err, errn, "sluice-server exited with status %d: %s", WEXITSTATUS(status), tail);
                else
                    snprintf(err, errn, "sluice-server exited with status %d", WEXITSTATUS(status));
            } else if (WIFSIGNALED(status)) {
                if (tail && *tail)
                    snprintf(err, errn, "sluice-server died on signal %d: %s", WTERMSIG(status), tail);
                else
                    snprintf(err, errn, "sluice-server died on signal %d", WTERMSIG(status));
            } else {
                snprintf(err, errn, "sluice-server exited unexpectedly");
            }
            free(tail);
            cleanup_paths(as);
            rc = -1;
            break;
        }
        if (access(as->sock_path, F_OK) == 0 && health_ok(&probe, 1)) {
            clear_loading(tty, &shown);
            if (as->log_path[0]) {
                unlink(as->log_path);
                as->log_path[0] = 0;
            }
            as->ep = probe;
            rc = 0;
            break;
        }
        if (mono_ms() >= deadline) {
            clear_loading(tty, &shown);
            char *tail = read_log_tail(as->log_path);
            if (tail && *tail)
                snprintf(err, errn, "sluice-server did not become ready in time: %s", tail);
            else
                snprintf(err, errn, "sluice-server did not become ready in time");
            free(tail);
            agent_server_stop(as);
            rc = -1;
            break;
        }
        show_loading(tty, &shown);
        usleep(AUTOSTART_POLL_MS * 1000);
    }

    sigaction(SIGINT, &old_int, NULL);
    sigaction(SIGTERM, &old_term, NULL);
    return rc;
}
