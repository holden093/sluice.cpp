// The server core (src/server/) with the real engine (bridge/engine_real.c) on a model file, for tests/engine_real/test_api_real.py: the loop of tests/server/test_api_main.c, whose
// stand-in engine is replaced. Options: --model FILE (required) --port N --unix PATH --queue N --context N --batch N --threads N --cache-mib N --ascii-only 1 --delay-ms N
// (the last two are test-only: docs/dev/testing.md). The program also ends when its standard input reaches end of file: under an emulator a signal sent to the launcher does not
// always reach it, closing the pipe always does. The engine's log goes to stderr. Not the server program (sluice-server is M2p-c).
#include <poll.h>
#include <signal.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api.h"
#include "engine_real.h"

static volatile sig_atomic_t stop;
static void on_signal(int sig) { (void)sig; stop = 1; }

int main(int argc, char **argv) {
    srv_config cfg;
    srv_config_defaults(&cfg);
    engine_real_options o = {.log = stderr, .tokenize_threads = 2};
    o.open = (engine_open_opts){.no_config = 1, .n_ctx = 1024, .n_ubatch = 16, .n_threads = 2, .given = 1u << PK_CACHE_MIB, .flag = {[PK_CACHE_MIB] = 64}};
    int queue = 4;
    for (int i = 1; i + 1 < argc; i += 2) {
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--model")) o.open.model = v;
        else if (!strcmp(k, "--port")) cfg.port = atoi(v);
        else if (!strcmp(k, "--unix")) cfg.unix_path = v;
        else if (!strcmp(k, "--queue")) queue = atoi(v);
        else if (!strcmp(k, "--context")) o.open.n_ctx = atoi(v);
        else if (!strcmp(k, "--batch")) o.open.n_ubatch = atoi(v);
        else if (!strcmp(k, "--threads")) o.open.n_threads = atoi(v);
        else if (!strcmp(k, "--cache-mib")) o.open.flag[PK_CACHE_MIB] = atof(v);
        else if (!strcmp(k, "--ascii-only")) o.test_ascii_only = atoi(v);
        else if (!strcmp(k, "--delay-ms")) o.test_delay_ms = atoi(v);
        else { fprintf(stderr, "unknown option %s\n", k); return 2; }
    }
    if (!o.open.model) { fprintf(stderr, "--model FILE is required\n"); return 2; }
    setvbuf(stderr, NULL, _IOLBF, 0);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    char err[512] = "cannot create the engine";
    engine *e = engine_real_create(&o, err, sizeof err);
    api *a = e ? api_create(e, queue) : NULL;
    cfg.handler = api_handle;
    cfg.user = a;
    cfg.observe = api_observe;
    srv *s = a ? srv_create(&cfg, err, sizeof err) : NULL;
    int rc = 1;
    if (!s) fprintf(stderr, "error: %s\n", err);
    else {
        srv_watch(s, engine_fd(e));
        printf("listening %d\n", srv_tcp_port(s));
        fflush(stdout);
        rc = 0;
        while (!stop) {
            int wait = api_wait_ms(a);
            if (srv_poll(s, wait < 0 || wait > 100 ? 100 : wait) != 0) { rc = 1; break; }
            api_pump(a);
            struct pollfd in = {.fd = 0, .events = POLLIN};
            char b;
            if (poll(&in, 1, 0) == 1 && (in.revents & (POLLIN | POLLHUP)) && read(0, &b, 1) == 0) stop = 1; // the test closed our standard input
        }
    }
    srv_destroy(s);
    if (e) engine_destroy(e);
    api_destroy(a);
    return rc;
}
