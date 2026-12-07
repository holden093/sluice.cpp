// The API with the stand-in engine, for tests/server/test_api_client.py. The engine's log goes to stderr.
// Options: --port N --unix PATH --queue N --load-ms N
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api.h"
#include "engine_stub.h"

static volatile sig_atomic_t stop;

static void on_signal(int sig) { (void)sig; stop = 1; }

int main(int argc, char **argv) {
    srv_config cfg;
    srv_config_defaults(&cfg);
    engine_stub_options opt = {.log = stderr};
    int queue = 4;
    for (int i = 1; i + 1 < argc; i += 2) {
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--port")) cfg.port = atoi(v);
        else if (!strcmp(k, "--unix")) cfg.unix_path = v;
        else if (!strcmp(k, "--queue")) queue = atoi(v);
        else if (!strcmp(k, "--load-ms")) opt.load_ms = atoi(v);
        else {
            fprintf(stderr, "unknown option %s\n", k);
            return 2;
        }
    }
    setvbuf(stderr, NULL, _IOLBF, 0);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    engine *e = engine_stub_create(&opt);
    api *a = e ? api_create(e, queue) : NULL;
    cfg.handler = api_handle;
    cfg.user = a;
    char err[512] = "cannot create the engine";
    srv *s = a ? srv_create(&cfg, err, sizeof err) : NULL;
    int rc = 1;
    if (!s) {
        fprintf(stderr, "error: %s\n", err);
    } else {
        srv_watch(s, engine_fd(e));
        printf("listening %d\n", srv_tcp_port(s));
        fflush(stdout);
        rc = 0;
        while (!stop) {
            int wait = api_wait_ms(a);
            // a limit so that a signal that arrives just before poll() is seen
            if (srv_poll(s, wait < 0 || wait > 100 ? 100 : wait) != 0) {
                rc = 1;
                break;
            }
            api_pump(a);
        }
    }
    srv_destroy(s);
    if (e) engine_destroy(e);
    api_destroy(a);
    return rc;
}
