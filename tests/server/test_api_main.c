// The API with the stand-in engine, for tests/server/test_api_client.py. The engine's log goes to stderr.
// Options: --port N --unix PATH --queue N --load-ms N --host ADDR --api-key-file FILE --allow-open-bind 1 --context N
//          --trim none|any|points (what the stand-in engine can do with its state; default any) --max-points N
//          --key-file PATH (the first line of the file is part of the stand-in's state key, read each time)
//          --max-prompt-bytes N --max-prompt-tokens N (the prompt cap of api_set_limits; 0 for the defaults)
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api.h"
#include "engine_stub.h"

static volatile sig_atomic_t stop;

static void on_signal(int sig) { (void)sig; stop = 1; }

// The first line of the file. The key is never printed.
static const char *read_key(const char *path) {
    static char key[512];
    FILE *f = fopen(path, "r");
    if (!f) return NULL;
    if (!fgets(key, sizeof key, f)) key[0] = 0;
    fclose(f);
    key[strcspn(key, "\r\n")] = 0;
    return key;
}

int main(int argc, char **argv) {
    srv_config cfg;
    srv_config_defaults(&cfg);
    engine_stub_options opt = {.log = stderr};
    int queue = 4, no_web = 0;
    long long max_prompt_bytes = 0, max_prompt_tokens = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--port")) cfg.port = atoi(v);
        else if (!strcmp(k, "--unix")) cfg.unix_path = v;
        else if (!strcmp(k, "--queue")) queue = atoi(v);
        else if (!strcmp(k, "--load-ms")) opt.load_ms = atoi(v);
        else if (!strcmp(k, "--context")) opt.context = atoi(v);
        else if (!strcmp(k, "--trim")) opt.trim = v;
        else if (!strcmp(k, "--max-points")) opt.max_points = atoi(v);
        else if (!strcmp(k, "--key-file")) opt.key_file = v;
        else if (!strcmp(k, "--max-prompt-bytes")) max_prompt_bytes = atoll(v);
        else if (!strcmp(k, "--max-prompt-tokens")) max_prompt_tokens = atoll(v);
        else if (!strcmp(k, "--host")) cfg.host = v;
        else if (!strcmp(k, "--allow-open-bind")) cfg.allow_open_bind = atoi(v);
        else if (!strcmp(k, "--no-web")) no_web = atoi(v) != 0;
        else if (!strcmp(k, "--api-key-file")) {
            if (!(cfg.api_key = read_key(v))) {
                fprintf(stderr, "error: cannot read the key file %s\n", v);
                return 1;
            }
        }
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
    if (a) {
        api_set_limits(a, max_prompt_bytes, max_prompt_tokens);
        api_set_web(a, !no_web);
    }
    cfg.web_enabled = !no_web;
    cfg.handler = api_handle;
    cfg.user = a;
    cfg.observe = api_observe;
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
