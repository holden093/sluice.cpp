// A tiny server on the transport, for tests/server/test_server_client.py. Routes:
//   GET /hello         "hi\n"
//   POST /echo         the body back, the method in X-Method
//   GET /sse           three events, then the end
//   GET /hang          a stream with one event that never ends; its cancel is counted
//   GET /defer         answered 50 ms later, from the loop
//   GET /cancelled     how many requests ended before their answer
// Anything else is 404 in the contract's error shape.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "json.h"
#include "server.h"

static volatile sig_atomic_t stop;
static int cancelled;
static srv_conn *deferred;
static long long deferred_due;

static void on_signal(int sig) { (void)sig; stop = 1; }

static long long now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

static void on_cancel(void *user) {
    cancelled++;
    if (user && deferred == user) deferred = NULL;
}

static void handle(srv_conn *c, const srv_request *r, void *user) {
    (void)user;
    if (!strcmp(r->target, "/hello")) {
        srv_respond(c, 200, "text/plain", NULL, "hi\n", 3);
    } else if (!strcmp(r->target, "/echo")) {
        char extra[64];
        snprintf(extra, sizeof extra, "X-Method: %.20s\r\n", r->method);
        srv_respond(c, 200, "application/octet-stream", extra, r->body, r->body_len);
    } else if (!strcmp(r->target, "/sse")) {
        srv_sse_start(c);
        srv_sse_send(c, NULL, "{\"n\":1}");
        srv_sse_send(c, "status", "two\nlines");
        srv_sse_send(c, NULL, "[DONE]");
        srv_sse_end(c);
    } else if (!strcmp(r->target, "/hang")) {
        srv_on_close(c, on_cancel, NULL);
        srv_sse_start(c);
        srv_sse_send(c, NULL, "start");
    } else if (!strcmp(r->target, "/defer") && !deferred) {
        deferred = c;
        deferred_due = now_ms() + 50;
        srv_on_close(c, on_cancel, c);
    } else if (!strcmp(r->target, "/cancelled")) {
        char text[32];
        int n = snprintf(text, sizeof text, "%d\n", cancelled);
        srv_respond(c, 200, "text/plain", NULL, text, (size_t)n);
    } else {
        srv_respond_error(c, 404, "not_found", "No such endpoint.", "See the list of endpoints.");
    }
}

int main(int argc, char **argv) {
    srv_config cfg;
    srv_config_defaults(&cfg);
    cfg.handler = handle;
    for (int i = 1; i + 1 < argc; i += 2) {
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--host")) cfg.host = v;
        else if (!strcmp(k, "--port")) cfg.port = atoi(v);
        else if (!strcmp(k, "--unix")) cfg.unix_path = v;
        else if (!strcmp(k, "--keepalive-ms")) cfg.sse_keepalive_ms = atoi(v);
        else if (!strcmp(k, "--max-body")) cfg.max_body_bytes = (size_t)atoll(v);
        else {
            fprintf(stderr, "unknown option %s\n", k);
            return 2;
        }
    }
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    char err[512];
    srv *s = srv_create(&cfg, err, sizeof err);
    if (!s) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    printf("listening %d\n", srv_tcp_port(s));
    fflush(stdout);
    int rc = 0;
    while (!stop) {
        if (srv_poll(s, deferred ? 10 : 100) != 0) {
            rc = 1;
            break;
        }
        if (deferred && now_ms() >= deferred_due) {
            srv_conn *c = deferred;
            deferred = NULL;
            srv_respond(c, 200, "text/plain", NULL, "later\n", 6);
        }
    }
    srv_destroy(s);
    return rc;
}
