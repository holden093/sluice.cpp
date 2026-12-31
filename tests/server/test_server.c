// Unit tests of the transport. Server and clients run in this one thread: the test drives srv_poll while its
// nonblocking client sockets send and receive. Usage: test_server <work dir> (created; the Unix sockets go there).
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "json.h"
#include "server.h"
#include "yyjson.h"

static int failures, checks;
static const char *test_name = "";

#define CHECK(x) check((x) != 0, #x, __LINE__)
static int check(int ok, const char *what, int line) {
    checks++;
    if (!ok) {
        failures++;
        printf("FAIL %s: line %d: %s\n", test_name, line, what);
    }
    return ok;
}

static long long now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

// ---- bind() is wrapped (-Wl,--wrap=bind): this test never listens beyond loopback

int __real_bind(int fd, const struct sockaddr *a, socklen_t n);
int __wrap_bind(int fd, const struct sockaddr *a, socklen_t n);

static int open_binds;  // calls that asked for an address other than loopback

// Such an address is counted and replaced by loopback, so the code after bind() still runs.
int __wrap_bind(int fd, const struct sockaddr *a, socklen_t n) {
    if (a->sa_family == AF_INET) {
        struct sockaddr_in v4;
        memcpy(&v4, a, sizeof v4);
        if (ntohl(v4.sin_addr.s_addr) >> 24 != 127) {
            open_binds++;
            v4.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            return __real_bind(fd, (const struct sockaddr *)&v4, sizeof v4);
        }
    } else if (a->sa_family == AF_INET6) {
        struct sockaddr_in6 v6;
        memcpy(&v6, a, sizeof v6);
        if (!IN6_IS_ADDR_LOOPBACK(&v6.sin6_addr)) {
            open_binds++;
            v6.sin6_addr = in6addr_loopback;
            return __real_bind(fd, (const struct sockaddr *)&v6, sizeof v6);
        }
    }
    return __real_bind(fd, a, n);
}

// ---- the server under test

static int n_requests, n_closed;
static srv_conn *held;
static char last_body[4096];
static size_t last_body_len, last_raw_body_len;
static char last_headers[512];

static void on_close(void *user) {
    (void)user;
    n_closed++;
    held = NULL;
}

static void handle(srv_conn *c, const srv_request *r, void *user) {
    (void)user;
    n_requests++;
    last_raw_body_len = r->body_len;
    last_body_len = r->body_len < sizeof last_body - 1 ? r->body_len : sizeof last_body - 1;
    memcpy(last_body, r->body, last_body_len);
    last_body[last_body_len] = 0;
    size_t at = 0;
    last_headers[0] = 0;
    for (size_t i = 0; i < r->n_headers && at < sizeof last_headers; i++)
        at += (size_t)snprintf(last_headers + at, sizeof last_headers - at, "%s=%s;", r->headers[i].name, r->headers[i].value);
    if (!strcmp(r->target, "/hold") || !strcmp(r->target, "/stream")) {
        held = c;
        srv_on_close(c, on_close, NULL);
        if (!strcmp(r->target, "/stream")) srv_sse_start(c);
        return;
    }
    char text[4300];
    int n = snprintf(text, sizeof text, "%s %s [%s]", r->method, r->target, last_body);
    srv_respond(c, 200, "text/plain", NULL, text, (size_t)n);
}

// the short names that the requests of these tests use
static const char *const test_hosts[] = {"x", "y", NULL};

static srv_config test_config(void) {
    srv_config cfg;
    srv_config_defaults(&cfg);
    cfg.port = 0;
    cfg.handler = handle;
    cfg.allowed_hosts = test_hosts;
    cfg.max_header_bytes = 1024;
    cfg.max_body_bytes = 2000;
    return cfg;
}

static srv *start(const srv_config *cfg) {
    char err[512] = "";
    srv *s = srv_create(cfg, err, sizeof err);
    if (!s) printf("  srv_create: %s\n", err);
    n_requests = n_closed = 0;
    held = NULL;
    return s;
}

static void spin(srv *s, int ms) {
    long long end = now_ms() + ms;
    do srv_poll(s, 5);
    while (now_ms() < end);
}

// ---- the client

typedef struct {
    int fd, eof;
    char in[65536];
    size_t len;
} client;

static void cl_open_tcp(client *c, srv *s) {
    memset(c, 0, sizeof *c);
    c->fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons((uint16_t)srv_tcp_port(s))};
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    CHECK(connect(c->fd, (struct sockaddr *)&a, sizeof a) == 0);
    fcntl(c->fd, F_SETFL, O_NONBLOCK);
}

static void cl_read(client *c) {
    while (!c->eof && c->len < sizeof c->in - 1) {
        ssize_t n = recv(c->fd, c->in + c->len, sizeof c->in - 1 - c->len, 0);
        if (n > 0) c->len += (size_t)n;
        else if (n == 0 || (errno != EAGAIN && errno != EINTR)) c->eof = 1;
        else break;
    }
    c->in[c->len] = 0;
}

// Sends everything while the server runs; gives up if the server closes.
static void cl_send(client *c, srv *s, const char *p, size_t n) {
    long long end = now_ms() + 3000;
    while (n && now_ms() < end) {
        ssize_t w = send(c->fd, p, n, MSG_NOSIGNAL);
        if (w > 0) p += w, n -= (size_t)w;
        else if (errno != EAGAIN && errno != EINTR) return;
        srv_poll(s, 1);
        cl_read(c);
    }
}

static void cl_puts(client *c, srv *s, const char *p) { cl_send(c, s, p, strlen(p)); }

static int count(const char *hay, const char *needle) {
    int n = 0;
    for (const char *p = strstr(hay, needle); p; p = strstr(p + 1, needle)) n++;
    return n;
}

// Runs the server until the client has seen `needle` `times` times (needle NULL: until the server closes).
static int cl_wait(client *c, srv *s, const char *needle, int times) {
    long long end = now_ms() + 3000;
    while (now_ms() < end) {
        srv_poll(s, 5);
        cl_read(c);
        if (needle && count(c->in, needle) >= times) return 1;
        if (c->eof) return needle ? 0 : 1;
    }
    return 0;
}

static void cl_close(client *c) { close(c->fd); }

// One request on a fresh connection; the server must answer `status`, with `type` in the error object, and close.
static void expect_error(srv *s, const char *req, size_t n, int status, const char *type, int line) {
    client c;
    cl_open_tcp(&c, s);
    cl_send(&c, s, req, n);
    int closed = cl_wait(&c, s, NULL, 0);
    char want[32];
    snprintf(want, sizeof want, "HTTP/1.1 %d ", status);
    int ok = closed && !strncmp(c.in, want, strlen(want));
    const char *body = strstr(c.in, "\r\n\r\n");
    if (ok && body) {
        yyjson_doc *d = yyjson_read(body + 4, strlen(body + 4), 0);
        yyjson_val *e = d ? yyjson_obj_get(yyjson_doc_get_root(d), "error") : NULL;
        const char *t = yyjson_get_str(yyjson_obj_get(e, "type"));
        ok = t && !strcmp(t, type) && yyjson_get_str(yyjson_obj_get(e, "message")) && yyjson_get_str(yyjson_obj_get(e, "hint"));
        yyjson_doc_free(d);
    } else
        ok = 0;
    if (!check(ok, "error answer and close", line)) printf("  request %.60s\n  got %.200s\n", req, c.in);
    cl_close(&c);
}
#define EXPECT_ERROR(s, req, status, type) expect_error(s, req, strlen(req), status, type, __LINE__)

// ---- the tests

static int connect_unix(const char *path);

static void test_basic_and_keepalive(void) {
    srv_config cfg = test_config();
    srv *s = start(&cfg);
    if (!CHECK(s)) return;
    client c;
    cl_open_tcp(&c, s);
    cl_puts(&c, s, "GET /a HTTP/1.1\r\nHost: x\r\n\r\n");
    CHECK(cl_wait(&c, s, "GET /a []", 1));
    CHECK(strstr(c.in, "Content-Length: 9\r\n") != NULL);
    cl_puts(&c, s, "POST /b HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\nhello");
    CHECK(cl_wait(&c, s, "POST /b [hello]", 1));
    CHECK(!c.eof);
    cl_puts(&c, s, "GET /c HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
    CHECK(cl_wait(&c, s, NULL, 0));
    CHECK(strstr(c.in, "GET /c []") != NULL && strstr(c.in, "Connection: close\r\n") != NULL);
    cl_close(&c);

    cl_open_tcp(&c, s);  // HTTP/1.0 closes by default
    cl_puts(&c, s, "GET /old HTTP/1.0\r\nHost: x\r\n\r\n");
    CHECK(cl_wait(&c, s, NULL, 0));
    CHECK(strstr(c.in, "GET /old []") != NULL);
    cl_close(&c);

    cl_open_tcp(&c, s);  // HEAD: the length, no body
    cl_puts(&c, s, "HEAD /h HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
    CHECK(cl_wait(&c, s, NULL, 0));
    CHECK(strstr(c.in, "Content-Length: 10\r\n") != NULL && strstr(c.in, "HEAD /h") == NULL);
    cl_close(&c);

    cl_open_tcp(&c, s);  // an Upgrade offer is ignored, the request is served
    cl_puts(&c, s, "GET /up HTTP/1.1\r\nHost: x\r\nConnection: Upgrade\r\nUpgrade: h2c\r\n\r\n");
    CHECK(cl_wait(&c, s, "GET /up []", 1));
    cl_close(&c);

    cl_open_tcp(&c, s);  // the handler sees every header, empty values included, on each request of a connection
    cl_puts(&c, s, "GET /h1 HTTP/1.1\r\nX-Empty:\r\nHost: x\r\nA:  b c \r\n\r\n");
    CHECK(cl_wait(&c, s, "GET /h1 []", 1));
    CHECK(!strcmp(last_headers, "X-Empty=;Host=x;A=b c ;") || !strcmp(last_headers, "X-Empty=;Host=x;A=b c;"));
    cl_puts(&c, s, "GET /h2 HTTP/1.1\r\nHost: y\r\n\r\n");
    CHECK(cl_wait(&c, s, "GET /h2 []", 1));
    CHECK(!strcmp(last_headers, "Host=y;"));
    printf("     headers: %s\n", last_headers);
    cl_close(&c);
    srv_destroy(s);
}

// One request with these header lines on fd; returns the status of the answer, 0 for none.
static int status_of(srv *s, int fd, const char *version, const char *headers) {
    client c = {.fd = fd};
    char req[512];
    snprintf(req, sizeof req, "GET /h %s\r\n%sConnection: close\r\n\r\n", version, headers);
    cl_puts(&c, s, req);
    cl_wait(&c, s, NULL, 0);
    int status = 0;
    if (sscanf(c.in, "HTTP/1.1 %d ", &status) != 1) status = 0;
    if (status == 421) {  // the contract's error shape, and a hint that names the setting
        const char *body = strstr(c.in, "\r\n\r\n");
        yyjson_doc *d = body ? yyjson_read(body + 4, strlen(body + 4), 0) : NULL;
        yyjson_val *e = d ? yyjson_obj_get(yyjson_doc_get_root(d), "error") : NULL;
        const char *type = yyjson_get_str(yyjson_obj_get(e, "type")), *hint = yyjson_get_str(yyjson_obj_get(e, "hint"));
        if (!type || strcmp(type, "invalid_request") || !yyjson_get_str(yyjson_obj_get(e, "message")) || !hint ||
            !strstr(hint, "allowed_hosts"))
            status = -421;
        yyjson_doc_free(d);
    }
    cl_close(&c);
    return status;
}

static void expect_host(srv *s, const char *value, int want, int line) {
    client c;
    cl_open_tcp(&c, s);
    char header[300], text[64];
    snprintf(header, sizeof header, "Host: %s\r\n", value);
    // %p in a value stands for the listening port
    const char *at = strstr(value, "%p");
    if (at) snprintf(header, sizeof header, "Host: %.*s%d%s\r\n", (int)(at - value), value, srv_tcp_port(s), at + 2);
    int got = status_of(s, c.fd, "HTTP/1.1", header);
    snprintf(text, sizeof text, "Host '%.30s' gives %d", value, want);
    if (!check(got == want, text, line)) printf("  got %d\n", got);
}
#define EXPECT_HOST(s, value, want) expect_host(s, value, want, __LINE__)

static void test_host(void) {
    srv_config cfg = test_config();
    CHECK(cfg.allowed_hosts == test_hosts);
    cfg.allowed_hosts = NULL;  // the default
    srv *s = start(&cfg);
    if (!CHECK(s)) return;
    static const char *const good[] = {"localhost", "localhost:%p", "LOCALHOST:%p", "LocalHost", "127.0.0.1", "127.0.0.1:%p",
                                       "[::1]", "[::1]:%p", "localhost:%p "};
    for (size_t i = 0; i < sizeof good / sizeof *good; i++) EXPECT_HOST(s, good[i], 200);
    CHECK(n_requests == (int)(sizeof good / sizeof *good));
    n_requests = 0;
    static const char *const bad[] = {"evil.example", "evil.example:%p", "127.0.0.1.evil.example", "localhost.evil.example",
                                      "localhost:9", "localhost:%p0", "localhost:0%p", "localhost:", "127.0.0.1:%p:%p",
                                      "[::1]x", "[::1", "::1", "", "local", "x", "localhost, evil.example",
                                      "user@localhost"};
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) EXPECT_HOST(s, bad[i], 421);
    client c;
    cl_open_tcp(&c, s);  // two Host headers, none (HTTP/1.1): not valid HTTP/1.1, 400
    CHECK(status_of(s, c.fd, "HTTP/1.1", "Host: localhost\r\nHost: localhost\r\n") == 400);
    cl_open_tcp(&c, s);
    CHECK(status_of(s, c.fd, "HTTP/1.1", "") == 400);
    cl_open_tcp(&c, s);  // HTTP/1.0 may leave Host out in general, but not here
    CHECK(status_of(s, c.fd, "HTTP/1.0", "") == 421);
    cl_open_tcp(&c, s);
    CHECK(status_of(s, c.fd, "HTTP/1.0", "Host: localhost\r\n") == 200);
    CHECK(n_requests == 1);
    srv_destroy(s);

    static const char *const extra[] = {"box.lan", "[fd00::2]", NULL};
    cfg.allowed_hosts = extra;
    s = start(&cfg);
    if (!CHECK(s)) return;
    EXPECT_HOST(s, "box.lan", 200);
    EXPECT_HOST(s, "BOX.LAN:%p", 200);
    EXPECT_HOST(s, "[fd00::2]:%p", 200);
    EXPECT_HOST(s, "localhost", 200);
    EXPECT_HOST(s, "box.lan:9", 421);
    EXPECT_HOST(s, "box.lan.evil.example", 421);
    EXPECT_HOST(s, "evil.example", 421);

    // an Origin header (a browser's) must name a local page or an allowed host, over http, on any port
    static const struct {
        const char *origin;
        int want;
    } origins[] = {
        {"http://localhost", 200}, {"http://LocalHost:3000", 200}, {"HTTP://127.0.0.1:9", 200}, {"http://[::1]:65535", 200},
        {"http://box.lan:5", 200}, {"http://[fd00::2]", 200},
        {"http://evil.example", 403}, {"http://localhost.evil.example", 403}, {"http://localhost@evil.example", 403},
        {"https://localhost", 403}, {"null", 403}, {"", 403}, {"localhost", 403}, {"http://", 403},
        {"http://localhost:", 403}, {"http://localhost:65536", 403}, {"http://localhost:80x", 403},
        {"http://localhost/", 403}, {"http://localhost http://evil.example", 403}, {"http://[::1]x", 403},
    };
    for (size_t i = 0; i < sizeof origins / sizeof *origins; i++) {
        client o;
        cl_open_tcp(&o, s);
        char h[200];
        snprintf(h, sizeof h, "Host: localhost\r\nOrigin: %s\r\n", origins[i].origin);
        int got = status_of(s, o.fd, "HTTP/1.1", h);
        if (!check(got == origins[i].want, origins[i].origin, __LINE__)) printf("  got %d\n", got);
    }
    client twice;
    cl_open_tcp(&twice, s);
    CHECK(status_of(s, twice.fd, "HTTP/1.1", "Host: localhost\r\nOrigin: http://localhost\r\nOrigin: http://localhost\r\n") == 403);
    srv_destroy(s);

    cfg.allowed_hosts = NULL;  // the Unix socket takes any Host
    cfg.unix_path = "run/sluice/server.sock";
    mkdir("run", 0700);
    s = start(&cfg);
    if (!CHECK(s)) return;
    CHECK(status_of(s, connect_unix(cfg.unix_path), "HTTP/1.1", "Host: evil.example\r\n") == 200);
    CHECK(status_of(s, connect_unix(cfg.unix_path), "HTTP/1.0", "") == 200);
    CHECK(status_of(s, connect_unix(cfg.unix_path), "HTTP/1.1", "Host: x\r\nOrigin: http://evil.example\r\n") == 200);
    EXPECT_HOST(s, "evil.example", 421);  // TCP of the same server still checks
    srv_destroy(s);
}

// An fd given to srv_watch ends the wait; a target that is not a path is refused (this server is not a proxy).
static void test_watch_and_target(void) {
    srv_config cfg = test_config();
    srv *s = start(&cfg);
    if (!CHECK(s)) return;
    int p[2];
    CHECK(pipe(p) == 0);
    srv_watch(s, p[0]);
    long long t = now_ms();
    srv_poll(s, 50);
    CHECK(now_ms() - t >= 40);
    CHECK(write(p[1], "x", 1) == 1);
    t = now_ms();
    CHECK(srv_poll(s, 2000) == 0 && now_ms() - t < 1000);
    srv_watch(s, -1);
    t = now_ms();
    srv_poll(s, 50);
    CHECK(now_ms() - t >= 40);
    close(p[0]);
    close(p[1]);
    EXPECT_ERROR(s, "GET http://evil.example/a HTTP/1.1\r\nHost: x\r\n\r\n", 400, "invalid_request");
    EXPECT_ERROR(s, "GET http://x/a HTTP/1.1\r\nHost: x\r\n\r\n", 400, "invalid_request");
    EXPECT_ERROR(s, "GET * HTTP/1.1\r\nHost: x\r\n\r\n", 400, "invalid_request");
    CHECK(n_requests == 0);
    client c;
    cl_open_tcp(&c, s);
    cl_puts(&c, s, "OPTIONS * HTTP/1.1\r\nHost: x\r\n\r\n");
    CHECK(cl_wait(&c, s, "OPTIONS * []", 1));
    cl_close(&c);
    srv_destroy(s);
}

static char seen[2048];

static void observe(void *user, const char *target, int status) {
    (void)user;
    size_t n = strlen(seen);
    snprintf(seen + n, sizeof seen - n, "%d %.40s;", status, target);
}

// One request on fd, the whole answer into out.
static void exchange(srv *s, int fd, const char *req, char *out, size_t n) {
    client c = {.fd = fd};
    cl_puts(&c, s, req);
    cl_wait(&c, s, NULL, 0);
    snprintf(out, n, "%.*s", (int)n - 1, c.in);
    cl_close(&c);
}

static int tcp_status(srv *s, const char *head, const char *auth, char *out, size_t n) {
    char req[600];
    snprintf(req, sizeof req, "%s HTTP/1.1\r\nHost: x\r\n%sConnection: close\r\n\r\n", head, auth);
    client c;
    cl_open_tcp(&c, s);
    exchange(s, c.fd, req, out, n);
    int status = 0;
    if (sscanf(out, "HTTP/1.1 %d ", &status) != 1) status = 0;
    return status;
}

static void test_api_key(void) {
    srv_config cfg = test_config();
    cfg.api_key = "s3cret-key";
    cfg.unix_path = "run/sluice/server.sock";
    cfg.observe = observe;
    mkdir("run", 0700);
    srv *s = start(&cfg);
    if (!CHECK(s)) return;
    seen[0] = 0;
    char out[4096];
    static const struct {
        const char *head, *auth;
        int want;
    } cases[] = {
        {"GET /a", "Authorization: Bearer s3cret-key\r\n", 200},
        {"GET /a", "authorization:   bEARER  s3cret-key  \r\n", 200},
        {"GET /health", "", 200}, {"HEAD /health", "", 200}, {"GET /health?x=1", "", 200},
        {"GET /", "", 200}, {"HEAD /", "", 200}, {"GET /?tab=experts", "", 200},
        {"GET /web/app.js", "", 200}, {"HEAD /web/app.css", "", 200},
        {"GET /web/../secret", "", 401}, {"GET /web/%2e%2e/x", "", 401}, {"GET /web/a\\b", "", 401},
        {"POST /", "", 401}, {"GET /webz", "", 401},
        {"GET /health", "Authorization: Bearer wrong\r\n", 200},
        {"GET /a", "", 401}, {"POST /health", "", 401}, {"GET /health/x", "", 401}, {"GET /healthz", "", 401},
        {"OPTIONS /a", "", 401},
        {"GET /a", "Authorization: Bearer wrong-key!\r\n", 401},
        {"GET /a", "Authorization: Bearer s3cret-ke\r\n", 401},
        {"GET /a", "Authorization: Bearer s3cret-keyx\r\n", 401},
        {"GET /a", "Authorization: Bearer S3CRET-KEY\r\n", 401},
        {"GET /a", "Authorization: Bearer\r\n", 401},
        {"GET /a", "Authorization: Bearers3cret-key\r\n", 401},
        {"GET /a", "Authorization: Basic s3cret-key\r\n", 401},
        {"GET /a", "Authorization: s3cret-key\r\n", 401},
        {"GET /a", "Authorization: Bearer s3cret-key\r\nAuthorization: Bearer s3cret-key\r\n", 401},
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        int got = tcp_status(s, cases[i].head, cases[i].auth, out, sizeof out);
        if (!check(got == cases[i].want, cases[i].auth, __LINE__)) printf("  %s: got %d\n", cases[i].head, got);
        if (cases[i].want == 401)
            CHECK(strstr(out, "WWW-Authenticate: Bearer\r\n") && strstr(out, "\"type\":\"authentication\"") &&
                  strstr(out, "\"hint\":") && !strstr(out, "s3cret"));
    }
    // refused at the headers: no "100 Continue", no body wanted
    client c;
    cl_open_tcp(&c, s);
    exchange(s, c.fd, "POST /a HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\nExpect: 100-continue\r\n\r\n", out, sizeof out);
    CHECK(!strncmp(out, "HTTP/1.1 401 ", 13));
    exchange(s, connect_unix(cfg.unix_path), "GET /a HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n", out, sizeof out);
    CHECK(!strncmp(out, "HTTP/1.1 200 ", 13));
    // every answer is reported, with the target once it has been read
    seen[0] = 0;
    tcp_status(s, "GET /a?q", "", out, sizeof out);
    tcp_status(s, "GET /b", "Authorization: Bearer s3cret-key\r\n", out, sizeof out);
    exchange(s, connect_unix(cfg.unix_path), "nonsense\r\n\r\n", out, sizeof out);
    exchange(s, connect_unix(cfg.unix_path), "GET /stream HTTP/1.0\r\n\r\n\r\n", out, 1);
    if (!CHECK(!strncmp(seen, "401 /a?q;200 /b;400 ;200 /stream;", 33))) printf("  seen '%s'\n", seen);
    srv_destroy(s);

    cfg.api_key = "";
    char err[256] = "";
    CHECK(srv_create(&cfg, err, sizeof err) == NULL && strstr(err, "api_key"));

    // With web_enabled = 0, / and /web/* are no longer exempt from auth.
    cfg = test_config();
    cfg.api_key = "s3cret-key";
    cfg.web_enabled = 0;
    s = start(&cfg);
    if (CHECK(s)) {
        CHECK(tcp_status(s, "GET /", "", out, sizeof out) == 401);
        CHECK(tcp_status(s, "GET /web/app.js", "", out, sizeof out) == 401);
        CHECK(tcp_status(s, "GET /health", "", out, sizeof out) == 200);
        srv_destroy(s);
    }
}

static void test_bind(void) {
    static const struct {
        const char *host, *key;
        int open, starts, warns;
    } cases[] = {
        {"127.0.0.1", NULL, 0, 1, 0}, {"127.0.0.2", NULL, 0, 1, 0}, {"::1", NULL, 0, 1, 0},
        {"0.0.0.0", NULL, 0, 0, 0}, {"::", NULL, 0, 0, 0},
        {"0.0.0.0", NULL, 1, 1, 1}, {"0.0.0.0", "k3y-value", 0, 1, 1}, {"127.0.0.1", "k3y-value", 1, 1, 0},
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        srv_config cfg = test_config();
        cfg.host = cases[i].host;
        cfg.api_key = cases[i].key;
        cfg.allow_open_bind = cases[i].open;
        cfg.log = tmpfile();
        char err[512] = "", said[1024] = "";
        open_binds = 0;
        srv *s = srv_create(&cfg, err, sizeof err);
        // a refusal comes before bind(): no socket ever listens
        int wanted = strncmp(cases[i].host, "127.", 4) && strcmp(cases[i].host, "::1") && cases[i].starts;
        if (!check(open_binds == wanted, "bind() calls beyond loopback", __LINE__))
            printf("  case %zu (%s): %d\n", i, cases[i].host, open_binds);
        rewind(cfg.log);
        size_t n = fread(said, 1, sizeof said - 1, cfg.log);
        said[n] = 0;
        fclose(cfg.log);
        int ok = (s != NULL) == cases[i].starts && (n > 0) == cases[i].warns;
        if (s == NULL) ok = ok && strstr(err, "allow_open_bind") && strstr(err, "API key");
        if (cases[i].warns)
            ok = ok && count(said, "\n") == 1 && strstr(said, "warning:") && strstr(said, cases[i].host) &&
                 strstr(said, "network") && strstr(said, "not encrypted") && !strstr(said, "k3y") &&
                 (cases[i].key != NULL) != (strstr(said, "Set an API key") != NULL);
        if (!check(ok, cases[i].host, __LINE__)) printf("  case %zu: err '%s', log '%s'\n", i, err, said);
        srv_destroy(s);
    }
}

static void test_malformed(void) {
    srv_config cfg = test_config();
    srv *s = start(&cfg);
    if (!CHECK(s)) return;
    EXPECT_ERROR(s, "nonsense\r\n\r\n", 400, "invalid_request");
    EXPECT_ERROR(s, "GET /a HTTP/9.9\r\nHost: x\r\n\r\n", 400, "invalid_request");
    EXPECT_ERROR(s, "GET /a\r\n\r\n", 400, "invalid_request");  // HTTP/0.9
    EXPECT_ERROR(s, "GET /a HTTP/1.1\nHost: x\n\n", 400, "invalid_request");
    EXPECT_ERROR(s, "GET /a HTTP/1.1\r\n\r\n", 400, "invalid_request");  // no Host
    EXPECT_ERROR(s, "GET /a HTTP/1.1\r\nHost: x\r\nBad Header: 1\r\n\r\n", 400, "invalid_request");
    EXPECT_ERROR(s, "POST /a HTTP/1.1\r\nHost: x\r\nContent-Length: 3\r\nContent-Length: 4\r\n\r\nabcd", 400, "invalid_request");
    EXPECT_ERROR(s, "POST /a HTTP/1.1\r\nHost: x\r\nContent-Length: -1\r\n\r\n", 400, "invalid_request");
    EXPECT_ERROR(s, "POST /a HTTP/1.1\r\nHost: x\r\nContent-Length: 99999999999999999999999\r\n\r\n", 400, "invalid_request");
    EXPECT_ERROR(s, "POST /a HTTP/1.1\r\nHost: x\r\nContent-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n", 400, "invalid_request");
    EXPECT_ERROR(s, "POST /a HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: gzip\r\n\r\nxx", 400, "invalid_request");
    EXPECT_ERROR(s, "POST /a HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n", 400, "invalid_request");
    EXPECT_ERROR(s, "CONNECT x:1 HTTP/1.1\r\nHost: x\r\n\r\n", 400, "invalid_request");
    static const char nul[] = "GET /a HTTP/1.1\r\nHost: x\0y\r\n\r\n";
    expect_error(s, nul, sizeof nul - 1, 400, "invalid_request", __LINE__);
    CHECK(n_requests == 0);
    srv_destroy(s);
}

static void test_limits(void) {
    srv_config cfg = test_config();
    srv *s = start(&cfg);
    if (!CHECK(s)) return;
    char big[8192];
    int n = snprintf(big, sizeof big, "GET /a HTTP/1.1\r\nHost: x\r\nX: %01200d\r\n\r\n", 0);
    expect_error(s, big, (size_t)n, 431, "too_large", __LINE__);
    n = snprintf(big, sizeof big, "GET /%01200d HTTP/1.1\r\nHost: x\r\n\r\n", 0);
    expect_error(s, big, (size_t)n, 431, "too_large", __LINE__);
    n = snprintf(big, sizeof big, "GET /a HTTP/1.1\r\nHost: x\r\nX:%1200s1\r\n\r\n", "");  // padding counts too
    expect_error(s, big, (size_t)n, 431, "too_large", __LINE__);
    n = snprintf(big, sizeof big, "GET /a HTTP/1.1\r\nHost: x\r\n");
    for (int i = 0; i < 100; i++) n += snprintf(big + n, sizeof big - (size_t)n, "h%d: 1\r\n", i);
    n += snprintf(big + n, sizeof big - (size_t)n, "\r\n");
    expect_error(s, big, (size_t)n, 431, "too_large", __LINE__);  // more than 64 headers
    EXPECT_ERROR(s, "POST /a HTTP/1.1\r\nHost: x\r\nContent-Length: 2001\r\n\r\n", 413, "too_large");
    n = snprintf(big, sizeof big, "POST /a HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n7d1\r\n%02001d\r\n0\r\n\r\n", 0);
    expect_error(s, big, (size_t)n, 413, "too_large", __LINE__);
    n = snprintf(big, sizeof big, "POST /a HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n1;e=%02000d\r\na\r\n0\r\n\r\n", 0);
    expect_error(s, big, (size_t)n, 413, "too_large", __LINE__);  // a chunk extension without end
    CHECK(n_requests == 0);
    // exactly at the body limit is fine
    n = snprintf(big, sizeof big, "POST /a HTTP/1.1\r\nHost: x\r\nContent-Length: 2000\r\n\r\n%02000d", 0);
    client c;
    cl_open_tcp(&c, s);
    cl_send(&c, s, big, (size_t)n);
    CHECK(cl_wait(&c, s, "HTTP/1.1 200 ", 1));
    CHECK(last_body_len == 2000);
    cl_close(&c);
    // a large rejected body that is still on its way does not lose the answer
    static char huge[300000];
    n = snprintf(huge, sizeof huge, "POST /a HTTP/1.1\r\nHost: x\r\nContent-Length: 200000\r\n\r\n");
    memset(huge + n, 'a', 200000);
    expect_error(s, huge, (size_t)n + 200000, 413, "too_large", __LINE__);
    srv_destroy(s);
}

// Stream `n` filler bytes over `c` in 64 KiB pieces without allocating a huge client buffer.
static int cl_send_fill(client *c, srv *s, char fill, size_t n) {
    char chunk[65536];
    memset(chunk, fill, sizeof chunk);
    long long end = now_ms() + 15000;
    while (n && now_ms() < end && !c->eof) {
        size_t want = n < sizeof chunk ? n : sizeof chunk;
        size_t off = 0;
        while (off < want && now_ms() < end && !c->eof) {
            ssize_t w = send(c->fd, chunk + off, want - off, MSG_NOSIGNAL);
            if (w > 0) off += (size_t)w;
            else if (errno != EAGAIN && errno != EINTR) return 0;
            srv_poll(s, 0);
            cl_read(c);
        }
        n -= off;
    }
    return n == 0;
}

static int wait_413_too_large(client *c, srv *s) {
    long long end = now_ms() + 15000;
    while (!c->eof && now_ms() < end) {
        srv_poll(s, 5);
        cl_read(c);
    }
    if (!c->eof || strncmp(c->in, "HTTP/1.1 413 ", 13) != 0) return 0;
    const char *body = strstr(c->in, "\r\n\r\n");
    if (!body) return 0;
    yyjson_doc *d = yyjson_read(body + 4, strlen(body + 4), 0);
    yyjson_val *e = d ? yyjson_obj_get(yyjson_doc_get_root(d), "error") : NULL;
    const char *t = yyjson_get_str(yyjson_obj_get(e, "type"));
    int ok = t && !strcmp(t, "too_large");
    yyjson_doc_free(d);
    return ok;
}

static void send_chunk(client *c, srv *s, const char *buf, size_t n) {
    char hdr[32];
    int h = snprintf(hdr, sizeof hdr, "%zx\r\n", n);
    cl_send(c, s, hdr, (size_t)h);
    if (n) cl_send(c, s, buf, n);
    cl_send(c, s, "\r\n", 2);
}

static void test_default_body_limit(void) {
    const size_t cap = (size_t)32 * 1024 * 1024;
    srv_config cfg;
    srv_config_defaults(&cfg);
    CHECK(cfg.max_body_bytes == cap);
    cfg.port = 0;
    cfg.handler = handle;
    cfg.allowed_hosts = test_hosts;
    srv *s = start(&cfg);
    if (!CHECK(s)) return;

    char hdr[256];
    client c;
    // 1. Exact 32 MiB with Content-Length is accepted.
    cl_open_tcp(&c, s);
    int h = snprintf(hdr, sizeof hdr, "POST /a HTTP/1.1\r\nHost: x\r\nContent-Length: %zu\r\n\r\n", cap);
    cl_send(&c, s, hdr, (size_t)h);
    CHECK(cl_send_fill(&c, s, 'a', cap));
    CHECK(cl_wait(&c, s, "HTTP/1.1 200 ", 1));
    CHECK(n_requests == 1 && last_raw_body_len == cap);
    cl_close(&c);

    // 2. 32 MiB + 1 byte with Content-Length is rejected with 413 without reaching the handler.
    cl_open_tcp(&c, s);
    h = snprintf(hdr, sizeof hdr, "POST /a HTTP/1.1\r\nHost: x\r\nContent-Length: %zu\r\n\r\n", cap + 1);
    cl_send(&c, s, hdr, (size_t)h);
    CHECK(wait_413_too_large(&c, s));
    CHECK(n_requests == 1);
    cl_close(&c);

    // 3. Exact 32 MiB chunked is accepted.
    static char blk[65536];
    memset(blk, 'b', sizeof blk);
    cl_open_tcp(&c, s);
    cl_puts(&c, s, "POST /c HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n");
    for (size_t sent = 0; sent < cap && !c.eof; sent += sizeof blk)
        send_chunk(&c, s, blk, sizeof blk);
    if (!c.eof) cl_puts(&c, s, "0\r\n\r\n");
    CHECK(cl_wait(&c, s, "HTTP/1.1 200 ", 1));
    CHECK(n_requests == 2 && last_raw_body_len == cap);
    cl_close(&c);

    // 4. 32 MiB + 1 byte chunked is rejected with 413 without reaching the handler.
    cl_open_tcp(&c, s);
    cl_puts(&c, s, "POST /c HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n");
    for (size_t sent = 0; sent < cap && !c.eof; sent += sizeof blk)
        send_chunk(&c, s, blk, sizeof blk);
    if (!c.eof) send_chunk(&c, s, "x", 1);
    if (!c.eof) cl_puts(&c, s, "0\r\n\r\n");
    CHECK(wait_413_too_large(&c, s));
    CHECK(n_requests == 2);
    cl_close(&c);

    // 5. Server stays healthy afterwards.
    cl_open_tcp(&c, s);
    cl_puts(&c, s, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n");
    CHECK(cl_wait(&c, s, "GET /health []", 1));
    CHECK(n_requests == 3);
    cl_close(&c);
    srv_destroy(s);
}

static void test_chunked_and_fragments(void) {
    srv_config cfg = test_config();
    srv *s = start(&cfg);
    if (!CHECK(s)) return;
    client c;
    cl_open_tcp(&c, s);
    cl_puts(&c, s, "POST /c HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: Chunked \r\n\r\n3;a=b\r\nabc\r\n2\r\nde\r\n0\r\nTrailer: t\r\n\r\n");
    CHECK(cl_wait(&c, s, "POST /c [abcde]", 1));
    cl_puts(&c, s, "POST /empty HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
    CHECK(cl_wait(&c, s, "POST /empty []", 1));
    const char *req = "POST /f HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n";
    for (const char *p = req; *p; p++) cl_send(&c, s, p, 1), spin(s, 0);  // one byte at a time
    CHECK(cl_wait(&c, s, "POST /f [hello]", 1));
    cl_close(&c);
    EXPECT_ERROR(s, "POST /c HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n", 400, "invalid_request");
    EXPECT_ERROR(s, "POST /c HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabcd\r\n0\r\n\r\n", 400, "invalid_request");

    cl_open_tcp(&c, s);  // Expect: 100-continue
    cl_puts(&c, s, "POST /e HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\nExpect: 100-continue\r\n\r\n");
    CHECK(cl_wait(&c, s, "HTTP/1.1 100 Continue\r\n\r\n", 1));
    cl_puts(&c, s, "ok");
    CHECK(cl_wait(&c, s, "POST /e [ok]", 1));
    cl_close(&c);
    srv_destroy(s);
}

static void test_pipelining(void) {
    srv_config cfg = test_config();
    srv *s = start(&cfg);
    if (!CHECK(s)) return;
    client c;
    cl_open_tcp(&c, s);
    cl_puts(&c, s, "GET /1 HTTP/1.1\r\nHost: x\r\n\r\nPOST /2 HTTP/1.1\r\nHost: x\r\nContent-Length: 1\r\n\r\nzGET /3 HTTP/1.1\r\nHost: x\r\n\r\n");
    CHECK(cl_wait(&c, s, "HTTP/1.1 200 ", 3));
    const char *a = strstr(c.in, "GET /1 []"), *b = strstr(c.in, "POST /2 [z]"), *d = strstr(c.in, "GET /3 []");
    CHECK(a && b && d && a < b && b < d);
    cl_close(&c);

    cl_open_tcp(&c, s);  // the next request waits for a deferred answer
    n_requests = 0;
    cl_puts(&c, s, "GET /hold HTTP/1.1\r\nHost: x\r\n\r\nGET /after HTTP/1.1\r\nHost: x\r\n\r\n");
    spin(s, 50);
    CHECK(n_requests == 1 && held != NULL);
    if (held) srv_respond(held, 200, "text/plain", NULL, "first", 5);
    CHECK(cl_wait(&c, s, "GET /after []", 1));
    CHECK(strstr(c.in, "first") && strstr(c.in, "first") < strstr(c.in, "GET /after"));
    CHECK(n_closed == 0);
    cl_close(&c);

    cl_open_tcp(&c, s);  // many requests at once, far more than any buffer of the server
    static char many[100000];
    size_t n = 0;
    for (int i = 0; i < 1500; i++) n += (size_t)snprintf(many + n, sizeof many - n, "GET /m HTTP/1.1\r\nHost: x\r\n\r\n");
    n_requests = 0;
    cl_send(&c, s, many, n);
    long long end = now_ms() + 3000;
    while (n_requests < 1500 && now_ms() < end) srv_poll(s, 1), c.len = 0, cl_read(&c);
    CHECK(n_requests == 1500);
    cl_close(&c);

    cl_open_tcp(&c, s);  // a good request, then garbage: one answer, one error, closed
    cl_puts(&c, s, "GET /g HTTP/1.1\r\nHost: x\r\n\r\ngarbage\r\n\r\n");
    CHECK(cl_wait(&c, s, NULL, 0));
    CHECK(strstr(c.in, "GET /g []") && strstr(c.in, "HTTP/1.1 400 "));
    cl_close(&c);
    srv_destroy(s);
}

static void test_timeouts(void) {
    srv_config cfg = test_config();
    cfg.idle_timeout_ms = 300;
    cfg.request_timeout_ms = 300;
    srv *s = start(&cfg);
    if (!CHECK(s)) return;
    client c;
    cl_open_tcp(&c, s);  // idle: closed without a word
    long long t = now_ms();
    CHECK(cl_wait(&c, s, NULL, 0));
    CHECK(c.len == 0 && now_ms() - t >= 250);
    cl_close(&c);

    cl_open_tcp(&c, s);  // a slow client that keeps sending does not extend its request deadline
    t = now_ms();
    const char *req = "GET /slow HTTP/1.1\r\nHost: x\r\nX: ";
    cl_puts(&c, s, req);
    while (!c.eof && now_ms() - t < 2000) {
        if (send(c.fd, "a", 1, MSG_NOSIGNAL) < 0) break;
        spin(s, 50);
        cl_read(&c);
    }
    cl_wait(&c, s, NULL, 0);
    CHECK(!strncmp(c.in, "HTTP/1.1 408 ", 13) && now_ms() - t < 2000);
    CHECK(n_requests == 0);
    cl_close(&c);

    cl_open_tcp(&c, s);  // a request being worked on is not idle
    cl_puts(&c, s, "GET /hold HTTP/1.1\r\nHost: x\r\n\r\n");
    spin(s, 600);
    cl_read(&c);
    CHECK(!c.eof && held && n_closed == 0);
    if (held) srv_respond(held, 200, "text/plain", NULL, "done", 4);
    CHECK(cl_wait(&c, s, "done", 1));
    cl_close(&c);
    srv_destroy(s);
}

static void test_disconnect_and_slow_reader(void) {
    srv_config cfg = test_config();
    cfg.max_output_bytes = 200000;
    cfg.write_timeout_ms = 300;
    srv *s = start(&cfg);
    if (!CHECK(s)) return;
    client c;
    cl_open_tcp(&c, s);
    cl_puts(&c, s, "GET /hold HTTP/1.1\r\nHost: x\r\n\r\n");
    spin(s, 50);
    CHECK(held != NULL);
    cl_close(&c);
    spin(s, 50);
    CHECK(n_closed == 1 && held == NULL);

    cl_open_tcp(&c, s);  // a client that leaves in the middle of a stream
    cl_puts(&c, s, "GET /stream HTTP/1.1\r\nHost: x\r\n\r\n");
    CHECK(cl_wait(&c, s, "text/event-stream", 1));
    cl_close(&c);
    spin(s, 50);
    CHECK(n_closed == 2 && held == NULL);

    cl_open_tcp(&c, s);  // a client that does not read: bounded buffer, then cancel
    cl_puts(&c, s, "GET /stream HTTP/1.1\r\nHost: x\r\n\r\n");
    spin(s, 50);
    static char chunk[16384];
    memset(chunk, 'x', sizeof chunk - 1);
    int refused = 0;
    for (int i = 0; i < 2000 && held && !refused; i++) refused = srv_sse_send(held, NULL, chunk) != 0, srv_poll(s, 0);
    CHECK(refused);
    spin(s, 50);
    CHECK(n_closed == 3 && held == NULL);
    cl_close(&c);

    cl_open_tcp(&c, s);  // a client that stops reading is dropped after the write timeout
    cl_puts(&c, s, "GET /hold HTTP/1.1\r\nHost: x\r\n\r\n");
    spin(s, 50);
    static char body[190000];
    memset(body, 'y', sizeof body);
    int small = 4096;
    setsockopt(c.fd, SOL_SOCKET, SO_RCVBUF, &small, sizeof small);
    int sends = 0;
    // fill the kernel's buffers first with a stream, so that unsent bytes stay in the server
    if (held) srv_sse_start(held);
    while (held && sends < 2000 && srv_sse_send(held, NULL, "0123456789012345678901234567890123456789012345678901234567890123") == 0) {
        if (++sends % 64 == 0) srv_poll(s, 0);
    }
    for (int i = 0; i < 400 && held; i++) srv_sse_send(held, NULL, chunk), srv_poll(s, 0);
    spin(s, 700);
    CHECK(held == NULL && n_closed == 4);
    cl_close(&c);
    srv_destroy(s);
}

static void test_sse(void) {
    srv_config cfg = test_config();
    cfg.sse_keepalive_ms = 100;
    srv *s = start(&cfg);
    if (!CHECK(s)) return;
    client c;
    cl_open_tcp(&c, s);
    cl_puts(&c, s, "GET /stream HTTP/1.1\r\nHost: x\r\n\r\n");
    CHECK(cl_wait(&c, s, ": keep-alive\n\n", 2));
    CHECK(held != NULL);
    if (held) {
        CHECK(srv_sse_send(held, "ev", "a\r\nb\rc\nd") == 0);
        CHECK(srv_sse_end(held) == 0);
    }
    CHECK(cl_wait(&c, s, "\r\n0\r\n\r\n", 1));
    CHECK(strstr(c.in, "Transfer-Encoding: chunked\r\n") != NULL);
    CHECK(strstr(c.in, "event: ev\ndata: a\ndata: b\ndata: c\ndata: d\n\n") != NULL);
    CHECK(n_closed == 0 && !c.eof);
    cl_puts(&c, s, "GET /next HTTP/1.1\r\nHost: x\r\n\r\n");  // the connection lives on
    CHECK(cl_wait(&c, s, "GET /next []", 1));
    cl_close(&c);

    cl_open_tcp(&c, s);  // HEAD on a stream sends no events and must not make the loop spin
    cl_puts(&c, s, "HEAD /stream HTTP/1.1\r\nHost: x\r\n\r\n");
    spin(s, 150);
    int rounds = 0;
    for (long long end = now_ms() + 500; now_ms() < end; rounds++) srv_poll(s, 100);
    if (!CHECK(rounds < 30)) printf("  %d rounds in 500 ms\n", rounds);
    if (CHECK(held)) srv_sse_end(held);
    spin(s, 20);
    cl_close(&c);

    cl_open_tcp(&c, s);  // HTTP/1.0: no chunks, the close ends the stream
    held = NULL;  // the answered stream's pointer is no longer valid
    cl_puts(&c, s, "GET /stream HTTP/1.0\r\nHost: x\r\n\r\n");
    spin(s, 50);
    if (CHECK(held)) srv_sse_send(held, NULL, "x"), srv_sse_end(held);
    CHECK(cl_wait(&c, s, NULL, 0));
    CHECK(strstr(c.in, "data: x\n\n") && !strstr(c.in, "chunked"));
    cl_close(&c);
    srv_destroy(s);
}

static void test_max_connections(void) {
    srv_config cfg = test_config();
    cfg.max_connections = 2;
    srv *s = start(&cfg);
    if (!CHECK(s)) return;
    client a, b;
    cl_open_tcp(&a, s);
    cl_open_tcp(&b, s);
    cl_puts(&a, s, "GET /a HTTP/1.1\r\nHost: x\r\n\r\n");
    cl_puts(&b, s, "GET /b HTTP/1.1\r\nHost: x\r\n\r\n");
    CHECK(cl_wait(&a, s, "GET /a []", 1) && cl_wait(&b, s, "GET /b []", 1));
    for (int i = 0; i < 3; i++) EXPECT_ERROR(s, "GET /c HTTP/1.1\r\nHost: x\r\n\r\n", 429, "busy");
    client c;
    cl_open_tcp(&c, s);
    CHECK(cl_wait(&c, s, NULL, 0) && strstr(c.in, "Retry-After: "));
    cl_close(&c);
    // a flood of connections that never read neither grows the server nor stops it
    int fds[40];
    for (int i = 0; i < 40; i++) {
        client f;
        cl_open_tcp(&f, s);
        fds[i] = f.fd;
        srv_poll(s, 0);
    }
    spin(s, 50);
    for (int i = 0; i < 40; i++) close(fds[i]);
    cl_close(&a);
    spin(s, 50);
    cl_open_tcp(&c, s);  // a free place again
    cl_puts(&c, s, "GET /again HTTP/1.1\r\nHost: x\r\n\r\n");
    CHECK(cl_wait(&c, s, "GET /again []", 1));
    cl_close(&c);
    cl_close(&b);
    srv_destroy(s);
}

static int connect_unix(const char *path) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un a = {.sun_family = AF_UNIX};
    snprintf(a.sun_path, sizeof a.sun_path, "%s", path);
    if (connect(fd, (struct sockaddr *)&a, sizeof a) != 0) {
        close(fd);
        return -1;
    }
    fcntl(fd, F_SETFL, O_NONBLOCK);
    return fd;
}

// srv_create must fail with `word` in its message and leave the path as it was.
static void expect_refusal(const srv_config *cfg, const char *word, int line) {
    char err[512] = "";
    struct stat before, after;
    int had = lstat(cfg->unix_path, &before) == 0;
    srv *s = srv_create(cfg, err, sizeof err);
    int ok = !s && strstr(err, word) && (!had || (lstat(cfg->unix_path, &after) == 0 && after.st_ino == before.st_ino));
    if (!check(ok, "refusal", line)) printf("  message '%s', expected '%s'\n", err, word);
    srv_destroy(s);
}

static void test_unix_socket(void) {
    srv_config cfg = test_config();
    cfg.host = NULL;
    cfg.unix_path = "run/sluice/server.sock";
    mkdir("run", 0700);
    mode_t old = umask(0);  // a permissive umask must not show in the modes
    srv *s = start(&cfg);
    umask(old);
    if (!CHECK(s)) return;
    struct stat st;
    CHECK(stat("run/sluice", &st) == 0 && (st.st_mode & 0777) == 0700);
    CHECK(lstat(cfg.unix_path, &st) == 0 && S_ISSOCK(st.st_mode) && (st.st_mode & 0777) == 0600);
    client c = {.fd = connect_unix(cfg.unix_path)};
    CHECK(c.fd >= 0);
    cl_puts(&c, s, "GET /u HTTP/1.1\r\nHost: x\r\n\r\n");
    CHECK(cl_wait(&c, s, "GET /u []", 1));
    cl_close(&c);
    expect_refusal(&cfg, "already", __LINE__);  // a second server while this one runs
    srv_destroy(s);
    CHECK(lstat(cfg.unix_path, &st) != 0);  // removed on exit

    // a stale socket (bound, its process gone) is replaced
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un a = {.sun_family = AF_UNIX};
    snprintf(a.sun_path, sizeof a.sun_path, "%s", cfg.unix_path);
    CHECK(bind(fd, (struct sockaddr *)&a, sizeof a) == 0);
    close(fd);
    s = start(&cfg);
    CHECK(s != NULL);
    srv_destroy(s);

    // a live listener that is not this program's (no lock held) is left alone
    fd = socket(AF_UNIX, SOCK_STREAM, 0);
    CHECK(bind(fd, (struct sockaddr *)&a, sizeof a) == 0 && listen(fd, 1) == 0);
    expect_refusal(&cfg, "already", __LINE__);
    close(fd);
    unlink(cfg.unix_path);

    // a file or a symlink at the path is not removed
    fd = open(cfg.unix_path, O_CREAT | O_WRONLY, 0600);
    close(fd);
    expect_refusal(&cfg, "not a socket", __LINE__);
    unlink(cfg.unix_path);
    CHECK(symlink("elsewhere", cfg.unix_path) == 0);
    expect_refusal(&cfg, "not a socket", __LINE__);
    unlink(cfg.unix_path);

    // a directory that others can enter is refused
    chmod("run/sluice", 0755);
    expect_refusal(&cfg, "0700", __LINE__);
    chmod("run/sluice", 0700);

    char longpath[300];
    snprintf(longpath, sizeof longpath, "run/%0200d", 0);
    cfg.unix_path = longpath;
    expect_refusal(&cfg, "too long", __LINE__);
}

static void test_config_and_json(void) {
    srv_config cfg;
    srv_config_defaults(&cfg);
    CHECK(cfg.host && !strcmp(cfg.host, "127.0.0.1") && cfg.port == 8080 && !cfg.unix_path);
    CHECK(cfg.max_connections > 0 && cfg.max_header_bytes > 0 && cfg.max_body_bytes > 0);
    char path[200];
    setenv("XDG_RUNTIME_DIR", "/run/user/7", 1);
    CHECK(srv_default_unix_path(path, sizeof path) == 0 && !strcmp(path, "/run/user/7/sluice/server.sock"));
    CHECK(srv_default_unix_path(path, 10) != 0);
    setenv("XDG_RUNTIME_DIR", "relative", 1);
    CHECK(srv_default_unix_path(path, sizeof path) != 0);
    unsetenv("XDG_RUNTIME_DIR");
    CHECK(srv_default_unix_path(path, sizeof path) != 0);

    size_t len = 0;
    char *j = srv_error_json("busy", "say \"no\"\n", "wait", &len);
    CHECK(j && len == strlen(j) &&
          !strcmp(j, "{\"error\":{\"type\":\"busy\",\"message\":\"say \\\"no\\\"\\n\",\"hint\":\"wait\"}}"));
    free(j);
    j = srv_error_json("busy", "m", NULL, &len);
    CHECK(j && !strstr(j, "hint"));
    free(j);

    cfg = test_config();
    cfg.host = "not-an-address";
    char err[256] = "";
    CHECK(srv_create(&cfg, err, sizeof err) == NULL && strstr(err, "not-an-address"));
    cfg = test_config();
    srv *s = start(&cfg);
    if (!CHECK(s)) return;
    cfg.port = srv_tcp_port(s);
    CHECK(cfg.port > 0 && srv_create(&cfg, err, sizeof err) == NULL && strstr(err, "in use"));
    srv_destroy(s);
}

// Random damage to valid requests: whatever arrives, the server stays up and answers the next good request.
// Seeded, so a failure repeats. Run under -DSLUICE_SANITIZE=address,undefined to find memory errors.
static void test_mutated_input(void) {
    srv_config cfg = test_config();
    srv *s = start(&cfg);
    if (!CHECK(s)) return;
    static const char *base[] = {
        "GET /a HTTP/1.1\r\nHost: x\r\n\r\n",
        "POST /b HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\nhello",
        "POST /c HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\nT: 1\r\n\r\n",
        "GET /hold HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\nGET /a HTTP/1.1\r\nHost: x\r\n\r\n",
    };
    unsigned seed = 12345;
    for (int i = 0; i < 1500; i++) {
        char req[256];
        size_t n = strlen(base[i % 4]);
        memcpy(req, base[i % 4], n);
        int edits = 1 + (int)(rand_r(&seed) % 6);
        for (int e = 0; e < edits; e++) req[(size_t)rand_r(&seed) % n] = (char)(rand_r(&seed) % 256);
        if (rand_r(&seed) % 4 == 0) n = (size_t)rand_r(&seed) % n;
        client c;
        cl_open_tcp(&c, s);
        size_t cut = n ? (size_t)rand_r(&seed) % n : 0;
        cl_send(&c, s, req, cut);
        cl_send(&c, s, req + cut, n - cut);
        srv_poll(s, 0);
        cl_close(&c);
        srv_poll(s, 0);
    }
    spin(s, 100);
    client c;
    cl_open_tcp(&c, s);
    cl_puts(&c, s, "GET /alive HTTP/1.1\r\nHost: x\r\n\r\n");
    CHECK(cl_wait(&c, s, "GET /alive []", 1));
    cl_close(&c);
    srv_destroy(s);
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    if ((mkdir(argv[1], 0700) != 0 && errno != EEXIST) || chdir(argv[1]) != 0) {
        perror(argv[1]);
        return 2;
    }
    // left over from a run that was killed
    unlink("run/sluice/server.sock");
    chmod("run/sluice", 0700);
    static const struct {
        const char *name;
        void (*fn)(void);
    } tests[] = {
        {"basic_and_keepalive", test_basic_and_keepalive}, {"malformed", test_malformed}, {"limits", test_limits},
        {"default_body_limit", test_default_body_limit},
        {"chunked_and_fragments", test_chunked_and_fragments}, {"pipelining", test_pipelining}, {"timeouts", test_timeouts},
        {"disconnect_and_slow_reader", test_disconnect_and_slow_reader}, {"sse", test_sse},
        {"max_connections", test_max_connections}, {"unix_socket", test_unix_socket},
        {"config_and_json", test_config_and_json}, {"mutated_input", test_mutated_input}, {"host", test_host},
        {"watch_and_target", test_watch_and_target},
        {"api_key", test_api_key}, {"bind", test_bind},
    };
    for (size_t i = 0; i < sizeof tests / sizeof *tests; i++) {
        int before = failures;
        test_name = tests[i].name;
        tests[i].fn();
        printf("%s %s\n", failures == before ? "ok  " : "FAIL", test_name);
        fflush(stdout);
    }
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
