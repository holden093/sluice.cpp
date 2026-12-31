// The server's transport: one thread, one poll() loop, HTTP/1.1 (parsed by llhttp) on a TCP address and a Unix socket.
// It knows nothing about the engine. Nothing here blocks on a client.
//
// A request is given to the handler once it is complete. The handler answers at once or keeps the srv_conn and answers
// later (between two srv_poll calls). The next request of the same connection is not parsed until the answer has been sent,
// so pipelined requests are answered in order. A srv_conn may be used until the callback of srv_on_close has run, or, once
// it is answered, until the next srv_poll. The request target is a path ("*" for OPTIONS); the absolute form is refused.
#ifndef SLUICE_SERVER_H
#define SLUICE_SERVER_H

#include <stddef.h>
#include <stdio.h>

typedef struct srv srv;
typedef struct srv_conn srv_conn;

typedef struct {
    const char *name, *value;
} srv_header;

typedef struct {
    const char *method;         // "GET", "POST", ...
    const char *target;         // as sent, query included
    const srv_header *headers;
    size_t n_headers;
    const char *body;           // body_len bytes, followed by a 0 byte
    size_t body_len;
} srv_request;

typedef void (*srv_handler)(srv_conn *c, const srv_request *req, void *user);

typedef struct {
    const char *host;           // numeric address; NULL for no TCP listener
    int port;                   // 0 lets the kernel choose (srv_tcp_port tells which)
    const char *unix_path;      // NULL for no Unix socket
    // Host header values accepted on TCP besides localhost, 127.0.0.1 and [::1]: names without a port (IPv6 in brackets),
    // the list ended by NULL; NULL for none. Kept by the caller as long as the server lives. See README.md.
    const char *const *allowed_hosts;
    size_t max_header_bytes;    // request line and headers, as received
    size_t max_body_bytes;      // decoded body
    size_t max_output_bytes;    // unsent answer bytes of one connection
    int max_connections;
    int idle_timeout_ms;        // a connection with no request in progress
    int request_timeout_ms;     // from the first byte of a request to its last
    int write_timeout_ms;       // unsent bytes and no progress
    int sse_keepalive_ms;       // a comment line after this much silence in a stream
    // The key that TCP requests must send as "Authorization: Bearer KEY" or "x-api-key: KEY" (all but GET and HEAD
    // /health); NULL for none.
    // Kept by the caller as long as the server lives. The Unix socket does not ask for it.
    const char *api_key;
    int allow_open_bind;        // permits a TCP address other than loopback without an api_key
    int web_enabled;            // serves GET/HEAD / and /web/* without API key (default 1)
    FILE *log;                  // gets the start-up warning; NULL for stderr
    // NULL, or told of every answer: its status and the request target, "" if the request was not read that far.
    void (*observe)(void *user, const char *target, int status);
    srv_handler handler;
    void *user;                 // for handler and observe
} srv_config;

// 127.0.0.1:8080, no Unix socket, no handler, and the default limits.
void srv_config_defaults(srv_config *cfg);
// $XDG_RUNTIME_DIR/sluice/server.sock into out. 0, or -1 if the variable is unset or not absolute, or out is too small.
int srv_default_unix_path(char *out, size_t n);

// Opens the listeners. NULL on failure, with the reason in err.
srv *srv_create(const srv_config *cfg, char *err, size_t errn);
void srv_destroy(srv *s);       // closes everything; runs the close callbacks of unanswered requests
// One round: waits at most max_wait_ms (-1: until something happens) and does what is ready. 0, or -1 on a poll failure.
int srv_poll(srv *s, int max_wait_ms);
int srv_tcp_port(const srv *s);
// The id of the request being answered, "req_..." and unique while the server runs.
const char *srv_request_id(const srv_conn *c);
// 1 for a request of Anthropic's API: /v1/messages and below, or /v1/models with an anthropic-version header. Answers to
// it get a "request-id" header, and errors Anthropic's shape.
int srv_is_anthropic(const srv_conn *c);
// 1 if the connection came over TCP, 0 for the Unix socket.
int srv_is_tcp(const srv_conn *c);
// srv_poll also returns when fd becomes readable; the caller reads it. One fd; -1 for none.
void srv_watch(srv *s, int fd);

// A whole answer with Content-Length. extra_headers is NULL or complete "Name: value\r\n" lines. 0, or -1 if the
// connection cannot take it (it is then closed by the next srv_poll).
int srv_respond(srv_conn *c, int status, const char *content_type, const char *extra_headers, const void *body, size_t len);

// A Server-Sent Events answer. data may hold newlines (one "data:" line each); event is NULL or a name without newlines.
// -1 means the client is not reading fast enough or is gone: stop producing; the close callback follows.
int srv_sse_start(srv_conn *c);
int srv_sse_send(srv_conn *c, const char *event, const char *data);
int srv_sse_end(srv_conn *c);

// Called once if the connection ends while its request is not yet fully answered (a client that left: cancel the work).
void srv_on_close(srv_conn *c, void (*cb)(void *user), void *user);

#endif
