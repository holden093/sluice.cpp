// Where the server is, and the rule for addresses: this machine and the local network are used as they are; any other
// address only with the user's say-so, and it is shown as remote.
#ifndef SLUICE_AGENT_ENDPOINT_H
#define SLUICE_AGENT_ENDPOINT_H

#include <stddef.h>
#include <sys/socket.h>

#define ENDPOINT_MAX_ADDRESSES 8

typedef enum { ADDR_LOOPBACK, ADDR_LAN, ADDR_REMOTE } addr_class;

typedef struct {
    int is_unix;
    char path[108];  // the Unix socket
    char host[256];  // TCP: as given, without brackets
    int port;
    int remote;      // one of the addresses is neither loopback nor LAN
    // The addresses that were classified; only these are connected to, so a name cannot change its answer in between.
    struct sockaddr_storage addr[ENDPOINT_MAX_ADDRESSES];
    socklen_t addr_len[ENDPOINT_MAX_ADDRESSES];
    int n_addr;
} endpoint;

// Loopback: 127.0.0.0/8, ::1. LAN: the private and link-local ranges (10/8, 172.16/12, 192.168/16, 169.254/16, 100.64/10,
// fc00::/7, fe80::/10). Everything else is remote. An IPv4 address mapped into IPv6 is judged as IPv4.
addr_class addr_classify(const struct sockaddr *a);
// url: NULL for $XDG_RUNTIME_DIR/sluice/server.sock, "unix:/path", or "http://HOST[:PORT][/v1]" (port 8080 if not given).
// A host name is looked up here. 0, or -1 with the reason in err.
int endpoint_parse(endpoint *ep, const char *url, char *err, size_t errn);

#endif
