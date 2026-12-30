#include "endpoint.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/un.h>

static addr_class classify4(uint32_t a) {  // host byte order
    if (a >> 24 == 127) return ADDR_LOOPBACK;
    if (a >> 24 == 10 || a >> 20 == 0xac1 || a >> 16 == 0xc0a8 || a >> 16 == 0xa9fe) return ADDR_LAN;
    if (a >> 22 == 0x6440 >> 6) return ADDR_LAN;  // 100.64.0.0/10: carrier-grade NAT, used by Tailscale
    return ADDR_REMOTE;
}

addr_class addr_classify(const struct sockaddr *a) {
    if (a->sa_family == AF_INET) {
        struct sockaddr_in in;
        memcpy(&in, a, sizeof in);
        return classify4(ntohl(in.sin_addr.s_addr));
    }
    if (a->sa_family != AF_INET6) return ADDR_REMOTE;
    struct sockaddr_in6 in6;
    memcpy(&in6, a, sizeof in6);
    const uint8_t *b = in6.sin6_addr.s6_addr;
    if (IN6_IS_ADDR_LOOPBACK(&in6.sin6_addr)) return ADDR_LOOPBACK;
    if (IN6_IS_ADDR_V4MAPPED(&in6.sin6_addr))
        return classify4((uint32_t)b[12] << 24 | (uint32_t)b[13] << 16 | (uint32_t)b[14] << 8 | b[15]);
    if ((b[0] & 0xfe) == 0xfc || (b[0] == 0xfe && (b[1] & 0xc0) == 0x80)) return ADDR_LAN;
    return ADDR_REMOTE;
}

static int fail(char *err, size_t errn, const char *what, const char *url) {
    snprintf(err, errn, "%s: %.200s", what, url);
    return -1;
}

static int unix_path(endpoint *ep, const char *path) {
    ep->is_unix = 1;
    return snprintf(ep->path, sizeof ep->path, "%s", path) < (int)sizeof ep->path ? 0 : -1;
}

int endpoint_parse(endpoint *ep, const char *url, char *err, size_t errn) {
    memset(ep, 0, sizeof *ep);
    if (!url) {
        const char *run = getenv("XDG_RUNTIME_DIR");
        char path[512];
        if (!run || run[0] != '/') {
            snprintf(err, errn, "XDG_RUNTIME_DIR is not set, so the server's socket cannot be found: give --url.");
            return -1;
        }
        snprintf(path, sizeof path, "%s/sluice/server.sock", run);
        return unix_path(ep, path) ? fail(err, errn, "The socket path is too long", path) : 0;
    }
    if (!strncmp(url, "unix:", 5)) {
        if (url[5] != '/' || unix_path(ep, url + 5)) return fail(err, errn, "unix: needs an absolute path of a socket", url);
        return 0;
    }
    char norm[64];
    if (url[0] == ':') {
        const char *q = url + 1;
        long port_n = 0;
        if (!*q) return fail(err, errn, "The port shortcut must be :PORT (1 to 65535)", url);
        for (; *q; q++) {
            if (*q < '0' || *q > '9' || port_n > 65535) return fail(err, errn, "The port shortcut must be :PORT (1 to 65535)", url);
            port_n = port_n * 10 + (*q - '0');
        }
        if (port_n < 1 || port_n > 65535) return fail(err, errn, "The URL's port is not between 1 and 65535", url);
        snprintf(norm, sizeof norm, "http://127.0.0.1:%ld", port_n);
        url = norm;
    }
    if (strncmp(url, "http://", 7))
        return fail(err, errn, "The URL must begin with http://, :PORT, or unix: (https is not supported)", url);

    const char *p = url + 7, *host = p, *end;
    size_t host_len;
    if (*p == '[') {
        host = p + 1;
        end = strchr(host, ']');
        if (!end) return fail(err, errn, "The URL has no closing ]", url);
        host_len = (size_t)(end - host);
        p = end + 1;
    } else {
        host_len = strcspn(p, ":/?#");
        p += host_len;
    }
    if (!host_len || host_len >= sizeof ep->host) return fail(err, errn, "The URL has no usable host", url);
    memcpy(ep->host, host, host_len);
    // the host goes into the Host header
    for (size_t i = 0; i < host_len; i++)
        if ((unsigned char)ep->host[i] <= ' ' || strchr("@/\\?#", ep->host[i])) return fail(err, errn, "The URL has no usable host", url);

    ep->port = 8080;
    if (*p == ':') {
        long port = 0;
        for (p++; *p >= '0' && *p <= '9' && port <= 65535; p++) port = port * 10 + (*p - '0');
        if (port < 1 || port > 65535) return fail(err, errn, "The URL's port is not between 1 and 65535", url);
        ep->port = (int)port;
    }
    if (*p && strcmp(p, "/") && strcmp(p, "/v1") && strcmp(p, "/v1/"))
        return fail(err, errn, "The URL may end with /v1 only", url);

    char port[8];
    snprintf(port, sizeof port, "%d", ep->port);
    struct addrinfo hints = {.ai_socktype = SOCK_STREAM, .ai_flags = AI_NUMERICSERV}, *list = NULL;
    int rc = getaddrinfo(ep->host, port, &hints, &list);
    if (rc) {
        snprintf(err, errn, "Cannot find the host %.200s: %s", ep->host, gai_strerror(rc));
        return -1;
    }
    for (struct addrinfo *a = list; a; a = a->ai_next) {
        // every address counts for the rule, also those past the ones that are kept
        if (addr_classify(a->ai_addr) == ADDR_REMOTE) ep->remote = 1;
        if (ep->n_addr == ENDPOINT_MAX_ADDRESSES || a->ai_addrlen > sizeof ep->addr[0]) continue;
        memcpy(&ep->addr[ep->n_addr], a->ai_addr, a->ai_addrlen);
        ep->addr_len[ep->n_addr++] = a->ai_addrlen;
    }
    freeaddrinfo(list);
    return ep->n_addr ? 0 : fail(err, errn, "The host has no address", url);
}
