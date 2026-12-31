// Small internal helpers shared within src/agent/.
#ifndef SLUICE_AGENT_UTIL_H
#define SLUICE_AGENT_UTIL_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static inline long long agent_now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

// RFC 4648 Base64 encoding with '=' padding and no line wrap or NUL terminator.
// Writes ((len + 2) / 3) * 4 bytes to out and returns that count.
static inline size_t agent_b64_encode(const void *in, size_t len, char *out) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const unsigned char *src = (const unsigned char *)in;
    size_t j = 0;
    for (size_t i = 0; i < len; i += 3) {
        const uint32_t a = src[i];
        const uint32_t b = i + 1 < len ? src[i + 1] : 0;
        const uint32_t c = i + 2 < len ? src[i + 2] : 0;
        const uint32_t v = (a << 16) | (b << 8) | c;
        out[j++] = tbl[(v >> 18) & 0x3f];
        out[j++] = tbl[(v >> 12) & 0x3f];
        out[j++] = i + 1 < len ? tbl[(v >> 6) & 0x3f] : '=';
        out[j++] = i + 2 < len ? tbl[v & 0x3f] : '=';
    }
    return j;
}

// 1 if path is dir or lies inside dir (case-sensitive, handles root "/").
static inline int agent_path_within(const char *path, const char *dir) {
    const size_t n = strlen(dir);
    return !strncmp(path, dir, n) && (!path[n] || path[n] == '/' || !strcmp(dir, "/"));
}

#endif
