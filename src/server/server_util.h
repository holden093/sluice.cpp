// Internal timing helper shared within src/server/ (keeps server_core independent of src/util.h).
#ifndef SLUICE_SERVER_UTIL_H
#define SLUICE_SERVER_UTIL_H

#include <time.h>

static inline long long srv_now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

#endif
