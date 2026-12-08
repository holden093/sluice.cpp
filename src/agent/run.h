// Running a classified command inside a bubblewrap sandbox. Nothing runs outside it.
#ifndef SLUICE_AGENT_RUN_H
#define SLUICE_AGENT_RUN_H

#include <stddef.h>

#include "command.h"

#define RUN_TIMEOUT_S 120
#define RUN_MAX_OUTPUT (64 * 1024)

typedef struct {
    int approved;       // the user said yes to this command (needed for CMD_ASK)
    int system_access;  // the user's yes included system access: the command gets both service buses (needs approved)
    int timeout_s;      // 0: RUN_TIMEOUT_S
    size_t max_output;  // 0: RUN_MAX_OUTPUT
    // output and error output of the command, as they arrive (any bytes); after the cap, one notice
    void (*output)(void *user, const char *data, size_t len);
    int (*stop)(void *user);  // asked at least every 100 ms: nonzero kills the command; may be NULL
    void *user;
    const char *bwrap;  // NULL: /usr/bin/bwrap or /bin/bwrap
} run_options;

typedef struct {
    int exit_code;  // -1 if the command was killed here
    int signal;     // the signal that ended it, or 0
    int timed_out, cancelled, truncated;
    size_t bytes;  // of output the command made
    int system_access;  // the command ran with system access, as the user granted
    int user_bus;       // the command could reach the user's service bus (system access, or a [user-bus] pattern)
    int system_bus;     // the same for the system's bus (system access, or a [system-bus] pattern)
} run_result;

// 0 if the command ran (see res), or -1 and nothing was run, with the reason in err.
int command_run(const command *c, const run_options *opt, run_result *res, char *err, size_t errn);

#endif
