// Running a classified command inside a bubblewrap sandbox. Nothing runs outside it.
#ifndef SLUICE_AGENT_RUN_H
#define SLUICE_AGENT_RUN_H

#include <stddef.h>

#include "command.h"

#define RUN_TIMEOUT_S 120
#define RUN_MAX_OUTPUT (64 * 1024)

typedef struct {
    int approved;       // the user said yes to this command (needed for CMD_ASK)
    // The user's yes to one channel each (needs approved): the user's services (session bus and service manager), and the
    // system bus. Neither gives the other, and nothing gives the sockets of container daemons.
    int grant_user_bus, grant_system_bus;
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
    int network_off;  // it ran without a network (see run_network_off)
    int granted_user_bus, granted_system_bus;  // the channels the user granted
    int user_bus;       // the command could reach the user's service bus (a grant, or a [user-bus] pattern)
    int system_bus;     // the same for the system's bus (a grant, or a [system-bus] pattern)
} run_result;

// Call first in main of a program that runs commands: inside the sandbox the program is started once more to shut abstract
// unix sockets off before the command starts.
void run_helper(int argc, char **argv);
// 1 if this kernel cannot shut abstract sockets off (no Landlock ABI 6): commands then run without a network.
int run_network_off(void);

// Adds a folder or file of the user's home that every command may read (never write): "~/..." or absolute. Refused, with the
// reason in err: what is not inside the home folder, and what is, holds or lies in a place for secrets.
int run_home_read(const char *path, char *err, size_t errn);
// What has been added, as "~/a, ~/b"; "" for nothing.
const char *run_home_listed(void);
void run_home_forget(void);

// 0 if the command ran (see res), or -1 and nothing was run, with the reason in err.
int command_run(const command *c, const run_options *opt, run_result *res, char *err, size_t errn);

#endif
