// What may be done with a command line the model asks for. Nothing here runs anything (run.h does) and nothing draws.
#ifndef SLUICE_AGENT_COMMAND_H
#define SLUICE_AGENT_COMMAND_H

#include <stddef.h>

typedef enum {
    CMD_ALLOWED,   // plain words that match the allowlist: runs without a question, without a shell
    CMD_ASK,       // anything else: runs only after the user's yes, as a shell command
    CMD_ELEVATED,  // asks for other rights (sudo, ...): never run; the user is told to run it
    CMD_SECRET,    // allowlisted, but names a secret file: never run
} command_class;

// The patterns of the section "## Read-Only Allowlist" of the project's AGENTS.md.
typedef struct allowlist allowlist;

// text: the content of an AGENTS.md. NULL without memory.
allowlist *allowlist_parse(const char *text);
// AGENTS.md of the project (agent_project_set must have been called). A missing file gives an empty list. NULL with the
// reason in err.
allowlist *allowlist_load(char *err, size_t errn);
void allowlist_free(allowlist *a);
size_t allowlist_size(const allowlist *a);
// The items of the section that were not taken (shell syntax, or "*" as the command), one per line; "" if none.
const char *allowlist_ignored(const allowlist *a);

typedef struct {
    command_class cls;
    char *line;   // the command as given
    char **argv;  // its words, ended by NULL; only of an allowed command
    int argc;
    int user_bus;    // allowed by a pattern marked [user-bus]
    int system_bus;  // allowed by a pattern marked [system-bus]
    char why[400];  // for the user: why it is not simply run; "" if it is
} command;

// Needs agent_project_set (paths.h). allow may be NULL. 0, or -1 without memory.
int command_classify(const char *line, const allowlist *allow, command *out);
void command_free(command *c);

#endif
