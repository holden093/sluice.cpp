// Task mode: the tool loop of the chat screen without a terminal, an explicit approval policy and a run record. docs/dev/agent.md ("Task mode").
// No screen code. The conversation is not saved as a session.
#ifndef SLUICE_AGENT_TASK_H
#define SLUICE_AGENT_TASK_H

#include <stddef.h>

#include "command.h"
#include "endpoint.h"
#include "request.h"

// What a call that needs the user's yes gets. The default is TASK_NEVER. The two others exist only for the evaluation runner (task_runner_copy_check).
typedef enum {
    TASK_NEVER,  // nothing is approved: an edit and a command outside the allowlist are refused with the note of a reject
    TASK_EDITS,  // edits inside the project
    TASK_ALL,    // edits, and commands outside the allowlist. Nothing else: not sudo, not a system bus, not a hidden folder
} task_policy;

enum { TASK_EXIT_ROUNDS = 5, TASK_EXIT_TIME = 6 };  // the limit of tool rounds was reached; the time limit was reached

typedef struct {
    const endpoint *ep;
    const char *api_key;  // or NULL
    const char *model;
    const settings *st;
    long max_tokens;
    int timeout_s;           // of silence from the server
    const char *system;      // the system prompt, or NULL
    const char *task;        // the first user message
    int tool_rounds;         // rounds of tool calls
    int command_seconds;     // the time limit of a command
    int time_limit_s;        // of the whole run, 0 for none
    const allowlist *allow;  // or NULL
    task_policy policy;
    const char *record_path;  // the run record (JSON), written by this program, or NULL for none
} task_config;

// A record path is refused (-1, with the reason) if it is inside the project, if its folder is missing, or if it is a link or not a regular file.
// project: the project folder (agent_project_set has been called).
int task_record_path_check(const char *record, const char *project, char *why, size_t n);

// The unattended approval needs a task's own copy of a project: the project holds the file .sluice-task-copy (a regular file of this user, not a link)
// whose text is "sluice-task-copy 1", a newline and the project's real path, a newline; it has no .git; it does not hold the home folder.
// 0, or -1 with the reason.
int task_runner_copy_check(const char *project, char *why, size_t n);

// Runs the task: 0 done, 1 server error, 3 no server, 4 cut, 5 the round limit, 6 the time limit, 130 cancelled.
int task_run(const task_config *c);

#endif
