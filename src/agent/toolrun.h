// The tools the model can ask for: their declarations, and one call from its JSON arguments to the result that goes back
// and the words of its card. read_file and search are sluice's read tools (src/tools.c) with their path rules; edit_file uses
// the edit core (edit.h); run_command uses the command core (command.h, run.h). What needs the user's yes is asked through
// the caller's function. No screen code.
#ifndef SLUICE_AGENT_TOOLRUN_H
#define SLUICE_AGENT_TOOLRUN_H

#include "command.h"
#include "edit.h"
#include "request.h"

#define TOOL_ROUNDS_DEFAULT 20  // of tool calls in one turn
#define TOOL_ROUNDS_MAX 1000
#define TOOL_SECONDS 60         // a read or search that takes longer is ended
#define COMMAND_SECONDS_MAX 3600  // the longest time limit that can be set for a command (the default is RUN_TIMEOUT_S)
#define COMMAND_MAX 16384       // bytes of a command: a longer one cannot be judged by looking at it

// The "tools" array of a request, as JSON. malloc'd; NULL without memory.
char *agent_tools_json(void);

typedef enum { QUESTION_EDIT, QUESTION_READ, QUESTION_COMMAND, QUESTION_SYSTEM } question_kind;

typedef struct {
    question_kind kind;
    const char *path;  // the target
    const char *why;   // the model's reason, "" for none
    const char *diff;  // of an edit; the command of a command question; else ""
    const char *folder;  // of a read: the hidden or outside folder that could be allowed for the session, or ""
    int creates, hidden;
    int user_bus, system_bus;  // QUESTION_SYSTEM: the channels asked for
    size_t added, removed;
} tool_question;

// FOLDER: yes, and for the folder. WITHOUT: run the command, but without the access asked for.
typedef enum { ANSWER_YES, ANSWER_NO, ANSWER_CANCELLED, ANSWER_FOLDER, ANSWER_WITHOUT } tool_answer;

// the hidden or outside folders the user has allowed to be read, until the program ends
#define MAX_GRANTS 64
typedef struct {
    struct {
        char *folder;  // relative to the project (hidden) or absolute (outside), links resolved
        time_t when;
    } g[MAX_GRANTS];
    size_t n;
} tool_grants;

typedef struct {
    // asked at least every 50 ms while a call runs; nonzero kills the call
    int (*stop)(void *user);
    // asks the user and waits; reason gets what the user wants the model to know about a no
    tool_answer (*ask)(void *user, const tool_question *q, char *reason, size_t n);
    edit_session *edits;  // NULL: files cannot be changed
    tool_grants *grants;
    const allowlist *allow;  // as read when the program started, or NULL
    int command_seconds;     // the time limit of a command
    void (*running)(void *user, const char *line);  // a command starts now
    void *user;
} tool_env;

typedef struct {
    char *result;      // what the model gets: valid UTF-8; a failure begins with "error: ". malloc'd, NULL without memory
    char *details;     // what the card shows instead of the result, or NULL. malloc'd
    char title[300];   // the card: what was asked, in the model's words (not safe to print as it is)
    char note[300];    // why it failed, or how many matches; "" for none
    int failed;
    int wrote;         // a file was changed: added and removed say by how much
    size_t added, removed;
    long first, last;  // the lines read, 0 for none
    long ms;           // the time it took, -1 if it did not run
    // run_command: the command, malloc'd (NULL for other tools)
    char *command;
    char why[400];  // the model's reason
    int elevated;   // it asks for other rights: shown for the user to run, never run here
    int ran;        // then: how it ended
    int exit_code, signal, timed_out, cancelled, approved;
    int granted_user_bus, granted_system_bus;  // what the user opened for it
    size_t bytes;  // of output
    chat_image *images;  // view_image: loaded images to attach to the tool message (transferred or freed in tool_outcome_free)
    size_t n_images;
} tool_outcome;

// Runs one call; reads and searches in a child process.
void tool_run(const char *name, const char *arguments, const tool_env *env, tool_outcome *out);
// The outcome of a call that is not run at all; why says why.
void tool_skip(const char *name, const char *arguments, const char *why, tool_outcome *out);
void tool_outcome_free(tool_outcome *out);

#endif
