// The tools the model can ask for: their declarations, and one call from its JSON arguments to the result that goes back
// and the words of its card. read_file and search are sluice's read tools (src/tools.c) with their path rules; edit_file uses
// the edit core (edit.h); run_command is declared and answered "not available yet". What needs the user's yes is asked
// through the caller's function. No screen code.
#ifndef SLUICE_AGENT_TOOLRUN_H
#define SLUICE_AGENT_TOOLRUN_H

#include "edit.h"

#define TOOL_ROUNDS_DEFAULT 20  // of tool calls in one turn
#define TOOL_ROUNDS_MAX 1000
#define TOOL_SECONDS 60         // a call that takes longer is ended

// The "tools" array of a request, as JSON. malloc'd; NULL without memory.
char *agent_tools_json(void);

typedef enum { QUESTION_EDIT, QUESTION_READ } question_kind;

typedef struct {
    question_kind kind;
    const char *path;  // the target
    const char *why;   // the model's reason, "" for none
    const char *diff;  // of an edit, else ""
    const char *folder;  // of a read: the hidden folder that could be allowed for the session, or ""
    int creates, hidden;
    size_t added, removed;
} tool_question;

typedef enum { ANSWER_YES, ANSWER_NO, ANSWER_CANCELLED, ANSWER_FOLDER } tool_answer;  // FOLDER: yes, and for the folder

// the hidden folders the user has allowed to be read, until the program ends
#define MAX_GRANTS 64
typedef struct {
    struct {
        char *folder;  // relative to the project, links resolved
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
} tool_outcome;

// Runs one call; reads and searches in a child process.
void tool_run(const char *name, const char *arguments, const tool_env *env, tool_outcome *out);
// The outcome of a call that is not run at all; why says why.
void tool_skip(const char *name, const char *arguments, const char *why, tool_outcome *out);
void tool_outcome_free(tool_outcome *out);

#endif
