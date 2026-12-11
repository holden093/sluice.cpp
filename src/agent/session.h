// Sessions: a conversation saved as it goes, one JSON line per event, in a file of the user's state folder (docs/dev/agent.md,
// "Sessions and input history"). The file holds what the user approved to be read: it is 0600, in a 0700 folder, and never in the project.
#ifndef SLUICE_AGENT_SESSION_H
#define SLUICE_AGENT_SESSION_H

#include <stddef.h>
#include <time.h>

#include "request.h"
#include "yyjson.h"

#define SESSION_ID_MAX 40

typedef struct session session;

// A folder of ours in the state folder (0700, made with the ones above it): <state>/NAME. Refused when it would lie inside the
// project, or the project inside it. 0 with the path in out, or -1 with the reason in err.
int agent_state_subdir(const char *name, const char *project, char *out, size_t n, char *err, size_t errn);

// $XDG_STATE_HOME/sluice/agent (else ~/.local/state/sluice/agent). 0, or -1 with the reason in err.
int agent_state_dir(char *out, size_t n, char *err, size_t errn);

// A new session of this project, or NULL with the reason in err (the chat then goes on, unsaved). prompt: the prompt file used.
session *session_new(const char *project, const char *model, const char *prompt, char *err, size_t errn);
// An earlier session of this project, to be added to. NULL with the reason in err (another project's, or none such).
session *session_reopen(const char *id, const char *project, char *err, size_t errn);
// One event, a JSON object without a newline, written with one write call at the end of the file. 0, or -1: after the first
// failure nothing more is written.
int session_log(session *s, const char *json);
// A message of the conversation as an event.
int session_log_message(session *s, const chat_message *m);
const char *session_id(const session *s);
void session_close(session *s);

typedef struct {
    char id[SESSION_ID_MAX];
    time_t when;
    char *first;  // the first line of the first prompt, cut
    int turns;    // prompts of the user
    char model[120];
} session_info;

// The sessions of a project, oldest first. 0, or -1 if the folder cannot be read.
int session_list(const char *project, session_info **out, size_t *n);
void session_list_free(session_info *v, size_t n);
// The newest session of the project. 0, or -1 with the reason in err.
int session_latest(const char *project, char *id, size_t n, char *err, size_t errn);
// Every event of a session, in order, to fn. A line that is not JSON is skipped (a crash can cut the last one). The number of
// events, or -1 with the reason in err (also when the session is of another project).
int session_replay(const char *id, const char *project, void (*fn)(void *user, yyjson_val *event), void *user, char *err,
                   size_t errn);

// How many lines the last session_replay skipped because they are no JSON (a crash can cut the last one).
int session_replay_skipped(void);

#endif
