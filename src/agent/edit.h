// Changing files of the project: propose (exact match, diff), apply (atomic, with a snapshot), undo. No screen code.
#ifndef SLUICE_AGENT_EDIT_H
#define SLUICE_AGENT_EDIT_H

#include <stddef.h>
#include <time.h>

#define EDIT_MAX_BYTES (8u << 20)  // of a file, before and after

typedef struct edit_session edit_session;

typedef struct {
    char *path;  // relative to the project, links resolved
    char *diff;
    size_t added, removed;  // lines
    int creates;
    int hidden;  // edit_apply needs allow_hidden
    // what the file was when it was read, and what it will be
    char *before, *after;
    size_t before_len, after_len;
    struct timespec mtime;
} edit_proposal;

typedef struct {
    const char *path;
    const char *action;  // "edit" or "create"
    size_t added, removed;
    time_t when;
    int undone;
} edit_change;

// project: the folder that may be changed (one per process). Snapshots go under $XDG_STATE_HOME/sluice-agent/ (or
// ~/.local/state/sluice-agent/), in a directory of this session, made at the first write. NULL with the reason in err.
edit_session *edit_session_open(const char *project, char *err, size_t errn);
void edit_session_close(edit_session *s);
const char *edit_session_dir(const edit_session *s);  // "" before the first write

// Replaces old_text, which must occur exactly once, by new_text. If the file does not exist, old_text must be "" and the
// file is created with new_text. Reads only. 0, or -1 with the reason in err.
int edit_propose(edit_session *s, const char *path, const char *old_text, const char *new_text, edit_proposal *p,
                 char *err, size_t errn);
// Writes a proposal, unless the file has changed since it was read. 0, or -1 (nothing written) with the reason in err.
// After 0, err is "" or a warning (the change log could not be written).
int edit_apply(edit_session *s, const edit_proposal *p, int allow_hidden, char *err, size_t errn);
void edit_proposal_free(edit_proposal *p);

// Takes back the last change that is not yet taken back, unless the file has changed since. path gets its name.
// 0 (err "" or a warning), or -1 with the reason in err.
int edit_undo(edit_session *s, char *path, size_t pathn, char *err, size_t errn);

size_t edit_n_changes(const edit_session *s);
const edit_change *edit_change_at(const edit_session *s, size_t i);  // in the order they were made

#endif
