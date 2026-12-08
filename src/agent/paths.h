// Where the agent may write. The project folder and the secret and hidden rules are those of sluice's read tools: paths.c is
// compiled together with src/tools.c and calls its functions.
#ifndef SLUICE_AGENT_PATHS_H
#define SLUICE_AGENT_PATHS_H

#include <limits.h>
#include <stddef.h>

typedef struct {
    int dirfd;           // the directory that holds the file, opened from the project folder without following links
    char rel[PATH_MAX];  // the file, relative to the project folder, with links resolved
    const char *name;    // its last part, inside rel
    int exists;
    int hidden;          // a part begins with '.': writing it needs the user's yes
} agent_path;

// Sets the project folder (one per process). 0, or -1 if it is no directory.
int agent_project_set(const char *root, char *err, size_t errn);
const char *agent_project(void);
// A path as the model gives it, relative to the project or absolute. Refused: outside the project (also through a link),
// secret files, anything under .git, a link that leads nowhere, a missing directory. 0, or -1 with the reason in err;
// then nothing is open. The caller closes dirfd.
int agent_path_open(const char *arg, agent_path *out, char *err, size_t errn);

#endif
