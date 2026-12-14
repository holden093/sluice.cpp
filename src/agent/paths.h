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

typedef enum { PATH_FINE, PATH_HIDDEN, PATH_OUTSIDE, PATH_SECRET } path_read;  // from harmless to worst

// The declaration of one of the read tools for a request, in the OpenAI form, as tools.c writes it. malloc'd; NULL if there
// is no such tool.
char *agent_read_tool_json(const char *name);

// A part of the path is ".git", in any case.
int agent_in_git(const char *rel);

// A word of a command line, taken as a file name ("~" stands for HOME): what reading it would mean by the read tools'
// rules. A word that names nothing is fine.
path_read agent_read_check(const char *word);
// Every secret file or directory (absolute path, links resolved) in the project. -1 if it holds too many entries or secrets
// to list them all.
int agent_secrets_each(void (*fn)(void *user, const char *path, int is_dir), void *user);
// The same for another folder; rel is its name for the rules. And whether a name by itself is secret by the rules.
int agent_secrets_under(const char *dir, const char *rel, void (*fn)(void *user, const char *path, int is_dir), void *user);
int agent_secret_name(const char *rel);

#endif
