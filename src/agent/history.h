// The inputs of the user to one project: walked with Up and Down, searched with Ctrl+R, kept in the state folder (0600), at most
// HISTORY_MAX, each once (an input that is sent again moves to the end). docs/dev/agent.md, "Sessions and input history".
#ifndef SLUICE_AGENT_HISTORY_H
#define SLUICE_AGENT_HISTORY_H

#include <stddef.h>

#define HISTORY_MAX 500
#define HISTORY_ENTRY_MAX 16384  // bytes: a longer input is walked in this session and not kept in the file

typedef struct {
    char **v;  // oldest first
    size_t n;
    char path[4200];  // "" when there is no place for the file
    char project[4200];
} input_history;

// Reads the file of this project, if there is one. A line that is not an input is skipped.
void history_open(input_history *h, const char *project);
// Adds an input, writes the file. 0, or -1 if the file could not be written (the input is in the list all the same).
int history_add(input_history *h, const char *text);
void history_free(input_history *h);

#endif
