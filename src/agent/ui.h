// The full-screen chat (screen.h) on the terminal (term.h), talking to the server (client.h).
#ifndef SLUICE_AGENT_UI_H
#define SLUICE_AGENT_UI_H

#include "endpoint.h"
#include "profile.h"

typedef struct {
    const endpoint *ep;
    const char *api_key;  // or NULL
    const char *model;
    const settings *st;
    long max_tokens;
    int timeout_s;
    int rules;  // of AGENTS.md; -1 if there is none
    int mouse;
} ui_config;

// Runs until the user leaves. 0, or -1 if there is no memory.
int ui_run(const ui_config *cfg);

#endif
