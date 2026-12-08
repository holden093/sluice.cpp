// The full-screen chat (screen.h) on the terminal (term.h), talking to the server (client.h).
#ifndef SLUICE_AGENT_UI_H
#define SLUICE_AGENT_UI_H

#include "endpoint.h"
#include "profile.h"

#define APPROVAL_DELAY_MS 600
#define APPROVAL_DELAY_MAX 10000

typedef struct {
    const endpoint *ep;
    const char *api_key;  // or NULL
    const char *model;
    const settings *st;
    long max_tokens;
    int timeout_s;
    int rules;  // of AGENTS.md; -1 if there is none
    int mouse;
    const char *rules_error;  // why AGENTS.md cannot be read, or NULL
    const char *theme;        // "dark", "light" or "auto"
    int ascii;                // ASCII characters only, whatever the locale says
    int tool_rounds;          // the most rounds of tool calls in one turn
    int approval_delay_ms;    // how long a new approval card ignores the keys
} ui_config;

// Runs until the user leaves. 0, or -1 if there is no memory.
int ui_run(const ui_config *cfg);

#endif
