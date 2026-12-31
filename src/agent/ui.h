// The full-screen chat (screen.h) on the terminal (term.h), talking to the server (client.h).
#ifndef SLUICE_AGENT_UI_H
#define SLUICE_AGENT_UI_H

#include "command.h"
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
    int main_screen;          // 0 (default): fixed-viewport alternate screen; 1: main screen with native scrollback
    const char *rules_error;  // why AGENTS.md cannot be read, or NULL
    const char *theme;        // "dark", "light" or "auto"
    int ascii;                // ASCII characters only, whatever the locale says
    int tool_rounds;          // the most rounds of tool calls in one turn
    int approval_delay_ms;    // how long a new approval card ignores the keys
    const allowlist *allow;   // the commands that run without asking, or NULL
    int command_seconds;      // the time limit of a command
    const char *system;       // the system prompt, sent first in every request, or NULL
    int compact_keep;         // turns kept as they are by /compact
    int compact_at;           // the share of the context (percent) at which /compact is offered; 0: never
    int auto_compact_at;      // the share at which the conversation is compacted by itself; 0: never (then /compact is offered)
    long context_tokens;      // the context in tokens as set by the user, or 0: the server's model list says
    const char *compact_instruction;  // the text sent with the conversation to have it summarised
    int persona;              // 1: the persona of the prompt file is sent; 0: only the safety rules (--persona none)
    int chat_mode;            // 1: plain chat mode (no tools, no AGENTS.md/project chrome, hide /undo & /changes)
    const char *app_name;     // header / resume program name ("sluice-agent", "sluice-cli", or "sluice"); NULL -> "sluice-agent"
    struct session *session;  // where the conversation is saved (taken over), or NULL
    const char *session_error;  // why there is none
    const char *resume_id;    // the session to restore the conversation from (the one in session), or NULL
    const char *prompt_note;  // one line to show at the start about where the prompt came from, or NULL
    const char *const *images; // startup --image paths attached to the first user message
    size_t n_images;
} ui_config;

// Runs until the user leaves. 0, or -1 if there is no memory.
int ui_run(const ui_config *cfg);

#endif
