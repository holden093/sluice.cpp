// The per-model settings file and the request body made from it. The file has the format of sluice's model profiles and is
// read by the same parser (src/profile.c).
#ifndef SLUICE_AGENT_REQUEST_H
#define SLUICE_AGENT_REQUEST_H

#include <stddef.h>

#include "profile.h"

// st gets only what the file says (top level). 0, or -1 with the reason in err.
int agent_settings_load(const char *path, settings *st, char *err, size_t errn);
// The body of a streamed chat request with one user message; temperature, top_p, top_k, min_p, presence_penalty, think and
// effort are sent when st has them. max_tokens 0: not sent. malloc'd; NULL if the prompt is not UTF-8 or memory is short.
char *agent_request_json(const settings *st, const char *model, const char *prompt, long max_tokens);

typedef struct {
    char *id, *name, *arguments;  // as the model gave them; arguments is a string that should hold a JSON object
} chat_call;

typedef struct {
    const char *role;  // "user", "assistant" or "tool"
    char *content;
    char *reasoning;      // assistant: its thinking, or NULL
    chat_call *calls;     // assistant: the tools it asked for
    size_t n_calls;
    char *tool_call_id;  // tool: the call this answers
} chat_message;

// The same with a whole conversation. tools: the JSON array of the tools to offer, or NULL.
// system: the system prompt, sent as the first message of the request, or NULL for none.
char *agent_chat_json(const settings *st, const char *model, const char *system, const chat_message *messages, size_t n,
                      const char *tools, long max_tokens);

#endif
