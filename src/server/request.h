// The body of POST /v1/chat/completions (docs/dev/server-api.md): parsing and validation.
#ifndef SLUICE_SERVER_REQUEST_H
#define SLUICE_SERVER_REQUEST_H

#include <stddef.h>

#include "engine.h"

typedef struct {
    engine_request engine;  // points into memory owned by this object
    int anthropic;          // a request of the Messages API
    const char *model;      // Messages API: as sent, to be echoed
    const char *const *ignored;  // Messages API: the names of the unknown fields that were left unread
    size_t n_ignored;
    int show_thinking;  // Messages API: the answer carries the thinking as blocks
    const char *const *dropped;  // Messages API: the types of the tools that were left out (not custom tools)
    size_t n_dropped;
    const char *fallback;        // Messages API: the tool_choice that could not be kept ("any" or a name), or NULL
    int stream, include_usage;
} chat_request;

// NULL on a bad request, with a plain English reason in err. presets: the known names, ended by NULL (or NULL for none).
chat_request *chat_request_parse(const char *body, size_t len, const char *const *presets, char *err, size_t errn);
// The body of POST /v1/messages (Anthropic's Messages API), into the same engine request. counting: the body of
// /v1/messages/count_tokens, where max_tokens is not needed.
chat_request *messages_request_parse(const char *body, size_t len, const char *const *presets, int counting, char *err,
                                     size_t errn);
void chat_request_free(chat_request *r);

#endif
