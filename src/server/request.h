// The body of POST /v1/chat/completions (docs/dev/server-api.md): parsing and validation.
#ifndef SLUICE_SERVER_REQUEST_H
#define SLUICE_SERVER_REQUEST_H

#include <stddef.h>

#include "engine.h"

typedef struct {
    engine_request engine;  // points into memory owned by this object
    int stream, include_usage;
} chat_request;

// NULL on a bad request, with a plain English reason in err. presets: the known names, ended by NULL (or NULL for none).
chat_request *chat_request_parse(const char *body, size_t len, const char *const *presets, char *err, size_t errn);
void chat_request_free(chat_request *r);

#endif
