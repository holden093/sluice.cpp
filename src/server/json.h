// The error object of docs/dev/server-api.md: {"error":{"type","message","hint"}}.
#ifndef SLUICE_SERVER_JSON_H
#define SLUICE_SERVER_JSON_H

#include <stddef.h>

#include "server.h"

// A malloc'd JSON text (caller frees), its length in *len. hint may be NULL (then it is left out).
// NULL if the memory is short or a string is not UTF-8.
char *srv_error_json(const char *type, const char *message, const char *hint, size_t *len);
// srv_respond with that object; status 429 also gets Retry-After.
int srv_respond_error(srv_conn *c, int status, const char *type, const char *message, const char *hint);

#endif
