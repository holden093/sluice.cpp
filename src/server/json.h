// The error object of docs/dev/server-api.md: {"error":{"type","message","hint"}}.
#ifndef SLUICE_SERVER_JSON_H
#define SLUICE_SERVER_JSON_H

#include <stddef.h>

#include "server.h"

// A malloc'd JSON text (caller frees), its length in *len. hint may be NULL (then it is left out).
// NULL if the memory is short or a string is not UTF-8.
char *srv_error_json(const char *type, const char *message, const char *hint, size_t *len);
// Anthropic's error object, {"type":"error","error":{"type","message"},"request_id"}; the type follows from the status.
char *srv_anthropic_error_json(int status, const char *message, const char *request_id, size_t *len);
// srv_respond with an error; status 429 also gets Retry-After, 401 WWW-Authenticate. A request to the Messages API gets
// Anthropic's object (the hint joins the message, and 503 becomes 529), any other the object above.
int srv_respond_error(srv_conn *c, int status, const char *type, const char *message, const char *hint);
// The same with further complete "Name: value\r\n" header lines.
int srv_respond_error_with(srv_conn *c, int status, const char *type, const char *message, const char *hint,
                           const char *extra_headers);

#endif
