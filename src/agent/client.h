// One streamed chat request to an OpenAI-style server (sluice-server, docs/dev/server-api.md), over a Unix socket or TCP.
// One thread; the caller's functions are called while the reply arrives. Everything a server sends is untrusted text.
#ifndef SLUICE_AGENT_CLIENT_H
#define SLUICE_AGENT_CLIENT_H

#include <stddef.h>

#include "endpoint.h"

typedef struct {
    void *user;
    // pieces of the reply, in order; text is followed by a 0 byte
    void (*reasoning)(void *user, const char *text, size_t len);
    void (*content)(void *user, const char *text, size_t len);
    // a piece of tool call number index: id and name come with the first piece (else NULL), arguments in parts
    void (*tool_call)(void *user, int index, const char *id, const char *name, const char *arguments);
    // asked at least every 100 ms: nonzero cancels, by closing the connection
    int (*stop)(void *user);
} agent_handlers;

typedef enum {
    AG_OK,          // the reply is complete; finish says how it ended
    AG_SERVER,      // the server answered with an error
    AG_CONNECTION,  // no server, a broken or silent connection, or an answer that is no reply
    AG_CANCELLED,   // by stop
} agent_status;

typedef struct {
    agent_status status;
    int http_status;   // 0 if none arrived
    int context_full;  // the server's error type is "context_full": the conversation is too long for it
    char finish[24];   // "stop", "length", "tool_calls", ...
    char detail[200];  // sluice_finish_detail: why a "length" end came that neither max_tokens nor the context made; else empty
    long long prompt_tokens, completion_tokens;  // -1 if the server did not say
    long long cached_tokens;                     // of the prompt, from usage.prompt_tokens_details; -1 if the server did not say
    double speed_prompt, speed_gen;              // encode/decode tok/s (from server timings or client clock); negative if unknown
    char error[700];   // plain English, for AG_SERVER and AG_CONNECTION
} agent_result;

// body: the JSON of POST /v1/chat/completions with "stream": true. api_key: NULL for none; sent over TCP only.
// timeout_s: how long the server may send nothing (a queued request is silent until its turn).
void agent_chat(const endpoint *ep, const char *api_key, const char *body, size_t len, int timeout_s,
                const agent_handlers *h, agent_result *res);

// GET path. Returns the HTTP status with the body (malloc'd, at most 1 MiB), or -1 with the reason in why.
int agent_get(const endpoint *ep, const char *api_key, const char *path, int timeout_s, char **body, size_t *len, char *why,
              size_t n);

#endif
