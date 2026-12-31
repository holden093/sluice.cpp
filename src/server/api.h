// The endpoints of docs/dev/server-api.md over the transport (server.h) and an engine (engine.h): one running request, a
// bounded queue, and the status stream.
//
// Use: api_create; srv_create with handler = api_handle, observe = api_observe and user = the api; srv_watch(server, engine_fd(engine)); then loop
// srv_poll(server, api_wait_ms(api)) and api_pump(api). To end: srv_destroy, engine_destroy, api_destroy, in this order
// (the engine reads the running, the waiting, the tokenized and the counted requests until it is destroyed).
// A chat request is tokenized by the engine as soon as it is accepted, beside the running turn (engine.h); its turn starts when the slot is free
// and its tokens are here, in the order of arrival among the requests whose tokens are here.
#ifndef SLUICE_SERVER_API_H
#define SLUICE_SERVER_API_H

#include <stdio.h>

#include "engine.h"
#include "server.h"

typedef struct api api;

#define API_MAX_QUEUE 64
#define API_MAX_SUBSCRIBERS 8  // of /v1/sluice/events and /v1/sluice/experts/stream
#define API_MAX_ORPHANS 8      // tokenizations of clients that left that are still in flight, on top of the queue and the running request (engine.h)
#define API_MAX_COUNTS 8       // count_tokens requests that the engine has not answered yet

// queue: how many requests may wait behind the running one (0 to API_MAX_QUEUE). NULL if it is out of range or no memory.
api *api_create(engine *e, int queue);
void api_handle(srv_conn *c, const srv_request *r, void *user);
// Where notices go (an ignored request field, once for each name); stderr by default, NULL for none.
void api_set_log(api *a, FILE *log);
// For srv_config.observe: counts the answers for GET /metrics.
void api_observe(void *user, const char *target, int status);
// Passes on what the engine has produced, starts the next request, sends status changes.
void api_pump(api *a);
// How long srv_poll may wait before api_pump has timed work to do; -1 for no limit.
int api_wait_ms(const api *a);
// The per-request prompt cap (docs/dev/server-api.md, "Limits of a prompt"). max_prompt_bytes: the text of the prompt (messages, reasoning,
// tool calls, tools, prefill), checked before it is tokenized; 0 for API_DEFAULT_PROMPT_BYTES. max_prompt_tokens: checked after; 0 for the
// engine's context limit (the answer is then context_full, not too_large). Over a cap: status 413 (bytes, or tokens when one is given).
#define API_DEFAULT_PROMPT_BYTES (4 << 20)
void api_set_limits(api *a, long long max_prompt_bytes, long long max_prompt_tokens);
// Idle timeout (ms) after which auto-enabled expert telemetry turns off when no stream or poll is active. Default 10000 ms.
void api_set_expert_idle_ms(api *a, long long ms);
// Enables or disables serving the embedded web console at / and /web/* (default 1).
void api_set_web(api *a, int enabled);
void api_destroy(api *a);

#endif
