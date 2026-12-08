// The endpoints of docs/dev/server-api.md over the transport (server.h) and an engine (engine.h): one running request, a
// bounded queue, and the status stream.
//
// Use: api_create; srv_create with handler = api_handle, observe = api_observe and user = the api; srv_watch(server, engine_fd(engine)); then loop
// srv_poll(server, api_wait_ms(api)) and api_pump(api). To end: srv_destroy, engine_destroy, api_destroy, in this order
// (the engine reads the running and the counted requests until it is destroyed).
#ifndef SLUICE_SERVER_API_H
#define SLUICE_SERVER_API_H

#include <stdio.h>

#include "engine.h"
#include "server.h"

typedef struct api api;

#define API_MAX_QUEUE 64
#define API_MAX_SUBSCRIBERS 8  // of /v1/sluice/events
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
void api_destroy(api *a);

#endif
