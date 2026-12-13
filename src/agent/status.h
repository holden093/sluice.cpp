// The server's status (GET /v1/sluice/status, docs/dev/server-api.md), asked for without ever waiting: one request at a time,
// moved on a little each time the screen's loop comes round, at a bounded rate. docs/dev/agent.md, "The status".
#ifndef SLUICE_AGENT_STATUS_H
#define SLUICE_AGENT_STATUS_H

#include "endpoint.h"

#define STATUS_TIMEOUT_MS 2000   // a request that has not been answered by then is given up
#define STATUS_MIN_GAP_MS 500    // two requests are never nearer than this, whatever asks
#define STATUS_LIVE_MS 1000      // the gap while a reply is coming
#define STATUS_IDLE_MS 5000      // the gap otherwise
#define STATUS_QUIET_MS 30000    // the gap after a minute of no key and no reply
#define STATUS_HISTORY 8         // answers kept for the list of speeds

typedef struct {
    int answered;     // an answer has come: a status, or the news that there is none
    int extension;    // the server has /v1/sluice/status (an answer 200 with the object); 0 for a server that answers 404
    int unavailable;  // the last request failed or timed out (not 404): "status unavailable"
    unsigned long serial;  // goes up with each good answer
    char state[32];   // "" when absent; the numbers below are negative when absent
    char model_file[200], quantization[48], cache_phase[32], thinking_default[32], throttle_reasons[64];
    double speed_live, speed_last, speed_prompt, hit_rate;
    long long ctx_used, ctx_limit, cache_size, cache_target, mem_available, mem_limit, gpu_clock, queue_waiting;
    long long draft_max, drafted, accepted;
    int gpu_throttled;  // -1: absent
} status_data;

typedef struct status_poll status_poll;

// NULL without memory. api_key: sent over TCP only.
status_poll *status_poll_new(const endpoint *ep, const char *api_key);
void status_poll_free(status_poll *p);
// Moves the request in flight on with what has arrived (no waiting), and starts one if gap_ms has passed since the last one began
// (and STATUS_MIN_GAP_MS in any case). now: a monotonic clock in milliseconds. 1 if status_poll_data changed.
int status_poll_step(status_poll *p, long long now, int gap_ms);
// The next step starts a request as soon as STATUS_MIN_GAP_MS allows (after a reply, say).
void status_poll_now(status_poll *p);
int status_poll_busy(const status_poll *p);
const status_data *status_poll_data(const status_poll *p);
// The text of an answer as the poller reads it (for the tests): 1 and the data, or 0 if it is no status.
int status_parse(const char *json, size_t len, status_data *out);

#endif
