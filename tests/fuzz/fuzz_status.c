// Fuzzes how the agent reads the server's status (src/agent/status.c): the JSON of GET /v1/sluice/status, and the whole answer of
// the server as the poller sees it. status.c is compiled into this file, so that no socket is needed.
//
// Input: the first byte chooses what the rest is. Even: a JSON text for status_parse. Odd: the bytes of an HTTP answer, given to the
// poller's own finish() as it would hold them after reading the socket (the buffer is exactly as long as what came).
#include "../../src/agent/status.c"

#include <stdint.h>

#include "support.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

// every text is zero-ended inside its array; every number is either "absent" (negative) or a sane value
static void check(const status_data *d) {
    if (strlen(d->state) >= sizeof d->state || strlen(d->model_file) >= sizeof d->model_file || strlen(d->quantization) >= sizeof d->quantization ||
        strlen(d->cache_phase) >= sizeof d->cache_phase || strlen(d->thinking_default) >= sizeof d->thinking_default ||
        strlen(d->throttle_reasons) >= sizeof d->throttle_reasons)
        fz_fail("a text of the status is not zero-ended");
    const char *texts[] = {d->state, d->model_file, d->quantization, d->cache_phase, d->thinking_default, d->throttle_reasons};
    for (size_t i = 0; i < sizeof texts / sizeof *texts; i++)
        for (const char *c = texts[i]; *c; c++)
            if ((unsigned char)*c < 0x20 || *c == 0x7f) fz_fail("a text of the status holds a control character");
    const double reals[] = {d->speed_live, d->speed_last, d->speed_prompt, d->hit_rate};
    for (size_t i = 0; i < sizeof reals / sizeof *reals; i++)
        if (!(reals[i] == -1 || (reals[i] >= 0 && reals[i] < 1e15))) fz_fail("a speed or rate of the status is out of range");
    const long long counts[] = {d->ctx_used, d->ctx_limit, d->cache_size, d->cache_target, d->mem_available, d->mem_limit, d->gpu_clock,
                                d->queue_waiting, d->draft_max, d->drafted, d->accepted};
    for (size_t i = 0; i < sizeof counts / sizeof *counts; i++)
        if (counts[i] < -1 || counts[i] >= 1000000000000000ll) fz_fail("a count of the status is out of range");
    if (d->gpu_throttled < -1 || d->gpu_throttled > 1) fz_fail("gpu_throttled is out of range");
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    fz_input();
    static int armed;
    if (!armed++) {
        fz_expect("status-parsed", 223);
        fz_expect("status-refused", 4398);
        fz_expect("answer-finished", 377);
        fz_expect("answer-took-a-status", 138);
    }
    if (!size) return 0;
    const int whole = data[0] & 1;
    // status_parse gets exactly the text; the poller's buffer has a zero byte after what was read (status.c: advance), as fz_copy gives
    char *text = whole ? fz_copy(data + 1, size - 1) : fz_exact(data + 1, size - 1);
    if (!whole) {
        status_data d;
        if (status_parse(text, size - 1, &d)) {
            fz_reach("status-parsed");
            check(&d);
        } else {
            fz_reach("status-refused");
        }
    } else {
        status_poll *p = calloc(1, sizeof *p);
        if (!p) abort();
        p->fd = -1;
        p->last_started = -1;
        absent(&p->d);
        p->buf = text;  // finish() frees it through close_request
        p->len = size - 1;
        p->cap = size;
        p->state = S_READING;
        text = NULL;
        finish(p);
        fz_reach("answer-finished");
        if (p->d.answered && p->d.extension) {
            fz_reach("answer-took-a-status");
            check(&p->d);
        }
        status_poll_free(p);
    }
    free(text);
    return 0;
}
