// Fuzzes the reader of the chat request body (request.c and yyjson): the input is the body.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "request.h"

static size_t text(const char *s) { return s ? strlen(s) : 0; }

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    static const char *const presets[] = {"coder", "planner", NULL};
    // a copy of exactly this size, so that a read past the end is seen
    char *body = malloc(size ? size : 1);
    if (!body) abort();
    if (size) memcpy(body, data, size);
    char err[256] = "";
    // both front ends read the same bytes
    chat_request *m = messages_request_parse(body, size, presets, (int)(size % 2), err, sizeof err);
    if (m && (!m->model || (!m->engine.n_messages))) abort();
    if (m && (m->engine.tool_choice == ENG_TOOL_REQUIRED || m->engine.tool_choice == ENG_TOOL_NAMED) && !m->engine.tools_json)
        abort();
    if (m) (void)(text(m->engine.tools_json) + text(m->engine.prefill) + text(m->engine.tool_name));
    if (!m && !err[0]) abort();
    for (size_t i = 0; m && i < m->engine.n_messages; i++)
    {
        const engine_message *x = &m->engine.messages[i];
        if (!text(x->role) || (!x->content && !x->n_tool_calls && !x->reasoning)) abort();
        (void)(text(x->content) + text(x->reasoning) + text(x->tool_call_id));
        for (size_t k = 0; k < x->n_tool_calls; k++) (void)(text(x->tool_calls[k].id) + text(x->tool_calls[k].name) + text(x->tool_calls[k].arguments));
    }
    for (size_t i = 0; m && i < m->n_ignored; i++)
        if (!m->ignored[i]) abort();
        else (void)text(m->ignored[i]);
    chat_request_free(m);
    err[0] = 0;
    chat_request *r = chat_request_parse(body, size, presets, err, sizeof err);
    free(body);  // the result must not point into the input
    if (!r) {
        if (!err[0]) abort();  // a refusal says why
        return 0;
    }
    const engine_request *e = &r->engine;
    size_t n = text(e->tools_json) + text(e->preset) + text(e->reasoning_effort);
    if (!e->n_messages) abort();
    // a forced call comes with the tools, a named one with its name
    if ((e->tool_choice == ENG_TOOL_REQUIRED || e->tool_choice == ENG_TOOL_NAMED) && !e->tools_json) abort();
    if (e->tool_choice == ENG_TOOL_NONE && e->tools_json) abort();
    if ((e->tool_choice == ENG_TOOL_NAMED) != (e->tool_name != NULL)) abort();
    n += text(e->tool_name);
    for (size_t i = 0; i < e->n_messages; i++) {
        const engine_message *m = &e->messages[i];
        n += text(m->role) + text(m->content) + text(m->reasoning) + text(m->tool_call_id);
        for (size_t k = 0; k < m->n_tool_calls; k++)
            n += text(m->tool_calls[k].id) + text(m->tool_calls[k].name) + text(m->tool_calls[k].arguments);
    }
    for (size_t i = 0; i < e->n_stop; i++) n += text(e->stop[i]);
    if (!n) abort();  // every message has a role
    chat_request_free(r);
    return 0;
}
