// Fuzzes what the agent reads from a server: HTTP (llhttp), the event stream and the JSON of the reply's pieces and errors.
// client.c is compiled into this file, so that no socket is needed.
//
// Input: one byte of options (bit 0: the bytes are a whole HTTP answer, else the body of a 200 event stream; bits 1-7: the
// size of the pieces, less one), then the bytes.
#include "../../../src/agent/client.c"

#include <stdint.h>

static void text(void *user, const char *s, size_t n) {
    (void)user;
    if (strlen(s) > n) abort();  // the 0 byte after the text
}

static void tool(void *user, int index, const char *id, const char *name, const char *arguments) {
    size_t *total = user;
    (void)index;
    *total += (id ? strlen(id) : 0) + (name ? strlen(name) : 0) + strlen(arguments);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!size) return 0;
    const int raw = data[0] & 1;
    const size_t piece = (size_t)(data[0] >> 1) + 1;
    size_t total = 0;
    const agent_handlers h = {.user = &total, .reasoning = text, .content = text, .tool_call = tool};
    agent_result res = {.status = AG_CONNECTION, .prompt_tokens = -1, .completion_tokens = -1};
    reply r = {.h = &h, .res = &res};
    sse_init(&r.events);
    llhttp_settings_t cb;
    llhttp_settings_init(&cb);
    cb.on_header_field = on_field;
    cb.on_header_value = on_value;
    cb.on_headers_complete = on_headers;
    cb.on_body = on_body;
    cb.on_message_complete = on_complete;
    llhttp_init(&r.http, HTTP_RESPONSE, &cb);
    r.http.data = &r;
    static const char head[] = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
    llhttp_errno_t e = raw ? HPE_OK : llhttp_execute(&r.http, head, sizeof head - 1);
    for (size_t at = 1; e == HPE_OK && !r.ended && at < size; at += piece)
        e = llhttp_execute(&r.http, (const char *)data + at, size - at < piece ? size - at : piece);
    if (e == HPE_OK && !r.ended) llhttp_finish(&r.http);
    conclude(&r);
    if (res.status != AG_OK && !*res.error) abort();  // every failure is explained
    if (strlen(res.error) >= sizeof res.error) abort();
    sse_free(&r.events);
    free(r.body);
    return 0;
}
