// Fuzzes what the agent reads from a server: HTTP (llhttp), the event stream and the JSON of the reply's pieces and errors.
// client.c is compiled into this file, so that no socket is needed.
//
// Input: one byte of options (bit 0: the bytes are a whole HTTP answer, else the body of a 200 event stream; bits 1-7: the
// size of the pieces, less one), then the bytes. The option value 127 in bits 1-7 lets the input choose where the stream is cut:
// the next byte is a count N, the N bytes after it are the sizes of the pieces (each less one, used in turn, over and over), and
// the stream follows. (F1-b: with a fixed size the cuts never fall where the input has its own structure.)
#include "../../../src/agent/client.c"

#include <stdint.h>

#include "../../fuzz/support.h"

static void text(void *user, const char *s, size_t n) {
    (void)user;
    if (strlen(s) > n) abort();  // the 0 byte after the text
    fz_reach("text-delivered");
}

static void tool(void *user, int index, const char *id, const char *name, const char *arguments) {
    size_t *total = user;
    (void)index;
    fz_reach("tool-call-delivered");
    *total += (id ? strlen(id) : 0) + (name ? strlen(name) : 0) + strlen(arguments);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    fz_input();
    static int armed;
    if (!armed++) {
        fz_expect("text-delivered", 310);
        fz_expect("tool-call-delivered", 212);
        fz_expect("reply-complete", 96);
        fz_expect("failure-explained", 4902);
        fz_expect("input-chosen-cuts", 164);
    }
    if (!size) return 0;
    const int raw = data[0] & 1;
    const unsigned code = data[0] >> 1;
    size_t piece = (size_t)code + 1, at = 1, ngap = 0;
    const uint8_t *gaps = NULL;
    if (code == 127) {  // the input chooses the cuts
        if (size < 2) return 0;
        ngap = data[1];
        at = 2;
        if (ngap > size - at) ngap = size - at;
        if (ngap) {
            gaps = data + at;
            fz_reach("input-chosen-cuts");
        }
        at += ngap;
    }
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
    for (size_t i = 0; e == HPE_OK && !r.ended && at < size; i++) {
        if (gaps) piece = (size_t)gaps[i % ngap] + 1;
        const size_t n = size - at < piece ? size - at : piece;
        e = llhttp_execute(&r.http, (const char *)data + at, n);
        at += n;
    }
    if (e == HPE_OK && !r.ended) llhttp_finish(&r.http);
    conclude(&r);
    if (res.status != AG_OK && !*res.error) abort();  // every failure is explained
    if (strlen(res.error) >= sizeof res.error) abort();
    fz_reach(res.status == AG_OK ? "reply-complete" : "failure-explained");
    sse_free(&r.events);
    free(r.body);
    return 0;
}
