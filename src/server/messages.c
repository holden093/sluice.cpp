#include "messages.h"

#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "yyjson.h"

// an event object {"type": name}, the start of every event
static yyjson_mut_doc *event(const char *name, yyjson_mut_val **root) {
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    *root = d ? yyjson_mut_obj(d) : NULL;
    if (!d) return NULL;
    yyjson_mut_doc_set_root(d, *root);
    yyjson_mut_obj_add_str(d, *root, "type", name);
    return d;
}

// sends and frees the document
static int send_event(srv_conn *c, const char *name, yyjson_mut_doc *d) {
    char *s = d ? yyjson_mut_write(d, 0, NULL) : NULL;
    yyjson_mut_doc_free(d);
    int rc = s ? srv_sse_send(c, name, s) : -1;
    free(s);
    return rc;
}

static const char *stop_reason(const engine_event *ev) {
    if (ev->finish == ENG_FINISH_LENGTH) return "max_tokens";
    return ev->stop_sequence ? "stop_sequence" : "end_turn";
}

static void add_stop(yyjson_mut_doc *d, yyjson_mut_val *o, const engine_event *ev) {
    if (!ev) {
        yyjson_mut_obj_add_null(d, o, "stop_reason");
        yyjson_mut_obj_add_null(d, o, "stop_sequence");
        return;
    }
    yyjson_mut_obj_add_str(d, o, "stop_reason", stop_reason(ev));
    if (ev->stop_sequence && ev->finish != ENG_FINISH_LENGTH)
        yyjson_mut_obj_add_str(d, o, "stop_sequence", ev->stop_sequence);
    else
        yyjson_mut_obj_add_null(d, o, "stop_sequence");
}

// input_tokens are those computed anew: the reused ones are counted as read from the cache, and nothing is "created"
static void add_usage(yyjson_mut_doc *d, yyjson_mut_val *o, const msg_answer *m, int64_t output) {
    yyjson_mut_val *u = yyjson_mut_obj_add_obj(d, o, "usage");
    int64_t fresh = m->prompt_tokens > m->cached_tokens ? m->prompt_tokens - m->cached_tokens : 0;
    yyjson_mut_obj_add_sint(d, u, "input_tokens", fresh);
    yyjson_mut_obj_add_sint(d, u, "cache_creation_input_tokens", 0);
    yyjson_mut_obj_add_sint(d, u, "cache_read_input_tokens", m->cached_tokens);
    yyjson_mut_obj_add_sint(d, u, "output_tokens", output);
}

// the fields of a Message but content, stop_reason, stop_sequence and usage
static void add_message(yyjson_mut_doc *d, yyjson_mut_val *o, const msg_answer *m) {
    yyjson_mut_obj_add_str(d, o, "id", m->id);
    yyjson_mut_obj_add_str(d, o, "type", "message");
    yyjson_mut_obj_add_str(d, o, "role", "assistant");
    yyjson_mut_obj_add_str(d, o, "model", m->model);
}

int msg_start(msg_answer *m, srv_conn *c) {
    yyjson_mut_val *root;
    yyjson_mut_doc *d = event("message_start", &root);
    if (d) {
        yyjson_mut_val *o = yyjson_mut_obj_add_obj(d, root, "message");
        add_message(d, o, m);
        yyjson_mut_obj_add_arr(d, o, "content");
        add_stop(d, o, NULL);
        add_usage(d, o, m, 0);
    }
    return send_event(c, "message_start", d);
}

static int block_delta(srv_conn *c, const char *text) {
    yyjson_mut_val *root;
    yyjson_mut_doc *d = event("content_block_delta", &root);
    if (d) {
        yyjson_mut_obj_add_int(d, root, "index", 0);
        yyjson_mut_val *delta = yyjson_mut_obj_add_obj(d, root, "delta");
        yyjson_mut_obj_add_str(d, delta, "type", "text_delta");
        yyjson_mut_obj_add_str(d, delta, "text", text);
    }
    return send_event(c, "content_block_delta", d);
}

int msg_text(msg_answer *m, srv_conn *c, const char *text) {
    size_t n = strlen(text);
    if (!n) return 0;
    if (!m->stream) {
        if (m->len + n + 1 > m->cap) {
            size_t cap = m->cap ? m->cap : 256;
            while (cap < m->len + n + 1) cap *= 2;
            char *p = realloc(m->text, cap);
            if (!p) return -1;
            m->text = p;
            m->cap = cap;
        }
        memcpy(m->text + m->len, text, n + 1);
        m->len += n;
        return 0;
    }
    if (!m->block_open) {
        yyjson_mut_val *root;
        yyjson_mut_doc *d = event("content_block_start", &root);
        if (d) {
            yyjson_mut_obj_add_int(d, root, "index", 0);
            yyjson_mut_val *block = yyjson_mut_obj_add_obj(d, root, "content_block");
            yyjson_mut_obj_add_str(d, block, "type", "text");
            yyjson_mut_obj_add_str(d, block, "text", "");
        }
        if (send_event(c, "content_block_start", d) || send_event(c, "ping", event("ping", &root))) return -1;
        m->block_open = 1;
    }
    return block_delta(c, text);
}

static int finish_stream(msg_answer *m, srv_conn *c, const engine_event *ev) {
    yyjson_mut_val *root;
    yyjson_mut_doc *d;
    if (m->block_open) {
        d = event("content_block_stop", &root);
        if (d) yyjson_mut_obj_add_int(d, root, "index", 0);
        if (send_event(c, "content_block_stop", d)) return -1;
    }
    d = event("message_delta", &root);
    if (d) {
        add_stop(d, yyjson_mut_obj_add_obj(d, root, "delta"), ev);
        add_usage(d, root, m, ev->completion_tokens);
    }
    if (send_event(c, "message_delta", d) || send_event(c, "message_stop", event("message_stop", &root))) return -1;
    return srv_sse_end(c);
}

int msg_done(msg_answer *m, srv_conn *c, const engine_event *ev) {
    m->prompt_tokens = ev->prompt_tokens;
    m->cached_tokens = ev->cached_tokens;
    if (m->stream) return finish_stream(m, c, ev);
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    char *s = NULL;
    if (d) {
        yyjson_mut_val *root = yyjson_mut_obj(d);
        yyjson_mut_doc_set_root(d, root);
        add_message(d, root, m);
        yyjson_mut_val *content = yyjson_mut_obj_add_arr(d, root, "content");
        if (m->len) {
            yyjson_mut_val *block = yyjson_mut_arr_add_obj(d, content);
            yyjson_mut_obj_add_str(d, block, "type", "text");
            yyjson_mut_obj_add_str(d, block, "text", m->text);
        }
        add_stop(d, root, ev);
        add_usage(d, root, m, ev->completion_tokens);
        s = yyjson_mut_write(d, 0, NULL);
    }
    yyjson_mut_doc_free(d);
    int rc = s ? srv_respond(c, 200, "application/json", NULL, s, strlen(s))
               : srv_respond_error(c, 500, "server_error", "The server could not write its answer.", NULL);
    free(s);
    return rc;
}

void msg_fail_stream(srv_conn *c, int status, const char *message) {
    size_t len;
    char *s = srv_anthropic_error_json(status, message, srv_request_id(c), &len);
    if (s) srv_sse_send(c, "error", s);
    free(s);
    srv_sse_end(c);
}

void msg_free(msg_answer *m) {
    free(m->text);
    m->text = NULL;
}
