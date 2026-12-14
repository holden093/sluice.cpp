#include "messages.h"

#include <stdio.h>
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
    if (ev->finish == ENG_FINISH_TOOL_CALLS) return "tool_use";
    return ev->stop_sequence ? "stop_sequence" : "end_turn";
}

static void add_stop(yyjson_mut_doc *d, yyjson_mut_val *o, const engine_event *ev) {
    if (ev)
        yyjson_mut_obj_add_str(d, o, "stop_reason", stop_reason(ev));
    else
        yyjson_mut_obj_add_null(d, o, "stop_reason");
    if (ev && ev->stop_sequence && !strcmp(stop_reason(ev), "stop_sequence"))
        yyjson_mut_obj_add_str(d, o, "stop_sequence", ev->stop_sequence);
    else
        yyjson_mut_obj_add_null(d, o, "stop_sequence");
    if (ev && ev->finish_detail) // beside stop_reason
        yyjson_mut_obj_add_str(d, o, "sluice_finish_detail", ev->finish_detail);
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

// Opaque to the client, which sends it back with the thinking. sluice does not sign or check anything: it is not
// Anthropic's signature.
static void signature(const msg_answer *m, int index, char *out, size_t n) {
    snprintf(out, n, "sluice-unsigned-%s-%d", m->id + 4, index);
}

// a content block as the client sees it, with its content so far ("" and {} at the start of a stream)
static void add_block(yyjson_mut_doc *d, yyjson_mut_val *o, const msg_answer *m, int index, msg_kind kind,
                      const char *name, const char *text, yyjson_mut_val *input) {
    if (kind == MSG_THINKING) {
        yyjson_mut_obj_add_str(d, o, "type", "thinking");
        yyjson_mut_obj_add_str(d, o, "thinking", text);
        char sig[80] = "";
        if (!m->stream) signature(m, index, sig, sizeof sig);
        yyjson_mut_obj_add_strcpy(d, o, "signature", sig);
    } else if (kind == MSG_TEXT) {
        yyjson_mut_obj_add_str(d, o, "type", "text");
        yyjson_mut_obj_add_str(d, o, "text", text);
    } else {
        char id[64];
        snprintf(id, sizeof id, "toolu_%s_%d", m->id + 4, index);
        yyjson_mut_obj_add_str(d, o, "type", "tool_use");
        yyjson_mut_obj_add_strcpy(d, o, "id", id);
        yyjson_mut_obj_add_str(d, o, "name", name);
        yyjson_mut_obj_add_val(d, o, "input", input ? input : yyjson_mut_obj(d));
    }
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

static int send_delta(srv_conn *c, int index, const char *type, const char *key, const char *value) {
    yyjson_mut_val *root;
    yyjson_mut_doc *d = event("content_block_delta", &root);
    if (d) {
        yyjson_mut_obj_add_int(d, root, "index", index);
        yyjson_mut_val *delta = yyjson_mut_obj_add_obj(d, root, "delta");
        yyjson_mut_obj_add_str(d, delta, "type", type);
        yyjson_mut_obj_add_str(d, delta, key, value);
    }
    return send_event(c, "content_block_delta", d);
}

static int close_block(msg_answer *m, srv_conn *c) {
    if (!m->stream || !m->blocks) return 0;
    int index = m->blocks - 1;
    if (m->open == MSG_THINKING) {
        char sig[80];
        signature(m, index, sig, sizeof sig);
        if (send_delta(c, index, "signature_delta", "signature", sig)) return -1;
    }
    yyjson_mut_val *root;
    yyjson_mut_doc *d = event("content_block_stop", &root);
    if (d) yyjson_mut_obj_add_int(d, root, "index", index);
    return send_event(c, "content_block_stop", d);
}

static int open_block(msg_answer *m, srv_conn *c, msg_kind kind, const char *name) {
    if (close_block(m, c)) return -1;
    int index = m->blocks;
    if (!m->stream) {
        msg_block *grown = realloc(m->list, (size_t)(index + 1) * sizeof *grown);
        if (!grown) return -1;
        m->list = grown;
        grown[index] = (msg_block){.kind = kind, .name = name ? strdup(name) : NULL};
        m->blocks++;
        m->open = kind;
        return name && !grown[index].name ? -1 : 0;
    }
    m->blocks++;
    m->open = kind;
    yyjson_mut_val *root;
    yyjson_mut_doc *d = event("content_block_start", &root);
    if (d) {
        yyjson_mut_obj_add_int(d, root, "index", index);
        add_block(d, yyjson_mut_obj_add_obj(d, root, "content_block"), m, index, kind, name, "", NULL);
    }
    if (send_event(c, "content_block_start", d)) return -1;
    if (!index && send_event(c, "ping", event("ping", &root))) return -1;
    return kind == MSG_TOOL ? send_delta(c, index, "input_json_delta", "partial_json", "") : 0;
}

int msg_piece(msg_answer *m, srv_conn *c, const engine_event *ev) {
    msg_kind kind = ev->type == ENG_REASONING ? MSG_THINKING : ev->type == ENG_CONTENT ? MSG_TEXT : MSG_TOOL;
    size_t n = strlen(ev->text);
    if (kind == MSG_TOOL) {
        if (ev->tool_id) {
            if (!ev->tool_name || open_block(m, c, kind, ev->tool_name)) return -1;
            m->tool_index = ev->tool_index;
        } else if (!m->blocks || m->open != MSG_TOOL || ev->tool_index != m->tool_index) {
            return -1;  // a block cannot be opened again
        }
    } else {
        if (!n) return 0;
        if ((!m->blocks || m->open != kind) && open_block(m, c, kind, NULL)) return -1;
    }
    if (!n) return 0;
    if (m->stream) {
        const char *type = kind == MSG_THINKING ? "thinking_delta" : kind == MSG_TEXT ? "text_delta" : "input_json_delta";
        const char *key = kind == MSG_THINKING ? "thinking" : kind == MSG_TEXT ? "text" : "partial_json";
        return send_delta(c, m->blocks - 1, type, key, ev->text);
    }
    msg_block *b = &m->list[m->blocks - 1];
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        while (cap < b->len + n + 1) cap *= 2;
        char *p = realloc(b->text, cap);
        if (!p) return -1;
        b->text = p;
        b->cap = cap;
    }
    memcpy(b->text + b->len, ev->text, n + 1);
    b->len += n;
    return 0;
}

static int finish_stream(msg_answer *m, srv_conn *c, const engine_event *ev) {
    if (close_block(m, c)) return -1;
    yyjson_mut_val *root;
    yyjson_mut_doc *d = event("message_delta", &root);
    if (d) {
        add_stop(d, yyjson_mut_obj_add_obj(d, root, "delta"), ev);
        add_usage(d, root, m, ev->completion_tokens);
    }
    if (send_event(c, "message_delta", d) || send_event(c, "message_stop", event("message_stop", &root))) return -1;
    return srv_sse_end(c);
}

// The input of a call is an object. A call cut off by max_tokens gets {}; any other text that is no object is a failure.
static yyjson_mut_val *input_of(yyjson_mut_doc *d, const msg_block *b, int cut_off) {
    if (!b->len) return yyjson_mut_obj(d);
    yyjson_doc *args = yyjson_read(b->text, b->len, 0);
    int object = yyjson_is_obj(yyjson_doc_get_root(args));
    yyjson_doc_free(args);
    if (object) return yyjson_mut_rawcpy(d, b->text);
    return cut_off ? yyjson_mut_obj(d) : NULL;
}

int msg_done(msg_answer *m, srv_conn *c, const engine_event *ev) {
    m->prompt_tokens = ev->prompt_tokens;
    m->cached_tokens = ev->cached_tokens;
    if (m->stream) return finish_stream(m, c, ev);
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    char *s = NULL;
    int bad_input = 0;
    if (d) {
        yyjson_mut_val *root = yyjson_mut_obj(d);
        yyjson_mut_doc_set_root(d, root);
        add_message(d, root, m);
        yyjson_mut_val *content = yyjson_mut_obj_add_arr(d, root, "content");
        for (int i = 0; i < m->blocks; i++) {
            const msg_block *b = &m->list[i];
            yyjson_mut_val *input = NULL;
            if (b->kind == MSG_TOOL && !(input = input_of(d, b, ev->finish == ENG_FINISH_LENGTH))) bad_input = 1;
            add_block(d, yyjson_mut_arr_add_obj(d, content), m, i, b->kind, b->name, b->len ? b->text : "", input);
        }
        add_stop(d, root, ev);
        add_usage(d, root, m, ev->completion_tokens);
        if (!bad_input) s = yyjson_mut_write(d, 0, NULL);
    }
    yyjson_mut_doc_free(d);
    int rc = s ? srv_respond(c, 200, "application/json", NULL, s, strlen(s))
               : srv_respond_error(c, 500, "server_error",
                                   bad_input ? "The model wrote a tool call whose input is not a JSON object."
                                             : "The server could not write its answer.",
                                   bad_input ? "Send the request again." : NULL);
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
    for (int i = 0; m->list && i < m->blocks; i++) {
        free(m->list[i].name);
        free(m->list[i].text);
    }
    free(m->list);
    m->list = NULL;
}
