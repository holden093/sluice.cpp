#include "json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "yyjson.h"

char *srv_error_json(const char *type, const char *message, const char *hint, size_t *len) {
    *len = 0;
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    if (!d) return NULL;
    yyjson_mut_val *root = yyjson_mut_obj(d), *e = yyjson_mut_obj(d);
    yyjson_mut_doc_set_root(d, root);
    char *out = NULL;
    if (yyjson_mut_obj_add_val(d, root, "error", e) && yyjson_mut_obj_add_str(d, e, "type", type) &&
        yyjson_mut_obj_add_str(d, e, "message", message) && (!hint || yyjson_mut_obj_add_str(d, e, "hint", hint)))
        out = yyjson_mut_write(d, 0, len);
    yyjson_mut_doc_free(d);
    return out;
}

char *srv_anthropic_error_json(int status, const char *message, const char *request_id, size_t *len) {
    const char *type = status == 401   ? "authentication_error"
                       : status == 403 ? "permission_error"
                       : status == 404 ? "not_found_error"
                       : status == 413 ? "request_too_large"
                       : status == 429 ? "rate_limit_error"
                       : status == 529 ? "overloaded_error"
                       : status >= 500 ? "api_error"
                                       : "invalid_request_error";
    *len = 0;
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    if (!d) return NULL;
    yyjson_mut_val *root = yyjson_mut_obj(d), *e = yyjson_mut_obj(d);
    yyjson_mut_doc_set_root(d, root);
    char *out = NULL;
    if (yyjson_mut_obj_add_str(d, root, "type", "error") && yyjson_mut_obj_add_val(d, root, "error", e) &&
        yyjson_mut_obj_add_str(d, e, "type", type) && yyjson_mut_obj_add_str(d, e, "message", message) &&
        yyjson_mut_obj_add_str(d, root, "request_id", request_id))
        out = yyjson_mut_write(d, 0, len);
    yyjson_mut_doc_free(d);
    return out;
}

int srv_respond_error_with(srv_conn *c, int status, const char *type, const char *message, const char *hint,
                           const char *extra_headers) {
    // sent when the object cannot be built (no memory, or text that is not UTF-8)
    static const char fallback[] = "{\"error\":{\"type\":\"server_error\",\"message\":\"The server failed.\","
                                   "\"hint\":\"See the server's log.\"}}";
    size_t len;
    char *body;
    if (srv_is_anthropic(c)) {
        if (status == 503) status = 529;
        char text[600];
        snprintf(text, sizeof text, "%s%s%s", message, hint ? " " : "", hint ? hint : "");
        body = srv_anthropic_error_json(status, text, srv_request_id(c), &len);
    } else {
        body = srv_error_json(type, message, hint, &len);
    }
    char headers[160];
    snprintf(headers, sizeof headers, "%s%s",
             status == 429 ? "Retry-After: 1\r\n" : status == 401 ? "WWW-Authenticate: Bearer\r\n" : "",
             extra_headers ? extra_headers : "");
    int rc = srv_respond(c, status, "application/json", headers, body ? body : fallback, body ? len : sizeof fallback - 1);
    free(body);
    return rc;
}

int srv_respond_error(srv_conn *c, int status, const char *type, const char *message, const char *hint) {
    return srv_respond_error_with(c, status, type, message, hint, NULL);
}
