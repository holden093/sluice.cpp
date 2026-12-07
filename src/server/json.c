#include "json.h"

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

int srv_respond_error(srv_conn *c, int status, const char *type, const char *message, const char *hint) {
    // sent when the object cannot be built (no memory, or text that is not UTF-8)
    static const char fallback[] = "{\"error\":{\"type\":\"server_error\",\"message\":\"The server failed.\","
                                   "\"hint\":\"See the server's log.\"}}";
    size_t len;
    char *body = srv_error_json(type, message, hint, &len);
    int rc = srv_respond(c, status, "application/json", status == 429   ? "Retry-After: 1\r\n"
                         : status == 401 ? "WWW-Authenticate: Bearer\r\n"
                                         : NULL,
                         body ? body : fallback, body ? len : sizeof fallback - 1);
    free(body);
    return rc;
}
