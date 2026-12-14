#include "request.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "yyjson.h"

#define MAX_SETTINGS_BYTES 65536

int agent_settings_load(const char *path, settings *st, char *err, size_t errn) {
    memset(st, 0, sizeof *st);
    FILE *f = fopen(path, "rb");
    char *text = f ? malloc(MAX_SETTINGS_BYTES + 1) : NULL;
    size_t n = text ? fread(text, 1, MAX_SETTINGS_BYTES + 1, f) : 0;
    int bad = !text || ferror(f) || n > MAX_SETTINGS_BYTES;
    if (bad)
        snprintf(err, errn, "cannot read the settings file %s: %s", path,
                 n > MAX_SETTINGS_BYTES ? "it is too large" : strerror(errno));
    if (f) fclose(f);
    profile *p = NULL;
    if (!bad) {
        text[n] = 0;
        p = profile_parse(text, path, err, errn);
    }
    free(text);
    if (!p) return -1;
    settings_apply(st, p, -1, path);
    profile_free(p);
    return 0;
}

char *agent_chat_json(const settings *st, const char *model, const char *system, const chat_message *messages, size_t n,
                      const char *tools, long max_tokens) {
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    if (!d) return NULL;
    yyjson_mut_val *root = yyjson_mut_obj(d);
    yyjson_mut_doc_set_root(d, root);
    yyjson_mut_obj_add_str(d, root, "model", model);
    yyjson_mut_val *list = yyjson_mut_obj_add_arr(d, root, "messages");
    if (system) {  // the OpenAI form: the first message
        yyjson_mut_val *first = yyjson_mut_arr_add_obj(d, list);
        yyjson_mut_obj_add_str(d, first, "role", "system");
        yyjson_mut_obj_add_str(d, first, "content", system);
    }
    for (size_t i = 0; i < n; i++) {
        yyjson_mut_val *m = yyjson_mut_arr_add_obj(d, list);
        yyjson_mut_obj_add_str(d, m, "role", messages[i].role);
        const chat_message *msg = &messages[i];
        yyjson_mut_obj_add_str(d, m, "content", msg->content);
        if (msg->reasoning) yyjson_mut_obj_add_str(d, m, "reasoning_content", msg->reasoning);
        if (msg->tool_call_id) yyjson_mut_obj_add_str(d, m, "tool_call_id", msg->tool_call_id);
        if (!msg->n_calls) continue;
        yyjson_mut_val *calls = yyjson_mut_obj_add_arr(d, m, "tool_calls");
        for (size_t k = 0; k < msg->n_calls; k++) {
            yyjson_mut_val *call = yyjson_mut_arr_add_obj(d, calls);
            yyjson_mut_obj_add_str(d, call, "id", msg->calls[k].id);
            yyjson_mut_obj_add_str(d, call, "type", "function");
            yyjson_mut_val *f = yyjson_mut_obj_add_obj(d, call, "function");
            yyjson_mut_obj_add_str(d, f, "name", msg->calls[k].name);
            yyjson_mut_obj_add_str(d, f, "arguments", msg->calls[k].arguments);
        }
    }
    yyjson_doc *offered = tools ? yyjson_read(tools, strlen(tools), 0) : NULL;
    if (offered) yyjson_mut_obj_add_val(d, root, "tools", yyjson_val_mut_copy(d, yyjson_doc_get_root(offered)));
    yyjson_mut_obj_add_bool(d, root, "stream", 1);
    yyjson_mut_obj_add_bool(d, yyjson_mut_obj_add_obj(d, root, "stream_options"), "include_usage", 1);
    if (max_tokens > 0) yyjson_mut_obj_add_sint(d, root, "max_tokens", max_tokens);

    static const struct {
        int key, whole;
        const char *name;
    } numbers[] = {{PK_TEMP, 0, "temperature"}, {PK_TOP_P, 0, "top_p"}, {PK_TOP_K, 1, "top_k"}, {PK_MIN_P, 0, "min_p"},
                   {PK_PRESENCE, 0, "presence_penalty"}};
    for (size_t i = 0; i < sizeof numbers / sizeof *numbers; i++) {
        const setting *s = &st->v[numbers[i].key];
        if (!s->set) continue;
        if (numbers[i].whole)
            yyjson_mut_obj_add_sint(d, root, numbers[i].name, (long long)s->num);
        else
            yyjson_mut_obj_add_real(d, root, numbers[i].name, s->num);
    }
    const int off = st->v[PK_THINK].set && st->v[PK_THINK].num == 0;
    if (st->v[PK_THINK].set) yyjson_mut_obj_add_bool(d, root, "enable_thinking", !off);
    if (!off && st->v[PK_EFFORT].str) yyjson_mut_obj_add_str(d, root, "reasoning_effort", st->v[PK_EFFORT].str);

    char *out = yyjson_mut_write(d, 0, NULL);  // fails on text that is not UTF-8
    yyjson_mut_doc_free(d);
    yyjson_doc_free(offered);
    return out;
}

char *agent_request_json(const settings *st, const char *model, const char *prompt, long max_tokens) {
    const chat_message m = {.role = "user", .content = (char *)prompt};  // only read
    return agent_chat_json(st, model, NULL, &m, 1, NULL, max_tokens);
}
