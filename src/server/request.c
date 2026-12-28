#include "request.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "yyjson.h"

// every allocation of a request, freed together
typedef struct block {
    struct block *next;
    max_align_t data[];
} block;

typedef struct {
    chat_request pub;  // first: chat_request_free gets the whole object
    yyjson_doc *doc;
    char *tools_json;  // from yyjson, freed with free()
    block *blocks;
    char *err;
    size_t errn;
} parsed;

__attribute__((format(printf, 2, 3))) static int bad(parsed *p, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(p->err, p->errn, fmt, ap);
    va_end(ap);
    return -1;
}

static void *grab(parsed *p, size_t n) {
    block *b = n < SIZE_MAX / 2 ? calloc(1, sizeof *b + n) : NULL;
    if (!b) {
        bad(p, "The server is out of memory.");
        return NULL;
    }
    b->next = p->blocks;
    p->blocks = b;
    return b->data;
}

// the member, with null counting as absent
static yyjson_val *member(yyjson_val *obj, const char *key) {
    yyjson_val *v = yyjson_obj_get(obj, key);
    return yyjson_is_null(v) ? NULL : v;
}

// a string without U+0000, which would cut a C string short
static const char *text_of(yyjson_val *v) {
    const char *s = yyjson_get_str(v);
    return s && strlen(s) == yyjson_get_len(v) ? s : NULL;
}

// content: a string, or a list of text parts that are joined
static int content_of(parsed *p, yyjson_val *v, size_t i, const char **out) {
    if (yyjson_is_str(v)) {
        *out = text_of(v);
        return *out ? 0 : bad(p, "messages[%zu].content holds the character U+0000.", i);
    }
    if (!yyjson_is_arr(v)) return bad(p, "messages[%zu].content must be a string or a list of text parts.", i);
    size_t total = 0, idx, max;
    yyjson_val *part;
    yyjson_arr_foreach(v, idx, max, part) {
        const char *type = text_of(yyjson_obj_get(part, "type"));
        if (!type || strcmp(type, "text") || !text_of(yyjson_obj_get(part, "text")))
            return bad(p, "messages[%zu].content: only parts of type \"text\" with a text string are supported.", i);
        total += yyjson_get_len(yyjson_obj_get(part, "text"));
    }
    char *all = grab(p, total + 1);
    if (!all) return -1;
    size_t at = 0;
    yyjson_arr_foreach(v, idx, max, part) {
        yyjson_val *t = yyjson_obj_get(part, "text");
        memcpy(all + at, yyjson_get_str(t), yyjson_get_len(t));
        at += yyjson_get_len(t);
    }
    *out = all;
    return 0;
}

static int tool_calls_of(parsed *p, yyjson_val *v, size_t i, engine_message *m) {
    if (strcmp(m->role, "assistant") || !yyjson_is_arr(v))
        return bad(p, "messages[%zu].tool_calls must be a list, on an assistant message.", i);
    size_t n = yyjson_arr_size(v), idx, max;
    engine_tool_call *calls = grab(p, n * sizeof *calls);
    if (!calls) return -1;
    yyjson_val *call;
    yyjson_arr_foreach(v, idx, max, call) {
        yyjson_val *f = yyjson_obj_get(call, "function"), *type = member(call, "type");
        if (type && (!text_of(type) || strcmp(text_of(type), "function")))
            return bad(p, "messages[%zu].tool_calls[%zu].type must be \"function\".", i, idx);
        calls[idx].id = text_of(yyjson_obj_get(call, "id"));
        calls[idx].name = text_of(yyjson_obj_get(f, "name"));
        calls[idx].arguments = text_of(yyjson_obj_get(f, "arguments"));
        if (!calls[idx].id || !*calls[idx].id || !calls[idx].name || !*calls[idx].name || !calls[idx].arguments)
            return bad(p, "messages[%zu].tool_calls[%zu] needs an id and a function with name and arguments strings.", i, idx);
    }
    m->tool_calls = calls;
    m->n_tool_calls = n;
    return 0;
}

// the id of a call and the message that made it
typedef struct {
    const char *id;
    size_t at;
} made;

static int by_id(const void *a, const void *b) {
    const made *x = a, *y = b;
    int c = strcmp(x->id, y->id);
    return c ? c : x->at < y->at ? -1 : x->at > y->at;
}

// Each tool result must answer a call of an earlier assistant message. Sorted once, so a long history stays quick.
static int results_have_calls(parsed *p, const engine_message *all, size_t n, const char *field) {
    size_t calls = 0, k = 0;
    for (size_t i = 0; i < n; i++) calls += all[i].n_tool_calls;
    made *list = grab(p, calls * sizeof *list);
    if (!list) return -1;
    for (size_t i = 0; i < n; i++)
        for (size_t c = 0; c < all[i].n_tool_calls; c++) list[k++] = (made){all[i].tool_calls[c].id, i};
    qsort(list, calls, sizeof *list, by_id);
    for (size_t i = 0; i < n; i++) {
        if (strcmp(all[i].role, "tool")) continue;
        size_t low = 0, high = calls;  // the first entry with this id has its earliest message
        while (low < high) {
            size_t mid = low + (high - low) / 2;
            if (strcmp(list[mid].id, all[i].tool_call_id) < 0)
                low = mid + 1;
            else
                high = mid;
        }
        if (low == calls || strcmp(list[low].id, all[i].tool_call_id) || list[low].at > i)
            return bad(p, "messages[%zu].%s names no call of an earlier assistant message.", i, field);
    }
    return 0;
}

static int messages_of(parsed *p, yyjson_val *v) {
    size_t n = yyjson_arr_size(v), i, max;
    if (!yyjson_is_arr(v) || !n) return bad(p, "messages must be a list with at least one message.");
    engine_message *all = grab(p, n * sizeof *all);
    if (!all) return -1;
    yyjson_val *msg;
    yyjson_arr_foreach(v, i, max, msg) {
        engine_message *m = &all[i];
        if (!yyjson_is_obj(msg)) return bad(p, "messages[%zu] must be an object.", i);
        m->role = text_of(yyjson_obj_get(msg, "role"));
        if (!m->role || (strcmp(m->role, "system") && strcmp(m->role, "user") && strcmp(m->role, "assistant") &&
                         strcmp(m->role, "tool")))
            return bad(p, "messages[%zu].role must be system, user, assistant or tool.", i);
        yyjson_val *x = member(msg, "tool_calls");
        if (x && tool_calls_of(p, x, i, m)) return -1;
        x = member(msg, "content");
        if (x && content_of(p, x, i, &m->content)) return -1;
        x = member(msg, "reasoning_content");
        if (x && !(m->reasoning = text_of(x))) return bad(p, "messages[%zu].reasoning_content must be a string.", i);
        if (!m->content && !(!strcmp(m->role, "assistant") && (m->n_tool_calls || m->reasoning)))
            return bad(p, "messages[%zu] has no content.", i);
        if (!strcmp(m->role, "tool") && !(m->tool_call_id = text_of(yyjson_obj_get(msg, "tool_call_id"))))
            return bad(p, "messages[%zu] is a tool result and needs a tool_call_id string.", i);
    }
    p->pub.engine.messages = all;
    p->pub.engine.n_messages = n;
    return results_have_calls(p, all, n, "tool_call_id");
}

// "auto", "none", "required" or one function
static int choice_of(parsed *p, yyjson_val *choice) {
    engine_request *e = &p->pub.engine;
    static const char *const words[] = {"auto", "none", "required"};
    const char *c = choice ? text_of(choice) : "auto";
    for (int i = 0; c && i < 3; i++)
        if (!strcmp(c, words[i])) {
            e->tool_choice = (engine_tool_choice)i;
            return 0;
        }
    const char *type = text_of(yyjson_obj_get(choice, "type"));
    const char *name = text_of(yyjson_obj_get(yyjson_obj_get(choice, "function"), "name"));
    if (!type || strcmp(type, "function") || !name || !*name)
        return bad(p, "tool_choice must be \"auto\", \"none\", \"required\" or name a function.");
    e->tool_choice = ENG_TOOL_NAMED;
    e->tool_name = name;
    return 0;
}

static int by_text(const void *a, const void *b) { return strcmp(*(const char *const *)a, *(const char *const *)b); }

// Two functions with one name would leave a call ambiguous. Sorted, so that a long list stays quick.
static int names_unique(parsed *p, const char **names, size_t n) {
    qsort(names, n, sizeof *names, by_text);
    for (size_t i = 1; i < n; i++)
        if (!strcmp(names[i - 1], names[i])) return bad(p, "tools gives the function \"%.40s\" twice.", names[i]);
    return 0;
}

static int names_differ(parsed *p, yyjson_val *tools) {
    size_t n = yyjson_arr_size(tools), i, max;
    const char **names = grab(p, n * sizeof *names);
    if (!names) return -1;
    yyjson_val *t;
    yyjson_arr_foreach(tools, i, max, t) names[i] = yyjson_get_str(yyjson_obj_get(yyjson_obj_get(t, "function"), "name"));
    return names_unique(p, names, n);
}

static int tools_of(parsed *p, yyjson_val *root) {
    yyjson_val *tools = member(root, "tools"), *choice = member(root, "tool_choice");
    if (choice_of(p, choice)) return -1;
    engine_request *e = &p->pub.engine;
    if (tools && !yyjson_is_arr(tools)) return bad(p, "tools must be a list.");
    int found = 0;
    size_t i, max;
    yyjson_val *t;
    yyjson_arr_foreach(tools, i, max, t) {
        const char *type = text_of(yyjson_obj_get(t, "type"));
        yyjson_val *fn = yyjson_obj_get(t, "function");
        const char *name = text_of(yyjson_obj_get(fn, "name"));
        if (!type || strcmp(type, "function") || !name || !*name)
            return bad(p, "tools[%zu] needs type \"function\" and a function with a name.", i);
        yyjson_val *x = member(fn, "description");
        if (x && !yyjson_is_str(x)) return bad(p, "tools[%zu].function.description must be a string.", i);
        x = member(fn, "parameters");
        if (x && !yyjson_is_obj(x)) return bad(p, "tools[%zu].function.parameters must be a JSON schema object.", i);
        found |= e->tool_name && !strcmp(e->tool_name, name);
    }
    if (tools && names_differ(p, tools)) return -1;
    if (e->tool_choice == ENG_TOOL_REQUIRED && !yyjson_arr_size(tools))
        return bad(p, "tool_choice \"required\" needs tools.");
    if (e->tool_choice == ENG_TOOL_NAMED && !found)
        return bad(p, "tool_choice names the function \"%.40s\", which is not in tools.", e->tool_name);
    if (!yyjson_arr_size(tools) || e->tool_choice == ENG_TOOL_NONE) return 0;
    p->tools_json = yyjson_val_write(tools, 0, NULL);
    if (!p->tools_json) return bad(p, "tools cannot be written back as JSON.");
    p->pub.engine.tools_json = p->tools_json;
    return 0;
}

static int flag_of(parsed *p, yyjson_val *obj, const char *key, int *out) {
    yyjson_val *v = member(obj, key);
    if (!v) return 0;
    if (!yyjson_is_bool(v)) return bad(p, "%s must be true or false.", key);
    *out = yyjson_get_bool(v);
    return 0;
}

static int number_of(parsed *p, yyjson_val *root, const char *key, double low, double high, unsigned bit, double *out) {
    yyjson_val *v = member(root, key);
    if (!v) return 0;
    double x = yyjson_get_num(v);
    if (!yyjson_is_num(v) || !(x >= low && x <= high)) {
        if (high >= 1e300) return bad(p, "%s must be a number of at least %g.", key, low);
        return bad(p, "%s must be a number from %g to %g.", key, low, high);
    }
    *out = x;
    p->pub.engine.set |= bit;
    return 0;
}

static int integer_of(parsed *p, yyjson_val *root, const char *key, int64_t low, int64_t *out, int *given) {
    yyjson_val *v = member(root, key);
    if (given) *given = 0;
    if (!v) return 0;
    // yyjson keeps non-negative integers as unsigned
    if (!yyjson_is_int(v) || (yyjson_is_uint(v) && yyjson_get_uint(v) > INT64_MAX) ||
        (yyjson_is_sint(v) && yyjson_get_sint(v) < low) || (yyjson_is_uint(v) && low > 0 && yyjson_get_uint(v) < (uint64_t)low))
        return bad(p, "%s must be a whole number%s.", key, low == INT64_MIN ? "" : low > 0 ? " above 0" : " of at least 0");
    *out = yyjson_is_uint(v) ? (int64_t)yyjson_get_uint(v) : yyjson_get_sint(v);
    if (given) *given = 1;
    return 0;
}

static int stop_of(parsed *p, yyjson_val *root) {
    yyjson_val *v = member(root, "stop");
    if (!v) return 0;
    size_t n = yyjson_is_arr(v) ? yyjson_arr_size(v) : 1;
    const char **list = grab(p, n * sizeof *list);
    if (!list) return -1;
    for (size_t i = 0; i < n; i++) {
        list[i] = text_of(yyjson_is_arr(v) ? yyjson_arr_get(v, i) : v);
        if (!list[i] || !*list[i]) return bad(p, "stop must be a non-empty string or a list of them.");
    }
    p->pub.engine.stop = list;
    p->pub.engine.n_stop = n;
    return 0;
}

static const char *known_preset(const char *const *presets, const char *name) {
    for (const char *const *k = presets; k && *k; k++)
        if (!strcmp(*k, name)) return *k;
    return NULL;
}

static int no_preset(parsed *p, const char *const *presets, const char *name) {
    char list[160] = "";
    size_t at = 0;
    for (const char *const *k = presets; k && *k && at < sizeof list; k++)
        at += (size_t)snprintf(list + at, sizeof list - at, "%s%s", at ? ", " : "", *k);
    return bad(p, "There is no preset \"%.40s\". The presets are: %s.", name, *list ? list : "none");
}

// Any model name is served by the loaded model. "sluice:NAME" asks for the preset NAME, which must exist: a mistyped one
// would otherwise run with other settings, unnoticed.
static int preset_of_model(parsed *p, const char *const *presets, const char *model) {
    if (!model || strncmp(model, "sluice:", 7)) return 0;
    p->pub.engine.preset = known_preset(presets, model + 7);
    return p->pub.engine.preset ? 0 : no_preset(p, presets, model + 7);
}

static int preset_of(parsed *p, yyjson_val *root, const char *const *presets) {
    yyjson_val *model = member(root, "model"), *field = member(root, "preset");
    if (model && !text_of(model)) return bad(p, "model must be a string.");
    if (preset_of_model(p, presets, text_of(model))) return -1;
    if (!field) return 0;
    const char *name = text_of(field);
    if (!name) return bad(p, "preset must be a string.");
    p->pub.engine.preset = known_preset(presets, name);
    return p->pub.engine.preset ? 0 : no_preset(p, presets, name);
}

static int options_of(parsed *p, yyjson_val *root, const char *const *presets) {
    engine_request *e = &p->pub.engine;
    if (flag_of(p, root, "stream", &p->pub.stream)) return -1;
    yyjson_val *so = member(root, "stream_options");
    if (so && !yyjson_is_obj(so)) return bad(p, "stream_options must be an object.");
    if (so && flag_of(p, so, "include_usage", &p->pub.include_usage)) return -1;

    if (number_of(p, root, "temperature", 0, 1e300, ENG_SET_TEMPERATURE, &e->temperature) ||
        number_of(p, root, "top_p", 0, 1, ENG_SET_TOP_P, &e->top_p) ||
        number_of(p, root, "min_p", 0, 1, ENG_SET_MIN_P, &e->min_p) ||
        number_of(p, root, "presence_penalty", -2, 2, ENG_SET_PRESENCE_PENALTY, &e->presence_penalty) ||
        number_of(p, root, "steer_scale", -100, 100, ENG_SET_STEER_SCALE, &e->steer_scale))
        return -1;
    int given;
    if (integer_of(p, root, "top_k", 0, &e->top_k, &given)) return -1;
    if (given) e->set |= ENG_SET_TOP_K;
    if (integer_of(p, root, "seed", INT64_MIN, &e->seed, &given)) return -1;
    if (given) e->set |= ENG_SET_SEED;
    // the newer name wins
    if (integer_of(p, root, "max_tokens", 1, &e->max_tokens, NULL) ||
        integer_of(p, root, "max_completion_tokens", 1, &e->max_tokens, NULL) || stop_of(p, root))
        return -1;

    yyjson_val *effort = member(root, "reasoning_effort");
    if (effort) {
        e->reasoning_effort = text_of(effort);
        if (!e->reasoning_effort) return bad(p, "reasoning_effort must be a string.");
        if (!strcmp(e->reasoning_effort, "none")) e->reasoning_effort = "off";
    }
    yyjson_val *kwargs = member(root, "chat_template_kwargs");
    if (kwargs && !yyjson_is_obj(kwargs)) return bad(p, "chat_template_kwargs must be an object.");
    // the top-level field wins
    if ((kwargs && flag_of(p, kwargs, "enable_thinking", &e->enable_thinking)) ||
        flag_of(p, root, "enable_thinking", &e->enable_thinking))
        return -1;
    return preset_of(p, root, presets);
}

chat_request *chat_request_parse(const char *body, size_t len, const char *const *presets, char *err, size_t errn) {
    parsed *p = calloc(1, sizeof *p);
    if (!p) {
        snprintf(err, errn, "The server is out of memory.");
        return NULL;
    }
    p->err = err;
    p->errn = errn;
    p->pub.engine.enable_thinking = -1;
    yyjson_read_err why;
    p->doc = yyjson_read_opts((char *)body, len, 0, NULL, &why);  // without INSITU the input is not changed
    yyjson_val *root = yyjson_doc_get_root(p->doc);
    if (!p->doc)
        bad(p, "The body is not valid JSON (%s at byte %zu).", why.msg, why.pos);
    else if (!yyjson_is_obj(root))
        bad(p, "The body must be a JSON object.");
    else if (!messages_of(p, yyjson_obj_get(root, "messages")) && !tools_of(p, root) && !options_of(p, root, presets))
        return &p->pub;
    chat_request_free(&p->pub);
    return NULL;
}

// ---- the Messages API

// All blocks of one type, their field joined with a blank line; NULL if there is none. The blocks have been checked.
static const char *joined(parsed *p, yyjson_val *blocks, const char *type, const char *key, int *failed) {
    size_t total = 0, n = 0, i, max;
    yyjson_val *item;
    yyjson_arr_foreach(blocks, i, max, item)
        if (yyjson_equals_str(yyjson_obj_get(item, "type"), type)) total += yyjson_get_len(yyjson_obj_get(item, key)) + 2, n++;
    if (!n) return NULL;
    char *all = grab(p, total + 1);
    if (!all) {
        *failed = 1;
        return NULL;
    }
    size_t at = 0, done = 0;
    yyjson_arr_foreach(blocks, i, max, item) {
        if (!yyjson_equals_str(yyjson_obj_get(item, "type"), type)) continue;
        if (done++) memcpy(all + at, "\n\n", 2), at += 2;
        yyjson_val *t = yyjson_obj_get(item, key);
        memcpy(all + at, yyjson_get_str(t), yyjson_get_len(t));
        at += yyjson_get_len(t);
    }
    all[at] = 0;
    return all;
}

// Checks that every block is of a type that may appear here and is whole. allowed: names, ended by NULL.
static int blocks_ok(parsed *p, yyjson_val *blocks, const char *where, const char *const *allowed) {
    size_t i, max;
    yyjson_val *item;
    yyjson_arr_foreach(blocks, i, max, item) {
        const char *type = text_of(yyjson_obj_get(item, "type"));
        if (!type) return bad(p, "%s: every content block needs a type.", where);
        const char *const *a = allowed;
        while (*a && strcmp(*a, type)) a++;
        if (!*a) return bad(p, "%s: blocks of type \"%.30s\" are not supported here.", where, type);
        if (!strcmp(type, "text") && !text_of(yyjson_obj_get(item, "text")))
            return bad(p, "%s: a text block needs a text string.", where);
        if (!strcmp(type, "thinking") && !text_of(yyjson_obj_get(item, "thinking")))
            return bad(p, "%s: a thinking block needs a thinking string.", where);
    }
    return 0;
}

// content or system: a string, or blocks of type "text"
static int plain_text(parsed *p, yyjson_val *v, const char *where, const char **out) {
    static const char *const only_text[] = {"text", NULL};
    if (yyjson_is_str(v)) {
        *out = text_of(v);
        return *out ? 0 : bad(p, "%s holds the character U+0000.", where);
    }
    if (!yyjson_is_arr(v)) return bad(p, "%s must be a string or a list of content blocks.", where);
    if (blocks_ok(p, v, where, only_text)) return -1;
    int failed = 0;
    const char *all = joined(p, v, "text", "text", &failed);
    *out = all ? all : "";
    return failed ? -1 : 0;
}

static int calls_of(parsed *p, yyjson_val *blocks, const char *where, engine_message *m) {
    size_t i, max, n = 0;
    yyjson_val *item;
    yyjson_arr_foreach(blocks, i, max, item) n += yyjson_equals_str(yyjson_obj_get(item, "type"), "tool_use");
    if (!n) return 0;
    engine_tool_call *calls = grab(p, n * sizeof *calls);
    if (!calls) return -1;
    size_t k = 0;
    yyjson_arr_foreach(blocks, i, max, item) {
        if (!yyjson_equals_str(yyjson_obj_get(item, "type"), "tool_use")) continue;
        yyjson_val *input = yyjson_obj_get(item, "input");
        calls[k].id = text_of(yyjson_obj_get(item, "id"));
        calls[k].name = text_of(yyjson_obj_get(item, "name"));
        if (!calls[k].id || !*calls[k].id || !calls[k].name || !*calls[k].name || !yyjson_is_obj(input))
            return bad(p, "%s: a tool_use block needs an id, a name and an input object.", where);
        size_t len;
        char *args = yyjson_val_write(input, 0, &len);
        char *kept = args ? grab(p, len + 1) : NULL;
        if (kept) memcpy(kept, args, len + 1);
        free(args);
        if (!kept) return bad(p, "%s: the tool input cannot be written back as JSON.", where);
        calls[k++].arguments = kept;
    }
    m->tool_calls = calls;
    m->n_tool_calls = n;
    return 0;
}

// the tool_result blocks of a user message, each an engine message of its own
static int results_of(parsed *p, yyjson_val *blocks, const char *where, engine_message *out, size_t *n) {
    size_t i, max;
    yyjson_val *item;
    yyjson_arr_foreach(blocks, i, max, item) {
        if (!yyjson_equals_str(yyjson_obj_get(item, "type"), "tool_result")) continue;
        engine_message *m = &out[(*n)++];
        m->role = "tool";
        m->tool_call_id = text_of(yyjson_obj_get(item, "tool_use_id"));
        if (!m->tool_call_id) return bad(p, "%s: a tool_result block needs a tool_use_id string.", where);
        if (flag_of(p, item, "is_error", &m->is_error)) return -1;
        m->content = "";
        yyjson_val *content = member(item, "content");
        if (content && plain_text(p, content, where, &m->content)) return -1;
    }
    return 0;
}

// Messages become the engine's turns: the results of a user message first, each as a "tool" turn, then its text.
static int one_message(parsed *p, yyjson_val *msg, size_t i, engine_message *all, size_t *n) {
    static const char *const of_user[] = {"text", "tool_result", NULL};
    static const char *const of_assistant[] = {"text", "tool_use", "thinking", "redacted_thinking", NULL};
    static const char *const of_system[] = {"text", NULL};
    char where[48];
    snprintf(where, sizeof where, "messages.%zu.content", i);
    const char *role = text_of(yyjson_obj_get(msg, "role"));
    if (!role || (strcmp(role, "user") && strcmp(role, "assistant") && strcmp(role, "system")))
        return bad(p, "messages.%zu.role must be \"user\", \"assistant\" or \"system\".", i);
    yyjson_val *content = yyjson_obj_get(msg, "content");
    if (!yyjson_is_arr(content)) {
        all[*n].role = role;
        if (plain_text(p, content, where, &all[*n].content)) return -1;
        (*n)++;
        return 0;
    }
    int assistant = !strcmp(role, "assistant"), user = !strcmp(role, "user");
    if (blocks_ok(p, content, where, assistant ? of_assistant : user ? of_user : of_system)) return -1;
    size_t before = *n;
    if (user && results_of(p, content, where, all, n)) return -1;
    int failed = 0;
    const char *text = joined(p, content, "text", "text", &failed);
    if (failed) return -1;
    if (!text && *n != before) return 0;
    engine_message *m = &all[*n];
    m->role = role;
    m->content = text;
    if (assistant) {
        if (calls_of(p, content, where, m)) return -1;
        m->reasoning = joined(p, content, "thinking", "thinking", &failed);
        if (failed) return -1;
    }
    if (!m->content && !m->n_tool_calls && !m->reasoning) m->content = "";
    (*n)++;
    return 0;
}

static int conversation_of(parsed *p, yyjson_val *root) {
    yyjson_val *v = yyjson_obj_get(root, "messages"), *system = member(root, "system"), *msg, *item;
    size_t count = yyjson_arr_size(v), i, max, k, kmax, n = 0;
    if (!yyjson_is_arr(v) || !count) return bad(p, "messages: a list with at least one message is required.");
    size_t room = count + 1;
    yyjson_arr_foreach(v, i, max, msg) {
        yyjson_val *content = yyjson_obj_get(msg, "content");
        yyjson_arr_foreach(content, k, kmax, item) room += yyjson_equals_str(yyjson_obj_get(item, "type"), "tool_result");
    }
    engine_message *all = grab(p, room * sizeof *all);
    if (!all) return -1;
    if (system) {
        all[0].role = "system";
        if (plain_text(p, system, "system", &all[0].content)) return -1;
        n = 1;
    }
    yyjson_arr_foreach(v, i, max, msg)
        if (one_message(p, msg, i, all, &n)) return -1;
    if (results_have_calls(p, all, n, "tool_use_id")) return -1;

    // a last assistant message is the beginning of the reply
    engine_message *last = &all[n - 1];
    if (!strcmp(last->role, "assistant")) {
        if (last->n_tool_calls)
            return bad(p, "This model does not support assistant message prefill with tool_use blocks: answer them first.");
        if (last->content && *last->content) {
            p->pub.engine.prefill = last->content;
            // the reply has begun with the given text, so nothing can be thought before it
            p->pub.engine.enable_thinking = 0;
            p->pub.engine.reasoning_effort = NULL;
            p->pub.show_thinking = 0;
        }
        if (!--n) return bad(p, "messages: a user message is required before the assistant's.");
    }
    p->pub.engine.messages = all;
    p->pub.engine.n_messages = n;
    return 0;
}

// Anthropic's {name, description, input_schema} into the form the engine gets from the OpenAI front end. An entry with a
// type of its own (web_search_..., bash_..., computer_...) is a tool of Anthropic's, which sluice cannot offer: it is left
// out, and its type is kept for the log.
static int message_tools_of(parsed *p, yyjson_val *tools) {
    size_t n = yyjson_arr_size(tools), i, max, kept = 0, dropped = 0;
    const char **names = grab(p, n * sizeof *names), **types = grab(p, n * sizeof *types);
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    if (!names || !types || !d) {
        yyjson_mut_doc_free(d);
        return bad(p, "The server is out of memory.");
    }
    yyjson_mut_val *list = yyjson_mut_arr(d);
    yyjson_mut_doc_set_root(d, list);
    int rc = 0;
    yyjson_val *t;
    yyjson_arr_foreach(tools, i, max, t) {
        yyjson_val *type = member(t, "type"), *desc = member(t, "description"), *schema = yyjson_obj_get(t, "input_schema");
        const char *name = text_of(yyjson_obj_get(t, "name"));
        if (type && !yyjson_equals_str(type, "custom")) {
            if (!text_of(type)) {
                rc = bad(p, "tools.%zu: type must be a string.", i);
                break;
            }
            types[dropped++] = text_of(type);
            continue;
        }
        names[kept] = name;
        if (!name || !*name)
            rc = bad(p, "tools.%zu: a tool needs a name.", i);
        else if (!yyjson_is_obj(schema))
            rc = bad(p, "tools.%zu: input_schema must be a JSON schema object.", i);
        else if (desc && !yyjson_is_str(desc))
            rc = bad(p, "tools.%zu: description must be a string.", i);
        if (rc) break;
        yyjson_mut_val *tool = yyjson_mut_arr_add_obj(d, list);
        yyjson_mut_obj_add_str(d, tool, "type", "function");
        yyjson_mut_val *fn = yyjson_mut_obj_add_obj(d, tool, "function");
        yyjson_mut_obj_add_str(d, fn, "name", names[kept++]);
        if (desc) yyjson_mut_obj_add_str(d, fn, "description", yyjson_get_str(desc));
        // written and kept as raw JSON: no recursion, however deep the schema
        size_t len;
        char *text = yyjson_val_write(schema, 0, &len);
        if (!text || !yyjson_mut_obj_add_val(d, fn, "parameters", yyjson_mut_rawncpy(d, text, len)))
            rc = bad(p, "tools.%zu: input_schema cannot be written back as JSON.", i);
        free(text);
        if (rc) break;
    }
    p->pub.dropped = types;
    p->pub.n_dropped = dropped;
    if (!rc && kept) {
        p->tools_json = yyjson_mut_write(d, 0, NULL);
        if (!p->tools_json) rc = bad(p, "tools cannot be written back as JSON.");
    }
    yyjson_mut_doc_free(d);
    return rc ? -1 : names_unique(p, names, kept);
}

static int message_choice_of(parsed *p, yyjson_val *root) {
    engine_request *e = &p->pub.engine;
    yyjson_val *tools = member(root, "tools"), *choice = member(root, "tool_choice");
    if (tools && !yyjson_is_arr(tools)) return bad(p, "tools must be a list.");
    if (tools && message_tools_of(p, tools)) return -1;
    const char *type = choice ? text_of(yyjson_obj_get(choice, "type")) : "auto";
    const char *name = text_of(yyjson_obj_get(choice, "name"));
    int one = 0;
    if (choice && flag_of(p, choice, "disable_parallel_tool_use", &one)) return -1;
    if (!type || (strcmp(type, "auto") && strcmp(type, "any") && strcmp(type, "tool") && strcmp(type, "none")) ||
        (!strcmp(type, "tool") && (!name || !*name)))
        return bad(p, "tool_choice must be of type \"auto\", \"any\", \"none\", or \"tool\" with a name.");
    // which entry the choice could mean: a custom tool, one that was left out, or nothing
    size_t i, max;
    yyjson_val *t;
    int found = 0, left_out = 0;
    yyjson_arr_foreach(tools, i, max, t) {
        if (!name || !yyjson_equals_str(yyjson_obj_get(t, "name"), name)) continue;
        yyjson_val *kind = member(t, "type");
        if (!kind || yyjson_equals_str(kind, "custom"))
            found = 1;
        else
            left_out = 1;
    }
    if (!strcmp(type, "any") && !p->tools_json) {
        if (!p->pub.n_dropped) return bad(p, "tool_choice \"any\" needs tools.");
        p->pub.fallback = "any";
        type = "auto";
    } else if (!strcmp(type, "tool") && !found) {
        if (!left_out) return bad(p, "tool_choice names the tool \"%.40s\", which is not in tools.", name);
        p->pub.fallback = name;
        type = "auto";
    }
    if (!strcmp(type, "tool")) {
        e->tool_choice = ENG_TOOL_NAMED;
        e->tool_name = name;
    } else if (!strcmp(type, "any")) {
        e->tool_choice = ENG_TOOL_REQUIRED;
    } else if (!strcmp(type, "auto") && p->tools_json) {
        e->tool_choice = ENG_TOOL_AUTO;
    } else {
        e->tool_choice = ENG_TOOL_NONE;  // no tools, or none wanted: the engine is not shown any
    }
    if (e->tool_choice != ENG_TOOL_NONE) {
        e->tools_json = p->tools_json;
        e->one_tool_call = one;
    }
    return 0;
}

// As Anthropic's API has it, the model thinks only when asked to. The budget picks the level; adaptive leaves the level
// to the server's default.
static int message_thinking_of(parsed *p, yyjson_val *root) {
    engine_request *e = &p->pub.engine;
    yyjson_val *v = member(root, "thinking");
    if (!v) return 0;
    const char *type = text_of(yyjson_obj_get(v, "type"));
    if (!type) return bad(p, "thinking must be an object with a type.");
    if (!strcmp(type, "enabled")) {
        int64_t budget = 0;
        int given;
        if (integer_of(p, v, "budget_tokens", 1, &budget, &given)) return -1;
        if (!given) return bad(p, "thinking.budget_tokens: field required.");
        e->reasoning_effort = budget < 4096 ? "low" : budget < 16384 ? "high" : "xhigh";
    } else if (strcmp(type, "adaptive")) {
        return 0;  // disabled, between_tools or a newer type: off
    }
    e->enable_thinking = 1;
    p->pub.show_thinking = 1;
    return 0;
}

static int stop_sequences_of(parsed *p, yyjson_val *root) {
    yyjson_val *v = member(root, "stop_sequences");
    if (!v) return 0;
    if (!yyjson_is_arr(v)) return bad(p, "stop_sequences must be a list of strings.");
    size_t n = yyjson_arr_size(v);
    const char **list = grab(p, n * sizeof *list);
    if (!list) return -1;
    for (size_t i = 0; i < n; i++) {
        list[i] = text_of(yyjson_arr_get(v, i));
        if (!list[i] || !*list[i]) return bad(p, "stop_sequences must be a list of non-empty strings.");
    }
    p->pub.engine.stop = list;
    p->pub.engine.n_stop = n;
    return 0;
}

// Every other field than those of Anthropic's request reference is left unread, and named so that it can be logged.
// Clients send new fields before servers know them.
static int name_ignored(parsed *p, yyjson_val *root) {
    static const char *const known[] = {
        "model", "max_tokens", "messages", "system", "stream", "temperature", "top_p", "top_k", "stop_sequences",
        "metadata", "thinking", "tools", "tool_choice", "cache_control", "container", "diagnostics", "inference_geo",
        "output_config", "service_tier", "speed", NULL};
    const char **names = grab(p, yyjson_obj_size(root) * sizeof *names);
    if (!names) return -1;
    size_t i, max, n = 0;
    yyjson_val *key, *value;
    yyjson_obj_foreach(root, i, max, key, value) {
        const char *const *k = known;
        while (*k && !yyjson_equals_str(key, *k)) k++;
        if (!*k) names[n++] = yyjson_get_str(key);
    }
    p->pub.ignored = names;
    p->pub.n_ignored = n;
    return 0;
}

static int message_options_of(parsed *p, yyjson_val *root, int counting) {
    engine_request *e = &p->pub.engine;
    p->pub.model = text_of(yyjson_obj_get(root, "model"));
    if (!p->pub.model || !*p->pub.model || strlen(p->pub.model) > 256)
        return bad(p, "model: a string of 1 to 256 bytes is required.");
    if (!counting && !member(root, "max_tokens")) return bad(p, "max_tokens: field required.");
    if (integer_of(p, root, "max_tokens", 1, &e->max_tokens, NULL) || flag_of(p, root, "stream", &p->pub.stream) ||
        stop_sequences_of(p, root))
        return -1;

    // passed to the engine whatever the API version says (2026-10-21 removed them from Anthropic's API)
    if (number_of(p, root, "temperature", 0, 1, ENG_SET_TEMPERATURE, &e->temperature) ||
        number_of(p, root, "top_p", 0, 1, ENG_SET_TOP_P, &e->top_p))
        return -1;
    int given;
    if (integer_of(p, root, "top_k", 0, &e->top_k, &given)) return -1;
    if (given) e->set |= ENG_SET_TOP_K;

    yyjson_val *v = member(root, "metadata");
    if (v && !yyjson_is_obj(v)) return bad(p, "metadata must be an object.");
    return message_thinking_of(p, root) || message_choice_of(p, root) ? -1 : 0;
}

chat_request *messages_request_parse(const char *body, size_t len, const char *const *presets, int counting, char *err,
                                     size_t errn) {
    parsed *p = calloc(1, sizeof *p);
    if (!p) {
        snprintf(err, errn, "The server is out of memory.");
        return NULL;
    }
    p->err = err;
    p->errn = errn;
    p->pub.anthropic = 1;
    p->pub.engine.enable_thinking = 0;
    p->pub.engine.tool_choice = ENG_TOOL_NONE;
    yyjson_read_err why;
    p->doc = yyjson_read_opts((char *)body, len, 0, NULL, &why);
    yyjson_val *root = yyjson_doc_get_root(p->doc);
    if (!p->doc)
        bad(p, "The body is not valid JSON (%s at byte %zu).", why.msg, why.pos);
    else if (!yyjson_is_obj(root))
        bad(p, "The body must be a JSON object.");
    else if (!name_ignored(p, root) && !message_options_of(p, root, counting) && !conversation_of(p, root) &&
             !preset_of_model(p, presets, p->pub.model))
        return &p->pub;
    chat_request_free(&p->pub);
    return NULL;
}

void chat_request_free(chat_request *r) {
    if (!r) return;
    parsed *p = (parsed *)r;
    yyjson_doc_free(p->doc);
    free(p->tools_json);
    while (p->blocks) {
        block *next = p->blocks->next;
        free(p->blocks);
        p->blocks = next;
    }
    free(p);
}
