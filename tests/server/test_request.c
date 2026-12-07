// Unit tests of the chat request parser.
#include <stdio.h>
#include <string.h>

#include "request.h"
#include "yyjson.h"

static int failures, checks;

#define CHECK(x) check((x) != 0, #x, __LINE__)
static int check(int ok, const char *what, int line) {
    checks++;
    if (!ok) {
        failures++;
        printf("FAIL line %d: %s\n", line, what);
    }
    return ok;
}

static const char *const presets[] = {"coder", "planner", NULL};
static char err[300];

// single quotes stand for double quotes, to keep the bodies readable
static chat_request *parse(const char *body) {
    static char text[4096];
    size_t n = strlen(body);
    for (size_t i = 0; i <= n; i++) text[i] = body[i] == '\'' ? '"' : body[i];
    err[0] = 0;
    return chat_request_parse(text, n, presets, err, sizeof err);
}

static void bad(const char *body, const char *word, int line) {
    chat_request *r = parse(body);
    if (!check(!r && strstr(err, word), "refused with the reason", line))
        printf("  %.120s\n  message '%s', expected '%s'\n", body, err, word);
    chat_request_free(r);
}
#define BAD(body, word) bad(body, word, __LINE__)

#define MSG "'messages':[{'role':'user','content':'hi'}]"

static void test_minimal(void) {
    chat_request *r = parse("{" MSG "}");
    if (!CHECK(r)) return;
    const engine_request *e = &r->engine;
    CHECK(e->n_messages == 1 && !strcmp(e->messages[0].role, "user") && !strcmp(e->messages[0].content, "hi"));
    CHECK(!e->messages[0].reasoning && !e->messages[0].tool_call_id && !e->messages[0].n_tool_calls);
    CHECK(!r->stream && !r->include_usage && !e->set && !e->max_tokens && !e->n_stop && !e->tools_json && !e->preset);
    CHECK(!e->reasoning_effort && e->enable_thinking == -1);
    chat_request_free(r);
}

static void test_all_fields(void) {
    chat_request *r = parse(
        "{'messages':["
        "{'role':'system','content':'be brief'},"
        "{'role':'user','content':[{'type':'text','text':'one '},{'type':'text','text':'two'}]},"
        "{'role':'assistant','content':null,'reasoning_content':'hm','tool_calls':[{'id':'call_9','type':'function',"
        "'function':{'name':'read_file','arguments':'{}'}}]},"
        "{'role':'tool','tool_call_id':'call_9','content':'data'}],"
        "'tools':[{'type':'function','function':{'name':'read_file','parameters':{}}}],'tool_choice':'auto',"
        "'stream':true,'stream_options':{'include_usage':true},"
        "'temperature':0,'top_p':0.5,'top_k':20,'min_p':0.1,'presence_penalty':-1.5,'seed':-7,"
        "'max_tokens':5,'max_completion_tokens':9,'stop':['END','x'],'reasoning_effort':'none',"
        "'enable_thinking':false,'chat_template_kwargs':{'enable_thinking':true},'model':'sluice:coder',"
        "'unknown_field':{'a':[1]},'user':'someone'}");
    if (!CHECK(r)) {
        printf("  %s\n", err);
        return;
    }
    const engine_request *e = &r->engine;
    CHECK(e->n_messages == 4 && !strcmp(e->messages[1].content, "one two"));
    CHECK(!e->messages[2].content && !strcmp(e->messages[2].reasoning, "hm") && e->messages[2].n_tool_calls == 1);
    CHECK(!strcmp(e->messages[2].tool_calls[0].id, "call_9") && !strcmp(e->messages[2].tool_calls[0].name, "read_file") &&
          !strcmp(e->messages[2].tool_calls[0].arguments, "{}"));
    CHECK(!strcmp(e->messages[3].tool_call_id, "call_9"));
    CHECK(e->tools_json && strstr(e->tools_json, "\"read_file\""));
    CHECK(r->stream && r->include_usage);
    CHECK(e->set == (ENG_SET_TEMPERATURE | ENG_SET_TOP_P | ENG_SET_TOP_K | ENG_SET_MIN_P |
                     ENG_SET_PRESENCE_PENALTY | ENG_SET_SEED));
    CHECK(e->temperature == 0 && e->top_p == 0.5 && e->top_k == 20 && e->min_p == 0.1 && e->presence_penalty == -1.5);
    CHECK(e->seed == -7 && e->max_tokens == 9);
    CHECK(e->n_stop == 2 && !strcmp(e->stop[0], "END") && !strcmp(e->stop[1], "x"));
    CHECK(!strcmp(e->reasoning_effort, "off") && e->enable_thinking == 0 && !strcmp(e->preset, "coder"));
    chat_request_free(r);
}

static void test_choices(void) {
    chat_request *r = parse("{" MSG ",'tools':[{'type':'function','function':{'name':'f'}}],'tool_choice':'none'}");
    CHECK(r && !r->engine.tools_json);
    chat_request_free(r);
    r = parse("{" MSG ",'chat_template_kwargs':{'enable_thinking':false},'stop':'END','model':'gpt-4','max_tokens':3}");
    CHECK(r && r->engine.enable_thinking == 0 && r->engine.n_stop == 1 && !r->engine.preset && r->engine.max_tokens == 3);
    chat_request_free(r);
    r = parse("{" MSG ",'model':'sluice:coder','preset':'planner'}");
    CHECK(r && r->engine.preset && !strcmp(r->engine.preset, "planner"));
    chat_request_free(r);
    r = parse("{" MSG ",'model':'sluice','reasoning_effort':'whatever','tools':[]}");
    CHECK(r && !r->engine.preset && !strcmp(r->engine.reasoning_effort, "whatever") && !r->engine.tools_json);
    chat_request_free(r);
    // null is the same as absent
    r = parse("{" MSG ",'stream':null,'temperature':null,'max_tokens':null,'stop':null,'tools':null,'tool_choice':null,"
              "'model':null,'stream_options':null,'seed':null,'reasoning_effort':null,'enable_thinking':null}");
    CHECK(r && !r->stream && !r->engine.set && !r->engine.max_tokens && !r->engine.n_stop);
    chat_request_free(r);
}

static void test_refused(void) {
    BAD("", "JSON");
    BAD("{" MSG, "JSON");
    BAD("{" MSG "} x", "JSON");
    BAD("[1]", "object");
    BAD("{}", "messages");
    BAD("{'messages':[]}", "messages");
    BAD("{'messages':'hi'}", "messages");
    BAD("{'messages':['hi']}", "messages[0]");
    BAD("{'messages':[{'content':'hi'}]}", "role");
    BAD("{'messages':[{'role':'robot','content':'hi'}]}", "role");
    BAD("{'messages':[{'role':5,'content':'hi'}]}", "role");
    BAD("{'messages':[{'role':'user'}]}", "content");
    BAD("{'messages':[{'role':'assistant'}]}", "content");
    BAD("{'messages':[{'role':'user','content':7}]}", "content");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url'}]}]}", "content");
    BAD("{'messages':[{'role':'user','content':[{'type':'text'}]}]}", "content");
    BAD("{'messages':[{'role':'user','content':'a\\u0000b'}]}", "content");
    BAD("{'messages':[{'role':'tool','content':'x'}]}", "tool_call_id");
    BAD("{'messages':[{'role':'assistant','content':'x','reasoning_content':1}]}", "reasoning_content");
    BAD("{'messages':[{'role':'assistant','tool_calls':{}}]}", "tool_calls");
    BAD("{'messages':[{'role':'assistant','tool_calls':[{'id':'a'}]}]}", "tool_calls");
    BAD("{'messages':[{'role':'assistant','tool_calls':[{'id':'a','function':{'name':'f','arguments':{}}}]}]}", "tool_calls");
    BAD("{'messages':[{'role':'user','content':'x','tool_calls':[{'id':'a','function':{'name':'f','arguments':''}}]}]}", "tool_calls");
    BAD("{" MSG ",'tools':{}}", "tools");
    BAD("{" MSG ",'tools':[{'function':{'name':'f'}}]}", "tools");
    BAD("{" MSG ",'tools':[{'type':'function','function':{}}]}", "tools");
    BAD("{" MSG ",'tool_choice':'required'}", "tool_choice");
    BAD("{" MSG ",'tool_choice':{'type':'function','function':{'name':'f'}}}", "tool_choice");
    BAD("{" MSG ",'stream':'yes'}", "stream");
    BAD("{" MSG ",'stream_options':true}", "stream_options");
    BAD("{" MSG ",'stream_options':{'include_usage':1}}", "include_usage");
    BAD("{" MSG ",'temperature':'1'}", "temperature");
    BAD("{" MSG ",'temperature':-0.1}", "temperature");
    BAD("{" MSG ",'top_p':1.1}", "top_p");
    BAD("{" MSG ",'min_p':-1}", "min_p");
    BAD("{" MSG ",'top_k':1.5}", "top_k");
    BAD("{" MSG ",'top_k':-1}", "top_k");
    BAD("{" MSG ",'presence_penalty':3}", "presence_penalty");
    BAD("{" MSG ",'seed':'a'}", "seed");
    BAD("{" MSG ",'seed':18446744073709551615}", "seed");
    BAD("{" MSG ",'max_tokens':0}", "max_tokens");
    BAD("{" MSG ",'max_completion_tokens':2.5}", "max_completion_tokens");
    BAD("{" MSG ",'stop':3}", "stop");
    BAD("{" MSG ",'stop':['a',1]}", "stop");
    BAD("{" MSG ",'stop':''}", "stop");
    BAD("{" MSG ",'reasoning_effort':2}", "reasoning_effort");
    BAD("{" MSG ",'enable_thinking':'no'}", "enable_thinking");
    BAD("{" MSG ",'chat_template_kwargs':[]}", "chat_template_kwargs");
    BAD("{" MSG ",'model':3}", "model");
    BAD("{" MSG ",'model':'sluice:nope'}", "preset");
    BAD("{" MSG ",'preset':'nope'}", "preset");
    BAD("{'messages':[{'role':'user','content':'\xff'}]}", "JSON");  // not UTF-8
}

// A body of many messages and one deeply nested unknown field: parsed, no recursion trouble.
static void test_large(void) {
    static char body[4 << 20];
    size_t n = (size_t)snprintf(body, sizeof body, "{\"messages\":[");
    for (int i = 0; i < 20000; i++)
        n += (size_t)snprintf(body + n, sizeof body - n, "%s{\"role\":\"user\",\"content\":\"m%d\"}", i ? "," : "", i);
    n += (size_t)snprintf(body + n, sizeof body - n, "],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":");
    for (int i = 0; i < 200000; i++) body[n++] = '[';
    for (int i = 0; i < 200000; i++) body[n++] = ']';
    n += (size_t)snprintf(body + n, sizeof body - n, "}}]}");
    chat_request *r = chat_request_parse(body, n, NULL, err, sizeof err);
    CHECK(r && r->engine.n_messages == 20000 && !strcmp(r->engine.messages[19999].content, "m19999"));
    chat_request_free(r);
}

int main(void) {
    test_minimal();
    test_all_fields();
    test_choices();
    test_refused();
    test_large();
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
