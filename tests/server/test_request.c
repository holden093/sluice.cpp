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

#define TWO_TOOLS "'tools':[{'type':'function','function':{'name':'f'}},{'type':'function','function':{'name':'g'}}]"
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

// two calls in one message, answered in any order, and a further round
static void test_tool_history(void) {
    chat_request *r = parse(
        "{'messages':[{'role':'user','content':'go'},"
        "{'role':'assistant','content':'','tool_calls':[{'id':'a','type':'function','function':{'name':'f','arguments':'{}'}},"
        "{'id':'b','function':{'name':'g','arguments':''}}]},"
        "{'role':'tool','tool_call_id':'b','content':'2'},{'role':'tool','tool_call_id':'a','content':'1'},"
        "{'role':'assistant','tool_calls':[{'id':'c','function':{'name':'f','arguments':'x'}}]},"
        "{'role':'tool','tool_call_id':'c','content':''}],"
        "'tools':[{'type':'function','function':{'name':'f','description':'d','parameters':{'type':'object'}}}]}");
    if (!CHECK(r)) {
        printf("  %s\n", err);
        return;
    }
    const engine_request *e = &r->engine;
    CHECK(e->n_messages == 6 && e->messages[1].n_tool_calls == 2 && !strcmp(e->messages[1].tool_calls[1].name, "g"));
    CHECK(!strcmp(e->messages[3].tool_call_id, "a") && !strcmp(e->messages[5].tool_call_id, "c"));
    chat_request_free(r);
}

static void test_tool_choice(void) {
    static const struct {
        const char *body;
        engine_tool_choice want;
        const char *name;
        int has_tools;
    } cases[] = {
        {"{" MSG "}", ENG_TOOL_AUTO, NULL, 0},
        {"{" MSG "," TWO_TOOLS "}", ENG_TOOL_AUTO, NULL, 1},
        {"{" MSG ",'tool_choice':'auto'," TWO_TOOLS "}", ENG_TOOL_AUTO, NULL, 1},
        {"{" MSG ",'tool_choice':'none'," TWO_TOOLS "}", ENG_TOOL_NONE, NULL, 0},
        {"{" MSG ",'tool_choice':'none'}", ENG_TOOL_NONE, NULL, 0},
        {"{" MSG ",'tool_choice':'required'," TWO_TOOLS "}", ENG_TOOL_REQUIRED, NULL, 1},
        {"{" MSG ",'tool_choice':{'type':'function','function':{'name':'g'}}," TWO_TOOLS "}", ENG_TOOL_NAMED, "g", 1},
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        chat_request *r = parse(cases[i].body);
        const engine_request *e = r ? &r->engine : NULL;
        int ok = e && e->tool_choice == cases[i].want && (e->tools_json != NULL) == cases[i].has_tools &&
                 (cases[i].name ? e->tool_name && !strcmp(e->tool_name, cases[i].name) : !e->tool_name);
        if (!check(ok, cases[i].body, __LINE__)) printf("  %s\n", err);
        chat_request_free(r);
    }
}

// names that only look alike are not duplicates
static void test_similar_names(void) {
    chat_request *r = parse("{" MSG ",'tools':[{'type':'function','function':{'name':'f'}},{'type':'function','function':{'name':'F'}},"
                            "{'type':'function','function':{'name':'f_'}}]}");
    CHECK(r && r->engine.tools_json);
    chat_request_free(r);
}

// ---- the Messages API

static int counting;  // the body is one of count_tokens

static chat_request *msg(const char *body) {
    static char text[4096];
    size_t n = strlen(body);
    for (size_t i = 0; i <= n; i++) text[i] = body[i] == '\'' ? '"' : body[i];
    err[0] = 0;
    return messages_request_parse(text, n, presets, counting, err, sizeof err);
}

#define M "'model':'claude-x','max_tokens':7,'messages':[{'role':'user','content':'hi'}]"

static void test_messages(void) {
    chat_request *r = msg("{" M "}");
    if (CHECK(r)) {
        const engine_request *e = &r->engine;
        CHECK(r->anthropic && !r->stream && !strcmp(r->model, "claude-x") && e->max_tokens == 7 && e->n_messages == 1);
        CHECK(e->tool_choice == ENG_TOOL_NONE && !e->tools_json && !e->preset && !e->set && e->enable_thinking == 0);
    }
    chat_request_free(r);
    r = msg("{'model':'m','max_tokens':1,'system':[{'type':'text','text':'a ','cache_control':{'type':'ephemeral'}},"
            "{'type':'text','text':'b'}],'messages':[{'role':'user','content':[{'type':'text','text':'one'}]},"
            "{'role':'assistant','content':'two'},{'role':'system','content':'mid'},{'role':'user','content':'three'}],"
            "'stream':true,'temperature':0.5,'top_p':0.9,'top_k':4,'stop_sequences':['END','x'],"
            "'metadata':{'user_id':'u'},'service_tier':'auto','output_config':{'effort':'low'},"
            "'thinking':{'type':'adaptive'},'tools':[],'tool_choice':{'type':'auto'}}");
    if (CHECK(r)) {
        const engine_request *e = &r->engine;
        CHECK(r->stream && e->n_messages == 5 && !strcmp(e->messages[0].role, "system") &&
              !strcmp(e->messages[0].content, "a \n\nb") && !strcmp(e->messages[1].content, "one") &&
              !strcmp(e->messages[3].role, "system") && !strcmp(e->messages[4].content, "three"));
        CHECK(e->set == (ENG_SET_TEMPERATURE | ENG_SET_TOP_P | ENG_SET_TOP_K) && e->top_k == 4 && e->n_stop == 2);
    } else
        printf("  %s\n", err);
    chat_request_free(r);
    r = msg("{" M ",'system':'sys','thinking':{'type':'disabled'},'stop_sequences':[]}");
    CHECK(r && r->engine.n_messages == 2 && r->engine.enable_thinking == 0 && !r->engine.n_stop);
    chat_request_free(r);
    // unknown fields are left unread and named; documented ones that are only unused are not named
    r = msg("{" M ",'context_management':{'a':[1]},'nonsense':1,'max_completion_tokens':'x','service_tier':'auto'}");
    if (CHECK(r))
        CHECK(r->n_ignored == 3 && !strcmp(r->ignored[0], "context_management") && !strcmp(r->ignored[1], "nonsense") &&
              !strcmp(r->ignored[2], "max_completion_tokens") && r->engine.max_tokens == 7);
    chat_request_free(r);
    r = msg("{" M "}");
    CHECK(r && !r->n_ignored);
    chat_request_free(r);

    static const struct {
        const char *body, *word;
    } bad[] = {
        {"{", "JSON"}, {"[]", "object"},
        {"{'max_tokens':1,'messages':[{'role':'user','content':'x'}]}", "model"},
        {"{'model':'','max_tokens':1,'messages':[{'role':'user','content':'x'}]}", "model"},
        {"{'model':'m','messages':[{'role':'user','content':'x'}]}", "max_tokens"},
        {"{'model':'m','max_tokens':0,'messages':[{'role':'user','content':'x'}]}", "max_tokens"},
        {"{'model':'m','max_tokens':'1','messages':[{'role':'user','content':'x'}]}", "max_tokens"},
        {"{'model':'m','max_tokens':1}", "messages"},
        {"{'model':'m','max_tokens':1,'messages':[]}", "messages"},
        {"{'model':'m','max_tokens':1,'messages':[{'role':'tool','content':'x'}]}", "role"},
        {"{'model':'m','max_tokens':1,'messages':[{'role':'user'}]}", "content"},
        {"{'model':'m','max_tokens':1,'messages':[{'role':'user','content':[{'type':'video'}]}]}", "not supported"},
        {"{'model':'m','max_tokens':1,'messages':[{'role':'user','content':[{'type':'text'}]}]}", "content"},
        {"{" M ",'system':5}", "system"},
        {"{" M ",'system':[{'type':'image'}]}", "system"},
        {"{" M ",'stream':'yes'}", "stream"},
        {"{" M ",'temperature':1.5}", "temperature"},
        {"{" M ",'top_p':2}", "top_p"},
        {"{" M ",'top_k':-1}", "top_k"},
        {"{" M ",'stop_sequences':'END'}", "stop_sequences"},
        {"{" M ",'stop_sequences':['']}", "stop_sequences"},
        {"{" M ",'metadata':3}", "metadata"},
        {"{" M ",'thinking':'on'}", "thinking"},
    };
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
        r = msg(bad[i].body);
        if (!check(!r && strstr(err, bad[i].word), bad[i].body, __LINE__))
            printf("  message '%s', expected '%s'\n", err, bad[i].word);
        chat_request_free(r);
    }
}

#define U "{'role':'user','content':'go'}"
#define HEAD "{'model':'m','max_tokens':2000,'messages':[" U
#define TOOLS "'tools':[{'name':'f','description':'d','input_schema':{'type':'object'}},{'name':'g','input_schema':{}}]"

static void test_message_tools(void) {
    chat_request *r = msg("{'model':'m','max_tokens':5,'messages':[" U "]," TOOLS "}");
    if (CHECK(r)) {
        CHECK(r->engine.tool_choice == ENG_TOOL_AUTO && !r->engine.one_tool_call && r->engine.tools_json);
        // the same form that the OpenAI path hands over
        CHECK(r->engine.tools_json &&
              !strcmp(r->engine.tools_json,
                      "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"description\":\"d\",\"parameters\":{\"type\":\"object\"}}},"
                      "{\"type\":\"function\",\"function\":{\"name\":\"g\",\"parameters\":{}}}]"));
    } else
        printf("  %s\n", err);
    chat_request_free(r);
    static const struct {
        const char *choice;
        engine_tool_choice want;
        const char *name;
        int one, tools;
    } choices[] = {
        {"{'type':'auto'}", ENG_TOOL_AUTO, NULL, 0, 1},
        {"{'type':'auto','disable_parallel_tool_use':true}", ENG_TOOL_AUTO, NULL, 1, 1},
        {"{'type':'any'}", ENG_TOOL_REQUIRED, NULL, 0, 1},
        {"{'type':'tool','name':'g','disable_parallel_tool_use':true}", ENG_TOOL_NAMED, "g", 1, 1},
        {"{'type':'none'}", ENG_TOOL_NONE, NULL, 0, 0},
    };
    for (size_t i = 0; i < sizeof choices / sizeof *choices; i++) {
        char body[600];
        snprintf(body, sizeof body, "{'model':'m','max_tokens':5,'messages':[" U "]," TOOLS ",'tool_choice':%s}", choices[i].choice);
        r = msg(body);
        const engine_request *e = r ? &r->engine : NULL;
        if (!check(e && e->tool_choice == choices[i].want && e->one_tool_call == choices[i].one &&
                       (e->tools_json != NULL) == choices[i].tools &&
                       (choices[i].name ? e->tool_name && !strcmp(e->tool_name, choices[i].name) : !e->tool_name),
                   choices[i].choice, __LINE__))
            printf("  %s\n", err);
        chat_request_free(r);
    }

    // a history: thinking, text, two calls; results (one failed), then text
    r = msg(HEAD ",{'role':'assistant','content':[{'type':'thinking','thinking':'hm','signature':'x'},"
            "{'type':'redacted_thinking','data':'zz'},{'type':'text','text':'a'},{'type':'text','text':'b'},"
            "{'type':'tool_use','id':'t1','name':'f','input':{'p':1}},{'type':'tool_use','id':'t2','name':'g','input':{}}]},"
            "{'role':'user','content':[{'type':'tool_result','tool_use_id':'t1','content':'one'},"
            "{'type':'tool_result','tool_use_id':'t2','is_error':true,'content':[{'type':'text','text':'no'},{'type':'text','text':'way'}]},"
            "{'type':'text','text':'and then'}]}]}");
    if (CHECK(r)) {
        const engine_message *m = r->engine.messages;
        CHECK(r->engine.n_messages == 5);
        CHECK(!strcmp(m[1].role, "assistant") && !strcmp(m[1].content, "a\n\nb") && !strcmp(m[1].reasoning, "hm") &&
              m[1].n_tool_calls == 2 && !strcmp(m[1].tool_calls[0].id, "t1") && !strcmp(m[1].tool_calls[0].name, "f") &&
              !strcmp(m[1].tool_calls[0].arguments, "{\"p\":1}"));
        CHECK(!strcmp(m[2].role, "tool") && !strcmp(m[2].tool_call_id, "t1") && !strcmp(m[2].content, "one") && !m[2].is_error);
        CHECK(!strcmp(m[3].role, "tool") && !strcmp(m[3].content, "no\n\nway") && m[3].is_error);
        CHECK(!strcmp(m[4].role, "user") && !strcmp(m[4].content, "and then"));
    } else
        printf("  %s\n", err);
    chat_request_free(r);
    // only results, one without content
    r = msg(HEAD ",{'role':'assistant','content':[{'type':'tool_use','id':'t1','name':'f','input':{}}]},"
            "{'role':'user','content':[{'type':'tool_result','tool_use_id':'t1'}]}]}");
    CHECK(r && r->engine.n_messages == 3 && !r->engine.messages[1].content && !strcmp(r->engine.messages[2].content, ""));
    chat_request_free(r);

    // prefill: a last assistant message is the start of the reply, not a turn
    r = msg(HEAD ",{'role':'assistant','content':'The answer is ('}],'thinking':{'type':'enabled','budget_tokens':1024}}");
    CHECK(r && r->engine.n_messages == 1 && r->engine.prefill && !strcmp(r->engine.prefill, "The answer is (") &&
          r->engine.enable_thinking == 0 && !r->show_thinking);
    chat_request_free(r);

    static const struct {
        const char *thinking, *effort;
        int enabled, show;
    } levels[] = {
        {"{'type':'disabled'}", NULL, 0, 0}, {"{'type':'between_tools'}", NULL, 0, 0},
        {"{'type':'adaptive'}", NULL, 1, 1},
        {"{'type':'enabled','budget_tokens':1024}", "low", 1, 1}, {"{'type':'enabled','budget_tokens':4095}", "low", 1, 1},
        {"{'type':'enabled','budget_tokens':4096}", "high", 1, 1}, {"{'type':'enabled','budget_tokens':16383}", "high", 1, 1},
        {"{'type':'enabled','budget_tokens':16384}", "xhigh", 1, 1},
    };
    for (size_t i = 0; i < sizeof levels / sizeof *levels; i++) {
        char body[300];
        snprintf(body, sizeof body, "{'model':'m','max_tokens':5,'messages':[" U "],'thinking':%s}", levels[i].thinking);
        r = msg(body);
        const engine_request *e = r ? &r->engine : NULL;
        if (!check(e && e->enable_thinking == levels[i].enabled && r->show_thinking == levels[i].show &&
                       (levels[i].effort ? e->reasoning_effort && !strcmp(e->reasoning_effort, levels[i].effort)
                                         : !e->reasoning_effort),
                   levels[i].thinking, __LINE__))
            printf("  %s\n", err);
        chat_request_free(r);
    }

    static const struct {
        const char *body, *word;
    } bad[] = {
        {"{" M ",'tools':{}}", "tools"},
        {"{" M ",'tools':[{'input_schema':{}}]}", "tools.0"},
        {"{" M ",'tools':[{'name':'','input_schema':{}}]}", "tools.0"},
        {"{" M ",'tools':[{'name':'f'}]}", "input_schema"},
        {"{" M ",'tools':[{'name':'f','input_schema':{},'description':1}]}", "description"},
        {"{" M ",'tools':[{'type':5,'name':'f','input_schema':{}}]}", "type"},
        {"{" M ",'tools':[{'name':'f','input_schema':{}},{'name':'f','input_schema':{}}]}", "twice"},
        {"{" M ",'tool_choice':{'type':'any'}}", "needs tools"},
        {"{" M "," TOOLS ",'tool_choice':{'type':'tool','name':'h'}}", "not in tools"},
        {"{" M "," TOOLS ",'tool_choice':{'type':'tool'}}", "tool_choice"},
        {"{" M "," TOOLS ",'tool_choice':{'type':'always'}}", "tool_choice"},
        {"{" M "," TOOLS ",'tool_choice':{'type':'auto','disable_parallel_tool_use':1}}", "disable_parallel_tool_use"},
        {"{" M ",'thinking':{'type':'enabled'}}", "budget_tokens"},
        {"{" M ",'thinking':{'type':'enabled','budget_tokens':'many'}}", "budget_tokens"},
        {HEAD ",{'role':'user','content':[{'type':'image','source':{}}]}]}", "base64"},
        {HEAD ",{'role':'user','content':[{'type':'document','source':{}}]}]}", "\"document\""},
        {HEAD ",{'role':'user','content':[{'type':'tool_use','id':'t','name':'f','input':{}}]}]}", "\"tool_use\""},
        {HEAD ",{'role':'assistant','content':[{'type':'tool_result','tool_use_id':'t'}]}," U "]}", "\"tool_result\""},
        {HEAD ",{'role':'assistant','content':[{'type':'tool_use','id':'t','name':'f'}]}," U "]}", "tool_use"},
        {HEAD ",{'role':'assistant','content':[{'type':'tool_use','name':'f','input':{}}]}," U "]}", "tool_use"},
        {HEAD ",{'role':'user','content':[{'type':'tool_result','content':'x'}]}]}", "tool_use_id"},
        {HEAD ",{'role':'user','content':[{'type':'tool_result','tool_use_id':'nobody'}]}]}", "tool_use_id"},
        {HEAD ",{'role':'assistant','content':[{'type':'tool_use','id':'t','name':'f','input':{}}]},"
              "{'role':'user','content':[{'type':'tool_result','tool_use_id':'t','content':[{'type':'image'}]}]}]}", "source object"},
        {HEAD ",{'role':'assistant','content':[{'type':'tool_use','id':'t','name':'f','input':{}}]}]}", "prefill"},
        {"{'model':'m','max_tokens':5,'messages':[{'role':'assistant','content':'x'}]}", "messages"},
    };
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
        r = msg(bad[i].body);
        if (!check(!r && strstr(err, bad[i].word), bad[i].body, __LINE__))
            printf("  message '%s', expected '%s'\n", err, bad[i].word);
        chat_request_free(r);
    }
}

// Anthropic's own tools cannot run here: they are left out, and a choice that needed one falls back to auto
static void test_dropped_tools(void) {
#define SEARCH "{'type':'web_search_20250305','name':'web_search'}"
#define BASH "{'type':'bash_20250124','name':'bash'}"
    chat_request *r = msg("{" M ",'tools':[" SEARCH ",{'type':'custom','name':'f','input_schema':{}}," BASH ",{'type':'x'}]}");
    if (CHECK(r)) {
        CHECK(r->n_dropped == 3 && !strcmp(r->dropped[0], "web_search_20250305") && !strcmp(r->dropped[1], "bash_20250124") &&
              !strcmp(r->dropped[2], "x"));
        CHECK(r->engine.tool_choice == ENG_TOOL_AUTO && !r->fallback && r->engine.tools_json &&
              !strstr(r->engine.tools_json, "web_search") && strstr(r->engine.tools_json, "\"f\""));
    } else
        printf("  %s\n", err);
    chat_request_free(r);
    static const struct {
        const char *body;
        engine_tool_choice want;
        const char *fallback;
    } cases[] = {
        {"{" M ",'tools':[" SEARCH "]}", ENG_TOOL_NONE, NULL},
        {"{" M ",'tools':[" SEARCH ",{'name':'f','input_schema':{}}],'tool_choice':{'type':'tool','name':'web_search'}}", ENG_TOOL_AUTO, "web_search"},
        {"{" M ",'tools':[" SEARCH "],'tool_choice':{'type':'tool','name':'web_search'}}", ENG_TOOL_NONE, "web_search"},
        {"{" M ",'tools':[" SEARCH "],'tool_choice':{'type':'any'}}", ENG_TOOL_NONE, "any"},
        {"{" M ",'tools':[" SEARCH ",{'name':'f','input_schema':{}}],'tool_choice':{'type':'any'}}", ENG_TOOL_REQUIRED, NULL},
        // a custom tool of the same name still serves the choice
        {"{" M ",'tools':[" BASH ",{'name':'bash','input_schema':{}}],'tool_choice':{'type':'tool','name':'bash'}}", ENG_TOOL_NAMED, NULL},
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        r = msg(cases[i].body);
        if (!check(r && r->engine.tool_choice == cases[i].want &&
                       (cases[i].fallback ? r->fallback && !strcmp(r->fallback, cases[i].fallback) : !r->fallback),
                   cases[i].body, __LINE__))
            printf("  %s\n", err);
        chat_request_free(r);
    }
    // thinking is off unless asked for, as Anthropic's API has it
    r = msg("{" M ",'thinking':null}");
    CHECK(r && r->engine.enable_thinking == 0 && !r->show_thinking && !r->engine.reasoning_effort);
    chat_request_free(r);
    r = msg("{" M ",'thinking':{'type':'something_new'}}");
    CHECK(r && r->engine.enable_thinking == 0 && !r->show_thinking);
    chat_request_free(r);
}

// any model name is served by the loaded model, but "sluice:NAME" asks for a preset, which must exist
static void test_model_names(void) {
    static const struct {
        const char *model, *preset;
    } cases[] = {{"gpt-4o", NULL}, {"claude-opus-5-5", NULL}, {"sluice", NULL}, {"sluice:coder", "coder"},
                 {"sluicex", NULL}, {"coder", NULL}};
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        for (int anthropic = 0; anthropic < 2; anthropic++) {
            char body[300];
            snprintf(body, sizeof body, "{'model':'%s','max_tokens':3,'messages':[{'role':'user','content':'x'}]}", cases[i].model);
            chat_request *r = anthropic ? msg(body) : parse(body);
            if (!check(r && (cases[i].preset ? r->engine.preset && !strcmp(r->engine.preset, cases[i].preset) : !r->engine.preset),
                       cases[i].model, __LINE__))
                printf("  anthropic %d: %s\n", anthropic, err);
            chat_request_free(r);
        }
    }
}

static void test_unknown_selector(void) {
    static const char *const bodies[] = {
        "{'model':'sluice:nope','max_tokens':3,'messages':[{'role':'user','content':'x'}]}",
        "{'model':'sluice:','max_tokens':3,'messages':[{'role':'user','content':'x'}]}",
        "{'model':'sluice:code','max_tokens':3,'messages':[{'role':'user','content':'x'}]}",
        "{'model':'sluice:nope','preset':'coder','max_tokens':3,'messages':[{'role':'user','content':'x'}]}",
    };
    for (size_t i = 0; i < sizeof bodies / sizeof *bodies; i++) {
        for (int anthropic = 0; anthropic < 2; anthropic++) {
            if (anthropic && i == 3) continue;  // the Messages API has no preset field
            chat_request *r = anthropic ? msg(bodies[i]) : parse(bodies[i]);
            if (!check(!r && strstr(err, "preset") && strstr(err, "coder, planner"), bodies[i], __LINE__))
                printf("  anthropic %d: %s\n", anthropic, r ? "accepted" : err);
            chat_request_free(r);
        }
    }
    chat_request *r = parse("{" MSG ",'preset':'nope'}");
    CHECK(!r && strstr(err, "coder, planner"));
}

static void test_counting(void) {
    counting = 1;
    chat_request *r = msg("{'model':'m','messages':[{'role':'user','content':'hi'}]}");
    CHECK(r && r->engine.n_messages == 1 && !r->engine.max_tokens);
    chat_request_free(r);
    r = msg("{'model':'m','messages':[{'role':'user','content':'hi'}],'system':'s','thinking':{'type':'adaptive'},"
            "'tools':[{'name':'f','input_schema':{}}],'new_field':1,'max_tokens':5}");
    CHECK(r && r->engine.n_messages == 2 && r->engine.tools_json && r->engine.enable_thinking == 1 && r->n_ignored == 1);
    chat_request_free(r);
    r = msg("{'model':'m'}");
    CHECK(!r && strstr(err, "messages"));
    r = msg("{'messages':[{'role':'user','content':'hi'}]}");
    CHECK(!r && strstr(err, "model"));
    r = msg("{'model':'m','messages':[{'role':'user','content':'hi'}],'max_tokens':'x'}");
    CHECK(!r && strstr(err, "max_tokens"));
    counting = 0;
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
    // a forced call needs the function it names, or at least one
    BAD("{" MSG ",'tool_choice':'required'}", "needs tools");
    BAD("{" MSG ",'tool_choice':'required','tools':[]}", "needs tools");
    BAD("{" MSG ",'tool_choice':{'type':'function','function':{'name':'f'}}}", "not in tools");
    BAD("{" MSG ",'tool_choice':{'type':'function','function':{'name':'h'}}," TWO_TOOLS "}", "not in tools");
    BAD("{" MSG ",'tools':[{'type':'function','function':{'name':'f'}},{'type':'function','function':{'name':'f'}}]}", "twice");
    BAD("{" MSG ",'tools':[{'type':'function','function':{'name':'g'}},{'type':'function','function':{'name':'f'}},"
        "{'type':'function','function':{'name':'g','parameters':{}}}]}", "twice");
    BAD("{" MSG ",'tool_choice':'none','tools':[{'type':'function','function':{'name':'f'}},{'type':'function','function':{'name':'f'}}]}", "twice");
    BAD("{" MSG ",'tool_choice':'always'}", "tool_choice must be");
    BAD("{" MSG ",'tool_choice':5}", "tool_choice must be");
    BAD("{" MSG ",'tool_choice':{'type':'function'}}", "tool_choice must be");
    BAD("{" MSG ",'tool_choice':{'type':'function','function':{'name':''}}}", "tool_choice must be");
    BAD("{" MSG ",'tools':[{'type':'function','function':{'name':''}}]}", "tools[0]");
    BAD("{" MSG ",'tools':[{'type':'function','function':{'name':'f','description':3}}]}", "description");
    BAD("{" MSG ",'tools':[{'type':'function','function':{'name':'f','parameters':[]}}]}", "parameters");
    BAD("{'messages':[{'role':'assistant','tool_calls':[{'id':'a','type':'web','function':{'name':'f','arguments':''}}]}]}", "tool_calls");
    BAD("{'messages':[{'role':'assistant','tool_calls':[{'id':'','function':{'name':'f','arguments':''}}]}]}", "tool_calls");
    BAD("{'messages':[{'role':'assistant','tool_calls':[{'id':'a','function':{'name':'','arguments':''}}]}]}", "tool_calls");
    // a tool result answers a call of an earlier assistant message
    BAD("{'messages':[{'role':'tool','tool_call_id':'a','content':'x'}]}", "tool_call_id");
    BAD("{'messages':[{'role':'assistant','tool_calls':[{'id':'a','function':{'name':'f','arguments':''}}]},{'role':'tool','tool_call_id':'b','content':'x'}]}", "tool_call_id");
    BAD("{'messages':[{'role':'tool','tool_call_id':'a','content':'x'},{'role':'assistant','tool_calls':[{'id':'a','function':{'name':'f','arguments':''}}]}]}", "tool_call_id");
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
    BAD("{" MSG ",'preset':'nope'}", "preset");
    BAD("{'messages':[{'role':'user','content':'\xff'}]}", "JSON");  // not UTF-8
}

// A body of many messages and one deeply nested unknown field: parsed, no recursion trouble.
static void test_large(void) {
    static char body[4 << 20];
    size_t n = (size_t)snprintf(body, sizeof body, "{\"messages\":[");
    for (int i = 0; i < 20000; i++)
        n += (size_t)snprintf(body + n, sizeof body - n, "%s{\"role\":\"user\",\"content\":\"m%d\"}", i ? "," : "", i);
    n += (size_t)snprintf(body + n, sizeof body - n, "],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"deep\":");
    for (int i = 0; i < 200000; i++) body[n++] = '[';
    for (int i = 0; i < 200000; i++) body[n++] = ']';
    n += (size_t)snprintf(body + n, sizeof body - n, "}}}]}");
    chat_request *r = chat_request_parse(body, n, NULL, err, sizeof err);
    CHECK(r && r->engine.n_messages == 20000 && !strcmp(r->engine.messages[19999].content, "m19999"));
    chat_request_free(r);
}

static void test_images(void) {
    // 1x1-like dummy bytes: "abc" -> "YWJj", "abd" -> "YWJk" (same length, different SHA-256)
    chat_request *r = parse("{'messages':[{'role':'user','content':["
                         "{'type':'text','text':'hi '},"
                         "{'type':'image_url','image_url':{'url':'data:image/png;base64,YWJj'}},"
                         "{'type':'text','text':' bye'},"
                         "{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,YWJk'}}]}]}");
    if (r) {
        CHECK(!strcmp(r->engine.messages[0].content, "hi  bye"));
        CHECK(r->engine.messages[0].n_images == 2);
        const engine_image *i0 = &r->engine.messages[0].images[0];
        const engine_image *i1 = &r->engine.messages[0].images[1];
        CHECK(i0->n_bytes == 3 && !memcmp(i0->bytes, "abc", 3) && !strcmp(i0->media_type, "image/png") && i0->offset == 3);
        CHECK(i1->n_bytes == 3 && !memcmp(i1->bytes, "abd", 3) && !strcmp(i1->media_type, "image/jpeg") && i1->offset == 7);
        // SHA-256("abc") = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
        CHECK(!strcmp(i0->sha256_hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
        CHECK(strlen(i1->sha256_hex) == 64 && strcmp(i0->sha256_hex, i1->sha256_hex) != 0);
        chat_request_free(r);
    }
    // image-only OpenAI user message
    r = parse("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/webp;base64,YWJj'}}]}]}");
    if (r) {
        CHECK(r->engine.messages[0].content && !strcmp(r->engine.messages[0].content, ""));
        CHECK(r->engine.messages[0].n_images == 1 && !strcmp(r->engine.messages[0].images[0].media_type, "image/webp"));
        chat_request_free(r);
    }
    // Anthropic base64 image block
    r = msg("{'model':'m','max_tokens':10,'messages':[{'role':'user','content':["
            "{'type':'text','text':'look'},"
            "{'type':'image','source':{'type':'base64','media_type':'image/gif','data':'YWJj'}},"
            "{'type':'text','text':'now'}]}]}");
    if (r) {
        CHECK(!strcmp(r->engine.messages[0].content, "look\n\nnow"));
        CHECK(r->engine.messages[0].n_images == 1);
        const engine_image *im = &r->engine.messages[0].images[0];
        CHECK(im->n_bytes == 3 && !memcmp(im->bytes, "abc", 3) && !strcmp(im->media_type, "image/gif"));
        CHECK(im->offset == 4);
        CHECK(!strcmp(im->sha256_hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
        chat_request_free(r);
    }
    // TIFF LE (II*\0 -> "SUkqAA==") and TIFF BE (MM\0* -> "TU0AKg==") magic normalization
    r = parse("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/tiff;base64,SUkqAA=='}}]}]}");
    if (CHECK(r)) {
        CHECK(r->engine.messages[0].n_images == 1 && !strcmp(r->engine.messages[0].images[0].media_type, "image/tiff"));
        chat_request_free(r);
    }
    r = parse("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/x-tiff;base64,TU0AKg=='}}]}]}");
    if (CHECK(r)) {
        CHECK(r->engine.messages[0].n_images == 1 && !strcmp(r->engine.messages[0].images[0].media_type, "image/tiff"));
        chat_request_free(r);
    }
    r = parse("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:application/octet-stream;base64,SUkqAA=='}}]}]}");
    if (CHECK(r)) {
        CHECK(r->engine.messages[0].n_images == 1 && !strcmp(r->engine.messages[0].images[0].media_type, "image/tiff"));
        chat_request_free(r);
    }
    // Mislabelled MIME with recognized magic bytes normalizes to the magic MIME
    r = parse("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/svg+xml;base64,iVBORw0KGgo='}}]}]}");
    if (CHECK(r)) {
        CHECK(r->engine.messages[0].n_images == 1 && !strcmp(r->engine.messages[0].images[0].media_type, "image/png"));
        chat_request_free(r);
    }
    // Anthropic image block with image/x-tiff and application/octet-stream carrying TIFF BE magic
    r = msg("{'model':'m','max_tokens':10,'messages':[{'role':'user','content':["
            "{'type':'image','source':{'type':'base64','media_type':'image/x-tiff','data':'SUkqAA=='}}]}]}");
    if (CHECK(r)) {
        CHECK(r->engine.messages[0].n_images == 1 && !strcmp(r->engine.messages[0].images[0].media_type, "image/tiff"));
        chat_request_free(r);
    }
    r = msg("{'model':'m','max_tokens':10,'messages':[{'role':'user','content':["
            "{'type':'image','source':{'type':'base64','media_type':'application/octet-stream','data':'TU0AKg=='}}]}]}");
    if (CHECK(r)) {
        CHECK(r->engine.messages[0].n_images == 1 && !strcmp(r->engine.messages[0].images[0].media_type, "image/tiff"));
        chat_request_free(r);
    }
    // refusals: remote URL, bad media type, invalid base64, bad padding, non-zero pad bits, non-user image
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'http://example.com/a.png'}}]}]}", "data URLs");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'https://example.com/a.png'}}]}]}", "data URLs");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/svg+xml;base64,YWJj'}}]}]}", "media type");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:application/octet-stream;base64,YWJj'}}]}]}", "media type");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:text/plain;base64,SUkqAA=='}}]}]}", "media type");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,YWJ'}}]}]}", "base64");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,YW$j'}}]}]}", "base64");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,YWJ='}}]}]}", "padding");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,===='}}]}]}", "base64");
    BAD("{'messages':[{'role':'assistant','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,YWJj'}}]}]}", "user and tool messages");
    // OpenAI tool message with text + image_url
    r = parse("{'messages':["
              "{'role':'assistant','tool_calls':[{'id':'c1','function':{'name':'view_image','arguments':'{}'}}]},"
              "{'role':'tool','tool_call_id':'c1','content':["
              "{'type':'text','text':'Loaded: '},"
              "{'type':'image_url','image_url':{'url':'data:image/tiff;base64,SUkqAA=='}},"
              "{'type':'text','text':' done'}]}]}");
    if (CHECK(r)) {
        CHECK(r->engine.n_messages == 2);
        CHECK(!strcmp(r->engine.messages[1].role, "tool"));
        CHECK(!strcmp(r->engine.messages[1].content, "Loaded:  done"));
        CHECK(r->engine.messages[1].n_images == 1);
        CHECK(!strcmp(r->engine.messages[1].images[0].media_type, "image/tiff"));
        CHECK(r->engine.messages[1].images[0].offset == 8);
        chat_request_free(r);
    }
    // Anthropic tool_result with text + base64 image block
    r = msg("{'model':'m','max_tokens':10,'messages':["
            "{'role':'assistant','content':[{'type':'tool_use','id':'t1','name':'view_image','input':{}}]},"
            "{'role':'user','content':[{'type':'tool_result','tool_use_id':'t1','content':["
            "{'type':'text','text':'img: '},"
            "{'type':'image','source':{'type':'base64','media_type':'image/png','data':'iVBORw0KGgo='}},"
            "{'type':'text','text':'ok'}]}]}]}");
    if (CHECK(r)) {
        CHECK(r->engine.n_messages == 2);
        CHECK(!strcmp(r->engine.messages[1].role, "tool"));
        CHECK(!strcmp(r->engine.messages[1].content, "img: \n\nok"));
        CHECK(r->engine.messages[1].n_images == 1);
        CHECK(!strcmp(r->engine.messages[1].images[0].media_type, "image/png"));
        CHECK(r->engine.messages[1].images[0].offset == 5);
        chat_request_free(r);
    }
    // Anthropic tool_result rejects non-base64 image source
    r = msg("{'model':'m','max_tokens':10,'messages':["
            "{'role':'assistant','content':[{'type':'tool_use','id':'t1','name':'view_image','input':{}}]},"
            "{'role':'user','content':[{'type':'tool_result','tool_use_id':'t1','content':["
            "{'type':'image','source':{'type':'url','url':'https://example.com/a.png'}}]}]}]}");
    CHECK(!r && strstr(err, "base64"));
    r = msg("{'model':'m','max_tokens':10,'messages':[{'role':'user','content':[{'type':'image','source':{'type':'url','url':'https://example.com/a.png'}}]}]}");
    CHECK(!r && strstr(err, "base64"));
    r = msg("{'model':'m','max_tokens':10,'messages':[{'role':'user','content':[{'type':'image','source':{'type':'base64','media_type':'image/svg+xml','data':'YWJj'}}]}]}");
    CHECK(!r && strstr(err, "media type"));
    r = msg("{'model':'m','max_tokens':10,'messages':[{'role':'user','content':[{'type':'image','source':{'type':'base64','media_type':'image/bmp','data':'not!b64!'}}]}]}");
    CHECK(!r && strstr(err, "base64"));

    // Additional malformed OpenAI image_url data URL and padding edge cases
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':''}}]}]}", "non-empty");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':123}}]}]}", "url string");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png,YWJj'}}]}]}", "data:image/");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:;base64,YWJj'}}]}]}", "data:image/");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,'}}]}]}", "base64");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,YR=='}}]}]}", "non-zero");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,YWJ='}}]}]}", "non-zero");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,YW==YWJj'}}]}]}", "padding");
    BAD("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa;base64,YWJj'}}]}]}", "media type");

    // Valid declared MIME mismatched with PNG magic bytes normalizes to image/png
    r = parse("{'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,iVBORw0KGgo='}}]}]}");
    if (CHECK(r)) {
        CHECK(r->engine.messages[0].n_images == 1 && !strcmp(r->engine.messages[0].images[0].media_type, "image/png"));
        chat_request_free(r);
    }

    // Additional malformed Anthropic image source edge cases
    r = msg("{'model':'m','max_tokens':10,'messages':[{'role':'user','content':[{'type':'image'}]}]}");
    CHECK(!r && strstr(err, "source object"));
    r = msg("{'model':'m','max_tokens':10,'messages':[{'role':'user','content':[{'type':'image','source':'nope'}]}]}");
    CHECK(!r && strstr(err, "source object"));
    r = msg("{'model':'m','max_tokens':10,'messages':[{'role':'user','content':[{'type':'image','source':{'type':'base64','media_type':'image/png','data':''}}]}]}");
    CHECK(!r && strstr(err, "non-empty"));
    r = msg("{'model':'m','max_tokens':10,'messages':[{'role':'user','content':[{'type':'image','source':{'type':'base64','data':'YWJj'}}]}]}");
    CHECK(!r && strstr(err, "media type"));
    r = msg("{'model':'m','max_tokens':10,'messages':[{'role':'user','content':[{'type':'image','source':{'type':'base64','media_type':'image/png','data':'YR=='}}]}]}");
    CHECK(!r && strstr(err, "non-zero"));
    r = msg("{'model':'m','max_tokens':10,'messages':[{'role':'user','content':[{'type':'image','source':{'type':'base64','media_type':'image/foo','data':'YWJj'}}]}]}");
    CHECK(!r && strstr(err, "media type"));
    r = msg("{'model':'m','max_tokens':10,'messages':[{'role':'user','content':[{'type':'image','source':{'type':'base64','media_type':'image/jpeg','data':'iVBORw0KGgo='}}]}]}");
    if (CHECK(r)) {
        CHECK(r->engine.messages[0].n_images == 1 && !strcmp(r->engine.messages[0].images[0].media_type, "image/png"));
        chat_request_free(r);
    }
}

int main(void) {
    test_minimal();
    test_all_fields();
    test_choices();
    test_tool_history();
    test_tool_choice();
    test_similar_names();
    test_messages();
    test_message_tools();
    test_dropped_tools();
    test_model_names();
    test_unknown_selector();
    test_counting();
    test_refused();
    test_images();
    test_large();
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
