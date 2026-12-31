// Unit tests of the agent: the event-stream reader with split input, the address rule, URLs, the settings file and the
// request body. Usage: test_agent <the models directory> <a scratch file>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <errno.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "compact.h"
#include "complete.h"
#include "endpoint.h"
#include "history.h"
#include "paths.h"
#include "prompt.h"
#include "session.h"
#include "request.h"
#include "sse.h"
#include "toolrun.h"
#include "yyjson.h"

static int checks, failures;

static int check(int ok, const char *what, int line) {
    checks++;
    if (!ok) {
        failures++;
        printf("FAIL line %d: %s\n", line, what);
    }
    return ok;
}
#define CHECK(x) check(!!(x), #x, __LINE__)

typedef struct {
    char got[4096];
    int n, stop_after;
} events;

static int collect(void *user, const char *event, const char *data, size_t len) {
    events *e = user;
    size_t at = strlen(e->got);
    snprintf(e->got + at, sizeof e->got - at, "[%s|%s]", event, data);
    if (len != strlen(data)) snprintf(e->got + at, sizeof e->got - at, "[bad length]");
    return ++e->n == e->stop_after ? 7 : 0;
}

static void test_sse(void) {
    static const char stream[] = ": hello\r\ndata: one\r\n\r\nevent: ping\ndata:two\ndata:  three\nid: 4\n\n"
                                 "\n: only a comment\n\ndata\n\ndata: cr\r\revent: gone\n\ndata: {\"a\":\"\xc3\xa9\"}\n\ndata: unfinished\n";
    static const char want[] = "[|one][ping|two\n three][|][|cr][|{\"a\":\"\xc3\xa9\"}]";
    const size_t n = sizeof stream - 1;
    // whole, then cut in two at every place, then byte by byte
    for (size_t cut = 0; cut <= n + 1; cut++) {
        sse s;
        sse_init(&s);
        events e = {0};
        int rc = 0;
        if (cut <= n) {
            rc = sse_feed(&s, stream, cut, collect, &e);
            if (!rc) rc = sse_feed(&s, stream + cut, n - cut, collect, &e);
        } else {
            for (size_t i = 0; i < n && !rc; i++) rc = sse_feed(&s, stream + i, 1, collect, &e);
        }
        int ok = !rc && !strcmp(e.got, want);
        if (!check(ok, "events of a split stream", __LINE__)) {
            printf("  cut at %zu: %s\n", cut, e.got);
            sse_free(&s);
            break;
        }
        sse_free(&s);
    }
    sse s;
    sse_init(&s);
    events e = {.stop_after = 1};
    CHECK(sse_feed(&s, "data: a\n\ndata: b\n\n", 18, collect, &e) == 7 && e.n == 1);
    sse_free(&s);

    // a line without an end does not grow without limit
    sse_init(&s);
    char *big = malloc(1 << 20);
    memset(big, 'x', 1 << 20);
    int rc = 0, rounds = 0;
    while (!rc && rounds < 20) rc = sse_feed(&s, big, 1 << 20, collect, &e), rounds++;
    CHECK(rc == -1 && rounds <= 9);
    sse_free(&s);
    // nor does one event of many lines
    sse_init(&s);
    memcpy(big, "data: ", 6);
    big[(1 << 20) - 1] = '\n';
    for (rc = 0, rounds = 0; !rc && rounds < 20; rounds++) rc = sse_feed(&s, big, 1 << 20, collect, &e);
    CHECK(rc == -1 && rounds <= 9);
    sse_free(&s);
    free(big);
}

static void test_addresses(void) {
    static const struct {
        const char *text;
        addr_class want;
    } cases[] = {
        {"127.0.0.1", ADDR_LOOPBACK},     {"127.9.9.9", ADDR_LOOPBACK},   {"::1", ADDR_LOOPBACK},
        {"10.0.0.1", ADDR_LAN},           {"10.255.255.255", ADDR_LAN},   {"11.0.0.1", ADDR_REMOTE},
        {"172.16.0.1", ADDR_LAN},         {"172.31.255.255", ADDR_LAN},   {"172.15.255.255", ADDR_REMOTE},
        {"172.32.0.1", ADDR_REMOTE},      {"192.168.1.20", ADDR_LAN},     {"192.169.0.1", ADDR_REMOTE},
        {"169.254.3.4", ADDR_LAN},        {"100.64.0.1", ADDR_LAN},       {"100.127.255.255", ADDR_LAN},
        {"100.63.255.255", ADDR_REMOTE},  {"100.128.0.0", ADDR_REMOTE},   {"::ffff:100.100.1.1", ADDR_LAN},    {"8.8.8.8", ADDR_REMOTE},
        {"0.0.0.0", ADDR_REMOTE},         {"192.0.2.1", ADDR_REMOTE},     {"224.0.0.1", ADDR_REMOTE},
        {"fd12:3456::1", ADDR_LAN},       {"fc00::1", ADDR_LAN},          {"fe80::1", ADDR_LAN},
        {"fec0::1", ADDR_REMOTE},         {"2001:db8::1", ADDR_REMOTE},   {"::", ADDR_REMOTE},
        {"::ffff:127.0.0.1", ADDR_LOOPBACK}, {"::ffff:192.168.0.1", ADDR_LAN}, {"::ffff:8.8.8.8", ADDR_REMOTE},
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        struct sockaddr_in a4 = {.sin_family = AF_INET};
        struct sockaddr_in6 a6 = {.sin6_family = AF_INET6};
        const struct sockaddr *a = (const struct sockaddr *)&a4;
        if (inet_pton(AF_INET, cases[i].text, &a4.sin_addr) != 1) {
            CHECK(inet_pton(AF_INET6, cases[i].text, &a6.sin6_addr) == 1);
            a = (const struct sockaddr *)&a6;
        }
        check(addr_classify(a) == cases[i].want, cases[i].text, __LINE__);
    }
}

static void test_urls(void) {
    endpoint ep;
    char err[256];
    setenv("XDG_RUNTIME_DIR", "/run/user/7", 1);
    CHECK(!endpoint_parse(&ep, NULL, err, sizeof err) && ep.is_unix && !ep.remote &&
          !strcmp(ep.path, "/run/user/7/sluice/server.sock"));
    unsetenv("XDG_RUNTIME_DIR");
    CHECK(endpoint_parse(&ep, NULL, err, sizeof err) && strstr(err, "XDG_RUNTIME_DIR"));
    CHECK(!endpoint_parse(&ep, "unix:/a/b.sock", err, sizeof err) && ep.is_unix && !strcmp(ep.path, "/a/b.sock"));
    CHECK(!endpoint_parse(&ep, "http://127.0.0.1:81", err, sizeof err) && !ep.is_unix && ep.port == 81 && !ep.remote &&
          ep.n_addr == 1 && !strcmp(ep.host, "127.0.0.1"));
    CHECK(!endpoint_parse(&ep, "http://192.168.1.2/v1/", err, sizeof err) && ep.port == 8080 && !ep.remote);
    CHECK(!endpoint_parse(&ep, "http://[::1]:9/v1", err, sizeof err) && ep.port == 9 && !strcmp(ep.host, "::1") && !ep.remote);
    CHECK(!endpoint_parse(&ep, "http://localhost", err, sizeof err) && !ep.remote && ep.n_addr >= 1);
    CHECK(!endpoint_parse(&ep, "http://192.0.2.1:8", err, sizeof err) && ep.remote);
    static const char *const bad[] = {"https://127.0.0.1", "127.0.0.1:80", "http://", "http://h:0", "http://h:65536",
                                      "http://h:8x", "http://127.0.0.1/other", "http://user@127.0.0.1", "unix:", "unix:rel",
                                      "http://[::1", "http://127.0.0.1:80?x=1"};
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++)
        check(endpoint_parse(&ep, bad[i], err, sizeof err) == -1 && *err, bad[i], __LINE__);
}

static yyjson_val *field(yyjson_doc *d, const char *name) { return yyjson_obj_get(yyjson_doc_get_root(d), name); }

static void test_request(const char *models, const char *scratch) {
    settings st;
    char err[512], path[1024];
    snprintf(path, sizeof path, "%s/stand-in.profile", models);
    if (!CHECK(!agent_settings_load(path, &st, err, sizeof err))) {
        printf("  %s\n", err);
        return;
    }
    char *body = agent_request_json(&st, "sluice", "hi \"there\"\n\xc3\xa9", 9);
    yyjson_doc *d = body ? yyjson_read(body, strlen(body), 0) : NULL;
    if (CHECK(d)) {
        yyjson_val *m = yyjson_arr_get(field(d, "messages"), 0);
        CHECK(yyjson_equals_str(field(d, "model"), "sluice") && yyjson_get_bool(field(d, "stream")));
        CHECK(yyjson_equals_str(yyjson_obj_get(m, "role"), "user") &&
              yyjson_equals_str(yyjson_obj_get(m, "content"), "hi \"there\"\n\xc3\xa9"));
        CHECK(yyjson_get_int(field(d, "max_tokens")) == 9);
        CHECK(yyjson_get_num(field(d, "temperature")) == 0.5 && yyjson_get_int(field(d, "top_k")) == 20);
        CHECK(yyjson_get_bool(field(d, "enable_thinking")) && yyjson_equals_str(field(d, "reasoning_effort"), "low"));
        CHECK(!field(d, "top_p") && !field(d, "min_p"));  // not in the file: the server's own
    }
    yyjson_doc_free(d);
    free(body);
    settings_free(&st);

    // the Qwen4 file says what the engine's own profile for Qwen4 says (profiles/qwen4exp.profile, from the model card), and no more
    snprintf(path, sizeof path, "%s/qwen4.profile", models);
    CHECK(!agent_settings_load(path, &st, err, sizeof err));
    body = agent_request_json(&st, "sluice", "x", 0);
    yyjson_doc *q4 = body ? yyjson_read(body, strlen(body), 0) : NULL;
    if (CHECK(q4)) {
        CHECK(yyjson_get_num(field(q4, "temperature")) == 1.0 && yyjson_get_num(field(q4, "top_p")) == 0.95 && yyjson_get_int(field(q4, "top_k")) == 20);
        CHECK(yyjson_get_bool(field(q4, "enable_thinking")) && yyjson_equals_str(field(q4, "reasoning_effort"), "high"));
        CHECK(!field(q4, "min_p") && !field(q4, "presence_penalty") && !field(q4, "max_tokens"));  // not set there: the server's own
    }
    yyjson_doc_free(q4);
    free(body);
    settings_free(&st);

    FILE *f = fopen(scratch, "w");
    CHECK(f && fputs("think = off\neffort = high\n", f) >= 0 && !fclose(f));
    CHECK(!agent_settings_load(scratch, &st, err, sizeof err));
    body = agent_request_json(&st, "m", "x", 0);
    CHECK(body && strstr(body, "\"enable_thinking\":false") && !strstr(body, "reasoning_effort"));
    CHECK(!agent_request_json(&st, "m", "\xff", 0));
    free(body);
    settings_free(&st);
    f = fopen(scratch, "w");
    CHECK(f && fputs("temp = 1\nnonsense = 2\n", f) >= 0 && !fclose(f));
    CHECK(agent_settings_load(scratch, &st, err, sizeof err) && strstr(err, ":2:") && strstr(err, "nonsense"));
    CHECK(agent_settings_load("/nonexistent/x", &st, err, sizeof err) && strstr(err, "/nonexistent/x"));
}

static void put_file(const char *path, const char *text) {
    FILE *f = fopen(path, "w");
    CHECK(f && fputs(text, f) >= 0 && !fclose(f));
}

static char *parsed(const char *text, char *err) {
    char *out = NULL;
    *err = 0;
    return agent_prompt_parse(text, strlen(text), "p.prompt", &out, err, 300) ? NULL : out;
}

// what a malformed prompt file says, and that it is refused
static void bad_prompt(const char *text, const char *why, int line) {
    char err[300];
    char *out = parsed(text, err);
    check(!out && !strncmp(err, "p.prompt", 8) && strstr(err, why), why, line);
    free(out);
}

static void test_prompt(const char *models, const char *scratch) {
    char err[300], *out;
    // the format: comments, then one [system] section; its lines are the prompt, without the blank lines around them
    out = parsed("# a comment\n\n   \n[system]\n\nFirst line.\n  indented # not a comment\n\nlast line\n\n\n", err);
    CHECK(out && !strcmp(out, "First line.\n  indented # not a comment\n\nlast line"));
    free(out);
    out = parsed("[system]\nx", err);
    CHECK(out && !strcmp(out, "x"));
    free(out);
    out = parsed("[system]\ntab\there \xc3\xa9\n", err);
    CHECK(out && !strcmp(out, "tab\there \xc3\xa9"));
    free(out);
    bad_prompt("", "no [system] section", __LINE__);
    bad_prompt("# only a comment\n", "no [system] section", __LINE__);
    bad_prompt("[persona]\nP\n", "no [system] section", __LINE__);  // the old call wants the safety rules
    bad_prompt("[system]\n\n\n", "empty", __LINE__);
    bad_prompt("[system]\nA\n[system]\nB\n", "line 3", __LINE__);
    bad_prompt("[system]\nA\n[other]\nB\n", "[other]", __LINE__);
    bad_prompt("[other]\nB\n", "[other]", __LINE__);
    bad_prompt("system = hello\n[system]\nA\n", "line 1", __LINE__);
    bad_prompt("[system]\nA\x1b[2J\n", "control character", __LINE__);
    bad_prompt("[system]\nA\r\nB\n", "control character", __LINE__);
    bad_prompt("[system]\nA \xff B\n", "UTF-8", __LINE__);
    bad_prompt("[system]\nA \xe2\x80\xae B\n", "control character", __LINE__);  // the bidirectional override, as for commands
    char *big = malloc(20000);
    if (CHECK(big)) {
        strcpy(big, "[system]\n");
        memset(big + 9, 'a', 16385);
        big[9 + 16385] = 0;
        bad_prompt(big, "16384", __LINE__);
        memset(big + 9, 'a', 16384);
        big[9 + 16384] = 0;
        out = parsed(big, err);
        CHECK(out && strlen(out) == 16384);
        free(out);
    }
    free(big);

    // the built-in copy is the shipped file
    char path[1100], dir[1000];
    snprintf(path, sizeof path, "%s/default.prompt", models);
    FILE *f = fopen(path, "rb");
    char text[20000];
    size_t n = f ? fread(text, 1, sizeof text - 1, f) : 0;
    if (f) fclose(f);
    text[n] = 0;
    out = CHECK(n) ? parsed(text, err) : NULL;
    if (CHECK(out)) {
        CHECK(!strcmp(agent_prompt_builtin(), out));
        CHECK(strstr(out, "Read-Only Allowlist") && strstr(out, "does not forbid") && strstr(out, "sudo") &&
              strstr(out, "approval") && strstr(out, "discarded") && strstr(out, "ask") && strstr(out, "lists for reading"));
        CHECK(strstr(out, "read_file") && strstr(out, "search") && strstr(out, "view_image") && strstr(out, "edit_file") && strstr(out, "run_command"));
        CHECK(!strstr(out, "Gideon") && strlen(out) < 3000);
    }

    // the lookup: SLUICE_AGENT_PROMPT_DIR is the only folder when it is set
    snprintf(dir, sizeof dir, "%s.d", scratch);
    mkdir(dir, 0700);
    snprintf(path, sizeof path, "%s/outside.prompt", dir);  // one folder above the one that is looked in
    put_file(path, "[system]\nOutside.\n");
    strcat(dir, "/in");
    mkdir(dir, 0700);
    static const char *const leftovers[] = {"m1.prompt", "m3.prompt", "named.prompt", "default.prompt", ".hidden.prompt"};
    for (size_t i = 0; i < sizeof leftovers / sizeof *leftovers; i++) {  // of an earlier run
        snprintf(path, sizeof path, "%s/%s", dir, leftovers[i]);
        unlink(path);
    }
    setenv("SLUICE_AGENT_PROMPT_DIR", dir, 1);
    char note[300] = "x";
    free(out);
    out = NULL;
    CHECK(!agent_prompt_load("m1", NULL, &out, note, sizeof note, err, sizeof err) && out && !strcmp(out, agent_prompt_builtin()));
    CHECK(strstr(note, "m1") && strstr(note, "built-in") && !strchr(note, '\n'));  // nothing found: the built-in one, said once
    free(out);
    snprintf(path, sizeof path, "%s/default.prompt", dir);
    put_file(path, "[system]\nFrom the folder's default.\n");
    *note = 'x';
    CHECK(!agent_prompt_load("m1", NULL, &out, note, sizeof note, err, sizeof err) && !strcmp(out, "From the folder's default.") &&
          !*note);
    free(out);
    snprintf(path, sizeof path, "%s/m1.prompt", dir);
    put_file(path, "# for m1\n[system]\nFor m1.\n");
    CHECK(!agent_prompt_load("m1", NULL, &out, note, sizeof note, err, sizeof err) && !strcmp(out, "For m1.") && !*note);
    free(out);
    CHECK(!agent_prompt_load("m2", NULL, &out, note, sizeof note, err, sizeof err) && !strcmp(out, "From the folder's default."));
    free(out);
    // a name that is no file name finds no file of its own
    snprintf(path, sizeof path, "%s/.hidden.prompt", dir);
    put_file(path, "[system]\nNo.\n");
    CHECK(!agent_prompt_load(".hidden", NULL, &out, note, sizeof note, err, sizeof err) && strcmp(out, "No."));
    free(out);
    CHECK(!agent_prompt_load("../outside", NULL, &out, note, sizeof note, err, sizeof err) && strcmp(out, "Outside."));
    free(out);
    snprintf(path, sizeof path, "%s/a", dir);
    mkdir(path, 0700);
    CHECK(!agent_prompt_load("a/../../outside", NULL, &out, note, sizeof note, err, sizeof err) && strcmp(out, "Outside."));
    free(out);
    CHECK(!agent_prompt_load("", NULL, &out, note, sizeof note, err, sizeof err) && out);
    free(out);
    // a file over 64 KiB is refused whatever it holds
    char *huge = malloc(70000);
    if (CHECK(huge)) {
        strcpy(huge, "[system]\n");
        memset(huge + 9, 'a', 69990);
        huge[9 + 69990] = 0;
        snprintf(path, sizeof path, "%s/huge.prompt", dir);
        put_file(path, huge);
        CHECK(agent_prompt_load("huge", NULL, &out, note, sizeof note, err, sizeof err) == -1 && strstr(err, "65536"));
        unlink(path);
    }
    free(huge);
    // a file that is there and malformed is refused, not skipped
    snprintf(path, sizeof path, "%s/m3.prompt", dir);
    put_file(path, "[system]\n");
    CHECK(agent_prompt_load("m3", NULL, &out, note, sizeof note, err, sizeof err) == -1 && strstr(err, "m3.prompt") &&
          strstr(err, "empty"));
    // the file the user names
    snprintf(path, sizeof path, "%s/named.prompt", dir);
    put_file(path, "[system]\nNamed.\n");
    CHECK(!agent_prompt_load("m1", path, &out, note, sizeof note, err, sizeof err) && !strcmp(out, "Named.") && !*note);
    free(out);
    snprintf(path, sizeof path, "%s/nothing.prompt", dir);
    CHECK(agent_prompt_load("m1", path, &out, note, sizeof note, err, sizeof err) == -1 && strstr(err, "nothing.prompt"));
    CHECK(agent_prompt_load("m1", dir, &out, note, sizeof note, err, sizeof err) == -1);  // a folder
    unsetenv("SLUICE_AGENT_PROMPT_DIR");

    // the request: the prompt is the first message, once, and the conversation follows
    settings st = {0};
    chat_message talk[2] = {{.role = "user", .content = "hi"}, {.role = "assistant", .content = "hello"}};
    char *body = agent_chat_json(&st, "m", "Be brief.", talk, 2, NULL, 0);
    yyjson_doc *d = body ? yyjson_read(body, strlen(body), 0) : NULL;
    if (CHECK(d)) {
        yyjson_val *messages = field(d, "messages");
        CHECK(yyjson_arr_size(messages) == 3);
        yyjson_val *first = yyjson_arr_get(messages, 0);
        CHECK(yyjson_equals_str(yyjson_obj_get(first, "role"), "system") &&
              yyjson_equals_str(yyjson_obj_get(first, "content"), "Be brief."));
        CHECK(yyjson_equals_str(yyjson_obj_get(yyjson_arr_get(messages, 1), "role"), "user") &&
              yyjson_equals_str(yyjson_obj_get(yyjson_arr_get(messages, 2), "role"), "assistant"));
    }
    yyjson_doc_free(d);
    free(body);
    body = agent_chat_json(&st, "m", NULL, talk, 2, NULL, 0);
    CHECK(body && !strstr(body, "\"system\""));  // none: nothing is sent
    free(body);
    body = agent_chat_json(&st, "m", "\xff", talk, 2, NULL, 0);
    CHECK(!body);  // text that is not UTF-8 is never sent
}

static void rm_rf(const char *path) {
    char cmd[1500];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", path);
    CHECK(system(cmd) == 0);
}

static int mode_of(const char *path) {
    struct stat st;
    return stat(path, &st) ? -1 : (int)(st.st_mode & 0777);
}

static char order[400], seen_text[2000];

static void session_event_to_text(void *user, yyjson_val *e) {
    (void)user;
    strcat(order, yyjson_get_str(yyjson_obj_get(e, "t")));
    strcat(order, ",");
    if (yyjson_equals_str(yyjson_obj_get(e, "t"), "msg") && yyjson_equals_str(yyjson_obj_get(e, "role"), "assistant")) {
        yyjson_val *call = yyjson_arr_get(yyjson_obj_get(e, "tool_calls"), 0);
        snprintf(seen_text, sizeof seen_text, "%s|%s|%s|%s|%s", yyjson_get_str(yyjson_obj_get(e, "content")),
                 yyjson_get_str(yyjson_obj_get(e, "reasoning")), yyjson_get_str(yyjson_obj_get(call, "id")),
                 yyjson_get_str(yyjson_obj_get(call, "name")), yyjson_get_str(yyjson_obj_get(call, "arguments")));
    }
}

static void test_session(const char *scratch) {
    char state[1100], proj[1100], err[400], dir[1300], path[1500];
    snprintf(state, sizeof state, "%s.state", scratch);
    snprintf(proj, sizeof proj, "%s.proj", scratch);
    rm_rf(state);
    rm_rf(proj);
    CHECK(!mkdir(state, 0755) && !mkdir(proj, 0755));
    setenv("XDG_STATE_HOME", state, 1);

    session *s = session_new(proj, "m1", "/x/default.prompt", err, sizeof err);
    if (!CHECK(s)) {
        printf("  %s\n", err);
        return;
    }
    char id[SESSION_ID_MAX];
    snprintf(id, sizeof id, "%s", session_id(s));
    snprintf(dir, sizeof dir, "%s/sluice/agent/sessions", state);
    snprintf(path, sizeof path, "%s/%s.jsonl", dir, id);
    CHECK(mode_of(dir) == 0700 && mode_of(path) == 0600);
    char parent[1300];
    snprintf(parent, sizeof parent, "%s/sluice/agent", state);
    CHECK(mode_of(parent) == 0700);
    chat_message user = {.role = "user", .content = "first prompt\nsecond line"};
    chat_call call = {.id = "c1", .name = "read_file", .arguments = "{\"path\":\"a\"}"};
    chat_message assistant = {.role = "assistant", .content = "ok", .reasoning = "think", .calls = &call, .n_calls = 1};
    chat_message tool = {.role = "tool", .content = "result", .tool_call_id = "c1"};
    CHECK(!session_log_message(s, &user) && !session_log_message(s, &assistant) && !session_log_message(s, &tool));
    CHECK(!session_log(s, "{\"t\":\"pop\"}"));
    session_close(s);

    *order = 0;
    CHECK(session_replay(id, proj, session_event_to_text, NULL, err, sizeof err) == 5 && !strcmp(order, "start,msg,msg,msg,pop,"));
    CHECK(!strcmp(seen_text, "ok|think|c1|read_file|{\"path\":\"a\"}"));
    session_info *v = NULL;
    size_t n = 0;
    CHECK(!session_list(proj, &v, &n) && n == 1 && !strcmp(v[0].id, id) && !strcmp(v[0].first, "first prompt") && v[0].turns == 1 &&
          !strcmp(v[0].model, "m1") && v[0].when > 1000000000);
    session_list_free(v, n);
    char latest[SESSION_ID_MAX];
    CHECK(!session_latest(proj, latest, sizeof latest, err, sizeof err) && !strcmp(latest, id));

    // another project's session is not this project's
    CHECK(session_replay(id, "/elsewhere", session_event_to_text, NULL, err, sizeof err) == -1 && strstr(err, "another project"));
    CHECK(!session_reopen(id, "/elsewhere", err, sizeof err) && strstr(err, "another project"));
    CHECK(!session_list("/elsewhere", &v, &n) && n == 0);
    session_list_free(v, n);
    CHECK(session_latest("/elsewhere", latest, sizeof latest, err, sizeof err) == -1 && strstr(err, "no session"));
    // names that are no session
    CHECK(session_replay("nope", proj, session_event_to_text, NULL, err, sizeof err) == -1 && strstr(err, "nope"));
    CHECK(session_replay("../x", proj, session_event_to_text, NULL, err, sizeof err) == -1);
    CHECK(!session_reopen("a/b", proj, err, sizeof err));

    // a crash cuts the last line: it is skipped, and what is added later is not glued to it
    FILE *f = fopen(path, "a");
    CHECK(f && fputs("{\"t\":\"msg\",\"role\":\"us", f) >= 0 && !fclose(f));
    *order = 0;
    CHECK(session_replay(id, proj, session_event_to_text, NULL, err, sizeof err) == 5 && session_replay_skipped() == 1);
    // a file and folders that were made loose are made private again when the session is taken up
    CHECK(!chmod(path, 0644) && !chmod(dir, 0755) && !chmod(parent, 0755));
    s = session_reopen(id, proj, err, sizeof err);
    if (CHECK(s)) {
        CHECK(!strcmp(session_id(s), id) && !session_log(s, "{\"t\":\"pop\"}"));
        session_close(s);
        CHECK(mode_of(path) == 0600 && mode_of(dir) == 0700);
    }
    CHECK(mode_of(parent) == 0700);  // the folder above the sessions is ours too
    *order = 0;
    CHECK(session_replay(id, proj, session_event_to_text, NULL, err, sizeof err) == 6 && !strcmp(order, "start,msg,msg,msg,pop,pop,"));

    // a second project has its own list
    char proj2[1200];
    snprintf(proj2, sizeof proj2, "%s2", proj);
    CHECK(!mkdir(proj2, 0755));
    s = session_new(proj2, "m2", "built-in", err, sizeof err);
    CHECK(s);
    session_close(s);
    CHECK(!session_list(proj, &v, &n) && n == 1);
    session_list_free(v, n);

    // an id is a name, not a path: it cannot reach a file outside the folder of the sessions
    snprintf(path, sizeof path, "%s/a", dir);
    CHECK(!mkdir(path, 0755));
    snprintf(path, sizeof path, "%s/../outside.jsonl", dir);
    f = fopen(path, "w");
    CHECK(f && fprintf(f, "{\"t\":\"start\",\"v\":1,\"time\":1,\"project\":\"%s\"}\n", proj) > 0 && !fclose(f));
    CHECK(session_replay("a/../../outside", proj, session_event_to_text, NULL, err, sizeof err) == -1);
    CHECK(!session_reopen("a/../../outside", proj, err, sizeof err));

    // the notes of the program are no prompts; the list is the oldest first; the latest is the newest
    char proj3[1300];
    snprintf(proj3, sizeof proj3, "%s3", proj);
    CHECK(!mkdir(proj3, 0755));
    for (int i = 0; i < 2; i++) {
        snprintf(path, sizeof path, "%s/%s-000000-0001.jsonl", dir, i ? "20200101" : "20190101");
        f = fopen(path, "w");
        CHECK(f && fprintf(f, "{\"t\":\"start\",\"v\":1,\"time\":1,\"project\":\"%s\"}\n{\"t\":\"msg\",\"role\":\"user\",\"content\":\"old\"}\n", proj3) > 0 && !fclose(f));
    }
    s = session_new(proj3, "m3", "built-in", err, sizeof err);
    if (CHECK(s)) {
        chat_message note = {.role = "user", .content = "[sluice-agent] The user undid a change: x."};
        chat_message real = {.role = "user", .content = "real prompt"};
        CHECK(!session_log_message(s, &note) && !session_log_message(s, &real) && !session_log_message(s, &note));
        snprintf(latest, sizeof latest, "%s", session_id(s));
        session_close(s);
        CHECK(!session_list(proj3, &v, &n) && n == 3 && !strcmp(v[0].id, "20190101-000000-0001") && !strcmp(v[1].id, "20200101-000000-0001") &&
              !strcmp(v[2].id, latest) && v[2].turns == 1 && !strcmp(v[2].first, "real prompt"));
        session_list_free(v, n);
        char got[SESSION_ID_MAX];
        CHECK(!session_latest(proj3, got, sizeof got, err, sizeof err) && !strcmp(got, latest));
    }
    rm_rf(proj3);

    // the state folder is not inside the project
    char inside[1300];
    snprintf(inside, sizeof inside, "%s/state", proj);
    CHECK(!mkdir(inside, 0755));
    setenv("XDG_STATE_HOME", inside, 1);
    s = session_new(proj, "m1", "built-in", err, sizeof err);
    CHECK(!s && strstr(err, "inside the project"));
    snprintf(path, sizeof path, "%s/sluice", inside);
    CHECK(access(path, F_OK) != 0);
    // a link does not hide the project: the state folder is judged by where it leads
    char real_in[1300], link[1300];
    snprintf(real_in, sizeof real_in, "%s/real", proj);
    snprintf(link, sizeof link, "%s.link", scratch);
    unlink(link);
    CHECK(!mkdir(real_in, 0755) && !symlink(real_in, link));
    setenv("XDG_STATE_HOME", link, 1);
    s = session_new(proj, "m1", "built-in", err, sizeof err);
    CHECK(!s && strstr(err, "inside the project"));
    snprintf(path, sizeof path, "%s/sluice", real_in);
    CHECK(access(path, F_OK) != 0);
    unlink(link);
    // ... also when only the folder of the sessions, or of the history, is a link into the project
    char state4[1300], agent4[1400];
    snprintf(state4, sizeof state4, "%s.state4", scratch);
    rm_rf(state4);
    snprintf(agent4, sizeof agent4, "%s/sluice", state4);
    CHECK(!mkdir(state4, 0755) && !mkdir(agent4, 0700));
    strcat(agent4, "/agent");
    CHECK(!mkdir(agent4, 0700));
    snprintf(path, sizeof path, "%s/sessions", agent4);
    CHECK(!symlink(real_in, path));
    snprintf(path, sizeof path, "%s/history", agent4);
    CHECK(!symlink(real_in, path));
    setenv("XDG_STATE_HOME", state4, 1);
    s = session_new(proj, "m1", "built-in", err, sizeof err);
    CHECK(!s && strstr(err, "inside the project"));
    input_history ih;
    history_open(&ih, proj);
    CHECK(*ih.path && history_add(&ih, "a secret typed") == -1);
    history_free(&ih);
    DIR *held = opendir(real_in);
    int entries = 0;
    for (struct dirent *de; held && (de = readdir(held));) entries += strcmp(de->d_name, ".") && strcmp(de->d_name, "..");
    if (held) closedir(held);
    CHECK(held && entries == 0);  // nothing was written in the project
    rm_rf(state4);
    // the project inside the state folder is refused too: sessions beside it would be as near as inside it
    char state5[1300], pin[1500], pin2[1500];
    snprintf(state5, sizeof state5, "%s.state5", scratch);
    rm_rf(state5);
    snprintf(pin, sizeof pin, "%s/sluice", state5);
    CHECK(!mkdir(state5, 0755) && !mkdir(pin, 0700));
    strcat(pin, "/agent");
    CHECK(!mkdir(pin, 0700));
    snprintf(pin2, sizeof pin2, "%s/history", pin);
    CHECK(!mkdir(pin2, 0700));
    strcat(pin2, "/proj");
    CHECK(!mkdir(pin2, 0755));
    strcat(pin, "/sessions");
    CHECK(!mkdir(pin, 0700));
    strcat(pin, "/proj");
    CHECK(!mkdir(pin, 0755));
    setenv("XDG_STATE_HOME", state5, 1);
    s = session_new(pin, "m1", "built-in", err, sizeof err);
    CHECK(!s && strstr(err, "project is inside the state folder"));
    history_open(&ih, pin2);
    CHECK(*ih.path && history_add(&ih, "typed") == -1);
    history_free(&ih);
    rm_rf(state5);
    // the state folder falls back to HOME
    unsetenv("XDG_STATE_HOME");
    char home[1300], was[1300];
    snprintf(home, sizeof home, "%s.home", scratch);
    rm_rf(home);
    CHECK(!mkdir(home, 0755));
    snprintf(was, sizeof was, "%s", getenv("HOME") ? getenv("HOME") : "");
    setenv("HOME", home, 1);
    char got[1300];
    CHECK(!agent_state_dir(got, sizeof got, err, sizeof err));
    snprintf(path, sizeof path, "%s/.local/state/sluice/agent", home);
    CHECK(!strcmp(got, path));
    setenv("HOME", was, 1);
    setenv("XDG_STATE_HOME", state, 1);
    rm_rf(home);
    rm_rf(proj);
    rm_rf(proj2);
}

static void test_history(const char *scratch) {
    char state[1100], dir[4300];
    snprintf(state, sizeof state, "%s.hstate", scratch);
    rm_rf(state);
    CHECK(!mkdir(state, 0755));
    setenv("XDG_STATE_HOME", state, 1);
    char pp[1200], qq[1200];
    snprintf(pp, sizeof pp, "%s.hp", scratch);
    snprintf(qq, sizeof qq, "%s.hq", scratch);
    rm_rf(pp);
    rm_rf(qq);
    CHECK(!mkdir(pp, 0755) && !mkdir(qq, 0755));
    input_history h;
    history_open(&h, pp);
    CHECK(h.n == 0);
    if (!CHECK(*h.path)) return;  // no place for the file: nothing more to look at
    CHECK(!history_add(&h, "one") && !history_add(&h, "two\nlines \"quoted\"\t\xc3\xa9") && !history_add(&h, "three") && h.n == 3);
    CHECK(mode_of(h.path) == 0600);
    snprintf(dir, sizeof dir, "%s", h.path);
    *strrchr(dir, '/') = 0;
    CHECK(mode_of(dir) == 0700);
    CHECK(!history_add(&h, "one") && h.n == 3 && !strcmp(h.v[2], "one") && !strcmp(h.v[0], "two\nlines \"quoted\"\t\xc3\xa9"));
    CHECK(!history_add(&h, "") && !history_add(&h, " \n\t") && h.n == 3);
    history_free(&h);
    history_open(&h, pp);
    CHECK(h.n == 3 && !strcmp(h.v[0], "two\nlines \"quoted\"\t\xc3\xa9") && !strcmp(h.v[1], "three") && !strcmp(h.v[2], "one"));
    // the file is made 0600 whatever it was
    CHECK(!chmod(h.path, 0644) && !history_add(&h, "four") && mode_of(h.path) == 0600);
    // at most 500: the oldest go
    for (int i = 0; i < 600; i++) {
        char t[20];
        snprintf(t, sizeof t, "n%d", i);
        CHECK(!history_add(&h, t) || i < 0);
    }
    CHECK(h.n == HISTORY_MAX && !strcmp(h.v[HISTORY_MAX - 1], "n599") && !strcmp(h.v[0], "n100"));
    history_free(&h);
    history_open(&h, pp);
    CHECK(h.n == HISTORY_MAX && !strcmp(h.v[0], "n100"));
    // lines that are no input are skipped
    FILE *f = fopen(h.path, "a");
    CHECK(f && fputs("not json\n42\n{\"a\":1}\n\"cut", f) >= 0 && !fclose(f));
    history_free(&h);
    history_open(&h, pp);
    CHECK(h.n == HISTORY_MAX);
    CHECK(!history_add(&h, "after the damage"));
    history_free(&h);
    history_open(&h, pp);
    CHECK(h.n == HISTORY_MAX && !strcmp(h.v[HISTORY_MAX - 1], "after the damage"));
    // an input that is too long is walked, not kept
    char *big = malloc(HISTORY_ENTRY_MAX + 2);
    if (CHECK(big)) {
        memset(big, 'x', HISTORY_ENTRY_MAX + 1);
        big[HISTORY_ENTRY_MAX + 1] = 0;
        CHECK(!history_add(&h, big) && !strcmp(h.v[h.n - 1], big));
        history_free(&h);
        history_open(&h, pp);
        CHECK(!strcmp(h.v[h.n - 1], "after the damage"));
    }
    free(big);
    history_free(&h);
    // another project has its own
    history_open(&h, qq);
    CHECK(h.n == 0);
    // a long input that is added to a list that is not full is walked, and not kept either
    char *big2 = malloc(HISTORY_ENTRY_MAX + 2);
    if (CHECK(big2)) {
        memset(big2, 'y', HISTORY_ENTRY_MAX + 1);
        big2[HISTORY_ENTRY_MAX + 1] = 0;
        CHECK(!history_add(&h, "small") && !history_add(&h, big2) && h.n == 2);
        history_free(&h);
        history_open(&h, qq);
        CHECK(h.n == 1 && !strcmp(h.v[0], "small"));
    }
    free(big2);
    history_free(&h);
    rm_rf(state);
    rm_rf(pp);
    rm_rf(qq);
}

static chat_message cm(const char *role, const char *content) { return (chat_message){.role = role, .content = (char *)content}; }

static void test_compact(const char *models, const char *scratch) {
    // a conversation: four turns, a note of the program inside the third, calls with their results
    chat_call c12[2] = {{.id = "c1", .name = "read_file", .arguments = "{}"}, {.id = "c2", .name = "search", .arguments = "{}"}};
    chat_call c3 = {.id = "c3", .name = "run_command", .arguments = "{}"};
    chat_message conv[14] = {cm("user", "u1"), cm("assistant", ""), cm("tool", "r1"), cm("tool", "r2"), cm("assistant", "done"),
                             cm("user", "u2"), cm("assistant", "x"), cm("user", "[sluice-agent] The user undid a change: a."),
                             cm("user", "u3"), cm("assistant", ""), cm("tool", "r3"), cm("assistant", "ok"), cm("user", "u4"),
                             cm("assistant", "end")};
    conv[1].calls = c12;
    conv[1].n_calls = 2;
    conv[2].tool_call_id = "c1";
    conv[3].tool_call_id = "c2";
    conv[9].calls = &c3;
    conv[9].n_calls = 1;
    conv[10].tool_call_id = "c3";
    CHECK(compact_turns(conv, 14) == 4);
    CHECK(compact_cut(conv, 14, 1) == 12 && compact_cut(conv, 14, 2) == 8 && compact_cut(conv, 14, 3) == 5);
    CHECK(compact_cut(conv, 14, 4) == 0 && compact_cut(conv, 14, 5) == 0 && compact_cut(conv, 14, 50) == 0);
    for (int keep = 1; keep < 4; keep++) {  // a cut is at the start of a turn: never between a call and its results, never at a note
        const size_t cut = compact_cut(conv, 14, keep);
        CHECK(cut && !strcmp(conv[cut].role, "user") && strncmp(conv[cut].content, "[sluice-agent]", 14));
    }
    // a conversation that begins in the middle of a turn (taken up again after an error): the front part is one turn of its own
    chat_message odd[5] = {cm("tool", "r"), cm("assistant", "a"), cm("user", "u"), cm("assistant", "b"), cm("user", "v")};
    CHECK(compact_turns(odd, 5) == 2 && compact_cut(odd, 5, 1) == 4 && compact_cut(odd, 5, 2) == 0);
    CHECK(compact_turns(NULL, 0) == 0 && compact_cut(NULL, 0, 2) == 0);

    char *big = malloc(4001);
    if (CHECK(big)) {
        memset(big, 'a', 4000);
        big[4000] = 0;
        chat_message one = cm("user", big);
        CHECK(compact_estimate(&one, 1) == (4000 + 16 + 3) / 4);
        chat_call call = {.id = "i", .name = "nm", .arguments = "12345678"};
        chat_message two = cm("assistant", "abcd");
        two.reasoning = "xy";
        two.calls = &call;
        two.n_calls = 1;
        CHECK(compact_estimate(&two, 1) == (4 + 2 + 2 + 8 + 16 + 3) / 4);
    }
    free(big);
    char t[32];
    // the room for an answer, and which length stop the context made
    CHECK(compact_reserve(2051, 0) == 256 && compact_reserve(32768, 0) == 1024);
    CHECK(compact_reserve(32768, 7000) == 7000 && compact_reserve(10000, 7000) == 5000);
    CHECK(compact_limit_cut("the GPU", 100, 10, 100, 0) == 1);
    CHECK(compact_limit_cut("", 100, 9000, 100, 10000) == 0);  // at --max-tokens
    CHECK(compact_limit_cut("", 100, 9000, 99, 10000) == 1);
    CHECK(compact_limit_cut("", 0, 9000, 500, 10000) == 1 && compact_limit_cut("", 0, 100, 100, 10000) == 0);
    CHECK(compact_limit_cut("", 0, -1, -1, 10000) == 1 && compact_limit_cut("", 0, 9000, 500, 0) == 0);
    compact_format_tokens(850, t, sizeof t);
    CHECK(!strcmp(t, "850"));
    compact_format_tokens(1800, t, sizeof t);
    CHECK(!strcmp(t, "1.8K"));
    compact_format_tokens(12300, t, sizeof t);
    CHECK(!strcmp(t, "12.3K"));
    compact_format_tokens(250000, t, sizeof t);
    CHECK(!strcmp(t, "250K"));

    char err[300];
    CHECK(!compact_summary_ok("Fine.\n", err, sizeof err));
    CHECK(compact_summary_ok("", err, sizeof err) == -1 && strstr(err, "empty"));
    CHECK(compact_summary_ok(" \n\t ", err, sizeof err) == -1 && strstr(err, "empty"));
    CHECK(compact_summary_ok("a \xff b", err, sizeof err) == -1 && strstr(err, "UTF-8"));
    char *huge = malloc(COMPACT_SUMMARY_MAX + 2);
    if (CHECK(huge)) {
        memset(huge, 'a', COMPACT_SUMMARY_MAX + 1);
        huge[COMPACT_SUMMARY_MAX + 1] = 0;
        CHECK(compact_summary_ok(huge, err, sizeof err) == -1 && strstr(err, "16384"));
        huge[COMPACT_SUMMARY_MAX] = 0;
        CHECK(!compact_summary_ok(huge, err, sizeof err));
    }
    free(huge);

    // the file of a model: a [compact] section beside [system], in any order, each once and not empty
    char *sys = NULL, *comp = NULL;
    const char *both = "# c\n[system]\nS1\n[compact]\nC1\nC2\n";
    CHECK(!agent_prompt_parse_sections(both, strlen(both), "p", &sys, &comp, err, sizeof err) && !strcmp(sys, "S1") && !strcmp(comp, "C1\nC2"));
    free(sys);
    free(comp);
    const char *reverse = "[compact]\nC\n\n[system]\nS\n";
    CHECK(!agent_prompt_parse_sections(reverse, strlen(reverse), "p", &sys, &comp, err, sizeof err) && !strcmp(sys, "S") && !strcmp(comp, "C"));
    free(sys);
    free(comp);
    const char *plain = "[system]\nS\n";
    CHECK(!agent_prompt_parse_sections(plain, strlen(plain), "p", &sys, &comp, err, sizeof err) && !strcmp(sys, "S") && !comp);
    free(sys);
    const char *twice = "[system]\nS\n[compact]\nC\n[compact]\nD\n";
    CHECK(agent_prompt_parse_sections(twice, strlen(twice), "p", &sys, &comp, err, sizeof err) == -1 && strstr(err, "line 5") && strstr(err, "[compact]"));
    const char *empty = "[system]\nS\n[compact]\n\n";
    CHECK(agent_prompt_parse_sections(empty, strlen(empty), "p", &sys, &comp, err, sizeof err) == -1 && strstr(err, "[compact] section is empty"));
    const char *lonely = "[compact]\nC\n";  // a model's file may hold only what it changes: the safety rules are then the shipped ones
    CHECK(!agent_prompt_parse_sections(lonely, strlen(lonely), "p", &sys, &comp, err, sizeof err) && !sys && comp && !strcmp(comp, "C"));
    free(comp);
    const char *other = "[system]\nS\n[tools]\nT\n";
    CHECK(agent_prompt_parse_sections(other, strlen(other), "p", &sys, &comp, err, sizeof err) == -1 && strstr(err, "[system], [persona] and [compact]"));

    // the persona: a section of the file, in any order, once, not empty; the file may hold it alone
    char *per = NULL;
    const char *three = "[compact]\nC\n[persona]\nP1\nP2\n[system]\nS\n";
    CHECK(!agent_prompt_parse_all(three, strlen(three), "p", &sys, &per, &comp, err, sizeof err) && !strcmp(sys, "S") && !strcmp(per, "P1\nP2") && !strcmp(comp, "C"));
    free(sys), free(per), free(comp);
    const char *only = "# a model that only has its own manner\n[persona]\nOnly.\n";
    CHECK(!agent_prompt_parse_all(only, strlen(only), "p", &sys, &per, &comp, err, sizeof err) && !sys && !comp && !strcmp(per, "Only."));
    free(per);
    const char *twice2 = "[persona]\nA\n[persona]\nB\n";
    CHECK(agent_prompt_parse_all(twice2, strlen(twice2), "p", &sys, &per, &comp, err, sizeof err) == -1 && strstr(err, "line 3") && strstr(err, "[persona]"));
    const char *empty2 = "[system]\nS\n[persona]\n\n";
    CHECK(agent_prompt_parse_all(empty2, strlen(empty2), "p", &sys, &per, &comp, err, sizeof err) == -1 && strstr(err, "[persona] section is empty"));
    CHECK(agent_prompt_parse_all("", 0, "p", &sys, &per, &comp, err, sizeof err) == -1 && strstr(err, "no [system] section"));
    // the shipped persona: Captain, and nothing that belongs to anybody else
    const char *bp = agent_prompt_builtin_persona();
    CHECK(strstr(bp, "Gideon") && strstr(bp, "Captain") && strstr(bp, "dry wit") && strlen(bp) > 200 && strlen(bp) < 3000);
    static const char *const others[] = {"Legends", "Tomorrow", "Waverider", "Rip Hunter", "Pemberton", "DC ", "Arrow", "Flash", "Warner", "Star Trek", "Enterprise"};
    for (size_t i = 0; i < sizeof others / sizeof *others; i++) CHECK(!strstr(bp, others[i]));
    CHECK(!strstr(bp, "I am Gideon") || strstr(bp, "You are Gideon"));
    // the persona is put after the safety rules, with one blank line between, or left out
    char *with = agent_prompt_with_persona("SAFETY", 1);
    char *without = agent_prompt_with_persona("SAFETY", 0);
    CHECK(with && !strncmp(with, "SAFETY\n\n", 8) && !strcmp(with + 8, bp) && without && !strcmp(without, "SAFETY"));
    free(with);
    free(without);

    // the shipped text, the built-in copy of its [compact] section, and the lookup
    char path[1300], dir[1100], note[300];
    snprintf(path, sizeof path, "%s/default.prompt", models);
    FILE *f = fopen(path, "rb");
    char text[20000];
    size_t k = f ? fread(text, 1, sizeof text - 1, f) : 0;
    if (f) fclose(f);
    text[k] = 0;
    if (CHECK(k) && CHECK(!agent_prompt_parse_sections(text, k, "default.prompt", &sys, &comp, err, sizeof err) && comp)) {
        CHECK(!strcmp(agent_prompt_builtin_compact(), comp));
        char *shipped_system = NULL, *shipped_persona = NULL, *shipped_compact = NULL;
        CHECK(!agent_prompt_parse_all(text, k, "default.prompt", &shipped_system, &shipped_persona, &shipped_compact, err, sizeof err) &&
              shipped_persona && !strcmp(shipped_persona, agent_prompt_builtin_persona()) && !strcmp(shipped_system, agent_prompt_builtin()));
        // the safety rules come first in the file, and nothing of the persona is among them
        CHECK(strstr(text, "[system]") < strstr(text, "[persona]") && strstr(text, "[persona]") < strstr(text, "[compact]"));
        CHECK(!strstr(shipped_system, "Captain") && !strstr(shipped_system, "Gideon"));
        free(shipped_system), free(shipped_persona), free(shipped_compact);
        CHECK(strstr(comp, "summary") && strstr(comp, "file") && strlen(comp) < 3000 && !strstr(comp, "Gideon"));
        free(sys);
        free(comp);
    }
    snprintf(dir, sizeof dir, "%s.compact", scratch);
    char cmd[1200];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir);
    CHECK(system(cmd) == 0 && !mkdir(dir, 0755));
    setenv("SLUICE_AGENT_PROMPT_DIR", dir, 1);
    snprintf(path, sizeof path, "%s/m5.prompt", dir);
    f = fopen(path, "w");
    CHECK(f && fputs("[system]\nSys.\n[compact]\nMY COMPACT.\n", f) >= 0 && !fclose(f));
    snprintf(path, sizeof path, "%s/m6.prompt", dir);
    f = fopen(path, "w");
    CHECK(f && fputs("[system]\nSys only.\n", f) >= 0 && !fclose(f));
    char *out = NULL;
    CHECK(!agent_prompt_load("m5", NULL, &out, note, sizeof note, err, sizeof err) && !strcmp(out, "Sys.") && !strcmp(agent_prompt_compact(), "MY COMPACT."));
    free(out);
    CHECK(!agent_prompt_load("m6", NULL, &out, note, sizeof note, err, sizeof err) && !strcmp(agent_prompt_compact(), agent_prompt_builtin_compact()));
    free(out);
    CHECK(!agent_prompt_load("m7", NULL, &out, note, sizeof note, err, sizeof err) && !strcmp(agent_prompt_compact(), agent_prompt_builtin_compact()));
    free(out);
    // a model's file that has only a persona: the safety rules and the instruction of /compact are the shipped ones, the persona its own
    snprintf(path, sizeof path, "%s/m8.prompt", dir);
    f = fopen(path, "w");
    CHECK(f && fputs("[persona]\nMY MANNER.\n", f) >= 0 && !fclose(f));
    CHECK(!agent_prompt_load("m8", NULL, &out, note, sizeof note, err, sizeof err) && !strcmp(out, agent_prompt_builtin()) &&
          !strcmp(agent_prompt_persona(), "MY MANNER.") && !strcmp(agent_prompt_compact(), agent_prompt_builtin_compact()) && !*note);
    free(out);
    // a file with its own safety text and no persona: the shipped persona (a plain assistant is asked for with --persona none)
    CHECK(!agent_prompt_load("m6", NULL, &out, note, sizeof note, err, sizeof err) && !strcmp(agent_prompt_persona(), agent_prompt_builtin_persona()));
    free(out);
    CHECK(!agent_prompt_load("m5", NULL, &out, note, sizeof note, err, sizeof err) && !strcmp(agent_prompt_persona(), agent_prompt_builtin_persona()));
    free(out);
    unsetenv("SLUICE_AGENT_PROMPT_DIR");
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir);
    CHECK(system(cmd) == 0);
}

static void test_compact_size(void) {
    // the contexts that are believed
    CHECK(!compact_context_ok(0) && !compact_context_ok(-1) && !compact_context_ok(255) && compact_context_ok(256) &&
          compact_context_ok(6000) && compact_context_ok(16000000) && !compact_context_ok(16000001));
    CHECK(!compact_context_ok(9000000000000000000LL) && !compact_context_ok(-9000000000000000000LL) && !compact_context_ok(0x7fffffffffffffffLL));
    // the share, without an overflow
    CHECK(compact_over_share(75, 100, 75) && !compact_over_share(74, 100, 75) && compact_over_share(99, 100, 99) && !compact_over_share(98, 100, 99));
    CHECK(!compact_over_share(1000, 9000000000000000000LL, 99) && !compact_over_share(1000, 9000000000000000000LL, 50));
    CHECK(compact_over_share((size_t)-1 / 2, 1000, 75) && !compact_over_share(0, 1000, 75) && !compact_over_share(5, 0, 75));

    // the size after: the summary with its head, and the messages that stay; "shorter" is strictly shorter
    char *old = malloc(801);
    if (!CHECK(old)) return;
    memset(old, 'o', 800);
    old[800] = 0;
    chat_message conv[4] = {cm("user", old), cm("assistant", "ok"), cm("user", "kept"), cm("assistant", "done")};
    const size_t kept_bytes = 16 + 4 + 16 + 4, cut = 2;
    const size_t before = compact_estimate(conv, 4);
    CHECK(before == (16 + 800 + 16 + 2 + kept_bytes + 3) / 4);
    char summary[3000];
    size_t first_not_shorter = (size_t)-1;
    for (size_t len = 0; len < 2000; len++) {
        memset(summary, 'a', len);
        summary[len] = 0;
        const size_t after = compact_estimate_after(conv, 4, cut, summary);
        CHECK(after == (kept_bytes + 16 + strlen(COMPACT_HEAD) + len + 3) / 4);
        if (first_not_shorter == (size_t)-1 && !compact_shrinks(conv, 4, cut, summary)) first_not_shorter = len;
        CHECK(compact_shrinks(conv, 4, cut, summary) == (after < before));
    }
    CHECK(first_not_shorter > 0 && first_not_shorter != (size_t)-1);
    // at the edge: one byte more is the same size as the conversation had (refused), one token less is accepted
    memset(summary, 'a', first_not_shorter);
    summary[first_not_shorter] = 0;
    CHECK(compact_estimate_after(conv, 4, cut, summary) == before && !compact_shrinks(conv, 4, cut, summary));
    summary[first_not_shorter - 4] = 0;
    CHECK(compact_estimate_after(conv, 4, cut, summary) == before - 1 && compact_shrinks(conv, 4, cut, summary));
    free(old);
}

static void test_images(const char *tmp_profile) {
    settings st = {0};
    // plain text emits content as string
    chat_message plain = cm("user", "hello");
    char *j = agent_chat_json(&st, "sluice", NULL, &plain, 1, NULL, 16);
    if (CHECK(j)) {
        yyjson_doc *d = yyjson_read(j, strlen(j), 0);
        yyjson_val *c = yyjson_obj_get(yyjson_arr_get_first(yyjson_obj_get(yyjson_doc_get_root(d), "messages")), "content");
        CHECK(yyjson_is_str(c) && !strcmp(yyjson_get_str(c), "hello"));
        yyjson_doc_free(d);
        free(j);
    }
    // create a minimal PNG-magic file next to tmp_profile
    char path[600], bad_path[600], err[256];
    snprintf(path, sizeof path, "%s.test_img.png", tmp_profile);
    snprintf(bad_path, sizeof bad_path, "%s.test_img.xyz", tmp_profile);
    const unsigned char png_bytes[] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3};
    FILE *f = fopen(path, "wb");
    if (CHECK(f)) {
        CHECK(fwrite(png_bytes, 1, sizeof png_bytes, f) == sizeof png_bytes);
        fclose(f);
    }
    f = fopen(bad_path, "wb");
    if (CHECK(f)) {
        CHECK(fwrite("not an image", 1, 12, f) == 12);
        fclose(f);
    }
    chat_image img = {0};
    CHECK(agent_image_load_file(path, &img, err, sizeof err) == 0);
    CHECK(img.data_url && !strncmp(img.data_url, "data:image/png;base64,", 22));
    chat_message mm = {.role = "user", .content = "describe", .images = &img, .n_images = 1};
    j = agent_chat_json(&st, "sluice", NULL, &mm, 1, NULL, 16);
    if (CHECK(j)) {
        yyjson_doc *d = yyjson_read(j, strlen(j), 0);
        yyjson_val *c = yyjson_obj_get(yyjson_arr_get_first(yyjson_obj_get(yyjson_doc_get_root(d), "messages")), "content");
        CHECK(yyjson_is_arr(c) && yyjson_arr_size(c) == 2);
        yyjson_val *p0 = yyjson_arr_get(c, 0), *p1 = yyjson_arr_get(c, 1);
        CHECK(yyjson_equals_str(yyjson_obj_get(p0, "type"), "text") && yyjson_equals_str(yyjson_obj_get(p0, "text"), "describe"));
        CHECK(yyjson_equals_str(yyjson_obj_get(p1, "type"), "image_url"));
        CHECK(yyjson_equals_str(yyjson_obj_get(yyjson_obj_get(p1, "image_url"), "url"), img.data_url));
        yyjson_doc_free(d);
        free(j);
    }
    chat_image_free(&img);
    CHECK(agent_image_load_file(bad_path, &img, err, sizeof err) != 0);
    CHECK(agent_image_load_file("/no/such/file.png", &img, err, sizeof err) != 0);
    remove(path);
    remove(bad_path);

    // Pure magic-byte checks: TIFF LE/BE/BigTIFF, extensionless PNG, and text renamed .png refused
    static const uint8_t tiff_le[] = {'I', 'I', 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00};
    static const uint8_t tiff_be[] = {'M', 'M', 0x00, 0x2a, 0x00, 0x00, 0x00, 0x08};
    static const uint8_t btiff_le[] = {'I', 'I', 0x2b, 0x00, 0x08, 0x00, 0x00, 0x00};
    static const uint8_t btiff_be[] = {'M', 'M', 0x00, 0x2b, 0x00, 0x00, 0x00, 0x08};
    CHECK(!strcmp(agent_detect_image_mime(tiff_le, sizeof tiff_le), "image/tiff"));
    CHECK(!strcmp(agent_detect_image_mime(tiff_be, sizeof tiff_be), "image/tiff"));
    CHECK(!strcmp(agent_detect_image_mime(btiff_le, sizeof btiff_le), "image/tiff"));
    CHECK(!strcmp(agent_detect_image_mime(btiff_be, sizeof btiff_be), "image/tiff"));
    CHECK(!agent_detect_image_mime((const uint8_t *)"not an image", 12));

    char noext_png[600], tiff_le_p[600], tiff_be_p[600], fake_png[600];
    snprintf(noext_png, sizeof noext_png, "%s_img_noext", tmp_profile);
    snprintf(tiff_le_p, sizeof tiff_le_p, "%s_img_le.tiff", tmp_profile);
    snprintf(tiff_be_p, sizeof tiff_be_p, "%s_img_be.dat", tmp_profile);
    snprintf(fake_png, sizeof fake_png, "%s_fake.png", tmp_profile);
    f = fopen(noext_png, "wb");
    if (CHECK(f)) { CHECK(fwrite(png_bytes, 1, sizeof png_bytes, f) == sizeof png_bytes); fclose(f); }
    f = fopen(tiff_le_p, "wb");
    if (CHECK(f)) { CHECK(fwrite(tiff_le, 1, sizeof tiff_le, f) == sizeof tiff_le); fclose(f); }
    f = fopen(tiff_be_p, "wb");
    if (CHECK(f)) { CHECK(fwrite(tiff_be, 1, sizeof tiff_be, f) == sizeof tiff_be); fclose(f); }
    f = fopen(fake_png, "wb");
    if (CHECK(f)) { CHECK(fwrite("plain text", 1, 10, f) == 10); fclose(f); }

    CHECK(!strcmp(agent_sniff_image_file(noext_png), "image/png"));
    CHECK(!strcmp(agent_sniff_image_file(tiff_le_p), "image/tiff"));
    CHECK(!strcmp(agent_sniff_image_file(tiff_be_p), "image/tiff"));
    CHECK(!agent_sniff_image_file(fake_png));
    CHECK(!agent_sniff_image_file("/no/such/file.tiff"));

    CHECK(agent_image_load_file(noext_png, &img, err, sizeof err) == 0);
    CHECK(img.data_url && !strncmp(img.data_url, "data:image/png;base64,", 22));
    chat_image_free(&img);

    CHECK(agent_image_load_file(tiff_le_p, &img, err, sizeof err) == 0);
    CHECK(img.data_url && !strncmp(img.data_url, "data:image/tiff;base64,", 23));
    chat_image_free(&img);

    CHECK(agent_image_load_file(tiff_be_p, &img, err, sizeof err) == 0);
    CHECK(img.data_url && !strncmp(img.data_url, "data:image/tiff;base64,", 23));
    chat_image_free(&img);

    err[0] = 0;
    CHECK(agent_image_load_file(fake_png, &img, err, sizeof err) != 0 && strstr(err, "TIFF"));

    remove(noext_png);
    remove(tiff_le_p);
    remove(tiff_be_p);
    remove(fake_png);
}

static void save_env(const char *name, char *buf, size_t n, int *had) {
    const char *v = getenv(name);
    if (v) {
        *had = 1;
        snprintf(buf, n, "%s", v);
    } else {
        *had = 0;
        buf[0] = 0;
    }
}

static void restore_env(const char *name, const char *buf, int had) {
    if (had)
        setenv(name, buf, 1);
    else
        unsetenv(name);
}

static void test_clipboard(const char *scratch) {
    char orig_path[4096], orig_wd[256], orig_disp[256], orig_skip[64];
    int had_path = 0, had_wd = 0, had_disp = 0, had_skip = 0;
    save_env("PATH", orig_path, sizeof orig_path, &had_path);
    save_env("WAYLAND_DISPLAY", orig_wd, sizeof orig_wd, &had_wd);
    save_env("DISPLAY", orig_disp, sizeof orig_disp, &had_disp);
    save_env("SLUICE_AGENT_NO_SYS_CLIPBOARD", orig_skip, sizeof orig_skip, &had_skip);

    char via[32] = "stale";
    // Empty input is always refused.
    CHECK(agent_clipboard_copy("", 0, via, sizeof via) == -1 && via[0] == 0);

    // SLUICE_AGENT_NO_SYS_CLIPBOARD=1 skips native clipboard unconditionally.
    setenv("SLUICE_AGENT_NO_SYS_CLIPBOARD", "1", 1);
    setenv("WAYLAND_DISPLAY", "wayland-0", 1);
    via[0] = 'x';
    via[1] = 0;
    CHECK(agent_clipboard_copy("hello", 5, via, sizeof via) == -1 && via[0] == 0);
    unsetenv("SLUICE_AGENT_NO_SYS_CLIPBOARD");

    // Empty PATH with DISPLAY set and no WAYLAND_DISPLAY returns -1 cleanly.
    // (Only skip host-exec check if host xclip/xsel exist; neither is checked when PATH is empty unless host has them.)
    if (access("/run/host/usr/bin/xclip", X_OK) != 0 && access("/run/host/usr/bin/xsel", X_OK) != 0) {
        unsetenv("WAYLAND_DISPLAY");
        setenv("DISPLAY", ":0", 1);
        setenv("PATH", "", 1);
        CHECK(agent_clipboard_copy("hello", 5, via, sizeof via) == -1 && via[0] == 0);
    }

    // Mock wl-copy in a temp dir: captures stdin and backgrounds a short sleep (stays alive like real wl-copy).
    char bindir[600], mock_path[640], cap_path[640];
    snprintf(bindir, sizeof bindir, "%s.clipbin", scratch);
    snprintf(mock_path, sizeof mock_path, "%s/wl-copy", bindir);
    snprintf(cap_path, sizeof cap_path, "%s.captured", scratch);
    remove(cap_path);
    remove(mock_path);
    rmdir(bindir);
    CHECK(mkdir(bindir, 0700) == 0);

    FILE *mf = fopen(mock_path, "w");
    if (CHECK(mf != NULL)) {
        fprintf(mf, "#!/bin/sh\nPATH=/usr/bin:/bin\ncat > '%s'\nsleep 1 </dev/null >/dev/null 2>&1 &\nexit 0\n", cap_path);
        fclose(mf);
        CHECK(chmod(mock_path, 0700) == 0);
    }

    setenv("WAYLAND_DISPLAY", "wayland-0", 1);
    unsetenv("DISPLAY");
    setenv("PATH", bindir, 1);

    // 512 KiB payload exercises the non-blocking poll + send loop across socket/pipe buffers.
    const size_t big_n = 512 * 1024;
    char *big = malloc(big_n);
    if (CHECK(big != NULL)) {
        for (size_t i = 0; i < big_n; i++) big[i] = (char)('A' + (int)(i % 26));
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        const int rc = agent_clipboard_copy(big, big_n, via, sizeof via);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double dt = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
        CHECK(rc == 0);
        CHECK(!strcmp(via, "wl-copy"));
        CHECK(dt < 1.0);

        // Zero zombies: child1 was reaped immediately inside agent_clipboard_copy.
        int wst = 0;
        const pid_t z = waitpid(-1, &wst, WNOHANG);
        CHECK(z == -1 && errno == ECHILD);

        // Wait briefly for the async mock wl-copy to finish flushing stdin after EOF.
        int matched = 0;
        for (int tries = 0; tries < 100 && !matched; tries++) {
            struct stat st;
            if (stat(cap_path, &st) == 0 && (size_t)st.st_size == big_n) {
                FILE *cf = fopen(cap_path, "rb");
                if (cf) {
                    char *got = malloc(big_n);
                    if (got && fread(got, 1, big_n, cf) == big_n && memcmp(got, big, big_n) == 0) matched = 1;
                    free(got);
                    fclose(cf);
                }
            } else {
                struct timespec nap = {.tv_sec = 0, .tv_nsec = 20000000};
                nanosleep(&nap, NULL);
            }
        }
        CHECK(matched == 1);
        free(big);
    }

    remove(cap_path);
    remove(mock_path);
    rmdir(bindir);

    // Non-executable / bad-shebang wl-copy returns -1 cleanly via the exec status pipe.
    if (mkdir(bindir, 0700) == 0) {
        mf = fopen(mock_path, "w");
        if (mf) {
            fputs("#!/nonexistent/interpreter_xyz\n", mf);
            fclose(mf);
            chmod(mock_path, 0700);
        }
        CHECK(agent_clipboard_copy("hello", 5, via, sizeof via) == -1 && via[0] == 0);
        remove(mock_path);
        rmdir(bindir);
    }

    restore_env("PATH", orig_path, had_path);
    restore_env("WAYLAND_DISPLAY", orig_wd, had_wd);
    restore_env("DISPLAY", orig_disp, had_disp);
    restore_env("SLUICE_AGENT_NO_SYS_CLIPBOARD", orig_skip, had_skip);
}

static int vi_stop(void *user) {
    (void)user;
    return 0;
}

static int vi_asked;
static tool_answer vi_reply;
static char vi_last_folder[PATH_MAX];
static int vi_last_hidden;

static tool_answer vi_ask(void *user, const tool_question *q, char *reason, size_t n) {
    (void)user;
    vi_asked++;
    vi_last_hidden = q->hidden;
    snprintf(vi_last_folder, sizeof vi_last_folder, "%s", q->folder ? q->folder : "");
    if (n) snprintf(reason, n, "denied by test");
    return vi_reply;
}

static void write_bytes_file(const char *path, const void *data, size_t n) {
    FILE *f = fopen(path, "wb");
    if (CHECK(f != NULL)) {
        CHECK(fwrite(data, 1, n, f) == n);
        fclose(f);
    }
}

static void test_view_image(const char *scratch) {
    char base[600], proj[640], outdir[640], p[768], err[300];
    snprintf(base, sizeof base, "%s.viewimg", scratch);
    snprintf(proj, sizeof proj, "%s/proj", base);
    snprintf(outdir, sizeof outdir, "%s/outside", base);
    char rmcmd[700];
    snprintf(rmcmd, sizeof rmcmd, "rm -rf '%s'", base);
    if (system(rmcmd)) {}
    CHECK(mkdir(base, 0700) == 0);
    CHECK(mkdir(proj, 0700) == 0);
    CHECK(mkdir(outdir, 0700) == 0);
    CHECK(agent_project_set(proj, err, sizeof err) == 0);

    static const uint8_t png_bytes[] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3};
    static const uint8_t tiff_le[] = {'I', 'I', 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00};

    snprintf(p, sizeof p, "%s/scan_noext", proj);
    write_bytes_file(p, png_bytes, sizeof png_bytes);
    snprintf(p, sizeof p, "%s/doc.tiff", proj);
    write_bytes_file(p, tiff_le, sizeof tiff_le);
    snprintf(p, sizeof p, "%s/notes.txt", proj);
    write_bytes_file(p, "plain text", 10);
    snprintf(p, sizeof p, "%s/secret.key", proj);
    write_bytes_file(p, png_bytes, sizeof png_bytes);
    snprintf(p, sizeof p, "%s/pic.png", outdir);
    write_bytes_file(p, png_bytes, sizeof png_bytes);
    snprintf(p, sizeof p, "%s/pic2.tiff", outdir);
    write_bytes_file(p, tiff_le, sizeof tiff_le);

    tool_grants grants = {0};
    tool_env env = {.stop = vi_stop, .ask = vi_ask, .grants = &grants};
    tool_outcome o;

    // 1. Directory listing detects extensionless PNG + TIFF, ignores text, skips secret filename
    vi_asked = 0;
    tool_run("view_image", "{\"path\":\".\"}", &env, &o);
    CHECK(!o.failed && vi_asked == 0);
    CHECK(o.result && strstr(o.result, "scan_noext") && strstr(o.result, "image/png"));
    CHECK(o.result && strstr(o.result, "doc.tiff") && strstr(o.result, "image/tiff"));
    CHECK(o.result && !strstr(o.result, "notes.txt") && !strstr(o.result, "secret.key"));
    CHECK(o.result && strstr(o.result, "1 secret file skipped"));
    tool_outcome_free(&o);

    // 2. Loading project image attaches out->images
    vi_asked = 0;
    tool_run("view_image", "{\"path\":\"scan_noext\"}", &env, &o);
    CHECK(!o.failed && vi_asked == 0 && o.n_images == 1 && o.images);
    CHECK(o.images && o.images[0].data_url && !strncmp(o.images[0].data_url, "data:image/png;base64,", 22));
    // Verify role="tool" multimodal JSON serialization
    settings st = {0};
    chat_message tm = {.role = "tool", .content = o.result, .tool_call_id = "call_1", .images = o.images, .n_images = o.n_images};
    char *tj = agent_chat_json(&st, "sluice", NULL, &tm, 1, NULL, 16);
    if (CHECK(tj)) {
        yyjson_doc *d = yyjson_read(tj, strlen(tj), 0);
        yyjson_val *msg = yyjson_arr_get_first(yyjson_obj_get(yyjson_doc_get_root(d), "messages"));
        CHECK(yyjson_equals_str(yyjson_obj_get(msg, "role"), "tool"));
        CHECK(yyjson_equals_str(yyjson_obj_get(msg, "tool_call_id"), "call_1"));
        yyjson_val *c = yyjson_obj_get(msg, "content");
        CHECK(yyjson_is_arr(c) && yyjson_arr_size(c) == 2);
        CHECK(yyjson_equals_str(yyjson_obj_get(yyjson_arr_get(c, 1), "type"), "image_url"));
        yyjson_doc_free(d);
        free(tj);
    }
    tool_outcome_free(&o);

    // 3. Loading TIFF image works
    tool_run("view_image", "{\"path\":\"doc.tiff\"}", &env, &o);
    CHECK(!o.failed && o.n_images == 1 && o.images && !strncmp(o.images[0].data_url, "data:image/tiff;base64,", 23));
    tool_outcome_free(&o);

    // 4. Secret file refused unconditionally without asking
    vi_asked = 0;
    tool_run("view_image", "{\"path\":\"secret.key\"}", &env, &o);
    CHECK(o.failed && vi_asked == 0 && o.result && strstr(o.result, "secret"));
    tool_outcome_free(&o);

    // 5. Outside-project file asks and ANSWER_FOLDER grants the folder for the session
    char args[1024];
    snprintf(args, sizeof args, "{\"path\":\"%s/pic.png\"}", outdir);
    vi_asked = 0;
    vi_reply = ANSWER_NO;
    tool_run("view_image", args, &env, &o);
    CHECK(o.failed && vi_asked == 1 && vi_last_hidden == 0 && o.n_images == 0);
    tool_outcome_free(&o);

    vi_asked = 0;
    vi_reply = ANSWER_FOLDER;
    tool_run("view_image", args, &env, &o);
    CHECK(!o.failed && vi_asked == 1 && o.n_images == 1 && grants.n == 1);
    tool_outcome_free(&o);

    // Second file in same granted outside folder runs without asking
    snprintf(args, sizeof args, "{\"path\":\"%s/pic2.tiff\"}", outdir);
    vi_asked = 0;
    tool_run("view_image", args, &env, &o);
    CHECK(!o.failed && vi_asked == 0 && o.n_images == 1);
    tool_outcome_free(&o);

    // 6. paths array (> 4 refused; 2 valid loaded)
    tool_run("view_image", "{\"paths\":[\"a\",\"b\",\"c\",\"d\",\"e\"]}", &env, &o);
    CHECK(o.failed && o.result && strstr(o.result, "at most 4"));
    tool_outcome_free(&o);

    snprintf(args, sizeof args, "{\"path\":\"%s\",\"paths\":[\"pic.png\",\"pic2.tiff\"]}", outdir);
    vi_asked = 0;
    tool_run("view_image", args, &env, &o);
    CHECK(!o.failed && vi_asked == 0 && o.n_images == 2);
    tool_outcome_free(&o);

    // 7. read_file on binary image appends view_image hint
    tool_run("read_file", "{\"path\":\"scan_noext\"}", &env, &o);
    CHECK(o.failed && o.result && strstr(o.result, "image/png") && strstr(o.result, "view_image"));
    tool_outcome_free(&o);

    // 8. agent_tools_json includes view_image
    char *tjson = agent_tools_json();
    CHECK(tjson && strstr(tjson, "\"view_image\""));
    free(tjson);

    for (size_t i = 0; i < grants.n; i++) free(grants.g[i].folder);
    if (system(rmcmd)) {}
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    test_sse();
    test_addresses();
    test_urls();
    test_request(argv[1], argv[2]);
    test_images(argv[2]);
    test_view_image(argv[2]);
    test_prompt(argv[1], argv[2]);
    test_session(argv[2]);
    test_history(argv[2]);
    test_compact(argv[1], argv[2]);
    test_compact_size();
    test_clipboard(argv[2]);
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
