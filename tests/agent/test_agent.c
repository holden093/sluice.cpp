// Unit tests of the agent: the event-stream reader with split input, the address rule, URLs, the settings file and the
// request body. Usage: test_agent <the models directory> <a scratch file>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <sys/stat.h>
#include <unistd.h>

#include "endpoint.h"
#include "prompt.h"
#include "request.h"
#include "sse.h"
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

    // the Qwen4 skeleton sets nothing yet
    snprintf(path, sizeof path, "%s/qwen4.profile", models);
    CHECK(!agent_settings_load(path, &st, err, sizeof err));
    body = agent_request_json(&st, "sluice", "x", 0);
    CHECK(body && !strstr(body, "temperature") && !strstr(body, "thinking") && !strstr(body, "max_tokens"));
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
        CHECK(strstr(out, "read_file") && strstr(out, "search") && strstr(out, "edit_file") && strstr(out, "run_command"));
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

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    test_sse();
    test_addresses();
    test_urls();
    test_request(argv[1], argv[2]);
    test_prompt(argv[1], argv[2]);
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
