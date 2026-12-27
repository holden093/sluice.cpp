// Chat rendering, control-token display and tool-call parsing of the model profiles (Q4.3). No forward pass.
// test_chat_render PROFILES_DIR                 no model: the profiles qwen4exp and qwen35moe on a GGUF that has only general.architecture: the settings, the
//                                               reasoning effort, the rendered first and later messages against strings written from the chat templates, the tool
//                                               result turns, and the refusal of a bad effort setting
// test_chat_render PROFILES_DIR MODEL Q4DIR     also the vocabulary of MODEL (no weights): the profile's render_tokens make the control-token tags decode to their
//                                               text, and the tool-call parser finds a call in the decoded tokens of a reply (Qwen4); for Qwen3.6 the tags were
//                                               user-defined tokens and decode as before
#define _GNU_SOURCE
#include "chat.h"
#include "gguf.h"
#include "profile.h"
#include "tokenizer.h"
#include "tools.h"
#include "util.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int failures;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); failures++; } } while (0)
#define CHECK_STR(got, want) do { const char *g_ = (got), *w_ = (want); if (!g_ || strcmp(g_, w_)) { fprintf(stderr, "%s:%d: got\n---\n%s\n---\nwant\n---\n%s\n---\n", __FILE__, __LINE__, g_ ? g_ : "(null)", w_); failures++; } } while (0)

// A GGUF that has only general.architecture = arch.
static gguf fake(const char *arch, gguf_kv *kv, uint8_t *d) {
    const uint64_t n = strlen(arch);
    memcpy(d, &n, 8);
    memcpy(d + 8, arch, n);
    kv[0] = (gguf_kv){.key = "general.architecture", .type = 8, .data = d};
    return (gguf){.n_kv = 1, .kv = kv};
}

static void resolve(const char *dir, const char *arch, const char *preset, settings *st) {
    gguf_kv kv[1];
    uint8_t d[64];
    gguf g = fake(arch, kv, d);
    char err[1024];
    const char *dirs[1] = {dir};
    if (profile_resolve(&g, dirs, 1, preset, NULL, st, err, sizeof err)) {
        fprintf(stderr, "profile_resolve %s: %s\n", arch, err);
        exit(1);
    }
}

static char *render(const settings *st, const char *system, int first, const char *text, int with_tools) {
    char err[512];
    char *block = with_tools ? tools_system_block(st) : NULL;
    char *w = chat_render_prompt(st, system, block, first, text, err, sizeof err);
    if (!w) fprintf(stderr, "render: %s\n", err);
    free(block);
    return w;
}

static void qwen4_profile(const char *dir) {
    settings st;
    resolve(dir, "qwen4exp", NULL, &st);
    // The plain defaults are the card's thinking mode (1.0, 0.95, 20, 0, 0), thinking on at level high.
    CHECK(st.v[PK_TEMP].num == 1.0 && st.v[PK_TOP_P].num == 0.95 && st.v[PK_TOP_K].num == 20 && st.v[PK_MIN_P].num == 0 && st.v[PK_PRESENCE].num == 0);
    CHECK(st.v[PK_THINK].num == 1 && st.v[PK_DRAFT_MAX].num == 1); // drafting at depth 1 by default since Q4.9f
    CHECK_STR(settings_effort(&st), "high");
    CHECK_STR(st.v[PK_STOP_TOKENS].str, "<|im_end|>, <|endoftext|>");
    CHECK_STR(st.v[PK_RENDER_TOKENS].str, "<think>, </think>, <tool_call>, </tool_call>, <tool_response>, </tool_response>");
    CHECK(settings_effort_valid(&st, "xhigh") && settings_effort_valid(&st, "high") && settings_effort_valid(&st, "low") && settings_effort_valid(&st, "off"));
    CHECK(!settings_effort_valid(&st, "medium") && !settings_effort_valid(&st, "hig") && !settings_effort_valid(&st, ""));

    tools_configure(TOOLS_OFF, ".", 0);
    char *w = render(&st, NULL, 1, "Hi", 0);
    CHECK_STR(w, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>");
    free(w);
    w = render(&st, NULL, 0, "Hi", 0); // a later message has no system turn
    CHECK_STR(w, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>");
    free(w);
    // The levels: xhigh and low are told to the model; off is thinking off and closes the block.
    settings_set_str(&st, PK_EFFORT, "xhigh", "test");
    w = render(&st, NULL, 1, "Hi", 0);
    CHECK_STR(w, "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>");
    free(w);
    settings_set_str(&st, PK_EFFORT, "low", "test");
    w = render(&st, NULL, 1, "Hi", 0);
    CHECK(w && strstr(w, "set to low.<|im_end|>") && !strstr(w, "</think>"));
    free(w);
    settings_set_num(&st, PK_THINK, 0, "test");
    CHECK_STR(settings_effort(&st), "off");
    w = render(&st, NULL, 1, "Hi", 0);
    CHECK_STR(w, "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>");
    free(w);
    settings_set_num(&st, PK_THINK, 1, "test");
    CHECK_STR(settings_effort(&st), "low"); // thinking back on: the level that was set
    settings_set_str(&st, PK_EFFORT, "high", "test");
    // A system prompt is a turn of its own after the effort turn (the template's system messages).
    w = render(&st, "Be brief.", 1, "Hi", 0);
    CHECK_STR(w, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>");
    free(w);
    w = render(&st, "Be brief.", 0, "Hi", 0);
    CHECK(w && !strstr(w, "Be brief."));
    free(w);

    // Tools: the block of the template inside the effort turn, results as turns of the tool role.
    tools_configure(TOOLS_AUTO, ".", 0);
    CHECK(tools_active(&st));
    w = render(&st, "Be brief.", 1, "Hi", 1);
    static const char head[] = "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{";
    CHECK(w && !strncmp(w, head, sizeof head - 1));
    static const char tail[] = "}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                               "{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
                               "<|im_start|>assistant\n<think>";
    CHECK(w && strlen(w) > sizeof tail && !strcmp(w + strlen(w) - (sizeof tail - 1), tail));
    free(w);
    char *rs[2] = {xstrdup("one"), xstrdup("two")};
    char *t = tools_response_turn(&st, rs, 2);
    CHECK_STR(t, "<|im_start|>tool\none\n<|im_end|>\n<|im_start|>tool\ntwo\n"); // the caller adds chat.user_suffix after the last one
    free(t);
    t = tools_response_turn(&st, rs, 1);
    CHECK_STR(t, "<|im_start|>tool\none\n");
    free(t);
    free(rs[0]);
    free(rs[1]);

    // The card's non-thinking set is the chat preset: think off, 0.7 / 0.8 / 20 / 0, presence 1.5.
    settings_free(&st);
    resolve(dir, "qwen4exp", "chat", &st);
    CHECK(st.v[PK_THINK].num == 0 && st.v[PK_TEMP].num == 0.7 && st.v[PK_TOP_P].num == 0.8 && st.v[PK_TOP_K].num == 20 && st.v[PK_MIN_P].num == 0 && st.v[PK_PRESENCE].num == 1.5);
    CHECK_STR(settings_effort(&st), "off");
    settings_free(&st);
    resolve(dir, "qwen4exp", "planner", &st);
    CHECK(st.v[PK_THINK].num == 1 && st.v[PK_TEMP].num == 1.0 && st.v[PK_TOP_P].num == 0.95 && st.v[PK_PRESENCE].num == 0);
    settings_free(&st);
    puts("qwen4exp profile and rendering: done");
}

// Qwen3.6: the rendering stays what it was (one system turn that joins the tools block and the prompt, no effort).
static void qwen35_profile(const char *dir) {
    settings st;
    resolve(dir, "qwen35moe", NULL, &st);
    CHECK(settings_effort(&st) == NULL && st.v[PK_RENDER_TOKENS].str == NULL && st.v[PK_EFFORT_LINE].str == NULL);
    tools_configure(TOOLS_OFF, ".", 0);
    char *w = render(&st, NULL, 1, "Hi", 0);
    CHECK_STR(w, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n");
    free(w);
    w = render(&st, "Be brief.", 1, "Hi", 0);
    CHECK_STR(w, "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n");
    free(w);
    settings_set_num(&st, PK_THINK, 0, "test");
    w = render(&st, NULL, 0, "Hi", 0);
    CHECK_STR(w, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    free(w);
    settings_set_num(&st, PK_THINK, 1, "test");
    tools_configure(TOOLS_AUTO, ".", 0);
    char *block = tools_system_block(&st);
    char err[256];
    w = chat_render_prompt(&st, "Be brief.", block, 1, "Hi", err, sizeof err);
    static const char head[] = "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{";
    CHECK(w && !strncmp(w, head, sizeof head - 1));
    CHECK(w && strstr(w, "</IMPORTANT>\n\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"));
    free(w);
    free(block);
    char *rs[2] = {xstrdup("one"), xstrdup("two")};
    char *t = tools_response_turn(&st, rs, 2);
    CHECK_STR(t, "<|im_start|>user\n<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n</tool_response>");
    free(t);
    free(rs[0]);
    free(rs[1]);
    settings_free(&st);
    puts("qwen35moe profile and rendering: done");
}

// A bad effort setting is refused when the profile is resolved, naming the key.
static void bad_effort(void) {
    char dir[] = "./q43_profile_XXXXXX";
    CHECK(mkdtemp(dir) != NULL);
    static const struct { const char *effort, *off, *line, *want; } cases[] = {
        {"medium", "off", "Reasoning effort is set to {effort}.", "effort 'medium'"},
        {"off", "off", "Reasoning effort is set to {effort}.", "leave it out and set think = off"},
        {"high", "none", "Reasoning effort is set to {effort}.", "chat.effort_off 'none'"},
        {"high", "off", "Effort.", "must contain {effort}"},
    };
    char path[256];
    snprintf(path, sizeof path, "%s/qwen4exp.profile", dir);
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        FILE *f = fopen(path, "w");
        assert(f);
        fprintf(f, "chat.effort_line = %s\nchat.efforts = xhigh, high, low, off\nchat.effort_off = %s\neffort = %s\n", cases[i].line, cases[i].off, cases[i].effort);
        fclose(f);
        gguf_kv kv[1];
        uint8_t d[64];
        gguf g = fake("qwen4exp", kv, d);
        settings st;
        char err[1024] = "";
        const char *dirs[1] = {dir};
        const int rc = profile_resolve(&g, dirs, 1, NULL, NULL, &st, err, sizeof err);
        if (rc == 0 || !strstr(err, cases[i].want)) {
            fprintf(stderr, "case %zu: rc %d, message '%s', wanted '%s'\n", i, rc, err, cases[i].want);
            failures++;
        }
    }
    unlink(path);
    rmdir(dir);
    puts("effort validation: done");
}

// The tokens of a reply, decoded one by one as chat.c does, go to the tool-call parser. Returns the number of calls found.
static int parse_reply(tokenizer *tk, const settings *st, const char *reply, char **name_out) {
    int n;
    int *ids = tokenizer_encode(tk, reply, strlen(reply), &n);
    tool_parser *p = tool_parser_new(st);
    assert(p);
    for (int i = 0; i < n; i++) {
        char piece[512];
        const size_t w = tokenizer_decode(tk, ids[i], piece, sizeof piece);
        tool_parser_feed(p, piece, w);
    }
    tool_parser_finish(p);
    const int count = tool_parser_count(p);
    if (count == 1 && name_out) *name_out = xstrdup(tool_parser_call(p, 0)->name ? tool_parser_call(p, 0)->name : "");
    tool_parser_free(p);
    free(ids);
    return count;
}

static void model_checks(const char *dir, const char *path) {
    gguf *g = gguf_open(path);
    tokenizer *tk = tokenizer_create(g);
    settings st;
    char err[1024];
    const char *dirs[1] = {dir};
    if (profile_resolve(g, dirs, 1, NULL, NULL, &st, err, sizeof err)) die("%s", err);
    tools_configure(TOOLS_AUTO, ".", 0);
    char *arch = gguf_string(g, "general.architecture");
    const int q4 = !strcmp(arch, "qwen4exp");
    free(arch);
    static const char reply[] = "Let me check.<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.c\n</parameter>\n</function>\n</tool_call>";
    char *name = NULL;
    char piece[64];
    if (q4) {
        // Control tokens: without the profile's list the tags vanish from the decoded text and no call is found; with it the call is found and the tags show.
        CHECK(parse_reply(tk, &st, reply, &name) == 0);
        tokenizer_add_render_list(tk, st.v[PK_RENDER_TOKENS].str);
        CHECK(parse_reply(tk, &st, reply, &name) == 1 && name && !strcmp(name, "read_file"));
        free(name);
        const int close = tokenizer_lookup(tk, st.v[PK_THINK_CLOSE].str);
        CHECK(close >= 0 && tokenizer_decode(tk, close, piece, sizeof piece) == strlen("</think>"));
        // The end-of-turn tokens of the profile are in the vocabulary and stay hidden.
        tokenizer_add_stop(tk, "<|im_end|>");
        tokenizer_add_stop(tk, "<|endoftext|>");
        CHECK(tokenizer_is_eog(tk, tokenizer_lookup(tk, "<|im_end|>")));
        CHECK(tokenizer_decode(tk, tokenizer_lookup(tk, "<|im_end|>"), piece, sizeof piece) == 0);
    } else {
        // Qwen3.6: the tags are user-defined tokens, decoded as before with no render list.
        CHECK(st.v[PK_RENDER_TOKENS].str == NULL);
        CHECK(parse_reply(tk, &st, reply, &name) == 1 && name && !strcmp(name, "read_file"));
        free(name);
        CHECK(tokenizer_decode(tk, tokenizer_lookup(tk, "<think>"), piece, sizeof piece) == strlen("<think>"));
        CHECK(!tokenizer_is_control(tk, tokenizer_lookup(tk, "<tool_call>")));
    }
    settings_free(&st);
    tokenizer_free(tk);
    gguf_close(g);
    puts(q4 ? "qwen4exp control tokens and tool-call parsing: done" : "qwen35moe control tokens and tool-call parsing: done");
}

// NemoChonk (Mistral 5 Nano Preview): <s>, optional [SYSTEM_PROMPT], [AVAILABLE_TOOLS], [MODEL_SETTINGS], [INST],
// [THINK], [TOOL_CALLS]name[ARGS]{...}, [TOOL_RESULTS]...[/TOOL_RESULTS] without trailing user suffix.
static void nemochonk_profile(const char *dir) {
    settings st;
    resolve(dir, "nemochonk", NULL, &st);
    CHECK(st.v[PK_TEMP].num == 1.0 && st.v[PK_TOP_P].num == 1.0 && st.v[PK_TOP_K].num == 0 && st.v[PK_MIN_P].num == 0.005 && st.v[PK_PRESENCE].num == 0);
    CHECK(st.v[PK_THINK].num == 1 && st.v[PK_DRAFT_MAX].num == 0);
    CHECK_STR(settings_effort(&st), "high");
    CHECK_STR(st.v[PK_STOP_TOKENS].str, "</s>");
    CHECK_STR(st.v[PK_RENDER_TOKENS].str, "[THINK], [/THINK], [TOOL_CALLS], [ARGS], [TOOL_RESULTS], [/TOOL_RESULTS]");
    CHECK(settings_effort_valid(&st, "low") && settings_effort_valid(&st, "high") && settings_effort_valid(&st, "max"));
    CHECK(!settings_effort_valid(&st, "off") && !settings_effort_valid(&st, "xhigh"));

    tools_configure(TOOLS_OFF, ".", 0);
    char *w = render(&st, NULL, 1, "Hi", 0);
    CHECK_STR(w, "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK]");
    free(w);
    w = render(&st, "Be brief.", 1, "Hi", 0);
    CHECK_STR(w, "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK]");
    free(w);
    w = render(&st, "Be brief.", 0, "Next", 0);
    CHECK_STR(w, "[INST]Next[/INST][THINK]");
    free(w);
    settings_set_num(&st, PK_THINK, 0, "test");
    w = render(&st, NULL, 1, "Hi", 0);
    CHECK_STR(w, "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK][/THINK]");
    free(w);
    settings_set_num(&st, PK_THINK, 1, "test");

    tools_configure(TOOLS_AUTO, ".", 0);
    CHECK(tools_active(&st));
    w = render(&st, "Be brief.", 1, "Hi", 1);
    CHECK(w && strstr(w, "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"));
    CHECK(w && strstr(w, "}}, {\"type\": \"function\""));
    CHECK(w && strstr(w, "}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK]"));
    free(w);

    char *rs[2] = {xstrdup("one"), xstrdup("two")};
    char *t = tools_response_turn(&st, rs, 2);
    CHECK_STR(t, "[TOOL_RESULTS]one[/TOOL_RESULTS][TOOL_RESULTS]two[/TOOL_RESULTS]");
    free(t);
    t = tools_response_turn(&st, rs, 1);
    CHECK_STR(t, "[TOOL_RESULTS]one[/TOOL_RESULTS]");
    free(t);
    free(rs[0]);
    free(rs[1]);

    // Full multi-turn conversation via chat_render_messages
    char err[512];
    const char *t_k1[1] = {"path"}, *t_v1[1] = {"a.c"};
    const char *t_k2[1] = {"text"}, *t_v2[1] = {"hi"};
    chat_call calls[2] = {{.name = "read_file", .k = t_k1, .v = t_v1, .n = 1}, {.name = "search", .k = t_k2, .v = t_v2, .n = 1}};
    chat_message msgs[5] = {
        {.role = "system", .content = "Sys."},
        {.role = "user", .content = "Go."},
        {.role = "assistant", .reasoning = "Plan.", .content = "", .calls = calls, .n_calls = 2},
        {.role = "tool", .content = "res1"},
        {.role = "tool", .content = "res2"},
    };
    const char *tools_list[2] = {"{\"type\": \"function\", \"function\": {\"name\": \"read_file\"}}", "{\"type\": \"function\", \"function\": {\"name\": \"search\"}}"};
    chat_conversation cv = {.msgs = msgs, .n = 5, .tools = tools_list, .n_tools = 2};
    char *m = chat_render_messages(&st, &cv, err, sizeof err);
    CHECK_STR(m, "<s>[SYSTEM_PROMPT]Sys.[/SYSTEM_PROMPT]"
                 "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"read_file\"}}, {\"type\": \"function\", \"function\": {\"name\": \"search\"}}][/AVAILABLE_TOOLS]"
                 "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
                 "[INST]Go.[/INST]"
                 "[THINK]Plan.[/THINK][TOOL_CALLS]read_file[ARGS]{\"path\": \"a.c\"}[TOOL_CALLS]search[ARGS]{\"text\": \"hi\"}</s>"
                 "[TOOL_RESULTS]res1[/TOOL_RESULTS][TOOL_RESULTS]res2[/TOOL_RESULTS]"
                 "[THINK]");
    free(m);

    // Forced tool call in JSON format
    cv.force_call = 1;
    cv.force_name = "read_file";
    m = chat_render_messages(&st, &cv, err, sizeof err);
    CHECK(m && strstr(m, "[THINK][/THINK][TOOL_CALLS]read_file[ARGS]") && !strcmp(m + strlen(m) - strlen("[TOOL_CALLS]read_file[ARGS]"), "[TOOL_CALLS]read_file[ARGS]"));
    free(m);

    // Presets
    settings_free(&st);
    resolve(dir, "nemochonk", "planner", &st);
    CHECK(st.v[PK_THINK].num == 1 && st.v[PK_TEMP].num == 1.0 && st.v[PK_TOP_P].num == 1.0 && st.v[PK_MIN_P].num == 0.005);
    settings_free(&st);
    resolve(dir, "nemochonk", "chat", &st);
    CHECK(st.v[PK_THINK].num == 0 && st.v[PK_TEMP].num == 0.7 && st.v[PK_TOP_P].num == 0.95 && st.v[PK_MIN_P].num == 0.005);
    settings_free(&st);
    puts("nemochonk profile and rendering: done");
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) {
        fprintf(stderr, "usage: test_chat_render PROFILES_DIR [MODEL.gguf]\n");
        return 2;
    }
    if (argc == 2) {
        qwen4_profile(argv[1]);
        qwen35_profile(argv[1]);
        nemochonk_profile(argv[1]);
        bad_effort();
    } else {
        model_checks(argv[1], argv[2]);
    }
    if (failures) {
        fprintf(stderr, "%d checks failed\n", failures);
        return 1;
    }
    puts("chat render: PASS");
    return 0;
}
