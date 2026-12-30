// M2p-a: the tokens that the real engine renders for a whole conversation (chat_render_messages, through engine_tokenize) equal the tokens that chat.c's own turns feed the model for the same
// two-turn conversation (chat_new, chat_run_turn with callbacks, as the CLI's --tui drives them), on both synthetic models; and the per-turn usage of chat_run_turn is in tokens.
// The model is random, so its reply is bytes: the first user message of a list is used for which the greedy reply is valid UTF-8 that tokenizes back to the generated tokens
// (only then can a client send it back and the template render the same tokens). Usage: test_chat_parity WORKDIR
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "chat.h"
#include "engine_real.h"
#include "sampler.h"
#include "util.h"
#define bytes sg_bytes
#include "synth_gguf.h"
#undef bytes
#include "synth_qwen4.h"

#define CHECK(x, ...) \
    do { \
        if (!(x)) { \
            printf("FAIL line %d: %s ", __LINE__, #x); \
            printf("" __VA_ARGS__); \
            printf("\n"); \
            exit(1); \
        } \
    } while (0)

typedef struct { char buf[8192]; size_t n; } sink;
static void on_token(void *u, const char *piece, size_t n, int hidden) { (void)hidden; sink *s = u; if (s->n + n < sizeof s->buf) { memcpy(s->buf + s->n, piece, n); s->n += n; s->buf[s->n] = 0; } }
static void on_message(void *u, chat_msg_kind k, const char *text) { (void)u; (void)k; fputs(text, stderr); }
static void on_reply_end(void *u) { (void)u; }

static int valid_utf8(const char *s, size_t n) {
    for (size_t i = 0; i < n;) {
        const unsigned char c = (unsigned char)s[i];
        const size_t l = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (!l || i + l > n) return 0;
        for (size_t k = 1; k < l; k++) if (((unsigned char)s[i + k] & 0xC0) != 0x80) return 0;
        i += l;
    }
    return 1;
}

static void next_ev(engine *e, engine_event *ev) {
    while (!engine_next(e, ev)) usleep(2000);
}

static void tokens_of(engine *e, const engine_request *r, engine_token **t, int64_t *n) {
    CHECK(!engine_tokenize(e, r, 7), "tokenize refused");
    engine_event ev;
    do next_ev(e, &ev);
    while (ev.type != ENG_TOKENS);
    CHECK(ev.n_tokens > 0, "tokenize failed: %s", ev.error_message ? ev.error_message : "");
    *t = malloc((size_t)ev.n_tokens * sizeof **t);
    memcpy(*t, ev.tokens, (size_t)ev.n_tokens * sizeof **t);
    *n = ev.n_tokens;
}

int main(int argc, char **argv) {
    CHECK(argc == 2, "usage: test_chat_parity WORKDIR");
    const char *work = argv[1];
    mkdir(work, 0777);
    static const char *const prompts[] = {"hello there", "what is this?", "say something", "tell me more", "describe the sky", "count to ten", "and so on", "why not", "how many", "list them all", "good day", "an example please",
                                          "once upon a time", "which one", "no way", "do it again", "1 2 3 4 5", "yes or no", "write a poem", "the end"};
    for (int split = 1; split >= 0; split--) {
        char path[600], err[400];
        if (split) q4write(work, "parity_q4", &(q4opts){.vocab_text = 1}, path, NULL);
        else {
            snprintf(path, sizeof path, "%s/parity_q4_single.gguf", work);
            cfg k = {.n_layer = 4, .n_expert = 6, .n_used = 3, .H = 8, .HK = 2, .Dh = 32, .salt = 5, .D = 64, .F = 32, .Fs = 32, .vocab_text = 1};
            write_model(path, &k);
        }
        engine_real_options o = {.tokenize_threads = 2};
        o.open = (engine_open_opts){.model = path, .no_config = 1, .n_ctx = 1024, .n_ubatch = 16, .n_threads = 2, .given = 1u << PK_CACHE_MIB, .flag = {[PK_CACHE_MIB] = 64}};
        engine *e = engine_real_create(&o, err, sizeof err);
        CHECK(e, "engine_real_create: %s", err);
        // the chat side: its own instance of the model, thinking off (--think off)
        engine_open_opts oo = o.open;
        oo.given |= 1u << PK_THINK;
        oo.flag[PK_THINK] = 0;
        engine_open_result r;
        CHECK(!engine_open(&oo, &r, err, sizeof err), "engine_open: %s", err);
        const int nv = model_n_vocab(r.m);
        float *logits = xaligned((size_t)nv * 4);
        sampler_scored *sbuf = xmalloc((size_t)nv * sizeof *sbuf);
        sampler smp;
        sampler_init(&smp, 0, 0, 0, 1);
        repl_cfg c = {.m = r.m, .tk = r.tk, .smp = &smp, .sbuf = sbuf, .logits = logits, .st = &r.st, .n_ctx = r.n_ctx, .n_ubatch = r.n_ubatch, .n_predict = 2};
        sink out = {0};
        chat_ui ui = {.u = &out, .token = on_token, .message = on_message, .reply_end = on_reply_end};
        tools_configure(TOOLS_OFF, NULL, 0); // the CLI does this without --tools: no tools block in the first prompt
        chat *ch = chat_new(&c, &ui);
        int n_suf = 0;
        free(tokenizer_encode(r.tk, r.st.v[PK_ASSISTANT_SUFFIX].str, strlen(r.st.v[PK_ASSISTANT_SUFFIX].str), &n_suf));
        int found = 0;
        for (size_t t = 0; t < sizeof prompts / sizeof *prompts && !found; t++) {
            chat_new_conversation(ch);
            out.n = 0;
            out.buf[0] = 0;
            chat_run_turn(ch, prompts[t]);
            const chat_usage u1 = chat_last_usage(ch);
            int nh1;
            const int *h1 = model_history(r.m, &nh1);
            // the usage of the turn, in tokens
            CHECK(u1.passes == 1 && u1.cached_tokens == 0 && u1.completion_tokens >= 0 && u1.completion_tokens <= 2, "usage of turn 1: %ld cached, %ld completion, %d passes", u1.cached_tokens, u1.completion_tokens, u1.passes);
            CHECK(u1.prompt_tokens + u1.completion_tokens + n_suf == nh1, "usage of turn 1: prompt %ld + completion %ld + suffix %d != %d tokens in the model", u1.prompt_tokens, u1.completion_tokens, n_suf, nh1);
            if (u1.completion_tokens < 1 || out.n < 1 || !valid_utf8(out.buf, out.n)) continue; // a reply of text
            int nre = 0;
            int *re = tokenizer_encode(r.tk, out.buf, out.n, &nre);
            const int same = nre == u1.completion_tokens && !memcmp(re, h1 + u1.prompt_tokens, (size_t)nre * sizeof *re);
            free(re);
            if (!same) continue;
            found = 1;
            char reply[8192];
            snprintf(reply, sizeof reply, "%s", out.buf);
            // turn 2, then the conversation as the engine renders it
            out.n = 0;
            chat_run_turn(ch, "and then?");
            const chat_usage u2 = chat_last_usage(ch);
            int nh2;
            const int *h2 = model_history(r.m, &nh2);
            const int n_b = nh2 - (int)u2.completion_tokens - n_suf;
            CHECK(u2.passes == 1 && u2.cached_tokens == nh1 && u2.prompt_tokens == n_b, "usage of turn 2: %ld cached (want %d), prompt %ld (want %d), %d passes", u2.cached_tokens, nh1, u2.prompt_tokens, n_b, u2.passes);
            engine_message m[] = {{.role = "user", .content = prompts[t]}, {.role = "assistant", .content = reply}, {.role = "user", .content = "and then?"}};
            engine_request rq = {.messages = m, .n_messages = 3, .enable_thinking = 0, .tool_choice = ENG_TOOL_AUTO};
            engine_token *tb;
            int64_t nb;
            tokens_of(e, &rq, &tb, &nb);
            CHECK(nb == n_b, "the engine's render has %lld tokens, chat.c's turns fed %d before the second reply", (long long)nb, n_b);
            int64_t d = 0;
            while (d < nb && tb[d] == h2[d]) d++;
            CHECK(d == nb, "the engine's tokens differ from chat.c's at token %lld of %lld", (long long)d, (long long)nb);
            // the first turn alone
            engine_request r1 = {.messages = m, .n_messages = 1, .enable_thinking = 0, .tool_choice = ENG_TOOL_AUTO};
            engine_token *t1;
            int64_t n1;
            tokens_of(e, &r1, &t1, &n1);
            CHECK(n1 == u1.prompt_tokens && !memcmp(t1, h1, (size_t)n1 * sizeof *t1), "the engine's render of the first message differs from chat.c's first prompt (%lld tokens, chat.c %ld)", (long long)n1, u1.prompt_tokens);
            { // a turn whose render fails (the profile has no user prefix) leaves a zero usage, nothing of the turn before
                char *keep = r.st.v[PK_USER_PREFIX].str;
                r.st.v[PK_USER_PREFIX].str = NULL;
                chat_run_turn(ch, "x");
                r.st.v[PK_USER_PREFIX].str = keep;
                const chat_usage uz = chat_last_usage(ch);
                CHECK(uz.prompt_tokens == 0 && uz.cached_tokens == 0 && uz.completion_tokens == 0 && uz.passes == 0, "usage after a refused render: %ld prompt, %ld cached, %ld completion, %d passes", uz.prompt_tokens, uz.cached_tokens, uz.completion_tokens, uz.passes);
            }
            printf("%s: parity ok on '%s' (first prompt %lld tokens, two turns %lld tokens before the second reply, reply '%s')\n", split ? "qwen4exp" : "qwen4exp (single-file)", prompts[t], (long long)n1, (long long)nb, reply);
            free(tb);
            free(t1);
        }
        CHECK(found, "no message of the list gave a reply that is valid text for the %s model", split ? "qwen4exp" : "qwen4exp (single-file)");
        chat_free(ch);
        sampler_free(&smp);
        free(sbuf);
        free(logits);
        engine_open_close(&r);
        engine_destroy(e);
    }
    printf("ok\n");
    return 0;
}
