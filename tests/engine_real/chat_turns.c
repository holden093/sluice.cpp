// M2p-c: the replies of chat.c's own turns (chat_new, chat_run_turn, as the CLI's --tui drives them), greedy and with thinking off, as the reference for the server's multi-turn answers
// (test_server_bin.py). Usage: chat_turns MODEL N_PREDICT MESSAGE...   one line per turn: the reply's bytes in hex ("-" for none), then 1 if the reply's text tokenizes back to the generated
// tokens (only then can a client send it back and the template render the same tokens), else 0.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat.h"
#include "engine_open.h"
#include "sampler.h"
#include "util.h"

typedef struct { char buf[8192]; size_t n; } sink;
static void on_token(void *u, const char *piece, size_t n, int hidden) { (void)hidden; sink *s = u; if (s->n + n < sizeof s->buf) { memcpy(s->buf + s->n, piece, n); s->n += n; } }
static void on_message(void *u, chat_msg_kind k, const char *text) { (void)u; (void)k; fputs(text, stderr); }
static void on_reply_end(void *u) { (void)u; }

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: chat_turns MODEL N_PREDICT MESSAGE...\n"); return 2; }
    char err[400];
    engine_open_opts oo = {.model = argv[1], .no_config = 1, .n_ctx = 1024, .n_ubatch = 16, .n_threads = 2, .given = 1u << PK_THINK, .flag = {[PK_THINK] = 0}};
    engine_open_result r;
    if (engine_open(&oo, &r, err, sizeof err)) { fprintf(stderr, "engine_open: %s\n", err); return 1; }
    const int nv = model_n_vocab(r.m);
    float *logits = xaligned((size_t)nv * 4);
    sampler_scored *sbuf = xmalloc((size_t)nv * sizeof *sbuf);
    sampler smp;
    sampler_init(&smp, 0, 0, 0, 1);
    repl_cfg c = {.m = r.m, .tk = r.tk, .smp = &smp, .sbuf = sbuf, .logits = logits, .st = &r.st, .n_ctx = r.n_ctx, .n_ubatch = r.n_ubatch, .n_predict = atoi(argv[2])};
    sink out = {0};
    chat_ui ui = {.u = &out, .token = on_token, .message = on_message, .reply_end = on_reply_end};
    tools_configure(TOOLS_OFF, NULL, 0);
    chat *ch = chat_new(&c, &ui);
    int n_suf = 0;
    free(tokenizer_encode(r.tk, r.st.v[PK_ASSISTANT_SUFFIX].str, strlen(r.st.v[PK_ASSISTANT_SUFFIX].str), &n_suf));
    for (int i = 3; i < argc; i++) {
        out.n = 0;
        chat_run_turn(ch, argv[i]);
        const chat_usage u = chat_last_usage(ch);
        int nh, nre = 0;
        const int *h = model_history(r.m, &nh);
        int *re = tokenizer_encode(r.tk, out.buf, out.n, &nre);
        const int same = nre == u.completion_tokens && !memcmp(re, h + nh - n_suf - nre, (size_t)nre * sizeof *re);
        free(re);
        for (size_t k = 0; k < out.n; k++) printf("%02x", (unsigned char)out.buf[k]);
        printf("%s %d\n", out.n ? "" : "-", same);
    }
    chat_free(ch);
    sampler_free(&smp);
    free(sbuf);
    free(logits);
    engine_open_close(&r);
    return 0;
}
