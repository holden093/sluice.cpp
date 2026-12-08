// The answers of POST /v1/messages (Anthropic's Messages API): the same engine events as the OpenAI front end, written in
// Anthropic's shapes. api.c keeps the turn, the queue and cancel; this file only translates.
#ifndef SLUICE_SERVER_MESSAGES_H
#define SLUICE_SERVER_MESSAGES_H

#include <stddef.h>
#include <stdint.h>

#include "engine.h"
#include "server.h"

typedef struct {
    int stream;
    const char *model;  // as requested
    char id[40];
    int64_t prompt_tokens, cached_tokens;  // from ENG_PROMPT, then from ENG_DONE
    int block_open;                        // the stream's text block
    char *text;                            // the whole answer, without a stream
    size_t len, cap;
} msg_answer;

// All return 0, or -1 if the client cannot take it or memory is short (the turn is then to be cancelled).
// Sends message_start; the stream has just begun.
int msg_start(msg_answer *m, srv_conn *c);
// A piece of the answer's text.
int msg_text(msg_answer *m, srv_conn *c, const char *text);
// Ends the answer, streamed or not.
int msg_done(msg_answer *m, srv_conn *c, const engine_event *ev);
// A failure after the stream began: an "error" event, then the end of the stream.
void msg_fail_stream(srv_conn *c, int status, const char *message);
void msg_free(msg_answer *m);

#endif
