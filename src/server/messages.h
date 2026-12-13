// The answers of POST /v1/messages (Anthropic's Messages API): the same engine events as the OpenAI front end, written in
// Anthropic's shapes. api.c keeps the turn, the queue and cancel; this file only translates.
//
// An answer is a list of content blocks (thinking, text, tool_use). A new block starts when the kind of piece changes or a
// new tool call begins; the previous one is then closed for good.
#ifndef SLUICE_SERVER_MESSAGES_H
#define SLUICE_SERVER_MESSAGES_H

#include <stddef.h>
#include <stdint.h>

#include "engine.h"
#include "server.h"

typedef enum { MSG_NONE, MSG_THINKING, MSG_TEXT, MSG_TOOL } msg_kind;

typedef struct {
    msg_kind kind;
    char *name;  // MSG_TOOL: the function
    char *text;  // the thinking, the text, or the arguments
    size_t len, cap;
} msg_block;

typedef struct {
    int stream;
    const char *model;  // as requested
    char id[40];        // "msg_..."
    int64_t prompt_tokens, cached_tokens;  // from ENG_PROMPT, then from ENG_DONE
    int blocks;                            // started so far
    msg_kind open;                         // the kind of the last block
    int tool_index;                        // of the open call
    msg_block *list;                       // the blocks, without a stream
} msg_answer;

// All return 0, or -1 if the client cannot take it, memory is short or the engine's events are out of order (the turn is
// then to be cancelled).
// Sends message_start; the stream has just begun.
int msg_start(msg_answer *m, srv_conn *c);
// An ENG_REASONING, ENG_CONTENT or ENG_TOOL_CALL event.
int msg_piece(msg_answer *m, srv_conn *c, const engine_event *ev);
// Ends the answer, streamed or not.
int msg_done(msg_answer *m, srv_conn *c, const engine_event *ev);
// A failure after the stream began: an "error" event, then the end of the stream.
void msg_fail_stream(srv_conn *c, int status, const char *message);
void msg_free(msg_answer *m);

#endif
