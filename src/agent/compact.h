// /compact: which part of a conversation is summarised, and the checks of a summary (docs/dev/agent.md, "Compacting").
// A turn begins with a message of the user that is no note of the program (a note begins with "[sluice-agent]").
#ifndef SLUICE_AGENT_COMPACT_H
#define SLUICE_AGENT_COMPACT_H

#include <stddef.h>

#include "request.h"

#define COMPACT_SUMMARY_MAX 16384  // bytes of a summary
#define COMPACT_KEEP_MAX 50        // the most turns /compact can be told to keep

// The prompts of the user in the conversation.
size_t compact_turns(const chat_message *m, size_t n);
// Where the last `keep` turns begin: the index of the first message of the turn, which is always a message of the user, so that
// a call of the model and its results are never parted. 0 when the conversation has no more than `keep` turns.
size_t compact_cut(const chat_message *m, size_t n, int keep);
// Tokens, by the rule of thumb of four bytes to one, plus a few for the frame of each message.
size_t compact_estimate(const chat_message *m, size_t n);
// "850", "1.8K", "12.3K", "250K"
void compact_format_tokens(size_t tokens, char *out, size_t n);
// 0 if the text is a summary that may be used: valid UTF-8, not empty, at most COMPACT_SUMMARY_MAX bytes. Else -1 with the reason.
int compact_summary_ok(const char *text, char *err, size_t errn);

// The message that holds a summary begins with this.
#define COMPACT_HEAD "[sluice-agent] Summary of the earlier part of this conversation. The messages that it sums up are not there any more:\n"
// The contexts that are believed: from a server's list or from --context-tokens.
#define COMPACT_CONTEXT_MIN 256
#define COMPACT_CONTEXT_MAX 16000000
int compact_context_ok(long long tokens);
// The estimate of the conversation after the compaction: the summary (with its head) and the messages from `cut` on.
size_t compact_estimate_after(const chat_message *m, size_t n, size_t cut, const char *summary);
// 1 if the summary makes the conversation shorter than it is (the estimate after is less than the estimate before).
int compact_shrinks(const chat_message *m, size_t n, size_t cut, const char *summary);
// The room that a request is given for its answer: --max-tokens, else an eighth of the context and at most 1024; never more than
// half the context.
long long compact_reserve(long long limit, long max_tokens);
// 1 if a "length" end came from the context and not from --max-tokens. detail: sluice_finish_detail or "". prompt and completion:
// the server's usage, -1 if it did not say. limit: the context, 0 if not known
// (then only a detail counts).
int compact_limit_cut(const char *detail, long max_tokens, long long prompt, long long completion, long long limit);
// 1 if `used` tokens are at least `percent` of `limit`: without an overflow, whatever the numbers.
int compact_over_share(size_t used, long long limit, int percent);

#endif
