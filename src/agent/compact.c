// /compact: the cut, the estimate and the checks (docs/dev/agent.md, "Compacting").
#include "compact.h"

#include <stdio.h>
#include <string.h>

static int is_note(const chat_message *m) { return m->content && !strncmp(m->content, "[sluice-agent]", 14); }

// the first message of a turn: a prompt of the user, not a note of the program
static int is_prompt(const chat_message *m) { return !strcmp(m->role, "user") && !is_note(m); }

size_t compact_turns(const chat_message *m, size_t n) {
    size_t turns = 0;
    for (size_t i = 0; i < n; i++) turns += is_prompt(&m[i]);
    return turns;
}

size_t compact_cut(const chat_message *m, size_t n, int keep) {
    if (keep < 1) keep = 1;
    if (compact_turns(m, n) <= (size_t)keep) return 0;
    int seen = 0;
    for (size_t i = n; i-- > 0;)
        if (is_prompt(&m[i]) && ++seen == keep) return i;
    return 0;
}

// bytes of messages: a few for the frame of each, then what they hold
static size_t bytes_of(const chat_message *m, size_t n) {
    size_t bytes = 0;
    for (size_t i = 0; i < n; i++) {
        bytes += 16;  // the frame of a message
        bytes += m[i].content ? strlen(m[i].content) : 0;
        bytes += m[i].reasoning ? strlen(m[i].reasoning) : 0;
        for (size_t k = 0; k < m[i].n_calls; k++)
            bytes += strlen(m[i].calls[k].name) + strlen(m[i].calls[k].arguments);
    }
    return bytes;
}

size_t compact_estimate(const chat_message *m, size_t n) { return (bytes_of(m, n) + 3) / 4; }

size_t compact_estimate_after(const chat_message *m, size_t n, size_t cut, const char *summary) {
    return (bytes_of(m + cut, n - cut) + 16 + strlen(COMPACT_HEAD) + strlen(summary) + 3) / 4;
}

int compact_shrinks(const chat_message *m, size_t n, size_t cut, const char *summary) {
    return compact_estimate_after(m, n, cut, summary) < compact_estimate(m, n);
}

int compact_context_ok(long long tokens) { return tokens >= COMPACT_CONTEXT_MIN && tokens <= COMPACT_CONTEXT_MAX; }

int compact_over_share(size_t used, long long limit, int percent) {
    if (limit <= 0 || percent <= 0) return 0;
    return (unsigned __int128)used * 100 >= (unsigned __int128)limit * (unsigned)percent;  // no overflow whatever the numbers
}

long long compact_reserve(long long limit, long max_tokens) {
    const long long room = max_tokens > 0 ? max_tokens : limit / 8 < 1024 ? limit / 8 : 1024;
    return room < limit / 2 ? room : limit / 2;
}

int compact_limit_cut(const char *detail, long max_tokens, long long prompt, long long completion, long long limit) {
    if (*detail) return 1;
    if (max_tokens > 0 && completion >= max_tokens) return 0;  // cut where it was asked to
    // a server has limits of its own: a cut far below the context is one of those, and a compaction would not help
    if (limit <= 0) return 0;  // no context is known: nothing says that it was full
    if (prompt < 0 || completion < 0) return 1;
    return prompt >= limit / 2 || completion >= limit / 2 - prompt;
}

void compact_format_tokens(size_t tokens, char *out, size_t n) {
    if (tokens < 1000)
        snprintf(out, n, "%zu", tokens);
    else if (tokens < 100000)
        snprintf(out, n, "%.1fK", (double)tokens / 1000);
    else
        snprintf(out, n, "%zuK", tokens / 1000);
}

static int valid_utf8(const unsigned char *s) {
    while (*s) {
        int len = *s < 0x80 ? 1 : *s >= 0xf0 && *s <= 0xf4 ? 4 : *s >= 0xe0 && *s < 0xf0 ? 3 : *s >= 0xc2 && *s < 0xe0 ? 2 : 0;
        if (!len) return 0;
        for (int i = 1; i < len; i++)
            if ((s[i] & 0xc0) != 0x80) return 0;
        if (len == 3 && s[0] == 0xe0 && s[1] < 0xa0) return 0;
        if (len == 3 && s[0] == 0xed && s[1] >= 0xa0) return 0;
        if (len == 4 && ((s[0] == 0xf0 && s[1] < 0x90) || (s[0] == 0xf4 && s[1] >= 0x90))) return 0;
        s += len;
    }
    return 1;
}

int compact_summary_ok(const char *text, char *err, size_t errn) {
    if (!valid_utf8((const unsigned char *)text)) return snprintf(err, errn, "the summary is not valid UTF-8 text"), -1;
    if (strspn(text, " \t\r\n") == strlen(text)) return snprintf(err, errn, "the summary is empty"), -1;
    if (strlen(text) > COMPACT_SUMMARY_MAX) return snprintf(err, errn, "the summary is longer than %d bytes", COMPACT_SUMMARY_MAX), -1;
    return 0;
}
