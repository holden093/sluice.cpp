// The tools the model can ask for: their declarations, and one call from its JSON arguments to the result that goes back
// and the words of its card. read_file and search are sluice's read tools (src/tools.c) with their path rules; edit_file and
// run_command are declared and answered "not available yet". No screen code.
#ifndef SLUICE_AGENT_TOOLRUN_H
#define SLUICE_AGENT_TOOLRUN_H

#define TOOL_ROUNDS_DEFAULT 20  // of tool calls in one turn
#define TOOL_ROUNDS_MAX 1000
#define TOOL_SECONDS 60         // a call that takes longer is ended

// The "tools" array of a request, as JSON. malloc'd; NULL without memory.
char *agent_tools_json(void);

typedef struct {
    char *result;      // what the model gets: valid UTF-8; a failure begins with "error: ". malloc'd, NULL without memory
    char title[300];   // the card: what was asked, in the model's words (not safe to print as it is)
    char note[300];    // why it failed, or how many matches; "" for none
    int failed;
    long first, last;  // the lines read, 0 for none
    long ms;           // the time it took, -1 if it did not run
} tool_outcome;

// Runs one call in a child process. stop is asked at least every 50 ms; nonzero kills the call.
void tool_run(const char *name, const char *arguments, int (*stop)(void *), void *user, tool_outcome *out);
// The outcome of a call that is not run at all; why says why.
void tool_skip(const char *name, const char *arguments, const char *why, tool_outcome *out);

#endif
