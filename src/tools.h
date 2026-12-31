#pragma once
#include "profile.h"

#include <stddef.h>

// Tool calling (U3, docs/dev/tools-calling.md): the call format is data in the model's profile (keys tool.*), the parser is streaming, and four read-only tools
// (list_dir, read_file, find_files, search) work inside one root directory. Nothing here prints or reads the terminal; chat.c drives it and the UIs ask the user.
// Shared with the server plan (H4): the parser and the tool-list rendering do not depend on the interactive modes.

#define TOOL_MAX_ARGS 8

typedef struct {
    char *name;                   // NULL when the call is malformed
    char *k[TOOL_MAX_ARGS], *v[TOOL_MAX_ARGS];
    int n;
    char *error;                  // NULL, or why the call is malformed (a model error: it is fed back as the result)
    char *raw;                    // the text of the whole call, tags included
    size_t start, end;            // where raw lies in the text that was fed (end: one past it)
} tool_call;

const char *tool_arg(const tool_call *c, const char *name); // NULL when absent
void tool_call_free(tool_call *c);

// ---- the streaming parser (one per reply; text the model wrote outside its thinking)
typedef struct tool_parser tool_parser;
tool_parser *tool_parser_new(const settings *st); // NULL when the profile has no complete tool.* set
void tool_parser_free(tool_parser *p);
void tool_parser_reset(tool_parser *p);
void tool_parser_feed(tool_parser *p, const char *text, size_t n); // any split of the text, down to single bytes
void tool_parser_finish(tool_parser *p);                           // the reply ended: an unterminated call becomes a malformed one
int tool_parser_count(const tool_parser *p);
// The length of the fed text that cannot belong to a call: up to the open call, else up to a partial call opener at the end.
size_t tool_parser_safe(const tool_parser *p);
const tool_call *tool_parser_call(const tool_parser *p, int i);

// ---- configuration (set once by main.c; the interactive modes read it)
typedef enum { TOOLS_OFF, TOOLS_ASK, TOOLS_AUTO } tools_mode;
void tools_configure(tools_mode mode, const char *root, int max_calls); // root NULL: the working directory; max_calls < 1: the default (8)
const char *tools_root(void);      // the resolved root, "" when the directory cannot be resolved
int tools_max_calls(void);
int tool_is_json(const settings *st); // 1 when the profile selects JSON tool-call formatting (tool.format = json)
int tools_active(const settings *st); // mode is not off and the profile supports tools (tool.supported = on and every tool.* key present)

// The text that follows the system prefix of the first turn: tool.system_head, one tool.item_prefix + JSON per tool, tool.system_tail. malloc'd; NULL when tools are not active.
char *tools_system_block(const settings *st);
// The user turn that carries the results: response_turn + (response_open + result + response_close)... ; chat.user_suffix is added by the caller. malloc'd.
char *tools_response_turn(const settings *st, char *const *results, int n);

// ---- running a call
typedef enum { TV_ALLOW, TV_ASK, TV_REFUSE } tool_verdict;
// What a call's own target needs the user to approve: TA_HIDDEN (a part of its path starts with '.'), TA_SECRET (a part matches the secret lists, or .git/config). An approval opens
// that target and nothing else: entries found below it by a listing or a walk are judged again by their full path.
enum { TA_HIDDEN = 1, TA_SECRET = 2 };
// Decides what the user must be asked. TV_REFUSE: never allowed (outside the root, whether the path exists or not). TV_ASK: the target is hidden or secret, or every call in ask mode asks.
// why: a short reason for the user; cls: the class "tool:kind" an "always" answer remembers; *need: the TA_* bits an approval of this call opens (0 when the call asks only because of
// the ask mode: a yes then opens nothing that auto mode keeps closed).
tool_verdict tools_check(const tool_call *c, char *why, size_t why_n, char *cls, size_t cls_n, int *need);
// Runs the call. allow: the TA_* bits the user approved (from tools_check's need); the call checks its own target again at run time and refuses one that needs more (a path
// that changed between the check and the open). Files are opened from a descriptor of the root with O_NOFOLLOW on every component, so a symlink swapped in meanwhile is not followed.
// Returns the result text, malloc'd; errors are results ("error: ..."). *cut: the result was cut.
char *tools_execute(const tool_call *c, int allow, int *cut);
// ---- the path rules and the tool list, for sluice-agent (src/agent/paths.c): the very functions that the read tools use
typedef struct { char *abs; const char *rel; int need; } tools_rpath; // abs: malloc'd; rel points into it; need: TA_* bits
// 0: resolved inside the root; -1: no such file (err says why); -2: outside the root.
int tools_resolve(const char *arg, tools_rpath *r, char *err, size_t en);
int tools_need_of_rel(const char *rel);                     // the TA_* bits of a path relative to the root
int tools_lexical(const char *cand, char *out, size_t n);   // the lexical form of a path; 0 when it goes above the filesystem root
int tools_under(const char *path, const char *root);        // path is the root or inside it
int tools_open_beneath(const char *rel, int flags);         // opens rel from a descriptor of the root, O_NOFOLLOW on every component; -1 on failure
char *tools_json(const char *name);                         // the JSON definition of one tool (malloc'd), NULL for an unknown name
// A one-line summary for the UI: "read_file path=src/term.c start_line=10".
void tools_describe(const tool_call *c, char *out, size_t n);
