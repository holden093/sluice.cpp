// The system prompt: a file per model (docs/dev/agent.md, "The system prompt"), and the one that ships.
#ifndef SLUICE_AGENT_PROMPT_H
#define SLUICE_AGENT_PROMPT_H

#include <stddef.h>

// The text of a prompt file: blank lines and # comments, then one [system] section whose lines are the prompt (leading and
// trailing blank lines dropped). 0 with the prompt malloc'd in *out, or -1 with the reason in err (it starts with name).
int agent_prompt_parse(const char *text, size_t n, const char *name, char **out, char *err, size_t errn);

// The prompt to send. file: the one the user named, or NULL. Otherwise MODEL.prompt, then default.prompt, in the folders
// listed in the document; if neither is anywhere, the built-in copy of default.prompt, and note says so in one line (else
// note is empty). 0 with the prompt malloc'd in *out, or -1 with the reason in err.
int agent_prompt_load(const char *model, const char *file, char **out, char *note, size_t notn, char *err, size_t errn);

// default.prompt as it was when the program was built (the text between its [system] line and the end).
const char *agent_prompt_builtin(void);

// The file the last agent_prompt_load took the prompt from, or "built-in".
const char *agent_prompt_source(void);

// The text of a file: its [system] section, and its [compact] section if it has one (NULL). Both malloc'd. 0, or -1 with the reason.
int agent_prompt_parse_sections(const char *text, size_t n, const char *name, char **system, char **compact, char *err, size_t errn);
// The instruction of /compact: the [compact] section of the file the prompt came from, else that of the built-in default.prompt.
const char *agent_prompt_compact(void);
const char *agent_prompt_builtin_compact(void);

// The text of a file with its sections [system], [persona] and [compact] (each at most once, any order). A section that is not in
// the file is NULL; [system] may be missing when another section is there (the shipped safety rules are then used). 0, or -1.
int agent_prompt_parse_all(const char *text, size_t n, const char *name, char **system, char **persona, char **compact, char *err, size_t errn);
// The persona of the file the prompt came from, else that of the built-in default.prompt.
const char *agent_prompt_persona(void);
const char *agent_prompt_builtin_persona(void);
// The system prompt to send: the safety rules, and after them (a blank line between) the persona if `persona` is not 0. malloc'd.
char *agent_prompt_with_persona(const char *system, int persona);

#endif
