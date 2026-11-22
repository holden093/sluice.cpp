#pragma once
#include "gguf.h"

#include <stdio.h>

// Model profiles: data files, `key = value` lines, `#` comments, `[preset NAME]` sections (profiles/, docs/runbook.md section 12).
// Settings are layered (the more specific wins): neutral built-in fallback, architecture profile, the GGUF's general.sampling.*,
// per-model profile, then a preset (the architecture profile's section, then the per-model profile's section of the same name),
// then the command line (main.c sets those with settings_set_num). Every value keeps the name of the layer it came from.

enum {
    PK_TEMP, PK_TOP_K, PK_TOP_P, PK_MIN_P, PK_PRESENCE, PK_DRAFT_MAX, PK_CACHE_MIB, PK_THINK, // numbers; PK_THINK is 1 (on) or 0 (off)
    PK_N_NUM,
    PK_USER_PREFIX = PK_N_NUM, PK_USER_SUFFIX, PK_ASSISTANT_PREFIX, PK_THINK_ON, PK_THINK_OFF, PK_STOP_TOKENS, PK_SYSTEM_PREFIX, PK_SYSTEM_SUFFIX, PK_ASSISTANT_SUFFIX, PK_THINK_CLOSE,
    // tool calling (src/tools.c, docs/dev/tools-calling.md): strings, never in presets
    PK_TOOL_SUPPORTED, PK_TOOL_SYSTEM_HEAD, PK_TOOL_ITEM_PREFIX, PK_TOOL_SYSTEM_TAIL, PK_TOOL_SYSTEM_JOIN, PK_TOOL_CALL_OPEN, PK_TOOL_CALL_CLOSE, PK_TOOL_FUNCTION_OPEN,
    PK_TOOL_FUNCTION_CLOSE, PK_TOOL_PARAM_OPEN, PK_TOOL_PARAM_CLOSE, PK_TOOL_NAME_END, PK_TOOL_RESPONSE_TURN, PK_TOOL_RESPONSE_OPEN, PK_TOOL_RESPONSE_CLOSE, // strings, never in presets
    PK_N
};

typedef struct {
    int set;
    double num;
    char *str;
    char src[400];
} setting;

typedef struct {
    setting v[PK_N];
} settings;

typedef struct profile profile;

const char *profile_key_name(int key);

// Parses profile text. NAME labels the text in errors, which read "NAME:LINE: message" (written to err; NULL is returned).
profile *profile_parse(const char *text, const char *name, char *err, size_t errsz);
void profile_free(profile *p);
int profile_n_presets(const profile *p);
const char *profile_preset_name(const profile *p, int i);
int profile_find_preset(const profile *p, const char *name); // index, or -1
// The presets of the architecture profile that profile_resolve parsed last (the names -P and /preset accept); NULL for an index out of range.
int profile_resolved_n_presets(void);
const char *profile_resolved_preset_name(int i);

// The neutral fallbacks: temp 1, top_k 0 (off), top_p 1, min_p 0, presence 0, draft_max 0, cache_mib 6144, think on. No strings.
void settings_init(settings *st);
void settings_free(settings *st);
void settings_set_num(settings *st, int key, double v, const char *src);
// Applies a profile's top-level keys (preset -1) or one of its preset sections. The source reads "FILE [default]" or "FILE [preset NAME]".
void settings_apply(settings *st, const profile *p, int preset, const char *file);
// Applies general.sampling.top_k / top_p / min_p / temp when the GGUF has them.
void settings_apply_gguf(settings *st, const gguf *g);

// Resolves all layers for a model: the architecture profile <dir>/<general.architecture>.profile from the first of dirs that has it,
// then <dir>/<arch>/<name>.profile for the first of basename-finetune, basename, size_label that exists. preset may be NULL.
// Returns 0, or -1 with a message in err (a missing architecture profile, a parse error, an unknown preset with the available ones).
int profile_resolve(const gguf *g, const char *const *dirs, int n_dirs, const char *preset, settings *st, char *err, size_t errsz);
// The same with the built-in search order: $SLUICE_PROFILE_DIR if set (only that), else <binary dir>/../share/sluice/profiles when it exists (the cmake --install layout), then the source tree's profiles/.
int profile_resolve_default(const gguf *g, const char *preset, settings *st, char *err, size_t errsz);

// One line per number and thinking: "  key  value <- source".
void settings_print(const settings *st, FILE *f);
