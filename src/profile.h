#pragma once
#include "gguf.h"

#include <stdio.h>

// Model profiles: data files, `key = value` lines, `#` comments, `[preset NAME]` sections (profiles/, docs/runbook/settings.md).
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
    // Qwen4 (Q4.3): tokens to show in the output, the reasoning-effort levels, the system turn that is always there, tool results as separate turns (docs/dev/profiles.md)
    PK_RENDER_TOKENS, PK_EFFORT_LINE, PK_EFFORTS, PK_EFFORT_OFF, PK_EFFORT, PK_SYSTEM_SEPARATE, PK_TOOL_RESPONSE_SEPARATE,
    // Generic chat and JSON tool-call keys (docs/dev/profiles.md, docs/dev/tools-calling.md)
    PK_BOS, PK_SYSTEM_FIRST, PK_TOOL_FORMAT, PK_TOOL_ARGS_OPEN, PK_TOOL_ITEM_SEP, PK_TOOL_RESPONSE_SUFFIX,
    // Vision placeholder tokens (optional; qwen4exp)
    PK_VISION_START, PK_VISION_END, PK_IMAGE_PAD,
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

// The config file (docs/runbook/settings.md): the profile syntax with its own keys. The first eight keys are the settings of the PK_ numbers.
enum {
    CK_TEMP = PK_TEMP, CK_TOP_K, CK_TOP_P, CK_MIN_P, CK_PRESENCE, CK_DRAFT_MAX, CK_CACHE_MIB, CK_THINK,
    CK_MODEL = PK_N_NUM, CK_PRESET, CK_CTX, CK_BATCH, CK_THREADS, CK_DEVICE, CK_MEM_TARGET_GIB, CK_TOOLS, CK_TOOLS_I, CK_TOOLS_MAX_CALLS, CK_TUI_MOUSE, CK_STATUS, CK_IDLE_RELEASE, CK_IDLE_FLOOR_MIB, CK_GROW_BACKGROUND, CK_PRELOAD_HOT,
    CK_NGRAM_TABLE,
    CK_DRAFT_MODEL,
    CK_RESTORE_POINTS_MIB,
    CK_DRAFT_COST,
    CK_CPUS,
    CK_STEER, CK_STEER_SCALE, CK_STEER_MODE, CK_STEER_LAYERS,
    CK_LORA,
    CK_N
};
// The values in force for one model: the top level, then the matching [model NAME] sections. src reads "config FILE:LINE"; strings are text (device, tools, preset, model with ~ expanded).
typedef struct {
    setting v[CK_N];
} cfgvals;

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
void settings_set_str(settings *st, int key, const char *v, const char *src);
// The reasoning-effort level the settings stand for: NULL for a model whose profile has no chat.effort_line (thinking is the on/off switch only), else
// the level name, which is chat.effort_off when thinking is off and `effort` when it is on.
const char *settings_effort(const settings *st);
// Whether `name` is one of the profile's chat.efforts levels (a comma separated list).
int settings_effort_valid(const settings *st, const char *name);
// Applies a profile's top-level keys (preset -1) or one of its preset sections. The source reads "FILE [default]" or "FILE [preset NAME]".
void settings_apply(settings *st, const profile *p, int preset, const char *file);
// Applies general.sampling.top_k / top_p / min_p / temp when the GGUF has them.
void settings_apply_gguf(settings *st, const gguf *g);

// Resolves all layers for a model: the architecture profile <dir>/<general.architecture>.profile from the first of dirs that has it,
// then <dir>/<arch>/<name>.profile for the first of basename-finetune, basename, size_label that exists. preset may be NULL.
// Returns 0, or -1 with a message in err (a missing architecture profile, a parse error, an unknown preset with the available ones).
// cfg (may be NULL) is the user's config file: it goes above every plain value and above the preset its own `preset` key names (a default), and below a preset chosen with `preset` (-P, /preset) and the flags, which main.c sets after.
int profile_resolve(const gguf *g, const char *const *dirs, int n_dirs, const char *preset, const cfgvals *cfg, settings *st, char *err, size_t errsz);
// The same with the built-in search order: $SLUICE_PROFILE_DIR if set (only that), else <binary dir>/../share/sluice/profiles when it exists (the cmake --install layout), then the source tree's profiles/ (not in a build with -DSLUICE_PACKAGE=ON).
int profile_resolve_default(const gguf *g, const char *preset, const cfgvals *cfg, settings *st, char *err, size_t errsz);

// The command-line layer of the numeric settings, the last word of the layers above: for every PK_ number (PK_TEMP to PK_THINK) whose bit is set in
// `given`, values[key] replaces the value in force, with the source "flag <FLAG>". main.c (the flags) and the engine entry (src/engine_open.c) share it.
void settings_apply_flags(settings *st, unsigned given, const double *values);

// Applies the numeric settings the config file names (sources "config FILE:LINE").
void settings_apply_cfg(settings *st, const cfgvals *cfg);
// The names a model is known by, most specific first: basename-finetune, basename, size_label (those the GGUF has). Used for the per-model profile and [model NAME] sections.
int profile_model_names(const gguf *g, char names[3][512]);
profile *config_parse(const char *text, const char *name, char *err, size_t errsz);
// Reads a config file: PATH, or $XDG_CONFIG_HOME/sluice/config, else ~/.config/sluice/config when PATH is NULL. Returns 0 (parsed, *out set, used = the path), 1 (the default file does not exist: nothing to apply),
// or -1 with a message in err (an explicit file that cannot be read, a parse error "FILE:LINE: message").
int config_load(const char *path, char *used, size_t usedsz, profile **out, char *err, size_t errsz);
// The effective values for a model whose names are names[0..n) (profile_model_names): top level, then the sections, the most specific name last.
void config_effective(const profile *c, const char (*names)[512], int n_names, cfgvals *out);
void cfgvals_free(cfgvals *cv);

// One line per number and thinking: "  key  value <- source".
void settings_print(const settings *st, FILE *f);

// A file that ships next to the profiles (the hot list, E5.6): looked for where profile_resolve_default looks (SLUICE_PROFILE_DIR, the installed share/sluice/profiles, the source tree's unless the build has -DSLUICE_PACKAGE=ON).
// Returns 0 and the path when the file exists, -1 when it does not (path then holds the last place that was looked in, or the name alone).
int profile_find_file(const char *name, char *path, size_t pathsz);
