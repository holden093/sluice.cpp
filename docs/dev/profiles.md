# Model profiles

Model profiles and the user's config file are data: the format and values, the setting layers and the presets and their order, the search order and install behaviour, and the items still open. The operator-facing tables stay in [Presets and model profiles](../runbook/settings.md#presets-and-model-profiles); the command line that resolves on top of everything (`resolve_settings`, see [model.md](model.md)) is described there.

## Profile format and values

A missing architecture profile is an error.

## Layer order and presets

`src/profile.c`, `profiles/`: model profiles as data (`key = value`, `[preset NAME]`, line-numbered parse errors) and the setting layers: neutral fallback < `profiles/<general.architecture>.profile` < GGUF `general.sampling.*` < per-model `profiles/<arch>/<basename|size_label>.profile` < the preset the user's config file names < the user's config file (layer 4 of the SYCL plan, below) < preset chosen with -P or /preset (arch section, then per-model section) < command line; every value keeps its source (profile file path + `[default]`/`[preset X]`, `--preset` prints them).

## Search order and install

`cmake --install` installs the four programs in `bin/`, `profiles/` in `share/sluice/profiles/`, the agent's files in `share/sluice/agent/`, the model catalog in `share/sluice/catalog/`, and `CHANGELOG.md` and the licences in `share/doc/sluice/`.

The search order is in [Where profiles are found](../runbook/settings.md#where-profiles-are-found). Its last place, the source tree's `profiles/`, is the compile definition `SLUICE_PROFILE_SRC_DIR`. A build with `-DSLUICE_PACKAGE=ON` does not have it ([the package](build.md#the-package)): its programs then find a profile only through `SLUICE_PROFILE_DIR` or next to themselves.

`SLUICE_PROFILE_DIR` replaces the search dirs.

## Open items

The per-architecture interface (P2, the E4c steps) is described in [model.md](model.md): the architecture descriptor with its keys, tensor names and layer schedule, the pre-tokenizer registry and the runtime counts. The cache's order of layers (E4c.7), the draft operations (E4c.8), the GPU kernel sets (`gpu_impls`) and the state descriptors (`state_ops`) are in place.

The config file's plan item (layer 4) is done; see the next section.

## The config file (C1)

`config_load`, `config_parse`, `config_effective` in `src/profile.c`; user documentation in [The config file](../runbook/settings.md#the-config-file-settings-once). It is the profile syntax run by the same loop: `parse_text(grammar, ...)` takes a `grammar` (key table `key_def[]` with kind, `top_only`, `min1`, allowed `choices`; the section word `preset` or `model`; the refused-key table with a reason) and shares `trim`, `unescape` and `fail` (`FILE:LINE: message`). Profiles use `profile_grammar`, the config file `config_grammar` (keys `CK_*`, whose first eight numbers are the `PK_*` settings so a config value can be applied to `settings` by index). A string key with `choices` (`device`, `tools`, `tools_i`) is checked at parse time, as are the numeric minimums and maximums (`key_def.max`: the whole numbers fit an int, `draft_max` is `MODEL_MAX_DRAFT`); a bad value is an error before the model loads.

Order: `main.c` loads the file before anything else is opened; once the GGUF is open, `config_effective` builds a `cfgvals` (every key: set, number or string, `config FILE:LINE` as source) from the top level and then the `[model NAME]` sections, least specific name (`size_label`) first and the most specific (`basename-finetune`) last, the same preference order the per-model profile file uses (`profile_model_names`); the names are not hashes of the file. The numeric settings go through `profile_resolve(..., cfg, ...)`: **built-in < architecture profile < GGUF < per-model profile < preset named by the config's `preset` < config (top level, then `[model NAME]`) < preset chosen with `-P`/`/preset` < flags.** The config is applied inside `profile_resolve`, not in `main.c`, so `change_preset` (`/preset`) re-resolves with it and a key the new preset does not set keeps the config's value. A preset chosen at run time is a deliberate, named choice: `-P coder` must give the coder values, so it sits above the config. The config's own `preset` key is a default and sits below the config's values (`cfg_preset`, applied before `settings_apply_cfg`): every shipped preset sets all eight settings, so a preset above the config would make every settings line in a config that names a preset dead. The profile docs defined layer 4 only as "before the flags"; this is the order the runbook states. The machine keys have no profile layer, so `apply_config` in `main.c` sets them (the `preset` key is not one of them: it goes through `profile_resolve`) from the config unless `args.mgiven` says a flag gave them (`-m`, `-P`, `-c`, `-b`, `-t`, `--cpu`/`--gpu`, `--mem-target-gib`, `--tools`, `--tools-max-calls`, `--tui-mouse`, `--status`). `tools` is for `--tui` and `tools_i` for `-i` because the built-in defaults differ; a one-shot run ignores `tools`, `tools_i`, `tools_max_calls` and `status`.

Refused keys (per-run options, test switches, `tools_root`, `system`) name the reason instead of "unknown key". Tests: `profile` (unit: parser, every error with FILE:LINE, `[model]` matching, layers against profile, preset and flags-free resolution), `config` (tests/test_config.sh, model), the scenario `tui_config` of tests/pty_drive.py. Every shell test sources tests/isolate_config.sh so it never reads the user's own file.

## Qwen4 keys (Q4.3)

`profiles/qwen4exp.profile` needs more than the thinking on/off switch and the one-user-turn prompt of `qwen35moe.profile`, so the format has these string keys (top level only; the operator's description is in `docs/runbook/settings.md`):

- `render_tokens` (`PK_RENDER_TOKENS`): control tokens that `tokenizer_add_render_list` marks. `tokenizer_decode` returns their text, as it does for user-defined tokens. `chat_new` applies it. `src/main.c` has the plain `--chat` path and does not call it yet.
- `chat.effort_line`, `chat.efforts`, `chat.effort_off`, `effort`: the reasoning-effort levels. `settings_effort(st)` is the level in force (NULL without `chat.effort_line`): the `chat.effort_off` level when `think` is off, else `effort`. `profile_resolve` checks the set (`check_effort`).
- `chat.system_separate`, `tool.response_separate`: the system prompt and the tool results as turns of their own.

`chat_render_prompt` (`src/chat.c`) builds the text of a message from these keys. The internal `qwen35moe` test-fixture profile does not use the new keys, and its text is unchanged (`tests/test_chat_render.c`).

## NemoChonk and generic JSON tool-call keys

`profiles/nemochonk.profile` adds generic top-level string keys (also in `src/profile.c`, `docs/runbook/settings.md`):

- `chat.bos` (`PK_BOS`): optional conversation-start prefix (e.g. `<s>`).
- `chat.system_first` (`PK_SYSTEM_FIRST`, `on|off`): emits `chat.bos`, optional `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`, standalone tools block, and standalone `chat.effort_line`.
- `chat.assistant_prefix` is now optional (treated as empty when unset).
- `chat.effort_off` is now optional (`settings_effort` returns `effort` when `think` is off and `chat.effort_off` is unset).
- `tool.format` (`PK_TOOL_FORMAT`, `xml|json`), `tool.args_open` (`PK_TOOL_ARGS_OPEN`), `tool.item_sep` (`PK_TOOL_ITEM_SEP`), `tool.response_suffix` (`PK_TOOL_RESPONSE_SUFFIX`, `on|off`), and the `\s` space escape in `unescape()`.

The `nemochonk` profile is included in `tools/package_files.txt` and tested in `tests/test_chat_render.c` (`nemochonk_profile`). `profiles/qwen4exp.hotlist` ships in `tools/package_files.txt` (`profiles/qwen35moe.hotlist` was removed with user-facing Qwen3.6 support; `profiles/qwen35moe.profile` remains strictly as an internal test fixture).
