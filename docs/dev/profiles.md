# Model profiles

Model profiles and the user's config file are data: the format and values, the setting layers and the presets and their order, the search order and install behaviour, and the items still open. The operator-facing tables stay in [Presets and model profiles](../runbook/settings.md#presets-and-model-profiles); the command line that resolves on top of everything (`resolve_settings`, see [model.md](model.md)) is described there.

## Profile format and values

A missing architecture profile is an error.

## Layer order and presets

`src/profile.c`, `profiles/`: model profiles as data (`key = value`, `[preset NAME]`, line-numbered parse errors) and the setting layers: neutral fallback < `profiles/<general.architecture>.profile` < container `general.sampling.*` < per-model `profiles/<arch>/<basename|size_label>.profile` < the preset the user's config file names < the user's config file (layer 4 of the SYCL plan, below) < preset chosen with -P or /preset (arch section, then per-model section) < command line; every value keeps its source (profile file path + `[default]`/`[preset X]`, `--preset` prints them).

## Search order and install

`cmake --install` installs the four programs in `bin/` (`sluice-cli` is a relative symlink to `sluice-agent`), `profiles/` in `share/sluice/profiles/`, the agent's files in `share/sluice/agent/`, `config.json` in `share/sluice/`, and `CHANGELOG.md` and the licences in `share/doc/sluice/`.

The search order is in [Where profiles are found](../runbook/settings.md#where-profiles-are-found). Its last place, the source tree's `profiles/`, is the compile definition `SLUICE_PROFILE_SRC_DIR`. A build with `-DSLUICE_PACKAGE=ON` does not have it ([the package](build.md#the-package)): its programs then find a profile only through `SLUICE_PROFILE_DIR` or next to themselves.

`SLUICE_PROFILE_DIR` replaces the search dirs.

## Open items

The per-architecture interface (P2, the E4c steps) is described in [model.md](model.md): the architecture descriptor with its keys, tensor names and layer schedule, the pre-tokenizer registry and the runtime counts. The cache's order of layers (E4c.7), the draft operations (E4c.8), the GPU kernel sets (`gpu_impls`) and the state descriptors (`state_ops`) are in place.

The config file's plan item (layer 4) is done; see the next section.

## Unified `config.json`

Runtime configuration and the model catalog live in a single version-1 JSON file (`catalog/config.json`, installed to `share/sluice/config.json`, overridden by `~/.config/sluice/config.json` or `$SLUICE_CONFIG_FILE`), parsed by `src/download/catalog.{h,c}` (`sluice_catalog`, pure C header with vendored `third_party/yyjson/` only in `catalog.c`). Its key tables (`CJSON_ROOT_KEYS`, `CJSON_SERVER_KEYS`, `CJSON_FAMILY_KEYS`, `CJSON_ENTRY_KEYS`, `CJSON_SETTINGS_KEYS`) are verified against `docs/runbook/settings.md` by `tests/check_doc_flags.py`.

Resolution order in `src/engine_open.c` and `src/main.c` (`engine_resolve_settings`): **built-in < architecture profile / GGUF `general.sampling.*` / per-model profile < `config.json` `server` defaults < family `settings` overlaid by file `settings` < selected preset (profile `[preset NAME]` overlaid by family/file `presets.<NAME>`, allowing config-only presets) < explicit CLI flags.**

The legacy INI config parser (`config_load`, `config_parse`, `config_effective`, `CK_*`) stays in `src/profile.c` solely so `tests/test_profile.c` and `tests/fuzz/fuzz_profile.c` (`fuzz_replay_profile` reach counts) remain green. Runtime binaries no longer read `~/.config/sluice/config`. Tests: `download`, `download_sh`, `download_http`, `m2_server_config`, `config`, `profile`. Every shell test sources `tests/isolate_config.sh` (empty `XDG_CONFIG_HOME` and unset `SLUICE_CONFIG_FILE`).

## Qwen4 keys (Q4.3)

`profiles/qwen4exp.profile` defines the thinking on/off switch and multi-turn chat keys (top level only; the operator's description is in `docs/runbook/settings.md`):

- `render_tokens` (`PK_RENDER_TOKENS`): control tokens that `tokenizer_add_render_list` marks. `tokenizer_decode` returns their text, as it does for user-defined tokens. `chat_new` applies it. `src/main.c` has the plain `--chat` path and does not call it yet.
- `chat.effort_line`, `chat.efforts`, `chat.effort_off`, `effort`: the reasoning-effort levels. `settings_effort(st)` is the level in force (NULL without `chat.effort_line`): the `chat.effort_off` level when `think` is off, else `effort`. `profile_resolve` checks the set (`check_effort`).
- `chat.system_separate`, `tool.response_separate`: the system prompt and the tool results as turns of their own.

`chat_render_prompt` (`src/chat.c`) builds the text of a message from these keys (`tests/test_chat_render.c`). The retired Qwen3.6 profile and descriptor were removed; `src/pretok_qwen35.c` remains as the splitter helper called by `src/pretok_qwen4.c`.

## NemoChonk and generic JSON tool-call keys

`profiles/nemochonk.profile` adds generic top-level string keys (also in `src/profile.c`, `docs/runbook/settings.md`):

- `chat.bos` (`PK_BOS`): optional conversation-start prefix (e.g. `<s>`).
- `chat.system_first` (`PK_SYSTEM_FIRST`, `on|off`): emits `chat.bos`, optional `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`, standalone tools block, and standalone `chat.effort_line`.
- `chat.assistant_prefix` is now optional (treated as empty when unset).
- `chat.effort_off` is now optional (`settings_effort` returns `effort` when `think` is off and `chat.effort_off` is unset).
- `tool.format` (`PK_TOOL_FORMAT`, `xml|json`), `tool.args_open` (`PK_TOOL_ARGS_OPEN`), `tool.item_sep` (`PK_TOOL_ITEM_SEP`), `tool.response_suffix` (`PK_TOOL_RESPONSE_SUFFIX`, `on|off`), and the `\s` space escape in `unescape()`.

The `nemochonk` profile is included in `tools/package_files.txt` and tested in `tests/test_chat_render.c` (`nemochonk_profile`). `profiles/qwen4exp.hotlist` ships in `tools/package_files.txt` (the retired Qwen3.6 hotlist and profile have been removed).
