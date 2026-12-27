# Runbook: Presets, profiles, the config file and switches

## Presets and model profiles

`-P NAME` or `--preset NAME` selects a preset. A preset is a named set of settings for sampling, thinking, drafting and the cache.

The presets and every other model-specific value are data in a profile file, not code. The model-specific values are the chat template, the thinking switch, the names of the end-of-turn tokens, and the plain sampling defaults. The file is named after the `general.architecture` of the GGUF file. If a model has an architecture without a profile, sluice refuses it with a message. There is no fallback to the Qwen profile.

```sh
build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf -P coder --chat -p "Write a function that reverses a list." --stats
```

`--preset` prints each effective value and the layer that it came from. It prints on stderr, once, before the model loads:

```
sluice: preset coder, effective settings and where each comes from:
  temp              0.6      <- /path/to/profiles/qwen35moe.profile [preset coder]
  draft_max         1        <- /path/to/profiles/qwen35moe.profile [preset coder]
  ...
```

### The presets of `profiles/qwen35moe.profile`

| Preset | Thinking | temp | top-p | top-k | min-p | presence penalty | `--draft-max` | `--cache-mib` |
|---|---|---|---|---|---|---|---|---|
| `coder` | on | 0.6 | 0.95 | 20 | 0 | 0 | 1 | 8192 |
| `planner` | on | 1.0 | 0.95 | 20 | 0 | 0 | 0 | 8192 |
| `chat` | off | 0.7 | 0.8 | 20 | 0 | 1.5 | 0 | 8192 |

Where the values come from:

- The sampling values are the settings that unsloth recommends for this model. The three presets are thinking for precise coding, thinking for general use, and non-thinking for general use.
- Qwen4 (`profiles/qwen4exp.profile`): `draft_max` is 1 in the profile and in both presets (Q4.9f), on the GPU and on the CPU; `--draft-max 0` turns drafting off, 2 and more is opt-in. A model file without an MTP head (ggml-org's Q8_0) runs without drafting and prints `note: this model file has no MTP head: running without drafting`; only an explicit `--draft-max N` on it is refused. The output is the same as without drafting.
- `--draft-max 1` is for code (+13 to 15% on code and -1 to -3% on prose at an 8 GiB cache, cells of 3 runs: [Choose the memory settings](memory.md#choose-the-memory-settings)); those numbers are for the default, a fixed depth: every step drafts `--draft-max` tokens. `--draft-cost on` (config key `draft_cost`, off by default for every model and preset, not set by any preset) lets a cost model choose the depth of each step, with `--draft-max` as its upper bound; it is unmeasured on the GPU.
- The cache of 8192 MiB comes from [Recommended settings](memory.md#recommended-settings-power-cap-and-cache-and-the-power-sweep).

A preset does not turn `--chat` on. Thinking and the template matter only with `--chat`.

### Flags

- `--temp F`, `--top-k N`, `--top-p F`, `--min-p F`, `--presence-penalty F`, `--think on|off`, `--draft-max N` and `--cache-mib N` each override the value of the preset or of the profile. `--preset` shows such a value as `flag --NAME`.
- `--min-p F` uses the rule of llama.cpp: 0 means off. Otherwise, sluice keeps the tokens with a logit of at least the best logit plus ln(F).
- `--presence-penalty F` uses the rule of llama.cpp with a repeat penalty of 1 and a frequency penalty of 0. sluice subtracts F once from the logit of every distinct token among the last 64 generated tokens. It does this before top-k. The prompt is not in the window ([model](../dev/model.md) explains why). Accepted drafts count. Rejected drafts do not.
- sluice applies the presence penalty on the CPU, in the sampler, also with `--temp 0`. With `--draft-max`, the draft token stays the argmax of the MTP head, and the penalty does not apply to it. The verification samples the rows of the main model with the penalized sampler. The output therefore keeps the token sequence without drafting when the logits are equal.
- `--think off` (with `--chat`) ends the prompt with the closed empty block of the template, `<think>\n\n</think>\n\n`, instead of the open block `<think>\n`.

### Layers (each overrides the one below it)

[profiles](../dev/profiles.md) states the design of the layers. This section shows where each key goes for you.

Plain values, from the lowest layer to the highest:

1. Built-in neutral fallbacks. sluice uses them only when no layer below gives a value: temp 1, top-k 0 (off), top-p 1, min-p 0, presence penalty 0, `--draft-max` 0, thinking on. The cache size has no built-in value of its own for a model with a profile. The top-level `cache_mib = 8192` of the architecture profile gives it, and the output shows it as `<- ...qwen35moe.profile`. The value 6144 is only the fallback for a profile that sets none.
2. The top-level keys of the architecture profile: the plain defaults, the pieces of the chat template, and `stop_tokens`.
3. The values `general.sampling.temp`, `top_k`, `top_p` and `min_p` of the GGUF file, when present. This model has temp 1.0, top-p 0.95 and top-k 20.
4. The top-level keys of the per-model profile.
5. The preset that the config file names with `preset`, then the own values of the config file ([The config file](settings.md#the-config-file-settings-once)). The preset is only a default: its values fill what the config leaves open. The own values are the top-level keys of the config, then its `[model NAME]` section for this model. They beat every plain value above. A setting that you make once therefore applies to every model, whatever the profile says.

Presets, from the lowest layer to the highest: the `[preset NAME]` section of the architecture profile, then the `[preset NAME]` section of the per-model profile.

A preset that you choose (`-P`, `/preset`) beats all plain values (1 to 5) and everything in the config file. Command-line flags beat everything. The full order, from the lowest to the highest, is:

built-in < architecture profile < GGUF < per-model profile < preset named in the config file < config file (top level, then `[model NAME]`) < preset chosen with `-P` or `/preset` < flags.

The preset that the config names is only a default, so what you write in the config wins over it. Otherwise every key that the preset sets makes your config lines dead, and the shipped presets set all eight keys. A preset that you choose at run time must do what it says, and a config key that the preset does not set stays in force. The shipped presets set temp, top-p, top-k, min-p, presence penalty, `--draft-max`, `--cache-mib` and thinking. To change a preset for one model, put a `[preset NAME]` section in the per-model file of that model.

Without `--preset`, the result is the plain values plus the flags: thinking on, no drafting, and temp 1.0, top-p 0.95 and top-k 20 from the GGUF file. Before profiles existed, the plain default temperature was 0.6 (the own value of `main.c`). It is now 1.0, the recommended value of the model. Runs with `--temp 0` are not affected.

The output prints the source of each value as one of these: the path of the profile file with `[default]` or `[preset NAME]`, `gguf general.sampling.KEY`, `built-in fallback`, or `flag --NAME`.

Example: the file `profiles/qwen35moe/Qwen3.6-35B-A3B.profile` (the name is the `general.basename` of the model):

```
# plain: applies when no preset is chosen (and to keys no chosen preset sets)
top_k = 40
# changes the coder preset for this model only
[preset coder]
temp = 0.5
top_k = 40
```

With `-P coder`, `temp` is 0.5 from `qwen35moe/Qwen3.6-35B-A3B.profile [preset coder]`, and `top_k` is 40 from the same section. The plain `top_k = 40` alone does not change the top-k of 20 in `coder`. The tests `profile` and `presets` cover this. A `[preset coder]` value of a per-model file beats the architecture preset, and a plain value of a per-model file does not beat the preset.

### Where profiles are found

sluice looks for `<architecture>.profile` (for example `qwen35moe.profile`) in this order:

1. If `SLUICE_PROFILE_DIR` is set, only in that directory. An empty directory therefore gives the "no profile" error.
2. Otherwise, in `<directory of the running binary>/../share/sluice/profiles` if it exists. sluice finds the binary through `/proc/self/exe`. `cmake --install --prefix P` lays out `P/bin/sluice` and `P/share/sluice/profiles`, so a binary that you install under any prefix finds its own profiles, whatever the prefix at configure time.
3. Then in the `profiles/` of the source tree, recorded at build time. A binary in the build tree uses this directory. The programs of the [tarball](setup.md#install-from-the-tarball) have no such directory: they look only in 1 and 2.

sluice looks for the per-model profile in the same directory, as `<architecture>/<name>.profile`. The `<name>` is the first of these that exists: `<basename>-<finetune>`, `<basename>`, `<size_label>`. They come from `general.basename`, `general.finetune` and `general.size_label` of the GGUF file. sluice skips names with `/`.

### File format

A profile has `key = value` lines.

- `#` starts a whole-line comment. A trailing `# ...` becomes part of the value, and it is an error for numbers.
- Blank lines are ignored.
- `[preset NAME]` starts a preset section. The keys before the first section are the plain defaults.
- String values understand `\n`, `\t` and `\\`.

Keys in the plain defaults and in presets:

- `temp`, `top_k`, `top_p`, `min_p`, `presence_penalty`, `draft_max` and `cache_mib` are numbers. `top_k`, `draft_max` and `cache_mib` are whole numbers.
- `think` is `on` or `off`.
  With reasoning effort levels, `think = off` is the `chat.effort_off` level. In `-i` and `--tui`, `/effort LEVEL` changes the level (it starts with the next conversation, `/reset`).

Keys only in the top level:

- `chat.user_prefix`, `chat.user_suffix`, `chat.assistant_prefix`, `chat.think_on` and `chat.think_off`. `chat.assistant_prefix` is optional (omit it for templates with no assistant turn opener). The prompt of `--chat` is `user_prefix + text + user_suffix + assistant_prefix + think_on|think_off`.
- `chat.bos` is optional text placed once at the start of a conversation before the first turn or system block.
- `chat.system_prefix` and `chat.system_suffix`. A system turn is `system_prefix + text + system_suffix` before the first user turn (`-i` only).
- `chat.system_first` (`on` or `off`, default `off`). With `on`, the start of a conversation emits `chat.bos` (if set), the system prompt turn (only when a system prompt is given), the standalone tool list block (when tools are active), and the standalone reasoning-effort block (when `chat.effort_line` is set).
- `chat.assistant_suffix` ends each reply in the context (`-i` only).
- `chat.think_close` is the vocabulary text of the token that ends a thinking block (`-i` only).
- String values understand `\n` (newline), `\t` (tab), `\s` (space, useful for trailing or leading spaces such as `tool.item_sep = ,\s`), and `\\` (backslash).
- The tool keys. A profile without them offers no tools ([Tools](running.md#tools---tui), [tools-calling](../dev/tools-calling.md)).
  - `tool.supported` (`on`).
  - `tool.format` (`xml` or `json`, default `xml`). With `xml`, calls use the tag syntax below. With `json`, calls use `tool.call_open + name + tool.args_open + {json-object}` (for example `[TOOL_CALLS]read_file[ARGS]{"path": "a.c"}`).
  - `tool.system_head`, `tool.item_prefix`, `tool.item_sep`, `tool.system_tail` and `tool.system_join` build the tool list in the first system turn. `tool.item_sep` is inserted between consecutive tool entries.
  - `tool.call_open`, `tool.call_close`, `tool.function_open`, `tool.function_close`, `tool.param_open`, `tool.param_close` and `tool.name_end` set the XML call syntax that the parser reads. For `tool.format = json`, only `tool.call_open` and `tool.args_open` are required.
  - `tool.response_turn`, `tool.response_open` and `tool.response_close` build the turn that carries the results.
  - `tool.response_suffix` (`on` or `off`, default `on`). With `off`, `chat.user_suffix` is not appended between or after tool result blocks.
- `stop_tokens`: vocabulary texts, separated by commas. The eos token of the GGUF file always stops generation too. A name that the vocabulary lacks is a fatal error.
- `render_tokens`: vocabulary texts, separated by commas, of control tokens whose text the chat must show and parse. Qwen4 made `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>` and `</tool_response>` control tokens, and a control token prints nothing unless it is on this list. The ids do not change. A name that the vocabulary lacks is a fatal error. Chat modes apply it (`-i`, `--tui`).
- Reasoning effort (a model that has levels, Qwen4):
  - `chat.effort_line` is the first line of the system turn that the first message always starts with. `{effort}` stands for the level. Without this key there are no levels (Qwen3.6).
  - `chat.efforts` lists the levels, separated by commas. `chat.effort_off` is optional: when set, it is the level that means no thinking and is the same as `think = off`; when omitted, `think = off` keeps the effort label and closes the thinking block immediately.
  - `effort` is the level that is used while thinking is on. It must be in `chat.efforts` and (when `chat.effort_off` is set) must not be the `chat.effort_off` level. A wrong value is an error that names the key.
  - `chat.system_separate` (`on`): the system prompt of the user is a system turn of its own after that line. With `off` it is joined to it with `tool.system_join`.
- `tool.response_separate` (`on`): each tool result is a turn of its own: `tool.response_turn + tool.response_open + result + tool.response_close` (followed by `chat.user_suffix` unless `tool.response_suffix = off`).

Errors name the file and the line (`qwen35moe.profile:12: temp: 'abc' is not a number`). These cases are errors: an unknown key or section, a line without `=`, a duplicate key or preset, a bad number or a bad `on` or `off`, a bad escape, and a string key inside a preset. A per-model file can only override presets that the architecture profile defines.

### Add a per-model override

To change one value for one model, create `profiles/qwen35moe/Qwen3.6-35B-A3B.profile` (the `general.basename` of the GGUF file). Put only what differs in it:

```
top_k = 40
[preset coder]
temp = 0.5
```

sluice ships no such file. The layer rules above say where a value must go: the keys of a preset belong in the `[preset NAME]` section.

## The config file (settings once)

sluice reads `$XDG_CONFIG_HOME/sluice/config`. If `XDG_CONFIG_HOME` is unset or empty, it reads `~/.config/sluice/config`.

- `--config FILE` reads another file. A missing file is an error.
- `--no-config` ignores the default file.
- A missing default file is fine, and sluice says nothing.
- When sluice uses a file, the first line on stderr names it (`sluice: config /home/you/.config/sluice/config`, never on stdout).

The file has the syntax of a profile ([Presets and model profiles](settings.md#presets-and-model-profiles)): `key = value` lines and whole-line `#` comments, with no trailing comments. Every problem is an error `FILE:LINE: message`, and it stops sluice before it opens the model file. These cases are problems: an unknown key (sluice never ignores a typo), an unknown section, a duplicate key, a bad value, and the options that belong on the command line.

A working example:

```
# ~/.config/sluice/config
model = ~/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
preset = coder
cache_mib = 6144
ctx = 32768
tools = ask
tui_mouse = off

[model Qwen3.6-35B-A3B]
temp = 0.5
```

Every line takes effect:

- The `coder` preset is the default for the settings that the file does not give (top-p, top-k, min-p, presence penalty, `--draft-max`, thinking).
- `cache_mib = 6144` replaces the 8192 of the preset.
- `temp = 0.5` replaces the 0.6 of the preset for this model.

If you then run `sluice -P planner` or `/preset planner`, the values of the planner preset replace all of these for the keys that it sets. The other keys of the config stay.

Keys at the top level:

| Key | Same as | Values |
|---|---|---|
| `model` | `-m` (`~` is your home directory, only at the top level) | path |
| `preset` | `-P` | a preset of the model's profile |
| `temp`, `top_k`, `top_p`, `min_p`, `presence_penalty`, `draft_max`, `cache_mib`, `think` | `--temp`, `--top-k`, `--top-p`, `--min-p`, `--presence-penalty`, `--draft-max`, `--cache-mib`, `--think` | as the flags. `think` is `on` or `off`. `top_k` up to 2147483647, `draft_max` up to 62, `cache_mib` up to 1073741824 |
| `ctx`, `batch`, `threads` | `-c`, `-b`, `-t` | whole numbers, 1 to 2147483647. Without `threads` and `-t`, the thread count is up to 4 P-cores when the GPU backend decodes and up to 8 physical cores otherwise (`--cpu`, or a CPU-only build) |
| `cpus` | `--cpus` | a CPU list such as `0-3,6,8-9` or `all` (all physical cores, one sibling per core). When unset, sluice picks discovered P-cores first and E-cores next |
| `device` | `--gpu`, `--cpu` | `gpu` or `cpu` |
| `mem_target_gib` | `--mem-target-gib` | a number from 0 (off) to 1048576 |
| `idle_release` | `--idle-release` | seconds without input before the expert cache is given back in `--tui`, `-i` and `sluice-server` (without a request): a number from 0 (never) to 1048576. Default 300 |
| `idle_floor_mib` | `--idle-floor-mib` | MiB that the cache keeps while released. 0 (default): the smallest possible size |
| `restore_points_mib` | `--restore-points-mib` (of `sluice-server`) | The server's restore points: the MiB they may hold together (default 512, about 8 points of Qwen4 at the default context). 0: no points, every turn runs from the start. The server loads the expert cache with `cache_mib` minus this value, so the points do not come on top of the cache ([memory](memory.md#restore-points-of-the-server)); with the governor they are counted in the process memory instead, and the governor can take them back |
| `ngram_table` | `--ngram-table` | Qwen4 only: the full path of the n-gram table file (BF16, Q8_0 or IQ4_NL rows) to read instead of the model's second part, which may then be missing (`~` is not expanded). Best in a `[model NAME]` section ([the n-gram table](running.md#the-n-gram-table)) |
| `steer` | `--steer` | path to an activation steering vector (GGUF control vector or raw `SLVS` f32 file; `~` is expanded at top level) |
| `steer_scale` | `--steer-scale` | steering strength (number; default `0`, which is a strict no-op) |
| `steer_mode` | `--steer-mode` | `add` or `project` (default `add`) |
| `steer_layers` | `--steer-layers` | zero-indexed inclusive layer range `A-B` or single layer `A` (default: all layers in the file) |
| `lora` | `--lora` | One or more comma-separated `PATH[:SCALE]` entries for GGUF LoRA adapters applied at run time (default scale `1.0`; `~` is not expanded). Any `--lora` flag on the command line replaces this list |
| `draft_model` | `--draft-model` | Full path of a companion GGUF file holding the MTP draft head when the main model file does not include one (`~` is not expanded). Best in a `[model NAME]` section |
| `draft_cost` | `--draft-cost on\|off` | with `--draft-max`: a cost model chooses the depth of each drafting step (`--draft-max` is its upper bound) instead of always drafting `--draft-max` tokens. Default off, for every model and preset. `sluice` only: `sluice-server` always drafts at `--draft-max` and ignores the key |
| `preload_hot` | `--preload-hot on\|off` | `--tui`, `-i` and `sluice-server` on the GPU: fill the cache from the hot list while the program waits (default on when `profiles/<arch>.hotlist` exists) |
| `grow_background` | `--grow-background on\|off` | `--tui`, `-i` and `sluice-server` on the GPU: start with a small cache (the idle floor) and grow it in the background (default on) |
| `tools` | `--tools` with `--tui` | `off`, `ask` or `auto` |
| `tools_i` | `--tools` with the test-only `-i` (not for users, [Conversations](running.md#conversations-turns-commands-editor)) | `off`, `ask` or `auto` |
| `tools_max_calls` | `--tools-max-calls` | whole number, 1 to 2147483647 |
| `tui_mouse`, `status` | `--tui-mouse`, `--status` | `on` or `off` |

Notes on the tool keys:

- `tools` and `tools_i` are two keys because the defaults differ. The default is auto with `--tui` and off with the test-only `-i`. A config that someone wrote for the full-screen interface must not turn tools on in a plain `-i` session.
- sluice still accepts `tools_i`. The test path reads it, and sluice refuses a user's `-i` before any config key matters. A config file that names `tools_i` never breaks `--tui` or one-shot runs.
- A key that the file does not name keeps the default of its mode.
- A one-shot run (`-p`, `-f`, `--tokens`) ignores `tools`, `tools_i`, `tools_max_calls` and `status`. For a one-shot run, the matching flags are an error.

The config refuses some options. Each refusal has a message that says why (`'tokens' is a per-run option; give it on the command line`). The refused options are:

- per-run options: `-p`, `-f`, `--tokens`, `--chat`, `-n`, `--seed`, `--system`, `--dump-*`, `--prompt-cache`, `--expert-counts`, `--preload-mib`, `--stats`, `--warm-tokens`
- test and benchmark switches: `--bench-fill-context`, `--ignore-eos`
- `--tools-root`, because it widens what the model can read, so you decide it for each run

The names of these keys are the flag names with `_` for `-` and without the dashes (`dump_logits`).

### Per-model sections

`[model NAME]` applies after sluice opens the GGUF file, to the model whose name is NAME.

- The names are those of the per-model profile ([Presets and model profiles](settings.md#presets-and-model-profiles)): `basename-finetune` (from `general.basename` and `general.finetune`), `general.basename`, and `general.size_label`. sluice does not hash the file.
- A model can match several sections (`Qwen3.6-35B-A3B` and `35B-A3B`). The more specific name, in the order above, has the last word.
- The keys of a section override the top level (any key but `model`).
- A section for another model is not an error, so a section whose name the file does not have is skipped without a word.
- **The Qwen4 files have different names.** antirez's `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` takes `[model Qwen4]` and `[model 35B-A3B]` (`Qwen4` has the last word). Unsloth's UD-IQ4_XS and UD-Q8_K_XL and ggml-org's Q8_0 take only `[model 256x23B]`: their files have no `general.basename`. A `[model Qwen4]` section does nothing for them. To see which section was used, run with `--stats` and read the `settings` line.

### Precedence

From the lowest to the highest: built-in < architecture profile < GGUF `general.sampling.*` < per-model profile < the preset that the config names with `preset` < config file (top level, then the matching `[model NAME]` section) < preset chosen with `-P` or `/preset` < flags.

- The machine keys (`ctx`, `batch`, `threads`, `cpus`, `device`, `mem_target_gib`, `ngram_table`, `lora`, `draft_cost`, the tool keys, the mouse key, `status`, `model`) have no profile layer. A flag beats the config.
- `-P` (or `/preset`) becomes the preset that the output shows, and it sits above the config. It decides every key that it sets. For the keys that neither it nor the own values of the config set, the preset that the config names still applies. Flags win over all.
- `--preset` (it also prints at start when the config names a preset) and `/settings` print a config value as `<- config FILE:LINE`.
- `/preset NAME` in `-i` and `--tui` resolves all of this again, so the config keeps its values for the keys that the new preset does not set.
- A number outside its range (`ctx = 3e9`), an unknown `preset` and the other bad values are errors with the file and the line.

### The config and the tools of the project

`--help` lists `--config` and `--no-config`. The test harnesses set `XDG_CONFIG_HOME` to an empty directory (`tests/isolate_config.sh`), so no test reads your file.

The measurement tools start sluice with an empty or missing `XDG_CONFIG_HOME`. These are `tools/bench.py` (and with it `tools/regress.py`), `soak.py`, `bench_sustained.py`, `tools_reliability.py`, `bench_cache.sh`, and the launchers in `tools/sycl/`: `sweep_cell.py` (the power sweep, which runs as `sudo -u USER -H` and so keeps your home), the `y5*_paired.py`, `y5e_cmp.py`, `y5e_ctx.py`, `y5a_ab.*` and `y5f_profile_runs.sh`.

- These launchers also pass `--no-config`: `tools/bench.py` (with `regress.py`, but not to a `SLUICE_BASE` binary), `sweep_cell.py` (not to an explicit `--bin`), `soak.py`, `bench_sustained.py`, `tools_reliability.py`, `bench_cache.sh`, and, for the `new` binary only, `y5d_paired.py`, `y5e_paired.py` and `y5f_paired.py`. The `base` binary can predate the flag.
- These launchers only set the environment (`/nonexistent-sluice-config` or an empty directory, which means no file): `y5e_cmp.py`, `y5e_ctx.py`, `y5a_ab.py`, `y5a_ab.sh` and `y5f_profile_runs.sh`. They run whatever engine you give them.

Your file therefore never changes a measurement, a sweep table or the verdict of the speed-regression check. `tests/test_regress.py` checks the command lines and the environment that `run_one`, `sweep_cell.py` and the `y5*` Python launchers pass. It uses a fake `subprocess`. For `y5a_ab.py` and the shell launchers, it checks their source.

## Environment switches and `--cpu`

| Switch | Effect | When to use it |
|---|---|---|
| `--cpu` | Runs everything on the CPU. | There is no usable Level Zero GPU, or you need the CPU result to compare. |
| `--dump-layers FILE` | Writes each layer's output (raw F32). | You compare layers with another implementation (`tools/layer_diff.py`). |
| `--dump-kv FILE` | Writes the attention layers' KV cells at the end of the run. | You debug the KV cache. |
| `--dump-attn-from N` | With `--dump-attn FILE`: only the scans at position N or later. | You debug attention on a long context without a huge dump. |
| `--dump-mtp FILE` | Writes, for each generated token, 3 draft steps of logits and h (raw F32). | You compare the MTP head with another implementation. |
| `SLUICE_PLE_CPU=1` | Qwen4 on the GPU: runs the n-gram layer on the CPU in the middle of the forward, with a GPU drain, as before Q4.10n (the default fetches its table rows on the E-cores and runs the rest as GPU kernels). | You compare speed or results with the old path, or debug the n-gram layer. It is slower: the GPU idles for the layer. |
| `SLUICE_PLE_AHEAD=0` | Qwen4 on the GPU: turns off the read-ahead of the n-gram rows of the next prompt batch. By default, in a prompt of more than one batch, the E-cores read the table rows of each later batch while the batch before it runs, so the forward does not wait for the SSD at the n-gram layer after the first batch, as long as a batch takes longer than the reads of the next one (a batch whose read-ahead is not done yet waits at its start for the rest: `(n-gram wait)`). Only exactly `0` turns it off; it is read once, at the model's first prompt batch that has a next one. The output is the same either way; `--stats` shows `(n-gram wait)` and the line `n-gram      prompt read-ahead`. | You compare speed with and without the read-ahead, or rule it out while you debug the n-gram layer. Without it a long prompt waits for the table reads in every batch: measured on 23 December 2026 (one session, antirez, [results](../results.md#qwen4-35b-a3b-long-prompts-on-the-gpu)), an 8,192-token prompt took 21.21 s instead of 18.77 s (13% longer) and a 20,000-token prompt 57.36 s instead of 49.96 s (15% longer); a prompt of one batch (up to 2,048 tokens) is the same either way. |
| `SLUICE_IDX_CPU=1` | Qwen4 on the GPU: makes the indexer's keys (raw and pooled keys of the 10 attention layers that have an indexer) on the CPU in the middle of the forward, with a GPU drain at each of those layers, as before Q4.10i. The default makes them with GPU kernels and no drain; the keys are bit-identical either way. | You compare speed or results with the old path, or debug the indexer's keys. It is slower: the GPU idles for each of those layers, also in generation. |
| `SLUICE_Q4_MTP_GPU=0` | Qwen4 on the GPU: runs the MTP draft head on the CPU instead of the device. The default is the GPU (the load prints `gpu         MTP head on the GPU`, or `on the CPU` and why). The output is the same either way. | You compare the two heads, or the GPU head fails. |
| `SLUICE_Q4_MTP_FULL_CATCHUP=1` | Qwen4 with drafting, draft head on the GPU: over the prompt, and over the tokens that each drafting step confirms, the draft head normally computes only what later drafts read, and skips the rest of its layer. `1` makes it compute the whole layer there, as it did before; the prompt then takes longer, most of all a long one. Only the exact value `1` does this; it is read once. The drafts and the output are the same either way; "head experts used" in `--stats` is higher with `1`, because it then counts the prompt too. | You compare the two, or you suspect the short computation of a wrong draft. |
| `SLUICE_Q4_MTP_VOCAB=K` | The draft head scores only the K tokens it has seen most (decayed counts, kept per model and cleared when the head's sequence starts over: a new sequence, a FRESH start, a checkpoint load, a cache fill, or a pass at head position 0) instead of the whole vocabulary: the output matrix is 89% of the bytes a draft step reads on antirez's file. Takes effect with the head on the GPU; K must be a whole number; 0, unset, or the vocabulary size and more: the whole vocabulary. The trunk verifies every token, so by design the output does not change (checked stage by stage on the tiny model; not timed on a real file); acceptance does. | You measure acceptance and speed against K. |
| `SLUICE_HC_UNFUSED=1` | Qwen4 on the GPU: keeps the hyper-connection kernels as they were before Q4.10h-a: the norm of the four streams as four launches, its quantization (quantized weights) as another pass, and every combine as its own pass over the residual. The default runs the norm of all streams (and its quantization) in one launch and joins each combine with the norm of the mixer that follows it. | You compare speed or results with the unfused chain, or debug the hyper-connection kernels. The results are bit-identical on the forward tests (the combine is fused, not changed). The prompt may be slightly slower with the switch (measured about 4% at the default batch and none at `-b 512`, within the spread of the repeats: not established). |
| `SLUICE_GENERIC_EXPERTS=1` | Development, off by default: Qwen4 (and Qwen3.6) on the GPU: runs the prompt's routed experts of a Q4_K layer with the format-generic kernel instead of the usual one. The IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S and IQ1_M experts of DASLab's files use that kernel for the prompt without this setting (it is their GPU kernel); other types and layers with repacked (planar IQ3_S) slots keep their own kernel. Details: [SYCL kernels](../dev/sycl-kernels.md#the-format-generic-routed-expert-kernel-q410k-b). |
| `SLUICE_GENERIC_EXPERTS_NT=N` | Development, for the format-generic kernel (DASLab's low-bit experts, or Q4_K with `SLUICE_GENERIC_EXPERTS=1`): the tiles of one expert that a sub-group handles together: 1 or 2 (unset, 0 or not a number: 2 for IQ2_XS, IQ2_S and IQ1_M, 1 for the other types; any other number is not refused and means 2). 1 is faster for Q4_K. | You tune that kernel's tile shape. |
| `SLUICE_PACK_ONCE=1` | Qwen4 on the GPU, prompt batches of 64 tokens or more: packs each BF16 block input once for every product that reads it, runs DeltaNet's alpha and beta as one launch, and makes the routed experts' down input (silu, quantization, packing) in one launch. The routed experts' part does not apply to DASLab's low-bit types or with `SLUICE_GENERIC_EXPERTS=1`. Off by default until it has been timed on the GPU (Q4.10k-d-draft: its pack passes are checked on the laptop GPU by `sycl_pack`; its products and its speed are not). | You time or check it (`test_sycl_pack` with `SYCL_PACK_PRODUCTS=1` first). |
| `SLUICE_GPU_SPARSE=0` or `1` | Qwen4 on the GPU: for a context past 2,051 tokens the indexer selects the cells and the attention reads them on the device (the sparse path, [GPU backend](../dev/gpu-backend.md)). **On by default** when the run's context (`-c`) is past 2,051 tokens; inside it the dense path runs unchanged and no scratch is made. `1` forces it on for any context (the tests of the tiny model, whose reach is 35 tokens); `0` turns it off: the GPU then stops at 2,051 tokens of context with a message, as it did before the long-prompt step, and `--cpu` is the way to go on. | You want the old stop at 2,051 tokens on the GPU (`0`), or a test needs the sparse path on a short context (`1`). |
| `SLUICE_LP_SCORE_MB=N` | Development, on the sparse path (a context past 2,051 tokens on the GPU): the budget in MiB of the block-score buffer, which sets how many tokens a chunk of the selection holds. The default is 32. A larger budget takes more device memory and fewer chunks; the results are the same. `0` or a value that is not a number stops the load. | You tune the sparse path (B4). |
| `SLUICE_LP_SCORE_MX=0` | Qwen4 on the GPU, on the sparse path (a context past 2,051 tokens): the scores that decide which blocks of the context a token attends to are computed on the GPU's matrix engine by default. `0` computes them with the plain kernel instead, which is much slower at long contexts. Only the exact value `0` does this; it is read once. The two kernels can differ in the last bits of a score, so in rare near ties they pick a different block, and a long output can then differ in places. | You compare speed or results with the plain kernel, or you suspect the matrix-engine kernel of a wrong result. |
| `SLUICE_LP_FLASH_GATHER=1` | Qwen4 on the GPU, on the sparse path (a context past 2,051 tokens): the attention over the picked blocks reads the keys of each block where they are by default. `1` runs the older kernel, which copies the keys of most blocks first and is slower. Only the exact value `1` does this; it is read once. The results are the same, bit for bit. | You compare the speed of the two, or you suspect the default kernel of a wrong result. |
| `SLUICE_LP_CHUNK=N` | Development, on the sparse path (a context past 2,051 tokens on the GPU): the most tokens a chunk of the selection holds. The default is 1024. It sizes the buffers of the picks and cell lists (about 10 KiB a token) and, up to 256 tokens, the attention's split partials (about 64 KiB a token); the results are the same. A value below 1 stops the load. | You tune the sparse path (B4). |
| `SLUICE_GPU_PROFILE=1` | Qwen3.6 on the GPU: prints GPU time per kind of step at exit. Qwen4 on the GPU: for every batch of 256 tokens or more, after the batch, prints one table to stderr: the header `gpu profile q4 batch N: pos0=P n=N outputs=O, wall W s (steps run one at a time):` (N counts the printed tables from 1 over the process, the warm pass included), one row per stage (`stage seconds percent runs`) and a last `(not timed)` row for the wall time not in any stage. Stages: `batch_setup`, `ple`, `hc_mix`, `deltanet`, `idx_keys`, `idx_pool`, `attn_qkv_idxq`, `attn_dense`, the sparse path's `lp_q_norm`, `lp_idx_rope`, `lp_idx_score`, `lp_idx_topk`, `lp_idx_cells`, `lp_attn_tokens`, `lp_attn_reduce` (and `lp_attn_list` for the plain test kernel), `attn_out`, `moe_route`, `moe_handoff`, `moe_experts`, `moe_shared`, `layer_end` and `head_mix` (their coverage is in [GPU backend](../dev/gpu-backend.md#timing-and-debug-switches)). `SLUICE_GPU_PROFILE=2` splits six of these stages further, for Qwen4 only: `hc_mix`, `deltanet`, `attn_qkv_idxq`, `moe_route`, `moe_experts` and `moe_shared` each become several rows, one per kind of call, such as `deltanet.wqkv` (the names are on the same page); it waits for the GPU more often, so the batch takes longer still. Smaller batches (generation, draft verify) are not profiled and add no waits, unless the test switch `SLUICE_TEST_Q4_PROF_DECODE=1` is also set: then one more table at exit adds up all these small batches (same page of the GPU backend). | You tune or diagnose speed. Every stage mark waits for the GPU, so the stages run one at a time and the batch takes longer than an unprofiled one; its sum can differ from an unprofiled batch's time. |
| `SLUICE_BF16_OWN=0` | On the GPU, the large BF16 products (64 or more tokens in a batch, 8 or more weight rows) use sluice's own matrix kernels by default since KO-BF16-SWITCH W1 (23 December 2026). `SLUICE_BF16_OWN=0` turns them off: these products then use the in-house kernel (the kernel on the GPU's matrix engines, `mm_bf16_xmx<2>`). Only the exact value `0` turns them off; unset, empty, `1` or any other value leaves them on. Both kernels are correct (every bench case within 1e-5 of the largest value of a host reference, and the reference tests against llama.cpp pass with them); their results are bit for bit equal except on the split-K products, where the own kernels add their partial sums in another order (within 1e-5). Since KO-BF16-TUNE K1 and K2 (2026-12-22) the products that are not split-K use newer configurations (E3, and E5 for the weights of 256 values a row or fewer) ([SYCL kernels](../dev/sycl-kernels.md)). Dated measurements of the own kernels against Intel's oneMKL, which sluice used for these products until KO-BF16-SWITCH W2 (23 December 2026), are in [results](../history/2026-12-results/results.md#qwen4-the-own-bf16-prompt-kernels-after-ko-bf16-tune-k1-and-k2-22-december-2026-measured). Device memory: when the GPU backend is created with the own kernels on (the default), the load prints `gpu         own BF16 kernels: P + Q bytes of device scratch ... reserved for batches of up to N tokens, allocated at the first own product`, and from the first own product the process holds P + Q bytes on the device until it ends (N is the smaller of `-b` and `-c`). With `SLUICE_BF16_OWN=0` at the start nothing is reserved and no such line is printed. For antirez's file at the defaults that is 75,628,544 bytes (about 72 MiB); it grows with `-b`: 151,257,088 bytes (144.25 MiB) at `-b 4096`; the formula and the other files are in [SYCL kernels](../dev/sycl-kernels.md). The blocks are sized once since 2026-12-20 because growing them inside a prompt went with the slow runs: in the session of 2026-12-21 the slow runs at the default batch were 0 of 24 with the blocks sized once and 13 of 24 in a build from before (one-sided Fisher p 1.29e-05). That is one session; the cause of the slow runs is not understood. | You want the in-house kernel: to compare it with the own kernels, to reproduce a result measured with it, or because you suspect the own kernels (report it). |
| `SLUICE_GPU_TRACE=1` | Development. After every GPU kernel entry of layer 0 one line `gputrace: <kernel> layer 0 n=... keep=... pos=...` (the batch shape is set for Qwen4 only), then a wait for the GPU. A device loss in layer 0 is then reported at the kernel that caused it; one in a later layer is not named by the trace. | You hunt a GPU fault. The waits slow layer 0 and change the timing. |
| `SLUICE_GPU_TIMING=1` | Prints the GPU busy and idle time of each big batch (the CPU-side split, with `prefetch waits`). The value `2` also prints a per-layer table: wait for the GPU, handoff including the wait for unfinished reads, enqueue, prefetch call, prefetch wait, cycle, in ms. Qwen3.6 prints it for batches of 1,024 tokens or more. Qwen4 prints, for batches of 256 tokens or more (the 512-token chunks of `-b 512` included), one line (`gpu timing q4`) with the handoffs' time (the waits for reads included), the prefetch waits, the read-ahead calls, misses and hits, and the CPU time in the indexer's keys (`CPU indexer keys`: 0 s with the keys on the GPU, the time of `model_idx_prepare` with `SLUICE_IDX_CPU=1`), and with `2` a per-layer table (`gpu layers q4`: handoff, prefetch wait, read-ahead call in ms, misses, hits). | You check whether the GPU waits for the CPU, or how long the expert reads of a prompt block it. |
| `SLUICE_SLOW_DIAG=1` | Qwen4, batches of 256 tokens or more: after the batch one line `slowdiag n=...: all enqueued at X ms, GPU done at Y ms (...), mode 1, end at epoch T` (X: the host has queued all layers; Y: the GPU has finished; T: the wall clock, to line the line up with system samples). The value `2` also waits for the GPU after every layer and prints each layer's time (`slowdiag layer N ... layer ms`); that changes how host and GPU overlap. With the own BF16 kernels on (the default since KO-BF16-SWITCH W1; not with `SLUICE_BF16_OWN=0`) each batch adds `slowdiag own bf16 scratch: reserved P + Q bytes, held H bytes, A allocations, F frees` (the own BF16 kernels' device blocks: their reservation, what is held, and every allocation and free since the start; after the first own product A stays at the number of blocks with a reservation, 2 for antirez's file, and F at 0). Off by default and then nothing runs. | A warm prompt sometimes takes about twice as long ([Q4.10s](../history/2026-12-results/results.md#the-slow-prompt-mode-q410s)) and you want to see which layers are slow. |
| `SLUICE_SYCL_NO_PREFETCH=1` | Turns the expert read-ahead off, for Qwen3.6 and Qwen4 on the GPU. With it Qwen4's prompt takes the path it had before Q4.10e: no quota, no ordering key, no read-ahead call. | You time what the read-ahead does (the A/B), or you rule it out when you debug a result. The results are byte-identical either way. |
| `SLUICE_Q4_PREFETCH_MIN=N` | Qwen4 on the GPU: the smallest batch, in tokens, that reads experts ahead. The default is 1024. Below it a batch reads only the experts its router picks. It must be a whole number from 2 up: 0, a negative number, text, a number that does not fit an int and 1 are refused at start with a message (a threshold of 1 or less would make every decode token read ahead). Qwen3.6 keeps 1024. | You tune the read-ahead. A smaller N reads ahead in the 512-token chunks of `-b 512` too, which was slower in the sweep (`docs/history/2026-12-results/results.md`, Q4.10e). |
| `SLUICE_PREFETCH_AHEAD=N` | The number of layers whose experts sluice reads ahead of the layer that it hands off. This is an upper bound. The default is 3. [expert cache](../dev/expert-cache.md) explains how the depth that sluice uses for each cache comes from it. The value 0 uses the earlier pattern of one layer ahead. The value 4 reads more than an 8 GiB cache keeps and is slower. | You tune prefetch on a machine with a different NVMe or cache size. |
| `SLUICE_FULL_SMALL_CACHE=0` | Turns off the cache split that gives the slot-size groups of 1 and 2 layers slots for all their layers. [expert cache](../dev/expert-cache.md) has the budget rule and the slot numbers at 8192 MiB. The split differs from about 8 GiB up to the size where the byte share already holds both layers. This includes `--mem-target-gib 10`: at 10240 MiB, 6626 + 358 + 256 become 6444 + 512 + 256. The sizes 600 to 4096 and 16384 MiB do not change. | You compare against the older split, or you need the few hundred MiB back for the big cache. |
| `SLUICE_SYCL_PLANAR=0/1` | 0 keeps the routed IQ3_S gate/up expert slots in the GGUF layout. The default 1 stores them planar and repacks them after each NVMe read. The bytes, the slot size and the outputs are the same bit for bit, and generation is about 1.4 tok/s faster. [SYCL kernels](../dev/sycl-kernels.md) says where the repack runs. `--dump-attn` turns it off by itself (with a note on stderr). | You compare against the old layout. |
| `SLUICE_SYCL_QUOTA=0/1` | Forces the per-layer quota off or on. The default is on when the quota share per layer is at least an eighth of a layer. | You tune the cache for a size that nobody measured. |
| `SLUICE_SYCL_CLASSIC_BELOW=W` | A cache that holds fewer than W layers' worth of slots (slots / experts per layer) reads one layer ahead with the older call (`ec_prefetch`) instead of the read-ahead queue. The default is 0 (never). | Tuning only. At `--cache-mib 600` it measured the same as the default. |
| `SK_EXP_NOMV=1` | Single-token routed experts and routed experts of 2 to 3 tokens run the `joint_matrix` kernels (the path of the earlier kernels) instead of the few-member kernel. [SYCL kernels](../dev/sycl-kernels.md) says how sluice picks one. Both give the same bits. The old path is 4 to 6 ms/token slower. | You time the old path, or you rule out the new kernel when a result looks wrong. |
| `SYCL_LAYER_*` (test harness `test_sycl_kernels`, not sluice) | `SYCL_LAYER_DUMP`, `_N` and `_IL` choose the expert-id dump, its token count and the layer of the layer case. `SYCL_LAYER_ONLY=1` runs only that case. `SYCL_LAYER_NOSAMPLE=1` skips its CPU check. `SYCL_LAYER_VARIANT=k` forces table variant k. `SYCL_LAYER_VARIANTS=1` (with `SYCL_CHECK_TIME=1`) times every variant of each matrix. `SYCL_CHECK_TIME` alone no longer runs that sweep. `tools/sycl/y5b_layer.sh` drives them. | |
| `SLUICE_PREFETCH_BLOCKING=1` | Every prefetch waits for its own reads, as before the reads went to a queue in the background. | You compare against the old behavior. The tests use it. |

Set a switch in front of the command, for example `SLUICE_GPU_TIMING=1 build/sluice ...`. The code reads the two timing switches as numbers. Any non-zero value turns them on.

## sluice-agent environment variables

`sluice-agent` (docs/dev/agent.md) reads these; each has the option of the same name in lower case (`--theme`, `--tool-rounds`, ...), and the option wins. They are not keys of the config file.

| Variable | Default | What it sets |
|---|---|---|
| `SLUICE_AGENT_THEME` | `dark` | The colours of the chat screen: `dark`, `light` or `auto` (`--theme`). |
| `SLUICE_AGENT_TOOL_ROUNDS` | 20 | The most rounds of tool calls in one turn, 1 to 1000 (`--tool-rounds`). |
| `SLUICE_AGENT_COMPACT_KEEP` | 2 | The turns that `/compact` keeps as they are, 1 to 50 (`--compact-keep`). |
| `SLUICE_AGENT_COMPACT_AT` | 75 | The share of the context (percent) at which `/compact` is offered; 0 never offers (`--compact-at`). Applies only when `SLUICE_AGENT_AUTO_COMPACT_AT` is 0. |
| `SLUICE_AGENT_AUTO_COMPACT_AT` | 80 | The share of the context (percent), counted with the room for the answer, at which the conversation is compacted by itself, also before a retry after a length stop; 1 to 99, 0 turns it off (`--auto-compact-at`). [agent](../dev/agent.md#compacting). |
| `SLUICE_AGENT_CONTEXT_TOKENS` | what the server's model list says | The model's context in tokens, 256 to 16000000 (`--context-tokens`). |
| `SLUICE_AGENT_COMMAND_TIMEOUT` | 120 | The time limit of a command in seconds, 1 to 3600 (`--command-timeout`). |
| `SLUICE_AGENT_APPROVAL_DELAY` | 600 | How long a new approval card ignores the keys, in milliseconds, 0 to 10000 (`--approval-delay`). |
| `SLUICE_AGENT_HOME_READ` | none | Folders or files of your home that commands may read, separated by `:` (`--home-read`, which can be given more than once). |
| `SLUICE_AGENT_PERSONA` | `gideon` | `gideon`, or `none` for a plain assistant (`--persona`). |
| `SLUICE_AGENT_PROMPT_DIR` | none | The only folder in which the prompt files are looked for; without it: your config folder, the installed `share/sluice/agent/`, then the source tree (not for the program of the [tarball](setup.md#install-from-the-tarball)) (docs/dev/agent.md, The system prompt). |

## sluice-download environment variables

`sluice-download` ([Download models](download.md)) reads these environment variables. Command-line flags override them.

| Variable | Default | What it sets |
|---|---|---|
| `SLUICE_DOWNLOAD_SOURCES` | `https://huggingface.co` | Space-separated or comma-separated list of fallback source base URIs (`--source`). |
| `SLUICE_CATALOG_FILE` | installed `share/sluice/catalog/models.catalog`, then `catalog/models.catalog` | Path to the pinned model catalog file (`--catalog`). |
