# Runbook: All command-line options

This page lists every option and alias for the four shipped user programs: `sluice-server`, `sluice-agent`, `sluice-cli`, and `sluice-download`. Command-line flags override `config.json` and the model profile ([Settings](settings.md)).

The `sluice` binary stays in the build tree as an internal benchmark and test tool and is not installed.

## sluice-server

`sluice-server` keeps one model loaded and serves OpenAI (`/v1/chat/completions`, `/v1/models`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) requests over HTTP or a Unix socket. With no arguments, it loads `default_model` and `server` defaults from `config.json`.

You can pass a `.sluice` v1 model path or a catalog name as a positional argument (`sluice-server qwen4-xe2-q3l-d8`) instead of `-m`. When `--ngram-table` is omitted for a Qwen4 model, `sluice-server` checks the catalog entry and sibling `BF16` table files in the same folder.

| Option | Default | What it does |
|---|---|---|
| `-m FILE`, `--model FILE` | `default_model` in `config.json` | `.sluice` v1 model path or catalog name (can also be passed positionally). |
| `--config FILE` | `$SLUICE_CONFIG_FILE`, then `~/.config/sluice/config.json` | Read settings and model entries from `FILE`. |
| `--no-config` | off | Ignore `config.json`. |
| `-P NAME`, `--preset NAME` | model default | Default preset from the profile or `config.json` for requests that do not pick one. |
| `-c N`, `--ctx-size N` | `32768` | Context size in tokens. |
| `-b N`, `--batch-size N` | `2048` | Prompt batch size in tokens. |
| `-t N`, `--threads N` | `4` (GPU) or `8` (CPU) | CPU worker thread count. |
| `--cpus LIST\|all` | P-cores first | CPUs for the worker pool (for example `0-3,6,8-9` or `all` physical cores). |
| `--no-pin` | off | Do not pin worker threads to specific CPUs. |
| `--gpu` | on | Decode on the integrated GPU (default when built with SYCL). |
| `--cpu` | off | Decode on the CPU only. |
| `--ngram-table FILE` | auto-detected | Qwen4 only: read the standalone `BF16` n-gram table from `FILE`. |
| `--mmproj FILE` | auto-detected | Vision projector GGUF file (enables multimodal image input). |
| `--vision-device D` | `auto` | Vision encoder device: `auto`, `npu`, or `cpu`. |
| `--vision-cache-dir DIR` | none | Optional directory for cached compiled vision graphs. |
| `--steer FILE` | none | Load an activation steering vector (GGUF control vector or raw `SLVS` f32 file). |
| `--steer-scale F` | `0` | Default steering strength (`-100` to `100`). Requests can override with `steer_scale`. |
| `--steer-mode M` | `add` | Steering mode: `add` or `project`. |
| `--steer-layers A-B` | all in file | Zero-indexed inclusive layer range (or single layer `A`). |
| `--lora PATH[:SCALE]` | none | Apply a GGUF LoRA adapter at run time (repeatable; default scale `1.0`). |
| `--cache-mib N` | governor or config | Fixed expert cache size in MiB. Restore points come out of this budget. |
| `--draft-max N` | profile (`1` Qwen4) | Speculative drafting depth with the MTP head (`0` disables). |
| `--draft-model FILE` | none | Companion GGUF file holding the MTP draft head. |
| `--restore-points-mib N` | `512` | Memory budget in MiB for saved conversation restore points (`0` disables). |
| `--temp F` | profile / `config.json` | Default sampling temperature (`0` for greedy). Requests may override. |
| `--top-p F` | profile / `config.json` | Default nucleus sampling threshold (`0` to `1`). |
| `--top-k N` | profile / `config.json` | Default top-k sampling limit (`0` disables). |
| `--min-p F` | profile / `config.json` | Drop tokens below `F` times the top token probability (`0` disables). |
| `--presence-penalty F` | profile / `config.json` | Subtract `F` from logits of recent distinct generated tokens. |
| `--think on\|off` | profile / `config.json` | Default thinking mode. |
| `--effort LEVEL` | profile / `config.json` | Default reasoning effort level (or `off`). |
| `--mem-target-gib N` | auto (up to 24 GiB) | Keep total process memory near `N` GiB with the governor (`0` fixes the cache). |
| `--idle-release SECONDS` | `300` | Release the expert cache after `SECONDS` without a request (`0` disables). |
| `--idle-floor-mib N` | minimum | Cache size kept while released (and minimum governor floor). |
| `--grow-background on\|off` | `on` | GPU: start with a small cache and grow it in the background. |
| `--preload-hot on\|off` | `on` with hot list | GPU: preload hot experts while no request waits. |
| `-a ADDR`, `--host ADDR` | `127.0.0.1` | Numeric IP address for the TCP HTTP listener. |
| `-p N`, `--port N` | `8080` | TCP port for the HTTP listener (`0` lets the OS pick a free port). |
| `-u [PATH\|auto]`, `--unix [PATH\|auto]` | from `config.json` (else auto if `XDG_RUNTIME_DIR` set) | Listen on a Unix socket (mode `0700` folder). Bare or `auto` uses `$XDG_RUNTIME_DIR/sluice/server.sock` (put bare `--unix` after a positional model, or pass `--unix auto`). Alone, TCP is disabled. |
| `--api-key-file FILE` | none | Require TCP requests to send the API key from the first line of `FILE`. |
| `--allow-open-bind` | off | Allow binding a non-loopback `--host` without an API key. Do not use on untrusted networks. |
| `--no-web` | off | Disable the built-in web console (`GET /` and `/web/*`). |
| `--queue N` | `4` | Maximum requests waiting behind the active request (`0` to `64`). |
| `--max-prompt-bytes N` | `4194304` (4 MiB) | Maximum prompt text size accepted per request. |
| `--max-prompt-tokens N` | none | Maximum prompt token count accepted per request. |
| `-h`, `--help` | none | Print usage text and exit. |
| `-V`, `--version` | none | Print `sluice-server <version>` and exit. |

## sluice-agent

`sluice-agent` is a terminal coding agent. Without `--url` or `--port` (and without a healthy default `$XDG_RUNTIME_DIR/sluice/server.sock`), it auto-starts a private `sluice-server` from `config.json`, forwards engine/config flags to it, and stops it on exit. Command-line flags override `SLUICE_AGENT_*` environment variables ([Settings](settings.md#sluice-agent-environment-variables)).

| Option | Default | What it does |
|---|---|---|
| `-C DIR`, `--project DIR` | current directory | Project folder the agent can read and edit. |
| `-u URL`, `--url URL` | auto-detect or auto-start | Server address: `http://HOST[:PORT]`, `:PORT` (`http://127.0.0.1:PORT`), or `unix:/path`. Disables auto-start. |
| `--port N` | none | Shorthand for `--url http://127.0.0.1:N`. Disables auto-start. |
| `--allow-remote` | off | Allow connecting to an unencrypted address outside this machine and local network. |
| `--api-key-file FILE` | none | Read the server API key from the first line of `FILE` (TCP only). |
| `--chat` | off | Plain chat mode: no coding tools, no persona, no default system prompt, `non-thinking` preset by default (same as running `sluice-cli`). |
| `--config FILE` | `$SLUICE_CONFIG_FILE`, then `~/.config/sluice/config.json` | Read model defaults and auto-start settings from `FILE`. |
| `--no-config` | off | Ignore `config.json`. |
| `-m NAME`, `--model NAME` | `default_model` in `config.json` | Model name sent in requests, or catalog name / `.sluice` path when auto-starting (also accepted positionally). |
| `--image FILE` | none | Attach an image file (JPEG, PNG, WebP, GIF, or BMP) to the first prompt (repeatable). |
| `-P NAME`, `--preset NAME` | `non-thinking` in `--chat` mode | Preset name from `config.json` or the profile (forwarded to auto-started server). |
| `-c N`, `--ctx-size N` | `config.json` / `32768` | Context size in tokens (forwarded to auto-started server). |
| `-b N`, `--batch-size N` | `config.json` / `2048` | Prompt batch size in tokens (forwarded to auto-started server). |
| `-t N`, `--threads N` | `config.json` / auto | CPU worker thread count (forwarded to auto-started server). |
| `--cpus LIST\|all` | `config.json` / P-cores first | CPUs for the worker pool (forwarded to auto-started server). |
| `--no-pin` | off | Do not pin worker threads to specific CPUs (forwarded to auto-started server). |
| `--cpu` | off | Decode on the CPU only (forwarded to auto-started server). |
| `--gpu` | on | Decode on the GPU (forwarded to auto-started server). |
| `--cache-mib N` | `config.json` / governor | Fixed expert cache size in MiB (forwarded to auto-started server). |
| `--draft-max N` | `config.json` / profile | Speculative drafting depth (forwarded to auto-started server). |
| `--draft-model FILE` | `config.json` | Companion GGUF draft head (forwarded to auto-started server). |
| `--ngram-table FILE` | auto-detected | Qwen4 n-gram table file (forwarded to auto-started server). |
| `--temp F` | `config.json` / preset | Default temperature (forwarded and sent with requests). |
| `--top-p F` | `config.json` / preset | Default top-p threshold (forwarded and sent with requests). |
| `--top-k N` | `config.json` / preset | Default top-k limit (forwarded and sent with requests). |
| `--min-p F` | `config.json` / preset | Default min-p threshold (forwarded and sent with requests). |
| `--presence-penalty F` | `config.json` / preset | Default presence penalty (forwarded and sent with requests). |
| `--think on\|off` | `config.json` / preset | Default thinking mode (forwarded and sent with requests). |
| `--effort LEVEL` | `config.json` / preset | Default reasoning effort level (forwarded and sent with requests). |
| `--lora PATH[:SCALE]` | `config.json` | Apply a GGUF LoRA adapter (repeatable; forwarded to auto-started server). |
| `--steer FILE` | `config.json` | Activation steering vector (forwarded to auto-started server). |
| `--steer-scale F` | `config.json` | Default steering strength (forwarded to auto-started server). |
| `--steer-mode M` | `config.json` | Steering mode: `add` or `project` (forwarded to auto-started server). |
| `--steer-layers A-B` | `config.json` | Zero-indexed inclusive layer range (forwarded to auto-started server). |
| `--mem-target-gib N` | `config.json` / auto | Memory governor target in GiB (forwarded to auto-started server). |
| `--idle-release SECONDS` | `config.json` / `300` | Expert cache idle release seconds (forwarded to auto-started server). |
| `--idle-floor-mib N` | `config.json` / minimum | Cache floor while idle-released (forwarded to auto-started server). |
| `--grow-background on\|off` | `config.json` / `on` | Background cache growth on GPU (forwarded to auto-started server). |
| `--preload-hot on\|off` | `config.json` / `on` | Hot-list cache preload on GPU (forwarded to auto-started server). |
| `--restore-points-mib N` | `config.json` / `512` | MiB for conversation restore points (forwarded to auto-started server). |
| `-p PROMPT`, `--once PROMPT` | off | Send one prompt, print the streamed reply to stdout, and exit (no tools). |
| `--task TEXT\|@FILE` | off | Run a non-interactive tool loop with a plain stdout transcript (approvals refused). |
| `--record FILE` | none | With `--task`: write a JSON run record to `FILE` (outside `--project`). |
| `--task-time-limit S` | none | With `--task`: stop after `S` seconds (exit status `6`). |
| `-r [ID]`, `--resume [ID]` | off | Continue the latest saved session for `--project`, or session `ID`. |
| `--persona NAME` | `gideon` (`SLUICE_AGENT_PERSONA`) | `gideon` or `none` (plain assistant; safety rules stay). |
| `--prompt FILE` | `MODEL.prompt`, `default.prompt`, or built-in | Path to a custom system prompt file. |
| `--settings FILE` | none | Per-model settings in sluice profile format (for example `src/agent/models/qwen4.profile`). |
| `-n N`, `--max-tokens N` | server context limit | Maximum reply length in tokens. |
| `--context-tokens N` | server `/v1/models` value | Override context length (`256` to `16000000`, `SLUICE_AGENT_CONTEXT_TOKENS`). |
| `--compact-keep N` | `2` (`SLUICE_AGENT_COMPACT_KEEP`) | Recent turns kept verbatim during compaction. |
| `--auto-compact-at PERCENT` | `80` (`SLUICE_AGENT_AUTO_COMPACT_AT`) | Auto-compact older turns at `PERCENT` of context (`0` disables). |
| `--compact-at PERCENT` | `75` (`SLUICE_AGENT_COMPACT_AT`) | Offer manual `/compact` at `PERCENT` when `--auto-compact-at 0` (`0` disables). |
| `--tool-rounds N` | `20` (`SLUICE_AGENT_TOOL_ROUNDS`) | Maximum rounds of tool calls in one turn. |
| `--command-timeout S` | `120` (`SLUICE_AGENT_COMMAND_TIMEOUT`) | Timeout in seconds for each sandboxed shell command. |
| `--home-read PATH` | none (`SLUICE_AGENT_HOME_READ`) | Allow sandboxed commands read-only access to `PATH` in your home folder (repeatable). |
| `--approval-delay MS` | `600` (`SLUICE_AGENT_APPROVAL_DELAY`) | Milliseconds a new approval card ignores keypresses. |
| `--timeout SECONDS` | `600` | Give up after `SECONDS` with no bytes from the server. |
| `--theme NAME` | `dark` (`SLUICE_AGENT_THEME`) | Terminal color theme: `dark`, `light`, or `auto`. |
| `--ascii` | off (auto without UTF-8) | Draw the screen with ASCII characters only. |
| `--mouse` | on (fixed screen) | Capture mouse wheel, clicks, and drag-to-copy. |
| `--no-mouse` | off (on with `--main-screen`) | Disable mouse capture. |
| `--main-screen` | off | Render on the main screen with native scrollback (keeps conversation on exit). |
| `-h`, `--help` | none | Print usage text and exit. |
| `-V`, `--version` | none | Print `sluice-agent <version>` and exit. |

## sluice-cli

`sluice-cli` is a relative symlink to `sluice-agent` that runs in plain chat mode (`--chat`): no coding tools, no persona, no default system prompt, and the `non-thinking` preset by default. It connects to `--url`, a healthy `$XDG_RUNTIME_DIR/sluice/server.sock`, or auto-starts a private `sluice-server` from `config.json`.

It accepts all shared connection, model, `config.json`, generation, memory, screen, compaction, and session options listed under [sluice-agent](#sluice-agent) above (including `-p`/`--once`, `-u`/`--url`, `--config`, `--no-config`, `-m`/`--model`, `--image`, `-P`/`--preset`, `-c`, `-b`, `-t`, `--cpus`, `--no-pin`, `--cpu`, `--gpu`, `--cache-mib`, `--draft-max`, `--draft-model`, `--ngram-table`, `--temp`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--think`, `--effort`, `--lora`, `--steer*`, `--mem-target-gib`, `--idle-release`, `--idle-floor-mib`, `--grow-background`, `--preload-hot`, `--restore-points-mib`, `-n`, `-r`, `--mouse`, `--no-mouse`, `--main-screen`, `--theme`, `--ascii`, `--allow-remote`, `--compact-keep`, `--compact-at`, `--auto-compact-at`, `--context-tokens`, `--settings`, `--prompt`, `--timeout`, `-h`/`--help`, `-V`/`--version`).

Coding-agent-only options (`-C`/`--project`, `--task`, `--record`, `--task-time-limit`, `--tool-rounds`, `--command-timeout`, `--home-read`, `--approval-delay`, `--persona`) and server listen options (`--host`, `--port`, `--unix`, `--api-key-file`, `--allow-open-bind`, `--queue`) are not accepted by `sluice-cli`.

## sluice-download

`sluice-download` downloads and verifies pinned model files from `config.json` into `<dir>/<model>/<filename>` ([Download models](download.md)).

| Option | Default | What it does |
|---|---|---|
| `--list` | off | List every configured model entry and exit. |
| `--info NAME` | none | Show target path, URL, size, SHA-256, license, presets, and paired table for `NAME`. |
| `--dir DIR` | `models_dir` from `config.json`, else `models` | Base directory for downloaded files. |
| `--source URI` | `SLUICE_DOWNLOAD_SOURCES`, else `https://huggingface.co` | Source base URI (repeatable to try mirrors in order). |
| `--config FILE` | `$SLUICE_CONFIG_FILE`, then default `config.json` | Read model entries from `FILE`. |
| `--verify-only` | off | Check existing file size and SHA-256 without downloading. |
| `--no-table` | off | Skip downloading the paired n-gram table. |
| `--no-mmproj` | off | Skip downloading the paired vision projector (`mmproj`). |
| `-h`, `--help` | none | Print usage text and exit. |
| `--version` | none | Print `sluice-download <version>` and exit. |
