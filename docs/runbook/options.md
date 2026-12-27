# Runbook: All command-line options

This page lists every command-line option for `sluice`, `sluice-server`, `sluice-agent`, and `sluice-download`. Options on the command line override values from `~/.config/sluice/config` and from the model profile ([Settings](settings.md)).

## sluice

`sluice` runs one prompt (`-p`, `-f`, or `--tokens`) or opens a full-screen terminal chat (`--tui`).

| Option | Default | What it does |
|---|---|---|
| `-m FILE` | config `model` | Path to the GGUF model file. |
| `--config FILE` | `~/.config/sluice/config` | Read defaults from `FILE` instead of the default config file. |
| `--no-config` | off | Ignore `~/.config/sluice/config`. |
| `-P NAME`, `--preset NAME` | profile default | Apply a named preset from the model profile. An unknown name lists available presets. |
| `--tui` | off | Open the full-screen terminal chat interface. |
| `-p TEXT` | none | Run one prompt from `TEXT` and exit. |
| `-f FILE` | none | Read one prompt from `FILE` and exit. |
| `--tokens FILE` | none | Read prompt token IDs (one per line) from `FILE` and exit. |
| `--chat` | off | Wrap a one-shot prompt in the model chat template. |
| `--system TEXT` | profile default | Set the system prompt in `--tui` (`/system` changes it during chat). |
| `--tools off\|ask\|auto` | `auto` | Control read-only tools (`list_dir`, `read_file`, `find_files`, `search`) in `--tui`. `ask` prompts on every call, `auto` allows files inside the root and asks on hidden or secret files, `off` disables tools. |
| `--tools-root DIR` | current directory | Root directory that read-only tools can access in `--tui`. |
| `--tools-max-calls N` | `8` | Maximum tool calls allowed per user turn in `--tui`. |
| `--tui-mouse on\|off` | `on` | Capture mouse wheel and clicks in `--tui`. `off` leaves terminal text selection active. |
| `--gpu` | on | Decode on the integrated GPU (default when built with SYCL). |
| `--cpu` | off | Decode on the CPU only. |
| `-n N` | `128` | Maximum number of tokens to generate. |
| `-c N` | `32768` | Context size in tokens. |
| `-b N` | `2048` | Prompt batch size in tokens. |
| `-t N` | `4` (GPU) or `8` (CPU) | CPU worker thread count. |
| `--cpus LIST\|all` | discovered P-cores first | CPUs for the worker pool, such as `0-3,6,8-9` or `all` physical cores (one sibling per core). Config key `cpus`. |
| `--no-pin` | off | Do not pin worker threads to specific CPUs. |
| `--ngram-table FILE` | model built-in part | Qwen4 only: read the n-gram table from `FILE` instead of the model's part file. |
| `--steer FILE` | none | Load an activation steering vector (GGUF control vector or raw `SLVS` f32 file). |
| `--steer-scale F` | `0` | Activation steering strength (`-100` to `100`). `0` leaves output byte-identical. |
| `--steer-mode M` | `add` | Activation steering mode: `add` (add scaled direction) or `project` (remove component along unit direction). |
| `--steer-layers A-B` | all in file | Zero-indexed inclusive layer range (or single layer `A`) where steering is applied. |
| `--lora PATH[:SCALE]` | none | Apply a GGUF LoRA adapter at run time without changing model weights. Repeatable; default scale is `1.0`. Overrides the `lora` config key. |
| `--cache-mib N` | `8192` or preset | Fixed size of the routed-expert cache in MiB. |
| `--mem-target-gib F` | auto in `--tui` (up to 24 GiB, max 75% RAM/cgroup); `0` in one-shot | Keep total process memory near `F` GiB by resizing the expert cache. Replaces `--cache-mib`. `0` disables the governor. |
| `--idle-release S` | `300` in `--tui`; `0` in one-shot | Give the expert cache and GPU imports back after `S` seconds idle. `0` disables release. |
| `--idle-floor-mib N` | minimum (1 layer per pool) | Cache size kept while released. |
| `--grow-background on\|off` | `on` in `--tui` | GPU: start with a small cache and grow it in the background. |
| `--preload-hot on\|off` | `on` when hot list exists | GPU: fill free cache slots from `profiles/<arch>.hotlist` while waiting for input. |
| `--temp F` | profile / GGUF | Sampling temperature (`0` for greedy). |
| `--top-k N` | profile / GGUF | Keep the top `N` candidate tokens. |
| `--top-p F` | profile / GGUF | Nucleus sampling threshold. |
| `--min-p F` | profile | Drop tokens below `F` times the top token probability (`0` disables). |
| `--presence-penalty F` | profile | Subtract `F` from the logit of each distinct token seen in the last 64 generated tokens. |
| `--think on\|off` | profile | With `--chat`: open the thinking block (`on`) or close it empty (`off`). |
| `--seed N` | `1` | Random number seed for sampling. |
| `--ignore-eos` | off | Keep generating past end-of-turn tokens (for benchmarks). |
| `--stats` | off | Print memory and per-stage timing breakdown to stderr. |
| `--draft-max N` | profile (`1` for Qwen4, `0` for Qwen3.6) | Draft up to `N` tokens per step with the MTP head (`0` disables; max `62`). |
| `--draft-model FILE` | none | Companion GGUF file holding the MTP draft head when the main model file does not include one. |
| `--draft-p-min F` | `0` | Stop drafting when top draft probability falls below `F`. |
| `--draft-cost on\|off` | `off` | Choose draft depth dynamically from a cost model up to `--draft-max`. |
| `--prompt-cache FILE` | none | Save and reuse the common prompt prefix in `FILE` (one-shot runs). |
| `--expert-counts FILE` | `FILE.counts` beside `--prompt-cache` | Save and reload expert usage counts between runs. |
| `--preload-mib N` | `0` | Preload `N` MiB of the most-used experts before the first decode (needs `--expert-counts` or `--prompt-cache`). |
| `--warm-tokens N` | `0` | Benchmark helper: decode `N` tokens and reset state while keeping the expert cache warm. |
| `--bench-fill-context N` | `0` | Benchmark helper: fill KV cache to `N` cells with copies after prompt (output is meaningless). |
| `--dump-tokens FILE` | none | Write prompt token IDs (one per line) to `FILE` and exit. |
| `--dump-logits FILE` | none | Write decode step logits (raw F32) to `FILE`. |
| `--dump-layers FILE` | none | Write each layer output (raw F32) to `FILE`. |
| `--dump-experts FILE` | none | Write routed expert IDs (raw I32) to `FILE`. |
| `--dump-attn FILE` | none | Write attention scan queries and results to `FILE` (CPU debug path). |
| `--dump-attn-from N` | `0` | Only dump attention scans at position `N` or later. |
| `--dump-kv FILE` | none | Write attention KV cache cells to `FILE` at the end of the run. |
| `--dump-mtp FILE` | none | Write 3 draft steps of MTP logits and hidden state (raw F32) to `FILE`. |
| `--version` | none | Print `sluice <version>` and exit. |

## sluice-server

`sluice-server` keeps one model loaded and serves OpenAI (`/v1/chat/completions`, `/v1/models`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) endpoints over HTTP. By default it listens on `127.0.0.1` port `8080`.

| Option | Default | What it does |
|---|---|---|
| `-m FILE`, `--model FILE` | config `model` | Path to the GGUF model file. |
| `--config FILE` | `~/.config/sluice/config` | Read defaults from `FILE` instead of the default config file. |
| `--no-config` | off | Ignore `~/.config/sluice/config`. |
| `-P NAME`, `--preset NAME` | profile default | Default profile preset for requests that do not pick one. |
| `-c N` | `32768` | Context size in tokens. |
| `-b N` | `2048` | Prompt batch size in tokens. |
| `-t N` | `4` (GPU) or `8` (CPU) | CPU worker thread count. |
| `--cpus LIST\|all` | discovered P-cores first | CPUs for the worker pool, such as `0-3,6,8-9` or `all` physical cores (one sibling per core). Config key `cpus`. |
| `--no-pin` | off | Do not pin worker threads to specific CPUs. |
| `--gpu` | on | Decode on the integrated GPU (default when built with SYCL). |
| `--cpu` | off | Decode on the CPU only. |
| `--ngram-table FILE` | model built-in part | Qwen4 only: read the n-gram table from `FILE`. |
| `--steer FILE` | none | Load an activation steering vector (GGUF control vector or raw `SLVS` f32 file). |
| `--steer-scale F` | `0` | Default activation steering strength (`-100` to `100`). Requests may override it with `steer_scale`. |
| `--steer-mode M` | `add` | Activation steering mode: `add` or `project`. |
| `--steer-layers A-B` | all in file | Zero-indexed inclusive layer range (or single layer `A`) where steering is applied. |
| `--lora PATH[:SCALE]` | none | Apply a GGUF LoRA adapter at run time without changing model weights. Repeatable; default scale is `1.0`. Overrides the `lora` config key. |
| `--cache-mib N` | governor or config | Fixed expert cache size in MiB. Restore points come out of this budget. |
| `--draft-max N` | profile (`1` for Qwen4) | Speculative drafting depth with the MTP head (`0` disables). |
| `--draft-model FILE` | none | Companion GGUF file holding the MTP draft head. |
| `--restore-points-mib N` | `512` | Memory budget in MiB for saved conversation restore points (`0` disables). |
| `--mem-target-gib N` | auto (up to 24 GiB) | Keep total process memory near `N` GiB with the governor (`0` fixes the cache). |
| `--idle-release SECONDS` | `300` | Release the expert cache after `SECONDS` without a request (`0` disables). |
| `--idle-floor-mib N` | minimum | Cache size kept while released (and minimum governor floor). |
| `--grow-background on\|off` | `on` | GPU: start with a small cache and grow it in the background. |
| `--preload-hot on\|off` | `on` when hot list exists | GPU: preload hot experts while no request waits. |
| `--host ADDR` | `127.0.0.1` | Numeric IP address for the TCP HTTP listener. |
| `--port N` | `8080` | TCP port for the HTTP listener (`0` lets the OS pick a free port). |
| `--unix PATH` | none | Listen on a local Unix socket at `PATH` (directory must be mode `0700`). Without `--host` or `--port`, TCP is disabled; pass `--port 8080` alongside `--unix` to listen on both. |
| `--api-key-file FILE` | none | Require TCP requests to send the API key from the first line of `FILE`. |
| `--allow-open-bind` | off | Allow binding a non-loopback `--host` without an API key. Do not use on untrusted networks. |
| `--queue N` | `4` | Maximum requests allowed to wait behind the active request (`0` to `64`). |
| `--max-prompt-bytes N` | `4194304` (4 MiB) | Maximum prompt text size accepted per request. |
| `--max-prompt-tokens N` | none | Maximum prompt token count accepted per request. |
| `-h`, `--help` | none | Print usage text and exit. |
| `--version` | none | Print `sluice-server <version>` and exit. |

## sluice-agent

`sluice-agent` is a terminal coding agent that connects to `sluice-server` (or another OpenAI-compatible server). Command-line options override `SLUICE_AGENT_*` environment variables ([Settings](settings.md#sluice-agent-environment-variables)).

| Option | Default | What it does |
|---|---|---|
| `--project DIR` | current directory | Project folder the agent can read and edit. |
| `--url URL` | `unix:$XDG_RUNTIME_DIR/sluice/server.sock` | Server address: `http://HOST[:PORT]` or `unix:/path`. |
| `--allow-remote` | off | Allow connecting to an unencrypted address outside this machine and local network. |
| `--api-key-file FILE` | none | Read the server API key from the first line of `FILE` (TCP only). |
| `--model NAME` | `sluice` | Model name sent in API requests. |
| `--once PROMPT` | off | Send one prompt, print the streamed reply to stdout, and exit (no tools). |
| `--task TEXT\|@FILE` | off | Run a non-interactive tool loop with a plain stdout transcript. Actions needing approval are refused. |
| `--record FILE` | none | With `--task`: write a JSON run record to `FILE` (must be outside `--project`). |
| `--task-time-limit S` | none | With `--task`: stop after `S` seconds (exit status `6`). |
| `--resume [ID]` | off | Continue the latest saved session for `--project`, or the specific session `ID`. |
| `--persona NAME` | `gideon` (`SLUICE_AGENT_PERSONA`) | `gideon` or `none` (plain assistant with a shorter prompt; safety rules stay). |
| `--prompt FILE` | `MODEL.prompt`, else `default.prompt`, else built-in | Path to a custom system prompt file. |
| `--settings FILE` | none | Per-model sampling settings in sluice profile format (for example `src/agent/models/qwen4.profile`). |
| `--max-tokens N` | server context limit | Maximum reply length in tokens. |
| `--context-tokens N` | server `/v1/models` value | Override context length (`256` to `16000000`, `SLUICE_AGENT_CONTEXT_TOKENS`). |
| `--compact-keep N` | `2` (`SLUICE_AGENT_COMPACT_KEEP`) | Recent turns kept verbatim during compaction. |
| `--auto-compact-at PERCENT` | `80` (`SLUICE_AGENT_AUTO_COMPACT_AT`) | Automatically compact older turns at `PERCENT` of context (`0` disables). |
| `--compact-at PERCENT` | `75` (`SLUICE_AGENT_COMPACT_AT`) | Offer manual `/compact` at `PERCENT` of context when `--auto-compact-at 0` (`0` disables). |
| `--tool-rounds N` | `20` (`SLUICE_AGENT_TOOL_ROUNDS`) | Maximum rounds of tool calls in one turn. |
| `--command-timeout S` | `120` (`SLUICE_AGENT_COMMAND_TIMEOUT`) | Timeout in seconds for each sandboxed shell command. |
| `--home-read PATH` | none (`SLUICE_AGENT_HOME_READ`) | Allow sandboxed commands read-only access to `PATH` inside your home folder (repeatable). |
| `--approval-delay MS` | `600` (`SLUICE_AGENT_APPROVAL_DELAY`) | Milliseconds a new approval card ignores keypresses. |
| `--timeout SECONDS` | `600` | Give up after `SECONDS` with no bytes from the server. |
| `--theme NAME` | `dark` (`SLUICE_AGENT_THEME`) | Terminal color theme: `dark`, `light`, or `auto`. |
| `--ascii` | off (auto without UTF-8) | Draw the screen with ASCII characters only. |
| `--mouse` | on (fixed screen) | Capture mouse wheel, clicks, and drag-to-copy (default on fixed screen). |
| `--no-mouse` | off (on with `--main-screen`) | Disable mouse capture (default with `--main-screen`). |
| `--main-screen` | off | Render on the main screen with native scrollback (keeps conversation on exit). |
| `-h`, `--help` | none | Print usage text and exit. |
| `--version` | none | Print `sluice-agent <version>` and exit. |

## sluice-download

`sluice-download` downloads and verifies pinned model files from `catalog/models.catalog` into `<dir>/<model>/<filename>` ([Download models](download.md)).

| Option | Default | What it does |
|---|---|---|
| `--list` | off | List every catalog entry and exit. |
| `--info NAME` | none | Show details, target path, size, SHA-256, license, and paired table for `NAME` and exit. |
| `--dir DIR` | `models` | Base directory for downloaded files. |
| `--source URI` | `SLUICE_DOWNLOAD_SOURCES`, else `https://huggingface.co` | Source base URI. Repeat to try mirrors in order. |
| `--catalog FILE` | `SLUICE_CATALOG_FILE`, else installed or source catalog | Read model entries from `FILE`. |
| `--verify-only` | off | Check existing file size and SHA-256 without downloading. |
| `--no-table` | off | Skip downloading the paired n-gram table. |
| `-h`, `--help` | none | Print usage text and exit. |
| `--version` | none | Print `sluice-download <version>` and exit. |
