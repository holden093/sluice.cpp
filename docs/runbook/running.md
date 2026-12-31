# Runbook: Run sluice

The shipped user programs are `sluice-cli` (plain terminal chat and one-shot `-p`), `sluice-agent` (coding agent), `sluice-server` (HTTP and Unix-socket server), and `sluice-download` (pinned model downloader). They all share one `config.json` ([Settings](settings.md)).

For every flag and alias, see [All command-line options](options.md).

## Plain chat with `sluice-cli`

`sluice-cli` is a symlink to `sluice-agent` running in chat mode (`--chat`). It runs with no coding tools, no persona, no default system prompt, and the `non-thinking` preset by default.

Interactive full-screen chat (auto-starts a private `sluice-server` from `config.json` and stops it when you exit):

```sh
build/sluice-cli
```

One-shot prompt written straight to stdout:

```sh
build/sluice-cli -p "Why is the sky blue?"
```

Pick another model, preset, or reasoning effort for the session:

```sh
build/sluice-cli qwen4-xe2-q4-d8 -P thinking --effort high --cache-mib 12288
```

Use `/help` inside chat to see commands and editing keys, `/quit` or Ctrl-D to exit, and Ctrl-C to stop a streaming reply (or exit on an empty prompt; press Ctrl-C twice within 1 second when the input box has text).

## Coding agent with `sluice-agent`

`sluice-agent` adds project file tools, edits, and sandboxed shell commands (requires `bwrap`) with approval cards. Like `sluice-cli`, it connects to `--url` / `--port`, reuses a healthy `$XDG_RUNTIME_DIR/sluice/server.sock`, or auto-starts a private `sluice-server`:

```sh
build/sluice-agent -C /path/to/project
```

See [The agent](agent.md) for approvals, compaction, personas, and storage paths.

## Shared server with `sluice-server`

Start a shared server with zero arguments (uses `default_model` and `server` defaults from `config.json`, binding `$XDG_RUNTIME_DIR/sluice/server.sock` when `XDG_RUNTIME_DIR` is set):

```sh
build/sluice-server
```

Or bind TCP `127.0.0.1:8080` for OpenAI and Anthropic clients:

```sh
build/sluice-server --host 127.0.0.1 --port 8080 --cache-mib 12288
```

See [The server](server.md) for endpoints, generation defaults, and request timing logs.

## Run Qwen4 (`qwen4exp`)

Qwen4-35B-A3B runs on the integrated GPU by default and on the CPU with `--cpu`. sluice loads `.sluice` v1 model files (`XE2_Q8`, `XE2_Q4`, `XE2_Q3`, and `XE2_Q2` with `Q8_0` activations) paired with a standalone `BF16` n-gram table. Legacy quantized GGUF model files are refused with an error pointing to `.sluice` v1 ([Supported model files](../models/supported-files.md)).

- Context length: set `-c` as needed (default `32768`). Past 2,051 tokens on the GPU, sluice switches to GPU sparse attention and reads upcoming n-gram table rows ahead on the efficiency cores (see [Results](../results.md)). Setting `SLUICE_GPU_SPARSE=0` disables sparse attention and caps GPU context at 2,051 tokens ([at the GPU's limit](#at-the-gpus-limit)).
- Drafting: enabled by default at depth 1 on the GPU (`--draft-max 0` disables it).

See [Qwen4-35B-A3B](../models/qwen4.md) and [Results](../results.md) for model details and speeds.

### The n-gram table

Qwen4 reads a standalone `BF16` n-gram table row by row from the SSD with `O_DIRECT` (16 reads of 4 KiB per token; not kept in RAM). `sluice-server`, `sluice-agent`, and `sluice-cli` pair each catalog model with `qwen4-ple-bf16` automatically from `config.json` (and check sibling files beside the model). Pass `--ngram-table FILE` or set `ngram_table` under `models.<name>.settings` in `config.json` if the table lives elsewhere:

```sh
build/sluice-server qwen4-xe2-q3l-d8 --ngram-table /full/path/Qwen4-35B-A3B-PLE-BF16.gguf
```

- sluice prints `sluice: n-gram table FILE` at startup when a separate table is used.
- A mismatched file is refused with `the n-gram table FILE does not match the model MODEL: ...` (checks tensor name, `BF16` type, row width, row count, and metadata).
- A file that passes shape checks but does not match a known [supported table](../models/supported-files.md) still runs with a warning.

### At the GPU's limit

By default, Qwen4 on the GPU uses sparse attention for contexts longer than 2,051 tokens. Only when `SLUICE_GPU_SPARSE=0` is set (or `-c` is 2,051 or less) does the GPU cap attention at 2,051 dense tokens. Requests that exceed that limit return finish reason `length` (`max_tokens`) with `sluice_finish_detail` on `sluice-server`. Unset `SLUICE_GPU_SPARSE` and raise `-c` (or pass `--cpu`) for longer contexts.

### Vision (images)

Pass a standalone `BF16` vision projector (`mmproj`) with `--mmproj` to enable JPEG, PNG, WebP, GIF, BMP, and TIFF image input detected by magic bytes (up to 16 MiB decoded per image, 32 MiB HTTP request body limit). On supported Lunar Lake systems, image encoding runs on the Intel NPU by default (`--vision-device auto`), keeping the GPU free for language generation, with automatic CPU fallback when no NPU is available:

```sh
build/sluice-server qwen4-xe2-q3l-d8 --mmproj models/qwen4-35b-a3b/Qwen4-35B-A3B-mmproj-BF16.gguf
```

- `--vision-device auto|npu|cpu`: pick the vision encoder device (default `auto`; `npu` fails cleanly if no NPU is found; `cpu` forces the CPU encoder).
- `--vision-cache-dir DIR`: optional folder for compiled NPU vision graphs (default `$XDG_CACHE_HOME/sluice/npu/` or `~/.cache/sluice/npu/`). Compiled graphs reload in under a second after the first run for each image size bucket.
- `sluice-cli` and `sluice-agent` accept repeatable `--image FILE` for the first prompt (or `/image PATH` inside interactive chat) when connected to a server started with `--mmproj`.
- OpenAI `POST /v1/chat/completions` accepts `image_url` data URLs (`data:image/<fmt>;base64,...`) on both `user` and `tool` messages, and Anthropic `POST /v1/messages` accepts `image` blocks with `source.type: "base64"` in both `user` messages and `tool_result` content arrays. Remote `http://` image URLs are refused with HTTP 400.

## Use the prompt cache

The internal build-tree benchmark binary `build/sluice` supports `--prompt-cache FILE` for one-shot benchmark runs that share a prompt prefix (`sluice-server` keeps in-memory restore points instead, controlled by `--restore-points-mib`).

1. Add `--prompt-cache FILE` to repeated one-shot runs:

   ```sh
   build/sluice -m models/qwen4-35b-a3b/Qwen4-35B-A3B-XE2-Q3_L-D8.sluice --ngram-table models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-BF16.gguf -f prompt.txt --chat --mem-target-gib 16 --prompt-cache cache.bin --stats
   ```

2. The first run writes checkpoints every 128 tokens within a 1 GiB budget and stores expert-use counts in `cache.bin.counts`.
3. Later runs reuse the longest common prefix and resume from the last checkpoint before the first difference.
4. `--preload-mib N` preloads the top experts using `--expert-counts FILE` or `--prompt-cache`.
5. If a cache file is refused (`prompt cache <file> refused: <reason>. Delete it to start over`), delete it and run again. Always delete old cache files after replacing the model or changing sluice versions.
6. Do not combine `--prompt-cache` with `--warm-tokens` or `--bench-fill-context`.
