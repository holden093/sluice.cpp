# Runbook: Qwen4 server and coding agent

Run `sluice-server`, `sluice-cli`, and `sluice-agent` with Qwen4-35B-A3B (`.sluice` v1) on the laptop GPU. For every option and alias, see [All command-line options](options.md). For file details and SHA-256 checksums, see [Supported model files](../models/supported-files.md).

## Quick start

Run these commands from the repository root (`cmake -S . -B build && cmake --build build -j4` first; see [Set up sluice](setup.md)):

```sh
build/sluice-download qwen4-xe2-q3l-d8
build/sluice-cli      # plain chat (auto-starts sluice-server from config.json)
build/sluice-agent    # coding agent (auto-starts sluice-server from config.json)
```

Or run a shared `sluice-server` in terminal 1 and connect clients from terminal 2:

```sh
build/sluice-server   # reads default_model and server defaults from config.json
```

Make sure that `bwrap` (bubblewrap) is installed before starting `sluice-agent`: `command -v bwrap`.

If you want to connect an external OpenAI or Anthropic client on `http://127.0.0.1:8080`, pass `--host 127.0.0.1 --port 8080` (or pass `--port 8080` alongside `--unix` to enable both). Point OpenAI clients at `http://127.0.0.1:8080/v1` and Anthropic clients at `http://127.0.0.1:8080` with model name `sluice`.

## Pick a model

Check free RAM with `free -h`. Keep `--cache-mib 12288` if at least 22 GiB is available, or pass `--cache-mib 8192` otherwise.

```sh
build/sluice-download qwen4-xe2-q3l-d8  # Qwen4-35B-A3B-XE2-Q3_L-D8.sluice + BF16 table + mmproj (default)
build/sluice-download qwen4-xe2-q4-d8   # Qwen4-35B-A3B-XE2-Q4-D8.sluice + BF16 table + mmproj (max quality)
```

Each model command also downloads the paired standalone `BF16` n-gram table (`Qwen4-35B-A3B-PLE-BF16.gguf`, catalog ID `qwen4-ple-bf16`) and vision projector (`Qwen4-35B-A3B-mmproj-BF16.gguf`, catalog ID `qwen4-mmproj-bf16`). Start the server in terminal 1 with zero arguments (uses `default_model`), or pass a catalog name or `.sluice` v1 path. `sluice-server` auto-selects the paired `BF16` n-gram table from `config.json` (or a sibling file) when `--ngram-table` is omitted:

```sh
build/sluice-server --cache-mib 12288
```

Start `sluice-agent` in terminal 2. Do not point `-C` / `--project` at your home folder.

```sh
build/sluice-agent -C /path/to/project --settings src/agent/models/qwen4.profile
```

If the server uses TCP instead of the default Unix socket, add `-u :8080` (or `--port 8080`).

## Health and status checks

Over a Unix socket:

```sh
curl --unix-socket "$XDG_RUNTIME_DIR/sluice/server.sock" http://localhost/health
curl --unix-socket "$XDG_RUNTIME_DIR/sluice/server.sock" http://localhost/v1/sluice/status
```

Over TCP:

```sh
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/sluice/status
```

Look for `gpu` with `(SYCL)` in the server stderr log. Speed lines look like:

```text
request done: prompt 23 tokens in 0.82 s, 28.17 tok/s (1100 reused); generated 64 tokens in 4.25 s, 15.04 tok/s
```

## Expected speeds

See [Results](../results.md) for current `.sluice` v1 prompt and generation speeds on the laptop GPU. The first request after startup or idle release is slower while experts load from the SSD.

## If something goes wrong

- `error: XDG_RUNTIME_DIR is not set`: pass an explicit `--unix PATH` or omit `--unix` to use TCP.
- `error: no SYCL GPU`: see [Troubleshooting](troubleshooting.md#the-gpu-is-not-found).
- Legacy quantized GGUF refused (`uses legacy GGUF quantized type`): use a `.sluice` v1 model file (`qwen4-xe2-q3l-d8` or `qwen4-xe2-q4-d8`) paired with `qwen4-ple-bf16` ([Supported model files](../models/supported-files.md)).
- GPU device loss or hang: save the server stderr log, `journalctl -k --grep=xe --since "10 minutes ago"`, and any `devcoredump` quickly (it expires soon after the fault). See [Troubleshooting](troubleshooting.md#a-gpu-fault-or-a-launch-guard-stop) (including `SLUICE_GPU_TRACE=1` for narrowing layer-0 faults).
- Slow prompts or replies: see [Troubleshooting](troubleshooting.md#the-program-is-slow).
- Need a full memory reset: stop the server with Ctrl-C or `kill` and restart it. Leave the empty `server.sock.lock` file beside the socket.
