# Runbook: the server

`sluice-server` keeps one model loaded and serves OpenAI (`/v1/chat/completions`, `/v1/models`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) requests over HTTP. For the wire contract, see [Server API](../dev/server-api.md). For internals, see [Server core](../dev/server.md#the-real-engine). For every flag and alias, see [All command-line options](options.md#sluice-server).

It runs `.sluice` v1 model files (`XE2_Q8`, `XE2_Q4`, `XE2_Q3`, and `XE2_Q2` with `Q8_0` activations) paired with a standalone `BF16` n-gram table (`--ngram-table`). Legacy quantized GGUF model files are refused with an error pointing to `.sluice` v1 ([Supported model files](../models/supported-files.md)).

## Quick start

```sh
build/sluice-download qwen4-xe2-q3l-d8
build/sluice-server
```

With no arguments, `sluice-server` loads `default_model` and `server` defaults from `config.json` ([Settings](settings.md)). When `server.unix` is `true` (the default) and `XDG_RUNTIME_DIR` is set, it binds `$XDG_RUNTIME_DIR/sluice/server.sock` (mode `0700` on the directory) with TCP disabled. If `XDG_RUNTIME_DIR` is unset, it prints a `note:` and falls back to `host:port` (default `127.0.0.1:8080`).

`sluice-server` also accepts a `.sluice` v1 file path or a catalog name as a positional argument (or with `-m`/`--model`). When `--ngram-table` is omitted for a Qwen4 model, it checks the catalog entry and sibling `BF16` table files in the same folder and prints a `note:` when it selects one.

Passing `--unix` (or `-u` or `--unix auto`) without `--host`/`--port` listens on Unix only. Put bare `--unix` after a positional model name (or use `--unix auto`), because `--unix` before a non-flag argument treats it as the socket path. Passing `--host` or `--port` without `--unix` listens on TCP only. Pass both to listen on both.

To listen on TCP `127.0.0.1:8080` (for OpenAI and Anthropic clients, model name `sluice`):

```sh
build/sluice-server --host 127.0.0.1 --port 8080 --cache-mib 12288
```

Send a test request:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "hello"}]}'
```

Stop the server with Ctrl-C or `kill`.

## Built-in web console

When `sluice-server` listens on TCP (for example `http://127.0.0.1:8080`), open that address in a web browser to use the built-in offline web console. It needs no internet connection or extra files and shows:

- **Status and metrics:** a three-column **Decode**, **Encode**, and **Experts** hero layout using bundled offline Geist and Geist Mono fonts, with tall 60-second live sparklines fed by status updates (`/v1/sluice/events` with `/v1/sluice/status` polling fallback), a compact top bar for state, context usage, GPU clock, and throttle alerts, a bottom status bar with session request and token totals from `/metrics`, and underline tabs for **Cache & Governor**, **System & Hardware**, and **Diagnostics** (raw `/metrics` text and status JSON). While the model is starting or loading, a full-width stone hex banner appears until the server is ready.
- **Active Experts visualizer:** defaults to a compact 576-cell hex lattice inside the **Experts** column with a **Matrix** toggle and an **Expand** button for full-width view. It shows which routed experts sit in RAM, on SSD, prefetched, or pinned, plus lookup heat and amber NVMe miss ripples. Expert routing counters stay off until you open the visualizer and turn back off automatically after 10 seconds idle.
- **Chat drawer:** send OpenAI-compatible streaming chat turns directly from the browser with collapsible thinking blocks and Markdown rendering.
- **API key lock screen:** when `--api-key-file` is set, the console shell still loads and asks for your API key, storing it only in your browser tab's `sessionStorage` and sending it as a Bearer header on API requests.

To disable the web console, pass `--no-web` or set `"web": false` under `server` in `config.json`.

## Memory and generation defaults

- Memory management enables the governor, idle release, background growth, and hot-list preload by default on the GPU ([Memory](memory.md#memory-in-the-server)).
- The server holds one conversation slot and saves restore points (default 512 MiB, controlled by `--restore-points-mib`).
- Generation defaults come from the profile, `config.json` (`models.<name>.settings` and selected preset), and CLI flags (`--temp`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--think`, and `--effort`). Individual requests may override them per call.
- On Unix sockets, an empty `PATH.lock` file stays beside the socket after exit to prevent a second server from taking the same path. Leave it there.

## The speed of each request

After each started request ends, `sluice-server` writes one line to stderr (`2>server.log` saves it):

```text
request done: prompt 23 tokens in 0.82 s, 28.17 tok/s (1100 reused); generated 64 tokens in 4.25 s, 15.04 tok/s
```

- `prompt N tokens in S s`: newly computed tokens (includes expert reads, cache regrow waits, and restore-point saves).
- `(N reused)`: prompt tokens reused from the previous request.
- `generated N tokens in S s`: completion tokens and generation speed.
- `request cancelled:`: the client disconnected or the server stopped mid-reply.

If a program pipes stderr from `sluice-server`, it must keep reading the pipe or the server will block.

## Long answers on the GPU

The server uses the integrated GPU by default (`--cpu` or `device = cpu` turns it off). Look for a stderr line starting with `gpu` and containing `(SYCL)`. If you see `note: no SYCL GPU`, see [Troubleshooting](troubleshooting.md#the-gpu-is-not-found).

On the GPU, Qwen4 supports contexts up to `-c` by default using sparse attention past 2,051 tokens. Only `SLUICE_GPU_SPARSE=0` caps attention at 2,051 tokens (then requests past 2,051 return HTTP 400 `context_full`, and `meta.n_ctx` reports `2051`).

## Errors

Bad options or missing model files write `error:` and exit with status 1. Missing required CPU instructions exit with status 7 (without AVX, default GPU builds hit an illegal instruction).
