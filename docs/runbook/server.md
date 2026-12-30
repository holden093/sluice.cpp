# Runbook: the server

`sluice-server` keeps one model loaded and serves OpenAI (`/v1/chat/completions`, `/v1/models`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) requests over HTTP. For the wire contract, see [Server API](../dev/server-api.md). For internals, see [Server core](../dev/server.md#the-real-engine). For every flag and alias, see [All command-line options](options.md#sluice-server).

It has passed short GPU runs across Qwen4 (antirez, DASLab `IQ3_S`, Unsloth `UD-IQ4_XS`) and Qwen3.6, matching `sluice --chat` on greedy prompts. With DASLab's IQ3 files, a fresh turn can differ in wording because batch sizes differ ([batch size and bits](../dev/sycl-kernels.md#batch-size-and-bits-measured-at-m12)).

## Quick start

```sh
build/sluice-download qwen4-ud-iq4xs
build/sluice-server qwen4-ud-iq4xs --unix
build/sluice-agent
```

`sluice-server` accepts a GGUF file path or a catalog name as a positional argument (or with `-m`/`--model`). When `--ngram-table` is omitted for a Qwen4 split file whose part 2 is missing, it checks the catalog entry and sibling table files in the same folder and prints a `note:` when it selects one.

Bare `--unix` (or `-u` or `--unix auto`) creates `$XDG_RUNTIME_DIR/sluice` with mode `0700` and binds `$XDG_RUNTIME_DIR/sluice/server.sock`. Put bare `--unix` after the positional model name (or use `--unix auto`), because `--unix` before a non-flag argument treats it as the socket path. Without `--host` or `--port`, TCP is disabled. Pass `--port 8080` alongside `--unix` to listen on both.

To listen on TCP `127.0.0.1:8080` (the default for OpenAI and Anthropic clients, model name `sluice`):

```sh
build/sluice-server qwen4-ud-iq4xs --cache-mib 12288
```

Send a test request:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "hello"}]}'
```

Stop the server with Ctrl-C or `kill`.

## Behavior differences from `sluice`

- Memory management matches `sluice --tui`: the governor, idle release, background growth, and hot-list preload are on by default ([Memory](memory.md#memory-in-the-server)).
- The server holds one conversation slot and saves restore points (default 512 MiB, controlled by `--restore-points-mib`).
- Sampling defaults come from the profile, config file, and preset. Requests override them per turn (`sluice-server` does not take `--temp`).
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
