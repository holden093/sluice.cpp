# Runbook: Qwen4 server and coding agent

Run `sluice-server` with Qwen4-35B-A3B on the laptop GPU and connect `sluice-agent` or any OpenAI/Anthropic client. For every option and alias, see [All command-line options](options.md). For manual `curl` downloads and SHA-256 checksums, see [Supported model files](../models/supported-files.md).

## Quick start

Run these commands from the repository root (`cmake -S . -B build && cmake --build build -j4` first; see [Set up sluice](setup.md)):

```sh
build/sluice-download qwen4-ud-iq4xs
build/sluice-server qwen4-ud-iq4xs --unix
build/sluice-agent
```

Make sure that `bwrap` (bubblewrap) is installed before starting `sluice-agent`: `command -v bwrap`.

If you want to connect an external OpenAI or Anthropic client on `http://127.0.0.1:8080`, omit `--unix` (or pass `--port 8080` alongside `--unix` to enable both). Point OpenAI clients at `http://127.0.0.1:8080/v1` and Anthropic clients at `http://127.0.0.1:8080` with model name `sluice`.

## Pick a model

Check free RAM with `free -h`. Keep `--cache-mib 12288` if at least 22 GiB is available, or pass `--cache-mib 8192` otherwise.

```sh
build/sluice-download qwen4-ud-iq4xs          # 32.0 GB with built-in IQ4_NL table; 61.5 GB with BF16 table for 22 to 23 tok/s (default)
build/sluice-download qwen4-antirez-q4k-bf16  # 65.4 GB, single file, 15 to 17 tok/s
build/sluice-download qwen4-daslab-iq3s       # 57.6 GB with BF16 table, 21 to 22 tok/s
```

Start the server in terminal 1 with a catalog name (or a GGUF path). `sluice-server` auto-selects a missing sibling n-gram table when `--ngram-table` is omitted:

```sh
build/sluice-server qwen4-ud-iq4xs --unix --cache-mib 12288
```

Start `sluice-agent` in terminal 2. Do not point `-C` / `--project` at your home folder.

```sh
build/sluice-agent -C /path/to/project --settings src/agent/models/qwen4.profile
```

If the server uses TCP instead of `--unix`, add `-u :8080` (or `--port 8080`).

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

On a 1,314-token warm prompt with a 12,288 MiB cache, depth-1 drafting, and the BF16 table ([Results](../results.md)):

| Model | Prompt | Generation |
|---|---|---|
| Unsloth `UD-IQ4_XS` | 550 to 580 tok/s | 22 to 23 tok/s |
| DASLab `IQ3_S` | 580 to 610 tok/s | 21 to 22 tok/s |
| antirez `Q4_K-Routed-BF16` | 550 to 600 tok/s | 15 to 17 tok/s |

The first request after startup or idle release is slower while experts load from the SSD. On a busy desktop (54 to 104 CPU seconds per minute from other programs) with cold n-gram rows, generation holds near 22 tok/s on Unsloth and DASLab and 15 tok/s on antirez, while prompt reading varies around 350 to 480 tok/s (one antirez run dipped to 174 tok/s during a CPU spike; [Results](../results.md#qwen4-35b-a3b-gpu-speeds)).

## If something goes wrong

- `error: XDG_RUNTIME_DIR is not set`: pass an explicit `--unix PATH` or omit `--unix` to use TCP.
- `error: no SYCL GPU`: see [Troubleshooting](troubleshooting.md#the-gpu-is-not-found).
- GPU device loss or hang: save the server stderr log, `journalctl -k --grep=xe --since "10 minutes ago"`, and any `devcoredump` quickly (it expires soon after the fault). See [Troubleshooting](troubleshooting.md#a-gpu-fault-or-a-launch-guard-stop) (including `SLUICE_GPU_TRACE=1` for narrowing layer-0 faults). Do not use DASLab `IQ3_XXS` until its rare GPU fault is fixed.
- Slow prompts or replies: see [Troubleshooting](troubleshooting.md#the-program-is-slow).
- Need a full memory reset: stop the server with Ctrl-C or `kill` and restart it. Leave the empty `server.sock.lock` file beside the socket.
