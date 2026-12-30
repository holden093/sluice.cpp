# Runbook: Qwen4 server and coding agent

`sluice-server` keeps a Qwen4-35B-A3B model loaded on the laptop GPU and serves OpenAI (`/v1/chat/completions`, `/v1/models`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) APIs over HTTP.

You can connect to `sluice-server` in two ways:
- Local HTTP on `http://127.0.0.1:8080` (the default): works with any OpenAI- or Anthropic-compatible coding agent or client.
- A local Unix socket (`--unix`): preferred with `sluice-agent` because only your Linux user can open the socket file. You can also enable both at once by passing `--port 8080` alongside `--unix`.

Related pages: [All command-line options](options.md), [the server](server.md), [the agent](agent.md), [memory](memory.md), [troubleshooting](troubleshooting.md).

Use terminal 1 for the server and terminal 2 for client commands or the coding agent. Run all commands from the repository root folder. Create a small scratch folder for logs and testing:

```sh
mkdir -p ~/sluice-test/project
```

## The build

Build `build/sluice`, `build/sluice-server`, `build/sluice-agent`, and `build/sluice-download` ([Set up sluice](setup.md)):

```sh
cmake -S . -B build
cmake --build build -j4
```

If you plan to run `sluice-agent`, make sure that `bwrap` (bubblewrap) is installed: `command -v bwrap`.

## The model files

Pick one of the three GPU Qwen4 files below. Every URL is pinned to a tested Hugging Face revision ([all supported files and checksums](../models/supported-files.md#download-pinned-revisions)). Run the commands from the repository root folder.

### Recommended: `build/sluice-download`

`build/sluice-download` downloads pinned files into `models/qwen4-35b-a3b/<filename>`, resumes `.part` files, and verifies byte size and SHA-256 automatically ([Download models](download.md)):

```sh
build/sluice-download qwen4-ud-iq4xs          # Option A: Unsloth UD-IQ4_XS + part 2 table
build/sluice-download qwen4-antirez-q4k-bf16  # Option B: antirez Q4_K-Routed-BF16
build/sluice-download qwen4-daslab-iq3s       # Option C: DASLab IQ3_S + BF16 table
```

Add `build/sluice-download qwen4-engram-bf16-unsloth` if you want Unsloth's separate BF16 table. Direct HTTPS downloads require `libcurl` development files at build time (`libcurl4-openssl-dev` on Ubuntu/Debian). Without `libcurl`, `sluice-download` supports `file:///` mirrors only—use the manual `curl` commands below instead (which put files directly in `models/`).

If you used `sluice-download`, pass the `models/qwen4-35b-a3b/...` path to `-m` (and `--ngram-table`) when starting the server.

### Option A: Unsloth UD-IQ4_XS (recommended, 22 to 23 tok/s)

Download part 1 (20.5 GB) and part 2 (11.5 GB, holds the IQ4_NL n-gram table):

```sh
mkdir -p models
curl -L -o models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/d49b0dd6/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
curl -L -o models/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
```

Optional: also download Unsloth's BF16 n-gram table (41.0 GB, used in the benchmarks):

```sh
curl -L -o models/Qwen4-35B-A3B-engram-BF16-unsloth.gguf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d/engram/Qwen4-35B-A3B-engram-BF16.gguf_file
```

### Option B: antirez Q4_K-Routed-BF16 (single 65.4 GB file, 15 to 17 tok/s)

```sh
mkdir -p models
curl -L -o models/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf https://huggingface.co/antirez/qwen4-35b-a3b-gguf/resolve/8afcea34/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
```

### Option C: DASLab GSQ-RCO IQ3_S (16.6 GB model + 41.0 GB BF16 table, 21 to 22 tok/s)

```sh
mkdir -p models
curl -L -o models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
curl -L -o models/Qwen4-35B-A3B-ngram-BF16.gguf https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/ngram/Qwen4-35B-A3B-ngram-BF16.gguf
```

### Verify checksums

Run `sha256sum` on the files you downloaded and compare against this table:

| File | SHA-256 |
|---|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-engram-BF16-unsloth.gguf` | `a58ad32bc6398722fb79ea3a67f3cce6ac43888cec3842aefd0e10d52016a68f` |
| `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` | `53075caab1fd45822600dddcfe3ffcf9ba4de7b10ebcafacf9b69a1e47bb64b3` |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | `4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6` |
| `Qwen4-35B-A3B-ngram-BF16.gguf` | `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49` |

DASLab's smaller `IQ3_XXS` file is not recommended yet because it has a known rare GPU fault (device loss, under investigation).

## Start the server

Close other heavy programs and run `free -h`. Keep `--cache-mib 12288` if at least 22 GiB is available. If less RAM is available, use `--cache-mib 8192`. If you have a `~/.config/sluice/config` file and want to ignore it, add `--no-config`.

### Option 1: Listen on `http://127.0.0.1:8080` (for external coding agents and HTTP clients)

Without `--unix`, `sluice-server` listens on `127.0.0.1` port `8080` by default (use `--host` and `--port` to change the address or port). Point OpenAI-compatible clients at `http://127.0.0.1:8080/v1` and Anthropic-compatible clients at `http://127.0.0.1:8080`, using model name `sluice`.

Run one of these commands in terminal 1:

Unsloth UD-IQ4_XS (using built-in part 2 table):

```sh
build/sluice-server -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --cache-mib 12288 2>~/sluice-test/server.log
```

Unsloth UD-IQ4_XS (with separate BF16 table):

```sh
build/sluice-server -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ngram-table models/Qwen4-35B-A3B-engram-BF16-unsloth.gguf --cache-mib 12288 2>~/sluice-test/server.log
```

antirez Q4_K-Routed-BF16:

```sh
build/sluice-server -m models/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf --cache-mib 12288 2>~/sluice-test/server.log
```

DASLab IQ3_S:

```sh
build/sluice-server -m models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf --ngram-table models/Qwen4-35B-A3B-ngram-BF16.gguf --cache-mib 12288 2>~/sluice-test/server.log
```

### Option 2: Listen on a Unix socket (preferred with `sluice-agent`)

Create the user-only socket folder (`0700`) first, then add `--unix "$XDG_RUNTIME_DIR/sluice/server.sock"` to any of the commands above. For example, with Unsloth UD-IQ4_XS:

```sh
mkdir -p -m 700 "$XDG_RUNTIME_DIR/sluice"
build/sluice-server -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --unix "$XDG_RUNTIME_DIR/sluice/server.sock" --cache-mib 12288 2>~/sluice-test/server.log
```

If you want both the Unix socket and `http://127.0.0.1:8080` at the same time, add `--port 8080` alongside `--unix`:

```sh
build/sluice-server -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --unix "$XDG_RUNTIME_DIR/sluice/server.sock" --port 8080 --cache-mib 12288 2>~/sluice-test/server.log
```

### Important server settings

- `--cache-mib 12288` fixes the expert cache size (512 MiB of it is reserved for [restore points](memory.md#restore-points-of-the-server), leaving 11,776 MiB for experts). Without a fixed size, the memory governor starts automatically and ignores load-time stalls during its 20-second start grace window (see [The governor](memory.md#the-governor)).
- Drafting is on by default at depth 1 (MTP head on the GPU). Pass `--draft-max 0` to turn it off.
- Default context is 32,768 tokens. Prompts past 2,051 tokens run on the GPU sparse-attention path automatically.
- For every flag of `sluice`, `sluice-server`, and `sluice-agent`, see [All command-line options](options.md).

Check the server log in terminal 2:

```sh
cat ~/sluice-test/server.log
```

A healthy start prints `gpu         MTP head on the GPU`, `gpu         <GPU name> (SYCL), ...`, and `sluice-server: listening on ...` (with no `decoding on the CPU` line). Seeing `listening 0` on stdout is normal when listening on a Unix socket only; TCP prints `listening 8080`.

## Check that the server is ready

Over HTTP (`localhost:8080`):

```sh
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/sluice/status | python3 -I -m json.tool
curl -s http://127.0.0.1:8080/v1/models
```

Over the Unix socket:

```sh
curl -s --unix-socket "$XDG_RUNTIME_DIR/sluice/server.sock" http://localhost/health
curl -s --unix-socket "$XDG_RUNTIME_DIR/sluice/server.sock" http://localhost/v1/sluice/status | python3 -I -m json.tool
curl -s --unix-socket "$XDG_RUNTIME_DIR/sluice/server.sock" http://localhost/v1/models
```

`/health` answers `{"status":"ok","state":"ready"}`.

| Status field | Meaning |
|---|---|
| `state` | `ready`, `busy`, or `cache_released` (next request regrows the cache in 1 to 2 s). |
| `model.file` | Loaded model path. |
| `context.used`, `context.limit` | Tokens used and maximum context length. |
| `restore_points` | Saved conversation states and their memory use. |
| `drafting.max`, `.drafted`, `.accepted` | Draft depth, guesses made, and guesses accepted. |
| `expert_cache` | Current cache size and phase. |
| `queue.waiting` | Requests waiting in queue. |

Send a test completion over HTTP (`localhost:8080`):

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Answer with the single word OK."}],"enable_thinking":false,"temperature":0,"max_tokens":16}'
```

For the Unix socket, add `--unix-socket "$XDG_RUNTIME_DIR/sluice/server.sock"` and replace `127.0.0.1:8080` with `localhost`.

The server holds one conversation at a time. Follow-up requests that extend the conversation reuse the prompt state (`usage.prompt_tokens_details.cached_tokens > 0`).

## Run the coding agent (`sluice-agent`)

`sluice-agent` connects to `$XDG_RUNTIME_DIR/sluice/server.sock` by default. If your server listens on TCP (`127.0.0.1:8080`) instead, add `--url http://127.0.0.1:8080`.

Create a test file in the scratch project:

```sh
printf 'The code word is heron.\n' > ~/sluice-test/project/notes.txt
```

Run a non-interactive, read-only check:

```sh
build/sluice-agent --project ~/sluice-test/project --settings src/agent/models/qwen4.profile --task "Read notes.txt and tell me the code word. Change nothing." --record ~/sluice-test/record.json
```

Start the full-screen interactive agent:

```sh
build/sluice-agent --project ~/sluice-test/project --settings src/agent/models/qwen4.profile
```

Try asking: `Add a second line to notes.txt with today's date.`

- Every file edit and non-allowlisted command shows an approval card ([agent runbook](agent.md)). Press `A` to approve once, `R` to reject, `N` to reject with a reason, `Ctrl+C` to stop the turn, `/undo` to revert the last change, or `/quit` to exit. Cards ignore keypresses for 600 ms on purpose. `sudo` is never run. Do not point `--project` at your home folder.
- Auto-compaction summarizes older turns at 80% context by default (`--auto-compact-at PERCENT`, `0` turns it off; `/compact` runs it manually).
- Pass `--persona none` to omit the default Gideon persona for a shorter system prompt.

## Expected speeds

Measured on the Lunar Lake laptop on AC power with `--cache-mib 12288`, BF16 n-gram table, depth-1 drafting, warm cache, and greedy sampling. The 1,314-token and generation columns are from 23 December 2026. The 8,192- and 20,000-token speeds of the DASLab and antirez files are from 29 December 2026, with a desktop app drawing on the screen (3 runs each); Unsloth's 8,192-token speed is still the one of 23 December, before three changes that make long prompts faster (details in [results](../results.md#qwen4-35b-a3b-gpu-speeds) and [long-prompt results](../results.md#qwen4-35b-a3b-long-prompts-on-the-gpu)). Cold first prompts are slower while reading experts from SSD.

| File | Prompt, 1,314 tokens | Prompt, 8,192 / 20,000 tokens | Generation |
|---|---|---|---|
| Unsloth UD-IQ4_XS | about 550 to 580 tok/s | about 410 to 420 tok/s / not measured | about 22 to 23 tok/s |
| DASLab IQ3_S | about 580 to 610 tok/s | about 525 / 520 tok/s | about 21 to 22 tok/s |
| antirez Q4_K | about 550 to 600 tok/s | about 500 to 515 / 460 to 540 tok/s | about 15 to 17 tok/s |

Generation can be faster than the table when the text is easy to draft. In the same runs, 64 tokens after the 8,192-token prompt came at about 27 tok/s on IQ3_S and 18 tok/s on antirez's file, and after the 20,000-token prompt at about 23 and 16 tok/s.

Each completed server request logs a timing line to stderr (`grep '^request ' ~/sluice-test/server.log`; [details](server.md#the-speed-of-each-request)).

## When something goes wrong

Press `Ctrl+C` in terminal 1 to stop the server. Save the log before restarting, because the redirect overwrites it:

```sh
cp ~/sluice-test/server.log ~/sluice-test/server-$(date +%H%M%S).log
```

### A GPU fault or a launch-guard stop

A GPU fault prints `error: GPU failure in <kernel> (layer N): ... UR_RESULT_ERROR_DEVICE_LOST` and the screen can flicker during GPU reset. A launch-guard stop prints `error: GPU launch guard: kernel <name> (layer N): ... the kernel was not launched` without resetting the GPU.

If a GPU fault occurs, capture the kernel dump right away (before it expires):

1. Find the dump name: `ls /sys/class/devcoredump/` (for example `devcd0`).
2. Copy it: `sudo cp /sys/class/devcoredump/devcdN/data sluice-gpu.devcoredump && sudo chmod 644 sluice-gpu.devcoredump`.
3. Save kernel logs: `journalctl -k --since "10 minutes ago" > sluice-kern.log`.
4. Clear the old dump slot so future faults can record: `echo 1 | sudo tee /sys/class/devcoredump/devcdN/data`.

To trace the failing kernel on layer 0, restart the server with `SLUICE_GPU_TRACE=1` and `2>sluice.err` and repeat the request. See [Troubleshooting](troubleshooting.md#a-gpu-fault-or-a-launch-guard-stop) for details.

### Common messages

| Message or symptom | Cause and fix |
|---|---|
| `finish_reason: length` | Hit `max_tokens` or context limit. Start a new conversation or run `/compact`. |
| HTTP 400 `context_full` | Prompt leaves no room for a reply. Start a new conversation or run `/compact`. |
| `note: no SYCL GPU (...), decoding on the CPU` | GPU was not detected. See [The GPU is not found](troubleshooting.md#the-gpu-is-not-found). |
| `Killed` or `error: out of memory` | Close other programs and lower to `--cache-mib 8192` ([memory troubleshooting](troubleshooting.md#the-program-is-killed-for-memory)). |
| `warning: mlock2 failed (...), memory can be swapped` | Raise `ulimit -l`, or accept possible swapping. |
| HTTP 429 `busy` | Request queue is full. Use one client at a time. |
| Slow answer with low `cached_tokens` | Another client reset the slot; check `start over:` in `server.log`. |
| `sluice-agent` exits with status 3 or 2 | Status 3: lost server connection. Status 2: wrong option or path. |
| `error: ... needs a CPU with ...` (exit 7) | CPU lacks required instruction sets ([Troubleshoot](troubleshooting.md#troubleshoot)). |

Check live server memory usage with `grep -E 'VmHWM|VmRSS|VmLck' /proc/$(pidof sluice-server)/status`. With `--cache-mib 12288`, `VmHWM` reaches about 20 GiB on antirez's file.
