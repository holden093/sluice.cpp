# Runbook: the Qwen4 test (the server and the agent on the laptop GPU)

`sluice-server` keeps a Qwen4-35B-A3B model loaded on the GPU. `sluice-agent` (the coding agent) sends it requests and runs the tools that the model asks for. Both run on the same machine and talk over a Unix socket (a file that only your user can open). Related pages: [the server](server.md), [the agent](agent.md), [memory](memory.md), [troubleshooting](troubleshooting.md).

Use one terminal for the server and a second one for everything else. In both, go to the repository root, in the environment where sluice is built (on the test laptop, the `dev` distrobox). Make one folder for the files of the test:

```sh
mkdir -p ~/m3-test/project
```

## The build

The normal GPU build ([setup](setup.md)) makes `build/sluice`, `build/sluice-server` and `build/sluice-agent`:

```sh
cmake -S . -B build
```

```sh
cmake --build build
```

The agent also needs `bwrap` (bubblewrap, the sandbox for commands). Check it with `command -v bwrap`.

## The model files

Three files are the test files. Each is pinned by its SHA-256 ([supported files](../models/supported-files.md#download-pinned-revisions)); download from the revision in the command, not from `main`. Run the commands from the repository root.

**antirez Q4_K-Routed-BF16** (one file of 65,350,746,112 bytes, the n-gram table inside):

```sh
curl -L -o models/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf https://huggingface.co/antirez/qwen4-35b-a3b-gguf/resolve/8afcea34/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
```

**Unsloth UD-IQ4_XS** (two parts), with Unsloth's BF16 n-gram table (40,960,917,696 bytes, the recommended table for this file):

```sh
curl -L -o models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/d49b0dd6/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

```sh
curl -L -o models/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
```

```sh
curl -L -o models/Qwen4-35B-A3B-engram-BF16-unsloth.gguf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d/engram/Qwen4-35B-A3B-engram-BF16.gguf_file
```

**DASLab GSQ-RCO IQ3_S** (part 1 only; it has no n-gram table of its own), with DASLab's BF16 table:

```sh
curl -L -o models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
```

```sh
curl -L -o models/Qwen4-35B-A3B-ngram-BF16.gguf https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/ngram/Qwen4-35B-A3B-ngram-BF16.gguf
```

Then compare the checksums (this takes some minutes):

```sh
sha256sum models/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf models/Qwen4-35B-A3B-UD-IQ4_XS-0000[12]-of-00002.gguf models/Qwen4-35B-A3B-engram-BF16-unsloth.gguf models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf models/Qwen4-35B-A3B-ngram-BF16.gguf
```

| File | SHA-256 |
|---|---|
| `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` | `53075caab1fd45822600dddcfe3ffcf9ba4de7b10ebcafacf9b69a1e47bb64b3` |
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-engram-BF16-unsloth.gguf` | `a58ad32bc6398722fb79ea3a67f3cce6ac43888cec3842aefd0e10d52016a68f` |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | `4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6` |
| `Qwen4-35B-A3B-ngram-BF16.gguf` | `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49` |

DASLab's smaller **IQ3_XXS** file is supported but **not recommended for this test**: it has a known rare GPU fault (the program ends with a device loss; under investigation).

## Start the server

Close other large programs and look at `free -h`: have at least 22 GiB in the `available` column (with less, use `--cache-mib 8192`, which is slower). Run **one** of the three commands in terminal 1. The config file (`~/.config/sluice/config`), if you have one, applies too; a flag wins over it, and `--no-config` ignores it.

antirez:

```sh
build/sluice-server -m models/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf --unix "$XDG_RUNTIME_DIR/sluice/server.sock" --cache-mib 12288 2>~/m3-test/server.log
```

Unsloth:

```sh
build/sluice-server -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ngram-table models/Qwen4-35B-A3B-engram-BF16-unsloth.gguf --unix "$XDG_RUNTIME_DIR/sluice/server.sock" --cache-mib 12288 2>~/m3-test/server.log
```

DASLab IQ3_S:

```sh
build/sluice-server -m models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf --ngram-table models/Qwen4-35B-A3B-ngram-BF16.gguf --unix "$XDG_RUNTIME_DIR/sluice/server.sock" --cache-mib 12288 2>~/m3-test/server.log
```

The options:

- `--cache-mib 12288` is a fixed size for the cache of the routed experts, and the size of the measurements. Keep it: without it the memory governor runs, and the memory stall of the model's load makes it shrink the cache from 8 to about 4 GiB, which does not grow back in a short session (turns of 4.9 s against 3.5 s).
- 512 MiB of it are used for the [restore points](memory.md#restore-points-of-the-server) (saved states of the conversation), so the expert cache is then 11,776 MiB.
- **Drafting is on by default** at depth 1: the model's draft head guesses the next token on the GPU. Turn it off with `--draft-max 0`.
- The context is 32,768 tokens. **Long prompts run on the GPU**: past 2,051 tokens the sparse selection and the list attention run on the device.

The server loads the model first and only then listens. With a Unix socket only, the screen shows `listening 0` (no network port; not an error). Look at the log:

```sh
cat ~/m3-test/server.log
```

A good start has a line `gpu         MTP head on the GPU`, a line `gpu         <name of the GPU> (SYCL), ...` and a line `sluice-server: listening on ...`. There must be no line with `decoding on the CPU`. The other lines describe the model.

## Is it running?

```sh
curl -s --unix-socket "$XDG_RUNTIME_DIR/sluice/server.sock" http://localhost/health
```

It answers `{"status": "ok", "state": "ready"}`.

```sh
curl -s --unix-socket "$XDG_RUNTIME_DIR/sluice/server.sock" http://localhost/v1/sluice/status | python3 -I -m json.tool
```

| Field | Meaning |
|---|---|
| `state` | `ready`, `busy`, or `cache_released` (the next request first fills the cache again, about 1 to 2 s). |
| `model.file` | The model file, as given with `-m`. |
| `context.used`, `context.limit` | Tokens in the conversation now, and the most it can hold. |
| `restore_points` | How many states are saved, and their memory. |
| `drafting.max`, `.drafted`, `.accepted` | The draft depth, and how many guesses were made and kept. |
| `expert_cache` | The size of the expert cache and its phase. |
| `queue.waiting` | Requests that wait. |

```sh
curl -s --unix-socket "$XDG_RUNTIME_DIR/sluice/server.sock" http://localhost/v1/models
```

`data[0].id` is `sluice` (the other entries are the presets), `data[0].meta.file` the model file and `data[0].meta.n_ctx` the context. The agent reads the context from there.

## One request

```sh
curl -s --unix-socket "$XDG_RUNTIME_DIR/sluice/server.sock" -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Answer with the single word OK."}],"enable_thinking":false,"temperature":0,"max_tokens":16}' http://localhost/v1/chat/completions
```

The answer is in `choices[0].message.content`, the token counts in `usage`. A request without `max_tokens` (as the agent's) generates up to the end of the context. A second request that continues the conversation reuses what was computed: `usage.prompt_tokens_details.cached_tokens` is then above 0. The server holds one conversation.

With DASLab's IQ3 files the server's greedy text can differ from that of `sluice --chat` for the same prompt (the server decodes in other batch sizes); it is not a fault.

## The agent (sluice-agent)

The agent finds the socket `$XDG_RUNTIME_DIR/sluice/server.sock` by itself and needs no key. Run it from the repository root, so that the path of the settings file is right. Make a practice project:

```sh
printf 'The code word is heron.\n' >~/m3-test/project/notes.txt
```

A task without a screen, in which nothing can change:

```sh
build/sluice-agent --project ~/m3-test/project --settings src/agent/models/qwen4.profile --task "Read notes.txt and tell me the code word. Change nothing." --record ~/m3-test/record.json
```

It prints `approval: never`, reads the file and answers with `heron`. `record.json` has the list `requests` with `prompt_tokens`, `completion_tokens`, `cached_tokens` and `ms` for each request; from the second request on, `cached_tokens` is a large part of `prompt_tokens`.

The chat screen:

```sh
build/sluice-agent --project ~/m3-test/project --settings src/agent/models/qwen4.profile
```

Try `Add a second line to notes.txt with today's date.`

- **Approvals.** Every file change and every command waits for your yes, except the commands on the project's allowlist ([agent](agent.md)). A card shows the change. `A` approves once, `R` rejects, `N` rejects with a reason, `Ctrl+C` stops the turn, `/undo` takes back the last change, `/quit` leaves. A new card ignores the keys for 600 ms on purpose. `sudo` is never run. Do not use your home folder as the project.
- **Auto-compaction.** Near the end of the context (80% by default, `--auto-compact-at PERCENT`, 0 off) the agent summarises the older turns by itself and goes on. `/compact` does it by hand.
- **Without the persona.** `--persona none` leaves out the default persona, Gideon (a shorter system prompt, the same tools and approvals).

## Expected speeds

These are for this laptop on AC power with `--cache-mib 12288`, the files and tables of the commands above, drafting at its default, a warm expert cache (the same prompt was run once before) and greedy sampling. The 1,314-token prompt and generation: [results](../results.md#qwen4-speeds-with-the-own-bf16-kernels-as-the-default-23-december-2026-measured), two sessions of 23 December 2026, ten runs and three runs a file, each range covers the fast runs of both sessions. The 8,192- and 20,000-token prompts: [results](../results.md#qwen4-long-prompts-with-the-n-gram-read-ahead-23-december-2026-measured), one session of 23 December 2026 with the n-gram read-ahead (the default), antirez six runs at 8,192 and two at 20,000 tokens, Unsloth and DASLab three runs each at 8,192 tokens, the range of the runs (all fast), the lower end rounded down and the upper end to the nearest ten. The table's prompt speeds are measured with `sluice`. The server writes the speeds of each request that it began to process to its log ([the speed of each request](server.md#the-speed-of-each-request)). A first (cold) prompt is slower, as it reads its experts from the SSD. Speeds differ between sessions by a few percent (before the n-gram read-ahead, the one antirez 8,192-token run of a second session gave 359.13 tok/s, the first session's four 381.88 to 394.04) and, in generation, between days by some 10%, so a run can fall outside these ranges. Now and then a prompt takes much longer (none of the 39 runs at 1,314 tokens of the two sessions, none of the 38 runs of the read-ahead session; see [The program is slow](troubleshooting.md#the-program-is-slow)).

| File | Prompt, 1,314 tokens | Prompt, 8,192 / 20,000 tokens | Generation |
|---|---|---|---|
| antirez | about 550 to 600 tok/s | about 420 to 440 / 390 to 410 tok/s (one session) | about 15 to 17 tok/s |
| Unsloth UD-IQ4_XS | about 550 to 580 tok/s | about 410 to 420 tok/s (one session) / not measured | about 22 to 23 tok/s |
| DASLab IQ3_S | about 580 to 610 tok/s | about 420 to 430 tok/s (one session) / not measured | about 21 to 22 tok/s |

The speeds of each request through the server are in its log, one line for each request that it began to process: `grep '^request ' ~/m3-test/server.log`. `curl -w '\ntime_total=%{time_total}\n'` gives the time of the whole request, the prompt and the answer together.

## When something goes wrong

Stop the server with **Ctrl+C** in its terminal and start it again with the same command. Save the log first, as the start command writes over it: `cp ~/m3-test/server.log ~/m3-test/server-$(date +%H%M%S).log`.

### A GPU fault or a launch-guard stop

A **GPU fault** ends the program with `error: GPU failure in <kernel> (layer N): ... UR_RESULT_ERROR_DEVICE_LOST`, often in the middle of a reply; the screen may flicker while the GPU resets. A **launch-guard stop** ends it with `error: GPU launch guard: kernel <name> (layer N): ... the kernel was not launched`; the GPU was not reset. Send back that line, the command and the stderr.

After a GPU fault, do these steps in this order and at once: the dump does not stay, copy it within minutes.

1. `ls /sys/class/devcoredump/` shows the dump, `devcdN`.
2. `sudo cp /sys/class/devcoredump/devcdN/data sluice-gpu.devcoredump`
3. `sudo chmod 644 sluice-gpu.devcoredump`
4. `journalctl -k --since "10 minutes ago" > sluice-kern.log`
5. `echo 1 | sudo tee /sys/class/devcoredump/devcdN/data` frees the old dump. While an old dump is there, expect none for a later fault.

To name the kernel, start the server again with the trace and repeat the request, keeping stderr in a file (the start command with `SLUICE_GPU_TRACE=1` in front and `2>sluice.err` in place of `2>~/m3-test/server.log`). The last `gputrace:` line before the error names the kernel, if the fault is in layer 0. A fault in a later layer is not named by the trace (the last line then says only that layer 0 finished): report the kernel and layer of the `error:` line. The fault may not come back; keep `sluice.err` either way. [Troubleshooting](troubleshooting.md#a-gpu-fault-or-a-launch-guard-stop) has the details.

### Other messages

| What you see | Cause and action |
|---|---|
| An answer ends with `finish_reason` `length` | The clean stop: `max_tokens` or the context end was reached. The server goes on. With `sluice_finish_detail` it says why. Start a shorter conversation, or `/compact` in the agent. |
| HTTP 400 `context_full` | The prompt does not fit in the context with room for a reply. Start a new conversation or `/compact`. |
| `note: no SYCL GPU (...), decoding on the CPU` | The GPU was not found. Stop: [troubleshooting](troubleshooting.md#the-gpu-is-not-found). |
| The program says only `Killed`, or `error: out of memory ...` | Too little memory: close programs, use `--cache-mib 8192` ([troubleshooting](troubleshooting.md#the-program-is-killed-for-memory)). |
| `warning: mlock2 failed (...), memory can be swapped` | The locked-memory limit is too low (`ulimit -l`). The server goes on, maybe slowly. |
| HTTP 429 `busy` | Another request runs and the queue is full. Use one client at a time. |
| The answer is slow and `cached_tokens` is small | Another client used the server in between, or it started over: look for `start over:` in the log. |
| `sluice-agent` exits with status 3 / 2 | No server or a lost connection / a wrong option or path. |
| A program prints `error: ... needs a CPU with ...` and exits with status 7 | This CPU lacks instructions that the program was built with: [troubleshooting](troubleshooting.md#troubleshoot). |

Memory while the server runs: `grep -E 'VmHWM|VmRSS|VmLck' /proc/$(pidof sluice-server)/status`, and `free -h`. With the 12 GiB cache the server's memory reaches about 20 GiB (`VmHWM`, measured with antirez's file).

## What to send back to the lead

1. Your notes: what you asked, what happened, how long it took.
2. The server logs from `~/m3-test/`, and after a fault `sluice.err`, `sluice-kern.log`, the dump (or its path) and the command.
3. `record.json`, and the session file of a chat that went wrong (in `~/.local/state/sluice/agent/sessions/`). A session file holds file contents and command output: read it before you send it.
4. The output of `git log -1 --oneline`, `free -h` and `uname -r`, and the `drafting` counts from the status.
