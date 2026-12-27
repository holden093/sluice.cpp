# Runbook: the server

`sluice-server` keeps one model loaded and answers requests over HTTP, in the form of OpenAI's and Anthropic's APIs. What the requests and answers look like is on [the API page](../dev/server-api.md); how the program works is on [the server's page](../dev/server.md#the-real-engine). It is new: it has been run with small test models and, at M1+2, with the real models on the laptop's GPU in short runs (antirez's Qwen4 file, DASLab's IQ3_S, Unsloth's Qwen4 UD-IQ4_XS and Qwen3.6: greedy answers equal to `sluice --chat` over both APIs on the prompts of that run), not yet in long use. With DASLab's IQ3 files a fresh server turn can differ from `sluice --chat` in wording (the server decodes in other batch sizes: [batch size and bits](../dev/sycl-kernels.md#batch-size-and-bits-measured-at-m12)); it is not a server fault. The step-by-step test page for Qwen4 is [the test runbook](test.md).

## Start it

1. Build it with the rest: `cmake --build build`. The program is `build/sluice-server`. A build with `-DSLUICE_SERVER_CORE_ONLY=ON` does not make it.
2. Start it on `127.0.0.1:8080` (default, for any OpenAI- or Anthropic-compatible coding agent or HTTP client):

       build/sluice-server --model /path/to/model.gguf --cache-mib 12288

   It loads the model, then writes `sluice-server: listening on 127.0.0.1 port 8080` on stderr and `listening 8080` on stdout. Point OpenAI clients at `http://127.0.0.1:8080/v1` and Anthropic clients at `http://127.0.0.1:8080` (model name `sluice`). To listen on a local Unix socket instead (preferred for `sluice-agent`), pass `--unix "$XDG_RUNTIME_DIR/sluice/server.sock"` in a `0700` directory; add `--port 8080` alongside `--unix` to listen on both. Nothing is answered before the load is done.
3. Send it a request:

       curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "hello"}]}'

4. Stop it with Ctrl-C or `kill`.

## The options

The model and the settings are resolved as for `sluice`: the profile, the config file ([Settings](settings.md#the-config-file-settings-once)) and then the flags. `sluice-server --help` prints this list. For a combined reference of `sluice`, `sluice-server`, and `sluice-agent`, see [All command-line options](options.md).

| Flag | What it does |
|---|---|
| `-m`, `--model FILE` | The model. Without it, the config file's `model`. |
| `--config FILE`, `--no-config` | Another config file, or none. |
| `-P`, `--preset NAME` | A preset of the model's profile, the default for requests that name none. |
| `-c N`, `-b N`, `-t N` | Context size in tokens (default 32768), prompt batch (default 2048), threads. |
| `--cpu`, `--gpu` | Where the model runs. Without either, the config key `device`, else the GPU where the build has one. |
| `--ngram-table FILE` | Qwen4 only: the n-gram table file. |
| `--cache-mib N` | The routed expert cache in MiB. The restore points come out of it. |
| `--draft-max N` | Drafting with the model's draft head (0: off). |
| `--restore-points-mib N` | MiB for the restore points (default 512, 0: none; [memory](memory.md#restore-points-of-the-server)). It wins over the config key `restore_points_mib`. |
| `--host ADDR`, `--port N` | Where to listen on TCP (default `127.0.0.1` and 8080; port 0 lets the system choose). |
| `--unix PATH` | A Unix socket. Given without `--host` and `--port`, there is no TCP listener. The directory must be yours with mode 0700. The empty file `PATH.lock` beside the socket stays when the server stops. It keeps a second server off the same socket: leave it there. |
| `--mem-target-gib N` | Keep the process near N GiB with the governor (0: a fixed cache) ([memory](memory.md#memory-in-the-server)). |
| `--idle-release SECONDS` | Give the expert cache back after this long without a request (default 300, 0: never). |
| `--idle-floor-mib N` | What the cache keeps while it is given back, and the least the governor leaves (default: the smallest it can be). |
| `--grow-background on\|off`, `--preload-hot on\|off` | GPU: start with a small cache and grow it in the background; fill it from the hot list while no request waits (both default on). |
| `--api-key-file FILE` | The first line of the file is the key that TCP requests must send. |
| `--allow-open-bind` | Listen on an address beyond this machine without a key. Do not do this. |
| `--queue N` | Requests that may wait behind the running one (0 to 64, default 4). |
| `--max-prompt-bytes N`, `--max-prompt-tokens N` | The caps of one request's prompt ([limits](../dev/server-api.md)). |
| `--version` | Print the name and the version of the program and exit. No model is loaded. |

The server does not take the sampling flags of `sluice` (`--temp` and so on): a request gives them, and what it leaves out comes from the profile, the config file and the preset.

## What is different from sluice

- The memory is handled as by `sluice --tui`: the governor, the idle release, the background growth and the preload ([memory](memory.md#memory-in-the-server)). The server can also take restore points back.
- The server holds one conversation. A request that continues it reuses what was computed; another conversation starts over.

## The speed of each request

When a request that the server began to process ends, the server writes one line to its error output. This is always on; there is no option for it. An example from this laptop's GPU (antirez's Qwen4 file, the second request of a conversation):

    request done: prompt 23 tokens in 0.82 s, 28.17 tok/s (1100 reused); generated 64 tokens in 4.25 s, 15.04 tok/s

- **`prompt N tokens in S s`**: the prompt tokens that the server computed for this request, the time and the speed. The time includes reading experts from the SSD, a wait for an expert cache that comes back, and saving restore points. It does not include the wait in the queue, the tokenizing and the loading of a restore point.
- **`(N reused)`**: the prompt tokens that were already there from the request before. Computed and reused tokens together are the `prompt_tokens` of the answer's `usage`.
- **`generated N tokens in S s`**: the tokens of the answer (`completion_tokens`), the time and the speed. The time includes choosing the tokens, drafting and sending the text.
- A part with 0 tokens has no speed.
- **`request cancelled:`** in place of `request done:` means that the request was stopped before its answer was complete, for example because the client left, or because the server was stopped with Ctrl-C or `kill`. The numbers are what was done until then.
- No line comes for a request that the server never began to process: one that it refused (a bad form, a full queue, a prompt that does not fit the context), or one that was still waiting when its client left or the server was stopped. A fault that ends the program gives no line for the running request either.

Read the prompt speed with care: a request that computes only a few tokens shows a low one. The first request after the start, or after the server gave its cache back ([idle release](memory.md#idle-release)), is slower, because it reads its experts from the SSD.

`2>server.log` after the start command keeps the lines in a file, and `grep '^request ' server.log` shows them. A program that starts the server with a pipe on the error output must read that pipe: when it is full, the server waits.

## On the GPU

The server decodes on the integrated GPU when the build has the GPU backend (the default build), as `sluice` does. `--cpu`, or `device = cpu` in the config file, turns it off.

1. Start the server as above and read its error output. A line that begins `gpu` and names the GPU with `(SYCL)` means the GPU is used.
2. A line `note: no SYCL GPU (<reason>), decoding on the CPU` means it is not: the server runs, on the CPU ([troubleshooting](troubleshooting.md#the-gpu-is-not-found)).

On the GPU:

- The restore points work as on the CPU: a request that goes back in the conversation does not read the history again.
- Drafting with Qwen4 works (on by default at depth 1; `--draft-max 0` turns it off, `--draft-max 2` and more is opt-in; a model file without an MTP head runs without drafting and says so at the start): the draft head runs on the GPU, the answers are the same as without it (DASLab's IQ3 files: only at `--draft-max` 1 and 2), and `drafting` in the status counts the drafts.
- Qwen4 has a context limit of its own, below.

## Long answers on the GPU

By default Qwen4 on the GPU attends a context as long as `-c` (the sparse selection runs on the device past 2,051 tokens). Only with `SLUICE_GPU_SPARSE=0` does it attend at most 2,051 tokens, also when `-c` is larger (`--cpu` has no such limit). The server keeps serving then:

- An answer that reaches the limit ends with `finish_reason` `length` (Anthropic: `stop_reason` `max_tokens`) and the field `sluice_finish_detail`, which says why. The log has `stopped in the answer after N tokens:` and the same reason.
- A request whose prompt is already past the limit gets status 400, `context_full`, with the limit and the request's size. Start a shorter conversation.
- A prompt that is within the limit but leaves no room for the end of the assistant's turn gets status 200 with an empty answer, `length` and `sluice_finish_detail`.
- The server reports the limit that holds: the status field `context.limit`, `meta.n_ctx` of `/v1/models` and `max_input_tokens` of the Anthropic model list are 2,051 there, and `context.configured` is `-c` (by default they equal `-c`). `sluice-agent` takes the context from `meta.n_ctx` and compacts the conversation by itself before it reaches it; after a length stop it compacts and asks once more ([agent](../dev/agent.md#compacting), `--auto-compact-at`). At 2,051 tokens the system prompt and the tools take about half, so long sessions there still stop, and the compaction itself can fail because the summary does not fit (seen at M1+2 with antirez's file: `Automatic compaction failed: the summary was cut at the token limit`). For a longer agent session use a larger `-c` (the default, sparse path), or `--persona none`.

## Errors

A bad option or a model that cannot be opened writes `error: ` and a reason, and the program ends with exit code 1. On a CPU that has AVX but lacks another needed instruction set, the program writes `error: sluice-server needs a CPU with ...` and ends with exit code 7. Without AVX, it can end with an illegal instruction and no message ([Troubleshoot](troubleshooting.md#troubleshoot)).
