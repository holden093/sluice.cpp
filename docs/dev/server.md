# The server core

The server core is the part of `sluice-server` that does not need the model. It lives in `src/server/`. [Its notes](../../src/server/README.md) list the files and explain the threads, the queue and the checks. [The API page](server-api.md) is the contract that clients can rely on.

The program `sluice-server` joins the core to [the real engine](#the-real-engine) ([how to run it](../runbook/server.md)). The core's own tests run it with a stand-in engine.

## Build

One CMake option builds the server core and its tests, and nothing else:

```sh
cmake -S . -B build-server -DSLUICE_SERVER_CORE_ONLY=ON
cmake --build build-server -j4
```

This build needs a C compiler, CMake and Python 3. It does not need oneAPI, a GPU or a model, and it downloads nothing: the two libraries it uses are in [third_party](../../third_party/README.md). The option is off by default. With the option off, the build of `sluice` is as before.

To build with the memory and undefined-behaviour checkers of the compiler, add `-DSLUICE_SANITIZE=address,undefined` and use another build directory.

## Tests

```sh
ctest --test-dir build-server --output-on-failure
```

| Test | What it checks |
|---|---|
| `server_unit` | The transport: HTTP parsing, limits, timeouts, streams, the Unix socket, the `Host` and `Origin` checks, the API key, the listening address. |
| `server_client` | The transport, seen by the HTTP client of Python. |
| `server_request` | Reading and checking the body of a request, OpenAI and Anthropic. |
| `server_fixtures` | The shapes of our answers, streamed or not, against answers [recorded from another server](../../tests/server/fixtures/strata/README.md). |
| `server_engine` | The engine interface's rules for token counts, on the stand-in: a count is answered while a turn runs, and one not yet taken does not hold up the next turn. |
| `server_reuse_engine` | The engine's side of prefix reuse (see Prefix reuse: engine side), on the stand-in, with no HTTP: tokenizing while a turn runs and `count == n_tokens`; the thinking setting in the tokens (the default is thinking, `off` and effort `off` the same); a resume under another state key (another adapter set, a changed engine key, another system prompt or thinking setting) starts over with `cached 0` in every mode, and resumes again under the new key; the restore points after a restore, an extend and a failed turn are exactly the message starts of the new prompt; a request that appends messages has the earlier prompt as a prefix, and the slot after a turn (the prompt and the generated tokens, also tool calls and thinking) renders back into the next prompt; the state key (adapters change it, sampling does not); each resume mode with each capability, and every mode that does not fit falling back to a fresh start with `cached 0`; the restore points and their limit; `keep >= n_tokens` refused; a cancel in the middle of the prompt and a failure report only the tokens really processed; an unknown state; a prompt that does not fit leaves the slot alone; `render_differs`; a turn without tokens is refused. |
| `server_prefix` | The decision of prefix reuse (`prefix.c`), with no engine and no HTTP: a record under another state key, adapter set, thinking setting or reasoning effort is a miss; the record after an error (kept for the same state, cleared for any other part or none); each capability (`none`, `any`, `points`) for an extension, a divergence, a divergence at a point, below every point and an identical prompt; a point never above the shared prefix; one token is always processed; the record is the engine's report, copied, cleared by `-1`. |
| `server_reuse` | Prefix reuse at the endpoints, with each `--trim` (`any`, `points`, `none`), over both APIs, streamed and whole: an extension (`cached` is the previous slot, also over several turns, with `input_tokens + cache_read_input_tokens` equal to the count), a divergence in the answer and in the middle of a message, an identical prompt and a temperature change (hits), a thinking flip (a miss), clients that alternate, a shared system prompt, a request cancelled in the middle of its prompt and then sent again, a failed prompt and its retry, thinking that is sent back and thinking that a template would drop (`render_differs`), a point that is gone (`forget_point`: the number comes from the engine), a client that leaves before its tokens come, a tokenization that fails, `context.used` as the slot length, the engine's key changed between two requests (the core starts over by itself, without the engine's check; a state under the new key is reused again) and a prompt that does not fit after the key changed (the record is cleared, not claimed for the new key). |
| `server_tokenize` | Tokenization off the engine worker and the prompt cap (SV1), over both APIs, streamed and whole: a request that tokenizes for 1.5 s does not delay a small one (it is answered in under 0.7 s), a request tokenizes while a turn runs and starts when the turn ends, the byte cap (413 before tokenizing, the slot untouched and reused by the next request, the tools count too), the token cap (413) and the context limit (400 `context_full`, no turn started), the same for `count_tokens`, a client that leaves while it is tokenized (no turn, and the tokenizations of such clients are bounded: 429). |
| `server_api` | The endpoints against the API page, over TCP and the Unix socket: answers, tool calls and results, the Anthropic Messages API with tools, thinking, assistant prefix, token counting and its model list (against examples from its documentation), streams, the queue, cancel, status, metrics, the API key. |
| `server_fuzz_replay_http`, `server_fuzz_replay_request` | The two fuzz targets, run once over their saved inputs (see Fuzzing). |
| `server_soak_rules` | The leak rule of the soak script, on made-up numbers. |
| `server_soak` | The soak script for 2 minutes against the stand-in engine (not in a sanitizer build). |
| `names`, `doc_links` | The checks of the whole repository for old names and for broken links. |

To find a test that fails only sometimes, run each one many times: `ctest --test-dir build-server -R server_ --repeat until-fail:20`.

The tests listen on free ports of `127.0.0.1`. One case of `server_api` starts on `0.0.0.0` with an API key and stops at once. No test listens beyond loopback without a key: `server_unit` replaces such an address with loopback inside the call to `bind()`, and `server_api` uses `192.0.2.1`, an address that no machine has. Their Unix sockets are inside the build directory.

## Fuzzing

A fuzzer feeds a program with many generated inputs and watches for crashes. The server core has two targets in `tests/server/fuzz/`:

| Target | What gets the input |
|---|---|
| `fuzz_http` | The whole HTTP path: the real `poll()` loop and the endpoints, with a small engine inside the harness. No sockets: `poll`, `accept4`, `recv` and `send` are replaced when the program is linked. One input can hold several reads on up to three connections. The comment in `fuzz_http.c` gives the format. |
| `fuzz_request` | The two readers of a request body, OpenAI and Anthropic. |

The other fuzz targets of the repository (the agent client's and the three of the engine parsers: the GGUF reader, the profile parser and the tokenizer) are described in [docs/dev/fuzzing.md](fuzzing.md).

The fuzzers need clang with libFuzzer (on Ubuntu: the packages `clang`, `libclang-rt-dev` and `llvm`). They are built with the address and undefined-behaviour checkers:

```sh
CC=clang cmake -S . -B build-fuzz -DSLUICE_SERVER_CORE_ONLY=ON -DSLUICE_SERVER_FUZZ=ON
cmake --build build-fuzz -j4 --target fuzz_http fuzz_request
mkdir -p build-fuzz/found/http build-fuzz/found/request
build-fuzz/fuzz_http -max_total_time=1800 -timeout=1 -rss_limit_mb=2048 -max_len=20000 -dict=tests/server/fuzz/http.dict -artifact_prefix=build-fuzz/found/ build-fuzz/found/http tests/server/fuzz/corpus/http
build-fuzz/fuzz_request -max_total_time=1800 -timeout=1 -rss_limit_mb=2048 -max_len=65536 -dict=tests/server/fuzz/json.dict -artifact_prefix=build-fuzz/found/ build-fuzz/found/request tests/server/fuzz/corpus/request
```

The fuzzer writes new inputs to the first directory and only reads the seed corpus. `-timeout=1` reports an input that takes more than a second.

When a fuzzer finds a failure, it writes the input to a file. Make it small with `fuzz_http -minimize_crash=1 -runs=100000 FILE`, put it in `tests/server/fuzz/regress/http/` (or `request/`), and fix the bug. The replay tests run every file there, in every build, with no clang needed. To run them with the checkers, use a `-DSLUICE_SANITIZE=address,undefined` build.

On 2026-12-07 each target ran for 30 minutes on one core of an Intel i5-13500 and found nothing: 16 million inputs for `fuzz_http`, 106 million for `fuzz_request`.

## Load and soak test

`tools/server_soak.py` drives a running server with a seeded random mix of requests: chat with and without streaming, thinking, tool calls and their results, the other endpoints, one status stream, clients that leave in the middle of an answer, bursts that overflow the queue, and bad or too large requests. It needs only Python 3. The `server_soak` test runs it for 2 minutes. For a longer run against the stand-in:

```sh
python3 -I tools/server_soak.py --spawn build-server/test_api_main --stub --duration 3600 --out soak.json
```

Against a server that is already running, give `--port` or `--unix` (or both), `--pid` for the memory checks, and `--api-key-file` if the server has a key. Leave out `--stub` for a real engine: then the script sends ordinary requests and does not expect fixed answers. Set `--queue` to the server's queue length.

It prints one line each minute and a summary at the end; `--out` also writes the counts by status, the response times by kind and the memory samples as JSON.

The run fails on an unexpected status, a broken stream, a server that stops, or a leak. The leak rule is that of `tools/soak.py`: at regular checkpoints the clients pause until the server is idle. The first checkpoint is warm-up and the second is the baseline. Each later one must not use more than 16 MiB above the baseline (`--rss-bound-mib`), and must not have more open descriptors or threads.

## Prefix reuse: engine side

Claude Code and the agent send the whole conversation again in every request. The engine keeps a **slot**: the tokens that its model state holds. A turn can keep the first `keep` tokens of it and process only the rest (`engine_request.resume`). The rules are in [engine.h](../../src/server/engine.h), where the real engine builds against them:

- **Tokens and the key.** `engine_tokenize` answers with the prompt as tokens and a **state key**: two requests with the same key and the same tokens give the same state. The key holds what is outside the tokens and changes the state (the model file, the template, the KV number format, the adapter set), never sampling. The adapter set (`engine_request.adapters`) is reserved for LoRA (backlog LP). The core has no tokenizer: the engine renders and tokenizes, on its own side, like `engine_count`, which must give the same number.
- **Capability** (`engine_trim_kind`). `NONE`: the engine can only extend its state or start over. `ANY`: it can cut its state back to any length (pure attention). `POINTS`: it can only go back to restore points that it saved and reported. The real Qwen engines are expected to need this, because a **DeltaNet** (recurrent) state cannot be cut back to a token: it can only be restored from a snapshot, for instance one taken at a message boundary.
- **The resume mode.** A resume is valid only under the state key of the turn that made the slot: the server resumes only then, and the engine refuses it otherwise (it remembers the slot's key, starts over, and never reuses state across keys; this is what keeps a LoRA adapter's state apart from the base model's). `FRESH` (keep 0), `EXTEND` (keep is the slot length, the tokens extend it), `TRUNCATE` (only `ANY`), `RESTORE` (only `POINTS`, at a point that was reported). `keep < n_tokens` always, so one token is processed and there are logits. "Not possible, start over" is always allowed: the engine starts over, logs one line, and reports what it really reused as `cached_tokens`. The server takes that number from the engine, never from its plan.
- **The slot report.** The last event of every turn (done, cancelled or failed) carries the tokens the state now holds (the prompt and the generated tokens), `-1` if the state is unknown, and the restore points. After a cancel or an error it is the last consistent state: the tokens really processed, never the planned length.
- **Re-rendering.** The next request renders the previous answer from its messages. If the template renders it differently from the generated tokens (a template that drops the thinking of earlier turns), the prompts diverge at that message and reuse stops there. The engine does not hide this: the comparison of tokens finds it. `stub:render_differs` simulates it.

The stand-in saves a point at the start of every message of the prompt and at the start of the answer (so that an answer can be dropped and the history before it kept), at most `max_points`, the oldest dropped. Its `cached_tokens` is what it really kept.

## Prefix reuse: the core's side

`src/server/prefix.c` (pure: no I/O, no engine, no threads) holds the **slot record** and the decision. The record is what the engine reported at the end of the last turn (the tokens that its state holds, and its restore points, copied) and, from the request that made the slot, the state key, the adapter set and the thinking setting and effort.

The flow of a chat turn in `api.c`: when a chat request is accepted (after the byte cap, `max_prompt_bytes`, and the queue check) the core calls `engine_tokenize` at once, beside the running turn, and the job waits in the queue (the status says `busy`, and `queue.waiting` counts it). When `ENG_TOKENS` comes, the token cap is checked (`max_prompt_tokens`, else the context limit) and the tokens are copied into the job; when the slot is free, the next turn is the first job of the queue whose tokens are here, so a request that is slow to tokenize does not hold up a short one. A client that leaves before its tokens come moves the job to a list of orphans (the request must stay valid until the event), freed when the event comes; an orphan counts toward the bound of tokenizations in flight (queue + 1 + 8, then 429). An `ENG_TOKENS` with an error ends the job with that error. When the job starts, the core asks `prefix_decide` for the mode, from the slot record **at that moment**, and calls `engine_start` with the tokens, `resume` and `keep`. After **every** last event (done, cancelled or error) the record becomes the engine's report, cleared when `n_slot_tokens` is `-1`, so that it is always the engine's state. After an **error** the report is recorded only if the record was made under the same state as the failed request (key, adapter set, thinking setting and effort); otherwise, and with no record, the record is **cleared**: the core cannot tell a state that the engine left untouched (a prompt that does not fit) from one that it rebuilt under the new key before it failed, and it does not claim a state for a key that may not have built it. `cached_tokens` of the usage is the engine's number in `ENG_PROMPT` and `ENG_DONE`, `prompt_tokens` is `n_tokens`, and `context.used` is the length of the record while the server is idle. The cost is a start over for the next request after such an error (the engine still checks the key itself, as a second defence). An engine that reported the key of its slot in the last event would let the core keep the record in that case; `engine.h` does not have that today.

The decision: a **miss** (`FRESH`) when there is no record, or the key, the adapter set or the thinking setting or effort differ from those of the request that made the slot. Otherwise `L` is the longest common prefix of the record and the new tokens, and `c = min(L, n - 1)`: `FRESH` if `c` is 0, `EXTEND` at `c` if `c` is the slot length, else with `any` `TRUNCATE` to `c`, with `points` `RESTORE` the largest point at most `c` (`FRESH` if there is none), with `none` `FRESH`. An identical prompt is `c = n - 1`. What the server asked and what the engine did are different things: the engine may start over, and the usage reports its number.

## The stand-in engine

`src/server/engine_stub.c` takes the place of the model. Its replies are fixed. The last user message chooses one: for example `stub:reasoning` (thinking, unless the request turns it off, then an answer), `stub:tool` (a tool call), `stub:two_tools` (two) or `stub:forever` (a reply that runs until the client leaves). [engine_stub.h](../../src/server/engine_stub.h) lists all the words. Any other message gets `You said:` and the message. A history that ends with tool results gets `The tool said:` and the results.

Its token count is its own tokenization (`engine_tokenize`): one token per byte of a simple rendering of the request, with marker tokens for the roles, the ends of messages, thinking, tools and tool calls, so a request that appends messages has the earlier prompt as a prefix. The tokenizations run on a pool of 4 threads of their own (a turn, a count or a slow tokenization does not hold up another tokenization), and `stub:slow_tokenize=MS` slows one. The words `stub:slow_prompt=MS` (the prompt is processed in batches of 16 tokens, MS milliseconds each, and a cancel acts between batches), `stub:fail_prompt` (an error after the first batch), `stub:forget_point` (a restore finds its point gone), `stub:lose_state` (the state is reported as unknown) and `stub:render_differs` (an assistant message renders without its thinking) are in `engine_stub.h`. The options of the stand-in (`engine_stub_options`) are `load_ms` (it reports "loading" for that long), `context` (the context limit in tokens), `log` (a file for its "start", "end", "cancel" and "fallback" lines), `trim` (`none`, `any`, the default, or `points`), `max_points` (default 8), `key_extra` and `key_file`. The test program sets them with `--load-ms`, `--context`, `--trim`, `--max-points` and `--key-file` (its log goes to standard error). `key_file` is for the endpoint tests only: the first line of that file is part of the state key and is read each time, so a test can change the key of the engine between two requests, as a reloaded model or profile would. `key_extra` and `engine_stub_set_key_extra` (the same change, from a C test) are used only by the C tests. The stand-in thinks unless the request turns it off, and its tokens carry that effective setting and the reasoning effort.

The test program `test_api_main` runs the API with this engine. You can start it by hand:

```sh
build-server/test_api_main --port 8080
curl -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"hello"}]}' http://localhost:8080/v1/chat/completions
```

The Anthropic form:

```sh
curl -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' -d '{"model":"any","max_tokens":100,"messages":[{"role":"user","content":"hello"}]}' http://localhost:8080/v1/messages
```

It takes `--port`, `--unix PATH`, `--queue N`, `--max-prompt-bytes N` and `--max-prompt-tokens N` (the prompt cap, see server-api.md "Limits of a prompt"; 0 for the defaults), `--load-ms N` (answer "loading" for N milliseconds), `--context N` (the context limit), `--trim none|any|points` (what the stand-in engine can do with its state; default `any`), `--max-points N` (the restore points that it keeps; default 8), `--key-file PATH` (for the tests: the first line of the file is part of the engine's state key and is read each time), `--host ADDR`, `--api-key-file FILE` (the key is the first line of the file) and `--allow-open-bind 1`. The transport test program `test_server_main` (for `server_client`) takes `--host ADDR`, `--port`, `--unix PATH`, `--keepalive-ms MS` (the time between the keepalive comments of a stream) and `--max-body BYTES` (the largest body that it accepts).

## The real engine

`bridge/engine_real.c` (header `bridge/engine_real.h`) implements `engine.h` on the model. It is built in the full tree (`cmake/m2_engine.cmake`, the library `sluice_engine_real`) and needs `sluicecore`; the server core's own build knows nothing of it. One slot, one turn at a time, on one worker thread; a pool of at least two threads (`tokenize_threads`) renders and tokenizes for `engine_tokenize` and `engine_count`, reading only what is fixed at load (the profile's settings, the tokenizer, the model's identity), so a count never waits for a turn and never changes it.

- **Why `bridge/`.** `tests/check_layering.py` keeps `src/`'s engine free of the server's headers and the server free of the engine's. The adapter includes both `server/engine.h` and the engine's headers, so it fits neither layer of `src/`; it lives in its own directory, which `check_layering.py` covers with two rules of its own: nothing under `src/` (engine, server or agent) includes a `bridge/` header, and `bridge/` includes the engine and the server core's headers and nothing of the agent. Every rule of `src/` is as it was: a server file that includes an engine header, or an engine file that includes a server header, still fails.
- **The entry.** `engine_real_create` takes the model, the profile layers and the flags as the command line does (`engine_open_opts`: model, config file or none, `--ngram-table`, preset, the flag layer, `-c`, `-b`, `-t`, `--cpu`) and opens it with `engine_open` (`src/engine_open.c`, in `sluicecore`), the function that `main.c` shares for the config, the n-gram table, the profile layers and the tokenizer's render and stop tokens (docs/dev/model.md, "The engine entry"). The settings of every preset are resolved once at load; a request picks one.
- **The render.** A request becomes tokens with `chat_render_messages` (chat.c; docs/dev/interactive.md): the leading system messages and the tools block (the request's `tools` array, each tool as compact JSON) in the system turn, the history with the profile's pieces, the assistant's tool calls in the profile's `tool.*` pieces (arguments as `<parameter=NAME>` blocks; a string as itself, any other JSON value as JSON text), consecutive tool results as one result turn, then the assistant prefix, the thinking switch of the request, a forced call's opener and the prefill. The thinking setting (`enable_thinking`, or `reasoning_effort` `off`) and the effort are in the tokens.
- **The state key** is written in engine.h. Its device is the one that the loaded model decodes on (`model_on_gpu`), so a run that asked for the GPU and found none says `dev=cpu`. The two devices do not compute bit-equal states, so a state or a restore point made on one is never resumed on the other. **The capability** is `POINTS`, on the CPU and on the GPU path (`model_state_save/load` restore the whole state of both architectures: the DeltaNet and conv slots, the n-gram conv history and the draft head's pending state; the indexer's pooled keys are made again from the position; docs/dev/model.md).
- **The GPU path.** The default build's server decodes on the integrated GPU as `sluice` does: the same model load, device choice (`--cpu`, `--gpu`, the config key `device`; without a Level Zero GPU one `note: no SYCL GPU (<reason>), decoding on the CPU` line and the CPU path), thread default, memory governor and attention limit. The restore points need nothing of their own there: the GPU reads and writes the recurrent, conv and n-gram state in the host memory that `model_state_save` and `model_state_load` copy, and every decode waits for the device before it returns. The GPU's rollback points (Q4.9f-a) serve the verify decode of drafting only. Drafting with Qwen4 on the GPU is refused at the load, as on the command line. Qwen3.6 drafts on the GPU: its restore points then hold the draft head's pending state too, and a rejected draft is rolled back on the device. This path has run on an OpenCL CPU device with the tiny Qwen4 (`m2_points_gpu`, `m2_server_gpu`, `m2_server_gpu_turns`) and, for drafting, with a synthetic qwen35moe (`m2_points_gpu_q35`), not yet on a GPU or with a real model.
- **The end of a turn.** The worker clears `running` before it pushes the last event (`turn_over`), so the caller that takes that event and starts the next turn at once (the server core does) is never refused; `m2_contract_real` and `m2_api_real` run such restarts many times.
- **A turn.** The engine first refuses what cannot be processed (a prompt that does not fit, or that the GPU refuses: `ENG_ERROR`, the slot untouched), then applies the mode (below), sends `ENG_PROMPT` with the tokens it really reuses, processes the rest of the prompt in batches cut at the turn ends of the template, saving a restore point at each and at the end (a cancel acts between batches; the slot report is the tokens processed so far), samples with the preset's settings and the request's (with drafting when `draft_max` > 0: chat.c's loop, the head's proposals checked by one verify batch, the rest rolled back), sends `ENG_REASONING` until the profile's thinking close and `ENG_CONTENT` after it, and feeds the assistant suffix at the end as chat.c does (so the next prompt's re-render of the answer starts with the very tokens of the slot).
- **The text that goes out.** The bytes of the tokens are cleaned to UTF-8 as they arrive: each broken sequence (and a NUL byte) becomes U+FFFD, the same replacement as Python's `errors="replace"`, and a character cut off at the end of the thinking or of the answer becomes one. A stop string ends the answer before it; what may be the start of one is held back until the next bytes decide.
- **Tool calls.** With `tools` in the request (and `tool_choice` not `none`), the content goes through the profile's call parser (`src/tools.c`, the one of the command line). The text of a call never goes out as content; the call goes out in one `ENG_TOOL_CALL` when it closes, with an id `call_<turn>_<number>` and its arguments as a JSON object: a parameter whose schema `type` is not `string` is the JSON that its text spells, if that is a value of the type, else the text as a string. White space right before a call, and at the end after the last one, is not content (the template writes its own when it renders the history). A call that is malformed or unfinished when the answer ends, or that stands in a code fence or in the thinking, is not a call: its text is content (or thinking). The finish is `tool_calls` when the model stopped by itself after a call. With `one_tool_call`, the answer ends when the first call closes.
- **Forced calls.** For `required` and a named function, the render ends with the profile's opener of a call (and the name), after the piece that closes the thinking (`chat_render_messages`): a forced call is never inside the thinking. The parser is given the opener, so the call that the model completes goes out whole.
- **Restore points and modes.** The slot holds its tokens, the key of the request that made it and the points (a byte budget, below; when it is full the first point stays and the oldest of the others goes). `EXTEND` needs the same key, `keep` equal to the slot length and tokens that start with the slot's; `RESTORE` a point at `keep` (the state is loaded, the points above it are dropped); `TRUNCATE` is refused (the engine restores points, it does not cut); anything that cannot be honoured starts over with one log line and `cached_tokens` 0. A point is the recurrent, conv, n-gram history and draft state and a copy of the tokens (`model_state`); the KV cells are not copied.
- **The size of a point (formula, checked by `m2_points` against the GGUF's own keys).** `point = n_rec * ((conv_kernel - 1) * (ssm_inner + 2 * ssm_groups * ssm_state) * 4 + ssm_time_step_rank * ssm_state^2 * 4)` (the recurrent layers: the conv history and the DeltaNet state, floats) `+ hc * n_embd * (ple_conv_kernel - 1) * ple_ngram_size * 4` (qwen4exp only: the history of the n-gram layer) `+ hw * 4` (with drafting: the draft head's pending hidden state; `hw` is `n_embd`, and `hc * n_embd` on qwen4exp) `+ n_ctx * 4` (the tokens) `+ 32` (the header). Figures: the synthetic qwen4exp is 61,984 bytes at `n_ctx` 2048 (53,760 of state + 8,192 of tokens + 32; `m2_points`), the synthetic qwen35moe 47,136 (38,912 of state), the tiny Qwen4 1,728,544 (1,720,320 of state). The real qwen4exp is computed from its header's dimensions (30 DeltaNet layers, conv_kernel 4, inner 4,096, 16 groups, state 128, rank 32, hc 4, n_embd 2,048, n-gram conv 4 and size 3), not measured: 65,863,680 (DeltaNet and conv) + 294,912 (n-gram history) + 32,768 (MTP, with drafting) = 66,191,360 bytes + 4 * `n_ctx` + 32: 66,322,464 (63.3 MiB) at the default context of 32768, so 512 MiB hold 8 points; 70,385,696 (67.1 MiB) at 1,048,576, so 7.
- **The budget.** The key `restore_points_mib` (default 512; 0 means no points; `engine_open_opts.restore_points_mib`: `sluice-server`'s flag `--restore-points-mib` wins over the key) gives the bytes the points may hold. The engine holds `floor(budget / point)` points; at least the first point is kept if one fits, and when not even one fits there are no points and every turn runs from the start (no error). **Without the governor the expert cache and the points share the configured cache size**: it loads the cache with `cache_mib - restore_points_mib`, so the points never sit on top of the cache; the cache cannot go below one layer's experts in each pool, so when the difference is below that the cache stays at its minimum, the points get only what is left of `cache_mib` (possibly nothing) and one log line says so. With the governor the cache's most is the target and the points are counted in the process memory (next bullet). `engine_real_mem_report` (the `--stats` table with a line `restore points`) and the status (`restore_points`) show the count, the bytes, the budget in force and the size of one point. A full budget is freed from before the next point is allocated, so it is never exceeded.
- **Memory: the governor, idle release, start small, preload.** `engine_open` resolves `mem_target_gib`, `idle_release`, `idle_floor_mib`, `grow_background` and `preload_hot` (flag, else config key, else the command line's default for `--tui`); the driver is `src/mem_gov.c`, shared with `main.c`. Everything that touches the model runs on the engine's worker: the governor's tick between layers (and once at the end of every turn, before the slot is reported), and, while it waits for a turn, the regrow that a request starts, the preload a chunk at a time and the idle release (`CLOCK_MONOTONIC` timed waits). The loop thread only sets flags and reads a snapshot that the worker publishes under its own mutex. **The points in the governor:** its reading is (process memory outside the cache and the points) + (points held x bytes of one), so the target covers them; `gov_held_to_free` (`governor.c`) says how much to give back: what the target lacks for the smallest cache, and under pressure at least one point per shrink step once the cache was already at its smallest. The engine frees the oldest after the first first, the first last, and calls `malloc_trim`. A dropped point is gone from the next slot report; a request planned before starts over.
- **The GPU's attention reach** (Qwen4 on the GPU, 2,051 tokens; `model_context_reach`, model.c). Where it is smaller than `-c`, it is the status's `context_limit` (`-c` stays in `context_configured`), so the API's prompt cap refuses at it too, and it takes the context's place in the turn: the answer stops before the token that would pass it, less the turn's end, and finishes `length` with `engine_event.finish_detail` set and one log line. A prompt past it is the error `context_full` before the slot is touched; a prompt that leaves no room for the turn's end gets an empty answer, and the slot holds the prompt only. The command line (`main.c`, `chat.c`) stops at the same number.
- **Test-only options** (`engine_real_options`): `test_delay_ms` (every prompt batch and every generated token waits, so a turn can be acted on), `test_ascii_only` (generation samples only tokens that decode to printable ASCII, without the letters that the synthetic vocabulary merges: a random model then writes text that the template can render back to the same tokens), `test_reply_file` (the answer is the tokens of a file's text, not the model's choice; with drafting the guesses follow it, so the accepting side of the verify loop runs) and `test_refuse_reuse` (every turn starts over). `sluice-server` sets them from `SLUICE_TEST_SERVER_*` variables; they are documented in [testing.md](testing.md).
- **The program.** `bridge/server_main.c` is `sluice-server`: the flags of [the runbook page](../runbook/server.md), `engine_real_create`, then the loop of `api.h`. It listens only after the model is loaded, so it never reports the states `starting` or `loading`.
- **Tokenizer memory.** `measure_tokenize_mem` (a 4 MiB text, the server core's cap, on the synthetic vocabulary of 288 tokens, one text per process, the model not decoded): about 22 bytes of resident memory per prompt byte, prose and random printable bytes alike; it is the synthetic vocabulary's value, the real vocabulary's is the laptop's to measure (docs/roadmap M2p-a laptop items).

## Who can use the server on TCP

Web pages in your browser can reach addresses on your own machine. The server therefore checks three things on TCP. The Unix socket has none of these checks, because file permissions control who can connect.

| Check | Rule | Refused with |
|---|---|---|
| `Host` header | `localhost`, `127.0.0.1` or `[::1]`, with the listening port or none; or a name in `allowed_hosts`. | 421 |
| `Origin` header, if present | `http://` and one of the same names, with any port or none. | 403 |
| `Content-Type` of a `POST` | `application/json`, with an optional `charset`. | 415 |

The server never sends CORS headers. A page from another origin therefore cannot read an answer, and the browser does not send its JSON request.

`allowed_hosts` is a field of `srv_config` in [server.h](../../src/server/server.h). It is empty by default. It extends the names for the `Host` and the `Origin` check, for a server that listens on another address. Give names without a port, and put an IPv6 address in brackets. There is no command-line option or config key for it yet.

## API key and listening address

These are fields of `srv_config` too.

| Field | Meaning |
|---|---|
| `api_key` | When set, TCP requests need `Authorization: Bearer KEY`, except `GET` and `HEAD /health`. Not on the Unix socket. |
| `allow_open_bind` | Allows an address that is not loopback without an API key. Off by default. |
| `log` | Gets the warning that is printed for an address that is not loopback. Standard error by default. |

On such an address, clients also send a `Host` name that must be in `allowed_hosts`.

## Open points

- A server program will read the API key from a file. It must trim or refuse spaces around the key: the server ignores spaces around the key that a client sends, so a stored key with a space at either end never matches.
