# The server core

The server core is the part of the planned `sluice-server` that does not need the model. It lives in `src/server/`. [Its notes](../../src/server/README.md) list the files and explain the threads, the queue and the checks. [The API page](server-api.md) is the contract that clients can rely on.

There is no server program yet. The core runs only in its tests, with a stand-in engine.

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

## The stand-in engine

`src/server/engine_stub.c` takes the place of the model. Its replies are fixed. The last user message chooses one: for example `stub:reasoning` (thinking, unless the request turns it off, then an answer), `stub:tool` (a tool call), `stub:two_tools` (two) or `stub:forever` (a reply that runs until the client leaves). [engine_stub.h](../../src/server/engine_stub.h) lists all the words. Any other message gets `You said:` and the message. A history that ends with tool results gets `The tool said:` and the results.

The test program `test_api_main` runs the API with this engine. You can start it by hand:

```sh
build-server/test_api_main --port 8080
curl -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"hello"}]}' http://localhost:8080/v1/chat/completions
```

The Anthropic form:

```sh
curl -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' -d '{"model":"any","max_tokens":100,"messages":[{"role":"user","content":"hello"}]}' http://localhost:8080/v1/messages
```

It takes `--port`, `--unix PATH`, `--queue N`, `--load-ms N` (answer "loading" for N milliseconds), `--context N` (the context limit), `--host ADDR`, `--api-key-file FILE` (the key is the first line of the file) and `--allow-open-bind 1`.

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
