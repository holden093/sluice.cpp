# The server core

The part of `sluice-server` that does not need the model. The HTTP contract is [docs/dev/server-api.md](../../docs/dev/server-api.md).

| Files | What they do |
|---|---|
| `server.h`, `server.c` | Transport: one `poll()` loop, HTTP/1.1 on a TCP address and a Unix socket, limits, SSE. |
| `json.h`, `json.c` | The error object. |
| `request.h`, `request.c` | Reads and checks the body of a request, in the OpenAI or the Anthropic form, into one engine request. |
| `messages.h`, `messages.c` | Writes the answers of `POST /v1/messages` (Anthropic's shapes): thinking, text and tool_use blocks. |
| `api.h`, `api.c` | The endpoints, one running request, the queue, the status stream, the metrics. A chat request is tokenized by the engine as soon as it is accepted, beside the running turn, and its turn starts when the slot is free and its tokens are here, with the resume mode that `prefix.c` chooses; the prompt cap (`api_set_limits`) is checked before (bytes) and after (tokens) the tokenization, and the slot record follows the engine's report after every last event. |
| `prefix.h`, `prefix.c` | The slot record (the engine's report and the request that made it) and the decision of prefix reuse: a miss, `EXTEND`, `TRUNCATE` or `RESTORE` for a new request. Pure, tested without HTTP. |
| `engine.h` | What the server needs from an engine: run a turn, cancel, count the tokens of a prompt (answered by an event, like a turn), report the state. For prefix reuse it also has: `engine_tokenize` (the tokens and the state key, answered by `ENG_TOKENS`), `engine_trim_kind` (`NONE`, `ANY` or `POINTS`: what the engine can do with its state), the resume mode of a turn (`tokens`, `resume`, `keep`: fresh, extend, truncate or restore) and the slot report at the end of each turn (the tokens the state holds, and its restore points). The core uses all of them (`prefix.c`, `api.c`); a turn without tokens is refused. |
| `engine_stub.h`, `engine_stub.c` | A stand-in engine with fixed replies, for tests. `engine_stub.h` lists the words that choose a reply and the options (`load_ms`, `context`, `log`, `trim`: `none`, `any` or `points`, `max_points`, `key_extra`, and `key_file`, a file whose first line is part of the state key and is read each time, so that a test can change the engine's key between two requests). The test program sets them with `--load-ms`, `--context`, `--trim`, `--max-points` and `--key-file` (docs/dev/server.md). It tokenizes requests itself (one token per byte, with marker tokens), keeps a slot of tokens and restore points, and honours the four resume modes. |

How to build and test: [docs/dev/server.md](../../docs/dev/server.md).

The real engine is not in this folder: `bridge/engine_real.c` implements `engine.h` on the model (the layering test keeps the server and the engine apart, so the file that knows both lives in `bridge/`; [docs/dev/server.md](../../docs/dev/server.md#the-real-engine)).

## Tool calls

For both APIs, the server checks the tools, `tool_choice`, the tool calls in the history and the tool results, and passes them to the engine as they are. For `required` or a named function the engine must force the call. The engine puts them into the model's own format and parses the model's calls. The server runs no tools.

`tools/server_soak.py` puts a running server under mixed load and watches its memory: see [docs/dev/server.md](../../docs/dev/server.md).

The program is `bridge/server_main.c` ([how to run it](../../docs/runbook/server.md)). The tests here run `tests/server/test_api_main.c`, which joins the API and the stand-in engine.

Build and test it alone: `cmake -S . -B build-server -DSLUICE_SERVER_CORE_ONLY=ON`, then `cmake --build build-server` and `ctest --test-dir build-server`.

## Threads

One thread runs the `poll()` loop and all of `api.c`. An engine computes on its own thread and hands over events. A file descriptor tells the loop that events wait (`srv_watch`). The loop never waits for the engine.

## The queue

One request runs. Up to 4 requests wait, in the order they arrived; `api_create` takes another number from 0 to 64. The next one gets status 429. A waiting client that closes its connection leaves the queue. A request that is still being tokenized waits in the queue, and one whose tokens are here may start before an older one that is still tokenized. Token counts are not in this queue: the engine answers them beside the running request, at most 8 at a time. When the running client closes, the server asks the engine to stop at the next piece, and the next request starts after the engine's last event.

## Request targets

The target must be a path. `OPTIONS *` also passes the transport. A full URL is refused with status 400, on TCP and on the Unix socket: it carries a second host name, and only proxies are sent it. (HTTP/1.1 asks servers to accept this form. This server does not.)

## Which Host names are accepted

A web page can make its own domain name point to `127.0.0.1` (this is called DNS rebinding). Without a check, that page can then use the server from your browser. The browser still sends the page's name in the `Host` header, so the server checks it.

On TCP, the server accepts these values: `localhost`, `127.0.0.1` and `[::1]`. Each can have the listening port (for example `localhost:8080`) or no port. Upper and lower case are equal. A request with another value gets status 421 (Misdirected Request) and error type `invalid_request`. A request with no `Host` header or with two gets status 400. An HTTP/1.0 request with no `Host` header gets 421.

The setting `allowed_hosts` in `srv_config` adds names to the list. It is empty by default. Use it when you listen on another address: give the name or address that clients use, without a port. Put an IPv6 address in brackets.

On the Unix socket, the server does not check the value. File permissions control who can connect.

## API key and listening address

`srv_config.api_key`: when set, every TCP request except `GET` and `HEAD /health` needs `Authorization: Bearer KEY` (status 401 otherwise). The comparison takes the same time however much of the key is right. The server never writes the key to its log or its answers. The Unix socket does not ask for it.

An address that is not loopback prints one warning to `srv_config.log`. Without a key the server refuses to start there, unless `srv_config.allow_open_bind` is set.

## Requests from web pages

On TCP, an `Origin` header must be an `http` origin of a local name or of a name in `allowed_hosts` (status 403 otherwise), and a chat `POST` must declare `Content-Type: application/json` (status 415 otherwise). The server sends no CORS headers. The Unix socket has neither rule.
