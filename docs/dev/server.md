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
| `server_unit` | The transport: HTTP parsing, limits, timeouts, streams, the Unix socket, the `Host` and `Origin` checks. |
| `server_client` | The transport, seen by the HTTP client of Python. |
| `server_request` | Reading and checking the body of a chat request. |
| `server_api` | The endpoints against the API page, over TCP and the Unix socket: answers, streams, the queue, cancel, status. |
| `names`, `doc_links` | The checks of the whole repository for old names and for broken links. |

To find a test that fails only sometimes, run each one many times: `ctest --test-dir build-server -R server_ --repeat until-fail:20`.

The tests listen on free ports of `127.0.0.1`. Their Unix sockets are inside the build directory.

## The stand-in engine

`src/server/engine_stub.c` takes the place of the model. Its replies are fixed. The last user message chooses one: for example `stub:reasoning` (thinking, then an answer), `stub:tool` (a tool call) or `stub:forever` (a reply that runs until the client leaves). [engine_stub.h](../../src/server/engine_stub.h) lists all the words. Any other message gets `You said:` and the message.

The test program `test_api_main` runs the API with this engine. You can start it by hand:

```sh
build-server/test_api_main --port 8080
curl -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"hello"}]}' http://localhost:8080/v1/chat/completions
```

It takes `--port`, `--unix PATH`, `--queue N` and `--load-ms N` (answer "loading" for N milliseconds).

## Who can use the server on TCP

Web pages in your browser can reach addresses on your own machine. The server therefore checks three things on TCP. The Unix socket has none of these checks, because file permissions control who can connect.

| Check | Rule | Refused with |
|---|---|---|
| `Host` header | `localhost`, `127.0.0.1` or `[::1]`, with the listening port or none; or a name in `allowed_hosts`. | 421 |
| `Origin` header, if present | `http://` and one of the same names, with any port or none. | 403 |
| `Content-Type` of a `POST` | `application/json`, with an optional `charset`. | 415 |

The server never sends CORS headers. A page from another origin therefore cannot read an answer, and the browser does not send its JSON request.

`allowed_hosts` is a field of `srv_config` in [server.h](../../src/server/server.h). It is empty by default. It extends the names for the `Host` and the `Origin` check, for a server that listens on another address. Give names without a port, and put an IPv6 address in brackets. There is no command-line option or config key for it yet.
