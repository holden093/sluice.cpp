# sluice-agent

`sluice-agent` is a coding agent in the making. It is a separate program that talks to a running sluice server (the [server API](server-api.md)); it holds no model. Today it can do one thing: send one prompt and print the streamed reply. It has no tools, no screen and no memory of earlier prompts yet.

A server program for the real model does not exist yet. Until it does, the agent runs against the [server core](server.md) with its stand-in engine, or against another OpenAI-style server.

## Build

```bash
cmake -S . -B build-agent -DSLUICE_SERVER_CORE_ONLY=ON -DSLUICE_AGENT=ON
cmake --build build-agent -j4
ctest --test-dir build-agent
```

`-DSLUICE_AGENT=ON` is off by default; without it the build is as before. It also works with the full build (without `SLUICE_SERVER_CORE_ONLY`), where only the unit test of the agent is registered: the client test needs the stand-in server. The build lines are in `cmake/agent.cmake`.

## Run

```bash
sluice-agent --once "Say hello."
```

| Option | Meaning |
|---|---|
| `--once PROMPT` | Send one prompt, print the reply, end. Required for now. |
| `--url URL` | `unix:/path` or `http://HOST[:PORT]` (port 8080 if not given; a final `/v1` is allowed). Default: the socket `$XDG_RUNTIME_DIR/sluice/server.sock`. `https` is not supported. |
| `--allow-remote` | Permit a remote address (see below). |
| `--api-key-file FILE` | The server's API key: the first line of FILE. Sent over TCP only. There is no option that takes the key itself, so that it does not show in the process list. |
| `--model NAME` | The model to ask for. Default `sluice`. |
| `--settings FILE` | Per-model settings (see below). |
| `--max-tokens N` | The longest reply. |
| `--timeout SECONDS` | Give up after this long without a byte from the server. Default 600. A request that waits in the server's queue is silent until its turn. |

The reply goes to standard output as it arrives. The model's thinking is folded into one line, `[thinking, folded: N characters]`. A tool call is shown as `[tool call: NAME ARGUMENTS]` at the end; nothing runs it yet. Messages of the program go to standard error. Ctrl-C closes the connection, and the server stops the reply.

| Exit status | Meaning |
|---|---|
| 0 | The reply is complete. |
| 1 | The server reported an error (its message and hint are printed), or the output could not be written. |
| 2 | Wrong use: an option, the URL, the key file, the settings file, or a refused remote address. |
| 3 | No server, a lost or silent connection, or an answer that is not a reply. |
| 4 | The reply was cut short (the token limit). |
| 130 | Cancelled with Ctrl-C. |

## Local and remote addresses

Addresses of this machine (`127.0.0.0/8`, `::1`) and of a local network (`10/8`, `172.16/12`, `192.168/16`, `169.254/16`, `fc00::/7`, `fe80::/10`) are used as they are. Every other address is remote: the agent refuses it unless `--allow-remote` is given, and then prints `[REMOTE host:port]`. A host name is looked up once; if any of its addresses is remote, the name is remote, and the agent connects only to the addresses it has judged. The connection is not encrypted, to local addresses either. Proxy settings of the environment are not used, and redirects are not followed.

## What the server sends is not trusted

When standard output is a terminal, control characters in the model's text (except newline and tab) are shown as `�`, so that a reply cannot move the cursor, change colours or set the window title. Direction marks that can reorder text are replaced too. A file or a pipe gets the text as it is. Messages that hold the server's words are always cleaned.

## Per-model settings

Model-specific values are in a file, not in code. The file has the format of sluice's [model profiles](profiles.md) and is read by the same parser. The agent sends only what the file says, from its top level: `temp`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `think`, `effort`. Other keys of the format are accepted and not used.

| File | For |
|---|---|
| `src/agent/models/stand-in.profile` | The stand-in engine (tests). |
| `src/agent/models/qwen4.profile` | Qwen4: a skeleton that sets nothing yet. The values come with the evaluation of the agent. The system prompt needs a key that the format does not have yet. |

No file is read unless `--settings` names one.

## Sources

| File | Content |
|---|---|
| `src/agent/main.c` | The options, the output and the exit status. |
| `src/agent/client.c` | One streamed request: connect, HTTP (read by llhttp), the pieces of the reply, errors, cancel. |
| `src/agent/sse.c` | The event stream, in pieces of any size. |
| `src/agent/endpoint.c` | URLs and the address rule. |
| `src/agent/request.c` | The settings file and the request body (JSON by yyjson). |

Tests: `agent_unit` (the event stream cut at every place, the address rule, URLs, settings) and `agent_client` (the program against the stand-in server over the socket and TCP, and against a small server of the test for what the stand-in does not send).

## What the agent reuses from the engine

The files are compiled as they are, into a library of the agent's own. None was changed.

| Source | Used for | Needs |
|---|---|---|
| `src/term.c` | Now: `term_clean` (outside text made safe). Next: raw mode, keys, the restore registry (`term_restore_*`), the line editor (`term_read_message`, `term_set_ui`), cell widths (`term_u8dec`, `term_cpw`, `term_cell_width`, `term_text_cells`). | `util.c` |
| `src/tools.c` | Next: the path rules of the read tools (`tools_configure`, `tools_check`, `tools_execute`, `tools_describe`). A call is given as a `tool_call` (at most 8 arguments, all text), so the server's JSON arguments are to be converted. | `util.c`, `profile.h` |
| `src/profile.c` | The settings file (`profile_parse`, `settings_apply`). | `util.c`, `gguf.c` (it refers to GGUF keys), headers of `model.h` |
| `src/util.c` | `die` and the allocation helpers. | `-msse4.2` (its checksum) |
| `src/tui.c` | Nothing. Its layout code is private to the file and the file needs the chat engine. | see below |

Changes that these files need, to be made where the engine is developed:

- `tui.c`: move the layout of segments (cells, wrapping, the light Markdown rendering, folded thinking, `seg_text`'s cleaning) into a file of its own, with the width as a parameter and nothing from `chat.h` or the model.
- `profile.c`: a key for the agent's system prompt (and later its other prompts).
