# sluice-agent

`sluice-agent` is a coding agent in the making. It is a separate program that talks to a running sluice server (the [server API](server-api.md)); it holds no model. Today the program can do one thing: send one prompt and print the streamed reply. It has no screen and no memory of earlier prompts yet. The library that will change files exists (see Changing files), but nothing calls it yet.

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
| `--api-key-file FILE` | The server's API key: the first line of FILE, at most 511 bytes. Sent over TCP only. There is no option that takes the key itself, so that it does not show in the process list. |
| `--model NAME` | The model to ask for. Default `sluice`. |
| `--settings FILE` | Per-model settings (see below). |
| `--max-tokens N` | The longest reply. |
| `--timeout SECONDS` | Give up after this long without a byte from the server. Default 600. A request that waits in the server's queue is silent until its turn. |

The reply goes to standard output as it arrives. The model's thinking is folded into one line, `[thinking, folded: N characters]`. A tool call is shown as `[tool call: NAME ARGUMENTS]` at the end; nothing runs it yet. A reply with more than 64 tool calls, or with more than 1 MiB of arguments in one call, is dropped with a message (exit status 1). Messages of the program go to standard error. Ctrl-C closes the connection, and the server stops the reply.

| Exit status | Meaning |
|---|---|
| 0 | The reply is complete. |
| 1 | The server reported an error (its message and hint are printed), the reply is beyond a limit above, or the output could not be written. |
| 2 | Wrong use: an option, the URL, the key file, the settings file, or a refused remote address. |
| 3 | No server, a lost or silent connection, or an answer that is not a reply. |
| 4 | The reply was cut short (the token limit). |
| 130 | Cancelled with Ctrl-C. |

## Local and remote addresses

Addresses of this machine (`127.0.0.0/8`, `::1`) and of a local network (`10/8`, `172.16/12`, `192.168/16`, `169.254/16`, `100.64/10`, `fc00::/7`, `fe80::/10`; `100.64/10` is used by carrier-grade NAT and by Tailscale) are used as they are. Every other address is remote: the agent refuses it unless `--allow-remote` is given, and then prints `[REMOTE host:port]`. A host name is looked up once; if any of its addresses is remote, the name is remote, and the agent connects only to the addresses it has judged. The connection is not encrypted, to local addresses either. Proxy settings of the environment are not used, and redirects are not followed.

## What the server sends is not trusted

When standard output is a terminal, control characters in the model's text (except newline and tab) are shown as `�`, so that a reply cannot move the cursor, change colours or set the window title. Direction marks that can reorder text are replaced too. A file or a pipe gets the text as it is. Messages that hold the server's words are always cleaned.

## Per-model settings

Model-specific values are in a file, not in code. The file has the format of sluice's [model profiles](profiles.md) and is read by the same parser. The agent sends only what the file says, from its top level: `temp`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `think`, `effort`. Other keys of the format are accepted and not used.

| File | For |
|---|---|
| `src/agent/models/stand-in.profile` | The stand-in engine (tests). |
| `src/agent/models/qwen4.profile` | Qwen4: a skeleton that sets nothing yet. The values come with the evaluation of the agent. The system prompt needs a key that the format does not have yet. |

No file is read unless `--settings` names one.

## Changing files

The edit core (`src/agent/edit.h`) has no screen code. The next steps put an approval screen and the model's tool calls in front of it; the command line has no way to use it today.

An edit is **proposed** first: nothing is written, and the result is a unified line diff (three lines of context) for the user to judge. Then it is **applied**.

The diff is always one hunk: unchanged lines between the first and the last changed line are all shown, so an old text that spans many unchanged lines gives a long diff. Splitting it into several hunks is a possible later improvement.

### What an edit is

- A path, an old text and a new text. The old text must occur **exactly once** in the file (places that overlap count separately). Otherwise the error says how many matches there are.
- A file that does not exist is created when the old text is empty. Its directory must exist.
- In a file whose lines all end in CR LF, line ends of the old and new text are turned into CR LF. In other files the bytes are used as given. Every byte outside the matched place stays, also a byte order mark and a missing final newline.
- The file, the old text and the new text must be valid UTF-8 without 0 bytes. So a match cannot begin or end inside a character, and binary files are refused.
- Files over 8 MiB are refused, and so are files of another user, files without write permission, and anything that is not a regular file.

### Where it may write

The project folder, and the rules for secret and hidden files, are those of sluice's read tools ([tool calling](tools-calling.md)), by the same functions.

| Path | Writing |
|---|---|
| Outside the project, also through a symbolic link | refused |
| A secret file by the tools' lists (`.env`, keys, `.ssh/`, ...) | refused, also a new one |
| Anything under `.git` | refused (a hook there would run commands) |
| A symbolic link that leads nowhere | refused |
| sluice-agent's own state directory | refused |
| A hidden file (a part begins with `.`) | only with the user's yes |
| A symbolic link to a file inside the project | the target is changed; the link stays |

### How it is written

The new content goes into a temporary file in the same directory, which is flushed to disk and renamed over the original; then the directory is flushed. The file keeps its mode and group. A hard link to the old file keeps the old content, and extended attributes are not copied.

Nothing is written if the file's size, time of change or content differ from what was read for the proposal, or if a file to be created has appeared. The content is compared byte by byte. A program that writes the file in the very moment between the last check and the rename can still lose its write.

### Undo and the change log

Before a write, the old and the new content are kept in a directory of this session under `$XDG_STATE_HOME/sluice-agent/` (or `~/.local/state/sluice-agent/`), readable by the user only. If that fails, nothing is written. `changes.jsonl` there has one line for each change and each undo: time, action, file, lines added and removed.

Undo takes back the last change that is not yet taken back: it restores the old content, or removes a file that the change created. It refuses if the file is no longer what sluice-agent wrote. Undo works within one run of the program; the directories stay on disk and are not cleaned up yet.

## Sources

| File | Content |
|---|---|
| `src/agent/main.c` | The options, the output and the exit status. |
| `src/agent/client.c` | One streamed request: connect, HTTP (read by llhttp), the pieces of the reply, errors, cancel. |
| `src/agent/sse.c` | The event stream, in pieces of any size. |
| `src/agent/endpoint.c` | URLs and the address rule. |
| `src/agent/request.c` | The settings file and the request body (JSON by yyjson). |
| `src/agent/edit.c` | Propose, apply, undo, the change log. |
| `src/agent/diff.c` | The unified diff. |
| `src/agent/paths.c` | Where the agent may write. It includes `src/tools.c` to use its path functions. |

Tests: `agent_unit` (the event stream cut at every place, the address rule, URLs, settings), `agent_edit` (the rules of Changing files, see below for what it covers and what not) and `agent_client` (the program against the stand-in server over the socket and TCP, and against a small server of the test for what the stand-in does not send).

### What `agent_edit` covers

- Matching: no match, several (also overlapping), one; creating a file; CR LF, mixed and missing final line ends; a byte order mark; parts of characters, other invalid UTF-8 and binary files; a file over 8 MiB.
- Paths: every row of the table under Where it may write; also a directory, a pipe, a missing directory, a file without write permission, and a directory swapped for a link between reading and writing.
- Writing: the mode of a file is kept, a new file follows the umask; nothing is written when the content, or only the time, has changed, when the file is gone, or when a file to be created has appeared; a directory that cannot be written leaves the file as it was.
- Undo: a changed or removed file is left alone; the old content and mode come back; a created file is removed; the private state directory and the lines of the change log.
- The diff: exact output for two cases, and a set of changes that `patch` applies to give the new file.

### What it does not cover

These parts are checked by reading the code only (or rest on what the kernel promises):

| Part | Why no test | What guards it |
|---|---|---|
| Flushing the temporary file, the snapshots, the log and the directory to disk (`fsync`) | Its effect shows only after a crash or a power cut. | Code review; the kernel's promise for `fsync`. |
| The second check just before the rename | It needs another write inside a very short window. | Code review. The first check, which the tests do reach, compares the content. |
| `RENAME_NOREPLACE`, so that a new file never replaces one that appeared meanwhile | The same window. | The kernel's promise for `renameat2`; the tests reach only the earlier check. |
| Refusing a file of another user; keeping a file's group | They need a second user or group. | Code review. |
| A failure after the temporary file was made (a full disk), a snapshot or log that cannot be written, and the size limit of the result or of a new file | The tests do not provoke them. | Code review. |
| Hard links and extended attributes | They are limits that the text above states, not rules. | Follows from replacing the file by a rename. |

## What the agent reuses from the engine

The files are compiled as they are, into a library of the agent's own. None was changed.

| Source | Used for | Needs |
|---|---|---|
| `src/term.c` | Now: `term_clean` (outside text made safe). Next: raw mode, keys, the restore registry (`term_restore_*`), the line editor (`term_read_message`, `term_set_ui`), cell widths (`term_u8dec`, `term_cpw`, `term_cell_width`, `term_text_cells`). | `util.c` |
| `src/tools.c` | Now: the path rules, for writing (`resolve`, `need_of_rel`, `open_beneath`, which are private: the file is compiled inside `src/agent/paths.c`). Next: the read tools (`tools_check`, `tools_execute`, `tools_describe`). A call is given as a `tool_call` (at most 8 arguments, all text), so the server's JSON arguments are to be converted. | `util.c`, `profile.h` |
| `src/profile.c` | The settings file (`profile_parse`, `settings_apply`). | `util.c`, `gguf.c` (it refers to GGUF keys), headers of `model.h` |
| `src/util.c` | `die` and the allocation helpers. | `-msse4.2` (its checksum) |
| `src/tui.c` | Nothing. Its layout code is private to the file and the file needs the chat engine. | see below |

Changes that these files need, to be made where the engine is developed:

- `tui.c`: move the layout of segments (cells, wrapping, the light Markdown rendering, folded thinking, `seg_text`'s cleaning) into a file of its own, with the width as a parameter and nothing from `chat.h` or the model.
- `tools.c`: make the path functions public in `tools.h` (resolve a path, the approval it needs, open below the root), so that `paths.c` no longer includes the `.c` file.
- `profile.c`: a key for the agent's system prompt (and later its other prompts).
