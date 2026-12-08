# sluice-agent

`sluice-agent` is a coding agent in the making. It is a separate program that talks to a running sluice server (the [server API](server-api.md)); it holds no model. On its full screen the model can read and search the project and change files, each change after your approval (see Tools and Approval); with one prompt from the command line it only answers. The program keeps the conversation in memory only. It does not run commands yet: the library for that exists (see Running commands), but nothing calls it.

A server program for the real model does not exist yet. Until it does, the agent runs against the [server core](server.md) with its stand-in engine, or against another OpenAI-style server.

## Build

```bash
cmake -S . -B build-agent -DSLUICE_SERVER_CORE_ONLY=ON -DSLUICE_AGENT=ON
cmake --build build-agent -j4
ctest --test-dir build-agent
```

Running commands, and the test of it, need [bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`) and a kernel that lets a user make namespaces.

`-DSLUICE_AGENT=ON` is off by default; without it the build is as before. It also works with the full build (without `SLUICE_SERVER_CORE_ONLY`); the agent's tests are registered there too, and the stand-in server that some of them need is built from the server core's sources. The build lines are in `cmake/agent.cmake`.

## Run

```bash
sluice-agent                         # the chat screen, in the project folder
sluice-agent --once "Say hello."     # one prompt, the reply on standard output
```

Without `--once` the program shows the chat screen; standard input and output must be terminals, and `TERM` set and not `dumb`.

| Option | Meaning |
|---|---|
| `--once PROMPT` | Send one prompt, print the reply, end. |
| `--project DIR` | The project folder of the chat screen. Default: the current folder. |
| `--no-mouse` | The chat screen does not take the mouse. |
| `--theme NAME` | The chat screen's colours: `dark`, `light` or `auto`. Default: the environment variable `SLUICE_AGENT_THEME`, else `dark`. |
| `--ascii` | The chat screen uses ASCII characters only. |
| `--tool-rounds N` | The most rounds of tool calls in one turn of the chat screen, 1 to 1000. Default: the environment variable `SLUICE_AGENT_TOOL_ROUNDS`, else 20. |
| `--approval-delay MS` | How long a new approval card ignores the keys, 0 to 10000 milliseconds. Default: the environment variable `SLUICE_AGENT_APPROVAL_DELAY`, else 600. |
| `--url URL` | `unix:/path` or `http://HOST[:PORT]` (port 8080 if not given; a final `/v1` is allowed). Default: the socket `$XDG_RUNTIME_DIR/sluice/server.sock`. `https` is not supported. |
| `--allow-remote` | Permit a remote address (see below). |
| `--api-key-file FILE` | The server's API key: the first line of FILE, at most 511 bytes. Sent over TCP only. There is no option that takes the key itself, so that it does not show in the process list. |
| `--model NAME` | The model to ask for. Default `sluice`. |
| `--settings FILE` | Per-model settings (see below). |
| `--max-tokens N` | The longest reply. |
| `--timeout SECONDS` | Give up after this long without a byte from the server. Default 600. A request that waits in the server's queue is silent until its turn. |

With `--once` the reply goes to standard output as it arrives. The model's thinking is folded into one line, `[thinking, folded: N characters]`. No tools are offered with `--once`; a tool call that arrives all the same is shown as `[tool call: NAME ARGUMENTS]` at the end and is not run. A reply with more than 64 tool calls, or with more than 1 MiB of arguments in one call, is dropped with a message (exit status 1). Messages of the program go to standard error. Ctrl-C closes the connection, and the server stops the reply.

| Exit status | Meaning |
|---|---|
| 0 | The reply is complete. |
| 1 | The server reported an error (its message and hint are printed), the reply is beyond a limit above, or the output could not be written. |
| 2 | Wrong use: an option, the URL, the key file, the settings file, or a refused remote address. |
| 3 | No server, a lost or silent connection, or an answer that is not a reply. |
| 4 | The reply was cut short (the token limit). |
| 130 | Cancelled with Ctrl-C. |

## The chat screen

From top to bottom (in a window of 68 columns or more; see Narrow windows):

| Part | Content |
|---|---|
| Header, line 1 | `sluice-agent · <project folder>`, how many allowlist patterns `AGENTS.md` has (`AGENTS.md (N rules)`, `no AGENTS.md`, or `AGENTS.md unreadable: <reason>`, which a note in the conversation repeats), and `[LOCAL]` or `[REMOTE]` for the server's address. |
| Header, line 2 | `Gideon` (a placeholder name), the model the server lists first (`/v1/models`), the thinking level (from the settings file, else the server's default), the context used and its limit, and the speed of the last reply. What the server does not offer (`/v1/sluice/status`) is left out. These are asked at the start and after each reply. |
| Conversation | Your messages (`›`), the replies, and notes of the program. The model's thinking is one line, `▸ Thought · N tokens`, until unfolded; the number counts the pieces received. |
| Input | Grows with the text, to half the window at most. |
| Hint | The keys that matter now, the most needed first. What does not fit the width is left out from the right, so the way out shows at any width. |

In replies, headings, lists, `` `code` ``, **bold**, *italic* and fenced code blocks are shown. A line of code that is too wide is cut (`›`), not wrapped. Everything that comes from outside (replies, errors, the model's name, the folder's name, pasted text) is shown with control characters, invalid bytes and direction marks replaced by `�`, so that it cannot move the cursor, change colours or reorder what you read.

| Key | Does |
|---|---|
| Enter | Send. While a reply is coming, the text stays in the box. With an empty box: open or close the lowest tool card on the screen. |
| Alt+Enter (or Ctrl+J) | A new line. A paste keeps its lines and sends nothing by itself. |
| Up, Down | In an empty box: earlier messages of this run. Else: between the lines of the input. |
| PgUp, PgDn | Scroll. |
| Home, End | In an empty box: the start, or the end of the conversation. Else: the start or end of the line. Ctrl+Home and Ctrl+End always scroll. |
| Esc, then t | Show or hide all thinking and all tool cards; t works again and again, also between scrolling keys. Any other key or a click goes back to typing, so that a message may begin with `t`. |
| Ctrl+T, Alt+t | The same without Esc. Esc and t typed with no pause between them are Alt+t. |
| Ctrl+C | Stop the reply (the request is closed); with no reply coming, empty the box. |
| Ctrl+D | With an empty box and no reply coming: leave. Otherwise: delete the character under the cursor (nothing in an empty box during a reply). The hint says `Ctrl+D quit` only when it does. |
| `/undo` | Take back the last change, after a confirmation (see Approval). |
| `/changes`, Ctrl+G | The files changed in this session, over the whole screen; q or Esc closes. |
| `/quit` | Leave (typed and sent with Enter; during a reply, stop it first with Ctrl+C). |
| Mouse | The wheel scrolls; a click on a thought line or a tool card shows or hides it. With the mouse taken, most terminals select text with Shift held. |

The end of the conversation is followed while you are there. Scrolled up, the view stays put as text arrives, and the rule above the input says how many rows are below.

The screen uses the terminal's alternate screen and raw mode, through `term.c`, which restores them however the program ends, also on a crash or `SIGTERM`. A window smaller than 20 by 8 shows only a line that says so. The command `/theme dark|light|auto` changes the colours.

For the tests only: with `SLUICE_TEST_AGENT_KILL_ON_ENTER` set, the program sends itself `SIGTERM` the moment it has taken the alternate screen.

### Inside tmux and GNU screen

Tested, with tmux 3.6 and GNU screen 4.09 in sessions driven by `send-keys` and `stuff`:

| | tmux | screen |
|---|---|---|
| Started with | `TERM=tmux-256color` in the pane | `altscreen on`, `defutf8 on`, `term screen-256color` |
| Checked | A reply; Ctrl+T, Esc (pause) t, Alt+t; Alt+Enter; resize; the pane and the terminal modes restored on leaving. | A reply; Ctrl+T, Esc (pause) t, Alt+t; resize with a client attached; the window and the terminal modes restored on leaving without a resize. |
| Colours | 256 colours without `COLORTERM`, truecolour codes with `COLORTERM=truecolor` (what tmux keeps in its pane). | The same, seen in what the program wrote to screen (not in what screen shows). |

Screen needs `altscreen on` to bring the window back after the program; without it the chat stays there. After the window of screen 4.09 had been resized while the program ran, the lines from before the program did not come back even with it.

Recommendations, **not tested**:

| Setting | Why |
|---|---|
| tmux `set -sg escape-time 20` | Old versions wait 500 ms after Esc. |
| tmux `set -g mouse on` | So that the wheel and clicks reach the program. |
| tmux `set -g default-terminal tmux-256color` | The 256 colours in the pane. |
| tmux `set -as terminal-features ",xterm*:RGB"` | Truecolour passed on to a terminal that has it. |
| screen `defbce on` | Empty parts of the screen in the background colour. |
| screen: unset `COLORTERM` inside it | Screen 4 is said not to show truecolour, and the outer terminal's `COLORTERM` may reach its shells. |

**Not tested at all:** running over SSH; the mouse inside tmux and screen; truecolour passed through tmux to the terminal; and how the colours look to the eye, also the contrast of the 256-colour ones.

### Colours

| Name | Dark "Slate & Sage" | 256 | Light "Warm Paper" | 256 |
|---|---|---|---|---|
| canvas | `#141619` | 233 | `#F7F6F2` | 255 |
| card (code, input box) | `#1C1F24` | 234 | `#EEECE6` | 254 |
| border | `#2D323B` | 236 | `#D5D1C8` | 252 |
| text | `#E6E9EF` | 255 | `#1E2229` | 235 |
| secondary, thinking | `#8E96A4` | 246 | `#5C6470` | 241 |
| accent | `#7AA2F7` | 111 | `#2B5B9E` | 25 |
| success, added lines | `#7FB088` on `#1B2A22` | 108 on 235 | `#2E6F40` on `#E3F0E6` | 29 on 254 |
| warning, approval | `#E0A96D` on `#2B2319` | 179 on 235 | `#9A5B13` on `#F7ECD9` | 94 on 230 |
| error, removed lines | `#E07A7A` on `#2C1C1E` | 174 on 235 | `#B33A3A` on `#F6E2E2` | 131 on 224 |

Truecolour is used when `COLORTERM` is `truecolor` or `24bit`, else the 256 colours. The 256 numbers are the nearest entries, except the light card (254, since the nearest is the canvas) and the light success colour (29, since the nearest is grey). In 256 colours the dark backgrounds of success, warning and error are the same grey; the text colour tells them apart. `auto` takes the light palette when the last number of `COLORFGBG` is 7 or 9 to 15, else the dark one.

### Without colour

With `NO_COLOR` set (to anything) no colour code is sent: only bold and reverse video. What colour would say is then said in words in front of the text: `[OK]`, `[WARN]`, `[ERR]`, `[ACTION REQUIRED]`, `[ELEVATED]`, `[SYSTEM ACCESS]`, `[+ N]` and `[- N]` for N added or removed lines. `[ELEVATED]` and `[SYSTEM ACCESS]` have no user yet. The same holds for `TERM=dumb`, but the chat screen does not start on such a terminal at all (`--once` has no colours).

### ASCII

With `--ascii`, or when the locale (`LC_ALL`, `LC_CTYPE`, `LANG`, the first that is set) is not UTF-8, the screen holds ASCII only: `>` and `v` for the thought markers, `-` and `|` and `+-` for rules and code frames, `...` for a cut, `[ok]` and `[x]` on tool cards, and `*`, `~`, `!`, `->` for symbols that nothing shows yet. Every other non-ASCII character, also in replies and file names, shows as `?`.

### Narrow windows

The screen has a margin of 2 cells on each side. Under 68 columns the margin is 1 cell and the header is one line: `sluice-agent`, the badge, the rules of `AGENTS.md`, the folder's name, then the server's items, left out from the right when they do not fit. The buttons of an approval card stand one per row (also in a wider window when they do not fit beside each other).

Not there yet: running commands; saved history and sessions.

## Tools

In the chat screen the model is offered four tools with every request. It asks for them in its reply; the agent runs the calls, sends each result back as a `tool` message, and asks again, until a reply asks for none. The reply with its calls (and its thinking) goes back as it came.

| Tool | Does |
|---|---|
| `read_file` | Sluice's own read tool (`src/tools.c`), with its declaration and limits: numbered lines, 200 by default and 400 at most, a result of at most 32 KiB. |
| `search` | Sluice's own search: a text or an extended regular expression, at most 100 matches. |
| `edit_file` | `path`, `old_string`, `new_string` and `why` (the model's reason). Replaces a text that occurs exactly once, or creates a file with `old_string` empty, by the rules of Changing files. Nothing is written before your yes. |
| `run_command` | Declared. Answered "not available yet"; nothing is run. |

**What may be read.** Every decision about a file that the model names is made on its **real path**: where the name leads once links, `.` and `..` are followed. The name itself does not count. A file is **hidden** when a part of its real path, inside the project, begins with `.`.

| The real path is | Reading it |
|---|---|
| outside the project (also a path that, as written, climbs out of it) | refused |
| secret (`*.pem`, `*.key`, `id_*`, `.env`, `.ssh/` and so on) | refused, always: there is no approval for it |
| under `.git` | refused, always |
| hidden | after your yes (see Approval), or without asking while its folder is allowed for the session |
| anything else | without asking |

So a link without a dot that leads into a hidden folder asks, or uses an active grant; `.conf/../x`, which leads to the ordinary file `x`, needs nothing; and a link to a secret file is refused. A search of a folder follows no links, goes into no name below it that begins with `.`, and leaves secret files out.

**A call that cannot be run** gets a result that begins with `error:` and says why: an unknown tool, arguments that are not a JSON object of texts and numbers, a refused path, a failed read.

**Cards.** Each call is a line in the conversation: `▸ ✓ Read src/main.c (lines 1–40) · 8 ms`, `▸ ✓ Search "text" · 3 matches`, or `▸ ✗ Read ../x · ../x is outside the tools root`. Opened, it shows the first 40 lines of the result and says how many more there are; the model gets them all. Without colour the mark is `[OK]` or `[ERR]`; in ASCII it is `[ok]` or `[x]`.

**Limits and stopping.**

- One turn has at most 20 rounds of tool calls (`--tool-rounds`, `SLUICE_AGENT_TOOL_ROUNDS`). The calls of a further round are not run, they are answered with an error that names the limit, and a note says so.
- A reply cut at the token limit, or broken off, runs none of its calls.
- A reply with more than 64 calls, or over 1 MiB of arguments in one, runs none. You see a note, and the model gets an error for each call that says why (of calls beyond the 64th only their names, in those errors). The oversized arguments are not sent back.
- Each call runs in a child process. Ctrl+C kills it, the calls not yet run are answered "cancelled by the user", and nothing more is sent. A call that takes over 60 seconds is ended.

## Approval

An edit, a read of a hidden file and `/undo` wait for your answer on a card in the conversation, in an amber frame (without colour: `[ACTION REQUIRED]` and a reverse-video heading). It names the file by its real path (for a read, when the name asked for is another one, both), says `(new file)` or `(hidden file)`, and for an edit shows the model's reason (its first 300 bytes; `no reason given` if none) and the change, removed and added lines coloured (without colour also `[- N] [+ N]`). A change too long for the screen is cut, and the card says so.

| Key | Does |
|---|---|
| A | Approve this once: this one file, or this one search of a hidden folder. |
| F | Only on a read inside a hidden folder, which the card names: allow that folder for the rest of the session. Reads and searches under it then run without asking. The folder is the one named, with its subfolders, by the exact name (another case, or the same name elsewhere, is another folder). A file is in the folder when its real path is (see Tools): a link from elsewhere into it runs without asking, and a link out of it is judged by where it leads. Secret files and `.git` stay closed, and edits still ask. A note says so, and `/changes` lists it. |
| R | Reject. The model is told that nothing was done. |
| N | Reject with a reason for the model: type one line, Enter sends it, Esc goes back to the card. |
| d | The whole change over the whole screen; Up, Down, PgUp, PgDn scroll, q or Esc goes back. No answer can be given from there. |
| Ctrl+C | Stop the turn. Nothing is done and nothing more is sent. |

**Against approving by accident:**

- Keys typed before the card appeared are thrown away when it opens (those not yet handled; text that had already reached the input box stays there).
- For the first 600 ms (`--approval-delay`) every key but Ctrl+C and scrolling is ignored; the hint line says so. `--approval-delay 0` turns this wait off, not the rule above.
- Only the letters answer. Enter, a paste and the mouse do not.

After a yes the file is written and the card becomes one line, `✓ Wrote <file> (+a / -b lines · /undo to revert)`; opened, it shows the change. If the file changed on disk while the card was up, nothing is written and the card and the model get the reason. After a no: `✗ Rejected <file>`, with your reason.

**`/undo`** takes back the last change of this session that is not yet taken back, after a card with A and R. It is refused, with the reason, if the file has changed since. The model is told: before your next message goes out, the conversation gets one message in your name per undo, beginning `[sluice-agent]`, that says which file is back to its earlier content (or removed). **`/changes`** (or Ctrl+G) lists this session's changes: created or edited, the file, the line counts, the time, and `(undone)`; and the hidden folders allowed in this session. The change log and the snapshots are those of Changing files.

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

The edit core (`src/agent/edit.h`) has no screen code. The chat screen uses it for the `edit_file` tool, `/undo` and `/changes` (see Tools and Approval); `--once` does not.

An edit is **proposed** first: nothing is written, and the result is a unified line diff (three lines of context) for the user to judge. Then it is **applied**.

The diff is always one hunk: unchanged lines between the first and the last changed line are all shown, so an old text that spans many unchanged lines gives a long diff. Splitting it into several hunks is a possible later improvement.

### What an edit is

- A path, an old text and a new text. The old text must occur **exactly once** in the file (places that overlap count separately). Otherwise the error says how many matches there are.
- A file that does not exist is created when the old text is empty. Its directory must exist.
- In a file whose lines all end in CR LF, line ends of the old and new text are turned into CR LF. In other files the bytes are used as given. Every byte outside the matched place stays, also a byte order mark and a missing final newline.
- The file, the old text and the new text must be valid UTF-8 without 0 bytes. So a match cannot begin or end inside a character, and binary files are refused.
- Files over 8 MiB are refused, and so are files of another user, files without write permission, and anything that is not a regular file.

### Where it may write

The project folder, and the rules for secret and hidden files, are those of sluice's read tools ([tool calling](tools-calling.md)), by the same functions. As for reading (see Tools), they apply to the real path; for a file that does not exist yet, to the real path of its directory and the new name.

| Path | Writing |
|---|---|
| Outside the project, also through a symbolic link | refused |
| A secret file by the tools' lists (`.env`, keys, `.ssh/`, ...) | refused, also a new one |
| Anything under `.git` | refused (a hook there would run commands) |
| A symbolic link that leads nowhere | refused |
| sluice-agent's own state directory | refused |
| A hidden file | only with the user's yes |
| A symbolic link to a file inside the project | the target is changed; the link stays |

### How it is written

The new content goes into a temporary file in the same directory, which is flushed to disk and renamed over the original; then the directory is flushed. The file keeps its mode and group. A hard link to the old file keeps the old content, and extended attributes are not copied.

Nothing is written if the file's size, time of change or content differ from what was read for the proposal, or if a file to be created has appeared. The content is compared byte by byte. A program that writes the file in the very moment between the last check and the rename can still lose its write.

### Undo and the change log

Before a write, the old and the new content are kept in a directory of this session under `$XDG_STATE_HOME/sluice-agent/` (or `~/.local/state/sluice-agent/`), readable by the user only. If that fails, nothing is written. `changes.jsonl` there has one line for each change and each undo: time, action, file, lines added and removed.

Undo takes back the last change that is not yet taken back: it restores the old content, or removes a file that the change created. It refuses if the file is no longer what sluice-agent wrote. Undo works within one run of the program; the directories stay on disk and are not cleaned up yet.

## Running commands

The command core (`src/agent/command.h`, `src/agent/run.h`) has no screen code. It first **classifies** a command line, then **runs** it, always inside a sandbox.

### Classes

| Class | What | Runs |
|---|---|---|
| allowed | Plain words (quoting with `'`, `"` and `\` only) that match the allowlist, and name no file that the rules below object to. | Without a question, without a shell. |
| ask | Everything else: not on the list; any shell syntax (`\| ; & $ \` > < ( ) { } * ? [ #`, a newline, `~`, an unfinished quote, `NAME=value` before the command); a file outside the project or a hidden file. | Only after the user's yes, as `/bin/sh -c`. |
| elevated | `sudo`, `sudoedit`, `doas`, `pkexec`, `su`, `run0`, `nsenter`, `systemd-run` or `unshare` in any form, and `machinectl` with any verb but `list`, `status`, `show`, `list-images`, `image-status`, `show-image`, `list-transfers`, where a command stands, also after `env`, `nice`, `timeout`, `nohup`, `xargs`, `setsid`, `stdbuf`, `find -exec`, `sh -c`, `ssh`, `script -c` and similar; also in a here-string or here-document given to one of these, and spelt with quotes, backslashes or `$'...'`. | Never. The user is told to run it in their own terminal. |
| secret | A command that is on the list but names a secret file. | Never. |

After a word that runs other commands, **any** later word `sudo`, `su`, ... counts, so `timeout 5 grep su file` is refused although it is harmless. The detection reads words and quoting; it cannot see through variables, command output, globs or brace expansion (`x=su; $x`, `$(echo su)do`, `/usr/bin/sud?`, `{sudo,id}`), a pipe or a file that feeds a shell (`echo ... | sh`, `sh script`), or what a program on another machine does with its input. It also refuses a here-document that only writes such a line into a file. Those are shell commands, which need a yes, and the sandbox gives no way to gain rights.

### The allowlist

The project's `AGENTS.md`, section `## Read-Only Allowlist`: list items that hold one pattern in backquotes.

```markdown
## Read-Only Allowlist

- `git status`
- `cat *`
- `systemctl status *`
- `journalctl -u * -n 50`
```

Commands get neither of the two service buses unless the pattern says so, with a mark after its backquotes (see Ways out):

```markdown
- `systemctl --user status *` [user-bus]
- `systemctl status *` [system-bus]
- `journalctl -u * -n *`
```

| Mark | The commands it matches reach |
|---|---|
| `[system-bus]` | the system's bus: what `systemctl status` and `loginctl` need. (`journalctl` reads the journal's files and needs no mark.) |
| `[user-bus]` | the user's service manager and session bus: what `systemctl --user` needs. |

Both marks may stand on one line, and a command gets the marks of every pattern that matches it. Through a bus a command can ask for changes, not only look: mark only commands that look at things. `systemctl --user *` with the mark would allow starting anything.

A pattern is a list of words. `*` alone stands for exactly one word; a command matches when the number of words is the same and every other word is equal. The first word cannot be `*`. Items with shell syntax or a command that asks for other rights are not taken (`allowlist_ignored` lists them). Text in code fences is not read.

The program that uses the library is to read the list **once** when it starts: the model can edit `AGENTS.md`, and a new entry must not take effect unseen. "Read-only" is the user's promise about the commands listed: an allowed command can write in the project like any other.

Every word of an allowed command is also read as a file name (also after `=` and after a short option), by the rules of the read tools. Here, unlike for the model's file tools, the name as written counts too: it and the real path are both judged, and the stricter answer holds. A secret file gives the class secret, a file outside the project or a hidden one gives ask. A word that merely looks like a secret name (`grep credentials notes`) is refused too.

### The sandbox

`bwrap` with:

| Part | Effect |
|---|---|
| `--ro-bind / /` | The whole file system, read-only. |
| `--bind PROJECT PROJECT` | The project folder, writable. |
| `--tmpfs /tmp`, `--dev /dev`, `--proc /proc` | Its own `/tmp`, devices and process list. |
| `--unshare-pid --unshare-ipc` | The command sees its own processes only (`ps` shows no others), so it cannot signal or read the others, and all of them die with it. |
| `--die-with-parent --new-session --cap-drop ALL` | Dies with the agent; no control of the terminal; no capabilities. |
| `--tmpfs` over the user's runtime directory | `/run/user/UID` (and `XDG_RUNTIME_DIR`) is empty: no user service manager, session bus, rootless containers or key agents. |
| `/dev/null` over, or an empty folder on, daemon sockets | `/run/docker.sock`, `/run/podman`, `/run/containerd`, `/run/libvirt` and the LXD and Incus sockets cannot be used. |
| An empty folder on `/run/dbus`; `/dev/null` over the sockets of `/run/systemd` and `/run/systemd/netif` | No system bus, and none of the sockets by which logind and the service manager take requests directly. |

The kernel's "no new privileges" flag is set, so a set-user-ID program gains nothing. The network is **shared**, because checks of services need it.

For an **allowed** command, the secret files and directories in the project and at the top of `HOME` are covered (empty), so that a search such as `grep -r x .` does not read them. A project with more than 200,000 entries or 500 secrets cannot be covered: the command then does not run without a yes. A command that the user approved can read whatever the user can read.

The environment holds `PATH` (without relative entries and entries inside the project), `HOME`, `LANG` and `TERM`, and the shell's `PWD`. **Everything else is dropped**, among it API keys and tokens, `SSH_AUTH_SOCK`, `XDG_RUNTIME_DIR`, `DBUS_SESSION_BUS_ADDRESS` and proxy settings. A command that gets the user's bus also gets `XDG_RUNTIME_DIR` and `DBUS_SESSION_BUS_ADDRESS`.

The program is started with `posix_spawn`; no other open file of the agent goes along.

### Limits

120 seconds by default; then every process of the command is killed. The output (standard and error, together) is passed on as it arrives, up to 64 KiB by default, then one line says `[output truncated after N bytes]`; the command goes on and the rest is thrown away. The result has the exit status, or the signal; a command that itself exits with 128+N looks like one ended by signal N. There is no limit on memory, processor time or the number of processes.

### Ways out, closed by default

A sandbox that shows the file system and shares the network does not by itself stop a command from **asking another program** to run something for it. Through the user's service manager (`systemd-run --user`), the session bus, or a container daemon, a command would run outside the sandbox with all the user's rights, or with root's. So these are closed for every command, also one that the user approved. That includes the **system's** services: through the system bus, polkit lets a user who is logged in at the machine reboot or suspend it, change network settings or mount media without a password.

| Opened by | System bus | User's services |
|---|---|---|
| A `[system-bus]` pattern of the allowlist | yes | no |
| A `[user-bus]` pattern | no | yes |
| An approval with **system access** (`run_options.system_access`, together with `approved`) | yes | yes |

Nothing opens the container daemons or systemd's other sockets. The result of a run says which buses were in the sandbox (`system_bus`, `user_bus`) and whether the user granted system access (`system_access`).

For the system bus a command gets that one socket; it keeps its own process namespace. For the user's services it gets two sockets of the runtime directory, nothing else of it: the session bus (`bus`) and the service manager's own (`systemd/private`), which `systemctl --user` needs. **A command with the user's services also shares the machine's process list**, because `systemctl --user` cannot work without seeing the manager's process. Such a command can see and signal the user's other processes and read their environment; it could do all that through the services anyway. At the time limit the agent kills the command and every process descended from it; a process that has cut itself off from its parents survives, and so does a background process of a command that ends by itself.

A stricter way, not taken: give such a command only the session bus and keep its own process namespace. `busctl --user` works so, and `systemctl --user` only when it is written `systemctl --user -M NAME@.host ...` (tried on the test machine). It would trade the usual way of writing the command for keeping the other processes out of sight.

### What is still reachable, and why

- **Name lookups, user records and the journal**: the sockets in `/run/systemd/resolve`, `userdb` and `journal` stay, so that host names resolve and `logger` works.
- **The network**, because checks of services need it. That includes services on this machine that listen on TCP, and sockets of the abstract kind, which no file hides (an X11 display has one).
- **Other sockets in the file system** that are not in the list above, for example of a database or of snapd.
- What the user can read. An allowed command that reads its own configuration or follows a link can reach files outside the project; only the secrets named above are covered.

### What is tested

`agent_command`: the classes (a table of over 100 command lines, among them wrapped `sudo` and tricky quoting), the allowlist's syntax, the file rules; in the sandbox: no writing outside the project, a private `/tmp`, no new privileges and no capabilities, set-user-ID files of root not owned by root inside, other processes invisible, the environment, `PATH`, covered secrets, no inherited files, truncation, the time limit and cancel killing the whole process tree, and the command dying when the agent dies. For the ways out: the runtime directory empty, `systemd-run --user`, `busctl --user` and `gdbus` failing even when the command names the sockets, the Docker socket (the only daemon socket on the test machine) unusable; the system bus closed (logind's queries, `busctl --system`, `systemctl`, reading a property of the service manager fail, also with the address named) and systemd's control sockets unusable; the `[system-bus]` and `[user-bus]` marks and system access giving their sockets and no more, and the time limit ending the processes of such a command. The checks of a bus are skipped, with a line that says so, where it does not exist. Towards the system's services the tests only read; they never ask for a unit, a reboot or a suspend, not even as a trial run. The checks of the **user's** services do start short services there, on purpose: they touch a file in the test's own folder.

Not tested here: the sockets of Podman, containerd, libvirt, LXD and Incus (none on the test machine); that only the system bus's socket is put back and not its folder (the folder holds nothing else there); polkit's behaviour for a user at the machine (the test machine is used over the network); abstract sockets; a real attempt to gain root with a set-user-ID program (the test checks the flag and the file's owner inside the namespace); `--new-session`, `--unshare-ipc` and `--cap-drop` as such; the limits of the secret walk; the covering of secrets at the top of HOME (the tests check only those in the project); a kernel that forbids namespaces. The environment is cleared twice (the one given to `bwrap`, and `--clearenv`): the tests notice only if both are gone.

## Sources

| File | Content |
|---|---|
| `src/agent/main.c` | The options, `--once` and the exit status. |
| `src/agent/ui.c` | The chat screen's event loop: keys, the reply and its tool calls, approval, undo, the header's questions. |
| `src/agent/screen.c` | Layout and Markdown; one frame of the screen from its data. |
| `src/agent/client.c` | One streamed request: connect, HTTP (read by llhttp), the pieces of the reply, errors, cancel. |
| `src/agent/sse.c` | The event stream, in pieces of any size. |
| `src/agent/endpoint.c` | URLs and the address rule. |
| `src/agent/request.c` | The settings file and the request body (JSON by yyjson). |
| `src/agent/toolrun.c` | The tools' declarations; one call from its arguments to its result and card, asking where a yes is needed. |
| `src/agent/edit.c` | Propose, apply, undo, the change log. |
| `src/agent/diff.c` | The unified diff. |
| `src/agent/paths.c` | Where the agent may write, what a command may read, the secrets to cover. It includes `src/tools.c` to use its path functions. |
| `src/agent/command.c` | Words and quoting, the classes, the allowlist. |
| `src/agent/run.c` | The sandbox, the limits, the environment. |

Tests: `agent_screen` (layout, Markdown, cleaning, frames and scrolling, the palettes, the tags without colour, ASCII, the widths, the button rule and the detection of theme, colours and locale), `agent_ui` (the chat screen under a pseudo-terminal against the stand-in server: replies, folding, `/theme`, `NO_COLOR`, ASCII by flag and locale, an unreadable `AGENTS.md`, a model name with bad bytes, stop, keys, scrolling, resize also while a reply stalls, hostile text from a server of the test, and the terminal restored after leaving or a signal), `agent_mux_tmux` and `agent_mux_screen` (the table under Inside tmux and GNU screen; each is skipped, with the reason, where its program is not installed), `agent_tools` (the tool loop against a scripted server of the test that records the requests, and against the stand-in: the cards, what is sent back, refused and outside paths, malformed calls, the round limit, Ctrl+C during a call, cut replies, long and hostile results), `agent_gate` (approval cards for edits, hidden reads and undo: nothing before the yes, the wait, keys typed before the card, rejecting and the reason, the viewer, a file changed meanwhile, new and hidden files, the folder allowed for the session, `.git`, `/changes`, the note about an undo, the limits of one reply), `agent_grant` (one table of paths against a grant of a hidden folder: which run, which ask again, which are refused), `agent_nopython` (the tests that need python3 are skipped, with the reason, where there is none), `agent_unit` (the event stream cut at every place, the address rule, URLs, settings), `agent_edit` (the rules of Changing files, see there for what it covers and what not), `agent_command` (see Running commands), `agent_fuzz_replay_client` (the seeds of the fuzzer) and `agent_client` (the program against the stand-in server over the socket and TCP, and against a small server of the test for what the stand-in does not send).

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

The client's reading of a server's answer (HTTP, the event stream, the JSON of its pieces) has a fuzz target, `tests/agent/fuzz/fuzz_client.c`, with answers recorded from the stand-in server as seeds:

```bash
CC=clang cmake -S . -B build-fuzz -DSLUICE_SERVER_CORE_ONLY=ON -DSLUICE_AGENT=ON -DSLUICE_SERVER_FUZZ=ON
cmake --build build-fuzz --target fuzz_agent_client
./build-fuzz/fuzz_agent_client -max_total_time=600 work/ tests/agent/fuzz/corpus
```

## What the agent reuses from the engine

The files are compiled as they are, into a library of the agent's own. None was changed.

| Source | Used for | Needs |
|---|---|---|
| `src/term.c` | Outside text made safe (`term_clean`), raw mode, keys, the restore registry (`term_restore_*`), the window size, cell widths. Its line editor is not used: it has no way to put a text in the box, which the history needs. | `util.c` |
| `src/tools.c` | The read tools (`tools_check`, `tools_execute`) and their declarations (`tool_json`), and the path rules for writing (`resolve`, `need_of_rel`, `open_beneath`). The private ones are reached because the file is compiled inside `src/agent/paths.c`. A call is a `tool_call` (at most 8 arguments, all text), so the JSON arguments are converted. | `util.c`, `profile.h` |
| `src/profile.c` | The settings file (`profile_parse`, `settings_apply`). | `util.c`, `gguf.c` (it refers to GGUF keys), headers of `model.h` |
| `src/util.c` | `die` and the allocation helpers. | `-msse4.2` (its checksum) |
| `src/tui.c` | Nothing: the agent has its own screen. | |

Changes that these files need, to be made where the engine is developed:

- `tools.c`: make the path functions and the declaration of a tool public in `tools.h`, so that `paths.c` no longer includes the `.c` file.
- `CMakeLists.txt`: `SLUICE_AGENT` ON by default in the normal build (decided), since the agent's tests need its own targets.
- `profile.c`: a key for the agent's system prompt (and later its other prompts).
